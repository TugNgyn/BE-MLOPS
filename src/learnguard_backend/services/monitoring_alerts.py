"""Admin monitoring alerts built from the inputs the backend already reads.

``evaluate`` is a pure function: report sections and LLM health in, a list of alerts out.
``collect`` reads the inputs, ``record_changes`` writes one audit entry per alert whose
severity changed. Alerts carry aggregate numbers only (no student data, no server paths);
the whole feature is admin-only. LLM rates under the min-count rule arrive as ``None`` from
``llm_health`` and never raise an alert.
"""
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.db.entities import AuditLog
from learnguard_backend.services import llm_health, monitoring
from learnguard_backend.settings import BackendSettings

logger = logging.getLogger(__name__)
AUDIT_ACTION = "monitoring.alert"
AUDIT_ENTITY = "monitoring_alert"
RESOLVED = "ok"  # severity written when an alert goes away
SEVERITY_ORDER = {"critical": 0, "warn": 1, "info": 2}
_write_lock = Lock()


@dataclass(frozen=True)
class Thresholds:
    """The one table of limits; defaults are documented in docs/API_GAP02.md."""

    psi_warn: float = 0.10
    psi_critical: float = 0.20
    fnr_gap_limit: float = 0.10
    llm_api_error_warn: float = 0.05
    llm_validation_failed_warn: float = 0.05
    llm_fallback_warn: float = 0.20
    volume_ratio_low: float = 0.5
    volume_ratio_high: float = 2.0
    stale_hours: float = 36.0

    @classmethod
    def from_settings(cls, settings: BackendSettings) -> "Thresholds":
        return cls(
            psi_warn=settings.monitoring_psi_warn,
            psi_critical=settings.monitoring_psi_critical,
            fnr_gap_limit=settings.monitoring_fnr_gap_limit,
            llm_api_error_warn=settings.monitoring_llm_api_error_warn,
            llm_validation_failed_warn=settings.monitoring_llm_validation_failed_warn,
            llm_fallback_warn=settings.monitoring_llm_fallback_warn,
            volume_ratio_low=settings.monitoring_volume_ratio_low,
            volume_ratio_high=settings.monitoring_volume_ratio_high,
            stale_hours=settings.monitoring_stale_hours,
        )


@dataclass(frozen=True)
class AlertInputs:
    drift: Mapping[str, Any] = field(default_factory=lambda: {"available": False})
    behavioral: Mapping[str, Any] = field(default_factory=lambda: {"available": False})
    evaluation: Mapping[str, Any] = field(default_factory=lambda: {"available": False})
    llm: Mapping[str, Any] = field(default_factory=lambda: {"enabled": False})
    scorecard: Mapping[str, Any] = field(default_factory=lambda: {"available": False})
    # Age in hours of the published report file; None when the file is absent.
    report_age_hours: Mapping[str, float | None] = field(default_factory=dict)


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _since(source: Mapping[str, Any], key: str, now: str) -> str:
    value = source.get(key)
    return value if isinstance(value, str) and value else now


def _alert(
    code: str, severity: str, title: str, detail: str, since: str,
    metric: str | None = None, value: Any = None, threshold: Any = None,
) -> dict[str, Any]:
    return {
        "code": code, "severity": severity, "title": title, "detail": detail,
        "metric": metric, "value": value, "threshold": threshold, "since": since,
    }


def _missing(code: str, what: str, since: str) -> dict[str, Any]:
    return _alert(
        code, "info", f"Chưa có báo cáo {what}",
        f"Chưa có báo cáo {what} hoặc không đọc được; chưa thể đánh giá cảnh báo cho mục này.",
        since,
    )


def _drift_severity(decision: str) -> str | None:
    """Triage state of the drift runbook -> severity (None: nothing to report)."""
    state = decision.strip().upper()
    if state in {"NO_DRIFT", "OK", "STABLE", "PASS"}:
        return None
    if any(word in state for word in ("FAIL", "RETRAIN", "CRITICAL", "BLOCK")):
        return "critical"
    return "warn"


def _gate_state(gate: Any) -> str | None:
    """Normalise the evaluation gate (a status string or an object) to pass/warn/fail."""
    if isinstance(gate, dict):
        for key in ("status", "verdict", "decision", "result"):
            if isinstance(gate.get(key), str):
                return _gate_state(gate[key])
        passed = gate.get("passed")
        return None if not isinstance(passed, bool) else ("pass" if passed else "fail")
    if isinstance(gate, bool):
        return "pass" if gate else "fail"
    if not isinstance(gate, str):
        return None
    text = gate.strip().lower()
    if text in {"pass", "passed", "ok", "approved", "go"}:
        return "pass"
    if text in {"warn", "warning"}:
        return "warn"
    if text in {"fail", "failed", "blocked", "rejected", "no_go", "no-go"}:
        return "fail"
    return None


def fnr_gap(fairness: Any) -> float | None:
    """``fairness.max_fnr_gap`` of model-evaluation-report.v1, or None when not measurable.

    The ML repository computes it over the groups that pass its small-sample guard and
    publishes ``null`` when fewer than two do.
    """
    return _number(fairness.get("max_fnr_gap")) if isinstance(fairness, Mapping) else None


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _drift_alerts(
    drift: Mapping[str, Any], limits: Thresholds, now: str
) -> list[dict[str, Any]]:
    if not drift.get("available"):
        return [_missing("drift_report_missing", "drift", now)]
    since = _since(drift, "created_at", now)
    out: list[dict[str, Any]] = []
    decision = drift.get("decision")
    severity = _drift_severity(decision) if isinstance(decision, str) else None
    if severity is not None:
        out.append(_alert(
            "drift_decision", severity, "Báo cáo drift yêu cầu xem xét",
            f"Kết luận của báo cáo drift: {decision}.", since,
            metric="decision", value=decision, threshold="no_drift",
        ))
    psi = drift.get("psi_by_feature")
    values = [v for v in (psi.values() if isinstance(psi, dict) else ()) if _number(v) is not None]
    top = max([float(v) for v in values] + [_number(drift.get("max_psi")) or 0.0], default=None)
    if values or _number(drift.get("max_psi")) is not None:
        feature = drift.get("max_psi_feature")
        for level, name, limit in (
            ("critical", "nghiêm trọng", limits.psi_critical), ("warn", "cần theo dõi", limits.psi_warn),
        ):
            if top is not None and top > limit:
                out.append(_alert(
                    "drift_psi", level, f"Dữ liệu đầu vào lệch ({name})",
                    f"PSI lớn nhất {top:.3f} vượt ngưỡng {limit:.2f}"
                    + (f" ở đặc trưng {feature}." if isinstance(feature, str) else "."),
                    since, metric="max_psi", value=round(top, 4), threshold=limit,
                ))
                break
    ratio = _number(drift.get("volume_ratio"))
    if ratio is not None and not limits.volume_ratio_low <= ratio <= limits.volume_ratio_high:
        out.append(_alert(
            "drift_volume_ratio", "warn", "Khối lượng dữ liệu thay đổi bất thường",
            f"Tỷ lệ khối lượng dữ liệu {ratio:.2f} nằm ngoài khoảng "
            f"{limits.volume_ratio_low:.2f}–{limits.volume_ratio_high:.2f}.", since,
            metric="volume_ratio", value=round(ratio, 4),
            threshold=[limits.volume_ratio_low, limits.volume_ratio_high],
        ))
    return out


def _evaluation_alerts(
    evaluation: Mapping[str, Any], limits: Thresholds, now: str
) -> list[dict[str, Any]]:
    if not evaluation.get("available"):
        return [_missing("evaluation_report_missing", "đánh giá mô hình", now)]
    since = _since(evaluation, "generated_at", now)
    out: list[dict[str, Any]] = []
    gap = fnr_gap(evaluation.get("fairness"))
    if gap is not None and gap > limits.fnr_gap_limit:
        out.append(_alert(
            "fairness_fnr_gap", "critical", "Chênh lệch bỏ sót giữa các nhóm vượt giới hạn",
            f"Chênh lệch tỷ lệ bỏ sót (FNR) giữa các nhóm là {_pct(gap)}, "
            f"vượt giới hạn {_pct(limits.fnr_gap_limit)}.", since,
            metric="fnr_gap", value=gap, threshold=limits.fnr_gap_limit,
        ))
    state = _gate_state(evaluation.get("gate"))
    if state in ("fail", "warn"):
        out.append(_alert(
            "model_gate", "critical" if state == "fail" else "warn",
            "Cổng kiểm định mô hình không đạt" if state == "fail" else "Cổng kiểm định mô hình có cảnh báo",
            f"Kết luận cổng kiểm định mô hình: {state}.", since,
            metric="gate", value=state, threshold="pass",
        ))
    return out


def _llm_alerts(llm: Mapping[str, Any], limits: Thresholds, now: str) -> list[dict[str, Any]]:
    if not llm.get("enabled"):
        return [_missing("llm_health_missing", "sức khoẻ LLM", now)]
    rules = (
        ("llm_api_error_rate", "api_error_rate", "Tỷ lệ lỗi gọi LLM cao", limits.llm_api_error_warn),
        ("llm_validation_failed_rate", "validation_failed_rate",
         "Tỷ lệ phản hồi LLM không hợp lệ cao", limits.llm_validation_failed_warn),
        ("llm_fallback_rate", "fallback_rate",
         "Tỷ lệ bản tóm tắt dự phòng cao", limits.llm_fallback_warn),
    )
    out = []
    for code, key, title, limit in rules:
        rate = _number(llm.get(key))  # None below the min-count rule: no alert
        if rate is not None and rate > limit:
            out.append(_alert(
                code, "warn", title,
                f"{_pct(rate)} trong {llm.get('window_days', 7)} ngày gần nhất, "
                f"vượt ngưỡng {_pct(limit)}.", now,
                metric=key, value=rate, threshold=limit,
            ))
    return out


def _gate_alerts(behavioral: Mapping[str, Any], now: str) -> list[dict[str, Any]]:
    if not behavioral.get("available"):
        return [_missing("behavioral_report_missing", "kiểm định hành vi", now)]
    status = behavioral.get("status")
    if status not in ("fail", "warn"):
        return []
    since = _since(behavioral, "created_at", now)
    return [_alert(
        "behavioral_gate", "critical" if status == "fail" else "warn",
        "Kiểm định hành vi không đạt" if status == "fail" else "Kiểm định hành vi có cảnh báo",
        f"Kết quả kiểm định hành vi của mô hình: {status}.", since,
        metric="behavioral_status", value=status, threshold="pass",
    )]


def _scorecard_alerts(scorecard: Mapping[str, Any], now: str) -> list[dict[str, Any]]:
    if not scorecard.get("available"):
        return [_missing("evaluation_scorecard_missing", "bảng điểm đánh giá", now)]
    status = scorecard.get("status")
    if status not in ("fail", "warn"):
        return []
    since = _since(scorecard, "created_at", now)
    return [_alert(
        "evaluation_scorecard", "critical" if status == "fail" else "warn",
        "Bảng điểm đánh giá gần nhất không đạt" if status == "fail"
        else "Bảng điểm đánh giá gần nhất có cảnh báo",
        f"Lần đánh giá gần nhất có trạng thái {status}.", since,
        metric="scorecard_status", value=status, threshold="pass",
    )]


def _stale_alerts(
    ages: Mapping[str, float | None], limits: Thresholds, now: str
) -> list[dict[str, Any]]:
    names = {"drift": "drift", "behavioral": "kiểm định hành vi"}
    out = []
    for key, label in names.items():
        age = ages.get(key)
        if age is not None and age > limits.stale_hours:
            out.append(_alert(
                f"report_stale_{key}", "warn", f"Báo cáo {label} đã cũ",
                f"Báo cáo {label} cập nhật cách đây {age:.0f} giờ, quá {limits.stale_hours:.0f} giờ.",
                now, metric="age_hours", value=round(age, 1), threshold=limits.stale_hours,
            ))
    return out


def evaluate(
    inputs: AlertInputs, limits: Thresholds | None = None, now: datetime | None = None
) -> list[dict[str, Any]]:
    """Alerts for these inputs, critical first, then warn, then info."""
    limits = limits or Thresholds()
    stamp = (now or datetime.now(UTC)).isoformat()
    alerts = [
        *_drift_alerts(inputs.drift, limits, stamp),
        *_evaluation_alerts(inputs.evaluation, limits, stamp),
        *_gate_alerts(inputs.behavioral, stamp),
        *_llm_alerts(inputs.llm, limits, stamp),
        *_scorecard_alerts(inputs.scorecard, stamp),
        *_stale_alerts(inputs.report_age_hours, limits, stamp),
    ]
    return sorted(alerts, key=lambda a: (SEVERITY_ORDER[a["severity"]], a["code"]))


def counts(alerts: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "total": len(alerts),
        **{level: sum(a["severity"] == level for a in alerts) for level in SEVERITY_ORDER},
    }


def summary(alerts: Sequence[Mapping[str, Any]], top: int = 3) -> dict[str, Any]:
    """Short form for /monitoring/status: counts and the first ``top`` alerts."""
    return {
        "counts": counts(alerts),
        "top": [
            {key: alert[key] for key in ("code", "severity", "title")} for alert in alerts[:top]
        ],
    }


def _age_hours(path: str, now: datetime) -> float | None:
    if not path.strip():
        return None
    try:
        modified = Path(path).stat().st_mtime
    except OSError:
        return None
    return max((now.timestamp() - modified) / 3600, 0.0)


def latest_scorecard(root: str) -> dict[str, Any]:
    """Overall status of the newest published evaluation run (same rule as /evaluations)."""
    if not root.strip():
        return {"available": False}
    best: tuple[str, Path] | None = None
    try:
        entries = sorted(Path(root).iterdir())
    except OSError:
        return {"available": False}
    for entry in entries:
        manifest, _ = monitoring.read_json_file(str(entry / "manifest.json"))
        if manifest is None or manifest.get("schema_version") != "eval-report.v1":
            continue
        created = _since(manifest, "created_at", "")
        if best is None or created >= best[0]:
            best = (created, entry)
    if best is None:
        return {"available": False}
    created, entry = best
    tally = {"fail": 0, "warn": 0, "pass": 0}
    for path in sorted(entry.glob("eval_*.json")):
        card, _ = monitoring.read_json_file(str(path))
        summary_ = card.get("summary") if card else None
        if isinstance(summary_, dict):
            for key in tally:
                value = summary_.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    tally[key] += value
    status = "fail" if tally["fail"] else "warn" if tally["warn"] else "pass" if tally["pass"] else "skipped"
    return {"available": True, "status": status, "created_at": created or None}


def collect(
    settings: BackendSettings,
    session_factory: sessionmaker[Session] | None,
    now: datetime | None = None,
) -> AlertInputs:
    now = now or datetime.now(UTC)
    return AlertInputs(
        drift=monitoring.drift_section(settings.monitoring_drift_report),
        behavioral=monitoring.behavioral_section(settings.monitoring_behavioral_report),
        evaluation=monitoring.evaluation_section(settings.monitoring_evaluation_report),
        llm=llm_health.build(session_factory, now),
        scorecard=latest_scorecard(settings.evaluations_dir),
        report_age_hours={
            "drift": _age_hours(settings.monitoring_drift_report, now),
            "behavioral": _age_hours(settings.monitoring_behavioral_report, now),
        },
    )


def _known_state(session: Session) -> dict[str, dict[str, Any]]:
    """Latest audit payload per alert code: the state the next evaluation compares with."""
    latest = (
        select(func.max(AuditLog.log_id))
        .where(AuditLog.action == AUDIT_ACTION, AuditLog.entity == AUDIT_ENTITY)
        .group_by(AuditLog.entity_id)
    )
    rows = session.execute(
        select(AuditLog.entity_id, AuditLog.payload).where(AuditLog.log_id.in_(latest))
    )
    return {code: payload for code, payload in rows if code and isinstance(payload, dict)}


def record_changes(
    session_factory: sessionmaker[Session] | None, alerts: Sequence[dict[str, Any]]
) -> int:
    """Audit alerts that appeared, changed severity or went away; return entries written.

    Unchanged alerts write nothing, so repeated evaluation does not spam the log; their
    ``since`` is set back to the one recorded when they reached this severity. Payloads
    hold codes, severities and aggregate numbers only.
    """
    if session_factory is None:
        return 0
    written = 0
    # One writer at a time: a GET and the background task must not both record a change.
    with _write_lock, session_factory.begin() as session:
        known = _known_state(session)
        current = {alert["code"]: alert for alert in alerts}
        for code, alert in current.items():
            state = known.get(code, {})
            previous = str(state.get("severity", RESOLVED))
            if previous != alert["severity"]:
                session.add(_entry(code, alert["severity"], previous, alert))
                written += 1
            elif isinstance(state.get("since"), str):
                alert["since"] = state["since"]
        for code, state in known.items():
            previous = str(state.get("severity", RESOLVED))
            if previous != RESOLVED and code not in current:
                session.add(_entry(code, RESOLVED, previous, None))
                written += 1
    return written


def _entry(
    code: str, severity: str, previous: str, alert: Mapping[str, Any] | None
) -> AuditLog:
    payload: dict[str, Any] = {"severity": severity, "previous_severity": previous}
    if alert is not None:
        payload.update({key: alert[key] for key in ("metric", "value", "threshold", "since")})
    return AuditLog(
        user_id=None, action=AUDIT_ACTION, entity=AUDIT_ENTITY, entity_id=code, payload=payload
    )


def run(
    settings: BackendSettings,
    session_factory: sessionmaker[Session] | None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Evaluate now and persist state changes; a failing audit write never hides alerts."""
    now = now or datetime.now(UTC)
    alerts = evaluate(collect(settings, session_factory, now), Thresholds.from_settings(settings), now)
    try:
        record_changes(session_factory, alerts)
    except SQLAlchemyError:
        logger.exception("Monitoring alert audit write failed")
    return alerts

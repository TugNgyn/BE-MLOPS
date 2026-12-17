"""Read-only views over JSON files published by the ML/platform pipelines.

Only allow-listed fields leave this module: the source files also hold server
paths. A section that cannot be read is ``available: false``, never zeros.
Schemas: platform ``deploy/ml/drift_monitor.py`` (drift-report.v1),
``deploy/ml/behavioral_gate.py`` (eval-report.v1) and ``active_release.json``
(active-model-release.v1).
"""
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 5 * 1024 * 1024
_MESSAGES = {
    "not_configured": "Chưa cấu hình nguồn dữ liệu.",
    "file_missing": "Chưa có tệp dữ liệu.",
    "invalid_file": "Tệp dữ liệu không đọc được hoặc không đúng định dạng.",
}
_DRIFT_FIELDS = (
    "run_id", "created_at", "decision", "recommended_action", "max_psi", "max_psi_feature",
    "psi_by_feature", "slice_shift_pattern", "ground_truth_available",
    "semantic_anomaly_detected", "schema_valid", "current_row_count", "baseline_row_count",
    "volume_ratio", "semantic_anomalies", "schema_errors",
)
NOT_MEASURED = "chưa đo"
PSI_WARN = 0.10
_CHECK_FIELDS = ("id", "name", "status", "threshold", "observed", "details")
_RELEASE_FIELDS = (
    "release_id", "model_version", "snapshot_version", "production_threshold", "promoted_at",
)


def unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason, "message": _MESSAGES[reason]}


def read_json_file(path: str) -> tuple[dict[str, Any] | None, str]:
    """Return ``(data, "")`` or ``(None, reason)``; never raises for bad input."""
    if not path.strip():
        return None, "not_configured"
    file = Path(path)
    try:
        if not file.is_file():
            return None, "file_missing"
        if file.stat().st_size > MAX_FILE_BYTES:
            return None, "invalid_file"
        # NaN/Infinity are not valid JSON on the wire: treat them as missing.
        data = json.loads(file.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    except (OSError, ValueError, RecursionError):
        return None, "invalid_file"
    if not isinstance(data, dict):
        return None, "invalid_file"
    return data, ""


def drift_section(path: str) -> dict[str, Any]:
    data, reason = read_json_file(path)
    if data is None:
        return unavailable(reason)
    if data.get("schema_version") != "drift-report.v1" or not isinstance(data.get("decision"), str):
        return unavailable("invalid_file")
    section: dict[str, Any] = {
        "available": True, **{name: data.get(name) for name in _DRIFT_FIELDS},
    }
    # Same value as ``decision``: the four-state triage of the drift runbook.
    section["triage_state"] = data["decision"]
    section["drifted_features"] = _drifted_features(data)
    section["slice_drift"] = _slice_drift(data)
    section["not_measured_label"] = NOT_MEASURED
    section["not_measured"] = [
        name for name in ("drifted_features", "slice_drift", "volume_ratio", "semantic_anomalies")
        if section.get(name) is None
    ]
    return section


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _drifted_features(data: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Features whose PSI is above the warning level, worst first; None if never measured."""
    psi = data.get("psi_by_feature")
    if not isinstance(psi, dict):
        return None
    ks = data.get("ks_by_feature")
    ks = ks if isinstance(ks, dict) else {}
    rows = []
    for feature, value in psi.items():
        value = _number(value)
        if value is None or value <= PSI_WARN:
            continue
        test = ks.get(feature)
        test = test if isinstance(test, dict) else {}
        rows.append({
            "feature": str(feature), "psi": value,
            "ks_stat": _number(test.get("ks_stat")), "ks_pvalue": _number(test.get("ks_pvalue")),
        })
    return sorted(rows, key=lambda row: -row["psi"])


def _slice_drift(data: dict[str, Any]) -> dict[str, Any] | None:
    by_module = data.get("slice_psi_by_module")
    if not isinstance(by_module, dict):
        return None
    return {
        "pattern": data.get("slice_shift_pattern"),
        "by_module": sorted(
            ({"code_module": str(module), "psi": _number(value)} for module, value in by_module.items()),
            key=lambda row: -(row["psi"] if row["psi"] is not None else -1.0),
        ),
    }


def behavioral_section(path: str) -> dict[str, Any]:
    data, reason = read_json_file(path)
    if data is None:
        return unavailable(reason)
    checks = data.get("checks")
    if (
        data.get("schema_version") != "eval-report.v1"
        or data.get("subject") != "behavioral"
        or not isinstance(checks, list)
        or not checks
        or not all(
            isinstance(check, dict) and check.get("status") in ("pass", "warn", "fail", "skipped")
            for check in checks
        )
    ):
        return unavailable("invalid_file")
    summary = {"total": len(checks)}
    for status in ("pass", "warn", "fail", "skipped"):
        summary[status] = sum(check["status"] == status for check in checks)
    overall = next(
        (status for status in ("fail", "warn", "pass") if summary[status]), "skipped"
    )
    return {
        "available": True,
        "run_id": data.get("run_id"),
        "created_at": data.get("created_at"),
        "status": overall,
        "summary": summary,
        "checks": [{name: check.get(name) for name in _CHECK_FIELDS} for check in checks],
    }


def release_section(path: str) -> dict[str, Any]:
    data, reason = read_json_file(path)
    if data is None:
        return unavailable(reason)
    current = data.get("current_release")
    if (
        data.get("schema_version") != "active-model-release.v1"
        or not isinstance(current, dict)
        or not isinstance(current.get("release_id"), str)
    ):
        return unavailable("invalid_file")
    previous = data.get("previous_release")
    return {
        "available": True,
        "updated_at": data.get("updated_at"),
        **{name: current.get(name) for name in _RELEASE_FIELDS},
        "previous_release_id": previous.get("release_id") if isinstance(previous, dict) else None,
    }


_SNAPSHOT_DATE = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})(?:[T_-].*)?")


def _snapshot_date(version: Any) -> str | None:
    """A date only when the snapshot version itself spells one; never guessed."""
    match = _SNAPSHOT_DATE.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        return None
    try:
        return date(*map(int, match.groups())).isoformat()
    except ValueError:
        return None


def system_info(
    release_path: str, evaluation_path: str, last_scored_at: str | None
) -> dict[str, Any]:
    """Version stamp for every role: identifiers and dates only, no metrics."""
    release = release_section(release_path)
    evaluation = evaluation_section(evaluation_path)
    trained_at = None
    data, _ = read_json_file(release_path)
    current = data.get("current_release") if data else None
    if isinstance(current, dict) and isinstance(current.get("trained_at"), str):
        trained_at = current["trained_at"]
    snapshot_version = release.get("snapshot_version") or evaluation.get("snapshot_version")
    return {
        "model_version": release.get("model_version") or evaluation.get("model_version"),
        "model_name": evaluation.get("model_type"),
        "data_snapshot_date": _snapshot_date(snapshot_version),
        "trained_at": trained_at,
        "last_scored_at": last_scored_at,
    }


_EVALUATION_FIELDS = (
    "run_id", "generated_at", "split", "model_version", "model_type", "snapshot_version",
    "sample_count", "positive_count", "metrics", "calibration_bins", "workload_curve",
    "fairness", "gate",
)


def evaluation_section(path: str) -> dict[str, Any]:
    """``model-evaluation-report.v1`` emitted by ml-data (docs/EVALUATION_REPORT.md)."""
    data, reason = read_json_file(path)
    if data is None:
        return unavailable(reason)
    if (
        data.get("schema_version") != "model-evaluation-report.v1"
        or not isinstance(data.get("metrics"), dict)
    ):
        return unavailable("invalid_file")
    return {"available": True, **{name: data.get(name) for name in _EVALUATION_FIELDS}}

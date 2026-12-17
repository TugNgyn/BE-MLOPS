"""Action-first data: observed facts, class medians, plain reasons, last contact.

Facts come only from ``ml_predictions.features_json``. The "class" is every stored
prediction row of the same module, presentation and cutoff day. Nothing is
estimated: a missing value is left out, and a small class has no median.
"""
import json
import math
import threading
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any
from weakref import WeakKeyDictionary

from sqlalchemy import func, select, tuple_
from sqlalchemy.orm import Session

from learnguard_backend.db.entities import Intervention, MLPrediction, User
from learnguard_backend.services.query_batches import QUERY_BATCH_SIZE, batches

MIN_CLASS_SIZE = 10
MAX_REASONS = 2
# Display rules for calling a fact out as a reason; they do not change any score.
LOW_PERCENTILE = 0.2
FACTS = (
    ("n_clicks_last_14d", "Lượt nhấp trong 14 ngày qua", "lượt"),
    ("n_clicks_before_cutoff", "Lượt nhấp học trực tuyến", "lượt"),
    ("n_submitted_before_cutoff", "Bài đánh giá đã nộp", "bài"),
    ("avg_score_submitted", "Điểm trung bình các bài đã nộp", "điểm/100"),
    ("click_trend_w3_w4", "Thay đổi hoạt động học trực tuyến", "lượt"),
)
REVIEW_REASONS = {
    "insufficient_data": "Thiếu dữ liệu để đánh giá mức độ cần chú ý",
    "manual_review": "Cần cố vấn xem xét thủ công do kết quả chưa chắc chắn",
    "no_prediction": "Chưa có dự đoán cho sinh viên này",
}


def key_of(row: Any) -> tuple[str, str, str]:
    return (row.code_module, row.code_presentation, row.student_key)


def _group_of(row: Any) -> tuple[str, str, int]:
    return (row.code_module, row.code_presentation, row.cutoff_day)


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def parse_facts(raw: str | None) -> dict[str, float]:
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        name: data[name] for name, _, _ in FACTS
        if isinstance(data.get(name), (int, float)) and math.isfinite(data[name])
    }


class ClassFacts(dict[str, tuple[float, int]]):
    """Median facts plus sorted observations for tie-aware percentile ranks."""

    def __init__(self, values: dict[str, list[float]]) -> None:
        self.values_by_fact = {
            name: sorted(found) for name, found in values.items()
            if len(found) >= MIN_CLASS_SIZE
        }
        super().__init__({
            name: (median(found), len(found))
            for name, found in self.values_by_fact.items()
        })

    def is_low(self, name: str, value: float) -> bool:
        found = self.values_by_fact.get(name, [])
        if not found:
            return False
        left, right = bisect_left(found, value), bisect_right(found, value)
        return left < right and (left + 1 + right) / (2 * len(found)) <= LOW_PERCENTILE


_CLASS_MEDIAN_LOCK = threading.Lock()
_CLASS_MEDIAN_CACHE: WeakKeyDictionary[
    Any, dict[tuple[str, str, int], tuple[tuple[int, datetime | None, int | None], ClassFacts]]
] = WeakKeyDictionary()


def class_medians(session: Session, rows: list[Any]) -> dict[tuple, dict[str, tuple[float, int]]]:
    """(median, number of students) per fact, per module/presentation/cutoff of ``rows``."""
    groups = {_group_of(row) for row in rows}
    if not groups:
        return {}
    bind = session.get_bind()
    engine = getattr(bind, "engine", bind)
    stats: dict[tuple[str, str, int], tuple[int, datetime | None, int | None]] = {}
    for module, presentation, cutoff, cnt, max_at, sum_len in session.execute(
        select(
            MLPrediction.code_module,
            MLPrediction.code_presentation,
            MLPrediction.cutoff_day,
            func.count(),
            func.max(MLPrediction.scored_at),
            func.sum(func.length(MLPrediction.features_json)),
        )
        .where(
            tuple_(
                MLPrediction.code_module,
                MLPrediction.code_presentation,
                MLPrediction.cutoff_day,
            ).in_(groups)
        )
        .group_by(
            MLPrediction.code_module,
            MLPrediction.code_presentation,
            MLPrediction.cutoff_day,
        )
    ):
        stats[(module, presentation, cutoff)] = (cnt, max_at, sum_len)

    result: dict[tuple, dict[str, tuple[float, int]]] = {}
    for group in groups:
        sig = stats.get(group, (0, None, None))
        with _CLASS_MEDIAN_LOCK:
            engine_cache = _CLASS_MEDIAN_CACHE.get(engine)
            cached = engine_cache.get(group) if engine_cache is not None else None
            if cached is not None and cached[0] == sig:
                result[group] = cached[1]
                continue
        module, presentation, cutoff = group
        values: dict[str, list[float]] = {}
        for raw in session.scalars(select(MLPrediction.features_json).where(
            MLPrediction.code_module == module,
            MLPrediction.code_presentation == presentation,
            MLPrediction.cutoff_day == cutoff,
        )):
            for name, value in parse_facts(raw).items():
                values.setdefault(name, []).append(value)
        facts = ClassFacts(values)
        with _CLASS_MEDIAN_LOCK:
            engine_cache = _CLASS_MEDIAN_CACHE.setdefault(engine, {})
            engine_cache[group] = (sig, facts)
        result[group] = facts
    return result


def facts_of(row: Any, medians: dict[str, tuple[float, int]]) -> list[dict[str, Any]]:
    values = parse_facts(row.features_json)
    result = []
    for name, label, unit in FACTS:
        if name in values:
            if name == "click_trend_w3_w4" and "n_clicks_last_14d" in values and row.cutoff_day == 27:
                recent = values["n_clicks_last_14d"]
                earlier = recent - values[name]
                if earlier >= 0 and recent >= 0:
                    verb = "giảm" if recent < earlier else "tăng" if recent > earlier else "giữ nguyên"
                    label = f"Hoạt động {verb} từ {earlier:g} lượt (tuần 1–2) xuống {recent:g} lượt (tuần 3–4)" if recent < earlier else f"Hoạt động {verb} từ {earlier:g} lượt (tuần 1–2) lên {recent:g} lượt (tuần 3–4)"
            middle, size = medians.get(name, (None, None))
            result.append({
                "name": name, "label": label, "unit": unit, "value": values[name],
                "class_median": middle, "class_size": size,
            })
    return result


def _observed_reasons(row: Any, medians: dict[str, tuple[float, int]]) -> list[str]:
    values = parse_facts(row.features_json)
    middle = {name: pair[0] for name, pair in medians.items()}
    week = (row.cutoff_day + 1) // 7
    reasons = []
    recent = values.get("n_clicks_last_14d")
    trend = values.get("click_trend_w3_w4")
    if row.cutoff_day == 27 and recent is not None and trend is not None:
        earlier = recent - trend
        if 0 <= recent < earlier:
            reasons.append(
                f"Hoạt động giảm từ {earlier:g} lượt (tuần 1–2) xuống "
                f"{recent:g} lượt (tuần 3–4)"
            )
    if values.get("n_clicks_last_14d") == 0:
        reasons.append("Không hoạt động học trực tuyến trong 14 ngày qua")
    if (values.get("n_submitted_before_cutoff") == 0
            and middle.get("n_submitted_before_cutoff", 0) >= 1):
        reasons.append(f"Chưa nộp bài đánh giá nào đến hết tuần {week}")
    clicks = values.get("n_clicks_before_cutoff")
    usual = middle.get("n_clicks_before_cutoff")
    if clicks == 0:
        reasons.append(f"Chưa có hoạt động học trực tuyến đến hết tuần {week}")
    elif (clicks is not None and usual is not None
            and isinstance(medians, ClassFacts) and medians.is_low("n_clicks_before_cutoff", clicks)):
        reasons.append(
            f"Thuộc nhóm 20% ít hoạt động nhất lớp ({clicks:g} lượt nhấp, mức giữa của lớp là {usual:g})"
        )
    score = values.get("avg_score_submitted")
    usual = middle.get("avg_score_submitted")
    if (score is not None and usual is not None
            and isinstance(medians, ClassFacts) and medians.is_low("avg_score_submitted", score)):
        reasons.append(
            f"Thuộc nhóm 20% có điểm trung bình thấp nhất lớp ({score:g} điểm/100, mức giữa của lớp là {usual:g})"
        )
    return reasons


def contact_history(session: Session, keys: set[tuple[str, str, str]]) -> dict[tuple, list[Any]]:
    """(intervention, advisor name) per student, oldest first."""
    if len(keys) > QUERY_BATCH_SIZE:
        result: dict[tuple, list[Any]] = {}
        for batch in batches(keys):
            result.update(contact_history(session, set(batch)))
        return result
    history: dict[tuple, list[Any]] = {}
    if keys:
        for row, name in session.execute(
            select(Intervention, User.full_name)
            .join(User, User.user_id == Intervention.advisor_id)
            .where(Intervention.student_key.in_({key[2] for key in keys}))
            .order_by(Intervention.created_at, Intervention.intervention_id)
        ):
            history.setdefault(key_of(row), []).append((row, name))
    return history


def last_contact(history: list[Any]) -> dict[str, Any] | None:
    """The latest time anyone actually tried to reach the student; plans do not count."""
    attempts = []
    for row, name in history:
        times = [_utc(row.contacted_at)] if row.contacted_at else []
        if row.status == "no_response":
            times.append(_utc(row.status_changed_at))
        if times:
            attempts.append((max(times), row.intervention_id, row, name))
    if not attempts:
        return None
    at, _, row, name = max(attempts, key=lambda attempt: attempt[:2])
    return {
        "at": at.isoformat(), "status": row.status, "channel": row.channel,
        "advisor_id": row.advisor_id, "advisor_name": name,
    }


def reasons_of(
    row: Any, medians: dict[str, tuple[float, int]], history: list[Any], *,
    due_reason: str | None, rising: bool, window_days: int,
) -> list[str]:
    """At most two plain reasons, most actionable first. No scores or thresholds."""
    reasons = [due_reason] if due_reason else []
    if row.status != "scored":
        reasons.append(REVIEW_REASONS.get(row.status, "Chưa đủ dữ liệu"))
    latest = history[-1][0].status if history else None
    if latest == "no_response":
        reasons.append("Chưa phản hồi lần liên hệ trước")
    elif latest == "planned":
        reasons.append("Đã lên kế hoạch liên hệ, chưa thực hiện")
    observed = _observed_reasons(row, medians)
    if rising:
        observed.append("Rủi ro đang tăng so với mốc trước")
    if (not observed and row.status == "scored" and row.risk_score is not None
            and row.threshold is not None and row.risk_score >= row.threshold):
        observed.append("Hệ thống cảnh báo cần chú ý, chưa có dấu hiệu cụ thể")
    reasons += observed
    since = datetime.now(timezone.utc) - timedelta(days=window_days)
    if not any(r.contacted_at and _utc(r.contacted_at) > since for r, _ in history):
        reasons.append(f"Chưa được liên hệ trong {window_days} ngày qua")
    return reasons[:MAX_REASONS]

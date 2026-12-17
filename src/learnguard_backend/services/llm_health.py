"""Aggregate LLM health from ``llm_calls`` and ``briefs`` (admin only, no student data).

Only counts, rates and latency percentiles leave this module. Any count under
``MIN_COUNT`` is ``None``, and so is every rate or percentile that depends on it.
"""
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from math import ceil
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from learnguard_backend.db.entities import Brief, LLMCall

WINDOW_DAYS = 7
MIN_COUNT = 10
NOT_MEASURED = "chưa đo"
FALLBACK_STATUS = "fallback_review"

_MESSAGES = {
    "database_not_configured": "Chưa cấu hình cơ sở dữ liệu.",
    "table_unavailable": "Không đọc được bảng llm_calls.",
}


def disabled(reason: str) -> dict[str, Any]:
    return {"enabled": False, "reason": reason, "message": _MESSAGES[reason]}


def percentile(sorted_values: Sequence[int], pct: int) -> int | None:
    """Nearest-rank percentile of an ascending sequence."""
    if not sorted_values:
        return None
    return sorted_values[max(ceil(pct / 100 * len(sorted_values)) - 1, 0)]


def _count(value: int) -> int | None:
    return value if value >= MIN_COUNT else None


def _rate(part: int, total: int) -> float | None:
    return round(part / total, 4) if total >= MIN_COUNT else None


def summarize(
    calls: Sequence[tuple[str, int]], brief_statuses: Sequence[str | None]
) -> dict[str, Any]:
    """``calls`` are ``(status, latency_ms)``; ``brief_statuses`` are generation statuses."""
    by_status = Counter(status for status, _ in calls)
    latencies = sorted(latency for _, latency in calls)
    total = len(calls)
    enough = total >= MIN_COUNT
    return {
        "enabled": True,
        "window_days": WINDOW_DAYS,
        "min_count": MIN_COUNT,
        "calls": _count(total),
        "ok_rate": _rate(by_status["ok"], total),
        "api_error_rate": _rate(by_status["api_error"], total),
        "validation_failed_rate": _rate(by_status["validation_failed"], total),
        "latency_ms_p50": percentile(latencies, 50) if enough else None,
        "latency_ms_p95": percentile(latencies, 95) if enough else None,
        "briefs": _count(len(brief_statuses)),
        "fallback_rate": _rate(
            sum(status == FALLBACK_STATUS for status in brief_statuses), len(brief_statuses)
        ),
        "not_measured_label": NOT_MEASURED,
    }


def fetch_window(
    session: Session, since: datetime
) -> tuple[list[tuple[str, int]], list[str | None]]:
    calls = [
        (status, latency)
        for status, latency in session.execute(
            select(LLMCall.status, LLMCall.latency_ms).where(LLMCall.called_at >= since)
        )
    ]
    # Only the status key is read, never the brief text or citations.
    generation_status = Brief.content["generation_status"].astext
    briefs = list(
        session.scalars(select(generation_status).where(Brief.created_at >= since))
    )
    return calls, briefs


def build(
    session_factory: Callable[[], AbstractContextManager[Session]] | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if session_factory is None:
        return disabled("database_not_configured")
    since = (now or datetime.now(UTC)) - timedelta(days=WINDOW_DAYS)
    try:
        with session_factory() as session:
            calls, briefs = fetch_window(session, since)
    except SQLAlchemyError:
        return disabled("table_unavailable")
    return summarize(calls, briefs)

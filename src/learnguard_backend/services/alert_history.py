"""Open model alerts across weekly re-scores (BE-20).

Baseline predictions are scored at ``BASELINE_CUTOFF``. A later ``cutoff_day`` means the weekly
stream re-scored the student. For those students an alert is an open case until an advisor
handles it (contacted or closed intervention, disagreement, suppressing deferral); a lower score never closes it,
and a level above the one at handling time reopens it. Baseline students are not reported here,
so every caller behaves as before without weekly data.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select, tuple_
from sqlalchemy.orm import Session

from learnguard_backend.db.entities import (
    Intervention,
    MLPrediction,
    MLRiskTrajectory,
    PredictionAssessment,
    StudentDeferral,
)
from learnguard_backend.services.query_batches import batches

BASELINE_CUTOFF = 27
NEAR_MARGIN = 0.15  # same as person_work.NEAR_THRESHOLD_MARGIN
SUPPRESSING_DEFERRALS = ("already_supported", "not_needed")
# "planned" and "no_response" have not reached the student: the case stays open.
HANDLING_STATUSES = ("contacted", "closed")
STATE_ORDER = {"escalated": 0, "new": 1, "carried": 2, "below_threshold": 3}

Key = tuple[str, str, str]


@dataclass(frozen=True)
class Alert:
    """``state`` is None when nothing is open: never alerted, or handled."""

    state: str | None
    weeks_open: int
    level: int  # current: 0 below, 1 near, 2 at or above the threshold
    peak: int  # highest level since the baseline
    scored_at: datetime
    reopened_at: datetime | None = None  # latest run above the level at handling


def level_of(score: float | None, threshold: float | None) -> int | None:
    if score is None or threshold is None:
        return None
    return 2 if score >= threshold else 1 if score >= threshold - NEAR_MARGIN else 0


def as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _key(row: Any) -> Key:
    return (row.code_module, row.code_presentation, row.student_key)


def _rows(session: Session, model: Any, keys: list[Key]) -> list[Any]:
    found: list[Any] = []
    for batch in batches(keys):
        found.extend(session.scalars(select(model).where(tuple_(
            model.code_module, model.code_presentation, model.student_key).in_(batch))))
    return found


def alert_states(session: Session, student_keys: set[str]) -> dict[Key, Alert]:
    """One entry per enrolment whose current prediction comes from a weekly run."""
    predictions: list[MLPrediction] = []
    for batch in batches(student_keys):
        predictions.extend(session.scalars(select(MLPrediction).where(
            MLPrediction.student_key.in_(batch), MLPrediction.cutoff_day > BASELINE_CUTOFF)))
    if not predictions:
        return {}
    keys = [_key(row) for row in predictions]
    current_day = {_key(row): row.cutoff_day for row in predictions}
    history: dict[Key, list[MLRiskTrajectory]] = {}
    for row in _rows(session, MLRiskTrajectory, keys):
        # Backfilled rows past the current prediction are future weeks: never visible.
        if (BASELINE_CUTOFF <= row.cutoff_day <= current_day[_key(row)]
                and row.status == "scored"):
            history.setdefault(_key(row), []).append(row)

    # The latest handling of each enrolment: (time, level at that time or None if unrecorded).
    handled: dict[Key, tuple[datetime, int | None]] = {}

    def handle(key: Key, at: datetime, level: int | None) -> None:
        if key not in handled or as_utc(at) >= handled[key][0]:
            handled[key] = (as_utc(at), level)

    def scored_by(key: Key, at: datetime) -> MLRiskTrajectory | None:
        """The score the advisor saw at ``at``; the earliest one when all were written later."""
        past = sorted(history.get(key, []), key=lambda r: r.cutoff_day)
        known = [r for r in past if as_utc(r.scored_at) <= as_utc(at)] or past[:1]
        return known[-1] if known else None

    for contact in _rows(session, Intervention, keys):
        if contact.status not in HANDLING_STATUSES:
            continue
        # When it became handled, which can be long after the plan was recorded.
        at = (contact.status_changed_at if contact.status == "closed" else None) or (
            contact.contacted_at or contact.updated_at or contact.created_at)
        seen = scored_by(_key(contact), at)
        handle(_key(contact), at, level_of(seen.risk_score, seen.threshold) if seen else None)
    assessments = sorted(_rows(session, PredictionAssessment, keys), key=lambda r: r.assessment_id)
    standing: dict[Key, PredictionAssessment] = {}
    for opinion in assessments:  # a later "agree" withdraws a disagreement
        if opinion.verdict == "disagree":
            standing[_key(opinion)] = opinion
        else:
            standing.pop(_key(opinion), None)
    deferrals = [r for r in _rows(session, StudentDeferral, keys)
                 if r.reason_code in SUPPRESSING_DEFERRALS]
    for record in [*standing.values(), *deferrals]:
        handle(_key(record), record.created_at, level_of(record.risk_score, record.threshold))

    result: dict[Key, Alert] = {}
    for row in predictions:
        key = _key(row)
        past = sorted((r for r in history.get(key, []) if r.cutoff_day < row.cutoff_day),
                      key=lambda r: r.cutoff_day)
        levels = [(r.cutoff_day, level_of(r.risk_score, r.threshold) or 0) for r in past]
        current = level_of(row.risk_score, row.threshold) if row.status == "scored" else None
        level = current or 0
        alerted = [day for day, found in levels if found]
        state: str | None = None
        reopened_at: datetime | None = None
        closed = key in handled
        if closed:
            at, at_handling = handled[key]
            seen = scored_by(key, at)
            if at_handling is not None:
                since = [(r.scored_at, level_of(r.risk_score, r.threshold) or 0) for r in past
                         if seen is None or r.cutoff_day > seen.cutoff_day]
                since.append((row.scored_at, level))
                above = [as_utc(when) for when, found in since if found > at_handling]
                reopened_at = max(above, default=None)
                closed = reopened_at is None
        if closed:
            pass
        elif not alerted and key not in handled:
            state = "new" if level else None
        elif current == 0:
            state = "below_threshold"
        else:
            state = "escalated" if level > (levels[-1][1] if levels else 0) else "carried"
        weeks = (row.cutoff_day - alerted[0]) // 7 if alerted else 0
        result[key] = Alert(state, weeks, level, max([level, *(found for _, found in levels)]),
                            as_utc(row.scored_at), reopened_at)
    return result


def weekly_marker(session: Session, presentations: set[str]) -> str:
    """Changes when a weekly run or an advisor decision lands; empty with baseline data only."""
    if not presentations:
        return ""
    latest = session.scalar(select(func.max(MLPrediction.scored_at)).where(
        MLPrediction.code_presentation.in_(presentations),
        MLPrediction.cutoff_day > BASELINE_CUTOFF))
    if latest is None:
        return ""
    newest = [session.scalar(select(func.max(column))) for column in (
        Intervention.intervention_id, PredictionAssessment.assessment_id, StudentDeferral.deferral_id)]
    return f"{latest.isoformat()}|{newest}"

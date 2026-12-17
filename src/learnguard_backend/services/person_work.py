"""Person-level rollups for advisor work lists (PROD-01b).

One person can have several module enrolments. Advisors see one row per person:
the worst module level, ``k/n`` flagged modules and the module list. Model scores
never leave this module; only the level labels the work list already uses.
"""

from collections.abc import Iterable
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from learnguard_backend.db.entities import (
    AdvisorAssignment,
    Intervention,
    MLPrediction,
    StudentPerson,
)
from learnguard_backend.services.query_batches import QUERY_BATCH_SIZE, batches

# Same bands as the frontend risk bar (src/components/ui/RiskBar.tsx).
NEAR_THRESHOLD_MARGIN = 0.15
LEVEL_BY_BAND = {
    "at_or_above_threshold": "Cao",
    "near_threshold": "Trung bình",
    "below_threshold": "Thấp",
    "unknown": "Cần xem xét thủ công",
}
# Lower rank = worse. Used to pick a person's worst module.
LEVEL_RANK = {"Cao": 0, "Trung bình": 1, "Cần xem xét thủ công": 2, "Thấp": 3}
CONTACT_STATUSES = ("not_contacted", "planned", "contacted", "no_response", "closed")


def risk_band(score: float | None, threshold: float | None) -> str:
    if score is None or threshold is None:
        return "unknown"
    if score >= threshold:
        return "at_or_above_threshold"
    return "near_threshold" if score >= threshold - NEAR_THRESHOLD_MARGIN else "below_threshold"


def module_entry(
    code_module: str, code_presentation: str, student_key: str,
    status: str | None, risk_score: float | None, threshold: float | None,
) -> dict[str, Any]:
    """One module of a person. ``flagged`` means scored and at or near the threshold."""
    scored = status == "scored"
    band = risk_band(risk_score, threshold) if scored else "unknown"
    return {
        "code_module": code_module,
        "code_presentation": code_presentation,
        "student_key": student_key,
        "level": LEVEL_BY_BAND[band],
        "flagged": scored and band in ("at_or_above_threshold", "near_threshold"),
    }


def worst_level(levels: Iterable[str]) -> str:
    return min(levels, key=lambda level: LEVEL_RANK[level])


def summarize_modules(modules: list[dict[str, Any]]) -> tuple[str, int, int]:
    """(worst level, flagged module count, module count)."""
    level = worst_level(module["level"] for module in modules)
    return level, sum(module["flagged"] for module in modules), len(modules)


def load_modules(
    session: Session,
    *,
    advisor_id: int | None = None,
    person_key: str | None = None,
    person_keys: set[str] | None = None,
    code_module: str | None = None,
    code_presentation: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Module rows grouped by person, in a fixed number of queries.

    With ``advisor_id`` the rows come from that advisor's assignments (one row per
    assigned module, even without a prediction). Without it, rows come from the
    predictions of the requested persons. Students without a person mapping are
    not returned by either mode.
    """
    if person_keys is not None and not person_keys:
        return {}
    if person_keys is not None and len(person_keys) > QUERY_BATCH_SIZE:
        result: dict[str, list[dict[str, Any]]] = {}
        for batch in batches(person_keys):
            result.update(load_modules(session, advisor_id=advisor_id, person_key=person_key,
                                       person_keys=set(batch), code_module=code_module,
                                       code_presentation=code_presentation))
        return result
    if advisor_id is not None:
        conditions = [AdvisorAssignment.advisor_id == advisor_id]
        if code_module is not None:
            conditions.append(AdvisorAssignment.code_module == code_module)
        if code_presentation is not None:
            conditions.append(AdvisorAssignment.code_presentation == code_presentation)
        if person_key is not None:
            conditions.append(StudentPerson.person_key == person_key)
        if person_keys is not None:
            conditions.append(StudentPerson.person_key.in_(person_keys))
        rows = session.execute(
            select(
                AdvisorAssignment.code_module, AdvisorAssignment.code_presentation,
                AdvisorAssignment.student_key, StudentPerson.person_key,
                MLPrediction.status, MLPrediction.risk_score, MLPrediction.threshold,
            )
            .join(StudentPerson, StudentPerson.student_key == AdvisorAssignment.student_key)
            .outerjoin(MLPrediction, and_(
                MLPrediction.code_module == AdvisorAssignment.code_module,
                MLPrediction.code_presentation == AdvisorAssignment.code_presentation,
                MLPrediction.student_key == AdvisorAssignment.student_key,
            ))
            .where(*conditions)
            .order_by(AdvisorAssignment.code_module, AdvisorAssignment.code_presentation,
                      AdvisorAssignment.student_key)
        ).all()
    else:
        conditions = []
        if code_module is not None:
            conditions.append(MLPrediction.code_module == code_module)
        if code_presentation is not None:
            conditions.append(MLPrediction.code_presentation == code_presentation)
        if person_key is not None:
            conditions.append(StudentPerson.person_key == person_key)
        if person_keys is not None:
            conditions.append(StudentPerson.person_key.in_(person_keys))
        rows = session.execute(
            select(
                MLPrediction.code_module, MLPrediction.code_presentation,
                MLPrediction.student_key, StudentPerson.person_key,
                MLPrediction.status, MLPrediction.risk_score, MLPrediction.threshold,
            )
            .join(StudentPerson, StudentPerson.student_key == MLPrediction.student_key)
            .where(*conditions)
            .order_by(MLPrediction.code_module, MLPrediction.code_presentation,
                      MLPrediction.student_key)
        ).all()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row.person_key, []).append(module_entry(
            row.code_module, row.code_presentation, row.student_key,
            row.status, row.risk_score, row.threshold,
        ))
    return grouped


def _iso(value: datetime) -> str:
    # SQLite (tests) drops the timezone; stored values are always UTC.
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


def contact_states(
    session: Session, student_person: dict[str, str]
) -> dict[str, tuple[str, str | None, date | None]]:
    """Per person: (status, last contact ISO time, earliest open follow-up date).

    The status is the latest intervention of any advisor on any of the person's
    modules. A person with no intervention is ``not_contacted``.
    """
    if not student_person:
        return {}
    records: dict[str, list[tuple[Any, ...]]] = {}
    for batch in batches(student_person):
        for row in session.execute(select(
            Intervention.student_key, Intervention.intervention_id, Intervention.created_at,
            Intervention.status, Intervention.contacted_at, Intervention.follow_up_date,
        ).where(Intervention.student_key.in_(batch))):
            records.setdefault(student_person[row.student_key], []).append(
                (row.created_at, row.intervention_id, row.status, row.contacted_at, row.follow_up_date)
            )
    states: dict[str, tuple[str, str | None, date | None]] = {}
    for person, rows in records.items():
        latest = max(rows, key=lambda item: (item[0], item[1]))
        contacted = [item[3] for item in rows if item[3] is not None]
        follow_ups = [item[4] for item in rows if item[4] is not None and item[2] != "closed"]
        states[person] = (
            latest[2],
            _iso(max(contacted)) if contacted else None,
            min(follow_ups) if follow_ups else None,
        )
    return states


def build_people(
    session: Session, modules_by_person: dict[str, list[dict[str, Any]]], today: date
) -> list[dict[str, Any]]:
    """Person rows with level, module counts, contact status and follow-up date."""
    student_person = {
        module["student_key"]: person
        for person, modules in modules_by_person.items() for module in modules
    }
    states = contact_states(session, student_person)
    people = []
    for person, modules in modules_by_person.items():
        level, flagged, total = summarize_modules(modules)
        status, last_contact, follow_up = states.get(person, ("not_contacted", None, None))
        people.append({
            "person_key": person,
            "modules": modules,
            "level": level,
            "flagged_modules": flagged,
            "total_modules": total,
            "status": status,
            "last_contact": last_contact,
            "follow_up_date": follow_up.isoformat() if follow_up else None,
            "due_follow_up": follow_up is not None and follow_up <= today,
        })
    return people


def person_of_students(session: Session, student_keys: set[str]) -> dict[str, str]:
    """student_key -> person_key for the students that have a person mapping."""
    if not student_keys:
        return {}
    if len(student_keys) > QUERY_BATCH_SIZE:
        result: dict[str, str] = {}
        for batch in batches(student_keys):
            result.update(person_of_students(session, set(batch)))
        return result
    return dict(session.execute(select(StudentPerson.student_key, StudentPerson.person_key).where(
        StudentPerson.student_key.in_(student_keys))).all())

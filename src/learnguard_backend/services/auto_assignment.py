"""Assign and reconcile profiles by person, respecting the advisor cap."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from sqlalchemy import Table, and_, case, exists, func, insert, literal, or_, select, text, update
from sqlalchemy.orm import Session, aliased

from learnguard_backend.db.entities import (
    AdvisorAssignment,
    AssignmentSettings,
    AuditLog,
    Intervention,
    MLPrediction,
    StudentPerson,
    User,
)
from learnguard_backend.services.student_keys import person_key, pseudonymous_key


def lock_assignments(session: Session) -> None:
    if session.get_bind().dialect.name == "postgresql":
        session.execute(text("SELECT pg_advisory_xact_lock(1952805481)"))


def fill_person_mapping(session: Session, data_dir: str) -> None:
    if not data_dir:
        return
    path = Path(data_dir) / "studentInfo.csv"
    if not path.is_file():
        return
    lock_assignments(session)
    known = dict(session.execute(select(StudentPerson.student_key, StudentPerson.person_key)).all())
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                student = int(row["id_student"])
            except (ValueError, TypeError):
                raise ValueError("Invalid studentInfo.csv student identifier") from None
            key = pseudonymous_key(row["code_module"], row["code_presentation"], student)
            person = person_key(student)
            if key in known and known[key] != person:
                raise ValueError("Conflicting student pseudonym mapping")
            if key not in known:
                session.add(StudentPerson(student_key=key, person_key=person))
                known[key] = person


def person_groups(session: Session):
    mapping = dict(session.execute(select(StudentPerson.student_key, StudentPerson.person_key)).all())
    groups = defaultdict(list)
    predictions = session.execute(select(
        MLPrediction.code_module, MLPrediction.code_presentation, MLPrediction.student_key
    )).all()
    assignments = session.execute(select(
        AdvisorAssignment.code_module, AdvisorAssignment.code_presentation,
        AdvisorAssignment.student_key,
    )).all()
    for module, presentation, student in sorted(set(predictions) | set(assignments)):
        groups[("person", mapping[student]) if student in mapping else ("student", student)].append(
            (module, presentation, student))
    return groups


def max_students(session: Session) -> int:
    setting = session.get(AssignmentSettings, 1)
    return setting.max_students_per_advisor if setting else 300


def enrolled_groups(session: Session, current_presentation: str):
    """Person groups with an enrolment in the current presentation."""
    return {person: keys for person, keys in person_groups(session).items()
            if any(presentation == current_presentation for _, presentation, _ in keys)}


def unassigned_count(session: Session, current_presentation: str) -> int:
    sp_aa = aliased(StudentPerson)
    group_id = case(
        (StudentPerson.person_key.is_not(None), literal("p:").concat(StudentPerson.person_key)),
        else_=literal("s:").concat(MLPrediction.student_key),
    )
    is_unassigned = or_(
        and_(
            StudentPerson.person_key.is_not(None),
            ~exists(
                select(1)
                .select_from(AdvisorAssignment)
                .join(sp_aa, sp_aa.student_key == AdvisorAssignment.student_key)
                .where(sp_aa.person_key == StudentPerson.person_key)
            ),
        ),
        and_(
            StudentPerson.person_key.is_(None),
            ~exists(
                select(1)
                .select_from(AdvisorAssignment)
                .where(AdvisorAssignment.student_key == MLPrediction.student_key)
            ),
        ),
    )
    return session.scalar(
        select(func.count(func.distinct(group_id)))
        .select_from(MLPrediction)
        .outerjoin(StudentPerson, StudentPerson.student_key == MLPrediction.student_key)
        .where(MLPrediction.code_presentation == current_presentation, is_unassigned)
    ) or 0


def _needs_assignment_work(session: Session, current_presentation: str) -> bool:
    """Fast SQL check whether any enrolled group has an unassigned key or split owners."""
    missing_current = session.scalar(
        select(1)
        .select_from(MLPrediction)
        .where(
            MLPrediction.code_presentation == current_presentation,
            ~exists(
                select(1)
                .select_from(AdvisorAssignment)
                .where(
                    AdvisorAssignment.code_module == MLPrediction.code_module,
                    AdvisorAssignment.code_presentation == MLPrediction.code_presentation,
                    AdvisorAssignment.student_key == MLPrediction.student_key,
                )
            ),
        )
        .limit(1)
    )
    if missing_current is not None:
        return True

    sp_cur = aliased(StudentPerson)
    missing_other_for_enrolled_person = session.scalar(
        select(1)
        .select_from(MLPrediction)
        .join(StudentPerson, StudentPerson.student_key == MLPrediction.student_key)
        .where(
            MLPrediction.code_presentation != current_presentation,
            ~exists(
                select(1)
                .select_from(AdvisorAssignment)
                .where(
                    AdvisorAssignment.code_module == MLPrediction.code_module,
                    AdvisorAssignment.code_presentation == MLPrediction.code_presentation,
                    AdvisorAssignment.student_key == MLPrediction.student_key,
                )
            ),
            or_(
                exists(
                    select(1)
                    .select_from(MLPrediction.__table__.alias("mp_cur"))
                    .join(sp_cur, sp_cur.student_key == text("mp_cur.student_key"))
                    .where(
                        text("mp_cur.code_presentation = :pres"),
                        sp_cur.person_key == StudentPerson.person_key,
                    )
                ),
                exists(
                    select(1)
                    .select_from(AdvisorAssignment)
                    .join(sp_cur, sp_cur.student_key == AdvisorAssignment.student_key)
                    .where(
                        AdvisorAssignment.code_presentation == current_presentation,
                        sp_cur.person_key == StudentPerson.person_key,
                    )
                ),
            ),
        )
        .params(pres=current_presentation)
        .limit(1)
    )
    if missing_other_for_enrolled_person is not None:
        return True

    aa_other = aliased(AdvisorAssignment)
    sp_other = aliased(StudentPerson)
    split_person = session.scalar(
        select(1)
        .select_from(AdvisorAssignment)
        .join(StudentPerson, StudentPerson.student_key == AdvisorAssignment.student_key)
        .join(sp_other, sp_other.person_key == StudentPerson.person_key)
        .join(aa_other, aa_other.student_key == sp_other.student_key)
        .where(
            AdvisorAssignment.advisor_id != aa_other.advisor_id,
            or_(
                AdvisorAssignment.code_presentation == current_presentation,
                aa_other.code_presentation == current_presentation,
            ),
        )
        .limit(1)
    )
    if split_person is not None:
        return True

    split_student = session.scalar(
        select(1)
        .select_from(AdvisorAssignment)
        .join(aa_other, aa_other.student_key == AdvisorAssignment.student_key)
        .where(
            AdvisorAssignment.advisor_id != aa_other.advisor_id,
            ~exists(select(1).select_from(StudentPerson).where(StudentPerson.student_key == AdvisorAssignment.student_key)),
            or_(
                AdvisorAssignment.code_presentation == current_presentation,
                aa_other.code_presentation == current_presentation,
            ),
        )
        .limit(1)
    )
    return split_student is not None


def assign_unassigned(session: Session, current_presentation: str) -> int:
    """Assign the people enrolled in the current presentation to one advisor each.

    Past-only people are skipped: their existing assignments stay as they are and
    do not count against an advisor's cap.
    """
    lock_assignments(session)
    if not _needs_assignment_work(session, current_presentation):
        return 0
    advisors = list(session.scalars(select(User.user_id).where(
        User.role == "advisor", User.active.is_(True)).order_by(User.user_id)))
    groups = enrolled_groups(session, current_presentation)
    assignments = {(a.code_module, a.code_presentation, a.student_key): a
                   for a in session.scalars(select(AdvisorAssignment))}
    owners = {}
    loads = Counter({advisor: 0 for advisor in advisors})
    for person, keys in groups.items():
        counts = Counter(assignments[k].advisor_id for k in keys if k in assignments)
        if counts:
            existing_owner = min(counts, key=lambda advisor: (-counts[advisor], advisor))
            owners[person] = existing_owner
            if existing_owner in loads:
                loads[existing_owner] += 1
    created = 0
    cap = max_students(session)
    for person, keys in groups.items():
        owner = owners.get(person)
        if owner is None:
            eligible = [advisor for advisor in advisors if loads[advisor] < cap]
            if not eligible:
                continue
            owner = min(eligible, key=lambda advisor: (loads[advisor], advisor))
            loads[owner] += 1
        for module, presentation, student in keys:
            key = (module, presentation, student)
            row = assignments.get(key)
            previous = row.advisor_id if row else None
            if previous == owner:
                continue
            now = datetime.now(timezone.utc)
            if row is None:
                session.add(AdvisorAssignment(code_module=module, code_presentation=presentation,
                    student_key=student, advisor_id=owner, assigned_by=owner, assigned_at=now))
                created += 1
            else:
                row.advisor_id, row.assigned_by, row.assigned_at = owner, owner, now
                session.execute(update(Intervention).where(
                    Intervention.code_module == module, Intervention.code_presentation == presentation,
                    Intervention.student_key == student, Intervention.status != "closed"
                ).values(owner_id=owner))
            session.execute(insert(cast(Table, AuditLog.__table__)).inline().values(
                user_id=None, action="assignment_auto", entity="assignment", entity_id=student,
                payload={"code_module": module, "code_presentation": presentation,
                         "advisor_id": owner, "previous_advisor_id": previous}))
    return created

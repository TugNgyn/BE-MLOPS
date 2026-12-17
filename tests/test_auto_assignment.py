"""Automatic assignment is deterministic and leaves existing choices alone."""

from sqlalchemy import select
from test_advisor_workflow import ADVISOR, K1, K2, OTHER, WorkflowCase

from learnguard_backend.db.entities import (
    AdvisorAssignment,
    AssignmentSettings,
    AuditLog,
    MLPrediction,
    StudentPerson,
    User,
)
from learnguard_backend.services.auto_assignment import (
    assign_unassigned,
    unassigned_count,
)


class AutoAssignmentTests(WorkflowCase):
    def test_ties_and_no_active_advisors(self):
        with self.factory.begin() as session:
            session.get(User, ADVISOR).active = False
            session.get(User, OTHER).active = False
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 0)
            session.get(User, ADVISOR).active = True
            session.get(User, OTHER).active = True
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 2)
        with self.factory() as session:
            self.assertEqual(session.get(AdvisorAssignment, K1).advisor_id, ADVISOR)
            self.assertEqual(session.get(AdvisorAssignment, K2).advisor_id, OTHER)

    def test_application_startup_and_disable(self):
        with self.client(ADVISOR, "advisor", auto_assignment_enabled=False), self.factory() as session:
            self.assertEqual(list(session.scalars(select(AdvisorAssignment))), [])
        with self.client(ADVISOR, "advisor"), self.factory() as session:
            self.assertEqual(len(list(session.scalars(select(AdvisorAssignment)))), 2)

    def test_balanced_audited_and_idempotent(self):
        self.assign(K1, advisor_id=OTHER)
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 1)
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 0)
            assignments = {(a.code_module, a.code_presentation, a.student_key): a.advisor_id
                           for a in session.scalars(select(AdvisorAssignment))}
            self.assertEqual(assignments, {K1: OTHER, K2: ADVISOR})
            audits = list(session.scalars(select(AuditLog).where(
                AuditLog.action == "assignment_auto")))
            self.assertEqual(len(audits), 1)

    def test_only_current_presentation_people_are_assigned(self):
        returning_past = ("BBB", "2014B", "3333333333333333")
        returning_now = ("BBB", "2014J", "4444444444444444")
        with self.factory.begin() as session:
            for key in (returning_past, returning_now):
                _add_prediction(session, key)
                session.add(StudentPerson(student_key=key[2], person_key="p" * 16))
        # A past-only assignment already exists: it stays and uses no capacity.
        self.assertEqual(self.assign(K1, advisor_id=ADVISOR).status_code, 200)
        with self.factory.begin() as session:
            session.add(AssignmentSettings(id=1, max_students_per_advisor=1))
        with self.factory.begin() as session:
            self.assertEqual(unassigned_count(session, "2014J"), 1)
            self.assertEqual(assign_unassigned(session, "2014J"), 2)
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, "2014J"), 0)
            self.assertEqual(unassigned_count(session, "2014J"), 0)
            assignments = {(a.code_module, a.code_presentation, a.student_key): a.advisor_id
                           for a in session.scalars(select(AdvisorAssignment))}
        # K2 (past only) is untouched; the returning person has one advisor.
        self.assertEqual(assignments, {K1: ADVISOR, returning_past: ADVISOR, returning_now: ADVISOR})

    def test_startup_uses_the_default_current_presentation(self):
        with self.client(ADVISOR, "advisor", current_presentation="2014J"), self.factory() as session:
            self.assertEqual(list(session.scalars(select(AdvisorAssignment))), [])


def _add_prediction(session, key):
    original = session.get(MLPrediction, K1)
    columns = {column.key: getattr(original, column.key) for column in MLPrediction.__table__.columns}
    session.add(MLPrediction(**{**columns, "code_module": key[0], "code_presentation": key[1],
                                "student_key": key[2]}))

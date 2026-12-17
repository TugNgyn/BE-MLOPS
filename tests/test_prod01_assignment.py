import tempfile
from pathlib import Path

from sqlalchemy import select
from test_advisor_workflow import ADVISOR, K1, K2, OTHER, WorkflowCase

from learnguard_backend.db.entities import AdvisorAssignment, StudentPerson, User
from learnguard_backend.services.auto_assignment import assign_unassigned
from learnguard_backend.services.student_keys import person_key, pseudonymous_key


class PersonAssignmentTests(WorkflowCase):
    def test_group_and_settings(self):
        with self.factory.begin() as session:
            session.add_all([StudentPerson(student_key=K1[2], person_key="a" * 16),
                             StudentPerson(student_key=K2[2], person_key="a" * 16)])
        response = self.admin.put("/admin/assignment-settings", json={"max_students_per_advisor": 1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.advisor.get("/admin/assignment-settings").status_code, 403)
        self.assertEqual(self.admin.put("/admin/assignment-settings", json={"max_students_per_advisor": 0}).status_code, 422)
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 2)
            self.assertEqual({x.advisor_id for x in session.scalars(select(AdvisorAssignment))}, {ADVISOR})
        self.assertEqual(self.assign(K1, OTHER).status_code, 200)
        with self.factory() as session:
            self.assertEqual({x.advisor_id for x in session.scalars(select(AdvisorAssignment))}, {OTHER})

    def test_consolidation_is_audited_and_idempotent(self):
        with self.factory.begin() as session:
            session.add_all([StudentPerson(student_key=K1[2], person_key="b" * 16),
                             StudentPerson(student_key=K2[2], person_key="b" * 16)])
        # Simulate assignments created before the person mapping was available.
        with self.factory.begin() as session:
            from datetime import datetime, timezone
            for key, advisor in ((K1, OTHER), (K2, ADVISOR)):
                session.add(AdvisorAssignment(code_module=key[0], code_presentation=key[1],
                    student_key=key[2], advisor_id=advisor, assigned_by=advisor,
                    assigned_at=datetime.now(timezone.utc)))
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 0)
            self.assertEqual({a.advisor_id for a in session.scalars(select(AdvisorAssignment))}, {ADVISOR})
        self.assertEqual(self.audits("assignment_auto"), 1)
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 0)
        self.assertEqual(self.audits("assignment_auto"), 1)

    def test_mapping_filled_at_startup_even_if_auto_assignment_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "studentInfo.csv").write_text(
                "code_module,code_presentation,id_student\nAAA,2013B,12345\nBBB,2014B,12345\n")
            for _ in range(2):
                with self.client(ADVISOR, "advisor", auto_assignment_enabled=False,
                                 oulad_data_dir=directory):
                    pass
            with self.factory() as session:
                rows = list(session.scalars(select(StudentPerson)))
                self.assertEqual(len(rows), 2)
                self.assertEqual({r.person_key for r in rows}, {person_key(12345)})
                self.assertEqual({r.student_key for r in rows}, {
                    pseudonymous_key("AAA", "2013B", 12345),
                    pseudonymous_key("BBB", "2014B", 12345)})

    def test_cap_counts_people_and_reports_unassigned(self):
        with self.factory.begin() as session:
            session.get(User, OTHER).active = False
        self.admin.put("/admin/assignment-settings", json={"max_students_per_advisor": 1})
        with self.factory.begin() as session:
            self.assertEqual(assign_unassigned(session, K1[1]), 1)
        self.assertEqual(self.admin.get("/admin/assignment-settings").json(),
                         {"max_students_per_advisor": 1, "unassigned_count": 1})

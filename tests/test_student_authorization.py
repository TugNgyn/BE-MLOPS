"""HTTP authorization across student paths, object IDs, and aggregate endpoints."""

from tempfile import TemporaryDirectory
from unittest.mock import patch

from sqlalchemy import select
from test_advisor_workflow import (
    ADMIN,
    ADVISOR,
    K1,
    K2,
    OTHER,
    PATH1,
    PATH2,
    WorkflowCase,
    _today,
)

from learnguard_backend.db.entities import AuditLog, MLPrediction

PROFILE = dict(zip(("code_module", "code_presentation", "student_key"), K1, strict=True))


class StudentAuthorizationTests(WorkflowCase):
    def assert_forbidden(self, response):
        self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual(response.json()["detail"]["code"], "FORBIDDEN")

    def test_profile_routes_for_assigned_advisor_admin_and_denied_roles(self):
        self.assertEqual(self.assign().status_code, 200)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        advisor = self.client(ADVISOR, "advisor", oulad_data_dir=temp.name)
        admin = self.client(ADMIN, "admin", oulad_data_dir=temp.name)
        intervention = {"channel": "email", "status": "planned", "note": "private text"}
        intervention_id = self.advisor.post(PATH1 + "/interventions", json=intervention).json()[
            "intervention_id"
        ]
        cases = [
            ("GET", "", None, 200),
            ("GET", "/activity", None, 200),
            ("GET", "/trajectory", None, 200),
            ("GET", "/brief", None, 200),
            ("GET", "/interventions", None, 200),
            ("POST", "/interventions", intervention, 201),
            ("PUT", f"/interventions/{intervention_id}", {"note": "edited"}, 200),
            ("GET", "/assessments", None, 200),
            ("POST", "/assessments", {"verdict": "agree"}, 201),
            ("GET", "/deferrals", None, 200),
            ("POST", "/deferrals", {"reason_code": "overloaded"}, 201),
            ("GET", "/manual-flags", None, 200),
            # The model already flags this student.
            ("POST", "/manual-flags", None, 409),
            ("GET", "/rescores", None, 200),
            ("POST", "/rescore", None, 200),
            ("POST", "/rescore/example/confirm", None, 200),
        ]
        with (
            patch("learnguard_backend.api.app.resolve_student_id", return_value=1) as resolve,
            patch("learnguard_backend.api.app.build_student_activity", return_value={
                "cutoff_day": 27, "weeks": [],
            }),
            patch("learnguard_backend.api.app.RescoringService.preview", return_value={}) as preview,
            patch("learnguard_backend.api.app.RescoringService.confirm", return_value={}) as confirm,
        ):
            for method, suffix, body, expected in cases:
                with self.subTest(method=method, suffix=suffix):
                    response = advisor.request(method, PATH1 + suffix, json=body)
                    self.assertEqual(response.status_code, 403 if suffix.startswith("/rescore") else expected, response.text)
                    response = admin.request(method, PATH1 + suffix, json=body)
                    self.assertEqual(response.status_code, expected, response.text)
                    unknown = "/predictions/BBB/2014B/ffffffffffffffff" + suffix
                    denied = self.advisor.request(method, PATH2 + suffix, json=body)
                    self.assert_forbidden(denied)
                    self.assertEqual(
                        denied.json(), self.advisor.request(method, unknown, json=body).json()
                    )
                    self.assert_forbidden(self.other.request(method, PATH1 + suffix, json=body))
                    self.assert_forbidden(self.manager.request(method, PATH1 + suffix, json=body))
            self.assertEqual(resolve.call_count, 2)
            self.assertEqual(preview.call_count, 1)
            self.assertEqual(confirm.call_count, 1)

    def test_profile_views_and_denials_are_audited(self):
        self.assign()
        for _ in range(2):
            self.assertEqual(self.advisor.get(PATH1).status_code, 200)
        self.assert_forbidden(self.advisor.get(PATH2))
        with self.factory() as session:
            views = session.scalars(select(AuditLog).where(AuditLog.action == "prediction_detail")).all()
            self.assertEqual(len(views), 2)
            for view in views:
                self.assertEqual((view.user_id, view.entity_id), (ADVISOR, K1[2]))
                self.assertEqual(view.payload["code_module"], K1[0])
                self.assertEqual(view.payload["code_presentation"], K1[1])
                self.assertIsNotNone(view.at)
            denial = session.scalars(select(AuditLog).where(
                AuditLog.action == "authorization_denied"
            )).one()
            self.assertEqual(denial.user_id, ADVISOR)
            self.assertNotIn(K2[2], str(denial.payload))

    def test_collections_use_current_assignment_before_counts_and_pagination(self):
        self.assign()
        self.assign(K2, advisor_id=OTHER)
        self.advisor.post(PATH1 + "/interventions", json={
            "channel": "email", "status": "planned", "follow_up_date": str(_today()),
        })
        with self.factory.begin() as session:
            original = session.get(MLPrediction, K1)
            columns = {column.key: getattr(original, column.key)
                       for column in MLPrediction.__table__.columns}
            session.add(MLPrediction(**{**columns, "code_presentation": "2014J"}))

        for path in (
            "/assignments", "/predictions", "/predictions?assigned=me", "/predictions/stats",
            f"/predictions/by-student/{K1[2]}", "/priority-list", "/follow-ups",
            "/predictions/export.csv", "/briefs/chat/quick-prompts",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.admin.get(path).status_code, 200)
                self.assertEqual(self.advisor.get(path).status_code, 200)
                self.assert_forbidden(self.manager.get(path))

        self.assertEqual(self.advisor.get("/predictions?limit=1").json()["total"], 1)
        self.assertEqual(self.advisor.get("/predictions/stats").json()["flagged_total"], 1)
        self.assertEqual(self.admin.get("/predictions").json()["total"], 3)
        by_student = f"/predictions/by-student/{K1[2]}"
        self.assertEqual(self.advisor.get(by_student).json()["total"], 1)
        self.assertEqual(self.admin.get(by_student).json()["total"], 2)
        self.assert_forbidden(self.other.get(by_student))
        self.assertNotIn(K2[2], self.advisor.get("/predictions/export.csv").text)
        self.assertEqual(self.advisor.get("/assignments", params={
            "student_key": K2[2], "advisor_id": OTHER,
        }).json()["total"], 0)

        self.assign(advisor_id=OTHER)
        self.assertEqual(self.advisor.get("/follow-ups").json()["total"], 0)
        priority = self.advisor.get("/priority-list").json()
        self.assertEqual((priority["items"], priority["needs_review"]["items"]), ([], []))
        self.assert_forbidden(self.advisor.get(by_student))
        self.assertEqual(self.other.get(by_student).json()["total"], 1)

    def test_brief_and_chat_objects_lose_access_after_reassignment(self):
        self.assign()
        generate = "/briefs/generate"
        sessions = "/briefs/chat/sessions"
        for path in (generate, sessions):
            self.assert_forbidden(self.other.post(path, json=PROFILE))
            self.assert_forbidden(self.manager.post(path, json=PROFILE))
        for client in (self.advisor, self.admin):
            brief = client.post(generate, json=PROFILE)
            self.assertEqual(brief.status_code, 200, brief.text)
            chat = client.post(sessions, json=PROFILE)
            self.assertEqual(chat.status_code, 200, chat.text)
            if client is self.advisor:
                advisor_session = chat.json()["session_id"]
            else:
                admin_session = chat.json()["session_id"]

        brief_url = f"/briefs/{brief.json()['brief_id']}"
        for client, session_id in ((self.advisor, advisor_session), (self.admin, admin_session)):
            url = f"{sessions}/{session_id}"
            self.assertEqual(client.get(url).status_code, 200)
            self.assertEqual(client.get(url + "/messages").status_code, 200)
            self.assertEqual(client.post(url + "/messages", json={"content": "Summary?"}).status_code, 200)
            self.assertEqual(client.post(url + "/finalize-brief").status_code, 200)
            self.assertEqual(client.get(brief_url).status_code, 200)
            self.assertEqual(client.put(brief_url, json={"summary": "Reviewed"}).status_code, 200)
            self.assertEqual(client.post(brief_url + "/decision", json={
                "decision": "accepted",
            }).status_code, 200)

        self.assign(advisor_id=OTHER)
        advisor_url = f"{sessions}/{advisor_session}"
        for method, path, body in (
            ("GET", brief_url, None),
            ("PUT", brief_url, {"summary": "Edited"}),
            ("POST", brief_url + "/decision", {"decision": "accepted"}),
            ("GET", advisor_url, None),
            ("GET", advisor_url + "/messages", None),
            ("POST", advisor_url + "/messages", {"content": "Summary?"}),
            ("POST", advisor_url + "/finalize-brief", {}),
        ):
            for client in (self.advisor, self.manager):
                self.assert_forbidden(client.request(method, path, json=body))
        self.assertEqual(self.other.get(brief_url).status_code, 200)
        self.assert_forbidden(self.other.get(advisor_url))
        self.assert_forbidden(self.advisor.get("/briefs/9223372036854775808"))
        self.assert_forbidden(self.advisor.get("/briefs/9999"))

    def test_past_term_profiles_are_closed_to_advisors_only(self):
        self.assign()
        brief = self.advisor.post("/briefs/generate", json=PROFILE).json()
        session_id = self.advisor.post("/briefs/chat/sessions", json=PROFILE).json()["session_id"]
        # The term moves on: the same assignment now belongs to a past presentation.
        advisor = self.client(ADVISOR, "advisor", current_presentation="2014J",
                              auto_assignment_enabled=False)
        admin = self.client(ADMIN, "admin", current_presentation="2014J")
        unknown = "/predictions/BBB/2014J/ffffffffffffffff"
        for suffix in ("", "/activity", "/trajectory", "/brief", "/interventions", "/assessments"):
            with self.subTest(suffix=suffix):
                denied = advisor.get(PATH1 + suffix)
                self.assert_forbidden(denied)
                self.assertEqual(denied.json(), advisor.get(unknown + suffix).json())
        for suffix in ("", "/brief", "/interventions", "/assessments"):
            self.assertEqual(admin.get(PATH1 + suffix).status_code, 200)
        self.assert_forbidden(advisor.get(f"/predictions/by-student/{K1[2]}"))
        self.assertEqual(admin.get(f"/predictions/by-student/{K1[2]}").json()["total"], 1)
        for path in ("/briefs/generate", "/briefs/chat/sessions"):
            self.assert_forbidden(advisor.post(path, json=PROFILE))
        chat = f"/briefs/chat/sessions/{session_id}"
        for method, path, body in (
            ("GET", f"/briefs/{brief['brief_id']}", None),
            ("PUT", f"/briefs/{brief['brief_id']}", {"summary": "Edited"}),
            ("GET", chat, None),
            ("GET", chat + "/messages", None),
            ("POST", chat + "/messages", {"content": "Summary?"}),
            ("POST", chat + "/finalize-brief", {}),
        ):
            with self.subTest(method=method, path=path):
                self.assert_forbidden(advisor.request(method, path, json=body))
        self.assertEqual(admin.get(f"/briefs/{brief['brief_id']}").status_code, 200)

    def test_by_student_lists_only_the_current_term_for_advisors(self):
        self.assign()
        with self.factory.begin() as session:
            original = session.get(MLPrediction, K1)
            columns = {column.key: getattr(original, column.key)
                       for column in MLPrediction.__table__.columns}
            session.add(MLPrediction(**{**columns, "code_presentation": "2014J"}))
        self.assign((K1[0], "2014J", K1[2]))
        path = f"/predictions/by-student/{K1[2]}"
        items = self.advisor.get(path).json()["items"]
        self.assertEqual([item["code_presentation"] for item in items], [K1[1]])
        self.assertEqual(self.admin.get(path).json()["total"], 2)

    def test_manager_sees_suppressed_coverage(self):
        self.assign()
        self.advisor.post(PATH1 + "/interventions", json={
            "channel": "email", "status": "planned", "note": "private text",
        })
        admin = self.admin.get("/coverage/summary")
        manager = self.manager.get("/coverage/summary")
        self.assertEqual(admin.status_code, 200)
        self.assertEqual(manager.status_code, 200)
        self.assertTrue(manager.json()["totals"]["suppressed"])
        self.assertIsNone(manager.json()["totals"]["students"])
        self.assert_forbidden(self.advisor.get("/coverage/summary"))
        self.assertEqual(self.manager.get("/coverage/summary", params={"code_module": "BBB"}).status_code, 200)

    def test_admin_only_endpoints(self):
        course = {"code_module": K1[0], "code_presentation": K1[1]}
        assignment = {"advisor_id": ADVISOR, "students": [PROFILE]}
        for method, path, body, admin_status in (
            ("GET", "/assignments/advisors", None, 200),
            ("PUT", "/assignments", assignment, 200),
            ("POST", "/assignments/remove", {"students": [PROFILE]}, 200),
            ("GET", "/feedback/summary", None, 200),
            ("GET", "/feedback/export.csv", None, 200),
            ("GET", "/assessments/export.csv", None, 200),
            ("GET", "/feedback/ml-export", None, 200),
            ("POST", "/outcomes/replay", course, 503),
            ("GET", "/monitoring/status", None, 200),
            ("GET", "/model-card", None, 200),
            ("GET", "/admin/stream", None, 200),
            ("POST", "/admin/stream/commands", {"action": "rescore"}, 202),
            ("GET", "/audit-logs", None, 200),
            ("GET", "/evaluations", None, 503),
            ("POST", "/evaluations/run", None, 503),
            ("GET", "/evaluations/run-status", None, 200),
            ("GET", "/evaluations/example", None, 503),
        ):
            with self.subTest(method=method, path=path):
                response = self.admin.request(method, path, json=body)
                self.assertEqual(response.status_code, admin_status, response.text)
                for client in (self.advisor, self.manager):
                    self.assert_forbidden(client.request(method, path, json=body))

    def test_identity_and_framework_endpoints(self):
        for client, role in (
            (self.advisor, "advisor"), (self.manager, "manager"), (self.admin, "admin"),
        ):
            self.assertEqual(client.get("/auth/me").json()["role"], role)
            for path in ("/health", "/openapi.json", "/docs", "/redoc", "/metrics"):
                self.assertEqual(client.get(path).status_code, 200)
        for method, path in (
            ("HEAD", "/openapi.json"), ("HEAD", "/docs"), ("HEAD", "/redoc"),
            ("GET", "/docs/oauth2-redirect"), ("HEAD", "/docs/oauth2-redirect"),
        ):
            self.assertEqual(self.admin.request(method, path).status_code, 200)
            for client in (self.advisor, self.manager):
                self.assertEqual(client.request(method, path).status_code, 403)

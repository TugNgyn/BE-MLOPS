"""A1 assignment, A2 interventions, A3 CSV export, E1 follow-ups, E3 assessments."""
import csv
import io
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from dev_settings import dev_settings
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from test_ai_failure_controls import _sqlite_factory

from learnguard_backend.api.app import create_app
from learnguard_backend.db.entities import (
    AuditLog,
    Intervention,
    MLPrediction,
    StudentPerson,
    User,
)
from learnguard_backend.services.csv_export import safe_cell

K1 = ("BBB", "2014B", "1111111111111111")
K2 = ("BBB", "2014B", "2222222222222222")
PATH1 = "/predictions/" + "/".join(K1)
PATH2 = "/predictions/" + "/".join(K2)
ADMIN, ADVISOR, OTHER, MANAGER = 1, 2, 3, 4
EMAILS = {
    ADMIN: "dev@example.test", ADVISOR: "advisor@example.test", OTHER: "other@example.test",
    MANAGER: "manager@example.test",
}


def _today():
    return datetime.now(timezone(timedelta(hours=7))).date()


class WorkflowCase(unittest.TestCase):
    # The fixtures below live in 2014B, so that is the current term by default.
    current_presentation = K1[1]

    def setUp(self):
        self.factory = _sqlite_factory()
        with self.factory.begin() as session:
            for user_id, role in (
                (ADMIN, "admin"), (ADVISOR, "advisor"), (OTHER, "advisor"), (MANAGER, "manager"),
            ):
                session.add(User(user_id=user_id, email=EMAILS[user_id], full_name=f"=User {user_id}",
                                 role=role, password_hash="!"))
            session.flush()
            for key, risk in ((K1, 0.9), (K2, None)):
                session.add(MLPrediction(
                    code_module=key[0], code_presentation=key[1], student_key=key[2], split="validation",
                    risk_score=risk, predicted_label=1 if risk else None, threshold=0.5, uncertainty=None,
                    status="scored" if risk else "no_prediction", review_reason=None,
                    model_version="m1", snapshot_version="s1", cutoff_day=27, top_signals_json="[]",
                    features_json="{}", run_id="run-1", scored_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
        self.admin = self.client(ADMIN, "admin")
        self.advisor = self.client(ADVISOR, "advisor")
        self.other = self.client(OTHER, "advisor")
        self.manager = self.client(MANAGER, "manager")

    def client(self, user_id, role, **overrides):
        overrides.setdefault("current_presentation", self.current_presentation)
        settings = dev_settings(database_url="sqlite://", **overrides)
        object.__setattr__(settings, "dev_user_id", user_id)
        object.__setattr__(settings, "dev_user_email", EMAILS[user_id])
        object.__setattr__(settings, "dev_user_role", role)
        with patch("learnguard_backend.api.app.get_session_factory", return_value=self.factory):
            return TestClient(create_app(settings))

    def audits(self, action):
        with self.factory() as session:
            return session.scalar(select(func.count()).select_from(AuditLog).where(AuditLog.action == action))

    def assign(self, key=K1, advisor_id=ADVISOR):
        return self.admin.put("/assignments", json={"advisor_id": advisor_id, "students": [
            {"code_module": key[0], "code_presentation": key[1], "student_key": key[2]}]})


class AssignmentTests(WorkflowCase):
    def test_advisor_responses_hide_model_details(self):
        self.assign()
        assessment = self.advisor.post(PATH1 + "/assessments", json={"verdict": "agree"})
        self.assertEqual(assessment.status_code, 201)
        for path in ("/predictions", PATH1, PATH1 + "/trajectory", PATH1 + "/assessments"):
            with self.subTest(path=path):
                response = self.advisor.get(path)
                self.assertEqual(response.status_code, 200, response.text)
                for field in ('"risk_score"', '"threshold"', '"uncertainty"',
                              '"model_version"', '"top_signals"', '"run_id"',
                              '"prediction_run_id"', '"trend_delta"'):
                    self.assertNotIn(field, response.text)
        self.assertNotIn('"model_version"', assessment.text)

    def test_advisor_cannot_rescore_or_export_model_metrics(self):
        self.assign()
        response = self.advisor.post(PATH1 + "/rescore")
        self.assertEqual(response.status_code, 403)
        self.assertGreaterEqual(self.audits("authorization_denied"), 1)
        exported = self.advisor.get("/predictions/export.csv").text
        for heading in ("Điểm rủi ro", "Ngưỡng", "Độ bất định", "Phiên bản mô hình"):
            self.assertNotIn(heading, exported)

    def test_reassignment_transfers_open_case(self):
        self.assign()
        created = self.advisor.post(PATH1 + "/interventions", json={
            "channel": "email", "status": "planned", "follow_up_date": str(_today()),
        }).json()
        self.assign(advisor_id=OTHER)
        follow_ups = self.other.get("/follow-ups").json()
        self.assertEqual(follow_ups["total"], 1)
        self.assertEqual(follow_ups["items"][0]["advisor_name"], "=User 2")
        url = f"{PATH1}/interventions/{created['intervention_id']}"
        self.assertEqual(self.advisor.put(url, json={"status": "closed", "outcome_code": "resolved"}).status_code, 403)
        self.assertEqual(self.other.put(url, json={"status": "closed", "outcome_code": "resolved"}).status_code, 200)

    def test_student_filter_cannot_reveal_another_advisors_assignment(self):
        self.assertEqual(self.assign(advisor_id=OTHER).status_code, 200)
        response = self.advisor.get("/assignments", params={"student_key": K1[2]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 0)
        self.assertEqual(self.other.get("/assignments", params={"student_key": K1[2]}).json()["total"], 1)
        self.assertEqual(self.admin.get("/assignments", params={"student_key": K1[2]}).json()["total"], 1)

    def test_assign_filter_queue_reassign_and_remove(self):
        response = self.assign()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"advisor_id": ADVISOR, "assigned": 1})
        mine = self.advisor.get("/predictions", params={"assigned": "me"}).json()
        self.assertEqual((mine["total"], mine["items"][0]["student_key"]), (1, K1[2]))
        self.assertEqual(self.advisor.get("/predictions").json()["total"], 1)
        self.assertEqual(self.advisor.get(PATH2).status_code, 403)
        self.assertEqual(self.other.get("/predictions", params={"assigned": "me"}).json()["total"], 0)
        stats = self.advisor.get("/predictions/stats", params={"assigned": "me"}).json()
        self.assertEqual((stats["flagged_total"], stats["no_prediction"]), (1, 0))

        self.assertEqual(self.assign(advisor_id=OTHER).status_code, 200)
        listing = self.admin.get("/assignments").json()
        self.assertEqual(listing["total"], 1)
        self.assertEqual(listing["items"][0]["advisor_id"], OTHER)
        self.assertEqual(self.advisor.get("/assignments").json()["total"], 0)
        removed = self.admin.post("/assignments/remove", json={"students": [
            {"code_module": K1[0], "code_presentation": K1[1], "student_key": K1[2]}]})
        self.assertEqual(removed.json(), {"removed": 1})
        self.assertEqual(self.audits("assignment_upsert"), 2)
        self.assertEqual(self.audits("assignment_remove"), 1)

    def test_validation_and_permissions(self):
        body = {"advisor_id": ADVISOR, "students": [
            {"code_module": K1[0], "code_presentation": K1[1], "student_key": K1[2]}]}
        self.assertEqual(self.advisor.put("/assignments", json=body).status_code, 403)
        self.assertEqual(self.advisor.post("/assignments/remove", json={"students": body["students"]}).status_code, 403)
        self.assertEqual(self.advisor.get("/assignments/advisors").status_code, 403)
        self.assertEqual(self.assign(advisor_id=ADMIN).status_code, 404)
        self.assertEqual(self.assign(("BBB", "2014B", "f" * 16)).status_code, 404)
        self.assertEqual(self.advisor.get("/predictions", params={"assigned": "all"}).status_code, 400)
        advisors = self.admin.get("/assignments/advisors").json()["items"]
        self.assertEqual([a["user_id"] for a in advisors], [ADVISOR, OTHER])


class AdvisorTermListTests(WorkflowCase):
    """Advisor collections hold the current term only; admin views keep every term."""

    # One person with a current (K1) and a past enrolment, plus a past row without a score.
    OLD = ("BBB", "2013J", "3333333333333333")
    OLD_REVIEW = ("BBB", "2013J", "4444444444444444")

    def setUp(self):
        super().setUp()
        with self.factory.begin() as session:
            for key, status in ((self.OLD, "scored"), (self.OLD_REVIEW, "no_prediction")):
                scored = status == "scored"
                session.add(MLPrediction(
                    code_module=key[0], code_presentation=key[1], student_key=key[2], split="validation",
                    risk_score=0.95 if scored else None, predicted_label=1 if scored else None,
                    threshold=0.5, uncertainty=None, status=status, review_reason=None,
                    model_version="m1", snapshot_version="s1", cutoff_day=27, top_signals_json="[]",
                    features_json="{}", run_id="run-1", scored_at=datetime(2025, 1, 1, tzinfo=timezone.utc)))
            session.add_all([StudentPerson(student_key=key[2], person_key="p" * 16)
                             for key in (K1, self.OLD)])
        for key in (K1, self.OLD, self.OLD_REVIEW):
            self.assertEqual(self.assign(key).status_code, 200)
        # While 2013J was current, the advisor planned a follow-up that is still open.
        past = self.client(ADVISOR, "advisor", current_presentation="2013J")
        for client, key in ((past, self.OLD), (self.advisor, K1)):
            response = client.post("/predictions/" + "/".join(key) + "/interventions", json={
                "channel": "email", "status": "planned", "follow_up_date": str(_today())})
            self.assertEqual(response.status_code, 201, response.text)

    def get(self, client, path, **params):
        response = client.get(path, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json() if "export" not in path else response.text

    def test_predictions_list_and_stats(self):
        mine = self.get(self.advisor, "/predictions")
        self.assertEqual((mine["total"], [i["student_key"] for i in mine["items"]]), (1, [K1[2]]))
        self.assertEqual(self.get(self.advisor, "/predictions/stats")["flagged_total"], 1)
        # Asking for the past term does not widen the advisor's view.
        self.assertEqual(self.get(self.advisor, "/predictions", code_presentation="2013J")["total"], 0)
        stats = self.get(self.advisor, "/predictions/stats", code_presentation="2013J")
        self.assertEqual((stats["flagged_total"], stats["scored"], stats["above_threshold"]), (0, 0, 0))
        self.assertEqual(self.get(self.admin, "/predictions")["total"], 4)
        self.assertEqual(self.get(self.admin, "/predictions", code_presentation="2013J")["total"], 2)
        self.assertEqual(self.get(self.admin, "/predictions/stats")["flagged_total"], 4)

    def test_exports(self):
        mine = self.get(self.advisor, "/predictions/export.csv")
        self.assertIn(K1[2], mine)
        self.assertNotIn("2013J", mine)
        self.assertNotIn(self.OLD[2], self.get(
            self.advisor, "/predictions/export.csv", code_presentation="2013J"))
        self.assertIn(self.OLD[2], self.get(self.admin, "/predictions/export.csv"))
        priority = list(csv.reader(io.StringIO(self.get(
            self.advisor, "/priority-list/export.csv", code_presentation="2013J"))))
        self.assertEqual(len(priority), 1)  # header only

    def test_priority_list(self):
        mine = self.advisor.get("/priority-list")
        self.assertEqual(mine.status_code, 200, mine.text)
        self.assertNotIn("2013J", mine.text)
        body = mine.json()
        self.assertEqual((body["follow_up_total"], body["needs_review"]["total"]), (1, 0))
        self.assertEqual([i["student_key"] for i in body["items"]], [K1[2]])
        self.assertEqual((body["items"][0]["total_modules"], len(body["items"][0]["modules"])), (1, 1))
        past = self.get(self.advisor, "/priority-list", code_presentation="2013J")
        self.assertEqual((past["items"], past["follow_up_total"], past["needs_review"]["total"]), ([], 0, 0))
        everything = self.get(self.admin, "/priority-list")
        self.assertEqual(everything["needs_review"]["total"], 2)  # K2 and the past row
        self.assertEqual(everything["items"][0]["total_modules"], 2)

    def test_follow_ups_and_assignments(self):
        follow_ups = self.get(self.advisor, "/follow-ups")
        self.assertEqual((follow_ups["total"], follow_ups["items"][0]["student_key"]), (1, K1[2]))
        mine = self.get(self.advisor, "/assignments")
        self.assertEqual((mine["total"], [i["student_key"] for i in mine["items"]]), (1, [K1[2]]))
        for params in ({"code_presentation": "2013J"}, {"student_key": self.OLD[2]}):
            self.assertEqual(self.get(self.advisor, "/assignments", **params)["total"], 0)
        self.assertEqual(self.get(self.admin, "/assignments")["total"], 3)
        self.assertEqual(self.get(self.admin, "/assignments", code_presentation="2013J")["total"], 2)

    def test_system_info_lists_presentations_with_data(self):
        for client in (self.admin, self.advisor, self.manager):
            info = self.get(client, "/system/info")
            self.assertEqual(info["available_presentations"], ["2013J", "2014B"])


class AssignedWorkflowCase(WorkflowCase):
    def setUp(self):
        super().setUp()
        self.assertEqual(self.assign().status_code, 200)


class InterventionValidationTests(AssignedWorkflowCase):
    def test_closed_outcome_and_follow_up_validation(self):
        endpoint = PATH1 + "/interventions"
        base = {"channel": "email", "status": "closed"}
        self.assertEqual(self.advisor.post(endpoint, json=base).status_code, 422)
        self.assertEqual(self.advisor.post(endpoint, json={**base, "outcome_code": "other"}).status_code, 422)
        self.assertEqual(self.advisor.post(endpoint, json={"channel": "email", "status": "planned",
            "follow_up_date": str(_today() - timedelta(days=1))}).status_code, 422)
        created = self.advisor.post(endpoint, json={"channel": "email", "status": "planned"}).json()
        url = f"{endpoint}/{created['intervention_id']}"
        with self.factory.begin() as session:
            session.get(Intervention, created["intervention_id"]).follow_up_date = _today() - timedelta(days=1)
        self.assertEqual(self.advisor.put(url, json={"note": "edited"}).status_code, 200)
        self.assertEqual(self.advisor.put(url, json={"status": "closed"}).status_code, 422)
        self.assertEqual(self.advisor.put(url, json={"status": "closed", "outcome_code": "resolved"}).status_code, 200)


class ContactTimeTests(AssignedWorkflowCase):
    def test_contacted_at_is_set_once_and_note_edits_keep_it(self):
        created = self.advisor.post(PATH1 + "/interventions", json={"channel": "email", "status": "planned"}).json()
        self.assertIsNone(created["contacted_at"])
        url = f"{PATH1}/interventions/{created['intervention_id']}"
        first = self.advisor.put(url, json={"status": "contacted"}).json()["contacted_at"]
        self.assertIsNotNone(first)
        self.assertEqual(self.advisor.put(url, json={"note": "sửa"}).json()["contacted_at"], first)
        self.advisor.put(url, json={"status": "closed", "outcome_code": "resolved"})
        self.assertEqual(self.advisor.put(url, json={"status": "contacted"}).json()["contacted_at"], first)

    def test_status_time_moves_only_when_status_changes(self):
        created = self.advisor.post(PATH1 + "/interventions", json={"channel": "phone", "status": "no_response"}).json()
        url = f"{PATH1}/interventions/{created['intervention_id']}"
        stamp = lambda: self.factory().get(Intervention, created["intervention_id"]).status_changed_at
        first = stamp()
        self.advisor.put(url, json={"status": "no_response", "note": "gọi lại"})
        self.assertEqual(stamp(), first)
        self.advisor.put(url, json={"status": "planned"})
        self.assertGreater(stamp(), first)


class InterventionTests(AssignedWorkflowCase):
    def create(self, client=None, **fields):
        body = {"channel": "email", "status": "contacted", **fields}
        return (client or self.advisor).post(PATH1 + "/interventions", json=body)

    def test_source_persists_across_case_responses(self):
        for source in ("list", "manual"):
            response = self.create(source=source, follow_up_date=str(_today()))
            self.assertEqual(response.status_code, 201, response.text)
            item = response.json()
            self.assertEqual(item["source"], source)
            url = f"{PATH1}/interventions/{item['intervention_id']}"
            self.assertEqual(self.advisor.put(url, json={"note": "updated"}).json()["source"], source)
        self.assertEqual({i["source"] for i in self.advisor.get(PATH1 + "/interventions").json()["items"]}, {"list", "manual"})
        self.assertEqual({i["source"] for i in self.advisor.get("/follow-ups").json()["items"]}, {"list", "manual"})
        self.assertEqual(self.create().json()["source"], "list")
        self.assertEqual(self.create(source="unknown").status_code, 422)

    def test_create_list_update_and_audit(self):
        response = self.create(note="Đã gửi thư", follow_up_date=str(_today()))
        self.assertEqual(response.status_code, 201, response.text)
        item = response.json()
        self.assertEqual((item["advisor_id"], item["outcome"]), (ADVISOR, None))
        self.assertEqual(self.other.get(PATH1 + "/interventions").status_code, 403)
        history = self.advisor.get(PATH1 + "/interventions").json()
        self.assertEqual((history["total"], history["items"][0]["note"]), (1, "Đã gửi thư"))
        url = f"{PATH1}/interventions/{item['intervention_id']}"
        self.assertEqual(self.other.put(url, json={"status": "closed"}).status_code, 403)
        updated = self.advisor.put(url, json={"status": "closed", "outcome_code": "resolved", "outcome": "Đã phản hồi"})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["note"], "Đã gửi thư")
        self.assertEqual(updated.json()["status"], "closed")
        self.assertEqual(self.advisor.put(url, json={"status": None}).status_code, 422)
        self.assertEqual(self.admin.put(PATH2 + f"/interventions/{item['intervention_id']}",
                                          json={"status": "closed"}).status_code, 404)
        self.assertEqual(self.audits("intervention_create"), 1)
        self.assertEqual(self.audits("intervention_update"), 1)
        with self.factory() as session:
            payloads = [str(row.payload) for row in session.scalars(select(AuditLog))]
        self.assertFalse(any("Đã gửi thư" in payload for payload in payloads))

    def test_invalid_input(self):
        self.assertEqual(self.create(channel="fax").status_code, 422)
        self.assertEqual(self.create(status="done?").status_code, 422)
        self.assertEqual(self.create(note="x" * 2001).status_code, 422)
        missing = self.advisor.post(f"/predictions/BBB/2014B/{'f' * 16}/interventions",
                                    json={"channel": "email", "status": "contacted"})
        self.assertEqual(missing.status_code, 403)

    def test_follow_ups_are_mine_due_and_open(self):
        today = _today()
        overdue = self.create(follow_up_date=str(today)).json()
        with self.factory.begin() as session:
            session.get(Intervention, overdue["intervention_id"]).follow_up_date = today - timedelta(days=2)
        self.create(follow_up_date=str(today))
        self.create(follow_up_date=str(today + timedelta(days=3)))
        self.create(follow_up_date=str(today), status="closed", outcome_code="resolved")
        self.create()  # no follow-up date
        self.assign(advisor_id=OTHER)
        self.assertEqual(self.create(self.other, follow_up_date=str(today)).status_code, 201)
        self.assertEqual(self.advisor.get("/follow-ups").json()["total"], 0)
        self.assign()
        body = self.advisor.get("/follow-ups").json()
        self.assertEqual([i["due_state"] for i in body["items"]], ["overdue", "due_today", "due_today"])
        self.assertEqual((body["overdue"], body["due_today"], body["today"]), (1, 2, str(today)))
        wider = self.advisor.get("/follow-ups", params={"days_ahead": 7}).json()
        self.assertEqual([i["due_state"] for i in wider["items"]], ["overdue", "due_today", "due_today", "upcoming"])


class ExportAndAssessmentTests(WorkflowCase):
    def rows(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.headers["content-type"].startswith("text/csv"))
        self.assertIn("attachment", response.headers["content-disposition"])
        self.assertTrue(response.content.startswith(b"\xef\xbb\xbf"))
        return list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))

    def test_safe_cell_neutralises_formulas(self):
        for value in ("=1+1", "+1", "-1", "@x", "\t=1", "\r=1", "  =1", "\n=1", "＝1"):
            self.assertTrue(safe_cell(value).startswith("'"), value)
        self.assertEqual(safe_cell("Bình thường"), "Bình thường")
        self.assertEqual(safe_cell(-0.5), -0.5)

    def test_queue_export_follows_filters_and_never_writes_zero_for_missing(self):
        self.assign()
        rows = self.rows(self.advisor.get("/predictions/export.csv"))
        self.assertEqual([r["Mã sinh viên"] for r in rows], [K1[2]])
        self.assertEqual(tuple(rows[0]), (
            "Mã học phần", "Đợt học", "Mã sinh viên", "Trạng thái",
            "Lý do cần xem lại", "Thời điểm chấm điểm", "Cố vấn phụ trách",
        ))
        admin_rows = self.rows(self.admin.get("/predictions/export.csv"))
        self.assertEqual([r["Mã sinh viên"] for r in admin_rows], [K1[2], K2[2]])
        self.assertEqual(admin_rows[0]["Dự đoán"], "Có nguy cơ")
        self.assertEqual(admin_rows[1]["Điểm rủi ro"], "Không có dữ liệu")
        self.assertEqual(rows[0]["Cố vấn phụ trách"], "'=User 2")
        mine = self.rows(self.advisor.get("/predictions/export.csv", params={"assigned": "me"}))
        self.assertEqual(len(mine), 1)
        none = self.rows(self.advisor.get("/predictions/export.csv", params={"status": "manual_review"}))
        self.assertEqual(none, [])
        self.assertEqual(self.advisor.get("/predictions/export.csv", params={"status": "x"}).status_code, 400)
        self.assertEqual(self.audits("prediction_export"), 4)

    def test_assessments_are_append_only_and_admin_exportable(self):
        self.assign()
        url = PATH1 + "/assessments"
        self.assertEqual(self.advisor.post(url, json={"verdict": "disagree"}).status_code, 422)
        self.assertEqual(self.advisor.post(url, json={"verdict": "disagree", "reason": "  "}).status_code, 422)
        self.assertEqual(self.advisor.post(url, json={"verdict": "maybe"}).status_code, 422)
        created = self.advisor.post(url, json={
            "verdict": "disagree", "reason_code": "other", "reason": "=HYPERLINK(1)",
        })
        self.assertEqual(created.status_code, 201, created.text)
        self.assertNotIn("model_version", created.json())
        self.assertNotIn("prediction_run_id", created.json())
        self.assertEqual(self.advisor.post(url, json={"verdict": "agree"}).status_code, 201)
        self.assertEqual(self.other.get(url).status_code, 403)
        self.assertEqual(self.advisor.get(url).json()["total"], 2)
        self.assertEqual(self.advisor.get("/assessments/export.csv").status_code, 403)
        rows = self.rows(self.admin.get("/assessments/export.csv"))
        self.assertEqual(len(rows), 2)
        self.assertIn("'=HYPERLINK(1)", [r["Lý do"] for r in rows])
        with self.factory() as session:
            self.assertEqual(session.get(MLPrediction, K1).predicted_label, 1)
        self.assertEqual(self.audits("assessment_create"), 2)
        self.assertEqual(self.audits("assessment_export"), 1)


if __name__ == "__main__":
    unittest.main()

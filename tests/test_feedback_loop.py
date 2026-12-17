"""Advisor feedback loop: reason codes, deferrals, manual flags, observations,
simulated final results and the ML export."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select
from test_advisor_workflow import (
    ADMIN,
    ADVISOR,
    K2,
    PATH1,
    PATH2,
    AssignedWorkflowCase,
    WorkflowCase,
)

from learnguard_backend.db.entities import AuditLog, MLPrediction, StudentOutcome
from learnguard_backend.services.student_keys import pseudonymous_key

NOTE = "private advisor text"
OBSERVATION = {"needs_support": "yes", "main_barrier": "health_family", "support_given": "referral"}


def audit_text(case):
    with case.factory() as session:
        return " ".join(str(row.payload) for row in session.scalars(select(AuditLog)))


class Case(WorkflowCase):
    def prediction(self, key, risk=0.2, status="scored", advisor=ADVISOR):
        with self.factory.begin() as session:
            session.add(MLPrediction(
                code_module=key[0], code_presentation=key[1], student_key=key[2], split="validation",
                risk_score=risk, predicted_label=None, threshold=0.5, uncertainty=None,
                status=status, review_reason=None, model_version="m1", snapshot_version="s1",
                cutoff_day=27, top_signals_json="[]", features_json="{}", run_id="run-1",
                scored_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
        if advisor:
            self.assertEqual(self.assign(key, advisor_id=advisor).status_code, 200)
        return "/predictions/" + "/".join(key)

    def assert_forbidden(self, response):
        self.assertEqual(response.status_code, 403, response.text)

class ReasonCodeTests(AssignedWorkflowCase):
    def test_disagree_needs_a_code_and_only_other_needs_text(self):
        url = PATH1 + "/assessments"
        for body in (
            {"verdict": "disagree"},
            {"verdict": "disagree", "reason": "text"},
            {"verdict": "disagree", "reason_code": "nope"},
            {"verdict": "disagree", "reason_code": "other"},
            {"verdict": "disagree", "reason_code": "other", "reason": "  "},
            {"verdict": "agree", "reason_code": "not_at_risk"},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.advisor.post(url, json=body).status_code, 422)
        for code in ("not_at_risk", "valid_circumstance", "data_incomplete", "already_supported"):
            created = self.advisor.post(url, json={"verdict": "disagree", "reason_code": code})
            self.assertEqual(created.status_code, 201, created.text)
            self.assertEqual((created.json()["reason_code"], created.json()["reason"]), (code, None))
        other = self.advisor.post(url, json={
            "verdict": "disagree", "reason_code": "other", "reason": NOTE})
        self.assertEqual(other.status_code, 201, other.text)
        agree = self.advisor.post(url, json={"verdict": "agree"})
        self.assertIsNone(agree.json()["reason_code"])
        for path in ("/assessments/export.csv", "/feedback/export.csv"):
            text = self.admin.get(path).content.decode("utf-8-sig")
            codes = [row["Mã lý do"] for row in csv.DictReader(text.splitlines())]
            self.assertIn("not_at_risk", codes, path)
        self.assertNotIn(NOTE, audit_text(self))


class DeferralTests(AssignedWorkflowCase):
    def test_record_and_list(self):
        url = PATH1 + "/deferrals"
        for body in ({}, {"reason_code": "busy"}, {"reason_code": "overloaded", "note": "x"}):
            self.assertEqual(self.advisor.post(url, json=body).status_code, 422)
        for code in ("overloaded", "already_supported", "not_needed"):
            created = self.advisor.post(url, json={"reason_code": code})
            self.assertEqual(created.status_code, 201, created.text)
        item = created.json()
        self.assertEqual(
            (item["advisor_id"], item["model_version"], item["prediction_run_id"]),
            (ADVISOR, "m1", "run-1"))
        listed = self.advisor.get(url).json()
        self.assertEqual((listed["total"], listed["items"][0]["reason_code"]), (3, "not_needed"))
        self.assertEqual(self.audits("deferral_create"), 3)
        self.assertEqual(self.audits("deferral_list"), 1)

    def test_assigned_advisor_only(self):
        body = {"reason_code": "overloaded"}
        for client in (self.other, self.manager):
            self.assert_forbidden_both(client, PATH1 + "/deferrals", body)
        self.assert_forbidden_both(self.advisor, PATH2 + "/deferrals", body)
        self.assertEqual(self.admin.post(PATH1 + "/deferrals", json=body).status_code, 201)

    def assert_forbidden_both(self, client, url, body):
        self.assertEqual(client.get(url).status_code, 403)
        self.assertEqual(client.post(url, json=body).status_code, 403)


class ManualFlagTests(Case):
    def test_adds_a_student_the_model_did_not_flag(self):
        low = ("BBB", "2014B", "3333333333333333")
        path = self.prediction(low, risk=0.2)
        created = self.advisor.post(path + "/manual-flags")
        self.assertEqual(created.status_code, 201, created.text)
        item = created.json()
        self.assertEqual(
            (item["advisor_id"], item["prediction_status"], item["model_version"]),
            (ADVISOR, "scored", "m1"))
        again = self.advisor.post(path + "/manual-flags")
        self.assertEqual(again.status_code, 409)
        self.assertEqual(again.json()["detail"]["code"], "MANUAL_FLAG_EXISTS")
        self.assertEqual(self.advisor.get(path + "/manual-flags").json()["total"], 1)
        self.assertEqual(self.audits("manual_flag_create"), 1)

    def test_rejects_flagged_students_and_accepts_unscored_ones(self):
        self.assign()
        flagged = self.advisor.post(PATH1 + "/manual-flags")
        self.assertEqual(flagged.status_code, 409)
        self.assertEqual(flagged.json()["detail"]["code"], "STUDENT_ALREADY_FLAGGED")
        self.assign(K2)
        self.assertEqual(self.advisor.post(PATH2 + "/manual-flags").status_code, 201)

    def test_assigned_advisor_only(self):
        path = self.prediction(("BBB", "2014B", "3333333333333333"))
        for client in (self.other, self.manager):
            self.assert_forbidden(client.get(path + "/manual-flags"))
            self.assert_forbidden(client.post(path + "/manual-flags"))


def test_large_observation_counts_keep_one_large_category_visible():
    from types import SimpleNamespace

    from learnguard_backend.api.feedback_loop import _observation_counts

    values = ["yes"] * 5596 + ["no"] * 5594 + ["unclear"]
    rows = [SimpleNamespace(code_module="AAA", code_presentation="2014B",
                            student_key=str(i), needs_support=value,
                            main_barrier=None, support_given=None)
            for i, value in enumerate(values)]
    session = SimpleNamespace(execute=lambda query: rows)
    result = _observation_counts(session)[0]["needs_support"]
    assert result["students"] == 11191
    assert result["counts"] == {"yes": 5596, "no": None, "unclear": None}


class ObservationTests(Case):
    def contact(self, path, client=None, **fields):
        response = (client or self.advisor).post(
            path + "/interventions", json={"channel": "phone", "status": "contacted", **fields})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def students(self, module, count, **fields):
        paths = [self.prediction((module, "2014B", f"{module}{n:013d}")) for n in range(count)]
        for path in paths:
            self.contact(path, **fields)
        return paths

    def test_fields_are_optional_validated_and_editable(self):
        self.assign()
        plain = self.contact(PATH1)
        self.assertEqual([plain[name] for name in OBSERVATION], [None, None, None])
        for name in OBSERVATION:
            response = self.advisor.post(PATH1 + "/interventions", json={
                "channel": "phone", "status": "contacted", name: "free text"})
            self.assertEqual(response.status_code, 422, name)
        item = self.contact(PATH1, **OBSERVATION)
        self.assertEqual({name: item[name] for name in OBSERVATION}, OBSERVATION)
        url = f"{PATH1}/interventions/{item['intervention_id']}"
        updated = self.advisor.put(url, json={"main_barrier": None, "needs_support": "unclear"}).json()
        self.assertEqual(
            (updated["needs_support"], updated["main_barrier"], updated["support_given"]),
            ("unclear", None, "referral"))
        self.assertNotIn("health_family", audit_text(self))
        self.assert_forbidden(self.manager.get(PATH1 + "/interventions"))
        self.assert_forbidden(self.other.get(PATH1 + "/interventions"))

    def test_manager_sees_only_module_counts_of_ten_students_or_more(self):
        big = self.students("BIG", 10, needs_support="yes", main_barrier="health_family")
        self.students("SML", 9, **OBSERVATION)
        # Repeated records of one student count once, with the latest value.
        self.contact(big[0], needs_support="no")
        self.contact(big[0])
        response = self.manager.get("/observations/summary")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body), {"generated_at", "min_group_size", "by_module"})
        self.assertEqual([m["code_module"] for m in body["by_module"]], ["BIG"])
        module = body["by_module"][0]
        self.assertEqual(module["needs_support"], {
            "students": 10, "counts": {"yes": None, "no": None, "unclear": None}})
        self.assertIsNone(module["main_barrier"]["counts"]["health_family"])
        self.assertIsNone(module["support_given"])
        self.assertNotIn(big[0].rsplit("/", 1)[1], response.text)
        self.assertEqual(self.admin.get("/observations/summary").json()["by_module"], body["by_module"])
        self.assert_forbidden(self.advisor.get("/observations/summary"))
        for client in (self.manager, self.advisor):
            self.assert_forbidden(client.get("/observations/summary?code_module=BIG"))
        self.assertEqual(self.audits("observation_summary"), 2)

    def test_observation_complement_and_coverage_exports_cannot_reveal_small_cell(self):
        paths = self.students("CCC", 11, needs_support="yes")
        self.contact(paths[0], needs_support="no")
        body = self.manager.get("/observations/summary").json()
        module = next(row for row in body["by_module"] if row["code_module"] == "CCC")
        counts = module["needs_support"]["counts"]
        self.assertEqual(module["needs_support"]["students"], 11)
        self.assertIsNone(counts["no"])
        self.assertIsNone(counts["yes"])
        self.assertIsNone(counts["unclear"])
        self.assertGreaterEqual(sum(value is None for value in counts.values()), 2)
        self.assertEqual(self.manager.get("/observations/summary", params={"code_module": "CCC"}).status_code, 403)
        for params in ({}, {"code_module": "CCC"}):
            summary = self.manager.get("/coverage/summary", params=params)
            export = self.manager.get("/coverage/export.csv", params=params)
            self.assertEqual(summary.status_code, 200)
            self.assertEqual(export.status_code, 200)
            self.assertNotIn("needs_support", summary.text)
            self.assertNotIn("needs_support", export.text)


class OutcomeAndExportTests(Case):
    def test_missing_activity_file_returns_cors_json_error(self):
        with TemporaryDirectory() as directory:
            Path(directory, "studentInfo.csv").write_text(
                "code_module,code_presentation,id_student\nBBB,2014B,123\n", encoding="utf-8")
            key = ("BBB", "2014B", pseudonymous_key("BBB", "2014B", 123))
            path = self.prediction(key, advisor=None)
            client = self.client(ADMIN, "admin", oulad_data_dir=directory,
                                 cors_origins="http://localhost:3000")
            response = client.get(path + "/activity", headers={"Origin": "http://localhost:3000"})
            self.assertEqual(response.status_code, 503, response.text)
            self.assertEqual(response.json()["detail"]["code"], "ACTIVITY_DATA_UNAVAILABLE")
            self.assertEqual(response.headers.get("access-control-allow-origin"), "http://localhost:3000")

    def setUp(self):
        super().setUp()
        self.body = {"code_module": "BBB", "code_presentation": "2014B"}
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data_dir = Path(temp.name)
        self.keys = [("BBB", "2014B", pseudonymous_key("BBB", "2014B", n)) for n in (1, 2, 3)]
        self.paths = [self.prediction(key) for key in self.keys]
        self.write("Fail", "Pass", "")
        self.admin_data = self.client(ADMIN, "admin", oulad_data_dir=temp.name)

    def write(self, *results):
        lines = ['"code_module","code_presentation","id_student","final_result"']
        lines += [f'"BBB","2014B","{n}","{result}"' for n, result in enumerate(results, start=1)]
        lines.append('"CCC","2014B","1","Withdrawn"')
        (self.data_dir / "studentInfo.csv").write_text("\n".join(lines), encoding="utf-8")

    def replay(self):
        return self.admin_data.post("/outcomes/replay", json=self.body)

    def test_replay_is_marked_simulated_and_repeatable(self):
        first = self.replay()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), {
            **self.body, "source": "oulad_replay", "simulated": True,
            "created": 2, "updated": 0, "without_result": 3,
        })
        with self.factory.begin() as session:
            session.get(MLPrediction, self.keys[0]).model_version = "m2"
        self.write("Distinction", "Pass", "")
        self.assertEqual((self.replay().json()["created"], self.replay().json()["updated"]), (0, 0))
        with self.factory() as session:
            row = session.get(StudentOutcome, self.keys[0])
            # The prediction recorded at the first import stays.
            self.assertEqual((row.final_result, row.model_version, row.simulated),
                             ("Distinction", "m1", True))
            self.assertIsNone(session.get(StudentOutcome, self.keys[2]))
        self.assertEqual(self.audits("outcome_replay"), 3)

    def test_replay_errors_and_permissions(self):
        for client in (self.advisor, self.manager):
            self.assert_forbidden(client.post("/outcomes/replay", json=self.body))
        unconfigured = self.admin.post("/outcomes/replay", json=self.body)
        self.assertEqual(unconfigured.status_code, 503)
        self.assertEqual(self.admin_data.post("/outcomes/replay", json={}).status_code, 422)
        (self.data_dir / "studentInfo.csv").write_text('"id_student"\n"1"', encoding="utf-8")
        self.assertEqual(self.replay().status_code, 503)

    def test_ml_export_has_no_advisor_identity_free_text_or_observations(self):
        path = self.paths[0]
        self.assertEqual(self.advisor.post(path + "/assessments", json={
            "verdict": "agree", "reason": NOTE}).status_code, 201)
        self.assertEqual(self.advisor.post(path + "/assessments", json={
            "verdict": "disagree", "reason_code": "other", "reason": NOTE}).status_code, 201)
        self.advisor.post(path + "/deferrals", json={"reason_code": "overloaded"})
        self.advisor.post(path + "/manual-flags")
        self.advisor.post(path + "/interventions", json={
            "channel": "email", "status": "contacted", "note": NOTE, "outcome": NOTE, **OBSERVATION})
        self.replay()
        response = self.admin.get("/feedback/ml-export")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        body = response.json()
        self.assertEqual(body["schema_version"], "feedback-ml-export.v1")
        # Only the advisor's latest opinion on the prediction run.
        self.assertEqual([(a["verdict"], a["reason_code"]) for a in body["assessments"]],
                         [("disagree", "other")])
        self.assertEqual([d["reason_code"] for d in body["deferrals"]], ["overloaded"])
        self.assertEqual(len(body["manual_flags"]), 1)
        outcomes = {o["student_key"]: o for o in body["outcomes"]}
        first, second = outcomes[self.keys[0][2]], outcomes[self.keys[1][2]]
        self.assertEqual((first["final_result"], first["contacted"], first["simulated"]),
                         ("Fail", True, True))
        self.assertEqual((second["final_result"], second["contacted"]), ("Pass", False))
        dumped = json.dumps(body)
        for hidden in (NOTE, "advisor", "User 2", "example.test", "health_family", "referral",
                       "needs_support", '"reason"'):
            self.assertNotIn(hidden, dumped)
        empty = self.admin.get("/feedback/ml-export", params={"code_module": "CCC"}).json()
        self.assertEqual((empty["assessments"], empty["outcomes"]), ([], []))
        for client in (self.advisor, self.manager, self.other):
            self.assert_forbidden(client.get("/feedback/ml-export"))
        self.assertEqual(self.audits("feedback_ml_export"), 2)

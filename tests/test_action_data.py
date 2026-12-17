"""Addendum 3: plain reasons, last contact, class median facts, coverage summary."""
import json
from datetime import timedelta

from sqlalchemy import select
from test_advisor_workflow import ADMIN, ADVISOR, K1, K2, OTHER, _today
from test_insights import InsightsCase, _key

from learnguard_backend.db.entities import MLPrediction

TECHNICAL = ("ngưỡng", "Điểm rủi ro")


def _features(clicks, submitted=1, score=70.0, trend=0):
    return {
        "n_clicks_before_cutoff": clicks, "n_submitted_before_cutoff": submitted,
        "avg_score_submitted": score, "click_trend_w3_w4": trend,
    }


class ClassCase(InsightsCase):
    def student(self, number, features, risk=0.8, status="scored", presentation="2014B", *, assign=True):
        key = ("BBB", presentation, _key(number)[2])
        self.prediction(key, risk, status, assign=assign)
        self.set_features(key, features)
        return key

    def set_features(self, key, features):
        with self.factory.begin() as session:
            row = session.scalars(select(MLPrediction).where(
                MLPrediction.code_presentation == key[1], MLPrediction.student_key == key[2])).one()
            row.features_json = json.dumps(features)

    def classmates(self, count=12):
        for number in range(100, 100 + count):
            self.student(number, _features(200), risk=0.1, assign=False)

    def detail(self, key):
        response = self.advisor.get("/predictions/" + "/".join(key))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


class FactTests(ClassCase):
    def test_activity_decline_is_an_actionable_reason(self):
        key = self.student(3, {"click_trend_w3_w4": -40, "n_clicks_last_14d": 10})
        self.assertIn(
            "Hoạt động giảm từ 50 lượt (tuần 1–2) xuống 10 lượt (tuần 3–4)",
            self.detail(key)["reasons"],
        )

    def test_trend_fact_shows_both_weekly_totals_when_available(self):
        key = self.student(3, {"click_trend_w3_w4": -40, "n_clicks_last_14d": 0})
        facts = {fact["name"]: fact for fact in self.detail(key)["facts"]}
        self.assertEqual(facts["click_trend_w3_w4"]["label"],
                         "Hoạt động giảm từ 40 lượt (tuần 1–2) xuống 0 lượt (tuần 3–4)")

    def test_recent_inactivity_fact_and_reason(self):
        key = self.student(3, {"n_clicks_last_14d": 0})
        detail = self.detail(key)
        self.assertEqual(detail["facts"][0]["name"], "n_clicks_last_14d")
        self.assertIn("Không hoạt động học trực tuyến trong 14 ngày qua", detail["reasons"])
        self.set_features(key, {"n_clicks_last_14d": 1})
        self.assertNotIn("Không hoạt động học trực tuyến trong 14 ngày qua", self.detail(key)["reasons"])

    def test_facts_compare_with_the_same_module_and_presentation(self):
        self.classmates()
        for number in range(200, 212):  # another presentation must not count
            self.student(number, _features(9000), presentation="2013J", assign=False)
        key = self.student(3, _features(20, submitted=0, score=None))
        facts = {f["name"]: f for f in self.detail(key)["facts"]}
        self.assertEqual(
            (facts["n_clicks_before_cutoff"]["value"], facts["n_clicks_before_cutoff"]["class_median"]),
            (20, 200))
        self.assertEqual(facts["n_clicks_before_cutoff"]["class_size"], 13)
        self.assertNotIn("avg_score_submitted", facts)  # no value: omitted, not 0

    def test_small_class_has_values_but_no_median(self):
        key = self.student(3, _features(20))
        facts = {f["name"]: f for f in self.detail(key)["facts"]}
        clicks = facts["n_clicks_before_cutoff"]
        self.assertEqual((clicks["value"], clicks["class_median"], clicks["class_size"]), (20, None, None))
        self.assign()
        self.assertEqual(self.detail(K1)["facts"], [])


class ReasonTests(ClassCase):
    def test_queue_has_at_most_two_plain_reasons(self):
        self.classmates()
        key = self.student(3, _features(20, submitted=0, score=None, trend=-5))
        items = self.advisor.get("/predictions", params={"limit": 100}).json()["items"]
        item = next(i for i in items if i["student_key"] == key[2])
        self.assertEqual(item["reasons"], [
            "Chưa nộp bài đánh giá nào đến hết tuần 4",
            "Thuộc nhóm 20% ít hoạt động nhất lớp (20 lượt nhấp, mức giữa của lớp là 200)",
        ])
        self.assertIsNone(item["last_contact"])
        for entry in items:
            self.assertLessEqual(len(entry["reasons"]), 2)
            for reason in entry["reasons"]:
                self.assertFalse(any(word in reason for word in TECHNICAL), reason)

    def test_priority_item_shares_reasons_and_last_contact(self):
        self.classmates()
        key = self.student(3, _features(0, score=40.0))
        self.contact(key, status="no_response", days_ago=3, advisor=OTHER)
        body = self.advisor.get("/priority-list", params={"capacity": 100}).json()
        item = next(i for i in body["items"] if i["student_key"] == key[2])
        self.assertEqual(item["reasons"], [
            "Chưa phản hồi lần liên hệ trước",
            "Chưa có hoạt động học trực tuyến đến hết tuần 4",
        ])
        contact = item["last_contact"]
        self.assertEqual((contact["status"], contact["advisor_id"], contact["channel"]),
                         ("no_response", OTHER, "email"))
        self.assertTrue(contact["at"])

    def test_percentile_ranks_ties_and_score(self):
        for number in range(100, 110):
            self.student(number, _features(100 + number, score=number))
        low = self.student(3, _features(198, score=98, trend=-50))
        reasons = self.detail(low)["reasons"]
        self.assertEqual(reasons, [
            "Thuộc nhóm 20% ít hoạt động nhất lớp (198 lượt nhấp, mức giữa của lớp là 204)",
            "Thuộc nhóm 20% có điểm trung bình thấp nhất lớp (98 điểm/100, mức giữa của lớp là 104)",
        ])
        tied = self.student(4, _features(200, score=100))
        self.assertFalse(any("20%" in reason for reason in self.detail(tied)["reasons"]))

    def test_fully_tied_and_trend_do_not_generate_reasons(self):
        self.classmates()
        key = self.student(3, _features(200, trend=-100))
        reasons = self.detail(key)["reasons"]
        self.assertFalse(any("20%" in reason or "tuần 3–4" in reason for reason in reasons))

    def test_recent_inactivity_not_inferred_from_lifetime_clicks_or_trend(self):
        self.classmates()
        key = self.student(3, _features(200, trend=-200))
        self.assertNotIn("Không hoạt động học trực tuyến trong 14 ngày qua", self.detail(key)["reasons"])

    def test_planned_only_is_not_a_contact(self):
        self.assign()
        self.contact(K1, status="planned")
        self.assertIsNone(self.detail(K1)["last_contact"])
        self.contact(K1, days_ago=20)
        self.assertEqual(self.detail(K1)["last_contact"]["status"], "contacted")


class DegradedTests(ClassCase):
    def test_queue_still_works_when_contact_records_cannot_be_read(self):
        self.assign(K1)
        self.assign(K2)
        with self.factory.kw["bind"].begin() as connection:
            connection.exec_driver_sql("DROP TABLE interventions")
        body = self.advisor.get("/predictions").json()
        self.assertEqual(body["total"], 2)
        item = body["items"][0]
        self.assertEqual((item["action_data_available"], item["reasons"], item["last_contact"]),
                         (False, [], None))


class CoverageTests(ClassCase):
    def test_counts_by_module_and_advisor(self):
        reached = self.student(3, {}, risk=0.9)
        self.student(4, {}, risk=0.2, assign=False)
        self.student(5, {}, risk=0.9, status="insufficient_data", assign=False)
        self.assign(reached)
        self.assign(K1, advisor_id=OTHER)
        self.contact(reached, days_ago=30)
        self.contact(K1, status="planned", follow_up=_today() - timedelta(days=1), advisor=OTHER)
        self.contact(K2, status="planned", follow_up=_today(), advisor=OTHER)  # due, not overdue
        self.contact(K2, status="closed", follow_up=_today() - timedelta(days=9), advisor=OTHER)

        response = self.admin.get("/coverage/summary")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual({key: body["totals"][key] for key in ("students", "needing_contact",
                         "not_yet_contacted", "needs_review", "follow_ups_overdue")}, {
            "students": 5, "needing_contact": 2, "not_yet_contacted": 1,
            "needs_review": 2, "follow_ups_overdue": 1,
        })
        self.assertEqual(body["by_module"], [{"code_module": "BBB", **body["totals"]}])
        by_advisor = {row["advisor_id"]: row for row in body["by_advisor"]}
        self.assertEqual(
            (by_advisor[ADVISOR]["students"], by_advisor[ADVISOR]["needing_contact"],
             by_advisor[ADVISOR]["not_yet_contacted"]), (1, 1, 0))
        self.assertEqual(
            (by_advisor[OTHER]["not_yet_contacted"], by_advisor[OTHER]["follow_ups_overdue"]), (1, 1))
        self.assertEqual(by_advisor[None]["students"], 3)
        self.assertEqual(by_advisor[None]["follow_ups_overdue"], 0)
        self.assertNotIn(ADMIN, by_advisor)
        self.assertEqual(self.audits("coverage_summary"), 1)

    def test_filters_and_admin_only(self):
        self.assertEqual(self.advisor.get("/coverage/summary").status_code, 403)
        body = self.admin.get("/coverage/summary", params={"code_module": "ZZZ"}).json()
        self.assertEqual((body["totals"]["students"], body["by_module"], body["by_advisor"]), (0, [], []))


del InsightsCase, ClassCase

"""E4 feedback analytics, F5 risk trajectory, F6 weekly priority list."""
import csv
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select
from test_advisor_workflow import (
    ADMIN,
    ADVISOR,
    K1,
    K2,
    MANAGER,
    OTHER,
    PATH1,
    WorkflowCase,
    _today,
)

from learnguard_backend.api.insights import scored_series
from learnguard_backend.db.entities import (
    AuditLog,
    Brief,
    Decision,
    Intervention,
    MLPrediction,
    MLRiskTrajectory,
    PredictionAssessment,
)

NOW = datetime.now(timezone.utc)


def _key(number):
    return ("BBB", "2014B", f"{number:016d}")


class InsightsCase(WorkflowCase):
    def setUp(self):
        super().setUp()
        # The test data is the 2014B presentation; reports default to the current one.
        self.admin = self.client(ADMIN, "admin", current_presentation="2014B")
        self.manager = self.client(MANAGER, "manager", current_presentation="2014B")

    def prediction(self, key, risk, status="scored", *, assign=True):
        with self.factory.begin() as session:
            session.add(MLPrediction(
                code_module=key[0], code_presentation=key[1], student_key=key[2], split="validation",
                risk_score=risk, predicted_label=None, threshold=0.5, uncertainty=None, status=status,
                review_reason=None, model_version="m1", snapshot_version="s1", cutoff_day=27,
                top_signals_json="[]", features_json="{}", run_id="run-1", scored_at=NOW))

        if assign:
            self.assertEqual(self.assign(key).status_code, 200)

    def point(self, key, day, risk, status="scored"):
        with self.factory.begin() as session:
            session.add(MLRiskTrajectory(
                code_module=key[0], code_presentation=key[1], student_key=key[2], cutoff_day=day,
                risk_score=risk, threshold=0.5, status=status, model_version=f"m{day}", scored_at=NOW))

    def contact(self, key, status="contacted", follow_up=None, days_ago=0, advisor=ADVISOR, **extra):
        at = NOW - timedelta(days=days_ago)
        extra.setdefault("contacted_at", at if status == "contacted" else None)
        extra.setdefault("status_changed_at", at)
        with self.factory.begin() as session:
            session.add(Intervention(
                code_module=key[0], code_presentation=key[1], student_key=key[2], advisor_id=advisor,
                channel="email", status=status, follow_up_date=follow_up, created_at=at,
                updated_at=at, **extra))


class TrajectoryTests(InsightsCase):
    def test_assessment_days_are_filtered_and_missing_data_is_empty(self):
        self.assign()
        self.assertEqual(self.advisor.get(PATH1 + '/trajectory').json()['assessment_days'], [])
        with TemporaryDirectory() as directory:
            Path(directory, 'assessments.csv').write_text(
                'code_module,code_presentation,date\nBBB,2014B,27\nBBB,2014B,13\nBBB,2014B,27\nBBB,2014B,\nAAA,2014B,5\n', encoding='utf-8')
            client = self.client(ADVISOR, 'advisor', oulad_data_dir=directory)
            self.assertEqual(client.get(PATH1 + '/trajectory').json()['assessment_days'], [13, 27])

    def setUp(self):
        super().setUp()
        self.assign()

    def trend(self):
        body = self.advisor.get(PATH1 + "/trajectory").json()
        return body["trend"]

    def current_day(self, day):
        with self.factory.begin() as session:
            session.get(MLPrediction, K1).cutoff_day = day

    def test_backfilled_future_weeks_are_hidden(self):
        self.current_day(27)
        for day, risk in ((13, 0.2), (27, 0.3), (41, 0.9), (55, 0.95)):
            self.point(K1, day, risk)
        body = self.advisor.get(PATH1 + "/trajectory").json()
        self.assertEqual([p["cutoff_day"] for p in body["points"]], [13, 27])
        self.assertEqual(body["trend"], "rising")
        with self.factory() as session:
            self.assertEqual(scored_series(session, {K1}),
                             {K1: [0.2, 0.3]})

    def test_only_stored_points_and_trend_needs_two_scored_points(self):
        self.current_day(55)
        self.point(K1, 13, 0.4)
        self.point(K1, 41, None, status="insufficient_data")
        response = self.advisor.get(PATH1 + "/trajectory")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual([p["cutoff_day"] for p in body["points"]], [13, 41])
        self.assertEqual([p["week"] for p in body["points"]], [2, 6])
        self.assertEqual([p["risk_level"] for p in body["points"]],
                         ["Trung bình", "Cần xem xét thủ công"])
        self.assertEqual(body["trend"], "unknown")
        self.assertEqual(self.audits("trajectory_read"), 1)

    def test_rising_flat_falling(self):
        self.current_day(55)
        self.point(K1, 13, 0.40)
        self.point(K1, 27, 0.45)
        self.assertEqual(self.trend(), "flat")  # exactly 0.05
        self.point(K1, 41, 0.6)
        self.assertEqual(self.trend(), "rising")
        self.point(K1, 55, 0.2)
        self.assertEqual(self.trend(), "falling")

    def test_weekly_points_are_all_returned_and_trend_uses_the_latest_two(self):
        self.current_day(55)
        days = [13, 27, 34, 41, 48, 55]
        for day, risk in zip(reversed(days), (0.7, 0.5, 0.5, 0.5, 0.5, 0.4)):  # newest first
            self.point(K1, day, risk)
        body = self.advisor.get(PATH1 + "/trajectory").json()
        self.assertEqual([p["cutoff_day"] for p in body["points"]], days)
        self.assertEqual([p["week"] for p in body["points"]], [2, 4, 5, 6, 7, 8])
        self.assertEqual(body["trend"], "rising")

    def test_unknown_student_is_forbidden(self):
        response = self.advisor.get("/predictions/BBB/2014B/ffffffffffffffff/trajectory")
        self.assertEqual(response.status_code, 403)


class DailyCutoffReadTests(InsightsCase):
    def test_reads_work_when_predictions_have_different_cutoff_days(self):
        for number, day in ((1, 13), (2, 34), (3, 55)):
            self.prediction(_key(number), 0.8)
            with self.factory.begin() as session:
                row = session.get(MLPrediction, _key(number))
                row.cutoff_day = day
                row.features_json = '{"n_clicks_before_cutoff": 0, "click_trend_w3_w4": -5, "n_clicks_last_14d": 0}'
        body = self.advisor.get("/priority-list").json()
        self.assertEqual({item["cutoff_day"] for item in body["items"]}, {13, 34, 55})
        for path in ("/predictions", "/predictions/stats",
                     "/predictions/BBB/2014B/0000000000000003"):
            response = self.advisor.get(path)
            self.assertEqual(response.status_code, 200, f"{path}: {response.text}")
        self.assertEqual(len(self.advisor.get("/predictions").json()["items"]), 3)


class PriorityListTests(InsightsCase):
    def test_priority_list_has_no_capacity_limit(self):
        keys = [_key(n) for n in range(100, 120)]
        for key in keys:
            self.prediction(key, 0.8)
        response = self.advisor.get("/priority-list")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["items"]), 20)
        self.assertNotIn("capacity", response.json())
        self.assertNotIn("/me/capacity", self.advisor.get("/openapi.json").json()["paths"])

    def test_saved_capacity_is_per_advisor_and_can_be_overridden(self):
        paths = self.advisor.get('/openapi.json').json()['paths']
        self.assertNotIn('/me/capacity', paths)
        parameters = paths['/priority-list']['get']['parameters']
        self.assertNotIn('capacity', [parameter['name'] for parameter in parameters])

    def test_advisor_priority_omits_model_numbers(self):
        self.assign(K1)
        item = self.advisor.get("/priority-list").json()["items"][0]
        self.assertNotIn("risk_score", item)
        self.assertNotIn("threshold", item)
        self.assertIn("risk_level", item)

    def test_priority_metadata_tracks_current_prediction_run(self):
        self.assign(K1)
        self.assertEqual(self.advisor.post(PATH1 + "/deferrals", json={
            "reason_code": "overloaded",
        }).status_code, 201)
        self.assertEqual(self.advisor.post(PATH1 + "/assessments", json={
            "verdict": "agree",
        }).status_code, 201)
        item = self.advisor.get("/priority-list").json()["items"][0]
        self.assertEqual(item["cutoff_day"], 27)
        self.assertTrue(item["scored_at"])
        self.assertEqual(item["last_deferral"]["reason_code"], "overloaded")
        self.assertEqual(item["last_assessment"]["verdict"], "agree")
        with self.factory.begin() as session:
            session.get(MLPrediction, K1).run_id = "new-run"
        item = self.advisor.get("/priority-list").json()["items"][0]
        self.assertIsNone(item["last_deferral"])
        self.assertIsNone(item["last_assessment"])

    def test_disagreement_suppresses_only_current_run(self):
        self.assign(K1)
        response = self.advisor.post(PATH1 + "/assessments", json={
            "verdict": "disagree", "reason_code": "data_incomplete",
        })
        self.assertEqual(response.status_code, 201, response.text)
        self.assertNotIn(K1[2], {i["student_key"] for i in self.advisor.get(
            "/priority-list", params={"capacity": 100}).json()["items"]})
        with self.factory.begin() as session:
            session.get(MLPrediction, K1).run_id = "new-run"
        self.assertIn(K1[2], {i["student_key"] for i in self.advisor.get(
            "/priority-list", params={"capacity": 100}).json()["items"]})

    def test_supported_deferral_hides_until_new_run(self):
        self.assign(K1)
        self.assertEqual(self.advisor.post(PATH1 + "/deferrals", json={
            "reason_code": "already_supported",
        }).status_code, 201)
        self.assertNotIn(K1[2], {item["student_key"] for item in
                                 self.advisor.get("/priority-list").json()["items"]})
        with self.factory.begin() as session:
            session.get(MLPrediction, K1).run_id = "new-run"
        self.assertIn(K1[2], {item["student_key"] for item in
                              self.advisor.get("/priority-list").json()["items"]})

    def test_only_high_and_medium_appear(self):
        low, medium, high = (_key(n) for n in (40, 41, 42))
        self.prediction(low, 0.34)
        self.prediction(medium, 0.35)
        self.prediction(high, 0.5)
        items = self.advisor.get("/priority-list", params={"capacity": 100}).json()["items"]
        keys = {item["student_key"] for item in items}
        self.assertNotIn(low[2], keys)
        self.assertTrue({medium[2], high[2]} <= keys)

    def test_overdue_then_risk_with_rising_ties_and_separate_review(self):
        plain, rising, overdue, recent, review = (_key(n) for n in (3, 4, 5, 6, 7))
        self.assign(K1)
        self.assign(K2)
        self.prediction(plain, 0.7)
        self.prediction(rising, 0.7)
        self.prediction(overdue, 0.1)
        self.prediction(recent, 0.99)
        self.prediction(review, 0.95, status="manual_review")
        self.point(rising, 13, 0.3)
        self.point(rising, 27, 0.7)
        self.contact(overdue, status="planned", follow_up=_today() - timedelta(days=2))
        self.contact(recent)
        self.contact(K1, days_ago=8)  # older than 7 days: listed again

        response = self.advisor.get("/priority-list", params={"capacity": 3})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual([i["student_key"] for i in body["items"]], [overdue[2], K1[2], rising[2], plain[2]])
        self.assertEqual([i["rank"] for i in body["items"]], [1, 2, 3, 4])
        self.assertEqual(body["items"][0]["category"], "follow_up_due")
        self.assertIn("Quá hạn theo dõi 2 ngày", body["items"][0]["reasons"][0])
        self.assertIn("Rủi ro đang tăng so với mốc trước", body["items"][2]["reasons"])
        self.assertEqual(body["follow_up_total"], 1)
        separate = {i["student_key"]: i for i in body["needs_review"]["items"]}
        self.assertEqual(set(separate), {review[2], K2[2]})
        self.assertEqual(separate[review[2]]["risk_level"], "Cần xem xét thủ công")
        self.assertEqual(body["needs_review"]["total"], 2)

    def test_assigned_me_is_honoured(self):
        self.assertEqual(self.advisor.get("/priority-list", params={"assigned": "me"}).json()["items"], [])
        self.assign()
        items = self.advisor.get("/priority-list", params={"assigned": "me"}).json()["items"]
        self.assertEqual([i["student_key"] for i in items], [K1[2]])


class ContactSuppressionTests(InsightsCase):
    """F6: which students the latest contact record keeps off the list."""

    def listed(self, client=None):
        body = (client or self.advisor).get("/priority-list", params={"capacity": 100}).json()
        return {item["student_key"]: item for item in body["items"]}

    def student(self, number, **contact):
        key = _key(number)
        self.prediction(key, 0.6)
        if contact:
            self.contact(key, **contact)
        return key[2]

    def test_contacted_and_closed_use_contacted_at(self):
        recent = self.student(3, days_ago=6)
        old = self.student(4, days_ago=8)
        edited = self.student(5, days_ago=8)
        with self.factory.begin() as session:  # a later edit of the record
            row = session.scalars(select(Intervention).where(Intervention.student_key == edited)).one()
            row.updated_at = NOW
        closed_recent = self.student(6, status="closed", contacted_at=NOW - timedelta(days=2))
        closed_old = self.student(7, status="closed", contacted_at=NOW - timedelta(days=9))
        closed_never = self.student(8, status="closed", follow_up=_today() + timedelta(days=5))
        listed = self.listed()
        self.assertNotIn(recent, listed)
        self.assertNotIn(closed_recent, listed)
        for key in (old, edited, closed_old, closed_never):
            self.assertIn(key, listed)
        self.assertIn("Chưa được liên hệ trong 7 ngày qua", listed[old]["reasons"])

    def test_no_response_comes_back_after_two_days(self):
        waiting = self.student(3, status="no_response", days_ago=1)
        back = self.student(4, status="no_response", days_ago=3)
        listed = self.listed()
        self.assertNotIn(waiting, listed)
        self.assertIn("Chưa phản hồi lần liên hệ trước", listed[back]["reasons"])

    def test_future_follow_up_and_planned_without_date(self):
        future = self.student(3, status="planned", follow_up=_today() + timedelta(days=1))
        open_future = self.student(4, days_ago=30, follow_up=_today() + timedelta(days=1))
        undated = self.student(5, status="planned")
        listed = self.listed()
        self.assertNotIn(future, listed)
        self.assertNotIn(open_future, listed)
        self.assertIn("Đã lên kế hoạch liên hệ, chưa thực hiện", listed[undated]["reasons"])

    def test_latest_record_of_any_advisor_decides(self):
        contacted_by_other = self.student(3, days_ago=3, status="no_response")
        self.contact(_key(3), days_ago=1, advisor=OTHER)
        replaced = self.student(4, days_ago=3)
        self.contact(_key(4), status="planned", days_ago=1, advisor=OTHER)
        listed = self.listed()
        self.assertNotIn(contacted_by_other, listed)
        self.assertIn(replaced, listed)
        self.assertNotIn("Chưa được liên hệ trong 7 ngày qua", listed[replaced]["reasons"])

    def test_due_today_and_overdue_lead_and_closed_never_does(self):
        today = self.student(3, follow_up=_today())
        late = self.student(4, status="no_response", follow_up=_today() - timedelta(days=1))
        closed = self.student(5, status="closed", follow_up=_today())
        body = self.advisor.get("/priority-list", params={"capacity": 100}).json()
        due = [i for i in body["items"] if i["category"] == "follow_up_due"]
        self.assertEqual([i["student_key"] for i in due], [late, today])
        self.assertIn("Đến hạn theo dõi hôm nay", due[1]["reasons"][0])
        self.assertEqual(body["follow_up_total"], 2)
        by_key = {i["student_key"]: i for i in body["items"]}
        self.assertEqual(by_key[closed]["category"], "not_recently_contacted")

    def test_windows_are_settings(self):
        contacted = self.student(3, days_ago=2)
        silent = self.student(4, status="no_response", days_ago=3)
        client = self.client(
            ADVISOR, "advisor",
            priority_contacted_suppress_days=1, priority_no_response_suppress_days=5,
        )
        listed = self.listed(client)
        self.assertIn(contacted, listed)
        self.assertNotIn(silent, listed)


class FeedbackTests(InsightsCase):
    def assessment(self, number, verdict, reason=None, run="run-1", risk=0.9, module="BBB"):
        with self.factory.begin() as session:
            session.add(PredictionAssessment(
                code_module=module, code_presentation="2014B", student_key=f"{number:016d}",
                advisor_id=ADVISOR, verdict=verdict, reason=reason, prediction_run_id=run,
                model_version="m1", risk_score=risk, threshold=0.5, created_at=NOW))

    def test_small_groups_have_counts_but_no_percentages(self):
        for number in range(9):
            self.assessment(number, "agree")
        self.assessment(9, "disagree", reason="=SUM(A1)")
        self.assessment(0, "agree", module="CCC", risk=0.4)
        # A later opinion on the same run replaces the earlier one in the summary.
        self.assessment(0, "agree", module="CCC", risk=0.4)
        with self.factory.begin() as session:
            brief = Brief(code_module="BBB", code_presentation="2014B", student_key=K1[2], version=1,
                          content={}, citations=[], status="accepted", created_at=NOW)
            session.add(brief)
            session.flush()
            session.add(Decision(decision_id=1, brief_id=brief.brief_id, user_id=ADVISOR,
                                 action="accept", feedback="secret feedback", decided_at=NOW))
            session.add(AuditLog(user_id=ADVISOR, action="brief_edit", entity="brief",
                                 entity_id=str(brief.brief_id), payload={}, at=NOW))
        self.contact(K1, note="secret note", outcome="secret outcome")

        response = self.admin.get("/feedback/summary")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        modules = {g["code_module"]: g for g in body["assessments"]["by_module"]}
        self.assertEqual((modules["BBB"]["total"], modules["BBB"]["disagree_rate"]), (10, 0.1))
        self.assertEqual((modules["CCC"]["total"], modules["CCC"]["agree_rate"]), (1, None))
        bands = {g["risk_band"]: g["total"] for g in body["assessments"]["by_risk_band"]}
        self.assertEqual(bands, {"at_or_above_threshold": 10, "near_threshold": 1})
        self.assertEqual(body["disagreement_reasons"]["items"][0]["reason"], "=SUM(A1)")
        self.assertEqual(body["brief_decisions"], {"accept": 1, "reject": 0, "edit": 1})
        self.assertEqual(body["interventions"]["by_status"], {"contacted": 1})
        self.assertEqual(body["interventions"]["with_outcome"], 1)
        self.assertNotIn("secret", response.text)

        export = self.admin.get("/feedback/export.csv")
        self.assertEqual(export.status_code, 200, export.text)
        text = export.content.decode("utf-8-sig")
        self.assertNotIn("secret", text)
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows), 15)
        self.assertIn("'=SUM(A1)", [row["Lý do"] for row in rows])
        self.assertEqual(self.audits("feedback_export"), 1)

    def test_admin_only(self):
        self.assertEqual(self.advisor.get("/feedback/summary").status_code, 403)
        self.assertEqual(self.advisor.get("/feedback/export.csv").status_code, 403)
        self.assertEqual(self.admin.get("/feedback/summary").json()["assessments"]["overall"]["total"], 0)


class CoverageContractTests(InsightsCase):
    def test_complementary_suppression_and_counts(self):
        for number in range(10):
            self.prediction(("CCC", "2014B", f"{number:016d}"), 0.9, assign=False)
        body = self.manager.get("/coverage/summary").json()
        self.assertEqual(body["totals"]["students"], 12)
        # BBB (2 students) is small; CCC (10) is hidden only so that 12 - 10 cannot be read.
        modules = {row["code_module"]: row for row in body["by_module"]}
        self.assertTrue(all(row["students"] is None for row in modules.values()))
        self.assertEqual(modules["BBB"]["suppressed_reasons"]["students"], "small")
        self.assertEqual(modules["CCC"]["suppressed_reasons"]["students"], "complementary")
        self.assertEqual((modules["BBB"]["suppressed"], modules["CCC"]["suppressed"]), (True, False))
        admin = self.admin.get("/coverage/summary").json()
        self.assertEqual(admin["totals"]["needing_contact"], 11)

    def test_manager_filtered_small_group_and_csv_are_suppressed(self):
        response = self.manager.get("/coverage/summary", params={"code_module": "BBB"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["min_group_size"], 10)
        self.assertTrue(body["totals"]["suppressed"])
        self.assertIsNone(body["totals"]["students"])
        export = self.manager.get("/coverage/export.csv", params={"code_module": "BBB"})
        self.assertEqual(export.status_code, 200, export.text)
        self.assertNotIn(K1[2], export.text)
        self.assertEqual(self.audits("coverage_export"), 1)
        self.assertEqual(self.advisor.get("/coverage/export.csv").status_code, 403)


class CoverageCellPrivacyTests(InsightsCase):
    def csv_rows(self, params=None):
        text = self.manager.get('/coverage/export.csv', params=params or {}).content.decode('utf-8-sig')
        return list(csv.DictReader(io.StringIO(text)))

    def test_module_views_and_csv_agree_with_the_unfiltered_table(self):
        for number in range(20):
            self.prediction(('CCC', '2014B', f'{number:016d}'), 0.9, assign=False)
        unfiltered = self.manager.get('/coverage/summary').json()
        self.assertEqual(unfiltered['totals']['students'], 22)
        for row in unfiltered['by_module']:
            view = self.manager.get('/coverage/summary',
                                    params={'code_module': row['code_module']}).json()['totals']
            self.assertEqual(view, {k: v for k, v in row.items() if k != 'code_module'})
            self.assertIsNone(view['students'])
        marks = [r['students'] for r in self.csv_rows() if r['group'] == 'module']
        self.assertEqual(sorted(marks), sorted(['<10', 'ẩn']))
        self.assertTrue(all(value != '' for r in self.csv_rows() for key, value in r.items()
                            if key not in ('code_module', 'advisor_id', 'advisor_name')))

    def test_zero_counts_are_shown(self):
        for number in range(20):
            self.prediction(_key(number), 0.9, assign=False)
        body = self.manager.get('/coverage/summary').json()
        self.assertEqual(body['totals']['open_cases'], 0)
        self.assertEqual(body['totals']['closed_by_outcome']['resolved'], 0)
        row = self.csv_rows()[0]
        self.assertEqual((row['open_cases'], row['resolved']), ('0', '0'))

    def test_outcome_cells_protect_breakdown_and_csv(self):
        for number in range(20):
            self.prediction(_key(number), 0.9)
        self.contact(K1, status='closed', outcome_code='resolved')
        body = self.manager.get('/coverage/summary').json()
        self.assertIsNone(body['totals']['closed_by_outcome']['resolved'])
        self.assertEqual(body['totals']['suppressed_reasons']['closed_by_outcome.resolved'], 'small')
        self.assertEqual(self.csv_rows()[0]['resolved'], '<10')

    def test_overlapping_filters_cannot_reveal_small_difference(self):
        for number in range(10):
            self.prediction(('CCC', '2014J', f'{number:016d}'), 0.9, assign=False)
            self.prediction(('DDD', '2014B', f'{number:016d}'), 0.9, assign=False)
        self.prediction(('CCC', '2014B', '9999999999999999'), 0.9, assign=False)
        module = self.manager.get('/coverage/summary', params={'code_module': 'CCC'}).json()
        intersection = self.manager.get('/coverage/summary', params={
            'code_module': 'CCC', 'code_presentation': '2014J'}).json()
        self.assertTrue(module['totals']['students'] is None or
                        intersection['totals']['students'] is None)

    def test_small_cell_does_not_mark_visible_row_suppressed(self):
        for number in range(20):
            self.prediction(_key(number), 0.9)
        self.contact(K1)
        body = self.manager.get('/coverage/summary').json()
        total = body['totals']
        self.assertFalse(total['suppressed'])
        self.assertEqual(total['students'], 22)
        self.assertIsNone(total['contacted_last_7d'])
        row = next(csv.DictReader(io.StringIO(self.manager.get(
            '/coverage/export.csv').content.decode('utf-8-sig'))))
        self.assertEqual(row['suppressed'], 'False')
        self.assertEqual(row['contacted_last_7d'], '<10')

    def test_small_student_group_hides_small_counts_and_keeps_zeros(self):
        row = self.manager.get('/coverage/summary', params={'code_module': 'BBB'}).json()['totals']
        self.assertTrue(row['suppressed'])
        self.assertIsNone(row['students'])
        self.assertEqual(row['suppressed_reasons']['students'], 'small')
        counts = [row[field] for field in (
            'students', 'needing_contact', 'not_yet_contacted', 'needs_review',
            'follow_ups_overdue', 'contacted_last_7d', 'open_cases')]
        counts += row['closed_by_outcome'].values()
        self.assertTrue(all(value is None or value == 0 or value >= 10 for value in counts))
        self.assertEqual(row['follow_ups_overdue'], 0)

    def test_small_contact_complement_is_suppressed(self):
        self.assign(K1)
        self.assign(K2)
        self.contact(K1)
        for number in range(10):
            self.prediction(_key(number), 0.9)
        for number in range(10, 20):
            self.prediction(_key(number), 0.1)

        for params in ({}, {"code_module": "BBB"}, {"code_presentation": "2014B"}):
            with self.subTest(params=params):
                response = self.manager.get("/coverage/summary", params=params)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                groups = [body["totals"], *body["by_module"], *body["by_advisor"]]
                for row in groups:
                    self.assertTrue(row["students"] is None or not row["suppressed"])
                    self.assertIsNone(row["not_yet_contacted"])
                # BBB is the only module, so every filter shows the same published total.
                self.assertEqual(body["totals"]["needing_contact"], 11)

                export = self.manager.get("/coverage/export.csv", params=params)
                self.assertEqual(export.status_code, 200, export.text)
                rows = list(csv.DictReader(io.StringIO(export.content.decode("utf-8-sig"))))
                self.assertEqual(len(rows), len(groups))
                self.assertTrue(all(row["not_yet_contacted"] in ("<10", "ẩn") for row in rows))

                admin = self.admin.get("/coverage/summary", params=params).json()["totals"]
                self.assertEqual((admin["needing_contact"], admin["not_yet_contacted"]), (11, 10))

    def test_small_cells_and_filtered_totals_are_hidden_in_json_and_csv(self):
        for number in range(10):
            self.prediction(("CCC", "2014B", f"{number:016d}"), 0.9, assign=False)
        summary = self.manager.get("/coverage/summary").json()
        self.assertIsNone(summary["totals"]["needs_review"])
        filtered = self.manager.get("/coverage/summary", params={"code_module": "CCC"}).json()
        self.assertIsNone(filtered["totals"]["students"])
        rows = list(csv.DictReader(io.StringIO(self.manager.get(
            "/coverage/export.csv", params={"code_module": "CCC"}
        ).content.decode("utf-8-sig"))))
        total = next(row for row in rows if row["group"] == "total")
        self.assertEqual(total["students"], "ẩn")

    def test_filtered_safe_and_small_complements(self):
        for number in range(10):
            self.prediction(("CCC", "2014J", f"{number:016d}"), 0.9, assign=False)
            self.prediction(("CCC", "2014B", f"{number:016d}"), 0.9, assign=False)
            self.prediction(("DDD", "2014B", f"{number:016d}"), 0.9, assign=False)

        # Only the current presentation counts: 2 (BBB) + 10 + 10, never the 2014J rows.
        self.assertEqual(self.manager.get("/coverage/summary").json()["totals"]["students"], 22)
        hidden = []
        for module in ("BBB", "CCC", "DDD"):
            params = {"code_module": module}
            total = self.manager.get("/coverage/summary", params=params).json()["totals"]
            if total["students"] is None:
                hidden.append(module)
            else:
                self.assertEqual(total["students"], 10)
        # The small module is never the only hidden one.
        self.assertEqual(len(hidden), 2)
        self.assertIn("BBB", hidden)


del WorkflowCase  # do not collect the base class a second time

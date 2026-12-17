"""BE-20: open alerts survive the weekly re-score (board and priority list)."""
from datetime import datetime, timedelta, timezone

from test_advisor_workflow import ADVISOR
from test_insights import NOW, InsightsCase, _key

from learnguard_backend.db.entities import (
    MLPrediction,
    MLRiskTrajectory,
    PredictionAssessment,
    StudentDeferral,
    StudentPerson,
)


class WeeklyBacklogTests(InsightsCase):
    def alerted(self, n, risk=0.9):
        key = _key(n)
        self.prediction(key, risk)
        self.point(key, 27, risk)
        with self.factory.begin() as session:
            session.add(StudentPerson(student_key=key[2], person_key=f"p{n:015d}"))
        return key

    def week(self, key, day, risk):
        self.point(key, day, risk)
        with self.factory.begin() as session:
            row = session.get(MLPrediction, key)
            row.risk_score, row.cutoff_day, row.run_id = risk, day, f"week-{day}"
            row.scored_at = datetime.now(timezone.utc)
            session.get(MLRiskTrajectory, (*key, day)).scored_at = row.scored_at

    def decide(self, model, key, **fields):
        with self.factory.begin() as session:
            session.add(model(
                code_module=key[0], code_presentation=key[1], student_key=key[2], advisor_id=ADVISOR,
                prediction_run_id="run-1", model_version="m1", risk_score=0.9, threshold=0.5,
                created_at=datetime.now(timezone.utc), **fields))

    def listed(self):
        body = self.client(ADVISOR, "advisor").get("/priority-list?assigned=me").json()
        return {int(i["student_key"]): (i.get("alert_state"), i.get("weeks_open")) for i in body["items"]}

    def board(self):
        columns = self.client(ADVISOR, "advisor").get("/me/board").json()["columns"]
        return {int(i["person_key"][1:]): (column, i) for column, items in columns.items() for i in items}

    def test_baseline_has_no_alert_fields(self):
        self.alerted(1)
        self.assertEqual(self.listed(), {1: (None, None)})
        self.assertIsNone(self.board()[1][1]["alert_state"])

    def test_states_order_and_no_scores(self):
        below, carried, rising = self.alerted(1), self.alerted(2), self.alerted(3, 0.4)
        new = _key(4)
        self.alerted(4, 0.1)
        self.assertEqual(set(self.board()), {1, 2, 3})
        for key, risk in ((below, 0.1), (carried, 0.9), (rising, 0.9), (new, 0.6)):
            self.week(key, 34, risk)
        self.assertEqual(list(self.listed().items()), [
            (3, ("escalated", 1)), (4, ("new", 0)), (2, ("carried", 1)), (1, ("below_threshold", 1))])
        # Same board day: the weekly run alone refreshes the board and keeps every case open.
        board = self.board()
        self.assertEqual({n: item["alert_state"] for n, (column, item) in board.items() if column != "done"},
                         {1: "below_threshold", 2: "carried", 3: "escalated", 4: "new"})
        self.assertEqual([n for n, _ in sorted(board.items(), key=lambda e: e[1][1]["position"])], [3, 4, 2, 1])
        self.assertNotIn("risk_score", str(board))
        self.assertNotIn("'threshold':", str(board))

    def test_handled_stays_handled_until_the_level_rises(self):
        contacted, disagreed, deferred = self.alerted(1, 0.4), self.alerted(2, 0.4), self.alerted(3, 0.4)
        self.board()
        self.contact(contacted)
        self.decide(PredictionAssessment, disagreed, verdict="disagree", reason_code="other", reason="x")
        self.decide(StudentDeferral, deferred, reason_code="not_needed", prediction_status="scored")
        # The decisions were taken at the near-threshold level.
        with self.factory.begin() as session:
            for model in (PredictionAssessment, StudentDeferral):
                for row in session.query(model):
                    row.risk_score = 0.4
        for key in (contacted, disagreed, deferred):
            self.week(key, 34, 0.45)
        self.assertEqual(self.listed(), {})
        self.assertEqual({column for column, _ in self.board().values()}, {"done"})
        for key in (contacted, disagreed, deferred):
            self.week(key, 41, 0.9)
        self.assertEqual({n: state for n, (state, _) in self.listed().items()},
                         {1: "escalated", 2: "escalated", 3: "escalated"})

    def test_reopened_case_stays_open_when_the_level_drops_again(self):
        key = self.alerted(1, 0.4)
        self.board()
        self.contact(key)
        self.week(key, 34, 0.9)
        self.assertEqual(self.listed(), {1: ("escalated", 1)})
        self.week(key, 41, 0.4)  # back to the level at handling; the board was not opened in week 34
        self.assertEqual(self.listed(), {1: ("carried", 2)})
        self.assertNotEqual(self.board()[1][0], "done")
        self.week(key, 48, 0.1)
        self.assertEqual(self.listed(), {1: ("below_threshold", 3)})
        self.contact(key, contacted_at=datetime.now(timezone.utc))
        self.assertEqual(self.listed(), {})

    def test_handling_level_is_taken_when_the_student_was_reached(self):
        key = self.alerted(1, 0.4)
        self.week(key, 34, 0.9)
        # Planned before week 34, reached after it: the advisor acted on the higher level.
        planned_at = NOW - timedelta(days=1)
        self.contact(key, days_ago=1, contacted_at=datetime.now(timezone.utc))
        with self.factory.begin() as session:
            session.get(MLRiskTrajectory, (*key, 27)).scored_at = planned_at - timedelta(days=1)
        self.assertEqual(self.listed(), {})

    def test_planned_or_unanswered_contact_keeps_the_case_open(self):
        planned, unanswered = self.alerted(1), self.alerted(2)
        self.board()
        self.contact(planned, status="planned")
        self.contact(unanswered, status="no_response")
        for key in (planned, unanswered):
            self.week(key, 34, 0.9)
        self.assertEqual(self.listed(), {1: ("carried", 1), 2: ("carried", 1)})
        self.assertNotIn("done", {column for column, _ in self.board().values()})

    def test_due_follow_up_still_returns(self):
        key = self.alerted(1)
        self.contact(key, follow_up=NOW.date() - timedelta(days=1))
        self.week(key, 34, 0.1)
        self.assertEqual(self.listed(), {1: (None, None)})

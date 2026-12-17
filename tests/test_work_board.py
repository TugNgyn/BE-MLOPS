"""BOARD-01-be: advisor work board rules, authorization, demo clock and manager metrics.

Signals come from tiny OULAD CSV fixtures written to a temp directory. The course day
starts at 27; the admin advances the demo clock one day at a time.
"""
import csv
import io
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from test_advisor_workflow import ADVISOR, MANAGER, OTHER, WorkflowCase
from test_advisor_workflow import _today as today

from learnguard_backend.db.entities import (
    AdvisorAssignment,
    MLPrediction,
    StudentPerson,
    WorkItem,
    WorkItemEvent,
)
from learnguard_backend.services.student_keys import pseudonymous_key

MODULE, PRESENTATION = "AAA", "2014J"
SCORED = datetime(2026, 1, 1, tzinfo=timezone.utc)


def person_key(n: int) -> str:
    return f"p{n:015d}"


def student_id(n: int) -> int:
    return 1000 + n


def student_key(n: int) -> str:
    return pseudonymous_key(MODULE, PRESENTATION, student_id(n))


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(header)
        writer.writerows(rows)


class BoardCase(WorkflowCase):
    """People are numbered; ``clicks``, ``assessments`` and ``submissions`` drive the signals."""

    demo = True
    current_presentation = PRESENTATION

    def setUp(self):
        super().setUp()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.people: list[int] = []
        self.clicks: dict[int, list[int]] = {}
        self.assessments: list[tuple[int, str, int]] = []  # id, type, due day
        self.submissions: list[tuple[int, int, int, int]] = []  # assessment, person, day, score
        self.board_advisor = self.board_client(ADVISOR, "advisor")
        self.board_other = self.board_client(OTHER, "advisor")
        self.board_admin = self.board_client(1, "admin")
        self.board_manager = self.board_client(MANAGER, "manager")

    def board_client(self, user_id, role, **overrides):
        overrides.setdefault("oulad_data_dir", self.dir.name)
        overrides.setdefault("demo_clock", self.demo)
        return self.client(user_id, role, **overrides)

    def person(self, n, *, risk=None, active_until=None, advisor=ADVISOR):
        """Add one person with one module; ``active_until`` is the last day with a click."""
        self.people.append(n)
        if active_until is not None:
            self.clicks[n] = [active_until]
        with self.factory.begin() as session:
            session.add(MLPrediction(
                code_module=MODULE, code_presentation=PRESENTATION, student_key=student_key(n),
                split="validation", risk_score=risk, predicted_label=1 if risk else None,
                threshold=0.5, uncertainty=None, status="scored" if risk else "no_prediction",
                review_reason=None, model_version="m1", snapshot_version="s1", cutoff_day=27,
                top_signals_json="[]", features_json="{}", run_id="run-1", scored_at=SCORED))
            session.add(StudentPerson(student_key=student_key(n), person_key=person_key(n)))
            session.flush()
            session.add(AdvisorAssignment(
                code_module=MODULE, code_presentation=PRESENTATION, student_key=student_key(n),
                advisor_id=advisor, assigned_by=1, assigned_at=SCORED))

    def write_data(self):
        root = Path(self.dir.name)
        write_csv(root / "studentInfo.csv",
                  ["code_module", "code_presentation", "id_student", "final_result"],
                  [[MODULE, PRESENTATION, student_id(n), "Pass"] for n in self.people])
        rows = sorted((MODULE, PRESENTATION, student_id(n), 1, day, 3)
                      for n in self.people for day in self.clicks.get(n, []))
        write_csv(root / "studentVle.csv",
                  ["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"], rows)
        write_csv(root / "assessments.csv",
                  ["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"],
                  [[MODULE, PRESENTATION, a, kind, due, 10] for a, kind, due in self.assessments])
        write_csv(root / "studentAssessment.csv",
                  ["id_assessment", "id_student", "date_submitted", "is_banked", "score"],
                  [[a, student_id(n), day, 0, score] for a, n, day, score in self.submissions])
        # Fresh data under the same path must not hit a cached copy.
        for path in root.iterdir():
            stat = path.stat()
            import os
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + time.monotonic_ns() % 10**6 + 1))

    def board(self, client=None):
        response = (client or self.board_advisor).get("/me/board")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def column_of(self, board, n):
        for column, items in board["columns"].items():
            for item in items:
                if item["person_key"] == person_key(n):
                    return column, item
        return None, None

    def advance(self, days=1):
        while days:
            step = min(days, 7)
            response = self.board_admin.post("/admin/demo-clock/advance", json={"days": step})
            self.assertEqual(response.status_code, 200, response.text)
            days -= step

    def item_id(self, n):
        return self.column_of(self.board(), n)[1]["id"]

    def patch(self, n, client=None, **body):
        return (client or self.board_advisor).patch(f"/me/board/items/{self.item_id(n)}", json=body)


class SignalRuleTests(BoardCase):
    def test_signals_priority_and_columns(self):
        self.person(1, active_until=5)    # idle 22 days, missed deadline -> P1
        self.person(2, active_until=25)   # active, nothing due -> no item
        self.person(3, active_until=5)    # idle only -> P2
        self.person(4, active_until=26)   # active, low score submitted recently -> P1
        self.person(5, active_until=26, risk=0.9)  # model flag only -> P2
        self.person(6, active_until=26)   # missed deadline only -> P2
        self.assessments = [(1, "TMA", 20), (2, "TMA", 24), (3, "Exam", 26)]
        self.submissions = [
            (1, 2, 19, 80), (2, 2, 23, 90),
            (1, 3, 19, 80), (2, 3, 23, 90),
            (1, 4, 19, 80), (2, 4, 25, 30),   # low score, 2 days ago
            (1, 5, 19, 80), (2, 5, 23, 90),
            (2, 6, 23, 90),                   # skipped assessment 1
        ]
        self.write_data()
        board = self.board()
        self.assertEqual(board["course_day"], 27)
        self.assertEqual(self.column_of(board, 2)[0], None)
        expected = {
            1: ("today", "P1", ["idle14_missed"]), 4: ("today", "P1", ["low_score"]),
            3: ("week", "P2", ["idle14"]), 5: ("week", "P2", ["model_flag"]),
            6: ("week", "P2", ["missed_deadline"]),
        }
        for n, (column, priority, codes) in expected.items():
            found, item = self.column_of(board, n)
            self.assertEqual((found, item["priority"]), (column, priority), n)
            self.assertEqual([r["code"] for r in item["reasons"]], codes, n)
            self.assertTrue(all(r["label"] for r in item["reasons"]))
            self.assertEqual(item["source"], "system")
        self.assertEqual(board["totals"], {"today": 2, "week": 3, "backlog": 0, "snoozed": 0, "done": 0})

    def test_exam_does_not_count_as_missed_deadline(self):
        self.person(1, active_until=26)
        self.assessments = [(1, "Exam", 20)]
        self.write_data()
        self.assertIsNone(self.column_of(self.board(), 1)[0])

    def test_follow_up_due_is_p1(self):
        self.person(1, active_until=26)
        self.write_data()
        key = student_key(1)
        path = f"/predictions/{MODULE}/{PRESENTATION}/{key}/interventions"
        created = self.board_advisor.post(path, json={
            "channel": "email", "status": "planned", "follow_up_date": str(today() + timedelta(days=1))})
        self.assertEqual(created.status_code, 201, created.text)
        self.assertIsNone(self.column_of(self.board(), 1)[0])
        # The follow-up is due once the board day reaches it.
        self.advance(1)
        found, item = self.column_of(self.board(), 1)
        self.assertEqual((found, item["priority"]), ("today", "P1"))
        self.assertEqual([r["code"] for r in item["reasons"]], ["follow_up_due"])

    def test_model_scores_never_in_board(self):
        self.person(1, active_until=5, risk=0.9)
        self.write_data()
        response = self.board_advisor.get("/me/board")
        for field in ('"risk_score"', '"threshold"', '"uncertainty"', '"model_version"', '"run_id"'):
            self.assertNotIn(field, response.text)

    def test_missing_dataset_keeps_model_flags(self):
        self.person(1, risk=0.9)
        client = self.board_client(ADVISOR, "advisor", oulad_data_dir="")
        board = client.get("/me/board").json()
        self.assertEqual(self.column_of(board, 1)[0], "week")


class PlacementRuleTests(BoardCase):
    def test_today_holds_at_most_eight_system_items(self):
        for n in range(1, 13):
            self.person(n, active_until=5)
        self.assessments = [(1, "TMA", 20)]
        self.write_data()
        board = self.board()
        self.assertEqual((board["totals"]["today"], board["totals"]["week"]), (8, 4))
        self.assertTrue(all(i["priority"] == "P1" for i in board["columns"]["week"]))

    def test_advisor_items_are_not_capped_and_not_counted(self):
        for n in range(1, 9):
            self.person(n, active_until=5)
        self.person(20, active_until=26)
        self.assessments = [(1, "TMA", 20)]
        self.submissions = [(1, 20, 19, 70)]
        self.write_data()
        self.board()
        created = self.board_advisor.post("/me/board/items", json={"person_key": person_key(20)})
        self.assertEqual(created.status_code, 201, created.text)
        board = self.board()
        self.assertEqual(board["totals"]["today"], 9)
        self.assertEqual(created.json()["source"], "advisor")
        self.assertEqual([r["code"] for r in created.json()["reasons"]], ["manual"])

    def test_touched_items_are_never_moved(self):
        self.person(1, active_until=5)
        self.assessments = [(1, "TMA", 20)]
        self.write_data()
        self.board()
        self.assertEqual(self.patch(1, column="backlog").status_code, 200)
        self.advance(8)
        found, _item = self.column_of(self.board(), 1)
        self.assertEqual(found, "backlog")

    def test_untouched_week_item_goes_to_backlog_after_seven_days(self):
        self.person(1, active_until=5)  # idle only: P2, in week
        self.write_data()
        self.assertEqual(self.column_of(self.board(), 1)[0], "week")
        self.advance(6)
        self.assertEqual(self.column_of(self.board(), 1)[0], "week")
        self.advance(1)
        self.assertEqual(self.column_of(self.board(), 1)[0], "backlog")

    def test_stale_label_after_fourteen_days(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        self.advance(13)
        self.assertNotIn("stale", self.column_of(self.board(), 1)[1]["labels"])
        self.advance(1)
        found, item = self.column_of(self.board(), 1)
        self.assertEqual(found, "backlog")
        self.assertIn("stale", item["labels"])
        self.assertEqual(item["age_days"], 14)

    def test_p1_in_week_is_promoted_when_today_has_room(self):
        for n in range(1, 10):
            self.person(n, active_until=5)
        self.assessments = [(1, "TMA", 20)]
        self.write_data()
        board = self.board()
        self.assertEqual((board["totals"]["today"], board["totals"]["week"]), (8, 1))
        waiting = board["columns"]["week"][0]["person_key"]
        self.assertEqual(self.board_advisor.patch(
            f"/me/board/items/{board['columns']['today'][0]['id']}",
            json={"dismiss_reason": "not_a_concern"}).status_code, 200)
        self.advance(1)
        board = self.board()
        self.assertIn(waiting, [i["person_key"] for i in board["columns"]["today"]])

    def test_pinned_item_stays_first_and_reorder(self):
        for n in (1, 2, 3):
            self.person(n, active_until=5)
        self.assessments = [(1, "TMA", 20)]
        self.write_data()
        self.board()
        self.assertEqual(self.patch(3, pinned=True).status_code, 200)
        today_items = self.board()["columns"]["today"]
        self.assertEqual(today_items[0]["person_key"], person_key(3))
        self.assertTrue(today_items[0]["pinned"])
        self.assertEqual(self.patch(1, position=0).status_code, 200)
        self.assertEqual(self.board()["columns"]["today"][0]["person_key"], person_key(1))
        self.advance(1)
        self.assertEqual(self.board()["columns"]["today"][0]["person_key"], person_key(1))


class LifecycleRuleTests(BoardCase):
    def test_untouched_recovered_item_closes_itself(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        self.clicks[1] = [5, 28]  # the student comes back on course day 28
        self.write_data()
        self.advance(1)
        board = self.board()
        found, item = self.column_of(board, 1)
        self.assertEqual((found, item["done_kind"]), ("done", "recovered"))

    def test_touched_recovered_item_only_gets_a_label(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        self.assertEqual(self.patch(1, column="backlog").status_code, 200)
        self.clicks[1] = [5, 28]
        self.write_data()
        self.advance(1)
        found, item = self.column_of(self.board(), 1)
        self.assertEqual(found, "backlog")
        self.assertIn("recovered", item["labels"])
        self.assertIsNone(item["done_kind"])

    def test_worsened_label_and_priority(self):
        self.person(1, active_until=5)
        self.assessments = [(1, "TMA", 29)]
        self.write_data()
        self.assertEqual(self.column_of(self.board(), 1)[1]["priority"], "P2")
        self.assertEqual(self.patch(1, column="backlog").status_code, 200)
        self.advance(2)  # course day 29: the deadline passes without a submission
        found, item = self.column_of(self.board(), 1)
        self.assertEqual((found, item["priority"]), ("backlog", "P1"))
        self.assertIn("worsened", item["labels"])

    def test_snooze_returns_on_its_day_by_priority(self):
        self.person(1, active_until=5)  # P1
        self.person(2, active_until=5)  # P2
        self.assessments = [(1, "TMA", 20)]
        self.submissions = [(1, 2, 19, 70)]
        self.write_data()
        self.board()
        until = str(today() + timedelta(days=2))
        for n in (1, 2):
            self.assertEqual(self.patch(n, snoozed_until=until).status_code, 200)
        board = self.board()
        self.assertEqual(board["totals"]["snoozed"], 2)
        self.assertEqual(self.column_of(board, 1)[1]["snoozed_until"], until)
        self.advance(1)
        self.assertEqual(self.board()["totals"]["snoozed"], 2)
        self.advance(1)
        board = self.board()
        self.assertEqual(self.column_of(board, 1)[0], "today")
        self.assertEqual(self.column_of(board, 2)[0], "week")

    def test_snooze_validation(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        for bad in (str(today()), str(today() - timedelta(days=1)), str(today() + timedelta(days=366))):
            self.assertEqual(self.patch(1, snoozed_until=bad).status_code, 422, bad)
        self.assertEqual(self.patch(1, column="snoozed").status_code, 422)
        self.assertEqual(self.patch(1, snoozed_until=str(today() + timedelta(days=365))).status_code, 200)

    def test_dismiss_rules_and_suppression(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        self.assertEqual(self.patch(1, dismiss_reason="other").status_code, 422)
        self.assertEqual(self.patch(1, dismiss_reason="other", dismiss_note="  ").status_code, 422)
        self.assertEqual(self.patch(1, dismiss_reason="bogus").status_code, 422)
        self.assertEqual(self.patch(1, dismiss_reason="not_a_concern", column="today").status_code, 422)
        response = self.patch(1, dismiss_reason="other", dismiss_note="Đã nghỉ học")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((response.json()["column"], response.json()["done_kind"]), ("done", "dismissed"))
        self.assertEqual(response.json()["dismiss_reason"], "other")
        # A dismissed person stays off the board for 14 days.
        self.advance(7)
        self.assertEqual(self.column_of(self.board(), 1)[1]["done_kind"], "dismissed")
        self.assertEqual(self.board()["totals"]["week"], 0)
        self.advance(7)
        found, item = self.column_of(self.board(), 1)
        self.assertEqual((found, item["done_kind"]), ("week", None))

    def test_done_items_visible_for_fourteen_days(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        self.assertEqual(self.patch(1, column="done").status_code, 200)
        self.assertEqual(self.board()["totals"]["done"], 1)
        self.assertEqual(self.column_of(self.board(), 1)[1]["done_kind"], "closed")
        self.advance(15)
        board = self.board()
        self.assertEqual(board["totals"]["done"], 0)
        self.assertEqual(self.column_of(board, 1)[0], "week")  # a closed person can return

    def test_status_update_moves_the_open_item(self):
        for n in (1, 2, 3):
            self.person(n, active_until=5)
        self.write_data()
        self.board()
        base = f"/predictions/{MODULE}/{PRESENTATION}/"
        closed = self.board_advisor.post(base + student_key(1) + "/interventions", json={
            "channel": "email", "status": "closed", "outcome_code": "resolved"})
        self.assertEqual(closed.status_code, 201, closed.text)
        contacted = self.board_advisor.post(base + student_key(2) + "/interventions", json={
            "channel": "phone", "status": "contacted"})
        self.assertEqual(contacted.status_code, 201, contacted.text)
        until = today() + timedelta(days=3)
        planned = self.board_advisor.post(base + student_key(3) + "/interventions", json={
            "channel": "phone", "status": "planned", "follow_up_date": str(until)})
        self.assertEqual(planned.status_code, 201, planned.text)
        board = self.board()
        self.assertEqual(self.column_of(board, 1)[1]["done_kind"], "closed")
        self.assertEqual(self.column_of(board, 2)[1]["done_kind"], "contacted")
        found, item = self.column_of(board, 3)
        self.assertEqual((found, item["snoozed_until"]), ("snoozed", str(until)))

    def test_contacted_person_is_suppressed_for_seven_days(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        path = f"/predictions/{MODULE}/{PRESENTATION}/{student_key(1)}/interventions"
        self.assertEqual(self.board_advisor.post(path, json={
            "channel": "phone", "status": "contacted"}).status_code, 201)
        self.advance(3)
        self.assertEqual(self.board()["totals"]["week"], 0)
        self.advance(4)
        self.assertEqual(self.column_of(self.board(), 1)[0], "week")

    def test_reassignment_moves_and_closes_items(self):
        self.person(1, active_until=5)
        self.person(2, active_until=5)
        self.write_data()
        self.board()
        self.assertEqual(self.patch(1, column="backlog").status_code, 200)
        moved = self.admin.put("/assignments", json={"advisor_id": OTHER, "students": [
            {"code_module": MODULE, "code_presentation": PRESENTATION, "student_key": student_key(1)}]})
        self.assertEqual(moved.status_code, 200, moved.text)
        self.advance(1)
        self.assertIsNone(self.column_of(self.board(), 1)[0])
        found, item = self.column_of(self.board(self.board_other), 1)
        self.assertEqual(found, "backlog")  # the open item travels with the person
        self.assertTrue(item["id"])


class EndpointTests(BoardCase):
    def setUp(self):
        super().setUp()
        for n in (1, 2):
            self.person(n, active_until=5)
        self.person(3, active_until=5, advisor=OTHER)
        self.assessments = [(1, "TMA", 20)]
        self.write_data()
        self.board()
        self.board(self.board_other)

    def test_ownership(self):
        mine = self.item_id(1)
        theirs = self.column_of(self.board(self.board_other), 3)[1]["id"]
        self.assertEqual(self.board_other.patch(f"/me/board/items/{mine}", json={"pinned": True}).status_code, 403)
        self.assertEqual(self.board_advisor.patch(f"/me/board/items/{theirs}", json={"pinned": True}).status_code, 403)
        self.assertEqual(self.board_advisor.patch("/me/board/items/999999", json={"pinned": True}).status_code, 403)
        self.assertIsNone(self.column_of(self.board(), 3)[0])
        post = self.board_advisor.post("/me/board/items", json={"person_key": person_key(3)})
        self.assertEqual(post.status_code, 403)

    def test_role_access(self):
        self.assertEqual(self.board_manager.get("/me/board").status_code, 403)
        self.assertEqual(self.board_advisor.get("/admin/demo-clock").status_code, 403)
        self.assertEqual(self.board_advisor.post("/admin/demo-clock/advance", json={"days": 1}).status_code, 403)
        self.assertEqual(self.board_advisor.get("/manager/board-metrics").status_code, 403)
        self.assertEqual(self.board_manager.get("/manager/board-metrics").status_code, 200)
        self.assertEqual(self.board_admin.get("/manager/board-metrics").status_code, 200)

    def test_patch_validation(self):
        item = self.item_id(1)
        url = f"/me/board/items/{item}"
        self.assertEqual(self.board_advisor.patch(url, json={}).status_code, 422)
        self.assertEqual(self.board_advisor.patch(url, json={"column": "nope"}).status_code, 422)
        self.assertEqual(self.board_advisor.patch(url, json={"extra": 1}).status_code, 422)
        self.assertEqual(self.board_advisor.patch(url, json={"position": -1}).status_code, 422)
        self.assertEqual(self.board_advisor.patch(url, json={"column": "week"}).status_code, 200)

    def test_done_item_cannot_change(self):
        item = self.item_id(1)
        url = f"/me/board/items/{item}"
        self.assertEqual(self.board_advisor.patch(url, json={"column": "done"}).status_code, 200)
        self.assertEqual(self.board_advisor.patch(url, json={"column": "week"}).status_code, 409)

    def test_post_conflict_and_validation(self):
        existing = self.board_advisor.post("/me/board/items", json={"person_key": person_key(1)})
        self.assertEqual(existing.status_code, 409, existing.text)
        self.assertEqual(self.board_advisor.post("/me/board/items", json={
            "person_key": person_key(1), "column": "snoozed"}).status_code, 422)
        self.assertEqual(self.board_advisor.post("/me/board/items", json={"person_key": "short"}).status_code, 422)
        self.person(9, active_until=26)
        self.submissions.append((1, 9, 19, 70))
        self.write_data()
        created = self.board_advisor.post("/me/board/items", json={
            "person_key": person_key(9), "column": "backlog", "note": "Gọi lại"})
        self.assertEqual(created.status_code, 201, created.text)
        self.assertEqual((created.json()["column"], created.json()["note"]), ("backlog", "Gọi lại"))

    def test_bulk_actions_and_all_or_nothing(self):
        ids = [self.item_id(1), self.item_id(2)]
        moved = self.board_advisor.post("/me/board/bulk", json={"ids": ids, "action": "move", "column": "backlog"})
        self.assertEqual((moved.status_code, moved.json()), (200, {"updated": 2}))
        self.assertEqual(self.board()["totals"]["backlog"], 2)
        foreign = self.column_of(self.board(self.board_other), 3)[1]["id"]
        refused = self.board_advisor.post("/me/board/bulk", json={
            "ids": [ids[0], foreign], "action": "dismiss", "dismiss_reason": "not_a_concern"})
        self.assertEqual(refused.status_code, 403)
        self.assertEqual(self.board()["totals"]["backlog"], 2)
        until = str(today() + timedelta(days=4))
        snoozed = self.board_advisor.post("/me/board/bulk", json={
            "ids": ids, "action": "snooze", "snoozed_until": until})
        self.assertEqual(snoozed.json(), {"updated": 2})
        self.assertEqual(self.board()["totals"]["snoozed"], 2)
        for bad in (
            {"ids": ids, "action": "move"},
            {"ids": ids, "action": "snooze"},
            {"ids": ids, "action": "dismiss", "dismiss_reason": "other"},
            {"ids": [], "action": "move", "column": "today"},
            {"ids": list(range(1, 102)), "action": "move", "column": "today"},
        ):
            self.assertEqual(self.board_advisor.post("/me/board/bulk", json=bad).status_code, 422, bad)
        dismissed = self.board_advisor.post("/me/board/bulk", json={
            "ids": ids, "action": "dismiss", "dismiss_reason": "other", "dismiss_note": "x"})
        self.assertEqual(dismissed.json(), {"updated": 2})
        self.assertEqual(self.board()["totals"]["done"], 2)

    def test_export_csv(self):
        response = self.board_advisor.get("/me/board/export.csv")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/csv", response.headers["content-type"])
        rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
        self.assertEqual({row["Mã sinh viên"] for row in rows}, {person_key(1), person_key(2)})
        self.assertEqual({row["Cột"] for row in rows}, {"today"})
        for field in ("risk", "score"):
            self.assertNotIn(field, response.text.lower().split("\n")[0])
        self.assertEqual(self.board_manager.get("/me/board/export.csv").status_code, 403)

    def test_events_and_audit_trail(self):
        item = self.item_id(1)
        self.assertEqual(self.board_advisor.patch(f"/me/board/items/{item}", json={"pinned": True}).status_code, 200)
        self.assertEqual(self.board_advisor.patch(
            f"/me/board/items/{item}", json={"dismiss_reason": "other", "dismiss_note": "riêng tư"}).status_code, 200)
        with self.factory() as session:
            actions = [event.action for event in session.query(WorkItemEvent)
                       .filter(WorkItemEvent.work_item_id == item).order_by(WorkItemEvent.id)]
            self.assertEqual((actions[0], actions[-2:]), ("created", ["pinned", "dismissed"]))
            self.assertEqual(session.query(WorkItem).filter(WorkItem.person_key == person_key(1),
                                                            WorkItem.done_kind.is_(None)).count(), 0)
        self.assertGreaterEqual(self.audits("board_item_update"), 2)
        self.assertEqual(self.audits("board_read") >= 1, True)

    def test_one_open_item_per_person_index(self):
        from sqlalchemy.exc import IntegrityError
        with self.assertRaises(IntegrityError), self.factory.begin() as session:
            now = datetime.now(timezone.utc)
            session.add(WorkItem(
                person_key=person_key(1), advisor_id=ADVISOR, board_column="week", priority="P2",
                source="system", reasons=[], labels=[], signal_modules=1, pinned=False, position=9,
                touched=False, created_day=today(), column_since_day=today(), created_at=now, updated_at=now))


class DemoClockAndMetricsTests(BoardCase):
    def test_clock_starts_at_day_27_and_advances(self):
        body = self.board_admin.get("/admin/demo-clock").json()
        self.assertEqual((body["enabled"], body["course_day"], body["today"]), (True, 27, str(today())))
        advanced = self.board_admin.post("/admin/demo-clock/advance", json={"days": 3}).json()
        self.assertEqual((advanced["course_day"], advanced["today"]), (30, str(today() + timedelta(days=3))))
        self.assertEqual(self.board()["course_day"], 30)
        self.assertEqual(self.board_admin.post("/admin/demo-clock/advance", json={"days": 0}).status_code, 422)
        self.assertEqual(self.board_admin.post("/admin/demo-clock/advance", json={"days": 8}).status_code, 422)

    def test_signals_use_only_rows_up_to_course_day(self):
        self.person(1)
        self.clicks[1] = [20, 29]  # active again only on day 29
        self.write_data()
        self.assertEqual(self.column_of(self.board(), 1)[0], None)  # day 27: last click 20, 7 days
        self.advance(2)  # day 29: a click that day
        self.assertEqual(self.column_of(self.board(), 1)[0], None)
        self.advance(7)  # day 36: 7 days since the last click
        self.assertEqual(self.column_of(self.board(), 1)[0], None)
        self.advance(7)  # day 43: 14 days since the last click
        self.assertEqual(self.column_of(self.board(), 1)[0], "week")

    def test_disabled_clock(self):
        self.demo = False
        admin = self.board_client(1, "admin")
        self.assertEqual(admin.get("/admin/demo-clock").json()["enabled"], False)
        self.assertEqual(admin.post("/admin/demo-clock/advance", json={"days": 1}).status_code, 404)
        advisor = self.board_client(ADVISOR, "advisor")
        board = advisor.get("/me/board").json()
        self.assertEqual((board["demo_clock"], board["today"]), (False, str(today())))

    def test_manager_metrics_hide_small_counts(self):
        self.person(1, active_until=5)
        self.write_data()
        self.board()
        metrics = self.board_manager.get("/manager/board-metrics").json()
        self.assertEqual(set(metrics), {
            "new_7d", "handled_7d", "open_backlog", "median_days_to_first_contact", "dismissed_by_reason",
            "suppressed_reasons", "code_presentation"})
        self.assertIsNone(metrics["new_7d"])
        self.assertEqual(metrics["suppressed_reasons"]["new_7d"], "small")
        self.assertEqual(metrics["handled_7d"], 0)  # a zero is not a small group
        self.assertIsNone(metrics["median_days_to_first_contact"])

    def test_manager_metrics_show_counts_from_ten(self):
        for n in range(1, 13):
            self.person(n, active_until=5)
        self.write_data()
        self.board()
        ids = [item["id"] for item in self.board()["columns"]["week"]]
        self.assertEqual(len(ids), 12)
        self.assertEqual(self.board_advisor.post("/me/board/bulk", json={
            "ids": ids[:10], "action": "dismiss", "dismiss_reason": "not_a_concern"}).status_code, 200)
        metrics = self.board_manager.get("/manager/board-metrics").json()
        self.assertEqual(metrics["new_7d"], 12)
        self.assertEqual(metrics["dismissed_by_reason"], {"not_a_concern": 10})
        self.assertEqual(metrics["handled_7d"], 0)
        self.assertEqual(metrics["open_backlog"], 0)  # the two others are in the week column
        self.assertIsNone(metrics["median_days_to_first_contact"])
        self.assertEqual(metrics["suppressed_reasons"], {})
        self.assertEqual(metrics["code_presentation"], "2014J")

    def test_manager_metrics_use_one_presentation_and_validate_the_admin_choice(self):
        for n in range(1, 13):
            self.person(n, active_until=5)
        self.write_data()
        self.board()
        with self.factory.begin() as session:  # a second presentation that has no work items
            row = session.scalars(select(MLPrediction)).first()
            session.add(MLPrediction(**{
                c.name: getattr(row, c.name) for c in MLPrediction.__table__.columns
                if c.name not in ("code_presentation",)}, code_presentation="2013J"))
        admin = self.board_client(1, "admin")

        def get(client, presentation):
            return client.get("/manager/board-metrics", params={"presentation": presentation})

        self.assertEqual(get(self.board_manager, "2013J").json()["code_presentation"], "2014J")
        self.assertEqual(get(self.board_manager, "2013J").json()["new_7d"], 12)
        self.assertEqual(get(admin, "2014J").json()["new_7d"], 12)
        self.assertEqual(get(admin, "2013J").json()["code_presentation"], "2013J")
        self.assertEqual(get(admin, "1999X").status_code, 422)


class PerformanceTests(BoardCase):
    @unittest.skipIf(not __debug__, "asserts disabled")
    def test_board_for_300_people_loads_under_two_seconds(self):
        for n in range(1, 301):
            self.person(n, active_until=5 + n % 20, risk=0.9 if n % 5 == 0 else None)
        self.assessments = [(1, "TMA", 20), (2, "TMA", 24)]
        self.submissions = [(1, n, 19, 70) for n in range(1, 301, 2)]
        self.write_data()
        self.board()  # cold: reads the CSVs and creates the items
        started = time.perf_counter()
        self.advance(1)
        board = self.board()  # warm cache, full recompute for the new board day
        elapsed = time.perf_counter() - started
        print(f"\nBOARD_300_WARM_RECOMPUTE_SECONDS={elapsed:.3f}")
        self.assertGreater(sum(board["totals"].values()), 100)
        self.assertLess(elapsed, 2.0, f"board took {elapsed:.2f}s")
        started = time.perf_counter()
        self.board()
        self.assertLess(time.perf_counter() - started, 2.0)


if __name__ == "__main__":
    unittest.main()

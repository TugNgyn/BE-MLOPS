"""PROD-01b: person-level work list, person detail and person_key on list responses."""
import csv
import io
import re
from datetime import datetime, timezone

from test_advisor_workflow import (
    ADVISOR,
    K1,
    K2,
    MANAGER,
    OTHER,
    PATH1,
    PATH2,
    WorkflowCase,
    _today,
)

from learnguard_backend.api.my_students import _sort_key
from learnguard_backend.db.entities import MLPrediction, StudentPerson, WorkItem

K3 = ("CCC", "2014B", "3333333333333333")
PERSON_A = "a" * 16
PERSON_C = "c" * 16


def test_sort_key_depends_only_on_level_band():
    assert _sort_key({"level": "Cao", "flagged_modules": 1, "person_key": "z"}) == _sort_key(
        {"level": "Cao", "flagged_modules": 2, "person_key": "a"}
    )


class PersonWorkTests(WorkflowCase):
    def setUp(self):
        super().setUp()
        # These fixtures live in presentation 2014B / 2014J-free data: make 2014B current.
        self.advisor = self.client(ADVISOR, "advisor", current_presentation="2014B")
        self.other = self.client(OTHER, "advisor", current_presentation="2014B")
        self.manager = self.client(MANAGER, "manager", current_presentation="2014B")
        with self.factory.begin() as session:
            session.add(MLPrediction(
                code_module=K3[0], code_presentation=K3[1], student_key=K3[2], split="validation",
                risk_score=0.1, predicted_label=0, threshold=0.5, uncertainty=None, status="scored",
                review_reason=None, model_version="m1", snapshot_version="s1", cutoff_day=27,
                top_signals_json="[]", features_json="{}", run_id="run-1",
                scored_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
            # K1 and K2 are two modules of one person; K3 is another person.
            session.add_all([
                StudentPerson(student_key=K1[2], person_key=PERSON_A),
                StudentPerson(student_key=K2[2], person_key=PERSON_A),
                StudentPerson(student_key=K3[2], person_key=PERSON_C),
            ])
        for key in (K1, K2, K3):
            self.assertEqual(self.assign(key, ADVISOR).status_code, 200)

    def test_one_row_per_person_with_summary(self):
        response = self.advisor.get("/me/students")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["summary"], {
            "total": 2, "needs_attention": 1, "not_contacted": 2, "due_follow_up": 0,
        })
        self.assertEqual(body["total"], 2)
        first, second = body["items"]
        self.assertEqual(first["person_key"], PERSON_A)
        self.assertEqual(first["level"], "Cao")
        self.assertEqual(first["flagged_modules"], 1)
        # K1 and K2 are the same module and presentation: one entry, the worse level wins.
        self.assertEqual(first["total_modules"], 1)
        self.assertEqual(first["status"], "not_contacted")
        self.assertEqual({(m["code_module"], m["student_key"]) for m in first["modules"]},
                         {(K1[0], K1[2])})
        self.assertEqual(second["person_key"], PERSON_C)
        self.assertEqual(second["level"], "Thấp")
        self.assertEqual(second["flagged_modules"], 0)
        for field in ('"risk_score"', '"threshold"', '"model_version"', '"run_id"'):
            self.assertNotIn(field, response.text)

    def test_filters_search_and_pagination(self):
        first_page = self.advisor.get("/me/students", params={"page_size": 1}).json()
        self.assertEqual(first_page["total"], 2)
        self.assertEqual(first_page["items"][0]["person_key"], PERSON_A)
        second_page = self.advisor.get("/me/students", params={"page_size": 1, "page": 2}).json()
        self.assertEqual(second_page["items"][0]["person_key"], PERSON_C)
        self.assertEqual(self.advisor.get("/me/students", params={"search": "aaaa"}).json()["total"], 1)
        self.assertEqual(self.advisor.get("/me/students", params={"search": "ccc"}).json()["total"], 1)
        self.assertEqual(self.advisor.get("/me/students", params={"search": "zzz"}).json()["total"], 0)
        self.assertEqual(self.advisor.get("/me/students", params={"code_module": "CCC"}).json()["total"], 1)
        self.assertEqual(self.advisor.get("/me/students", params={"status": "planned"}).json()["total"], 0)
        self.assertEqual(self.advisor.get("/me/students", params={"status": "bogus"}).status_code, 422)
        self.assertEqual(self.advisor.get("/me/students", params={"page_size": 101}).status_code, 422)

    def test_level_filter(self):
        for level, expected in (("Cao", [PERSON_A]), ("Thấp", [PERSON_C]), ("Trung bình", [])):
            body = self.advisor.get("/me/students", params={"level": level}).json()
            self.assertEqual([p["person_key"] for p in body["items"]], expected, level)
            self.assertEqual(body["total"], len(expected), level)
            self.assertEqual(body["summary"]["total"], 2, level)
        self.assertEqual(self.advisor.get("/me/students", params={"level": "bogus"}).status_code, 422)

    def test_search_matches_module_student_key(self):
        body = self.advisor.get("/me/students", params={"search": K1[2]}).json()
        self.assertEqual([p["person_key"] for p in body["items"]], [PERSON_A])

    def test_detail_and_scope(self):
        response = self.advisor.get(f"/me/students/{PERSON_A}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["modules"]), 1)
        self.assertEqual(self.other.get(f"/me/students/{PERSON_A}").status_code, 403)
        self.assertEqual(self.advisor.get("/me/students/" + "f" * 16).status_code, 403)
        self.assertEqual(self.manager.get("/me/students").status_code, 403)
        self.assertGreaterEqual(self.audits("authorization_denied"), 1)

    def test_person_key_on_follow_ups_and_assignment_search(self):
        created = self.advisor.post(PATH1 + "/interventions", json={
            "channel": "email", "status": "planned", "follow_up_date": str(_today()),
        })
        self.assertEqual(created.status_code, 201, created.text)
        items = self.advisor.get("/follow-ups").json()["items"]
        self.assertEqual([item["person_key"] for item in items], [PERSON_A])
        assignments = self.advisor.get("/assignments", params={"student_key": K1[2]}).json()["items"]
        self.assertEqual(assignments[0]["person_key"], PERSON_A)

    def test_weekly_work_list_has_one_row_per_person(self):
        response = self.advisor.get("/priority-list")
        self.assertEqual(response.status_code, 200, response.text)
        items = response.json()["items"]
        self.assertEqual([item["person_key"] for item in items], [PERSON_A])
        row = items[0]
        self.assertEqual(row["category"], "not_recently_contacted")
        self.assertEqual(row["rank"], 1)
        self.assertEqual(row["level"], "Cao")
        self.assertEqual(row["flagged_modules"], 1)
        self.assertEqual(row["total_modules"], 2)
        self.assertEqual(len(row["modules"]), 2)
        self.assertEqual(row["code_module"], K1[0])

    def test_weekly_csv_matches_list_and_limit(self):
        with self.factory.begin() as session:
            session.get(MLPrediction, K3).risk_score = 0.8
        expected = self.advisor.get('/priority-list').json()['items']
        self.assertEqual(len(expected), 2)
        for limit in (None, 1):
            response = self.advisor.get('/priority-list/export.csv', params={} if limit is None else {'limit': limit})
            self.assertEqual(response.status_code, 200, response.text)
            rows = list(csv.DictReader(io.StringIO(response.content.decode('utf-8-sig'))))
            self.assertEqual([row['Mã sinh viên'] for row in rows],
                             [item['person_key'] for item in expected[:limit]])
        self.assertEqual(self.advisor.get('/priority-list/export.csv', params={'limit': 0}).status_code, 422)
        self.assertEqual(self.manager.get('/priority-list/export.csv').status_code, 403)

    def test_work_list_marks_person_follow_up_due(self):
        created = self.advisor.post(PATH2 + "/interventions", json={
            "channel": "email", "status": "planned", "follow_up_date": str(_today()),
        })
        self.assertEqual(created.status_code, 201, created.text)
        items = self.advisor.get("/priority-list").json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["person_key"], PERSON_A)
        self.assertEqual(items[0]["category"], "follow_up_due")
        self.assertEqual(items[0]["follow_up_date"], str(_today()))
        self.assertEqual(items[0]["code_module"], K1[0])


# --- Two presentations: nothing of the other term is visible (TERM-03a-be) -----------

CUR, OLD = "2014J", "2013J"
K_NEW = ("BBB", CUR, "a1a1a1a1a1a1a1a1")
K_NEW2 = ("CCC", CUR, "a2a2a2a2a2a2a2a2")
K_OLD = ("BBB", OLD, "b1b1b1b1b1b1b1b1")
K_MIX_NEW = ("DDD", CUR, "c1c1c1c1c1c1c1c1")
K_MIX_OLD = ("DDD", OLD, "c2c2c2c2c2c2c2c2")
P_NEW, P_OLD, P_MIX = "n" * 16, "o" * 16, "m" * 16
SCORE_KEY = re.compile(r"score|probab|shap|rank|risk|threshold|uncertain", re.IGNORECASE)


def _all_keys(value):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from _all_keys(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _all_keys(inner)


class TermScopeTests(WorkflowCase):
    current_presentation = CUR

    def setUp(self):
        super().setUp()
        rows = [(K_NEW, P_NEW), (K_NEW2, P_NEW), (K_OLD, P_OLD), (K_MIX_NEW, P_MIX), (K_MIX_OLD, P_MIX)]
        with self.factory.begin() as session:
            for key, _person in rows:
                session.add(MLPrediction(
                    code_module=key[0], code_presentation=key[1], student_key=key[2], split="validation",
                    risk_score=0.9, predicted_label=1, threshold=0.5, uncertainty=None, status="scored",
                    review_reason=None, model_version="m1", snapshot_version="s1", cutoff_day=27,
                    top_signals_json="[]", features_json="{}", run_id="run-1",
                    scored_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
            session.add_all([StudentPerson(student_key=key[2], person_key=person) for key, person in rows])
        for key, _person in rows:
            self.assertEqual(self.assign(key, ADVISOR).status_code, 200)

    def test_list_and_summary_show_current_term_only(self):
        body = self.advisor.get("/me/students").json()
        persons = {item["person_key"]: item for item in body["items"]}
        self.assertEqual(set(persons), {P_NEW, P_MIX})
        self.assertEqual((body["total"], body["summary"]["total"]), (2, 2))
        self.assertEqual(body["summary"]["needs_attention"], 2)
        for item in body["items"]:
            self.assertEqual({m["code_presentation"] for m in item["modules"]}, {CUR})
        self.assertEqual(persons[P_MIX]["total_modules"], 1)
        self.assertNotIn(K_OLD[2], self.advisor.get("/me/students", params={"search": K_OLD[2]}).text)
        self.assertEqual(self.advisor.get("/me/students", params={"search": K_OLD[2]}).json()["total"], 0)

    def test_other_term_person_is_403_like_a_foreign_one(self):
        old = self.advisor.get(f"/me/students/{P_OLD}")
        unknown = self.advisor.get("/me/students/" + "f" * 16)
        self.assertEqual((old.status_code, unknown.status_code), (403, 403))
        self.assertEqual(old.json(), unknown.json())
        mixed = self.advisor.get(f"/me/students/{P_MIX}").json()
        self.assertEqual([m["code_presentation"] for m in mixed["modules"]], [CUR])

    def test_board_items_bulk_and_csv_exclude_other_term(self):
        board = self.advisor.get("/me/board").json()
        keys = {item["person_key"] for rows in board["columns"].values() for item in rows}
        self.assertEqual(keys, {P_NEW, P_MIX})
        self.assertEqual(sum(board["totals"].values()), 2)
        for rows in board["columns"].values():
            for item in rows:
                self.assertEqual({m["code_presentation"] for m in item["modules"]}, {CUR})
        csv_text = self.advisor.get("/me/board/export.csv").content.decode("utf-8-sig")
        self.assertNotIn(P_OLD, csv_text)
        self.assertIn(P_NEW, csv_text)

        with self.factory.begin() as session:
            stray = WorkItem(
                person_key=P_OLD, advisor_id=ADVISOR, board_column="week", priority="P1",
                source="system", reasons=["model_flag"], labels=[], signal_modules=1, pinned=False,
                position=0, touched=False, created_day=_today(), column_since_day=_today(),
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc))
            session.add(stray)
            session.flush()
            stray_id = stray.id
        denied = [
            self.advisor.patch(f"/me/board/items/{stray_id}", json={"column": "backlog"}),
            self.advisor.post("/me/board/bulk", json={"ids": [stray_id], "action": "move", "column": "backlog"}),
            self.advisor.post("/me/board/items", json={"person_key": P_OLD}),
            self.advisor.patch("/me/board/items/999999", json={"column": "backlog"}),
        ]
        self.assertEqual([r.status_code for r in denied], [403, 403, 403, 403])
        self.assertEqual(denied[0].json(), denied[3].json())

    def test_one_open_item_per_person(self):
        self.advisor.get("/me/board")
        self.advisor.get("/me/board")
        with self.factory() as session:
            rows = [i.person_key for i in session.query(WorkItem).filter(WorkItem.done_kind.is_(None))]
        self.assertEqual(sorted(rows), sorted({P_NEW, P_MIX}))

    def test_reasons_board_state_and_deduplicated_modules(self):
        with self.factory.begin() as session:  # a second student key for the same module and term
            dup = ("BBB", CUR, "d1d1d1d1d1d1d1d1")
            session.add(MLPrediction(
                code_module=dup[0], code_presentation=dup[1], student_key=dup[2], split="validation",
                risk_score=0.1, predicted_label=0, threshold=0.5, uncertainty=None, status="scored",
                review_reason=None, model_version="m1", snapshot_version="s1", cutoff_day=27,
                top_signals_json="[]", features_json="{}", run_id="run-1",
                scored_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
            session.add(StudentPerson(student_key=dup[2], person_key=P_NEW))
        self.assertEqual(self.assign(dup, ADVISOR).status_code, 200)
        before = {i["person_key"]: i for i in self.advisor.get("/me/students").json()["items"]}
        self.assertTrue(all(i["board_state"] is None for i in before.values()))
        self.advisor.get("/me/board")
        after = {i["person_key"]: i for i in self.advisor.get("/me/students").json()["items"]}
        self.assertTrue(all(i["board_state"] == "on_board" for i in after.values()))
        self.assertEqual(after[P_NEW]["reasons"], [{"code": "model_flag", "label": "Mô hình tuần 4 gắn cờ"}])
        pairs = [(m["code_module"], m["code_presentation"]) for m in after[P_NEW]["modules"]]
        self.assertEqual(sorted(pairs), sorted(set(pairs)))
        self.assertEqual((after[P_NEW]["total_modules"], len(pairs)), (2, 2))
        detail = self.advisor.get(f"/me/students/{P_NEW}").json()
        self.assertEqual(detail["reasons"], after[P_NEW]["reasons"])
        self.assertEqual(detail["board_state"], "on_board")

    def test_no_score_probability_shap_or_rank_keys(self):
        self.advisor.get("/me/board")
        payloads = [
            self.advisor.get("/me/students").json(),
            self.advisor.get(f"/me/students/{P_NEW}").json(),
            self.advisor.get("/me/board").json(),
        ]
        for payload in payloads:
            self.assertEqual([k for k in _all_keys(payload) if SCORE_KEY.search(k)], [])
        header = self.advisor.get("/me/board/export.csv").content.decode("utf-8-sig").splitlines()[0]
        self.assertIsNone(SCORE_KEY.search(header))

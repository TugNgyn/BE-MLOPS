"""Coverage small-cell rule: '<10' only for 1..9, exact otherwise, no recovery by subtraction."""
import csv
import io
import random
import unittest
from datetime import datetime, timezone
from fractions import Fraction

from sqlalchemy import select
from test_advisor_workflow import ADMIN, ADVISOR, MANAGER, OTHER, WorkflowCase

from learnguard_backend.api.insights import (
    _COVERAGE_COMPLEMENTS,
    COVERAGE_FIELDS,
    MIN_GROUP_SIZE,
    OUTCOME_CODES,
    coverage_equations,
    coverage_values,
    suppress_coverage,
)
from learnguard_backend.db.entities import (
    AdvisorAssignment,
    Intervention,
    MLPrediction,
    User,
)

NOW = datetime.now(timezone.utc)
THIRD = 5
PRESENTATION = "2014B"


def _kernel_determined(hidden, equations):
    """Hidden entries fixed by the published sums, found from the null space.

    Independent of the production check: an entry is safe when some solution of the
    homogeneous system over the hidden entries moves it.
    """
    order = sorted(hidden, key=repr)
    index = {entity: i for i, entity in enumerate(order)}
    rows = []
    for margin, parts in equations:
        row = [Fraction(0)] * len(order)
        for entity, sign in [(margin, 1), *[(p, -1) for p in parts]]:
            if entity in index:
                row[index[entity]] += sign
        if any(row):
            rows.append(row)
    pivots, done = [], 0
    for column in range(len(order)):
        pick = next((i for i in range(done, len(rows)) if rows[i][column]), None)
        if pick is None:
            continue
        rows[done], rows[pick] = rows[pick], rows[done]
        rows[done] = [x / rows[done][column] for x in rows[done]]
        for i in range(len(rows)):
            if i != done and rows[i][column]:
                factor = rows[i][column]
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[done])]
        pivots.append(column)
        done += 1
    free = [c for c in range(len(order)) if c not in pivots]
    moved = set()
    for f in free:
        moved.add(f)
        for i, column in enumerate(pivots):
            if rows[i][f]:
                moved.add(column)
    return {order[c] for c in range(len(order)) if c not in moved}


def _random_cells(rng, advisors, modules):
    cells = {}
    for a in advisors:
        for m in modules:
            students = rng.choice([0, 0, 3, 7, 9, 10, 14, 25, 60, 120])
            if not students:
                continue
            needing = rng.randint(0, students)
            not_yet = rng.randint(0, needing)
            contacted = rng.randint(0, needing - not_yet)
            review = rng.randint(0, students - needing)
            open_cases = rng.choice([0, 2, 9, 11, 30])
            overdue = rng.randint(0, open_cases)
            cell = dict.fromkeys(COVERAGE_FIELDS, 0)
            cell.update(students=students, needing_contact=needing, not_yet_contacted=not_yet,
                        contacted_last_7d=contacted, needs_review=review, open_cases=open_cases,
                        follow_ups_overdue=overdue)
            for code in OUTCOME_CODES:
                cell[f"closed_by_outcome.{code}"] = rng.choice([0, 0, 1, 5, 12, 40])
            cells[(a, m)] = cell
    return cells


class SuppressionPropertyTests(unittest.TestCase):
    def check_table(self, cells, advisors, modules):
        values, reasons = suppress_coverage(cells, advisors, modules)
        equations = coverage_equations(advisors, modules)
        for field in COVERAGE_FIELDS:
            hidden = set(reasons[field])
            truth = {entity: row[field] for entity, row in values.items()}
            # A shown count is exact and never 1..9; hidden reasons say why.
            for entity, value in truth.items():
                if entity not in hidden:
                    self.assertFalse(0 < value < MIN_GROUP_SIZE, (field, entity, value))
                else:
                    self.assertEqual(reasons[field][entity],
                                     "small" if 0 < value < MIN_GROUP_SIZE else "complementary")
            # No hidden count can be recovered by adding or subtracting shown ones.
            self.assertEqual(_kernel_determined(hidden, equations), set(), (field, hidden))
            self.assert_no_line_pins_a_cell(truth, hidden, equations, field)
        # A small difference of two shown counts is not shown.
        for entity, row in values.items():
            for total, parts in _COVERAGE_COMPLEMENTS:
                if 0 < row[total] - sum(row[p] for p in parts) < MIN_GROUP_SIZE:
                    self.assertTrue(any(entity in reasons[f] for f in (total, *parts)))
        return values, reasons

    def assert_no_line_pins_a_cell(self, truth, hidden, equations, field):
        """One shown sum plus the label bounds never leaves a single possible value."""
        for margin, parts in equations:
            unknown = [p for p in parts if p in hidden]
            if margin in hidden or not unknown:
                continue
            remainder = sum(truth[p] for p in unknown)
            self.assertGreater(remainder, 0, (field, margin))
            domains = [range(1, MIN_GROUP_SIZE) if 0 < truth[p] < MIN_GROUP_SIZE
                       else [0, *range(MIN_GROUP_SIZE, remainder + 1)] for p in unknown]
            for i, part in enumerate(unknown):
                if not 0 < truth[part] < MIN_GROUP_SIZE:
                    continue
                reachable = {0}
                for j, domain in enumerate(domains):
                    if j != i:
                        reachable = {s + v for s in reachable for v in domain if s + v <= remainder}
                possible = [x for x in domains[i] if remainder - x in reachable]
                self.assertGreater(len(possible), 1, (field, margin, part, possible))

    def test_small_cells_at_the_bounds_are_not_pinned_by_their_total(self):
        # 9 + 9 under a shown total of 318 could only be two nines.
        advisors, modules = [1, 2, 3], ["A", "B"]
        cells = {(a, m): {**dict.fromkeys(COVERAGE_FIELDS, 0), "students": 500,
                          "needing_contact": 100} for a in advisors for m in modules}
        cells[(1, "A")]["needing_contact"] = cells[(2, "A")]["needing_contact"] = 9
        self.check_table(cells, advisors, modules)

    def test_a_zero_in_a_small_group_is_shown(self):
        cell = {**dict.fromkeys(COVERAGE_FIELDS, 0), "students": 4}
        _, reasons = suppress_coverage({(1, "A"): cell}, [1], ["A"])
        self.assertEqual(reasons["students"][("cell", 1, "A")], "small")
        self.assertEqual(reasons["open_cases"], {})

    def test_random_tables_cannot_be_recovered_by_subtraction(self):
        rng = random.Random(20261210)
        complementary = 0
        for _ in range(250):
            advisors = list(range(1, rng.randint(1, 4) + 1)) + ([None] if rng.random() < 0.3 else [])
            modules = [f"M{i}" for i in range(rng.randint(1, 6))]
            cells = _random_cells(rng, advisors, modules)
            _, reasons = self.check_table(cells, advisors, modules)
            complementary += sum(r == "complementary" for f in reasons.values() for r in f.values())
        self.assertGreater(complementary, 0, "the generator never needed a complementary cell")

    def test_zero_and_large_cells_are_shown_and_hiding_is_per_group(self):
        advisors, modules = [1, 2, 3], ["A", "B", "C", "D"]
        cells = {}
        for a in advisors:
            for m in modules:
                cell = dict.fromkeys(COVERAGE_FIELDS, 0)
                cell.update(students=400, needing_contact=60, open_cases=30)
                cells[(a, m)] = cell
        cells[(1, "A")]["needing_contact"] = 4  # one small cell
        _, reasons = self.check_table(cells, advisors, modules)
        hidden = reasons["needing_contact"]
        self.assertEqual(hidden[("cell", 1, "A")], "small")
        complementary = {e for e, why in hidden.items() if why == "complementary"}
        self.assertTrue(complementary)
        self.assertTrue(all(e[0] == "cell" for e in hidden), "margins stay shown")
        for column in modules:  # never a whole column or row
            self.assertLess(sum(("cell", a, column) in hidden for a in advisors), len(advisors))
        for a in advisors:
            self.assertLess(sum(("cell", a, m) in hidden for m in modules), len(modules))
        self.assertLessEqual(len(hidden), 4)
        for field in COVERAGE_FIELDS:
            if field != "needing_contact":
                self.assertEqual(reasons[field], {}, field)  # zeros and large counts shown

    def test_small_module_with_one_advisor_hides_only_a_short_cycle(self):
        advisors, modules = [1, 2, 3], ["A", "B", "C", "H"]
        cells = {(a, m): {**dict.fromkeys(COVERAGE_FIELDS, 0), "students": 300}
                 for a in advisors for m in modules[:-1]}
        cells[(1, "H")] = {**dict.fromkeys(COVERAGE_FIELDS, 0), "students": 4}
        _, reasons = self.check_table(cells, advisors, modules)
        self.assertEqual(len(reasons["students"]), 4, reasons["students"])
        for field in COVERAGE_FIELDS[1:]:
            self.assertEqual(reasons[field], {}, field)  # zeros stay shown

    def test_table_without_small_cells_hides_nothing(self):
        advisors, modules = [1, 2], ["A", "B"]
        cells = {(a, m): {**dict.fromkeys(COVERAGE_FIELDS, 0), "students": 50,
                          "needing_contact": 20} for a in advisors for m in modules}
        values, reasons = suppress_coverage(cells, advisors, modules)
        self.assertEqual({f: r for f, r in reasons.items() if r}, {})
        self.assertEqual(values[("total",)]["students"], 200)


def _add_students(session, advisor, module, count, *, presentation=PRESENTATION, start=0,
                  flagged=0, contacted=0, closed=None):
    """``count`` students of one advisor and module; the first ``flagged`` need contact."""
    for n in range(count):
        key = f"{module[0]}{presentation[-3:]}{advisor:02d}{start + n:09d}"[:16].ljust(16, "0")
        flag = n < flagged
        session.add(MLPrediction(
            code_module=module, code_presentation=presentation, student_key=key, split="validation",
            risk_score=0.9 if flag else 0.1, predicted_label=None, threshold=0.5, uncertainty=None,
            status="scored", review_reason=None, model_version="m1", snapshot_version="s1",
            cutoff_day=27, top_signals_json="[]", features_json="{}", run_id="run-1", scored_at=NOW))
        session.flush()
        session.add(AdvisorAssignment(
            code_module=module, code_presentation=presentation, student_key=key,
            advisor_id=advisor, assigned_by=ADMIN, assigned_at=NOW))
        if flag and n < contacted:
            session.add(Intervention(
                code_module=module, code_presentation=presentation, student_key=key,
                advisor_id=advisor, channel="email", status="contacted", created_at=NOW,
                updated_at=NOW, contacted_at=NOW, status_changed_at=NOW))
    for code, number in (closed or {}).items():
        for n in range(number):
            key = f"{module[0]}{presentation[-3:]}{advisor:02d}{start + n:09d}"[:16].ljust(16, "0")
            session.add(Intervention(
                code_module=module, code_presentation=presentation, student_key=key,
                advisor_id=advisor, channel="email", status="closed", created_at=NOW,
                updated_at=NOW, outcome_code=code, status_changed_at=NOW))


class CoverageCase(WorkflowCase):
    def setUp(self):
        super().setUp()
        with self.factory.begin() as session:
            session.add(User(user_id=THIRD, email="third@example.test", full_name="Third",
                             role="advisor", password_hash="!"))
            for key in session.scalars(select(MLPrediction)).all():
                session.delete(key)
        from test_advisor_workflow import EMAILS
        EMAILS[THIRD] = "third@example.test"
        self.admin = self.client(ADMIN, "admin", current_presentation=PRESENTATION)
        self.manager = self.client(MANAGER, "manager", current_presentation=PRESENTATION)

    def table(self, client, params=None):
        body = client.get("/coverage/summary", params=params or {}).json()
        text = client.get("/coverage/export.csv", params=params or {}).content.decode("utf-8-sig")
        return body, list(csv.DictReader(io.StringIO(text)))

    def assert_csv_matches(self, body, rows):
        entries = [("total", body["totals"]), *(("module", r) for r in body["by_module"]),
                   *(("advisor", r) for r in body["by_advisor"])]
        self.assertEqual(len(rows), len(entries))
        for (group, entry), row in zip(entries, rows):
            self.assertEqual(row["group"], group)
            reasons = entry["suppressed_reasons"]
            for field in COVERAGE_FIELDS:
                value = (entry["closed_by_outcome"][field.split(".")[1]]
                         if "." in field else entry[field])
                if value is None:
                    self.assertEqual(row[field.split(".")[-1]],
                                     "<10" if reasons[field] == "small" else "ẩn", field)
                else:
                    self.assertEqual(row[field.split(".")[-1]], str(value))
                    self.assertNotIn(field, reasons)

    def cell_truth(self, module):
        """Admin (unsuppressed) advisor cells of one module, by advisor."""
        body = self.admin.get("/coverage/summary", params={"code_module": module}).json()
        return {row["advisor_id"]: row for row in body["by_advisor"]}


class RealisticCoverageTests(CoverageCase):
    MODULES = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
    ADVISORS = (ADVISOR, OTHER, THIRD)

    def test_three_advisors_seven_modules_nine_thousand_students(self):
        rng = random.Random(7)
        sizes = {}
        with self.factory.begin() as session:
            for a in self.ADVISORS:
                for m in self.MODULES:
                    size = rng.randint(330, 520)
                    flagged = rng.randint(40, 90)
                    contacted = rng.randint(10, flagged)
                    sizes[(a, m)] = (size, flagged)
                    _add_students(session, a, m, size, flagged=flagged, contacted=contacted,
                                  closed={"resolved": rng.randint(10, 40), "referred": rng.randint(10, 30)})
        body, rows = self.table(self.manager)
        students = sum(size for size, _ in sizes.values())
        self.assertGreater(students, 8000)
        self.assertEqual(body["totals"]["students"], students)
        self.assertEqual(body["code_presentation"], PRESENTATION)
        # Large counts, margins and zeros are exact for the manager.
        for module_row in body["by_module"]:
            expected = sum(sizes[(a, module_row["code_module"])][0] for a in self.ADVISORS)
            self.assertEqual(module_row["students"], expected)
        self.assertEqual(body["totals"]["closed_by_outcome"]["withdrawn"], 0)
        self.assertEqual(body["totals"]["closed_by_outcome"]["other"], 0)
        self.assertIsNotNone(body["totals"]["needing_contact"])
        self.assertIsNotNone(body["totals"]["open_cases"])
        self.assertTrue(all(not row["suppressed"] for row in body["by_advisor"]))
        self.assertEqual(body["totals"]["suppressed_reasons"], {})
        self.assert_csv_matches(body, rows)
        # Module view: every large cell is visible.
        for module in self.MODULES:
            view, view_rows = self.table(self.manager, {"code_module": module})
            self.assertEqual(len(view["by_advisor"]), 3)
            for row in view["by_advisor"]:
                self.assertEqual(row["students"], sizes[(row["advisor_id"], module)][0])
                self.assertEqual(row["needing_contact"], sizes[(row["advisor_id"], module)][1])
                self.assertEqual(row["closed_by_outcome"]["withdrawn"], 0)
            self.assert_csv_matches(view, view_rows)

    def test_small_cells_are_hidden_with_minimal_complement(self):
        with self.factory.begin() as session:
            for a in self.ADVISORS:
                for m in self.MODULES:
                    small = (a, m) == (ADVISOR, "AAA")
                    _add_students(session, a, m, 300, flagged=6 if small else 50,
                                  contacted=3 if small else 20,
                                  closed={"resolved": 3 if small else 15, "withdrawn": 0})
            # a group of four students and a module without anyone from one advisor
            _add_students(session, ADVISOR, "HHH", 4, flagged=1)
        body, rows = self.table(self.manager)
        self.assert_csv_matches(body, rows)
        total = body["totals"]
        self.assertEqual(total["students"], 21 * 300 + 4)
        self.assertIsNotNone(total["needing_contact"], "margins stay shown")
        small_module = next(r for r in body["by_module"] if r["code_module"] == "HHH")
        self.assertTrue(small_module["suppressed"])
        self.assertIsNone(small_module["students"])
        self.assertEqual(small_module["suppressed_reasons"]["students"], "small")
        self.assertEqual(small_module["open_cases"], 0)  # zero stays zero
        view, view_rows = self.table(self.manager, {"code_module": "AAA"})
        by_advisor = {r["advisor_id"]: r for r in view["by_advisor"]}
        small = by_advisor[ADVISOR]
        self.assertIsNone(small["needing_contact"])
        self.assertEqual(small["suppressed_reasons"]["needing_contact"], "small")
        self.assertEqual(sum(r["needing_contact"] is None for r in view["by_advisor"]), 2)
        self.assertEqual(total["closed_by_outcome"]["withdrawn"], 0)
        self.assertTrue(all(r["closed_by_outcome"]["withdrawn"] == 0 for r in view["by_advisor"]))
        shown = [r for r in view["by_advisor"] if r["needing_contact"] is not None]
        self.assertGreaterEqual(len(shown), 1)
        self.assertTrue(all(r["students"] in (300, None) for r in shown))
        self.assert_csv_matches(view, view_rows)
        flat = [v for row in view_rows for v in row.values()]
        self.assertIn("<10", flat)
        self.assertIn("ẩn", flat)
        self.assertNotIn("", [row[f] for row in view_rows for f in ("needing_contact", "students")])

    def test_filters_and_presentations(self):
        with self.factory.begin() as session:
            for a in self.ADVISORS:
                _add_students(session, a, "AAA", 40, flagged=15)
                _add_students(session, a, "AAA", 25, presentation="2013J", flagged=10)
        manager = self.manager.get("/coverage/summary", params={"code_presentation": "2013J"}).json()
        self.assertEqual(manager["code_presentation"], PRESENTATION)  # a manager cannot change it
        self.assertEqual(manager["totals"]["students"], 120)
        admin = self.admin.get("/coverage/summary").json()
        self.assertEqual((admin["code_presentation"], admin["totals"]["students"]), (PRESENTATION, 120))
        other = self.admin.get("/coverage/summary", params={"code_presentation": "2013J"}).json()
        self.assertEqual((other["code_presentation"], other["totals"]["students"]), ("2013J", 75))
        self.assertEqual(self.admin.get("/coverage/summary", params={
            "code_presentation": "1999X"}).status_code, 422)
        csv_other = self.admin.get("/coverage/export.csv", params={"code_presentation": "2013J"})
        self.assertEqual(csv_other.status_code, 200)
        self.assertEqual(self.admin.get("/coverage/export.csv", params={
            "code_presentation": "1999X"}).status_code, 422)
        self.assertEqual(self.advisor_client().get("/coverage/summary").status_code, 403)

    def advisor_client(self):
        return self.client(ADVISOR, "advisor")


class RandomDatabaseTests(CoverageCase):
    """Random tables through the API: JSON, CSV, module filters and a decoy presentation."""

    def test_union_of_all_views_reveals_no_hidden_cell(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                self.run_seed(seed)

    def run_seed(self, seed):
        rng = random.Random(seed)
        with self.factory.begin() as session:
            for row in session.scalars(select(Intervention)).all():
                session.delete(row)
            for row in session.scalars(select(AdvisorAssignment)).all():
                session.delete(row)
            for row in session.scalars(select(MLPrediction)).all():
                session.delete(row)
        advisors = [ADVISOR, OTHER, THIRD][:rng.randint(2, 3)]
        modules = ["AAA", "BBB", "CCC", "DDD"][:rng.randint(2, 4)]
        with self.factory.begin() as session:
            for a in advisors:
                for m in modules:
                    count = rng.choice([0, 3, 8, 12, 20, 33])
                    if count:
                        flagged = rng.randint(0, count)
                        _add_students(session, a, m, count, start=seed * 1000, flagged=flagged,
                                      contacted=rng.randint(0, flagged),
                                      closed={rng.choice(OUTCOME_CODES): rng.choice([0, 2, 11])})
                    # a decoy presentation the manager must never see
                    _add_students(session, a, m, rng.choice([2, 15]), presentation="2013J",
                                  start=seed * 1000)
        views = {None: self.table(self.manager)}
        for module in modules:
            views[module] = self.table(self.manager, {"code_module": module})
        # The decoy presentation changes nothing for the manager.
        views_decoy = self.table(self.manager, {"code_presentation": "2013J"})
        self.assertEqual(views_decoy[0]["totals"], views[None][0]["totals"])

        published = {}  # (entity, field) -> shown value or None, merged from every view
        def note(entity, entry):
            for field in COVERAGE_FIELDS:
                value = (entry["closed_by_outcome"][field.split(".")[1]]
                         if "." in field else entry[field])
                key = (entity, field)
                if key in published:  # the same entry, seen twice, must agree
                    self.assertEqual(published[key], value, key)
                published[key] = value
        for module, (body, rows) in views.items():
            self.assert_csv_matches(body, rows)
            if module is None:
                note(("total",), body["totals"])
                for r in body["by_module"]:
                    note(("module", r["code_module"]), r)
                for r in body["by_advisor"]:
                    note(("advisor", r["advisor_id"]), r)
            else:
                note(("module", module), body["totals"])
                for r in body["by_advisor"]:
                    note(("cell", r["advisor_id"], module), r)
        # Truth from the unsuppressed admin view.
        cells = {}
        for module in modules:
            for advisor_id, row in self.cell_truth(module).items():
                cell = {f: (row["closed_by_outcome"][f.split(".")[1]] if "." in f else row[f])
                        for f in COVERAGE_FIELDS}
                cells[(advisor_id, module)] = cell
        seen_advisors = sorted({a for a, _ in cells}, key=lambda a: (a is None, a or 0))
        seen_modules = sorted({m for _, m in cells})
        values = coverage_values(cells, seen_advisors, seen_modules)
        equations = coverage_equations(seen_advisors, seen_modules)
        for field in COVERAGE_FIELDS:
            hidden = {e for (e, f), v in published.items() if f == field and v is None}
            shown = {e: v for (e, f), v in published.items() if f == field and v is not None}
            for entity, value in shown.items():
                self.assertEqual(value, values[entity][field], (entity, field))
                self.assertFalse(0 < value < MIN_GROUP_SIZE)
            # Only published entries can be unknowns; an absent cell is a known zero.
            self.assertEqual(_kernel_determined(hidden, equations), set(), (seed, field))
            for margin, parts in equations:
                if hidden & set(parts) and margin not in hidden:
                    self.assertGreater(
                        sum(values[p][field] for p in parts if p in hidden), 0, (seed, field))


if __name__ == "__main__":
    unittest.main()

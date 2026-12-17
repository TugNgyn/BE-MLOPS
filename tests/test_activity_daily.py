"""Daily activity retains real totals and excludes post-observation events."""
import csv
import tempfile
import unittest
from pathlib import Path
from learnguard_backend.services.student_activity import build_student_activity
from learnguard_backend.api.app import PredictionActivityOut

class DailyActivityTests(unittest.TestCase):
    def test_daily_series_fills_gaps_and_matches_weekly_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {
                "studentInfo.csv": [["code_module", "code_presentation", "id_student"], ["AAA", "2014J", 7], ["AAA", "2014J", 8]],
                "vle.csv": [["code_module", "code_presentation", "id_site", "activity_type"], ["AAA", "2014J", 1, "forum"]],
                "studentVle.csv": [["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
                    ["AAA", "2014J", 7, 1, -14, 3], ["AAA", "2014J", 7, 1, 0, 5],
                    ["AAA", "2014J", 7, 1, 0, 7], ["AAA", "2014J", 7, 1, 27, 2],
                    ["AAA", "2014J", 7, 1, 28, 999], ["AAA", "2014J", 8, 1, 4, 999]],
                "studentAssessment.csv": [["id_assessment", "id_student", "date_submitted", "score"]],
                "assessments.csv": [["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"]],
            }
            for name, rows in files.items():
                with (root / name).open("w", newline="") as handle:
                    csv.writer(handle, quoting=csv.QUOTE_ALL).writerows(rows)
            body = PredictionActivityOut(**build_student_activity(root, "AAA", "2014J", 7)).model_dump()
        daily = {row["day"]: row["clicks"] for row in body["daily"]}
        self.assertEqual(list(daily), list(range(-14, 28)))
        self.assertEqual(daily[0], 12)
        self.assertEqual(daily[1], 0)
        self.assertEqual(daily[27], 2)
        self.assertEqual(sum(daily.values()), 17)
        for week in body["weeks"]:
            self.assertEqual(week["clicks"], sum(daily[d] for d in range(week["from_day"], week["to_day"] + 1)))
            self.assertEqual(week["days_active"], sum(daily[d] > 0 for d in range(week["from_day"], week["to_day"] + 1)))

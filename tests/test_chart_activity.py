import csv

from learnguard_backend.services.student_activity import build_student_activity


def test_class_statistics_include_inactive_students(tmp_path):
    def write(name, rows):
        with (tmp_path / name).open("w", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerows(rows)

    write("studentInfo.csv", [["code_module", "code_presentation", "id_student"]] + [["AAA", "P", i] for i in range(10)])
    write("vle.csv", [["id_site", "code_module", "code_presentation", "activity_type"], ["1", "AAA", "P", "quiz"]])
    write("studentVle.csv", [["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"], ["AAA", "P", 0, 1, 0, 10]])
    write("assessments.csv", [["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"], ["AAA", "P", 1, "TMA", 7, 10]])
    write("studentAssessment.csv", [["id_assessment", "id_student", "date_submitted", "score"], [1, 0, 6, 80]])
    result = build_student_activity(tmp_path, "AAA", "P", 0)
    assert result["class_size"] == 10
    assert result["weeks"][1]["class_median"] == 0
    assert result["days"][14] == {"day": 0, "clicks": 10, "class_p25": 0, "class_median": 0, "class_p75": 0}
    assert result["summary"]["clicks"] == 10
    assert result["summary"]["class_median_clicks"] == 0
    assert result["summary"]["class_median_submitted"] == 0
    assert result["summary"]["class_median_days_since_active"] == 27
    assert result["submissions"][0]["class_median_score"] == 80

    # Cached class aggregates are reused for other students in the presentation.
    (tmp_path / "studentVle.csv").write_text("", encoding="utf-8")
    other = build_student_activity(tmp_path, "AAA", "P", 1)
    assert other["weeks"][1]["class_median"] == 0


def test_small_class_suppresses_comparisons(tmp_path):
    def write(name, rows):
        with (tmp_path / name).open("w", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerows(rows)

    write("studentInfo.csv", [["code_module", "code_presentation", "id_student"], ["AAA", "P", 1]])
    write("vle.csv", [["id_site", "code_module", "code_presentation", "activity_type"]])
    write("studentVle.csv", [["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]])
    write("assessments.csv", [["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"], ["AAA", "P", 1, "TMA", 7, 10]])
    write("studentAssessment.csv", [["id_assessment", "id_student", "date_submitted", "score"], [1, 1, 28, 80]])
    result = build_student_activity(tmp_path, "AAA", "P", 1)
    assert result["class_size"] == 1
    assert all(week["class_median"] is None for week in result["weeks"])
    assert result["summary"]["class_median_clicks"] is None
    assert result["summary"]["class_median_submitted"] is None
    assert result["summary"]["class_median_days_since_active"] is None
    assert all(day["class_p25"] is None and day["class_median"] is None and day["class_p75"] is None for day in result["days"])
    assert result["summary"]["clicks_percentile"] is None
    assert result["summary"]["avg_score_percentile"] is None
    assert result["summary"]["class_median_clicks_w12"] is None
    assert result["summary"]["class_median_clicks_w34"] is None
    assert result["summary"]["submitted"] == 0
    assert result["summary"]["avg_score"] is None
    assert result["submissions"][0]["class_median_score"] is None


def test_daily_percentiles_and_period_comparisons(tmp_path):
    def write(name, rows):
        with (tmp_path / name).open("w", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerows(rows)

    write("studentInfo.csv", [["code_module", "code_presentation", "id_student"]] + [["AAA", "P", i] for i in range(10)])
    write("vle.csv", [["id_site", "code_module", "code_presentation", "activity_type"], [1, "AAA", "P", "quiz"]])
    write("studentVle.csv", [["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]] + [["AAA", "P", i, 1, 0, i + 1] for i in range(10)] + [["AAA", "P", 5, 1, -14, 3], ["AAA", "P", 5, 1, 14, 2]])
    write("assessments.csv", [["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"], ["AAA", "P", 1, "TMA", 7, 10]])
    write("studentAssessment.csv", [["id_assessment", "id_student", "date_submitted", "score"]] + [[1, i, 6, i * 10] for i in range(10)])
    result = build_student_activity(tmp_path, "AAA", "P", 5)
    assert len(result["days"]) == 42
    assert result["days"][0]["day"] == -14
    assert result["days"][14] == {"day": 0, "clicks": 6, "class_p25": 3.25, "class_median": 5.5, "class_p75": 7.75}
    assert result["summary"]["clicks"] == 8
    assert result["summary"]["clicks_percentile"] == 60
    assert result["summary"]["avg_score_percentile"] == 50
    assert result["summary"]["clicks_w12"] == 6
    assert result["summary"]["clicks_w34"] == 2
    assert result["summary"]["class_median_clicks_w12"] == 5.5
    assert result["summary"]["class_median_clicks_w34"] == 0
    assert result["activity_breakdown"][0]["class_median_clicks"] == 6

"""Activity views follow the streamed days, and return to day 27 when they are removed."""
import csv

import pytest

from learnguard_backend.services.class_statistics import (
    CutoffOutOfRange,
    build_class_statistics,
)
from learnguard_backend.services.student_activity import (
    activity_cutoff_day,
    build_student_activity,
)

VLE = ["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        csv.writer(handle, quoting=csv.QUOTE_ALL).writerows(rows)


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.delenv("LIVE_STREAM_DIR", raising=False)
    root = tmp_path / "oulad"
    students = [["code_module", "code_presentation", "id_student"]] + [["AAA", "2014B", i] for i in range(10)]
    write(root / "studentInfo.csv", students)
    write(root / "studentRegistration.csv", [
        ["code_module", "code_presentation", "id_student", "date_registration", "date_unregistration"],
        *[["AAA", "2014B", i, -5, ""] for i in range(10)],
    ])
    write(root / "vle.csv", [["id_site", "code_module", "code_presentation", "activity_type"], [1, "AAA", "2014B", "quiz"]])
    # The recorded file also holds later days; they are only shown once streamed.
    write(root / "studentVle.csv", [VLE, ["AAA", "2014B", 0, 1, 0, 10], ["AAA", "2014B", 0, 1, 30, 999]])
    write(root / "assessments.csv", [
        ["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"],
        ["AAA", "2014B", 1, "TMA", 30, 10],
    ])
    write(root / "studentAssessment.csv", [["id_assessment", "id_student", "date_submitted", "score"], [1, 0, 29, 80]])
    return root


def stream(root, day, clicks):
    path = root.parent / "artifacts/live-stream/days" / f"day-{day}.csv"
    write(path, [VLE, ["AAA", "2014B", 0, 1, day, clicks]])
    return path


def test_activity_follows_the_stream_and_restore_brings_it_back(data):
    before = build_student_activity(data, "AAA", "2014B", 0)
    assert before["cutoff_day"] == 27
    assert before["summary"]["clicks"] == 10
    assert before["summary"]["due"] == 0
    assert len(before["weeks"]) == 5

    paths = [stream(data, day, 2) for day in range(28, 36)]
    after = build_student_activity(data, "AAA", "2014B", 0)
    assert activity_cutoff_day(data, "2014B") == after["cutoff_day"] == 35
    assert after["summary"]["clicks"] == 10 + 8 * 2
    assert after["summary"]["days_active"] == 9
    assert (after["summary"]["submitted"], after["summary"]["due"]) == (1, 1)
    assert [(w["label"], w["from_day"], w["to_day"], w["clicks"]) for w in after["weeks"][5:]] == [
        ("Tuần 5", 28, 34, 14), ("Tuần 6", 35, 35, 2)]
    assert after["days"][-1] == {"day": 35, "clicks": 2, "class_p25": 0, "class_median": 0, "class_p75": 0}
    assert after["activity_breakdown"][0]["clicks"] == 26

    for path in paths:
        path.unlink()
    assert build_student_activity(data, "AAA", "2014B", 0) == before


def test_class_statistics_accept_only_streamed_days(data):
    with pytest.raises(CutoffOutOfRange):
        build_class_statistics(data, "AAA", "2014B", 34)
    for day in range(28, 35):
        stream(data, day, 5)
    result = build_class_statistics(data, "AAA", "2014B", 34)
    assert result["cutoff_day"] == 34
    assert result["metrics"]["total_clicks"]["mean"] == (10 + 7 * 5) / 10
    assert result["metrics"]["clicks_weeks_3_4"]["mean"] == 0
    assert result["daily"][-1] == {"day": 34, "mean_clicks": 0.5}
    assert build_class_statistics(data, "AAA", "2014B")["metrics"]["total_clicks"]["mean"] == 1


def test_other_presentations_stay_at_day_27(data):
    stream(data, 28, 5)
    assert activity_cutoff_day(data, "2013J") == 27

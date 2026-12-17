from learnguard_backend.api.app import ActivitySummaryOut


def test_activity_summary_preserves_class_medians() -> None:
    summary = ActivitySummaryOut.model_validate({
        "clicks": 0, "class_median_clicks": None,
        "days_active": 0, "class_median_days_active": None,
        "avg_score": None, "class_median_avg_score": None,
        "submitted": 0, "due": 0,
        "class_median_submitted": 2.0,
        "class_median_days_since_active": 4.5,
    }).model_dump()
    assert summary["class_median_submitted"] == 2.0
    assert summary["class_median_days_since_active"] == 4.5

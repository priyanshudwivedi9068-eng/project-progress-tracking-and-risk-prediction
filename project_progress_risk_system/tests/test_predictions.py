"""Tests for model loading, validation, progress prediction, and delay risk prediction."""

from ml.predict import predict_project_delay_risk, predict_project_progress


def test_progress_and_risk_predictions_valid_project() -> None:
    sample_project = {
        "name": "API Gateway Upgrade",
        "project_type": "Software Development",
        "project_complexity": "High",
        "start_date": "2026-01-01",
        "deadline": "2026-07-01",
        "planned_duration": 181,
        "elapsed_duration": 130,
        "budget": 300000.0,
        "budget_spent": 255000.0,
        "total_tasks": 40,
        "completed_tasks": 18,
        "pending_tasks": 22,
        "overdue_tasks": 8,
        "total_milestones": 6,
        "completed_milestones": 2,
        "delayed_milestones": 2,
        "resource_utilization": 0.96,
    }

    prog = predict_project_progress(sample_project)
    assert prog["success"] is True
    assert 0.0 <= prog["estimated_progress"] <= 100.0
    assert prog["actual_progress"] == 45.0
    # ML progress should differ from deterministic actual_progress when overdue/delayed signals exist
    assert prog["estimated_progress"] != prog["actual_progress"]
    assert prog["expected_completion_date"] is not None

    risk = predict_project_delay_risk(sample_project)
    assert risk["success"] is True
    assert 0.0 <= risk["delay_probability"] <= 1.0
    assert risk["risk_category"] in ("Low", "Medium", "High")
    assert risk["risk_category"] in ("Medium", "High")


def test_low_risk_healthy_project() -> None:
    healthy_project = {
        "project_type": "Mobile Application",
        "project_complexity": "Low",
        "planned_duration": 120,
        "elapsed_duration": 60,
        "budget": 120000.0,
        "budget_spent": 55000.0,
        "total_tasks": 30,
        "completed_tasks": 18,
        "pending_tasks": 12,
        "overdue_tasks": 0,
        "total_milestones": 5,
        "completed_milestones": 3,
        "delayed_milestones": 0,
        "resource_utilization": 0.75,
    }
    risk = predict_project_delay_risk(healthy_project)
    assert risk["success"] is True
    assert risk["delay_probability"] < 0.45


def test_insufficient_features_rejected_cleanly() -> None:
    bad_project = {
        "total_tasks": 0,
        "planned_duration": 0,
        "budget": 0,
    }
    prog = predict_project_progress(bad_project)
    risk = predict_project_delay_risk(bad_project)
    assert prog["success"] is False
    assert risk["success"] is False
    assert len(prog["validation_issues"]) >= 3
    assert len(risk["validation_issues"]) >= 3


def test_invalid_deadlines_budgets_and_missing_optional_features() -> None:
    from utils.validators import validate_project_payload

    ok_bad_dates, err_dates = validate_project_payload(
        {
            "name": "Bad Schedule Project",
            "start_date": "2026-10-01",
            "deadline": "2026-08-01",
            "budget": -5000,
            "budget_spent": "not-a-number",
        }
    )
    assert ok_bad_dates is False
    assert any("deadline" in e.lower() for e in err_dates)
    assert any("budget" in e.lower() for e in err_dates)

    # Optional features missing (None) should still impute cleanly and succeed
    partial_project = {
        "project_type": "Software Development",
        "project_complexity": "Medium",
        "planned_duration": 90,
        "elapsed_duration": 45,
        "budget": 100000.0,
        "budget_spent": None,
        "resource_utilization": None,
        "total_tasks": 20,
        "completed_tasks": 10,
        "overdue_tasks": 1,
        "total_milestones": 4,
        "completed_milestones": 2,
        "delayed_milestones": 0,
    }
    prog = predict_project_progress(partial_project)
    risk = predict_project_delay_risk(partial_project)
    assert prog["success"] is True
    assert risk["success"] is True

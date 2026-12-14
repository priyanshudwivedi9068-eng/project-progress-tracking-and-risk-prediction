"""Tests for the multi-dimensional risk analysis engine, SHAP explainability, and recommendations."""

from risk_analysis.risk_engine import analyze_project_risk


def test_high_risk_project_analysis_explains_and_recommends() -> None:
    risky_project = {
        "name": "Legacy Core Migration",
        "project_type": "Enterprise ERP",
        "project_complexity": "Critical",
        "planned_duration": 180,
        "elapsed_duration": 160,
        "budget": 500000.0,
        "budget_spent": 530000.0,
        "total_tasks": 40,
        "completed_tasks": 14,
        "pending_tasks": 26,
        "overdue_tasks": 12,
        "total_milestones": 6,
        "completed_milestones": 1,
        "delayed_milestones": 3,
        "resource_utilization": 1.05,
    }

    report = analyze_project_risk(risky_project)
    assert report["success"] is True
    assert report["risk_category"] == "High"
    assert report["overall_risk_score"] >= 60.0
    assert set(report["risk_indicators"].keys()) == {
        "Schedule Risk",
        "Budget Risk",
        "Task Completion Risk",
        "Milestone Risk",
        "Resource Risk",
    }
    assert len(report["contributing_factors"]) >= 3
    assert len(report["recommendations"]) >= 3
    areas = {r["risk_area"] for r in report["recommendations"]}
    assert "Task Completion Risk" in areas
    assert "Budget Risk" in areas
    assert "Milestone Risk" in areas
    assert "ml model:" in report["explanation"].lower()
    assert "rule-based domain engine" in report["explanation"].lower()


def test_low_risk_project_analysis() -> None:
    healthy = {
        "project_type": "Software Development",
        "project_complexity": "Low",
        "planned_duration": 120,
        "elapsed_duration": 50,
        "budget": 100000.0,
        "budget_spent": 40000.0,
        "total_tasks": 25,
        "completed_tasks": 14,
        "pending_tasks": 11,
        "overdue_tasks": 0,
        "total_milestones": 4,
        "completed_milestones": 2,
        "delayed_milestones": 0,
        "resource_utilization": 0.76,
    }
    report = analyze_project_risk(healthy)
    assert report["success"] is True
    assert report["risk_category"] == "Low"
    assert report["overall_risk_score"] < 40.0
    assert len(report["recommendations"]) >= 1

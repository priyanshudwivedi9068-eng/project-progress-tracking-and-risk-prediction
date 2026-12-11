"""Input and project-data validation functions."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from config import COMPLEXITY_LEVELS, PROJECT_TYPES
from utils.helpers import parse_date_safe


def validate_project_payload(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate project fields before database insertion or ML inference.

    Returns:
        (is_valid, list_of_error_messages)
    """
    errors: List[str] = []

    name = str(data.get("name", "")).strip()
    if not name:
        errors.append("Project name is required.")

    start_date = data.get("start_date")
    deadline = data.get("deadline")
    parsed_start = parse_date_safe(start_date) if start_date else None
    parsed_deadline = parse_date_safe(deadline) if deadline else None

    if start_date and parsed_start is None:
        errors.append(f"Invalid start date format: '{start_date}'.")
    if deadline and parsed_deadline is None:
        errors.append(f"Invalid deadline format: '{deadline}'.")
    if parsed_start and parsed_deadline and parsed_deadline < parsed_start:
        errors.append("Project deadline cannot be earlier than start date.")

    budget = data.get("budget")
    budget_spent = data.get("budget_spent", 0.0)
    if budget is not None:
        try:
            b_val = float(budget)
            if b_val < 0:
                errors.append("Total budget cannot be negative.")
        except (TypeError, ValueError):
            errors.append("Total budget must be a valid number.")

    if budget_spent is not None:
        try:
            s_val = float(budget_spent)
            if s_val < 0:
                errors.append("Budget spent cannot be negative.")
        except (TypeError, ValueError):
            errors.append("Budget spent must be a valid number.")

    project_type = data.get("project_type")
    if project_type and project_type not in PROJECT_TYPES:
        errors.append(f"Unsupported project type '{project_type}'.")

    complexity = data.get("project_complexity")
    if complexity and complexity not in COMPLEXITY_LEVELS:
        errors.append(f"Unsupported complexity level '{complexity}'.")

    return len(errors) == 0, errors


def validate_ml_features(features: Dict[str, Any], required_numeric: List[str]) -> Tuple[bool, List[str]]:
    """Verify ML inference inputs contain valid numeric fields and sufficient project data."""
    issues: List[str] = []

    total_tasks = features.get("total_tasks", 0)
    planned_duration = features.get("planned_duration", 0)
    budget = features.get("budget", 0)

    if total_tasks is None or float(total_tasks) <= 0:
        issues.append("At least 1 project task is required for reliable ML prediction.")
    if planned_duration is None or float(planned_duration) <= 0:
        issues.append("Planned project duration (> 0 days) is required for reliable ML prediction.")
    if budget is None or float(budget) <= 0:
        issues.append("Positive project budget is required for reliable ML prediction.")

    for col in required_numeric:
        val = features.get(col)
        if val is None:
            issues.append(f"Missing required feature: '{col}'.")
            continue
        try:
            fval = float(val)
            if fval != fval:  # NaN check
                issues.append(f"Feature '{col}' is NaN.")
        except (TypeError, ValueError):
            issues.append(f"Feature '{col}' must be numeric, got {type(val).__name__}.")

    return len(issues) == 0, issues

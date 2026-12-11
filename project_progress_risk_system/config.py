"""Central configuration for the AI-Powered Project Progress & Risk Analysis System."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"

# File paths
SYNTHETIC_DATASET_PATH = DATA_DIR / "synthetic_projects.csv"
KAGGLE_PROJECT_RISK_PATH = RAW_DATA_DIR / "kaggle_project_risk_raw.csv"
KAGGLE_SPRINT_RISK_PATH = RAW_DATA_DIR / "kaggle_enterprise_agile_sprint_risk.csv"
KAGGLE_EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "kaggle_eda_summary.json"
EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "eda_summary.json"
PROGRESS_MODEL_PATH = MODELS_DIR / "progress_model.pkl"
DELAY_MODEL_PATH = MODELS_DIR / "delay_model.pkl"
PROGRESS_PREPROCESSOR_PATH = MODELS_DIR / "progress_preprocessor.pkl"
RISK_PREPROCESSOR_PATH = MODELS_DIR / "risk_preprocessor.pkl"
PROGRESS_METRICS_PATH = MODELS_DIR / "progress_metrics.json"
RISK_METRICS_PATH = MODELS_DIR / "risk_metrics.json"
KAGGLE_METRICS_PATH = MODELS_DIR / "kaggle_metrics.json"
DATABASE_PATH = DATABASE_DIR / "project_risk.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

# Reproducibility
RANDOM_SEED = 42

# Domain constants
PROJECT_TYPES = [
    "Software Development",
    "Infrastructure & Cloud",
    "Data & AI Platform",
    "Enterprise ERP",
    "Mobile Application",
    "Cybersecurity",
]

COMPLEXITY_LEVELS = ["Low", "Medium", "High", "Critical"]
COMPLEXITY_MAP = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}

RISK_CATEGORIES = ["Low", "Medium", "High"]

TASK_STATUSES = ["Not Started", "In Progress", "Completed", "Overdue", "Blocked"]
MILESTONE_STATUSES = ["Pending", "In Progress", "Completed", "Delayed"]
PROJECT_STATUSES = ["Planning", "Active", "At Risk", "Delayed", "Completed"]

# ML feature definitions (strictly current-state / historical indicators; no future leakage)
PROGRESS_NUMERIC_FEATURES = [
    "total_tasks",
    "completed_tasks",
    "pending_tasks",
    "overdue_tasks",
    "total_milestones",
    "completed_milestones",
    "delayed_milestones",
    "planned_duration",
    "elapsed_duration",
    "budget",
    "budget_spent",
    "budget_utilization",
    "task_completion_rate",
    "milestone_completion_rate",
    "overdue_task_ratio",
    "time_elapsed_ratio",
    "resource_utilization",
    "historical_velocity",
    "complexity_score",
]

PROGRESS_CATEGORICAL_FEATURES = ["project_type"]

RISK_NUMERIC_FEATURES = [
    "total_tasks",
    "completed_tasks",
    "pending_tasks",
    "overdue_tasks",
    "total_milestones",
    "completed_milestones",
    "delayed_milestones",
    "planned_duration",
    "elapsed_duration",
    "remaining_duration",
    "budget",
    "budget_spent",
    "budget_utilization",
    "task_completion_rate",
    "milestone_completion_rate",
    "overdue_task_ratio",
    "delayed_milestone_ratio",
    "schedule_deviation",
    "resource_utilization",
    "historical_delay_rate",
    "deadline_proximity",
    "complexity_score",
]

RISK_CATEGORICAL_FEATURES = ["project_type"]

# Risk thresholds
RISK_THRESHOLDS = {
    "low_max": 0.35,      # delay probability < 0.35 -> Low
    "medium_max": 0.65,   # 0.35 <= prob < 0.65 -> Medium; >= 0.65 -> High
}

# Ensure required directories exist
for _directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, DATABASE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

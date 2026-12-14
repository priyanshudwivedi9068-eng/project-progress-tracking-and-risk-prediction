"""Central configuration for the AI-Powered Project Intelligence & Risk Platform."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
MODEL_REGISTRY_DIR = MODELS_DIR / "registry"
DATABASE_DIR = BASE_DIR / "database"
REPORTS_DIR = BASE_DIR / "reports_output"
DOCS_DIR = BASE_DIR.parent / "docs"

# Dataset Paths
REAL_JIRA_SPRINT_SNAPSHOTS_PATH = PROCESSED_DATA_DIR / "real_jira_sprint_snapshots.parquet"
REAL_SIP_OVERUN_PATH = PROCESSED_DATA_DIR / "real_sip_tasks_clean.parquet"
REAL_JIRA_FLOW_PATH = RAW_DATA_DIR / "real_jira_project_flow.parquet"
REAL_DATA_AUDIT_PATH = PROCESSED_DATA_DIR / "real_dataset_audit.json"

SYNTHETIC_DATASET_PATH = DATA_DIR / "synthetic_projects.csv"
KAGGLE_PROJECT_RISK_PATH = RAW_DATA_DIR / "kaggle_project_risk_raw.csv"
KAGGLE_SPRINT_RISK_PATH = RAW_DATA_DIR / "kaggle_enterprise_agile_sprint_risk.csv"
KAGGLE_EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "kaggle_eda_summary.json"
EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "eda_summary.json"

# Model Artifacts & Metrics Paths
PROGRESS_MODEL_PATH = MODELS_DIR / "progress_model.pkl"
DELAY_MODEL_PATH = MODELS_DIR / "delay_model.pkl"
PROGRESS_PREPROCESSOR_PATH = MODELS_DIR / "progress_preprocessor.pkl"
RISK_PREPROCESSOR_PATH = MODELS_DIR / "risk_preprocessor.pkl"
SIP_MODEL_PATH = MODELS_DIR / "sip_overrun_model.pkl"
SIP_PREPROCESSOR_PATH = MODELS_DIR / "sip_preprocessor.pkl"

PROGRESS_METRICS_PATH = MODELS_DIR / "progress_metrics.json"
RISK_METRICS_PATH = MODELS_DIR / "risk_metrics.json"
SIP_METRICS_PATH = MODELS_DIR / "sip_metrics.json"
KAGGLE_METRICS_PATH = MODELS_DIR / "kaggle_metrics.json"
DRIFT_BASELINE_PATH = MODELS_DIR / "drift_baseline.json"
MODEL_REGISTRY_INDEX_PATH = MODEL_REGISTRY_DIR / "registry.json"

# Database & Auth Configuration
DATABASE_PATH = DATABASE_DIR / "project_risk.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATABASE_PATH.as_posix()}")

APP_ENV = os.getenv("APP_ENV", "development")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-only-change-in-production-secret-key-32bytes")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "480"))
DEFAULT_ADMIN_EMAIL = os.getenv("DEFAULT_ADMIN_EMAIL", "admin@projectintel.local")
DEFAULT_ADMIN_PASSWORD = os.getenv("DEFAULT_ADMIN_PASSWORD", "ChangeMe123!")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://localhost:3000").split(",") if o.strip()]

RANDOM_SEED = 42
MODEL_VERSION = "2.0.0"

# Domain Constants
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
USER_ROLES = ["Admin", "Project Manager", "Analyst", "Viewer"]

# Real-world common snapshot feature schema (scale-invariant ratios + normalized indicators,
# generalizing cleanly across 2-week sprints and multi-month enterprise projects)
REAL_MODEL_NUMERIC_FEATURES = [
    "task_completion_rate",
    "overdue_task_ratio",
    "pending_task_ratio",
    "started_share",
    "in_review_ratio",
    "carried_in_ratio",
    "bug_ratio",
    "time_elapsed_ratio",
    "schedule_deviation",
    "deadline_proximity",
    "resource_utilization",
    "historical_completion_rate",
]

# Legacy aliases retained for backward-compatible validation imports
PROGRESS_NUMERIC_FEATURES = REAL_MODEL_NUMERIC_FEATURES
PROGRESS_CATEGORICAL_FEATURES: list[str] = []
RISK_NUMERIC_FEATURES = REAL_MODEL_NUMERIC_FEATURES
RISK_CATEGORICAL_FEATURES: list[str] = []

# Unified Risk & Severity Thresholds (consistent across ML bands, 5D scoring, and UI charts)
RISK_PROB_THRESHOLDS = {
    "low_max": 0.35,      # prob < 0.35 -> Low
    "medium_max": 0.65,   # 0.35 <= prob < 0.65 -> Medium; >= 0.65 -> High
}
RISK_THRESHOLDS = RISK_PROB_THRESHOLDS

RISK_SCORE_THRESHOLDS = {
    "low_max": 35.0,      # score < 35 -> Low
    "medium_max": 65.0,   # 35 <= score < 65 -> Medium
    "high_max": 85.0,     # 65 <= score < 85 -> High; >= 85 -> Critical
}

# Upload security limits
MAX_PDF_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

# Ensure directories exist
for _d in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, MODEL_REGISTRY_DIR, DATABASE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

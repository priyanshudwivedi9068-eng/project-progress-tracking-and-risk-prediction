"""Download and inspect the highest-signal Kaggle project-management datasets.

Selected Kaggle datasets:
1. `ka66ledata/project-management-risk-raw` (4,000 projects, 51 features):
   Enterprise project-level budgets, timelines, complexity, schedule pressure,
   resource availability, historical delivery success rate, and 4-tier Risk_Level.
2. `revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk` (15,000 records, 38 features):
   Software delivery work-item completion (planned vs completed story points),
   blocked items, scope changes, technical debt, delivery_risk_probability, and sprint_outcome.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

import kagglehub
import pandas as pd

from config import (
    KAGGLE_EDA_SUMMARY_PATH,
    KAGGLE_PROJECT_RISK_PATH,
    KAGGLE_SPRINT_RISK_PATH,
)


KAGGLE_SOURCES = {
    "project_risk_raw": {
        "slug": "ka66ledata/project-management-risk-raw",
        "filename": "project_risk_raw_dataset.csv",
        "dest": KAGGLE_PROJECT_RISK_PATH,
    },
    "enterprise_agile_sprint": {
        "slug": "revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk",
        "filename": "enterprise_agile_sprint_risk.csv",
        "dest": KAGGLE_SPRINT_RISK_PATH,
    },
}


def fetch_kaggle_datasets(force: bool = False) -> Dict[str, Path]:
    """Download selected Kaggle datasets into `data/raw/` if not already cached locally."""
    paths: Dict[str, Path] = {}
    for key, spec in KAGGLE_SOURCES.items():
        dest: Path = spec["dest"]
        if dest.exists() and not force:
            paths[key] = dest
            continue

        cached_dir = Path(kagglehub.dataset_download(spec["slug"]))
        src_file = cached_dir / spec["filename"]
        if not src_file.exists():
            raise FileNotFoundError(f"Expected CSV '{spec['filename']}' not found in {cached_dir}")

        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dest)
        paths[key] = dest
    return paths


def run_kaggle_eda(summary_path: Path = KAGGLE_EDA_SUMMARY_PATH) -> Dict[str, Any]:
    """Run exploratory data analysis on both downloaded Kaggle datasets."""
    paths = fetch_kaggle_datasets()
    df_risk = pd.read_csv(paths["project_risk_raw"])
    df_sprint = pd.read_csv(paths["enterprise_agile_sprint"])

    summary: Dict[str, Any] = {
        "project_risk_raw": {
            "kaggle_slug": KAGGLE_SOURCES["project_risk_raw"]["slug"],
            "file": str(paths["project_risk_raw"].name),
            "row_count": int(len(df_risk)),
            "column_count": int(len(df_risk.columns)),
            "risk_level_distribution": {
                str(k): int(v) for k, v in df_risk["Risk_Level"].value_counts().items()
            },
            "project_type_distribution": {
                str(k): int(v) for k, v in df_risk["Project_Type"].value_counts().items()
            },
            "missing_columns": {
                col: int(cnt) for col, cnt in df_risk.isna().sum().items() if cnt > 0
            },
            "budget_usd_mean": round(float(df_risk["Project_Budget_USD"].mean()), 2),
            "timeline_months_mean": round(float(df_risk["Estimated_Timeline_Months"].mean()), 2),
        },
        "enterprise_agile_sprint": {
            "kaggle_slug": KAGGLE_SOURCES["enterprise_agile_sprint"]["slug"],
            "file": str(paths["enterprise_agile_sprint"].name),
            "row_count": int(len(df_sprint)),
            "column_count": int(len(df_sprint.columns)),
            "sprint_outcome_distribution": {
                str(k): int(v) for k, v in df_sprint["sprint_outcome"].value_counts().items()
            },
            "industry_distribution": {
                str(k): int(v) for k, v in df_sprint["industry"].value_counts().items()
            },
            "mean_completion_ratio": round(
                float((df_sprint["completed_story_points"] / df_sprint["planned_story_points"]).mean()),
                4,
            ),
            "mean_delivery_risk_probability": round(
                float(df_sprint["delivery_risk_probability"].mean()),
                4,
            ),
        },
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    eda = run_kaggle_eda()
    print("Kaggle datasets downloaded and analyzed:")
    print(json.dumps(eda, indent=2))

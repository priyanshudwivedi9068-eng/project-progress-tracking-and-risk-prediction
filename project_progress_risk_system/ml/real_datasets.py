"""Download, verify, clean, and map real-world open-source & commercial project datasets.

Selected Real-World Sources:
1. `ma-pmo/jira-sprint-delivery` (Hugging Face, CC-BY-4.0, derived from Zenodo Public Jira
   DOI: 10.5281/zenodo.15719919) — real mid-sprint snapshots & final sprint outcomes (2012-2021).
2. `Derek-Jones/Software-estimation-datasets/SiP` (GitHub, real commercial agile software tasks)
   — 12,299 tasks across 20 commercial projects with HoursEstimate, HoursActual, and dates.
3. `ma-pmo/jira-project-flow` (Hugging Face, CC-BY-4.0) — 590 real Jira project weekly time-series.
4. `Derek-Jones/Software-estimation-datasets` (`china.arff`, `Desharnais.csv`) — classic historical
   software project effort & duration benchmarks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import urllib.request

import numpy as np
import pandas as pd

from config import DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


JIRA_BASE = "https://huggingface.co/datasets/ma-pmo/jira-sprint-delivery/resolve/main"
JIRA_FLOW_URL = "https://huggingface.co/datasets/ma-pmo/jira-project-flow/resolve/main/series.parquet"
GH_EST_BASE = "https://raw.githubusercontent.com/Derek-Jones/Software-estimation-datasets/master"

REAL_JIRA_SPRINT_SNAPSHOTS_PATH = PROCESSED_DATA_DIR / "real_jira_sprint_snapshots.parquet"
REAL_SIP_OVERUN_PATH = PROCESSED_DATA_DIR / "real_sip_tasks_clean.parquet"
REAL_JIRA_FLOW_PATH = RAW_DATA_DIR / "real_jira_project_flow.parquet"
REAL_DATA_AUDIT_PATH = PROCESSED_DATA_DIR / "real_dataset_audit.json"


def _download_if_missing(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        dest.write_bytes(resp.read())
    return dest


def fetch_real_world_raw_datasets(force: bool = False) -> Dict[str, Path]:
    """Download verified real-world datasets into `data/raw/`."""
    files = {
        "jira_sprints_train": _download_if_missing(
            f"{JIRA_BASE}/sprints/train.parquet", RAW_DATA_DIR / "real_jira_sprints_train.parquet", force
        ),
        "jira_sprints_test": _download_if_missing(
            f"{JIRA_BASE}/sprints/test.parquet", RAW_DATA_DIR / "real_jira_sprints_test.parquet", force
        ),
        "jira_mid_train": _download_if_missing(
            f"{JIRA_BASE}/midpoint/train.parquet", RAW_DATA_DIR / "real_jira_midpoint_train.parquet", force
        ),
        "jira_mid_test": _download_if_missing(
            f"{JIRA_BASE}/midpoint/test.parquet", RAW_DATA_DIR / "real_jira_midpoint_test.parquet", force
        ),
        "jira_flow": _download_if_missing(JIRA_FLOW_URL, REAL_JIRA_FLOW_PATH, force),
        "sip_tasks": _download_if_missing(
            f"{GH_EST_BASE}/SiP/Sip-task-info.csv", RAW_DATA_DIR / "real_sip_task_info.csv", force
        ),
        "sip_dates": _download_if_missing(
            f"{GH_EST_BASE}/SiP/est-act-dates.csv", RAW_DATA_DIR / "real_sip_est_act_dates.csv", force
        ),
        "desharnais": _download_if_missing(
            f"{GH_EST_BASE}/Desharnais.csv", RAW_DATA_DIR / "real_desharnais.csv", force
        ),
        "china": _download_if_missing(
            f"{GH_EST_BASE}/china.arff", RAW_DATA_DIR / "real_china.arff", force
        ),
    }
    return files


def _build_jira_split(mid_path: Path, sprint_path: Path, split_label: str) -> pd.DataFrame:
    """Aggregate mid-sprint issue snapshots strictly at `as_of` and join final sprint outcomes."""
    mid = pd.read_parquet(mid_path)
    spr = pd.read_parquet(sprint_path)

    # Strictly observable mid-sprint snapshot features (NO post-sprint values)
    agg = mid.groupby(["collection", "board_id", "sprint_id"], as_index=False).agg(
        sprint_start=("sprint_start", "first"),
        sprint_end=("sprint_end", "first"),
        as_of=("as_of", "first"),
        n_issues_mid=("issue_key", "count"),
        total_tasks=("sprint_committed", "first"),
        story_points=("sprint_points", "first"),
        task_completion_rate=("sprint_done_share_so_far", "first"),
        open_share=("sprint_open_share", "first"),
        started_share=("sprint_started_share", "first"),
        remaining_duration=("days_left_in_sprint", "first"),
        planned_duration=("sprint_length_days", "first"),
        board_prior_sprints=("board_prior_sprints", "first"),
        board_prior_completion_rate=("board_prior_completion_rate", "first"),
        avg_issue_age_days=("age_days", "mean"),
        stale_task_ratio=("since_status_days", lambda s: float((s >= 5).mean())),
        carried_in_ratio=("sprints_before", lambda s: float((s > 0).mean())),
        unassigned_ratio=("has_assignee", lambda s: float((s == 0).mean())),
        mean_assignee_load=("assignee_load", "mean"),
        max_assignee_load=("assignee_load", "max"),
        mean_status_changes=("status_changes_since_start", "mean"),
        bug_ratio=("bug", "mean"),
        in_review_ratio=("in_review", "mean"),
        avg_priority=("priority", "mean"),
    )

    merged = agg.merge(
        spr[["collection", "board_id", "sprint_id", "sprint_complete", "done_share", "carried_over_share"]],
        on=["collection", "board_id", "sprint_id"],
        how="inner",
    )

    merged["total_tasks"] = np.maximum(1.0, merged["total_tasks"].astype(float))
    merged["completed_tasks"] = np.round(merged["task_completion_rate"] * merged["total_tasks"])
    merged["pending_tasks"] = np.maximum(0.0, merged["total_tasks"] - merged["completed_tasks"])
    merged["overdue_tasks"] = np.round(merged["stale_task_ratio"] * merged["total_tasks"])
    merged["overdue_task_ratio"] = np.round(merged["stale_task_ratio"], 4)

    merged["planned_duration"] = np.maximum(1.0, merged["planned_duration"].astype(float))
    merged["elapsed_duration"] = np.maximum(0.5, merged["planned_duration"] - merged["remaining_duration"])
    merged["time_elapsed_ratio"] = np.round(merged["elapsed_duration"] / merged["planned_duration"], 4)
    merged["schedule_deviation"] = np.round(merged["time_elapsed_ratio"] - merged["task_completion_rate"], 4)
    merged["deadline_proximity"] = np.round(
        1.0 - (merged["remaining_duration"] / merged["planned_duration"]), 4
    )

    # Preserve genuine missingness for first-time boards (-1.0 sentinel -> NaN so imputer learns median!)
    merged["historical_completion_rate"] = np.where(
        merged["board_prior_sprints"] > 0, merged["board_prior_completion_rate"], np.nan
    )
    # Resource load proxy (1 - unassigned_ratio, adjusted slightly by overload > 3 concurrent tasks)
    merged["resource_utilization"] = np.round(
        np.clip((1.0 - merged["unassigned_ratio"]) * 0.85 + np.minimum(merged["max_assignee_load"], 8.0) * 0.04, 0.2, 1.3),
        4,
    )

    # Ground-truth real targets
    sprint_end_dt = pd.to_datetime(merged["sprint_end"], errors="coerce")
    sprint_comp_dt = pd.to_datetime(merged["sprint_complete"], errors="coerce")
    merged["missed_deadline"] = (sprint_comp_dt > sprint_end_dt).astype(int)
    merged["final_completion_pct"] = np.round(np.clip(merged["done_share"] * 100.0, 0.0, 100.0), 2)
    merged["delivery_at_risk"] = (
        ((merged["missed_deadline"] == 1) & (merged["done_share"] < 0.75))
        | (merged["done_share"] < 0.35)
    ).astype(int)

    merged["split"] = split_label
    merged["group_id"] = merged["collection"].astype(str) + "::" + merged["board_id"].astype(str)
    merged["origin_dataset"] = "ma-pmo/jira-sprint-delivery"
    merged["origin_record_id"] = (
        merged["collection"].astype(str)
        + "_B"
        + merged["board_id"].astype(str)
        + "_S"
        + merged["sprint_id"].astype(str)
    )
    merged["is_real_world"] = True
    return merged


def build_clean_sip_dataset(sip_path: Path, dates_path: Path) -> pd.DataFrame:
    """Clean and join SiP commercial agile tasks and dates without target leakage."""
    tasks = pd.read_csv(sip_path, encoding="latin1")
    dates = pd.read_csv(dates_path, encoding="latin1").drop_duplicates(subset=["TaskNumber"])

    df = tasks.merge(dates, on="TaskNumber", how="left")
    for col in ("EstimateOn", "StartedOn", "CompletedOn"):
        df[col] = pd.to_datetime(df[col], format="%d-%b-%y", errors="coerce")

    df = df[(df["HoursEstimate"] > 0) & (df["HoursActual"] >= 0)].copy()
    df["actual_duration_days"] = (df["CompletedOn"] - df["StartedOn"]).dt.days
    df["actual_duration_days"] = df["actual_duration_days"].where(df["actual_duration_days"] >= 0, np.nan)
    df["effort_overrun"] = (df["HoursActual"] > df["HoursEstimate"]).astype(int)
    df["effort_ratio"] = np.round(df["HoursActual"] / np.maximum(df["HoursEstimate"], 0.25), 4)

    # Developer & project historical workload computed purely from prior tasks in chronological order
    df = df.sort_values(["EstimateOn", "TaskNumber"], kind="mergesort").reset_index(drop=True)
    df["dev_prior_tasks"] = df.groupby("AssignedToID").cumcount()
    df["proj_prior_tasks"] = df.groupby("ProjectCode").cumcount()
    df["origin_dataset"] = "Derek-Jones/SiP"
    df["is_real_world"] = True
    return df


def prepare_all_real_datasets(force: bool = False) -> Dict[str, Any]:
    """Download, verify, clean, and persist real-world training & validation datasets."""
    files = fetch_real_world_raw_datasets(force=force)

    jira_train = _build_jira_split(files["jira_mid_train"], files["jira_sprints_train"], "train")
    jira_test = _build_jira_split(files["jira_mid_test"], files["jira_sprints_test"], "test")
    jira_all = pd.concat([jira_train, jira_test], ignore_index=True)
    REAL_JIRA_SPRINT_SNAPSHOTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    jira_all.to_parquet(REAL_JIRA_SPRINT_SNAPSHOTS_PATH, index=False)

    sip_clean = build_clean_sip_dataset(files["sip_tasks"], files["sip_dates"])
    sip_clean.to_parquet(REAL_SIP_OVERUN_PATH, index=False)

    flow_df = pd.read_parquet(files["jira_flow"])

    audit = {
        "jira_sprint_snapshots": {
            "source": "ma-pmo/jira-sprint-delivery (Zenodo Public Jira 10.5281/zenodo.15719919)",
            "license": "CC-BY-4.0",
            "is_real_world": True,
            "total_sprints": int(len(jira_all)),
            "train_sprints": int(len(jira_train)),
            "test_sprints": int(len(jira_test)),
            "unique_boards": int(jira_all["group_id"].nunique()),
            "collections": jira_all["collection"].value_counts().to_dict(),
            "train_date_range": [str(jira_train["sprint_start"].min()), str(jira_train["sprint_start"].max())],
            "test_date_range": [str(jira_test["sprint_start"].min()), str(jira_test["sprint_start"].max())],
            "missed_deadline_rate": round(float(jira_all["missed_deadline"].mean()), 4),
            "delivery_at_risk_rate": round(float(jira_all["delivery_at_risk"].mean()), 4),
            "mean_final_completion_pct": round(float(jira_all["final_completion_pct"].mean()), 2),
        },
        "sip_commercial_tasks": {
            "source": "Derek-Jones/Software-estimation-datasets/SiP",
            "is_real_world": True,
            "total_tasks": int(len(sip_clean)),
            "unique_projects": int(sip_clean["ProjectCode"].nunique()),
            "effort_overrun_rate": round(float(sip_clean["effort_overrun"].mean()), 4),
            "median_hours_estimate": round(float(sip_clean["HoursEstimate"].median()), 2),
            "median_hours_actual": round(float(sip_clean["HoursActual"].median()), 2),
        },
        "jira_project_flow": {
            "source": "ma-pmo/jira-project-flow",
            "license": "CC-BY-4.0",
            "is_real_world": True,
            "total_projects": int(len(flow_df)),
        },
    }
    REAL_DATA_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    summary = prepare_all_real_datasets()
    print(json.dumps(summary, indent=2))

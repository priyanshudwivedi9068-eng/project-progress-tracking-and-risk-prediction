"""Historical progress tracking, velocity analytics, and slowdown detection."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import DATABASE_PATH, REAL_JIRA_FLOW_PATH
from database import db
from utils.helpers import safe_divide


def record_snapshot_from_current_state(
    project_id: int,
    snapshot_date: Optional[str] = None,
    week_label: str = "",
    notes: str = "",
    db_path: Path = DATABASE_PATH,
) -> Optional[int]:
    """Capture a point-in-time snapshot from current project, tasks, milestones, and latest prediction."""
    proj = db.get_project(project_id, db_path=db_path)
    if not proj:
        return None
    tasks = db.get_project_tasks(project_id, db_path=db_path)
    milestones = db.get_project_milestones(project_id, db_path=db_path)
    pred = db.get_latest_prediction(project_id, db_path=db_path)

    total_tasks = len(tasks)
    completed_tasks = sum(1 for t in tasks if t.get("status") == "Completed")
    overdue_tasks = sum(1 for t in tasks if t.get("status") in ("Overdue", "Blocked"))
    total_ms = len(milestones)
    comp_ms = sum(1 for m in milestones if m.get("status") == "Completed")
    del_ms = sum(1 for m in milestones if m.get("status") == "Delayed")

    actual_prog = round(safe_divide(completed_tasks, total_tasks, 0.0) * 100.0, 2)
    snap_date = snapshot_date or date.today().isoformat()
    if not week_label:
        existing_snaps = db.get_project_snapshots(project_id, db_path=db_path)
        week_label = f"Week {len(existing_snaps) + 1}"

    return db.insert_project_snapshot(
        project_id=project_id,
        snapshot={
            "snapshot_date": snap_date,
            "week_label": week_label,
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "overdue_tasks": overdue_tasks,
            "total_milestones": total_ms,
            "completed_milestones": comp_ms,
            "delayed_milestones": del_ms,
            "budget_spent": float(proj.get("budget_spent") or 0.0),
            "resource_utilization": proj.get("resource_utilization"),
            "actual_progress": actual_prog,
            "estimated_progress": pred.get("estimated_progress") if pred else actual_prog,
            "delay_probability": pred.get("delay_probability") if pred else None,
            "notes": notes,
        },
        db_path=db_path,
    )


def compute_historical_analytics(
    project_id: int,
    db_path: Path = DATABASE_PATH,
) -> Dict[str, Any]:
    """Compute velocity, completion-rate deltas, overdue growth, and slowdown detection."""
    proj = db.get_project(project_id, db_path=db_path)
    snapshots = db.get_project_snapshots(project_id, db_path=db_path)
    if not snapshots:
        return {
            "has_history": False,
            "snapshot_count": 0,
            "snapshots": [],
            "average_velocity_pct": 0.0,
            "latest_velocity_pct": 0.0,
            "velocity_change_pct": 0.0,
            "overdue_growth": 0,
            "budget_burn_growth": 0.0,
            "is_slowing_down": False,
            "slowdown_reason": "At least 2 historical snapshots are required to detect velocity trends.",
        }

    budget_total = float((proj or {}).get("budget") or 0.0)
    enriched: List[Dict[str, Any]] = []
    velocities: List[float] = []

    for idx, snap in enumerate(snapshots):
        prev = snapshots[idx - 1] if idx > 0 else None
        vel = round(float(snap["actual_progress"]) - float(prev["actual_progress"]), 2) if prev else 0.0
        if prev:
            velocities.append(vel)
        over_delta = int(snap["overdue_tasks"]) - int(prev["overdue_tasks"]) if prev else 0
        budget_util_pct = round(safe_divide(float(snap["budget_spent"]), budget_total, 0.0) * 100.0, 2) if budget_total > 0 else 0.0

        enriched.append(
            {
                **snap,
                "velocity_delta_pct": vel,
                "overdue_delta": over_delta,
                "budget_utilization_pct": budget_util_pct,
                "milestone_completion_pct": round(
                    safe_divide(snap["completed_milestones"], snap["total_milestones"], 0.0) * 100.0, 1
                ),
            }
        )

    avg_vel = round(sum(velocities) / len(velocities), 2) if velocities else 0.0
    latest_vel = velocities[-1] if velocities else 0.0
    prev_vel = velocities[-2] if len(velocities) >= 2 else latest_vel
    vel_change = round(latest_vel - prev_vel, 2)

    overdue_growth = int(snapshots[-1]["overdue_tasks"]) - int(snapshots[0]["overdue_tasks"])
    budget_burn_growth = round(float(snapshots[-1]["budget_spent"]) - float(snapshots[0]["budget_spent"]), 2)

    is_slowing = False
    reasons: List[str] = []
    if len(velocities) >= 2 and latest_vel < prev_vel * 0.70 and latest_vel < avg_vel:
        is_slowing = True
        reasons.append(f"Latest completion velocity ({latest_vel:+.1f}%/period) dropped below prior pace ({prev_vel:+.1f}%).")
    if overdue_growth >= 2:
        is_slowing = True
        reasons.append(f"Overdue tasks increased by +{overdue_growth} across tracked snapshots.")
    if len(snapshots) >= 2 and snapshots[-1].get("delay_probability") is not None and snapshots[0].get("delay_probability") is not None:
        prob_jump = float(snapshots[-1]["delay_probability"]) - float(snapshots[0]["delay_probability"])
        if prob_jump >= 0.12:
            is_slowing = True
            reasons.append(f"Predicted delay probability rose by +{prob_jump * 100:.1f} percentage points.")

    return {
        "has_history": True,
        "snapshot_count": len(enriched),
        "snapshots": enriched,
        "average_velocity_pct": avg_vel,
        "latest_velocity_pct": latest_vel,
        "velocity_change_pct": vel_change,
        "overdue_growth": overdue_growth,
        "budget_burn_growth": budget_burn_growth,
        "is_slowing_down": is_slowing,
        "slowdown_reason": " ".join(reasons) if reasons else "Project progress velocity is steady or accelerating.",
    }


def load_real_jira_flow_projects(limit: int = 30) -> List[Dict[str, Any]]:
    """Load real-world weekly issue flow trajectories from `ma-pmo/jira-project-flow`."""
    if not REAL_JIRA_FLOW_PATH.exists():
        return []
    df = pd.read_parquet(REAL_JIRA_FLOW_PATH).head(limit)
    out: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        ts = list(row["timestamp"])[-26:]
        created = list(row["created"])[-26:]
        resolved = list(row["resolved"])[-26:]
        open_series = list(row["open"])[-26:]
        out.append(
            {
                "id": str(row["id"]),
                "collection": str(row["collection"]),
                "project": str(row["project"]),
                "timestamps": [str(t) for t in ts],
                "created": [int(x) for x in created],
                "resolved": [int(x) for x in resolved],
                "open": [int(x) for x in open_series],
            }
        )
    return out

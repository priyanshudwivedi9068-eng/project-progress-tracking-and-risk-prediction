"""Parameterized SQLite database interface with foreign-key enforcement."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

from config import DATABASE_PATH, SCHEMA_PATH


@contextmanager
def get_connection(db_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and automatic commit/rollback."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DATABASE_PATH, schema_path: Path = SCHEMA_PATH) -> None:
    """Initialize SQLite schema tables and indexes if they do not exist."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def create_project(project_data: Dict[str, Any], db_path: Path = DATABASE_PATH) -> int:
    """Insert a new project record and return its primary key ID."""
    sql = """
        INSERT INTO projects (
            name, description, project_manager, project_type, project_complexity,
            start_date, deadline, planned_duration, elapsed_duration,
            budget, budget_spent, resource_info, resource_utilization, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = (
        project_data["name"],
        project_data.get("description", ""),
        project_data.get("project_manager", ""),
        project_data.get("project_type", "Software Development"),
        project_data.get("project_complexity", "Medium"),
        project_data.get("start_date"),
        project_data.get("deadline"),
        project_data.get("planned_duration"),
        project_data.get("elapsed_duration"),
        project_data.get("budget"),
        project_data.get("budget_spent", 0.0) or 0.0,
        project_data.get("resource_info", ""),
        project_data.get("resource_utilization") if project_data.get("resource_utilization") is not None else 0.78,
        project_data.get("status", "Active"),
    )
    with get_connection(db_path) as conn:
        cur = conn.execute(sql, params)
        return int(cur.lastrowid)


def get_project(project_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a single project by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row else None


def list_projects(
    search: str = "",
    status: str = "All",
    db_path: Path = DATABASE_PATH,
) -> List[Dict[str, Any]]:
    """List projects with optional search text and status filter."""
    clauses = []
    params: List[Any] = []
    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(name LIKE ? OR project_manager LIKE ? OR project_type LIKE ?)")
        params.extend([like, like, like])
    if status and status != "All":
        clauses.append("status = ?")
        params.append(status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM projects {where_sql} ORDER BY updated_at DESC, id DESC"
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def update_project(project_id: int, updates: Dict[str, Any], db_path: Path = DATABASE_PATH) -> bool:
    """Update allowed project columns using parameterized SQL."""
    allowed = {
        "name",
        "description",
        "project_manager",
        "project_type",
        "project_complexity",
        "start_date",
        "deadline",
        "planned_duration",
        "elapsed_duration",
        "budget",
        "budget_spent",
        "resource_info",
        "resource_utilization",
        "status",
    }
    filtered = {k: v for k, v in updates.items() if k in allowed}
    if not filtered:
        return False

    assignments = ", ".join(f"{col} = ?" for col in filtered.keys())
    sql = f"UPDATE projects SET {assignments}, updated_at = datetime('now') WHERE id = ?"
    params = [*filtered.values(), project_id]
    with get_connection(db_path) as conn:
        cur = conn.execute(sql, params)
        return cur.rowcount > 0


def delete_project(project_id: int, db_path: Path = DATABASE_PATH) -> bool:
    """Delete a project and all cascaded child records."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return cur.rowcount > 0


def replace_project_tasks(project_id: int, tasks: List[Dict[str, Any]], db_path: Path = DATABASE_PATH) -> None:
    """Replace all tasks for a project atomically."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM tasks WHERE project_id = ?", (project_id,))
        for task in tasks:
            conn.execute(
                """
                INSERT INTO tasks (project_id, title, description, deadline, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    str(task.get("title", "Untitled Task")).strip() or "Untitled Task",
                    str(task.get("description", "")),
                    task.get("deadline"),
                    task.get("status", "Not Started"),
                ),
            )
        conn.execute("UPDATE projects SET updated_at = datetime('now') WHERE id = ?", (project_id,))


def get_project_tasks(project_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    """Retrieve all tasks belonging to a project."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM tasks WHERE project_id = ? ORDER BY id ASC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def replace_project_milestones(
    project_id: int,
    milestones: List[Dict[str, Any]],
    db_path: Path = DATABASE_PATH,
) -> None:
    """Replace all milestones for a project atomically."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM milestones WHERE project_id = ?", (project_id,))
        for ms in milestones:
            conn.execute(
                """
                INSERT INTO milestones (project_id, title, description, deadline, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    str(ms.get("title", "Untitled Milestone")).strip() or "Untitled Milestone",
                    str(ms.get("description", "")),
                    ms.get("deadline"),
                    ms.get("status", "Pending"),
                ),
            )
        conn.execute("UPDATE projects SET updated_at = datetime('now') WHERE id = ?", (project_id,))


def get_project_milestones(project_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    """Retrieve all milestones belonging to a project."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM milestones WHERE project_id = ? ORDER BY id ASC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def insert_document_metadata(
    project_id: int,
    file_name: str,
    file_size_bytes: int,
    page_count: int,
    is_scanned: bool,
    warnings: List[str],
    db_path: Path = DATABASE_PATH,
) -> int:
    """Store uploaded document metadata without retaining sensitive document body text."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (
                project_id, file_name, file_size_bytes, page_count, is_scanned, extraction_warnings_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (project_id, file_name, file_size_bytes, page_count, int(is_scanned), json.dumps(warnings)),
        )
        return int(cur.lastrowid)


def get_project_documents(project_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    """List uploaded document metadata for a project."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE project_id = ? ORDER BY uploaded_at DESC, id DESC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_prediction_record(project_id: int, prediction_data: Dict[str, Any], db_path: Path = DATABASE_PATH) -> int:
    """Persist a new prediction snapshot for a project."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                project_id, actual_progress, estimated_progress, progress_status,
                remaining_work_pct, schedule_deviation_pct, expected_completion_date,
                delay_probability, delay_prediction, risk_category, model_versions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                prediction_data["actual_progress"],
                prediction_data["estimated_progress"],
                prediction_data["progress_status"],
                prediction_data["remaining_work_pct"],
                prediction_data["schedule_deviation_pct"],
                prediction_data.get("expected_completion_date"),
                prediction_data["delay_probability"],
                prediction_data["delay_prediction"],
                prediction_data["risk_category"],
                json.dumps(prediction_data.get("model_versions", {})),
            ),
        )
        return int(cur.lastrowid)


def get_latest_prediction(project_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Fetch the most recent prediction snapshot for a project."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE project_id = ? ORDER BY id DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        return dict(row) if row else None


def save_risk_analysis_record(project_id: int, analysis: Dict[str, Any], db_path: Path = DATABASE_PATH) -> int:
    """Persist full risk analysis and explainability snapshot for a project."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO risk_analysis (
                project_id, overall_risk_score, risk_severity, risk_category,
                delay_probability, risk_indicators_json, contributing_factors_json,
                recommendations_json, explanation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                analysis["overall_risk_score"],
                analysis["risk_severity"],
                analysis["risk_category"],
                analysis["delay_probability"],
                json.dumps(analysis["risk_indicators"]),
                json.dumps(analysis["contributing_factors"]),
                json.dumps(analysis["recommendations"]),
                analysis["explanation"],
            ),
        )
        return int(cur.lastrowid)


def get_latest_risk_analysis(project_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Fetch and deserialize the latest risk analysis record for a project."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM risk_analysis WHERE project_id = ? ORDER BY id DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        if not row:
            return None
        record = dict(row)
        record["risk_indicators"] = json.loads(record.pop("risk_indicators_json"))
        record["contributing_factors"] = json.loads(record.pop("contributing_factors_json"))
        record["recommendations"] = json.loads(record.pop("recommendations_json"))
        return record

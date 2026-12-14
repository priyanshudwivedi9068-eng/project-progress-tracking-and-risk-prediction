"""Parameterized SQLite database interface with foreign-key enforcement, snapshots, users, and audit logs."""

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


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_db(db_path: Path = DATABASE_PATH, schema_path: Path = SCHEMA_PATH) -> None:
    """Initialize SQLite schema tables, indexes, and idempotent column upgrades."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)
        _ensure_column(conn, "projects", "owner_id", "INTEGER")
        _ensure_column(conn, "tasks", "dependencies_json", "TEXT DEFAULT '[]'")
        _ensure_column(conn, "documents", "uploaded_by", "INTEGER")
        _ensure_column(conn, "documents", "extraction_confidence", "REAL NOT NULL DEFAULT 1.0")
        _ensure_column(conn, "predictions", "decision_threshold", "REAL NOT NULL DEFAULT 0.35")
        _ensure_column(conn, "predictions", "model_version", "TEXT NOT NULL DEFAULT '2.0.0'")
        _ensure_column(conn, "predictions", "feature_payload_json", "TEXT DEFAULT '{}'")


# ---------- Users & Audit Logs ----------

def create_user(
    email: str,
    full_name: str,
    password_hash: str,
    role: str = "Project Manager",
    db_path: Path = DATABASE_PATH,
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO users (email, full_name, password_hash, role) VALUES (?, ?, ?, ?)",
            (email.strip().lower(), full_name.strip(), password_hash, role),
        )
        return int(cur.lastrowid)


def get_user_by_email(email: str, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def list_users(db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, email, full_name, role, is_active, created_at FROM users ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def update_user_role_status(
    user_id: int,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
    db_path: Path = DATABASE_PATH,
) -> bool:
    updates: List[str] = []
    params: List[Any] = []
    if role is not None:
        updates.append("role = ?")
        params.append(role)
    if is_active is not None:
        updates.append("is_active = ?")
        params.append(int(is_active))
    if not updates:
        return False
    params.append(user_id)
    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
        return cur.rowcount > 0


def insert_audit_log(
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    user_id: Optional[int] = None,
    user_email: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    db_path: Path = DATABASE_PATH,
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (user_id, user_email, action, resource_type, resource_id, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, user_email, action, resource_type, resource_id, json.dumps(details or {})),
        )
        return int(cur.lastrowid)


def list_audit_logs(limit: int = 100, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Projects, Tasks & Milestones ----------

def create_project(project_data: Dict[str, Any], db_path: Path = DATABASE_PATH) -> int:
    """Insert a new project record and return its primary key ID."""
    sql = """
        INSERT INTO projects (
            owner_id, name, description, project_manager, project_type, project_complexity,
            start_date, deadline, planned_duration, elapsed_duration,
            budget, budget_spent, resource_info, resource_utilization, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = (
        project_data.get("owner_id"),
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
        project_data.get("resource_utilization"),
        project_data.get("status", "Active"),
    )
    with get_connection(db_path) as conn:
        cur = conn.execute(sql, params)
        return int(cur.lastrowid)


def get_project(project_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row else None


def list_projects(
    search: str = "",
    status: str = "All",
    owner_id: Optional[int] = None,
    db_path: Path = DATABASE_PATH,
) -> List[Dict[str, Any]]:
    clauses = []
    params: List[Any] = []
    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(name LIKE ? OR project_manager LIKE ? OR project_type LIKE ?)")
        params.extend([like, like, like])
    if status and status != "All":
        clauses.append("status = ?")
        params.append(status)
    if owner_id is not None:
        clauses.append("(owner_id = ? OR owner_id IS NULL)")
        params.append(owner_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM projects {where_sql} ORDER BY updated_at DESC, id DESC"
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def update_project(project_id: int, updates: Dict[str, Any], db_path: Path = DATABASE_PATH) -> bool:
    allowed = {
        "owner_id",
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
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return cur.rowcount > 0


def replace_project_tasks(project_id: int, tasks: List[Dict[str, Any]], db_path: Path = DATABASE_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM tasks WHERE project_id = ?", (project_id,))
        for task in tasks:
            deps = task.get("dependencies", [])
            if isinstance(deps, str):
                deps = [d.strip() for d in deps.split(",") if d.strip()]
            conn.execute(
                """
                INSERT INTO tasks (project_id, title, description, deadline, status, dependencies_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    str(task.get("title", "Untitled Task")).strip() or "Untitled Task",
                    str(task.get("description", "")),
                    task.get("deadline"),
                    task.get("status", "Not Started"),
                    json.dumps(deps),
                ),
            )
        conn.execute("UPDATE projects SET updated_at = datetime('now') WHERE id = ?", (project_id,))


def get_project_tasks(project_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM tasks WHERE project_id = ? ORDER BY id ASC",
            (project_id,),
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            try:
                item["dependencies"] = json.loads(item.get("dependencies_json") or "[]")
            except Exception:
                item["dependencies"] = []
            out.append(item)
        return out


def replace_project_milestones(
    project_id: int,
    milestones: List[Dict[str, Any]],
    db_path: Path = DATABASE_PATH,
) -> None:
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
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM milestones WHERE project_id = ? ORDER BY id ASC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Historical Project Snapshots ----------

def insert_project_snapshot(
    project_id: int,
    snapshot: Dict[str, Any],
    db_path: Path = DATABASE_PATH,
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO project_snapshots (
                project_id, snapshot_date, week_label, total_tasks, completed_tasks, overdue_tasks,
                total_milestones, completed_milestones, delayed_milestones, budget_spent,
                resource_utilization, actual_progress, estimated_progress, delay_probability, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                snapshot["snapshot_date"],
                snapshot.get("week_label", ""),
                int(snapshot.get("total_tasks", 0)),
                int(snapshot.get("completed_tasks", 0)),
                int(snapshot.get("overdue_tasks", 0)),
                int(snapshot.get("total_milestones", 0)),
                int(snapshot.get("completed_milestones", 0)),
                int(snapshot.get("delayed_milestones", 0)),
                float(snapshot.get("budget_spent", 0.0) or 0.0),
                snapshot.get("resource_utilization"),
                float(snapshot.get("actual_progress", 0.0)),
                snapshot.get("estimated_progress"),
                snapshot.get("delay_probability"),
                snapshot.get("notes", ""),
            ),
        )
        return int(cur.lastrowid)


def get_project_snapshots(project_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM project_snapshots WHERE project_id = ? ORDER BY snapshot_date ASC, id ASC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Documents, Predictions, Risk Analysis ----------

def insert_document_metadata(
    project_id: int,
    file_name: str,
    file_size_bytes: int,
    page_count: int,
    is_scanned: bool,
    warnings: List[str],
    extraction_confidence: float = 1.0,
    uploaded_by: Optional[int] = None,
    db_path: Path = DATABASE_PATH,
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (
                project_id, uploaded_by, file_name, file_size_bytes, page_count,
                is_scanned, extraction_confidence, extraction_warnings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                uploaded_by,
                file_name,
                file_size_bytes,
                page_count,
                int(is_scanned),
                float(extraction_confidence),
                json.dumps(warnings),
            ),
        )
        return int(cur.lastrowid)


def get_project_documents(project_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE project_id = ? ORDER BY uploaded_at DESC, id DESC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_prediction_record(project_id: int, prediction_data: Dict[str, Any], db_path: Path = DATABASE_PATH) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                project_id, actual_progress, estimated_progress, progress_status,
                remaining_work_pct, schedule_deviation_pct, expected_completion_date,
                delay_probability, delay_prediction, decision_threshold, risk_category,
                model_version, model_versions_json, feature_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                prediction_data.get("decision_threshold", 0.35),
                prediction_data["risk_category"],
                prediction_data.get("model_version", "2.0.0"),
                json.dumps(prediction_data.get("model_versions", {})),
                json.dumps(prediction_data.get("feature_payload", {})),
            ),
        )
        return int(cur.lastrowid)


def get_latest_prediction(project_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE project_id = ? ORDER BY id DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        return dict(row) if row else None


def list_all_predictions(limit: int = 500, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_risk_analysis_record(project_id: int, analysis: Dict[str, Any], db_path: Path = DATABASE_PATH) -> int:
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

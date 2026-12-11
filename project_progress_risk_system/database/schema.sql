PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    project_manager TEXT DEFAULT '',
    project_type TEXT NOT NULL DEFAULT 'Software Development',
    project_complexity TEXT NOT NULL DEFAULT 'Medium',
    start_date TEXT,
    deadline TEXT,
    planned_duration INTEGER,
    elapsed_duration INTEGER,
    budget REAL,
    budget_spent REAL DEFAULT 0.0,
    resource_info TEXT DEFAULT '',
    resource_utilization REAL DEFAULT 0.78,
    status TEXT NOT NULL DEFAULT 'Active',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    deadline TEXT,
    status TEXT NOT NULL DEFAULT 'Not Started',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS milestones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    deadline TEXT,
    status TEXT NOT NULL DEFAULT 'Pending',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    file_name TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    is_scanned INTEGER NOT NULL DEFAULT 0,
    extraction_warnings_json TEXT DEFAULT '[]',
    uploaded_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    actual_progress REAL NOT NULL,
    estimated_progress REAL NOT NULL,
    progress_status TEXT NOT NULL,
    remaining_work_pct REAL NOT NULL,
    schedule_deviation_pct REAL NOT NULL,
    expected_completion_date TEXT,
    delay_probability REAL NOT NULL,
    delay_prediction INTEGER NOT NULL,
    risk_category TEXT NOT NULL,
    model_versions_json TEXT DEFAULT '{}',
    predicted_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS risk_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    overall_risk_score REAL NOT NULL,
    risk_severity TEXT NOT NULL,
    risk_category TEXT NOT NULL,
    delay_probability REAL NOT NULL,
    risk_indicators_json TEXT NOT NULL,
    contributing_factors_json TEXT NOT NULL,
    recommendations_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    analyzed_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_tasks_project_id ON tasks(project_id);
CREATE INDEX IF NOT EXISTS idx_milestones_project_id ON milestones(project_id);
CREATE INDEX IF NOT EXISTS idx_documents_project_id ON documents(project_id);
CREATE INDEX IF NOT EXISTS idx_predictions_project_id ON predictions(project_id);
CREATE INDEX IF NOT EXISTS idx_risk_analysis_project_id ON risk_analysis(project_id);

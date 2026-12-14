# System Architecture Documentation

## High-Level Architecture

```mermaid
flowchart LR
    User["Project Manager / Analyst"] --> UI["Streamlit Multipage UI (10 Pages)"]
    User --> API["FastAPI REST API (/api/v1/*)"]
    UI --> Services["Service Layer (Project, Prediction, Document, Historical)"]
    API --> Auth["JWT + Bcrypt + RBAC Auth"]
    API --> Services
    Services --> DocProc["Document Intelligence (PyMuPDF + OCR + NLTK + Confidence)"]
    Services --> ML["Real-World ML Pipelines (LightGBM / XGBoost / RF / GBR / Linear)"]
    Services --> Risk["5D Risk Engine + SHAP Explainability"]
    Services --> Sim["What-If Scenario Simulator"]
    Services --> PDFOut["Executive PDF Report Generator"]
    Services --> DB["SQLAlchemy ORM / Alembic (SQLite or PostgreSQL)"]
    ML --> MLOps["Model Registry & PSI/KS Drift Monitor"]
```

## Key Design Decisions

1. **Real-World Chronological & Grouped Validation:** Models train on `ma-pmo/jira-sprint-delivery` (CC-BY-4.0, 2012–2020 train vs 2020–2021 test) and `Derek-Jones/SiP` using `GroupKFold` / `StratifiedGroupKFold` so snapshots from the same board or project never leak across splits.
2. **Scale-Invariant Feature Schema:** Active ML models rely on scale-invariant completion, overdue/stale, schedule-deviation, resource, and historical completion ratios rather than raw day counts, allowing sprint-trained patterns to generalize across multi-month projects.
3. **Clear Separation of ML vs Rule-Based Scoring:** `delay_probability` and `estimated_progress` come strictly from trained ML models; the 5-dimensional risk breakdown (`Schedule`, `Budget`, `Task Completion`, `Milestone`, `Resource`) provides transparent rule-based operational scoring for dimensions absent from open-source Jira logs (e.g., USD budgets).
4. **Dual Persistence Compatibility:** Supports zero-setup local SQLite (`database/db.py`) as well as PostgreSQL + SQLAlchemy + Alembic migrations (`backend/database/` + `alembic/`).

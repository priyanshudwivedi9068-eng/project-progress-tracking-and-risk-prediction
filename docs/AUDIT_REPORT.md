# Phase 1: Complete Existing Repository Audit Report

**Repository:** `project-progress-tracking-and-risk-prediction` (`project_progress_risk_system/`)  
**Audit Date:** 2026-12-14  
**Base Commit:** `c0455d9` (`main`)

---

## 1. Existing Architecture & Verified Inventory

| Component | Existing Files | Current Capabilities |
|---|---|---|
| **Configuration** | `config.py`, `.streamlit/config.toml` | Centralizes paths, domain constants, feature lists, and risk bands (`0.35 / 0.65`). |
| **Document Processing** | `document_processing/{pdf_extractor,text_cleaner,nlp_extractor,data_structuring}.py` | PyMuPDF text extraction, scanned-PDF detection, optional `pytesseract` OCR fallback, regex + NLTK POS task/milestone/date/money extraction, DataFrame structuring. |
| **ML Pipeline** | `ml/{generate_dataset,kaggle_loader,preprocess,train_progress,train_risk,evaluate,predict}.py` | Dual objectives: `XGBRegressor` / `RandomForestRegressor` for progress (`progress_model.pkl`) and `LogisticRegression` / `RF` / `XGBClassifier` for delay (`delay_model.pkl`). Downloads 2 Kaggle datasets for offline benchmarks. |
| **Risk Engine** | `risk_analysis/{risk_scoring,recommendations,risk_engine}.py` | 5-dimensional 0–100 risk scores, linear/tree SHAP explanations, trigger-linked recommendations. |
| **Database** | `database/{schema.sql,db.py}` | Local SQLite (`project_risk.db`) with 6 tables (`projects`, `tasks`, `milestones`, `documents`, `predictions`, `risk_analysis`) and parameterized CRUD. |
| **Services** | `services/{project_service,prediction_service,document_service}.py` | Coordinates PDF review saving, DB reads, ML inference, and portfolio KPI aggregation. |
| **Frontend** | `app.py`, `pages/1..6_*.py`, `utils/{charts,ui_theme,sample_data}.py` | Warm-minimal Streamlit multipage UI with Plotly charts and inline task editor. |
| **Tests** | `tests/test_{database,extraction,predictions,risk_engine}.py` | 10 passing unit/integration tests covering CRUD, PDF extraction, prediction validation, and risk engine. |

---

## 2. Verified Weaknesses & Gaps (Confirmed in Source Code)

1. **Active App Models Trained on Synthetic Data (`ml/train_progress.py`, `ml/train_risk.py`):**
   - Although `ml/kaggle_loader.py` downloads 2 Kaggle datasets into `data/raw/`, both `train_progress_models()` and `train_risk_models()` default to `data/synthetic_projects.csv` (2,500 generated records). Real-world open-source/commercial historical datasets (Jira, SiP, PROMISE) are not yet integrated into active inference models.
2. **Constant Defaults During Inference (`ml/preprocess.py` lines 57–59, 67–69):**
   - `engineer_project_features()` fills `resource_utilization = 0.78`, `historical_velocity = 1.0`, and `historical_delay_rate = 0.20` with fixed constants whenever optional history is absent, masking actual historical project trajectory.
3. **Manual Overdue & Delayed Status Dependency (`services/prediction_service.py` lines 27, 32):**
   - `build_ml_input_from_db()` counts overdue tasks and delayed milestones *only* via `status == "Overdue"` / `status == "Delayed"`. Tasks/milestones with `deadline < reference_date` and non-completed status are not automatically flagged overdue.
4. **Inconsistent Risk Thresholds & Naming (`config.py`, `ml/predict.py`, `risk_analysis/risk_scoring.py`, `utils/charts.py`):**
   - `ml/predict.py:167` hardcodes `delay_pred = int(delay_prob >= 0.50)` instead of a validation-calibrated decision threshold.
   - `risk_scoring.py:10–17` uses `<30 / 30–55 / 55–75 / >=75` for severity while `utils/charts.py:124` colors bars at `<35 / 35–65 / >=65`.
   - `risk_scoring.py:86` labels the 5th risk dimension `"Performance Risk"` rather than `"Resource Risk"` alongside Schedule, Budget, Task, and Milestone risk.
5. **No Longitudinal Historical Progress Tracking:**
   - There is no `project_snapshots` entity, no weekly velocity/acceleration computation, no slowdown alerting, and no grouped/chronological validation (`GroupKFold` / time-split) for snapshots.
6. **No What-If Scenario Simulator:**
   - Project managers cannot interactively simulate deadline extensions, resource increases, budget adjustments, or task completions against live ML models.
7. **PDF Extraction Confidence & Dependencies:**
   - `nlp_extractor.py` records text notes for fallback fields but lacks structured per-field confidence scores (`0.0–1.0`), completion-percentage extraction, and task dependency extraction.
8. **No Production Backend API, Auth, RBAC, or Postgres/Alembic Support:**
   - No FastAPI REST API layer, Pydantic schemas, SQLAlchemy ORM + Alembic migrations, password hashing, JWT authentication, role-based access control, or audit log table.
9. **No Automated PDF Report Export:**
   - No downloadable executive PDF summary combining progress forecasts, SHAP risk attributions, historical trends, and recommendations.
10. **No MLOps Monitoring, CI/CD, or Containerization:**
    - Missing model/dataset registry metadata, prediction logging, PSI/KS data-drift detection, Dockerfile/Compose, and GitHub Actions workflow.

---

## 3. Recommended Upgrade Plan

1. **Phase 2 (Dataset Research & Ingestion):** Benchmark 12+ candidate datasets across Hugging Face, GitHub, Kaggle, UCI, and Zenodo; select authentic real-world historical datasets (`ma-pmo/jira-sprint-delivery`, `ma-pmo/jira-project-flow`, `Derek-Jones/SiP`, `china.arff`, `Desharnais.csv`) with full provenance & license records.
2. **Phase 3 (ML & Explainability Upgrade):** Train chronological + board-grouped models (`Linear/Logistic`, `Random Forest`, `Gradient Boosting`, `XGBoost`, `LightGBM`) with PR-AUC, calibration curves, validation-tuned thresholds, unified risk thresholds, and SHAP explanations.
3. **Phase 4–5 (Historical Tracking & What-If Simulator):** Add snapshot velocity/slowdown analytics and interactive scenario simulation comparing baseline vs simulated ML forecasts.
4. **Phase 6 (PDF Intelligence Upgrade):** Add confidence scoring, completion % and dependency parsing, strict upload validation, and editable review screen.
5. **Phase 7–8 (FastAPI Backend, SQLAlchemy/Alembic & Security):** Build REST APIs, dual SQLite/PostgreSQL SQLAlchemy layer, JWT auth + PBKDF2/bcrypt password hashing, RBAC, and audit logging.
6. **Phase 9–11 (Enterprise Streamlit UI, PDF Reports & MLOps):** Upgrade UI with unified navigation, 13 structured sections/views, ReportLab executive PDF reports, and real PSI/KS drift + performance monitoring.
7. **Phase 12 (Tests, Docker, CI/CD & Documentation):** Expand pytest suite (API, auth, drift, scenario, PDF reports, regression), add Dockerfile, `docker-compose.yml`, GitHub Actions CI, `.env.example`, architecture diagrams, and interview prep guide.

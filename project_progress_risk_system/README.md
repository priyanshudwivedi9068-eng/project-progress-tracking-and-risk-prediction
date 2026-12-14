# AI-Powered Project Progress & Risk Analysis System (v2.0 Enterprise Platform)

An end-to-end **Predictive Project Intelligence Platform** combining Document Intelligence (PyMuPDF + OCR + NLTK), real-world Machine Learning models (XGBoost, LightGBM, Scikit-learn, SHAP), Longitudinal Velocity Tracking, What-If Scenario Simulation, Automated Executive PDF Reporting, MLOps Drift Monitoring, FastAPI REST APIs with JWT/RBAC, SQLAlchemy/Alembic persistence (SQLite & PostgreSQL), and a Streamlit multipage dashboard.

---

## 1. Key Capabilities

- **Real-World Trained ML Pipelines:**
  - **Model 1 — Project Progress Prediction:** Compares Ridge Regression, Random Forest, Gradient Boosting, XGBoost, and LightGBM on `ma-pmo/jira-sprint-delivery` (CC-BY-4.0, 2012–2020 train vs 2020–2021 chronological test + 5-fold `GroupKFold` by `board_id`).
  - **Model 2 — Project Delay Prediction:** Predicts schedule/delivery misses with out-of-fold `StratifiedGroupKFold` threshold tuning, ROC-AUC, PR-AUC, and Brier calibration.
  - **Commercial Effort Overrun Model:** Evaluated on `Derek-Jones/SiP` (12,299 real commercial agile tasks across 20 projects via `GroupKFold`).
- **Explainable 5-Dimensional Risk Engine:** Separates ML probabilities + **SHAP** drivers from rule-based scoring across **Schedule**, **Budget**, **Task Completion**, **Milestone**, and **Resource Risk** (`<35 Low`, `35–65 Medium`, `65–85 High`, `>=85 Critical`).
- **Historical Progress Tracking:** Periodic snapshots track progress velocity, overdue task growth, burn rate, and slowdown alerts alongside 590 real Jira weekly flow trajectories (`ma-pmo/jira-project-flow`).
- **What-If Scenario Simulation:** Simulates deadline extensions, resource adjustments, budget changes, and task/milestone completions with explicit Original vs Simulated comparisons.
- **Document Intelligence:** Extracts metadata, tasks, dependencies, milestones, dates, budgets, and per-field confidence scores (`0.0–1.0`) with scanned-PDF OCR fallback and editable human validation.
- **Automated Executive PDF Reports:** Downloadable multi-section ReportLab PDFs with KPIs, 5D risk breakdown, SHAP attributions, historical velocity, and corrective recommendations.
- **Production Backend, Security & MLOps:** FastAPI REST API (`/api/v1/*`), JWT + `bcrypt` auth, RBAC (`Admin`, `Project Manager`, `Analyst`, `Viewer`), `audit_logs`, SQLAlchemy + Alembic migrations, Model Registry, and **PSI / Kolmogorov-Smirnov** drift detection.

---

## 2. Verified Real-World Evaluation Results

| Pipeline | Dataset & Validation Split | Selected Model | Verified Hold-Out Metrics |
|---|---|---|---|
| **Model 1: Progress Prediction** | `ma-pmo/jira-sprint-delivery` (`3,396` train `2012–2020` / `1,498` test `2020–2021`) | **XGBoost Regressor** | **MAE = 11.75%**, **RMSE = 15.22%**, **R² = 0.4792**, GroupCV R² = `0.5388` |
| **Model 2: Delay Prediction** | `ma-pmo/jira-sprint-delivery` (`delivery_at_risk`, tuned threshold `0.26`) | **XGBoost Classifier** | **ROC-AUC = 0.8292**, **PR-AUC = 0.8949**, **Recall = 0.9701**, **F1 = 0.8226**, **Brier = 0.1575** |
| **Commercial Effort Overrun** | `Derek-Jones/SiP` (`12,299` tasks, 4 unseen test projects) | **Logistic Regression** | **ROC-AUC = 0.5955**, **PR-AUC = 0.4484**, **Recall = 1.0000** |

See [docs/AUDIT_REPORT.md](../docs/AUDIT_REPORT.md), [docs/DATASET_RESEARCH_REPORT.md](../docs/DATASET_RESEARCH_REPORT.md), [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md), and [docs/INTERVIEW_PREP.md](../docs/INTERVIEW_PREP.md).

---

## 3. Quickstart & Execution Commands

### Local Python Setup
```powershell
cd project_progress_risk_system
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"
```

### Data Preparation & Model Training
```powershell
python -m ml.real_datasets
python -m ml.train_progress
python -m ml.train_risk
```

### Run Tests, FastAPI Backend & Streamlit Frontend
```powershell
# Run full automated test suite
pytest -v

# Start FastAPI REST API (http://localhost:8000/docs)
uvicorn backend.main:app --reload --port 8000

# Start Streamlit UI (http://localhost:8501)
streamlit run app.py
```

### Docker Compose Deployment (PostgreSQL + FastAPI + Streamlit)
```bash
cp project_progress_risk_system/.env.example .env
docker compose up --build
```

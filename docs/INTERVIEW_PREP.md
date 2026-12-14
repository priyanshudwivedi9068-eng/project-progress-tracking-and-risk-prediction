# Technical & Placement Interview Preparation Guide

## 1. Elevator Pitch
> "I built an end-to-end Predictive Project Intelligence Platform that ingests unstructured project PDFs using PyMuPDF and NLTK, stores project states and historical snapshots in a relational database exposed via FastAPI with JWT/RBAC, and runs real-world ML models trained on 4,894 historical Jira sprints and 12,299 commercial SiP tasks to forecast completion progress, predict deadline delays, explain risk drivers with SHAP, simulate What-If interventions, and monitor data drift via PSI and Kolmogorov-Smirnov tests."

## 2. Core ML & Data Science Talking Points

### Why Two Separate ML Objectives?
- **Model 1 (Progress Prediction — Regression):** Estimates expected final completion % (`0–100%`) using `MAE`, `RMSE`, and `R²`.
- **Model 2 (Delay Prediction — Classification):** Predicts probability of missing deadline/delivery target using `ROC-AUC`, `PR-AUC`, `Recall`, `F1`, and `Brier Score` calibration.
- Combining them would conflate *current completion volume* with *future schedule failure risk* (e.g., a project at 75% progress can still be high-risk if critical remaining tasks are blocked and over budget).

### How Was Data Leakage Prevented?
1. **Mid-Sprint Snapshot Alignment:** Features are aggregated strictly at the sprint midpoint (`as_of`), never touching post-completion fields (`done_share`, `sprint_complete`, `carried_over_share`).
2. **Chronological Hold-Out Split:** Training uses `2012–2020` (`3,396` sprints) and testing evaluates unseen future `2020–2021` (`1,498` sprints).
3. **Board/Project Grouping:** Cross-validation uses `GroupKFold` / `StratifiedGroupKFold` grouped by `board_id` (Jira) and `ProjectCode` (SiP) so the same project never appears in both train and validation folds.
4. **Threshold Tuning Without Test Leakage:** Classification thresholds (`0.26`) are selected on out-of-fold validation probabilities (`cross_val_predict`) maximizing `F1.5` (prioritizing Recall on delayed projects).

### Why Real-World Data Replaced Synthetic-Only Training
- Initially the system relied on synthetic project records (`R² = 0.99`), which masks real-world variance.
- Replacing active training with `ma-pmo/jira-sprint-delivery` (`4,894` real sprints) and `Derek-Jones/SiP` (`12,299` commercial tasks) produced realistic, verifiable metrics: Progress `R² = 0.4792` (`MAE = 11.75%`) and Delay `ROC-AUC = 0.8292`, `PR-AUC = 0.8949`, `Recall = 0.9701`.

### Explainability & MLOps
- **SHAP:** Unwraps `XGBClassifier` / `RandomForestClassifier` with `shap.TreeExplainer` to surface top positive and negative drivers per project.
- **Drift Monitoring:** Saves training feature quantiles/deciles (`drift_baseline.json`) and computes **Population Stability Index (PSI)** (`>=0.10` moderate, `>=0.25` significant) and **2-sample KS-test** p-values against live prediction feature logs.

## 3. Software Engineering & Backend Talking Points
- **FastAPI + Pydantic v2:** Typed REST endpoints (`/api/v1/projects`, `/documents/extract`, `/simulate`, `/report/pdf`, `/mlops/drift`).
- **Security:** `bcrypt` salted password hashing, HS256 JWT tokens, RBAC (`Admin`, `Project Manager`, `Analyst`, `Viewer`), project-ownership checks, 15 MB PDF size caps, and persistent `audit_logs`.
- **SQLAlchemy 2.0 + Alembic + Docker:** Supports both SQLite and PostgreSQL via `DATABASE_URL` environment configuration, containerized with `Dockerfile` and `docker-compose.yml` plus GitHub Actions CI.

# AI-Powered Project Progress & Risk Analysis System

An end-to-end Machine Learning, NLP, and Document Intelligence application for analyzing project PDF reports, estimating true project progress, predicting delay risk, explaining contributing drivers with SHAP, and managing project portfolios through an interactive Streamlit dashboard backed by SQLite.

---

## 1. Project Overview

Project managers regularly receive heterogeneous status reports, schedules, proposals, and budget documents in PDF format. Manually translating those documents into accurate completion forecasts and early risk warnings is slow and error-prone.

The **AI-Powered Project Progress & Risk Analysis System** automates this workflow:
1. Extracts structured project metadata, tasks, milestones, budgets, and timelines from uploaded PDF documents using **PyMuPDF** and **NLTK**.
2. Enables human-in-the-loop review and editing before persisting records into a relational **SQLite** database.
3. Runs **two independent ML pipelines** (Progress Estimation Regression + Delay & Risk Classification) trained with **Scikit-learn** and **XGBoost**.
4. Explains every risk verdict using **SHAP** feature contributions, five-dimensional risk scoring, and evidence-linked corrective recommendations.

---

## 2. Problem Statement

Traditional project dashboards rely on simplistic deterministic ratios such as `completed_tasks / total_tasks`. That metric ignores milestone bottlenecks, overdue-task rework, schedule slippage, budget burn anomalies, resource overload, and project complexity—often masking impending delivery delays until late in the lifecycle.

This system bridges unstructured project documentation and predictive ML analytics so teams can detect schedule and performance risks early and act on data-driven recommendations.

---

## 3. Objectives

### Why Two Separate Prediction Objectives Are Required

Project **progress estimation** and **delay risk classification** answer fundamentally different operational questions and exhibit distinct feature dynamics:

| Dimension | Objective A: Progress Estimation | Objective B: Delay & Risk Prediction |
| --- | --- | --- |
| **Question Answered** | *"How much true deliverable value has been completed right now?"* | *"Given current velocity and pressures, how likely is this project to miss its deadline?"* |
| **ML Problem Type** | Supervised Regression (`0–100%`) | Supervised Binary Classification + Risk Tiering (`Low`, `Medium`, `High`) |
| **Core Outputs** | ML-estimated completion %, actual task completion %, remaining work %, schedule deviation, expected completion date | Delay probability, risk category, 0–100 performance risk score, SHAP drivers, corrective actions |
| **Why Separate?** | A project can be 75% complete yet **High Risk** if remaining critical-path tasks are overdue and budget is exhausted; conversely, a project at 20% progress early in its timeline can be **Low Risk**. Combining them into one target conflates current state with future failure probability. |

---

## 4. Technology Stack

- **Language:** Python 3.11
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `RandomForestClassifier`, `LogisticRegression`, `ColumnTransformer`, `RandomizedSearchCV`), XGBoost (`XGBRegressor`, `XGBClassifier`)
- **Explainability:** SHAP (`LinearExplainer` / `TreeExplainer` contributions)
- **NLP & Document Processing:** PyMuPDF (`pymupdf`), NLTK, optional OCR fallback (`pytesseract` + `Pillow`)
- **Data Processing:** Pandas, NumPy, KaggleHub
- **Visualization & UI:** Streamlit, Plotly
- **Persistence & Serialization:** SQLite (`sqlite3` with foreign keys), Joblib

---

## 5. System Architecture

```
PDF Upload ─► PyMuPDF Extraction (+ Optional OCR) ─► Text Cleaning & Sectioning
                                                            │
                                                            ▼
SQLite Database ◄── Human Validation UI ◄── NLP Entity, Task & Milestone Extraction
      │
      ├──► Objective A: Progress Regressor (progress_model.pkl) ──► Progress & Completion Forecast
      │
      └──► Objective B: Delay Classifier (delay_model.pkl) ──────► SHAP + 5D Risk Engine + Actions
```

### Folder Structure

```
project_progress_risk_system/
├── app.py
├── requirements.txt
├── README.md
├── config.py
├── database/
│   ├── db.py
│   └── schema.sql
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic_projects.csv
├── models/
│   ├── progress_model.pkl
│   ├── delay_model.pkl
│   ├── progress_preprocessor.pkl
│   └── risk_preprocessor.pkl
├── ml/
│   ├── generate_dataset.py
│   ├── kaggle_loader.py
│   ├── preprocess.py
│   ├── train_progress.py
│   ├── train_risk.py
│   ├── evaluate.py
│   └── predict.py
├── document_processing/
│   ├── pdf_extractor.py
│   ├── text_cleaner.py
│   ├── nlp_extractor.py
│   └── data_structuring.py
├── risk_analysis/
│   ├── risk_engine.py
│   ├── risk_scoring.py
│   └── recommendations.py
├── services/
│   ├── project_service.py
│   ├── prediction_service.py
│   └── document_service.py
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Upload_Document.py
│   ├── 3_Project_Analysis.py
│   ├── 4_Risk_Prediction.py
│   ├── 5_Model_Performance.py
│   └── 6_Project_Management.py
├── utils/
│   ├── helpers.py
│   ├── validators.py
│   ├── charts.py
│   ├── sample_data.py
│   └── ui_theme.py
└── tests/
    ├── test_database.py
    ├── test_extraction.py
    ├── test_predictions.py
    └── test_risk_engine.py
```

---

## 6. ML Algorithms

- **Objective A (Progress Estimation):**
  - `RandomForestRegressor` (tuned via 5-fold CV `RandomizedSearchCV`)
  - `XGBRegressor` (tuned via 5-fold CV `RandomizedSearchCV`) — **Selected Best Model**
- **Objective B (Delay & Risk Classification):**
  - `LogisticRegression` (with `class_weight="balanced"`, tuned regularization) — **Selected Best Model**
  - `RandomForestClassifier` (with `class_weight="balanced"`)
  - `XGBClassifier` (with `scale_pos_weight` imbalance adjustment)
  - Selection prioritizes **Recall** on delayed/high-risk projects alongside **ROC-AUC** and **F1-score**.

---

## 7. Dataset Description

The system keeps **training datasets** strictly separate from **uploaded user projects** in SQLite:

1. **Canonical Project Schema Dataset (`data/synthetic_projects.csv` — 2,500 records):**
   - Explicitly labeled `data_source = "synthetic"`.
   - Captures all canonical PDF/SQLite schema fields (`project_type`, `project_complexity`, `total_tasks`, `completed_tasks`, `pending_tasks`, `overdue_tasks`, `total_milestones`, `completed_milestones`, `delayed_milestones`, `planned_duration`, `elapsed_duration`, `budget`, `budget_spent`, `resource_utilization`, `schedule_deviation`, `actual_progress`, `estimated_progress`, `delay_status`, `risk_category`) with realistic non-linear relationships and zero target leakage.
   - Synthetic metrics are never claimed as real-world validation accuracy; real historical CSVs can replace `SYNTHETIC_DATASET_PATH` directly.
2. **Kaggle Benchmark Datasets (`data/raw/` via `ml/kaggle_loader.py`):**
   - **`ka66ledata/project-management-risk-raw`** (`kaggle_project_risk_raw.csv`, 4,000 projects, 51 features): Enterprise budgets, timelines, complexity, schedule pressure, resource availability, and 4-tier `Risk_Level`.
   - **`revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk`** (`kaggle_enterprise_agile_sprint_risk.csv`, 15,000 sprint records, 38 features): Work-item completion (`completed_story_points` vs `planned_story_points`), blocked items, dependencies, `delivery_risk_probability`, and `sprint_outcome`.

---

## 8. PDF Processing Workflow

`PDF Upload → PyMuPDF Text Extraction (+ Scanned Check / Optional OCR) → Text Cleaning → Section Splitting & NLTK Sentence Tokenization → Entity, Date, Money, Task & Milestone Extraction → Structured Pandas DataFrames → User Review & Validation → SQLite Persistence`

- Gracefully handles invalid, empty, or corrupted PDFs.
- Flags scanned image-heavy PDFs and supports optional OCR via `pytesseract` when Tesseract is installed locally.
- Never silently invents missing values; surfaces explicit extraction warnings for user verification.

---

## 9. Risk Prediction Methodology

The Risk Engine (`risk_analysis/risk_engine.py`) blends ML classification with domain diagnostics:
1. **ML Delay Classifier:** Outputs `delay_probability` (0–1) and maps bands to `Low` (< 0.35), `Medium` (0.35–0.65), and `High` (>= 0.65).
2. **5-Dimensional Risk Scoring (0–100):** Evaluates **Schedule Risk**, **Budget Risk**, **Task Completion Risk**, **Milestone Risk**, and **Performance Risk**.
3. **SHAP Explainability:** Computes per-feature contributions showing top risk-increasing and risk-mitigating drivers.
4. **Actionable Recommendations:** Links corrective actions directly to detected triggers (e.g., overdue tasks, budget burn mismatch, delayed milestones, resource overload).

---

## 10. Evaluation Metrics

### Canonical App Models (Hold-Out Test Split)
- **Objective A (Progress Estimation — Selected: XGBoost Regressor):**
  - `XGBRegressor`: **MAE = 2.07%**, **RMSE = 2.63%**, **R² = 0.9928** (5-fold CV R² = 0.9928)
  - `RandomForestRegressor`: MAE = 2.38%, RMSE = 3.11%, R² = 0.9899 (5-fold CV R² = 0.9911)
- **Objective B (Delay Classification — Selected: Logistic Regression):**
  - `LogisticRegression`: Accuracy = 0.782, Precision = 0.7617, **Recall = 0.7376**, F1 = 0.7494, **ROC-AUC = 0.8439** (CV ROC-AUC = 0.8473)
  - `RandomForestClassifier`: Accuracy = 0.780, Precision = 0.7581, Recall = 0.7376, F1 = 0.7477, ROC-AUC = 0.8427
  - `XGBClassifier`: Accuracy = 0.776, Precision = 0.7608, Recall = 0.7195, F1 = 0.7395, ROC-AUC = 0.8413

### Kaggle Real-Dataset Benchmarks
- **Kaggle Project Management Risk (`ka66ledata/project-management-risk-raw`, 4,000 rows — High/Critical Risk):**
  - `LogisticRegression`: Accuracy = 0.9075, Precision = 0.8929, **Recall = 0.9028**, F1 = 0.8978, **ROC-AUC = 0.9729**
  - `XGBClassifier`: Accuracy = 0.9000, Precision = 0.8867, Recall = 0.8917, F1 = 0.8892, ROC-AUC = 0.9681
  - `RandomForestClassifier`: Accuracy = 0.8300, Precision = 0.8237, Recall = 0.7917, F1 = 0.8074, ROC-AUC = 0.9177
- **Kaggle Enterprise Agile Sprint Delivery Risk (`revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk`, 15,000 rows, leak-free pre-sprint features):**
  - Sprint Risk Classification: Logistic Regression ROC-AUC = **0.8000**, XGBoost ROC-AUC = 0.7941, Random Forest ROC-AUC = 0.7899
  - Sprint Completion Regression: XGBoost MAE = **8.37%**, RMSE = **10.48%**, R² = **0.5476**

---

## 11. Installation Instructions

```bash
cd project_progress_risk_system
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"
```

*(Optional)* For scanned-PDF OCR support, install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) on your OS PATH.

---

## 12. Execution Commands

```bash
# 1. Generate canonical synthetic dataset & run EDA
python -m ml.generate_dataset

# 2. Download & analyze Kaggle datasets
python -m ml.kaggle_loader

# 3. Train & evaluate Objective A (Progress) and Objective B (Delay Risk) + Kaggle benchmarks
python -m ml.train_progress
python -m ml.train_risk

# 4. Run full automated test suite
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## 13. Screenshots

Run `streamlit run app.py` and capture views across the six multipage tabs:
- **Overview Dashboard (`1_Dashboard.py`):** Portfolio KPI cards, Actual vs ML Progress chart, Risk donut, and Status summary.
- **Upload Project Document (`2_Upload_Document.py`):** PDF uploader, extraction warnings, and editable Task/Milestone tables.
- **Project Analysis (`3_Project_Analysis.py`):** Actual vs ML-estimated progress breakdown, expected completion date, and budget/milestone stats.
- **Risk Prediction (`4_Risk_Prediction.py`):** Delay probability gauge, 5-dimensional risk bars, SHAP driver chart, and corrective action cards.
- **ML Model Performance (`5_Model_Performance.py`):** Objective A/B metrics, ROC curves, confusion matrix, and Kaggle benchmarks.
- **Project Management (`6_Project_Management.py`):** Search/filter, task/milestone updates, re-prediction, and deletion confirmation.

---

## 14. Limitations

- **Synthetic Canonical Baseline:** Because no single public dataset contains all 20 canonical task, milestone, duration, and USD budget attributes simultaneously, the active app models train on synthetic project-schema records while Kaggle datasets provide external validation benchmarks.
- **PDF Format Variability:** Highly irregular multi-column PDF layouts or scanned PDFs without an installed local Tesseract binary may require manual completion in the review UI.
- **Point-in-Time Snapshots:** Current predictions evaluate a single project snapshot rather than longitudinal time-series sprint trajectories.

---

## 15. Future Enhancements

- Replace synthetic baseline records with organization-specific historical project exports via `train_progress.py` / `train_risk.py`.
- Add longitudinal burndown/burn-up trend tracking across repeated weekly PDF uploads for the same project.
- Support Jira, Asana, and MS Project XML/CSV direct connectors alongside PDF ingestion.
- Add automated PDF executive risk-report exports.

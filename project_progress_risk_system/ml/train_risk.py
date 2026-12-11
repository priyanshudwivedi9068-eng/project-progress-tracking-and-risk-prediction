"""Training pipeline for Objective B: Project Delay & Risk Classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

from config import (
    DELAY_MODEL_PATH,
    KAGGLE_METRICS_PATH,
    KAGGLE_PROJECT_RISK_PATH,
    KAGGLE_SPRINT_RISK_PATH,
    RANDOM_SEED,
    RISK_CATEGORICAL_FEATURES,
    RISK_METRICS_PATH,
    RISK_NUMERIC_FEATURES,
    RISK_PREPROCESSOR_PATH,
    SYNTHETIC_DATASET_PATH,
)
from ml.evaluate import evaluate_classification_model, extract_feature_importance
from ml.kaggle_loader import fetch_kaggle_datasets
from ml.preprocess import (
    _build_preprocessor,
    build_risk_preprocessor,
    engineer_project_features,
    get_feature_names_out,
)


def _selection_score(metrics: Dict[str, Any]) -> float:
    """Prioritize Recall on delayed/high-risk projects while penalizing false-alarm collapse via F1/ROC-AUC."""
    return 0.45 * float(metrics["recall"]) + 0.35 * float(metrics["roc_auc"]) + 0.20 * float(metrics["f1"])


def train_risk_models(
    dataset_path: Path = SYNTHETIC_DATASET_PATH,
    data_source_label: str = "synthetic",
) -> Dict[str, Any]:
    """Train, tune, compare, and persist the best Delay Risk Classifier."""
    df = pd.read_csv(dataset_path)
    df = engineer_project_features(df)

    feature_cols = RISK_NUMERIC_FEATURES + RISK_CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["delay_status"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    preprocessor = build_risk_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = get_feature_names_out(preprocessor)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    neg_count = int((y_train == 0).sum())
    pos_count = max(1, int((y_train == 1).sum()))
    scale_pos = round(neg_count / pos_count, 3)

    # 1. Logistic Regression
    lr_search = RandomizedSearchCV(
        LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_SEED),
        param_distributions={"C": [0.05, 0.2, 0.5, 1.0, 2.5, 5.0]},
        n_iter=6,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    lr_search.fit(X_train_t, y_train)
    lr_best = lr_search.best_estimator_
    lr_prob = lr_best.predict_proba(X_test_t)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    lr_metrics = evaluate_classification_model(y_test, lr_pred, lr_prob)
    lr_metrics["cv_roc_auc"] = round(
        float(cross_val_score(lr_best, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()),
        4,
    )
    lr_metrics["best_params"] = lr_search.best_params_

    # 2. Random Forest Classifier
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1),
        param_distributions={
            "n_estimators": [150, 250, 350],
            "max_depth": [6, 10, 14, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        n_iter=8,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_search.fit(X_train_t, y_train)
    rf_best = rf_search.best_estimator_
    rf_prob = rf_best.predict_proba(X_test_t)[:, 1]
    rf_pred = (rf_prob >= 0.5).astype(int)
    rf_metrics = evaluate_classification_model(y_test, rf_pred, rf_prob)
    rf_metrics["cv_roc_auc"] = round(
        float(cross_val_score(rf_best, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()),
        4,
    )
    rf_metrics["best_params"] = rf_search.best_params_

    # 3. XGBoost Classifier
    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        param_distributions={
            "n_estimators": [150, 250, 350],
            "max_depth": [3, 4, 6],
            "learning_rate": [0.03, 0.06, 0.1],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
        },
        n_iter=8,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_search.fit(X_train_t, y_train)
    xgb_best = xgb_search.best_estimator_
    xgb_prob = xgb_best.predict_proba(X_test_t)[:, 1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)
    xgb_metrics = evaluate_classification_model(y_test, xgb_pred, xgb_prob)
    xgb_metrics["cv_roc_auc"] = round(
        float(cross_val_score(xgb_best, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()),
        4,
    )
    xgb_metrics["best_params"] = xgb_search.best_params_

    candidates = {
        "Logistic Regression": (lr_best, lr_metrics),
        "Random Forest Classifier": (rf_best, rf_metrics),
        "XGBoost Classifier": (xgb_best, xgb_metrics),
    }
    best_name, (best_model, _) = max(candidates.items(), key=lambda item: _selection_score(item[1][1]))

    joblib.dump(best_model, DELAY_MODEL_PATH)
    joblib.dump(preprocessor, RISK_PREPROCESSOR_PATH)

    report: Dict[str, Any] = {
        "objective": "Project Delay & Risk Classification",
        "data_source": data_source_label,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class_rate": round(float(y.mean()), 4),
        "selected_model": best_name,
        "selection_criterion": "0.45*Recall + 0.35*ROC_AUC + 0.20*F1",
        "models": {
            "Logistic Regression": lr_metrics,
            "Random Forest Classifier": rf_metrics,
            "XGBoost Classifier": xgb_metrics,
        },
        "feature_importance": extract_feature_importance(best_model, feature_names),
        "features_used": feature_names,
    }
    RISK_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _benchmark_classifiers(
    X: pd.DataFrame,
    y: np.ndarray,
    label: str,
    kaggle_slug: str,
    target_desc: str,
) -> Dict[str, Any]:
    """Run standardized 3-model classification benchmark on a Kaggle dataset."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    prep = _build_preprocessor(num_cols, cat_cols)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    fnames = get_feature_names_out(prep)

    scale_pos = round(int((y_train == 0).sum()) / max(1, int((y_train == 1).sum())), 3)

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_SEED),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, max_depth=14, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost Classifier": XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}
    for name, est in models.items():
        est.fit(X_train_t, y_train)
        prob = est.predict_proba(X_test_t)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[name] = evaluate_classification_model(y_test, pred, prob)
        fitted[name] = est

    best_name = max(results.keys(), key=lambda k: _selection_score(results[k]))
    return {
        "label": label,
        "kaggle_slug": kaggle_slug,
        "dataset_rows": int(len(X)),
        "target": target_desc,
        "positive_class_rate": round(float(y.mean()), 4),
        "selected_model": best_name,
        "models": results,
        "feature_importance": extract_feature_importance(fitted[best_name], fnames, top_n=12),
    }


def train_kaggle_risk_benchmarks() -> Dict[str, Any]:
    """Train and evaluate delay/risk classification on both downloaded Kaggle datasets."""
    fetch_kaggle_datasets()

    # 1. ka66ledata/project-management-risk-raw (4,000 rows)
    df_pm = pd.read_csv(KAGGLE_PROJECT_RISK_PATH)
    X_pm = df_pm.drop(columns=["Project_ID", "Risk_Level"]).copy()
    for c in X_pm.select_dtypes(exclude=[np.number]).columns:
        X_pm[c] = X_pm[c].fillna("Missing")
    y_pm = df_pm["Risk_Level"].isin(["High", "Critical"]).astype(int).values
    pm_bench = _benchmark_classifiers(
        X_pm,
        y_pm,
        label="Kaggle Project Management Risk (4,000 projects)",
        kaggle_slug="ka66ledata/project-management-risk-raw",
        target_desc="High or Critical Risk_Level vs Low/Medium",
    )

    # 2. revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk (15,000 rows, leak-free)
    df_sp = pd.read_csv(KAGGLE_SPRINT_RISK_PATH)
    drop_cols = [
        "sprint_id",
        "team_id",
        "sprint_start_date",
        "completed_story_points",
        "spillover_story_points",
        "escaped_defects",
        "median_cycle_time_days",
        "delivery_risk_probability",
        "sprint_outcome",
        "primary_failure_reason",
    ]
    X_sp = df_sp.drop(columns=drop_cols).copy()
    y_sp = (df_sp["sprint_outcome"] == "Failed").astype(int).values
    sp_bench = _benchmark_classifiers(
        X_sp,
        y_sp,
        label="Kaggle Enterprise Agile Sprint Delivery Risk (15,000 sprints)",
        kaggle_slug="revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk",
        target_desc="sprint_outcome == Failed",
    )

    existing: Dict[str, Any] = {}
    if KAGGLE_METRICS_PATH.exists():
        existing = json.loads(KAGGLE_METRICS_PATH.read_text(encoding="utf-8"))
    existing["project_risk_benchmark"] = pm_bench
    existing["sprint_risk_benchmark"] = sp_bench
    KAGGLE_METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


if __name__ == "__main__":
    app_report = train_risk_models()
    print("=== Canonical Delay Risk Model Report ===")
    print("Selected:", app_report["selected_model"])
    for m_name, m_vals in app_report["models"].items():
        print(
            f"  {m_name}: Acc={m_vals['accuracy']}, Prec={m_vals['precision']}, "
            f"Rec={m_vals['recall']}, F1={m_vals['f1']}, AUC={m_vals['roc_auc']}, CV_AUC={m_vals['cv_roc_auc']}"
        )

    kaggle_res = train_kaggle_risk_benchmarks()
    print("\n=== Kaggle Benchmarks ===")
    for k in ("project_risk_benchmark", "sprint_risk_benchmark"):
        b = kaggle_res[k]
        print(f"  {b['label']} -> Selected: {b['selected_model']}")
        for m_name, m_vals in b["models"].items():
            print(
                f"    {m_name}: Acc={m_vals['accuracy']}, Prec={m_vals['precision']}, "
                f"Rec={m_vals['recall']}, F1={m_vals['f1']}, AUC={m_vals['roc_auc']}"
            )

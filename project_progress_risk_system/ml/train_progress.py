"""Training pipeline for Objective A: Project Progress Estimation (Random Forest vs XGBoost)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from xgboost import XGBRegressor

from config import (
    KAGGLE_METRICS_PATH,
    KAGGLE_SPRINT_RISK_PATH,
    PROGRESS_CATEGORICAL_FEATURES,
    PROGRESS_METRICS_PATH,
    PROGRESS_MODEL_PATH,
    PROGRESS_NUMERIC_FEATURES,
    PROGRESS_PREPROCESSOR_PATH,
    RANDOM_SEED,
    SYNTHETIC_DATASET_PATH,
)
from ml.evaluate import evaluate_regression_model, extract_feature_importance
from ml.kaggle_loader import fetch_kaggle_datasets
from ml.preprocess import build_progress_preprocessor, engineer_project_features, get_feature_names_out


def train_progress_models(
    dataset_path: Path = SYNTHETIC_DATASET_PATH,
    data_source_label: str = "synthetic",
) -> Dict[str, Any]:
    """Train, tune, compare, and persist the best Progress Estimation regressor."""
    df = pd.read_csv(dataset_path)
    df = engineer_project_features(df)

    feature_cols = PROGRESS_NUMERIC_FEATURES + PROGRESS_CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["estimated_progress"].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )

    preprocessor = build_progress_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = get_feature_names_out(preprocessor)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 1. Random Forest Regressor with hyperparameter tuning
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
        param_distributions={
            "n_estimators": [120, 200, 300],
            "max_depth": [8, 12, 16, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        n_iter=8,
        cv=cv,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_search.fit(X_train_t, y_train)
    rf_best = rf_search.best_estimator_
    rf_pred = np.clip(rf_best.predict(X_test_t), 0.0, 100.0)
    rf_metrics = evaluate_regression_model(y_test, rf_pred)
    rf_metrics["cv_r2_mean"] = round(
        float(cross_val_score(rf_best, X_train_t, y_train, cv=cv, scoring="r2", n_jobs=-1).mean()),
        4,
    )
    rf_metrics["best_params"] = rf_search.best_params_

    # 2. XGBoost Regressor with hyperparameter tuning
    xgb_search = RandomizedSearchCV(
        XGBRegressor(random_state=RANDOM_SEED, n_jobs=-1, objective="reg:squarederror"),
        param_distributions={
            "n_estimators": [150, 250, 350],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.03, 0.06, 0.1],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
        },
        n_iter=8,
        cv=cv,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_search.fit(X_train_t, y_train)
    xgb_best = xgb_search.best_estimator_
    xgb_pred = np.clip(xgb_best.predict(X_test_t), 0.0, 100.0)
    xgb_metrics = evaluate_regression_model(y_test, xgb_pred)
    xgb_metrics["cv_r2_mean"] = round(
        float(cross_val_score(xgb_best, X_train_t, y_train, cv=cv, scoring="r2", n_jobs=-1).mean()),
        4,
    )
    xgb_metrics["best_params"] = xgb_search.best_params_

    # Select best model by lowest test RMSE (tie-break highest R²)
    candidates = {
        "Random Forest Regressor": (rf_best, rf_metrics),
        "XGBoost Regressor": (xgb_best, xgb_metrics),
    }
    best_name, (best_model, _) = min(
        candidates.items(),
        key=lambda item: (item[1][1]["rmse"], -item[1][1]["r2"]),
    )

    joblib.dump(best_model, PROGRESS_MODEL_PATH)
    joblib.dump(preprocessor, PROGRESS_PREPROCESSOR_PATH)

    report: Dict[str, Any] = {
        "objective": "Project Progress Estimation",
        "data_source": data_source_label,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_name,
        "models": {
            "Random Forest Regressor": rf_metrics,
            "XGBoost Regressor": xgb_metrics,
        },
        "feature_importance": extract_feature_importance(best_model, feature_names),
        "features_used": feature_names,
    }
    PROGRESS_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def train_kaggle_sprint_progress_benchmark() -> Dict[str, Any]:
    """Train and evaluate progress estimation on the 15,000-row Kaggle Agile Sprint dataset."""
    fetch_kaggle_datasets()
    df = pd.read_csv(KAGGLE_SPRINT_RISK_PATH)

    # Target: true sprint completion percentage (bounded 0-100)
    y = np.clip((df["completed_story_points"] / df["planned_story_points"]) * 100.0, 0.0, 100.0).values

    # Strictly pre-completion observable features (exclude completed/spillover/defects/outcome/risk_prob)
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
    X = df.drop(columns=drop_cols).copy()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_SEED)

    from ml.preprocess import _build_preprocessor

    prep = _build_preprocessor(num_cols, cat_cols)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    fnames = get_feature_names_out(prep)

    rf = RandomForestRegressor(n_estimators=160, max_depth=14, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train_t, y_train)
    rf_m = evaluate_regression_model(y_test, np.clip(rf.predict(X_test_t), 0.0, 100.0))

    xgb = XGBRegressor(
        n_estimators=220, max_depth=5, learning_rate=0.05, subsample=0.9,
        random_state=RANDOM_SEED, n_jobs=-1, objective="reg:squarederror",
    )
    xgb.fit(X_train_t, y_train)
    xgb_m = evaluate_regression_model(y_test, np.clip(xgb.predict(X_test_t), 0.0, 100.0))

    best_name = "XGBoost Regressor" if xgb_m["rmse"] <= rf_m["rmse"] else "Random Forest Regressor"
    best_est = xgb if best_name == "XGBoost Regressor" else rf

    result = {
        "kaggle_slug": "revanthtambisetty/enterprise-agile-sprint-performance-delivery-risk",
        "dataset_rows": int(len(df)),
        "target": "sprint_completion_pct (completed_story_points / planned_story_points * 100)",
        "selected_model": best_name,
        "models": {
            "Random Forest Regressor": rf_m,
            "XGBoost Regressor": xgb_m,
        },
        "feature_importance": extract_feature_importance(best_est, fnames, top_n=12),
    }

    existing = {}
    if KAGGLE_METRICS_PATH.exists():
        existing = json.loads(KAGGLE_METRICS_PATH.read_text(encoding="utf-8"))
    existing["sprint_progress_benchmark"] = result
    KAGGLE_METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    app_report = train_progress_models()
    print("=== Canonical Progress Model Report ===")
    print("Selected:", app_report["selected_model"])
    print("Models:", json.dumps(app_report["models"], indent=2))

    kaggle_report = train_kaggle_sprint_progress_benchmark()
    print("\n=== Kaggle Sprint Progress Benchmark ===")
    print("Selected:", kaggle_report["selected_model"])
    print("Models:", json.dumps(kaggle_report["models"], indent=2))

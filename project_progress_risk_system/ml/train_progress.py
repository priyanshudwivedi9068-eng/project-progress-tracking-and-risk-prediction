"""Model 1 Training Pipeline: Real-World Project Progress Estimation.

Compares Linear (Ridge), Random Forest, Gradient Boosting, XGBoost, and LightGBM
on chronological splits (2012-2020 train vs 2020-2021 test) and 5-fold GroupKFold
grouped by project board (`group_id`) to prevent snapshot data leakage.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from xgboost import XGBRegressor

from config import (
    MODEL_VERSION,
    PROGRESS_METRICS_PATH,
    PROGRESS_MODEL_PATH,
    PROGRESS_PREPROCESSOR_PATH,
    RANDOM_SEED,
    REAL_JIRA_SPRINT_SNAPSHOTS_PATH,
    REAL_MODEL_NUMERIC_FEATURES,
)
from ml.evaluate import evaluate_regression_model, extract_feature_importance
from ml.monitoring.drift import register_model_version, save_drift_baseline
from ml.preprocess import build_progress_preprocessor, engineer_project_features, get_feature_names_out
from ml.real_datasets import prepare_all_real_datasets


def train_progress_models() -> Dict[str, Any]:
    """Train and evaluate 5 progress regression models on real-world Jira snapshots."""
    if not REAL_JIRA_SPRINT_SNAPSHOTS_PATH.exists():
        prepare_all_real_datasets()

    df = engineer_project_features(pd.read_parquet(REAL_JIRA_SPRINT_SNAPSHOTS_PATH))
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    X_train = train_df[REAL_MODEL_NUMERIC_FEATURES]
    y_train = train_df["final_completion_pct"].astype(float).values
    groups_train = train_df["group_id"].values

    X_test = test_df[REAL_MODEL_NUMERIC_FEATURES]
    y_test = test_df["final_completion_pct"].astype(float).values

    preprocessor = build_progress_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = get_feature_names_out(preprocessor)

    # Persist baseline feature distributions for MLOps drift monitoring
    save_drift_baseline(train_df, REAL_MODEL_NUMERIC_FEATURES)

    gkf = GroupKFold(n_splits=5)

    models = {
        "Ridge Regression": Ridge(alpha=5.0, random_state=RANDOM_SEED),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=220, max_depth=10, min_samples_leaf=4, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.85, random_state=RANDOM_SEED
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="reg:squarederror",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "LightGBM Regressor": LGBMRegressor(
            n_estimators=220,
            max_depth=5,
            num_leaves=24,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    results: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}
    for name, est in models.items():
        cv_r2 = cross_val_score(est, X_train_t, y_train, cv=gkf, groups=groups_train, scoring="r2", n_jobs=-1)
        cv_mae = -cross_val_score(
            est, X_train_t, y_train, cv=gkf, groups=groups_train, scoring="neg_mean_absolute_error", n_jobs=-1
        )
        est.fit(X_train_t, y_train)
        preds = np.clip(est.predict(X_test_t), 0.0, 100.0)
        m = evaluate_regression_model(y_test, preds)
        m["group_cv_r2_mean"] = round(float(cv_r2.mean()), 4)
        m["group_cv_mae_mean"] = round(float(cv_mae.mean()), 4)
        results[name] = m
        fitted[name] = est

    best_name = min(results.keys(), key=lambda k: (results[k]["rmse"], -results[k]["r2"]))
    best_model = fitted[best_name]

    joblib.dump(best_model, PROGRESS_MODEL_PATH)
    joblib.dump(preprocessor, PROGRESS_PREPROCESSOR_PATH)

    report: Dict[str, Any] = {
        "objective": "Project Progress Prediction",
        "model_version": MODEL_VERSION,
        "data_source": "real_world:ma-pmo/jira-sprint-delivery",
        "license": "CC-BY-4.0",
        "validation_strategy": "Chronological split (2012-2020 train / 2020-2021 test) + 5-fold GroupKFold by board_id",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "selected_model": best_name,
        "models": results,
        "feature_importance": extract_feature_importance(best_model, feature_names),
        "features_used": feature_names,
    }
    PROGRESS_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    register_model_version(
        model_name="progress_predictor",
        version=MODEL_VERSION,
        algorithm=best_name,
        dataset_source="ma-pmo/jira-sprint-delivery (real-world)",
        metrics=results[best_name],
        artifact_path=PROGRESS_MODEL_PATH,
    )
    return report


if __name__ == "__main__":
    out = train_progress_models()
    print("=== Real-World Progress Prediction Report ===")
    print("Selected:", out["selected_model"])
    for k, v in out["models"].items():
        print(f"  {k:28s}: MAE={v['mae']:.2f}%, RMSE={v['rmse']:.2f}%, R2={v['r2']:.4f}, GroupCV_R2={v['group_cv_r2_mean']:.4f}")

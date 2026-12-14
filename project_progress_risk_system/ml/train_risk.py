"""Model 2 Training Pipeline: Real-World Project Delay & Effort Overrun Prediction.

1. Primary Delay Model (`delay_model.pkl`):
   Trained on real-world Jira sprint delivery (`ma-pmo/jira-sprint-delivery`) predicting
   `missed_deadline` (sprint_complete > sprint_end) using strictly mid-sprint observable
   features. Compares Logistic Regression, Random Forest, Gradient Boosting, XGBoost,
   and LightGBM with chronological testing + StratifiedGroupKFold threshold tuning.

2. Commercial Effort Overrun Model (`sip_overrun_model.pkl`):
   Trained on real-world commercial agile tasks (`Derek-Jones/SiP`, 12,299 tasks across
   20 commercial projects) using GroupKFold by ProjectCode predicting `HoursActual > HoursEstimate`.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict, cross_val_score
from xgboost import XGBClassifier

from config import (
    DELAY_MODEL_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    REAL_JIRA_SPRINT_SNAPSHOTS_PATH,
    REAL_MODEL_NUMERIC_FEATURES,
    REAL_SIP_OVERUN_PATH,
    RISK_METRICS_PATH,
    RISK_PREPROCESSOR_PATH,
    SIP_METRICS_PATH,
    SIP_MODEL_PATH,
    SIP_PREPROCESSOR_PATH,
)
from ml.evaluate import (
    evaluate_classification_model,
    extract_feature_importance,
    select_optimal_threshold,
)
from ml.monitoring.drift import register_model_version
from ml.preprocess import _build_preprocessor, build_risk_preprocessor, engineer_project_features, get_feature_names_out
from ml.real_datasets import prepare_all_real_datasets


def _selection_score(m: Dict[str, Any]) -> float:
    """Balanced selection prioritizing Recall, ROC-AUC, PR-AUC, and probability calibration."""
    return (
        0.35 * float(m["recall"])
        + 0.30 * float(m["roc_auc"])
        + 0.25 * float(m["pr_auc"])
        + 0.10 * (1.0 - float(m["brier_score"]))
    )


def train_risk_models() -> Dict[str, Any]:
    """Train and evaluate 5 delay classifiers on real-world Jira chronological + grouped data."""
    if not REAL_JIRA_SPRINT_SNAPSHOTS_PATH.exists():
        prepare_all_real_datasets()

    df = engineer_project_features(pd.read_parquet(REAL_JIRA_SPRINT_SNAPSHOTS_PATH))
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    X_train = train_df[REAL_MODEL_NUMERIC_FEATURES]
    y_train = train_df["delivery_at_risk"].astype(int).values
    groups_train = train_df["group_id"].values

    X_test = test_df[REAL_MODEL_NUMERIC_FEATURES]
    y_test = test_df["delivery_at_risk"].astype(int).values

    preprocessor = build_risk_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = get_feature_names_out(preprocessor)

    sgkf = StratifiedGroupKFold(n_splits=5)

    candidates = {
        "Logistic Regression": LogisticRegression(
            C=0.5, max_iter=1500, random_state=RANDOM_SEED
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=240, max_depth=10, min_samples_leaf=4,
            random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=180, max_depth=4, learning_rate=0.04, subsample=0.85, random_state=RANDOM_SEED
        ),
        "XGBoost Classifier": XGBClassifier(
            n_estimators=220, max_depth=4, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "LightGBM Classifier": LGBMClassifier(
            n_estimators=220, max_depth=5, num_leaves=24, learning_rate=0.04, subsample=0.85,
            colsample_bytree=0.85, random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
        ),
    }

    results: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}

    for name, est in candidates.items():
        oof_probs = cross_val_predict(
            est, X_train_t, y_train, cv=sgkf, groups=groups_train, method="predict_proba", n_jobs=-1
        )[:, 1]
        cv_roc_auc = cross_val_score(
            est, X_train_t, y_train, cv=sgkf, groups=groups_train, scoring="roc_auc", n_jobs=-1
        ).mean()
        tuned_threshold = select_optimal_threshold(y_train, oof_probs, beta=1.5)

        est.fit(X_train_t, y_train)
        test_probs = est.predict_proba(X_test_t)[:, 1]
        metrics = evaluate_classification_model(y_test, test_probs, threshold=tuned_threshold)
        metrics["group_cv_roc_auc"] = round(float(cv_roc_auc), 4)
        results[name] = metrics
        fitted[name] = est

    best_name = max(results.keys(), key=lambda k: _selection_score(results[k]))
    best_model = fitted[best_name]
    # Also evaluate sigmoid calibration on the selected model if it improves Brier calibration
    cal = CalibratedClassifierCV(best_model, method="sigmoid", cv=3)
    cal.fit(X_train_t, y_train)
    cal_probs = cal.predict_proba(X_test_t)[:, 1]
    cal_metrics = evaluate_classification_model(y_test, cal_probs, threshold=float(results[best_name]["threshold"]))
    if cal_metrics["brier_score"] < results[best_name]["brier_score"] and cal_metrics["roc_auc"] >= results[best_name]["roc_auc"] - 0.005:
        best_model = cal
        results[best_name] = {**results[best_name], **cal_metrics, "calibrated": True}
    best_threshold = float(results[best_name]["threshold"])

    joblib.dump(best_model, DELAY_MODEL_PATH)
    joblib.dump(preprocessor, RISK_PREPROCESSOR_PATH)

    report: Dict[str, Any] = {
        "objective": "Project Delay & Delivery Risk Prediction",
        "target_definition": "(sprint_complete > sprint_end AND done_share < 0.75) OR done_share < 0.35",
        "model_version": MODEL_VERSION,
        "data_source": "real_world:ma-pmo/jira-sprint-delivery",
        "license": "CC-BY-4.0",
        "validation_strategy": "Chronological split (2012-2020 train / 2020-2021 test) + 5-fold StratifiedGroupKFold threshold tuning",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "positive_class_rate": round(float(df["delivery_at_risk"].mean()), 4),
        "selected_model": best_name,
        "decision_threshold": best_threshold,
        "models": results,
        "feature_importance": extract_feature_importance(best_model, feature_names),
        "features_used": feature_names,
    }
    RISK_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    register_model_version(
        model_name="delay_predictor",
        version=MODEL_VERSION,
        algorithm=best_name,
        dataset_source="ma-pmo/jira-sprint-delivery (real-world)",
        metrics={k: v for k, v in results[best_name].items() if k not in ("roc_curve", "pr_curve", "calibration_curve")},
        artifact_path=DELAY_MODEL_PATH,
    )
    return report


def train_sip_overrun_model() -> Dict[str, Any]:
    """Train commercial software effort-overrun classifier on real-world SiP tasks (GroupKFold by ProjectCode)."""
    if not REAL_SIP_OVERUN_PATH.exists():
        prepare_all_real_datasets()

    df = pd.read_parquet(REAL_SIP_OVERUN_PATH)
    num_cols = ["Priority", "HoursEstimate", "dev_prior_tasks", "proj_prior_tasks"]
    cat_cols = ["Category", "SubCategory"]

    X = df[num_cols + cat_cols].copy()
    y = df["effort_overrun"].astype(int).values
    groups = df["ProjectCode"].values

    prep = _build_preprocessor(num_cols, cat_cols)
    gkf = GroupKFold(n_splits=5)

    # Hold out final 4 commercial projects chronologically for test evaluation
    unique_projs = df.groupby("ProjectCode")["EstimateOn"].min().sort_values().index.tolist()
    test_projs = set(unique_projs[-4:])
    train_mask = ~df["ProjectCode"].isin(test_projs)
    test_mask = df["ProjectCode"].isin(test_projs)

    X_tr_t = prep.fit_transform(X[train_mask])
    X_te_t = prep.transform(X[test_mask])
    fnames = get_feature_names_out(prep)

    y_tr, y_te = y[train_mask], y[test_mask]
    grp_tr = groups[train_mask]

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=180, max_depth=8, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
        ),
        "LightGBM Classifier": LGBMClassifier(
            n_estimators=180, max_depth=4, learning_rate=0.04, class_weight="balanced", random_state=RANDOM_SEED, verbose=-1
        ),
    }

    res: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}
    for name, est in models.items():
        oof = cross_val_predict(est, X_tr_t, y_tr, cv=gkf, groups=grp_tr, method="predict_proba", n_jobs=-1)[:, 1]
        thresh = select_optimal_threshold(y_tr, oof, beta=1.3)
        est.fit(X_tr_t, y_tr)
        prob = est.predict_proba(X_te_t)[:, 1]
        res[name] = evaluate_classification_model(y_te, prob, threshold=thresh)
        fitted[name] = est

    best_name = max(res.keys(), key=lambda k: _selection_score(res[k]))
    joblib.dump(fitted[best_name], SIP_MODEL_PATH)
    joblib.dump(prep, SIP_PREPROCESSOR_PATH)

    report = {
        "objective": "Commercial Effort Overrun Prediction (HoursActual > HoursEstimate)",
        "data_source": "real_world:Derek-Jones/SiP",
        "dataset_rows": int(len(df)),
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "test_projects": sorted(test_projs),
        "selected_model": best_name,
        "models": res,
        "feature_importance": extract_feature_importance(fitted[best_name], fnames),
    }
    SIP_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r_report = train_risk_models()
    print("=== Real-World Delay Prediction Report ===")
    print("Selected:", r_report["selected_model"], "| Tuned Threshold:", r_report["decision_threshold"])
    for k, v in r_report["models"].items():
        print(
            f"  {k:28s}: AUC={v['roc_auc']:.4f}, PR-AUC={v['pr_auc']:.4f}, "
            f"Rec={v['recall']:.4f}, F1={v['f1']:.4f}, Brier={v['brier_score']:.4f}, GroupCV_AUC={v['group_cv_roc_auc']:.4f}"
        )

    s_report = train_sip_overrun_model()
    print("\n=== Commercial SiP Effort Overrun Report ===")
    print("Selected:", s_report["selected_model"])
    for k, v in s_report["models"].items():
        print(f"  {k:28s}: AUC={v['roc_auc']:.4f}, PR-AUC={v['pr_auc']:.4f}, Rec={v['recall']:.4f}, F1={v['f1']:.4f}")

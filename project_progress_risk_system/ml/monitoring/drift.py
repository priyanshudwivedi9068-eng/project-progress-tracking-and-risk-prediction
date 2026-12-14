"""Real statistical drift detection (PSI & Kolmogorov-Smirnov) and model version registry."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import (
    DRIFT_BASELINE_PATH,
    MODEL_REGISTRY_DIR,
    MODEL_REGISTRY_INDEX_PATH,
    REAL_MODEL_NUMERIC_FEATURES,
)


def register_model_version(
    model_name: str,
    version: str,
    algorithm: str,
    dataset_source: str,
    metrics: Dict[str, Any],
    artifact_path: Path,
) -> Dict[str, Any]:
    """Record a versioned model artifact in the local model registry."""
    MODEL_REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    registry: Dict[str, List[Dict[str, Any]]] = {}
    if MODEL_REGISTRY_INDEX_PATH.exists():
        registry = json.loads(MODEL_REGISTRY_INDEX_PATH.read_text(encoding="utf-8"))

    entry = {
        "model_name": model_name,
        "version": version,
        "algorithm": algorithm,
        "dataset_source": dataset_source,
        "artifact_path": str(artifact_path.name),
        "metrics": metrics,
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    history = registry.setdefault(model_name, [])
    history.append(entry)
    MODEL_REGISTRY_INDEX_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return entry


def get_model_registry() -> Dict[str, List[Dict[str, Any]]]:
    """Return full model registry history."""
    if not MODEL_REGISTRY_INDEX_PATH.exists():
        return {}
    return json.loads(MODEL_REGISTRY_INDEX_PATH.read_text(encoding="utf-8"))


def save_drift_baseline(
    train_df: pd.DataFrame,
    features: List[str] = REAL_MODEL_NUMERIC_FEATURES,
    baseline_path: Path = DRIFT_BASELINE_PATH,
) -> Dict[str, Any]:
    """Persist reference feature quantiles and histograms from real training data."""
    baseline: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_size": int(len(train_df)),
        "features": {},
    }
    for col in features:
        if col not in train_df.columns:
            continue
        series = pd.to_numeric(train_df[col], errors="coerce").dropna().values
        if len(series) < 10:
            continue
        # Decile bin edges for PSI
        edges = np.unique(np.quantile(series, np.linspace(0.0, 1.0, 11)))
        if len(edges) < 3:
            edges = np.linspace(float(series.min()), float(series.max()) + 1e-6, 6)
        hist, _ = np.histogram(series, bins=edges)
        probs = np.clip(hist / max(len(series), 1), 1e-4, None)
        baseline["features"][col] = {
            "mean": round(float(np.mean(series)), 4),
            "std": round(float(np.std(series)), 4),
            "median": round(float(np.median(series)), 4),
            "bin_edges": [round(float(e), 6) for e in edges],
            "expected_probs": [round(float(p), 6) for p in probs],
            "reference_sample": [round(float(x), 4) for x in series[:400]],
        }

    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return baseline


def compute_psi(expected_probs: np.ndarray, actual_values: np.ndarray, bin_edges: np.ndarray) -> float:
    """Compute Population Stability Index (PSI) for a numeric feature."""
    if len(actual_values) == 0 or len(bin_edges) < 2:
        return 0.0
    # Extend outer edges to -inf/+inf so out-of-range values fall into boundary bins
    edges = np.asarray(bin_edges, dtype=float).copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    hist, _ = np.histogram(actual_values, bins=edges)
    actual_probs = np.clip(hist / max(len(actual_values), 1), 1e-4, None)
    exp_probs = np.clip(np.asarray(expected_probs, dtype=float), 1e-4, None)
    if len(actual_probs) != len(exp_probs):
        return 0.0
    psi = np.sum((actual_probs - exp_probs) * np.log(actual_probs / exp_probs))
    return round(float(psi), 4)


def evaluate_data_drift(
    current_df: pd.DataFrame,
    baseline_path: Path = DRIFT_BASELINE_PATH,
) -> Dict[str, Any]:
    """Compare live/test feature distributions against training baseline using PSI and KS-test."""
    if not baseline_path.exists():
        return {"available": False, "error": "Drift baseline not generated yet."}
    if current_df.empty:
        return {"available": False, "error": "No current records supplied for drift evaluation."}

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []

    for col, ref in baseline.get("features", {}).items():
        if col not in current_df.columns:
            continue
        vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        if len(vals) < 3:
            continue

        psi = compute_psi(np.array(ref["expected_probs"]), vals, np.array(ref["bin_edges"]))
        ks_stat, ks_p = ks_2samp(np.array(ref["reference_sample"]), vals)
        status = "Significant Drift" if psi >= 0.25 else ("Moderate Shift" if psi >= 0.10 else "Stable")

        results.append(
            {
                "feature": col,
                "train_mean": ref["mean"],
                "current_mean": round(float(np.mean(vals)), 4),
                "psi": psi,
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 4),
                "status": status,
            }
        )

    results.sort(key=lambda r: r["psi"], reverse=True)
    drifted = [r for r in results if r["status"] != "Stable"]
    return {
        "available": True,
        "baseline_sample_size": baseline.get("sample_size", 0),
        "current_sample_size": int(len(current_df)),
        "features_checked": len(results),
        "drifted_count": len(drifted),
        "feature_reports": results,
    }

"""Automated pytest suite for Module 4 Enhancements (src/enhance_model.py).

Covers:
    - Calibration probability sanity & Brier/ECE improvement over uncalibrated HGB
    - Permutation feature importance completeness across all 16 leak-free features
    - Visual artifact existence and minimum file-size checks (> 10 KB)
    - Static Test-Set Holdout Guard across train_evaluate, error_analysis, and enhance_model
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.enhance_model import safe_logit
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "reports" / "figures"
PREPROCESS_SUMMARY = REPO_ROOT / "reports" / "preprocess_summary.json"
ENHANCEMENTS_JSON = REPO_ROOT / "reports" / "enhancements_summary.json"
BEST_MODEL_PATH = PROCESSED_DIR / "best_hgb_model.joblib"
CALIBRATORS_PATH = PROCESSED_DIR / "calibrators.joblib"
VAL_PARQUET_PATH = PROCESSED_DIR / "val.parquet"


def _load_enhancements() -> dict:
    assert ENHANCEMENTS_JSON.is_file(), f"Missing {ENHANCEMENTS_JSON}"
    return json.loads(ENHANCEMENTS_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Calibration Sanity & Improvement Tests
# ---------------------------------------------------------------------------


def test_calibration_probabilities_valid_and_improve_brier_and_ece() -> None:
    """Platt and Isotonic must stay in [0, 1] with zero NaNs and improve Brier & ECE over uncalibrated HGB."""
    data = _load_enhancements()
    assert data["test_split_touched"] is False
    assert data["calibration_fit_slice"]["source"] == "train_tail_chronological"

    by_method = {row["method"]: row for row in data["calibration_results_val"]}
    uncal = by_method["Uncalibrated HGB (balanced)"]
    platt = by_method["Platt Scaling (sigmoid)"]
    iso = by_method["Isotonic Regression"]

    for row in (uncal, platt, iso):
        assert 0.0 <= row["min_prob"] <= row["max_prob"] <= 1.0
        assert not math.isnan(row["brier_score"])
        assert not math.isnan(row["ece_10_bins"])
        assert 0.0 <= row["pr_auc"] <= 1.0
        assert 0.0 <= row["roc_auc"] <= 1.0

    # Both calibrators must strictly beat uncalibrated HGB on Brier Score and ECE
    assert platt["brier_score"] < uncal["brier_score"]
    assert iso["brier_score"] < uncal["brier_score"]
    assert platt["ece_10_bins"] < uncal["ece_10_bins"]
    assert iso["ece_10_bins"] < uncal["ece_10_bins"]

    # Live reload sanity check on 2,000 validation rows
    assert BEST_MODEL_PATH.is_file() and CALIBRATORS_PATH.is_file()
    bundle = joblib.load(BEST_MODEL_PATH)
    cals = joblib.load(CALIBRATORS_PATH)
    feature_cols = bundle["feature_columns"]
    X_sample = pd.read_parquet(VAL_PARQUET_PATH, columns=feature_cols).iloc[:2_000].to_numpy(dtype=np.float32)

    raw_p = bundle["model"].predict_proba(X_sample)[:, 1].astype(np.float64)
    platt_p = cals["platt"].predict_proba(safe_logit(raw_p).reshape(-1, 1))[:, 1]
    iso_p = np.clip(cals["isotonic"].predict(raw_p), 0.0, 1.0)

    for arr in (platt_p, iso_p):
        assert arr.shape == (2_000,)
        assert not np.isnan(arr).any()
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0


# ---------------------------------------------------------------------------
# 2. Feature Importance Completeness Test
# ---------------------------------------------------------------------------


def test_permutation_feature_importance_complete_and_finite() -> None:
    """enhancements_summary.json must report finite mean/std importance for all 16 leak-free features."""
    data = _load_enhancements()
    prep = json.loads(PREPROCESS_SUMMARY.read_text(encoding="utf-8"))
    expected_features = set(prep["feature_columns"])

    imp_block = data["permutation_importance"]
    assert imp_block["val_sample_rows"] == 100_000
    assert imp_block["n_repeats"] == 5
    assert imp_block["scoring"] == "average_precision"

    feat_rows = imp_block["features"]
    assert len(feat_rows) == 16
    reported_features = {r["feature"] for r in feat_rows}
    assert reported_features == expected_features

    for r in feat_rows:
        assert r["importance_mean"] is not None and not math.isnan(r["importance_mean"])
        assert r["importance_std"] is not None and not math.isnan(r["importance_std"])
        assert r["importance_std"] >= 0.0


# ---------------------------------------------------------------------------
# 3. Visual Artifact Tests
# ---------------------------------------------------------------------------


def test_enhancement_visual_artifacts_exist_and_nonempty() -> None:
    """Both calibration comparison and feature importance PNGs must exist and exceed 10 KB."""
    for fname in ("a4_calibration_comparison.png", "a4_feature_importance.png"):
        fpath = FIG_DIR / fname
        assert fpath.is_file(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 10_000, f"Figure {fname} unexpectedly small ({fpath.stat().st_size} bytes)"


# ---------------------------------------------------------------------------
# 4. Static Test-Set Holdout Guard
# ---------------------------------------------------------------------------


def test_holdout_guard_modeling_scripts_never_reference_test_parquet() -> None:
    """Modeling, error-analysis, and enhancement scripts must never load or reference test.parquet."""
    guarded_scripts = [
        REPO_ROOT / "src" / "train_evaluate.py",
        REPO_ROOT / "src" / "error_analysis.py",
        REPO_ROOT / "src" / "enhance_model.py",
    ]
    for script in guarded_scripts:
        assert script.is_file(), f"Missing guarded script: {script}"
        content = script.read_text(encoding="utf-8")
        assert "test.parquet" not in content, (
            f"Holdout violation: {script.name} references test.parquet!"
        )

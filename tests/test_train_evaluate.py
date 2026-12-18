"""Automated pytest suite for Module 3 (src/train_evaluate.py).

Covers:
    - Schema contract & post-departure leakage prevention tests
    - Determinism test (50k Train subset with fixed random_state=42)
    - Probability sanity, joblib reload, and performance regression tests
    - Validation prediction artifact integrity test (exact 1,159,898 row count)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.train_evaluate import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    RANDOM_STATE,
    build_hgb_model,
    load_schema_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PREPROCESS_SUMMARY_PATH = REPO_ROOT / "reports" / "preprocess_summary.json"
MODEL_COMPARISON_PATH = REPO_ROOT / "reports" / "model_comparison.json"
BEST_MODEL_PATH = PROCESSED_DIR / "best_hgb_model.joblib"
VAL_PREDS_PATH = PROCESSED_DIR / "val_predictions.parquet"
TRAIN_PARQUET_PATH = PROCESSED_DIR / "train.parquet"
VAL_PARQUET_PATH = PROCESSED_DIR / "val.parquet"


# ---------------------------------------------------------------------------
# 1. Contract & Leakage Tests
# ---------------------------------------------------------------------------


def test_schema_contract_matches_preprocess_summary() -> None:
    """Exactly 16 leak-free features match preprocess_summary.json; zero meta_* or leakage columns."""
    assert PREPROCESS_SUMMARY_PATH.is_file(), "Missing reports/preprocess_summary.json"
    summary = json.loads(PREPROCESS_SUMMARY_PATH.read_text(encoding="utf-8"))
    feature_cols, meta_cols, target_col = load_schema_contract(PREPROCESS_SUMMARY_PATH)

    assert len(feature_cols) == 16
    assert feature_cols == summary["feature_columns"]
    assert target_col == "IsDelayed"
    assert len(meta_cols) == 6
    assert all(not c.startswith("meta_") for c in feature_cols)
    assert target_col not in feature_cols
    assert set(feature_cols).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)


def test_load_schema_contract_rejects_leakage_and_meta(tmp_path: Path) -> None:
    """load_schema_contract must reject injected meta_* or forbidden leakage columns."""
    summary = json.loads(PREPROCESS_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Inject a forbidden leakage column
    bad_leak = dict(summary)
    bad_leak["feature_columns"] = list(summary["feature_columns"][:-1]) + ["DepDelay"]
    leak_path = tmp_path / "bad_leak.json"
    leak_path.write_text(json.dumps(bad_leak), encoding="utf-8")
    with pytest.raises(AssertionError):
        load_schema_contract(leak_path)

    # Inject a meta_* column
    bad_meta = dict(summary)
    bad_meta["feature_columns"] = list(summary["feature_columns"][:-1]) + ["meta_airline"]
    meta_path = tmp_path / "bad_meta.json"
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(AssertionError):
        load_schema_contract(meta_path)


def test_saved_model_contract_and_reload() -> None:
    """best_hgb_model.joblib reloads cleanly, stores exact 16 features, and predicts valid probabilities."""
    assert BEST_MODEL_PATH.is_file(), "Missing data/processed/best_hgb_model.joblib"
    feature_cols, _, target_col = load_schema_contract(PREPROCESS_SUMMARY_PATH)

    bundle = joblib.load(BEST_MODEL_PATH)
    assert bundle["feature_columns"] == feature_cols
    assert len(bundle["feature_columns"]) == 16
    assert bundle["target_column"] == target_col
    assert bundle["random_state"] == RANDOM_STATE
    assert set(bundle["feature_columns"]).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)
    assert all(not c.startswith("meta_") for c in bundle["feature_columns"])

    model = bundle["model"]
    assert model.n_features_in_ == 16

    # Reloaded model predicts valid probabilities on a 1,000-row validation batch
    val_sample = pd.read_parquet(VAL_PARQUET_PATH, columns=feature_cols).iloc[:1000]
    X_sample = val_sample[feature_cols].to_numpy(dtype=np.float32)
    probs = model.predict_proba(X_sample)[:, 1]
    assert probs.shape == (1000,)
    assert not np.isnan(probs).any()
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0


# ---------------------------------------------------------------------------
# 2. Determinism Test
# ---------------------------------------------------------------------------


def test_hgb_determinism_on_50k_subset() -> None:
    """Re-fitting best HGB config twice on a 50k Train subset with random_state=42 yields identical probabilities."""
    assert MODEL_COMPARISON_PATH.is_file(), "Missing reports/model_comparison.json"
    comparison = json.loads(MODEL_COMPARISON_PATH.read_text(encoding="utf-8"))
    best_cfg = comparison["best_model"]["params"]
    feature_cols, _, target_col = load_schema_contract(PREPROCESS_SUMMARY_PATH)

    train_sub = pd.read_parquet(TRAIN_PARQUET_PATH, columns=feature_cols + [target_col]).iloc[:50_000]
    val_sub = pd.read_parquet(VAL_PARQUET_PATH, columns=feature_cols).iloc[:5_000]

    X_tr = train_sub[feature_cols].to_numpy(dtype=np.float32)
    y_tr = train_sub[target_col].to_numpy(dtype=np.int8)
    X_va = val_sub[feature_cols].to_numpy(dtype=np.float32)

    m1 = build_hgb_model(best_cfg, random_state=RANDOM_STATE)
    m2 = build_hgb_model(best_cfg, random_state=RANDOM_STATE)
    m1.fit(X_tr, y_tr)
    m2.fit(X_tr, y_tr)

    p1 = m1.predict_proba(X_va)[:, 1]
    p2 = m2.predict_proba(X_va)[:, 1]
    assert np.allclose(p1, p2, atol=1e-7, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. Sanity & Performance Regression Tests
# ---------------------------------------------------------------------------


def test_val_predictions_probabilities_valid_and_no_nans() -> None:
    """Predicted probabilities must lie strictly in [0.0, 1.0] with zero NaNs."""
    assert VAL_PREDS_PATH.is_file(), "Missing data/processed/val_predictions.parquet"
    preds = pd.read_parquet(
        VAL_PREDS_PATH,
        columns=["y_prob_logreg", "y_prob_hgb", "y_pred_default_050", "y_pred_optimal"],
    )

    for prob_col in ["y_prob_logreg", "y_prob_hgb"]:
        arr = preds[prob_col].to_numpy()
        assert not np.isnan(arr).any(), f"NaN found in {prob_col}"
        assert float(arr.min()) >= 0.0, f"{prob_col} below 0.0"
        assert float(arr.max()) <= 1.0, f"{prob_col} above 1.0"

    for pred_col in ["y_pred_default_050", "y_pred_optimal"]:
        vals = set(preds[pred_col].unique().tolist())
        assert vals.issubset({0, 1}), f"Unexpected values in {pred_col}: {vals}"


def test_hgb_beats_baselines_and_test_split_untouched() -> None:
    """Tuned HGB must beat both Dummy baselines and LogisticRegression on Validation PR-AUC, with test untouched."""
    assert MODEL_COMPARISON_PATH.is_file(), "Missing reports/model_comparison.json"
    comp = json.loads(MODEL_COMPARISON_PATH.read_text(encoding="utf-8"))

    assert comp["test_split_touched"] is False
    assert comp["train_rows"] == 4_592_366
    assert comp["val_rows"] == 1_159_898
    assert len(comp["feature_columns"]) == 16

    baseline_pr = {row["model"]: row["pr_auc"] for row in comp["baselines"]}
    assert "DummyClassifier (prior)" in baseline_pr
    assert "DummyClassifier (stratified)" in baseline_pr
    assert "LogisticRegression (balanced)" in baseline_pr

    best_pr_auc = comp["best_model"]["default_threshold_050"]["pr_auc"]
    assert best_pr_auc > baseline_pr["DummyClassifier (prior)"]
    assert best_pr_auc > baseline_pr["DummyClassifier (stratified)"]
    assert best_pr_auc > baseline_pr["LogisticRegression (balanced)"]

    # Optimal validation threshold must not underperform default 0.50 threshold on Delayed-class F1
    f1_default = comp["best_model"]["default_threshold_050"]["f1_delayed"]
    f1_optimal = comp["best_model"]["optimal_val_f1_threshold"]["f1_delayed"]
    assert f1_optimal >= f1_default


# ---------------------------------------------------------------------------
# 4. Artifact Integrity Test
# ---------------------------------------------------------------------------


def test_val_predictions_artifact_integrity() -> None:
    """val_predictions.parquet must have exact row count 1,159,898 matching val.parquet and all 6 meta_* columns."""
    assert VAL_PREDS_PATH.is_file(), "Missing data/processed/val_predictions.parquet"
    assert VAL_PARQUET_PATH.is_file(), "Missing data/processed/val.parquet"

    _, meta_cols, target_col = load_schema_contract(PREPROCESS_SUMMARY_PATH)
    preds = pd.read_parquet(VAL_PREDS_PATH)
    val_y = pd.read_parquet(VAL_PARQUET_PATH, columns=[target_col])[target_col]

    assert len(preds) == 1_159_898
    assert len(preds) == len(val_y)
    for col in meta_cols + [target_col]:
        assert col in preds.columns, f"Missing expected column {col} in val_predictions.parquet"
    assert (preds[target_col].to_numpy() == val_y.to_numpy()).all()

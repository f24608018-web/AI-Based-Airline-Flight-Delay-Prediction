"""Validation-only feature ablation CLI testing removal of 'DayofMonth'.

Trains the winning HistGradientBoostingClassifier configuration
(learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=200, max_iter=300,
class_weight="balanced", random_state=42) strictly on Jan-Aug 2025 Train and
evaluates on Sep-Oct 2025 Validation—prior to unlocking the Nov-Dec holdout—to
compare the 16-feature contract against the 15-feature variant dropping
'DayofMonth' (which scored -0.0103 in permutation importance).

Locks the winning feature set strictly by Validation PR-AUC, persists the
locked baseline + HGB + Platt-calibrator bundle for one-time holdout testing,
and writes ``reports/ablation_summary.json``.

Author & Provenance:
    Experimental design, feature ablation hypothesis, and validation locking
    protocol were designed by Ammad Hassan Khan Baloch (F24608018). AI tools
    were used only for CLI ``argparse`` and JSON serialization boilerplate.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.enhance_model import CAL_TRAIN_ROWS, compute_ece_and_bins, safe_logit
from src.train_evaluate import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    RANDOM_STATE,
    build_hgb_model,
    find_optimal_f1_threshold,
    load_schema_contract,
)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_PREPROCESS_SUMMARY = Path("reports/preprocess_summary.json")
DEFAULT_OUTPUT_JSON = Path("reports/ablation_summary.json")
LOCKED_WEEK2_OPT_THRESHOLD = 0.458286

WINNING_HGB_CONFIG: dict[str, Any] = {
    "name": "hgb_lr0.05_leaves127_min200",
    "learning_rate": 0.05,
    "max_leaf_nodes": 127,
    "min_samples_leaf": 200,
    "max_iter": 300,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run 16-feature vs. 15-feature (no DayofMonth) ablation strictly "
            "on Train -> Validation splits and lock the winning feature set."
        )
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help=f"Directory containing train.parquet and val.parquet (default: {DEFAULT_PROCESSED_DIR}).",
    )
    parser.add_argument(
        "--preprocess-summary",
        type=Path,
        default=DEFAULT_PREPROCESS_SUMMARY,
        help=f"Path to preprocess_summary.json (default: {DEFAULT_PREPROCESS_SUMMARY}).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Path to write ablation summary JSON (default: {DEFAULT_OUTPUT_JSON}).",
    )
    return parser.parse_args(argv)


def _threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int8)
    return {
        "threshold": round(float(threshold), 6),
        "f1_delayed": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall_delayed": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "precision_delayed": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
    }


def evaluate_ablation_variant(
    variant_id: str,
    description: str,
    features: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
) -> tuple[dict[str, Any], Any, LogisticRegression]:
    """Train winning HGB + chronological Platt calibrator and score on Validation."""
    assert set(features).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)
    assert all(not c.startswith("meta_") for c in features)

    X_train = train_df[features].to_numpy(dtype=np.float32, copy=True)
    y_train = train_df[target_col].to_numpy(dtype=np.int8, copy=True)
    X_val = val_df[features].to_numpy(dtype=np.float32, copy=True)
    y_val = val_df[target_col].to_numpy(dtype=np.int8, copy=True)

    n_train = len(y_train)
    cfg = dict(WINNING_HGB_CONFIG)
    if n_train < 400:
        cfg["min_samples_leaf"] = max(1, n_train // 4)

    t0 = time.perf_counter()
    hgb = build_hgb_model(cfg, random_state=RANDOM_STATE)
    if n_train < 100:
        hgb.set_params(early_stopping=False)
    hgb.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    # Chronological tail slice of Train for Platt Scaling (identical to enhance_model.py)
    cal_rows = min(CAL_TRAIN_ROWS, n_train)
    X_cal = X_train[-cal_rows:]
    y_cal = y_train[-cal_rows:]
    prob_cal_raw = hgb.predict_proba(X_cal)[:, 1].astype(np.float64)

    t_cal0 = time.perf_counter()
    platt_clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500, random_state=RANDOM_STATE)
    platt_clf.fit(safe_logit(prob_cal_raw).reshape(-1, 1), y_cal)
    platt_sec = time.perf_counter() - t_cal0

    # Evaluate on full Validation split
    prob_val_uncal = hgb.predict_proba(X_val)[:, 1].astype(np.float64)
    prob_val_platt = platt_clf.predict_proba(safe_logit(prob_val_uncal).reshape(-1, 1))[:, 1].astype(np.float64)

    pr_auc_uncal = float(average_precision_score(y_val, prob_val_uncal))
    roc_auc_uncal = float(roc_auc_score(y_val, prob_val_uncal))
    brier_uncal = float(brier_score_loss(y_val, prob_val_uncal))
    ece_uncal, _ = compute_ece_and_bins(y_val, prob_val_uncal, n_bins=10)

    pr_auc_platt = float(average_precision_score(y_val, prob_val_platt))
    roc_auc_platt = float(roc_auc_score(y_val, prob_val_platt))
    brier_platt = float(brier_score_loss(y_val, prob_val_platt))
    ece_platt, _ = compute_ece_and_bins(y_val, prob_val_platt, n_bins=10)

    opt_thresh = find_optimal_f1_threshold(y_val, prob_val_uncal)
    m_050 = _threshold_metrics(y_val, prob_val_uncal, 0.5000)
    m_locked_04583 = _threshold_metrics(y_val, prob_val_uncal, LOCKED_WEEK2_OPT_THRESHOLD)
    m_opt = _threshold_metrics(y_val, prob_val_uncal, opt_thresh)

    platt_mapped_050 = float(
        platt_clf.predict_proba(safe_logit(np.array([0.5000])).reshape(-1, 1))[0, 1]
    )
    platt_mapped_04583 = float(
        platt_clf.predict_proba(safe_logit(np.array([LOCKED_WEEK2_OPT_THRESHOLD])).reshape(-1, 1))[0, 1]
    )
    platt_mapped_opt = float(
        platt_clf.predict_proba(safe_logit(np.array([opt_thresh])).reshape(-1, 1))[0, 1]
    )

    del X_train, y_train, X_val, y_val, X_cal, y_cal
    gc.collect()

    record: dict[str, Any] = {
        "variant": variant_id,
        "description": description,
        "n_features": len(features),
        "feature_columns": list(features),
        "dropped_features": [] if len(features) == 16 else ["DayofMonth"],
        "n_iter_trained": int(hgb.n_iter_),
        "train_time_sec": round(float(train_sec), 2),
        "platt_fit_time_sec": round(float(platt_sec), 2),
        "val_pr_auc": round(pr_auc_uncal, 6),
        "val_roc_auc": round(roc_auc_uncal, 6),
        "f1_delayed_at_050": m_050["f1_delayed"],
        "recall_delayed_at_050": m_050["recall_delayed"],
        "precision_delayed_at_050": m_050["precision_delayed"],
        "f1_delayed_at_locked_04583": m_locked_04583["f1_delayed"],
        "recall_delayed_at_locked_04583": m_locked_04583["recall_delayed"],
        "precision_delayed_at_locked_04583": m_locked_04583["precision_delayed"],
        "optimal_val_f1_threshold": m_opt["threshold"],
        "f1_delayed_at_optimal": m_opt["f1_delayed"],
        "recall_delayed_at_optimal": m_opt["recall_delayed"],
        "precision_delayed_at_optimal": m_opt["precision_delayed"],
        "uncalibrated_brier_score": round(brier_uncal, 6),
        "uncalibrated_ece_10_bins": round(ece_uncal, 6),
        "platt_pr_auc": round(pr_auc_platt, 6),
        "platt_roc_auc": round(roc_auc_platt, 6),
        "platt_brier_score": round(brier_platt, 6),
        "platt_ece_10_bins": round(ece_platt, 6),
        "platt_mapped_thresholds": {
            "from_05000": round(platt_mapped_050, 6),
            "from_04583": round(platt_mapped_04583, 6),
            "from_variant_optimal": round(platt_mapped_opt, 6),
        },
    }
    return record, hgb, platt_clf


def fit_locked_baselines(
    features: list[str],
    train_df: pd.DataFrame,
    target_col: str,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Fit Dummy (prior, stratified) and balanced LogisticRegression on locked features."""
    X_train = train_df[features].to_numpy(dtype=np.float32, copy=True)
    y_train = train_df[target_col].to_numpy(dtype=np.int8, copy=True)

    models: dict[str, Any] = {}
    times: dict[str, float] = {}

    t0 = time.perf_counter()
    dummy_prior = DummyClassifier(strategy="prior")
    dummy_prior.fit(X_train, y_train)
    times["dummy_prior"] = round(time.perf_counter() - t0, 2)
    models["dummy_prior"] = dummy_prior

    t0 = time.perf_counter()
    dummy_strat = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)
    dummy_strat.fit(X_train, y_train)
    times["dummy_stratified"] = round(time.perf_counter() - t0, 2)
    models["dummy_stratified"] = dummy_strat

    t0 = time.perf_counter()
    logreg_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=500,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    logreg_pipe.fit(X_train, y_train)
    times["logreg_balanced"] = round(time.perf_counter() - t0, 2)
    models["logreg_balanced"] = logreg_pipe

    del X_train, y_train
    gc.collect()
    return models, times


def main(argv: Sequence[str] | None = None) -> int:
    t_total0 = time.perf_counter()
    args = parse_args(argv)
    features_16, _, target_col = load_schema_contract(args.preprocess_summary)
    assert "DayofMonth" in features_16
    features_15 = [c for c in features_16 if c != "DayofMonth"]
    assert len(features_16) == 16 and len(features_15) == 15

    train_path = args.processed_dir / "train.parquet"
    val_path = args.processed_dir / "val.parquet"
    assert train_path.is_file(), f"Missing {train_path}"
    assert val_path.is_file(), f"Missing {val_path}"

    print(f"Loading Train ({train_path}) and Validation ({val_path}) for DayofMonth ablation...")
    train_df = pd.read_parquet(train_path, columns=features_16 + [target_col, "meta_flight_date"])
    val_df = pd.read_parquet(val_path, columns=features_16 + [target_col])

    n_train = int(len(train_df))
    n_val = int(len(val_df))
    cal_rows = min(CAL_TRAIN_ROWS, n_train)
    cal_date_min = str(train_df["meta_flight_date"].iloc[-cal_rows:].min())
    cal_date_max = str(train_df["meta_flight_date"].iloc[-cal_rows:].max())
    train_df = train_df.drop(columns=["meta_flight_date"])

    print(f"Train rows: {n_train:,} | Validation rows: {n_val:,}")

    # Run 1: 16-Feature Full Contract
    print("\n[Ablation 1/2] Training 16-feature HGB + Platt calibrator...")
    res_16, hgb_16, platt_16 = evaluate_ablation_variant(
        variant_id="16_features_with_DayofMonth",
        description="Full 16-feature pre-departure contract (including DayofMonth)",
        features=features_16,
        train_df=train_df,
        val_df=val_df,
        target_col=target_col,
    )
    print(
        f"  16 features | Val PR-AUC={res_16['val_pr_auc']:.6f} | ROC-AUC={res_16['val_roc_auc']:.6f} | "
        f"F1@0.50={res_16['f1_delayed_at_050']:.6f} | F1@0.4583={res_16['f1_delayed_at_locked_04583']:.6f} | "
        f"Brier={res_16['uncalibrated_brier_score']:.6f} | Platt Brier={res_16['platt_brier_score']:.6f} (ECE={res_16['platt_ece_10_bins']:.6f})"
    )

    # Run 2: 15-Feature Variant (Drop DayofMonth)
    print("\n[Ablation 2/2] Training 15-feature HGB (dropping DayofMonth) + Platt calibrator...")
    res_15, hgb_15, platt_15 = evaluate_ablation_variant(
        variant_id="15_features_no_DayofMonth",
        description="15-feature pre-departure set with DayofMonth removed (-0.0103 permutation importance)",
        features=features_15,
        train_df=train_df,
        val_df=val_df,
        target_col=target_col,
    )
    print(
        f"  15 features | Val PR-AUC={res_15['val_pr_auc']:.6f} | ROC-AUC={res_15['val_roc_auc']:.6f} | "
        f"F1@0.50={res_15['f1_delayed_at_050']:.6f} | F1@0.4583={res_15['f1_delayed_at_locked_04583']:.6f} | "
        f"Brier={res_15['uncalibrated_brier_score']:.6f} | Platt Brier={res_15['platt_brier_score']:.6f} (ECE={res_15['platt_ece_10_bins']:.6f})"
    )

    # Strictly select winner by Validation PR-AUC
    if res_15["val_pr_auc"] > res_16["val_pr_auc"]:
        winner_res = res_15
        winner_hgb = hgb_15
        winner_platt = platt_15
        winner_features = features_15
        decision_rationale = (
            f"15-feature set (dropping DayofMonth) achieved higher Validation PR-AUC "
            f"({res_15['val_pr_auc']:.6f} vs. {res_16['val_pr_auc']:.6f}, "
            f"delta = {res_15['val_pr_auc'] - res_16['val_pr_auc']:+.6f}), confirming that "
            f"DayofMonth induced intra-month overfitting across Jan-Aug training months."
        )
    else:
        winner_res = res_16
        winner_hgb = hgb_16
        winner_platt = platt_16
        winner_features = features_16
        decision_rationale = (
            f"16-feature set retained higher or equal Validation PR-AUC "
            f"({res_16['val_pr_auc']:.6f} vs. {res_15['val_pr_auc']:.6f}, "
            f"delta = {res_15['val_pr_auc'] - res_16['val_pr_auc']:+.6f}); full 16-feature contract locked."
        )

    print(f"\n[Locked Winner] {winner_res['variant']} ({len(winner_features)} features)")
    print(f"  Rationale: {decision_rationale}")

    # Fit baselines strictly on Train using the locked winning feature set
    print(f"Fitting locked reference baselines on {len(winner_features)} locked features...")
    baseline_models, baseline_times = fit_locked_baselines(winner_features, train_df, target_col)

    del train_df, val_df
    gc.collect()

    locked_bundle_path = args.processed_dir / "locked_final_models.joblib"
    joblib.dump(
        {
            "author": "Ammad Hassan Khan Baloch (F24608018)",
            "random_state": RANDOM_STATE,
            "winning_variant": winner_res["variant"],
            "feature_columns": winner_features,
            "target_column": target_col,
            "hgb_config": {
                **WINNING_HGB_CONFIG,
                "class_weight": "balanced",
                "early_stopping": True,
                "random_state": RANDOM_STATE,
            },
            "locked_thresholds": {
                "default_0500": 0.5000,
                "locked_val_optimal_04583": LOCKED_WEEK2_OPT_THRESHOLD,
                "winner_val_optimal": winner_res["optimal_val_f1_threshold"],
                "platt_mapped_from_0500": winner_res["platt_mapped_thresholds"]["from_05000"],
                "platt_mapped_from_04583": winner_res["platt_mapped_thresholds"]["from_04583"],
                "platt_mapped_from_winner_optimal": winner_res["platt_mapped_thresholds"]["from_variant_optimal"],
            },
            "models": {
                "dummy_prior": baseline_models["dummy_prior"],
                "dummy_stratified": baseline_models["dummy_stratified"],
                "logreg_balanced": baseline_models["logreg_balanced"],
                "hgb_uncalibrated": winner_hgb,
                "platt_calibrator": winner_platt,
            },
            "train_times_sec": {
                **baseline_times,
                "hgb_uncalibrated": winner_res["train_time_sec"],
                "platt_calibrator": winner_res["platt_fit_time_sec"],
            },
            "calibration_fit_slice": {
                "rows": cal_rows,
                "date_min": cal_date_min,
                "date_max": cal_date_max,
            },
        },
        locked_bundle_path,
    )

    deltas_15_minus_16 = {
        "val_pr_auc": round(res_15["val_pr_auc"] - res_16["val_pr_auc"], 6),
        "val_roc_auc": round(res_15["val_roc_auc"] - res_16["val_roc_auc"], 6),
        "f1_delayed_at_050": round(res_15["f1_delayed_at_050"] - res_16["f1_delayed_at_050"], 6),
        "recall_delayed_at_050": round(res_15["recall_delayed_at_050"] - res_16["recall_delayed_at_050"], 6),
        "f1_delayed_at_locked_04583": round(
            res_15["f1_delayed_at_locked_04583"] - res_16["f1_delayed_at_locked_04583"], 6
        ),
        "recall_delayed_at_locked_04583": round(
            res_15["recall_delayed_at_locked_04583"] - res_16["recall_delayed_at_locked_04583"], 6
        ),
        "f1_delayed_at_optimal": round(
            res_15["f1_delayed_at_optimal"] - res_16["f1_delayed_at_optimal"], 6
        ),
        "recall_delayed_at_optimal": round(
            res_15["recall_delayed_at_optimal"] - res_16["recall_delayed_at_optimal"], 6
        ),
        "uncalibrated_brier_score": round(
            res_15["uncalibrated_brier_score"] - res_16["uncalibrated_brier_score"], 6
        ),
        "platt_brier_score": round(res_15["platt_brier_score"] - res_16["platt_brier_score"], 6),
        "platt_ece_10_bins": round(res_15["platt_ece_10_bins"] - res_16["platt_ece_10_bins"], 6),
    }

    total_elapsed = round(time.perf_counter() - t_total0, 2)
    payload: dict[str, Any] = {
        "experiment": "Validation Feature Ablation: DayofMonth Removal Check",
        "author": "Ammad Hassan Khan Baloch (F24608018)",
        "random_state": RANDOM_STATE,
        "test_split_touched": False,
        "selection_criterion": "Validation PR-AUC (strict maximization on Sep-Oct 2025)",
        "train_rows": n_train,
        "val_rows": n_val,
        "hgb_config": {
            "learning_rate": 0.05,
            "max_leaf_nodes": 127,
            "min_samples_leaf": 200,
            "max_iter": 300,
            "class_weight": "balanced",
            "early_stopping": True,
            "random_state": RANDOM_STATE,
        },
        "runs": {
            "16_features": res_16,
            "15_features_no_DayofMonth": res_15,
        },
        "ablation_table": [res_16, res_15],
        "delta_15_minus_16": deltas_15_minus_16,
        "decision": {
            "winning_variant": winner_res["variant"],
            "locked_feature_count": len(winner_features),
            "locked_feature_columns": winner_features,
            "dayofmonth_dropped": "DayofMonth" not in winner_features,
            "locked_val_pr_auc": winner_res["val_pr_auc"],
            "locked_val_optimal_threshold_week2": LOCKED_WEEK2_OPT_THRESHOLD,
            "winner_val_optimal_threshold": winner_res["optimal_val_f1_threshold"],
            "rationale": decision_rationale,
        },
        "artifacts": {
            "locked_final_models": str(locked_bundle_path),
            "ablation_summary_json": str(args.output_json),
        },
        "total_runtime_sec": total_elapsed,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved locked final models : {locked_bundle_path}")
    print(f"Saved ablation summary    : {args.output_json} ({total_elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

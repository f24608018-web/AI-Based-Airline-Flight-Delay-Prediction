"""Model training, imbalance handling, and validation tuning CLI for 2025 BTS data.

Loads strictly ``data/processed/train.parquet`` (Jan–Aug 2025) and
``data/processed/val.parquet`` (Sep–Oct 2025)—never touching the locked
Nov–Dec holdout test split—trains reference baselines and a compact tuning
grid of ``HistGradientBoostingClassifier`` models with ``class_weight="balanced"``,
selects the winner by Validation PR-AUC, optimizes the Delayed-class F1
threshold on Validation, and persists artifacts for Module 4 error analysis.

Author & Provenance:
    Training pipeline design, class-imbalance handling, validation tuning
    protocol, and threshold optimization were designed by Ammad Hassan Khan
    Baloch (F24608018). AI tools were used only for CLI ``argparse`` and
    JSON/Parquet serialization boilerplate.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_PREPROCESS_SUMMARY = Path("reports/preprocess_summary.json")
DEFAULT_COMPARISON_JSON = Path("reports/model_comparison.json")
RANDOM_STATE = 42

FORBIDDEN_LEAKAGE_COLUMNS = {
    "DepTime",
    "DepDelay",
    "ArrTime",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
    "Year",
}

HGB_TUNING_GRID: list[dict[str, Any]] = [
    {
        "name": "hgb_lr0.05_leaves31_min100",
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "max_iter": 200,
    },
    {
        "name": "hgb_lr0.08_leaves63_min100",
        "learning_rate": 0.08,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 100,
        "max_iter": 250,
    },
    {
        "name": "hgb_lr0.05_leaves127_min200",
        "learning_rate": 0.05,
        "max_leaf_nodes": 127,
        "min_samples_leaf": 200,
        "max_iter": 300,
    },
    {
        "name": "hgb_lr0.10_leaves63_min50",
        "learning_rate": 0.10,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 50,
        "max_iter": 250,
    },
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train baseline models and tune HistGradientBoostingClassifier "
            "on Train -> Validation splits (test split remains locked)."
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
        default=DEFAULT_COMPARISON_JSON,
        help=f"Path to save model comparison JSON (default: {DEFAULT_COMPARISON_JSON}).",
    )
    return parser.parse_args(argv)


def load_schema_contract(summary_path: Path) -> tuple[list[str], list[str], str]:
    """Read and validate the 16 leak-free feature columns from preprocess_summary.json."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = list(summary["feature_columns"])
    meta_cols: list[str] = list(summary["meta_columns"])
    target_col: str = str(summary["target_column"])

    assert len(feature_cols) == 16, f"Expected 16 feature columns, got {len(feature_cols)}"
    assert all(not c.startswith("meta_") for c in feature_cols), "meta_* column leaked into feature_cols!"
    assert set(feature_cols).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS), (
        f"Forbidden leakage column in feature_cols: {set(feature_cols) & FORBIDDEN_LEAKAGE_COLUMNS}"
    )
    assert target_col not in feature_cols, "Target column leaked into feature_cols!"
    return feature_cols, meta_cols, target_col


def build_hgb_model(cfg: dict[str, Any], random_state: int = RANDOM_STATE) -> HistGradientBoostingClassifier:
    """Instantiate a HistGradientBoostingClassifier from a tuning config dict."""
    return HistGradientBoostingClassifier(
        learning_rate=cfg["learning_rate"],
        max_leaf_nodes=cfg["max_leaf_nodes"],
        min_samples_leaf=cfg["min_samples_leaf"],
        max_iter=cfg["max_iter"],
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=random_state,
    )


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    train_time_sec: float = 0.0,
) -> dict[str, float]:
    """Compute imbalance-aware validation metrics at a specified probability threshold."""
    y_pred = (y_prob >= threshold).astype(np.int8)
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "f1_delayed": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall_delayed": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "precision_delayed": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "threshold": round(float(threshold), 6),
        "train_time_sec": round(float(train_time_sec), 2),
    }


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold on the Validation PR curve maximizing Delayed-class F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # Align precision/recall arrays with thresholds (thresholds has length N-1)
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    feature_cols, meta_cols, target_col = load_schema_contract(args.preprocess_summary)

    train_path = args.processed_dir / "train.parquet"
    val_path = args.processed_dir / "val.parquet"
    assert train_path.is_file(), f"Missing {train_path}"
    assert val_path.is_file(), f"Missing {val_path}"

    print(f"Loading Train ({train_path}) and Validation ({val_path})...")
    train_df = pd.read_parquet(train_path, columns=feature_cols + [target_col])
    val_df = pd.read_parquet(val_path, columns=feature_cols + [target_col] + meta_cols)

    # Strictly enforce 16-column feature contract
    X_train = train_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_train = train_df[target_col].to_numpy(dtype=np.int8, copy=True)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_val = val_df[target_col].to_numpy(dtype=np.int8, copy=True)
    val_meta = val_df[meta_cols + [target_col]].copy()

    del train_df, val_df
    gc.collect()

    assert X_train.shape[1] == 16 and X_val.shape[1] == 16
    assert not np.isnan(X_train).any() and not np.isnan(X_val).any()
    print(f"Train: {X_train.shape[0]:,} x {X_train.shape[1]} | Val: {X_val.shape[0]:,} x {X_val.shape[1]}")

    # ------------------------------------------------------------------
    # 1. Reference Baselines
    # ------------------------------------------------------------------
    baseline_results: list[dict[str, Any]] = []

    # Dummy (prior)
    t0 = time.perf_counter()
    dummy_prior = DummyClassifier(strategy="prior")
    dummy_prior.fit(X_train, y_train)
    t_prior = time.perf_counter() - t0
    prob_prior = dummy_prior.predict_proba(X_val)[:, 1]
    res_prior = {"model": "DummyClassifier (prior)", **compute_metrics(y_val, prob_prior, 0.50, t_prior)}
    baseline_results.append(res_prior)
    print(f"[Baseline] {res_prior['model']:32s} | PR-AUC={res_prior['pr_auc']:.4f} | ROC-AUC={res_prior['roc_auc']:.4f} | F1={res_prior['f1_delayed']:.4f} | {t_prior:.2f}s")

    # Dummy (stratified)
    t0 = time.perf_counter()
    dummy_strat = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)
    dummy_strat.fit(X_train, y_train)
    t_strat = time.perf_counter() - t0
    prob_strat = dummy_strat.predict_proba(X_val)[:, 1]
    res_strat = {"model": "DummyClassifier (stratified)", **compute_metrics(y_val, prob_strat, 0.50, t_strat)}
    baseline_results.append(res_strat)
    print(f"[Baseline] {res_strat['model']:32s} | PR-AUC={res_strat['pr_auc']:.4f} | ROC-AUC={res_strat['roc_auc']:.4f} | F1={res_strat['f1_delayed']:.4f} | {t_strat:.2f}s")

    # Linear Baseline: StandardScaler + LogisticRegression(class_weight="balanced")
    t0 = time.perf_counter()
    logreg_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=RANDOM_STATE)),
        ]
    )
    logreg_pipe.fit(X_train, y_train)
    t_logreg = time.perf_counter() - t0
    prob_logreg = logreg_pipe.predict_proba(X_val)[:, 1].astype(np.float32)
    res_logreg = {"model": "LogisticRegression (balanced)", **compute_metrics(y_val, prob_logreg, 0.50, t_logreg)}
    baseline_results.append(res_logreg)
    print(f"[Baseline] {res_logreg['model']:32s} | PR-AUC={res_logreg['pr_auc']:.4f} | ROC-AUC={res_logreg['roc_auc']:.4f} | F1={res_logreg['f1_delayed']:.4f} | {t_logreg:.2f}s")

    # ------------------------------------------------------------------
    # 2. HistGradientBoostingClassifier Tuning Grid (Train -> Val)
    # ------------------------------------------------------------------
    tuning_results: list[dict[str, Any]] = []
    best_pr_auc = -1.0
    best_model: HistGradientBoostingClassifier | None = None
    best_cfg: dict[str, Any] | None = None
    best_prob_val: np.ndarray | None = None
    best_train_time = 0.0

    for cfg in HGB_TUNING_GRID:
        t0 = time.perf_counter()
        cfg_run = dict(cfg)
        if X_train.shape[0] < 400:
            cfg_run["min_samples_leaf"] = min(cfg["min_samples_leaf"], max(1, X_train.shape[0] // 4))
        model = build_hgb_model(cfg_run, random_state=RANDOM_STATE)
        if X_train.shape[0] < 100:
            model.set_params(early_stopping=False)
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        prob_val = model.predict_proba(X_val)[:, 1].astype(np.float32)
        metrics_050 = compute_metrics(y_val, prob_val, threshold=0.50, train_time_sec=elapsed)
        row = {
            "model": cfg["name"],
            "params": {
                "learning_rate": cfg["learning_rate"],
                "max_leaf_nodes": cfg["max_leaf_nodes"],
                "min_samples_leaf": cfg["min_samples_leaf"],
                "max_iter": cfg["max_iter"],
                "class_weight": "balanced",
                "early_stopping": True,
            },
            "n_iter_trained": int(model.n_iter_),
            **metrics_050,
        }
        tuning_results.append(row)
        print(
            f"[HGB Grid] {cfg['name']:32s} | PR-AUC={metrics_050['pr_auc']:.4f} | "
            f"ROC-AUC={metrics_050['roc_auc']:.4f} | F1@0.5={metrics_050['f1_delayed']:.4f} | "
            f"Brier={metrics_050['brier_score']:.4f} | iters={model.n_iter_} | {elapsed:.2f}s"
        )

        if metrics_050["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics_050["pr_auc"]
            best_model = model
            best_cfg = cfg
            best_prob_val = prob_val
            best_train_time = elapsed

    assert best_model is not None and best_cfg is not None and best_prob_val is not None

    # ------------------------------------------------------------------
    # 3. Validation Threshold Optimization (Maximize Delayed-Class F1)
    # ------------------------------------------------------------------
    best_threshold = find_optimal_f1_threshold(y_val, best_prob_val)
    best_default_metrics = compute_metrics(y_val, best_prob_val, threshold=0.50, train_time_sec=best_train_time)
    best_optimal_metrics = compute_metrics(y_val, best_prob_val, threshold=best_threshold, train_time_sec=best_train_time)

    print(
        f"\n[Winner]   {best_cfg['name']} | "
        f"Default@0.50 F1={best_default_metrics['f1_delayed']:.4f} (Rec={best_default_metrics['recall_delayed']:.4f}, Prec={best_default_metrics['precision_delayed']:.4f}) | "
        f"Optimal@{best_threshold:.4f} F1={best_optimal_metrics['f1_delayed']:.4f} (Rec={best_optimal_metrics['recall_delayed']:.4f}, Prec={best_optimal_metrics['precision_delayed']:.4f})"
    )

    # ------------------------------------------------------------------
    # 4. Persist Model, Validation Predictions & Comparison JSON
    # ------------------------------------------------------------------
    best_model_path = args.processed_dir / "best_hgb_model.joblib"
    val_preds_path = args.processed_dir / "val_predictions.parquet"

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_cfg["name"],
            "params": best_cfg,
            "feature_columns": feature_cols,
            "target_column": target_col,
            "optimal_threshold": best_threshold,
            "random_state": RANDOM_STATE,
        },
        best_model_path,
    )

    val_preds_df = val_meta.copy()
    val_preds_df["y_prob_logreg"] = prob_logreg
    val_preds_df["y_prob_hgb"] = best_prob_val
    val_preds_df["y_pred_default_050"] = (best_prob_val >= 0.50).astype(np.int8)
    val_preds_df["y_pred_optimal"] = (best_prob_val >= best_threshold).astype(np.int8)
    val_preds_df.to_parquet(val_preds_path, index=False, engine="pyarrow")

    comparison_payload = {
        "random_state": RANDOM_STATE,
        "feature_columns": feature_cols,
        "train_rows": int(X_train.shape[0]),
        "val_rows": int(X_val.shape[0]),
        "val_delayed_rows": int(y_val.sum()),
        "val_delay_rate_pct": round(float(y_val.mean() * 100.0), 4),
        "test_split_touched": False,
        "baselines": baseline_results,
        "hgb_tuning_grid": tuning_results,
        "best_model": {
            "name": best_cfg["name"],
            "params": best_cfg,
            "n_iter_trained": int(best_model.n_iter_),
            "default_threshold_050": best_default_metrics,
            "optimal_val_f1_threshold": best_optimal_metrics,
        },
        "artifacts": {
            "best_hgb_model": str(best_model_path),
            "val_predictions": str(val_preds_path),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    print(f"Saved best model             : {best_model_path}")
    print(f"Saved validation predictions : {val_preds_path} ({len(val_preds_df):,} rows)")
    print(f"Saved model comparison JSON  : {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

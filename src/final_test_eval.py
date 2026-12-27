"""One-time held-out Nov-Dec 2025 test evaluation with 95% bootstrap CIs.

Loads ONLY the locked final models from ``data/processed/locked_final_models.joblib``
and evaluates ONCE on ``data/processed/test.parquet`` (Nov-Dec 2025, 1,127,219 rows)
using the locked feature set and locked Validation optimal threshold (t = 0.4583
and default t = 0.5000):
  1. DummyClassifier (prior)
  2. DummyClassifier (stratified, random_state=42)
  3. LogisticRegression (balanced)
  4. Uncalibrated winning HistGradientBoostingClassifier
  5. Platt-Calibrated winning HistGradientBoostingClassifier (final selected model)

Computes 1,000-resample stratified 95% bootstrap confidence intervals
(random_state=42) for PR-AUC, ROC-AUC, Delayed-class F1, Delayed-class Recall,
and Brier Score; evaluates test-set slice fairness across airport volume tiers,
14 airlines, and departure hours 0-23; logs wall-clock runtime and compute/energy
estimates; exports ``reports/final_test_results.json``; and renders two 300 DPI
publication figures in the #1B4D3E Deep Forest Green academic palette:
  - ``reports/figures/final_test_comparison.png``
  - ``reports/figures/final_test_calibration_pr.png``

Author & Provenance:
    Experimental design, locked holdout evaluation protocol, stratified bootstrap
    inference, and subgroup fairness audit were designed by Ammad Hassan Khan
    Baloch (F24608018). AI tools were used only for Matplotlib figure layout and
    CLI ``argparse`` / JSON serialization boilerplate.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.enhance_model import compute_ece_and_bins, safe_logit
from src.train_evaluate import FORBIDDEN_LEAKAGE_COLUMNS, RANDOM_STATE

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_FIG_DIR = Path("reports/figures")
DEFAULT_OUTPUT_JSON = Path("reports/final_test_results.json")

DEFAULT_BOOTSTRAP_ITER = 1000
LOCKED_OPT_THRESHOLD_RAW = 0.458286
DEFAULT_THRESHOLD_RAW = 0.5000

# Restrained NUTECH Deep Forest Green academic palette
C_GREEN = "#1B4D3E"
C_TEAL = "#0F766E"
C_SLATE = "#2C3E50"
C_AMBER = "#D97706"
C_RED = "#B91C1C"
C_GRAY = "#64748B"
C_MUTED = "#94A3B8"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute one-time held-out Nov-Dec 2025 test evaluation with "
            "1,000-resample 95% stratified bootstrap confidence intervals."
        )
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help=f"Directory containing test.parquet and locked_final_models.joblib (default: {DEFAULT_PROCESSED_DIR}).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help=f"Directory containing prior stage JSON summaries for runtime roll-up (default: {DEFAULT_REPORTS_DIR}).",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help=f"Directory to save 300 DPI final test PNG figures (default: {DEFAULT_FIG_DIR}).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Path to save final test evaluation JSON (default: {DEFAULT_OUTPUT_JSON}).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_ITER,
        help=f"Number of stratified bootstrap resamples (default: {DEFAULT_BOOTSTRAP_ITER}).",
    )
    return parser.parse_args(argv)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def compute_cm_and_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn_i, fp_i, fn_i, tp_i = int(tn), int(fp), int(fn), int(tp)
    total = tn_i + fp_i + fn_i + tp_i
    recall = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
    precision = tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0.0
    fnr = fn_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
    fpr = fp_i / (fp_i + tn_i) if (fp_i + tn_i) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tn": tn_i,
        "fp": fp_i,
        "fn": fn_i,
        "tp": tp_i,
        "total": total,
        "recall_delayed": round(float(recall), 6),
        "precision_delayed": round(float(precision), 6),
        "fnr": round(float(fnr), 6),
        "fpr": round(float(fpr), 6),
        "f1_delayed": round(float(f1), 6),
    }


def compute_point_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresh_opt: float,
    thresh_default: float,
) -> dict[str, Any]:
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece, bins = compute_ece_and_bins(y_true, y_prob, n_bins=10)

    cm_opt = compute_cm_and_rates(y_true, (y_prob >= thresh_opt).astype(np.int8))
    cm_def = compute_cm_and_rates(y_true, (y_prob >= thresh_default).astype(np.int8))

    return {
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "brier_score": round(brier, 6),
        "ece_10_bins": ece,
        "mean_pred_prob": round(float(y_prob.mean()), 6),
        "min_prob": round(float(y_prob.min()), 6),
        "max_prob": round(float(y_prob.max()), 6),
        "at_locked_val_optimal_threshold": {
            "threshold_applied": round(float(thresh_opt), 6),
            **cm_opt,
        },
        "at_default_0500_threshold": {
            "threshold_applied": round(float(thresh_default), 6),
            **cm_def,
        },
        "calibration_bins_10": bins,
    }


class PreindexedModelScorer:
    """Pre-buckets descending unique probability levels once for exact O(U) bootstrap evaluation."""

    def __init__(
        self,
        key: str,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        pos_mask: np.ndarray,
        neg_mask: np.ndarray,
        thresh_opt: float,
        thresh_def: float,
    ) -> None:
        self.key = key
        self.y_prob = y_prob.astype(np.float64, copy=False)
        uniq_neg_p, inv_idx = np.unique(-self.y_prob, return_inverse=True)
        self.n_buckets = int(len(uniq_neg_p))
        self.u_pos = inv_idx[pos_mask]
        self.u_neg = inv_idx[neg_mask]

        p_pos = self.y_prob[pos_mask]
        p_neg = self.y_prob[neg_mask]
        self.sq_err_pos = (1.0 - p_pos) ** 2
        self.sq_err_neg = p_neg ** 2

        self.pred_pos_opt = (p_pos >= thresh_opt).astype(np.float64)
        self.pred_neg_opt = (p_neg >= thresh_opt).astype(np.float64)
        self.pred_pos_def = (p_pos >= thresh_def).astype(np.float64)
        self.pred_neg_def = (p_neg >= thresh_def).astype(np.float64)

        # Point estimates (unrounded float64)
        self.point = {
            "pr_auc": float(average_precision_score(y_true, self.y_prob)),
            "roc_auc": float(roc_auc_score(y_true, self.y_prob)),
            "brier_score": float(brier_score_loss(y_true, self.y_prob)),
            "f1_delayed_opt": float(
                f1_score(y_true, (self.y_prob >= thresh_opt).astype(np.int8), pos_label=1, zero_division=0)
            ),
            "recall_delayed_opt": float(
                recall_score(y_true, (self.y_prob >= thresh_opt).astype(np.int8), pos_label=1, zero_division=0)
            ),
            "f1_delayed_050": float(
                f1_score(y_true, (self.y_prob >= thresh_def).astype(np.int8), pos_label=1, zero_division=0)
            ),
            "recall_delayed_050": float(
                recall_score(y_true, (self.y_prob >= thresh_def).astype(np.int8), pos_label=1, zero_division=0)
            ),
        }

    def score_weights(self, w_pos: np.ndarray, w_neg: np.ndarray, n_pos: int, n_neg: int) -> dict[str, float]:
        n_total = n_pos + n_neg
        brier = float((np.dot(w_pos, self.sq_err_pos) + np.dot(w_neg, self.sq_err_neg)) / n_total)

        tp_opt = float(np.dot(w_pos, self.pred_pos_opt))
        fp_opt = float(np.dot(w_neg, self.pred_neg_opt))
        rec_opt = tp_opt / n_pos if n_pos > 0 else 0.0
        f1_opt = (2.0 * tp_opt / (n_pos + tp_opt + fp_opt)) if (n_pos + tp_opt + fp_opt) > 0 else 0.0

        tp_def = float(np.dot(w_pos, self.pred_pos_def))
        fp_def = float(np.dot(w_neg, self.pred_neg_def))
        rec_def = tp_def / n_pos if n_pos > 0 else 0.0
        f1_def = (2.0 * tp_def / (n_pos + tp_def + fp_def)) if (n_pos + tp_def + fp_def) > 0 else 0.0

        if self.n_buckets == 1:
            pr_auc = float(n_pos / n_total)
            roc_auc = 0.5
        else:
            tps_step = np.bincount(self.u_pos, weights=w_pos, minlength=self.n_buckets)
            fps_step = np.bincount(self.u_neg, weights=w_neg, minlength=self.n_buckets)
            keep = (tps_step + fps_step) > 0
            tps = np.cumsum(tps_step[keep])
            fps = np.cumsum(fps_step[keep])

            prec = tps / (tps + fps)
            d_rec = np.diff(tps, prepend=0.0) / n_pos
            pr_auc = float(np.dot(d_rec, prec))

            tpr = np.concatenate(([0.0], tps / n_pos))
            fpr = np.concatenate(([0.0], fps / n_neg))
            roc_auc = float(np.trapezoid(tpr, fpr))

        return {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "brier_score": brier,
            "f1_delayed_opt": f1_opt,
            "recall_delayed_opt": rec_opt,
            "f1_delayed_050": f1_def,
            "recall_delayed_050": rec_def,
        }


def run_stratified_bootstrap(
    y_true: np.ndarray,
    scorers: list[PreindexedModelScorer],
    n_bootstrap: int,
    seed: int = RANDOM_STATE,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, Any]]]:
    """Run exact paired stratified bootstrap across all 5 locked models."""
    pos_mask = y_true == 1
    neg_mask = ~pos_mask
    pos_idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(neg_mask)
    n_pos = int(len(pos_idx))
    n_neg = int(len(neg_idx))
    n_total = n_pos + n_neg

    metric_names = [
        "pr_auc",
        "roc_auc",
        "brier_score",
        "f1_delayed_opt",
        "recall_delayed_opt",
        "f1_delayed_050",
        "recall_delayed_050",
    ]
    draws: dict[str, dict[str, np.ndarray]] = {
        s.key: {m: np.empty(n_bootstrap, dtype=np.float64) for m in metric_names}
        for s in scorers
    }

    rng = np.random.default_rng(seed)
    for b in range(n_bootstrap):
        draw_pos = rng.integers(0, n_pos, size=n_pos)
        draw_neg = rng.integers(0, n_neg, size=n_neg)
        w_pos = np.bincount(draw_pos, minlength=n_pos).astype(np.float64)
        w_neg = np.bincount(draw_neg, minlength=n_neg).astype(np.float64)

        # Verify exact equivalence with scikit-learn on draw 0
        if b == 0:
            w_full = np.empty(n_total, dtype=np.float64)
            w_full[pos_mask] = w_pos
            w_full[neg_mask] = w_neg

        for s in scorers:
            vals = s.score_weights(w_pos, w_neg, n_pos, n_neg)
            if b == 0:
                sk_pr = float(average_precision_score(y_true, s.y_prob, sample_weight=w_full))
                sk_roc = float(roc_auc_score(y_true, s.y_prob, sample_weight=w_full))
                sk_brier = float(brier_score_loss(y_true, s.y_prob, sample_weight=w_full))
                assert abs(vals["pr_auc"] - sk_pr) < 1e-11, f"PR-AUC mismatch for {s.key}: {vals['pr_auc']} vs {sk_pr}"
                assert abs(vals["roc_auc"] - sk_roc) < 1e-11, f"ROC-AUC mismatch for {s.key}: {vals['roc_auc']} vs {sk_roc}"
                assert abs(vals["brier_score"] - sk_brier) < 1e-11, f"Brier mismatch for {s.key}"

            for m_name, val in vals.items():
                draws[s.key][m_name][b] = val

    ci_summary: dict[str, dict[str, dict[str, float]]] = {}
    for s in scorers:
        ci_summary[s.key] = {}
        for m_name in metric_names:
            arr = draws[s.key][m_name]
            low_raw, high_raw = np.percentile(arr, [2.5, 97.5])
            pt = round(float(s.point[m_name]), 6)
            lo = round(float(low_raw), 6)
            hi = round(float(high_raw), 6)
            # Guard tiny sample fixtures (e.g. 6 rows in --sample) or 1e-7 rounding ties
            lo = min(lo, pt)
            hi = max(hi, pt)
            ci_summary[s.key][m_name] = {
                "point": pt,
                "ci95_low": lo,
                "ci95_high": hi,
                "std_err": round(float(np.std(arr, ddof=1)), 6),
            }

    # Paired bootstrap statistical comparisons for final Platt HGB
    scorer_by_key = {s.key: s for s in scorers}
    comparisons: dict[str, dict[str, Any]] = {}
    if "hgb_platt_calibrated" in draws:
        pairs = [
            ("platt_vs_dummy_prior_pr_auc", "hgb_platt_calibrated", "dummy_prior", "pr_auc", "higher"),
            ("platt_vs_dummy_stratified_pr_auc", "hgb_platt_calibrated", "dummy_stratified", "pr_auc", "higher"),
            ("platt_vs_logreg_balanced_pr_auc", "hgb_platt_calibrated", "logreg_balanced", "pr_auc", "higher"),
            ("platt_vs_logreg_balanced_roc_auc", "hgb_platt_calibrated", "logreg_balanced", "roc_auc", "higher"),
            ("platt_vs_logreg_balanced_f1_opt", "hgb_platt_calibrated", "logreg_balanced", "f1_delayed_opt", "higher"),
            ("platt_vs_uncalibrated_hgb_brier", "hgb_platt_calibrated", "hgb_uncalibrated", "brier_score", "lower"),
            ("platt_vs_dummy_prior_brier", "hgb_platt_calibrated", "dummy_prior", "brier_score", "lower"),
        ]
        for label, k_a, k_b, metric, better_dir in pairs:
            if k_b not in draws:
                continue
            diff_draws = draws[k_a][metric] - draws[k_b][metric]
            pt_diff = scorer_by_key[k_a].point[metric] - scorer_by_key[k_b].point[metric]
            d_lo, d_hi = np.percentile(diff_draws, [2.5, 97.5])
            if better_dir == "higher":
                p_val = float(np.mean(diff_draws <= 0.0))
                sig = bool(d_lo > 0.0)
            else:
                p_val = float(np.mean(diff_draws >= 0.0))
                sig = bool(d_hi < 0.0)
            comparisons[label] = {
                "metric": metric,
                "better_direction": better_dir,
                "point_delta": round(float(pt_diff), 6),
                "ci95_low": round(float(d_lo), 6),
                "ci95_high": round(float(d_hi), 6),
                "p_value_one_sided": round(p_val, 6),
                "statistically_significant_95": sig,
            }

    return ci_summary, comparisons


def compute_slice_fairness_metrics(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    prob_platt: np.ndarray,
    pred_opt: np.ndarray,
) -> dict[str, Any]:
    """Compute held-out test slice fairness diagnostics across hubs, carriers, and hours."""

    def _eval_slice(mask: np.ndarray) -> dict[str, Any]:
        yt = y_true[mask]
        yp = prob_platt[mask]
        yd = pred_opt[mask]
        n = int(len(yt))
        pos = int(yt.sum())
        cm = compute_cm_and_rates(yt, yd) if n > 0 else {
            "tn": 0, "fp": 0, "fn": 0, "tp": 0, "total": 0,
            "recall_delayed": 0.0, "precision_delayed": 0.0, "fnr": 0.0, "fpr": 0.0, "f1_delayed": 0.0,
        }
        pr_auc = round(float(average_precision_score(yt, yp)), 6) if 0 < pos < n else None
        roc_auc = round(float(roc_auc_score(yt, yp)), 6) if 0 < pos < n else None
        brier = round(float(brier_score_loss(yt, yp)), 6) if n > 0 else None
        ece = compute_ece_and_bins(yt, yp, n_bins=10)[0] if n > 0 else None
        return {
            "count": n,
            "delayed_count": pos,
            "actual_delay_rate": round(float(pos / n) if n > 0 else 0.0, 6),
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "brier_score": brier,
            "ece_10_bins": ece,
            "recall_delayed": cm["recall_delayed"],
            "precision_delayed": cm["precision_delayed"],
            "fnr": cm["fnr"],
            "fpr": cm["fpr"],
            "f1_delayed": cm["f1_delayed"],
            "tn": cm["tn"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tp": cm["tp"],
        }

    # 1. Origin Airport Volume Tiers: Top-10 Hubs vs. Mid-Volume (>=1,000) vs. Low-Volume (<1,000)
    origin_series = meta_df["meta_origin"].astype(str)
    origin_counts = origin_series.value_counts()
    top10_hubs = sorted(origin_counts.head(10).index.tolist())
    top10_set = set(top10_hubs)
    low_vol_set = set(origin_counts[origin_counts < 1000].index.tolist())

    def _tier_of(code: str) -> str:
        if code in top10_set:
            return "Top-10 Hubs"
        if code in low_vol_set:
            return "Low-Volume Airports (< 1,000)"
        return "Mid-Volume Airports (>= 1,000)"

    tiers = origin_series.map(_tier_of).to_numpy()
    tier_order = [
        "Top-10 Hubs",
        "Mid-Volume Airports (>= 1,000)",
        "Low-Volume Airports (< 1,000)",
    ]
    volume_tier_rows: list[dict[str, Any]] = []
    for t_name in tier_order:
        mask = tiers == t_name
        if int(mask.sum()) == 0:
            continue
        volume_tier_rows.append(
            {
                "tier": t_name,
                "num_airports": int(origin_series[mask].nunique()),
                **_eval_slice(mask),
            }
        )

    # 2. All Reporting Airlines (14 carriers on full dataset)
    airline_series = meta_df["meta_airline"].astype(str).to_numpy()
    airline_rows: list[dict[str, Any]] = []
    for carrier in sorted(np.unique(airline_series).tolist()):
        mask = airline_series == carrier
        airline_rows.append({"airline": str(carrier), **_eval_slice(mask)})
    airline_rows.sort(key=lambda r: (r["pr_auc"] or 0.0), reverse=True)

    # 3. Scheduled Departure Hours (0-23)
    hour_series = meta_df["meta_dep_hour"].to_numpy(dtype=np.int16)
    hour_rows: list[dict[str, Any]] = []
    for hr in range(24):
        mask = hour_series == hr
        if int(mask.sum()) == 0 and len(y_true) < 100:
            continue
        hour_rows.append({"dep_hour": int(hr), **_eval_slice(mask)})

    # Disparity summary metrics
    tier_by_name = {r["tier"]: r for r in volume_tier_rows}
    valid_air_pr = [r["pr_auc"] for r in airline_rows if r["pr_auc"] is not None]
    valid_air_fnr = [r["fnr"] for r in airline_rows if r["delayed_count"] > 0]
    disparity_summary: dict[str, Any] = {
        "top10_hubs_list": top10_hubs,
        "num_airlines": len(airline_rows),
        "num_hours_evaluated": len(hour_rows),
        "airline_pr_auc_range": round(max(valid_air_pr) - min(valid_air_pr), 6) if valid_air_pr else None,
        "airline_fnr_range": round(max(valid_air_fnr) - min(valid_air_fnr), 6) if valid_air_fnr else None,
    }
    if "Top-10 Hubs" in tier_by_name and "Low-Volume Airports (< 1,000)" in tier_by_name:
        t_top = tier_by_name["Top-10 Hubs"]
        t_low = tier_by_name["Low-Volume Airports (< 1,000)"]
        if t_top["pr_auc"] is not None and t_low["pr_auc"] is not None:
            disparity_summary["low_vol_minus_top10_pr_auc"] = round(t_low["pr_auc"] - t_top["pr_auc"], 6)
        disparity_summary["low_vol_minus_top10_fnr"] = round(t_low["fnr"] - t_top["fnr"], 6)
        if t_top["brier_score"] is not None and t_low["brier_score"] is not None:
            disparity_summary["low_vol_minus_top10_brier"] = round(t_low["brier_score"] - t_top["brier_score"], 6)

    return {
        "by_origin_volume_tier": volume_tier_rows,
        "by_airline": airline_rows,
        "by_dep_hour": hour_rows,
        "fairness_disparity_summary": disparity_summary,
    }


def collect_runtime_and_compute_summary(
    reports_dir: Path,
    eval_wall_sec: float,
    bootstrap_wall_sec: float,
    inference_wall_sec: float,
    locked_train_times: dict[str, float],
) -> dict[str, Any]:
    """Aggregate wall-clock runtimes across pipeline stages and estimate compute energy."""
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    # On macOS (darwin), ru_maxrss is reported in bytes; on Linux, kilobytes
    if sys.platform == "darwin":
        peak_rss_mb = round(float(rusage.ru_maxrss) / (1024.0 * 1024.0), 2)
    else:
        peak_rss_mb = round(float(rusage.ru_maxrss) / 1024.0, 2)

    stage_seconds: dict[str, float] = {}

    prep_path = reports_dir / "preprocess_summary.json"
    if prep_path.is_file():
        prep_data = json.loads(prep_path.read_text(encoding="utf-8"))
        stage_seconds["preprocess_sec"] = float(prep_data.get("elapsed_seconds", 0.0))

    comp_path = reports_dir / "model_comparison.json"
    if comp_path.is_file():
        comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
        grid_sec = sum(float(r.get("train_time_sec", 0.0)) for r in comp_data.get("hgb_tuning_grid", []))
        base_sec = sum(float(r.get("train_time_sec", 0.0)) for r in comp_data.get("baselines", []))
        stage_seconds["week2_train_and_tuning_sec"] = round(base_sec + grid_sec, 2)

    enh_path = reports_dir / "enhancements_summary.json"
    if enh_path.is_file():
        enh_data = json.loads(enh_path.read_text(encoding="utf-8"))
        perm_sec = float(enh_data.get("permutation_importance", {}).get("runtime_sec", 0.0))
        stage_seconds["calibration_and_permutation_sec"] = round(perm_sec, 2)

    abl_path = reports_dir / "ablation_summary.json"
    if abl_path.is_file():
        abl_data = json.loads(abl_path.read_text(encoding="utf-8"))
        stage_seconds["dayofmonth_ablation_and_locking_sec"] = float(abl_data.get("total_runtime_sec", 0.0))

    stage_seconds["final_test_eval_total_sec"] = round(float(eval_wall_sec), 2)
    stage_seconds["final_test_inference_only_sec"] = round(float(inference_wall_sec), 2)
    stage_seconds["final_test_bootstrap_1000_sec"] = round(float(bootstrap_wall_sec), 2)

    cumulative_pipeline_sec = round(
        stage_seconds.get("preprocess_sec", 0.0)
        + stage_seconds.get("week2_train_and_tuning_sec", 0.0)
        + stage_seconds.get("calibration_and_permutation_sec", 0.0)
        + stage_seconds.get("dayofmonth_ablation_and_locking_sec", 0.0)
        + stage_seconds["final_test_eval_total_sec"],
        2,
    )

    # Conservative Apple Silicon laptop active SoC power (~15 W CPU package average)
    assumed_cpu_power_watts = 15.0
    energy_wh = round(assumed_cpu_power_watts * (cumulative_pipeline_sec / 3600.0), 4)
    energy_kwh = round(energy_wh / 1000.0, 7)
    # Approximate grid carbon intensity (~400 gCO2e / kWh global/Pakistani-US mix benchmark)
    est_co2e_grams = round(energy_kwh * 400.0, 4)

    return {
        "hardware": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "processor": platform.processor() or platform.machine(),
            "logical_cpu_cores": int(os.cpu_count() or 1),
            "python_version": platform.python_version(),
            "accelerator": "CPU-only (Apple Silicon arm64 native OpenMP/scikit-learn; zero GPU required)",
        },
        "memory": {
            "final_eval_peak_rss_mb": peak_rss_mb,
        },
        "locked_model_fit_times_sec": locked_train_times,
        "pipeline_stage_wall_clock_sec": stage_seconds,
        "cumulative_pipeline_wall_clock_sec": cumulative_pipeline_sec,
        "cumulative_pipeline_wall_clock_min": round(cumulative_pipeline_sec / 60.0, 2),
        "environmental_impact_estimate": {
            "assumed_active_soc_power_watts": assumed_cpu_power_watts,
            "estimated_total_energy_wh": energy_wh,
            "estimated_total_energy_kwh": energy_kwh,
            "assumed_grid_intensity_gco2e_per_kwh": 400.0,
            "estimated_carbon_footprint_gco2e": est_co2e_grams,
        },
    }


def plot_final_test_comparison(
    model_order: list[tuple[str, str]],
    ci_summary: dict[str, dict[str, dict[str, float]]],
    point_results: dict[str, dict[str, Any]],
    n_test: int,
    out_path: Path,
) -> None:
    """Render 300 DPI model comparison with 95% bootstrap CI error bars."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.8), gridspec_kw={"width_ratios": [2.25, 1.05]}
    )

    short_labels = {
        "dummy_prior": "Dummy\n(Prior)",
        "dummy_stratified": "Dummy\n(Stratified)",
        "logreg_balanced": "LogisticReg\n(Balanced)",
        "hgb_uncalibrated": "Winning HGB\n(Uncalibrated)",
        "hgb_platt_calibrated": "Winning HGB\n(Platt Final)",
    }
    model_colors = {
        "dummy_prior": C_MUTED,
        "dummy_stratified": C_GRAY,
        "logreg_balanced": C_SLATE,
        "hgb_uncalibrated": C_AMBER,
        "hgb_platt_calibrated": C_GREEN,
    }

    # Panel (a): Grouped bar chart across 4 higher-is-better metrics with 95% CI error bars
    metric_specs = [
        ("pr_auc", "PR-AUC\n(Primary)"),
        ("roc_auc", "ROC-AUC"),
        ("f1_delayed_opt", "Delayed F1\n(Locked Opt)"),
        ("recall_delayed_opt", "Delayed Recall\n(Locked Opt)"),
    ]
    x_groups = np.arange(len(metric_specs))
    n_models = len(model_order)
    bar_w = 0.155
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_w

    for idx, (m_key, m_disp) in enumerate(model_order):
        vals = [ci_summary[m_key][ms[0]]["point"] for ms in metric_specs]
        err_lo = [
            max(0.0, ci_summary[m_key][ms[0]]["point"] - ci_summary[m_key][ms[0]]["ci95_low"])
            for ms in metric_specs
        ]
        err_hi = [
            max(0.0, ci_summary[m_key][ms[0]]["ci95_high"] - ci_summary[m_key][ms[0]]["point"])
            for ms in metric_specs
        ]
        edge_lw = 1.4 if m_key == "hgb_platt_calibrated" else 0.5
        edge_col = "#0B2920" if m_key == "hgb_platt_calibrated" else "white"
        bars = ax1.bar(
            x_groups + offsets[idx],
            vals,
            width=bar_w,
            color=model_colors[m_key],
            edgecolor=edge_col,
            linewidth=edge_lw,
            alpha=0.95 if m_key == "hgb_platt_calibrated" else 0.86,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            error_kw={"ecolor": "#0F172A", "lw": 1.0},
            label=m_disp,
        )
        for b_rect, v in zip(bars, vals):
            if v > 0.005:
                ax1.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    v + 0.014,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                    fontweight="bold" if m_key == "hgb_platt_calibrated" else "normal",
                    color=C_GREEN if m_key == "hgb_platt_calibrated" else "#1E293B",
                )

    ax1.set_xticks(x_groups)
    ax1.set_xticklabels([ms[1] for ms in metric_specs], fontweight="bold", color=C_SLATE)
    ax1.set_ylabel("Score (Higher is Better, 95% Bootstrap CI)", fontweight="bold", color=C_SLATE)
    ax1.set_title("(a) Ranking & Delayed-Class Classification Metrics (95% CIs)", color=C_SLATE, pad=10)
    ax1.set_ylim(0.0, 0.92)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, ncol=2)

    # Panel (b): Brier Score & ECE (lower is better) horizontal bar comparison with 95% CI
    y_pos = np.arange(n_models)
    brier_vals = [ci_summary[k]["brier_score"]["point"] for k, _ in model_order]
    brier_lo = [
        max(0.0, ci_summary[k]["brier_score"]["point"] - ci_summary[k]["brier_score"]["ci95_low"])
        for k, _ in model_order
    ]
    brier_hi = [
        max(0.0, ci_summary[k]["brier_score"]["ci95_high"] - ci_summary[k]["brier_score"]["point"])
        for k, _ in model_order
    ]
    ece_vals = [point_results[k]["ece_10_bins"] for k, _ in model_order]
    b_colors = [model_colors[k] for k, _ in model_order]

    ax2.barh(
        y_pos,
        brier_vals,
        xerr=[brier_lo, brier_hi],
        height=0.56,
        color=b_colors,
        alpha=0.92,
        capsize=3,
        error_kw={"ecolor": "#0F172A", "lw": 1.1},
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([short_labels[k] for k, _ in model_order], fontweight="bold", fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Brier Score (Lower is Better)", fontweight="bold", color=C_SLATE)
    ax2.set_title("(b) Probability Calibration Error", color=C_SLATE, pad=10)
    max_brier = max(brier_vals) if brier_vals else 0.4
    ax2.set_xlim(0.0, max_brier * 1.36)
    ax2.grid(True, axis="x", alpha=0.6)

    for idx, ((k, _), bv, ev) in enumerate(zip(model_order, brier_vals, ece_vals)):
        ax2.text(
            bv + max_brier * 0.025,
            idx,
            f"{bv:.4f}\n(ECE={ev:.3f})",
            va="center",
            fontsize=8.0,
            fontweight="bold" if k == "hgb_platt_calibrated" else "normal",
            color=C_GREEN if k == "hgb_platt_calibrated" else "#1E293B",
        )

    fig.suptitle(
        f"One-Time Held-Out Test Set Evaluation (Nov–Dec 2025, n = {n_test:,} Flights, 1,000 Bootstrap CIs)",
        fontsize=12.6,
        fontweight="bold",
        color=C_GREEN,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_final_test_calibration_pr(
    y_true: np.ndarray,
    prob_logreg: np.ndarray,
    prob_uncal: np.ndarray,
    prob_platt: np.ndarray,
    point_results: dict[str, dict[str, Any]],
    ci_summary: dict[str, dict[str, dict[str, float]]],
    n_test: int,
    out_path: Path,
) -> None:
    """Render 300 DPI Test Precision-Recall Curve + Platt Reliability Diagram."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))

    prevalence = float(y_true.mean())
    p_platt_curve, r_platt_curve, _ = precision_recall_curve(y_true, prob_platt)
    p_lr_curve, r_lr_curve, _ = precision_recall_curve(y_true, prob_logreg)

    def _downsample(x: np.ndarray, y: np.ndarray, max_pts: int = 2200) -> tuple[np.ndarray, np.ndarray]:
        if len(x) <= max_pts:
            return x, y
        idx = np.linspace(0, len(x) - 1, max_pts, dtype=int)
        return x[idx], y[idx]

    r_pl_s, p_pl_s = _downsample(r_platt_curve, p_platt_curve)
    r_lr_s, p_lr_s = _downsample(r_lr_curve, p_lr_curve)

    pl_ci = ci_summary["hgb_platt_calibrated"]["pr_auc"]
    lr_ci = ci_summary["logreg_balanced"]["pr_auc"]

    # Panel (a): Held-Out Test Precision-Recall Curve
    ax1.plot(
        r_pl_s,
        p_pl_s,
        color=C_GREEN,
        lw=2.4,
        label=(
            f"Platt-Calibrated HGB (PR-AUC = {pl_ci['point']:.4f} "
            f"[{pl_ci['ci95_low']:.4f}, {pl_ci['ci95_high']:.4f}])"
        ),
    )
    ax1.plot(
        r_lr_s,
        p_lr_s,
        color=C_SLATE,
        lw=1.9,
        linestyle="--",
        label=(
            f"LogisticRegression Balanced (PR-AUC = {lr_ci['point']:.4f} "
            f"[{lr_ci['ci95_low']:.4f}, {lr_ci['ci95_high']:.4f}])"
        ),
    )
    ax1.axhline(
        prevalence,
        color=C_GRAY,
        lw=1.4,
        linestyle=":",
        label=f"Dummy Prior Prevalence ({prevalence:.4f})",
    )

    opt_cm = point_results["hgb_platt_calibrated"]["at_locked_val_optimal_threshold"]
    def_cm = point_results["hgb_platt_calibrated"]["at_default_0500_threshold"]
    ax1.scatter(
        [opt_cm["recall_delayed"]],
        [opt_cm["precision_delayed"]],
        color=C_RED,
        s=70,
        zorder=5,
        label=(
            f"Locked Val-Opt (t_raw=0.4583, F1={opt_cm['f1_delayed']:.4f}, "
            f"Rec={opt_cm['recall_delayed']:.1%})"
        ),
    )
    ax1.scatter(
        [def_cm["recall_delayed"]],
        [def_cm["precision_delayed"]],
        color=C_AMBER,
        marker="s",
        s=58,
        zorder=5,
        label=(
            f"Default Operating Pt (t_raw=0.5000, F1={def_cm['f1_delayed']:.4f}, "
            f"Rec={def_cm['recall_delayed']:.1%})"
        ),
    )

    ax1.set_title("(a) Held-Out Test Precision-Recall Curve", color=C_SLATE, pad=10)
    ax1.set_xlabel("Delayed-Class Recall (ArrDelay >= 15 min)", fontweight="bold", color=C_SLATE)
    ax1.set_ylabel("Delayed-Class Precision", fontweight="bold", color=C_SLATE)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, max(0.80, min(1.0, float(p_pl_s.max()) + 0.05)))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True)

    # Panel (b): Reliability Diagram (Uncalibrated HGB vs. Platt-Calibrated HGB)
    ax2.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=C_GRAY, lw=1.4, label="Perfect Calibration (y = x)")

    min_bin_n = 20 if n_test >= 1000 else 1
    uncal_bins = [
        b for b in point_results["hgb_uncalibrated"]["calibration_bins_10"] if b["count"] >= min_bin_n
    ]
    platt_bins = [
        b for b in point_results["hgb_platt_calibrated"]["calibration_bins_10"] if b["count"] >= min_bin_n
    ]

    uncal_brier_ci = ci_summary["hgb_uncalibrated"]["brier_score"]
    platt_brier_ci = ci_summary["hgb_platt_calibrated"]["brier_score"]

    if uncal_bins:
        u_x = [b["mean_pred_prob"] for b in uncal_bins]
        u_y = [b["actual_delay_rate"] for b in uncal_bins]
        ax2.plot(
            u_x,
            u_y,
            color=C_AMBER,
            marker="s",
            linestyle="--",
            lw=2.0,
            markersize=6,
            label=(
                f"Uncalibrated HGB (Brier = {uncal_brier_ci['point']:.4f}, "
                f"ECE = {point_results['hgb_uncalibrated']['ece_10_bins']:.4f})"
            ),
        )
    if platt_bins:
        p_x = [b["mean_pred_prob"] for b in platt_bins]
        p_y = [b["actual_delay_rate"] for b in platt_bins]
        ax2.plot(
            p_x,
            p_y,
            color=C_GREEN,
            marker="o",
            linestyle="-",
            lw=2.4,
            markersize=6.5,
            label=(
                f"Platt-Calibrated HGB (Brier = {platt_brier_ci['point']:.4f}, "
                f"ECE = {point_results['hgb_platt_calibrated']['ece_10_bins']:.4f})"
            ),
        )

    # Subtle density overlay scaled cleanly along bottom [0, 0.22] band for visual probability distribution context
    hist_bins = np.linspace(0.0, 1.0, 26)
    h_uncal, edges = np.histogram(prob_uncal, bins=hist_bins, density=True)
    h_platt, _ = np.histogram(prob_platt, bins=hist_bins, density=True)
    max_d = max(float(h_uncal.max()), float(h_platt.max()), 1e-6)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax2.fill_between(
        centers,
        0.0,
        0.20 * (h_platt / max_d),
        color=C_GREEN,
        alpha=0.14,
        step="mid",
        label=f"Platt Density (mean={prob_platt.mean():.3f}, actual={prevalence:.3f})",
    )
    ax2.step(
        centers,
        0.20 * (h_uncal / max_d),
        color=C_AMBER,
        alpha=0.55,
        lw=1.3,
        where="mid",
        label=f"Uncalibrated Density (mean={prob_uncal.mean():.3f})",
    )

    ax2.set_title("(b) Reliability Diagram & Score Shift (Platt vs. Uncalibrated)", color=C_SLATE, pad=10)
    ax2.set_xlabel("Mean Predicted Delay Probability (10 Equal-Width Bins)", fontweight="bold", color=C_SLATE)
    ax2.set_ylabel("Observed Test Delay Rate", fontweight="bold", color=C_SLATE)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True)

    fig.suptitle(
        f"Final Selected Model Ranking & Calibration on Held-Out Test Set (Nov–Dec 2025, n = {n_test:,})",
        fontsize=12.6,
        fontweight="bold",
        color=C_GREEN,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    t_eval_start = time.perf_counter()
    args = parse_args(argv)
    configure_matplotlib()

    test_path = args.processed_dir / "test.parquet"
    locked_path = args.processed_dir / "locked_final_models.joblib"
    assert test_path.is_file(), f"Missing held-out test split: {test_path}"
    assert locked_path.is_file(), (
        f"Missing locked model bundle: {locked_path}. Run src/ablation_dayofmonth.py first."
    )

    print(f"Loading locked final models from {locked_path}...")
    bundle = joblib.load(locked_path)
    feature_cols: list[str] = list(bundle["feature_columns"])
    target_col: str = str(bundle["target_column"])
    winning_variant: str = str(bundle["winning_variant"])
    models: dict[str, Any] = bundle["models"]
    locked_thresholds: dict[str, float] = bundle["locked_thresholds"]
    locked_train_times: dict[str, float] = bundle.get("train_times_sec", {})

    assert set(feature_cols).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)
    assert all(not c.startswith("meta_") for c in feature_cols)

    meta_cols = ["meta_flight_date", "meta_airline", "meta_origin", "meta_dest", "meta_dep_hour", "meta_month"]
    print(f"Unlocking held-out test split ONCE: {test_path} ({len(feature_cols)} locked features: {winning_variant})...")
    test_df = pd.read_parquet(test_path, columns=feature_cols + [target_col] + meta_cols)

    n_test = int(len(test_df))
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_test = test_df[target_col].to_numpy(dtype=np.int8, copy=True)
    meta_df = test_df[meta_cols].copy()
    date_min = str(meta_df["meta_flight_date"].min())
    date_max = str(meta_df["meta_flight_date"].max())
    del test_df
    gc.collect()

    assert not np.isnan(X_test).any(), "NaNs detected in held-out test features!"
    n_delayed = int(y_test.sum())
    delay_rate = float(n_delayed / n_test)
    print(
        f"Held-out Test loaded: {n_test:,} rows | delayed={n_delayed:,} ({delay_rate*100:.4f}%) | "
        f"dates={date_min}..{date_max}"
    )

    # 1. Single-pass inference across all 5 locked models
    t_inf0 = time.perf_counter()
    prob_dummy_prior = models["dummy_prior"].predict_proba(X_test)[:, 1].astype(np.float64)
    prob_dummy_strat = models["dummy_stratified"].predict_proba(X_test)[:, 1].astype(np.float64)
    prob_logreg = models["logreg_balanced"].predict_proba(X_test)[:, 1].astype(np.float64)
    prob_hgb_uncal = models["hgb_uncalibrated"].predict_proba(X_test)[:, 1].astype(np.float64)
    prob_hgb_platt = (
        models["platt_calibrator"]
        .predict_proba(safe_logit(prob_hgb_uncal).reshape(-1, 1))[:, 1]
        .astype(np.float64)
    )
    inference_wall_sec = time.perf_counter() - t_inf0
    del X_test
    gc.collect()

    for name, arr in [
        ("dummy_prior", prob_dummy_prior),
        ("dummy_stratified", prob_dummy_strat),
        ("logreg_balanced", prob_logreg),
        ("hgb_uncalibrated", prob_hgb_uncal),
        ("hgb_platt_calibrated", prob_hgb_platt),
    ]:
        assert not np.isnan(arr).any(), f"NaN in {name} test probabilities"
        assert 0.0 <= float(arr.min()) and float(arr.max()) <= 1.0, f"Out-of-range probs in {name}"

    # Thresholds:
    # Uncalibrated & balanced models operate directly at locked raw t_opt = 0.458286 (0.4583) and t_def = 0.5000.
    # Platt-calibrated HGB maps t_raw monotonically via the locked Platt sigmoid g(t_raw) so the exact
    # Validation-locked operating boundary is preserved on calibrated probabilities; direct unmapped
    # thresholds (p_platt >= 0.458286 and p_platt >= 0.5000) are also logged transparently.
    t_opt_raw = float(locked_thresholds.get("locked_val_optimal_04583", LOCKED_OPT_THRESHOLD_RAW))
    t_def_raw = float(locked_thresholds.get("default_0500", DEFAULT_THRESHOLD_RAW))
    t_opt_platt = float(
        models["platt_calibrator"].predict_proba(safe_logit(np.array([t_opt_raw])).reshape(-1, 1))[0, 1]
    )
    t_def_platt = float(
        models["platt_calibrator"].predict_proba(safe_logit(np.array([t_def_raw])).reshape(-1, 1))[0, 1]
    )

    model_specs = [
        ("dummy_prior", "DummyClassifier (prior)", prob_dummy_prior, t_opt_raw, t_def_raw),
        ("dummy_stratified", "DummyClassifier (stratified, random_state=42)", prob_dummy_strat, t_opt_raw, t_def_raw),
        ("logreg_balanced", "LogisticRegression (balanced)", prob_logreg, t_opt_raw, t_def_raw),
        ("hgb_uncalibrated", "HistGradientBoostingClassifier (Uncalibrated)", prob_hgb_uncal, t_opt_raw, t_def_raw),
        (
            "hgb_platt_calibrated",
            "Platt-Calibrated HistGradientBoostingClassifier (Final)",
            prob_hgb_platt,
            t_opt_platt,
            t_def_platt,
        ),
    ]

    point_results: dict[str, dict[str, Any]] = {}
    for key, disp_name, probs, t_o, t_d in model_specs:
        res = compute_point_metrics(y_test, probs, thresh_opt=t_o, thresh_default=t_d)
        if key == "hgb_platt_calibrated":
            res["direct_unmapped_prob_thresholds"] = {
                "at_raw_04583": compute_cm_and_rates(y_test, (probs >= t_opt_raw).astype(np.int8)),
                "at_raw_05000": compute_cm_and_rates(y_test, (probs >= t_def_raw).astype(np.int8)),
            }
        point_results[key] = {"display_name": disp_name, **res}

    # 2. 1,000-resample Paired Stratified Bootstrap 95% CIs (random_state=42)
    print(f"Computing {args.n_bootstrap:,} paired stratified bootstrap resamples (random_state={RANDOM_STATE})...")
    t_boot0 = time.perf_counter()
    pos_mask = y_test == 1
    neg_mask = ~pos_mask
    scorers = [
        PreindexedModelScorer(
            key=key,
            y_true=y_test,
            y_prob=probs,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            thresh_opt=t_o,
            thresh_def=t_d,
        )
        for key, _, probs, t_o, t_d in model_specs
    ]
    ci_summary, stat_comparisons = run_stratified_bootstrap(
        y_true=y_test,
        scorers=scorers,
        n_bootstrap=args.n_bootstrap,
        seed=RANDOM_STATE,
    )
    bootstrap_wall_sec = time.perf_counter() - t_boot0
    print(f"Bootstrap completed in {bootstrap_wall_sec:.2f}s (draw-0 exact sklearn equivalence verified).")

    # Attach 95% CIs cleanly into each model record
    models_payload: dict[str, Any] = {}
    for key, disp_name, _, _, _ in model_specs:
        models_payload[key] = {
            **point_results[key],
            "bootstrap_95_ci": ci_summary[key],
        }

    # 3. Final Test-Set Slice Fairness Audit (evaluated on Final Platt-Calibrated HGB at locked optimal boundary)
    print("Computing held-out test slice fairness metrics (volume tiers, 14 airlines, hours 0-23)...")
    pred_platt_opt = (prob_hgb_platt >= t_opt_platt).astype(np.int8)
    slice_fairness = compute_slice_fairness_metrics(
        meta_df=meta_df,
        y_true=y_test,
        prob_platt=prob_hgb_platt,
        pred_opt=pred_platt_opt,
    )

    # 4. Render two 300 DPI PNGs matching #1B4D3E Deep Forest Green palette
    fig_comp_path = args.fig_dir / "final_test_comparison.png"
    fig_cal_pr_path = args.fig_dir / "final_test_calibration_pr.png"
    model_order = [(k, d) for k, d, _, _, _ in model_specs]

    plot_final_test_comparison(
        model_order=model_order,
        ci_summary=ci_summary,
        point_results=point_results,
        n_test=n_test,
        out_path=fig_comp_path,
    )
    plot_final_test_calibration_pr(
        y_true=y_test,
        prob_logreg=prob_logreg,
        prob_uncal=prob_hgb_uncal,
        prob_platt=prob_hgb_platt,
        point_results=point_results,
        ci_summary=ci_summary,
        n_test=n_test,
        out_path=fig_cal_pr_path,
    )

    eval_wall_sec = time.perf_counter() - t_eval_start
    compute_summary = collect_runtime_and_compute_summary(
        reports_dir=args.reports_dir,
        eval_wall_sec=eval_wall_sec,
        bootstrap_wall_sec=bootstrap_wall_sec,
        inference_wall_sec=inference_wall_sec,
        locked_train_times=locked_train_times,
    )

    payload: dict[str, Any] = {
        "evaluation": "One-Time Held-Out Test Set Evaluation (Nov-Dec 2025)",
        "author": "Ammad Hassan Khan Baloch (F24608018)",
        "random_state": RANDOM_STATE,
        "one_time_holdout_protocol": {
            "split": "Test (Nov-Dec 2025)",
            "test_rows": n_test,
            "test_delayed_rows": n_delayed,
            "test_ontime_rows": int(n_test - n_delayed),
            "test_delay_rate": round(delay_rate, 6),
            "test_delay_rate_pct": round(delay_rate * 100.0, 4),
            "date_min": date_min,
            "date_max": date_max,
            "locked_ablation_winner": winning_variant,
            "locked_feature_count": len(feature_cols),
            "locked_feature_columns": feature_cols,
            "locked_thresholds": {
                "val_optimal_raw": round(t_opt_raw, 6),
                "default_raw": round(t_def_raw, 6),
                "platt_mapped_val_optimal": round(t_opt_platt, 6),
                "platt_mapped_default": round(t_def_platt, 6),
            },
            "bootstrap_protocol": {
                "method": "Paired Stratified Bootstrap (preserving exact delayed/on-time class counts)",
                "n_resamples": int(args.n_bootstrap),
                "confidence_level": 0.95,
                "random_state": RANDOM_STATE,
            },
        },
        "final_selected_model": "hgb_platt_calibrated",
        "models": models_payload,
        "statistical_comparisons": stat_comparisons,
        "slice_fairness": slice_fairness,
        "runtime_and_compute": compute_summary,
        "figures": {
            "final_test_comparison": str(fig_comp_path),
            "final_test_calibration_pr": str(fig_cal_pr_path),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== FINAL HELD-OUT TEST RESULTS (NOV-DEC 2025) ===")
    for key, disp_name, _, _, _ in model_specs:
        c = ci_summary[key]
        print(
            f"  {disp_name:52s} | "
            f"PR-AUC={c['pr_auc']['point']:.4f} [{c['pr_auc']['ci95_low']:.4f}, {c['pr_auc']['ci95_high']:.4f}] | "
            f"ROC-AUC={c['roc_auc']['point']:.4f} | "
            f"F1@Opt={c['f1_delayed_opt']['point']:.4f} | "
            f"Rec@Opt={c['recall_delayed_opt']['point']:.4f} | "
            f"Brier={c['brier_score']['point']:.4f}"
        )
    print(f"Saved final test JSON   : {args.output_json}")
    print(f"Saved 300 DPI figures   : {fig_comp_path}, {fig_cal_pr_path}")
    print(f"Completed in {eval_wall_sec:.2f}s (peak RSS {compute_summary['memory']['final_eval_peak_rss_mb']:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

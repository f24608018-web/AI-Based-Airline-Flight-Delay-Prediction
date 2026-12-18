"""Error analysis, slice diagnostics, and publication-grade plots for Assignment 4.

Reads strictly ``data/processed/val_predictions.parquet`` (1,159,898 Sep–Oct 2025
Validation rows) and ``reports/model_comparison.json``—never touching the locked
Nov–Dec holdout test split—to generate four 300 DPI diagnostic figures in
``reports/figures/`` and a machine-readable slice summary at
``reports/error_analysis_summary.json``.

Author & Provenance:
    Error-analysis design, confusion-matrix and threshold trade-off evaluation,
    airline/diurnal/volume-tier slice diagnostics, and failure-case inspection
    were designed by Ammad Hassan Khan Baloch (F24608018). AI tools were used
    only for Matplotlib styling and CLI ``argparse`` boilerplate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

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
    roc_curve,
)

DEFAULT_VAL_PREDS = Path("data/processed/val_predictions.parquet")
DEFAULT_COMPARISON_JSON = Path("reports/model_comparison.json")
DEFAULT_FIG_DIR = Path("reports/figures")
DEFAULT_OUTPUT_JSON = Path("reports/error_analysis_summary.json")

# Restrained NUTECH academic color palette
C_GREEN = "#1B4D3E"
C_SLATE = "#2C3E50"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_RED = "#B91C1C"
C_GRAY = "#64748B"
C_LIGHT_BG = "#F8FAFC"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Module 4 validation error analysis and generate 300 DPI diagnostic plots."
    )
    parser.add_argument("--val-preds", type=Path, default=DEFAULT_VAL_PREDS)
    parser.add_argument("--comparison-json", type=Path, default=DEFAULT_COMPARISON_JSON)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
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


def compute_cm_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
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
        "recall": round(float(recall), 6),
        "precision": round(float(precision), 6),
        "fnr": round(float(fnr), 6),
        "fpr": round(float(fpr), 6),
        "f1": round(float(f1), 6),
    }


def compute_slice_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_true))
    pos = int(y_true.sum())
    neg = n - pos
    cm = compute_cm_dict(y_true, y_pred)
    pr_auc = float(average_precision_score(y_true, y_prob)) if 0 < pos < n else float("nan")
    return {
        "count": n,
        "delayed_count": pos,
        "actual_delay_rate": round(float(pos / n) if n > 0 else 0.0, 6),
        "pr_auc": round(pr_auc, 6) if not np.isnan(pr_auc) else None,
        "recall": cm["recall"],
        "precision": cm["precision"],
        "fnr": cm["fnr"],
        "fpr": cm["fpr"],
        "f1": cm["f1"],
        "tn": cm["tn"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tp": cm["tp"],
    }


def compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[list[dict[str, Any]], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    n_total = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(y_prob[mask].mean())
            obs_rate = float(y_true[mask].mean())
            ece += (cnt / n_total) * abs(obs_rate - mean_p)
        else:
            mean_p = None
            obs_rate = None
        bins.append(
            {
                "bin_index": b,
                "bin_lower": round(float(edges[b]), 2),
                "bin_upper": round(float(edges[b + 1]), 2),
                "count": cnt,
                "mean_pred_prob": round(mean_p, 6) if mean_p is not None else None,
                "actual_delay_rate": round(obs_rate, 6) if obs_rate is not None else None,
            }
        )
    return bins, round(float(ece), 6)


def plot_confusion_matrices(
    cm_default: dict[str, Any],
    cm_optimal: dict[str, Any],
    opt_thresh: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    configs = [
        (
            f"Default Threshold (t = 0.5000)\nF1 = {cm_default['f1']:.4f} | Recall = {cm_default['recall']:.1%} | Prec = {cm_default['precision']:.1%}",
            cm_default,
        ),
        (
            f"Optimal Val-F1 Threshold (t = {opt_thresh:.4f})\nF1 = {cm_optimal['f1']:.4f} | Recall = {cm_optimal['recall']:.1%} | Prec = {cm_optimal['precision']:.1%}",
            cm_optimal,
        ),
    ]

    for idx, (ax, (title, cm)) in enumerate(zip(axes, configs)):
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        row_sums = mat.sum(axis=1, keepdims=True)
        mat_pct = mat / row_sums * 100.0

        im = ax.imshow(mat_pct, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_title(title, color=C_SLATE, pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted On-Time (0)", "Predicted Delayed (1)"])
        if idx == 0:
            ax.set_yticklabels(["Actual On-Time (0)", "Actual Delayed (1)"])
            ax.set_ylabel("Actual Class", color=C_SLATE, fontweight="bold")
        else:
            ax.set_yticklabels(["", ""])
        ax.set_xlabel("Predicted Class", color=C_SLATE, fontweight="bold")

        cell_labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                pct = mat_pct[i, j]
                cnt = mat[i, j]
                txt_color = "white" if pct >= 55 else "#1E293B"
                ax.text(
                    j,
                    i,
                    f"{cell_labels[i][j]}: {cnt:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=10.5,
                    fontweight="bold",
                )

    fig.suptitle(
        "Winning HGB Confusion Matrices on Sep–Oct 2025 Validation Set (n = 1,159,898)",
        fontsize=12.5,
        fontweight="bold",
        color=C_GREEN,
        y=0.98,
    )
    fig.subplots_adjust(left=0.14, right=0.88, top=0.80, bottom=0.14, wspace=0.42)
    cax = fig.add_axes([0.90, 0.14, 0.018, 0.66])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Row-Normalized Percentage (%)", color=C_SLATE)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pr_roc_curves(
    y_true: np.ndarray,
    prob_logreg: np.ndarray,
    prob_hgb: np.ndarray,
    cm_default: dict[str, Any],
    cm_optimal: dict[str, Any],
    opt_thresh: float,
    out_path: Path,
) -> None:
    # Subsample curve points cleanly for fast, crisp vector-like plotting (exact AUC computed on full array)
    pr_auc_lr = average_precision_score(y_true, prob_logreg)
    pr_auc_hgb = average_precision_score(y_true, prob_hgb)
    roc_auc_lr = roc_auc_score(y_true, prob_logreg)
    roc_auc_hgb = roc_auc_score(y_true, prob_hgb)
    prior_rate = float(y_true.mean())

    p_lr, r_lr, _ = precision_recall_curve(y_true, prob_logreg)
    p_hgb, r_hgb, _ = precision_recall_curve(y_true, prob_hgb)
    fpr_lr, tpr_lr, _ = roc_curve(y_true, prob_logreg)
    fpr_hgb, tpr_hgb, _ = roc_curve(y_true, prob_hgb)

    def downsample(x: np.ndarray, y: np.ndarray, max_pts: int = 2000) -> tuple[np.ndarray, np.ndarray]:
        if len(x) <= max_pts:
            return x, y
        idx = np.linspace(0, len(x) - 1, max_pts, dtype=int)
        return x[idx], y[idx]

    r_lr_s, p_lr_s = downsample(r_lr, p_lr)
    r_hgb_s, p_hgb_s = downsample(r_hgb, p_hgb)
    fpr_lr_s, tpr_lr_s = downsample(fpr_lr, tpr_lr)
    fpr_hgb_s, tpr_hgb_s = downsample(fpr_hgb, tpr_hgb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Panel A: Precision-Recall Curve
    ax1.plot(r_hgb_s, p_hgb_s, color=C_GREEN, lw=2.2, label=f"HGB Tuned (PR-AUC = {pr_auc_hgb:.4f})")
    ax1.plot(r_lr_s, p_lr_s, color=C_SLATE, lw=1.8, linestyle="--", label=f"LogisticRegression (PR-AUC = {pr_auc_lr:.4f})")
    ax1.axhline(prior_rate, color=C_GRAY, lw=1.3, linestyle=":", label=f"Prior Baseline ({prior_rate:.4f})")

    ax1.scatter(
        [cm_optimal["recall"]],
        [cm_optimal["precision"]],
        color=C_RED,
        s=65,
        zorder=5,
        label=f"Optimal F1 (t={opt_thresh:.4f}, F1={cm_optimal['f1']:.4f})",
    )
    ax1.scatter(
        [cm_default["recall"]],
        [cm_default["precision"]],
        color=C_AMBER,
        marker="s",
        s=55,
        zorder=5,
        label=f"Default (t=0.5000, F1={cm_default['f1']:.4f})",
    )
    ax1.set_title("(a) Precision-Recall Curve (Primary Metric)", color=C_SLATE)
    ax1.set_xlabel("Delayed-Class Recall", fontweight="bold", color=C_SLATE)
    ax1.set_ylabel("Delayed-Class Precision", fontweight="bold", color=C_SLATE)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 0.70)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: ROC Curve
    ax2.plot(fpr_hgb_s, tpr_hgb_s, color=C_GREEN, lw=2.2, label=f"HGB Tuned (ROC-AUC = {roc_auc_hgb:.4f})")
    ax2.plot(fpr_lr_s, tpr_lr_s, color=C_SLATE, lw=1.8, linestyle="--", label=f"LogisticRegression (ROC-AUC = {roc_auc_lr:.4f})")
    ax2.plot([0, 1], [0, 1], color=C_GRAY, lw=1.3, linestyle=":", label="Random Classifier (ROC-AUC = 0.5000)")
    ax2.scatter(
        [cm_optimal["fpr"]],
        [cm_optimal["recall"]],
        color=C_RED,
        s=65,
        zorder=5,
        label=f"Optimal F1 Operating Point (TPR={cm_optimal['recall']:.1%}, FPR={cm_optimal['fpr']:.1%})",
    )
    ax2.set_title("(b) Receiver Operating Characteristic (ROC) Curve", color=C_SLATE)
    ax2.set_xlabel("False Positive Rate (FPR)", fontweight="bold", color=C_SLATE)
    ax2.set_ylabel("True Positive Rate (Recall)", fontweight="bold", color=C_SLATE)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Validation Ranking Performance: Tuned HGB vs. Balanced Logistic Regression (Sep–Oct 2025)",
        fontsize=12.5,
        fontweight="bold",
        color=C_GREEN,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curve(
    bins: list[dict[str, Any]],
    prob_hgb: np.ndarray,
    brier_hgb: float,
    brier_prior: float,
    ece: float,
    out_path: Path,
) -> None:
    valid = [b for b in bins if b["count"] > 0]
    x_pred = [b["mean_pred_prob"] for b in valid]
    y_obs = [b["actual_delay_rate"] for b in valid]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.2, 6.8), gridspec_kw={"height_ratios": [2.4, 1.0]}, sharex=True
    )

    ax1.plot([0, 1], [0, 1], linestyle="--", color=C_GRAY, lw=1.4, label="Perfect Calibration (y = x)")
    ax1.plot(
        x_pred,
        y_obs,
        marker="o",
        markersize=6.5,
        lw=2.2,
        color=C_GREEN,
        label=f"HGB (class_weight='balanced')\nBrier = {brier_hgb:.4f} (Prior = {brier_prior:.4f}) | ECE = {ece:.4f}",
    )
    ax1.fill_between(x_pred, y_obs, x_pred, color=C_AMBER, alpha=0.14, label="Over-prediction gap from balanced weights")
    ax1.set_ylabel("Observed Validation Delay Rate", fontweight="bold", color=C_SLATE)
    ax1.set_title(
        "Probability Calibration (Reliability Diagram) — Winning HGB on Sep–Oct 2025",
        color=C_GREEN,
        pad=10,
    )
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9, frameon=True)

    # Bottom panel: distribution of predicted probabilities
    ax2.hist(prob_hgb, bins=25, range=(0.0, 1.0), color=C_SLATE, alpha=0.80, edgecolor="white", linewidth=0.5)
    ax2.axvline(float(prob_hgb.mean()), color=C_AMBER, lw=1.8, linestyle="--", label=f"Mean Pred Prob = {prob_hgb.mean():.3f}")
    ax2.set_xlabel("Predicted Delay Probability (y_prob_hgb)", fontweight="bold", color=C_SLATE)
    ax2.set_ylabel("Flight Count", fontweight="bold", color=C_SLATE)
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_by_hour_airline(
    hour_rows: list[dict[str, Any]],
    airline_rows: list[dict[str, Any]],
    opt_thresh: float,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel (a): Departure Hour 0-23 Recall, Precision, Actual Delay Rate
    hours = [r["dep_hour"] for r in hour_rows]
    rec_h = [r["recall"] * 100.0 for r in hour_rows]
    prec_h = [r["precision"] * 100.0 for r in hour_rows]
    rate_h = [r["actual_delay_rate"] * 100.0 for r in hour_rows]

    ax1.plot(hours, rec_h, marker="o", lw=2.1, color=C_GREEN, label="Delayed Recall (%)")
    ax1.plot(hours, prec_h, marker="s", lw=1.9, color=C_SLATE, label="Delayed Precision (%)")
    ax1.plot(hours, rate_h, marker="^", lw=1.6, linestyle="--", color=C_AMBER, label="Actual Delay Rate (%)")
    ax1.set_title(f"(a) Diurnal Error Profile by Scheduled Hour (t = {opt_thresh:.4f})", color=C_SLATE)
    ax1.set_xlabel("Scheduled Departure Hour (0–23)", fontweight="bold", color=C_SLATE)
    ax1.set_ylabel("Percentage (%)", fontweight="bold", color=C_SLATE)
    ax1.set_xticks(range(0, 24, 2))
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel (b): All 14 Airlines — PR-AUC and Delayed Recall (sorted by PR-AUC ascending for horizontal bars)
    air_sorted = sorted(airline_rows, key=lambda r: (r["pr_auc"] or 0.0))
    codes = [r["airline"] for r in air_sorted]
    y_pos = np.arange(len(codes))
    bar_h = 0.38

    pr_vals = [(r["pr_auc"] or 0.0) * 100.0 for r in air_sorted]
    fnr_vals = [r["fnr"] * 100.0 for r in air_sorted]

    ax2.barh(y_pos + bar_h / 2, pr_vals, height=bar_h, color=C_GREEN, label="PR-AUC (×100)")
    ax2.barh(y_pos - bar_h / 2, fnr_vals, height=bar_h, color=C_RED, alpha=0.82, label="False Negative Rate (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(codes, fontweight="bold")
    ax2.set_xlabel("Score / Rate (%)", fontweight="bold", color=C_SLATE)
    ax2.set_title(f"(b) Airline Slice Diagnostics: PR-AUC vs. FNR (14 Carriers)", color=C_SLATE)
    ax2.set_xlim(0, 82)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    for idx, (pv, fv) in enumerate(zip(pr_vals, fnr_vals)):
        ax2.text(pv + 0.8, idx + bar_h / 2, f"{pv/100:.3f}", va="center", fontsize=7.5, color=C_GREEN)
        ax2.text(fv + 0.8, idx - bar_h / 2, f"{fv:.1f}%", va="center", fontsize=7.5, color=C_RED)

    fig.suptitle(
        "Slice-Based Error Diagnostics Across Departure Hours and Reporting Carriers (Sep–Oct 2025)",
        fontsize=12.5,
        fontweight="bold",
        color=C_GREEN,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_matplotlib()

    assert args.val_preds.is_file(), f"Missing {args.val_preds}"
    assert args.comparison_json.is_file(), f"Missing {args.comparison_json}"
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads(args.comparison_json.read_text(encoding="utf-8"))
    opt_thresh = float(comp["best_model"]["optimal_val_f1_threshold"]["threshold"])
    brier_prior = float(
        next(b["brier_score"] for b in comp["baselines"] if b["model"] == "DummyClassifier (prior)")
    )

    print(f"Loading validation predictions from {args.val_preds}...")
    df = pd.read_parquet(args.val_preds)
    n_rows = len(df)
    y_true = df["IsDelayed"].to_numpy(dtype=np.int8)
    prob_hgb = df["y_prob_hgb"].to_numpy(dtype=np.float32)
    prob_logreg = df["y_prob_logreg"].to_numpy(dtype=np.float32)
    pred_050 = df["y_pred_default_050"].to_numpy(dtype=np.int8)
    pred_opt = df["y_pred_optimal"].to_numpy(dtype=np.int8)

    # 1. Confusion matrices
    cm_default = compute_cm_dict(y_true, pred_050)
    cm_optimal = compute_cm_dict(y_true, pred_opt)
    assert cm_default["total"] == n_rows == 1_159_898
    assert cm_optimal["total"] == n_rows == 1_159_898

    # 2. Calibration bins & Brier
    cal_bins, ece = compute_calibration_bins(y_true, prob_hgb, n_bins=10)
    brier_hgb = round(float(brier_score_loss(y_true, prob_hgb)), 6)

    # 3. Airline slice (all 14 carriers, evaluated at optimal threshold)
    airline_rows: list[dict[str, Any]] = []
    for carrier, grp in df.groupby("meta_airline", sort=True):
        m = compute_slice_metrics(
            grp["IsDelayed"].to_numpy(dtype=np.int8),
            grp["y_prob_hgb"].to_numpy(dtype=np.float32),
            grp["y_pred_optimal"].to_numpy(dtype=np.int8),
        )
        airline_rows.append({"airline": str(carrier), **m})
    airline_rows.sort(key=lambda r: (r["pr_auc"] or 0.0), reverse=True)

    # 4. Departure hour slice (0-23)
    hour_rows: list[dict[str, Any]] = []
    for hr in range(24):
        grp = df[df["meta_dep_hour"] == hr]
        m = compute_slice_metrics(
            grp["IsDelayed"].to_numpy(dtype=np.int8),
            grp["y_prob_hgb"].to_numpy(dtype=np.float32),
            grp["y_pred_optimal"].to_numpy(dtype=np.int8),
        )
        hour_rows.append({"dep_hour": int(hr), **m})

    # 5. Origin airport volume-tier slice
    origin_counts = df["meta_origin"].value_counts()
    top10_origins = set(origin_counts.head(10).index.tolist())
    low_vol_origins = set(origin_counts[origin_counts < 1000].index.tolist())

    def assign_tier(code: str) -> str:
        if code in top10_origins:
            return "Top-10 Hubs"
        if code in low_vol_origins:
            return "Low-Volume Airports (< 1,000)"
        return "Mid-Volume Airports (>= 1,000)"

    tiers = df["meta_origin"].map(assign_tier)
    tier_order = [
        "Top-10 Hubs",
        "Mid-Volume Airports (>= 1,000)",
        "Low-Volume Airports (< 1,000)",
    ]
    volume_tier_rows: list[dict[str, Any]] = []
    for tier_name in tier_order:
        mask = tiers == tier_name
        grp = df.loc[mask]
        m = compute_slice_metrics(
            grp["IsDelayed"].to_numpy(dtype=np.int8),
            grp["y_prob_hgb"].to_numpy(dtype=np.float32),
            grp["y_pred_optimal"].to_numpy(dtype=np.int8),
        )
        volume_tier_rows.append(
            {
                "tier": tier_name,
                "num_airports": int(grp["meta_origin"].nunique()),
                **m,
            }
        )

    # 6. Concrete high-confidence failure examples (top 5 FN, top 5 FP)
    meta_display_cols = [
        "meta_flight_date",
        "meta_airline",
        "meta_origin",
        "meta_dest",
        "meta_dep_hour",
        "y_prob_hgb",
    ]
    fn_df = df[(df["IsDelayed"] == 1) & (df["y_pred_optimal"] == 0)].nsmallest(5, "y_prob_hgb")[meta_display_cols]
    fp_df = df[(df["IsDelayed"] == 0) & (df["y_pred_optimal"] == 1)].nlargest(5, "y_prob_hgb")[meta_display_cols]

    def format_examples(sub: pd.DataFrame) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for row in sub.itertuples(index=False):
            out.append(
                {
                    "flight_date": str(row.meta_flight_date),
                    "airline": str(row.meta_airline),
                    "origin": str(row.meta_origin),
                    "dest": str(row.meta_dest),
                    "dep_hour": int(row.meta_dep_hour),
                    "pred_prob_hgb": round(float(row.y_prob_hgb), 6),
                }
            )
        return out

    # 7. Generate 4 publication-ready 300 DPI plots
    fig_cm = args.fig_dir / "a4_confusion_matrices.png"
    fig_pr_roc = args.fig_dir / "a4_pr_roc_curves.png"
    fig_cal = args.fig_dir / "a4_calibration_curve.png"
    fig_slices = args.fig_dir / "a4_error_by_hour_airline.png"

    plot_confusion_matrices(cm_default, cm_optimal, opt_thresh, fig_cm)
    plot_pr_roc_curves(y_true, prob_logreg, prob_hgb, cm_default, cm_optimal, opt_thresh, fig_pr_roc)
    plot_calibration_curve(cal_bins, prob_hgb, brier_hgb, brier_prior, ece, fig_cal)
    plot_error_by_hour_airline(hour_rows, airline_rows, opt_thresh, fig_slices)

    # 8. Save machine-readable JSON summary
    summary = {
        "val_rows": int(n_rows),
        "val_delayed_rows": int(y_true.sum()),
        "val_ontime_rows": int(n_rows - y_true.sum()),
        "test_split_touched": False,
        "thresholds": {
            "default_050": 0.5,
            "optimal_f1": round(opt_thresh, 6),
        },
        "confusion_matrices": {
            "default_050": cm_default,
            "optimal_f1": cm_optimal,
        },
        "calibration": {
            "brier_score_hgb": brier_hgb,
            "brier_score_prior": brier_prior,
            "ece_10_bins": ece,
            "mean_pred_prob": round(float(prob_hgb.mean()), 6),
            "actual_delay_rate": round(float(y_true.mean()), 6),
            "bins": cal_bins,
        },
        "by_airline": airline_rows,
        "by_hour": hour_rows,
        "by_origin_volume_tier": volume_tier_rows,
        "top10_hubs": sorted(list(top10_origins)),
        "failure_examples": {
            "high_confidence_false_negatives": format_examples(fn_df),
            "high_confidence_false_positives": format_examples(fp_df),
        },
        "figures": {
            "confusion_matrices": str(fig_cm),
            "pr_roc_curves": str(fig_pr_roc),
            "calibration_curve": str(fig_cal),
            "error_by_hour_airline": str(fig_slices),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved summary JSON : {args.output_json}")
    print(f"Saved 4 figures    : {fig_cm.name}, {fig_pr_roc.name}, {fig_cal.name}, {fig_slices.name}")
    print(f"CM @ 0.5000        : TN={cm_default['tn']:,} FP={cm_default['fp']:,} FN={cm_default['fn']:,} TP={cm_default['tp']:,}")
    print(f"CM @ {opt_thresh:.4f}        : TN={cm_optimal['tn']:,} FP={cm_optimal['fp']:,} FN={cm_optimal['fn']:,} TP={cm_optimal['tp']:,}")
    print(f"Calibration        : Brier={brier_hgb:.4f} (Prior={brier_prior:.4f}) | ECE={ece:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

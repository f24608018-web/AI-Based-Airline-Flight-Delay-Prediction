"""Post-hoc probability calibration and permutation feature importance for Assignment 4.

Loads strictly ``data/processed/train.parquet`` (Jan–Aug 2025),
``data/processed/val.parquet`` (Sep–Oct 2025), ``data/processed/best_hgb_model.joblib``,
and ``reports/model_comparison.json``—never touching the locked Nov–Dec holdout split.
Fits Platt Scaling (sigmoid) and Isotonic Regression on a chronological 500,000-row
internal holdout from the end of Train, evaluates calibration on full Validation
(1,159,898 rows), computes 5-repeat permutation feature importance on a deterministic
100,000-row Validation sample, and saves two 300 DPI figures plus
``reports/enhancements_summary.json``.

Author & Provenance:
    Calibration design, chronological internal holdout selection, permutation
    explainability protocol, and verification checks were designed by Ammad
    Hassan Khan Baloch (F24608018). AI tools were used only for Matplotlib
    styling and CLI ``argparse`` boilerplate.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_COMPARISON_JSON = Path("reports/model_comparison.json")
DEFAULT_FIG_DIR = Path("reports/figures")
DEFAULT_OUTPUT_JSON = Path("reports/enhancements_summary.json")

RANDOM_STATE = 42
CAL_TRAIN_ROWS = 500_000
PERM_VAL_SAMPLE = 100_000
PERM_REPEATS = 5

# Restrained NUTECH academic palette
C_GREEN = "#1B4D3E"
C_SLATE = "#2C3E50"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_RED = "#B91C1C"
C_GRAY = "#64748B"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run probability calibration and permutation feature importance on Validation."
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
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


def safe_logit(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def compute_ece_and_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    n_total = len(y_true)
    bins: list[dict[str, Any]] = []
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
    return round(float(ece), 6), bins


def evaluate_calibration(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    assert not np.isnan(y_prob).any(), f"NaN detected in {name} probabilities"
    assert float(y_prob.min()) >= 0.0 and float(y_prob.max()) <= 1.0, (
        f"Out-of-bounds probabilities in {name}: [{y_prob.min()}, {y_prob.max()}]"
    )
    ece, bins = compute_ece_and_bins(y_true, y_prob, n_bins=10)
    return {
        "method": name,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "ece_10_bins": ece,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "mean_pred_prob": round(float(y_prob.mean()), 6),
        "actual_delay_rate": round(float(y_true.mean()), 6),
        "min_prob": round(float(y_prob.min()), 6),
        "max_prob": round(float(y_prob.max()), 6),
        "bins": bins,
    }


def plot_calibration_comparison(
    uncal_res: dict[str, Any],
    platt_res: dict[str, Any],
    iso_res: dict[str, Any],
    prob_uncal: np.ndarray,
    prob_platt: np.ndarray,
    prob_iso: np.ndarray,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.8, 7.2), gridspec_kw={"height_ratios": [2.3, 1.0]}, sharex=True
    )

    ax1.plot([0, 1], [0, 1], linestyle="--", color=C_GRAY, lw=1.4, label="Perfect Calibration (y = x)")

    series = [
        (uncal_res, C_AMBER, "s", "--", f"Uncalibrated HGB (Brier={uncal_res['brier_score']:.4f}, ECE={uncal_res['ece_10_bins']:.4f})"),
        (platt_res, C_SLATE, "^", "-", f"Platt Scaling (Brier={platt_res['brier_score']:.4f}, ECE={platt_res['ece_10_bins']:.4f})"),
        (iso_res, C_GREEN, "o", "-", f"Isotonic Regression (Brier={iso_res['brier_score']:.4f}, ECE={iso_res['ece_10_bins']:.4f})"),
    ]
    for res, color, marker, ls, lbl in series:
        valid = [b for b in res["bins"] if b["count"] >= 20]
        xs = [b["mean_pred_prob"] for b in valid]
        ys = [b["actual_delay_rate"] for b in valid]
        ax1.plot(xs, ys, color=color, marker=marker, linestyle=ls, lw=2.1, markersize=6, label=lbl)

    ax1.set_ylabel("Observed Validation Delay Rate", fontweight="bold", color=C_SLATE)
    ax1.set_title(
        "Post-Hoc Probability Calibration Comparison on Sep–Oct 2025 Validation (n = 1,159,898)",
        color=C_GREEN,
        pad=10,
    )
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Bottom panel: overlapping density histograms
    bins_hist = np.linspace(0.0, 1.0, 31)
    ax2.hist(prob_uncal, bins=bins_hist, density=True, alpha=0.35, color=C_AMBER, label=f"Uncalibrated (mean={prob_uncal.mean():.3f})")
    ax2.hist(prob_platt, bins=bins_hist, density=True, histtype="step", lw=2.0, color=C_SLATE, label=f"Platt (mean={prob_platt.mean():.3f})")
    ax2.hist(prob_iso, bins=bins_hist, density=True, histtype="step", lw=2.0, color=C_GREEN, label=f"Isotonic (mean={prob_iso.mean():.3f})")
    ax2.axvline(uncal_res["actual_delay_rate"], color=C_RED, lw=1.6, linestyle=":", label=f"Actual Rate ({uncal_res['actual_delay_rate']:.3f})")
    ax2.set_xlabel("Predicted Delay Probability", fontweight="bold", color=C_SLATE)
    ax2.set_ylabel("Density", fontweight="bold", color=C_SLATE)
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(imp_rows: list[dict[str, Any]], out_path: Path) -> None:
    # Sort ascending so highest importance appears at top of horizontal bar chart
    ordered = sorted(imp_rows, key=lambda r: r["importance_mean"])
    names = [r["feature"] for r in ordered]
    means = [r["importance_mean"] for r in ordered]
    stds = [r["importance_std"] for r in ordered]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    y_pos = np.arange(len(names))
    colors = [C_GREEN if m >= sorted(means, reverse=True)[4] else C_SLATE for m in means]

    ax.barh(y_pos, means, xerr=stds, height=0.65, color=colors, alpha=0.9, capsize=3, error_kw={"ecolor": "#475569", "lw": 1.1})
    ax.axvline(0.0, color=C_GRAY, lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontweight="bold")
    ax.set_xlabel("Mean Decrease in Validation PR-AUC (5 Repeats, n = 100,000)", fontweight="bold", color=C_SLATE)
    ax.set_title(
        "Permutation Feature Importance — Winning HGB Across 16 Leak-Free Features",
        color=C_GREEN,
        pad=10,
    )

    max_val = max(m + s for m, s in zip(means, stds))
    right_lim = max(max_val * 1.18, 0.01)
    ax.set_xlim(min(0.0, min(means) - 0.002), right_lim)
    ax.grid(True, axis="x", alpha=0.6)

    for idx, (m, s) in enumerate(zip(means, stds)):
        ax.text(
            max(m, 0.0) + s + right_lim * 0.012,
            idx,
            f"{m:.4f} ± {s:.4f}",
            va="center",
            fontsize=8.3,
            color="#1E293B",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_matplotlib()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.processed_dir / "train.parquet"
    val_path = args.processed_dir / "val.parquet"
    model_path = args.processed_dir / "best_hgb_model.joblib"
    assert train_path.is_file(), f"Missing {train_path}"
    assert val_path.is_file(), f"Missing {val_path}"
    assert model_path.is_file(), f"Missing {model_path}"
    assert args.comparison_json.is_file(), f"Missing {args.comparison_json}"

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols: list[str] = list(bundle["feature_columns"])
    target_col: str = str(bundle["target_column"])
    assert len(feature_cols) == 16

    # 1. Load internal chronological calibration holdout from tail of Train (last 500k rows)
    train_df = pd.read_parquet(train_path, columns=feature_cols + [target_col, "meta_flight_date"])
    cal_rows = min(CAL_TRAIN_ROWS, len(train_df))
    print(f"Loading last {cal_rows:,} rows of Train for chronological calibration fit...")
    cal_df = train_df.iloc[-cal_rows:].copy()
    cal_date_min = str(cal_df["meta_flight_date"].min())
    cal_date_max = str(cal_df["meta_flight_date"].max())
    X_cal = cal_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_cal = cal_df[target_col].to_numpy(dtype=np.int8, copy=True)
    del train_df, cal_df
    gc.collect()

    print(f"Internal calibration slice: {len(y_cal):,} rows ({cal_date_min} .. {cal_date_max}, delayed={y_cal.mean()*100:.2f}%)")
    prob_cal_raw = model.predict_proba(X_cal)[:, 1].astype(np.float64)
    del X_cal
    gc.collect()

    # Fit Platt Scaling (sigmoid on raw log-odds) and Isotonic Regression strictly on internal Train slice
    t0 = time.perf_counter()
    platt_clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500, random_state=RANDOM_STATE)
    platt_clf.fit(safe_logit(prob_cal_raw).reshape(-1, 1), y_cal)
    t_platt = time.perf_counter() - t0

    t0 = time.perf_counter()
    iso_reg = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso_reg.fit(prob_cal_raw, y_cal)
    t_iso = time.perf_counter() - t0
    print(f"Fitted Platt ({t_platt:.2f}s) and Isotonic ({t_iso:.2f}s) strictly on internal Train holdout.")

    # Save calibrators (gitignored in data/processed/)
    cal_path = args.processed_dir / "calibrators.joblib"
    joblib.dump(
        {
            "platt": platt_clf,
            "isotonic": iso_reg,
            "cal_train_rows": cal_rows,
            "cal_date_range": [cal_date_min, cal_date_max],
            "random_state": RANDOM_STATE,
        },
        cal_path,
    )

    # 2. Evaluate Uncalibrated vs. Platt vs. Isotonic on full Sep–Oct 2025 Validation (1,159,898 rows)
    print(f"Loading Validation ({val_path}) for calibration evaluation & permutation importance...")
    val_df = pd.read_parquet(val_path, columns=feature_cols + [target_col])
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_val = val_df[target_col].to_numpy(dtype=np.int8, copy=True)
    del val_df
    gc.collect()

    prob_val_uncal = model.predict_proba(X_val)[:, 1].astype(np.float64)
    prob_val_platt = platt_clf.predict_proba(safe_logit(prob_val_uncal).reshape(-1, 1))[:, 1].astype(np.float64)
    prob_val_iso = np.clip(iso_reg.predict(prob_val_uncal).astype(np.float64), 0.0, 1.0)

    uncal_res = evaluate_calibration("Uncalibrated HGB (balanced)", y_val, prob_val_uncal)
    platt_res = evaluate_calibration("Platt Scaling (sigmoid)", y_val, prob_val_platt)
    iso_res = evaluate_calibration("Isotonic Regression", y_val, prob_val_iso)

    for r in (uncal_res, platt_res, iso_res):
        print(
            f"[Calibration] {r['method']:28s} | Brier={r['brier_score']:.4f} | "
            f"ECE={r['ece_10_bins']:.4f} | PR-AUC={r['pr_auc']:.4f} | "
            f"ROC-AUC={r['roc_auc']:.4f} | MeanProb={r['mean_pred_prob']:.4f}"
        )

    fig_cal_cmp = args.fig_dir / "a4_calibration_comparison.png"
    plot_calibration_comparison(
        uncal_res, platt_res, iso_res, prob_val_uncal, prob_val_platt, prob_val_iso, fig_cal_cmp
    )

    # 3. Permutation Feature Importance on deterministic 100k Validation sample
    perm_rows = min(PERM_VAL_SAMPLE, len(y_val))
    print(f"Computing permutation feature importance ({PERM_REPEATS} repeats on {perm_rows:,} Val rows)...")
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(y_val), size=perm_rows, replace=False)
    X_perm = X_val[sample_idx]
    y_perm = y_val[sample_idx]
    del X_val, y_val
    gc.collect()

    t0 = time.perf_counter()
    perm = permutation_importance(
        model,
        X_perm,
        y_perm,
        scoring="average_precision",
        n_repeats=PERM_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    t_perm = time.perf_counter() - t0
    print(f"Permutation importance completed in {t_perm:.2f}s.")

    imp_rows: list[dict[str, Any]] = []
    for feat, mean_v, std_v in zip(feature_cols, perm.importances_mean, perm.importances_std):
        imp_rows.append(
            {
                "feature": feat,
                "importance_mean": round(float(mean_v), 6),
                "importance_std": round(float(std_v), 6),
            }
        )
    imp_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    fig_imp = args.fig_dir / "a4_feature_importance.png"
    plot_feature_importance(imp_rows, fig_imp)

    # 4. Save enhancements_summary.json
    payload = {
        "random_state": RANDOM_STATE,
        "test_split_touched": False,
        "calibration_fit_slice": {
            "source": "train_tail_chronological",
            "rows": cal_rows,
            "date_min": cal_date_min,
            "date_max": cal_date_max,
            "delay_rate": round(float(y_cal.mean()), 6),
        },
        "calibration_results_val": [uncal_res, platt_res, iso_res],
        "permutation_importance": {
            "val_sample_rows": perm_rows,
            "n_repeats": PERM_REPEATS,
            "scoring": "average_precision",
            "runtime_sec": round(float(t_perm), 2),
            "features": imp_rows,
        },
        "figures": {
            "calibration_comparison": str(fig_cal_cmp),
            "feature_importance": str(fig_imp),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved enhancements JSON : {args.output_json}")
    print(f"Saved 2 figures         : {fig_cal_cmp.name}, {fig_imp.name}")
    print("Top 5 features by PR-AUC drop:")
    for rank, r in enumerate(imp_rows[:5], start=1):
        print(f"  {rank}. {r['feature']:20s} : {r['importance_mean']:.4f} ± {r['importance_std']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared classification evaluation, plotting, and slice error-analysis utilities.

Supports the Assignment 4 modeling contract:
- Binary target: IsDelayed = (ArrDelay >= 15)
- Temporal split: Train = Jan-Aug 2025, Val = Sep-Oct 2025, Test = Nov-Dec 2025
- Reproducibility seed: random_state = 42
"""

from __future__ import annotations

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

TARGET_COLUMN = "IsDelayed"
DELAY_THRESHOLD_MINUTES = 15.0
RANDOM_STATE = 42
FEATURE_COLUMNS: tuple[str, ...] = (
    "Distance",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "is_weekend",
    "month_sin",
    "month_cos",
    "dep_hour",
    "crs_dep_sin",
    "crs_dep_cos",
    "crs_arr_sin",
    "crs_arr_cos",
    "origin_te",
    "dest_te",
    "airline_te",
    "airline_origin_te",
)

_AIRLINE_ALIASES = ("airline", "Reporting_Airline", "OP_UNIQUE_CARRIER")
_DEP_HOUR_ALIASES = ("dep_hour", "DEP_HOUR")
_CRS_DEP_ALIASES = ("CRSDepTime", "CRS_DEP_TIME")
_VOLUME_CATEGORY_CANDIDATES = (
    "Origin",
    "ORIGIN",
    "Reporting_Airline",
    "OP_UNIQUE_CARRIER",
    "Dest",
    "DEST",
)


def _validate_inputs(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce binary targets and predicted probabilities to 1D arrays."""
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()

    if y_true_arr.size == 0 or y_prob_arr.size == 0:
        raise ValueError("y_true and y_prob must be non-empty.")
    if y_true_arr.shape[0] != y_prob_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {y_true_arr.shape[0]} samples, "
            f"y_prob has {y_prob_arr.shape[0]}."
        )
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}.")

    return y_true_arr, y_prob_arr


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute probabilistic and thresholded binary classification metrics.

    Handles single-class edge cases safely by returning ``np.nan`` for ``roc_auc``
    (and for ``pr_auc`` when no positive samples exist in ``y_true``).
    """
    y_true_arr, y_prob_arr = _validate_inputs(y_true, y_prob, threshold=threshold)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    has_two_classes = np.unique(y_true_arr).size >= 2
    has_positives = int(np.sum(y_true_arr == 1)) > 0

    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if has_positives
        else float("nan")
    )
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if has_two_classes
        else float("nan")
    )
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    precision_delayed = float(
        precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)
    )
    recall_delayed = float(
        recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)
    )
    f1_delayed = float(
        f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)
    )

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "precision_delayed": precision_delayed,
        "recall_delayed": recall_delayed,
        "f1_delayed": f1_delayed,
        "threshold": float(threshold),
        "positive_rate_true": float(np.mean(y_true_arr == 1)),
        "positive_rate_pred": float(np.mean(y_pred_arr == 1)),
        "n_samples": int(y_true_arr.shape[0]),
    }


def threshold_sweep_table(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    thresholds: Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics and confusion counts across thresholds."""
    y_true_arr, y_prob_arr = _validate_inputs(y_true, y_prob)
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    rows: list[dict[str, float | int]] = []
    for raw_t in thresholds:
        t = float(raw_t)
        metrics = compute_classification_metrics(y_true_arr, y_prob_arr, threshold=t)
        y_pred_arr = (y_prob_arr >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true_arr, y_pred_arr, labels=[0, 1]
        ).ravel()

        rows.append(
            {
                "threshold": t,
                "precision_delayed": metrics["precision_delayed"],
                "recall_delayed": metrics["recall_delayed"],
                "f1_delayed": metrics["f1_delayed"],
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "predicted_positive_rate": metrics["positive_rate_pred"],
            }
        )

    return pd.DataFrame(rows)


def _finalize_figure(fig: plt.Figure, save_path: str | Path | None) -> None:
    """Save figure at 300 DPI if requested and always close to free memory."""
    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    threshold: float = 0.5,
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
) -> None:
    """Plot and optionally save a 2x2 binary confusion matrix at 300 DPI."""
    y_true_arr, y_prob_arr = _validate_inputs(y_true, y_prob, threshold=threshold)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums > 0,
    ) * 100.0

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    class_names = ["On-Time (0)", "Delayed (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=f"{title} (threshold={threshold:.2f})",
    )

    thresh_color = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_color else "#1a202c"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    _finalize_figure(fig, save_path)


def plot_pr_and_roc_curves(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    model_name: str = "Model",
    save_path: str | Path | None = None,
) -> None:
    """Plot side-by-side Precision-Recall and ROC curves and save at 300 DPI."""
    y_true_arr, y_prob_arr = _validate_inputs(y_true, y_prob)
    metrics = compute_classification_metrics(y_true_arr, y_prob_arr)
    prevalence = float(metrics["positive_rate_true"])

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Left panel: Precision-Recall Curve
    if int(np.sum(y_true_arr == 1)) > 0:
        precision_vals, recall_vals, _ = precision_recall_curve(
            y_true_arr, y_prob_arr
        )
        ax_pr.plot(
            recall_vals,
            precision_vals,
            color="#1f77b4",
            linewidth=2.0,
            label=f"PR-AUC = {metrics['pr_auc']:.4f}",
        )
    else:
        ax_pr.text(
            0.5,
            0.5,
            "PR curve undefined\n(no positive samples)",
            ha="center",
            va="center",
            fontsize=10,
        )

    ax_pr.axhline(
        prevalence,
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label=f"Baseline Prevalence ({prevalence:.3f})",
    )
    ax_pr.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.05),
        xlabel="Recall (Delayed Class)",
        ylabel="Precision (Delayed Class)",
        title=f"{model_name} — Precision-Recall Curve",
    )
    ax_pr.grid(True, linestyle=":", alpha=0.6)
    ax_pr.legend(loc="best", frameon=True)

    # Right panel: ROC Curve
    if np.unique(y_true_arr).size >= 2:
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
        ax_roc.plot(
            fpr,
            tpr,
            color="#2ca02c",
            linewidth=2.0,
            label=f"ROC-AUC = {metrics['roc_auc']:.4f}",
        )
    else:
        ax_roc.text(
            0.5,
            0.5,
            "ROC curve undefined\n(single class in y_true)",
            ha="center",
            va="center",
            fontsize=10,
        )

    ax_roc.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.3,
        label="Chance (AUC = 0.5000)",
    )
    ax_roc.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.05),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"{model_name} — ROC Curve",
    )
    ax_roc.grid(True, linestyle=":", alpha=0.6)
    ax_roc.legend(loc="lower right", frameon=True)

    _finalize_figure(fig, save_path)


def _bucket_volume_tiers(
    series: pd.Series, volume_bins: int | Sequence[float] | None
) -> pd.Series:
    """Bucket category counts into Low, Medium, High volume tiers."""
    counts = series.map(series.value_counts(dropna=False)).astype(float)
    tier_labels = ["Low", "Medium", "High"]

    if isinstance(volume_bins, Sequence) and not isinstance(volume_bins, (str, bytes)):
        bin_edges = list(volume_bins)
        labels = tier_labels if len(bin_edges) == 4 else None
        return pd.cut(counts, bins=bin_edges, labels=labels, include_lowest=True)

    n_bins = int(volume_bins) if isinstance(volume_bins, int) else 3
    labels = tier_labels if n_bins == 3 else [f"Tier_{i + 1}" for i in range(n_bins)]

    if counts.nunique(dropna=True) < n_bins:
        return pd.qcut(
            counts.rank(method="first"), q=n_bins, labels=labels
        )

    try:
        return pd.qcut(counts, q=n_bins, labels=labels)
    except ValueError:
        return pd.qcut(counts.rank(method="first"), q=n_bins, labels=labels)


def _resolve_slice_series(
    df: pd.DataFrame,
    slice_col: str,
    volume_bins: int | Sequence[float] | None,
) -> pd.Series:
    """Resolve airline, dep_hour, volume_tier, or arbitrary column into slice labels."""
    if slice_col == "volume_tier":
        if "volume_tier" in df.columns and volume_bins is None:
            return df["volume_tier"]
        cat_col = next(
            (c for c in _VOLUME_CATEGORY_CANDIDATES if c in df.columns),
            None,
        )
        if cat_col is None:
            non_numeric = df.select_dtypes(
                include=["object", "string", "category"]
            ).columns
            if len(non_numeric) == 0:
                raise ValueError(
                    "Cannot derive 'volume_tier': no categorical column found in df."
                )
            cat_col = str(non_numeric[0])
        return _bucket_volume_tiers(df[cat_col], volume_bins=volume_bins)

    if slice_col in df.columns:
        base_series = df[slice_col]
    elif slice_col == "airline":
        matched = next((c for c in _AIRLINE_ALIASES if c in df.columns), None)
        if matched is None:
            raise KeyError(
                f"No airline column found in df (checked {_AIRLINE_ALIASES})."
            )
        base_series = df[matched]
    elif slice_col == "dep_hour":
        matched = next((c for c in _DEP_HOUR_ALIASES if c in df.columns), None)
        if matched is not None:
            base_series = df[matched]
        else:
            crs_col = next((c for c in _CRS_DEP_ALIASES if c in df.columns), None)
            if crs_col is None:
                raise KeyError(
                    "No 'dep_hour' or 'CRSDepTime'/'CRS_DEP_TIME' column found in df."
                )
            dep_num = pd.to_numeric(df[crs_col], errors="coerce")
            base_series = (dep_num // 100).astype("Int64") % 24
    else:
        raise KeyError(f"Column '{slice_col}' not found in DataFrame.")

    if volume_bins is not None:
        return _bucket_volume_tiers(base_series, volume_bins=volume_bins)
    return base_series


def slice_error_analysis(
    df: pd.DataFrame,
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    slice_col: str,
    threshold: float = 0.5,
    volume_bins: int | Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute per-slice classification metrics and error rates.

    Supports slicing by ``airline`` (``Reporting_Airline`` / ``OP_UNIQUE_CARRIER``),
    ``dep_hour``, ``volume_tier`` (automatic Low/Medium/High bucketing), or any
    existing DataFrame column.
    """
    y_true_arr, y_prob_arr = _validate_inputs(y_true, y_prob, threshold=threshold)
    if len(df) != y_true_arr.shape[0]:
        raise ValueError(
            f"DataFrame length ({len(df)}) does not match y_true ({y_true_arr.shape[0]})."
        )

    slice_series = _resolve_slice_series(
        df, slice_col=slice_col, volume_bins=volume_bins
    )
    slice_series = slice_series.reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    # Preserve Categorical order (e.g., Low -> Medium -> High) when applicable.
    if isinstance(slice_series.dtype, pd.CategoricalDtype):
        unique_slices = [
            cat for cat in slice_series.cat.categories if (slice_series == cat).any()
        ]
    else:
        unique_slices = sorted(
            slice_series.dropna().unique().tolist(),
            key=lambda x: (
                (0, float(x))
                if isinstance(x, (int, float, np.integer, np.floating))
                else (1, str(x))
            ),
        )

    for slice_val in unique_slices:
        mask = (slice_series == slice_val).to_numpy()
        y_t_slice = y_true_arr[mask]
        y_p_slice = y_prob_arr[mask]
        y_pred_slice = (y_p_slice >= threshold).astype(int)

        metrics = compute_classification_metrics(
            y_t_slice, y_p_slice, threshold=threshold
        )
        tn, fp, fn, tp = confusion_matrix(
            y_t_slice, y_pred_slice, labels=[0, 1]
        ).ravel()

        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan")

        rows.append(
            {
                "slice": slice_val,
                "n_samples": metrics["n_samples"],
                "delay_rate": metrics["positive_rate_true"],
                "pr_auc": metrics["pr_auc"],
                "brier_score": metrics["brier_score"],
                "precision_delayed": metrics["precision_delayed"],
                "recall_delayed": metrics["recall_delayed"],
                "f1_delayed": metrics["f1_delayed"],
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
            }
        )

    result_df = pd.DataFrame(rows)
    if (
        not result_df.empty
        and not isinstance(slice_series.dtype, pd.CategoricalDtype)
        and slice_col not in ("dep_hour", "DEP_HOUR")
    ):
        result_df = result_df.sort_values(
            by=["n_samples", "slice"], ascending=[False, True]
        ).reset_index(drop=True)
    return result_df

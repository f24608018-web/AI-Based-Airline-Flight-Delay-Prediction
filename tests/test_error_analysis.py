"""Automated pytest suite for Module 4 (src/error_analysis.py).

Covers:
    - Output & visual artifact existence and minimum file-size checks
    - Confusion matrix integrity (TN + FP + FN + TP == 1,159,898 for both thresholds)
    - Slice completeness & row-count conservation (14 airlines, 24 hours, 3 volume tiers)
    - Slice metric sanity (Recall, Precision, FNR, FPR in [0.0, 1.0], zero NaNs)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "reports" / "figures"
SUMMARY_JSON = REPO_ROOT / "reports" / "error_analysis_summary.json"
MODELING_REPORT = REPO_ROOT / "reports" / "modeling_results.md"

EXPECTED_VAL_ROWS = 1_159_898
EXPECTED_DELAYED_ROWS = 215_110
EXPECTED_ONTIME_ROWS = 944_788

EXPECTED_FIGURES = [
    "a4_confusion_matrices.png",
    "a4_pr_roc_curves.png",
    "a4_calibration_curve.png",
    "a4_error_by_hour_airline.png",
]


def _load_summary() -> dict:
    assert SUMMARY_JSON.is_file(), f"Missing {SUMMARY_JSON}"
    return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Output & Visual Artifact Tests
# ---------------------------------------------------------------------------


def test_output_artifacts_and_figures_exist_and_nonempty() -> None:
    """All 4 PNG figures (>10 KB each), summary JSON, and modeling results report must exist."""
    assert SUMMARY_JSON.is_file(), "Missing reports/error_analysis_summary.json"
    assert MODELING_REPORT.is_file(), "Missing reports/modeling_results.md"
    assert MODELING_REPORT.stat().st_size > 1_000, "modeling_results.md appears unexpectedly small"

    for fname in EXPECTED_FIGURES:
        fpath = FIG_DIR / fname
        assert fpath.is_file(), f"Missing diagnostic figure: {fpath}"
        size_bytes = fpath.stat().st_size
        assert size_bytes > 10_000, f"Figure {fname} is too small ({size_bytes} bytes)"


# ---------------------------------------------------------------------------
# 2. Confusion Matrix Integrity Test
# ---------------------------------------------------------------------------


def test_confusion_matrix_integrity_for_both_thresholds() -> None:
    """TN + FP + FN + TP must equal 1,159,898 and match exact Delayed (215,110) and On-Time (944,788) counts."""
    summary = _load_summary()
    assert summary["test_split_touched"] is False
    assert summary["val_rows"] == EXPECTED_VAL_ROWS
    assert summary["val_delayed_rows"] == EXPECTED_DELAYED_ROWS
    assert summary["val_ontime_rows"] == EXPECTED_ONTIME_ROWS

    for key in ("default_050", "optimal_f1"):
        cm = summary["confusion_matrices"][key]
        tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
        assert tn + fp + fn + tp == EXPECTED_VAL_ROWS
        assert cm["total"] == EXPECTED_VAL_ROWS
        assert tp + fn == EXPECTED_DELAYED_ROWS, f"Delayed total mismatch for {key}"
        assert tn + fp == EXPECTED_ONTIME_ROWS, f"On-Time total mismatch for {key}"


# ---------------------------------------------------------------------------
# 3. Slice Completeness & Conservation Tests
# ---------------------------------------------------------------------------


def test_airline_hour_and_volume_tier_slice_conservation() -> None:
    """Airlines (14), departure hours (0-23), and origin volume tiers (3) must each sum to 1,159,898."""
    summary = _load_summary()

    # Airlines: 14 distinct carriers
    airlines = summary["by_airline"]
    assert len(airlines) == 14
    assert len({r["airline"] for r in airlines}) == 14
    assert sum(r["count"] for r in airlines) == EXPECTED_VAL_ROWS
    assert sum(r["delayed_count"] for r in airlines) == EXPECTED_DELAYED_ROWS

    # Departure hours: 0 through 23
    hours = summary["by_hour"]
    assert len(hours) == 24
    assert [r["dep_hour"] for r in hours] == list(range(24))
    assert sum(r["count"] for r in hours) == EXPECTED_VAL_ROWS
    assert sum(r["delayed_count"] for r in hours) == EXPECTED_DELAYED_ROWS

    # Origin volume tiers: 3 mutually exclusive tiers
    tiers = summary["by_origin_volume_tier"]
    assert len(tiers) == 3
    assert sum(r["count"] for r in tiers) == EXPECTED_VAL_ROWS
    assert sum(r["delayed_count"] for r in tiers) == EXPECTED_DELAYED_ROWS

    # Failure examples present
    assert len(summary["failure_examples"]["high_confidence_false_negatives"]) == 5
    assert len(summary["failure_examples"]["high_confidence_false_positives"]) == 5


# ---------------------------------------------------------------------------
# 4. Metrics Sanity Test
# ---------------------------------------------------------------------------


def test_slice_metrics_bounds_and_no_nans() -> None:
    """All slice Recall, Precision, FNR, FPR, F1, and PR-AUC values must be finite and in [0.0, 1.0]."""
    summary = _load_summary()
    all_slices = (
        summary["by_airline"]
        + summary["by_hour"]
        + summary["by_origin_volume_tier"]
    )
    metric_keys = ("actual_delay_rate", "recall", "precision", "fnr", "fpr", "f1")

    for row in all_slices:
        for k in metric_keys:
            val = row[k]
            assert val is not None and not math.isnan(val), f"NaN/None in {k} for {row}"
            assert 0.0 <= val <= 1.0, f"Out-of-bounds {k}={val} for {row}"
        if row["pr_auc"] is not None:
            assert not math.isnan(row["pr_auc"])
            assert 0.0 <= row["pr_auc"] <= 1.0
        # Recall + FNR == 1.0 whenever delayed_count > 0
        if row["delayed_count"] > 0:
            assert math.isclose(row["recall"] + row["fnr"], 1.0, abs_tol=1e-4)

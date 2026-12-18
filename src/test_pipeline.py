"""Unit test suite for the Assignment 4 flight delay prediction pipeline.

Covers:
1. Zero post-departure leakage and exact 16-feature contract enforcement.
2. ArrDelay >= 15 boundary classification accuracy.
3. 2400 -> 0000 time wrap and cyclical sin/cos encoding equivalence.
4. metrics_utils.py classification, threshold sweep, slicing, and plotting validity.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_models import (
    _build_base_sample_features,
    prepare_sample_splits,
)
from src.metrics_utils import (
    DELAY_THRESHOLD_MINUTES,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_pr_and_roc_curves,
    slice_error_analysis,
    threshold_sweep_table,
)

EXPECTED_16_FEATURES: tuple[str, ...] = (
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

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "ArrDelay",
        "ArrDelayMinutes",
        "ArrDel15",
        "DepDelay",
        "DepDelayMinutes",
        "DepDel15",
        "ActualElapsedTime",
        "AirTime",
        "TaxiOut",
        "TaxiIn",
        "WheelsOff",
        "WheelsOn",
        "ArrTime",
        "DepTime",
        "Cancelled",
        "CancellationCode",
        "Diverted",
        "CarrierDelay",
        "WeatherDelay",
        "NASDelay",
        "SecurityDelay",
        "LateAircraftDelay",
        "IsDelayed",
        # Uppercase sample aliases
        "ARR_DELAY",
        "DEP_DELAY",
        "CANCELLED",
        "DIVERTED",
    }
)


# ---------------------------------------------------------------------------
# 1. Zero Post-Departure Leakage & Feature Contract Tests
# ---------------------------------------------------------------------------


def test_feature_contract_exact_16_features() -> None:
    """Verify FEATURE_COLUMNS matches the exact 16 contracted feature names."""
    assert len(FEATURE_COLUMNS) == 16
    assert tuple(FEATURE_COLUMNS) == EXPECTED_16_FEATURES
    assert len(set(FEATURE_COLUMNS)) == 16
    assert TARGET_COLUMN == "IsDelayed"
    assert DELAY_THRESHOLD_MINUTES == 15.0
    assert RANDOM_STATE == 42


def test_zero_post_departure_leakage_in_feature_columns() -> None:
    """Ensure no forbidden post-departure or target-leaking columns appear."""
    feature_set = set(FEATURE_COLUMNS)
    overlap = feature_set.intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    assert not overlap, f"Leaking columns detected in FEATURE_COLUMNS: {sorted(overlap)}"

    # Also check case-insensitive match against forbidden columns
    lower_features = {c.lower() for c in FEATURE_COLUMNS}
    lower_forbidden = {c.lower() for c in FORBIDDEN_LEAKAGE_COLUMNS}
    assert not lower_features.intersection(lower_forbidden)


def test_sample_splits_emit_only_contract_features() -> None:
    """Verify prepare_sample_splits outputs exact 16 contract features without leakage."""
    X_train, y_train, X_val, y_val = prepare_sample_splits()
    assert tuple(X_train.columns) == EXPECTED_16_FEATURES
    assert tuple(X_val.columns) == EXPECTED_16_FEATURES
    assert not set(X_train.columns).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    assert len(X_train) == len(y_train) > 0
    assert len(X_val) == len(y_val) > 0


# ---------------------------------------------------------------------------
# 2. ArrDelay == 15 Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arr_delay", "expected_label"),
    [
        (-10.0, 0),
        (0.0, 0),
        (14.0, 0),
        (14.99, 0),
        (15.0, 1),
        (15.01, 1),
        (60.0, 1),
    ],
)
def test_arr_delay_boundary_direct(arr_delay: float, expected_label: int) -> None:
    """Verify IsDelayed = (ArrDelay >= 15) handles exact boundary values accurately."""
    series = pd.Series([arr_delay], dtype=float)
    actual = int((series >= DELAY_THRESHOLD_MINUTES).astype(int).iloc[0])
    assert actual == expected_label


def test_arr_delay_boundary_via_prepare_sample_splits(tmp_path: Path) -> None:
    """Verify prepare_sample_splits enforces ArrDelay >= 15 and drops null ArrDelay."""
    boundary_rows = pd.DataFrame(
        {
            "FlightDate": [
                "2025-01-01",
                "2025-01-02",
                "2025-01-03",
                "2025-01-04",
                "2025-01-05",
                "2025-01-06",
                "2025-01-07",
                "2025-01-08",
                "2025-01-09",
                "2025-01-10",
            ],
            "Month": [1] * 10,
            "Reporting_Airline": ["DL", "AA", "UA", "WN", "DL", "AA", "UA", "WN", "DL", "AA"],
            "Origin": ["ATL", "DFW", "ORD", "DEN", "ATL", "DFW", "ORD", "DEN", "ATL", "DFW"],
            "Dest": ["ORD", "LAX", "DEN", "LAX", "JFK", "ORD", "LAX", "ATL", "DFW", "JFK"],
            "CRSDepTime": [600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500],
            "ArrDelay": [-10.0, 0.0, 14.0, 14.99, 15.0, 15.01, 60.0, 14.99, 15.0, np.nan],
            "Distance": [600.0] * 10,
        }
    )
    csv_path = tmp_path / "boundary_flights.csv"
    boundary_rows.to_csv(csv_path, index=False)

    X_train, y_train, X_val, y_val = prepare_sample_splits(csv_path)
    combined_labels = pd.concat([y_train, y_val], ignore_index=True).tolist()
    # 10 rows minus 1 NaN ArrDelay = 9 valid rows, in chronological order
    assert len(combined_labels) == 9
    assert combined_labels == [0, 0, 0, 0, 1, 1, 1, 0, 1]
    assert len(X_train) + len(X_val) == 9


# ---------------------------------------------------------------------------
# 3. 2400 -> 0000 Time Wrap & Cyclical Encoding Tests
# ---------------------------------------------------------------------------


def test_time_wrap_2400_to_0000_baseline_features() -> None:
    """Verify CRSDepTime/CRSArrTime == 2400 wraps cleanly to hour 0 and matches 0000."""
    df = pd.DataFrame(
        {
            "FlightDate": ["2025-03-15", "2025-03-15", "2025-03-15"],
            "Month": [3, 3, 3],
            "Reporting_Airline": ["DL", "DL", "DL"],
            "Origin": ["ATL", "ATL", "ATL"],
            "Dest": ["JFK", "JFK", "JFK"],
            "CRSDepTime": [0, 2400, 2359],
            "CRSArrTime": [0, 2400, 2400],
            "Distance": [760.0, 760.0, 760.0],
        }
    )
    engineered = _build_base_sample_features(df)

    # 2400 must wrap to hour 0, never 24
    assert int(engineered.loc[0, "dep_hour"]) == 0
    assert int(engineered.loc[1, "dep_hour"]) == 0
    assert int(engineered.loc[2, "dep_hour"]) == 23
    assert engineered["dep_hour"].between(0, 23).all()

    # Cyclical sin/cos encodings at 2400 must match 0000 within numerical tolerance
    assert np.allclose(
        engineered.loc[0, ["crs_dep_sin", "crs_dep_cos"]].to_numpy(dtype=float),
        engineered.loc[1, ["crs_dep_sin", "crs_dep_cos"]].to_numpy(dtype=float),
        atol=1e-12,
    )
    assert np.allclose(
        engineered.loc[0, ["crs_arr_sin", "crs_arr_cos"]].to_numpy(dtype=float),
        engineered.loc[1, ["crs_arr_sin", "crs_arr_cos"]].to_numpy(dtype=float),
        atol=1e-12,
    )


def test_time_wrap_2400_in_metrics_utils_slice_analysis() -> None:
    """Verify metrics_utils.slice_error_analysis wraps CRSDepTime 2400 to dep_hour 0."""
    df = pd.DataFrame(
        {
            "CRSDepTime": [0, 2400, 2400, 1200],
            "Reporting_Airline": ["DL", "AA", "UA", "WN"],
        }
    )
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.2, 0.8, 0.3, 0.7])

    hourly = slice_error_analysis(df, y_true, y_prob, slice_col="dep_hour")
    assert 24 not in set(hourly["slice"].tolist())
    assert set(hourly["slice"].tolist()) == {0, 12}
    hour_zero_n = int(hourly.loc[hourly["slice"] == 0, "n_samples"].iloc[0])
    assert hour_zero_n == 3


# ---------------------------------------------------------------------------
# 4. metrics_utils.py Output Validity Tests
# ---------------------------------------------------------------------------


def test_compute_classification_metrics_known_values_and_bounds() -> None:
    """Verify exact values and [0, 1] bounds on a known binary array."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])
    # At threshold=0.5: y_pred = [0, 1, 0, 1] -> TP=1, FP=1, TN=1, FN=1
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)

    expected_keys = {
        "pr_auc",
        "roc_auc",
        "brier_score",
        "precision_delayed",
        "recall_delayed",
        "f1_delayed",
        "threshold",
        "positive_rate_true",
        "positive_rate_pred",
        "n_samples",
    }
    assert set(m.keys()) == expected_keys
    assert m["n_samples"] == 4
    assert m["threshold"] == 0.5
    assert math.isclose(m["precision_delayed"], 0.5, rel_tol=1e-9)
    assert math.isclose(m["recall_delayed"], 0.5, rel_tol=1e-9)
    assert math.isclose(m["f1_delayed"], 0.5, rel_tol=1e-9)
    assert math.isclose(m["positive_rate_true"], 0.5, rel_tol=1e-9)
    assert math.isclose(m["positive_rate_pred"], 0.5, rel_tol=1e-9)
    # Brier = mean([(0.1-0)^2, (0.6-0)^2, (0.4-1)^2, (0.9-1)^2]) = (0.01+0.36+0.36+0.01)/4 = 0.185
    assert math.isclose(m["brier_score"], 0.185, rel_tol=1e-9)
    assert math.isclose(m["roc_auc"], 0.75, rel_tol=1e-9)

    for key in (
        "pr_auc",
        "roc_auc",
        "brier_score",
        "precision_delayed",
        "recall_delayed",
        "f1_delayed",
        "positive_rate_true",
        "positive_rate_pred",
    ):
        assert 0.0 <= m[key] <= 1.0


def test_compute_classification_metrics_single_class_edge_cases() -> None:
    """Verify roc_auc returns np.nan cleanly when y_true contains a single class."""
    probs = np.array([0.1, 0.4, 0.7, 0.9])
    all_neg = compute_classification_metrics(np.zeros(4, dtype=int), probs)
    all_pos = compute_classification_metrics(np.ones(4, dtype=int), probs)

    assert math.isnan(all_neg["roc_auc"])
    assert math.isnan(all_neg["pr_auc"])
    assert 0.0 <= all_neg["brier_score"] <= 1.0

    assert math.isnan(all_pos["roc_auc"])
    assert 0.0 <= all_pos["pr_auc"] <= 1.0
    assert 0.0 <= all_pos["brier_score"] <= 1.0


def test_threshold_sweep_table_validity() -> None:
    """Verify threshold_sweep_table schema, bounds, monotonicity, and confusion totals."""
    y_true = np.array([0, 0, 0, 1, 0, 1, 1, 0, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

    sweep = threshold_sweep_table(y_true, y_prob)
    expected_cols = [
        "threshold",
        "precision_delayed",
        "recall_delayed",
        "f1_delayed",
        "tp",
        "fp",
        "tn",
        "fn",
        "predicted_positive_rate",
    ]
    assert list(sweep.columns) == expected_cols
    assert len(sweep) == 17  # 0.10 to 0.90 step 0.05

    # Every row's confusion counts must sum to len(y_true)
    row_totals = sweep["tp"] + sweep["fp"] + sweep["tn"] + sweep["fn"]
    assert (row_totals == len(y_true)).all()

    # Predicted positive rate and recall are non-increasing as threshold increases
    assert sweep["predicted_positive_rate"].is_monotonic_decreasing
    assert sweep["recall_delayed"].is_monotonic_decreasing
    assert sweep["predicted_positive_rate"].between(0.0, 1.0).all()
    assert sweep["precision_delayed"].between(0.0, 1.0).all()
    assert sweep["f1_delayed"].between(0.0, 1.0).all()


def test_slice_error_analysis_airline_hour_and_volume_tier() -> None:
    """Verify slice_error_analysis across airline, dep_hour, and volume_tier slices."""
    df = pd.DataFrame(
        {
            "Reporting_Airline": ["DL", "DL", "DL", "DL", "AA", "AA", "UA", "UA", "B6"],
            "Origin": ["ATL", "ATL", "ATL", "ATL", "DFW", "DFW", "ORD", "ORD", "JFK"],
            "dep_hour": [6, 6, 14, 14, 14, 18, 18, 20, 20],
        }
    )
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.4, 0.9, 0.6, 0.3, 0.85])

    expected_cols = [
        "slice",
        "n_samples",
        "delay_rate",
        "pr_auc",
        "brier_score",
        "precision_delayed",
        "recall_delayed",
        "f1_delayed",
        "false_positive_rate",
        "false_negative_rate",
    ]

    for slice_col in ("airline", "dep_hour", "volume_tier"):
        res = slice_error_analysis(df, y_true, y_prob, slice_col=slice_col, threshold=0.5)
        assert list(res.columns) == expected_cols
        assert not res.empty
        assert int(res["n_samples"].sum()) == len(df)
        assert res["delay_rate"].between(0.0, 1.0).all()
        assert res["brier_score"].between(0.0, 1.0).all()


def test_plotting_helpers_save_non_empty_pngs(tmp_path: Path) -> None:
    """Verify confusion matrix and PR/ROC curve helpers export valid PNG files."""
    y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.3, 0.8, 0.45, 0.7, 0.9, 0.2, 0.6])

    cm_path = tmp_path / "cm_test.png"
    pr_roc_path = tmp_path / "pr_roc_test.png"

    plot_confusion_matrix(y_true, y_prob, threshold=0.5, save_path=cm_path)
    plot_pr_and_roc_curves(y_true, y_prob, model_name="UnitTestModel", save_path=pr_roc_path)

    png_magic = b"\x89PNG\r\n\x1a\n"
    for path in (cm_path, pr_roc_path):
        assert path.is_file()
        data = path.read_bytes()
        assert len(data) > 0
        assert data.startswith(png_magic)

"""Automated test suite for Module 2 (src/preprocess.py).

Covers Smoke, Unit, Data Validation, Leakage, Integration, Determinism, and
Regression checks against both synthetic fixtures and the full 2025 BTS splits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import preprocess  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SUMMARY_JSON_PATH = REPO_ROOT / "reports" / "preprocess_summary.json"

TWELVE_FORBIDDEN_LEAKAGE_COLS = {
    "DepTime",
    "DepDelay",
    "ArrTime",
    "ArrDelay",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
}


# ---------------------------------------------------------------------------
# 1. Smoke Test
# ---------------------------------------------------------------------------
def test_cli_sample_smoke_end_to_end(tmp_path: Path) -> None:
    """CLI runs cleanly end-to-end with --sample and writes all artifacts."""
    out_dir = tmp_path / "processed"
    summary_path = tmp_path / "preprocess_summary.json"

    exit_code = preprocess.main(
        [
            "--sample",
            "--output-dir",
            str(out_dir),
            "--summary-json",
            str(summary_path),
        ]
    )
    assert exit_code == 0

    for fname in ("train.parquet", "val.parquet", "test.parquet", "encoders.joblib"):
        assert (out_dir / fname).is_file(), f"Missing artifact: {fname}"
    assert summary_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "sample"
    assert summary["raw_rows"] == 30
    assert summary["cancelled_excluded"] == 2
    assert summary["diverted_excluded"] == 1
    assert summary["exact_full_row_duplicates_dropped_on_completed"] == 1
    assert summary["completed_rows_after_dedup"] == 26

    enc = joblib.load(out_dir / "encoders.joblib")
    assert enc["feature_columns"] == preprocess.FEATURE_COLUMNS
    assert enc["target_column"] == preprocess.TARGET_COLUMN


# ---------------------------------------------------------------------------
# 2. Unit Tests
# ---------------------------------------------------------------------------
def test_midnight_2400_wrap_maps_to_hour_0_minute_0() -> None:
    """Valid BTS midnight 2400 maps cleanly to hour 0, minute 0."""
    mins = preprocess.hhmm_to_minutes(pd.Series([0, 1, 630, 2359, 2400]))
    assert mins.tolist() == [0, 1, 390, 1439, 0]

    df = pd.DataFrame(
        {
            "FlightDate": ["2025-01-01", "2025-01-01"],
            "Reporting_Airline": ["AA", "DL"],
            "Origin": ["JFK", "ATL"],
            "Dest": ["LAX", "ORD"],
            "CRSDepTime": [2400, 0],
            "CRSArrTime": [2400, 600],
            "Distance": [2475.0, 606.0],
            "Month": [1, 1],
            "DayofMonth": [1, 1],
            "DayOfWeek": [3, 3],
        }
    )
    out = preprocess.engineer_schedule_features(df)
    assert int(out.loc[0, "dep_hour"]) == 0
    assert np.isclose(out.loc[0, "crs_dep_sin"], 0.0, atol=1e-6)
    assert np.isclose(out.loc[0, "crs_dep_cos"], 1.0, atol=1e-6)
    assert np.isclose(out.loc[0, "crs_arr_sin"], 0.0, atol=1e-6)
    assert np.isclose(out.loc[0, "crs_arr_cos"], 1.0, atol=1e-6)


def test_cyclical_features_within_unit_interval() -> None:
    """All cyclical sin/cos features remain strictly within [-1.0, 1.0]."""
    times = [0, 1, 345, 600, 1200, 1759, 2359, 2400]
    months = [1, 2, 4, 6, 7, 9, 11, 12]
    df = pd.DataFrame(
        {
            "FlightDate": [f"2025-{m:02d}-15" for m in months],
            "Reporting_Airline": ["AA"] * len(times),
            "Origin": ["ORD"] * len(times),
            "Dest": ["LAX"] * len(times),
            "CRSDepTime": times,
            "CRSArrTime": list(reversed(times)),
            "Distance": [1000.0] * len(times),
            "Month": months,
            "DayofMonth": [15] * len(times),
            "DayOfWeek": [1, 2, 3, 4, 5, 6, 7, 1],
        }
    )
    out = preprocess.engineer_schedule_features(df)
    cyclical_cols = [
        "crs_dep_sin",
        "crs_dep_cos",
        "crs_arr_sin",
        "crs_arr_cos",
        "month_sin",
        "month_cos",
    ]
    for col in cyclical_cols:
        assert (out[col] >= -1.0).all() and (out[col] <= 1.0).all(), f"{col} out of [-1, 1]"
        assert out[col].isna().sum() == 0


def test_target_delay_boundary_15_minutes() -> None:
    """Official DOT boundary: 14.9 -> 0, 15.0 -> 1, 15.1 -> 1."""
    delays = pd.Series([-15.0, 0.0, 14.9, 15.0, 15.1, 120.0])
    labels = (delays >= preprocess.DELAY_THRESHOLD_MINUTES).astype("int8").tolist()
    assert labels == [0, 0, 0, 1, 1, 1]


def test_is_weekend_flag_only_for_saturday_and_sunday() -> None:
    """is_weekend is 1 strictly for DayOfWeek in {6, 7} and 0 for 1..5."""
    df = pd.DataFrame(
        {
            "FlightDate": [f"2025-01-0{d}" for d in range(1, 8)],
            "Reporting_Airline": ["DL"] * 7,
            "Origin": ["ATL"] * 7,
            "Dest": ["ORD"] * 7,
            "CRSDepTime": [800] * 7,
            "CRSArrTime": [1000] * 7,
            "Distance": [606.0] * 7,
            "Month": [1] * 7,
            "DayofMonth": list(range(1, 8)),
            "DayOfWeek": [1, 2, 3, 4, 5, 6, 7],
        }
    )
    out = preprocess.engineer_schedule_features(df)
    assert out["is_weekend"].tolist() == [0, 0, 0, 0, 0, 1, 1]


# ---------------------------------------------------------------------------
# 3. Data Validation & Leakage Tests
# ---------------------------------------------------------------------------
def test_no_forbidden_leakage_or_constant_year_in_features(tmp_path: Path) -> None:
    """Zero forbidden leakage columns or constant Year appear in model features X."""
    forbidden = TWELVE_FORBIDDEN_LEAKAGE_COLS | {"ArrDel15", "Year"}
    assert set(preprocess.FEATURE_COLUMNS).isdisjoint(forbidden)

    out_dir = tmp_path / "processed"
    summary_path = tmp_path / "summary.json"
    preprocess.main(["--sample", "--output-dir", str(out_dir), "--summary-json", str(summary_path)])

    for split in ("train", "val", "test"):
        df_split = pd.read_parquet(out_dir / f"{split}.parquet")
        assert set(df_split.columns).isdisjoint(forbidden), f"Leakage in {split}.parquet"


def test_exact_duplicates_dropped_composite_key_retained(tmp_path: Path) -> None:
    """Exact full-row duplicates are dropped; legitimate composite-key duplicates are retained."""
    csv_path = tmp_path / "dup_test.csv"
    rows = [
        # Row 0 (Train)
        {"FlightDate": "2025-01-10", "Reporting_Airline": "OO", "Origin": "PSC", "Dest": "SEA", "CRSDepTime": 500, "CRSArrTime": 610, "ArrDelay": -5.0, "ArrDel15": 0.0, "Cancelled": 0.0, "Diverted": 0.0, "Distance": 172.0, "Year": 2025, "Month": 1, "DayofMonth": 10, "DayOfWeek": 5},
        # Row 1: Exact full-row duplicate of Row 0 -> MUST BE DROPPED
        {"FlightDate": "2025-01-10", "Reporting_Airline": "OO", "Origin": "PSC", "Dest": "SEA", "CRSDepTime": 500, "CRSArrTime": 610, "ArrDelay": -5.0, "ArrDel15": 0.0, "Cancelled": 0.0, "Diverted": 0.0, "Distance": 172.0, "Year": 2025, "Month": 1, "DayofMonth": 10, "DayOfWeek": 5},
        # Row 2: Composite-key duplicate (same FlightDate/Airline/Origin/Dest/CRSDepTime, different CRSArrTime/ArrDelay) -> MUST BE RETAINED
        {"FlightDate": "2025-01-10", "Reporting_Airline": "OO", "Origin": "PSC", "Dest": "SEA", "CRSDepTime": 500, "CRSArrTime": 624, "ArrDelay": 22.0, "ArrDel15": 1.0, "Cancelled": 0.0, "Diverted": 0.0, "Distance": 172.0, "Year": 2025, "Month": 1, "DayofMonth": 10, "DayOfWeek": 5},
        # Row 3 (Val)
        {"FlightDate": "2025-09-15", "Reporting_Airline": "DL", "Origin": "ATL", "Dest": "ORD", "CRSDepTime": 900, "CRSArrTime": 1030, "ArrDelay": 15.0, "ArrDel15": 1.0, "Cancelled": 0.0, "Diverted": 0.0, "Distance": 606.0, "Year": 2025, "Month": 9, "DayofMonth": 15, "DayOfWeek": 1},
        # Row 4 (Test)
        {"FlightDate": "2025-11-20", "Reporting_Airline": "AA", "Origin": "DFW", "Dest": "LAX", "CRSDepTime": 1400, "CRSArrTime": 1600, "ArrDelay": 14.9, "ArrDel15": 0.0, "Cancelled": 0.0, "Diverted": 0.0, "Distance": 1235.0, "Year": 2025, "Month": 11, "DayofMonth": 20, "DayOfWeek": 4},
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    out_dir = tmp_path / "out"
    summary_path = tmp_path / "summary.json"
    exit_code = preprocess.main(
        ["--input-file", str(csv_path), "--output-dir", str(out_dir), "--summary-json", str(summary_path)]
    )
    assert exit_code == 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["raw_rows"] == 5
    assert summary["exact_full_row_duplicates_dropped_on_completed"] == 1
    assert summary["composite_key_duplicates_retained_raw"] == 2
    assert summary["completed_rows_after_dedup"] == 4

    train_df = pd.read_parquet(out_dir / "train.parquet")
    assert len(train_df) == 2  # Row 0 + Row 2 retained, Row 1 dropped


# ---------------------------------------------------------------------------
# 4. Integration & Determinism Tests
# ---------------------------------------------------------------------------
def test_unseen_categories_fallback_to_global_train_mean() -> None:
    """Unseen Val/Test categories fall back cleanly to global Train mean with zero NaNs."""
    train = pd.DataFrame(
        {
            "Origin": ["ATL", "ATL", "ORD", "ORD"],
            "Dest": ["LAX", "LAX", "JFK", "JFK"],
            "Reporting_Airline": ["DL", "DL", "AA", "AA"],
            "IsDelayed": [0, 1, 1, 1],
        }
    )
    global_mean = float(train["IsDelayed"].mean())  # 0.75
    m = 100.0
    train_ao = train["Reporting_Airline"] + "_" + train["Origin"]
    encoders = {
        "Origin": preprocess.fit_m_estimate_encoder(train["Origin"], train["IsDelayed"], m, global_mean),
        "Dest": preprocess.fit_m_estimate_encoder(train["Dest"], train["IsDelayed"], m, global_mean),
        "Reporting_Airline": preprocess.fit_m_estimate_encoder(train["Reporting_Airline"], train["IsDelayed"], m, global_mean),
        "Airline_Origin": preprocess.fit_m_estimate_encoder(train_ao, train["IsDelayed"], m, global_mean),
    }

    val = pd.DataFrame(
        {
            "Origin": ["ATL", "UNSEEN_ORIG"],
            "Dest": ["LAX", "UNSEEN_DEST"],
            "Reporting_Airline": ["DL", "ZZ"],
        }
    )
    encoded_val = preprocess.apply_target_encoding(val, encoders, global_mean)

    # Row 0 (seen): (1 + 100 * 0.75) / (2 + 100) = 76 / 102
    expected_atl = (1.0 + m * global_mean) / (2.0 + m)
    assert np.isclose(encoded_val.loc[0, "origin_te"], expected_atl, atol=1e-6)

    # Row 1 (unseen): exact fallback to global_mean = 0.75 with zero NaNs
    for col in ("origin_te", "dest_te", "airline_te", "airline_origin_te"):
        assert np.isclose(encoded_val.loc[1, col], global_mean, atol=1e-6)
        assert encoded_val[col].isna().sum() == 0


def test_sample_pipeline_is_deterministic(tmp_path: Path) -> None:
    """Two independent runs on --sample produce identical Parquet splits."""
    out1, out2 = tmp_path / "run1", tmp_path / "run2"
    preprocess.main(["--sample", "--output-dir", str(out1), "--summary-json", str(tmp_path / "s1.json")])
    preprocess.main(["--sample", "--output-dir", str(out2), "--summary-json", str(tmp_path / "s2.json")])

    for split in ("train", "val", "test"):
        df1 = pd.read_parquet(out1 / f"{split}.parquet")
        df2 = pd.read_parquet(out2 / f"{split}.parquet")
        pd.testing.assert_frame_equal(df1, df2)


@pytest.mark.skipif(
    not (PROCESSED_DIR / "train.parquet").is_file(),
    reason="Full processed Parquet splits not present locally",
)
def test_temporal_split_ordering_and_zero_nulls_on_processed_parquets() -> None:
    """Verify strict chronological split ordering, zero leakage, and zero nulls on 2025 Parquet splits."""
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    assert train_df["meta_flight_date"].max() < val_df["meta_flight_date"].min()
    assert val_df["meta_flight_date"].max() < test_df["meta_flight_date"].min()

    assert train_df["meta_month"].between(1, 8).all()
    assert val_df["meta_month"].between(9, 10).all()
    assert test_df["meta_month"].between(11, 12).all()

    forbidden = TWELVE_FORBIDDEN_LEAKAGE_COLS | {"ArrDel15", "Year"}
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        assert set(frame.columns).isdisjoint(forbidden), f"Forbidden column in {name}"
        nulls = int(frame[preprocess.FEATURE_COLUMNS + [preprocess.TARGET_COLUMN]].isna().sum().sum())
        assert nulls == 0, f"Found {nulls} nulls in {name} model columns"


# ---------------------------------------------------------------------------
# 5. Regression Test (Against Week 1 Verified Baseline)
# ---------------------------------------------------------------------------
def test_full_2025_summary_matches_week1_verified_baseline() -> None:
    """Total completed rows across Train + Val + Test match Week 1 baseline minus exact duplicates."""
    assert SUMMARY_JSON_PATH.is_file(), f"Missing {SUMMARY_JSON_PATH}"
    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))

    assert summary["raw_rows"] == 7_001_619
    assert summary["cancelled_excluded"] == 102_876
    assert summary["diverted_excluded"] == 19_258
    assert summary["completed_missing_arr_delay_excluded"] == 1
    assert summary["completed_rows_before_dedup"] == 6_879_484
    assert summary["arrdel15_mismatches"] == 0

    expected_after_dedup = 6_879_484 - summary["exact_full_row_duplicates_dropped_on_completed"]
    assert summary["completed_rows_after_dedup"] == expected_after_dedup

    split_total = (
        summary["splits"]["train"]["rows"]
        + summary["splits"]["val"]["rows"]
        + summary["splits"]["test"]["rows"]
    )
    assert split_total == expected_after_dedup

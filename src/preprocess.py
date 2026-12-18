"""Leak-free preprocessing and feature engineering CLI for 2025 BTS flight data.

Loads the 24 core columns from the 2025 U.S. BTS Reporting Carrier On-Time
Performance CSVs (or the synthetic sample fixture), applies verified Week 1
data quality treatments, performs a strict chronological Train/Val/Test split,
fits Bayesian / m-estimate smoothed target encoders strictly on the training
split, and exports Parquet splits alongside fitted encoder metadata.

Author & Provenance:
    Temporal split design, post-departure leakage prevention rules, structural
    missingness separation, and feature engineering logic were designed by
    Ammad Hassan Khan Baloch (F24608018). AI tools were used only for CLI
    ``argparse`` and Parquet serialization boilerplate.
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

DEFAULT_INPUT_DIR = Path("data/raw")
DEFAULT_SAMPLE_FILE = Path("data/sample/sample_flights.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_SUMMARY_JSON = Path("reports/preprocess_summary.json")
DELAY_THRESHOLD_MINUTES = 15.0

CORE_24_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "DepTime",
    "ArrTime",
    "DepDelay",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "Distance",
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

COLUMN_ALIASES: dict[str, str] = {
    "FlightDate": "FlightDate",
    "FL_DATE": "FlightDate",
    "Reporting_Airline": "Reporting_Airline",
    "OP_UNIQUE_CARRIER": "Reporting_Airline",
    "Origin": "Origin",
    "ORIGIN": "Origin",
    "Dest": "Dest",
    "DEST": "Dest",
    "CRSDepTime": "CRSDepTime",
    "CRS_DEP_TIME": "CRSDepTime",
    "CRSArrTime": "CRSArrTime",
    "CRS_ARR_TIME": "CRSArrTime",
    "DepTime": "DepTime",
    "DEP_TIME": "DepTime",
    "ArrTime": "ArrTime",
    "ARR_TIME": "ArrTime",
    "DepDelay": "DepDelay",
    "DEP_DELAY": "DepDelay",
    "ArrDelay": "ArrDelay",
    "ARR_DELAY": "ArrDelay",
    "ArrDel15": "ArrDel15",
    "ARR_DEL15": "ArrDel15",
    "Cancelled": "Cancelled",
    "CANCELLED": "Cancelled",
    "CancellationCode": "CancellationCode",
    "CANCELLATION_CODE": "CancellationCode",
    "Diverted": "Diverted",
    "DIVERTED": "Diverted",
    "Distance": "Distance",
    "DISTANCE": "Distance",
    "Year": "Year",
    "YEAR": "Year",
    "Month": "Month",
    "MONTH": "Month",
    "DayofMonth": "DayofMonth",
    "DAY_OF_MONTH": "DayofMonth",
    "DayOfWeek": "DayOfWeek",
    "DAY_OF_WEEK": "DayOfWeek",
    "CarrierDelay": "CarrierDelay",
    "CARRIER_DELAY": "CarrierDelay",
    "WeatherDelay": "WeatherDelay",
    "WEATHER_DELAY": "WeatherDelay",
    "NASDelay": "NASDelay",
    "NAS_DELAY": "NASDelay",
    "SecurityDelay": "SecurityDelay",
    "SECURITY_DELAY": "SecurityDelay",
    "LateAircraftDelay": "LateAircraftDelay",
    "LATE_AIRCRAFT_DELAY": "LateAircraftDelay",
}

FORBIDDEN_LEAKAGE_COLUMNS = {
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
    "ArrDel15",
}

DROPPED_NON_FEATURE_COLUMNS = {"Year", "FlightDate", "CRSDepTime", "CRSArrTime"}

FEATURE_COLUMNS = [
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
]

META_COLUMNS = [
    "meta_flight_date",
    "meta_airline",
    "meta_origin",
    "meta_dest",
    "meta_dep_hour",
    "meta_month",
]

TARGET_COLUMN = "IsDelayed"

# Compact dtypes for memory-efficient loading on macOS
READ_DTYPES: dict[str, str] = {
    "FlightDate": "string",
    "FL_DATE": "string",
    "Reporting_Airline": "string",
    "OP_UNIQUE_CARRIER": "string",
    "Origin": "string",
    "ORIGIN": "string",
    "Dest": "string",
    "DEST": "string",
    "CancellationCode": "string",
    "CANCELLATION_CODE": "string",
    "Year": "Int16",
    "YEAR": "Int16",
    "Month": "Int8",
    "MONTH": "Int8",
    "DayofMonth": "Int8",
    "DAY_OF_MONTH": "Int8",
    "DayOfWeek": "Int8",
    "DAY_OF_WEEK": "Int8",
    "CRSDepTime": "Int16",
    "CRS_DEP_TIME": "Int16",
    "CRSArrTime": "Int16",
    "CRS_ARR_TIME": "Int16",
    "DepTime": "float32",
    "DEP_TIME": "float32",
    "ArrTime": "float32",
    "ARR_TIME": "float32",
    "DepDelay": "float32",
    "DEP_DELAY": "float32",
    "ArrDelay": "float32",
    "ARR_DELAY": "float32",
    "ArrDel15": "float32",
    "ARR_DEL15": "float32",
    "Cancelled": "float32",
    "CANCELLED": "float32",
    "Diverted": "float32",
    "DIVERTED": "float32",
    "Distance": "float32",
    "DISTANCE": "float32",
    "CarrierDelay": "float32",
    "WeatherDelay": "float32",
    "NASDelay": "float32",
    "SecurityDelay": "float32",
    "LateAircraftDelay": "float32",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess 2025 BTS flight CSVs into leak-free chronological "
            "Train/Val/Test Parquet splits with train-only target encoding."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory of monthly BTS CSVs (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="Optional single CSV file override (ignores --input-dir).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help=f"Run smoke-test mode on {DEFAULT_SAMPLE_FILE}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to write Parquet splits and encoders.joblib (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help=f"Path to write machine-readable preprocessing summary JSON (default: {DEFAULT_SUMMARY_JSON}).",
    )
    parser.add_argument(
        "--smoothing-m",
        type=float,
        default=100.0,
        help="Bayesian m-estimate smoothing weight for target encoding (default: 100.0).",
    )
    return parser.parse_args(argv)


def resolve_input_files(args: argparse.Namespace) -> list[Path]:
    if args.sample:
        if not DEFAULT_SAMPLE_FILE.is_file():
            raise FileNotFoundError(f"Sample file not found: {DEFAULT_SAMPLE_FILE}")
        return [DEFAULT_SAMPLE_FILE]
    if args.input_file is not None:
        if not args.input_file.is_file():
            raise FileNotFoundError(f"Input file not found: {args.input_file}")
        return [args.input_file]
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
    bts_files = sorted(args.input_dir.glob("bts_2025_*.csv"))
    csv_files = bts_files if bts_files else sorted(args.input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {args.input_dir}")
    return csv_files


def load_core_dataframe(csv_files: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in csv_files:
        df_part = pd.read_csv(
            path,
            usecols=lambda c: c in COLUMN_ALIASES,
            dtype=READ_DTYPES,
            low_memory=False,
        )
        rename_map = {
            c: COLUMN_ALIASES[c]
            for c in df_part.columns
            if c in COLUMN_ALIASES and COLUMN_ALIASES[c] != c
        }
        if rename_map:
            df_part = df_part.rename(columns=rename_map)
        frames.append(df_part)

    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    return df


def hhmm_to_minutes(series: pd.Series) -> pd.Series:
    """Convert BTS HHMM integer clock times (with 2400 -> 0000) to minutes since midnight."""
    cleaned = series.astype("int32").where(series != 2400, 0)
    hours = (cleaned // 100) % 24
    minutes = cleaned % 100
    return (hours * 60 + minutes).astype("int32")


def fit_m_estimate_encoder(
    keys: pd.Series, target: pd.Series, m: float, global_mean: float
) -> dict[str, float]:
    """Fit Bayesian / m-estimate smoothed target encoding strictly on training data."""
    stats = (
        pd.DataFrame({"key": keys.astype(str), "y": target.astype("float64")})
        .groupby("key", observed=True)["y"]
        .agg(["count", "sum"])
    )
    smoothed = (stats["sum"] + m * global_mean) / (stats["count"] + m)
    return {str(k): float(v) for k, v in smoothed.items()}


def apply_target_encoding(
    df: pd.DataFrame,
    encoders: dict[str, dict[str, float]],
    global_mean: float,
) -> pd.DataFrame:
    df = df.copy()
    airline_origin = (
        df["Reporting_Airline"].astype(str) + "_" + df["Origin"].astype(str)
    )
    df["origin_te"] = (
        df["Origin"].astype(str).map(encoders["Origin"]).fillna(global_mean).astype("float32")
    )
    df["dest_te"] = (
        df["Dest"].astype(str).map(encoders["Dest"]).fillna(global_mean).astype("float32")
    )
    df["airline_te"] = (
        df["Reporting_Airline"].astype(str).map(encoders["Reporting_Airline"]).fillna(global_mean).astype("float32")
    )
    df["airline_origin_te"] = (
        airline_origin.map(encoders["Airline_Origin"]).fillna(global_mean).astype("float32")
    )
    return df


def engineer_schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic pre-departure calendar and cyclical schedule features."""
    df = df.copy()

    # Handle minimal sample CSVs lacking DayofMonth/DayOfWeek/CRSArrTime
    if "DayofMonth" not in df.columns or "DayOfWeek" not in df.columns:
        dt = pd.to_datetime(df["FlightDate"])
        if "DayofMonth" not in df.columns:
            df["DayofMonth"] = dt.dt.day.astype("int8")
        if "DayOfWeek" not in df.columns:
            # ISO weekday: Monday=1 .. Sunday=7 (matches BTS DayOfWeek)
            df["DayOfWeek"] = (dt.dt.day_of_week + 1).astype("int8")
    if "CRSArrTime" not in df.columns:
        # Synthetic sample fallback only (full 2025 BTS always includes CRSArrTime)
        df["CRSArrTime"] = df["CRSDepTime"]

    # Map valid BTS midnight 2400 -> 0000
    crs_dep_clean = df["CRSDepTime"].astype("int32").where(df["CRSDepTime"] != 2400, 0)
    dep_mins = hhmm_to_minutes(df["CRSDepTime"])
    arr_mins = hhmm_to_minutes(df["CRSArrTime"])

    df["dep_hour"] = ((crs_dep_clean // 100) % 24).astype("int8")
    df["crs_dep_sin"] = np.sin(2.0 * np.pi * dep_mins / 1440.0).astype("float32")
    df["crs_dep_cos"] = np.cos(2.0 * np.pi * dep_mins / 1440.0).astype("float32")
    df["crs_arr_sin"] = np.sin(2.0 * np.pi * arr_mins / 1440.0).astype("float32")
    df["crs_arr_cos"] = np.cos(2.0 * np.pi * arr_mins / 1440.0).astype("float32")

    df["Month"] = df["Month"].astype("int8")
    df["DayofMonth"] = df["DayofMonth"].astype("int8")
    df["DayOfWeek"] = df["DayOfWeek"].astype("int8")
    df["Distance"] = df["Distance"].astype("float32")
    df["is_weekend"] = df["DayOfWeek"].isin([6, 7]).astype("int8")
    df["month_sin"] = np.sin(2.0 * np.pi * (df["Month"].astype("float32") - 1.0) / 12.0).astype("float32")
    df["month_cos"] = np.cos(2.0 * np.pi * (df["Month"].astype("float32") - 1.0) / 12.0).astype("float32")

    # Tag metadata columns cleanly for downstream slice-based error analysis
    df["meta_flight_date"] = df["FlightDate"].astype(str)
    df["meta_airline"] = df["Reporting_Airline"].astype(str)
    df["meta_origin"] = df["Origin"].astype(str)
    df["meta_dest"] = df["Dest"].astype(str)
    df["meta_dep_hour"] = df["dep_hour"].astype("int8")
    df["meta_month"] = df["Month"].astype("int8")
    return df


def summarize_split(name: str, split_df: pd.DataFrame) -> dict[str, Any]:
    n_rows = int(len(split_df))
    n_delayed = int(split_df[TARGET_COLUMN].sum()) if n_rows else 0
    delay_rate = float(n_delayed / n_rows * 100.0) if n_rows else 0.0
    min_date = str(split_df["meta_flight_date"].min()) if n_rows else None
    max_date = str(split_df["meta_flight_date"].max()) if n_rows else None
    return {
        "split": name,
        "rows": n_rows,
        "delayed_rows": n_delayed,
        "ontime_rows": n_rows - n_delayed,
        "delay_rate_pct": round(delay_rate, 4),
        "min_date": min_date,
        "max_date": max_date,
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    csv_files = resolve_input_files(args)

    print(f"Loading {len(csv_files)} CSV file(s)...")
    raw_df = load_core_dataframe(csv_files)
    raw_rows = int(len(raw_df))

    # Audit exact full-row duplicates & composite-key duplicates before filtering
    exact_full_row_dups_raw = int(raw_df.duplicated().sum())
    comp_key_cols = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime"]
    composite_key_dups_raw = int(raw_df.duplicated(subset=comp_key_cols).sum())

    # Separate operational statuses cleanly
    is_cancelled = raw_df["Cancelled"].fillna(0) == 1
    is_diverted = raw_df["Diverted"].fillna(0) == 1
    is_completed_status = (~is_cancelled) & (~is_diverted)
    completed_missing_arr = is_completed_status & raw_df["ArrDelay"].isna()

    n_cancelled = int(is_cancelled.sum())
    n_diverted = int(is_diverted.sum())
    n_completed_missing_arr = int(completed_missing_arr.sum())

    valid_mask = is_completed_status & raw_df["ArrDelay"].notna()
    df = raw_df.loc[valid_mask].copy()
    completed_before_dedup = int(len(df))
    del raw_df
    gc.collect()

    # Drop exact full-row duplicates across the loaded core columns (retain composite-key duplicates)
    exact_dups_on_completed = int(df.duplicated().sum())
    if exact_dups_on_completed > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    completed_after_dedup = int(len(df))

    # Target creation & consistency verification against ArrDel15
    df[TARGET_COLUMN] = (df["ArrDelay"] >= DELAY_THRESHOLD_MINUTES).astype("int8")
    arrdel15_mismatches = 0
    if "ArrDel15" in df.columns:
        non_null_flag = df["ArrDel15"].notna()
        arrdel15_mismatches = int(
            (df.loc[non_null_flag, TARGET_COLUMN].astype("float32") != df.loc[non_null_flag, "ArrDel15"]).sum()
        )
        assert arrdel15_mismatches == 0, f"ArrDel15 mismatch count: {arrdel15_mismatches}"

    # Count midnight 2400 occurrences before mapping
    n_dep_2400 = int((df["CRSDepTime"] == 2400).sum())
    n_arr_2400 = int((df["CRSArrTime"] == 2400).sum()) if "CRSArrTime" in df.columns else 0

    # Strictly drop all 12 post-departure leakage columns and zero-variance Year
    cols_to_drop = [c for c in (FORBIDDEN_LEAKAGE_COLUMNS | {"Year"}) if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Sort chronologically by FlightDate + CRSDepTime (ZERO random shuffling across dates)
    df = df.sort_values(["FlightDate", "CRSDepTime"], kind="mergesort").reset_index(drop=True)

    # Engineer deterministic pre-departure schedule & calendar features
    df = engineer_schedule_features(df)

    # Chronological temporal split: Train (Jan-Aug), Val (Sep-Oct), Test (Nov-Dec)
    train_df = df.loc[df["Month"].between(1, 8)].copy()
    val_df = df.loc[df["Month"].between(9, 10)].copy()
    test_df = df.loc[df["Month"].between(11, 12)].copy()
    del df
    gc.collect()

    assert len(train_df) + len(val_df) + len(test_df) == completed_after_dedup, (
        "Temporal split row counts do not sum to completed_after_dedup!"
    )

    # Verify strict temporal ordering across splits (when non-empty)
    if len(train_df) and len(val_df):
        assert train_df["meta_flight_date"].max() < val_df["meta_flight_date"].min(), (
            "Temporal overlap detected between Train and Val!"
        )
    if len(val_df) and len(test_df):
        assert val_df["meta_flight_date"].max() < test_df["meta_flight_date"].min(), (
            "Temporal overlap detected between Val and Test!"
        )

    # Fit Bayesian / m-estimate smoothed target encoders STRICTLY on Train
    global_train_mean = float(train_df[TARGET_COLUMN].mean())
    train_airline_origin = (
        train_df["Reporting_Airline"].astype(str) + "_" + train_df["Origin"].astype(str)
    )
    encoders = {
        "Origin": fit_m_estimate_encoder(train_df["Origin"], train_df[TARGET_COLUMN], args.smoothing_m, global_train_mean),
        "Dest": fit_m_estimate_encoder(train_df["Dest"], train_df[TARGET_COLUMN], args.smoothing_m, global_train_mean),
        "Reporting_Airline": fit_m_estimate_encoder(train_df["Reporting_Airline"], train_df[TARGET_COLUMN], args.smoothing_m, global_train_mean),
        "Airline_Origin": fit_m_estimate_encoder(train_airline_origin, train_df[TARGET_COLUMN], args.smoothing_m, global_train_mean),
    }

    train_df = apply_target_encoding(train_df, encoders, global_train_mean)
    val_df = apply_target_encoding(val_df, encoders, global_train_mean)
    test_df = apply_target_encoding(test_df, encoders, global_train_mean)

    # Keep ONLY clean feature columns, target column, and tagged meta columns
    final_cols = FEATURE_COLUMNS + [TARGET_COLUMN] + META_COLUMNS
    train_out = train_df[final_cols].reset_index(drop=True)
    val_out = val_df[final_cols].reset_index(drop=True)
    test_out = test_df[final_cols].reset_index(drop=True)
    del train_df, val_df, test_df
    gc.collect()

    # Programmatic leak-free & null-free assertions
    for split_name, split_frame in [("train", train_out), ("val", val_out), ("test", test_out)]:
        leaked = (FORBIDDEN_LEAKAGE_COLUMNS | DROPPED_NON_FEATURE_COLUMNS) & set(split_frame.columns)
        assert not leaked, f"Forbidden columns found in {split_name}: {leaked}"
        assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS), "Leakage column in FEATURE_COLUMNS!"
        null_counts = split_frame[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum()
        bad_nulls = null_counts[null_counts > 0].to_dict()
        assert not bad_nulls, f"Null values found in {split_name} model columns: {bad_nulls}"

    # Write Parquet splits and encoders.joblib
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.parquet"
    val_path = args.output_dir / "val.parquet"
    test_path = args.output_dir / "test.parquet"
    encoders_path = args.output_dir / "encoders.joblib"

    train_out.to_parquet(train_path, index=False, engine="pyarrow")
    val_out.to_parquet(val_path, index=False, engine="pyarrow")
    test_out.to_parquet(test_path, index=False, engine="pyarrow")

    encoder_artifact = {
        "feature_columns": FEATURE_COLUMNS,
        "meta_columns": META_COLUMNS,
        "target_column": TARGET_COLUMN,
        "smoothing_m": float(args.smoothing_m),
        "global_train_mean": global_train_mean,
        "encoders": encoders,
        "split_months": {"train": [1, 8], "val": [9, 10], "test": [11, 12]},
    }
    joblib.dump(encoder_artifact, encoders_path)

    split_summaries = {
        "train": summarize_split("Train (Jan-Aug 2025)", train_out),
        "val": summarize_split("Validation (Sep-Oct 2025)", val_out),
        "test": summarize_split("Test (Nov-Dec 2025)", test_out),
    }

    elapsed = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "mode": "sample" if args.sample else "full",
        "files_loaded": [p.name for p in csv_files],
        "raw_rows": raw_rows,
        "exact_full_row_duplicates_raw": exact_full_row_dups_raw,
        "composite_key_duplicates_retained_raw": composite_key_dups_raw,
        "cancelled_excluded": n_cancelled,
        "diverted_excluded": n_diverted,
        "completed_missing_arr_delay_excluded": n_completed_missing_arr,
        "completed_rows_before_dedup": completed_before_dedup,
        "exact_full_row_duplicates_dropped_on_completed": exact_dups_on_completed,
        "completed_rows_after_dedup": completed_after_dedup,
        "arrdel15_mismatches": arrdel15_mismatches,
        "midnight_2400_mapped": {"CRSDepTime": n_dep_2400, "CRSArrTime": n_arr_2400},
        "smoothing_m": float(args.smoothing_m),
        "global_train_delay_rate": round(global_train_mean, 6),
        "encoder_cardinalities": {k: len(v) for k, v in encoders.items()},
        "feature_columns": FEATURE_COLUMNS,
        "meta_columns": META_COLUMNS,
        "target_column": TARGET_COLUMN,
        "dropped_leakage_columns": sorted(FORBIDDEN_LEAKAGE_COLUMNS),
        "splits": split_summaries,
        "artifacts": {
            "train_parquet": str(train_path),
            "val_parquet": str(val_path),
            "test_parquet": str(test_path),
            "encoders_joblib": str(encoders_path),
        },
        "elapsed_seconds": elapsed,
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PREPROCESSING SUMMARY ===")
    print(f"Raw rows loaded                 : {raw_rows:,}")
    print(f"Cancelled == 1 excluded         : {n_cancelled:,}")
    print(f"Diverted == 1 excluded          : {n_diverted:,}")
    print(f"Completed missing ArrDelay      : {n_completed_missing_arr:,}")
    print(f"Completed before dedup          : {completed_before_dedup:,}")
    print(f"Exact full-row dups dropped     : {exact_dups_on_completed:,} (raw: {exact_full_row_dups_raw:,})")
    print(f"Composite-key dups retained     : {composite_key_dups_raw:,}")
    print(f"Completed after dedup           : {completed_after_dedup:,}")
    print(f"ArrDel15 vs IsDelayed mismatch  : {arrdel15_mismatches}")
    for key in ("train", "val", "test"):
        s = split_summaries[key]
        print(
            f"  {s['split']:26s} | rows={s['rows']:9,d} | delayed={s['delayed_rows']:8,d} "
            f"({s['delay_rate_pct']:6.2f}%) | {s['min_date']} .. {s['max_date']}"
        )
    print(f"Saved Parquet splits & encoders : {args.output_dir}")
    print(f"Saved summary JSON              : {args.summary_json}")
    print(f"Completed in {elapsed:.2f}s with all assertions passing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

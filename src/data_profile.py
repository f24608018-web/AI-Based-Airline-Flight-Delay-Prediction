"""Automated dataset profiling CLI for U.S. airline flight delay CSV files.

Profiles dimensions, schema, missing values (including cancellation/diversion links),
duplicate records, descriptive statistics, and an ARR_DELAY >= 15 sanity check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

DELAY_THRESHOLD_MINUTES = 15.0
DEFAULT_DATA_PATH = Path("data/sample/sample_flights.csv")
FLIGHT_KEY_COLUMNS = (
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the flight dataset profiler."""
    parser = argparse.ArgumentParser(
        description=(
            "Profile a BTS-formatted flight dataset CSV and verify the "
            "official DOT ARR_DELAY >= 15 delay definition."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to input flight CSV file (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional UTF-8 file path to write a copy of the profile report.",
    )
    return parser.parse_args(argv)


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load the flight dataset from CSV, raising FileNotFoundError if absent."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {data_path}")
    return pd.read_csv(data_path)


def _section_header(title: str) -> list[str]:
    """Return a consistently formatted section banner."""
    bar = "-" * 72
    return [bar, title, bar]


def format_dimensions(df: pd.DataFrame, data_path: Path) -> list[str]:
    """Summarize row count, column count, and approximate memory footprint."""
    row_count, col_count = df.shape
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)
    lines = _section_header("1. DATASET DIMENSIONS")
    lines.extend(
        [
            f"Source File      : {data_path.as_posix()}",
            f"Total Rows       : {row_count:,}",
            f"Total Columns    : {col_count:,}",
            f"Memory Footprint : {memory_mb:.4f} MB",
            "",
        ]
    )
    return lines


def format_schema(df: pd.DataFrame) -> list[str]:
    """Summarize column names, pandas dtypes, non-null counts, and sample values."""
    lines = _section_header("2. COLUMN SCHEMA & DATA TYPES")
    rows = []
    for col in df.columns:
        non_null_series = df[col].dropna()
        if not non_null_series.empty:
            raw_val = non_null_series.iloc[0]
            sample_val = repr(raw_val.item() if hasattr(raw_val, "item") else raw_val)
        else:
            sample_val = "<ALL NULL>"
        rows.append(
            {
                "Column": col,
                "Dtype": str(df[col].dtype),
                "Non-Null": int(non_null_series.shape[0]),
                "Sample Value": sample_val,
            }
        )
    schema_df = pd.DataFrame(rows)
    lines.append(schema_df.to_string(index=False))
    lines.append("")
    return lines


def format_missing_audit(df: pd.DataFrame) -> list[str]:
    """Audit missing values per column and explain cancelled/diverted ARR_DELAY nulls."""
    lines = _section_header("3. MISSING VALUE AUDIT")
    total_rows = len(df)
    missing_counts = df.isna().sum()
    missing_pct = (
        (missing_counts / total_rows * 100.0) if total_rows > 0 else missing_counts * 0.0
    )

    audit_df = (
        pd.DataFrame(
            {
                "Column": missing_counts.index,
                "Missing Count": missing_counts.values.astype(int),
                "Missing %": np.round(missing_pct.values, 2),
            }
        )
        .sort_values(by=["Missing Count", "Column"], ascending=[False, True])
        .reset_index(drop=True)
    )
    lines.append(audit_df.to_string(index=False))

    if "ARR_DELAY" in df.columns:
        arr_missing_mask = df["ARR_DELAY"].isna()
        arr_missing_total = int(arr_missing_mask.sum())
        lines.append("")
        lines.append(f"ARR_DELAY Missing Breakdown (Total: {arr_missing_total:,}):")

        cancelled_mask = (
            df["CANCELLED"].fillna(0) == 1
            if "CANCELLED" in df.columns
            else pd.Series(False, index=df.index)
        )
        diverted_mask = (
            df["DIVERTED"].fillna(0) == 1
            if "DIVERTED" in df.columns
            else pd.Series(False, index=df.index)
        )

        if "CANCELLED" in df.columns:
            cancelled_missing = int((arr_missing_mask & cancelled_mask).sum())
            lines.append(
                f"  - Linked to CANCELLED == 1 : {cancelled_missing:,}"
            )
        if "DIVERTED" in df.columns:
            diverted_missing = int((arr_missing_mask & diverted_mask).sum())
            lines.append(
                f"  - Linked to DIVERTED == 1  : {diverted_missing:,}"
            )
        if "CANCELLED" in df.columns or "DIVERTED" in df.columns:
            unexplained = int(
                (arr_missing_mask & ~cancelled_mask & ~diverted_mask).sum()
            )
            lines.append(
                f"  - Other / Unexplained      : {unexplained:,}"
            )

    lines.append("")
    return lines


def format_duplicate_audit(df: pd.DataFrame) -> list[str]:
    """Check exact full-row duplicates and composite flight-key duplicates."""
    lines = _section_header("4. DUPLICATE RECORD AUDIT")
    total_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    exact_pct = (exact_dups / total_rows * 100.0) if total_rows > 0 else 0.0
    lines.append(
        f"Exact Full-Row Duplicates : {exact_dups:,} ({exact_pct:.2f}%)"
    )

    if all(col in df.columns for col in FLIGHT_KEY_COLUMNS):
        key_dups = int(df.duplicated(subset=list(FLIGHT_KEY_COLUMNS)).sum())
        key_pct = (key_dups / total_rows * 100.0) if total_rows > 0 else 0.0
        key_desc = ", ".join(FLIGHT_KEY_COLUMNS)
        lines.append(
            f"Flight-Key Duplicates     : {key_dups:,} ({key_pct:.2f}%) [{key_desc}]"
        )
    else:
        missing_keys = [c for c in FLIGHT_KEY_COLUMNS if c not in df.columns]
        lines.append(
            "Flight-Key Duplicates     : Skipped (missing columns: "
            + ", ".join(missing_keys)
            + ")"
        )

    lines.append("")
    return lines


def format_descriptive_stats(df: pd.DataFrame) -> list[str]:
    """Generate summary statistics for numeric and categorical/string columns."""
    lines = _section_header("5. DESCRIPTIVE STATISTICS")

    numeric_df = df.select_dtypes(include=[np.number])
    lines.append("Numeric Columns:")
    if not numeric_df.empty:
        lines.append(numeric_df.describe().round(3).to_string())
    else:
        lines.append("  <No numeric columns present>")

    lines.append("")
    lines.append("Categorical / String Columns:")
    categorical_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns
    if len(categorical_cols) > 0:
        cat_summary = df[categorical_cols].describe()
        lines.append(cat_summary.to_string())
    else:
        lines.append("  <No categorical or string columns present>")

    lines.append("")
    return lines


def format_delay_sanity_check(df: pd.DataFrame) -> list[str]:
    """Verify binary arrival delay split using the DOT rule (ARR_DELAY >= 15)."""
    lines = _section_header("6. DELAY DEFINITION SANITY CHECK (ARR_DELAY >= 15)")
    if "ARR_DELAY" not in df.columns:
        lines.append("ARR_DELAY column not found; cannot compute delay split.")
        lines.append("")
        return lines

    valid_arr = df["ARR_DELAY"].dropna()
    valid_count = int(len(valid_arr))
    excluded_count = int(df["ARR_DELAY"].isna().sum())

    if valid_count == 0:
        lines.append(
            f"No non-null ARR_DELAY records found ({excluded_count:,} excluded)."
        )
        lines.append("")
        return lines

    delayed_count = int((valid_arr >= DELAY_THRESHOLD_MINUTES).sum())
    ontime_count = int((valid_arr < DELAY_THRESHOLD_MINUTES).sum())
    delayed_pct = delayed_count / valid_count * 100.0
    ontime_pct = ontime_count / valid_count * 100.0

    lines.extend(
        [
            f"Valid Completed Flights (non-null ARR_DELAY) : {valid_count:,}",
            f"Excluded Records (null ARR_DELAY)            : {excluded_count:,}",
            f"Delayed (ARR_DELAY >= 15 min)                : {delayed_count:,} ({delayed_pct:.2f}%)",
            f"On-Time (ARR_DELAY < 15 min)                 : {ontime_count:,} ({ontime_pct:.2f}%)",
            "",
        ]
    )
    return lines


def build_profile_report(df: pd.DataFrame, data_path: Path) -> str:
    """Assemble all profiling sections into a single printable report string."""
    sections = [
        "=" * 72,
        "FLIGHT DELAY DATASET PROFILE REPORT",
        "=" * 72,
        "",
        *format_dimensions(df, data_path),
        *format_schema(df),
        *format_missing_audit(df),
        *format_duplicate_audit(df),
        *format_descriptive_stats(df),
        *format_delay_sanity_check(df),
    ]
    return "\n".join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for dataset profiling."""
    args = parse_args(argv)
    try:
        df = load_dataset(args.data)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    report = build_profile_report(df, args.data)
    print(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Profile report written to: {args.output.as_posix()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

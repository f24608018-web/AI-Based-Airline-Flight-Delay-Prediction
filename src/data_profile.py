"""Automated dataset profiling CLI for U.S. airline flight delay CSV files.

Accepts either a single CSV file or a directory of monthly CSV files, and
automatically supports both real 2025 BTS Prezipped CamelCase column names and
uppercase sample CSV column names.

Author & Provenance:
    BTS schema handling, DOT ``ArrDelay >= 15`` filtering, structural
    missingness/duplicate profiling, and benchmark validation were authored by
    Dua Wahab Khan (F24608017). AI tools were used only for CLI ``argparse``
    and boilerplate formatting.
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

ARR_DELAY_ALIASES = ("ArrDelay", "ARR_DELAY")
CANCELLED_ALIASES = ("Cancelled", "CANCELLED")
DIVERTED_ALIASES = ("Diverted", "DIVERTED")
FLIGHT_KEY_ALIAS_GROUPS = (
    ("FlightDate", "FL_DATE"),
    ("Reporting_Airline", "OP_UNIQUE_CARRIER"),
    ("Origin", "ORIGIN"),
    ("Dest", "DEST"),
    ("CRSDepTime", "CRS_DEP_TIME"),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the flight dataset profiler."""
    parser = argparse.ArgumentParser(
        description=(
            "Profile a BTS-formatted flight dataset CSV (file or directory) and "
            "verify the official DOT ARR_DELAY >= 15 delay definition."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=(
            "Path to a flight CSV file or a directory containing CSV files "
            f"(default: {DEFAULT_DATA_PATH})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional UTF-8 file path to write a copy of the profile report.",
    )
    return parser.parse_args(argv)


def resolve_csv_files(data_path: Path) -> list[Path]:
    """Resolve a CSV file path or directory path into a sorted list of CSV files."""
    if not data_path.exists():
        raise FileNotFoundError(f"Input path not found: {data_path}")
    if data_path.is_file():
        return [data_path]
    if data_path.is_dir():
        csv_files = sorted(
            p for p in data_path.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
        )
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in directory: {data_path}"
            )
        return csv_files
    raise FileNotFoundError(f"Unsupported input path type: {data_path}")


def load_dataset(data_path: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Load a single CSV or concatenate all CSVs in a directory."""
    csv_files = resolve_csv_files(data_path)
    frames = [pd.read_csv(path, low_memory=False) for path in csv_files]
    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    return df, csv_files


def _find_column(df: pd.DataFrame, aliases: Sequence[str]) -> str | None:
    """Return the first matching column name from aliases, or None."""
    for name in aliases:
        if name in df.columns:
            return name
    return None


def _section_header(title: str) -> list[str]:
    """Return a consistently formatted section banner."""
    bar = "-" * 72
    return [bar, title, bar]


def format_dimensions(
    df: pd.DataFrame, data_path: Path, csv_files: list[Path]
) -> list[str]:
    """Summarize row count, column count, source files, and memory footprint."""
    row_count, col_count = df.shape
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)
    file_names = ", ".join(p.name for p in csv_files)
    lines = _section_header("1. DATASET DIMENSIONS")
    lines.extend(
        [
            f"Source Path      : {data_path.as_posix()}",
            f"CSV Files Loaded : {len(csv_files)} ({file_names})",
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
    """Audit missing values per column and explain cancelled/diverted ArrDelay nulls."""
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

    arr_col = _find_column(df, ARR_DELAY_ALIASES)
    if arr_col is not None:
        arr_missing_mask = df[arr_col].isna()
        arr_missing_total = int(arr_missing_mask.sum())
        lines.append("")
        lines.append(f"{arr_col} Missing Breakdown (Total: {arr_missing_total:,}):")

        cancelled_col = _find_column(df, CANCELLED_ALIASES)
        diverted_col = _find_column(df, DIVERTED_ALIASES)

        cancelled_mask = (
            df[cancelled_col].fillna(0) == 1
            if cancelled_col is not None
            else pd.Series(False, index=df.index)
        )
        diverted_mask = (
            df[diverted_col].fillna(0) == 1
            if diverted_col is not None
            else pd.Series(False, index=df.index)
        )

        if cancelled_col is not None:
            cancelled_missing = int((arr_missing_mask & cancelled_mask).sum())
            lines.append(
                f"  - Linked to {cancelled_col} == 1 : {cancelled_missing:,}"
            )
        if diverted_col is not None:
            diverted_missing = int((arr_missing_mask & diverted_mask).sum())
            lines.append(
                f"  - Linked to {diverted_col} == 1  : {diverted_missing:,}"
            )
        if cancelled_col is not None or diverted_col is not None:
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

    resolved_keys = [_find_column(df, group) for group in FLIGHT_KEY_ALIAS_GROUPS]
    if all(col is not None for col in resolved_keys):
        key_cols = [col for col in resolved_keys if col is not None]
        key_dups = int(df.duplicated(subset=key_cols).sum())
        key_pct = (key_dups / total_rows * 100.0) if total_rows > 0 else 0.0
        lines.append(
            f"Flight-Key Duplicates     : {key_dups:,} ({key_pct:.2f}%) "
            f"[{', '.join(key_cols)}]"
        )
    else:
        missing_groups = [
            "/".join(group)
            for group, resolved in zip(FLIGHT_KEY_ALIAS_GROUPS, resolved_keys)
            if resolved is None
        ]
        lines.append(
            "Flight-Key Duplicates     : Skipped (missing columns: "
            + ", ".join(missing_groups)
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
        num_summary = numeric_df.describe().round(3)
        if numeric_df.shape[1] > 12:
            num_summary = num_summary.T
        lines.append(num_summary.to_string())
    else:
        lines.append("  <No numeric columns present>")

    lines.append("")
    lines.append("Categorical / String Columns:")
    categorical_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns
    if len(categorical_cols) > 0:
        cat_summary = df[categorical_cols].describe()
        if len(categorical_cols) > 12:
            cat_summary = cat_summary.T
        lines.append(cat_summary.to_string())
    else:
        lines.append("  <No categorical or string columns present>")

    lines.append("")
    return lines


def format_delay_sanity_check(df: pd.DataFrame) -> list[str]:
    """Verify binary arrival delay split using the DOT rule (ArrDelay >= 15)."""
    arr_col = _find_column(df, ARR_DELAY_ALIASES)
    lines = _section_header(
        f"6. DELAY DEFINITION SANITY CHECK ({arr_col or 'ARR_DELAY'} >= 15)"
    )
    if arr_col is None:
        lines.append("ArrDelay / ARR_DELAY column not found; cannot compute delay split.")
        lines.append("")
        return lines

    valid_arr = df[arr_col].dropna()
    valid_count = int(len(valid_arr))
    excluded_count = int(df[arr_col].isna().sum())

    if valid_count == 0:
        lines.append(
            f"No non-null {arr_col} records found ({excluded_count:,} excluded)."
        )
        lines.append("")
        return lines

    delayed_count = int((valid_arr >= DELAY_THRESHOLD_MINUTES).sum())
    ontime_count = int((valid_arr < DELAY_THRESHOLD_MINUTES).sum())
    delayed_pct = delayed_count / valid_count * 100.0
    ontime_pct = ontime_count / valid_count * 100.0

    lines.extend(
        [
            f"Valid Completed Flights (non-null {arr_col}) : {valid_count:,}",
            f"Excluded Records (null {arr_col})            : {excluded_count:,}",
            f"Delayed ({arr_col} >= 15 min)                : {delayed_count:,} ({delayed_pct:.2f}%)",
            f"On-Time ({arr_col} < 15 min)                 : {ontime_count:,} ({ontime_pct:.2f}%)",
            "",
        ]
    )
    return lines


def build_profile_report(
    df: pd.DataFrame, data_path: Path, csv_files: list[Path]
) -> str:
    """Assemble all profiling sections into a single printable report string."""
    sections = [
        "=" * 72,
        "FLIGHT DELAY DATASET PROFILE REPORT",
        "=" * 72,
        "",
        *format_dimensions(df, data_path, csv_files),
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
        df, csv_files = load_dataset(args.data)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    report = build_profile_report(df, args.data, csv_files)
    print(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Profile report written to: {args.output.as_posix()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

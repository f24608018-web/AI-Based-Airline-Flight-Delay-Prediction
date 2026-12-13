"""Exploratory flight delay analysis and visualization CLI.

Accepts either a single CSV file or a directory of monthly CSVs, supports both
2025 BTS Prezipped CamelCase columns and uppercase sample CSV columns, computes
metrics under the DOT rule (ArrDelay >= 15), and exports standalone charts.

Author & Provenance:
    BTS schema handling, DOT ``ArrDelay >= 15`` filtering, delay-rate
    aggregations, and benchmark validation were authored by Dua Wahab Khan
    (F24608017). AI tools were used only for CLI ``argparse`` and Matplotlib
    boilerplate.
"""

from __future__ import annotations

import argparse
import calendar
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DELAY_THRESHOLD_MINUTES = 15.0
DEFAULT_DATA_PATH = Path("data/sample/sample_flights.csv")
DEFAULT_FIG_DIR = Path("reports/figures")

# Map both 2025 BTS Prezipped CamelCase names and uppercase sample names
# to canonical internal column names used by the analysis pipeline.
COLUMN_ALIASES: dict[str, str] = {
    "FlightDate": "FL_DATE",
    "FL_DATE": "FL_DATE",
    "Month": "MONTH",
    "MONTH": "MONTH",
    "Reporting_Airline": "OP_UNIQUE_CARRIER",
    "OP_UNIQUE_CARRIER": "OP_UNIQUE_CARRIER",
    "Origin": "ORIGIN",
    "ORIGIN": "ORIGIN",
    "Dest": "DEST",
    "DEST": "DEST",
    "CRSDepTime": "CRS_DEP_TIME",
    "CRS_DEP_TIME": "CRS_DEP_TIME",
    "DepDelay": "DEP_DELAY",
    "DEP_DELAY": "DEP_DELAY",
    "ArrDelay": "ARR_DELAY",
    "ARR_DELAY": "ARR_DELAY",
    "Cancelled": "CANCELLED",
    "CANCELLED": "CANCELLED",
    "Diverted": "DIVERTED",
    "DIVERTED": "DIVERTED",
    "Distance": "DISTANCE",
    "DISTANCE": "DISTANCE",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for delay analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyze flight delays using the DOT standard (ARR_DELAY >= 15) "
            "from a CSV file or directory and export airline/month charts."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=(
            "Path to a flight CSV file or directory containing CSVs "
            f"(default: {DEFAULT_DATA_PATH})."
        ),
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help=f"Directory to save output PNG charts (default: {DEFAULT_FIG_DIR}).",
    )
    return parser.parse_args(argv)


def resolve_csv_files(data_path: Path) -> list[Path]:
    """Resolve a CSV file path or directory path into sorted CSV paths."""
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


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename recognized BTS CamelCase or uppercase columns to canonical names."""
    rename_map = {
        col: COLUMN_ALIASES[col]
        for col in df.columns
        if col in COLUMN_ALIASES and COLUMN_ALIASES[col] not in df.columns
    }
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def load_completed_flights(
    data_path: Path,
) -> tuple[pd.DataFrame, dict[str, int], list[Path]]:
    """Load CSV(s), normalize schema, and keep valid non-null ARR_DELAY flights."""
    csv_files = resolve_csv_files(data_path)
    frames = []
    for path in csv_files:
        frame = pd.read_csv(
            path,
            usecols=lambda col: col in COLUMN_ALIASES,
            low_memory=False,
        )
        frames.append(_normalize_columns(frame))

    raw_df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

    if "ARR_DELAY" not in raw_df.columns:
        raise ValueError(
            "Required column 'ArrDelay' / 'ARR_DELAY' is missing from dataset."
        )

    null_mask = raw_df["ARR_DELAY"].isna()
    cancelled_excluded = (
        int((null_mask & (raw_df["CANCELLED"].fillna(0) == 1)).sum())
        if "CANCELLED" in raw_df.columns
        else 0
    )
    diverted_excluded = (
        int((null_mask & (raw_df["DIVERTED"].fillna(0) == 1)).sum())
        if "DIVERTED" in raw_df.columns
        else 0
    )

    completed_df = raw_df.loc[~null_mask].copy()
    completed_df["IS_DELAYED"] = (
        completed_df["ARR_DELAY"] >= DELAY_THRESHOLD_MINUTES
    ).astype(int)

    if "CRS_DEP_TIME" in completed_df.columns:
        dep_numeric = pd.to_numeric(completed_df["CRS_DEP_TIME"], errors="coerce")
        completed_df["DEP_HOUR"] = (dep_numeric // 100).astype("Int64") % 24

    counts = {
        "raw_rows": int(len(raw_df)),
        "excluded_null_arr": int(null_mask.sum()),
        "cancelled_excluded": cancelled_excluded,
        "diverted_excluded": diverted_excluded,
        "completed_rows": int(len(completed_df)),
    }
    return completed_df, counts, csv_files


def compute_overall_summary(completed_df: pd.DataFrame) -> dict[str, float | int]:
    """Compute overall delay incidence and severity metrics on completed flights."""
    total = int(len(completed_df))
    if total == 0:
        return {
            "total": 0,
            "delayed_count": 0,
            "delayed_pct": 0.0,
            "ontime_count": 0,
            "ontime_pct": 0.0,
            "mean_arr_delay": np.nan,
            "mean_delayed_arr_delay": np.nan,
        }

    delayed_mask = completed_df["IS_DELAYED"] == 1
    delayed_count = int(delayed_mask.sum())
    ontime_count = total - delayed_count
    delayed_pct = delayed_count / total * 100.0
    ontime_pct = ontime_count / total * 100.0
    mean_arr_delay = float(completed_df["ARR_DELAY"].mean())
    mean_delayed_arr_delay = (
        float(completed_df.loc[delayed_mask, "ARR_DELAY"].mean())
        if delayed_count > 0
        else np.nan
    )

    return {
        "total": total,
        "delayed_count": delayed_count,
        "delayed_pct": delayed_pct,
        "ontime_count": ontime_count,
        "ontime_pct": ontime_pct,
        "mean_arr_delay": mean_arr_delay,
        "mean_delayed_arr_delay": mean_delayed_arr_delay,
    }


def _aggregate_group_delays(
    completed_df: pd.DataFrame, group_col: str
) -> pd.DataFrame:
    """Aggregate completed flights, delayed counts, delay %, and mean ARR_DELAY."""
    grouped = (
        completed_df.groupby(group_col, dropna=True)
        .agg(
            completed_flights=("ARR_DELAY", "count"),
            delayed_flights=("IS_DELAYED", "sum"),
            avg_arr_delay_min=("ARR_DELAY", "mean"),
        )
        .reset_index()
    )
    grouped["delay_pct"] = (
        grouped["delayed_flights"] / grouped["completed_flights"] * 100.0
    )
    grouped["avg_arr_delay_min"] = grouped["avg_arr_delay_min"].round(2)
    grouped["delay_pct"] = grouped["delay_pct"].round(2)
    return grouped


def compute_carrier_breakdown(completed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute delay metrics by airline sorted by delay percentage descending."""
    if "OP_UNIQUE_CARRIER" not in completed_df.columns:
        raise ValueError(
            "Required column 'Reporting_Airline' / 'OP_UNIQUE_CARRIER' is missing."
        )
    carrier_df = _aggregate_group_delays(completed_df, "OP_UNIQUE_CARRIER")
    carrier_df = carrier_df.sort_values(
        by=["delay_pct", "avg_arr_delay_min", "OP_UNIQUE_CARRIER"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return carrier_df[
        [
            "OP_UNIQUE_CARRIER",
            "completed_flights",
            "delayed_flights",
            "delay_pct",
            "avg_arr_delay_min",
        ]
    ].rename(
        columns={
            "OP_UNIQUE_CARRIER": "Carrier",
            "completed_flights": "Completed",
            "delayed_flights": "Delayed (>=15)",
            "delay_pct": "Delay %",
            "avg_arr_delay_min": "Avg Arr Delay (min)",
        }
    )


def compute_hourly_breakdown(completed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute delay metrics by scheduled local departure hour (0-23)."""
    if "DEP_HOUR" not in completed_df.columns:
        raise ValueError(
            "Required column 'CRSDepTime' / 'CRS_DEP_TIME' is missing."
        )
    hourly_df = _aggregate_group_delays(completed_df, "DEP_HOUR")
    hourly_df = hourly_df.sort_values(by="DEP_HOUR", ascending=True).reset_index(
        drop=True
    )
    hourly_df["Hour"] = hourly_df["DEP_HOUR"].apply(lambda h: f"{int(h):02d}:00")
    return hourly_df[
        [
            "Hour",
            "completed_flights",
            "delayed_flights",
            "delay_pct",
            "avg_arr_delay_min",
        ]
    ].rename(
        columns={
            "completed_flights": "Completed",
            "delayed_flights": "Delayed (>=15)",
            "delay_pct": "Delay %",
            "avg_arr_delay_min": "Avg Arr Delay (min)",
        }
    )


def compute_monthly_breakdown(completed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute delay metrics by calendar month (1-12) sorted chronologically."""
    if "MONTH" not in completed_df.columns:
        raise ValueError("Required column 'Month' / 'MONTH' is missing.")
    monthly_df = _aggregate_group_delays(completed_df, "MONTH")
    monthly_df = monthly_df.sort_values(by="MONTH", ascending=True).reset_index(
        drop=True
    )
    monthly_df["Month Name"] = monthly_df["MONTH"].apply(
        lambda m: calendar.month_abbr[int(m)] if 1 <= int(m) <= 12 else str(m)
    )
    return monthly_df[
        [
            "MONTH",
            "Month Name",
            "completed_flights",
            "delayed_flights",
            "delay_pct",
            "avg_arr_delay_min",
        ]
    ].rename(
        columns={
            "MONTH": "Month",
            "completed_flights": "Completed",
            "delayed_flights": "Delayed (>=15)",
            "delay_pct": "Delay %",
            "avg_arr_delay_min": "Avg Arr Delay (min)",
        }
    )


def format_console_report(
    data_path: Path,
    csv_files: list[Path],
    counts: dict[str, int],
    overall: dict[str, float | int],
    carrier_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
) -> str:
    """Build a formatted text summary of all required delay metrics."""
    bar = "-" * 72
    file_names = ", ".join(p.name for p in csv_files)
    lines = [
        "=" * 72,
        "FLIGHT DELAY ANALYSIS REPORT (DOT Standard: ARR_DELAY >= 15 min)",
        "=" * 72,
        f"Source Path    : {data_path.as_posix()}",
        f"CSV Files      : {len(csv_files)} ({file_names})",
        "",
        bar,
        "1. OVERALL DELAY SUMMARY",
        bar,
        f"Raw Flight Records                : {counts['raw_rows']:,}",
        f"Excluded Records (null ARR_DELAY) : {counts['excluded_null_arr']:,} "
        f"(Cancelled: {counts['cancelled_excluded']:,}, "
        f"Diverted: {counts['diverted_excluded']:,})",
        f"Valid Completed Flights           : {overall['total']:,}",
        f"Delayed Flights (ARR_DELAY >= 15) : {overall['delayed_count']:,} "
        f"({overall['delayed_pct']:.2f}%)",
        f"On-Time Flights (ARR_DELAY < 15)  : {overall['ontime_count']:,} "
        f"({overall['ontime_pct']:.2f}%)",
        f"Mean Arrival Delay (All Valid)    : {overall['mean_arr_delay']:.2f} min",
        f"Mean Arrival Delay (Delayed Only) : "
        f"{overall['mean_delayed_arr_delay']:.2f} min",
        "",
        bar,
        "2. DELAY PERCENTAGE BY AIRLINE (Sorted by Delay % Descending)",
        bar,
        carrier_df.to_string(index=False),
        "",
        bar,
        "3. DELAY PERCENTAGE BY DEPARTURE HOUR (Chronological 00:00-23:00)",
        bar,
        hourly_df.to_string(index=False),
        "",
        bar,
        "4. DELAY PERCENTAGE BY MONTH (Chronological Jan-Dec)",
        bar,
        monthly_df.to_string(index=False),
        "",
    ]
    return "\n".join(lines)


def _format_count_label(count: int) -> str:
    """Format large counts compactly so bar annotations never collide."""
    if count >= 1000:
        return f"n={count / 1000:.1f}k"
    return f"n={count}"


def plot_airline_delays(
    carrier_df: pd.DataFrame, overall_delay_pct: float, output_path: Path
) -> None:
    """Save publication-clean bar chart of delayed flight percentage by airline."""
    sns.set_theme(style="whitegrid", context="notebook")
    n_carriers = len(carrier_df)
    fig_width = 12.5 if n_carriers > 8 else 9.0
    fig, ax = plt.subplots(figsize=(fig_width, 5.8))

    palette = sns.color_palette("viridis", n_colors=n_carriers)
    bars = ax.bar(
        carrier_df["Carrier"],
        carrier_df["Delay %"],
        color=palette,
        edgecolor="#222222",
        linewidth=0.7,
        width=0.62,
        zorder=3,
    )

    ax.axhline(
        overall_delay_pct,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=f"Overall Delay Rate ({overall_delay_pct:.1f}%)",
    )

    max_pct = max(float(carrier_df["Delay %"].max()), overall_delay_pct, 10.0)
    y_upper = min(115.0, max_pct * 1.25)
    if max_pct >= 90.0:
        y_upper = max(115.0, max_pct * 1.15)
    ax.set_ylim(0, y_upper)

    label_font = 8.0 if n_carriers > 8 else 9.0
    for bar, (_, row) in zip(bars, carrier_df.iterrows()):
        height = bar.get_height()
        count_text = _format_count_label(int(row["Completed"]))
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max_pct * 0.025,
            f"{row['Delay %']:.1f}%\n({count_text})",
            ha="center",
            va="bottom",
            fontsize=label_font,
            fontweight="bold",
            color="#222222",
            zorder=4,
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
            ),
        )

    ax.set_title(
        "Delayed Flight Percentage by Airline (ArrDelay >= 15 min)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Operating Carrier (Reporting_Airline)", fontsize=11, labelpad=8)
    ax.set_ylabel("Delayed Flights (%)", fontsize=11, labelpad=8)
    ax.legend(loc="upper right", frameon=True)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_delays(
    monthly_df: pd.DataFrame, overall_delay_pct: float, output_path: Path
) -> None:
    """Save publication-clean bar chart of delayed flight percentage by month."""
    sns.set_theme(style="whitegrid", context="notebook")
    n_months = len(monthly_df)
    fig_width = 7.5 if n_months <= 3 else 10.5
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))

    bar_width = 0.42 if n_months <= 3 else 0.64
    bars = ax.bar(
        monthly_df["Month Name"],
        monthly_df["Delay %"],
        color="#2b6cb0",
        edgecolor="#1a365d",
        linewidth=0.7,
        width=bar_width,
        zorder=3,
    )

    if n_months <= 2:
        ax.set_xlim(-0.8, n_months - 0.2)

    ax.axhline(
        overall_delay_pct,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=f"Overall Delay Rate ({overall_delay_pct:.1f}%)",
    )

    max_pct = max(float(monthly_df["Delay %"].max()), overall_delay_pct, 10.0)
    y_upper = min(115.0, max_pct * 1.25)
    if max_pct >= 90.0:
        y_upper = max(112.0, max_pct * 1.15)
    ax.set_ylim(0, y_upper)

    for bar, (_, row) in zip(bars, monthly_df.iterrows()):
        height = bar.get_height()
        count_text = _format_count_label(int(row["Completed"]))
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max_pct * 0.025,
            f"{row['Delay %']:.1f}%\n({count_text})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#222222",
            zorder=4,
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
            ),
        )

    ax.set_title(
        "Delayed Flight Percentage by Month (ArrDelay >= 15 min)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Month", fontsize=11, labelpad=8)
    ax.set_ylabel("Delayed Flights (%)", fontsize=11, labelpad=8)
    ax.legend(loc="upper right", frameon=True)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for flight delay statistical analysis and chart export."""
    args = parse_args(argv)
    try:
        completed_df, counts, csv_files = load_completed_flights(args.data)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if completed_df.empty:
        print(
            "Error: No valid completed flights with non-null ARR_DELAY found.",
            file=sys.stderr,
        )
        return 1

    overall = compute_overall_summary(completed_df)
    carrier_df = compute_carrier_breakdown(completed_df)
    hourly_df = compute_hourly_breakdown(completed_df)
    monthly_df = compute_monthly_breakdown(completed_df)

    report = format_console_report(
        args.data, csv_files, counts, overall, carrier_df, hourly_df, monthly_df
    )
    print(report)

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    airline_fig = args.fig_dir / "delayed_flights_by_airline.png"
    month_fig = args.fig_dir / "delayed_flights_by_month.png"

    plot_airline_delays(carrier_df, float(overall["delayed_pct"]), airline_fig)
    plot_monthly_delays(monthly_df, float(overall["delayed_pct"]), month_fig)

    print(f"Saved chart: {airline_fig.as_posix()}")
    print(f"Saved chart: {month_fig.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Baseline classification runner for Assignment 4 flight delay prediction.

Trains and evaluates Dummy (prior, stratified) and balanced LogisticRegression
baselines using the shared project contract (IsDelayed = ArrDelay >= 15,
random_state = 42, exact 16 engineered features) and exports JSON/CSV metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.metrics_utils import (
        DELAY_THRESHOLD_MINUTES,
        FEATURE_COLUMNS,
        RANDOM_STATE,
        TARGET_COLUMN,
        compute_classification_metrics,
        plot_confusion_matrix,
        plot_pr_and_roc_curves,
        threshold_sweep_table,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.metrics_utils import (
        DELAY_THRESHOLD_MINUTES,
        FEATURE_COLUMNS,
        RANDOM_STATE,
        TARGET_COLUMN,
        compute_classification_metrics,
        plot_confusion_matrix,
        plot_pr_and_roc_curves,
        threshold_sweep_table,
    )

DEFAULT_SAMPLE_PATH = Path("data/sample/sample_flights.csv")
DEFAULT_OUT_DIR = Path("reports/baseline_outputs")

_SAMPLE_ALIASES: dict[str, str] = {
    "FL_DATE": "FlightDate",
    "MONTH": "Month",
    "OP_UNIQUE_CARRIER": "Reporting_Airline",
    "ORIGIN": "Origin",
    "DEST": "Dest",
    "CRS_DEP_TIME": "CRSDepTime",
    "CRS_ARR_TIME": "CRSArrTime",
    "DEP_DELAY": "DepDelay",
    "ARR_DELAY": "ArrDelay",
    "CANCELLED": "Cancelled",
    "DIVERTED": "Diverted",
    "DISTANCE": "Distance",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for baseline model training and evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate baseline flight delay classifiers "
            "(Dummy prior, Dummy stratified, balanced LogisticRegression)."
        )
    )
    parser.add_argument(
        "--train-path",
        type=str,
        default=None,
        help="Path to preprocessed training CSV or parquet file.",
    )
    parser.add_argument(
        "--val-path",
        type=str,
        default=None,
        help="Path to preprocessed validation CSV or parquet file.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help=(
            "Run offline using data/sample/sample_flights.csv with local "
            "feature engineering and chronological train/val split."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for metrics and optional plots (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for binary delay classification (default: 0.5).",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save confusion matrix and PR/ROC curve PNGs for logreg_balanced.",
    )

    args = parser.parse_args(argv)
    if not args.sample and (args.train_path is None or args.val_path is None):
        parser.error(
            "Provide both --train-path and --val-path, or pass --sample for offline mode."
        )
    if not (0.0 <= args.threshold <= 1.0):
        parser.error(f"--threshold must be in [0, 1], got {args.threshold}.")
    return args


def _load_tabular(path_str: str) -> pd.DataFrame:
    """Load a preprocessed CSV or parquet dataset."""
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format '{suffix}' for {path}; expected .csv or .parquet.")


def _validate_preprocessed_df(df: pd.DataFrame, split_name: str) -> None:
    """Verify that preprocessed train/val splits include target and all 16 features."""
    required = [TARGET_COLUMN, *FEATURE_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Preprocessed {split_name} dataset missing required columns: {missing}"
        )


def _smoothed_target_encode(
    train_key: pd.Series,
    y_train: pd.Series,
    val_key: pd.Series,
    smoothing: float = 10.0,
) -> tuple[pd.Series, pd.Series]:
    """Fit smoothed target encoding strictly on training rows and map to train/val."""
    global_mean = float(y_train.mean())
    stats = (
        pd.DataFrame({"key": train_key.astype(str), "target": y_train.astype(float)})
        .groupby("key")["target"]
        .agg(["count", "sum"])
    )
    smoothed = (stats["sum"] + smoothing * global_mean) / (stats["count"] + smoothing)
    train_encoded = train_key.astype(str).map(smoothed).fillna(global_mean)
    val_encoded = val_key.astype(str).map(smoothed).fillna(global_mean)
    return train_encoded.astype(float), val_encoded.astype(float)


def _build_base_sample_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive non-target-encoded contract features from raw/sample flight columns."""
    out = df.copy()
    flight_dt = pd.to_datetime(out["FlightDate"])

    out["Distance"] = pd.to_numeric(out["Distance"], errors="coerce").astype(float)
    out["Month"] = (
        pd.to_numeric(out["Month"], errors="coerce").astype(int)
        if "Month" in out.columns
        else flight_dt.dt.month.astype(int)
    )
    out["DayofMonth"] = flight_dt.dt.day.astype(int)
    # BTS DayOfWeek convention: 1 = Monday .. 7 = Sunday
    out["DayOfWeek"] = (flight_dt.dt.dayofweek + 1).astype(int)
    out["is_weekend"] = out["DayOfWeek"].isin([6, 7]).astype(int)

    out["month_sin"] = np.sin(2.0 * np.pi * out["Month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["Month"] / 12.0)

    crs_dep_num = pd.to_numeric(out["CRSDepTime"], errors="coerce").fillna(0).astype(int)
    out["dep_hour"] = (crs_dep_num // 100) % 24
    dep_minutes = (out["dep_hour"] * 60 + (crs_dep_num % 100)) % 1440
    out["crs_dep_sin"] = np.sin(2.0 * np.pi * dep_minutes / 1440.0)
    out["crs_dep_cos"] = np.cos(2.0 * np.pi * dep_minutes / 1440.0)

    if "CRSArrTime" in out.columns and out["CRSArrTime"].notna().all():
        crs_arr_num = pd.to_numeric(out["CRSArrTime"], errors="coerce").fillna(0).astype(int)
        arr_hour = (crs_arr_num // 100) % 24
        arr_minutes = (arr_hour * 60 + (crs_arr_num % 100)) % 1440
    else:
        # Estimate scheduled arrival time from departure + flight duration (~450 mph + 30m ground)
        est_block_min = (out["Distance"] / 450.0) * 60.0 + 30.0
        arr_minutes = np.mod(dep_minutes + est_block_min, 1440.0)

    out["crs_arr_sin"] = np.sin(2.0 * np.pi * arr_minutes / 1440.0)
    out["crs_arr_cos"] = np.cos(2.0 * np.pi * arr_minutes / 1440.0)

    out["airline_origin_key"] = (
        out["Reporting_Airline"].astype(str) + "_" + out["Origin"].astype(str)
    )
    return out


def prepare_sample_splits(
    sample_path: Path = DEFAULT_SAMPLE_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load sample_flights.csv, build all 16 contract features, and split chronologically."""
    if not sample_path.is_file():
        raise FileNotFoundError(f"Sample dataset not found: {sample_path}")

    raw_df = pd.read_csv(sample_path)
    rename_map = {
        src: dst
        for src, dst in _SAMPLE_ALIASES.items()
        if src in raw_df.columns and dst not in raw_df.columns
    }
    df = raw_df.rename(columns=rename_map)

    # Exclude cancelled/diverted rows with null ArrDelay
    df = df.loc[df["ArrDelay"].notna()].copy()
    df[TARGET_COLUMN] = (df["ArrDelay"] >= DELAY_THRESHOLD_MINUTES).astype(int)

    # Sort chronologically so train precedes validation in time
    df["_sort_dt"] = pd.to_datetime(df["FlightDate"])
    df["_sort_dep"] = pd.to_numeric(df["CRSDepTime"], errors="coerce").fillna(0)
    df = df.sort_values(by=["_sort_dt", "_sort_dep"], kind="mergesort").reset_index(
        drop=True
    )

    df = _build_base_sample_features(df)

    # Chronological ~70/30 split ensuring both classes exist in train and val
    split_idx = max(1, int(round(len(df) * 0.70)))
    for candidate in range(split_idx, len(df)):
        if (
            df.iloc[:candidate][TARGET_COLUMN].nunique() == 2
            and df.iloc[candidate:][TARGET_COLUMN].nunique() == 2
        ):
            split_idx = candidate
            break

    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()
    y_train = train_df[TARGET_COLUMN].astype(int).reset_index(drop=True)
    y_val = val_df[TARGET_COLUMN].astype(int).reset_index(drop=True)

    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ValueError(
            "Chronological sample split failed to preserve both target classes."
        )

    # Fit smoothed target encodings strictly on training rows (no val leakage)
    train_df["origin_te"], val_df["origin_te"] = _smoothed_target_encode(
        train_df["Origin"], y_train, val_df["Origin"]
    )
    train_df["dest_te"], val_df["dest_te"] = _smoothed_target_encode(
        train_df["Dest"], y_train, val_df["Dest"]
    )
    train_df["airline_te"], val_df["airline_te"] = _smoothed_target_encode(
        train_df["Reporting_Airline"], y_train, val_df["Reporting_Airline"]
    )
    train_df["airline_origin_te"], val_df["airline_origin_te"] = (
        _smoothed_target_encode(
            train_df["airline_origin_key"], y_train, val_df["airline_origin_key"]
        )
    )

    feature_list = list(FEATURE_COLUMNS)
    X_train = train_df[feature_list].reset_index(drop=True)
    X_val = val_df[feature_list].reset_index(drop=True)
    return X_train, y_train, X_val, y_val


def build_baseline_models() -> dict[str, Any]:
    """Instantiate the three deterministic baseline models (random_state=42)."""
    return {
        "dummy_prior": DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
        "dummy_stratified": DummyClassifier(
            strategy="stratified", random_state=RANDOM_STATE
        ),
        "logreg_balanced": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/NumPy scalars into standard JSON-safe types."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if math.isnan(val) or math.isinf(val) else val
    return obj


def evaluate_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float,
) -> tuple[dict[str, dict[str, float | int]], pd.DataFrame, np.ndarray]:
    """Fit baselines on train, evaluate on val, and return metrics + logreg sweep."""
    models = build_baseline_models()
    model_results: dict[str, dict[str, float | int]] = {}
    logreg_sweep = pd.DataFrame()
    logreg_probs = np.zeros(len(y_val), dtype=float)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:, 1]
        metrics = compute_classification_metrics(y_val, y_prob, threshold=threshold)

        sweep_df = threshold_sweep_table(y_val, y_prob)
        best_idx = int(sweep_df["f1_delayed"].idxmax())
        metrics["best_f1_threshold"] = float(sweep_df.loc[best_idx, "threshold"])
        metrics["best_f1"] = float(sweep_df.loc[best_idx, "f1_delayed"])
        model_results[name] = metrics

        if name == "logreg_balanced":
            logreg_sweep = sweep_df
            logreg_probs = y_prob

    return model_results, logreg_sweep, logreg_probs


def export_outputs(
    out_dir: Path,
    mode: str,
    n_train: int,
    n_val: int,
    y_train: pd.Series,
    y_val: pd.Series,
    threshold: float,
    model_results: dict[str, dict[str, float | int]],
    logreg_sweep: pd.DataFrame,
    logreg_probs: np.ndarray,
    save_plots: bool,
) -> pd.DataFrame:
    """Write baseline_metrics.json, baseline_metrics.csv, threshold sweep, and plots."""
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": {
            "mode": mode,
            "target": f"{TARGET_COLUMN} (ArrDelay >= {int(DELAY_THRESHOLD_MINUTES)})",
            "n_train": int(n_train),
            "n_val": int(n_val),
            "train_positive_rate": float(np.mean(y_train == 1)),
            "val_positive_rate": float(np.mean(y_val == 1)),
            "features": list(FEATURE_COLUMNS),
            "random_state": RANDOM_STATE,
            "threshold": float(threshold),
        },
        "models": model_results,
    }
    json_path = out_dir / "baseline_metrics.json"
    json_path.write_text(
        json.dumps(_sanitize_json(payload), indent=2), encoding="utf-8"
    )

    flat_rows = [
        {"model": model_name, **metrics}
        for model_name, metrics in model_results.items()
    ]
    metrics_df = pd.DataFrame(flat_rows)
    metrics_df.to_csv(out_dir / "baseline_metrics.csv", index=False)
    logreg_sweep.to_csv(out_dir / "logreg_threshold_sweep.csv", index=False)

    if save_plots:
        plot_confusion_matrix(
            y_val,
            logreg_probs,
            threshold=threshold,
            title="LogisticRegression (Balanced) — Confusion Matrix",
            save_path=out_dir / "logreg_confusion_matrix.png",
        )
        plot_pr_and_roc_curves(
            y_val,
            logreg_probs,
            model_name="LogisticRegression (Balanced)",
            save_path=out_dir / "logreg_pr_roc_curves.png",
        )

    return metrics_df


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for training and evaluating baseline delay models."""
    args = parse_args(argv)
    try:
        if args.sample:
            mode = "sample"
            X_train, y_train, X_val, y_val = prepare_sample_splits(DEFAULT_SAMPLE_PATH)
        else:
            mode = "preprocessed"
            train_df = _load_tabular(args.train_path)
            val_df = _load_tabular(args.val_path)
            _validate_preprocessed_df(train_df, "train")
            _validate_preprocessed_df(val_df, "validation")
            feature_list = list(FEATURE_COLUMNS)
            X_train = train_df[feature_list].reset_index(drop=True)
            y_train = train_df[TARGET_COLUMN].astype(int).reset_index(drop=True)
            X_val = val_df[feature_list].reset_index(drop=True)
            y_val = val_df[TARGET_COLUMN].astype(int).reset_index(drop=True)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    model_results, logreg_sweep, logreg_probs = evaluate_baselines(
        X_train, y_train, X_val, y_val, threshold=args.threshold
    )
    metrics_df = export_outputs(
        out_dir=args.out_dir,
        mode=mode,
        n_train=len(X_train),
        n_val=len(X_val),
        y_train=y_train,
        y_val=y_val,
        threshold=args.threshold,
        model_results=model_results,
        logreg_sweep=logreg_sweep,
        logreg_probs=logreg_probs,
        save_plots=args.save_plots,
    )

    display_cols = [
        "model",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "precision_delayed",
        "recall_delayed",
        "f1_delayed",
        "best_f1_threshold",
        "best_f1",
    ]
    print("=" * 78)
    print(
        f"BASELINE MODEL EVALUATION ({mode.upper()} | n_train={len(X_train):,}, "
        f"n_val={len(X_val):,}, threshold={args.threshold:.2f}, seed={RANDOM_STATE})"
    )
    print("=" * 78)
    print(metrics_df[display_cols].round(4).to_string(index=False))
    print(f"\nExported baseline outputs to: {args.out_dir.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

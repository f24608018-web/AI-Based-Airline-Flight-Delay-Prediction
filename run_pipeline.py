"""Single entry-point end-to-end CLI pipeline for 2025 BTS flight delay prediction.

Orchestrates the complete leak-free machine learning workflow from a single
command:
  1. Preprocessing & train-only target encoding (``src/preprocess.py``)
  2. Reference baselines (``src/baseline_models.py``)
  3. HGB training & validation tuning (``src/train_evaluate.py``)
  4. Post-hoc calibration & permutation importance (``src/enhance_model.py``)
     + Validation feature ablation & model locking (``src/ablation_dayofmonth.py``)
  5. One-time held-out Nov-Dec test evaluation (``src/final_test_eval.py``)

In ``--sample`` mode, all artifacts are written to isolated sample directories
(``data/processed/sample_run`` and ``reports/sample_run``) so smoke testing
never overwrites the full 7.0M-row 2025 BTS artifacts.

Author & Provenance:
    End-to-end pipeline orchestration and holdout gating protocol designed by
    Ammad Hassan Khan Baloch (F24608018).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute the end-to-end 2025 BTS airline flight delay prediction "
            "pipeline from a single entry point."
        )
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help=(
            "Run fast offline smoke test on data/sample/sample_flights.csv "
            "using isolated output directories (data/processed/sample_run, reports/sample_run)."
        ),
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip src/preprocess.py and reuse existing Parquet splits in processed-dir.",
    )
    parser.add_argument(
        "--run-final-test",
        action="store_true",
        help="Unlock test.parquet and run one-time final evaluation (src/final_test_eval.py).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Optional override for processed Parquet/joblib directory.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Optional override for reports/JSON/figures output directory.",
    )
    return parser.parse_args(argv)


def _run_stage(stage_label: str, cmd: list[str], env: dict[str, str]) -> float:
    print(f"\n{'=' * 78}")
    print(f"[PIPELINE STAGE] {stage_label}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage '{stage_label}' failed with exit code {proc.returncode} after {elapsed:.2f}s."
        )
    print(f"[OK] {stage_label} finished in {elapsed:.2f}s.", flush=True)
    return elapsed


def main(argv: Sequence[str] | None = None) -> int:
    t_pipeline0 = time.perf_counter()
    args = parse_args(argv)

    if args.sample:
        processed_dir = args.processed_dir or (REPO_ROOT / "data" / "processed" / "sample_run")
        reports_dir = args.reports_dir or (REPO_ROOT / "reports" / "sample_run")
    else:
        processed_dir = args.processed_dir or (REPO_ROOT / "data" / "processed")
        reports_dir = args.reports_dir or (REPO_ROOT / "reports")

    fig_dir = reports_dir / "figures"
    baseline_out_dir = reports_dir / "baseline_outputs"
    prep_summary_json = reports_dir / "preprocess_summary.json"
    model_comp_json = reports_dir / "model_comparison.json"
    enh_summary_json = reports_dir / "enhancements_summary.json"
    ablation_json = reports_dir / "ablation_summary.json"
    final_test_json = reports_dir / "final_test_results.json"

    env = os.environ.copy()
    mpl_dir = Path(tempfile.gettempdir()) / "mplconfig_flight_delay"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(mpl_dir))

    py = sys.executable
    stage_timings: list[tuple[str, float]] = []

    try:
        # 1. Preprocessing (src/preprocess.py)
        if not args.skip_preprocess:
            prep_cmd = [
                py,
                "src/preprocess.py",
                "--output-dir",
                str(processed_dir),
                "--summary-json",
                str(prep_summary_json),
            ]
            if args.sample:
                prep_cmd.append("--sample")
            stage_timings.append(
                ("1. Preprocessing (src/preprocess.py)", _run_stage("1. Preprocessing", prep_cmd, env))
            )
        else:
            print("\n[SKIP] Skipping src/preprocess.py (--skip-preprocess).")

        # 2. Baselines (src/baseline_models.py)
        base_cmd = [
            py,
            "src/baseline_models.py",
            "--train-path",
            str(processed_dir / "train.parquet"),
            "--val-path",
            str(processed_dir / "val.parquet"),
            "--out-dir",
            str(baseline_out_dir),
        ]
        stage_timings.append(
            ("2. Baselines (src/baseline_models.py)", _run_stage("2. Baselines", base_cmd, env))
        )

        # 3. HGB Training & Tuning (src/train_evaluate.py)
        train_cmd = [
            py,
            "src/train_evaluate.py",
            "--processed-dir",
            str(processed_dir),
            "--preprocess-summary",
            str(prep_summary_json),
            "--output-json",
            str(model_comp_json),
        ]
        stage_timings.append(
            ("3. HGB Training & Tuning (src/train_evaluate.py)", _run_stage("3. HGB Training & Tuning", train_cmd, env))
        )

        # 4. Calibration & Permutation Importance (src/enhance_model.py) + Validation Feature Ablation
        enh_cmd = [
            py,
            "src/enhance_model.py",
            "--processed-dir",
            str(processed_dir),
            "--comparison-json",
            str(model_comp_json),
            "--fig-dir",
            str(fig_dir),
            "--output-json",
            str(enh_summary_json),
        ]
        stage_timings.append(
            (
                "4a. Calibration & Permutation Importance (src/enhance_model.py)",
                _run_stage("4a. Calibration & Permutation Importance", enh_cmd, env),
            )
        )

        abl_cmd = [
            py,
            "src/ablation_dayofmonth.py",
            "--processed-dir",
            str(processed_dir),
            "--preprocess-summary",
            str(prep_summary_json),
            "--output-json",
            str(ablation_json),
        ]
        stage_timings.append(
            (
                "4b. DayofMonth Validation Ablation & Model Locking (src/ablation_dayofmonth.py)",
                _run_stage("4b. DayofMonth Validation Ablation & Model Locking", abl_cmd, env),
            )
        )

        # 5. One-Time Final Test Evaluation (src/final_test_eval.py)
        if args.run_final_test or args.sample:
            final_cmd = [
                py,
                "src/final_test_eval.py",
                "--processed-dir",
                str(processed_dir),
                "--reports-dir",
                str(reports_dir),
                "--fig-dir",
                str(fig_dir),
                "--output-json",
                str(final_test_json),
                "--n-bootstrap",
                "50" if args.sample else "1000",
            ]
            stage_timings.append(
                (
                    "5. One-Time Final Test Evaluation (src/final_test_eval.py)",
                    _run_stage("5. One-Time Final Test Evaluation", final_cmd, env),
                )
            )
        else:
            print(
                "\n[HOLDOUT LOCKED] Skipping src/final_test_eval.py "
                "(pass --run-final-test to unlock test.parquet)."
            )

    except RuntimeError as exc:
        print(f"\n[PIPELINE ERROR] {exc}", file=sys.stderr)
        return 1

    total_sec = time.perf_counter() - t_pipeline0
    print(f"\n{'=' * 78}")
    print(f"PIPELINE COMPLETED SUCCESSFULLY ({'SAMPLE' if args.sample else 'FULL'} MODE) in {total_sec:.2f}s")
    for name, sec in stage_timings:
        print(f"  - {name:70s}: {sec:6.2f}s")
    print(f"{'=' * 78}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

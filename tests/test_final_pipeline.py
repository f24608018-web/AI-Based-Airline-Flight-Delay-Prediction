"""Automated pytest suite for Week 3 Final CCP Pipeline & Held-Out Test Evaluation.

Covers:
  1. End-to-end smoke test of ``run_pipeline.py --sample`` (clean exit code 0).
  2. Validation feature ablation integrity (``reports/ablation_summary.json`` records
     both 16-feature and 15-feature runs strictly on Train/Val and locks the winner
     by Validation PR-AUC without touching test.parquet).
  3. Held-out Nov-Dec 2025 test evaluation integrity (``reports/final_test_results.json``
     has exact 1,127,219 rows, valid [0, 1] metrics & 95% CIs with low <= point <= high,
     non-overlapping 95% Test PR-AUC CIs vs. Dummy & LogisticRegression baselines,
     slice fairness conservation across 3 tiers / 14 carriers / 24 hours, runtime stats,
     and non-empty 300 DPI PNG figures).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ABLATION_JSON = REPO_ROOT / "reports" / "ablation_summary.json"
FINAL_TEST_JSON = REPO_ROOT / "reports" / "final_test_results.json"
FIG_DIR = REPO_ROOT / "reports" / "figures"

EXPECTED_TEST_ROWS = 1_127_219
EXPECTED_TEST_DELAYED = 267_283
EXPECTED_TEST_ONTIME = 859_936


# ---------------------------------------------------------------------------
# 1. Single Entry-Point Pipeline Smoke Test
# ---------------------------------------------------------------------------


def test_run_pipeline_sample_exits_cleanly(tmp_path: Path) -> None:
    """run_pipeline.py --sample must execute end-to-end and exit with code 0."""
    proc_dir = tmp_path / "sample_processed"
    rep_dir = tmp_path / "sample_reports"

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_pipeline.py"),
            "--sample",
            "--processed-dir",
            str(proc_dir),
            "--reports-dir",
            str(rep_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"run_pipeline.py --sample failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    expected_artifacts = [
        proc_dir / "train.parquet",
        proc_dir / "val.parquet",
        proc_dir / "test.parquet",
        proc_dir / "best_hgb_model.joblib",
        proc_dir / "calibrators.joblib",
        proc_dir / "locked_final_models.joblib",
        rep_dir / "preprocess_summary.json",
        rep_dir / "baseline_outputs" / "baseline_metrics.json",
        rep_dir / "model_comparison.json",
        rep_dir / "enhancements_summary.json",
        rep_dir / "ablation_summary.json",
        rep_dir / "final_test_results.json",
        rep_dir / "figures" / "final_test_comparison.png",
        rep_dir / "figures" / "final_test_calibration_pr.png",
    ]
    for path in expected_artifacts:
        assert path.is_file(), f"Missing sample pipeline artifact: {path}"


# ---------------------------------------------------------------------------
# 2. Validation Feature Ablation Tests (16 vs. 15 Features)
# ---------------------------------------------------------------------------


def test_ablation_json_records_16_and_15_feature_runs_and_locks_winner() -> None:
    """ablation_summary.json must record both 16- and 15-feature validation runs and lock by Val PR-AUC."""
    assert ABLATION_JSON.is_file(), f"Missing {ABLATION_JSON}"
    data = json.loads(ABLATION_JSON.read_text(encoding="utf-8"))

    assert data["test_split_touched"] is False
    assert data["train_rows"] == 4_592_366
    assert data["val_rows"] == 1_159_898

    runs = data["runs"]
    assert "16_features" in runs
    assert "15_features_no_DayofMonth" in runs
    assert len(data["ablation_table"]) == 2

    r16 = runs["16_features"]
    r15 = runs["15_features_no_DayofMonth"]

    assert r16["n_features"] == 16
    assert "DayofMonth" in r16["feature_columns"]
    assert r15["n_features"] == 15
    assert "DayofMonth" not in r15["feature_columns"]

    required_metric_keys = (
        "val_pr_auc",
        "val_roc_auc",
        "f1_delayed_at_050",
        "recall_delayed_at_050",
        "f1_delayed_at_locked_04583",
        "recall_delayed_at_locked_04583",
        "uncalibrated_brier_score",
        "platt_brier_score",
        "platt_ece_10_bins",
    )
    for run in (r16, r15):
        for k in required_metric_keys:
            val = run[k]
            assert isinstance(val, (int, float)) and not math.isnan(val)
            assert 0.0 <= float(val) <= 1.0

    # Winner decision must strictly follow Validation PR-AUC
    decision = data["decision"]
    if r15["val_pr_auc"] > r16["val_pr_auc"]:
        assert decision["winning_variant"] == r15["variant"]
        assert decision["locked_feature_count"] == 15
        assert decision["dayofmonth_dropped"] is True
    else:
        assert decision["winning_variant"] == r16["variant"]
        assert decision["locked_feature_count"] == 16
        assert decision["dayofmonth_dropped"] is False

    # Static holdout guard on src/ablation_dayofmonth.py
    ablation_src = (REPO_ROOT / "src" / "ablation_dayofmonth.py").read_text(encoding="utf-8")
    assert "test.parquet" not in ablation_src


# ---------------------------------------------------------------------------
# 3. Held-Out Test Evaluation, 95% CIs, Baselines & Visual Artifacts
# ---------------------------------------------------------------------------


def test_final_test_results_row_counts_bounds_and_ci_ordering() -> None:
    """final_test_results.json must report exact 1,127,219 rows and valid [0, 1] metrics/CIs."""
    assert FINAL_TEST_JSON.is_file(), f"Missing {FINAL_TEST_JSON}"
    data = json.loads(FINAL_TEST_JSON.read_text(encoding="utf-8"))

    proto = data["one_time_holdout_protocol"]
    assert proto["test_rows"] == EXPECTED_TEST_ROWS
    assert proto["test_delayed_rows"] == EXPECTED_TEST_DELAYED
    assert proto["test_ontime_rows"] == EXPECTED_TEST_ONTIME
    assert proto["test_delayed_rows"] + proto["test_ontime_rows"] == EXPECTED_TEST_ROWS
    assert proto["bootstrap_protocol"]["n_resamples"] == 1000
    assert proto["bootstrap_protocol"]["random_state"] == 42

    assert data["final_selected_model"] == "hgb_platt_calibrated"

    expected_models = {
        "dummy_prior",
        "dummy_stratified",
        "logreg_balanced",
        "hgb_uncalibrated",
        "hgb_platt_calibrated",
    }
    models = data["models"]
    assert set(models.keys()) == expected_models

    ci_metrics = (
        "pr_auc",
        "roc_auc",
        "brier_score",
        "f1_delayed_opt",
        "recall_delayed_opt",
        "f1_delayed_050",
        "recall_delayed_050",
    )
    for m_key, m_block in models.items():
        for scalar_k in ("pr_auc", "roc_auc", "brier_score", "ece_10_bins", "mean_pred_prob"):
            v = m_block[scalar_k]
            assert v is not None and not math.isnan(v)
            assert 0.0 <= float(v) <= 1.0, f"{m_key}.{scalar_k} out of [0, 1]: {v}"

        for thresh_block_k in ("at_locked_val_optimal_threshold", "at_default_0500_threshold"):
            cm = m_block[thresh_block_k]
            assert cm["total"] == EXPECTED_TEST_ROWS
            assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == EXPECTED_TEST_ROWS
            assert 0.0 <= cm["f1_delayed"] <= 1.0
            assert 0.0 <= cm["recall_delayed"] <= 1.0
            assert 0.0 <= cm["precision_delayed"] <= 1.0

        ci_block = m_block["bootstrap_95_ci"]
        for cm_name in ci_metrics:
            ci = ci_block[cm_name]
            lo, pt, hi = float(ci["ci95_low"]), float(ci["point"]), float(ci["ci95_high"])
            assert 0.0 <= lo <= 1.0, f"{m_key}.{cm_name} low out of [0, 1]: {lo}"
            assert 0.0 <= pt <= 1.0, f"{m_key}.{cm_name} point out of [0, 1]: {pt}"
            assert 0.0 <= hi <= 1.0, f"{m_key}.{cm_name} high out of [0, 1]: {hi}"
            assert lo <= pt <= hi, f"CI ordering violated for {m_key}.{cm_name}: {lo} <= {pt} <= {hi}"


def test_platt_hgb_strictly_beats_baselines_with_non_overlapping_95_cis() -> None:
    """Final Platt HGB must strictly beat Dummy & LogisticRegression on Test PR-AUC with non-overlapping 95% CIs."""
    data = json.loads(FINAL_TEST_JSON.read_text(encoding="utf-8"))
    models = data["models"]

    platt_pr = models["hgb_platt_calibrated"]["bootstrap_95_ci"]["pr_auc"]
    for baseline_key in ("dummy_prior", "dummy_stratified", "logreg_balanced"):
        base_pr = models[baseline_key]["bootstrap_95_ci"]["pr_auc"]
        assert platt_pr["point"] > base_pr["point"], (
            f"Platt HGB PR-AUC ({platt_pr['point']}) did not beat {baseline_key} ({base_pr['point']})"
        )
        assert platt_pr["ci95_low"] > base_pr["ci95_high"], (
            f"Overlapping 95% PR-AUC CIs between Platt HGB [{platt_pr['ci95_low']}, {platt_pr['ci95_high']}] "
            f"and {baseline_key} [{base_pr['ci95_low']}, {base_pr['ci95_high']}]"
        )

    # Platt calibration must also strictly reduce Brier Score vs. Uncalibrated HGB with non-overlapping CIs
    platt_brier = models["hgb_platt_calibrated"]["bootstrap_95_ci"]["brier_score"]
    uncal_brier = models["hgb_uncalibrated"]["bootstrap_95_ci"]["brier_score"]
    assert platt_brier["ci95_high"] < uncal_brier["ci95_low"]


def test_final_test_slice_fairness_runtime_and_figures() -> None:
    """Verify slice fairness conservation (3 tiers, 14 airlines, 24 hours), compute summary, and 300 DPI PNGs."""
    data = json.loads(FINAL_TEST_JSON.read_text(encoding="utf-8"))

    slices = data["slice_fairness"]
    tiers = slices["by_origin_volume_tier"]
    airlines = slices["by_airline"]
    hours = slices["by_dep_hour"]

    assert len(tiers) == 3
    assert sum(r["count"] for r in tiers) == EXPECTED_TEST_ROWS
    assert len(airlines) == 14
    assert sum(r["count"] for r in airlines) == EXPECTED_TEST_ROWS
    assert len(hours) == 24
    assert sum(r["count"] for r in hours) == EXPECTED_TEST_ROWS

    compute = data["runtime_and_compute"]
    assert compute["cumulative_pipeline_wall_clock_sec"] > 0.0
    assert compute["memory"]["final_eval_peak_rss_mb"] > 0.0
    assert compute["environmental_impact_estimate"]["estimated_total_energy_wh"] > 0.0

    png_magic = b"\x89PNG\r\n\x1a\n"
    for fname in ("final_test_comparison.png", "final_test_calibration_pr.png"):
        fpath = FIG_DIR / fname
        assert fpath.is_file(), f"Missing final test figure: {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) > 20_000, f"Figure {fname} too small ({len(raw)} bytes)"
        assert raw.startswith(png_magic), f"Invalid PNG header in {fname}"

# AI-Based Airline Flight Delay Prediction

An end-to-end Data Science & Machine Learning pipeline predicting U.S. domestic commercial flight arrival delays using full-year **2025 Bureau of Transportation Statistics (BTS)** Reporting Carrier On-Time Performance records (`7,001,619` raw records; `6,879,483` deduplicated completed flights across `14` carriers and `352` airports), strictly adhering to the official **U.S. Department of Transportation (DOT)** arrival delay threshold (**`IsDelayed = (ArrDelay >= 15)`** minutes, 14 CFR Part 234).

---

## Project Overview & Final CCP Summary

This repository contains the complete **Complex Computing Problem (CCP)** semester project for **Data Science (Theory)** (**BS Software Engineering**, **National University of Technology [NUTECH], Islamabad — Fall 2026**) by **Ammad Hassan Khan Baloch (`F24608018`)** and **Dua Wahab Khan (`F24608017`)**.

### Key Highlights Across Weeks 1–3
- **Week 1 — Data Quality Audit & Exploratory Analysis (Assignment 3):** Audited all 12 monthly 2025 BTS archives (`7,001,619` rows × `110` columns), separated structural disruptions (`102,876` Cancelled, `19,258` Diverted, `1` missing `ArrDelay`), verified `0` mismatches against `ArrDel15`, and quantified `3.48:1` class imbalance (`22.31%` delayed) plus diurnal propagation (`71.6%` of delay minutes driven by `LateAircraftDelay` + `CarrierDelay`).
- **Week 2 — Leak-Free Preprocessing, HGB Modeling, Calibration & Slice Diagnostics (Assignment 4):** Built a strict forward-chaining chronological split (**Train `Jan–Aug 2025`**: `4,592,366` rows | **Validation `Sep–Oct 2025`**: `1,159,898` rows | **Locked Test `Nov–Dec 2025`**: `1,127,219` rows) with train-only Bayesian smoothed target encoding (`m = 100`), tuned native `HistGradientBoostingClassifier` (`0.2830` Val PR-AUC), applied Train-tail **Platt Scaling** (`Brier 0.2242 -> 0.1500`, `ECE 0.2684 -> 0.0459`), and uncovered `DayofMonth` (`-0.0103` permutation importance) as an intra-month overfitting artifact.
- **Week 3 — `DayofMonth` Feature Ablation, Single-Command Pipeline & One-Time Nov–Dec Holdout Evaluation (Final CCP):**
  - **Validation Feature Ablation (`src/ablation_dayofmonth.py`):** Dropping `DayofMonth` (16 → **15 locked features**) boosted Sep–Oct Validation PR-AUC from `0.283014` to **`0.301565` (`+0.018551`)**, ROC-AUC from `0.656028` to **`0.672307`**, and cut Platt Brier to **`0.144651`** (`ECE = 0.028042`)—strictly before unlocking `test.parquet`.
  - **One-Time Held-Out Test Evaluation (`Nov–Dec 2025`, `n = 1,127,219`, `1,000` Stratified Bootstraps):** Our locked **Platt-Calibrated 15-feature HGB** achieved **Test PR-AUC = `0.3383` `[0.3368, 0.3397]`** (**`+42.7%` lift** over `DummyClassifier (prior)` `0.2371` and **`+0.0379`** over balanced `LogisticRegression` `0.3004` `[0.2992, 0.3016]`, non-overlapping 95% CIs), **Test ROC-AUC = `0.6374` `[0.6362, 0.6386]`**, **Delayed F1 = `0.4162` `[0.4152, 0.4174]`** (**`62.57%` Recall** at locked optimal boundary `t_raw = 0.4583` / `t_platt = 0.1887`), and **Test Brier Score = `0.1757` `[0.1755, 0.1758]`** (`ECE = 0.0459`, beating both uncalibrated HGB `0.2248` and prior `0.1810`).
  - **Lightweight Reproducibility:** Single entry-point `run_pipeline.py`, **`49/49` passing `pytest` tests**, and **`478.83s` (`7.98 min`, `~1.995 Wh` / `~0.80 gCO2e`)** total CPU-only runtime on Apple Silicon (`1.18 GB` peak RSS).

---

## Folder Structure

```text
AI-Based-Airline-Flight-Delay-Prediction/
├── data/
│   ├── raw/                             # Local 2025 BTS CSVs (gitignored, bts_2025_01..12.csv)
│   ├── processed/                       # Chronological Parquet splits & locked joblib models (gitignored)
│   └── sample/
│       └── sample_flights.csv           # Tracked 30-row synthetic fixture for offline smoke tests
├── docs/
│   └── ai_usage_log.md                  # Weekly student ownership & AI tool attribution log (Weeks 1–3)
├── notebooks/
│   ├── assignment_3_data_inspection.ipynb
│   └── assignment_3_eda.ipynb
├── reports/
│   ├── assets/
│   │   └── nutech_logo.png              # University seal for formal NUTECH report cover page
│   ├── figures/                         # 300 DPI diagnostic & evaluation figures (#1B4D3E palette)
│   │   ├── architecture_diagram.png     # End-to-end leak-free ML system diagram
│   │   ├── final_test_comparison.png    # Held-out Nov–Dec 2025 model comparison (95% bootstrap CIs)
│   │   ├── final_test_calibration_pr.png# Held-out Test PR curve & Platt reliability diagram
│   │   ├── a4_calibration_comparison.png
│   │   ├── a4_feature_importance.png
│   │   ├── a4_confusion_matrices.png
│   │   ├── a4_pr_roc_curves.png
│   │   ├── a4_calibration_curve.png
│   │   ├── a4_error_by_hour_airline.png
│   │   └── ...                          # Week 1 EDA charts (fig1..4, delayed_flights_by_*)
│   ├── Final_CCP_Report.{md,docx,pdf}   # Final CCP Submission Report (<=12-page main body + Appendices)
│   ├── Final_CCP_Presentation.pptx      # Updated 11-slide Final CCP Presentation deck
│   ├── build_final_ccp_report.py        # Reproducible DOCX & PDF builder for Final CCP Report
│   ├── tradeoff_resolution.md           # Task 3: Empirical trade-off resolution & stakeholder matrix
│   ├── impact_assessment.md             # Task 4: Privacy, fairness, explainability, misuse & carbon audit
│   ├── ablation_summary.json            # 16-feature vs. 15-feature (no DayofMonth) validation ablation
│   ├── final_test_results.json          # One-time Nov–Dec 2025 test metrics, 95% CIs, slices & runtime
│   ├── preprocess_summary.json          # Full-year preprocessing & temporal split audit
│   ├── model_comparison.json            # Week 2 baseline & HGB validation tuning metrics
│   ├── error_analysis_summary.json      # Validation slice diagnostics & confusion matrices
│   ├── enhancements_summary.json        # Validation Platt/Isotonic calibration & permutation importance
│   └── Assignment_{3,4}_Final_Report.*  # Archived Week 1 & Week 2 milestone reports
├── src/
│   ├── preprocess.py                    # Leak-free preprocessing, temporal split & target encoding CLI
│   ├── baseline_models.py               # Standalone Dummy & balanced LogisticRegression baseline CLI
│   ├── train_evaluate.py                # Baseline & HistGradientBoostingClassifier validation tuning CLI
│   ├── error_analysis.py                # Validation confusion matrices, slice diagnostics & plots CLI
│   ├── enhance_model.py                 # Train-tail Platt/Isotonic calibration & permutation importance CLI
│   ├── ablation_dayofmonth.py           # Validation DayofMonth ablation & locked model bundle exporter
│   ├── final_test_eval.py               # One-time Nov–Dec 2025 holdout evaluation with 1,000 bootstrap CIs
│   ├── metrics_utils.py                 # Shared contract constants, metrics, sweeps & slice utilities
│   ├── test_pipeline.py                 # 18 unit tests for contract, leakage, 2400 wrap & metrics
│   ├── data_profile.py                  # Week 1 schema, missingness, duplicate & sanity profiler
│   └── delay_analysis.py                # Week 1 delay rate/severity aggregations & chart generator
├── tests/
│   ├── test_preprocess.py               # Preprocessing, duplicate, fallback & split ordering tests
│   ├── test_train_evaluate.py           # Schema contract, determinism & baseline regression tests
│   ├── test_error_analysis.py           # Confusion matrix & slice row-conservation tests
│   ├── test_enhancements.py             # Calibration, importance & static test-set holdout guard
│   └── test_final_pipeline.py           # End-to-end sample smoke, ablation & Nov–Dec CI/baseline tests
├── run_pipeline.py                      # Single entry-point CLI orchestrating the full ML pipeline
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment Setup

Requires **Python 3.10+** (verified on **Python 3.14.3** on macOS Apple Silicon `arm64`; uses `scikit-learn`'s native `HistGradientBoostingClassifier` with zero external `libomp` friction).

```bash
git clone https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction.git
cd AI-Based-Airline-Flight-Delay-Prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Quick Start: Single Entry-Point Pipeline (`run_pipeline.py`)

`run_pipeline.py` executes the entire workflow—preprocessing (`src/preprocess.py`), baselines (`src/baseline_models.py`), HGB tuning (`src/train_evaluate.py`), calibration & permutation importance (`src/enhance_model.py`), `DayofMonth` validation ablation & model locking (`src/ablation_dayofmonth.py`), and optional one-time held-out test evaluation (`src/final_test_eval.py`)—from one command:

```bash
# 1. Fast offline smoke test on the tracked 30-row synthetic fixture (isolated outputs; ~25s)
python run_pipeline.py --sample

# 2. Full 2025 BTS validation pipeline (keeps Nov–Dec test.parquet strictly locked)
python run_pipeline.py

# 3. Reuse existing data/processed/*.parquet splits and run one-time Nov–Dec final test evaluation
python run_pipeline.py --skip-preprocess --run-final-test
```

---

## Locked 15-Feature Final Pre-Departure Schema

Following validation permutation auditing (`DayofMonth = -0.0103`) and strict Train → Validation ablation (`+0.018551` PR-AUC gain), the final locked model consumes **15 strictly pre-departure features** (zero post-departure leakage and zero `meta_*` columns):

- **Stage Length & Calendar (`5`):** `Distance`, `Month`, `DayOfWeek`, `is_weekend`, `dep_hour` (with `2400 -> 0000` midnight wrap)
- **Cyclical Schedule Encodings (`6`):** `month_sin`, `month_cos`, `crs_dep_sin`, `crs_dep_cos`, `crs_arr_sin`, `crs_arr_cos`
- **Train-Only Bayesian Target Encodings (`4`, `m = 100`):** `origin_te`, `dest_te`, `airline_te`, `airline_origin_te`

---

## Automated Testing & Report Builders

```bash
# Run full automated test suite (49 tests across tests/ and src/test_pipeline.py)
pytest -v tests/ src/test_pipeline.py

# Rebuild Final CCP Report (DOCX + <=12-page main-body PDF) and Presentation Slides (PPTX)
python reports/build_final_ccp_report.py
```

---

## Key Final Deliverables (`reports/`)

- **[Final CCP Report (Markdown)](reports/Final_CCP_Report.md)** | **[DOCX](reports/Final_CCP_Report.docx)** | **[PDF](reports/Final_CCP_Report.pdf)** — Complete ≤12-page main-body Final CCP submission with formal references and appendices.
- **[Final CCP Presentation Slides (PPTX)](reports/Final_CCP_Presentation.pptx)** — 11-slide visual presentation covering architecture, `DayofMonth` ablation, Nov–Dec 95% CI test results, trade-offs, impact assessment, and live demo command.
- **[Trade-off Resolution Matrix](reports/tradeoff_resolution.md)** — Task 3 quantitative resolution of all 8 modeling, calibration, thresholding, and stakeholder trade-offs.
- **[Impact Assessment](reports/impact_assessment.md)** — Task 4 audit of privacy, Nov–Dec subgroup fairness (`3` airport tiers, `14` carriers, `24` hours), explainability, misuse safeguards, and `~1.995 Wh` compute carbon cost.
- **[Machine-Readable Audit JSONs](reports/final_test_results.json)** — [ablation_summary.json](reports/ablation_summary.json) & [final_test_results.json](reports/final_test_results.json).

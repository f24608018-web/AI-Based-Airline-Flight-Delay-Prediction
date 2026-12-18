# AI-Based Airline Flight Delay Prediction

An end-to-end Data Science & Machine Learning project analyzing U.S. commercial domestic flight delays using **Bureau of Transportation Statistics (BTS)** Reporting Carrier On-Time Performance records, strictly adhering to the official **U.S. Department of Transportation (DOT)** arrival delay threshold (**`ArrDelay >= 15`** minutes).

---

## Project Overview & Data Science Course Scope

This repository contains our **Data Science semester project** for the **Data Science (Theory)** course (**BS Software Engineering**, **National University of Technology (NUTECH), Islamabad**).

Within **Assignment 3**, our team focuses on:
- **Exploratory Data Analysis & Data Quality Auditing:** Inspecting the full-year 2025 BTS Prezipped dataset (`data/raw/bts_2025_01.csv`–`bts_2025_12.csv`, `7,001,619` rows × `110` columns; `6,879,484` completed flights across `352` airports and `14` carriers), verifying structural missingness (`102,876` Cancelled / `19,258` Diverted), checking duplicates, and quantifying moderate class imbalance (`3.48:1`; `22.31%` delayed vs. `77.69%` on-time) across airlines, departure hours, and months.
- **Reproducible CLI Pipelines:** Standalone Python scripts (`src/data_profile.py` and `src/delay_analysis.py`) supporting both single-month CSVs (validated on January 2025: `539,747` rows, `18.79%` delayed) and multi-file directories (`data/raw/`), with automatic schema compatibility for both real 2025 BTS CamelCase columns (`ArrDelay`, `Reporting_Airline`, `CRSDepTime`, etc.) and the synthetic uppercase test fixture (`data/sample/sample_flights.csv`).
- **Foundational Modeling Readiness:** Formal problem formulation, stakeholder and ethical/bias analysis, data source documentation (distinguishing active 2025 BTS data from planned NOAA weather integration), and leakage-free feature separation to prepare for downstream AI delay prediction models.

---

## Folder Structure

```text
AI-Based-Airline-Flight-Delay-Prediction/
├── data/
│   ├── raw/                             # Local 2025 BTS CSVs (gitignored, bts_2025_01..12.csv)
│   ├── processed/                       # Cleaned / engineered feature tables (gitignored)
│   └── sample/
│       └── sample_flights.csv           # 30-row synthetic fixture for fast CLI verification
├── docs/
│   └── ai_usage_log.md                  # Detailed weekly AI tool usage and attribution log
├── notebooks/
│   ├── assignment_3_data_inspection.ipynb
│   └── assignment_3_eda.ipynb
├── reports/
│   ├── assets/
│   │   └── nutech_logo.png              # University seal used on formal report cover page
│   ├── figures/                         # Publication-clean PNG visualizations (300 DPI)
│   │   ├── delayed_flights_by_airline.png
│   │   ├── delayed_flights_by_month.png
│   │   ├── fig1_delayed_vs_ontime.png
│   │   ├── fig2_avg_delay_by_airline.png
│   │   ├── fig3_delay_by_departure_hour.png
│   │   ├── fig4_arrival_delay_distribution.png
│   │   ├── a4_confusion_matrices.png
│   │   ├── a4_pr_roc_curves.png
│   │   ├── a4_calibration_curve.png
│   │   ├── a4_error_by_hour_airline.png
│   │   ├── a4_calibration_comparison.png
│   │   └── a4_feature_importance.png
│   ├── problem_formulation.md           # Objectives, scope, assumptions (`ArrDelay >= 15`), risks
│   ├── stakeholder_analysis.md          # Stakeholder map, conflict matrix, ethics & bias
│   ├── data_sources.md                  # 2025 BTS schema, planned NOAA weather, sample fixture
│   ├── data_quality_report.md           # Dataset inspection & quality assessment
│   ├── additional_analysis.md           # Independent 2025 BTS CLI findings & summary tables
│   ├── data_preparation.md              # Assignment 4 temporal split, leakage & feature engineering
│   ├── modeling_results.md              # Assignment 4 validation results, error analysis & calibration
│   ├── preprocess_summary.json          # Machine-readable preprocessing & split audit
│   ├── model_comparison.json            # Baseline & HGB tuning validation metrics
│   ├── error_analysis_summary.json      # Slice diagnostics & confusion matrices
│   └── enhancements_summary.json        # Platt/Isotonic calibration & permutation importance
├── src/
│   ├── data_profile.py                  # Automated dataset schema, missingness, duplicate & sanity profiler
│   ├── delay_analysis.py                # Delay rate/severity aggregations + standalone chart generator
│   ├── preprocess.py                    # Leak-free preprocessing, temporal splits & target encoding CLI
│   ├── train_evaluate.py                # Baseline & HistGradientBoostingClassifier tuning CLI
│   ├── error_analysis.py                # Validation confusion matrices, slice diagnostics & plots CLI
│   └── enhance_model.py                 # Post-hoc Platt/Isotonic calibration & permutation importance CLI
├── tests/
│   ├── test_preprocess.py               # Unit, leakage, determinism & regression tests (Module 2)
│   ├── test_train_evaluate.py           # Contract, determinism & baseline regression tests (Module 3)
│   ├── test_error_analysis.py           # Artifact, conservation & metric sanity tests (Module 4)
│   └── test_enhancements.py             # Calibration, importance & test-set holdout guard tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment Setup

Requires **Python 3.10+** (developed and verified on **Python 3.14.3** on macOS arm64; uses `scikit-learn`'s native `HistGradientBoostingClassifier` with built-in OpenMP support).

1. **Clone the repository and switch to the active working branch:**
   ```bash
   git clone https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction.git
   cd AI-Based-Airline-Flight-Delay-Prediction
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install project dependencies (`pandas`, `numpy`, `matplotlib`, `seaborn`, `jupyter`, `ipykernel`):**
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* Register the virtual environment kernel for Jupyter:
   ```bash
   python -m ipykernel install --user --name flight-delay-ds --display-name "Python (flight-delay-ds)"
   ```

---

## How to Run Scripts & Notebooks

### 1. Automated CLI Scripts (`src/`)
Both scripts accept either a **single CSV file** or a **directory of monthly CSVs** (e.g., `data/raw/`) and automatically support both 2025 BTS CamelCase and uppercase sample column names:

- **Dataset Profiling (`src/data_profile.py`):**
  ```bash
  # Profile the real 2025 BTS dataset directory
  python src/data_profile.py --data data/raw

  # Profile the synthetic sample fixture (default) and optionally export to text
  python src/data_profile.py --data data/sample/sample_flights.csv --output reports/profile_summary.txt
  ```

- **Delay Analysis & Standalone Charts (`src/delay_analysis.py`):**
  ```bash
  # Compute overall, airline, hourly & monthly metrics on 2025 BTS data and save charts
  python src/delay_analysis.py --data data/raw --fig-dir reports/figures

  # Run on the synthetic sample fixture
  python src/delay_analysis.py --data data/sample/sample_flights.csv --fig-dir reports/figures
  ```

### 2. Jupyter Notebooks (`notebooks/`)
Place the BTS monthly CSV file(s) in `data/raw/` (e.g., `bts_2025_01.csv`), then launch Jupyter from the repository root:
```bash
jupyter notebook
```
Run in order:
1. [notebooks/assignment_3_data_inspection.ipynb](notebooks/assignment_3_data_inspection.ipynb)
2. [notebooks/assignment_3_eda.ipynb](notebooks/assignment_3_eda.ipynb)

### 3. Assignment 4 End-to-End Modeling & Verification Pipeline (`src/` + `tests/`)
Run the Assignment 4 pipeline in exact sequential order from the repository root (note: the Nov–Dec 2025 holdout split in `data/processed/` remains strictly locked for Week 3 final evaluation):

```bash
# 1. Build leak-free temporal splits (Train Jan–Aug, Val Sep–Oct, Test Nov–Dec) + 16 features
python src/preprocess.py --input-dir data/raw --output-dir data/processed
#    Outputs: data/processed/{train,val,test}.parquet, encoders.joblib, reports/preprocess_summary.json

# 2. Train reference baselines & tune HistGradientBoostingClassifier on Train -> Validation
python src/train_evaluate.py
#    Outputs: data/processed/best_hgb_model.joblib, val_predictions.parquet, reports/model_comparison.json

# 3. Run Validation error analysis, slice diagnostics & 4 diagnostic 300 DPI plots
python src/error_analysis.py
#    Outputs: reports/error_analysis_summary.json, reports/figures/a4_{confusion_matrices,pr_roc_curves,calibration_curve,error_by_hour_airline}.png

# 4. Run post-hoc Platt/Isotonic calibration (Train-tail fit) & 5-repeat permutation importance
python src/enhance_model.py
#    Outputs: data/processed/calibrators.joblib, reports/enhancements_summary.json, reports/figures/a4_{calibration_comparison,feature_importance}.png

# 5. Execute the full automated pytest verification suite (unit, leakage, determinism, holdout guard)
pytest -v tests/
```

---

## Reports & Documentation

- **[Problem Formulation](reports/problem_formulation.md)** — Problem statement, Assignment 3 & modeling objectives, operational assumptions (`ArrDelay >= 15`), constraints, and success criteria.
- **[Stakeholder & Ethics Analysis](reports/stakeholder_analysis.md)** — Airline/airport/passenger/regulator mapping, competing interests matrix, geographic confounding, and cancellation exclusion bias.
- **[Data Sources & Schema](reports/data_sources.md)** — Full-year 2025 BTS Prezipped schema (`7,001,619` rows), leakage boundaries, planned NOAA weather integration, and synthetic test fixture notes.
- **[Data Quality Report](reports/data_quality_report.md)** — Comprehensive data quality audit across all 12 monthly 2025 BTS files (`bts_2025_01.csv`–`bts_2025_12.csv`, `7,001,619` rows).
- **[Additional Exploratory Analysis](reports/additional_analysis.md)** — Full-year 2025 (`6,879,484` completed flights, `22.31%` delayed) and January 2025 single-month benchmark (`522,269` completed flights, `18.79%` delayed) CLI metrics and carrier/hourly/monthly tables.
- **[Assignment 3 Final Report](reports/Assignment_3_Final_Report.md)** — Submission-ready consolidated Assignment 3 report (also exported as `.docx` and `.pdf`).
- **[Assignment 4 Data Preparation](reports/data_preparation.md)** — Leak-free 2025 BTS preprocessing, chronological Train/Val/Test split audit, and 16-feature inventory.
- **[Assignment 4 Modeling Results & Error Analysis](reports/modeling_results.md)** — Validation model comparison, threshold trade-offs, airline/hourly/volume-tier slice diagnostics, Platt/Isotonic calibration, and permutation feature importance.

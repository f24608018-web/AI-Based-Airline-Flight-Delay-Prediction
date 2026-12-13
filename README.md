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
│   │   └── fig4_arrival_delay_distribution.png
│   ├── problem_formulation.md           # Objectives, scope, assumptions (`ArrDelay >= 15`), risks
│   ├── stakeholder_analysis.md          # Stakeholder map, conflict matrix, ethics & bias
│   ├── data_sources.md                  # 2025 BTS schema, planned NOAA weather, sample fixture
│   ├── data_quality_report.md           # Dataset inspection & quality assessment
│   └── additional_analysis.md           # Independent 2025 BTS CLI findings & summary tables
├── src/
│   ├── data_profile.py                  # Automated dataset schema, missingness, duplicate & sanity profiler
│   └── delay_analysis.py                # Delay rate/severity aggregations + standalone chart generator
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment Setup

Requires **Python 3.10+**.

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

---

## Reports & Documentation

- **[Problem Formulation](reports/problem_formulation.md)** — Problem statement, Assignment 3 & modeling objectives, operational assumptions (`ArrDelay >= 15`), constraints, and success criteria.
- **[Stakeholder & Ethics Analysis](reports/stakeholder_analysis.md)** — Airline/airport/passenger/regulator mapping, competing interests matrix, geographic confounding, and cancellation exclusion bias.
- **[Data Sources & Schema](reports/data_sources.md)** — Full-year 2025 BTS Prezipped schema (`7,001,619` rows), leakage boundaries, planned NOAA weather integration, and synthetic test fixture notes.
- **[Data Quality Report](reports/data_quality_report.md)** — Comprehensive data quality audit across all 12 monthly 2025 BTS files (`bts_2025_01.csv`–`bts_2025_12.csv`, `7,001,619` rows).
- **[Additional Exploratory Analysis](reports/additional_analysis.md)** — Full-year 2025 (`6,879,484` completed flights, `22.31%` delayed) and January 2025 single-month benchmark (`522,269` completed flights, `18.79%` delayed) CLI metrics and carrier/hourly/monthly tables.
- **[Assignment 3 Final Report](reports/Assignment_3_Final_Report.md)** — Submission-ready consolidated Assignment 3 report (also exported as `.docx` and `.pdf`).

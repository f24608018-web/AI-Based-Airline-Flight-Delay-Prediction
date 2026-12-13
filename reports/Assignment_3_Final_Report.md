# AI-Based Airline Flight Delay Prediction and Management System

**Course:** Data Science (Theory) — Fall 2026 — Assignment 03  
**University:** National University of Technology (NUTECH), Islamabad — Computer Science Department, Program: Software Engineering (Batch 2024)  
**Submitted To:** Ma’am Hafsa  
**Submitted By:** Ammad Hassan Khan Baloch (F24608018) & Dua Wahab Khan (F24608017)  
**Submission Date:** 13 December 2026  
**GitHub Repository:** https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction  

---

## Executive Summary

Flight delays impose severe operational, financial, and passenger-experience costs across commercial aviation. Following the official U.S. Department of Transportation (DOT) / Bureau of Transportation Statistics (BTS) standard (`ArrDelay >= 15` minutes), this report completes **Assignment 3 (Problem Definition, Data Understanding, Quality Auditing & Exploratory Data Analysis)** across the **full-year 2025 U.S. BTS Reporting Carrier On-Time Performance dataset** (**7,001,619** flight records across 12 monthly files, `110` columns, `2.95 GiB` on disk, covering 14 reporting airlines and 352 airports from `2025-01-01` to `2025-12-31`).

Across the **6,879,484** valid completed flights (after separating **102,876** cancelled flights, **19,258** diverted flights, and **1** completed flight missing arrival telemetry), **1,534,638 (22.31%)** arrived 15+ minutes late while **5,344,846 (77.69%)** arrived on time—yielding a **3.48 : 1** moderate class imbalance. Exploratory analysis establishes three high-signal drivers for downstream Assignment 4 modeling: (1) **diurnal propagation**, where delay rates climb **3.7×** from **8.85%** at `05:00` to **32.58%** at `19:00` alongside **Late Aircraft (`39.19%`)** and **Carrier (`32.45%`)** causes; (2) **carrier heterogeneity**, with mean arrival delays spanning `3.6×` across all 14 carriers (`OH`: `17.32 min` vs. `AS`: `4.80 min`); and (3) **strong seasonality**, peaking in **July (`28.89%`)** and **December (`26.77%`)** versus **September (`16.63%`)**.

---

## Section 1: Prior Work vs. New Work

All repository artifacts, empirical analyses, data audits, CLI pipelines, and visualizations in this submission were newly produced during Week 1 of Assignment 3 on top of the initial empty project skeleton (`17ea2a5`).

| Workstream / Deliverable | Prior State (Start of Week 1) | New Work Completed in Week 1 (Assignment 3) | Primary Artifacts & Owner |
|---|---|---|---|
| **Repository & Environment Setup** | Empty folder structure (`17ea2a5`) on `main` | Configured `dev` workflow, `.gitignore` protecting multi-GB raw CSV/ZIP files, `requirements.txt`, Python `3.14.3` `.venv`, and `flight-delay-ds` Jupyter kernel; merged PR #1 cleanly. | `.gitignore`, `requirements.txt`, `README.md` (Joint) |
| **Full-Year 2025 BTS Data Acquisition** | No raw datasets in `data/raw/` | Acquired and extracted all 12 Prezipped monthly 2025 BTS TranStats CSVs (`bts_2025_01.csv`–`bts_2025_12.csv`; `7,001,619` rows × `110` cols) plus a 30-row synthetic CI fixture (`data/sample/sample_flights.csv`). | `data/raw/` (gitignored), `data/sample/sample_flights.csv` |
| **Dataset Inspection & Data Quality Audit** | None | Built and executed 25-cell inspection notebook covering schema consistency (`110` cols), structural missingness (`122,135` null `ArrDelay`), exact/composite duplicates (`4` / `2,656`), validity/outlier checks, `3.48:1` imbalance, airport/carrier skew, and 12 leakage columns. | `notebooks/assignment_3_data_inspection.ipynb`, `reports/data_quality_report.md` (Ammad Hassan Khan Baloch (F24608018)) |
| **Exploratory Data Analysis & Visuals** | Empty placeholder notebook | Built and executed 20-cell EDA notebook (VS Code + Colab compatible) computing central tendency/spread, monthly trends, 4 publication-grade 300 DPI charts, inline interpretations, and 4 testable Assignment 4 hypotheses. | `notebooks/assignment_3_eda.ipynb`, `reports/figures/fig1..4.png` (Ammad Hassan Khan Baloch (F24608018)) |
| **Reproducible CLI Pipelines** | Empty `src/` directory | Implemented modular CLIs supporting single CSVs, multi-file directories (`data/raw/`), and both CamelCase & uppercase schemas; validated on Jan 2025 benchmark (`539,747` rows) and full-year 2025 (`7,001,619` rows), generating 2 standalone charts. | `src/data_profile.py`, `src/delay_analysis.py`, `reports/figures/delayed_flights_by_*.png` (Dua Wahab Khan (F24608017)) |
| **Foundational & Empirical Reports** | None | Authored formal problem formulation, stakeholder & ethics analysis, primary/planned NOAA data-source documentation, and empirical CLI analysis report harmonized to full-year 2025 metrics. | `reports/problem_formulation.md`, `stakeholder_analysis.md`, `data_sources.md`, `additional_analysis.md` (Dua Wahab Khan (F24608017)) |

### 1.1 Group Contributions Summary

| Member & Roll No. | Primary Deliverables | Responsibilities & Verification |
|---|---|---|
| **Ammad Hassan Khan Baloch (`F24608018`)** | `data/raw/bts_2025_01..12.csv`, `notebooks/assignment_3_data_inspection.ipynb`, `reports/data_quality_report.md`, `notebooks/assignment_3_eda.ipynb`, `reports/figures/fig1..4.png`, `reports/Assignment_3_Final_Report.{md,docx,pdf}` | Full-year 2025 BTS dataset acquisition & preprocessing, 25-cell data inspection notebook, data quality report, 20-cell EDA notebook, 4 primary 300 DPI figures, repository integration & final report compilation. |
| **Dua Wahab Khan (`F24608017`)** | `src/data_profile.py`, `src/delay_analysis.py`, `reports/figures/delayed_flights_by_{airline,month}.png`, `reports/problem_formulation.md`, `stakeholder_analysis.md`, `data_sources.md`, `additional_analysis.md` | Automated dataset profiling CLI (`src/data_profile.py`), delay analysis & chart CLI (`src/delay_analysis.py`), January 2025 benchmark validation, 2 standalone carrier/monthly charts, problem formulation, stakeholder analysis, data sources, and additional analysis reports. |
| **Joint** | `.gitignore`, `requirements.txt`, `README.md`, `docs/ai_usage_log.md`, PR #1 & `main` release | Repository structure, `.gitignore` & `requirements.txt` configuration, cross-review of full-year 2025 metrics, and final report verification. |

---

## Section 2 (Task 1): Problem Formulation and Scope

### 2.1 Data Science Problem Statement
Flight delays across the U.S. National Airspace System (NAS) create cascading operational disruptions across tightly coupled aircraft rotations (`LateAircraftDelay`), inflate carrier operating expenses (taxi queues, fuel burn, crew duty limits, passenger rebooking), and degrade itinerary reliability for travelers. Before training predictive models in Assignment 4, the team must systematically quantify baseline delay incidence, duration severity, structural disruptions (`Cancelled` / `Diverted`), and diurnal/seasonal risk patterns using strictly **pre-departure** flight schedule attributes so downstream models remain completely free of post-departure data leakage.

### 2.2 Machine Learning Formulation
1. **Primary Binary Classification Task:** Predict whether a scheduled, completed flight will arrive ≥ 15 minutes late under the official U.S. DOT/BTS rule:
   $$\text{IsDelayed} = \mathbb{1}(\text{ArrDelay} \ge 15) \in \{0, 1\}$$
   *(Verified 100% identical to BTS `ArrDel15` across all 6,879,484 completed flights.)*
   - **Class Definitions:** **Class `1` (Delayed)** corresponds to `ArrDelay >= 15` minutes, while **Class `0` (On-Time)** corresponds to `ArrDelay < 15` minutes (encompassing both early arrivals and minor delays of 1–14 minutes).
   - **Rationale for Binary Classification:** Formulating the primary task as binary classification directly aligns with the federal DOT/BTS 15-minute on-time performance standard and produces an actionable, discrete operational risk signal (`P(IsDelayed = 1)`) for passenger advisories, schedule buffering, and gate/crew allocation decisions.
2. **Secondary Severity Regression Task:** Predict continuous arrival delay duration (`ArrDelay` in minutes) for completed flights, supporting delay-buffer estimation alongside binary risk probability `P(IsDelayed = 1)`.
3. **Separate Disruption Tracking:** Model/report `Cancelled == 1` (`102,876` flights, `1.47%`) and `Diverted == 1` (`19,258` flights, `0.28%`) separately from `ArrDelay` rather than imputing arbitrary delays onto uncompleted flights.

### 2.3 In-Scope vs. Out-of-Scope Boundaries
- **In-Scope (Assignment 3):**
  - Full-year 2025 U.S. domestic scheduled commercial passenger flights in the BTS Prezipped Reporting Carrier On-Time Performance archive (`data/raw/bts_2025_01.csv`–`bts_2025_12.csv`, `7,001,619` records across 14 carriers and 352 airports), plus the January 2025 single-month CLI benchmark (`539,747` records) and 30-row synthetic test fixture (`data/sample/sample_flights.csv`).
  - Exploratory statistical profiling, data quality auditing, leakage boundary classification, and conceptual schema design for future **NOAA surface weather** integration.
- **Out-of-Scope (Assignment 3):**
  - International routes, non-reporting Part 135/charter operators, military/general aviation, and non-U.S. domestic aviation (e.g., Pakistani CAA/PIA operations—cannot generalize without local training data).
  - Live ADS-B telemetry, proprietary airline crew/maintenance logs, live NOAA data downloads/joins, and ML model training/hyperparameter tuning (deferred to Assignment 4).

### 2.4 Key Operational Assumptions, Constraints & Success Criteria
- **Assumptions:** `ArrDelay >= 15` is the sole binary delay threshold; `Cancelled == 1` or `Diverted == 1` flights have structurally undefined `ArrDelay` and are excluded from arrival-delay denominators while co-reported separately; `CRSDepTime` reflects local origin civil time (`HHMM` 24-hour format with `2400` mapped cleanly to Hour `0`).
- **Constraints:** Raw monthly CSVs consume `857.02 MB` in-memory per month (`~10+ GB` unfiltered for 12 months) and include a trailing empty column (`Unnamed: 109`), requiring explicit `usecols` filtering and compact dtypes; `77.69%` on-time vs. `22.31%` delayed (`3.48:1`) creates moderate class imbalance requiring PR-AUC/ROC-AUC/F1 evaluation rather than accuracy alone.
- **Success Criteria (Completed Assignment 3 vs. Planned Assignment 4 Targets):**
  - *Assignment 3 Completed Verification Criteria:* (1) Reproducible notebooks and `src/` CLI scripts execute cleanly across all 12 months (`6,879,484` completed flights) and on `sample_flights.csv`; (2) 100% consistent enforcement of `ArrDelay >= 15`; (3) complete audit of all quality, leakage, and skew risks; (4) publication-grade 300 DPI charts and concrete testable hypotheses ready for Assignment 4 modeling.
  - *Assignment 4 Measurable Predictive Performance Criterion (Planned):* Downstream predictive models will be evaluated strictly on **temporally held-out 2025 test flights** (using chronological train/validation/test splits) and benchmarked directly against simple baseline models—specifically a **stratified dummy/majority-class baseline** and a **carrier-and-route-only Logistic Regression baseline**. Because of the `3.48 : 1` class imbalance (`77.69%` on-time vs. `22.31%` delayed), models must be evaluated using imbalance-appropriate metrics—specifically **PR-AUC (primary metric)**, **Delayed-class F1-score**, and **Delayed-class Recall** (alongside **ROC-AUC** and **Brier Score** for probability calibration)—and demonstrate clear, statistically meaningful gains over both baselines before selection.

---

## Section 3 (Task 2): Stakeholder Analysis

### 3.1 Stakeholder Mapping Table

| Stakeholder Group | Role in Aviation Ecosystem | Primary Operational Interests | Key Metrics (`ArrDelay >= 15` Aligned) | Concrete Decisions Supported |
|---|---|---|---|---|
| **Traveling Passengers** | End consumers purchasing tickets & planning connections | Itinerary reliability, missed-connection avoidance, transparent carrier & time-of-day risk visibility | `P(ArrDelay >= 15)`, expected delay severity when delayed, cancellation rate (`Cancelled == 1`), morning vs. evening risk spread | Selecting early-morning (`05:00`–`07:00`) vs. peak-evening (`18:00`–`20:00`) flights, choosing reliable carriers/hubs, adding layover buffers |
| **Airlines & Network Operations Centers (NOCs)** | Schedule planners, dispatchers, and irregular-operations (IROPS) managers | Aircraft rotation integrity, gate/crew utilization, fuel burn, and delay/compensation cost reduction | Carrier `ArrDelay >= 15` rate, `LateAircraftDelay` share (`39.19%`), `CarrierDelay` (`32.45%`), hourly propagation slope, `Cancelled` rate | Adjusting scheduled block-time buffers by hour and season, pre-staging reserve aircraft/crews at vulnerable hubs, re-timing evening banks |
| **Airport Management & Air Traffic Control (FAA)** | Terminal operators, slot coordinators, and NAS flow managers | Runway throughput, gate availability, tarmac congestion relief, and airspace flow balance | `Origin`/`Dest` delay rates, `NASDelay` share (`21.87%`), hourly departure-bank volume, `Diverted` counts (`19,258`) | Issuing Ground Delay Programs (GDPs), balancing peak-hour runway slots, dynamically reassigning gates and de-icing crews |
| **Data Providers & Regulators (U.S. DOT / BTS & NOAA)** | Federal statistical agencies & consumer protection oversight (14 CFR Part 234) | Standardized public reporting, carrier accountability, systemic bottleneck monitoring, data provenance | Carrier on-time rank (`ArrDelay < 15`), `CancellationCode` audit (`63,404` weather-coded), chronic-delay route tracking | Publishing Air Travel Consumer Reports, auditing unrealistic schedules, maintaining public BTS/NOAA historical archives |

### 3.2 Stakeholder Conflicts & Trade-Offs
1. **Schedule Padding vs. Aircraft Utilization:** Airlines (Finance) seek tight block times (`CRSElapsedTime`) to maximize daily aircraft hours, whereas NOCs and Passengers benefit from padded schedules that absorb minor friction to stay below `ArrDelay < 15`. Over-padding hides operational inefficiency while idling gates; under-padding triggers cascading `ArrDelay >= 15` failures.
2. **Hub-and-Spoke Connectivity vs. Diurnal Ripple Delays:** Tight hub banks minimize passenger layovers, but holding outbound flights for delayed inbound connections propagates `LateAircraftDelay` across subsequent afternoon and evening legs (`32.58%` delayed by `19:00`).
3. **Cancellation vs. Extreme Delay Reporting:** Cancelling a severely disrupted flight clears aircraft rotation for the next day and removes that flight from `ArrDelay >= 15` denominators, making a carrier look more punctual if cancellations (`102,876` in 2025) are not co-reported alongside arrival delays.
4. **Passenger Transparency vs. Carrier Reputational Sensitivity:** Raw carrier delay tables (`F9`: `27.91%`, `OH`: `27.53%` vs. `HA`: `17.28%`, `DL`: `19.79%`) conflate airline execution with hub geography (`ORD`: `26.51%`, `DFW`: `28.67%` vs. `LAX`: `17.56%`) and weather exposure.

### 3.3 Ethical, Fairness & Bias Concerns
- **Hub & Geographic Confounding:** Carriers concentrated in congested Northeast airspace or winter/convective hubs absorb higher baseline `NASDelay` and `WeatherDelay`. Models must include airport, route, and planned weather covariates rather than attributing structural congestion solely to carrier code.
- **Exclusion Bias from Cancellations & Diversions:** Excluding `102,876` cancelled and `19,258` diverted flights without co-reporting them understates passenger disruption—especially in winter (January `3.02%` cancelled, `87.83%` weather-coded) and on regional carriers (`OH` `4.58%` cancelled).
- **Thin Regional Route Bias & Automation Fairness:** **117 of 352 airports** have `< 1,000` flights/year (e.g., `VRB` has `42` flights and a noisy `51.22%` delay rate). Unregularized models risk penalizing thin regional routes; Assignment 4 must use Bayesian smoothed encoding, calibrated probabilities (`Brier Score`), and strict exclusion of all 12 post-departure leakage fields.

---

## Section 4 (Task 3): Data Acquisition and Documentation

### 4.1 Downloaded Primary Dataset: 2025 U.S. BTS Reporting Carrier On-Time Performance
- **Download Source & Portal URL:** U.S. Department of Transportation (DOT) Bureau of Transportation Statistics (BTS) TranStats portal ([https://www.transtats.bts.gov/](https://www.transtats.bts.gov/)), specifically the *Reporting Carrier On-Time Performance (1987–present)* download interface ([https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr)), mandated under **14 CFR Part 234** for qualifying domestic carriers.
- **Acquisition, Extraction & Preparation Workflow:**
  - *Acquisition Date:* Verified from local `.zip` download and extracted CSV file timestamps (`2026-12-13 17:29`–`17:59` PKT, logged alongside `.gitignore` commit `e53d708`): **13 December 2026**.
  - *Download & Extraction:* All 12 monthly archives for **Year = 2025, Months = January–December** were downloaded individually using the TranStats **"Prezipped File"** archive option (`On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_1.zip` through `2025_12.zip`, `24`–`31 MB` each). Only the monthly `.csv` data files were extracted into `data/raw/bts_2025_01.csv` through `bts_2025_12.csv` (skipping `readme.html`), excluded from Git tracking via `.gitignore` (`data/raw/*.csv`, `data/raw/*.zip`), verified for identical 110-column schemas, and loaded efficiently with explicit `usecols` filtering and compact dtypes.
  - *Active Repository Status:* All 12 raw CSVs (`2.95 GiB / 3.17 GB` total on disk) are active locally, alongside `data/sample/sample_flights.csv` (a tracked 30-row 2024 synthetic test fixture for CI/CLI testing).
- **Exact Dimensions & Coverage:** **7,001,619** total flight records × **110** identical raw columns spanning **365 days** (`2025-01-01` to `2025-12-31`), **14** reporting carriers, and **352** U.S. airports (`504,884` flights in Feb up to `631,428` in Jul).
- **Rationale for Selecting 2025:** Calendar year 2025 is the most recent complete 12-month cycle available on BTS TranStats, capturing all seasonal weather regimes (winter storms, spring/summer convective thunderstorms, autumn lulls, and peak holiday traffic) without partial-year truncation bias.
- **Selected Core Audit & Modeling Columns (24 Columns, `1,068.40 MB` in-memory):**
  - *Pre-departure Schedule & Identity (11):* `FlightDate`, `Year` (constant `2025`), `Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `Distance`.
  - *Target (1):* `ArrDel15` (and derived `IsDelayed = (ArrDelay >= 15)`).
  - *Post-departure / Disruption Telemetry (12 — Leakage if used in `X`):* `DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`.
- **Suitability & Historical Limitations:** Provides census-level statistical power and an unambiguous federal target (`ArrDel15`), but has a ~1–2 month BTS publication lag, a trailing empty column (`Unnamed: 109`), local `HHMM` clock times without UTC offsets, no direct meteorological readings, and strict U.S.-domestic scope. Crucially, because the dataset is a **historical snapshot of calendar year 2025**, its age—combined with ongoing changes in airline schedules, fleet/route networks, hub banking, and air traffic control conditions—limits how directly 2025 patterns represent current or future operations without periodic model retraining and recalibration.

### 4.2 Planned Secondary Dataset: NOAA Climate Data Online (CDO / LCD / ISD) — Not Yet Downloaded
- **Acquisition Status:** **Planned for Assignment 4 weather enrichment (not yet downloaded or joined).** All Assignment 3 numbers rely strictly on the downloaded 2025 BTS dataset.
- **Planned Variables & Join Strategy:** Hourly surface weather observations (temperature, dew point, wind speed/gusts, precipitation, horizontal visibility, cloud ceiling / IFR status, barometric pressure) joined independently to both **`Origin`** (at scheduled departure hour) and **`Dest`** (at scheduled arrival hour).
- **Anticipated Join Challenges:** Mapping NOAA WBAN/ICAO station IDs (`KORD`, `KJFK`) to BTS 3-letter IATA codes (`ORD`, `JFK`), converting local civil `CRSDepTime` with Daylight Saving Time to UTC, deduplicating sub-hourly `SPECI` weather reports, parsing sentinel trace strings (`'T'`), and substituting weather *forecasts* (TAF/NWP) rather than *observed* weather in real-time deployment to avoid temporal leakage.

---

## Section 5 (Task 4): Data Quality Assessment

All data quality checks were executed directly across the **7,001,619-row** 2025 BTS dataset in `notebooks/assignment_3_data_inspection.ipynb` and documented in `reports/data_quality_report.md`.

### 5.1 Data Quality Summary Table

| Quality Dimension | Verified 2025 Metric / Result | Status | Concrete Handling Decision for Assignment 4 |
|---|---|---|---|
| **Schema Consistency** | 12/12 monthly CSVs share identical **110 columns** in exact order; all 24 required columns present | Pass | Enforce `usecols` + explicit `dtype` schema assertions on load. |
| **Structural Missingness (`ArrDelay` / `ArrDel15`)** | **122,135** nulls (`1.7444%`): **102,876** Cancelled (`100%`), **19,258** Diverted (`100%`), **1** Completed flight (`0.00001%`) | Structural (Expected) | Never drop blindly without reporting; filter primary delay cohort to `Cancelled == 0 & Diverted == 0 & ArrDel15.notna()` (**6,879,484** rows) and co-report disruption counts. |
| **Structural Missingness (`DepTime` / `DepDelay`)** | `DepTime`: **98,170** (`1.4021%`), `DepDelay`: **98,591** (`1.4081%`) — `0` nulls on Completed & Diverted; `4,706` Cancelled flights departed before cancelling | Structural (Expected) | Both are post-departure leakage columns; exclude from pre-departure model inputs `X`. |
| **Conditional Cause & Cancel Fields** | `CancellationCode`: **102,876** non-null (`0` nulls on Cancelled); 5 delay causes: **1,534,638** non-null (`0` nulls when `ArrDel15 == 1`, `100%` null otherwise) | Deterministic | Never impute with global means; use strictly for post-hoc EDA, not pre-departure `X`. |
| **Exact Full-Row Duplicates** | **4** duplicate rows (`0.000057%`) across all 24 columns | Low (Actionable) | Drop exact duplicates (`drop_duplicates()`) after confirming against tail/flight numbers. |
| **Composite-Key Duplicates** | **2,656** extra rows across **2,644** keys (`FlightDate + Reporting_Airline + Origin + Dest + CRSDepTime`, `0.0379%`) | Benign | Retain all—inspection confirms legitimate distinct flights sharing a scheduled minute (e.g., SkyWest `OO` mainline-partner splits with different `CRSArrTime`/`DepTime`). |
| **Distance Validity** | **0** negative, **0** zero; range **31.0 – 5,095.0 mi** (mean `844.45`, median `692.00` overall) | Pass | Valid across all 7M rows; engineer distance/haul-length features cleanly. |
| **HHMM Time Validity** | **0** values `< 0`, **0** `> 2400`, **0** invalid minutes `>= 60`; valid midnight `2400` appears (`CRSDepTime`: 1, `CRSArrTime`: 2, `DepTime`: 747, `ArrTime`: 3,720) | Pass (Needs Transform) | Map `2400 → 0000`, convert to minutes-since-midnight, and encode cyclically (`sin`/`cos`). |
| **Delay Outliers & Tails** | `DepDelay`: min `-115`, p01 `-15`, p50 `-2`, p95 `90`, p99 `225`, max **`4,352` min** (`637` `> 24h`); `ArrDelay`: min `-128`, p01 `-37`, p50 `-6`, p95 `91`, p99 `225`, max **`4,336` min** (`643` `> 24h`) | Heavy Right Skew | Retain genuine extreme disruptions; binary `ArrDel15` is outlier-safe, while regression should use Huber/MAE loss or log-shifted targets. |
| **Target Consistency (`ArrDel15`)** | `ArrDel15 == (ArrDelay >= 15)` on all **6,879,484** completed flights: **0 mismatches** (`100.00%` agreement) | Pass | Verified ground-truth binary target. |
| **Moderate Class Imbalance** | On-Time (`0`): **5,344,846 (`77.6925%`)** vs. Delayed (`1`): **1,534,638 (`22.3075%`)** — ratio **3.48 : 1** | Moderate Imbalance | Track **PR-AUC**, **ROC-AUC**, **F1**, **Recall**, and **Brier Score** (avoid accuracy alone); test `scale_pos_weight ≈ 3.48` & threshold tuning. |
| **Underrepresented Groups & Skew** | Top 5 carriers (`WN`, `DL`, `AA`, `OO`, `UA`) = **71.80%** of flights; smallest: `HA` (**80,084**, `1.14%`, `17.28%` delayed) & `G4` (**130,899**, `1.87%`); Top-10 hubs = **33.80%**; **117/352** airports `< 1,000` flights & **6** `< 100` (`PHF`: 3, `ITH`: 4, `VRB`: 42) | Skewed / Long Tail | Use **Bayesian / m-estimate smoothed out-of-fold target encoding** for `Origin`/`Dest` (fit on train folds only) and report slice metrics for small carriers/airports. |
| **Data Freshness & Currency** | Complete calendar year 2025 (`2025-01-01` to `2025-12-31`, **365 days**); latest complete year on BTS TranStats, subject to ~1–2 month reporting lag | Historical Snapshot | Treat as a static historical benchmark; validate chronologically within 2025 and plan periodic retraining/recalibration on newer BTS releases prior to production use. |
| **Pre-Departure Data Leakage** | **12 of 24** columns are post-departure leakage (`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `Cancelled`, `CancellationCode`, `Diverted`, and all 5 delay causes); `Year` is constant (`2025`) | Critical Risk | Enforce strict pre-departure feature allow-list (`Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `Distance` + historical lags). |

---

## Section 6 (Task 5): Exploratory Data Analysis

### 6.1 Central Tendency, Spread & Monthly Trend (6,879,484 Valid Completed Flights)

| Variable | Unit | Count | Mean | Median | Std Dev | Q1 (25%) | Q3 (75%) | IQR (Q3−Q1) | Min | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ArrDelay`** | minutes | 6,879,484 | 8.50 | -6.00 | 59.74 | -15.00 | 11.00 | 26.00 | -128.00 | 4,336.00 |
| **`DepDelay`** | minutes | 6,879,484 | 13.46 | -2.00 | 57.31 | -6.00 | 10.00 | 16.00 | -115.00 | 4,352.00 |
| **`Distance`** | miles | 6,879,484 | 845.95 | 693.00 | 602.86 | 404.00 | 1,083.00 | 679.00 | 31.00 | 5,095.00 |

| Month | Name | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay Rate (%) | Mean `ArrDelay` (min) | Median `ArrDelay` (min) | Mean `DepDelay` (min) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | Jan | 522,269 | 98,130 | 18.79% | 3.76 | -8.00 | 9.91 |
| 2 | Feb | 496,476 | 103,102 | 20.77% | 5.72 | -7.00 | 11.61 |
| 3 | Mar | 592,301 | 116,034 | 19.59% | 5.45 | -7.00 | 11.01 |
| 4 | Apr | 577,730 | 113,604 | 19.66% | 5.66 | -7.00 | 10.97 |
| 5 | May | 597,574 | 141,038 | 23.60% | 10.19 | -5.00 | 14.54 |
| 6 | Jun | 599,472 | 169,405 | 28.26% | 15.59 | -4.00 | 19.47 |
| 7 | Jul | 612,811 | 177,012 | 28.89% | 17.35 | -3.00 | 20.89 |
| 8 | Aug | 593,733 | 133,920 | 22.56% | 9.24 | -6.00 | 13.71 |
| 9 | Sep | 558,328 | 92,859 | 16.63% | 2.32 | -8.00 | 7.91 |
| 10 | Oct | 601,570 | 122,251 | 20.32% | 5.59 | -7.00 | 10.67 |
| 11 | Nov | 555,296 | 114,170 | 20.56% | 6.37 | -7.00 | 11.55 |
| 12 | Dec | 571,924 | 153,113 | 26.77% | 13.04 | -4.00 | 17.78 |

### 6.2 Exploratory Visualizations

![On-Time vs Delayed Flights](figures/fig1_delayed_vs_ontime.png)

*Figure 1 Caption:* Among the **6,879,484** completed U.S. flights in 2025, **5,344,846 (77.69%)** arrived on time (`< 15 min`) and **1,534,638 (22.31%)** were delayed (`>= 15 min`), establishing a **3.48 : 1** moderate class imbalance that requires PR-AUC, F1, and recall-focused evaluation rather than raw accuracy.

![Average Arrival Delay by Airline](figures/fig2_avg_delay_by_airline.png)

*Figure 2 Caption:* Mean arrival delay spans a **3.6×** range across all 14 reporting carriers—from **17.32 min** for PSA Airlines (`OH`, `27.5%` delayed) and **14.84 min** for Frontier (`F9`, `27.9%` delayed) down to **4.80 min** for Alaska (`AS`, `23.1%` delayed) and **5.69 min** for Delta (`DL`, `19.8%` delayed), versus the **8.50 min** national average.

![Average Arrival Delay and Delay Rate by Departure Hour](figures/fig3_delay_by_departure_hour.png)

*Figure 3 Caption:* Delays compound steadily across the operating day: early-morning **05:00** departures average **−2.48 min** arrival delay (**8.85%** delayed), climbing **3.7×** to a **19:00** evening peak of **18.30 min** average arrival delay (**32.58%** delayed).

![Arrival Delay Distribution and Delay Cause Breakdown](figures/fig4_arrival_delay_distribution.png)

*Figure 4 Caption:* Arrival delays exhibit severe right skew—the median flight arrives **6.0 min early** (IQR `26.0 min`, `98.38%` within `−60` to `+180 min`) while extreme tails up to **4,336 min** (`110,121` flights `> +180 min`) lift the mean to **8.50 min**—and **Late Aircraft (`39.19%`, `28.58 min` avg)** plus **Carrier (`32.45%`, `23.67 min` avg)** drive **71.64%** of all delayed minutes.

### 6.3 Complementary CLI Validation & Full-Year Carrier/Monthly Charts (Dua's Pipeline)

Both modular CLI tools (`src/data_profile.py` and `src/delay_analysis.py`) were executed and audited cleanly against both Dua's January 2025 single-month benchmark (`bts_2025_01.csv`: `539,747` raw rows, `522,269` completed flights, `98,130` delayed / `18.79%`, `3.76 min` overall mean, `70.76 min` delayed mean) and the full 12-month `data/raw/` directory (`7,001,619` raw rows, `6,879,484` completed, `1,534,638` delayed / `22.31%`, `8.50 min` overall mean, `72.94 min` delayed mean), regenerating the two standalone summary charts below across all 12 months.

![Delayed Flight Percentage by Airline](figures/delayed_flights_by_airline.png)

*Figure 5 Caption:* Ranked by delay incidence (`ArrDelay >= 15`), Frontier (`F9`: **27.9%**, `n=194.2k`) and PSA Airlines (`OH`: **27.5%**, `n=236.7k`) lead all 14 carriers while Hawaiian (`HA`: **17.3%**, `n=79.3k`) and Delta (`DL`: **19.8%**, `n=1,012.4k`) stay well below the **22.3%** overall rate.

![Delayed Flight Percentage by Month](figures/delayed_flights_by_month.png)

*Figure 6 Caption:* Monthly delay rates across all 12 months of 2025 peak during summer thunderstorm season in **July (28.9%, `n=612.8k`)** and **June (28.3%, `n=599.5k`)** plus holiday travel in **December (26.8%, `n=571.9k`)**, dropping to a low of **16.6% (`n=558.3k`)** in **September**.

### 6.4 Key Quantitative Findings & Testable Hypotheses for Assignment 4

#### Observed 2025 Quantitative Findings
1. **Disruption & Imbalance Baseline:** `22.31%` (`1,534,638`) of completed flights are delayed (`3.48:1` moderate class imbalance), alongside `1.47%` (`102,876`) cancelled and `0.28%` (`19,258`) diverted.
2. **Right-Skewed Delay Severity:** Median arrival delay is `-6.00 min` (IQR `26.00 min`), whereas extreme delays up to `4,336 min` pull the overall mean up to `8.50 min` (`72.94 min` among delayed flights).
3. **Diurnal Propagation & Feature Engineering Implication:** Delay risk rises **3.7×** from `8.85%` (`-2.48 min` mean) at `05:00` to `32.58%` (`18.30 min` mean) at `19:00` as earlier turnaround delays compound (`LateAircraftDelay` = `39.19%` of delayed minutes). This steep diurnal gradient directly justifies engineering scheduled departure time (`CRSDepTime`) via **cyclical `sin`/`cos` time-of-day transforms** and **departure-bank indicators** as core pre-departure predictors in Assignment 4 rather than treating raw `HHMM` integers linearly.
4. **Carrier & Seasonal Heterogeneity:** Delay rates span `17.28%` (`HA`) to `27.91%` (`F9`) across carriers and nearly double from `16.63%` (`Sep`) to `28.89%` (`Jul`) and `26.77%` (`Dec`).

#### Testable Hypotheses for Assignment 4 Modeling
1. **Hypothesis 1 (Diurnal Propagation Feature Impact):** Adding non-linear cyclical `CRSDepTime`/`CRSArrTime` (`sin`/`cos` of minutes-since-midnight) and departure-bank buckets alongside `Month` seasonality will deliver the single largest validation PR-AUC boost over a carrier-and-route-only baseline.
2. **Hypothesis 2 (Carrier × Hub Interaction & Smoothed Airport Encoding):** Gradient-boosted trees (LightGBM/XGBoost/CatBoost) with training-fold-only Bayesian smoothed target encoding for `Origin`/`Dest` and `Reporting_Airline × Origin` interactions will outperform one-hot Logistic Regression on both overall PR-AUC and calibration across the 117 airports with `< 1,000` flights/year.
3. **Hypothesis 3 (Imbalance-Aware Training & Threshold Calibration):** Applying `scale_pos_weight ≈ 3.48` (or `class_weight="balanced"`) with probability calibration and validation-set threshold tuning will raise Delayed-class F1 and Recall by ≥ 10 percentage points over a default `0.50`-threshold unweighted classifier without degrading ROC-AUC.
4. **Hypothesis 4 (Seasonal Calibration Drift & Weather Gain):** A strictly pre-departure schedule-only model evaluated chronologically on winter holdout months (Nov–Dec, `20.56%`–`26.77%` delayed) will exhibit measurable calibration drift relative to autumn (`Sep: 16.63%`), motivating Assignment 4 integration of NOAA weather and rolling historical congestion lags.

---

## Section 7 (Task 6): Repository Structure, Reproducibility & References

### 7.1 Repository Structure

```text
AI-Based-Airline-Flight-Delay-Prediction/
├── data/
│   ├── raw/                             # Local 2025 BTS CSVs (gitignored, bts_2025_01..12.csv)
│   ├── processed/                       # Cleaned / engineered feature tables (gitignored)
│   └── sample/
│       └── sample_flights.csv           # 30-row synthetic fixture for fast CLI verification
├── docs/
│   └── ai_usage_log.md                  # Detailed weekly AI tool usage log
├── notebooks/
│   ├── assignment_3_data_inspection.ipynb
│   └── assignment_3_eda.ipynb
├── reports/
│   ├── assets/
│   │   └── nutech_logo.png              # NUTECH circular seal for cover page
│   ├── figures/                         # 6 publication-ready PNGs (300 DPI)
│   ├── Assignment_3_Final_Report.{md,docx,pdf}
│   ├── problem_formulation.md
│   ├── stakeholder_analysis.md
│   ├── data_sources.md
│   ├── data_quality_report.md
│   └── additional_analysis.md
├── src/
│   ├── data_profile.py                  # Automated dataset profiling CLI
│   └── delay_analysis.py                # Delay analysis & standalone chart generator CLI
├── .gitignore
├── README.md
└── requirements.txt
```

### 7.2 Reproducibility Instructions
```bash
# 1. Clone and enter repository
git clone https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction.git
cd AI-Based-Airline-Flight-Delay-Prediction

# 2. Create virtual environment, install dependencies, register kernel
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name flight-delay-ds --display-name "Python (flight-delay-ds)"

# 3. Run automated CLI pipelines (on full 2025 data/raw or 30-row sample fixture)
python src/data_profile.py --data data/raw/bts_2025_01.csv
python src/delay_analysis.py --data data/raw --fig-dir reports/figures

# 4. Launch Jupyter and execute notebooks in order using kernel 'flight-delay-ds'
jupyter notebook notebooks/assignment_3_data_inspection.ipynb
jupyter notebook notebooks/assignment_3_eda.ipynb
```

### 7.3 AI Tool Usage
AI Tool Usage: AI tools (Google Gemini and Google Antigravity) were used as supporting resources during project development, including coding assistance, debugging, documentation, and report refinement. The project team reviewed the implementation, executed the analysis across the 2025 BTS dataset, and verified all reported results. A detailed record of AI tool usage is being maintained in `docs/ai_usage_log.md` for submission in Week 3.

### 7.4 References
1. U.S. Department of Transportation, Bureau of Transportation Statistics (BTS). *Reporting Carrier On-Time Performance (1987–present) — 2025 Monthly Prezipped Data*. TranStats. https://www.transtats.bts.gov/
2. U.S. Code of Federal Regulations, *14 CFR Part 234 — Airline Service Quality Performance Reports* (15-minute arrival delay standard).
3. National Oceanic and Atmospheric Administration (NOAA), National Centers for Environmental Information (NCEI). *Local Climatological Data (LCD) & Integrated Surface Database (ISD)*. https://www.ncei.noaa.gov/
4. Project GitHub Repository: https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction

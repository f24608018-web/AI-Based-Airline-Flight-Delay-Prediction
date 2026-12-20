# AI-Based Airline Flight Delay Prediction and Management System

**Course:** Data Science (Theory) — Fall 2026 — Assignment 04  
**University:** National University of Technology (NUTECH), Islamabad — Computer Science Department, Program: Software Engineering (Batch 2024)  
**Submitted To:** Ma’am Hafsa  
**Submitted By:** Ammad Hassan Khan Baloch (F24608018) & Dua Wahab Khan (F24608017)  
**Due Date:** 20th Dec, 2026  
**GitHub Repository:** https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction  

---

## Executive Summary

This cumulative **Assignment 4** report integrates our verified **Assignment 3** problem definition, data quality audit, and exploratory data analysis (**Part A**) with our complete **Assignment 4** leak-free data preparation pipeline, modular system architecture, candidate model evaluation, error analysis, post-hoc probability calibration, explainability audit, and trade-off/risk traceability (**Part B**).

Working across the full-year **2025 U.S. BTS Reporting Carrier On-Time Performance dataset** (`7,001,619` raw flight records across 12 monthly files, `110` columns, `14` carriers, `352` airports), our deterministic preprocessing pipeline (`src/preprocess.py`) separates `102,876` cancelled flights, `19,258` diverted flights, `1` incomplete arrival record, and `1` exact completed duplicate to produce **6,879,483** clean completed flights partitioned strictly chronologically: **Train (`Jan–Aug 2025`, `4,592,366` rows, `22.91%` delayed)**, **Validation (`Sep–Oct 2025`, `1,159,898` rows, `18.55%` delayed)**, and **Locked Test Holdout (`Nov–Dec 2025`, `1,127,219` rows, `23.71%` delayed — strictly untouched)**.

On the `Sep–Oct 2025` Validation split using strictly **16 leak-free pre-departure features** (`random_state = 42`), our tuned **`HistGradientBoostingClassifier`** (`lr=0.05`, `max_leaf_nodes=127`, `min_samples_leaf=200`, `max_iter=300`, `class_weight="balanced"`) achieves a Validation **PR-AUC of `0.2830`** (**+52.6% relative gain** over `DummyClassifier (prior)` at `0.1855` and **+0.0297** over balanced `LogisticRegression` at `0.2533`) and **ROC-AUC of `0.6560`**. Threshold tuning (`0.5000 → 0.4583`) raises Delayed-class Recall from **`57.97%` to `65.89%`** (`+17,030` additional delayed flights caught; F1 `0.3724`). Post-hoc **Platt Scaling** fit on a chronological 500k Train-tail holdout cuts Validation **Brier Score from `0.2242` to `0.1500`** (beating the `0.1530` prior baseline) and slashes **ECE by 82.9%** (`0.2684 → 0.0459`) while preserving exact ranking (`PR-AUC = 0.2830`). Both independent baseline pipelines (`src/baseline_models.py` and `src/train_evaluate.py`) agree to 4 decimal places, and the combined automated verification suite passes **`44/44` pytest cases (`100%`)**.

---

## Group Contributions Summary (Assignment 3 + Assignment 4)

| Member, Roll No. & GitHub Handle | Primary Deliverables (Week 1 & Week 2) | Core Responsibilities & Verification |
|---|---|---|
| **Ammad Hassan Khan Baloch** (`F24608018` / `f24608018-web`) | `notebooks/assignment_3_{data_inspection,eda}.ipynb`, `reports/data_quality_report.md`, `reports/figures/fig1..4.png`, `src/preprocess.py`, `src/train_evaluate.py`, `src/error_analysis.py`, `src/enhance_model.py`, `tests/test_{preprocess,train_evaluate,error_analysis,enhancements}.py` (`26` tests), `reports/data_preparation.md`, `reports/modeling_results.md`, `reports/figures/a4_*.png` (`6` plots), `reports/Assignment_{3,4}_Final_Report.{md,docx,pdf}` | Full-year 2025 BTS dataset acquisition, data quality audit & EDA, leak-free preprocessing & temporal splits, HGB hyperparameter tuning, validation error/slice diagnostics, Train-tail Platt/Isotonic calibration, 5-repeat permutation importance, holdout guard & 26-test pytest suite, branch integration, and cumulative DOCX/PDF report compilation. |
| **Dua Wahab Khan** (`F24608017` / `Dua-Codes` / `f24608017-dot`) | `src/data_profile.py`, `src/delay_analysis.py`, `data/sample/sample_flights.csv`, `reports/problem_formulation.md`, `stakeholder_analysis.md`, `data_sources.md`, `additional_analysis.md`, `reports/figures/delayed_flights_by_{airline,month}.png`, `src/metrics_utils.py`, `src/baseline_models.py`, `src/test_pipeline.py` (`18` parametrized test cases), `reports/solution_design.md`, `reports/candidate_techniques.md`, `reports/tradeoffs_and_risks.md`, `reports/figures/architecture_diagram.png` | Problem formulation, stakeholder/ethics & data-source documentation, automated profiling & delay analysis CLIs, shared A4 evaluation/plotting utilities, standalone Dummy & balanced LogisticRegression baseline CLI runner, 18-case contract/leakage/wrap unit test suite, system architecture diagram, 5-reference technique comparison, and trade-off/risk/traceability framework. |
| **Joint** | `.gitignore`, `requirements.txt`, `README.md`, `docs/ai_usage_log.md`, PR #1 (`person2-analysis-docs` → `dev`), Module 5 integration (`dua-design-docs` → `dev` → `main`) | Shared 16-feature contract & temporal split agreement, cross-verification of baseline CLIs (`100%` match on `4.59M` Train / `1.16M` Val), harmonization of validation metrics across all reports, combined `44/44` pytest sign-off, and final report review. |

---

# Part A: Revised Assignment 3 — Problem Definition, Data Understanding, Quality Audit & EDA

> **Revision Note (Assignment 3 → Assignment 4 Alignment):** Part A carries forward the verified Week 1 foundation (`7,001,619` raw 2025 BTS records; `6,879,484` completed flights; `22.31%` delayed) with minor updates for Assignment 4 consistency: standardized author labels (Ammad Hassan Khan Baloch & Dua Wahab Khan), explicit numbered requirements (`REQ-1`–`REQ-6`) for Task 5 traceability, and explicit alignment with the locked `Jan–Aug` / `Sep–Oct` / `Nov–Dec` chronological split and native `HistGradientBoostingClassifier` choice documented in Part B.

---

## A.1 Problem Formulation, Requirements & Success Criteria

### A.1.1 Data Science Problem Statement
Flight delays across the U.S. National Airspace System (NAS) create cascading operational disruptions across tightly coupled aircraft rotations (`LateAircraftDelay`), inflate carrier operating expenses (taxi queues, fuel burn, crew duty limits, passenger rebooking), and degrade itinerary reliability for travelers. The core Data Science objective is to predict arrival delay risk strictly from **pre-departure** schedule, calendar, carrier, and airport attributes—avoiding all post-departure telemetry leakage—so airlines, airport operations, and passengers can act proactively before pushback.

### A.1.2 Machine Learning Formulation
1. **Primary Binary Classification Task:** Predict whether a scheduled, completed flight arrives at least 15 minutes late under the official U.S. DOT/BTS standard (14 CFR Part 234):
   `IsDelayed = 1(ArrDelay >= 15) ∈ {0, 1}` *(verified 100% identical to BTS `ArrDel15` across all `6,879,484` completed flights).*
   - **Class `1` (Delayed):** `ArrDelay >= 15` minutes.
   - **Class `0` (On-Time):** `ArrDelay < 15` minutes (early arrivals and minor 1–14 minute delays).
2. **Secondary Severity Context:** Continuous `ArrDelay` (minutes) informs operational severity analysis (`72.94 min` mean among delayed flights vs. `-6.00 min` overall median).
3. **Separate Disruption Tracking:** `Cancelled == 1` (`102,876`, `1.47%`) and `Diverted == 1` (`19,258`, `0.28%`) have structurally undefined `ArrDelay` and are tracked separately rather than imputed.

### A.1.3 Numbered Project Requirements & Success Criteria
- **REQ-1 (Official Target Fidelity):** Enforce `IsDelayed = (ArrDelay >= 15)` with zero mismatches against `ArrDel15` and separate `Cancelled`/`Diverted` disruptions without fabrication.
- **REQ-2 (Strict Pre-Departure Leakage Prevention):** Exclude all post-departure and post-arrival fields (`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `Cancelled`, `Diverted`, and all 5 BTS delay-cause columns) from feature matrix `X`, verified by automated tests.
- **REQ-3 (Chronological Generalization):** Use forward-chaining temporal splits (`Jan–Aug` Train / `Sep–Oct` Val / `Nov–Dec` Locked Test) rather than random k-fold CV to prevent same-day storm leakage.
- **REQ-4 (Imbalance-Appropriate Evaluation & Baseline Lift):** Because of the `3.48 : 1` class imbalance (`77.69%` on-time vs. `22.31%` delayed), evaluate models primarily on **Validation PR-AUC**, **Delayed-class F1**, **Delayed-class Recall**, **ROC-AUC**, and **Brier Score**, demonstrating meaningful gains over both a `DummyClassifier` floor and a `LogisticRegression` benchmark.
- **REQ-5 (Probability Calibration & Subgroup Fairness):** Produce calibrated delay probabilities (`Brier Score` beating the prior baseline) and audit error disparities across carriers, departure hours, and thin regional airports (`< 1,000` flights/year).
- **REQ-6 (End-to-End Reproducibility):** Deliver modular CLI pipelines, fixed `random_state = 42`, pinned dependencies (`requirements.txt`), and automated `pytest` verification.

---

## A.2 Stakeholder & Ethical Analysis

| Stakeholder Group | Primary Operational Interests | Key Metrics (`ArrDelay >= 15` Aligned) | Concrete Decisions Supported |
|---|---|---|---|
| **Traveling Passengers** | Itinerary reliability, missed-connection avoidance, transparent time-of-day risk | `P(ArrDelay >= 15)`, cancellation rate, morning vs. evening risk spread | Selecting early-morning (`05:00`–`07:00`) vs. peak-evening (`18:00`–`20:00`) flights, adding layover buffers |
| **Airlines & Network Operations Centers (NOCs)** | Aircraft rotation integrity, gate/crew utilization, fuel & rebooking cost control | Carrier delay rate, `LateAircraftDelay` (`39.19%`), `CarrierDelay` (`32.45%`), Recall/Precision trade-off | Adjusting block-time buffers, pre-staging reserve aircraft/crews at vulnerable hubs, re-timing evening banks |
| **Airport Management & FAA ATC** | Runway throughput, gate availability, tarmac congestion relief | `Origin`/`Dest` delay rates, `NASDelay` (`21.87%`), hourly departure-bank volume, `Diverted` counts | Issuing Ground Delay Programs (GDPs), balancing peak runway slots, dynamic gate/de-icing allocation |
| **Regulators (U.S. DOT / BTS & NOAA)** | Standardized public reporting (14 CFR Part 234), carrier accountability | Carrier on-time rank, `CancellationCode` audit (`63,404` weather-coded), chronic-delay routes | Publishing Air Travel Consumer Reports, auditing unrealistic schedules, maintaining public archives |

**Key Ethical & Fairness Concerns:**
1. **Hub & Geographic Confounding:** Carriers concentrated in congested Northeast corridors (`EWR`, `ORD`, `JFK`) absorb higher `NASDelay` and `WeatherDelay`; models must include airport/hub covariates rather than attributing geography solely to airline identity.
2. **Cancellation & Diversion Exclusion Bias:** Excluding `102,876` cancelled and `19,258` diverted flights from `ArrDelay` denominators can make high-cancellation carriers appear artificially punctual unless disruption rates are co-reported.
3. **Thin Regional Route Bias:** `117` of `352` airports have `< 1,000` flights/year (`6` have `< 100`). Unregularized encodings overfit small stations; smoothed target encoding (`m = 100`) and volume-tier slice diagnostics are mandatory.

---

## A.3 Data Acquisition & Schema Documentation

- **Primary Dataset (Active):** Full-year **2025 U.S. DOT/BTS Reporting Carrier On-Time Performance** Prezipped monthly CSV archives (`data/raw/bts_2025_01.csv`–`bts_2025_12.csv`, downloaded 13 Dec 2026 from [transtats.bts.gov](https://www.transtats.bts.gov/), `2.95 GiB` on disk, gitignored).
- **Exact Coverage:** **7,001,619** rows × **110** identical raw columns spanning **365 days** (`2025-01-01` to `2025-12-31`), **14** reporting carriers, and **352** U.S. airports, plus a tracked 30-row synthetic fixture (`data/sample/sample_flights.csv`) for fast offline CI verification.
- **24 Core Audit Columns Loaded:** 11 pre-departure schedule/identity columns (`FlightDate`, `Year`, `Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `Distance`), 1 target (`ArrDel15`), and 12 post-departure/disruption columns strictly excluded from `X` (`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `Cancelled`, `CancellationCode`, `Diverted`, and the 5 delay-cause fields).
- **Planned Secondary Dataset (Week 3):** Hourly **NOAA Climate Data Online (LCD / ASOS)** surface weather (wind, precipitation, visibility, IFR ceiling) joined on `Origin`/`Dest` + UTC hour—not yet downloaded in Assignment 3 or Assignment 4; all current results rely strictly on 2025 BTS schedules.

---

## A.4 Data Quality Assessment Summary

| Quality Dimension | Verified 2025 Metric / Result | Status | Handling Implemented in Assignment 4 (`src/preprocess.py`) |
|---|---|---|---|
| **Schema Consistency** | 12/12 monthly CSVs share identical **110 columns**; trailing `Unnamed: 109` empty | Pass | Load strictly 24 core columns via `usecols` with compact dtypes (`< 1.1 GB` RAM). |
| **Structural Null `ArrDelay`** | **122,135** nulls (`1.74%`): `102,876` Cancelled + `19,258` Diverted + `1` Completed missing telemetry | Structural | Separate & log disruptions; model strictly on completed non-null cohort (`6,879,484` before dedup). |
| **Exact vs. Composite Duplicates** | **4** exact 24-col duplicates (`1` in completed cohort); **2,656** benign composite-key rows | Actionable / Benign | Drop exact duplicates (`→ 6,879,483` rows); retain valid distinct composite-key flights. |
| **Time & Distance Validity** | `Distance` `31–5,095 mi` (`0` invalid); valid midnight `2400` in `CRSDepTime` (1) & `CRSArrTime` (2) | Pass (Transform) | Wrap `2400 → 0000` and encode minutes-since-midnight cyclically (`sin`/`cos`). |
| **Target & Class Imbalance** | `0` mismatches between `ArrDel15` and `ArrDelay >= 15`; **22.31%** delayed (`3.48:1` ratio) | Moderate Imbalance | Optimize PR-AUC, F1, Recall, ROC-AUC, and Brier Score; use `class_weight="balanced"` + calibration. |
| **Long-Tail Skew & Leakage** | `117/352` airports `< 1,000` flights; `12` post-departure columns + constant `Year=2025` | Critical Risk | Train-only m-estimate (`m = 100`) target encoding + automated `FORBIDDEN_LEAKAGE_COLUMNS` tests. |

---

## A.5 Exploratory Data Analysis & Hypotheses Carried into Assignment 4

Across the **6,879,484** completed 2025 flights (`Mean ArrDelay = 8.50 min`, `Median = -6.00 min`, `IQR = 26.00 min`, `Max = 4,336 min`), three high-signal structural patterns motivated our Assignment 4 feature design:

1. **Moderate Class Imbalance & Right-Skewed Severity:** `22.31%` (`1,534,638`) arrived ≥ 15 min late (`77.69%` on time), with **Late Aircraft (`39.19%`)** and **Carrier (`32.45%`)** accounting for **71.64%** of all delayed minutes.
2. **Steep Diurnal Propagation (`3.7×` Climb):** Delay rates rise from **8.85%** (`-2.48 min` mean) at `05:00` to **32.58%** (`18.30 min` mean) at `19:00` as turnaround delays compound across the day.
3. **Carrier & Seasonal Heterogeneity:** Delay rates span `17.28%` (`HA`) to `27.91%` (`F9`) across carriers (mean delay `4.80 min` `AS` to `17.32 min` `OH`) and peak in **July (`28.89%`)**, **June (`28.26%`)**, and **December (`26.77%`)** vs. **September (`16.63%`)**.

![On-Time vs Delayed Flights](figures/fig1_delayed_vs_ontime.png)
*Figure A.1: Class distribution across 6,879,484 completed 2025 flights (77.69% on-time vs. 22.31% delayed; 3.48:1 imbalance).*

![Average Arrival Delay by Airline](figures/fig2_avg_delay_by_airline.png)
*Figure A.2: Mean arrival delay across all 14 U.S. reporting carriers (3.6× spread from AS 4.80 min to OH 17.32 min).*

![Average Arrival Delay and Delay Rate by Departure Hour](figures/fig3_delay_by_departure_hour.png)
*Figure A.3: Diurnal propagation curve across scheduled departure hours (8.85% delayed at 05:00 → 32.58% at 19:00).*

![Arrival Delay Distribution and Delay Cause Breakdown](figures/fig4_arrival_delay_distribution.png)
*Figure A.4: Heavy right-skewed arrival delay distribution and BTS delay-cause share (Late Aircraft 39.19% + Carrier 32.45% = 71.64%).*

![Delayed Flight Percentage by Airline](figures/delayed_flights_by_airline.png)
*Figure A.5: Standalone CLI carrier delay incidence across full-year 2025 (F9 27.9% and OH 27.5% highest; HA 17.3% lowest).*

![Delayed Flight Percentage by Month](figures/delayed_flights_by_month.png)
*Figure A.6: Full-year 2025 monthly seasonality peaking in July (28.9%), June (28.3%), and December (26.8%) vs. September (16.6%).*

**Four Week 1 Testable Hypotheses Evaluated in Part B:**
- **H1 (Diurnal Propagation):** Cyclical `CRSDepTime`/`CRSArrTime` (`sin`/`cos`) + `dep_hour` will deliver the largest validation PR-AUC signal.
- **H2 (Carrier × Hub & Smoothed Encoding):** Histogram GBDT with train-only smoothed target encoding (`origin_te`, `dest_te`, `airline_te`, `airline_origin_te`) will outperform linear `LogisticRegression` on PR-AUC and handle sparse airports cleanly.
- **H3 (Imbalance Weighting & Calibration):** `class_weight="balanced"` + threshold tuning will raise Delayed Recall/F1 substantially, while post-hoc calibration will restore Brier Score below the prior baseline.
- **H4 (Seasonal Base-Rate Shift):** Training on Jan–Aug (`22.91%`) and validating on Sep–Oct (`18.55%`) will produce measurable base-rate calibration drift, underscoring the need for weather enrichment and locked Nov–Dec testing.

---

# Part B: Assignment 4 — Data Preparation, Solution Design, Modeling, Evaluation & Verification

---

## Task 1 (3.0 Marks): Data Preparation & Feature Engineering

- **Pipeline Script:** `src/preprocess.py` | **Machine-Readable Audit:** `reports/preprocess_summary.json` | **Runtime:** `51.15s` across all 12 monthly 2025 CSVs (`7,001,619` raw rows → `6,879,483` deduplicated completed flights, `0` nulls, `0` leakage columns).

### 1.1 Data Quality Treatments & Justifications

| Data Quality Issue | Verified 2025 Count | Action Taken in `src/preprocess.py` | Modeling Justification |
|---|---:|---|---|
| **Wide Raw Schema & Trailing Comma** | `110` cols (`Unnamed: 109` all-null) | Load strictly the **24 core columns** via `usecols` with compact dtypes (`Int8`/`Int16`/`float32`) | Cuts memory footprint from `~10+ GB` unfiltered to `< 1.1 GB` peak RAM and eliminates empty trailing columns. |
| **Cancelled Flights (`Cancelled == 1`)** | `102,876` (`1.47%`) | **Separated & logged; excluded from `ArrDelay` modeling cohort** | Cancelled flights never arrive; imputing `0` or arbitrary delay minutes would corrupt `IsDelayed` labels. |
| **Diverted Flights (`Diverted == 1`)** | `19,258` (`0.28%`) | **Separated & logged; excluded from `ArrDelay` modeling cohort** | Diverted flights land at an alternate airport, leaving scheduled arrival delay structurally undefined (`100%` null). |
| **Completed Flight Missing Telemetry** | `1` (`0.00001%`) | **Excluded & logged** | Exactly 1 completed flight lacks `ArrDelay`/`ArrDel15`; dropping avoids fabricating a ground-truth label. |
| **Exact Full-Row Duplicates** | `4` raw (`1` on completed cohort) | **Dropped (`drop_duplicates()`)** | Identical records across all 24 columns represent redundant rows (`6,879,484 − 1 = 6,879,483` unique completed flights). |
| **Composite-Key Duplicates** | `2,656` (`0.04%`) | **Retained** | Confirmed legitimate distinct flights sharing a scheduled minute (e.g., SkyWest `OO` mainline-partner splits). |
| **Target Consistency (`ArrDel15`)** | `0` mismatches on `6,879,484` rows | Defined `IsDelayed = (ArrDelay >= 15).astype("int8")` and asserted `0` mismatches | Guarantees 100% adherence to the federal U.S. DOT / BTS 15-minute delay standard (14 CFR Part 234). |
| **Valid Midnight `2400` Clock Times** | `1` in `CRSDepTime`, `2` in `CRSArrTime` | **Mapped `2400 → 0000`** before computing minutes-since-midnight and cyclical `sin`/`cos` | Preserves valid BTS midnight schedules while eliminating the `2359 → 0000` discontinuity. |
| **High-Cardinality & Sparse Airports** | `352` airports (`117` `< 1,000` flights/yr; `3` unseen in Jan–Aug) | Replaced raw strings with **Bayesian / m-estimate smoothed target encoding (`m = 100`)** fit strictly on Train | Prevents one-hot explosion, shrinks noisy small-airport rates toward train prior (`22.91%`), and falls back cleanly for unseen stations. |

### 1.2 Chronological Temporal Split Summary

All `6,879,483` deduplicated completed flights were sorted chronologically by `(FlightDate, CRSDepTime)` and partitioned strictly by calendar month—with **zero random shuffling across dates** and programmatic assertions confirming `train_max_date < val_min_date` and `val_max_date < test_min_date`.

| Split | Calendar Window | Date Range | Rows | Share (%) | On-Time (`0`) | Delayed (`1`) | Delay Rate (%) | Purpose |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Train** | Jan–Aug 2025 (`Month` 1–8) | `2025-01-01` .. `2025-08-31` | **4,592,366** | 66.75% | 3,540,121 | 1,052,245 | **22.91%** | Model training & target-encoder fitting |
| **Validation** | Sep–Oct 2025 (`Month` 9–10) | `2025-09-01` .. `2025-10-31` | **1,159,898** | 16.86% | 944,788 | 215,110 | **18.55%** | Model comparison, HGB tuning, error analysis & calibration |
| **Test (Holdout)** | Nov–Dec 2025 (`Month` 11–12) | `2025-11-01` .. `2025-12-31` | **1,127,219** | 16.39% | 859,936 | 267,283 | **23.71%** | **Locked untouched** (`test_split_touched = false`) for Week 3 |
| **Total Cohort** | Jan–Dec 2025 | `2025-01-01` .. `2025-12-31` | **6,879,483** | **100.00%** | **5,344,845** | **1,534,638** | **22.31%** | Verified against Week 1 (`6,879,484 − 1` exact dup) |

### 1.3 Feature Inventory (16 Retained Leak-Free Features vs. Dropped Candidates)

| Feature Name | Dtype | Transformation | Modeling Rationale |
|---|---|---|---|
| `Distance` | `float32` | Scheduled stage length (miles) | Controls for haul length and en-route schedule-padding recovery. |
| `Month`, `DayofMonth`, `DayOfWeek`, `is_weekend` | `int8` | Calendar integers & weekend binary flag (`{6, 7}`) | Captures seasonal, monthly, and weekday-vs-weekend demand cycles. |
| `month_sin`, `month_cos` | `float32` | Cyclical encoding of `Month` (`period = 12`) | Places December (`12`) adjacent to January (`1`) continuously. |
| `dep_hour` | `int8` | `(CRSDepTime // 100) % 24` (`2400 → 0`) | Captures the `3.7×` diurnal delay cascade (`05:00` → `19:00`). |
| `crs_dep_sin`, `crs_dep_cos` | `float32` | Cyclical `CRSDepTime` minutes (`period = 1440`) | Preserves midnight continuity without raw `HHMM` jumps (`0659 → 0700`). |
| `crs_arr_sin`, `crs_arr_cos` | `float32` | Cyclical `CRSArrTime` minutes (`period = 1440`) | Captures destination arrival-bank congestion windows. |
| `origin_te`, `dest_te`, `airline_te`, `airline_origin_te` | `float32` | Train-only m-estimate (`m = 100`) target encodings (`349` airports, `14` carriers, `1,611` carrier-hub pairs) | Encodes historical airport/carrier/hub delay propensity while shrinking sparse stations toward the `0.2291` train prior. |

*Six `meta_`-prefixed columns (`meta_flight_date`, `meta_airline`, `meta_origin`, `meta_dest`, `meta_dep_hour`, `meta_month`) are stored alongside `IsDelayed` strictly for slice error diagnostics and excluded programmatically from `X`.*

#### Features Evaluated & Explicitly Dropped

| Dropped Column(s) | Count | Reason for Exclusion |
|---|---:|---|
| `DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `ArrDel15`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay` | 13 | **Post-departure / post-arrival leakage:** Observable only at/after pushback or landing (delay causes are non-null *iff* `ArrDel15 == 1`). Blocked by `FORBIDDEN_LEAKAGE_COLUMNS` assertions and unit tests. |
| `Year` | 1 | **Zero variance:** Constant `2025` across all `7,001,619` rows. |
| Raw `CRSDepTime`, `CRSArrTime` | 2 | **Non-linear clock jumps:** Raw `HHMM` integers jump by `41` at every hour boundary (`0659 → 0700`); replaced by `dep_hour` + cyclical `sin`/`cos`. |
| Raw `FlightDate`, `Origin`, `Dest`, `Reporting_Airline` (strings) | 4 | Replaced in `X` by calendar/cyclical features and train-only smoothed target encodings; preserved only under `meta_*` tags for diagnostics. |

### 1.4 Leakage Prevention Guarantees
1. **Zero Post-Departure Leakage:** Hard programmatic assertions in `src/preprocess.py`, `src/train_evaluate.py`, and `src/metrics_utils.py` verify zero intersection between `FEATURE_COLUMNS` and `FORBIDDEN_LEAKAGE_COLUMNS`.
2. **Zero Temporal Leakage:** Strict forward-chaining monthly splits (`Jan–Aug` → `Sep–Oct` → `Nov–Dec`); `test.parquet` is never referenced by any training, tuning, error-analysis, or calibration script (enforced by static AST/source guard in `tests/test_enhancements.py`).
3. **Zero Target-Encoding Leakage:** All 4 m-estimate encoders (`m = 100`) fit exclusively on `Jan–Aug 2025`, persist frozen lookup maps to `data/processed/encoders.joblib`, and map unseen Sep–Dec stations cleanly to `global_train_mean = 0.229129`.

---

## Task 2 (1.0 Mark): Solution Design & Modular Architecture

### 2.1 End-to-End Pipeline Architecture

![Assignment 4 Pipeline Architecture](figures/architecture_diagram.png)
*Figure B.1: Five-stage leak-free Assignment 4 system and ML pipeline architecture from raw 2025 BTS archives through temporal splitting, baseline/HGB training, calibration, slice diagnostics, and automated pytest verification.*

The system operates identically across the 30-row synthetic CI fixture (`data/sample/sample_flights.csv`) and the full 12-month 2025 BTS dataset (`data/raw/`). Every stateful transformation (`StandardScaler`, m-estimate target encoders, model weights, and Platt/Isotonic calibrators) is fit strictly on the **Train (`Jan–Aug 2025`)** partition and applied transform-only to **Validation (`Sep–Oct 2025`)**, keeping **Test (`Nov–Dec 2025`)** locked.

### 2.2 Modular Component Decomposition

| Module / Component | Owner | Single Responsibility | Inputs | Outputs | Built-In Failure Guards |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`src/preprocess.py`** | Ammad Hassan Khan Baloch (`F24608018`) | Load 12 monthly BTS CSVs, filter disruptions & exact dups, apply temporal split, engineer 16 features & train-only target encodings | `data/raw/bts_2025_*.csv` (or `--sample`) | `data/processed/{train,val,test}.parquet`, `encoders.joblib`, `reports/preprocess_summary.json` | Asserts `0` nulls, `0` forbidden leakage cols, strict chronological date boundaries, and `0` `ArrDel15` mismatches |
| **`src/metrics_utils.py`** | Dua Wahab Khan (`F24608017`) | Canonical 16-feature contract constants, classification metrics, threshold sweeps, slice error analysis, and 300 DPI plotting utilities | `y_true`, `y_prob`, optional `df`, `slice_col`, `threshold` | Metric dicts (`pr_auc`, `roc_auc`, `brier_score`, `f1/precision/recall`), sweep & slice DataFrames, PNGs | Validates non-empty equal-length arrays, `threshold in [0, 1]`, single-class `np.nan` safety, `2400 → 0000` wrap, headless `Agg` backend |
| **`src/baseline_models.py`** | Dua Wahab Khan (`F24608017`) | Deterministic CLI runner training and cross-verifying `dummy_prior`, `dummy_stratified`, and `logreg_balanced` | `--train-path` / `--val-path` Parquet/CSV or `--sample` | `reports/baseline_outputs/{baseline_metrics.json,baseline_metrics.csv,logreg_threshold_sweep.csv}` | Enforces `IsDelayed` + exact 16 `FEATURE_COLUMNS`; fits `StandardScaler` strictly on Train inside `Pipeline`; JSON NaN sanitization |
| **`src/train_evaluate.py`** | Ammad Hassan Khan Baloch (`F24608018`) | Train reference baselines & tune native `HistGradientBoostingClassifier` grid (`random_state=42`) on Train → Val + optimal F1 threshold | `data/processed/{train,val}.parquet`, `preprocess_summary.json` | `data/processed/best_hgb_model.joblib`, `val_predictions.parquet`, `reports/model_comparison.json` | Rejects leakage/`meta_*` columns; verifies `test_split_touched = false`; deterministic seed `42` |
| **`src/error_analysis.py`** | Ammad Hassan Khan Baloch (`F24608018`) | Validation confusion matrices (`0.5000` vs. `0.4583`), 10-bin calibration audit, 14-carrier / 24-hour / 3-tier slice diagnostics, top FN/FP cases | `val_predictions.parquet`, `model_comparison.json` | `reports/error_analysis_summary.json`, 4 diagnostic 300 DPI PNGs (`a4_*.png`) | Enforces exact row conservation (`1,159,898`) across all confusion matrices and slices |
| **`src/enhance_model.py`** | Ammad Hassan Khan Baloch (`F24608018`) | Chronological 500k Train-tail Platt & Isotonic calibration + 5-repeat validation permutation feature importance | `best_hgb_model.joblib`, `train.parquet` (tail), `val.parquet` | `data/processed/calibrators.joblib`, `reports/enhancements_summary.json`, 2 diagnostic 300 DPI PNGs | Fits calibrators strictly on Train-tail (zero Val label leakage); never touches `test.parquet` |
| **`tests/test_*.py`** & **`src/test_pipeline.py`** | Ammad (`26` tests) & Dua (`18` cases) | Automated `pytest` quality gate across preprocessing, contract, leakage, `ArrDelay >= 15`, `2400` wrap, modeling, error analysis, calibration & holdout guard | `src/` modules, processed Parquets, synthetic fixtures | Combined `44/44` passing pytest verification report | Fails build immediately on leakage, boundary drift, hour `24`, NaN predictions, or any `test.parquet` reference in modeling scripts |

---

## Task 3 (2.0 Marks): Candidate Modeling Techniques & References

### 3.1 Candidate Model Comparison

All candidates share the identical 16-feature pre-departure schema, strict chronological split (`Train: Jan–Aug`, `Val: Sep–Oct`, `Test: Nov–Dec [LOCKED]`), and `random_state = 42`.

| Dimension | `DummyClassifier` (`prior` & `stratified`) | `LogisticRegression` (`class_weight="balanced"` + `StandardScaler`) | `HistGradientBoostingClassifier` (scikit-learn native) |
| :--- | :--- | :--- | :--- |
| **Model Family** | Non-parametric trivial baseline (empirical class prevalence) | Parametric generalized linear model (L2-regularized log-odds) | Histogram-based gradient boosted decision trees (GBDT) |
| **Plausibility & Assumptions** | Assumes no feature signal; establishes chance floor (`ROC-AUC = 0.50`) | Assumes additive linear log-odds in standardized features | Non-parametric; captures non-linear diurnal curves & carrier × hub × time interactions |
| **Feature Scaling** | None | **Required** (`StandardScaler` fit strictly on Train inside `Pipeline`) | None (tree splits are monotonic-scale invariant) |
| **Imbalance Handling** | Predicts/samples train prevalence (`22.91%`) | `class_weight="balanced"` upweights minority delayed class | `class_weight="balanced"` + threshold tuning + Train-tail Platt calibration |
| **Strengths** | Instant (`O(n)`); verifies genuine predictive lift | Fast (`4.15s` on 4.59M rows), deterministic, directly interpretable log-odds | Best tabular PR-AUC (`0.2830`), fast histogram binning (`≤ 255` bins), zero external C/OpenMP dependencies |
| **Weaknesses & Tuning Needs** | Zero operational utility (`0.00` recall for `prior`) | Cannot model non-linear diurnal peaks (`05:00 → 19:00 → 23:00`) or multi-way interactions | Requires tuning `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `max_iter`, plus post-hoc calibration |
| **Role in Assignment 4** | **Baseline Floor** (`src/baseline_models.py`, `src/train_evaluate.py`) | **Linear Parametric Benchmark** (`src/baseline_models.py`, `src/train_evaluate.py`) | **Selected Primary Non-Linear Model** (`src/train_evaluate.py`, `src/enhance_model.py`) |

### 3.2 Engineering Rationale: Native `HistGradientBoostingClassifier` Over `LightGBM`
During cross-platform verification, importing `lightgbm` on macOS failed at runtime due to a missing OpenMP shared library (`libomp.dylib`). To preserve zero-friction reproducibility across macOS and Windows workstations without sacrificing histogram-GBDT performance, we selected scikit-learn's native **`HistGradientBoostingClassifier`**, which implements LightGBM-inspired histogram binning (`O(bins)` split finding, Ke et al., 2017) with pre-built wheels, native `random_state = 42` determinism, and seamless integration with `permutation_importance` and post-hoc sigmoid calibration.

### 3.3 Supporting Technique Justifications
- **Cyclical Time Encoding (`sin`/`cos`) with `2400 → 0000` Wrap:** Eliminates artificial midnight and year-end discontinuities (`23:55` vs. `00:05`) for both linear and tree models.
- **Train-Only Smoothed Target Encoding (Micci-Barreca, 2001):** Compresses `352` airports and `1,611` carrier-origin pairs into 4 dense features while regularizing low-volume stations toward the training prior.
- **Platt / Sigmoid Probability Calibration (Platt, 1999):** Corrects the systematic probability upward shift induced by `class_weight="balanced"`, aligning predicted probabilities with empirical delay rates for risk-sensitive stakeholders.

### 3.4 Formal References (5 Peer-Reviewed / Primary Works)
1. **Friedman, J. H. (2001).** *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
2. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems (NeurIPS), 30, 3146–3154.
3. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
4. **Platt, J. C. (1999).** *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* In A. J. Smola et al. (Eds.), *Advances in Large Margin Classifiers* (pp. 61–74). MIT Press.
5. **Micci-Barreca, D. (2001).** *A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems.* ACM SIGKDD Explorations Newsletter, 3(1), 27–32. https://doi.org/10.1145/507533.507538
6. **U.S. DOT / BTS (2025).** *Reporting Carrier On-Time Performance (14 CFR Part 234)*, TranStats: https://www.transtats.bts.gov/ | **NOAA NCEI:** *Local Climatological Data (LCD)*: https://www.ncei.noaa.gov/

---

## Task 4 (2.5 Marks): Implementation, Evaluation, Error Analysis, Calibration & Explainability

All models were trained strictly on **Jan–Aug 2025 Train (`4,592,366` rows)** and evaluated on **Sep–Oct 2025 Validation (`1,159,898` rows; `215,110` delayed / `18.55%`)** with `random_state = 42` and pinned dependencies (`requirements.txt`). Independent execution of Dua's standalone CLI (`src/baseline_models.py`) on `train.parquet`/`val.parquet` reproduced `dummy_prior` (`0.1855`), `dummy_stratified` (`0.1856`), and `logreg_balanced` (`0.2533`) to **100% agreement (4 decimal places)** with `src/train_evaluate.py`.

### 4.1 Unified Validation Model Comparison Table

| Model / Configuration | PR-AUC | ROC-AUC | Delayed F1 | Delayed Recall | Delayed Precision | Brier Score | ECE (10-Bin) | Threshold | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier (prior)` | `0.1855` | `0.5000` | `0.0000` | `0.0000` | `0.0000` | `0.1530` | `0.0437` | `0.5000` | `0.13` |
| `DummyClassifier (stratified)` | `0.1856` | `0.5003` | `0.2055` | `0.2298` | `0.1859` | `0.3295` | — | `0.5000` | `0.10` |
| `LogisticRegression (balanced)` | `0.2533` | `0.6235` | `0.2571` | `0.2430` | `0.2729` | `0.1802` | — | `0.5000` | `4.15` |
| `hgb_lr0.05_leaves31_min100` (`iter=200`) | `0.2774` | `0.6508` | `0.3683` | `0.5981` | `0.2661` | `0.2285` | — | `0.5000` | `32.27` |
| `hgb_lr0.08_leaves63_min100` (`iter=250`) | `0.2807` | `0.6532` | `0.3666` | `0.5708` | `0.2700` | `0.2232` | — | `0.5000` | `38.04` |
| `hgb_lr0.10_leaves63_min50` (`iter=250`) | `0.2811` | `0.6552` | `0.3684` | `0.5749` | `0.2710` | `0.2236` | — | `0.5000` | `40.50` |
| `hgb_lr0.05_leaves127_min200` (Default `t`) | `0.2830` | `0.6560` | `0.3697` | `0.5797` | `0.2714` | `0.2242` | `0.2684` | `0.5000` | `72.90` |
| `hgb_lr0.05_leaves127_min200` (Optimal F1) | `0.2830` | `0.6560` | **`0.3724`** | **`0.6589`** | `0.2596` | `0.2242` | `0.2684` | **`0.4583`** | `72.90` |
| **`HGB + Platt Calibration (Train-tail)`** | **`0.2830`** | **`0.6560`** | — | — | — | **`0.1500`** | `0.0459` | Calibrated | Post-hoc |
| `HGB + Isotonic Calibration (Train-tail)` | `0.2816` | `0.6560` | — | — | — | `0.1505` | **`0.0428`** | Calibrated | Post-hoc |

**Tie-Back to A3 Success Criteria (`REQ-4` & `REQ-5`):** Tuned HGB delivers a **+0.0975 (+52.6% relative)** Validation PR-AUC lift over `DummyClassifier (prior)` (`0.1855 → 0.2830`) and **+0.0297** over balanced `LogisticRegression` (`0.2533 → 0.2830`). Higher leaf capacity (`127` leaves, `min_samples_leaf = 200`) consistently outperformed shallower trees by capturing non-linear `dep_hour × airline × hub` interactions.

![Precision-Recall and ROC Curves](figures/a4_pr_roc_curves.png)
*Figure B.2: Validation PR and ROC curves comparing tuned HGB (`PR-AUC = 0.2830`, `ROC-AUC = 0.6560`), balanced LogisticRegression (`0.2533` / `0.6235`), and Dummy prior (`0.1855` / `0.5000`).*

### 4.2 Threshold Trade-Off & Confusion Matrices

| Operating Point | TN | FP | FN | TP | Total | Recall | Precision | FNR | FPR | Delayed F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (`t = 0.5000`) | `610,063` | `334,725` | `90,414` | `124,696` | `1,159,898` | `57.97%` | `27.14%` | `42.03%` | `35.43%` | `0.3697` |
| Optimal Val-F1 (`t = 0.4583`) | `540,476` | `404,312` | `73,384` | `141,726` | `1,159,898` | `65.89%` | `25.96%` | `34.11%` | `42.79%` | `0.3724` |

Lowering the threshold from `0.5000` to `0.4583` recovers **`17,030` additional delayed flights** (cutting FNR from `42.03%` to `34.11%`) at a modest precision shift (`27.14% → 25.96%`), directly serving airline NOCs and tight-connection passengers for whom missed delays are costlier than precautionary alerts.

![Confusion Matrices Comparison](figures/a4_confusion_matrices.png)
*Figure B.3: Side-by-side Validation confusion matrices for tuned HGB at default `t = 0.5000` (left) and optimal Validation-F1 `t = 0.4583` (right) across all 1,159,898 flights.*

### 4.3 Post-Hoc Probability Calibration (Platt Scaling vs. Isotonic Regression)
Uncalibrated `class_weight="balanced"` HGB shifts predicted probabilities upward (`mean = 0.4538` vs. `0.1855` actual), inflating Brier Score to `0.2242` (`ECE = 0.2684`) despite strictly monotonic bin ordering. Fitting **Platt Scaling (`sigmoid`)** and **Isotonic Regression** strictly on a chronological **500,000-row Train-tail holdout** (`2025-08-05` to `2025-08-31`, `21.65%` delayed) cuts Validation **Brier Score to `0.1500` (Platt)** and **`0.1505` (Isotonic)**—beating the `0.1530` prior baseline—and slashes **ECE by 82.9%–84.0%** (`0.0459` / `0.0428`). **Platt Scaling** is preferred because it achieves the lowest Brier Score (`0.1500`, mean prob `0.2220`) while strictly preserving HGB's exact ranking (`PR-AUC = 0.2830`, `ROC-AUC = 0.6560`), whereas Isotonic introduces minor step-function ties (`PR-AUC = 0.2816`).

![Calibration Curve](figures/a4_calibration_curve.png)
*Figure B.4: Pre-calibration reliability diagram showing the upward probability shift of balanced HGB alongside monotonic rank ordering.*

![Calibration Comparison](figures/a4_calibration_comparison.png)
*Figure B.5: Post-hoc reliability diagram and density comparison confirming Platt Scaling (`Brier = 0.1500`) and Isotonic Regression (`ECE = 0.0428`) align closely with the diagonal.*

### 4.4 Subgroup Slice Error Analysis & Concrete Failure Cases (`t = 0.4583`)

- **Diurnal Profile:** Early-morning departures (`05:00`, `5.98%` delayed) suffer high FNR (`97.78%`, `PR-AUC 0.0857`) because unexpected mechanical/crew/fog shocks are invisible to schedule-only features; evening peak (`19:00`, `28.10%` delayed) reaches **`90.33%` Recall**, **`30.09%` Precision**, and **`0.3334` PR-AUC**.
- **Carrier Diagnostics (14 Airlines):** `B6` (`0.3399` PR-AUC, `0.4382` F1) and `WN` (`0.3277` PR-AUC, `0.4266` F1) exhibit the strongest signal; punctual carriers `HA` (`15.00%` delayed, `66.60%` FNR) and `DL` (`14.23%` delayed, `55.07%` FNR) experience higher miss rates under a single global threshold.
- **Origin Volume-Tier Fairness:**

| Origin Volume Tier | Airports | Flights | Actual Delay Rate | PR-AUC | Recall | Precision | FNR | FPR | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-10 Hubs** (`ATL, CLT, DEN, DFW, LAS, LAX, ORD, PHX, SEA, SFO`) | `10` | `394,036` | `19.68%` | `0.2870` | `70.48%` | `25.52%` | `29.52%` | `50.39%` | `0.3748` |
| **Mid-Volume (`>= 1,000`)** | `119` | `703,999` | `18.10%` | `0.2834` | `63.40%` | `26.51%` | `36.60%` | `38.83%` | `0.3739` |
| **Low-Volume (`< 1,000`)** | `217` | `61,863` | `16.42%` | `0.2546` | `62.04%` | `23.12%` | `37.96%` | `40.53%` | `0.3369` |

![Slice Diagnostics by Hour and Airline](figures/a4_error_by_hour_airline.png)
*Figure B.6: Validation slice diagnostics at `t = 0.4583` across scheduled departure hours `0–23` and all 14 reporting airlines.*

#### Concrete High-Confidence Failure Cases & Root-Cause Interpretation

| Failure Type | Representative Validation Examples (`Date`, `Carrier`, `Route`, `Hour`, `y_prob`) | Root-Cause Pattern |
| :--- | :--- | :--- |
| **High-Confidence False Negatives** *(Delayed, lowest risk)* | `2025-09-26 WN HNL→OGG 05:00` (`0.0600`); `2025-09-06 WN HNL→ITO 06:00` (`0.0613`); `2025-09-15 WN LIH→HNL 06:00` (`0.0620`); `2025-10-29 HA HNL→LIH 05:00` (`0.0728`) | First-wave inter-island Hawaii departures have very low historical delay rates; isolated 05:00 mechanical/crew disruptions cannot be predicted from schedule metadata alone. |
| **High-Confidence False Positives** *(On-time, highest risk)* | `2025-09-14 UA MCO→EWR 17:00` (`0.9148`); `2025-09-14 UA ORD→EWR 18:00` (`0.9092`); `2025-10-16 UA MCO→EWR 17:00` (`0.9067`); `2025-10-02 UA MCO→EWR 17:00` (`0.9046`) | Evening `UA` arrivals into Newark (`EWR`) carry high Jan–Aug summer-storm risk; without live/NOAA weather, the model cannot distinguish a clear autumn evening from a convective storm evening. |

### 4.5 Feature Importance & Explainability (5-Repeat Validation Permutation Audit)

Computed on a deterministic `100,000`-row sample of `val.parquet` (`scoring="average_precision"`, `random_state=42`):
- **Top Drivers:** `crs_dep_sin` (**#1**, `+0.0338 ± 0.0010`), `airline_origin_te` (**#2**, `+0.0159 ± 0.0009`), `dest_te` (**#3**, `+0.0129 ± 0.0005`), `DayOfWeek` (**#4**, `+0.0113 ± 0.0005`), `crs_arr_cos` (**#5**, `+0.0113 ± 0.0007`), `airline_te` (**#6**, `+0.0085`), `crs_arr_sin` (**#7**, `+0.0064`), `Distance` (**#8**, `+0.0025`).
- **Actionable Pruning Finding:** `DayofMonth` exhibits **negative** validation importance (**`-0.0103 ± 0.0006`**), confirming that tree splits on day-of-month overfit Jan–Aug holiday/storm dates that do not recur on the same day numbers in Sep–Oct. `Month`, `month_sin`, and `is_weekend` scored `0.0000`.

![Permutation Feature Importance](figures/a4_feature_importance.png)
*Figure B.7: 5-repeat permutation feature importance (mean decrease in Validation PR-AUC with ±1 std error bars) across all 16 leak-free features.*

---

## Task 5 (1.0 Mark): Trade-Offs, Risks, Traceability & Week 3 Resolution Plan

### 5.1 Design Trade-Offs with Verified Validation Evidence

| Trade-Off Dimension | Chosen Approach | Alternative Considered | Empirical Validation Evidence (`Sep–Oct 2025` Val) |
| :--- | :--- | :--- | :--- |
| **Primary Metric (Imbalance)** | **PR-AUC** + ROC-AUC, Brier, Delayed F1/Recall/Precision | Raw classification accuracy | `DummyClassifier (prior)` hits `81.45%` accuracy with `0.0000` delayed recall. PR-AUC cleanly separates Dummy (`0.1855`) vs. Balanced LogReg (`0.2533`) vs. Tuned HGB (`0.2830`, `+52.6%` relative gain). |
| **Operating Threshold** | Explicit threshold sweep (`t = 0.4583` Val-F1) | Fixed default `t = 0.5000` | Lowering `t` from `0.5000` to `0.4583` raises Recall `0.5797 → 0.6589` (`+17,030` delays caught) and F1 `0.3697 → 0.3724` at a small precision drop (`0.2714 → 0.2596`). |
| **Validation Strategy** | Strict Temporal Split (`Jan–Aug` / `Sep–Oct` / `Nov–Dec`) | Random 5-fold CV | Prevents same-day storm/cascade leakage; delivers honest out-of-time `ROC-AUC = 0.6560` (HGB) vs. `0.6235` (LogReg) and `0.5000` (Prior). |
| **Tree Implementation** | Native `HistGradientBoostingClassifier` | `LightGBM` (`lightgbm`) | Avoids macOS `libomp.dylib` failure while delivering `0.2830` PR-AUC (`+0.0297` over LogReg) in `72.9s` across 4.59M rows. |
| **High-Cardinality Encoding** | Train-only m-estimate (`m = 100`) target encoding | Sparse one-hot encoding (`352+` airports) | Compresses hubs into 4 dense features (`airline_origin_te` #2 `+0.0159`, `dest_te` #3 `+0.0129`) at a mild regional FNR gap (`37.96%` Low-Volume vs. `29.52%` Top-10 Hubs). |
| **Probability Calibration** | Train-tail **Platt / Sigmoid Calibration** | Uncalibrated balanced HGB scores | Cuts Brier `0.2242 → 0.1500` (beating `0.1530` prior) and ECE `0.2684 → 0.0459` (mean prob `0.2220` vs. `0.1855` actual) while preserving `PR-AUC = 0.2830`. |

### 5.2 Technical, Operational & Ethical Risk Register

| Risk | Likelihood | Impact | Mitigation Implemented / Planned |
| :--- | :---: | :---: | :--- |
| **1. Cancellation & Diversion Exclusion Bias** | High | High | Always co-report cancellation (`102,876`) and diversion (`19,258`) counts; frame predictions explicitly as conditional on completion (`P(ArrDelay >= 15, Completed)`). |
| **2. Missing NOAA Weather & Hub Confounding** | High | High | Documented in `data_sources.md` and confirmed by clear-evening `EWR` FPs & Hawaii FNs; join hourly NOAA LCD/ASOS weather in Week 3. |
| **3. Holiday Temporal Shift (`Nov–Dec` Test)** | Medium | High | Keep `Nov–Dec 2025` (`23.71%` delayed) strictly locked until single-shot Week 3 final evaluation to measure holiday drift honestly. |
| **4. Cold-Start Unseen Stations** | Medium | Medium | Bayesian smoothing (`m = 100`) + `fillna(global_train_mean)` cleanly handles the 3 seasonal airports unseen in Jan–Aug. |
| **5. Post-Departure Leakage** | Low *(guarded)* | Critical | Immutable `FEATURE_COLUMNS` contract + automated leakage & holdout-guard tests (`44/44` passing). |

### 5.3 Assignment 3 → Assignment 4 Traceability Matrix

| A3 Requirement / Finding | A3 Quantitative Evidence | A4 Design & Modeling Decision | Implementing Artifact / Verification |
| :--- | :--- | :--- | :--- |
| **`REQ-1` Official DOT Target** (`problem_formulation.md`) | `ArrDelay >= 15` = `22.31%` delayed full-year (`18.79%` Jan); `0` mismatches vs. `ArrDel15` | Standardized `IsDelayed = (ArrDelay >= 15)` & prioritized PR-AUC over accuracy | `src/preprocess.py`, `src/metrics_utils.py`, `test_target_delay_boundary_15_minutes`, `test_arr_delay_boundary_*` |
| **`REQ-1` Structural Nulls** (`data_quality_report.md`) | `122,135` null `ArrDelay` (`102,876` Cancelled + `19,258` Diverted + `1` telemetry) | Exclude null `ArrDelay` rows without imputation; log & co-report disruption counts | `src/preprocess.py`, `reports/preprocess_summary.json`, `reports/data_preparation.md` |
| **`REQ-2` Post-Hoc Leakage** (`data_sources.md`, `data_quality_report.md`) | `12` post-departure/cause cols (`LateAircraft`+`Carrier` = `71.64%` of delayed mins) | Locked strict 16-feature pre-departure schema blocking all 23+ post-departure cols | `FEATURE_COLUMNS` & `FORBIDDEN_LEAKAGE_COLUMNS` in `src/preprocess.py`, `src/metrics_utils.py`, `tests/` |
| **`REQ-3` & `H1` Diurnal Curve** (`assignment_3_eda.ipynb`) | Delay rate climbs `3.7×` (`8.85%` at `05:00` → `32.58%` at `19:00`) | Engineered `dep_hour` + cyclical `crs_dep_sin/cos` & `crs_arr_sin/cos` (`2400 → 0000` wrap); `crs_dep_sin` ranked **#1** (`+0.0338`) | `src/preprocess.py`, `src/enhance_model.py`, `test_midnight_2400_wrap_*`, `test_time_wrap_2400_*` |
| **`REQ-4`/`REQ-5` & `H2` Carrier/Hub Skew** (`stakeholder_analysis.md`) | `14` carriers (`17.28%–27.91%`), `117/352` airports `< 1,000` flights | Train-only m-estimate (`m = 100`) target encodings + airline & volume-tier slice diagnostics | `src/preprocess.py`, `src/error_analysis.py`, `reports/modeling_results.md` |
| **`REQ-5` & `H4` Weather & Seasonal Drift** (`data_sources.md`) | `63,404` weather-coded cancellations; `Sep` (`16.63%`) vs. `Jul` (`28.89%`) & `Dec` (`26.77%`) | Train-tail Platt calibration (`Brier 0.2242 → 0.1500`); locked `Nov–Dec` test; scoped NOAA weather for Week 3 | `src/enhance_model.py`, `tests/test_enhancements.py`, Section 5.4 below |

### 5.4 Week 3 Resolution Plan & Extra Evidence Needed
1. **Feature Pruning Ablation:** Drop `DayofMonth` (`-0.0103` validation permutation importance) and zero-gain calendar flags (`Month`, `month_sin`, `is_weekend`), comparing Validation PR-AUC and Brier Score against the 16-feature baseline (`0.2830` / `0.1500`).
2. **External NOAA Weather & Schedule-Congestion Features:** Join hourly NOAA LCD/ASOS weather (precipitation, wind gusts, visibility, IFR ceiling) and ±1-hour scheduled departure/arrival bank density to test whether clear-evening `EWR` False Positives drop and Validation PR-AUC rises.
3. **Volume-Tier Fairness Tuning:** Evaluate smoothing strength (`m` sweep) and tier-aware thresholds to narrow the `-0.0324` PR-AUC / `+8.44 pp` FNR gap on `< 1,000`-flight regional airports (`0.2546` PR-AUC, `37.96%` FNR vs. Top-10 Hubs `0.2870`, `29.52%`).
4. **Single-Shot Locked Holdout Evaluation (`Nov–Dec 2025`):** After freezing all Week 3 modeling choices on Validation, unlock `data/processed/test.parquet` (`1,127,219` rows, `23.71%` delayed) exactly once to report unbiased winter-holiday generalization and seasonal calibration drift.

---

## Task 6 (0.5 Marks): Reproducibility, Repository Guide & AI Tool Usage

### 6.1 End-to-End Reproducibility Instructions & Expected Outputs

Requires **Python 3.10+** (verified on **Python 3.14.3** on macOS arm64; zero external OpenMP binary dependencies).

```bash
# 1. Clone repository, create virtual environment, and install pinned dependencies
git clone https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction.git
cd AI-Based-Airline-Flight-Delay-Prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Place 12 monthly 2025 BTS Prezipped CSVs in data/raw/ (bts_2025_01.csv .. bts_2025_12.csv)
#    (Or append --sample to preprocess.py / baseline_models.py to verify offline on data/sample/sample_flights.csv)

# 3. Build leak-free temporal splits + 16 features (Train Jan-Aug / Val Sep-Oct / Locked Test Nov-Dec)
python src/preprocess.py --input-dir data/raw --output-dir data/processed
#    Expected: 6,879,483 rows (4,592,366 Train / 1,159,898 Val / 1,127,219 Test), 0 nulls, reports/preprocess_summary.json

# 4. Cross-check standalone baselines on Train -> Validation (never Test)
python src/baseline_models.py --train-path data/processed/train.parquet --val-path data/processed/val.parquet --out-dir reports/baseline_outputs --threshold 0.5
#    Expected: Val PR-AUC dummy_prior=0.1855, dummy_stratified=0.1856, logreg_balanced=0.2533

# 5. Train & tune HistGradientBoostingClassifier on Train -> Validation
python src/train_evaluate.py
#    Expected: hgb_lr0.05_leaves127_min200 Val PR-AUC=0.2830, ROC-AUC=0.6560, Opt-F1=0.3724 @ t=0.4583

# 6. Run Validation error analysis, slice diagnostics & 4 diagnostic 300 DPI plots
python src/error_analysis.py
#    Expected: reports/error_analysis_summary.json + 4 PNGs (a4_{confusion_matrices,pr_roc_curves,calibration_curve,error_by_hour_airline}.png)

# 7. Run Train-tail Platt/Isotonic calibration & 5-repeat permutation feature importance
python src/enhance_model.py
#    Expected: Platt Brier=0.1500, ECE=0.0459, crs_dep_sin #1 (+0.0338), DayofMonth (-0.0103) + 2 PNGs

# 8. Execute BOTH automated pytest suites (combined 44/44 verification gate)
pytest -v tests/ src/test_pipeline.py
#    Expected: 44 passed (26 in tests/ + 18 parametrized cases in src/test_pipeline.py)

# 9. Rebuild cumulative Assignment 4 DOCX & PDF report
python reports/build_assignment4_report.py
#    Expected: reports/Assignment_4_Final_Report.docx & reports/Assignment_4_Final_Report.pdf
```

### 6.2 AI Tool Usage
Ammad Hassan Khan Baloch (`F24608018` / `f24608018-web`) and Dua Wahab Khan (`F24608017` / `Dua-Codes` / `f24608017-dot`) carried out the core engineering, analytical, and decision-making work across Assignment 3 and Assignment 4—including full-year 2025 BTS dataset acquisition and cleaning, leakage-prevention rules, temporal split design, the 16-feature contract, model training and hyperparameter tuning across `6.88M` flights, post-hoc calibration and permutation importance execution, error and slice analysis, baseline/metrics CLI design, architecture diagramming, literature justification, automated `pytest` verification, and Git/PR integration. AI tools (**Google Gemini** and **Google Antigravity**) were used strictly as supporting assistants for CLI/boilerplate scaffolding, Matplotlib layout debugging, Markdown/DOCX/PDF formatting checks, and proofreading. A complete weekly record of attribution and verification is maintained in `docs/ai_usage_log.md`.

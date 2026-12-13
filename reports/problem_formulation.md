# Problem Formulation: U.S. Commercial Flight Delay Analysis & Prediction Readiness

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Module 2 (Foundational Documentation)  
**Author:** Person 2 (`person2-analysis-docs`)  
**Standard Delay Definition:** `ARR_DELAY >= 15` (U.S. DOT / BTS On-Time Performance Rule)

---

## 1. Problem Statement

Flight delays are a persistent operational bottleneck across the U.S. National Airspace System (NAS), imposing compounding costs on airlines, airport operators, and the traveling public:

- **Operational Impact:** Modern hub-and-spoke airline schedules rely on tight aircraft turnarounds and synchronized crew pairings. An initial delay on an early flight leg propagates downstream across subsequent aircraft rotations (`LATE_AIRCRAFT_DELAY`), causing missed gate windows, crew duty-time expirations, and localized tarmac congestion.
- **Financial Impact:** Prolonged taxi-out queues, airborne holding patterns, and schedule recovery actions (aircraft swaps, reserve crew call-outs, passenger rebooking, and meal/hotel vouchers) drive substantial direct operating costs for carriers while reducing overall asset utilization.
- **Passenger Impact:** Arrival delays erode itinerary reliability, trigger missed hub connections, disrupt business and personal commitments, and increase passenger frustration—particularly when delay risks vary sharply by carrier, departure hour, and season without clear pre-booking visibility.

Before building an AI-based predictive model, the team must systematically quantify baseline delay incidence and severity across the core operational dimensions available in flight operations logs: **reporting carriers**, **scheduled departure time windows**, and **monthly/seasonal cycles**. Separating routine schedule variance from systematic delay patterns is essential both for actionable operational diagnostics and for designing leak-free downstream machine learning pipelines.

---

## 2. Project Objectives

### 2.1 Primary Exploratory & Statistical Objectives (Assignment 3)
1. **Quantify Baseline Delay Incidence & Severity:** Measure the overall share of completed domestic flights meeting the official delayed threshold (`ARR_DELAY >= 15`) alongside summary severity statistics (mean, median, interquartile range, and upper-tail percentiles of arrival delay minutes).
2. **Evaluate Carrier-Level Disparities:** Compare delay rates and delay durations across reporting carriers (`OP_UNIQUE_CARRIER`) to identify operational performance gaps and variance across network structures.
3. **Characterize Diurnal / Hourly Propagation:** Analyze how delay rates and mean arrival delays evolve across scheduled local departure hours (`CRS_DEP_TIME`), capturing the daily buildup of cascading congestion from early-morning departures through late-evening banks.
4. **Assess Monthly & Seasonal Cycles:** Track month-over-month (`MONTH`) delay fluctuations and disruption rates (cancellations and diversions) driven by winter weather, summer convective storms, and peak holiday traffic.

### 2.2 Downstream Predictive Modeling Alignment
1. **Standardized Target Definition:** Establish a canonical, reproducible binary classification target (`IS_DELAYED = 1` when `ARR_DELAY >= 15`, `0` when `ARR_DELAY < 15`) and a continuous severity target (`ARR_DELAY`) for regression or two-stage modeling.
2. **Leakage-Free Feature Design:** Distinguish strictly pre-departure predictors (`MONTH`, day-of-week, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, scheduled departure hour from `CRS_DEP_TIME`, `DISTANCE`, and planned surface weather conditions) from post-hoc or realization-time variables (`DEP_DELAY`, `CARRIER_DELAY`, `WEATHER_DELAY`, `NAS_DELAY`, `SECURITY_DELAY`, `LATE_AIRCRAFT_DELAY`) that must be excluded from pre-departure forecasting models.
3. **Data Readiness & Stratification:** Inform train/validation/test splitting strategies (e.g., temporal splits and class-imbalance handling) based on observed seasonal drift and target base rates.

---

## 3. Scope

### 3.1 In-Scope
- **Primary Operational Universe:** U.S. domestic scheduled commercial passenger flights recorded in the **Bureau of Transportation Statistics (BTS) Reporting Carrier On-Time Performance** dataset.
- **Core Schema Alignment:** Flight date and calendar fields (`FL_DATE`, `MONTH`), carrier code (`OP_UNIQUE_CARRIER`), origin/destination airports (`ORIGIN`, `DEST`), scheduled departure time (`CRS_DEP_TIME`), delay metrics (`DEP_DELAY`, `ARR_DELAY`), disruption flags (`CANCELLED`, `DIVERTED`), and stage length (`DISTANCE`), validated against `data/sample/sample_flights.csv`.
- **Conceptual External Augmentation:** Hourly surface meteorological observations from the **National Oceanic and Atmospheric Administration (NOAA)** (e.g., Local Climatological Data / Integrated Surface Database) scoped as the planned secondary source for weather-aware feature engineering in subsequent modeling stages.

### 3.2 Out-of-Scope (Assignment 3)
- International routes, non-reporting Part 135 / small regional operators exempt from BTS reporting rules, and military or general aviation traffic.
- Real-time streaming ADS-B radar telemetry, airline proprietary maintenance logs, or internal crew-rostering databases.
- Production ML model training, hyperparameter optimization, and deployment APIs (deferred to later modeling modules built on this analytical foundation).

---

## 4. Key Operational Assumptions

| Area | Operational Assumption | Analytical Rationale |
| :--- | :--- | :--- |
| **Binary Delay Threshold** | **`ARR_DELAY >= 15`** is classified as **Delayed (`1`)**; **`ARR_DELAY < 15`** (including negative/early arrivals) is classified as **On-Time (`0`)**. | Matches the official U.S. Department of Transportation (DOT) / BTS On-Time Performance definition, ensuring consistency with federal benchmarks and across all team artifacts. |
| **Cancelled & Diverted Flights** | Records where `CANCELLED == 1` or `DIVERTED == 1` have null `ARR_DELAY` and are **excluded** from `ARR_DELAY` duration averages and binary arrival-delay denominators, while being **tracked separately** as disruption counts and rates. | Cancelled and diverted flights never complete their scheduled arrival, so `ARR_DELAY` is structurally undefined. Imputing `0` or arbitrary values would distort severity averages, while silently ignoring them would mask severe operational failures. |
| **Local Time Zone Alignment** | `CRS_DEP_TIME` is recorded in **local airport time** (`HHMM` 24-hour format, e.g., `630` = 06:30, `2115` = 21:15). | Grouping flights by local departure hour accurately reflects airport-level diurnal congestion banks (morning push vs. evening peak). Cross-airport duration checks or external weather joins will require explicit IANA time zone / UTC mapping. |
| **Departure vs. Arrival Focus** | Primary delay labeling relies on `ARR_DELAY` rather than `DEP_DELAY`. | Passengers and downstream connections experience arrival punctuality; flights departing slightly late can sometimes recover time en route via schedule padding or favorable winds, whereas on-time departures can still arrive delayed due to en-route or arrival-terminal congestion. |

---

## 5. Constraints & Risks

1. **Computational & Memory Constraints:** Full multi-year BTS On-Time Performance extracts contain millions of flight records and dozens of columns, easily exhausting standard workstation memory if loaded with default `object`/`float64` pandas dtypes. Pipelines must enforce explicit column pruning, compact dtypes (`category`, `int32`/`float32`), or chunked/Parquet workflows.
2. **Spatial & Temporal Weather Join Complexity:** Integrating NOAA weather observations introduces non-trivial engineering risks: mapping NOAA station identifiers (WBAN/ICAO) to 3-letter IATA airport codes (`ORIGIN`/`DEST`), aligning irregular sub-hourly METAR updates to scheduled departure/arrival hours, and handling Daylight Saving Time transitions without off-by-one-hour errors.
3. **Class Imbalance:** In typical U.S. domestic operations, on-time flights (`ARR_DELAY < 15`) substantially outnumber delayed flights (`ARR_DELAY >= 15`). Downstream classifiers evaluated solely on accuracy risk trivial majority-class bias and will require probability calibration, ROC-AUC/PR-AUC tracking, or class weighting.
4. **Network & Geographic Confounding:** Raw carrier delay averages conflate operational efficiency with route geography (e.g., airlines concentrated in congested Northeast airspace or winter-storm hubs face higher baseline exposure to NAS and weather delays).
5. **Data Integrity & Duplicates:** Raw CSV extracts and manual merges can introduce duplicate flight records or malformed timestamps; automated schema and duplicate profiling must precede metric aggregation.

---

## 6. Success Criteria

Assignment 3 (Person 2 scope) is considered complete and successful when all of the following criteria are met:

- **Reproducible Codebase:** Clean, modular Python scripts (`src/data_profile.py` and `src/delay_analysis.py`) execute deterministically from the project root, handle null/cancelled/diverted edge cases cleanly, and validate end-to-end against `data/sample/sample_flights.csv` as well as full BTS CSV inputs.
- **Strict Standard Adherence:** Every summary table, statistic, script condition, and chart enforces **`ARR_DELAY >= 15`** as the sole binary arrival-delay definition, with cancelled and diverted flights reported separately.
- **Publication-Ready Visuals:** Standalone, clearly labeled figures saved under `figures/` communicate overall delay distributions, carrier comparisons, hourly departure propagation, and monthly trends.
- **Foundational & Analytical Documentation:** Complete foundational reports (`reports/problem_formulation.md`, `reports/stakeholder_analysis.md`, `reports/data_sources.md`) and an independent empirical findings report (`reports/additional_analysis.md`) are committed cleanly on branch `person2-analysis-docs` without modifying Person 1's deliverables.

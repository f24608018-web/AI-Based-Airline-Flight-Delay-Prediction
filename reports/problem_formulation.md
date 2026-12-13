# Problem Formulation: U.S. Commercial Flight Delay Analysis & Prediction Readiness

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Module 2 (Foundational Documentation)  
**Author:** Person 2 (`person2-analysis-docs`)  
**Standard Delay Definition:** `ArrDelay >= 15` (U.S. DOT / BTS On-Time Performance Rule; equivalent to `ARR_DELAY >= 15`)

---

## 1. Problem Statement

Flight delays are a persistent operational bottleneck across the U.S. National Airspace System (NAS), imposing compounding costs on airlines, airport operators, and the traveling public:

- **Operational Impact:** Modern hub-and-spoke airline schedules rely on tight aircraft turnarounds and synchronized crew pairings. An initial delay on an early flight leg propagates downstream across subsequent aircraft rotations (`LateAircraftDelay`), causing missed gate windows, crew duty-time expirations, and localized tarmac congestion.
- **Financial Impact:** Prolonged taxi-out queues (`TaxiOut`), airborne holding patterns, and schedule recovery actions (aircraft swaps, reserve crew call-outs, passenger rebooking, and meal/hotel vouchers) drive substantial direct operating costs for carriers while reducing overall asset utilization.
- **Passenger Impact:** Arrival delays erode itinerary reliability, trigger missed hub connections, disrupt business and personal commitments, and increase passenger frustration—particularly when delay risks vary sharply by carrier, departure hour, and season without clear pre-booking visibility.

Before building an AI-based predictive model, the team must systematically quantify baseline delay incidence and severity across the core operational dimensions available in flight operations logs: **reporting carriers** (`Reporting_Airline`), **scheduled departure time windows** (`CRSDepTime`), and **monthly/seasonal cycles** (`Month`). Separating routine schedule variance from systematic delay patterns is essential both for actionable operational diagnostics and for designing leak-free downstream machine learning pipelines.

---

## 2. Project Objectives

### 2.1 Primary Exploratory & Statistical Objectives (Assignment 3)
1. **Quantify Baseline Delay Incidence & Severity:** Measure the overall share of completed domestic flights meeting the official delayed threshold (`ArrDelay >= 15`, matching the BTS `ArrDel15` indicator) alongside summary severity statistics (mean, median, interquartile range, and upper-tail percentiles of arrival delay minutes).
2. **Evaluate Carrier-Level Disparities:** Compare delay rates and delay durations across reporting carriers (`Reporting_Airline`) to identify operational performance gaps and variance across network structures.
3. **Characterize Diurnal / Hourly Propagation:** Analyze how delay rates and mean arrival delays evolve across scheduled local departure hours (`CRSDepTime`), capturing the daily buildup of cascading congestion from early-morning departures through late-evening banks.
4. **Assess Monthly & Seasonal Cycles:** Track month-over-month (`Month`) delay fluctuations and disruption rates (`Cancelled` and `Diverted` flights) driven by winter weather, summer convective storms, and peak holiday traffic.

### 2.2 Downstream Predictive Modeling Alignment
1. **Standardized Target Definition:** Establish a canonical, reproducible binary classification target (`IS_DELAYED = 1` when `ArrDelay >= 15`, `0` when `ArrDelay < 15`) and a continuous severity target (`ArrDelay`) for regression or two-stage modeling.
2. **Leakage-Free Feature Design:** Distinguish strictly pre-departure predictors (`Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`, `Origin`, `Dest`, scheduled departure hour from `CRSDepTime`, `CRSElapsedTime`, `Distance`, and planned surface weather conditions) from post-hoc or realization-time variables (`DepDelay`, `DepTime`, `TaxiOut`, `WheelsOff`, `ArrTime`, `ActualElapsedTime`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`) that must be excluded from pre-departure forecasting models.
3. **Data Readiness & Stratification:** Inform train/validation/test splitting strategies (e.g., temporal splits and class-imbalance handling) based on observed seasonal drift and target base rates.

---

## 3. Scope

### 3.1 In-Scope
- **Downloaded Primary Operational Dataset:** U.S. domestic scheduled commercial passenger flights in the downloaded **2025 Bureau of Transportation Statistics (BTS) Prezipped Reporting Carrier On-Time Performance** archive (`data/raw/bts_2025_01.csv`–`bts_2025_12.csv`, **7,001,619** total flight records across **12 months** and **110 raw columns**; **6,879,484** valid completed flights across **352** airports and **14** carriers), alongside a single-month January 2025 CLI validation benchmark (`bts_2025_01.csv`, `539,747` raw rows).
- **Core Schema Alignment:** Flight date and calendar fields (`FlightDate`, `Month`), carrier code (`Reporting_Airline`), origin/destination airports (`Origin`, `Dest`), scheduled departure time (`CRSDepTime`), delay metrics (`DepDelay`, `ArrDelay`), disruption flags (`Cancelled`, `Diverted`), and stage length (`Distance`). Both `src/data_profile.py` and `src/delay_analysis.py` automatically map these 2025 BTS CamelCase columns alongside the uppercase schema (`FL_DATE`, `MONTH`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`, `DEP_DELAY`, `ARR_DELAY`, `CANCELLED`, `DIVERTED`, `DISTANCE`) used in `data/sample/sample_flights.csv`.
- **Planned Secondary External Augmentation (Not Yet Downloaded):** Hourly surface meteorological observations from the **National Oceanic and Atmospheric Administration (NOAA)** (Local Climatological Data / Integrated Surface Database) scoped for future weather-aware modeling phases.

### 3.2 Out-of-Scope (Assignment 3)
- International routes, non-reporting Part 135 / small regional operators exempt from BTS reporting rules, and military or general aviation traffic.
- Real-time streaming ADS-B radar telemetry, airline proprietary maintenance logs, or internal crew-rostering databases.
- Downloading/joining live NOAA feeds and production ML model training/deployment (deferred to subsequent modeling modules built on this analytical foundation).

---

## 4. Key Operational Assumptions

| Area | Operational Assumption | Analytical Rationale |
| :--- | :--- | :--- |
| **Binary Delay Threshold** | **`ArrDelay >= 15`** (or `ARR_DELAY >= 15`) is classified as **Delayed (`1`)**; **`ArrDelay < 15`** (including negative/early arrivals) is classified as **On-Time (`0`)**. | Matches the official U.S. Department of Transportation (DOT) / BTS On-Time Performance definition, ensuring consistency with federal benchmarks and across all team artifacts. |
| **Cancelled & Diverted Flights** | Records where `Cancelled == 1` or `Diverted == 1` have null `ArrDelay` and are **excluded** from `ArrDelay` duration averages and binary arrival-delay denominators, while being **tracked separately** as disruption counts and rates. | Cancelled and diverted flights never complete their scheduled arrival, so `ArrDelay` is structurally undefined. Imputing `0` or arbitrary values would distort severity averages, while silently ignoring them would mask severe operational failures. |
| **Local Time Zone Alignment** | `CRSDepTime` is recorded in **local airport time** (`HHMM` 24-hour format, e.g., `659` = 06:59, `1725` = 17:25). | Grouping flights by local departure hour accurately reflects airport-level diurnal congestion banks (morning push vs. evening peak). Cross-airport duration checks or external NOAA weather joins will require explicit IANA time zone / UTC mapping. |
| **Departure vs. Arrival Focus** | Primary delay labeling relies on `ArrDelay` rather than `DepDelay`. | Passengers and downstream connections experience arrival punctuality; flights departing slightly late can sometimes recover time en route via schedule padding or favorable winds, whereas on-time departures can still arrive delayed due to en-route or arrival-terminal congestion. |

---

## 5. Constraints & Risks

1. **Computational & Memory Constraints:** Full multi-month 2025 BTS Prezipped CSVs contain ~540k rows and 110 raw columns *per month* (`857 MB` in-memory for January 2025 alone). Pipelines must enforce explicit column selection (`usecols`), compact dtypes, or Parquet conversion as additional months are added.
2. **Spatial & Temporal Weather Join Complexity (Planned NOAA Integration):** Integrating NOAA weather observations introduces non-trivial engineering risks: mapping NOAA station identifiers (WBAN/ICAO) to 3-letter IATA airport codes (`Origin`/`Dest`), aligning irregular sub-hourly METAR updates to scheduled departure/arrival hours, and handling Daylight Saving Time transitions without off-by-one-hour errors.
3. **Moderate Class Imbalance:** Across the full 2025 BTS dataset, on-time flights (`77.69%`; `5,344,846`) outnumber delayed flights (`22.31%`; `1,534,638`) by **`3.48 : 1`** (and `18.79%` delayed vs. `81.21%` on-time in the January 2025 single-month benchmark). Downstream classifiers evaluated solely on accuracy risk trivial majority-class bias and will require probability calibration, ROC-AUC/PR-AUC tracking, or class weighting.
4. **Network & Geographic Confounding:** Raw carrier delay averages conflate operational efficiency with route geography (e.g., airlines concentrated in congested Northeast airspace or winter-storm hubs face higher baseline exposure to `NASDelay` and `WeatherDelay`).
5. **Data Integrity, Trailing Commas & Composite Keys:** Real 2025 BTS Prezipped CSVs include a trailing comma per row (producing an all-null `Unnamed: 109` column), `4` exact full-row duplicates across `7,001,619` rows, and `2,656` composite flight-key collisions (`[FlightDate, Reporting_Airline, Origin, Dest, CRSDepTime]`; `118` in January 2025 alone); automated schema and duplicate profiling must precede modeling.

---

## 6. Success Criteria

Assignment 3 (Person 2 scope) is considered complete and successful when all of the following criteria are met:

- **Reproducible Codebase:** Clean, modular Python scripts (`src/data_profile.py` and `src/delay_analysis.py`) execute deterministically from the project root on either a single CSV or a directory of monthly CSVs (`data/raw/`), supporting both 2025 BTS CamelCase and sample uppercase schemas.
- **Strict Standard Adherence:** Every summary table, statistic, script condition, and chart enforces **`ArrDelay >= 15`** (`ARR_DELAY >= 15`) as the sole binary arrival-delay definition, with `Cancelled` and `Diverted` flights reported separately.
- **Publication-Ready Visuals:** Standalone, high-resolution (`300 DPI`) figures saved under `reports/figures/` (`delayed_flights_by_airline.png`, `delayed_flights_by_month.png`) communicate carrier comparisons and monthly trends cleanly.
- **Foundational & Analytical Documentation:** Complete foundational reports (`reports/problem_formulation.md`, `reports/stakeholder_analysis.md`, `reports/data_sources.md`) and an empirical findings report (`reports/additional_analysis.md`) are committed cleanly on branch `person2-analysis-docs` and submitted via Pull Request into `dev`.

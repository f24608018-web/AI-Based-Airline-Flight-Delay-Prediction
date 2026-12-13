# Data Sources & Schema Documentation

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Module 2 (Foundational Documentation)  
**Author:** Person 2 (`person2-analysis-docs`)  
**Standard Delay Definition:** `ArrDelay >= 15` (U.S. DOT / BTS On-Time Performance Rule; equivalent to `ARR_DELAY >= 15`)

---

## 1. Downloaded Primary Source: 2025 BTS Prezipped On-Time Performance Dataset

### 1.1 Provenance, Authority & Local Availability
- **Status:** **Downloaded and active** in `data/raw/` (`bts_2025_01.csv`–`bts_2025_12.csv`, **12 monthly files**, **2.95 GiB / 3.17 GB** total on disk, **7,001,619** flight records covering full-year 2025 from `2025-01-01` to `2025-12-31`; initially benchmarked on `bts_2025_01.csv` with `539,747` rows).
- **Publisher:** U.S. Department of Transportation (DOT), Bureau of Transportation Statistics (BTS), distributed via the TranStats *Reporting Carrier On-Time Performance (1987–present)* Prezipped archive.
- **Regulatory Mandate:** Under **14 CFR Part 234**, qualifying U.S. air carriers (carriers accounting for at least 0.5% of total domestic scheduled-service passenger revenues, along with voluntary reporting partners) are legally required to submit monthly flight-by-flight on-time performance records to BTS.
- **Authority:** Serves as the official federal benchmark for domestic aviation punctuality, Air Travel Consumer Reports, and empirical delay research.

### 1.2 Core Schema & Variable Definitions
The downloaded 2025 BTS Prezipped CSV contains **110 raw columns** (109 populated/sparse BTS schema fields plus a trailing all-null `Unnamed: 109` artifact caused by trailing commas on each CSV row). Our pipeline (`src/data_profile.py`, `src/delay_analysis.py`) standardizes on the following core fields—automatically supporting both the real **2025 BTS Prezipped CamelCase** names and the **uppercase sample CSV** aliases:

| 2025 BTS Column | Sample Alias | Type / Format | Description & Operational Meaning | Pipeline Role |
| :--- | :--- | :--- | :--- | :--- |
| `FlightDate` | `FL_DATE` | Date (`YYYY-MM-DD`) | Scheduled flight departure date in local origin time | Temporal key & flight-key duplicate audit |
| `Month` | `MONTH` | Integer (`1`–`12`) | Calendar month of `FlightDate` | Seasonal / monthly trend grouping |
| `Reporting_Airline` | `OP_UNIQUE_CARRIER` | String (IATA code) | Unique reporting carrier code (14 carriers across 2025, e.g., `AA`, `AS`, `B6`, `DL`, `F9`, `G4`, `HA`, `MQ`, `NK`, `OH`, `OO`, `UA`, `WN`, `YX`) | Carrier-level delay comparison |
| `Origin` | `ORIGIN` | String (3-letter IATA) | Origin airport code (352 airports across 2025; 329 in Jan 2025, e.g., `JFK`, `DFW`, `ORD`) | Hub / route grouping & planned weather join key |
| `Dest` | `DEST` | String (3-letter IATA) | Destination airport code (352 airports across 2025; 329 in Jan 2025) | Route grouping & planned arrival weather join key |
| `CRSDepTime` | `CRS_DEP_TIME` | Integer / `HHMM` | Scheduled local departure time (24h clock, e.g., `659` = 06:59, `1725` = 17:25) | Derived local departure hour (`0`–`23`) |
| `DepDelay` | `DEP_DELAY` | Float (minutes) | Difference between actual and scheduled departure time (negative = early departure; null if cancelled) | Diagnostic departure vs. arrival correlation |
| `ArrDelay` | `ARR_DELAY` | Float (minutes) | Difference between actual and scheduled arrival time (negative = early arrival; null if cancelled/diverted) | **Primary target source (`ArrDelay >= 15`)** |
| `Cancelled` | `CANCELLED` | Binary (`0.0` / `1.0`) | Cancellation indicator (`1.0` = flight cancelled) | Excluded from `ArrDelay` stats; tracked separately |
| `Diverted` | `DIVERTED` | Binary (`0.0` / `1.0`) | Diversion indicator (`1.0` = flight diverted to alternate airport) | Excluded from `ArrDelay` stats; tracked separately |
| `Distance` | `DISTANCE` | Float (statute miles) | Great-circle distance between `Origin` and `Dest` | Stage-length feature / control |

#### Additional Notable Fields Present in the 2025 BTS Prezipped Extract
- **Official Indicator Flags:** `ArrDel15` (matches `ArrDelay >= 15` on completed flights) and `DepDel15` (`DepDelay >= 15`), plus `DepTimeBlk` / `ArrTimeBlk` hourly time blocks and `CRSElapsedTime`.
- **Cancellation Reason (`CancellationCode`):** Categorizes cancelled flights (`102,876` across full-year 2025; `16,312` in Jan 2025), where `'A'` = Carrier, `'B'` = Weather (`63,404` across 2025; `14,327` in Jan 2025), `'C'` = National Air System, `'D'` = Security.
- **Post-Hoc Delay-Cause Attribution Fields:** Populated for flights meeting **`ArrDelay >= 15`** (`1,534,638` flights across 2025; `98,130` in Jan 2025):
  - `CarrierDelay`: Delay within the air carrier's control (maintenance, crew, aircraft cleaning, baggage, fueling).
  - `WeatherDelay`: Extreme or hazardous meteorological conditions preventing safe operation.
  - `NASDelay`: National Airspace System delays (ATC flow control, non-extreme weather reducing airport capacity, traffic volume).
  - `SecurityDelay`: Terminal/concourse evacuation, security breach, or screening equipment failure.
  - `LateAircraftDelay`: Arrival delay caused by the previous flight leg of the same aircraft arriving late (rotational propagation).
- **Sparse Multi-Leg Diversion Columns (`Div1*`–`Div5*`):** Record up to 5 diversion landings; `Div2*`–`Div5*` are 99.99%–100% null across normal operations.

> **Leakage Note:** `DepDelay`, `DepTime`, `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `ArrTime`, `ActualElapsedTime`, `AirTime`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, and `LateAircraftDelay` are observed *at or after* departure/arrival and must be strictly **excluded** from pre-departure predictive models.

#### Derived Target Rule
- **`IS_DELAYED`:** `1` if `ArrDelay >= 15`, `0` if `ArrDelay < 15` (evaluated strictly on completed flights where `Cancelled == 0`, `Diverted == 0`, and `ArrDelay` is non-null).

### 1.3 Suitability for Delay Analysis & Modeling
- **Census-Level Domestic Coverage:** **7,001,619** records across all 12 months of 2025 (`504,884`–`631,428` per month) spanning **14** reporting carriers and **352** airports (`539,747` rows / `329` airports in the Jan 2025 single-month benchmark), providing high statistical power across carriers, departure hours, and seasons.
- **Standardized Federal Target:** Directly supports the official `ArrDelay >= 15` binary definition and continuous `ArrDelay` severity modeling.
- **Rich Operational Keys:** Preserves carrier, origin/destination, and scheduled time keys needed both for exploratory propagation analysis and for downstream joins with planned external weather datasets.

### 1.4 Known Limitations (Verified on Full-Year & January 2025 Extracts)
1. **Reporting Lag:** Monthly BTS TranStats files are published roughly 1–2 months after operations conclude, limiting real-time streaming use cases without supplementary live feeds.
2. **Trailing Empty CSV Column & Wide Footprint:** Prezipped BTS CSVs terminate lines with a trailing comma (`Unnamed: 109`, 100% null) and include 110 columns (`857.02 MB` in-memory for 1 month; ~10 GB if all 12 months are loaded unfiltered), requiring `usecols` filtering for efficient analytics.
3. **Structurally Missing Delay Values:** Across full-year 2025, `122,135` records (`1.74%`) have null `ArrDelay`—`102,876` linked to `Cancelled == 1`, `19,258` linked to `Diverted == 1`, and `1` telemetry-missing completed flight (`17,478` / `3.24%` in the Jan 2025 benchmark: `16,312` cancelled + `1,166` diverted)—requiring explicit separation so completion bias does not mask operational disruptions.
4. **Composite Flight-Key Collisions:** Profiling across all 12 months detected `4` exact full-row duplicates and `2,656` (`0.04%`) composite key collisions on `[FlightDate, Reporting_Airline, Origin, Dest, CRSDepTime]` (`0` exact and `118` / `0.02%` key collisions in Jan 2025), requiring careful deduplication checks when joining external tables.
5. **Local Time Representation Without Offsets:** `CRSDepTime` is recorded in local airport `HHMM` format rather than UTC timestamps; cross-timezone calculations and external weather joins require mapping `Origin`/`Dest` codes to IANA time zones.
6. **Absence of Direct Meteorological Measurements:** BTS `WeatherDelay` captures only severe carrier-attributed weather minutes and omits continuous environmental variables (wind gusts, ceiling, visibility, precipitation intensity) that trigger `NASDelay` and weather-driven cancellations (`CancellationCode == 'B'`).

---

## 2. Planned Secondary Source: NOAA Weather Data (Not Yet Downloaded)

### 2.1 Status, Purpose & Planned Integration Strategy
- **Status:** **Planned for downstream modeling phases (not yet downloaded or present in `data/`).** All exploratory findings in Assignment 3 rely exclusively on the downloaded 2025 BTS dataset.
- **Target Dataset:** Surface weather observations from the **National Oceanic and Atmospheric Administration (NOAA)**—specifically **Local Climatological Data (LCD)** or the **Integrated Surface Database (ISD) / Automated Surface Observing System (ASOS)** hourly station feeds.
- **Key Weather Variables Targeted:**
  - Air temperature and dew point (freezing/icing and density-altitude risk)
  - Wind speed, wind direction, and peak wind gusts (crosswind runway closures)
  - Hourly precipitation depth and weather-type codes (rain, snow, thunderstorms, freezing rain)
  - Horizontal visibility and cloud ceiling height (Instrument Flight Rules [IFR] conditions reducing airport arrival rates)
  - Sea-level / station barometric pressure
- **Planned Join Strategy:** Join hourly NOAA observations independently at **both ends of the flight**:
  1. `Origin` airport aligned to scheduled local departure hour (`FlightDate` + `CRSDepTime` hour converted to UTC).
  2. `Dest` airport aligned to scheduled arrival hour (derived from `FlightDate` + `CRSDepTime` + `CRSElapsedTime` converted to UTC).

### 2.2 Suitability
- **Direct & Cascading Driver Coverage:** Granular surface weather variables capture both extreme conditions linked to `WeatherDelay` / `CancellationCode == 'B'` and marginal IFR/wind conditions that trigger FAA Ground Delay Programs (`NASDelay`) and subsequent rotational `LateAircraftDelay`.
- **Public & Reproducible:** NOAA LCD/ISD archives are publicly accessible, standardized, and align historically with 2025 BTS archives.

### 2.3 Planned Join Challenges & Limitations
1. **Station-to-Airport Code Mapping (`WBAN`/`ICAO` to `IATA`):** BTS identifies airports with 3-letter IATA codes (`ORD`, `JFK`), whereas NOAA indexes stations by WBAN/USAF IDs and 4-letter ICAO codes (`KORD`, `KJFK`). A verified crosswalk table with geospatial nearest-station fallback is required for regional airports lacking on-field ASOS sensors.
2. **Irregular Sub-Hourly METAR / SPECI Updates:** Aviation weather stations emit routine hourly observations plus unscheduled special reports (`SPECI`) during rapid weather shifts. Joining requires deterministic temporal resampling (e.g., nearest preceding observation or hourly aggregation) to prevent many-to-one row multiplication.
3. **Time Zone & DST Alignment:** NOAA timestamps are standardized in UTC (or local standard time depending on product), whereas BTS `CRSDepTime` is local civil time with Daylight Saving Time transitions. Incorrect conversion introduces systematic 1-hour alignment errors.
4. **Missing Sensor Readings & Sentinel Strings:** NOAA flat files contain trace indicators (e.g., `'T'`), variable wind flags, and sensor-outage nulls that require strict parsing before model ingestion.
5. **Observation vs. Forecast Leakage:** Historical NOAA archives record *observed* weather at flight time. While valid for retrospective causal analysis, real-time pre-departure deployment must substitute *forecast* weather (e.g., TAF / NWP model forecasts) at the target prediction horizon (e.g., 6h or 24h before `CRSDepTime`) to avoid temporal leakage.

---

## 3. Synthetic Sample Dataset (`data/sample/sample_flights.csv`)

To enable fast, version-controlled unit testing and CI-friendly validation without committing multi-hundred-megabyte BTS CSVs to Git, the repository includes a 30-row synthetic fixture at `data/sample/sample_flights.csv` (tracked explicitly via `.gitignore` exception `!data/sample/sample_flights.csv`).

### 3.1 Observed Structure & Coverage
- **Dimensions:** 30 flight records (header + 30 data rows) spanning all 12 calendar months (`MONTH` `1`–`12`) across 2024 (`2024-01-08` through `2024-12-27`).
- **Schema:** Compact uppercase 11-column schema (`FL_DATE`, `MONTH`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`, `DEP_DELAY`, `ARR_DELAY`, `CANCELLED`, `DIVERTED`, `DISTANCE`), automatically mapped by `src/data_profile.py` and `src/delay_analysis.py`.
- **Entities Covered:** 6 carriers (`DL`, `AA`, `UA`, `WN`, `B6`, `AS`) operating between 6 major U.S. hub airports (`ATL`, `ORD`, `DFW`, `LAX`, `DEN`, `JFK`) across distances from `606.0` to `2475.0` miles.

### 3.2 Embedded Edge Cases for Pipeline Verification
The synthetic sample intentionally encodes critical BTS edge cases to test `src/data_profile.py` and `src/delay_analysis.py` prior to running on full raw datasets:
- **Exact Boundary Delay (`ARR_DELAY == 15.0`):** Row 7 (`2024-03-17`, `DL`, `ATL` → `DFW`) verifies strict `>= 15` inclusive classification, alongside near-threshold on-time flights (`ARR_DELAY == 14.0`, `12.0`, `11.0`).
- **Cancelled Flights (`CANCELLED == 1.0`):** Two records (`2024-02-25` and `2024-07-29`, `B6`) with blank `DEP_DELAY` and `ARR_DELAY`, verifying null-safe exclusion from `ARR_DELAY` denominators and separate disruption tracking.
- **Diverted Flight (`DIVERTED == 1.0`):** One record (`2024-06-09`, `AA`, `DFW` → `ORD`) with valid `DEP_DELAY` (`18.0`) and blank `ARR_DELAY`, verifying diversion handling.
- **Early Arrivals (`ARR_DELAY < 0`):** Multiple negative-delay records (e.g., `-8.0`, `-12.0`, `-5.0`, `-1.0`) confirming correct handling of early departures/arrivals.
- **Duplicate Record:** The final row (`2024-01-08`, `DL`, `ATL` → `ORD`, `630`) is an exact duplicate of the first data row, allowing `src/data_profile.py` to exercise duplicate detection logic.

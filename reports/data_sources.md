# Data Sources & Schema Documentation

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Module 2 (Foundational Documentation)  
**Author:** Person 2 (`person2-analysis-docs`)  
**Standard Delay Definition:** `ARR_DELAY >= 15` (U.S. DOT / BTS On-Time Performance Rule)

---

## 1. Primary Source: BTS Airline On-Time Performance Dataset

### 1.1 Provenance & Authority
- **Publisher:** U.S. Department of Transportation (DOT), Bureau of Transportation Statistics (BTS), distributed via the TranStats *Reporting Carrier On-Time Performance (1987–present)* database.
- **Regulatory Mandate:** Under **14 CFR Part 234**, qualifying U.S. air carriers (carriers accounting for at least 0.5% of total domestic scheduled-service passenger revenues, along with voluntary reporting partners) are legally required to submit monthly flight-by-flight on-time performance records to BTS.
- **Authority:** Serves as the official federal benchmark for domestic aviation punctuality, Air Travel Consumer Reports, and empirical delay research.

### 1.2 Core Schema & Variable Definitions
Our Assignment 3 analysis pipeline (`src/data_profile.py`, `src/delay_analysis.py`) standardizes on the following core BTS fields, plus the canonical binary target derived from `ARR_DELAY`:

| Column Name | Type / Format | Description & Operational Meaning | Pipeline Role |
| :--- | :--- | :--- | :--- |
| `FL_DATE` | Date (`YYYY-MM-DD`) | Scheduled flight departure date in local origin time | Temporal key & deduplication check |
| `MONTH` | Integer (`1`–`12`) | Calendar month of `FL_DATE` | Seasonal / monthly trend grouping |
| `OP_UNIQUE_CARRIER` | String (IATA code) | Unique reporting carrier code (e.g., `AA`, `AS`, `B6`, `DL`, `UA`, `WN`) | Carrier-level delay comparison |
| `ORIGIN` | String (3-letter IATA) | Origin airport code (e.g., `ATL`, `DEN`, `DFW`, `JFK`, `LAX`, `ORD`) | Hub / route grouping & weather join key |
| `DEST` | String (3-letter IATA) | Destination airport code | Route grouping & arrival weather join key |
| `CRS_DEP_TIME` | Numeric / `HHMM` | Computer Reservations System scheduled local departure time (24h clock, e.g., `630` = 06:30) | Derived local departure hour (`0`–`23`) |
| `DEP_DELAY` | Float (minutes) | Difference between actual and scheduled departure time (negative = early departure; null if cancelled) | Diagnostic departure vs. arrival correlation |
| `ARR_DELAY` | Float (minutes) | Difference between actual and scheduled arrival time (negative = early arrival; null if cancelled/diverted) | **Primary target source (`ARR_DELAY >= 15`)** |
| `CANCELLED` | Binary (`0.0` / `1.0`) | Cancellation indicator (`1.0` = flight cancelled) | Excluded from `ARR_DELAY` stats; tracked separately |
| `DIVERTED` | Binary (`0.0` / `1.0`) | Diversion indicator (`1.0` = flight diverted to alternate airport) | Excluded from `ARR_DELAY` stats; tracked separately |
| `DISTANCE` | Float (statute miles) | Great-circle distance between `ORIGIN` and `DEST` | Stage-length feature / control |

#### Standard BTS Delay-Cause Attribution Fields (Full Extracts)
In full BTS TranStats downloads, flights meeting **`ARR_DELAY >= 15`** also include five non-negative causal duration columns (in minutes, summing to `ARR_DELAY` when populated):
- `CARRIER_DELAY`: Delay within the air carrier's control (maintenance, crew, aircraft cleaning, baggage loading, fueling).
- `WEATHER_DELAY`: Extreme or hazardous meteorological conditions preventing safe operation (e.g., blizzard, hurricane, severe icing).
- `NAS_DELAY`: National Airspace System delays (ATC flow control, non-extreme weather reducing airport capacity, heavy traffic volume, airport operations).
- `SECURITY_DELAY`: Evacuation of terminal/concourse, security breach, or screening equipment failure.
- `LATE_AIRCRAFT_DELAY`: Arrival delay caused by the previous flight leg of the same aircraft arriving late (rotational propagation).

> **Leakage Note:** Because `CARRIER_DELAY`, `WEATHER_DELAY`, `NAS_DELAY`, `SECURITY_DELAY`, and `LATE_AIRCRAFT_DELAY` are recorded *after* a flight arrives late (`ARR_DELAY >= 15`), they are strictly **post-hoc diagnostic fields** and must never be used as input features in pre-departure predictive models.

#### Derived Target Rule
- **`IS_DELAYED`:** `1` if `ARR_DELAY >= 15`, `0` if `ARR_DELAY < 15` (evaluated strictly on completed flights where `CANCELLED == 0`, `DIVERTED == 0`, and `ARR_DELAY` is non-null).

### 1.3 Suitability for Delay Analysis & Modeling
- **Census-Level Domestic Coverage:** Captures millions of scheduled flights per year rather than a small sample, providing high statistical power across carriers, hours, and months.
- **Standardized Federal Target:** Directly supports the official `ARR_DELAY >= 15` binary definition and continuous delay severity modeling.
- **Rich Operational Keys:** Preserves carrier, origin/destination, and scheduled time keys needed both for exploratory propagation analysis and for downstream joins with external meteorological datasets.

### 1.4 Known Limitations
1. **Reporting Lag:** Monthly BTS TranStats files are published roughly 1–2 months after operations conclude, limiting real-time streaming use cases without supplementary live feeds.
2. **Reporting Threshold Changes:** Only Part 234 reporting carriers appear automatically; smaller regional affiliates or non-reporting charters may be absent or shift coverage across years.
3. **Structurally Missing Delay Values:** Cancelled (`CANCELLED == 1`) and diverted (`DIVERTED == 1`) records contain null `ARR_DELAY` (and cancelled flights also lack `DEP_DELAY`), requiring explicit separation so completion bias does not mask operational disruptions.
4. **Local Time Representation Without Offsets:** `CRS_DEP_TIME` is recorded in local airport `HHMM` integer format rather than ISO-8601 UTC timestamps; cross-timezone calculations and external weather joins require mapping airport codes to IANA time zones.
5. **Absence of Direct Meteorological Measurements:** BTS `WEATHER_DELAY` captures only severe carrier-attributed weather minutes and omits continuous environmental variables (wind gusts, ceiling, visibility, precipitation intensity) that trigger `NAS_DELAY` and minor schedule slippage.

---

## 2. Planned Secondary Source: NOAA Weather Data

### 2.1 Purpose & Planned Integration Strategy
To move beyond historical schedule patterns and capture exogenous atmospheric drivers of delay, downstream modeling phases are designed to integrate surface weather observations from the **National Oceanic and Atmospheric Administration (NOAA)**—specifically **Local Climatological Data (LCD)** or the **Integrated Surface Database (ISD) / Automated Surface Observing System (ASOS)** hourly station feeds.

- **Key Weather Variables Targeted:**
  - Air temperature and dew point (freezing/icing and density-altitude risk)
  - Wind speed, wind direction, and peak wind gusts (crosswind runway closures)
  - Hourly precipitation depth and weather-type codes (rain, snow, thunderstorms, freezing rain)
  - Horizontal visibility and cloud ceiling height (Instrument Flight Rules [IFR] conditions reducing airport arrival rates)
  - Sea-level / station barometric pressure
- **Join Strategy:** Join hourly NOAA observations independently at **both ends of the flight**:
  1. `ORIGIN` airport aligned to scheduled local departure hour (`FL_DATE` + `CRS_DEP_TIME` hour converted to UTC).
  2. `DEST` airport aligned to scheduled arrival hour (derived from scheduled departure + scheduled elapsed time converted to UTC).

### 2.2 Suitability
- **Direct & Cascading Driver Coverage:** Granular surface weather variables capture both extreme conditions linked to `WEATHER_DELAY` and marginal IFR/wind conditions that trigger FAA Ground Delay Programs (`NAS_DELAY`) and subsequent rotational `LATE_AIRCRAFT_DELAY`.
- **Public & Reproducible:** NOAA LCD/ISD archives are publicly accessible, standardized, and align historically with multi-year BTS archives.

### 2.3 Planned Join Challenges & Limitations
1. **Station-to-Airport Code Mapping (`WBAN`/`ICAO` to `IATA`):** BTS identifies airports with 3-letter IATA codes (`ORD`, `JFK`), whereas NOAA indexes stations by WBAN/USAF IDs and 4-letter ICAO codes (`KORD`, `KJFK`). A verified crosswalk table with geospatial nearest-station fallback is required for smaller airports lacking on-field ASOS sensors.
2. **Irregular Sub-Hourly METAR / SPECI Updates:** Aviation weather stations emit routine hourly observations plus unscheduled special reports (`SPECI`) during rapid weather shifts. Joining requires deterministic temporal resampling (e.g., nearest preceding observation or hourly aggregation) to prevent many-to-one row multiplication.
3. **Time Zone & DST Alignment:** NOAA timestamps are standardized in UTC (or local standard time depending on product), whereas BTS `CRS_DEP_TIME` is local civil time with Daylight Saving Time transitions. Incorrect conversion introduces systematic 1-hour (or 2-hour) alignment errors.
4. **Missing Sensor Readings & Sentinel Strings:** NOAA flat files contain trace indicators (e.g., `'T'`), variable wind flags, and sensor-outage nulls that require strict parsing before model ingestion.
5. **Observation vs. Forecast Leakage:** Historical NOAA archives record *observed* weather at flight time. While valid for retrospective causal analysis, real-time pre-departure deployment must substitute *forecast* weather (e.g., TAF / NWP model forecasts) at the target prediction horizon (e.g., 6h or 24h before `CRS_DEP_TIME`) to avoid temporal leakage.

---

## 3. Synthetic Sample Dataset (`data/sample/sample_flights.csv`)

To enable fast, version-controlled testing and schema validation without committing multi-gigabyte BTS CSVs to Git, the repository includes a 30-row synthetic fixture at `data/sample/sample_flights.csv` (tracked explicitly via `.gitignore` exception `!data/sample/sample_flights.csv`).

### 3.1 Observed Structure & Coverage
- **Dimensions:** 30 flight records (header + 30 data rows) spanning all 12 calendar months (`MONTH` `1`–`12`) across 2024 (`2024-01-08` through `2024-12-27`).
- **Schema:** Exact 11-column alignment with the core BTS pipeline: `FL_DATE`, `MONTH`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`, `DEP_DELAY`, `ARR_DELAY`, `CANCELLED`, `DIVERTED`, `DISTANCE`.
- **Entities Covered:** 6 carriers (`DL`, `AA`, `UA`, `WN`, `B6`, `AS`) operating between 6 major U.S. hub airports (`ATL`, `ORD`, `DFW`, `LAX`, `DEN`, `JFK`) across distances from `606.0` to `2475.0` miles.

### 3.2 Embedded Edge Cases for Pipeline Verification
The synthetic sample intentionally encodes critical BTS edge cases to test `src/data_profile.py` and `src/delay_analysis.py` prior to running on full raw datasets:
- **Exact Boundary Delay (`ARR_DELAY == 15.0`):** Row 7 (`2024-03-17`, `DL`, `ATL` → `DFW`) verifies strict `>= 15` inclusive classification, alongside near-threshold on-time flights (`ARR_DELAY == 14.0`, `12.0`, `11.0`).
- **Cancelled Flights (`CANCELLED == 1.0`):** Two records (`2024-02-25` and `2024-07-29`, `B6`) with blank `DEP_DELAY` and `ARR_DELAY`, verifying null-safe exclusion from `ARR_DELAY` denominators and separate disruption tracking.
- **Diverted Flight (`DIVERTED == 1.0`):** One record (`2024-06-09`, `AA`, `DFW` → `ORD`) with valid `DEP_DELAY` (`18.0`) and blank `ARR_DELAY`, verifying diversion handling.
- **Early Arrivals (`ARR_DELAY < 0`):** Multiple negative-delay records (e.g., `-8.0`, `-12.0`, `-5.0`, `-1.0`) confirming correct handling of early departures/arrivals.
- **Duplicate Record:** The final row (`2024-01-08`, `DL`, `ATL` → `ORD`, `630`) is an exact duplicate of the first data row, allowing `src/data_profile.py` to exercise duplicate detection logic.

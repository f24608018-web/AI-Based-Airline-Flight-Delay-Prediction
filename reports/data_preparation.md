# Data Preparation & Feature Engineering Report (Assignment 4 — Task 1)

- **Project:** AI-Based Airline Flight Delay Prediction and Management System
- **Author:** Ammad Hassan Khan Baloch (`F24608018`)
- **Pipeline Script:** [`src/preprocess.py`](../src/preprocess.py)
- **Machine-Readable Summary:** [`reports/preprocess_summary.json`](preprocess_summary.json)
- **Local Processed Artifacts (gitignored):** `data/processed/train.parquet` (`50 MB`), `data/processed/val.parquet` (`13 MB`), `data/processed/test.parquet` (`12 MB`), `data/processed/encoders.joblib` (`39 KB`)
- **Execution Runtime:** `51.15 seconds` across all 12 monthly 2025 BTS CSVs (`7,001,619` raw rows → `6,879,483` modeling rows, `0` warnings, all programmatic assertions passing)

---

## 1. Data Quality Treatments & Justifications

Every preprocessing decision below directly implements the verified Week 1 Data Quality Assessment ([`reports/data_quality_report.md`](data_quality_report.md)) without inventing or imputing target values.

| Data Quality Issue | Verified 2025 Count | Action Taken in `src/preprocess.py` | Modeling Justification |
|---|---:|---|---|
| **Wide Raw Schema & Trailing Comma** | `110` cols (`Unnamed: 109` all-null) | Load strictly the **24 core columns** via `usecols` with compact dtypes (`Int8`/`Int16`/`float32`) | Cuts memory footprint from `~10+ GB` unfiltered to `< 1.1 GB` peak RAM on macOS and eliminates empty trailing columns. |
| **Cancelled Flights (`Cancelled == 1`)** | `102,876` (`1.47%`) | **Separated & logged; excluded from `ArrDelay` modeling cohort** | Cancelled flights never arrive at their destination; imputing `0` or arbitrary delay minutes would corrupt `IsDelayed` labels. Reported separately as operational disruptions. |
| **Diverted Flights (`Diverted == 1`)** | `19,258` (`0.28%`) | **Separated & logged; excluded from `ArrDelay` modeling cohort** | Diverted flights land at an alternate airport, leaving scheduled arrival delay structurally undefined (`100%` null `ArrDelay`). |
| **Completed Flight Missing Arrival Telemetry** | `1` (`0.00001%`) | **Excluded & logged** | Exactly 1 completed flight out of `6,879,485` lacks `ArrDelay`/`ArrDel15`; dropping avoids fabricating a ground-truth label. |
| **Exact Full-Row Duplicates** | `4` raw (`1` on completed cohort) | **Dropped (`drop_duplicates()`)** | Identical records across all 24 core columns represent redundant rows (`3` occurred among cancelled/diverted flights and `1` among completed flights, leaving `6,879,483` unique completed flights). |
| **Composite-Key Duplicates** (`FlightDate + Reporting_Airline + Origin + Dest + CRSDepTime`) | `2,656` (`0.04%`) | **Retained** | Week 1 inspection confirmed these are legitimate distinct flights (e.g., SkyWest `OO` operating two distinct flights at the same scheduled departure minute for different mainline partners with different `CRSArrTime`/`DepTime`/`ArrDelay`). |
| **Target Consistency (`ArrDel15`)** | `0` mismatches on `6,879,484` rows | Defined `IsDelayed = (ArrDelay >= 15).astype("int8")` and asserted `0` mismatches vs. `ArrDel15` | Guarantees 100% adherence to the federal U.S. DOT / BTS 15-minute delay standard (14 CFR Part 234). |
| **Valid Midnight `2400` Clock Times** | `1` in `CRSDepTime`, `2` in `CRSArrTime` | **Mapped `2400 -> 0000`** before computing minutes-since-midnight and cyclical `sin`/`cos` | Preserves valid BTS midnight schedules while eliminating the `2359 → 0000` discontinuity. |
| **High-Cardinality & Sparse Airports** | `352` airports (`117` with `< 1,000` flights/yr; `3` unseen in Jan–Aug) | Replaced raw airport/route strings with **Bayesian / m-estimate smoothed target encoding (`m = 100`)** fit strictly on Train | Prevents high-dimensional one-hot explosion and shrinks noisy small-airport delay rates toward the training prior (`22.91%`), while unseen Val/Test airports cleanly fall back to the training global mean. |

---

## 2. Chronological Temporal Split Summary

All `6,879,483` deduplicated completed flights were sorted chronologically by `(FlightDate, CRSDepTime)` and partitioned strictly by calendar month—with **zero random shuffling across dates** and programmatic assertions confirming `train_max_date < val_min_date` and `val_max_date < test_min_date`.

| Split | Calendar Window | Date Range | Rows | Share (%) | On-Time (`0`) | Delayed (`1`) | Delay Rate (%) | Purpose |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Train** | Jan–Aug 2025 (`Month` 1–8) | `2025-01-01` .. `2025-08-31` | **4,592,366** | 66.75% | 3,540,121 | 1,052,245 | **22.91%** | Model training & target-encoder fitting |
| **Validation** | Sep–Oct 2025 (`Month` 9–10) | `2025-09-01` .. `2025-10-31` | **1,159,898** | 16.86% | 944,788 | 215,110 | **18.55%** | Model comparison, hyperparameter tuning & threshold selection |
| **Test (Holdout)** | Nov–Dec 2025 (`Month` 11–12) | `2025-11-01` .. `2025-12-31` | **1,127,219** | 16.39% | 859,936 | 267,283 | **23.71%** | **Locked untouched** for Week 3 final unbiased evaluation |
| **Total Modeling Cohort** | Jan–Dec 2025 | `2025-01-01` .. `2025-12-31` | **6,879,483** | **100.00%** | **5,344,845** | **1,534,638** | **22.31%** | Verified against Week 1 (`6,879,484` − `1` exact dup) |

**Seasonal Shift Note:** The validation split (`Sep–Oct`, `18.55%` delayed) captures the calmer autumn trough, whereas the locked holdout test split (`Nov–Dec`, `23.71%` delayed) captures Thanksgiving and December winter holiday congestion—creating a realistic out-of-time generalization stress test for Week 3.

---

## 3. Feature Inventory

### 3.1 Final Model Feature Matrix (`X` — 16 Leak-Free Numeric Features, 0 Nulls)

| Feature Name | Dtype | Source / Transformation | Modeling Rationale |
|---|---|---|---|
| `Distance` | `float32` | Scheduled route distance (statute miles) | Controls for haul length and en-route schedule-padding recovery potential. |
| `Month` | `int8` | Calendar month (`1`–`12`) | Captures coarse seasonal regime for tree splits. |
| `DayofMonth` | `int8` | Day of month (`1`–`31`) | Captures holiday/end-of-month travel volume patterns. |
| `DayOfWeek` | `int8` | ISO day of week (`1`=Mon .. `7`=Sun) | Captures weekly business vs. leisure demand cycles. |
| `is_weekend` | `int8` | `1` if `DayOfWeek` ∈ `{6, 7}`, else `0` | Explicit weekend indicator separating commuter vs. leisure banks. |
| `month_sin`, `month_cos` | `float32` | Cyclical encoding of `Month` (`period = 12`) | Places December (`12`) adjacent to January (`1`) smoothly for linear & tree models. |
| `dep_hour` | `int8` | Scheduled departure hour (`0`–`23`, `2400 → 0`) | Directly captures the steep `3.7×` diurnal delay cascade (`05:00` → `19:00`). |
| `crs_dep_sin`, `crs_dep_cos` | `float32` | Cyclical encoding of `CRSDepTime` minutes-since-midnight (`period = 1440`) | Preserves circular continuity across midnight without raw `HHMM` jumps (`0659 → 0700`). |
| `crs_arr_sin`, `crs_arr_cos` | `float32` | Cyclical encoding of `CRSArrTime` minutes-since-midnight (`period = 1440`) | Captures arrival-bank congestion windows at destination hubs. |
| `origin_te` | `float32` | Train-only m-estimate (`m = 100`) target encoding of `Origin` (`349` train categories) | Encodes historical origin-airport congestion risk while regularizing sparse airports. |
| `dest_te` | `float32` | Train-only m-estimate (`m = 100`) target encoding of `Dest` (`349` train categories) | Encodes historical destination-airport arrival-delay risk. |
| `airline_te` | `float32` | Train-only m-estimate (`m = 100`) target encoding of `Reporting_Airline` (`14` carriers) | Captures baseline carrier delay propensity (`OH`/`F9` vs. `DL`/`HA`). |
| `airline_origin_te` | `float32` | Train-only m-estimate (`m = 100`) target encoding of `Reporting_Airline + "_" + Origin` (`1,611` pairs) | Captures carrier × hub interaction effects (e.g., mainline hub banks vs. spoke stations). |

### 3.2 Target & Tagged Error-Analysis Metadata Columns (Excluded from `X`)
- **Target (`1` column):** `IsDelayed` (`int8`; `1` if `ArrDelay >= 15`, `0` otherwise).
- **Slice Metadata (`6` `meta_`-prefixed columns):** `meta_flight_date`, `meta_airline`, `meta_origin`, `meta_dest`, `meta_dep_hour`, `meta_month` — retained strictly for subgroup error analysis (by carrier, airport, departure hour, and month) and explicitly excluded from `FEATURE_COLUMNS`.

### 3.3 Features Evaluated & Explicitly Dropped

| Dropped Column(s) | Count | Reason for Exclusion |
|---|---:|---|
| `DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `ArrDel15`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay` | 13 | **Post-departure / post-arrival leakage:** Only observable at or after pushback/landing (and delay-cause columns are non-null *iff* `ArrDel15 == 1`). Excluded programmatically via `FORBIDDEN_LEAKAGE_COLUMNS` assertion. |
| `Year` | 1 | **Zero variance:** Constant `2025` across all 7,001,619 rows. |
| Raw `CRSDepTime`, `CRSArrTime` | 2 | **Non-linear clock artifacts:** Raw `HHMM` integers jump by `41` units at every hour boundary (`0659 → 0700`); replaced by `dep_hour` + cyclical `sin`/`cos` minutes-since-midnight. |
| Raw `FlightDate`, `Origin`, `Dest`, `Reporting_Airline` (strings) | 4 | Replaced in `X` by calendar/cyclical features and train-only smoothed target encodings; raw identifiers preserved only under `meta_*` tags for error analysis. |

---

## 4. How This Pipeline Prevents Data Leakage

1. **Zero Post-Departure Feature Leakage:** All 12 post-departure telemetry/cause columns plus `ArrDel15` are removed immediately after deriving `IsDelayed`, and a hard programmatic `assert` verifies that no forbidden column appears in `FEATURE_COLUMNS` or in any exported Parquet file before writing to disk.
2. **Zero Temporal Leakage (Chronological Splitting):** Unlike a random 70/15/15 split—which would place flights from the exact same storm day into both training and test sets—our strict chronological split (`Jan–Aug` → `Sep–Oct` → `Nov–Dec`) ensures models can only learn from past months when predicting future flights.
3. **Zero Target-Encoding Leakage (Train-Only Fitting):** All four Bayesian m-estimate encoders (`Origin`, `Dest`, `Reporting_Airline`, `Airline_Origin`) compute `(sum_y + 100 * global_train_mean) / (count + 100)` **exclusively on the Jan–Aug training set** (`global_train_mean = 0.229129`). Validation and Test sets are strictly transformed via frozen lookup tables persisted in `data/processed/encoders.joblib`, with unseen airports/pairs (e.g., the 3 seasonal airports appearing only in Sep–Dec) cleanly falling back to `global_train_mean`.
4. **Reproducibility:** Running `.venv/bin/python src/preprocess.py` (or `--sample` on `data/sample/sample_flights.csv`) reproduces the exact splits, encoder artifact, and `reports/preprocess_summary.json` deterministically.

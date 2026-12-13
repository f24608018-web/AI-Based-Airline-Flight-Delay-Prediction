# Data Quality Assessment Report — BTS 2025 On-Time Performance Dataset

- **Dataset:** U.S. Bureau of Transportation Statistics (BTS) TranStats — Reporting Carrier On-Time Performance (1987–present), Full Year 2025 (`bts_2025_01.csv` – `bts_2025_12.csv`)
- **Audit Notebook:** [`notebooks/assignment_3_data_inspection.ipynb`](../notebooks/assignment_3_data_inspection.ipynb) (executed via `flight-delay-ds` / Python 3.14.3 / pandas 3.1.2)
- **Scope Verified:** **7,001,619 flights** across **365 days** (`2025-01-01` to `2025-12-31`), **12 monthly files** (all sharing identical **110-column** schemas), **24 selected modeling/audit columns** (`1,068.40 MB` in-memory footprint).

---

## 1. Data Quality Summary Table

| Quality Dimension | Check / Metric | Verified 2025 Result | Severity / Status | Concrete Handling Decision for Modeling |
|---|---|---|---|---|
| **Schema Consistency** | Monthly column alignment (`bts_2025_01..12.csv`) | 12/12 files have identical 110 columns in exact order; all 24 planned columns present | Pass (Clean) | Enforce explicit `usecols` + `dtype` schema assertions in the preprocessing pipeline. |
| **Structural Missingness (`ArrDelay` / `ArrDel15`)** | Missing target across flight statuses | **122,135** total nulls (`1.7444%`): **102,876** Cancelled (`100%`), **19,258** Diverted (`100%`), **1** Completed flight (`0.00001%`) | Structural (Expected) | **Do NOT blindly drop cancelled/diverted rows in EDA.** Separate primary delay-classification cohort (`Cancelled == 0 & Diverted == 0 & ArrDel15.notna()`, `6,879,484` rows) and log the 1 corrupted completed row; optionally build a separate disruption (`Cancelled`/`Diverted`) classifier. |
| **Structural Missingness (`DepTime` / `DepDelay`)** | Missing departure telemetry | `DepTime`: **98,170** (`1.4021%`); `DepDelay`: **98,591** (`1.4081%`) — **0 nulls** on Completed & Diverted; all nulls occur on Cancelled flights (`4,706` cancelled flights pushed back before cancelling) | Structural (Expected) | Both are post-departure leakage features; exclude from pre-departure model inputs `X`. |
| **Structural Missingness (Delay Causes & `CancellationCode`)** | Conditional BTS reporting fields | `CancellationCode`: **102,876** non-null (`0` nulls on Cancelled, `100%` null otherwise); 5 delay-cause columns: **1,534,638** non-null (`0` nulls when `ArrDel15 == 1`, `100%` null otherwise) | Structural (Deterministic) | Never impute with global means or use as features; use strictly for post-hoc root-cause EDA and operational diagnostics. |
| **Exact Full-Row Duplicates** | `df.duplicated()` across all 24 columns | **4** duplicate rows (`0.000057%`) | Low (Actionable) | Drop exact full-row duplicates (`drop_duplicates()`) during Assignment 4 cleaning after verifying against `Flight_Number_Reporting_Airline` and `Tail_Number`. |
| **Composite-Key Duplicates** | `FlightDate + Reporting_Airline + Origin + Dest + CRSDepTime` | **2,656** extra rows across **2,644** unique keys (`0.037934%`) | Benign (Valid Flights) | **Retain all.** Inspection confirms distinct flights (e.g., SkyWest `OO` operating two routes at the same scheduled minute for different mainline partners with different `CRSArrTime`/`DepTime`/`ArrDelay`). |
| **Distance Validity** | `Distance <= 0` | **0** negative, **0** zero; range **31.0 – 5,095.0 mi** (mean `844.45`, median `692.0`) | Pass (Clean) | No invalid records to fix; keep raw distance and optionally engineer haul-length buckets (short/medium/long). |
| **HHMM Time Validity** | `CRSDepTime`, `CRSArrTime`, `DepTime`, `ArrTime` outside `0000–2400` or `mm >= 60` | **0** values `< 0`, **0** `> 2400`, **0** invalid minutes `>= 60`. Valid midnight `2400` appears (`CRSDepTime`: 1, `CRSArrTime`: 2, `DepTime`: 747, `ArrTime`: 3,720) | Pass (Format Care Needed) | Treat `HHMM` as non-linear clock time, **not** raw continuous integers: normalize `2400 → 0000`, convert to minutes-since-midnight (`(hh % 24)*60 + mm`), and encode cyclically (`sin`/`cos`) + time-of-day bins. |
| **Extreme Delay Outliers** | Heavy right tail & early arrivals (`DepDelay`, `ArrDelay`) | `DepDelay`: min `-115`, p01 `-15`, p50 `-2`, p95 `90`, p99 `225`, max **`4,352` min** (`637` flights `> 24h`); `ArrDelay`: min `-128`, p01 `-37`, p50 `-6`, p95 `91`, p99 `225`, max **`4,336` min** (`643` flights `> 24h`) | High Skew (Real Events) | **Do NOT delete real extreme delays** (severe weather/maintenance disruptions are high-cost operational events). Binary `ArrDel15` is naturally outlier-resistant; for regression (`ArrDelay`), use robust losses (Huber/MAE), log-shifted targets, or winsorized evaluation alongside full-tail reporting. |
| **Target Label Consistency** | `ArrDel15 == (ArrDelay >= 15)` on `6,879,484` completed rows | **0 mismatches** (`100.00%` exact agreement) | Pass (Clean) | `ArrDel15` is verified as a 100% consistent binary classification target. |
| **Class Imbalance** | `ArrDel15` distribution on `6,879,484` completed flights | **On-Time (`0`):** `5,344,846` (`77.6925%`) vs. **Delayed (`1`):** `1,534,638` (`22.3075%`) — moderate class imbalance (`3.48:1`; `22.31%` delayed vs. `77.69%` on-time) | Moderate Imbalance | Do **not** rely on Accuracy alone (majority baseline = `77.69%`). Evaluate with **PR-AUC**, **ROC-AUC**, **F1**, **Recall**, and **Brier Score**; apply `class_weight="balanced"` / `scale_pos_weight ≈ 3.48` and tune decision thresholds on validation data. |
| **Airline Skew (14 Carriers)** | Volume share & delay-rate spread | Top 5 (`WN`, `DL`, `AA`, `OO`, `UA`) = **71.80%** of flights; smallest: `HA` (`80,084`, `1.14%`, `17.28%` delay) & `G4` (`130,899`, `1.87%`, `24.97%`); highest delay: `F9` (`27.91%`), `OH` (`27.53%`, `4.58%` cancel) | Moderate Skew | Retain all 14 carriers; report per-carrier slice metrics (recall/F1/calibration) in Assignment 4 so smaller/high-delay carriers (`HA`, `G4`, `F9`, `OH`) are not overshadowed by `WN`/`DL`. |
| **Airport Long-Tail Skew (352 Airports)** | Hub concentration & sparse small airports | Top-10 hubs = **33.80%** of flights (`ORD` `327,028`, `DEN` `317,686`, `DFW` `315,854`, `ATL` `314,433`); **117** airports `< 1,000` flights/yr; **6** airports `< 100` flights/yr (`PHF`: 3, `ITH`: 4, `ERI`: 39, `VRB`: 42, `DHN`: 52, `GST`: 86) | High Cardinality / Severe Skew | Avoid naive unregularized target encoding or raw 352-level one-hot explosion for small airports. Use **smoothed out-of-fold target encoding**, frequency encoding, or rare-category grouping (`< 1,000` flights → regional/volume tier) fit strictly on training folds. |
| **Temporal Coverage & Seasonality** | Monthly volume & delay swings (Months 1–12) | Full 12 months (`504,884` Feb – `631,428` Jul); delay rate ranges from **`16.63%`** (Sep) to **`28.89%`** (Jul) and **`26.77%`** (Dec); cancel rate peaks in Jan (`3.02%`) and Nov (`2.49%`) | Strong Seasonality | Use **chronological (time-based) train/validation/test splits** (or rolling temporal CV) rather than random k-fold only, and verify out-of-season generalization across summer/winter peaks. |
| **Freshness & Geographic Scope** | Time span & domain coverage | Complete 2025 (`2025-01-01` – `2025-12-31`, 365 days); **U.S. domestic reporting carriers only** | Domain Limitation | Explicitly document scope limitation: excludes international flights, non-reporting charter carriers, and non-U.S./Pakistani aviation (e.g., PIA/CAA airports). Cannot deploy directly to Pakistani aviation without local retraining. |
| **Pre-Departure Data Leakage** | Post-departure / post-arrival columns in dataset | **12 of 24** columns are post-departure leakage (`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `Cancelled`, `CancellationCode`, `Diverted`, and all 5 delay-cause columns); `Year` is constant (`2025`) | Critical Risk | Enforce a strict **feature allow-list** of pre-departure features only (`Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `Distance`, plus leakage-free historical/lag aggregates) before any train/test pipeline runs. |

---

## 2. Detailed Evidence Breakdown

### 2.1 Structural Missingness by Flight Operational Status

| Flight Status | Rows | % of Total | `DepTime` Null | `DepDelay` Null | `ArrTime` Null | `ArrDelay` Null | `ArrDel15` Null | `CancellationCode` Null | Delay Causes (×5) Null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Completed** (`Cancelled=0 & Diverted=0`) | 6,879,485 | 98.2556% | 0 (0.00%) | 0 (0.00%) | 1 (0.00%) | 1 (0.00%) | 1 (0.00%) | 6,879,485 (100%) | 5,344,847 (77.69%) |
| **Cancelled** (`Cancelled=1`) | 102,876 | 1.4693% | 98,170 (95.43%) | 98,591 (95.83%) | 102,876 (100%) | 102,876 (100%) | 102,876 (100%) | 0 (0.00%) | 102,876 (100%) |
| **Diverted** (`Diverted=1`) | 19,258 | 0.2751% | 0 (0.00%) | 0 (0.00%) | 1,731 (8.99%) | 19,258 (100%) | 19,258 (100%) | 19,258 (100%) | 19,258 (100%) |
| **Overlap** (`Cancelled=1 & Diverted=1`) | 0 | 0.0000% | — | — | — | — | — | — | — |
| **All Flights** | **7,001,619** | **100.0000%** | **98,170** | **98,591** | **104,608** | **122,135** | **122,135** | **6,898,743** | **5,466,981** |

- **Proof of structural missingness:** `102,876` (Cancelled) + `19,258` (Diverted) = `122,134` of the `122,135` missing `ArrDelay` rows (`99.9992%`). A cancelled flight never arrives, and a diverted flight does not arrive at its scheduled destination on schedule. Only **1 single completed flight** out of `6,879,485` is missing arrival telemetry (`ArrTime`/`ArrDelay`/`ArrDel15`).
- **Deterministic delay causes:** All 5 delay-cause columns (`CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`) have **0 nulls** among the `1,534,638` delayed flights (`ArrDel15 == 1`) and **0 non-nulls** among all other `5,466,981` rows.

### 2.2 Delay Distribution & Tail Extremes

| Metric | Non-Null Count | Min | 1st Pct | Median (50th) | Mean | 95th Pct | 99th Pct | Max | `< -60m` | `> 6h (360m)` | `> 12h (720m)` | `> 24h (1440m)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DepDelay`** | 6,903,028 | -115.0 | -15.0 | -2.0 | 13.56 | 90.0 | 225.0 | 4,352.0 | 3 | 24,930 | 7,593 | 637 |
| **`ArrDelay`** | 6,879,484 | -128.0 | -37.0 | -6.0 | 8.50 | 91.0 | 225.0 | 4,336.0 | 983 | 24,546 | 7,485 | 643 |

### 2.3 Carrier & Monthly Coverage Summary

- **14 Reporting Airlines (ranked by total flights):**
  - High-volume majors (>10% share each): `WN` (`1,391,885` | 19.88% | 21.40% delay), `DL` (`1,026,332` | 14.66% | 19.79%), `AA` (`973,653` | 13.91% | 25.71%), `OO` (`839,821` | 11.99% | 20.72%), `UA` (`795,271` | 11.36% | 21.47%).
  - Mid/Regional/ULCC carriers: `YX` (`346,036` | 4.94% | 21.51% | 3.26% cancel), `MQ` (`299,322` | 4.28% | 21.04%), `OH` (`248,735` | 3.55% | **27.53% delay** | **4.58% cancel**), `AS` (`245,588` | 3.51% | 23.10%), `B6` (`231,413` | 3.31% | 26.15%), `F9` (`198,065` | 2.83% | **27.91% delay**), `NK` (`194,515` | 2.78% | 21.41%), `G4` (`130,899` | 1.87% | 24.97%), `HA` (`80,084` | 1.14% | **17.28% delay**).
- **Monthly Seasonality (Months 1–12):**
  - Peak congestion & delay months: **July** (`631,428` flights, `28.89%` delayed, `17.35` min mean `ArrDelay`), **June** (`611,575`, `28.26%`, `15.59` min), **December** (`582,304`, `26.77%`, `13.04` min), **May** (`605,648`, `23.60%`).
  - Best on-time months: **September** (`562,439`, `16.63%` delayed, `0.51%` cancelled), **January** (`539,747`, `18.79%` delayed, but highest cancellation rate at `3.02%`), **March** (`19.59%`), **April** (`19.66%`).

### 2.4 Pre-Departure Feature vs. Data Leakage Classification

- **Pre-Departure Safe Inputs (11 columns; 10 usable after dropping constant `Year`):** `FlightDate` (split/date key), `Month`, `DayofMonth`, `DayOfWeek`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `Distance` (plus `Year`, which is constant `2025` and dropped from features).
- **Prediction Target (1 column):** `ArrDel15` (`0` = On-Time, `1` = Delayed ≥ 15 min).
- **Post-Departure Leakage — MUST EXCLUDE from Pre-Departure `X` (12 columns):** `DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`.

---

## 3. How These Issues Affect Assignment 4 (Preprocessing, Feature Engineering & Modeling)

1. **Cohort Definition & Structural Missingness (Preventing Selection Bias):**
   - Assignment 4 must explicitly separate the **completed-flight arrival-delay task** (`6,879,484` rows after removing `102,876` cancelled, `19,258` diverted, and `1` telemetry-corrupted completed row) from disruption analysis (`Cancelled` / `Diverted`). Simply dropping nulls without documenting why would silently erase `1.74%` of flights — disproportionately during severe winter/summer storms (e.g., `3.02%` of January flights and `4.58%` of `OH` flights are cancelled) — understating true passenger disruption risk.
2. **Leakage Prevention & Realistic Model Performance:**
   - Including any of the 12 post-departure columns (especially `DepDelay`, which correlates strongly with `ArrDelay`, or delay-cause columns, which are **non-null iff `ArrDel15 == 1`**) would artificially inflate AUC to ~0.95–1.00 while making the model completely unusable before departure. Assignment 4 must enforce a strict pre-departure feature allow-list and compute any historical route/carrier/airport delay-rate features **strictly on past/training periods** (temporal out-of-fold / expanding-window encoding) to prevent temporal leakage.
3. **Handling Underrepresented Airports & Airlines:**
   - With **117 of 352 airports** having `< 1,000` flights/year and **6 airports** having `< 100` flights (`PHF`: 3, `ITH`: 4, `VRB`: 42 with a noisy `51.22%` delay rate), raw target encoding or unregularized one-hot encoding will heavily overfit sparse routes and produce unstable predictions for small regional airports. Assignment 4 should apply **m-estimate / Bayesian smoothed target encoding** (shrinking small-airport estimates toward the global prior `22.31%`), add airport traffic-volume / hub-tier features, and evaluate **slice-level performance** across low-volume carriers (`HA`, `G4`, `F9`, `OH`) and non-hub airports.
4. **Class Imbalance (`3.48 : 1`) & Cost-Sensitive Evaluation:**
   - Because `77.69%` of completed flights are on-time, naive classification models trained with default `0.50` probability thresholds tend to under-predict delays (low recall on `ArrDel15 == 1`). Assignment 4 must optimize for **PR-AUC / F1 / Recall** alongside ROC-AUC, test `class_weight="balanced"` (or `scale_pos_weight ≈ 3.48` for gradient boosted trees like LightGBM/XGBoost/CatBoost), and calibrate predicted probabilities before selecting an operational alert threshold.
5. **Seasonality & Temporal Validation Strategy:**
   - Delay rates nearly double between September (`16.63%`) and July (`28.89%`). A purely random train/test split leaks same-day weather and network congestion across train and test sets, yielding overly optimistic metrics. Assignment 4 should use **chronological splitting** (e.g., Months 1–9 train, Month 10 validation, Months 11–12 test — or rolling-origin monthly CV) and encode cyclical calendar/clock features (`CRSDepTime`/`CRSArrTime` converted from `HHMM` with `2400 → 0000` into `sin`/`cos` minutes-since-midnight).
6. **Heavy-Tailed Delay Outliers & Non-U.S. Generalization Limits:**
   - Extreme delays (`643` completed flights delayed `> 24h`, up to `4,336` min) will distort MSE/RMSE if Assignment 4 includes a secondary regression head for `ArrDelay` minutes; use MAE/Huber loss or log-transformed targets instead of deleting genuine disruptions. Finally, because BTS 2025 covers U.S. domestic reporting carriers only, Assignment 4 and the final project report must state clearly that external weather/airport-congestion enrichment and local aviation data are required before generalizing beyond U.S. domestic flights.

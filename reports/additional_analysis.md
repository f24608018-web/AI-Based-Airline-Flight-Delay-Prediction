# Additional Exploratory Analysis: 2025 BTS Flight Delay Findings

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Independent Empirical Analysis  
**Author:** Person 2 (`person2-analysis-docs`, updated to full 12-month 2025 directory run)  
**Standard Delay Definition:** `ArrDelay >= 15` (U.S. DOT / BTS On-Time Performance Rule)  
**Source Data Executed:** Full-year 2025 `data/raw/bts_2025_01.csv`–`bts_2025_12.csv` (`7,001,619` rows) alongside Person 2's initial January 2025 single-month winter validation benchmark (`bts_2025_01.csv`, `539,747` rows)

---

## 1. Execution Summary & Data Scope

Both automated Python CLI pipelines were executed directly against the 2025 BTS dataset (`data/raw/`):

- **Single-Month Benchmark Profiling:** `python src/data_profile.py --data data/raw/bts_2025_01.csv`
- **Full-Year Analysis & 12-Month Charting:** `python src/delay_analysis.py --data data/raw --fig-dir reports/figures`

| Metric | Full-Year 2025 (`data/raw/`) | Jan 2025 Winter Benchmark (`bts_2025_01.csv`) | Notes |
| :--- | ---: | ---: | :--- |
| **Source File(s)** | 12 CSVs (`bts_2025_01..12.csv`) | `bts_2025_01.csv` | `2025-01-01` to `2025-12-31` (`352` airports, `14` carriers) |
| **Raw Dimensions** | `7,001,619` rows × `110` cols | `539,747` rows × `110` cols | Includes trailing empty `Unnamed: 109` column |
| **Exact Full-Row Duplicates** | `4` (`0.0001%`) | `0` (`0.00%`) | Audited across all columns |
| **Flight-Key Duplicates** | `2,656` (`0.04%`) | `118` (`0.02%`) | Key: `[FlightDate, Reporting_Airline, Origin, Dest, CRSDepTime]` |
| **Excluded Null `ArrDelay` Rows** | `122,135` (`1.74%`) | `17,478` (`3.24%`) | Full year: `102,876` Cancelled + `19,258` Diverted + `1` telemetry gap |
| **Valid Completed Flights** | **`6,879,484`** (`98.26%`) | **`522,269`** (`96.76%`) | Denominator for all `ArrDelay >= 15` metrics |

---

## 2. Overall Delay Incidence & Severity (`ArrDelay >= 15`)

Across all **6,879,484** completed flights in full-year 2025 (and **522,269** in the January 2025 single-month benchmark):

- **Delayed Flights (`ArrDelay >= 15`):** **`1,534,638` (`22.31%`)** full year | `98,130` (`18.79%`) Jan benchmark
- **On-Time Flights (`ArrDelay < 15`):** **`5,344,846` (`77.69%`)** full year | `424,139` (`81.21%`) Jan benchmark
- **Mean Arrival Delay (All Completed Flights):** **`8.50 min`** full year (median `-6.00 min`, IQR `26.00 min`) | `3.76 min` Jan benchmark (median `-8.00 min`)
- **Mean Arrival Delay (Delayed Flights Only):** **`72.94 min`** full year | `70.76 min` Jan benchmark

### Post-Hoc Delay-Cause Attribution (`ArrDelay >= 15`, Full-Year `n = 1,534,638`)
Among delayed flights across full-year 2025 where BTS causal durations are populated:
- **`LateAircraftDelay`:** `28.58 min` mean (`39.19%` of delayed minutes)
- **`CarrierDelay`:** `23.67 min` mean (`32.45%` of delayed minutes)
- **`NASDelay`:** `15.95 min` mean (`21.87%` of delayed minutes)
- **`WeatherDelay`:** `4.63 min` mean (`6.35%` of delayed minutes)
- **`SecurityDelay`:** `0.10 min` mean (`0.14%` of delayed minutes)

*(In the January 2025 single-month benchmark, `n = 98,130` delayed flights averaged `25.59 min` Carrier, `24.57 min` Late Aircraft, `14.08 min` NAS, `6.42 min` Weather, and `0.11 min` Security delay.)*

**Key Observation:** Over **71%** of delay minutes across 2025 stem from rotational aircraft propagation (`LateAircraftDelay`) and carrier-side operations (`CarrierDelay`), while extreme right-skewness pushes the delayed mean (`72.94 min`) dramatically above the overall median (`-6.00 min`).

---

## 3. Carrier-Level Performance (`Reporting_Airline`, Full-Year 2025)

All 14 reporting carriers operated across 2025, with delay rates ranging from **`17.28%`** (`HA`) to **`27.91%`** (`F9`) around the **`22.31%`** national average.

![Delayed Flight Percentage by Airline](figures/delayed_flights_by_airline.png)

| Carrier | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay % | Avg Arr Delay (min) |
| :--- | ---: | ---: | ---: | ---: |
| `F9` | 194,192 | 54,202 | 27.91% | 14.84 |
| `OH` | 236,682 | 65,158 | 27.53% | 17.32 |
| `B6` | 226,703 | 59,288 | 26.15% | 10.95 |
| `AA` | 952,841 | 244,989 | 25.71% | 13.69 |
| `G4` | 129,892 | 32,428 | 24.97% | 13.01 |
| `AS` | 241,927 | 55,887 | 23.10% | 4.80 |
| `YX` | 334,043 | 71,857 | 21.51% | 6.39 |
| `UA` | 786,377 | 168,815 | 21.47% | 7.31 |
| `NK` | 191,191 | 40,931 | 21.41% | 6.60 |
| `WN` | 1,376,837 | 294,575 | 21.40% | 6.05 |
| `MQ` | 291,835 | 61,400 | 21.04% | 6.24 |
| `OO` | 825,202 | 170,996 | 20.72% | 9.15 |
| `DL` | 1,012,427 | 200,402 | 19.79% | 5.69 |
| `HA` | 79,335 | 13,710 | 17.28% | 6.78 |

**Key Observations:**
- Ultra-low-cost and regional carriers (`F9`: `27.91%`, `OH`: `27.53%`, `B6`: `26.15%`, `G4`: `24.97%`) and `AA` (`25.71%`) posted the highest delay rates and highest mean arrival delays (`10.95`–`17.32 min`).
- Among the four largest carriers (`WN`, `DL`, `AA`, `UA`), `DL` achieved the lowest annual delay rate (`19.79%`, `5.69 min` avg), followed by `WN` (`21.40%`) and `UA` (`21.47%`), whereas `AA` sat `3.4` percentage points above the national average (`25.71%`).
- *(In the Jan 2025 single-month winter benchmark, `F9` led at `25.98%`, `OH` at `25.48%`, and `WN` had its best winter showing at `15.21%` / `-1.17 min` mean.)*

---

## 4. Diurnal / Hourly Departure Propagation (`CRSDepTime`, Full-Year 2025)

Delay risk climbs sharply across primary daytime operating hours (`05:00` to `19:00`), illustrating rotational delay accumulation across the day:

| Departure Hour | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay % | Avg Arr Delay (min) |
| :--- | ---: | ---: | ---: | ---: |
| `00:00` | 11,076 | 1,833 | 16.55% | 0.70 |
| `01:00` | 3,393 | 582 | 17.15% | 1.69 |
| `02:00` | 1,299 | 271 | 20.86% | 2.43 |
| `03:00` | 732 | 131 | 17.90% | 3.33 |
| `04:00` | 298 | 40 | 13.42% | -5.14 |
| `05:00` | 194,931 | 17,255 | 8.85% | -2.48 |
| `06:00` | 474,704 | 47,738 | 10.06% | -2.08 |
| `07:00` | 501,217 | 63,812 | 12.73% | -0.51 |
| `08:00` | 478,909 | 69,292 | 14.47% | 0.59 |
| `09:00` | 390,739 | 61,845 | 15.83% | 1.70 |
| `10:00` | 427,414 | 73,759 | 17.26% | 3.06 |
| `11:00` | 431,894 | 83,745 | 19.39% | 5.03 |
| `12:00` | 408,051 | 86,086 | 21.10% | 7.20 |
| `13:00` | 410,959 | 93,306 | 22.70% | 8.74 |
| `14:00` | 397,468 | 102,431 | 25.77% | 12.21 |
| `15:00` | 394,967 | 110,259 | 27.92% | 13.93 |
| `16:00` | 394,921 | 117,119 | 29.66% | 15.83 |
| `17:00` | 432,324 | 135,096 | 31.25% | 17.63 |
| `18:00` | 408,988 | 129,918 | 31.77% | 17.76 |
| `19:00` | 373,468 | 121,674 | 32.58% | 18.30 |
| `20:00` | 303,871 | 96,565 | 31.78% | 16.64 |
| `21:00` | 229,222 | 66,629 | 29.07% | 14.89 |
| `22:00` | 153,112 | 44,165 | 28.84% | 14.52 |
| `23:00` | 55,527 | 11,087 | 19.97% | 4.19 |

**Key Observations:**
- Early-morning originations (`05:00`–`06:00`) exhibit the lowest delay rates (`8.85%`–`10.06%`, negative mean arrival delays of `-2.48` to `-2.08 min`) because aircraft start fresh overnight rotations.
- Delay rates climb **3.7×** to a `19:00` peak (**`32.58%`**, `18.30 min` mean arrival delay), confirming that scheduled departure hour from `CRSDepTime` is a high-signal pre-departure predictor.

---

## 5. Monthly Coverage (`Month`, Jan–Dec 2025)

![Delayed Flight Percentage by Month](figures/delayed_flights_by_month.png)

| Month | Month Name | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay % | Avg Arr Delay (min) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | Jan | 522,269 | 98,130 | 18.79% | 3.76 |
| 2 | Feb | 496,476 | 103,102 | 20.77% | 5.72 |
| 3 | Mar | 592,301 | 116,034 | 19.59% | 5.45 |
| 4 | Apr | 577,730 | 113,604 | 19.66% | 5.66 |
| 5 | May | 597,574 | 141,038 | 23.60% | 10.19 |
| 6 | Jun | 599,472 | 169,405 | 28.26% | 15.59 |
| 7 | Jul | 612,811 | 177,012 | 28.89% | 17.35 |
| 8 | Aug | 593,733 | 133,920 | 22.56% | 9.24 |
| 9 | Sep | 558,328 | 92,859 | 16.63% | 2.32 |
| 10 | Oct | 601,570 | 122,251 | 20.32% | 5.59 |
| 11 | Nov | 555,296 | 114,170 | 20.56% | 6.37 |
| 12 | Dec | 571,924 | 153,113 | 26.77% | 13.04 |

- **Strong Seasonal Cycle:** Summer convective storms and peak travel drive the highest delay rates in **July (`28.89%`, `17.35 min` mean)** and **June (`28.26%`, `15.59 min` mean)**, followed by winter holiday travel in **December (`26.77%`, `13.04 min` mean)**, while **September (`16.63%`, `2.32 min` mean)** achieves the highest reliability.

---

## 6. Modeling & Data Engineering Takeaways

1. **Moderate Class Imbalance (`3.48:1`; `22.31%` delayed vs. `77.69%` on-time):** Downstream classifiers must use chronological/temporal validation and track ROC-AUC, PR-AUC, F1, and probability calibration rather than raw accuracy (`77.69%` majority baseline).
2. **Trailing CSV Comma & Sparse Diversion Columns:** Real 2025 BTS Prezipped CSVs contain 110 columns including a trailing empty column (`Unnamed: 109`) and sparse diversion legs (`Div2*`–`Div5*` at ~100% null). Selecting explicit pre-departure columns reduces memory from `857 MB` per month (`~10 GB` full year) to under `1.1 GB` across all 12 months.
3. **Cancellation Context:** Across 2025, `102,876` flights (`1.47%` of all scheduled flights, with `63,404` or `61.63%` coded `B` = weather) were cancelled—peaking at `3.02%` (`16,312` flights, `87.83%` weather) in January—reinforcing both the need to report cancellation rates separately from `ArrDelay >= 15` and the value of joining **planned NOAA weather data** in downstream modeling.

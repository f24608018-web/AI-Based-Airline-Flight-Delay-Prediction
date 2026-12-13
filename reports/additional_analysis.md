# Additional Exploratory Analysis: 2025 BTS Flight Delay Findings

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Independent Empirical Analysis  
**Author:** Person 2 (`person2-analysis-docs`)  
**Standard Delay Definition:** `ArrDelay >= 15` (U.S. DOT / BTS On-Time Performance Rule)  
**Source Data Executed:** `data/raw/bts_2025_01.csv` (January 2025 BTS Prezipped On-Time Performance)

---

## 1. Execution Summary & Data Scope

Both automated Python CLI pipelines were executed directly against the downloaded January 2025 BTS dataset (`data/raw/`):

- **Profiling Command:** `python src/data_profile.py --data data/raw`
- **Analysis & Charting Command:** `python src/delay_analysis.py --data data/raw --fig-dir reports/figures`

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Source File(s)** | `bts_2025_01.csv` | January 2025 (`FlightDate`: `2025-01-01` to `2025-01-31`) |
| **Raw Dimensions** | `539,747` rows × `110` cols | `857.02 MB` in-memory; includes trailing empty `Unnamed: 109` column |
| **Exact Full-Row Duplicates** | `0` (`0.00%`) | No identical rows detected |
| **Flight-Key Duplicates** | `118` (`0.02%`) | Key: `[FlightDate, Reporting_Airline, Origin, Dest, CRSDepTime]` |
| **Excluded Null `ArrDelay` Rows** | `17,478` (`3.24%`) | `16,312` `Cancelled == 1` + `1,166` `Diverted == 1` (`0` unexplained) |
| **Valid Completed Flights** | `522,269` (`96.76%`) | Denominator for all `ArrDelay >= 15` metrics |

---

## 2. Overall Delay Incidence & Severity (`ArrDelay >= 15`)

Across the **522,269** completed January 2025 flights:

- **Delayed Flights (`ArrDelay >= 15`):** `98,130` (**`18.79%`**)
- **On-Time Flights (`ArrDelay < 15`):** `424,139` (**`81.21%`**)
- **Mean Arrival Delay (All Completed Flights):** **`3.76 min`** (median `-8.00 min`, IQR `-18.00` to `7.00 min`, min `-87.00 min`, max `3,282.00 min`)
- **Mean Arrival Delay (Delayed Flights Only):** **`70.76 min`**

### Post-Hoc Delay-Cause Attribution (`ArrDelay >= 15`, `n = 98,130`)
Among delayed flights where BTS causal durations are populated:
- **`CarrierDelay`:** `25.59 min` mean (`36.2%` of delayed minutes)
- **`LateAircraftDelay`:** `24.57 min` mean (`34.7%` of delayed minutes)
- **`NASDelay`:** `14.08 min` mean (`19.9%` of delayed minutes)
- **`WeatherDelay`:** `6.42 min` mean (`9.1%` of delayed minutes)
- **`SecurityDelay`:** `0.11 min` mean (`0.2%` of delayed minutes)

**Key Observation:** Nearly **71%** of average delay minutes on delayed flights come from carrier-side operations (`CarrierDelay`) and rotational aircraft propagation (`LateAircraftDelay`), while severe `ArrDelay` right-skewness pushes the delayed mean (`70.76 min`) dramatically higher than the overall median (`-8.00 min`).

---

## 3. Carrier-Level Performance (`Reporting_Airline`)

14 reporting carriers operated in January 2025, with delay rates ranging from **`13.55%`** (`HA`) to **`25.98%`** (`F9`)—nearly a 2x spread around the `18.79%` national average.

![Delayed Flight Percentage by Airline](figures/delayed_flights_by_airline.png)

| Carrier | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay % | Avg Arr Delay (min) |
| :--- | ---: | ---: | ---: | ---: |
| `F9` | 15,110 | 3,925 | 25.98% | 10.82 |
| `OH` | 19,151 | 4,880 | 25.48% | 14.14 |
| `B6` | 17,558 | 4,294 | 24.46% | 5.81 |
| `G4` | 9,206 | 2,183 | 23.71% | 9.54 |
| `OO` | 63,502 | 13,261 | 20.88% | 7.94 |
| `DL` | 74,025 | 14,302 | 19.32% | 5.22 |
| `AA` | 72,082 | 13,860 | 19.23% | 5.57 |
| `MQ` | 20,831 | 3,839 | 18.43% | 4.81 |
| `NK` | 16,946 | 3,064 | 18.08% | 0.65 |
| `UA` | 60,668 | 10,694 | 17.63% | 1.29 |
| `AS` | 17,847 | 3,137 | 17.58% | -0.12 |
| `YX` | 26,683 | 4,274 | 16.02% | -2.29 |
| `WN` | 102,120 | 15,531 | 15.21% | -1.17 |
| `HA` | 6,540 | 886 | 13.55% | 6.04 |

**Key Observations:**
- Ultra-low-cost and regional operators (`F9`, `OH`, `B6`, `G4`, `OO`) experienced the highest delay rates (`20.88%`–`25.98%`) and positive average arrival delays (`5.81`–`14.14 min`).
- Among the four largest carriers (`WN`, `DL`, `AA`, `UA`), `WN` recorded the lowest delay percentage (`15.21%` across `102,120` flights, average `-1.17 min`), whereas `DL` (`19.32%`) and `AA` (`19.23%`) hovered slightly above the `18.79%` overall average.
- `YX` (`-2.29 min`), `WN` (`-1.17 min`), and `AS` (`-0.12 min`) posted negative mean arrival delays overall despite `15.21%`–`17.58%` delayed shares, reflecting substantial early-arrival buffers on non-delayed flights.

---

## 4. Diurnal / Hourly Departure Propagation (`CRSDepTime`)

Delay risk climbs monotonically across primary daytime operating hours (`05:00` to `20:00`), illustrating rotational delay accumulation across the day:

| Departure Hour | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay % | Avg Arr Delay (min) |
| :--- | ---: | ---: | ---: | ---: |
| `00:00` | 564 | 62 | 10.99% | -6.98 |
| `01:00` | 282 | 46 | 16.31% | -0.44 |
| `02:00` | 93 | 17 | 18.28% | -0.86 |
| `03:00` | 55 | 7 | 12.73% | 4.82 |
| `04:00` | 25 | 6 | 24.00% | 1.44 |
| `05:00` | 13,411 | 1,673 | 12.47% | 1.65 |
| `06:00` | 35,230 | 4,426 | 12.56% | -1.08 |
| `07:00` | 36,580 | 5,365 | 14.67% | 0.18 |
| `08:00` | 37,650 | 5,847 | 15.53% | 0.12 |
| `09:00` | 31,326 | 4,903 | 15.65% | 0.39 |
| `10:00` | 32,059 | 5,551 | 17.31% | 1.46 |
| `11:00` | 34,881 | 6,122 | 17.55% | 2.14 |
| `12:00` | 32,004 | 6,050 | 18.90% | 4.24 |
| `13:00` | 31,831 | 6,083 | 19.11% | 4.27 |
| `14:00` | 31,835 | 6,537 | 20.53% | 5.54 |
| `15:00` | 30,824 | 6,646 | 21.56% | 6.44 |
| `16:00` | 30,894 | 6,805 | 22.03% | 6.91 |
| `17:00` | 33,839 | 7,430 | 21.96% | 6.73 |
| `18:00` | 32,430 | 7,286 | 22.47% | 7.00 |
| `19:00` | 26,163 | 6,066 | 23.19% | 7.70 |
| `20:00` | 22,326 | 5,245 | 23.49% | 6.60 |
| `21:00` | 14,662 | 3,351 | 22.85% | 7.64 |
| `22:00` | 9,671 | 2,081 | 21.52% | 7.37 |
| `23:00` | 3,634 | 525 | 14.45% | -2.75 |

**Key Observations:**
- Early-morning originations (`05:00`–`06:00`) exhibit the lowest mainstream delay rates (`12.47%`–`12.56%`) because aircraft start fresh overnight rotations.
- Delay rates nearly double by evening (`19:00`–`20:00` peaking at **`23.19%`–`23.49%`**), confirming that scheduled departure hour from `CRSDepTime` is a high-signal pre-departure predictor.

---

## 5. Monthly Coverage (`Month`)

![Delayed Flight Percentage by Month](figures/delayed_flights_by_month.png)

| Month | Month Name | Completed Flights | Delayed (`ArrDelay >= 15`) | Delay % | Avg Arr Delay (min) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | Jan | 522,269 | 98,130 | 18.79% | 3.76 |

- Only January 2025 (`bts_2025_01.csv`) is currently present in `data/raw/`. Because `src/delay_analysis.py` accepts a directory path, adding subsequent 2025 monthly BTS CSVs to `data/raw/` and re-running the script will automatically extend this table and chart across all available months.

---

## 6. Modeling & Data Engineering Takeaways

1. **Severe Class Imbalance (`18.79%` delayed vs. `81.21%` on-time):** Downstream classifiers must use stratified/temporal validation and track ROC-AUC, PR-AUC, and calibration rather than raw accuracy.
2. **Trailing CSV Comma & Sparse Diversion Columns:** Real 2025 BTS Prezipped CSVs contain 110 columns including a trailing empty column (`Unnamed: 109`) and sparse diversion legs (`Div2*`–`Div5*` at ~100% null). Selecting explicit pre-departure columns reduces memory from `857 MB` to under `100 MB` per month.
3. **Cancellation Context:** `16,312` flights (`3.02%` of all scheduled flights, `87.8%` of `CancellationCode` attributed to `B` = weather: `14,327` of `16,312`) were cancelled in January 2025—reinforcing both the need to report cancellation rates separately from `ArrDelay >= 15` and the value of joining **planned NOAA weather data** in downstream modeling.

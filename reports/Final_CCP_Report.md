# AI-Based Airline Flight Delay Prediction — Final CCP Submission

**Submission:** Final CCP Report (Week 3 of 3) | **Due Date:** 25th Dec, 2026  
**Course:** Data Science (Theory), BS Software Engineering (Fall 2026, Batch 2024)  
**University:** National University of Technology (NUTECH), Islamabad — Computer Science Department  
**Submitted To:** Ma’am Hafsa  
**Submitted By:** Ammad Hassan Khan Baloch (F24608018) & Dua Wahab Khan (F24608017)  
**Repository:** https://github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction  

---

## Abstract

Commercial flight arrival delays cascade rapidly through tightly coupled hub-and-spoke aircraft rotations, imposing severe operational costs on airlines, airports, and passengers. Across this three-week Complex Computing Problem (CCP), we designed, implemented, audited, and evaluated an end-to-end, strictly leak-free pre-departure delay prediction pipeline over the full-year **2025 U.S. DOT / BTS Reporting Carrier On-Time Performance** census (**`7,001,619`** raw records across `12` months, `14` carriers, and `352` airports; **`6,879,483`** deduplicated completed flights under the federal **`IsDelayed = (ArrDelay >= 15)`** standard). Enforcing a strict forward-chaining chronological split—**Train (`Jan–Aug 2025`, `4,592,366` rows)**, **Validation (`Sep–Oct 2025`, `1,159,898` rows)**, and **One-Time Held-Out Test (`Nov–Dec 2025`, `1,127,219` rows)**—we combined cyclical clock encodings (`2400 -> 0000` wrap), train-only Bayesian smoothed target encodings (`m = 100`), native `HistGradientBoostingClassifier` (`class_weight="balanced"`), and chronological Train-tail **Platt (sigmoid) calibration**. Acting on our Week 2 permutation explainability audit (`DayofMonth = -0.0103`), a validation-only ablation pruning `DayofMonth` (16 → **15 locked features**) boosted Validation PR-AUC by **`+0.0186`** (`0.2830 → 0.3016`) and cut Platt ECE nearly in half (`0.0459 → 0.0280`). Unlocked **once** on the `1,127,219`-flight Nov–Dec holiday holdout (`1,000` paired stratified bootstrap resamples, `random_state = 42`), our locked **Platt-Calibrated 15-feature HGB** achieved **Test PR-AUC = `0.3383` `[0.3368, 0.3397]`** (**`+42.7%` lift** over `DummyClassifier (prior)` `0.2371` and **`+0.0379`** over balanced `LogisticRegression` `0.3004`, `p < 0.001`), **Delayed F1 = `0.4162`** (**`62.57%` Recall** at locked optimal threshold), and **Test Brier Score = `0.1757` `[0.1755, 0.1758]`** (`ECE = 0.0459`), while consuming under **`2.0 Wh` (`~0.80 gCO2e`)** across `478.83s` of CPU-only execution and passing **`49/49` automated `pytest` checks**.

## 1. Problem Formulation & Stakeholders

### 1.1 Operational Problem & Machine Learning Formulation
Tightly banked airline schedules amplify minor turnaround or airspace disruptions into multi-leg rotational cascades (`LateAircraftDelay`), driving excess fuel burn, reserve-crew call-outs, gate bottlenecks, and missed passenger connections. Our objective is to estimate arrival delay probability **strictly from pre-departure schedule and network attributes**—excluding all post-pushback telemetry—so downstream stakeholders can intervene hours or days ahead of departure:

- **Canonical Binary Target (14 CFR Part 234):** `IsDelayed = 1(ArrDelay >= 15) ∈ {0, 1}` evaluated on completed flights (`Cancelled == 0`, `Diverted == 0`, non-null `ArrDelay`), verified with **`0` mismatches** against the federal `ArrDel15` flag across all `6,879,483` completed flights.
- **Structural Disruption Separation:** `Cancelled == 1` (`102,876` flights, `1.47%`) and `Diverted == 1` (`19,258` flights, `0.28%`) lack realized arrival times and are tracked separately rather than imputed.
- **Core Numbered Requirements (`REQ-1`–`REQ-6`):** (**REQ-1**) Exact `ArrDelay >= 15` target fidelity with separate disruption accounting; (**REQ-2**) Zero post-departure feature leakage; (**REQ-3**) Forward-chaining chronological split preventing same-day storm leakage; (**REQ-4**) Statistically significant PR-AUC & F1 lift over trivial and linear baselines under `3.48:1` class imbalance; (**REQ-5**) Calibrated risk probabilities (`Brier < Prior`) with subgroup fairness audits across hubs, carriers, and hours; (**REQ-6**) Single-command CLI reproducibility (`random_state = 42`) and automated `pytest` verification.

### 1.2 Stakeholder Ecosystem & Competing Incentives

| Stakeholder Group | Core Operational Decisions | Preferred Metrics | Competing Incentive / Operational Tension |
| :--- | :--- | :--- | :--- |
| **Traveling Passengers** | Itinerary & connection-buffer selection, proactive rebooking | `P(ArrDelay >= 15)` & **Delayed Recall** | Prefer early high-recall alerts (`62.57%` Recall), tolerating precautionary false alarms to avoid missed layovers. |
| **Airlines & NOCs** | Turnaround buffer staging, reserve crew & spare aircraft dispatch | **Precision / Recall balance**, carrier F1, `LateAircraftDelay` | High-cost crew/aircraft swaps penalize False Positives; aggressive schedule padding idles fleet utilization. |
| **Airports & FAA ATC** | Gate allocation, Ground Delay Programs (GDPs), de-icing staging | Hub/hourly predicted congestion & `NASDelay` | Holding banked hub waves preserves connections for airlines but worsens late-day runway queues. |
| **Regulators (U.S. DOT)** | 14 CFR Part 234 consumer disclosure, chronic-delay route oversight | Calibrated probabilities (**Brier / ECE**), cancellation parity | Raw delay league tables can incentivize preemptive flight cancellations unless `Cancelled == 1` is co-reported. |

## 2. Data Sources, Quality Audit & Exploratory Findings

We acquired all **12 monthly 2025 BTS Prezipped On-Time Performance archives** (`bts_2025_01.csv`–`bts_2025_12.csv`, `2.95 GiB` on disk) covering `2025-01-01` through `2025-12-31` (`7,001,619` raw rows × `110` columns across `14` U.S. reporting carriers and `352` domestic airports), paired with a tracked 30-row edge-case fixture (`data/sample/sample_flights.csv`) for offline CI verification.

| Audit Dimension | Full-Year 2025 Empirical Result | Pipeline Treatment (`src/preprocess.py`) |
| :--- | :--- | :--- |
| **Raw Footprint & Schema** | `7,001,619` rows × `110` identical cols (trailing empty `Unnamed: 109`) | Filter strictly to `24` core columns on load with compact `int8`/`int16`/`float32` dtypes (`< 1.2 GB` RAM). |
| **Structural Missingness** | `122,135` null `ArrDelay`: `102,876` Cancelled + `19,258` Diverted + `1` missing | Separate disruptions cleanly; retain `6,879,484` completed flights with valid `ArrDelay` (`0` model nulls). |
| **Duplicate Records** | `4` exact full-row raw duplicates (`1` on completed); `2,656` composite-key collisions | Drop `1` exact completed duplicate → **`6,879,483`** flights; retain `2,656` distinct multi-leg key collisions. |
| **Midnight Clock Edge Cases** | `CRSDepTime == 2400` (`1` flight) and `CRSArrTime == 2400` (`2` flights) | Normalize `2400 -> 0000` (`hour 0, min 0`) prior to `dep_hour` and cyclical `sin`/`cos` projection. |
| **Target & Class Imbalance** | `1,534,638` delayed (`22.31%`) vs. `5,344,846` on-time (`77.69%`; **`3.48 : 1`**) | Enforce PR-AUC primary selection, `class_weight="balanced"`, threshold optimization, and Platt calibration. |

**Key Exploratory Findings Driving Feature Design:** (1) **Rotational Dominance:** Among delayed 2025 flights (`mean = 72.94 min` vs. `-6.00 min` overall median), `LateAircraftDelay` (`39.19%`) and `CarrierDelay` (`32.45%`) account for **`71.64%`** of total delay minutes (`NASDelay 21.87%`, `WeatherDelay 6.35%`). (2) **Diurnal Accumulation:** Delay rates climb monotonically from morning first-wave departures (`~6%–12%` at `05:00–06:00`) to `28%–32%` during `18:00–20:00` evening peaks. (3) **Carrier & Thin-Station Spread:** Carrier delay rates span `17.28%` (`HA`) to `27.91%` (`F9`), while `117 / 352` airports have `< 1,000` annual flights, motivating empirical-Bayes target smoothing. Hourly NOAA ASOS weather was scoped as a secondary source and documented as unjoined in the current schedule-only baseline.

## 3. Solution Design & Leak-Free Architecture

![End-to-End Pipeline Architecture](figures/architecture_diagram.png)
*Figure 1: Modular leak-free tabular ML architecture enforcing chronological splitting, train-only state fitting, and single-shot holdout gating.*

- **Strict Forward-Chaining Temporal Split:** Because storm systems and aircraft rotations exhibit strong same-day autocorrelation, random k-fold CV leaks operational shocks across folds. We enforced chronological partitioning sorted by `(FlightDate, CRSDepTime)`: **Train (`Jan–Aug 2025`):** `4,592,366` flights (`1,052,245` delayed, **`22.91%`**) fits encoders, scalers, trees, and Train-tail calibrators; **Validation (`Sep–Oct 2025`):** `1,159,898` flights (`215,110` delayed, **`18.55%`**) drives hyperparameter tuning, threshold sweep, permutation audit, and `DayofMonth` ablation; **Locked Test (`Nov–Dec 2025`):** `1,127,219` flights (`267,283` delayed, **`23.71%`**) is guarded by static `pytest` source checks (`tests/test_enhancements.py`) and unlocked **once** in `src/final_test_eval.py`.
- **Leakage Firewall & Train-Only Target Encoding:** All `13` post-departure/target columns (`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, `ArrDel15`, `Cancelled`, `CancellationCode`, `Diverted`, and all `5` delay-cause fields) plus zero-variance `Year` are stripped before feature construction. High-cardinality identifiers (`349` Train `Origin`s, `349` `Dest`s, `14` `Reporting_Airline`s, `1,611` `Airline_Origin` pairs) are compressed via **train-only Bayesian m-estimate smoothing**: `e_c = (sum_y + m * y_train_mean) / (n_c + m)` with `m = 100` and global train prior fallback `0.229129`.
- **Native Histogram GBDT Choice:** Importing `lightgbm` on macOS arm64 failed due to missing external `libomp.dylib`. Selecting **scikit-learn's native `HistGradientBoostingClassifier`** preserved `O(bins)` histogram-binning speed (Ke et al., 2017) across `4.59M` training rows with zero OS-specific shared-library fragility.

## 4. Implementation, Hyperparameter Tuning & Feature Ablation

### 4.1 Validation Tuning, Calibration & Explainability Discovery
On the initial 16-feature contract (`Train → Sep–Oct Validation`), our 4-configuration `HistGradientBoostingClassifier` grid (`class_weight="balanced"`, `early_stopping=True`, `random_state = 42`) selected **`learning_rate = 0.05`, `max_leaf_nodes = 127`, `min_samples_leaf = 200`, `max_iter = 300`** (`Val PR-AUC = 0.2830` vs. `0.2533` balanced `LogisticRegression` and `0.1855` `DummyClassifier`). Lowering the uncalibrated decision threshold from `0.5000` to the Validation F1-optimum (**`t_raw = 0.4583`**) raised Validation Recall from `57.97%` to `65.89%` (`F1 = 0.3724`). Fitting **Platt Scaling** on the chronological last `500,000` rows of Train (`2025-08-05` to `2025-08-31`) corrected balanced-weight score inflation, reducing Validation Brier Score from `0.2242` to `0.1500` (`ECE 0.2684 → 0.0459`) while strictly outperforming Isotonic Regression on PR-AUC preservation (`0.2830` vs. `0.2816`).

Crucially, 5-repeat **permutation feature importance** (`n = 100,000` Validation flights) confirmed diurnal departure phase (`crs_dep_sin`: `+0.0338`), carrier-hub congestion (`airline_origin_te`: `+0.0159`), destination congestion (`dest_te`: `+0.0129`), `DayOfWeek` (`+0.0113`), and arrival phase (`crs_arr_cos`: `+0.0113`) as top predictors—while exposing **`DayofMonth` (`-0.0103 ± 0.0006`)** as strongly negative due to memorizing non-repeating Jan–Aug storm dates (`1..31`).

![Permutation Feature Importance Exposing DayofMonth Overfitting](figures/a4_feature_importance.png)
*Figure 2: Validation 5-repeat permutation feature importance across the initial 16 features, exposing `DayofMonth` (`-0.0103`) as an intra-month overfitting artifact.*

### 4.2 Validation `DayofMonth` Ablation & Single-Command Pipeline (`run_pipeline.py`)
Before unlocking `test.parquet`, `src/ablation_dayofmonth.py` re-trained the winning HGB + Train-tail Platt calibrator without `DayofMonth`:

| Validation Ablation Variant (`Sep–Oct 2025`, `n = 1,159,898`) | Cols | Val PR-AUC | Val ROC-AUC | F1 (`t=0.50`) | Recall (`t=0.50`) | F1 (`t=0.4583`) | Recall (`t=0.4583`) | Uncal Brier | Platt Brier | Platt ECE | Fit Time |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `16_features_with_DayofMonth` (Week 2 Baseline) | `16` | `0.283014` | `0.656028` | `0.3697` | `57.97%` | `0.3724` | `65.89%` | `0.2242` | `0.1500` | `0.0459` | `71.52s` |
| **`15_features_no_DayofMonth` (Locked Winner)** | **`15`** | **`0.301565`** | **`0.672307`** | **`0.3832`** | **`60.61%`** | **`0.3818`** | **`68.73%`** | **`0.2212`** | **`0.1447`** | **`0.0280`** | **`70.29s`** |
| **Ablation Gain (`15 − 16`)** | `-1` | **`+0.018551`** | **`+0.016279`** | **`+0.0134`** | **`+2.64 pp`** | **`+0.0094`** | **`+2.85 pp`** | **`-0.0030`** | **`-0.0054`** | **`-0.0179`** | `-1.23s` |

Pruning `DayofMonth` delivered a **`+0.0186` Validation PR-AUC jump** and cut Platt ECE by **38.9%** (`0.0459 → 0.0280`). We locked the **15-feature set** (`Distance`, `Month`, `DayOfWeek`, `is_weekend`, `month_sin`, `month_cos`, `dep_hour`, `crs_dep_sin`, `crs_dep_cos`, `crs_arr_sin`, `crs_arr_cos`, `origin_te`, `dest_te`, `airline_te`, `airline_origin_te`), serialized all 5 locked models to `locked_final_models.joblib`, and unified end-to-end execution under `run_pipeline.py` (`--sample`, `--skip-preprocess`, `--run-final-test`).

## 5. Rigorous Held-Out Test Evaluation (`Nov–Dec 2025`, `n = 1,127,219`)

### 5.1 One-Time Holdout Protocol & 95% Stratified Bootstrap Results
`src/final_test_eval.py` loaded **only** the locked 15-feature models and evaluated **once** on `data/processed/test.parquet` (`1,127,219` Nov–Dec 2025 holiday/early-winter flights; `267,283` delayed / `23.7117%`). Uncertainty was quantified via **`1,000` paired stratified bootstrap resamples** (`random_state = 42`, verified to `< 1e-11` against exact `scikit-learn` scoring). Because Platt calibration `g(p)` is strictly monotonic, the locked Validation optimal boundary `t_raw = 0.4583` (`default = 0.5000`) maps identically to `t_platt = 0.1887` (`default = 0.2186`) in calibrated probability space.

| Locked Model (`Nov–Dec 2025` Held-Out Test, `n = 1,127,219`) | Test PR-AUC `[95% CI]` | Test ROC-AUC `[95% CI]` | Delayed F1 @ Opt `[95% CI]` | Delayed Recall @ Opt `[95% CI]` | Delayed F1 @ `0.50` `[95% CI]` | Test Brier Score `[95% CI]` | 10-Bin ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier (prior)` | `0.2371` `[0.2371, 0.2371]` | `0.5000` `[0.5000, 0.5000]` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `0.1810` `[0.1810, 0.1810]` | `0.0080` |
| `DummyClassifier (stratified, seed=42)` | `0.2369` `[0.2366, 0.2373]` | `0.4994` `[0.4985, 0.5004]` | `0.2323` `[0.2308, 0.2337]` | `0.2285` `[0.2268, 0.2300]` | `0.2323` `[0.2308, 0.2337]` | `0.3581` `[0.3572, 0.3588]` | `0.3581` |
| `LogisticRegression (balanced)` | `0.3004` `[0.2992, 0.3016]` | `0.5992` `[0.5980, 0.6005]` | `0.0147` `[0.0140, 0.0152]` | `0.0075` `[0.0071, 0.0078]` | `0.0047` `[0.0044, 0.0050]` | `0.1811` `[0.1809, 0.1812]` | `0.0612` |
| `Winning 15-Feat HGB (Uncalibrated)` | `0.3383` `[0.3368, 0.3397]` | `0.6374` `[0.6362, 0.6386]` | `0.4162` `[0.4152, 0.4174]` | `0.6257` `[0.6239, 0.6277]` | `0.4047` `[0.4035, 0.4061]` | `0.2248` `[0.2245, 0.2251]` | `0.2140` |
| **`Platt-Calibrated 15-Feat HGB (Final)`** | **`0.3383` `[0.3368, 0.3397]`** | **`0.6374` `[0.6362, 0.6386]`** | **`0.4162` `[0.4152, 0.4174]`** | **`0.6257` `[0.6239, 0.6277]`** | **`0.4047` `[0.4035, 0.4061]`** | **`0.1757` `[0.1755, 0.1758]`** | **`0.0459`** |

**Key Empirical & Statistical Findings (`0 / 1,000` bootstrap reversals, `p < 0.001` across all comparisons):**
- **Substantial Non-Linear Lift:** Final Platt HGB outperforms `DummyClassifier (prior)` by **`+0.1011` PR-AUC** (`95% CI [+0.0997, +0.1026]`, **`+42.7%` relative lift**) and beats balanced `LogisticRegression` by **`+0.0379` PR-AUC** (`95% CI [+0.0370, +0.0388]`) and **`+0.0381` ROC-AUC** (`95% CI [+0.0375, +0.0389]`) with strictly non-overlapping 95% confidence intervals.
- **Why Linear Thresholding Collapsed Out-of-Time:** Trained on `Month ∈ [1..8]`, linear `LogisticRegression` extrapolated a negative linear trend to `Month ∈ {11, 12}`, shifting its mean predicted probability down to `0.1823` so only `4,589` flights exceeded `0.4583` (`0.75%` Recall, `0.0147` F1). Tree-based HGB bounded out-of-range calendar splits cleanly, catching **`167,247 / 267,283` (`62.57%`)** delayed holiday flights (`Precision = 31.18%`, `F1 = 0.4162`).
- **Calibration Generalization Across Seasonal Shift:** Despite base-rate shift from Sep–Oct (`18.55%`) to Nov–Dec (`23.71%`), Platt Scaling reduced Test Brier Score by **`-0.0492`** (`95% CI [-0.0493, -0.0490]`) vs. uncalibrated HGB (`0.2248 → 0.1757`) and beat `DummyClassifier (prior)` (`0.1810`) by **`-0.0053`** (`95% CI [-0.0055, -0.0051]`).

![Held-Out Test Model Comparison with 95% CIs](figures/final_test_comparison.png)
*Figure 3: Held-out Nov–Dec 2025 comparison (`n = 1,127,219`, 1,000 bootstrap CIs) across ranking, delayed classification, and Brier calibration error.*

![Held-Out Test PR Curve and Platt Reliability Diagram](figures/final_test_calibration_pr.png)
*Figure 4: Held-out Nov–Dec 2025 Precision-Recall curve (left) and 10-bin Reliability Diagram + probability density shift (right).*

### 5.2 Assignment 3 Requirements & Success Criteria Verification

| Req ID & Criterion | Status | Held-Out Test & Repository Evidence |
| :--- | :---: | :--- |
| **REQ-1:** Official `ArrDelay >= 15` target & separate disruption tracking | **Met** | `0` `ArrDel15` mismatches across `6,879,483` flights; `102,876` Cancelled & `19,258` Diverted audited separately (`preprocess_summary.json`). |
| **REQ-2:** Zero post-departure feature leakage | **Met** | Locked 15 features contain `0` post-departure or `meta_*` columns; enforced programmatically by `49/49` `pytest` checks. |
| **REQ-3:** Chronological split & strict test-set lock | **Met** | Zero date overlap (`Jan–Aug` < `Sep–Oct` < `Nov–Dec`); static AST/source guard verified `test.parquet` untouched until `final_test_eval.py`. |
| **REQ-4:** Statistically significant PR-AUC & F1 lift over baselines | **Met** | Platt HGB `0.3383` `[0.3368, 0.3397]` PR-AUC & `0.4162` F1 strictly beat Dummy (`0.2371`) and LogReg (`0.3004`, `0.0147` F1) at `p < 0.001`. |
| **REQ-5:** Probability calibration (`Brier < Prior`) & subgroup fairness | **Partly Met** | Test Brier `0.1757 < 0.1810` Prior (`ECE = 0.0459`) **Met**; 3-tier/14-carrier/24-hour audit completed, but `-13.13 pp` regional Recall gap & NOAA weather remain open. |
| **REQ-6:** Single-command CLI reproducibility & 300 DPI visuals | **Met** | `run_pipeline.py --sample` exits `0`; pinned `random_state = 42`; `49/49` `pytest` pass; all 300 DPI figures rendered cleanly. |

**Evaluation Limitations:** (1) Metrics reflect *conditional completion risk* `P(ArrDelay >= 15 | Completed)`, excluding winter blizzard cancellations; (2) evaluating within a single calendar year (`2025`) means `Nov–Dec` holiday peaks (`Thanksgiving`, `Christmas`) were unseen during `Jan–Aug` training, slightly under-predicting mean prevalence (`0.2067` predicted vs. `0.2371` observed).

## 6. Trade-off Resolution

| Trade-off | Options Considered | Test / Validation Evidence | Final Decision | What Was Given Up | Stakeholder Conflict Handling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `DayofMonth` Feature Pruning** | `16` features vs. `15` features (drop `DayofMonth`, `-0.0103` perm. imp.) | **Val:** PR-AUC `0.2830 → 0.3016` (`+0.0186`), Platt ECE `0.0459 → 0.0280`. **Test:** `0.3383` PR-AUC. | Locked **15-feature** set on Validation prior to Test. | Memorizing fixed day-of-month calendar artifacts (e.g., Dec 24/25 without holiday flag). | Shields **Passengers & NOCs** from spurious false alarms echoing non-repeating Jan–Aug storm dates. |
| **2. Threshold: Recall vs. Precision** | Default `t_raw=0.5000` (`t_platt=0.2186`) vs. Val-Opt `0.4583` (`0.1887`) | **Test:** Recall `53.68% → 62.57%` (`+23,779` TPs), F1 `0.4047 → 0.4162`, Prec `32.48% → 31.18%`. | Primary boundary at **`t_raw=0.4583` (`t_platt=0.1887`)** + continuous `P(Delay)`. | `-1.29 pp` Precision & `+70,798` extra FPs vs. `0.5000` default. | Decoupled thresholds: **Passengers** alert at `0.19` (`62.6%` Recall); **NOC Crew Dispatch** triggers at `P >= 0.45` (`43.7%+` Prec). |
| **3. Platt Calibration vs. Raw Balanced** | Raw `class_weight="balanced"` HGB vs. 500k Train-tail **Platt Scaling** | **Test:** Brier `0.2248 → 0.1757` (`-0.0492`, `p < 0.001`), ECE `0.2140 → 0.0459`, PR-AUC unchanged (`0.3383`). | Selected **Platt-Calibrated HGB** as final model. | Raw `0.50` cutoff requires monotonic mapping (`0.5000 → 0.2186`). | Aligns ML imbalance weighting with **DOT & Passenger** need for honest empirical delay probabilities. |
| **4. GBDT Power vs. Linear Simplicity** | Balanced `LogisticRegression` vs. `HistGradientBoosting` (`127` leaves) | **Test:** PR-AUC `0.3383` vs. `0.3004` (`+0.0379`); LogReg F1 collapsed to `0.0147` vs. HGB `0.4162`. | Adopted **HGB** + permutation importance & slice tables. | Single linear log-odds weights & `2.95s` vs. `70.29s` fit time. | Delivers non-linear `dep_hour × hub` accuracy for **Airlines** while preserving global explainability for **Regulators**. |
| **5. Selection Metric: PR-AUC vs. Accuracy** | Raw Accuracy vs. **PR-AUC** primary (+ Brier, F1, Recall, ROC-AUC) | **Test:** Dummy Prior hits `76.29%` accuracy with `0%` Recall; Platt HGB hits `0.3383` PR-AUC (`+42.7%` lift). | Enforced **PR-AUC** as strict selection criterion. | High headline accuracy (`~60%` at high-recall boundary vs. `76.3%` prior). | Prevents dashboards from masking total minority-class failure behind majority on-time prevalence. |
| **6. Temporal Split vs. Random CV** | Random 5-fold CV vs. chronological `Jan–Aug` / `Sep–Oct` / `Nov–Dec` | Measured true holiday shift (`18.55% → 23.71%` delay rate; ROC-AUC `0.6723 → 0.6374`) with `0` storm leakage. | Enforced **chronological split** + static holdout guard. | Higher nominal in-sample CV scores & winter training exposure. | Protects **Airlines & Airports** from deploying models inflated by same-day storm memorization. |
| **7. Target Encoding & Hub Fairness** | One-hot (`>2,300` sparse cols) vs. Train-only m-estimate (`m=100`, `4` cols) | **Test:** Top-10 Hubs `0.3384` PR-AUC / `70.16%` Rec vs. Low-Vol `<1,000` `0.3093` PR-AUC / `57.03%` Rec (`Brier 0.1700`). | Retained **`m = 100` target encoding** + tier fairness audit. | `-13.13 pp` lower Recall at `215` thin regional stations under uniform threshold. | Keeps RAM `< 1.2 GB` while preserving regional calibration (`0.1700` Brier); recommends tier-specific regional cutoffs. |
| **8. Schedule-Only CPU vs. Weather/GPU** | Post-departure / GPU deep models vs. pre-departure BTS + native CPU HGB | **Test:** `18:00–19:00` hits `89.7%` Recall vs. `2.8%–4.0%` at `05:00–06:00`; total compute `478.83s` (`~1.995 Wh`). | Strict **pre-departure CPU HGB**; NOAA weather scoped next. | Ceiling discrimination on sudden morning storms/mechanical faults. | Ensures true pre-booking usability on standard laptops without GPU or `libomp` barriers. |

## 7. Ethical, Operational & Environmental Impact Assessment

### 7.1 Privacy & Data Protection
All `7,001,619` records are public federal regulatory filings under **14 CFR Part 234** (17 U.S.C. § 105 public domain) aggregated strictly at the flight-leg level. Zero passenger PII, PNRs, demographic fields, or crew IDs exist in the source or processed tables, yielding **zero individual re-identification risk**.

### 7.2 Bias & Subgroup Fairness (`Nov–Dec 2025` Test Audit, `n = 1,127,219`)

| Held-Out Test Subgroup Dimension | Best-Performing / High-Recall Slice | Lowest-Performing / High-Miss Slice | Observed Disparity & Operational Mitigation |
| :--- | :--- | :--- | :--- |
| **Origin Volume Tiers (`3` tiers)** | **Top-10 Hubs** (`379,925` rows): `0.3384` PR-AUC, `70.16%` Recall, `29.84%` FNR (`Brier 0.1790`) | **Low-Volume `<1,000`** (`59,528` rows, `215` airports): `0.3093` PR-AUC, `57.03%` Recall, `42.97%` FNR (`Brier 0.1700`) | `-0.0292` PR-AUC & `+13.13 pp` FNR gap from `m=100` shrinkage; mitigate via regional threshold calibration (`t_platt ≈ 0.16`). |
| **Reporting Carriers (`14` airlines)** | **`B6`** (`0.4290` PR-AUC, `71.15%` Rec, `0.5032` F1); **`F9`** (`85.57%` Rec, `72.09%` FPR) | **`MQ`** (`0.2790` PR-AUC); **`DL`** (`0.2993` PR-AUC, `57.39%` FNR); **`HA`** (`72.72%` FNR) | `0.1500` PR-AUC & `58.29 pp` FNR spread driven by historical carrier priors; pair predictions with carrier cancellation rates. |
| **Departure Hours (`0–23` hours)** | **Evening Peak `18:00–19:00`** (`124,484` rows): `0.3950–0.4001` PR-AUC, **`89.67%–89.70%` Recall**, `0.4934` F1 | **First Wave `05:00–06:00`** (`110,283` rows): `0.1500–0.1862` PR-AUC, **`2.78%–3.97%` Recall**, `96%–97%` FNR | Overnight resets clear rotational cascades; morning shocks require live NOAA METAR/TAF & maintenance feeds. |

### 7.3 Transparency, Security/Misuse Safeguards & Environmental Footprint
- **Transparency & Explainability:** Global 5-repeat permutation attributions, 10-bin reliability diagrams (Test observed delay rate rising monotonically from **`11.99%`** in `[0.0, 0.1)` to **`74.29%`** in `[0.7, 0.8)`), and explicit conditional-completion framing prevent black-box misinterpretation.
- **Security, Misuse & Unintended Consequences:** To counter (a) *schedule-padding/cancellation gaming*, carrier dashboards must co-report `Cancelled == 1` and block-time inflation; (b) *automation complacency* during sudden blizzards, UIs must mandate live FAA/NOAA checks within 24h of pushback; (c) *malformed schedule feeds*, `src/preprocess.py` enforces schema/null assertions, `2400 -> 0000` wrapping, and `0.2291` unseen-station fallback; and (d) *predatory fare surcharging*, deployment scope is restricted to operational buffering and traveler advisories.
- **Societal & Environmental Impact:** Catching `167,247` holiday delays pre-departure supports resilient passenger connections and lower tarmac fuel waste. Executed entirely on an 8-core Apple Silicon `arm64` CPU (`1,181.34 MB` peak RSS, zero GPU), the full 7M-row lifecycle—preprocessing (`51.15s`), Week 2 tuning (`188.09s`), calibration/importance (`19.72s`), `DayofMonth` ablation (`157.61s`), and 1.13M-row test inference (`2.88s`) + 1,000 bootstraps (`53.70s`)—completed in **`478.83s` (`7.98 min`)**, consuming **`~1.995 Wh` (`0.0020 kWh`)** at `15 W` SoC power (**`~0.80 gCO2e`** at `400 gCO2e/kWh`), >100× greener than GPU deep-tabular training.

## 8. Conclusion, Limitations & Future Work

Across `6,879,483` completed 2025 U.S. domestic flights, our leak-free **Platt-Calibrated 15-feature `HistGradientBoostingClassifier`** demonstrates that pre-departure schedule structure and smoothed carrier-hub congestion capture substantial, well-calibrated delay signal—achieving **`0.3383` Test PR-AUC** (`+42.7%` over chance, `+0.0379` over linear baseline), **`62.57%` Delayed Recall** (`0.4162` F1), and **`0.1757` Brier Score** (`0.0459` ECE) on `1,127,219` unseen Nov–Dec holiday flights at negligible carbon cost (`~0.80 gCO2e`). Furthermore, explainability-driven pruning of `DayofMonth` proved that removing overfit temporal features improves out-of-month generalization (`+0.0186` Val PR-AUC).

**Key Limitations & Future Roadmap:** (1) **Meteorological Enrichment:** Join hourly **NOAA ASOS/METAR** forecast wind, visibility, precipitation, and IFR ceiling at `Origin` and `Dest` (aligned via IANA UTC offsets) to close the `05:00–07:00` morning weather blind spot; (2) **Multi-Year Holiday & Congestion Features:** Incorporate 2023–2025 multi-year training with explicit federal holiday-window indicators and rolling ±60-minute scheduled bank-density counts; (3) **Joint Disruption & Regional Equity Modeling:** Extend binary `IsDelayed` into a three-class multinomial model (`On-Time`, `Delayed >= 15`, `Cancelled/Diverted`) with volume-tier-calibrated regional thresholds.

# References

1. **U.S. Department of Transportation, Bureau of Transportation Statistics (2025).** *Reporting Carrier On-Time Performance (1987–present), 14 CFR Part 234 Technical Directive & Prezipped Monthly Archives (Jan–Dec 2025).* TranStats Database. https://www.transtats.bts.gov/
2. **Friedman, J. H. (2001).** Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
3. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3146–3154.
4. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011).** Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
5. **Platt, J. C. (1999).** Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In *Advances in Large Margin Classifiers* (pp. 61–74). MIT Press.
6. **Micci-Barreca, D. (2001).** A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems. *ACM SIGKDD Explorations Newsletter*, 3(1), 27–32. https://doi.org/10.1145/507533.507538

## Appendix A: Revision & Change Log (`Assignment 3 → Assignment 4 → Final CCP`)

| Phase Transition | Key Technical & Analytical Revisions Implemented | Empirical / Engineering Impact |
| :--- | :--- | :--- |
| **Assignment 3 → Assignment 4 (Week 1 → Week 2)** | Transitioned from descriptive full-year EDA (`7,001,619` rows) to a strict forward-chaining `Jan–Aug` / `Sep–Oct` / `Nov–Dec` split (`src/preprocess.py`); formalized `REQ-1`–`REQ-6`; replaced `LightGBM` (`libomp.dylib` macOS failure) with native `HistGradientBoostingClassifier`; added Train-tail Platt calibration, 5-repeat permutation audit, and `44` automated `pytest` tests. | Achieved `0.2830` Val PR-AUC (`+52.6%` over prior), cut Val Brier `0.2242 → 0.1500`, and identified `DayofMonth` (`-0.0103`) as an intra-month overfitting risk while keeping `test.parquet` untouched. |
| **Assignment 4 → Final CCP (Week 2 → Week 3)** | Executed validation-only `DayofMonth` ablation (`src/ablation_dayofmonth.py`), pruning 16 → **15 locked features**; built single-command `run_pipeline.py`; unlocked `Nov–Dec 2025` (`1,127,219` rows) **once** with `1,000` paired stratified bootstrap CIs (`src/final_test_eval.py`); authored quantitative Trade-off Resolution & 5-pillar Impact Assessment; expanded test suite to `49/49` passing checks. | Boosted Val PR-AUC `0.2830 → 0.3016` (`+0.0186`), confirmed **`0.3383` `[0.3368, 0.3397]`** Held-Out Test PR-AUC and **`0.1757`** Test Brier (`p < 0.001`), and condensed cumulative findings into this ≤12-page main-body CCP report + 11-slide deck. |

## Appendix B: Group Contributions & AI Tool Usage Summary

| Team Member & ID | Core Technical & Analytical Ownership Across Weeks 1–3 |
| :--- | :--- |
| **Ammad Hassan Khan Baloch (`F24608018` / `f24608018-web`)** | Full-year 2025 BTS dataset acquisition & EDA notebooks; leak-free preprocessing & train-only m-estimate target encoding (`src/preprocess.py`); HGB validation tuning & threshold optimization (`src/train_evaluate.py`); validation slice diagnostics (`src/error_analysis.py`); Train-tail Platt/Isotonic calibration & permutation audit (`src/enhance_model.py`); Week 3 `DayofMonth` ablation (`src/ablation_dayofmonth.py`), single entry-point `run_pipeline.py`, one-time `1.13M`-row Nov–Dec test evaluation with 1,000 stratified bootstrap CIs (`src/final_test_eval.py`), `31` `pytest` tests in `tests/`, and report/slide compilation. |
| **Dua Wahab Khan (`F24608017` / `Dua-Codes` / `f24608017-dot`)** | Problem formulation, stakeholder/ethics conflict framework, and BTS/NOAA schema documentation; automated profiling & delay analysis CLIs (`src/data_profile.py`, `src/delay_analysis.py`, `sample_flights.csv`); shared evaluation/plotting contract (`src/metrics_utils.py`); standalone Dummy & balanced LogisticRegression baseline CLI (`src/baseline_models.py`); 18-case unit/leakage/wrap test suite (`src/test_pipeline.py`); pipeline architecture diagram (`architecture_diagram.png`), literature review, and joint trade-off/impact synthesis. |

**Statement on Student Ownership & AI Assistance:** **Ammad Hassan Khan Baloch (`F24608018`)** and **Dua Wahab Khan (`F24608017`)** performed the core data engineering, experimental design, feature-leakage prevention, statistical ablation, bootstrap evaluation, subgroup fairness auditing, and analytical interpretation across all `7.00M` flight records. AI tools (**Google Gemini** and **Google Antigravity**) were used strictly as supporting assistants for CLI `argparse` boilerplate, Matplotlib / `python-docx` / `python-pptx` layout scaffolding, and Markdown proofreading; every metric, figure, and test assertion was executed and cross-verified by the students against machine-readable JSON outputs (`docs/ai_usage_log.md`).

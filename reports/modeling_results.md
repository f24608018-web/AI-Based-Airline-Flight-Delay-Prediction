# Assignment 4 — Modeling Results & Error Analysis Report

**Project:** AI-Based Airline Flight Delay Prediction and Management System  
**Course:** Data Science (Theory) — BS Software Engineering, NUTECH Islamabad  
**Author:** Ammad Hassan Khan Baloch (F24608018)  
**Evaluation Split:** Sep–Oct 2025 Validation Set (`1,159,898` completed flights; `215,110` delayed ≥ 15 min / `18.55%`)  
**Locked Test Split:** Nov–Dec 2025 (`1,127,219` completed flights) — **strictly untouched** during training, tuning, and error analysis (`test_split_touched = false`)

---

## 1. Validation Model Comparison

All models were trained strictly on the chronological **Jan–Aug 2025 Training split** (`4,592,366` rows, `22.91%` delayed) using only the **16 leak-free pre-departure features** defined in `reports/preprocess_summary.json` (zero post-departure columns and zero `meta_*` columns) with fixed `random_state = 42`. Evaluation was performed on the **Sep–Oct 2025 Validation split** (`1,159,898` rows), using **Validation PR-AUC (Average Precision)** as the primary selection metric.

| Model / Configuration | PR-AUC | ROC-AUC | Delayed F1 | Delayed Recall | Delayed Precision | Brier Score | Threshold | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier (prior)` | `0.1855` | `0.5000` | `0.0000` | `0.0000` | `0.0000` | `0.1530` | `0.5000` | `0.13` |
| `DummyClassifier (stratified)` | `0.1856` | `0.5003` | `0.2055` | `0.2298` | `0.1859` | `0.3295` | `0.5000` | `0.10` |
| `LogisticRegression (balanced)` | `0.2533` | `0.6235` | `0.2571` | `0.2430` | `0.2729` | `0.1802` | `0.5000` | `4.15` |
| `hgb_lr0.05_leaves31_min100` (`max_iter=200`) | `0.2774` | `0.6508` | `0.3683` | `0.5981` | `0.2661` | `0.2285` | `0.5000` | `32.27` |
| `hgb_lr0.08_leaves63_min100` (`max_iter=250`) | `0.2807` | `0.6532` | `0.3666` | `0.5708` | `0.2700` | `0.2232` | `0.5000` | `38.04` |
| `hgb_lr0.10_leaves63_min50` (`max_iter=250`) | `0.2811` | `0.6552` | `0.3684` | `0.5749` | `0.2710` | `0.2236` | `0.5000` | `40.50` |
| **`hgb_lr0.05_leaves127_min200` (Winner @ default)** | **`0.2830`** | **`0.6560`** | **`0.3697`** | **`0.5797`** | **`0.2714`** | **`0.2242`** | **`0.5000`** | **`72.90`** |
| **`hgb_lr0.05_leaves127_min200` (Winner @ optimal F1)** | **`0.2830`** | **`0.6560`** | **`0.3724`** | **`0.6589`** | **`0.2596`** | **`0.2242`** | **`0.4583`** | **`72.90`** |

**Model Selection Takeaway:**  
The winning `HistGradientBoostingClassifier` (`learning_rate = 0.05`, `max_leaf_nodes = 127`, `min_samples_leaf = 200`, `max_iter = 300`, `class_weight = "balanced"`) achieves a Validation PR-AUC of **`0.2830`** — a **+0.0975 (+52.6% relative)** gain over the `DummyClassifier (prior)` baseline (`0.1855`) and a **+0.0297** gain over balanced `LogisticRegression` (`0.2533`). Higher leaf capacity (`127` leaves with `min_samples_leaf = 200`) consistently outperformed shallower trees (`31` and `63` leaves) because non-linear interactions between scheduled departure hour, carrier, and origin/destination hubs drive delay propagation.

![Precision-Recall and ROC Curves](figures/a4_pr_roc_curves.png)
*Figure 1: Validation Precision-Recall and ROC curves comparing the winning tuned `HistGradientBoostingClassifier` (PR-AUC = 0.2830, ROC-AUC = 0.6560) against balanced `LogisticRegression` (PR-AUC = 0.2533, ROC-AUC = 0.6235) and the prior baseline (0.1855).*

---

## 2. Threshold Trade-Off & Probability Calibration Analysis

### 2.1 Default (`0.5000`) vs. Optimal Validation F1 (`0.4583`) Operating Points

| Operating Point | TN | FP | FN | TP | Total | Recall | Precision | FNR | FPR | Delayed F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (`t = 0.5000`) | `610,063` | `334,725` | `90,414` | `124,696` | `1,159,898` | `57.97%` | `27.14%` | `42.03%` | `35.43%` | `0.3697` |
| Optimal Val-F1 (`t = 0.4583`) | `540,476` | `404,312` | `73,384` | `141,726` | `1,159,898` | `65.89%` | `25.96%` | `34.11%` | `42.79%` | `0.3724` |

Lowering the decision threshold from `0.5000` to `0.4583` recovers **`17,030` additional delayed flights** (reducing False Negatives from `90,414` to `73,384` and cutting FNR from `42.03%` to `34.11%`) at the cost of `69,587` additional False Positives (precision shifts modestly from `27.14%` to `25.96%`). For airline Network Operations Centers (NOCs) and proactive passenger rebooking alerts—where missing a true delay is costlier than issuing a precautionary advisory—the higher-recall `0.4583` threshold is operationally preferable.

![Confusion Matrices Comparison](figures/a4_confusion_matrices.png)
*Figure 2: Side-by-side confusion matrices for the winning HGB model at default threshold `0.5000` (left) and optimal Validation-F1 threshold `0.4583` (right) on `1,159,898` Sep–Oct 2025 flights.*

### 2.2 Why `class_weight="balanced"` Inflates Brier Score (`0.2242` vs. `0.1530` Prior)

Although the tuned HGB model ranks delayed flights substantially better than the prior baseline (PR-AUC `0.2830` vs. `0.1855`, ROC-AUC `0.6560` vs. `0.5000`), its uncalibrated **Brier Score is `0.2242`** compared to **`0.1530`** for `DummyClassifier (prior)`, with a 10-bin **Expected Calibration Error (ECE) of `0.2684`**.

This is a well-known, expected consequence of two factors:
1. **Balanced Class Weighting:** Setting `class_weight="balanced"` during training upweights the minority delayed class (~3.36× on Jan–Aug Train) so the model learns a ~50/50 effective prior. Consequently, its mean predicted probability on Validation is **`0.4538`** even though the actual Sep–Oct delay rate is **`0.1855`**.
2. **Seasonal Base-Rate Shift:** Training spans Jan–Aug 2025 (`22.91%` delayed, including summer convective storms), whereas Sep–Oct 2025 is the calmest autumn shoulder period (`18.55%` delayed).

Crucially, the reliability curve remains **strictly monotonic** across the populated probability bins (`0.0–0.9`: observed delay rate climbs smoothly from `1.66%` in bin `[0.0, 0.1)` to `37.07%` in bin `[0.8, 0.9)`), proving that the model's ranking signal is genuine and directly fixable via post-hoc **Isotonic Regression or Platt Scaling** in Week 3 without retraining the trees.

![Calibration Curve](figures/a4_calibration_curve.png)
*Figure 3: Reliability diagram (top) and predicted probability histogram (bottom) showing the systematic upward probability shift caused by `class_weight="balanced"` (mean predicted probability `0.454` vs. `0.185` observed delay rate) alongside strong monotonic rank ordering.*

---

## 3. Slice-Level Error Diagnostics (at Optimal Threshold `t = 0.4583`)

### 3.1 Diurnal Error Profile (Scheduled Departure Hours `0–23`)

| Time Window | Validation Flights | Actual Delay Rate | PR-AUC | Recall | Precision | FNR | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Early Morning (`05:00`) | `28,614` | `5.98%` | `0.0857` | `2.22%` | `13.87%` | `97.78%` | `0.88%` |
| Early Morning (`06:00`) | `78,498` | `7.22%` | `0.0994` | `3.19%` | `14.49%` | `96.81%` | `1.47%` |
| Midday (`12:00`) | `70,462` | `17.47%` | `0.2160` | `52.98%` | `20.65%` | `47.02%` | `43.11%` |
| Afternoon Peak (`16:00`) | `67,121` | `25.87%` | `0.3129` | `87.32%` | `28.08%` | `12.68%` | `78.07%` |
| **Evening Peak (`19:00`)** | **`62,883`** | **`28.10%`** | **`0.3334`** | **`90.33%`** | **`30.09%`** | **`9.67%`** | **`82.01%`** |
| Late Night (`23:00`) | `8,266` | `13.48%` | `0.1574` | `40.48%` | `15.96%` | `59.52%` | `33.21%` |

- **Morning Blind Spot (`05:00–07:00`):** First-wave aircraft sit overnight at the gate, so delay rates are very low (`5.98%–9.92%`). Because a single global threshold (`0.4583`) sits far above morning risk scores, Recall drops to `2.2%–8.1%` (FNR `91.9%–97.8%`). Morning delays are typically sudden mechanical, crew, or localized fog/weather events invisible to schedule-only features.
- **Evening Propagation Capture (`17:00–20:00`):** As rotational delays cascade through the day, actual delay rates peak at `28.10%` (`19:00`). Here the model excels, reaching **`90.33%` Recall**, **`30.09%` Precision**, **`0.3334` PR-AUC**, and **`0.4515` F1**—at the expense of high FPR (`78%–82%`) on calm evenings when flights clear on schedule.

### 3.2 Airline Slice Diagnostics (All 14 Reporting Carriers)

| Airline | Flights | Actual Delay Rate | PR-AUC | Recall | Precision | FNR | FPR | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B6` (JetBlue) | `34,223` | `23.27%` | `0.3399` | `75.06%` | `30.94%` | `24.94%` | `50.82%` | `0.4382` |
| `WN` (Southwest) | `230,981` | `19.97%` | `0.3277` | `69.29%` | `30.82%` | `30.71%` | `38.82%` | `0.4266` |
| `AA` (American) | `160,882` | `22.14%` | `0.3172` | `79.29%` | `27.28%` | `20.71%` | `60.12%` | `0.4059` |
| `G4` (Allegiant) | `17,352` | `20.08%` | `0.3121` | `77.04%` | `26.76%` | `22.96%` | `53.00%` | `0.3972` |
| `YX` (Republic) | `57,636` | `20.38%` | `0.2820` | `47.21%` | `29.50%` | `52.79%` | `28.88%` | `0.3631` |
| `UA` (United) | `138,353` | `18.33%` | `0.2783` | `67.73%` | `25.52%` | `32.27%` | `44.36%` | `0.3708` |
| `F9` (Frontier) | `31,658` | `21.38%` | `0.2757` | `85.48%` | `24.46%` | `14.52%` | `71.78%` | `0.3804` |
| `OH` (PSA) | `39,320` | `17.70%` | `0.2594` | `75.61%` | `22.13%` | `24.39%` | `57.21%` | `0.3424` |
| `NK` (Spirit) | `28,842` | `17.63%` | `0.2559` | `63.64%` | `24.14%` | `36.36%` | `42.80%` | `0.3501` |
| `HA` (Hawaiian) | `12,974` | `15.00%` | `0.2523` | `33.40%` | `29.91%` | `66.60%` | `13.81%` | `0.3156` |
| `OO` (SkyWest) | `140,630` | `16.28%` | `0.2478` | `58.45%` | `23.03%` | `41.55%` | `37.98%` | `0.3304` |
| `MQ` (Envoy) | `52,083` | `17.22%` | `0.2323` | `61.22%` | `22.27%` | `38.78%` | `44.46%` | `0.3266` |
| `AS` (Alaska) | `40,724` | `18.13%` | `0.2294` | `70.22%` | `21.32%` | `29.78%` | `57.39%` | `0.3270` |
| `DL` (Delta) | `174,240` | `14.23%` | `0.2059` | `44.93%` | `20.93%` | `55.07%` | `28.17%` | `0.2856` |

- **Strongest Carrier Signal:** `B6` (`0.3399` PR-AUC, `0.4382` F1) and `WN` (`0.3277` PR-AUC, `0.4266` F1) show the highest predictability because `B6` is heavily concentrated in congested Northeast corridors and `WN` operates tight point-to-point aircraft rotations that amplify evening delay propagation.
- **High-FNR Carriers:** `HA` (`66.6%` FNR) and `DL` (`55.1%` FNR, lowest actual delay rate `14.23%`) experience higher miss rates under a single global threshold because their baseline operational reliability keeps predicted risk below `0.4583`. Conversely, `F9` hits `85.5%` Recall but `71.8%` FPR due to its high historical Jan–Aug delay rate (`airline_te`).

![Slice Diagnostics by Hour and Airline](figures/a4_error_by_hour_airline.png)
*Figure 4: Validation slice diagnostics at `t = 0.4583` across (a) scheduled departure hours `0–23` and (b) all 14 reporting carriers comparing PR-AUC against False Negative Rate (FNR).*

### 3.3 Origin Airport Volume-Tier Comparison

| Origin Volume Tier | Airports | Flights | Actual Delay Rate | PR-AUC | Recall | Precision | FNR | FPR | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-10 Hubs** (`ATL, CLT, DEN, DFW, LAS, LAX, ORD, PHX, SEA, SFO`) | `10` | `394,036` | `19.68%` | `0.2870` | `70.48%` | `25.52%` | `29.52%` | `50.39%` | `0.3748` |
| **Mid-Volume Airports (`>= 1,000`)** | `119` | `703,999` | `18.10%` | `0.2834` | `63.40%` | `26.51%` | `36.60%` | `38.83%` | `0.3739` |
| **Low-Volume Airports (`< 1,000`)** | `217` | `61,863` | `16.42%` | `0.2546` | `62.04%` | `23.12%` | `37.96%` | `40.53%` | `0.3369` |

Low-volume regional airports (`217` airports representing `5.33%` of validation volume) exhibit a **-0.0324 PR-AUC drop** (`0.2546` vs. `0.2870` at Top-10 hubs) and an **8.4-point higher FNR** (`37.96%` vs. `29.52%`). Although m-estimate smoothing (`m = 100`) prevented overfitting on sparse stations, small regional stations inherently shrink toward the global mean and have thinner historical carrier-origin interaction samples.

---

## 4. Concrete Failure Examples & Root-Cause Analysis

### Top 5 High-Confidence False Negatives (Actual Delayed, Lowest Predicted Risk)

| Flight Date | Airline | Origin → Dest | Dep Hour | Predicted Prob (`y_prob_hgb`) | Operational Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `2025-09-26` | `WN` | `HNL → OGG` | `05:00` | `0.0600` | First-wave inter-island Hawaii flight |
| `2025-09-06` | `WN` | `HNL → ITO` | `06:00` | `0.0613` | First-wave inter-island Hawaii flight |
| `2025-09-15` | `WN` | `LIH → HNL` | `06:00` | `0.0620` | First-wave inter-island Hawaii flight |
| `2025-09-24` | `WN` | `OGG → HNL` | `06:00` | `0.0640` | First-wave inter-island Hawaii flight |
| `2025-10-29` | `HA` | `HNL → LIH` | `05:00` | `0.0728` | First-wave inter-island Hawaii flight |

### Top 5 High-Confidence False Positives (Actual On-Time, Highest Predicted Risk)

| Flight Date | Airline | Origin → Dest | Dep Hour | Predicted Prob (`y_prob_hgb`) | Operational Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `2025-09-14` | `UA` | `MCO → EWR` | `17:00` | `0.9148` | Evening hub arrival into Newark (`EWR`) |
| `2025-09-14` | `UA` | `ORD → EWR` | `18:00` | `0.9092` | Evening hub arrival into Newark (`EWR`) |
| `2025-10-16` | `UA` | `MCO → EWR` | `17:00` | `0.9067` | Evening hub arrival into Newark (`EWR`) |
| `2025-09-14` | `UA` | `MCO → EWR` | `20:00` | `0.9055` | Evening hub arrival into Newark (`EWR`) |
| `2025-10-02` | `UA` | `MCO → EWR` | `17:00` | `0.9046` | Evening hub arrival into Newark (`EWR`) |

**Why Schedule-Only Pre-Departure Features Hit a Ceiling:**  
Every high-confidence False Negative is a 05:00–06:00 Hawaii inter-island departure (historically among the most punctual flights in the U.S.), while every high-confidence False Positive is a 17:00–20:00 `UA` flight into `EWR` (historically plagued by summer convective weather and NYC airspace congestion). Without **day-of-operation weather** (precipitation, wind gusts, visibility, convective storms) and **real-time upstream aircraft/NAS congestion**, a schedule-only model cannot distinguish a clear autumn evening at `EWR` from a stormy summer evening, nor can it foresee an isolated 05:00 mechanical or crew disruption.

---

## 5. Tie-Back to Week 1 EDA Hypotheses & Week 3 Roadmap

1. **Week 1 Hypothesis Validation:**
   - *Diurnal Propagation (H1):* Confirmed — scheduled departure hour (`CRSDepTime` cyclical features + `dep_hour`) is the single strongest driver separating 05:00 (`5.98%` delayed) from 19:00 (`28.10%` delayed), enabling `90.3%` evening recall.
   - *Carrier & Hub Heterogeneity (H2/H3):* Confirmed — smoothed target encodings (`origin_te`, `dest_te`, `airline_te`, `airline_origin_te`) lifted tuned HGB PR-AUC to `0.2830` (+52.6% over prior), with Top-10 hubs achieving the highest slice PR-AUC (`0.2870`).
   - *Seasonal Shift (H4):* Confirmed — training on Jan–Aug (`22.91%` delayed) and validating on Sep–Oct (`18.55%` delayed) introduced a measurable base-rate shift reflected in the calibration gap.
2. **Concrete Week 3 Improvements (Before Unlocking Nov–Dec 2025 Test Split):**
   - **Post-Hoc Probability Calibration:** Fit Isotonic Regression / Platt Scaling (`CalibratedClassifierCV(cv="prefit")`) on a held-out calibration slice of Validation to align predicted probabilities with true delay rates and reduce Brier Score below the `0.1530` prior baseline.
   - **NOAA Climate Data Online (CDO) Weather Join:** Merge origin and destination daily/hourly weather (precipitation, wind speed, visibility, thunderstorm flags) to resolve the clear-evening `EWR` False Positives and sudden-weather False Negatives.
   - **Schedule Congestion Features:** Engineer leak-free pre-departure traffic density features (e.g., number of scheduled departures/arrivals at `Origin` and `Dest` within ±1 hour of `CRSDepTime`/`CRSArrTime`).
   - **Final Holdout Evaluation:** Run one final, single-shot evaluation of the calibrated Week 3 model on the locked **Nov–Dec 2025 Test split** (`1,127,219` rows).

---

## 6. Post-Hoc Probability Calibration Results

To correct the systematic upward probability shift introduced by `class_weight="balanced"` without leaking validation labels, both **Platt Scaling (`sigmoid`)** and **Isotonic Regression** were fit strictly on a chronological **500,000-row internal calibration holdout** from the tail of `train.parquet` (`2025-08-05` to `2025-08-31`, `21.65%` delayed) and evaluated on the full **Sep–Oct 2025 Validation set** (`1,159,898` rows, `18.55%` delayed).

| Calibration Method | Brier Score | ECE (10 Bins) | PR-AUC | ROC-AUC | Mean Pred Prob | Actual Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier (prior)` (Reference) | `0.1530` | `0.0437` | `0.1855` | `0.5000` | `0.2291` | `0.1855` |
| Uncalibrated HGB (`class_weight="balanced"`) | `0.2242` | `0.2684` | `0.2830` | `0.6560` | `0.4538` | `0.1855` |
| **Platt Scaling (`sigmoid`, Train-tail fit)** | **`0.1500`** | **`0.0459`** | **`0.2830`** | **`0.6560`** | **`0.2220`** | `0.1855` |
| **Isotonic Regression (Train-tail fit)** | **`0.1505`** | **`0.0428`** | `0.2816` | `0.6560` | **`0.2212`** | `0.1855` |

- **Key Result:** Both calibrators reduce Validation **Brier Score below the `0.1530` prior baseline** (`0.1500` for Platt, `0.1505` for Isotonic) and slash **ECE by 82.9%–84.0%** (from `0.2684` down to `0.0459` / `0.0428`).
- **Platt vs. Isotonic Choice:** **Platt Scaling** is preferred for downstream operational use because it achieves the lowest Brier Score (`0.1500`) while strictly preserving HGB's exact ranking (`PR-AUC = 0.2830`, `ROC-AUC = 0.6560`), whereas Isotonic Regression introduces minor step-function ties (`PR-AUC = 0.2816`). The residual ~3.6-point gap between calibrated mean probability (`0.222`) and actual Sep–Oct delay rate (`0.1855`) reflects the real late-summer (`21.65%`) to autumn (`18.55%`) seasonal base-rate shift.

![Calibration Comparison](figures/a4_calibration_comparison.png)
*Figure 5: Reliability diagram (top) and probability density comparison (bottom) on Sep–Oct 2025 Validation showing Platt Scaling (`Brier = 0.1500`) and Isotonic Regression (`ECE = 0.0428`) aligning closely with the diagonal compared to uncalibrated balanced HGB (`Brier = 0.2242`).*

---

## 7. Feature Importance & Model Interpretability

To audit which pre-departure signals actually drive ranking performance on unseen autumn flights, **5-repeat permutation feature importance** (`scoring="average_precision"`, `random_state=42`) was computed on a deterministic `100,000`-row sample of `val.parquet` across all 16 leak-free features.

| Rank | Feature | Mean PR-AUC Drop | Std Dev | Interpretation |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `crs_dep_sin` | `+0.0338` | `±0.0010` | Dominant diurnal propagation signal (morning vs. evening delay wave) |
| 2 | `airline_origin_te` | `+0.0159` | `±0.0009` | Carrier-specific hub congestion & operational reliability |
| 3 | `dest_te` | `+0.0129` | `±0.0005` | Destination airport arrival congestion (e.g., `EWR`, `ORD`, `ATL`) |
| 4 | `DayOfWeek` | `+0.0113` | `±0.0005` | Weekly business/leisure travel demand cycle |
| 5 | `crs_arr_cos` | `+0.0113` | `±0.0007` | Scheduled arrival bank timing & evening airspace saturation |
| 6 | `airline_te` | `+0.0085` | `±0.0004` | Carrier-level baseline on-time performance |
| 7 | `crs_arr_sin` | `+0.0064` | `±0.0003` | Complementary cyclical arrival-time component |
| 8 | `Distance` | `+0.0025` | `±0.0003` | Route length & schedule padding buffer |

- **Actionable Pruning Finding:** `DayofMonth` exhibits a **negative** permutation importance (`-0.0103 ± 0.0006`) on Sep–Oct Validation, indicating that tree splits on calendar day-of-month overfit specific Jan–Aug storm/holiday dates that do not recur on the same day numbers in autumn. Meanwhile, `Month` (`0.0000`), `month_sin` (`0.0000`), and `is_weekend` (`0.0000`, subsumed by `DayOfWeek`) contribute zero validation gain. Dropping `DayofMonth` and redundant calendar flags is a concrete, evidence-backed feature-pruning step for Week 3.

![Permutation Feature Importance](figures/a4_feature_importance.png)
*Figure 6: 5-repeat permutation feature importance (mean decrease in Validation PR-AUC with ±1 std error bars) across all 16 leak-free pre-departure features on `n = 100,000` Sep–Oct 2025 flights.*

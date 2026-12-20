# Solution Design & Modular Architecture (Assignment 4)

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 4 — Task 2 (Modular Decomposition & System Design)  
**Author:** Dua Wahab Khan (F24608017 / Dua-Codes / f24608017-dot)  
**Integration & Pipeline Partner:** Ammad Hassan Khan Baloch (F24608018 / f24608018-web)  
**Project Contract:** Target `IsDelayed = (ArrDelay >= 15)` | Train `Jan–Aug 2025` / Val `Sep–Oct 2025` / Test `Nov–Dec 2025` (Locked) | `random_state = 42`

---

## 1. End-to-End Pipeline Architecture

![Assignment 4 Pipeline Architecture](figures/architecture_diagram.png)

The Assignment 4 modeling system is structured as a five-stage, leakage-free tabular classification pipeline designed to operate cleanly across both offline synthetic fixtures (`data/sample/sample_flights.csv`) and full multi-month 2025 U.S. BTS On-Time Performance archives (`data/raw/`). Every transformation that learns statistics from data—feature scaling (`StandardScaler`), smoothed target encoding (`origin_te`, `dest_te`, `airline_te`, `airline_origin_te`), model fitting, and probability calibration—is fit strictly on the **Train (`Jan–Aug 2025`)** partition and applied transform-only to **Validation (`Sep–Oct 2025`)**. The **Test (`Nov–Dec 2025`)** partition remains locked and untouched throughout Assignment 4 development.

---

## 2. Modular Decomposition

Each component in the codebase and notebook workflow owns a single, auditable responsibility with explicit input/output contracts and failure guards.

| Module / Component | Owner | Single Responsibility | Inputs | Outputs | Built-In Failure Guards |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`src/metrics_utils.py`** | Dua Wahab Khan (`F24608017`) | Canonical project contract constants (`TARGET_COLUMN`, `DELAY_THRESHOLD_MINUTES`, `RANDOM_STATE`, `FEATURE_COLUMNS`), classification metrics, threshold sweeps, 300 DPI headless plots, and slice error analysis | `y_true`, `y_prob`, optional `df`, `slice_col`, `threshold`, `save_path` | Metric dicts (`pr_auc`, `roc_auc`, `brier_score`, `precision_delayed`, `recall_delayed`, `f1_delayed`), threshold sweep DataFrame, slice DataFrame, 300 DPI PNGs | Validates non-empty equal-length arrays and `threshold in [0, 1]`; returns `np.nan` safely on single-class `roc_auc`/`pr_auc`; `zero_division=0` on precision/recall/F1; wraps `2400 -> 0000` in `dep_hour` slicing; `Agg` backend prevents GUI blocking |
| **`src/baseline_models.py`** | Dua Wahab Khan (`F24608017`) | Deterministic CLI runner training and evaluating `dummy_prior`, `dummy_stratified`, and `logreg_balanced` (`StandardScaler` + `LogisticRegression(class_weight="balanced")`) | Preprocessed `--train-path` / `--val-path` CSV/Parquet, or `--sample` offline mode (`data/sample/sample_flights.csv`) | `baseline_metrics.json`, `baseline_metrics.csv`, `logreg_threshold_sweep.csv`, optional confusion matrix & PR/ROC PNGs | Enforces presence of `IsDelayed` and all 16 `FEATURE_COLUMNS`; fits scaler & target encoders strictly on train rows; validates both target classes exist in sample chronological split; sanitizes `NaN`/NumPy scalars before JSON serialization |
| **`src/test_pipeline.py`** | Dua Wahab Khan (`F24608017`) | Automated `pytest` quality gate verifying zero post-departure leakage, `ArrDelay >= 15` boundary logic, `2400 -> 0000` wrap equivalence, and `metrics_utils.py` correctness | Local `src/` modules and synthetic/sample fixtures (`tmp_path` for PNGs) | Pass/fail test report (`18/18` passing checks) | Fails build immediately if any forbidden post-departure column enters `FEATURE_COLUMNS`, if `14.99`/`15.0` misclassifies, if hour `24` appears, or if confusion counts fail `tp + fp + tn + fn == n` |
| **Preprocessing & Feature Pipeline (`src/preprocess.py`)** | Ammad Hassan Khan Baloch (`F24608018`) | Load multi-month 2025 BTS CSVs, filter `Cancelled == 1` / `Diverted == 1` (null `ArrDelay`), apply strict temporal split (`Jan–Aug` / `Sep–Oct` / `Nov–Dec`), and export train-only encoded 16-feature splits | Raw 2025 BTS monthly CSVs (`data/raw/`) | Clean train/val/test feature tables containing `IsDelayed` + exact 16 `FEATURE_COLUMNS` | Excludes post-departure columns before feature export; computes target encodings strictly on `Jan–Aug 2025` with smoothing fallback to train global prior for unseen categories |
| **Primary Tree Model Tuning (`src/train_evaluate.py`)** | Ammad Hassan Khan Baloch (`F24608018`) | Train and tune scikit-learn's native `HistGradientBoostingClassifier` (`random_state=42`) on Train (`Jan–Aug`) and select hyperparameters on Val (`Sep–Oct`) | Preprocessed Train & Val 16-feature tables | Tuned HGB model artifact + validation PR-AUC / ROC-AUC / Brier comparison vs. baselines | Dependency-free native scikit-learn implementation avoids macOS `lightgbm` `libomp.dylib` import failure; evaluates on temporal validation rather than random CV |
| **Platt / Isotonic Calibration & Explainability (`src/enhance_model.py`)** | Ammad Hassan Khan Baloch (`F24608018`) | Calibrate raw model scores into well-calibrated delay probabilities `P(IsDelayed = 1)` (Train-tail fit) and quantify global feature contributions via validation permutation importance | Uncalibrated model probabilities, Train-tail calibration holdout & Val (`Sep–Oct`) | Calibrated probability estimators (`calibrators.joblib`), reliability curves, and 5-repeat permutation importance | Fits calibrator strictly on Train-tail without touching the locked `Nov–Dec 2025` test set; tracks Brier score & ECE before and after calibration |
| **Error Analysis & Slice Diagnostics (`src/error_analysis.py`)** | Ammad Hassan Khan Baloch (`F24608018`) | Diagnose subgroup failures across all 14 airlines, 24 departure hours, and 3 origin volume tiers, plus concrete high-confidence FN/FP root causes | Tuned model predictions + Val (`Sep–Oct`) slice metadata | Confusion matrices (`0.5000` vs. `0.4583`), subgroup error tables (`error_analysis_summary.json`), and 4 diagnostic 300 DPI visuals | Enforces row conservation (`1,159,898`) across all confusion matrices and slices; preserves per-slice sample sizes (`n_samples`) to flag low-support stations |

---

## 3. Exact 16-Feature Contract

All models in Assignment 4 consume **strictly the following 16 pre-departure features**, enforced programmatically by `FEATURE_COLUMNS` in `src/metrics_utils.py` and verified by `src/test_pipeline.py`.

| # | Feature Name | Feature Group | Derivation & Encoding Rule | Leakage Safety |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `Distance` | Numeric | Great-circle stage length in statute miles between `Origin` and `Dest` | Safe (schedule metadata) |
| 2 | `Month` | Calendar | Calendar month integer (`1`–`12`) from `FlightDate` | Safe (schedule metadata) |
| 3 | `DayofMonth` | Calendar | Day of calendar month (`1`–`31`) from `FlightDate` | Safe (schedule metadata) |
| 4 | `DayOfWeek` | Calendar | Day of week (`1` = Monday … `7` = Sunday) | Safe (schedule metadata) |
| 5 | `is_weekend` | Calendar | Binary flag: `1` if `DayOfWeek in {6, 7}`, else `0` | Safe (schedule metadata) |
| 6 | `month_sin` | Cyclical Time | $\sin(2\pi \cdot \text{Month} / 12)$ capturing annual periodicity | Safe (schedule metadata) |
| 7 | `month_cos` | Cyclical Time | $\cos(2\pi \cdot \text{Month} / 12)$ pairing with `month_sin` | Safe (schedule metadata) |
| 8 | `dep_hour` | Cyclical / Diurnal | Scheduled local departure hour `0`–`23`: `(CRSDepTime // 100) % 24` (**`2400 -> 0000` wrap**) | Safe (scheduled CRS time) |
| 9 | `crs_dep_sin` | Cyclical Time | $\sin(2\pi \cdot \text{dep\_minutes} / 1440)$ with `2400 -> 0000` wrap | Safe (scheduled CRS time) |
| 10 | `crs_dep_cos` | Cyclical Time | $\cos(2\pi \cdot \text{dep\_minutes} / 1440)$ with `2400 -> 0000` wrap | Safe (scheduled CRS time) |
| 11 | `crs_arr_sin` | Cyclical Time | $\sin(2\pi \cdot \text{arr\_minutes} / 1440)$ from `CRSArrTime` with `2400 -> 0000` wrap | Safe (scheduled CRS time) |
| 12 | `crs_arr_cos` | Cyclical Time | $\cos(2\pi \cdot \text{arr\_minutes} / 1440)$ from `CRSArrTime` with `2400 -> 0000` wrap | Safe (scheduled CRS time) |
| 13 | `origin_te` | Target Encoding | Train-only smoothed empirical delay rate by `Origin` airport | Safe (fit on Train only) |
| 14 | `dest_te` | Target Encoding | Train-only smoothed empirical delay rate by `Dest` airport | Safe (fit on Train only) |
| 15 | `airline_te` | Target Encoding | Train-only smoothed empirical delay rate by `Reporting_Airline` | Safe (fit on Train only) |
| 16 | `airline_origin_te` | Target Encoding | Train-only smoothed empirical delay rate by `Reporting_Airline + "_" + Origin` hub interaction | Safe (fit on Train only) |

### Explicit `2400 -> 0000` Time Wrap Rule
BTS `CRSDepTime` and `CRSArrTime` fields occasionally encode midnight as `2400` rather than `0000`. Without wrapping, integer division (`2400 // 100`) produces an invalid hour `24` and creates a discontinuity between `23:59` and `00:00`. The pipeline normalizes all hours via `(HHMM // 100) % 24` and converts minutes modulo `1440`, guaranteeing that `2400` maps identically to `0000` in `dep_hour` and in `(sin, cos)` coordinates (verified to `atol=1e-12` in `src/test_pipeline.py`).

### Excluded Post-Departure Leakage Columns
The following variables are strictly forbidden from entering `FEATURE_COLUMNS` because they are realized at or after departure/arrival: `ArrDelay`, `ArrDelayMinutes`, `ArrDel15`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `ActualElapsedTime`, `AirTime`, `TaxiOut`, `TaxiIn`, `WheelsOff`, `WheelsOn`, `ArrTime`, `DepTime`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`, and `IsDelayed`.

---

## 4. Strict Temporal Validation Contract

| Partition | Date Range | Role | Access Policy |
| :--- | :--- | :--- | :--- |
| **Train** | `Jan 2025 – Aug 2025` | Fit scalers, smoothed target encoders, and all candidate models | Read/Fit |
| **Validation** | `Sep 2025 – Oct 2025` | Baseline comparison, hyperparameter tuning, threshold sweep, Platt calibration, slice error analysis, and permutation importance | Transform/Evaluate Only |
| **Test** | `Nov 2025 – Dec 2025` | Final unbiased generalization benchmark (post-Assignment 4 / final evaluation) | **LOCKED / UNTOUCHED** |

### Why Random k-Fold Splitting Is Avoided
Flight delays exhibit strong **temporal autocorrelation** (multi-day storm systems, holiday surges, and intraday rotational cascades where one delayed aircraft delays subsequent legs on the same date). Random k-fold splitting places flights from the exact same storm day and airport bank into both train and validation folds, allowing models—and especially target-encoded features—to memorize same-day operational shocks and artificially inflate validation PR-AUC/ROC-AUC. A forward-chaining chronological split (`Jan–Aug` → `Sep–Oct` → `Nov–Dec`) mirrors real production forecasting, where historical months must predict unseen future schedules.

---

## 5. Reproducibility & Quality Gates

1. **Deterministic Seed:** Every stochastic estimator (`DummyClassifier`, `LogisticRegression`, `HistGradientBoostingClassifier`, permutation importance) is pinned to `RANDOM_STATE = 42`.
2. **Train-Only State Fitting:** `StandardScaler` is encapsulated inside a scikit-learn `Pipeline` (`src/baseline_models.py`), and smoothed target encoders (`_smoothed_target_encode`) compute counts/sums solely on training indices with fallback to the training global prior for unseen validation categories.
3. **CLI Reproducibility:** Both `src/baseline_models.py` and Assignment 3 CLI tools accept explicit `--train-path`, `--val-path`, `--sample`, `--threshold`, and `--out-dir` flags, exporting structured JSON/CSV artifacts alongside headless 300 DPI PNGs.
4. **Automated Unit Test Gate (`pytest src/test_pipeline.py -v`):** 18 automated unit tests enforce the exact 16-feature contract, zero post-departure leakage, exact `ArrDelay >= 15` boundary classification, `2400 -> 0000` wrap equivalence, single-class metric safety, confusion-matrix count conservation, slice error totals, and valid PNG export.

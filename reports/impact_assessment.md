# Ethical, Operational & Environmental Impact Assessment (Final CCP — Task 4)

**Project:** AI-Based Airline Flight Delay Prediction and Management System  
**Course:** Data Science (Theory) — BS Software Engineering, NUTECH Islamabad (Fall 2026)  
**Authors:** Ammad Hassan Khan Baloch (`F24608018`) & Dua Wahab Khan (`F24608017`)  
**Empirical Basis:** Full-Year 2025 U.S. BTS Audit (`7,001,619` raw records) & Held-Out Nov–Dec 2025 Test Evaluation (`1,127,219` flights, `reports/final_test_results.json`)

---

## 1. Privacy & Data Protection

- **Public Federal Regulatory Provenance:** All `7,001,619` raw records (`6,879,483` deduplicated completed flights across `14` reporting carriers and `352` U.S. airports) originate exclusively from the U.S. Department of Transportation (DOT) **Bureau of Transportation Statistics (BTS)** *Reporting Carrier On-Time Performance* archive mandated under **14 CFR Part 234**.
- **Zero Personal Identifiable Information (PII):** The dataset operates strictly at the **scheduled commercial flight-leg level** (`FlightDate`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `Distance`, `ArrDelay`). It contains **zero** passenger names, Passenger Name Records (PNRs), ticket prices, loyalty numbers, demographic attributes, or cockpit/cabin crew identifiers.
- **Re-Identification & Licensing Assessment:** Because commercial domestic flights carry dozens to hundreds of travelers and crew pairings are completely absent from public BTS extracts, individual passenger or employee re-identification risk is **effectively zero**. Under 17 U.S.C. § 105, federal U.S. government data releases reside in the **public domain**, permitting reproducible academic and civic research without privacy-consent violations. Raw multi-gigabyte CSVs and derived Parquet artifacts remain excluded from Git via `.gitignore` (`data/raw/*.csv`, `*.parquet`, `*.joblib`) solely for repository storage hygiene rather than confidentiality.

---

## 2. Bias & Fairness Audit (Verified Held-Out Nov–Dec 2025 Test Slices)

Even without human demographic features, operational machine learning models can exhibit **geographic, market-tier, carrier, and temporal biases** that inequitably affect regional communities and competing airlines. We audited our final selected model (**Platt-Calibrated 15-feature `HistGradientBoostingClassifier`** at locked optimal boundary `t_platt = 0.1887` / `t_raw = 0.4583`) across all **`1,127,219`** Nov–Dec 2025 test flights (`23.71%` delayed).

### 2.1 Geographic & Airport Volume-Tier Disparities

| Origin Volume Tier (`Nov–Dec 2025` Test) | Airports | Flights | Actual Delay Rate | PR-AUC | ROC-AUC | Brier Score | Delayed Recall | FNR (Miss Rate) | FPR | Delayed F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-10 Hubs** (`ATL, CLT, DEN, DFW, LAS, LAX, MCO, ORD, PHX, SEA`) | `10` | `379,925` | `24.24%` | `0.3384` | `0.6251` | `0.1790` | **`70.16%`** | **`29.84%`** | `52.86%` | `0.4184` |
| **Mid-Volume Airports (`>= 1,000` flights)** | `118` | `687,766` | `23.55%` | **`0.3434`** | **`0.6476`** | `0.1743` | `58.71%` | `41.29%` | `37.69%` | `0.4178` |
| **Low-Volume Regional Airports (`< 1,000` flights)** | `215` | `59,528` | `22.15%` | `0.3093` | `0.6180` | **`0.1700`** | `57.03%` | `42.97%` | `40.53%` | `0.3809` |
| **Disparity (`Low-Volume − Top-10 Hubs`)** | — | — | `-2.09 pp` | **`-0.0292`** | `-0.0071` | `-0.0090` | **`-13.13 pp`** | **`+13.13 pp`** | `-12.33 pp` | `-0.0376` |

- **Empirical Finding:** Passengers departing from `215` small regional airports (`5.28%` of national traffic) experience a **`-0.0292` lower PR-AUC** and a **`+13.13 percentage-point` higher False Negative Rate** (`42.97%` missed delays vs. `29.84%` at Top-10 Hubs). Because Bayesian target smoothing (`m = 100`) shrinks sparse regional station counts toward the `22.91%` training mean, fewer regional flights cross a uniform global threshold—even though **probability calibration is slightly better** at Low-Volume stations (`Brier = 0.1700` vs. `0.1790`).
- **Fairness Mitigation:** Deploy **tier-calibrated decision thresholds** for regional passenger alerts and enrich regional stations with local NOAA ASOS weather rather than relying solely on historical station volume.

### 2.2 Carrier-Level & Diurnal Subgroup Disparities
- **Across All 14 Reporting Carriers (`1,127,219` rows conserved):** Held-out PR-AUC spans **`0.1500`**—from **`0.2790`** (`MQ` Envoy, `20.74%` delayed), **`0.2972`** (`OO` SkyWest), and **`0.2993`** (`DL` Delta, `21.55%` delayed) up to **`0.4127`** (`OH` PSA), **`0.4167`** (`G4` Allegiant), and **`0.4290`** (`B6` JetBlue, `30.64%` delayed). Under a single global threshold, high-frequency point-to-point/ULCC carriers with higher historical train delay priors (`F9` Frontier: `85.57%` Recall, `72.09%` FPR; `AA` American: `78.12%` Recall, `59.70%` FPR) receive aggressive positive flagging, whereas historically punctual carriers (`DL`: `42.61%` Recall / `57.39%` FNR; `HA` Hawaiian: `27.28%` Recall / `72.72%` FNR) experience higher miss rates when sudden winter disruptions strike.
- **Diurnal Blind Spot (`0–23` Hours, `1,127,219` rows conserved):** Early-morning departures (`05:00`: `10.18%` delayed, `2.78%` Recall, `97.22%` FNR; `06:00`: `12.72%` delayed, `3.97%` Recall) rarely cross `t_platt = 0.1887` because overnight aircraft rest resets rotational propagation. Conversely, peak evening banks (`18:00–20:00`: `31.80%–32.44%` delayed) achieve **`89.01%–89.70%` Recall** and **`0.4909–0.4934` F1**, at the cost of `80.9%–83.4%` FPR on clear winter evenings.
- **Cancellation & Diversion Exclusion Bias:** Excluding `102,876` cancelled (`61.6%` weather-coded `CancellationCode == 'B'`) and `19,258` diverted flights is mathematically required for `ArrDelay >= 15`, but creates survivorship bias during winter blizzards. Every operational report must pair $\hat{p}$ with carrier/airport cancellation rates.

---

## 3. Transparency & Explainability

- **Global Feature Attribution (Permutation Importance):** Although `HistGradientBoostingClassifier` is a 300-tree ensemble, we audited global feature reliance via 5-repeat permutation importance (`n = 100,000` validation flights, `reports/enhancements_summary.json`). Top drivers map directly to domain physics:
  1. **Diurnal Schedule Phase (`crs_dep_sin`: `+0.0338`, `crs_arr_cos`: `+0.0113`, `crs_arr_sin`: `+0.0064`):** Captures cumulative daily aircraft/gate propagation.
  2. **Hub-Carrier & Destination Congestion (`airline_origin_te`: `+0.0159`, `dest_te`: `+0.0129`, `airline_te`: `+0.0085`):** Quantifies structural terminal banking and carrier turnaround buffers.
  3. **Weekly & Distance Structure (`DayOfWeek`: `+0.0113`, `Distance`: `+0.0025`).**
  4. **Actionable Explainability Audit:** Permutation auditing exposed `DayofMonth` (`-0.0103`) as harmful noise, directly driving our Week 3 ablation (`+0.0186` Val PR-AUC gain).
- **Verifiable Probability Honesty:** Our 10-bin Test reliability diagram (`reports/figures/final_test_calibration_pr.png`) demonstrates monotonic observed delay rates across every populated decile—climbing smoothly from **`11.99%`** in bin `[0.0, 0.1)` (`240,220` flights) to **`38.22%`** in `[0.4, 0.5)`, **`56.88%`** in `[0.6, 0.7)`, and **`74.29%`** in `[0.7, 0.8)` (`ECE = 0.0459`, `Brier = 0.1757`).
- **Documented Model Boundaries:** Predictions represent *pre-departure baseline schedule/network risk conditional on completion* ($P(\text{ArrDelay} \ge 15 \mid \text{Completed}, X_{15})$), **not** real-time radar or weather-nowcast certainty.

---

## 4. Security, Misuse & Unintended Consequences

| Threat / Misuse Vector | Mechanism & Operational Consequence | Concrete Safeguard Implemented / Recommended |
| :--- | :--- | :--- |
| **1. Schedule Padding & Preemptive Cancellation Gaming** | If regulators or consumer portals rank carriers using predicted risk or completed-flight `ArrDelay >= 15` alone, airlines could artificially pad `CRSElapsedTime` (wasting gate/fuel capacity) or preemptively cancel delayed flights to appear punctual. | Co-report `Cancelled == 1`, `Diverted == 1`, and scheduled block-time growth alongside `IsDelayed` metrics; prohibit using static `airline_te` encodings as regulatory penalty scores without weather/NAS controls. |
| **2. Automation Complacency During Sudden Weather Shocks** | Because the 15-feature model lacks live NOAA METAR/TAF weather, a sudden morning blizzard or ATC Ground Stop on a normally low-risk `06:00` flight receives a low risk score (`< 0.15`). Blind passenger or NOC reliance could cause missed rebooking windows. | Present predictions strictly as *historical schedule-congestion risk*; display an explicit UI disclaimer requiring live FAA NAS / NOAA weather cross-checks within 24 hours of departure. |
| **3. Malicious or Corrupted Schedule Feed Injection** | Corrupted `CRSDepTime` (`> 2400` or negative), missing `CRSArrTime`, unseen seasonal IATA codes, or leaked post-departure fields in upstream ingestion pipelines could silently poison predictions or crash batch scoring. | Strict schema & null assertions in `src/preprocess.py`, explicit `2400 -> 0000` modular clock wrapping, automatic unseen-category fallback to `global_train_mean` (`0.2291`), and `49/49` automated `pytest` guards. |
| **4. Punitive Pricing or Regional Route De-Prioritization** | Third-party travel platforms could misuse higher evening or hub risk scores to gouge "delay-protection" add-on fees or stigmatize thin regional carriers (`OH`, `YX`, `MQ`) operating FAA-congested feeder slots. | Restrict operational deployment to **proactive mitigation** (connection buffer advisories, gate/turnaround staging) rather than dynamic fare surcharging. |

---

## 5. Societal & Environmental Impact

### 5.1 Societal & Operational Benefit
U.S. air travel delays impose tens of billions of dollars annually in lost passenger productivity, missed medical/business obligations, excess taxi/holding fuel burn, and crew overtime. Even without live weather telemetry, our pre-departure model identifies **`62.57%` (`167,247 / 267,283`)** of all Nov–Dec 2025 holiday-season delays—and **`~89.7%`** of evening peak delays (`18:00–20:00`)—days or weeks ahead of pushback. This enables travelers to select resilient connection buffers and helps airline NOCs target turnaround buffers toward high-cascade hub banks, reducing reactionary tarmac congestion.

### 5.2 Measured Compute & Carbon Footprint (`reports/final_test_results.json`)
Rather than training parameter-heavy deep tabular neural networks (e.g., TabNet / FT-Transformer on multi-hundred-watt discrete GPUs), we engineered a memory-compact PyArrow + native Apple Silicon `arm64` CPU `HistGradientBoostingClassifier` workflow:

| Pipeline Stage (`6.88M` Completed 2025 Flights) | Measured Wall-Clock Time | Hardware & Memory Footprint |
| :--- | :---: | :--- |
| 1. Preprocessing & Train-Only Target Encoding (`src/preprocess.py`) | `51.15s` | Apple Silicon `arm64` CPU (`8` cores), compact `float32`/`int8` Parquet |
| 2. Week 2 Baselines & 4-Config HGB Tuning Grid (`src/train_evaluate.py`) | `188.09s` | Zero GPU; native OpenMP histogram binning (`<= 255` bins) |
| 3. Train-Tail Calibration & 5-Repeat Permutation Audit (`src/enhance_model.py`) | `19.72s` | `500k` Train-tail fit + `100k` Val permutation sample |
| 4. `DayofMonth` Validation Ablation & Final Model Locking (`src/ablation_dayofmonth.py`) | `157.61s` | Full `4.59M` Train × 2 variants (`16` vs. `15` features) + baselines |
| 5. One-Time Held-Out Test Eval + `1,000` Stratified Bootstraps (`src/final_test_eval.py`) | `62.26s` | `2.88s` inference (`1.13M` rows) + `53.70s` bootstrap; **`1,181.34 MB` peak RSS** |
| **Cumulative End-to-End Project Compute** | **`478.83s` (`7.98 min`)** | **`~1.9951 Wh` (`0.001995 kWh`) @ `15 W` SoC → `~0.798 gCO2e` (@ `400 gCO2e/kWh`)** |

**Environmental Takeaway:** Executing the entire 7-million-row preprocessing, tuning, ablation, calibration, and 1,000-resample bootstrap pipeline consumes **under `2.0 Watt-hours` (`~0.80 grams CO2e`)**—roughly equivalent to charging a smartphone for 10 minutes and **over two orders of magnitude more energy-efficient** than GPU-based deep tabular training (`250–400 W` for `1–3 hours` $\approx 250\text{–}1,200\text{ Wh}$), while delivering `391,000+` test predictions per second (`2.88s` across 5 models on `1.13M` flights) on commodity laptop hardware.

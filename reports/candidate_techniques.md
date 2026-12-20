# Candidate Modeling Techniques & Engineering Rationale (Assignment 4)

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 4 — Task 3 (Technique Comparison & Formal References)  
**Author:** Dua Wahab Khan (F24608017 / Dua-Codes / f24608017-dot)  
**Modeling & Calibration Partner:** Ammad Hassan Khan Baloch (F24608018 / f24608018-web)  
**Project Contract:** Target `IsDelayed = (ArrDelay >= 15)` | 16 Pre-Departure Features | `random_state = 42`

---

## 1. Candidate Model Comparison

All candidate models are evaluated on the identical 16-feature pre-departure schema and strict chronological split (`Train: Jan–Aug 2025`, `Val: Sep–Oct 2025`, `Test: Nov–Dec 2025 [LOCKED]`) using `src/metrics_utils.py`.

| Dimension | `DummyClassifier` (`prior` & `stratified`) | `LogisticRegression` (`class_weight="balanced"` + `StandardScaler`) | `HistGradientBoostingClassifier` (scikit-learn native) |
| :--- | :--- | :--- | :--- |
| **Model Family** | Non-parametric trivial baseline (empirical class frequency) | Parametric generalized linear model (L2-regularized log-odds) | Histogram-based gradient boosted decision trees (GBDT) |
| **Non-Linear Interactions** | None | None natively (additive linear log-odds unless manual polynomial/interaction terms are added) | Captures high-order non-linear interactions automatically (e.g., `dep_hour × airline_origin_te × Month`) |
| **Feature Scaling Requirement** | None | **Required** (`StandardScaler` fit strictly on Train inside `Pipeline`) for L2 regularization balance and L-BFGS convergence | None (tree splits are invariant to monotonic feature scaling) |
| **Class Imbalance Handling** | `prior` predicts constant train prevalence; `stratified` samples at train prevalence | `class_weight="balanced"` upweights minority delayed class (`IsDelayed == 1`) inversely proportional to class frequency | Supports `class_weight="balanced"` / `sample_weight` plus post-hoc threshold tuning and Platt calibration |
| **Interpretability** | Trivial reference floor | High — signed standardized log-odds coefficients directly quantify marginal linear effect of each feature | Moderate — interpreted globally via validation **permutation importance** and locally via slice error analysis |
| **Training Speed & Scalability (Millions of BTS Rows)** | Instant ($O(n)$) | Fast ($O(n \cdot d)$ per L-BFGS iteration; scales smoothly to multi-million-row 16-feature matrices) | Very fast ($O(n \cdot d)$ histogram binning into $\le 255$ bins per feature; dramatically faster than exact-split GBDT on millions of rows) |
| **Calibration Characteristics** | `prior` is perfectly calibrated to train prevalence (Brier $\approx p(1-p)$) with zero discrimination (ROC-AUC $= 0.50$) | Raw `class_weight="balanced"` shifts predicted probabilities upward (inflating Brier score); requires threshold tuning or Platt re-calibration | Strong ranking (PR-AUC / ROC-AUC); raw tree-ensemble margins can be slightly under- or over-confident in tails, benefiting from **Platt / Sigmoid calibration** |
| **Key Strengths** | Establishes irreducible chance floor (PR-AUC $\approx$ prevalence, ROC-AUC $= 0.50$) to verify real signal | Fast, deterministic, low-variance linear benchmark; cleanly exposes linear time-of-day and target-encoding signal | Best tabular accuracy/PR-AUC on mixed calendar, cyclical, and target-encoded features; native missing-value handling; zero external C/OpenMP library dependencies |
| **Key Limitations** | Zero predictive utility for operational decisions | Cannot capture non-linear diurnal curves (e.g., `05:00` trough → `20:00` peak → `23:00` drop) or carrier-by-hour interactions | Higher hyperparameter complexity (`learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`); slower inference than linear models |
| **Role in Assignment 4** | **Baseline Floor** (`src/baseline_models.py`, `src/train_evaluate.py`) | **Linear Parametric Benchmark** (`src/baseline_models.py`, `src/train_evaluate.py`) | **Selected Primary Non-Linear Model** (tuned + Platt-calibrated by Ammad Hassan Khan Baloch (`F24608018`)) |

---

## 2. Why `HistGradientBoostingClassifier` Was Selected Over `LightGBM`

During cross-platform environment verification, importing `lightgbm` on macOS failed at runtime due to a missing shared OpenMP library (`libomp.dylib`), a well-known packaging fragility when `libomp` is not separately installed via Homebrew (`brew install libomp`) or linked into the active Python environment.

Rather than introducing OS-specific native binary dependencies that break reproducibility across Windows and macOS team workstations, the team selected **scikit-learn's native `HistGradientBoostingClassifier`** as the primary tree model:

1. **Algorithmic Equivalence for Large Tabular Data:** `HistGradientBoostingClassifier` is directly inspired by LightGBM's histogram-based split finding (Ke et al., 2017). Continuous features are discretized into integer bins (up to 255 bins), reducing split-finding complexity from $O(\text{unique values})$ to $O(\text{bins})$ and enabling rapid training across millions of 2025 BTS flight records.
2. **Zero External Runtime Dependencies:** Ships natively inside `scikit-learn` with pre-built wheels across macOS (Intel & Apple Silicon), Windows, and Linux—eliminating `libomp.dylib` failures without sacrificing histogram-GBDT performance.
3. **Native Ecosystem Integration:** Integrates seamlessly with scikit-learn's `CalibratedClassifierCV` (Platt/sigmoid calibration), `permutation_importance`, `random_state=42` determinism, and our shared `src/metrics_utils.py` evaluation contract.

---

## 3. Supporting Technique Justifications

- **Cyclical Time Encoding (`sin`/`cos`) with `2400 -> 0000` Wrap:** Linear models and distance-sensitive split boundaries treat `23:55` and `00:05` as maximally distant when encoded as raw integers (`2355` vs. `5`). Projecting scheduled departure/arrival minutes and calendar months onto the unit circle preserves midnight and year-end continuity.
- **Train-Only Smoothed Target Encoding (`origin_te`, `dest_te`, `airline_te`, `airline_origin_te`):** High-cardinality airport (`~330+` IATA codes) and airline-hub interaction features would explode dimensionality under one-hot encoding (especially for tree depth and linear variance). Empirical-Bayes smoothing (Micci-Barreca, 2001) shrinks low-volume airports toward the training global delay prior while preserving high-signal hub congestion rates without validation leakage.
- **Platt / Sigmoid Probability Calibration:** Because downstream stakeholders (airlines, passengers, dispatchers) make cost-sensitive decisions from predicted delay probabilities rather than hard binary labels, post-hoc sigmoid calibration (Platt, 1999) aligns predicted probabilities with observed delay frequencies and improves Brier score.

---

## 4. Formal References

1. **Friedman, J. H. (2001).** *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451  
   *(Foundational framework for stage-wise additive gradient boosted decision trees minimizing differentiable loss functions.)*
2. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems (NeurIPS), 30, 3146–3154.  
   *(Introduced the histogram-based binning and leaf-wise tree growth paradigm directly inspiring scikit-learn's `HistGradientBoostingClassifier`.)*
3. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.  
   *(Primary machine learning library powering `DummyClassifier`, `StandardScaler`, `LogisticRegression`, `HistGradientBoostingClassifier`, calibration, and evaluation metrics.)*
4. **Platt, J. C. (1999).** *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* In A. J. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), Advances in Large Margin Classifiers (pp. 61–74). MIT Press.  
   *(Defines parametric sigmoid calibration used to map raw classifier scores to well-calibrated delay probabilities evaluated via Brier score.)*
5. **Micci-Barreca, D. (2001).** *A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems.* ACM SIGKDD Explorations Newsletter, 3(1), 27–32. https://doi.org/10.1145/507533.507538  
   *(Formalizes empirical-Bayes smoothed target encoding to handle high-cardinality categorical identifiers such as airport codes and carrier-hub pairs while preventing rare-category overfitting.)*

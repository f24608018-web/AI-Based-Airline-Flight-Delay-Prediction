# Stakeholder & Ethics Analysis: Flight Delay Analytics and Prediction

**Project:** AI-Based Airline Flight Delay Prediction  
**Module:** Assignment 3 — Module 2 (Foundational Documentation)  
**Author:** Person 2 (`person2-analysis-docs`)  
**Standard Delay Definition:** `ARR_DELAY >= 15` (U.S. DOT / BTS On-Time Performance Rule)

---

## 1. Stakeholder Mapping

Understanding who consumes delay metrics—and what decisions depend on them—ensures our exploratory analysis and downstream predictive features address real operational trade-offs rather than producing isolated statistics.

| Stakeholder Group | Role in Ecosystem | Primary Interests | Key Metrics (`ARR_DELAY >= 15` Aligned) | Actionable Decisions Supported |
| :--- | :--- | :--- | :--- | :--- |
| **Commercial Airlines & Network Operations Centers (NOCs)** | Schedule planners, dispatchers, and real-time irregular-operations (IROPS) managers | Schedule reliability, aircraft turnaround buffer allocation, crew/aircraft rotation integrity, fuel burn, and passenger compensation cost control | Carrier delay rate (`ARR_DELAY >= 15`), mean/90th-percentile `ARR_DELAY`, `LATE_AIRCRAFT_DELAY` share, hourly propagation slope, cancellation rate (`CANCELLED == 1`) | Adjusting block-time buffers by hour/season, repositioning reserve aircraft/crews at vulnerable hubs, and proactively re-timing evening banks |
| **Airport Authorities & Air Traffic Control (FAA)** | Terminal operators, slot coordinators, and National Airspace System (NAS) traffic managers | Gate utilization efficiency, runway throughput, tarmac congestion relief, and airspace flow balance | Origin/destination delay rate (`ARR_DELAY >= 15`), taxi/NAS delay shares (`NAS_DELAY`), hourly departure-bank congestion curves, diversion rates (`DIVERTED == 1`) | Dynamic ground delay programs (GDPs), gate re-assignment policies, peak-hour slot caps, and de-icing/runway resource staging |
| **Traveling Passengers** | End consumers purchasing tickets and planning itineraries | Connection reliability, missed-flight/rebooking risk, and transparent carrier and time-of-day delay expectations | Probability of `ARR_DELAY >= 15`, expected delay severity when delayed, cancellation likelihood, early-morning vs. late-evening risk spread | Selecting morning vs. evening departures, choosing carriers/connecting hubs with lower disruption risk, and adding buffer time for critical travel |
| **Aviation Regulators & Policy Analysts (U.S. DOT)** | Consumer protection oversight, competition monitoring, and infrastructure funding | Carrier accountability, transparent public reporting, systemic bottleneck identification, and fair passenger treatment | Standardized carrier on-time rate (`ARR_DELAY < 15`), chronic-delay route tracking, cancellation and tarmac-delay compliance | Publishing monthly Air Travel Consumer Reports, auditing unrealistic scheduling practices, and prioritizing airspace modernization grants |
| **Data Science & Engineering Team** | Internal builders of EDA pipelines and predictive AI models | Reproducibility, schema consistency, leakage-free feature engineering, model calibration, and clear documentation | Class balance (`ARR_DELAY >= 15` base rate), missingness/duplicate profiles, feature stability across `MONTH`, PR-AUC / calibration error | Designing stratified/temporal validation splits, excluding post-departure leakage, and integrating external NOAA weather feeds cleanly |

---

## 2. Competing Interests & Conflict Matrix

Operational aviation metrics sit at the intersection of competing incentives. Improving one stakeholder's preferred metric frequently degrades another's.

| Conflict Dimension | Competing Stakeholder Goals | Underlying Trade-Off | Analytical & Modeling Implication |
| :--- | :--- | :--- | :--- |
| **Schedule Padding vs. Aircraft Utilization** | **Airlines (Finance/Fleet)** want tight turnaround and block times to maximize daily aircraft flying hours vs. **Airlines (NOCs) & Passengers** wanting padded schedules to absorb minor delays and hit `ARR_DELAY < 15`. | Over-padding artificially improves on-time rates (`ARR_DELAY < 15`) while idling expensive aircraft and gates; under-padding maximizes nominal utilization but triggers frequent `ARR_DELAY >= 15` cascades. | Track both **delay incidence** (`ARR_DELAY >= 15`) and **raw delay/block variance**; note that long-term schedule padding changes can shift historical target distributions across years. |
| **Hub-and-Spoke Connectivity vs. Diurnal Ripple Delays** | **Passengers & Network Planners** benefit from tightly banked hub waves (minimizing layovers and maximizing city-pair connectivity) vs. **Airport/ATC & Late-Day Travelers** suffering from cascading afternoon/evening congestion. | Holding outbound flights for delayed inbound connecting passengers preserves connections on one leg while creating `LATE_AIRCRAFT_DELAY` across all subsequent legs in that aircraft's rotation. | Modeling must capture **time-of-day (`CRS_DEP_TIME` hour)** and hub-bank effects explicitly; aggregate daily carrier averages obscure sharp morning-to-evening degradation. |
| **Passenger Transparency vs. Carrier Reputational Sensitivity** | **Passengers & Regulators** demand granular carrier/route delay risk disclosures (`ARR_DELAY >= 15` rates) vs. **Airlines** concerned that raw delay rankings penalize them for factors outside their control (e.g., ATC flow control or severe weather). | Publishing raw carrier league tables without weather or hub-congestion context can incentivize defensive scheduling or selective cancellation tactics. | Pair carrier delay rates with seasonal (`MONTH`), airport-level, and (in downstream modeling) NOAA weather covariates to distinguish carrier execution from environmental exposure. |
| **Cancellation vs. Extreme Delay Reporting** | **NOCs** deciding whether to cancel a severely disrupted flight (`CANCELLED == 1`) vs. operating it hours late (`ARR_DELAY >> 15`). | Cancelling an already-doomed flight clears aircraft rotation for the next day—and removes that flight from completed `ARR_DELAY` statistics—at high immediate passenger inconvenience. | Never evaluate `ARR_DELAY >= 15` in isolation; always co-report `CANCELLED` and `DIVERTED` rates alongside arrival delay metrics. |

---

## 3. Ethical, Fairness & Bias Considerations

Even in an operational domain like aviation, statistical and machine learning outputs carry fairness, interpretability, and governance risks if structural biases in historical records are left unexamined.

### 3.1 Hub & Geographic Confounding
- **Risk:** Carriers do not operate uniform route networks. An airline with major hubs in weather-prone or slot-congested regions (e.g., Northeast airspace around JFK/EWR/LGA, winter snow hubs like ORD/DEN, or thunderstorm corridors) faces systematically higher baseline exposure to `WEATHER_DELAY` and `NAS_DELAY` than a carrier concentrated in milder, less congested corridors.
- **Mitigation:** Avoid attributing raw carrier-level `ARR_DELAY >= 15` differences solely to carrier competence. Analytical reports must contextualize carrier metrics by route mix, seasonality (`MONTH`), and airport exposure, and downstream predictive models should incorporate origin/destination and NOAA meteorological features rather than relying on carrier identity as a proxy for weather risk.

### 3.2 Exclusion Bias from Cancellations and Diversions
- **Risk:** Under the official DOT rule, arrival delay (`ARR_DELAY >= 15`) can only be evaluated on completed flights where `ARR_DELAY` is observed. Cancelled (`CANCELLED == 1`) and diverted (`DIVERTED == 1`) flights have null `ARR_DELAY`. If an airline aggressively cancels severely delayed flights before departure rather than operating them 3–4 hours late, excluding cancellations without reporting them separately makes that carrier appear artificially punctual.
- **Mitigation:** Enforce dual reporting in all scripts and dashboards: compute `ARR_DELAY >= 15` rates and severity statistics strictly over completed flights (`CANCELLED == 0` and `DIVERTED == 0` with non-null `ARR_DELAY`), while **always reporting cancellation and diversion counts/rates alongside them** as first-class reliability indicators.

### 3.3 Automation, Resource Allocation & Passenger Fairness
- **Risk:** When predictive delay scores are deployed in airline operations or consumer-facing tools, uncalibrated or biased predictions can create feedback loops—for instance, flagging thin regional or underserved routes as "high-risk" without distinguishing occasional weather shocks from chronic schedule failures, potentially influencing route cuts, higher disruption surcharges, or unequal automated rebooking priority.
- **Mitigation:**
  - Use well-calibrated probability outputs (`P(ARR_DELAY >= 15)`) rather than opaque binary flags, evaluated with threshold-independent metrics (ROC-AUC, PR-AUC, Brier score) across subgroups (carriers, regions, seasons).
  - Provide transparent feature attributions (e.g., separating late-evening propagation vs. forecast storm risk) so human dispatchers and passengers understand *why* a flight is flagged.
  - Strictly exclude post-departure leakage features in pre-departure decision tools so predictions remain realistic and fair at the moment decisions are made.

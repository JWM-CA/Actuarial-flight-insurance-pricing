# Meridian | Flight Delay & Cancellation Parametric Insurance Pricing

**Live Application:** [https://actuarial-flight-insurance-pricing.streamlit.app/](https://actuarial-flight-insurance-pricing.streamlit.app/)  
**Author:** Joowon Moon | B.A. Double Major in Statistics & Economics, McGill University

---

### Overview
An interactive actuarial pricing prototype for single-flight parametric delay and cancellation coverage. Built on a stratified sample of 300,000 flights from the **2015 U.S. DOT Flight Delays Dataset**, the model estimates claim frequency using a **Binomial Generalized Linear Model (GLM)** with a logit link function and translates predicted probabilities into pure and gross premiums.

### Actuarial & Statistical Methodology
* **Claim Trigger Definition:** A binary claim indicator (`CLAIM = 1`) occurs if a flight is cancelled (`CANCELLED == 1`) or arrives at least 120 minutes behind schedule (`ARRIVAL_DELAY >= 120`).
* **Model Specification:**
  $$\text{logit}(P(\text{CLAIM}=1)) = \beta_0 + \text{Month} + \text{DayOfWeek} + \text{Airline} + \beta_1 \text{DepHour} + \beta_2 \text{DepHour}^2 + \beta_3 \text{Distance}$$
* **Pricing Formula:**
  * **Pure Premium (Expected Loss):** $\hat{p} \times \text{Fixed Payout}$
  * **Gross Premium:** $\text{Pure Premium} \times (1 + \text{Loading Rate})$
* **Key Features:**
  * Automated origin-to-destination route distance mapping across 84 major U.S. airports (fitted in miles, converted to kilometers for display).
  * 24-hour intraday risk sensitivity curve capturing non-linear departure-hour delay accumulation.
  * Holdout validation diagnostics (ROC-AUC, Brier Score, AIC, and full `statsmodels` GLM regression summary).

### Repository Structure
* `train_model.py` — Stratified sampling, Binomial GLM estimation (`statsmodels==0.14.6`), holdout evaluation, and `gzip`-compressed model serialization.
* `app.py` — Streamlit pricing interface, Altair risk visualization, and step-by-step actuarial premium breakdown.
* `flight_logistic_model.pkl` — Serialized GLM bundle and route metadata.
* `requirements.txt` — Production dependencies for Streamlit Community Cloud.

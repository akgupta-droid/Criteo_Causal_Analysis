# Causal Analysis of Ad Exposure Using the Criteo Uplift Dataset

This repository contains the final notebook and report materials for a causal inference project studying the effect of online ad exposure on user conversion and visit behavior using the public Criteo Uplift Prediction Dataset.

The analysis treats the Criteo experiment as an encouragement design: users are randomly assigned to a treatment group, but only a subset of treated users are actually exposed to an ad. The project therefore distinguishes between the causal effect of campaign assignment and the causal effect of actual exposure.

---

## 1. Research Question

**Main causal question:**

> What is the causal effect of online ad exposure on user conversion behavior, and how does that effect vary across users?

The analysis separates three related estimands:

1. **Intention-to-Treat (ITT):** effect of randomized campaign assignment on conversion/visit.
2. **First Stage:** effect of randomized assignment on actual ad exposure.
3. **Instrumental Variables / LATE:** effect of actual exposure among compliers, using assignment as an instrument.
4. **Heterogeneous ITT:** variation in the assignment effect across users using a DML-style R-learner.

---

## 2. Dataset

The project uses the public **Criteo Uplift Prediction Dataset**.

- Dataset source: Criteo AI Lab / public uplift dataset
- Programmatic load path used in the notebook:

```python
df = pd.read_csv(
    "hf://datasets/criteo/criteo-uplift/criteo-research-uplift-v2.1.csv.gz"
)
```

### Key variables

| Variable | Role | Description |
|---|---|---|
| `treatment` | Instrument / assignment | Randomized campaign assignment indicator |
| `exposure` | Actual treatment received | Whether the user was actually exposed to an ad |
| `conversion` | Primary outcome | Binary conversion outcome |
| `visit` | Secondary outcome | Binary site visit outcome |
| `f0`–`f11` | Covariates | Anonymized dense user/context features |

### Dataset shape and base rates

The executed notebook uses the full dataset:

| Metric | Value |
|---|---:|
| Observations | 13,979,592 |
| Columns | 16 |
| Treatment assignment rate | 85.00% |
| Actual exposure rate | 3.06% |
| Conversion rate | 0.29% |
| Visit rate | 4.70% |

No missing values are observed in the loaded dataset. Exact duplicate rows are retained because the features are anonymized/transformed and repeated rows may correspond to distinct users with identical feature representations.

---

## 3. Repository Structure

Recommended structure:

```text
.
├── Causal_Models_Final_Report.ipynb      # Main executed notebook
├── Causal_Analysis_Criteo_Final_Report.pdf
├── Causal_Analysis_Criteo_Final_Report.docx
├── README.md
├── figures/                              # Optional exported plots
│   ├── balance_smd.png
│   ├── exclusion_sensitivity.png
│   ├── cate_deciles_conversion.png
│   ├── cate_deciles_visit.png
│   ├── qini_conversion.png
│   └── qini_visit.png
└── requirements.txt                      # Optional dependency lock file
```

If you are submitting through GitHub, place the notebook, final PDF, and this README at the repository root.

---

## 4. Environment Setup

The notebook was developed in Google Colab / Python 3.12 style environment. It can also be run locally.

### Option A: Run in Google Colab

1. Open the notebook in Colab.
2. Runtime → Change runtime type → Python 3.
3. Run all cells from top to bottom.
4. The dataset is loaded directly from Hugging Face using `pandas.read_csv`.

### Option B: Run locally

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows
```

Install dependencies:

```bash
pip install pandas numpy matplotlib scipy scikit-learn statsmodels linearmodels
```

Optional dependency for notebook execution:

```bash
pip install notebook jupyter
```

Launch Jupyter:

```bash
jupyter notebook
```

Then open `Causal_Models_Final_Report.ipynb`.

---

## 5. Reproducibility Notes

The notebook uses fixed random seeds for sampling and model splits:

```python
RANDOM_STATE = 42
```

For computational tractability:

- Descriptive statistics, ITT, first-stage, and Wald IV/LATE are computed on the full dataset.
- Regression-adjusted OLS/2SLS checks are run on a reproducible 1,000,000-row sample.
- DML/R-learner heterogeneous treatment effect analysis is run on a reproducible 300,000-row sample split into train/test subsets.

Because the full dataset is large, some modeling steps may require several minutes and sufficient RAM.

---

## 6. Analysis Pipeline

### Step 1: Data Loading and Inspection

The notebook loads the full Criteo uplift dataset, inspects columns and data types, checks missingness, and identifies feature columns and binary treatment/outcome variables.

### Step 2: Exploratory Data Analysis

The EDA section computes:

- treatment/control group sizes,
- exposure rate by assignment,
- conversion and visit rates by assignment,
- conversion rate by actual exposure,
- covariate balance using standardized mean differences.

Key EDA findings:

- Assignment is imbalanced by design: 85% treatment, 15% control.
- Actual exposure is rare: only 3.06% of users are exposed.
- Control users have zero exposure; treated users have 3.60% exposure.
- Conversion is rare: 0.29% overall.

### Step 3: Average Causal Effects

The project estimates:

#### ITT

\[
ITT_Y = E[Y \mid Z=1] - E[Y \mid Z=0]
\]

where `Z = treatment`.

#### First Stage

\[
FirstStage_D = E[D \mid Z=1] - E[D \mid Z=0]
\]

where `D = exposure`.

#### Wald IV / LATE

\[
LATE = \frac{E[Y \mid Z=1] - E[Y \mid Z=0]}{E[D \mid Z=1] - E[D \mid Z=0]}
\]

This estimates the effect of actual exposure for compliers.

### Step 4: Regression-Adjusted Robustness Checks

The notebook estimates linear probability models with robust standard errors and 2SLS models using `linearmodels.IV2SLS`:

```text
conversion ~ f0 + ... + f11 + [exposure ~ treatment]
visit      ~ f0 + ... + f11 + [exposure ~ treatment]
```

The LPM specification is used because coefficients are directly interpretable as changes in outcome probability. Robust standard errors are used.

### Step 5: Instrument Validity Diagnostics

The notebook evaluates the instrument using:

- standardized mean differences across all anonymized features,
- feature-on-instrument placebo-style regressions,
- a joint predictive check using logistic regression to predict assignment from covariates.

Key diagnostics:

| Diagnostic | Value |
|---|---:|
| Maximum absolute SMD | 0.0488 |
| Median absolute SMD | 0.0219 |
| Features with abs(SMD) > 0.10 | 0 |
| Features with abs(SMD) > 0.05 | 0 |
| Instrument predictability AUC | 0.5107 |

These diagnostics support as-if random assignment on observed covariates, although they cannot prove the IV exclusion restriction.

### Step 6: Exclusion-Restriction Sensitivity

The notebook performs a simple sensitivity analysis for possible direct assignment effects not mediated by exposure.

If `delta` is a direct assignment-to-outcome effect, then:

\[
LATE(\delta) = \frac{ITT_Y - \delta}{FirstStage_D}
\]

For conversion, a direct assignment effect equal to the entire observed ITT would be required to reduce the IV/LATE estimate to zero. This corresponds to approximately 59% of the control conversion rate.

### Step 7: Heterogeneous Treatment Effects

The notebook estimates heterogeneous ITT using a DML-style R-learner:

\[
Y - \hat{m}(X) = \tau(X)(T - \hat{e}(X)) + \epsilon
\]

where:

- `Y` is conversion or visit,
- `T` is randomized treatment assignment,
- `X` is `f0`–`f11`,
- `tau(X)` is the heterogeneous assignment effect.

Important methodological note: the R-learner estimates heterogeneous ITT, not heterogeneous exposure effects. Actual exposure is subject to imperfect compliance, so heterogeneous exposure effects would require an IV-aware method such as DML-IV.

The final CATE model is trained on a training split and evaluated on a held-out test split to avoid in-sample uplift evaluation.

### Step 8: Uplift / Qini Evaluation

The notebook computes Qini curves on held-out predictions to evaluate whether the model ranks users by incremental response.

Observed Qini AUC values:

| Outcome | Qini AUC |
|---|---:|
| Conversion | 0.5501 |
| Visit | 151.4609 |

The visit Qini curve shows clearer targeting value than conversion, which is expected because conversion is much rarer and noisier.

---

## 7. Main Results

| Method | Outcome | Estimate | 95% CI | Interpretation |
|---|---|---:|---:|---|
| ITT | Conversion | 0.001152 | [0.001085, 0.001219] | Assignment raises conversion by 0.115 percentage points |
| ITT | Visit | 0.010342 | [0.010056, 0.010629] | Assignment raises visits by 1.034 percentage points |
| First Stage | Exposure | 0.036037 | [0.035931, 0.036143] | Assignment raises exposure by 3.604 percentage points |
| IV / LATE | Conversion | 0.031964 | [0.030100, 0.033828] | Exposure raises conversion by 3.196 percentage points among compliers |
| IV / LATE | Visit | 0.286996 | [0.279112, 0.294880] | Exposure raises visits by 28.700 percentage points among compliers |

The naive exposed-versus-unexposed conversion difference is 0.052475, which is larger than the IV/LATE estimate. This suggests positive selection into exposure: users who actually receive impressions are more likely to convert even aside from the causal effect of exposure. The IV/LATE estimate is more credible under the IV assumptions because it uses randomized assignment as an instrument for actual exposure.

---

## 8. Interpretation

The results support three conclusions:

1. **Campaign assignment increases outcomes.** Assignment increases both conversion and visits.
2. **Compliance is imperfect but strong enough for IV.** Assignment increases exposure by 3.60 percentage points, while control exposure is zero.
3. **Exposure has a large local effect among compliers.** The IV/LATE conversion estimate is substantially larger than the ITT because only a small share of treatment-assigned users are exposed.

The heterogeneous treatment analysis suggests that response is concentrated among a subset of users, especially for visits. Conversion heterogeneity is noisier because conversion is rare.

---

## 9. Limitations

- The IV/LATE estimate applies to compliers, not necessarily all users.
- The exclusion restriction is an identifying assumption and cannot be directly proven.
- The anonymized features limit substantive segment interpretation.
- Heterogeneous treatment results are exploratory and estimate heterogeneous assignment effects, not exposure effects.
- Conversion is rare, making CATE estimates and uplift curves noisier for conversion than for visits.

---

## 10. Future Work

Possible extensions:

1. Estimate heterogeneous exposure effects using DML-IV or causal forest IV.
2. Use calibrated uplift models.
3. Add bootstrapped confidence intervals for Qini and uplift curves.
4. Evaluate targeting policies under budget constraints.
5. Compare S/T/X/R-learners.

---

## 11. References

- Criteo AI Lab. *Criteo Uplift Prediction Dataset.* https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- scikit-uplift documentation. *fetch_criteo dataset loader.* https://www.uplift-modeling.com/
- Imbens, G. W., & Angrist, J. D. (1994). *Identification and Estimation of Local Average Treatment Effects.* Econometrica.
- Lewis, R. A., & Rao, J. M. (2015). *The Unfavorable Economics of Measuring the Returns to Advertising.* Quarterly Journal of Economics.
- Chernozhukov, V., et al. (2018). *Double/Debiased Machine Learning for Treatment and Structural Parameters.* The Econometrics Journal.

---
 exposure CATE.


# Vehicle Loan Credit Risk & Lending Decision Framework

## Shared pipeline on this branch

The scoring path requires XGBoost (tested with 3.4.1). Run `python -m unittest test_risk_pipeline` on synthetic fixtures.
For a full run, put the original LTFS training CSV at `train_LTFS.csv` or set
`LTFS_CSV` to its path. Keep the data local. Run `streamlit run app.py` or
`python stage10_policy_simulation.py`. A deployment with only old Parquet
scores or joblib artifacts needs the CSV for this branch. No old artifacts
are loaded. Restart after replacing the data or changing the preprocessing.

Stage 10 and the dashboard use risk_pipeline.py. The dashboard shares one
fitted model between portfolio and applicant views. Pass a complete LTFS
row to score_single_applicant or use the illustrative form, which assumes
unobserved account details. State IDs are categorical. Unseen states have
all state indicators off. TreeSHAP contributions include inactive indicators. Continuous scaling and category columns come from
training only. The next date block fits the probability calibration.
Whole days stay together. This does not establish that labels would already
be available by the next block or that every field is known at application.

## Model check

The same feature matrix feeds 150 depth-4 trees (learning rate 0.07).
A sigmoid fitted on the next block of raw tree margins maps them to probabilities.
Feature explanations are TreeSHAP values in calibrated log odds, with state
indicators grouped. The intercept is excluded from the top drivers.

Each earlier week uses all rows before its preceding seven-day calibration
window for fitting. The last row uses the existing split (fit through 16 Oct,
calibrate 17–24 Oct). All dates are October 2018. The baseline is balanced
logistic regression with a sigmoid on probabilities.

| Evaluation | Baseline AUC | Tree AUC | Baseline Brier | Tree Brier |
|---|---:|---:|---:|---:|
| 4–10 | 0.6283 | 0.6390 | 0.16700 | 0.16582 |
| 11–17 | 0.6363 | 0.6476 | 0.16019 | 0.15909 |
| 18–24 | 0.6284 | 0.6372 | 0.16671 | 0.16582 |
| 25–31 (previously examined) | 0.6259 | 0.6368 | 0.18759 | 0.18614 |

Local check on 233,154 rows. In the last week (37,512 loans) the mean
prediction was 23.13% and observed incidence was 26.28%, a 3.15 percentage
point gap. Earlier weekly gaps varied in sign. No offset was fitted to these
evaluation labels. Prior logistic thresholds remain illustrative only.
The short test window and prior exploration limit generalisation. LGDs and
loan decisions are scenarios. No lifetime loss or profitability is observed.

## Historical research notes

Other numbered scripts and the following baseline findings describe earlier
experiments. Their splits and metrics do not validate this branch's model.

A calibrated, leakage-checked probability-of-default model on real Indian NBFC vehicle
loan data, converted into expected loss using externally-anchored recovery assumptions,
with a threshold-based lending policy and a documented fair-lending risk finding.

This is not a loan-default classifier. It is an end-to-end decision-support system: a
PD model → calibrated probabilities → expected loss under explicit LGD scenarios → a
threshold-based lending policy → a fairness audit of that policy.

## Dataset

- **Source:** L&T Financial Services (LTFS) Vehicle Loan Default Prediction, released
  for the LTFS Data Science FinHack hackathon, mirrored on Kaggle.
- **Size:** 233,154 rows, 41 columns, real anonymised applicant-level data from an
  actual Indian NBFC vehicle loan book.
- **Target:** `loan_default` (binary, first-EMI default). Portfolio default rate:
  **21.71%** (moderate imbalance, not a rare-event problem).
- **Note:** No post-default recovery data exists in this dataset — Loss Given Default
  (LGD) cannot be derived from it and is anchored externally (see below).

## Pipeline

| Stage | What it does |
|---|---|
| 1. Leakage audit | Every column classified as known-at-application-time or not, before any modeling |
| 2. Cleaning | Missing-value audit, bureau-score-zero handled as its own category, sentinel/outlier checks |
| 3. EDA | Verified default rate, univariate risk gradients (LTV, bureau band), full-feature leakage re-check |
| 4. Feature engineering | LTV bands, overdue-to-active ratio, sanctioned-vs-disbursed gap, bureau bands — every feature has a stated financial rationale |
| 5. Time-based split | 70/15/15 train/validation/test, sorted by disbursal date (not random) |
| 6. Modeling | Logistic regression (baseline) vs. XGBoost (comparison), class-weighted, evaluated on held-out test |
| 7. Stability (PSI) | Out-of-time population stability check; investigated a real origination-volume and default-rate drift between train and test periods |
| 8. Calibration | Platt scaling fit strictly on an untouched validation set; evaluated independently on test |
| 9. LGD / EAD | Externally anchored LGD scenarios (30% / 50% / 65%), EAD proxied by disbursed amount |
| 10. Threshold simulation | PD cutoff grid (1–50%), approval rate / default rate / expected loss under 3 risk-appetite scenarios |
| 11. Fairness audit | Four-fifths rule disparate-impact test by state, with a controlled-covariate residual check |
| 12. Scoring engine | `score_single_applicant()` — production-shaped function combining every stage above |
| 13. Dashboard | Interactive Streamlit app: portfolio overview, policy simulator, single-applicant lookup |

## Key methodology decisions

- **Time-based, not random, train/test split.** A random split would let the model see
  data from the same period it's tested on. Loans are sorted by `DisbursalDate`; the
  model is trained on the past and tested on a genuinely later period.
- **Calibration fit only on a held-out validation set**, never on class-weighted
  training data. Class weighting during training pushes raw probabilities toward
  ~47–49% regardless of the true base rate; calibrating against that reweighted
  distribution would produce probabilities that are wrong for the real population.
- **Class imbalance handled via `class_weight='balanced'` / `scale_pos_weight`**, not
  SMOTE. At a ~22% default rate (moderate imbalance), synthetic oversampling was tested
  and rejected as adding noise without a clear benefit.
- **Expected Loss is always reported as a range** (30% / 50% / 65% LGD scenarios),
  never a single point estimate — because LGD is an assumption, not something this
  dataset can measure.

## Key findings

- **Concept drift, not covariate shift.** Between the train and test periods, the
  default rate rose from ~20.6% to ~26.4%. This rise held **within every bureau risk
  band and every LTV band**, suggesting a possible shift in default behavior
  (`P(Y|X)`). Changes in borrower mix within bands remain possible. Documented as a residual calibration
  limitation (+3.13% average underestimation on test) rather than corrected for.
- **Fair lending risk (headline finding).** A controlled residual test — predicting
  default using only legitimate credit covariates (bureau score, LTV, employment,
  tradeline history) with `State_ID` excluded — showed that several states still carry
  a large **unexplained** default-rate gap (up to +9.5 percentage points) after
  controlling for those factors. Under the Four-Fifths (80%) Rule, 7 of 18
  statistically reliable states fail disparate-impact parity at the model's approval
  cutoff. This analysis cannot distinguish "legitimate unmeasured local economic
  conditions" from "an unmeasured factor correlated with a protected characteristic" —
  that ambiguity is stated explicitly as an open governance risk, not resolved away.

## What this project deliberately does NOT do

- Does not claim a single "correct" lending cutoff — thresholds are illustrative
  outputs of a risk-appetite scenario analysis, not fixed constants.
- Does not compute "expected profit" — that requires a full revenue model (interest
  rate, cost of funds) this dataset doesn't support without stacking another unanchored
  assumption on top of LGD.
- Does not present LGD as measured — it is explicitly an external assumption, cited
  and reported as a range.
- Does not resolve the fair-lending finding — it names the risk and states what
  additional data would be needed to investigate it further.

## Tech stack

Python, pandas, NumPy, scikit-learn (logistic regression, calibration), XGBoost, SHAP,
SciPy/statsmodels, Matplotlib/Plotly, Streamlit.

## Repository structure

```
├── train_LTFS.csv                  # raw dataset
├── stage6_modeling.py              # model training & comparison
├── stage7_psi.py                   # stability audit
├── stage8_calibration.py           # Platt scaling + reliability diagrams
├── stage9_expected_loss.py         # LGD/EAD/expected loss
├── stage10_policy_simulation.py    # threshold grid + risk-appetite scenarios
├── stage11_fairness.py             # disparate-impact audit
├── scoring_engine.py               # score_single_applicant()
├── app.py                          # Streamlit dashboard
└── models/                         # persisted scaler, model, calibrator
```

## Limitations

- LGD and EAD are external assumptions anchored to secured retail/auto-loan credit
  risk literature, not measured from this dataset — all expected-loss figures inherit
  this uncertainty.
- The model reflects one NBFC's vehicle-loan book over a ~3-month window in 2018;
  applicability elsewhere is not established.
- The residual state-level disparity (Stage 11) is a screening finding, not a
  fair-lending compliance determination.
- Calibrated PDs carry a documented, non-uniform positive bias on out-of-time test
  data (see Stage 8) that is disclosed, not corrected for.

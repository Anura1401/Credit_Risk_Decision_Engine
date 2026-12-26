# Vehicle Loan Credit Risk & Lending Decision Framework

## Reproduce the analysis

Run `python -m unittest` for all tests and `python drift.py` for the
retrospective audit. Start the dashboard as described below. The loan
assumptions in the sidebar apply to Lending economics and the single-loan
view. The old cutoff simulator and the API fields policy_decision and
loss_estimation are historical benchmarks. Read economic_scenario for the
new results. No XGBoost dependency in these paths.

### Why calibration was left unchanged

Between 17–24 and 25–31 October 2018 the observed event rate rose 4.14
percentage points. Reweighting the earlier bureau group rates to the later
group shares accounts for 0.21 points and the remaining 3.93 comes from
within-band differences. LTV and employment mix alone account for -0.05
and +0.11 points respectively. These are separate decompositions and cannot
be summed. Unknown factors may change inside the bands.

The diagnostic holds one earlier LR fixed, trained through 19 September.
Compare a frozen 20–26 September sigmoid to one refitted on the preceding
seven days. Lower Brier is better.

| October week | Frozen | Rolling |
|---|---:|---:|
| 4–10 | 0.167987 | 0.166702 |
| 11–17 | 0.161100 | 0.159984 |
| 18–24 | 0.168703 | 0.166751 |
| 25–31 | 0.192792 | 0.187479 |

The current later-fitted model scored 0.187436 on the last week. This
comparison uses different training windows. The CSV lacks outcome timestamps,
so immediate prior-week labels could be unavailable at scoring time. Do
not interpret these as deployable backtest results.

### Lending assumptions and limitations

Defaults are illustrative. Annual nominal lending rate 18%, funding 9%,
24 monthly payments in arrears, INR 1,000 upfront cost. Assume half of
positive events follow a loss path (50% principal severity, recovery in
month 6, no instalments). All other loans pay on time. No subsequent losses
among non-events, prepayments, taxes or capital charges are modelled.
This simplifying bridge to lifetime cash flows cannot be learned from
these records. The principal loss is a memo item and is not subtracted twice.

With q = event probability times loss-path fraction, scenario NPV equals
(1-q) times PV of full payments plus q times PV of recovery less principal
and upfront cost. Discount at monthly funding cost. Break-even solves
NPV = 0 for event probability, independent of the illustrative 25% cap.
Negative base NPV or risk above cap means decline. Otherwise require both
base and adverse NPV positive for approval. Review the remainder, treating
amounts within half a paisa of zero as zero.

Adverse and severe multiply event risk by 1.25 and 1.5, increase severity by
10 and 20 points, and funding by 2 and 4 points. Pools remain fixed.
On the 37,512 later disbursements, 2,271 met the approval rule, 19,308 went
to review and 15,933 would be declined. Approved-pool NPV was INR 52.00 lakh,
11.75 lakh and -29.93 lakh respectively across base, adverse and severe.
These are scenario results on historically funded loans. They do not estimate
actual profits, approval rates on all applications or optimal lending terms.

## Shared pipeline on this branch

Run `python -m unittest test_risk_pipeline` on synthetic fixtures.
For a full run, put the original LTFS training CSV at `train_LTFS.csv` or set
`LTFS_CSV` to its path. Keep the data local. Run `streamlit run app.py` or
`python stage10_policy_simulation.py`. A deployment with only old Parquet
scores or joblib artifacts needs the CSV for this branch. No old artifacts
are loaded. Restart after replacing the data or changing the preprocessing.

Stage 10 and the dashboard use risk_pipeline.py. The dashboard shares one
fitted model between portfolio and applicant views. Pass a complete LTFS
row to score_single_applicant or use the illustrative form, which assumes
unobserved account details. State IDs are categorical. Unseen states have
zero state contribution. Continuous scaling and category columns come from
training only. The next date block fits the probability calibration.
Whole days stay together. This does not establish that labels would already
be available by the next block or that every field is known at application.

## Feature selection

Stage 10 and the app use balanced logistic regression and sigmoid calibration.
The design matrix shrank from 58 to 48 columns. Removed three ID-document
flags, secondary balance and instalment, both negative-balance flags,
new-account count, overdue-to-active ratio and overdue-with-no-active flag.
Secondary loan amounts and account counts still contribute to aggregates.
Nine skewed variables in log_features use sign(x) * log(1 + abs(x)) before
scaling. Raw disbursed principal remains available for loss calculations.

Screened individual removals and categorical groups, then refitted reduced
sets together. A numerical bureau score and a capped balance-to-sanctioned
ratio did not give consistent improvements. Adding active share to the
selected model gained less than 0.0007 AUC in each earlier week, so it was
omitted. The combined change beats the original logistic baseline on each
earlier week, though pruning alone does not improve every fold.

Each earlier evaluation used the preceding seven days for calibration and
all earlier dates for training. Final calibration used 17–24 October.
These are retrospective comparisons on the same 2018 dataset.

| October dates | Original AUC | Reduced AUC | Original Brier | Reduced Brier |
|---|---:|---:|---:|---:|
| 4–10 | 0.62833 | 0.63283 | 0.16700 | 0.16663 |
| 11–17 | 0.63626 | 0.63935 | 0.16019 | 0.15998 |
| 18–24 | 0.62837 | 0.63046 | 0.16671 | 0.16659 |
| 25–31 (previously examined) | 0.62595 | 0.62682 | 0.18759 | 0.18744 |

On the last 37,512 of 233,154 loans the XGBoost benchmark was stronger
(AUC 0.63684 and Brier 0.18614). This branch prioritises simplicity.
Mean predicted risk was 23.08% versus 26.28% observed, a 3.20 percentage
point shortfall, slightly worse than the original 3.17 point shortfall.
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

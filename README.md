# Vehicle Loan Credit Risk & Lending Decisions

How much risk can a lender accept before a loan stops covering its costs? This project uses **233,154 historical vehicle loans** from L&T Financial Services (LTFS) to estimate the probability of a recorded payment default, then tests how loan pricing, funding costs and recoveries affect that decision.

**Key finding.** On 37,512 loans disbursed in the final week, the model predicted a 23.08% event rate. The observed rate was 26.28%. That 3.20 percentage point shortfall matters because understated risk makes projected loan values look too high.

> **Research simulation.** The dataset records a binary event. It does not establish lifetime losses, recoveries or realised profit. The dashboard separates measured outcomes from financial assumptions.

## Quick start

Clone the branch containing the lending model. These commands use Windows PowerShell.

```powershell
git clone --branch model/lending-economics --single-branch https://github.com/Anura1401/Credit_Risk_Decision_Engine.git
Set-Location Credit_Risk_Decision_Engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn joblib plotly streamlit
.\.venv\Scripts\python.exe -m unittest -v test_risk_pipeline test_economics
```

The 14 tests use synthetic records. You can also run this single-loan example without the dataset.

```python
from economics import Terms, assess

loan = assess(80000, 0.18, Terms())
print(loan["decision"], loan["reason"])
for name, values in loan["scenarios"].items():
    print(name, round(values["npv"], 2))
```

For the full analysis, obtain the training CSV from the [LTFS Data Science FinHack](https://www.analyticsvidhya.com/datahack/contest/ltfs-datascience-finhack-an-online-hackathon/). Keep the original column names. Save it as `train_LTFS.csv` in the repository root or set `LTFS_CSV` to its full path.

```powershell
# Only needed if the CSV is outside the repository
$env:LTFS_CSV = "C:\data\train_LTFS.csv"

.\.venv\Scripts\python.exe drift.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard fits the model on first launch and shares it across views. Restart after changing the data or preprocessing. Older saved model files and precomputed scores are unnecessary.

## Explore the dashboard

| View | What to check |
|---|---|
| Portfolio Overview & Governance | Compare predicted and observed rates by day, risk decile, bureau band, loan-to-value band and employment type. Run the weekly calibration comparison. |
| Lending economics | Change the sidebar assumptions and compare the same loan pools under base, adverse and severe conditions. |
| Single-Applicant Underwriting Lookup | Inspect the estimated risk, break-even point, decision reason and feature contributions. Download the amortisation schedule. The form assumes several unobserved credit-history fields. |
| Policy & Cutoff Simulator | Compare the older probability-only thresholds with the economic decision rule. |

## From event risk to loan value

The model estimates the probability of the dataset's `loan_default` event. A missed payment may be recovered. The financial model therefore asks what happens if a specified fraction of those events leads to a loss.

| Adjustable assumption | Default |
|---|---:|
| Annual lending rate / funding rate | 18% / 9% |
| Term | 24 monthly payments |
| Upfront operating cost | ₹1,000 per loan |
| Fraction of events entering the loss path | 50% |
| Principal lost on that path | 50% |
| Recovery timing | Month 6 |
| Maximum event probability | 25% |

Let $q$ equal the predicted event probability multiplied by the assumed fraction entering the loss path. Performing loans make all monthly payments. Loss cases make no instalments and return only the assumed recovery. The model discounts both paths at the monthly funding rate.

$$
\mathrm{NPV} = (1-q) \, PV_{\text{payments}} + q \, PV_{\text{recovery}} - \text{principal} - \text{upfront cost}
$$

The recovery path already accounts for lost principal. Subtracting expected loss again would count it twice. The break-even event probability solves for zero net present value (NPV). The risk cap applies independently.

### Worked example

An ₹80,000 loan with an 18% event probability has an EMI of ₹3,993.93 and a base break-even event probability of 26.12%. The separate 25% cap is stricter.

| Scenario | Event risk multiplier | Loss severity | Funding rate | Loan NPV |
|---|---:|---:|---:|---:|
| Base | 1.00× | 50% | 9% | ₹1,998 |
| Adverse | 1.25× | 60% | 11% | −₹1,540 |
| Severe | 1.50× | 70% | 13% | −₹5,295 |

**Decision — Review.** The loan clears the risk cap and has positive base NPV, but its adverse NPV is negative.

| Decision | Rule applied in order | Final-week loans |
|---|---|---:|
| Decline | Event probability exceeds the cap or base NPV is negative | 15,933 |
| Approve | Within the cap and both base and adverse NPV are positive | 2,271 |
| Review | All remaining loans, including break-even cases | 19,308 |

The approved pool's simulated NPV falls from **₹52.00 lakh** in the base case to **₹11.75 lakh** under adverse conditions and **−₹29.93 lakh** under severe stress. Pool membership stays fixed. Severe stress tests the policy without changing approvals.

The policy sends over half the loans to review. A lender would need to assess staffing costs and capacity before considering it operationally feasible. The data covers funded loans only, so these counts cannot establish approval rates for the full applicant population.

## Model selection and validation

The active model uses class-balanced logistic regression followed by sigmoid calibration. Dates stay intact across splits. Training determines the scaler and categorical columns. The next block fits the calibrator.

| Disbursal period in 2018 | Role | Loans |
|---|---|---:|
| Through 16 October | Fit preprocessing and model | 163,803 |
| 17–24 October | Calibrate probabilities | 31,839 |
| 25–31 October | Retrospective evaluation | 37,512 |

| Final-week comparison | ROC-AUC ↑ | Brier score ↓ | Log loss ↓ |
|---|---:|---:|---:|
| Original logistic regression | 0.62595 | 0.18759 | 0.55958 |
| **Reduced logistic regression** | **0.62682** | **0.18744** | **0.55906** |
| XGBoost benchmark | 0.63684 | 0.18614 | 0.55575 |

XGBoost performed best. The project retains logistic regression for simpler maintenance and directly inspectable feature contributions. XGBoost is unnecessary for the active pipeline.

### Feature analysis

The design matrix shrank from **58 to 48 columns**. Individual removal tests were followed by joint refits to check whether features carried overlapping information.

- Removed three identity-document flags, two negative-balance flags, secondary balance and instalment, recent account count, overdue-to-active ratio and the overdue-with-no-active flag.
- Applied a signed log transform to nine skewed variables before scaling. The original disbursed amount remains the exposure proxy.
- Left out the numerical bureau score and balance-to-sanctioned ratio after inconsistent results. The active-account share added less than 0.0007 AUC in each earlier week.

The reduced model improved ROC-AUC and Brier score in all three earlier weekly comparisons. The combined change includes transformations and pruning. The final week was examined repeatedly, so it cannot serve as an untouched test of future performance.

## Calibration drift

The observed event rate increased by **4.14 percentage points** between calibration and evaluation. Reweighting the earlier bureau-band rates to match the later population explains 0.21 points. The remaining 3.93 points reflect changes within bands. This decomposition cannot identify the cause.

The weekly diagnostic freezes a separate logistic model trained through 19 September. It compares a sigmoid fitted on 20–26 September with one refitted on the previous seven days.

| October evaluation | Frozen Brier | Rolling Brier |
|---|---:|---:|
| 4–10 | 0.167987 | 0.166702 |
| 11–17 | 0.161100 | 0.159984 |
| 18–24 | 0.168703 | 0.166751 |
| 25–31 | 0.192792 | 0.187479 |

Rolling calibration improved on the frozen September benchmark. The active model trained later achieved 0.187436 in the final week. Outcome availability dates are missing, so the previous week's labels may have been unavailable at scoring time. Weekly recalibration remains a diagnostic.

## Code guide

| File | Responsibility |
|---|---|
| [risk_pipeline.py](risk_pipeline.py) | Shared features, date splits, model training, calibration and cutoff grid |
| [drift.py](drift.py) | Group decomposition and rolling calibration comparison |
| [economics.py](economics.py) | Amortisation, discounted cash flows, break-even risk and fixed-pool stress tests |
| [scoring_engine.py](scoring_engine.py) | Individual scoring and explanations. Read `economic_scenario` for the financial decision. The older `policy_decision` and `loss_estimation` fields remain for compatibility. |
| [app.py](app.py) | Streamlit dashboard |
| [test_risk_pipeline.py](test_risk_pipeline.py) and [test_economics.py](test_economics.py) | Split integrity, scoring parity, cash-flow reconciliation, policy boundaries and drift checks |

Earlier numbered research scripts may use different feature definitions or splits. Use the shared pipeline above to reproduce the active model.

## Limits on interpretation

The sample covers a short period at one lender. The model uses state indicators and requires a fresh geographic fairness assessment before any real lending use. Feature contributions describe model behaviour, not causal effects. The cash-flow scenarios omit later defaults among non-events, prepayments, taxes and capital charges. Neither the assumptions nor the approval cap have been validated as optimal lending terms.

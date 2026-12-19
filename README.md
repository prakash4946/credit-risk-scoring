# Credit Risk Scoring

Gradient-boosted decision stumps implemented from scratch with NumPy
(no scikit-learn / XGBoost) to estimate loan default probability, plus two
checks that matter before any credit model is trusted: **calibration**
(do predicted probabilities match observed default rates?) and a
**group fairness audit** (approval rates by group).

## Approach

- **Data (synthetic):** 6,000 simulated applicants in `src/data.py`;
  default follows a known logit in income, debt-to-income, utilisation,
  delinquencies, credit history and affordability ratios. Group B applicants
  have somewhat lower incomes and thinner credit files in the simulation.
  The `group` column is **never a model feature** (asserted in `train.py`);
  it is used only for the audit. Not real applicant data.
- **Model:** 220 stumps boosting log loss. Each stump is found by
  exhaustive split search on residuals `y - p`; leaf values use a Newton
  step `sum(r) / sum(p(1-p))`, shrunk by learning rate 0.06, with 80% row
  subsampling per iteration.
- **Decision rule for the audit:** approve if predicted default risk
  < 30%.

## Results (held-out test, n=1499, default rate 18.8%)

- **ROC-AUC:** 0.7459
- **Brier score:** 0.1320
- **Expected calibration error (10 bins):** 0.0256
- Actual default rate among approved: 13.3%;
  among declined: 44.3%.

Calibration bins (predicted vs observed):

| Bin | Count | Mean predicted | Observed default rate |
|---|---|---|---|
| 0.0-0.1 | 342 | 0.072 | 0.056 |
| 0.1-0.2 | 622 | 0.143 | 0.121 |
| 0.2-0.3 | 271 | 0.244 | 0.258 |
| 0.3-0.4 | 132 | 0.347 | 0.341 |
| 0.4-0.5 | 79 | 0.441 | 0.544 |
| 0.5-0.6 | 36 | 0.548 | 0.444 |
| 0.6-0.7 | 10 | 0.653 | 0.600 |
| 0.7-0.8 | 5 | 0.737 | 1.000 |
| 0.8-0.9 | 2 | 0.817 | 1.000 |

### Fairness check: approval rates by group

| Group | Applicants | Approval rate |
|---|---|---|
| A | 827 | 84.3% |
| B | 672 | 80.1% |

Approval-rate difference: **4.2%**;
min/max ratio: **0.950**
(the "four-fifths" rule of thumb flags ratios below 0.80). Excluding the
protected attribute from the features does **not** guarantee equal approval
rates, because income and credit-history length differ by group upstream
and the model legitimately uses them. This check surfaces that gap; it
does not by itself say what the right remedy is (that is a policy/legal
question, e.g. adverse-impact analysis, alternative features, or
threshold policy review).

Top features by total stump contribution:

| Feature | Importance |
|---|---|
| past_delinquencies | 0.257 |
| dti_x_utilization | 0.210 |
| credit_history_years | 0.142 |
| annual_income_k | 0.099 |
| employment_years | 0.084 |
| debt_to_income | 0.083 |

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests     # unit tests
```

## Limitations

- Synthetic data: no reject inference (real lenders only observe defaults
  for approved loans), no macroeconomic cycle, no bureau data quirks.
- Stumps capture only one split at a time; deeper trees capture richer
  interactions. Importance here is a crude contribution sum, not SHAP.
- Fairness audit is one metric (approval-rate parity) at one threshold;
  equalised odds / calibration-by-group would add more, and none of these
  replaces legal review.

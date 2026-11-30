# Retail-bank churn — where a good model stops being reliable

A churn model with one headline score is easy to sell and hard to trust. This
project builds the model, then spends most of its effort on the question a bank
actually has to answer before acting on it: **inside which groups of customers
is this score still reliable, and for whom is a retention call worth its cost?**

Second case study in a churn series. The first one
([telecom](https://github.com/abdellahelkhamlichi/customer-churn-prediction))
asked whether a probability can be turned into a call list. This one asks
whether the probability holds up once you look inside the base.

**Data:** 10,000 retail-bank customers, 20.4% churned. Public benchmark dataset
(the widely circulated "Churn Modelling" extract). Not client data, no
commercial result claimed.

![predicted over actual by segment](outputs/fig_segment_calibration.png)

## What this does differently

**Protected attributes are excluded from the model, then audited.** `Gender` is
never given to the model as a feature. The audit still finds the model
under-states churn for women (predicted ÷ actual = 0.81) and over-states it for
men (1.10). Dropping a protected attribute does not make a model neutral with
respect to it — the remaining features carry it. A bank that needs to defend its
targeting has to measure this, not assume it away.

**Reliability is reported per segment, not once.** Across the whole test set the
model under-states risk by about 7% (predicted ÷ actual = 0.93). That average
hides a spread from 0.79 (customers holding two products) to 1.10 (men). The
weakest segment for ranking is also the two-product group: PR-AUC 0.457 against
0.671 on the full test set.

![PR-AUC by segment](outputs/fig_segment_prauc.png)

## Model

Both models were tuned by the same randomised search on the training split only
(`tune.py`), so the comparison is fair. Three-way split: 6,000 train / 2,000
calibration / 2,000 test, stratified.

| Model | ROC-AUC | PR-AUC | Brier | predicted ÷ actual |
|---|---|---|---|---|
| Logistic regression (tuned) | 0.7422 | 0.4305 | 0.1416 | 0.958 |
| XGBoost (tuned) | **0.8438** | **0.6705** | **0.1090** | 0.929 |
| XGBoost + isotonic | 0.8404 | 0.6381 | 0.1101 | 0.940 |

The gap between the linear baseline and the tree model is large here — PR-AUC
0.43 against 0.67 — where on the telecom data it was 0.62 against 0.65. That
difference is a property of the data, not a general law: this base contains
sharp non-linearities (churn is near-certain above three products, and rises
steeply with age) that a linear model cannot express. Reporting both is the
point; a portfolio that only ever shows the winner is hiding the comparison.

**Isotonic calibration was tested and not applied.** Fitted on one half of the
calibration split and judged on the other: Brier 0.1069 raw against 0.1083
calibrated. It made things worse, so it is off. The decision is in the code, not
in the prose.

![drivers](outputs/fig_shap.png)

## From probability to a decision

Expected value of contacting one customer:

```
EV = P(churn) x uplift x annual value - offer cost
annual value = annual margin per product x products held
```

Baseline assumptions, stated so they can be argued with: €120 annual margin per
product, €40 per retention offer, 25% of contacted leavers actually saved.

This produces a **break-even probability per customer**, which is the part a
retention team can use directly:

| Products held | Contact only above |
|---|---|
| 1 | not at any probability (break-even 1.33) |
| 2 | 0.67 |
| 3 | 0.44 |
| 4 | 0.33 |

Under these assumptions a single-product customer is never worth a €40 offer —
the margin at risk is too small. That is a finding about the economics, not
about the model, and it is the kind of answer worth more than a ranked list.

![cumulative net result](outputs/fig_cumulative.png)

Ranking the same 200 customers by expected value rather than by probability
protects €7,780 of expected margin against €7,456, and catches 158 of the actual
leavers against 156. A much smaller difference than in the telecom case, because
here customer value varies less across the base — worth reporting precisely
because it is unimpressive.

## The assumptions move the answer more than the model does

![sensitivity](outputs/fig_sensitivity.png)

Holding the model fixed, the number of customers worth contacting ranges from 39
to 543 depending on two numbers no dataset contains. Any churn engagement that
does not pin these down with the client is guessing, however good its PR-AUC.

## Limits

- One snapshot, no time dimension: there is no out-of-time test, so nothing here
  shows how the model decays. On a real engagement the first thing I would ask
  for is a second period.
- The churn label arrives pre-made. How it was defined is not documented, which
  in client work is the first question, not the last.
- Uplift is assumed, not measured. Measuring it requires a holdout group in a
  live campaign — that is a next step, not a result.
- Segment audit is on 2,000 test customers; the smallest segments (3+ products,
  n=56) are too thin to conclude much, and are reported with their counts rather
  than quietly dropped.

## Running it

```bash
pip install -r requirements.txt
python3 tune.py        # hyper-parameter search, writes outputs/tuning.json
python3 pipeline.py    # model, segment audit, decision layer
python3 plots.py       # figures
```

`outputs/retention_priority_list.csv` holds all 2,000 test customers with their
probability, annual value and expected value of contact, sorted.

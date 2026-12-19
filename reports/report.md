# Credit card fraud detection: an end-to-end, cost-aware study

**Essa Ali** · December 2026

## Summary

I built a fraud detection pipeline on the ULB / Worldline credit card dataset (284,807
transactions, 492 frauds) and evaluated it the way a fraud team would, not the way a
leaderboard would: six classic classifiers on identical splits, and a decision threshold
chosen on money rather than on accuracy or F1.

What came out of it:

1. **A random forest is the best of the six.** On the held-out period it catches 74% of the
   frauds and 72% of the fraud value while blocking 0.1% of transactions, cutting the
   modelled cost from €18,122 to €5,080 (a 72% reduction).
2. **The model class matters less than the threshold.** The logistic baseline is within
   €840 of the forest, and the default 0.5 cut-off costs more than having no model at all.
3. **ROC-AUC hides the problem.** Naive Bayes scores 0.961 ROC-AUC and is the worst model in
   the table by a wide margin, because ROC-AUC is generous on a 0.17% positive class.

## 1. The problem

A card transaction is either genuine (99.83% of the time) or fraud (0.17%). A model scores
each transaction; someone has to decide where to cut. Both error types cost money:

- a **missed fraud** loses the transaction amount plus handling (chargeback fee,
  investigation, replacement card);
- a **false block** costs friction: manual review time, a declined customer, sometimes a
  lost basket.

Because the two errors are priced differently and neither is free, this is a cost-sensitive
decision problem, not a classification problem with a right answer.

## 2. Data

Two days of European card transactions from September 2013. `V1`–`V28` are PCA components
(the original fields are confidential), `Time` is seconds since the first transaction,
`Amount` is in euros, `Class` is the label.

| | value |
|---|---|
| transactions | 284,807 |
| frauds | 492 (0.172%) |
| imbalance | 1 fraud per 579 genuine |
| amount, median / mean / max | €22 / €88 / €25,691 |
| fraud amount, median / mean / total | €9.25 / €122 / €60,128 |
| duplicate rows | 1,081 (19 of them fraud) |
| missing values | none |

Two facts shaped the rest of the work. **Fraud amounts are mostly small but a few are
large**, so the loss is not proportional to the fraud count: a model optimising the number
of frauds caught is optimising the wrong thing. And **the fraud rate moves by hour and
differs between the two days**, so the way the data is split changes the answer.

![Class balance](../artifacts/figures/01_class_balance.png)

## 3. Method

### 3.1 Cleaning and features

Exact duplicate rows (1,081) are dropped before splitting. They are duplicated records, not
distinct transactions, and in a random split the same row can appear on both sides. The
drop removes 19 frauds and is reported rather than silent.

Features: `V1`–`V28` as they come (PCA already centred and scaled them), `Amount` scaled
with a robust scaler (median / IQR, because the tail dominates mean and standard deviation),
`log_amount` so a linear model can use amount multiplicatively, and `hour_sin` / `hour_cos`
so time of day is a cycle instead of a number line.

Raw `Time` is **dropped**. It is seconds since the first transaction, so a model trained on
day 1 sees values it will never see on day 2. Time *of day* generalises; elapsed seconds do
not.

### 3.2 Splits

| split | time split (headline) | stratified split (comparison) |
|---|---|---|
| train | day 1, 144,236 rows, 272 frauds | 70%, 198,608 rows, 331 frauds |
| validation | day 2 first 12h, 47,292 rows, 87 frauds | 15%, 42,559 rows, 71 frauds |
| test | day 2 last 12h, 92,198 rows, 114 frauds | 15%, 42,559 rows, 71 frauds |

The **time split carries the headline result.** Fraud is not stationary, and a random split
lets the model be tested on the same hours of the same day it learned from, with
near-duplicate transactions on both sides. The time split is harder, and that is the point:
it is the number that would survive contact with a real card portfolio. The stratified split
is kept in every table as a labelled comparison so the cost of that honesty is visible.

### 3.3 Models

Six classifiers, same features, same rows, same evaluation: **logistic regression** (the
baseline), **linear SVM** with Platt scaling, **k-nearest neighbours** (k=5, distance
weighted), **decision tree** (depth 10), **random forest** (100 trees) and **Gaussian naive
Bayes**. Class weighting where the classifier supports it, because with 272 frauds an
unweighted tree predicts "genuine" for everything.

Two of them cannot train on the full period, and the notebook says so instead of quietly
subsampling:

- **SVM.** A kernel SVM needs a kernel matrix that grows with the square of the rows: 144,236
  rows would need roughly 165 GB. A linear SVM trains on the same rows as everything else in
  seconds, so it is used with `CalibratedClassifierCV` to turn margins into probabilities.
  Without probabilities the cost threshold has nothing to cut.
- **KNN.** Training is free, prediction is not: every query is compared against every stored
  row. It is fit on a stratified 15,000-row sample of the training period. Its row count is
  in the results table.

## 4. Results

Test period, headline split. PR-AUC is the primary ranking metric.

| model | train rows | PR-AUC | ROC-AUC | PR-AUC, stratified |
|---|---|---|---|---|
| Random forest | 144,236 | **0.794** | 0.964 | 0.771 |
| Logistic regression | 144,236 | 0.741 | **0.966** | 0.688 |
| K-nearest neighbours | 15,000 | 0.686 | 0.886 | 0.671 |
| Decision tree | 144,236 | 0.604 | 0.858 | 0.663 |
| Linear SVM | 144,236 | 0.557 | 0.943 | 0.671 |
| Gaussian naive Bayes | 144,236 | 0.050 | 0.961 | 0.079 |

![Precision-recall: all six models](../artifacts/figures/04_pr_curves_all_models.png)

Three things worth reading out of this:

- **The forest wins on ranking, and it is the model I would deploy.** PR-AUC 0.794 against
  0.741 for the baseline, on both splits.
- **ROC-AUC would have told me naive Bayes was fine.** It scores 0.961 ROC-AUC, third best of
  the six, and a PR-AUC of 0.050, which is 15x worse than the baseline. On a 0.17% positive
  class, ROC-AUC is dominated by the 99.83% of rows that are easy, so it barely notices that
  the model's positive predictions are mostly wrong. This is the single clearest argument
  for PR-AUC in the whole project.
- **The split changes the middle of the table, not the top.** The random split moves the
  decision tree and the linear SVM up by 6 and 11 PR-AUC points, and the forest and the
  baseline down by 2 and 5. The top two are the same on both splits; the middle of the table
  is not, which is exactly the effect a random split hides.

![The split gap](../artifacts/figures/04_split_gap.png)

## 5. The money question

Two prices, stated as assumptions:

- **missed fraud** = the transaction amount + €15 fixed handling;
- **false block** = €8 of review and friction.

The threshold that minimises total cost is found exactly on the validation period (the cost
is a step function of the threshold, so ranking the scores and walking down the list finds
the global optimum), then applied unchanged to the test period.

| model (time split, test period) | total cost | vs no model | blocked | frauds caught | precision |
|---|---|---|---|---|---|
| No model, everything allowed | €18,122 | n/a | 0 | 0 | n/a |
| Random forest | **€5,080** | **−72.0%** | 90 (0.10%) | 84 of 114 | 0.933 |
| Logistic regression | €5,916 | −67.4% | 84 (0.09%) | 76 of 114 | 0.905 |
| Decision tree | €5,946 | −67.2% | 193 (0.21%) | 81 of 114 | 0.420 |
| Linear SVM | €6,767 | −62.7% | 173 (0.19%) | 76 of 114 | 0.439 |
| K-nearest neighbours | €10,060 | −44.5% | 109 (0.12%) | 82 of 114 | 0.752 |
| Gaussian naive Bayes | €15,989 | −11.8% | 1,272 (1.38%) | 75 of 114 | 0.059 |

The €18,122 baseline is €16,412 of stolen money plus €1,710 of handling on 114 frauds. At
its chosen point the forest blocks 90 transactions out of 92,198: 84 frauds and 6 genuine
ones. That is about one false block for every fourteen frauds caught, and 72% of the fraud
value stopped before it leaves.

![Cost against how much you block](../artifacts/figures/05_cost_vs_threshold.png)

![Cost by model](../artifacts/figures/05_cost_by_model.png)

### What the money view changes

- **The default 0.5 cut-off is a trap.** For the logistic model it costs €33,902, nearly
  twice the price of having no model at all. For the decision tree it costs €13,586 against
  €5,946 at a chosen threshold. A model without a chosen threshold is not a decision rule.
- **The validation period could not separate the top two models.** It picked the logistic
  regression as the cheapest (that is the rule notebook 05 follows, so its headline figures
  are the baseline's). The test period then preferred the forest on every measure. The gap
  between them is €837 on €18k at risk, well inside what 114 frauds can resolve. I report
  both instead of pretending the selection was decisive.
- **The cheap models fail in different ways.** The decision tree at its best threshold blocks
  193 transactions with 112 false blocks: it is unstable and its money-optimal cut is a
  spike, not a plateau. KNN ranks decently but its probability scale is coarse (5
  neighbours), so its threshold is jumpy.

### Sensitivity

The two prices are assumptions, so both are varied: false-block cost from €2 to €25,
missed-fraud handling from €5 to €25. The threshold is re-chosen for every combination.

- The blocked share stays at **0.09%** across 13 of the 15 combinations, rising to **2.03%**
  only in the corner where a false block costs €2 and blocking is nearly free.
- Test-period cost stays between **€5,512 and €6,675**, against €18,122 for doing nothing.
- The recommendation ("block a fraction of a percent of transactions") holds everywhere.

![Sensitivity](../artifacts/figures/05_sensitivity.png)

## 6. What I would do next

1. **Add a gradient boosting model.** It is the standard strong baseline for tabular data and
   the obvious next comparison; the six classic classifiers here do not include it.
2. **Rolling-window threshold and refit.** The threshold drifts; a weekly re-fit on the last
   labelled window would recover some of what a fixed threshold leaves on the table.
3. **Model the amount, not just the label.** The cost is driven by amount and no model here
   sees it as a target. A two-stage model (probability of fraud × expected amount) would rank
   by expected loss directly instead of approximating it with a global threshold.
4. **Calibrate before trusting a probability.** The SVM and the tree needed it to be usable
   at all; the forest's scores are better behaved but still not calibrated.
5. **Add a drift check** (population stability index on the top features) instead of
   eyeballing the validation/test gap.

## 7. Limitations

- **The data is old and narrow.** September 2013, two days, European cards, 28 anonymised PCA
  components. Nothing here transfers to a different portfolio without re-validation, and the
  features cannot be interpreted or explained to a customer.
- **114 frauds in the test period.** Confidence intervals on recall and precision are wide. A
  difference of a few points between two models is not a finding.
- **Two models saw less data.** KNN is fit on 15,000 rows, the SVM is linear by necessity.
  Their numbers are not a fair verdict on the algorithms, only on what fits this budget.
- **The prices are assumptions.** €15 and €8 are plausible industry-shaped numbers, not this
  business's numbers. The sensitivity analysis is what makes the conclusion usable in their
  absence.
- **A blocked transaction is treated as a saved amount.** In practice a blocked fraud
  sometimes completes through another channel, and a false block sometimes costs a customer
  permanently. Neither is modelled.

## 8. Reproducing

```bash
pip install -r requirements.txt
# download creditcard.csv into data/ (see data/README.md)
jupyter lab notebooks/     # run 01 → 05 in order
```

Everything in `artifacts/` is regenerated by the notebooks: `processed/` by notebook 02,
`preds/` by 03 and 04, `metrics/` and `figures/` throughout. Runtime on a two-core laptop
CPU: about three minutes end to end.

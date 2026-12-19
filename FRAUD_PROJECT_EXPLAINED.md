# Fraud detection on credit cards: the whole project, explained step by step

> This is a study document, not a summary. It walks through the project notebook by notebook:
> what each step does and why it is built that way, the key code in a fenced block, the real
> numbers from the saved run, and the mistake a beginner makes at that exact point. It ends
> with a plain-English glossary, the honest weaknesses, and a Q&A you can use with a reviewer
> or a client.

---

## 0. First: what this project is, where the files are, and how to run it

The project builds a system that tells a card company whether a transaction looks fraudulent,
and then makes a decision: block it or let it through. That decision is not free in either
direction. Block a genuine transaction and you annoy a customer; allow a fraud and the money
is gone. So the project measures itself in money, not in accuracy.

**The dataset is not in the Drive folder, on purpose.** The raw file is `creditcard.csv` and it
is about 150 MB. The upload path rejects anything over 25 MB, so it could not be transferred.
The `05 - data` folder holds a README with:

- the source link: `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`
- the exact file name you need: `creditcard.csv`
- the SHA-256 of the original file:
  `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- one command to fetch it: `kaggle datasets download -d mlg-ulb/creditcardfraud`, then unzip
  and move the CSV into `data/`

On Kaggle or Colab you do not need to download anything: attach the dataset as an input and the
notebooks find it at `/kaggle/input/creditcardfraud/creditcard.csv` automatically.

**How to run it:**

```bash
pip install -r requirements.txt
# put creditcard.csv into data/
jupyter lab notebooks/      # run 01, then 02, 03, 04, 05 in order
```

The order matters: notebook 02 writes the train/val/test matrices that 03 and 04 read, and
notebook 05 reads the scores those two saved.

**What is in the repository:**

| File | What it does |
|---|---|
| `notebooks/01_eda.ipynb` | Exploratory analysis of the raw data |
| `notebooks/02_preprocessing.ipynb` | Cleaning, features, splits, scaling |
| `notebooks/03_logistic_baseline.ipynb` | The baseline model |
| `notebooks/04_classic_classifiers.ipynb` | Five classic classifiers against the baseline |
| `notebooks/05_threshold_cost.ipynb` | Threshold choice on a money cost matrix, plus sensitivity |
| `reports/report.md` | The written report |
| `reports/report-arabic.md` | Short Arabic walkthrough |
| `artifacts/figures/` | Every figure as PNG |
| `artifacts/metrics/` | Each step's numbers as JSON |

---

## 1. The data

Two days of European card transactions from September 2013, published by the Machine Learning
Group of ULB with Worldline.

| | value |
|---|---|
| transactions | 284,807 |
| frauds | 492 |
| fraud share | 0.172% |
| ratio | 1 fraud per 578 genuine |
| amount: median / mean / max | €22 / €88.35 / €25,691 |
| fraud amount: median / mean / total | €9.25 / €122.21 / €60,128 |
| exact duplicate rows | 1,081 (19 of them fraud) |
| missing values | none |

**Columns:** `Time` (seconds since the first transaction), `V1` to `V28` (the output of a PCA
transformation that hides customer identity, so the columns carry no business meaning),
`Amount` (euros), `Class` (1 fraud, 0 genuine).

**Licence:** the database is ODbL, the contents DbCL. That is why the CSV is not redistributed
with the project; the source is the reference.

---

## 2. Notebook 01: exploratory analysis (EDA)

### What it does and why

Before any model, four questions: how imbalanced is the target, what do amounts look like, is
the fraud rate stable across the two days, and are there duplicates or missing values. The
answers decide everything downstream: which metrics are meaningful, and how to split.

### The key code

```python
counts = df["Class"].value_counts().rename({0: "genuine", 1: "fraud"})
balance = pd.DataFrame({
    "transactions": counts,
    "share_%": (counts / len(df) * 100).round(4),
})
balance["amount_eur"] = [df.loc[df.Class == 0, "Amount"].sum(),
                         df.loc[df.Class == 1, "Amount"].sum(),
                         df["Amount"].sum()]
balance
```

```python
amt = df.groupby("Class")["Amount"].describe()[["count", "mean", "50%", "75%", "max"]]
amt.index = ["genuine", "fraud"]
amt["total_eur"] = df.groupby("Class")["Amount"].sum()
amt.round(2)
```

```python
dup_all = int(df.duplicated().sum())
dup_mask = df.duplicated(keep="first")
print("duplicates:", dup_all, "frauds among them:", int(df.loc[dup_mask, "Class"].sum()))
```

### The real output

- Fraud share 0.1727%, which is 1 fraud per 578 genuine transactions.
- A model that says "everything is genuine" scores **99.83% accuracy** and catches nothing. The
  notebook prints it as `accuracy of an 'always genuine' rule: 99.83%  <- useless, catches 0 frauds`.
- Amounts are not equal risk. The median transaction is €22 and the mean €88.35; the mean fraud
  amount is €122.21 but the median is €9.25. Most frauds are small, and a few large ones carry
  most of the loss.
- Day 1: 144,786 transactions with 281 frauds. Day 2: 140,021 with 211. The rate is not
  constant between days.
- 1,081 exact duplicate rows (19 of them fraud); 9,144 rows are duplicates once `Time` is
  ignored. No missing values.

### The beginner mistake here

Opening the file, seeing 99.83% accuracy, and calling it a good result. On a problem shaped
like this, accuracy measures how many rows are genuine, not how good the model is. The second
mistake is planning around the mean fraud amount (€122) when the median is €9.25: the loss is
concentrated in a handful of large transactions, so "number of frauds caught" is the wrong
target.

---

## 3. Notebook 02: cleaning and splitting

### What it does and why

Three decisions are made here, and each one determines whether every number afterwards is
honest:

1. **Drop exact duplicate rows.** They are duplicated records, not separate transactions. In a
   random split the same row can land in train and test, and the model gets tested on something
   it has already seen.
2. **Split by time.** Train on day 1, validate on the first 12 hours of day 2, test on the last
   12 hours. The model is always scored on the future.
3. **Fit every transform on the training rows only.** The scaler is fitted on train and then
   applied to the rest. Fitting it on all the data leaks test statistics into training, which
   is exactly what leakage means.

### The key code

```python
df = pd.read_csv(DATA_PATH)
n_before, fraud_before = len(df), int(df.Class.sum())

dup_mask = df.duplicated(keep="first")
df = df.loc[~dup_mask].reset_index(drop=True)

n_after, fraud_after = len(df), int(df.Class.sum())
print(f"dropped {n_before - n_after:,} duplicate rows "
      f"({fraud_before - fraud_after} of them fraud)")
```

```python
df["hour"] = (df["Time"] % 86400) / 3600.0
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["log_amount"] = np.log1p(df["Amount"])

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["amount_scaled", "log_amount", "hour_sin", "hour_cos"]
```

```python
TRAIN_END = 86400      # 24h: end of day 1
VAL_END = 129600       # 36h: midday on day 2

mask_train = t < TRAIN_END
mask_val = (t >= TRAIN_END) & (t < VAL_END)
mask_test = t >= VAL_END

idx_train = np.flatnonzero(mask_train)
idx_val = np.flatnonzero(mask_val)
idx_test = np.flatnonzero(mask_test)
```

```python
def build_scheme(train_idx, val_idx, test_idx, name):
    scaler = RobustScaler().fit(df.loc[train_idx, ["Amount"]])   # fit on train only

    def matrix(idx):
        X = df.loc[idx, RAW_FEATURES].copy()
        X["amount_scaled"] = scaler.transform(df.loc[idx, ["Amount"]])
        return X[FEATURES].to_numpy(dtype=np.float64)
    ...
```

### The real output

```
dropped 1,081 duplicate rows (19 of them fraud)
rows: 284,807 -> 283,726   frauds: 492 -> 473 (0.167%)
```

The time split:

```
train 144,236 rows,  272 frauds (0.189%)
val    47,292 rows,   87 frauds (0.184%)
test   92,198 rows,  114 frauds (0.124%)
```

The stratified split, kept only for comparison: 198,608 / 42,559 / 42,559 rows with 331 / 71 /
71 frauds.

The scaler was fitted on train: median 23.47 and IQR 74.01 euros. Everything is recorded in
`artifacts/split_manifest.json`.

### The beginner mistake here

- **Scaling before splitting.** One line, `scaler.fit_transform(df["Amount"])` over the whole
  file, is enough to make the result look better than reality, and nobody notices.
- **Splitting at random and calling it done.** On a time-dependent problem this means the model
  trains on the same day it is scored on.
- **Forgetting that raw `Time` is not a usable feature.** It is seconds since the first
  transaction, so a model trained on day 1 never sees such values again. That is why `Time` is
  dropped and replaced by time of day as a cycle (`hour_sin`, `hour_cos`).

---

## 4. Notebook 03: the baseline (logistic regression)

### What it does and why

The baseline exists to give every later model something to beat, and to expose something
important: if a more complex model cannot beat it by a clear margin, the complexity is not
buying anything. Two versions are fitted, plain and with `class_weight="balanced"`, which
raises the fraud weight roughly 600-fold so the optimiser stops treating frauds as noise.

### The key code

```python
models = {
    "plain": LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42),
    "balanced": LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42,
                                   class_weight="balanced"),
}
for name, clf in models.items():
    clf.fit(d["X_train"], d["y_train"])
    probas[name] = {"val": clf.predict_proba(d["X_val"])[:, 1],
                    "test": clf.predict_proba(d["X_test"])[:, 1]}
    results[name] = {"val": score_report(d["y_val"], probas[name]["val"]),
                     "test": score_report(d["y_test"], probas[name]["test"])}
```

### The real output

```
plain     val PR-AUC 0.6739 | test PR-AUC 0.5998
balanced  val PR-AUC 0.8063 | test PR-AUC 0.7410
```

At a fixed 0.5 cut-off on the test period, the balanced version:

```
precision 0.0254 | recall 0.9035 | flagged 4,058 | tp 103 | fp 3,955
```

It catches 103 of 114 frauds (90% recall) by blocking 4,058 transactions, of which 3,955 are
genuine. The two versions rank almost identically, but they behave completely differently at
0.5. That is the first sign that the threshold, not the model, is the problem.

### The beginner mistake here

- Reading `precision 0.025` and concluding the model is broken. The model is fine; the cut-off
  is wrong. The same model at a chosen threshold reaches precision 0.905 (notebook 05).
- Using `class_weight="balanced"` as a fix for imbalance and then still scoring at 0.5. Weighting
  moves the decision boundary; it does not improve the ranking.

---
## 5. Notebook 04: the classic classifier comparison

### What it does and why

Six classifiers on the same features, the same rows and the same evaluation, so the comparison
is real rather than rhetorical: logistic regression (the baseline), a linear SVM, k-nearest
neighbours, a decision tree, a random forest and Gaussian naive Bayes.

Two of them cannot be trained on the full period, and the notebook says so instead of quietly
subsampling:

- **SVM.** A kernel SVM needs a kernel matrix that grows with the square of the rows: 144,236
  rows would need roughly 165 GB. A linear SVM trains on the same rows as everything else in
  seconds, so it is used with `CalibratedClassifierCV`, which turns margins into probabilities.
  Without probabilities the cost threshold has nothing to cut.
- **KNN.** Training is free, prediction is not: every query is compared against every stored
  row. It is fitted on a stratified 15,000-row sample of the training period, and its row count
  is a column in the results table.

### The key code

```python
def build_models():
    return {
        "svm": ("Linear SVM (Platt-calibrated)",
                CalibratedClassifierCV(
                    LinearSVC(C=0.1, class_weight="balanced", max_iter=5000,
                              random_state=42),
                    cv=3, method="sigmoid")),
        "knn": ("K-nearest neighbours (k=5)", None),
        "dt": ("Decision tree (depth 10)",
               DecisionTreeClassifier(max_depth=10, min_samples_leaf=20,
                                      class_weight="balanced", random_state=42)),
        "rf": ("Random forest (100 trees)",
               RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                      max_features="sqrt", class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=42)),
        "nb": ("Gaussian naive Bayes", GaussianNB()),
    }
```

```python
for key, (label, model) in build_models().items():
    if key == "knn":
        idx = knn_sample(d["y_train"])
        model = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
        X_fit, y_fit = d["X_train"][idx], d["y_train"][idx]
    else:
        X_fit, y_fit = d["X_train"], d["y_train"]

    model.fit(X_fit, y_fit)
    p_val = model.predict_proba(d["X_val"])[:, 1]
    p_test = model.predict_proba(d["X_test"])[:, 1]
    thr = best_f1_threshold(d["y_val"], p_val)      # each model at its own cut-off
    ...
```

### The real output (time split, test period)

| model | train rows | fit time | PR-AUC (val) | PR-AUC (test) | ROC-AUC (test) |
|---|---|---|---|---|---|
| Random forest | 144,236 | 23.7 s | 0.7745 | **0.7937** | 0.9644 |
| Logistic regression | 144,236 | not recorded | 0.8063 | 0.7410 | **0.9658** |
| KNN (k=5) | 15,000 | 0.0 s | 0.5343 | 0.6861 | 0.8855 |
| Decision tree | 144,236 | 4.5 s | 0.5667 | 0.6043 | 0.8579 |
| Linear SVM | 144,236 | 3.7 s | 0.7327 | 0.5568 | 0.9427 |
| Naive Bayes | 144,236 | 0.1 s | 0.0984 | 0.0497 | 0.9611 |

On the stratified split (same models, same code, different split): forest 0.7706, logistic
0.6877, SVM 0.6710, KNN 0.6710, tree 0.6634, naive Bayes 0.0791.

Random forest feature importance: `V14` 17.76% of total, `V10` 13.81%, `V12` 11.03%, `V17`
9.35%, `V4` 7.18%.

### Two things worth taking from that table

1. **The forest wins, and it is the model to deploy.** 0.7937 against 0.7410 for the baseline,
   on both splits.
2. **ROC-AUC would have hidden the worst model in the table.** Naive Bayes scores 0.9611
   ROC-AUC, third best of the six, and 0.0497 PR-AUC, which is 15x worse than the baseline. On a
   0.17% positive class, ROC-AUC is dominated by the 99.83% of rows that are easy, so it barely
   notices that the model's positive predictions are mostly wrong.

### The beginner mistake here

- **Choosing the model by ROC-AUC.** Naive Bayes looks respectable and is useless here.
- **Comparing every model at 0.5.** That penalises some models and flatters others for no
  reason. Here each model gets its own cut-off in 04, and the money cut-off in 05.
- **Running a kernel SVM on 144k rows** and either waiting for hours or running out of memory.
- **Subsampling without saying so.** KNN is fitted on 15,000 rows, and that number sits in the
  table so nobody can be misled.

---

## 6. Notebook 05: the threshold and the money

### What it does and why

A model outputs a probability, and nobody at a card company asks "what is the probability?".
They ask "do we block it?". That decision has two prices:

- **missed fraud:** the transaction amount is lost, plus €15 of handling (chargeback,
  investigation, replacement card).
- **false block:** €8 of manual review, customer friction, and occasionally a lost basket.

Those numbers are assumptions, and they are labelled as assumptions in the notebook and the
report. What makes them usable is the sensitivity analysis, which moves both from €2 to €25 and
checks whether the decision changes.

The threshold is chosen on the **validation** period only and then applied unchanged to the
test period. The search is exact, not a guess: total cost is a step function of the threshold,
so ranking the scores and walking down the list finds the global minimum.

### The key code

```python
def evaluate_rule(y, amt, score, threshold, cost_fn_fixed=COST_FN_FIXED, cost_fp=COST_FP):
    flagged = score >= threshold
    missed = (y == 1) & ~flagged
    blocked_ok = (y == 1) & flagged
    false_block = (y == 0) & flagged
    fn_cost = float(amt[missed].sum()) + cost_fn_fixed * int(missed.sum())
    fp_cost = cost_fp * int(false_block.sum())
    return {
        "blocked": int(flagged.sum()),
        "recall": round(float(blocked_ok.sum() / max(y.sum(), 1)), 4),
        "precision": round(float(blocked_ok.sum() / max(flagged.sum(), 1)), 4),
        "value_caught_pct": round(float(amt[blocked_ok].sum() / amt[y == 1].sum() * 100), 2),
        "total_cost_eur": round(fn_cost + fp_cost, 2),
        ...
    }
```

```python
def best_threshold(y, amt, score, cost_fn_fixed=COST_FN_FIXED, cost_fp=COST_FP):
    order = np.argsort(-score, kind="mergesort")
    ys, amts = y[order], amt[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    caught_amt = np.cumsum(np.where(ys == 1, amts, 0.0))
    total_amt = amt[y == 1].sum()
    missed_n = y.sum() - tp
    cost = (total_amt - caught_amt) + cost_fn_fixed * missed_n + cost_fp * fp
    k = int(np.argmin(cost))
    return float(score[order][k]), float(cost[k])
```

### The real output

Test period: 92,198 transactions, 114 frauds, €16,411.64 of fraud value.

| decision rule | total cost | vs no model | blocked | frauds caught | precision |
|---|---|---|---|---|---|
| No model (everything allowed) | €18,122 | n/a | 0 | 0 | n/a |
| Random forest | **€5,080** | **-72.0%** | 90 (0.10%) | 84 of 114 | 0.933 |
| Logistic regression | €5,916 | -67.4% | 84 (0.09%) | 76 of 114 | 0.905 |
| Decision tree | €5,946 | -67.2% | 193 (0.21%) | 81 of 114 | 0.420 |
| Linear SVM | €6,767 | -62.7% | 173 (0.19%) | 76 of 114 | 0.439 |
| KNN (k=5) | €10,060 | -44.5% | 109 (0.12%) | 82 of 114 | 0.752 |
| Naive Bayes | €15,989 | -11.8% | 1,272 (1.38%) | 75 of 114 | 0.059 |

The €18,122 baseline is €16,411.64 of stolen money plus €1,710 of handling on 114 frauds
(114 × €15).

At its chosen point the forest blocks 90 of 92,198 transactions: 84 frauds and 6 genuine ones.
That is one annoyed customer for every fourteen frauds caught, and 72% of the fraud value
stopped before it leaves.

**One thing that must be said plainly:** the validation period picked the logistic regression as
the cheapest option, not the forest. On the test period the forest wins on every measure, but
the gap between them is €837 on €18k at risk, which is not something 114 frauds can settle. The
notebook follows the honest rule (selection on validation), and the report states both rather
than pretending the choice was decisive.

### The sensitivity analysis

Both prices were varied, the false-block cost from €2 to €25 and the missed-fraud handling from
€5 to €25, and the threshold was re-chosen for every combination:

- The blocked share stays at **0.09%** in 13 of the 15 combinations, rising to **2.03%** only in
  the corner where a false block costs €2 (when blocking is nearly free, block more).
- Test-period cost stays between **€5,512 and €6,675**, against €18,122 for doing nothing.
- So the recommendation ("block a fraction of a percent of transactions") does not depend on the
  exact prices.

### The beginner mistake here

- **Leaving the cut-off at 0.5.** The logistic model at 0.5 costs €33,902, which is worse than
  doing nothing (€18,122). The decision tree at 0.5 costs €13,586 against €5,946 at a chosen
  threshold.
- **Choosing the threshold on the test set.** That makes the final number a lie: you selected
  and measured on the same rows.
- **Counting frauds instead of valuing them.** The forest catches 73.7% of frauds but 72.1% of
  the money, because the ones that get through are not the same size as the ones caught.
- **Announcing "we save 67%" without saying the number rests on two assumed prices.**

---
## 7. Why the split is by time and not at random

This is the most important decision in the project, and the one that separates work that holds
up from work that only looks good.

**A random split** shuffles the file and takes 70% train, 15% validation, 15% test. The problem
is that the data is two days of transactions: a random split trains the model on 3pm of a day
and tests it on 3pm of the same day. Fraud is not random in time. Some hours carry more of it,
the same merchant or device repeats, and near-duplicate rows land on both sides of the fence.

**A time split** copies reality: the model sees the past and decides in the future. Train on day
1 (144,236 rows, 272 frauds), validate on the first 12 hours of day 2 (47,292 rows, 87 frauds),
test on the last 12 hours (92,198 rows, 114 frauds). No overlap, and notebook 02 asserts it.

**What actually happened when both were run:**

| model | PR-AUC (time) | PR-AUC (random) | difference |
|---|---|---|---|
| Random forest | 0.7937 | 0.7706 | -0.023 |
| Logistic regression | 0.7410 | 0.6877 | -0.053 |
| KNN | 0.6861 | 0.6710 | -0.015 |
| Decision tree | 0.6043 | 0.6634 | +0.059 |
| Linear SVM | 0.5568 | 0.6710 | +0.114 |
| Naive Bayes | 0.0497 | 0.0791 | +0.029 |

The random split does not simply make everything better. It lifts the decision tree and the
linear SVM by 6 and 11 points, pushes the forest and the baseline down by 2 and 5, and reshuffles
the middle of the table. The same SVM, same code, moves 11 points between the two splits.

**So why the time split?** Because it is what happens in production: the model ships, then it
scores transactions it has never seen. The time-split number is the only one you can defend in
an interview or in front of a client. And the random split's test set is smaller and noisier
anyway: 42,559 rows with 71 frauds.

**What to trust from the table:** the forest is first and the baseline is second on both splits.
The ordering in the middle is not stable, and that is a finding, not a defect.

---

## 8. Why a cost-based threshold beats 0.5

0.5 is a number with no meaning in a problem like this. It assumes "probability above half means
fraud", which is neither a business rule nor a statistical one. The numbers say it clearly:

| model | cost at 0.5 | cost at chosen threshold | difference |
|---|---|---|---|
| Random forest | €6,689 | €5,080 | -1,609 |
| Logistic regression | **€33,902** | €5,916 | -27,986 |
| Decision tree | €13,586 | €5,946 | -7,640 |
| Linear SVM | €11,999 | €6,767 | -5,232 |
| KNN | €10,468 | €10,060 | -408 |
| Naive Bayes | €22,117 | €15,989 | -6,128 |

Two things stand out:

1. **The logistic model at 0.5 costs €33,902, which is worse than doing nothing (€18,122).** A
   good model with a bad cut-off is worse than no model at all. That is the most important
   sentence in the project.
2. **Every model at a chosen threshold beats its own 0.5**, by anything from €408 (KNN) to
   €28,000 (logistic).

**Why not F1?** Because F1 treats a missed fraud and a rejected customer as equally bad. They are
not: a false block costs €8, a missed fraud costs the transaction amount plus €15.

**But be honest about this:** in this run the F1 threshold actually beat the money threshold for
two models (forest €4,844 against €5,080, logistic €5,269 against €5,916) and lost for the rest.
The reason is that there are only 87 frauds in the validation window, so the choice of threshold
is itself noisy. The practical conclusion: **any studied threshold is far better than 0.5, and
the difference between two studied thresholds is far smaller than the difference between either
of them and 0.5.** In production the threshold should be re-fitted on a rolling window of
labelled data.

---

## 9. Glossary

| Term | What it means |
|---|---|
| **Class imbalance** | One class is very rare: 492 frauds against 284,315 genuine. Any measure of "share of correct answers" lies under this condition. |
| **Accuracy** | Share of correct predictions. Here 99.83% for any model that says "all genuine", so it is useless. |
| **Precision** | Of the transactions we blocked, how many were actually fraud. Protects customers from friction. |
| **Recall** | Of all the frauds that occurred, how many we caught. Protects the company's money. |
| **PR-AUC** | Area under the precision-recall curve: a summary of every possible trade-off between precision and recall. The primary metric for fraud. |
| **ROC-AUC** | Another ranking measure, but it weights the genuine class as heavily as fraud, so on a 0.17% positive class it is over-optimistic. Naive Bayes scored 0.96 ROC and 0.05 PR. |
| **Confusion matrix** | The four counts: caught, missed, falsely blocked, correctly allowed. |
| **Threshold (cut-off)** | The score above which a transaction is blocked. The most consequential choice in the project. |
| **Baseline** | The simplest credible model, used as the reference every other model must beat. |
| **Leakage** | Information from the test set reaching the training process (scaling before splitting, duplicates on both sides). It makes results look better than they are. |
| **Overfitting** | The model memorises the training rows instead of learning a pattern, so it fails on new data. |
| **Calibration** | Whether a predicted probability means what it says: 0.8 should mean 80%. SVM and the tree need calibration before their outputs can be thresholded sensibly. |
| **Cross-validation** | Splitting the training data into folds and fitting on all but one, repeatedly. Used inside the SVM to produce calibrated probabilities. |
| **Class weight** | Giving the rare class more weight in the loss so the model stops ignoring it. |
| **Feature** | An input column. Here: V1–V28, the amount, and time of day. |
| **Subsample** | A subset of rows. KNN was fitted on 15,000 rows because prediction cost grows with every stored row. |
| **Sensitivity analysis** | Vary the assumptions and check whether the decision moves. Done here on the two prices. |
| **Cost matrix** | The price of each kind of error: missed fraud = amount + €15, false block = €8. |

---

## 10. The honest weaknesses

1. **The data is old and narrow.** September 2013, two days, European cards, 28 anonymised PCA
   components. Nothing here transfers to another portfolio without re-validation, and the
   features cannot be explained to a customer.
2. **Only 114 frauds in the test period.** Confidence intervals on recall and precision are wide.
   A difference of a few points between two models is not a finding.
3. **Two models saw less data.** KNN was fitted on 15,000 rows, and the SVM is linear by
   necessity (a kernel needs impossible memory at this size). Their numbers are a verdict on what
   fits the budget, not on the algorithms.
4. **The prices are assumptions.** €15 and €8 are industry-shaped, not this business's numbers.
   The sensitivity analysis is what makes the conclusion usable in their absence.
5. **A blocked transaction is treated as a saved amount.** In practice a blocked fraud sometimes
   completes through another channel, and a rejected customer sometimes leaves for good. Neither
   is modelled.
6. **The threshold is fixed.** In production it has to move as fraud behaviour changes.

---

## 11. Q&A for a reviewer or a client

**What is the project in one line?**
A model scores each transaction for fraud, and a decision rule picks the cut-off that minimises
the money lost to missed fraud plus the money spent on false blocks. At that point the expected
saving is 72% of the fraud loss in the held-out period.

**Why not measure accuracy?**
Because 99.83% of the data is genuine, so "everything is genuine" scores 99.83% and catches
nothing. The metrics that mean something are PR-AUC and euros.

**Which model is best?**
The random forest, PR-AUC 0.7937. It blocks 0.1% of transactions and stops 72% of the fraud value.

**Why not XGBoost or LightGBM?**
The comparison here is deliberately limited to classic classifiers so every model trains on the
same rows under the same conditions. Gradient boosting is the obvious next comparison and is
listed as the next step in the report.

**How do you know the model is not cheating?**
Three things: the split is by time (train on the past, test on the future), every fitted
transform is fitted on training rows only, and the threshold is chosen on validation. Notebook 02
also asserts that the splits are disjoint and that the scaler's median is zero on train.

**What is the hardest part of the problem?**
The imbalance: 1 fraud per 578 genuine transactions, combined with the fact that fraud behaviour
drifts over time.

**What about the social cost of blocking a real customer?**
It is priced in (€8 per false block), and the sensitivity analysis shows the decision changes in
only one corner of the price grid, when blocking is almost free.

**What is the difference between precision and recall here?**
Precision 0.933 means 93% of blocked transactions were fraud. Recall 0.737 means we caught 74% of
all frauds. The gap between them is the trade-off between annoying customers and losing money.

**What would you do with more data?**
Add gradient boosting, and add a second stage that estimates the expected amount, so transactions
are ranked by expected loss instead of by probability alone.

**Where did the prices come from?**
They are assumptions shaped like industry practice (chargeback plus review = €15, customer
friction = €8). They are labelled as assumptions and covered by a €2 to €25 sensitivity grid.

**What are the limits?**
2013 data with anonymised features, 114 frauds in the test window, assumed prices. It is proof
that the pipeline is built and evaluated correctly, not a model ready to run in a bank tomorrow.

---

## 12. The one-minute version

"Card transaction data: 284,807 transactions, 492 frauds, 0.17%. I built six classic classifiers
on an honest time split, training on day 1 and testing on day 2, so the score is not inflated by
the model having seen the future. The random forest won with a PR-AUC of 0.7937. The decision is
not at 0.5, it is on a cost matrix: a missed fraud costs the amount plus €15, a false block costs
€8. At the chosen point the forest blocks 0.1% of transactions and stops 72% of the fraud value,
taking the modelled cost from €18,122 down to €5,080. And the lesson worth keeping: at 0.5 the
same models cost up to €33,902, which is worse than having no model at all."

---

## 13. Running it again

```bash
# 1) the data
kaggle datasets download -d mlg-ulb/creditcardfraud && unzip creditcardfraud.zip -d data/

# 2) the environment
pip install -r requirements.txt

# 3) the notebooks, in order
jupyter lab notebooks/

# or without opening a browser:
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

Every number in this document comes from a real run of the notebooks, and the same numbers are
stored in `artifacts/metrics/*.json` if you want to check them yourself.

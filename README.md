# Everything & Then Some: Predicting Repeat Purchases with ML

Binary classifier that predicts whether a wholesale customer will buy again within 90 days of a purchase.

**Course:** Machine Learning 2026/2027, NOVA IMS · **Group 15**

## Problem

Everything & Then Some, Ltd. is a diversified wholesaler. For every purchase occasion, we predict whether the same customer makes another purchase within the following 90 days, so that commercial actions can focus on customers who are unlikely to come back.

- **Target:** `repeat_purchase_90d` (1 = the customer buys again within 90 days, 0 = otherwise).
- **Metric:** F1-score of the positive class (the Kaggle metric), with ROC-AUC as a threshold-free check.

## Repository structure

```
.
├── data/                 # not included (see below)
├── docs/
├── extra/
│   └── customer_history_experiment.py   # tested experiment left out of the final notebook
├── notebooks/
│   ├── Group15_structured.ipynb         # main project notebook
│   ├── Homework_Group15_LR.ipynb
│   ├── 01_eda_inicial.ipynb
│   └── 02_pipeline.ipynb
├── src/
├── requirements.txt
└── README.md
```

## Data

The data is not included in the repository. Put the four competition files in `data/` at the root:

- `train.csv`
- `test.csv`
- `clientes.csv`
- `sample_submission.csv`

The notebooks read them from `../data`.

## How to run

1. Create the environment (Python 3.13):
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Put the data files in `data/`.
3. Open `notebooks/Group15_structured.ipynb` and run all cells (Kernel → Restart & Run All).

The notebook writes the submission file `Homework_Group15_LR_predictions.csv` in `notebooks/`.

## Notebooks

- `Group15_structured.ipynb`: **main notebook** of the project (Contribution → Abstract → I to V → Conclusions).
- `Homework_Group15_LR.ipynb`: first delivery (homework).
- `01_eda_inicial.ipynb`: draft of the initial exploratory analysis.
- `02_pipeline.ipynb`: draft of the preprocessing pipeline.

## Pipeline

1. **Cleaning rules** (train and test): remove 65 empty rows, set sentinels (1e9), impossible negatives and values above the customer's total spend to missing, recompute the mean purchase value, and fill undefined history statistics.
2. **Feature engineering:** purchase-rhythm features (`gap_ratio`, `purchases_per_year`, `recent_trend`, `expected_next_gap_in_90d`), basket ratios and calendar (`month`, `weekday`).
3. **Learned preprocessing** (fitted on the training fold only): median imputation with missing indicators, `signed_log1p` and `StandardScaler` for continuous columns; 0/1 flags kept as they are; sine/cosine for the calendar; one-hot encoding with rare levels grouped.
4. **Assessment:** time-ordered holdout (most recent ~15% of the training period) and five expanding-window folds on the earlier data, with a 90-day gap so that only known outcomes are used for training.
5. **Feature sets:** five candidate sets compared; the final set keeps the original numeric features, the engineered features, `payment_type` and `salesperson`.
6. **Feature selection:** vote (filter + RFE + L1), RFE and L1 compared; L1 regularisation chosen and tuned with the model.
7. **Models:** logistic regression (L1 and L2), k-NN, Gaussian Naive Bayes and a decision tree, tuned with `GridSearchCV` on the time-ordered folds.
8. **Decision threshold and deployment:** threshold chosen at the centre of the F1 plateau, re-estimated on the two most recent folds, final model refitted on all training rows.

## Main results

From the outputs of `Group15_structured.ipynb`:

| | Value |
| --- | --- |
| Final model | L1 logistic regression, `C = 0.3`, `class_weight = "balanced"` |
| Encoded columns kept (fitted on `dev`) | 38 of 55 |
| Validation (5 time-ordered folds): mean ROC-AUC | 0.784 |
| Validation: out-of-fold F1 at the tuned threshold | 0.753 |
| Holdout (988 most recent purchases), threshold 0.38: F1 / ROC-AUC | 0.781 / 0.809 |
| Holdout: precision / recall | 0.735 / 0.833 |
| Holdout baseline "always predict 1": F1 | 0.746 |
| Threshold used for `test.csv` | 0.36 |
| Share of test purchases predicted as repeat | 0.742 |

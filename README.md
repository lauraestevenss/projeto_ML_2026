# Everything & Then Some: Predicting Repeat Purchases with ML

Binary classifier that predicts whether a wholesale customer will buy again within 90 days of a purchase.

**Course:** Machine Learning 2026/2027, NOVA IMS · **Group 15**

## Problem

Everything & Then Some, Ltd. is a diversified wholesaler. For every purchase occasion, we predict whether the same customer makes another purchase within the following 90 days, so that commercial actions can focus on customers who are unlikely to come back.

- **Target:** `repeat_purchase_90d` (1 = the customer buys again within 90 days, 0 = otherwise).
- **Metric:** F1-score of the positive class (the Kaggle metric), used for the threshold and the final results. Models are compared and tuned with ROC-AUC.

## Repository structure

```
.
├── data/                 # not included (see below)
├── docs/
├── notebooks/
│   ├── Group15_structured.ipynb         # main project notebook
│   ├── Homework_Group15_LR.ipynb
│   ├── 01_eda_inicial.ipynb
│   └── 02_pipeline.ipynb
├── src/
├── tests/
│   ├── customer_history_experiment.py   # tested experiments left out of the final notebook
│   └── voting_experiment.py
├── requirements.txt
└── README.md
```
The files in `tests/` do not run on their own: they use variables from the main notebook. Each file explains where to paste it. 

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

The notebook writes the submission file `Group15_predictions.csv` and the fitted model `Group15_final_model.joblib` in `notebooks/`.

## Notebooks

- `Group15_structured.ipynb`: **main notebook** of the project (Contribution, Abstract, Sections I to V and Conclusions).
- `Homework_Group15_LR.ipynb`: first delivery (homework).
- `01_eda_inicial.ipynb`: draft of the initial exploratory analysis.
- `02_pipeline.ipynb`: draft of the preprocessing pipeline.

## Pipeline

1. **Cleaning rules** (train and test): remove 65 empty rows, set sentinels (1e9), impossible negatives and values above the customer's total spend to missing, recompute the mean purchase value, and fill undefined history statistics.
2. **Feature engineering:** purchase-rhythm features (`gap_ratio`, `purchases_per_year`, `recent_trend`, `expected_next_gap_in_90d`), basket ratios and calendar (`month`, `weekday`).
3. **Learned preprocessing** (fitted on the training fold only): median imputation with missing indicators, `signed_log1p` and `RobustScaler` for continuous columns; 0/1 flags kept as they are; sine/cosine for the calendar; one-hot encoding with rare levels grouped.
4. **Assessment:** time-ordered holdout (most recent ~15% of the training period) and nested cross-validation on the earlier data (four outer and three inner folds, in time order), with a 90-day gap so that only known outcomes are used for training.
5. **Feature sets:** five candidate sets compared; the final set keeps the original numeric features, the engineered features, `payment_type` and `salesperson`.
6. **Feature selection:** vote (filter + RFE + L1), RFE and L1 compared; the final model uses the L1 penalty; k-NN and Naive Bayes use the vote.
7. **Models:** logistic regression (L1 and L2), Gaussian Naive Bayes, decision tree, k-NN, bagging, random forest, AdaBoost, gradient boosting and MLP, tuned with `GridSearchCV`. Among the models too close to separate, we keep the simplest.
8. **Decision threshold:** middle of the range where the validation F1 is at most 0.002 below its maximum.
9. **Open-ended section:** calibration and use of the probabilities, and errors by customer group.
10. **Deployment:** final model refitted on all training rows, with the same threshold.

## Main results

From the outputs of `Group15_structured.ipynb`:

| | Value |
| --- | --- |
| Final model | L1 logistic regression, `C = 0.3`, no class weights |
| Encoded columns kept (fitted on `dev`) | 33 of 55 |
| Nested validation (4 outer folds): mean ROC-AUC | 0.785 |
| Validation: out-of-fold F1 at the best threshold (F1*) | 0.743 |
| Holdout (988 most recent purchases), threshold 0.44: F1 / ROC-AUC | 0.784 / 0.810 |
| Holdout: precision / recall | 0.749 / 0.823 |
| Holdout baseline "always predict 1": F1 | 0.746 |
| Threshold used for `test.csv` | 0.44 |
| Share of test purchases predicted as repeat | 0.713 |

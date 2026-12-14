# Customer-history experiment (Parting Note 9 of the project brief).
# Tested in the time-ordered validation, no gain over S2, not used in the final notebook.
#
# This is the code removed from notebooks/Group15_structured.ipynb:
#   * Section 2.13: the CustomerHistory transformer and the history_features list;
#   * Section 2.14: the optional ("history", CustomerHistory()) step of build_pipeline;
#   * Section 3.2.1: feature set "S3 + customer history".
# To re-run it, paste the class into the notebook after Section 2.13 and use build_pipeline_with_history
# and the S3 entry below in Section 3.2.1. It relies on the notebook's globals (date, make_preprocessor, ...).

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

date = "purchase_date"


class CustomerHistory(TransformerMixin, BaseEstimator):
    """Estimate repeat rates using outcomes known before each purchase."""

    def __init__(self, prior_strength=5):
        self.prior_strength = prior_strength

    def fit(self, X, y):
        history = pd.DataFrame({
            "customer_id": X["customer_id"].to_numpy(),
            "known_on": (
                pd.to_datetime(X[date]) + pd.Timedelta(days=90)
            ).to_numpy(),
            "y": np.asarray(y)
        })

        self.known_on_ = history["known_on"].to_numpy()
        self.labels_ = history["y"].to_numpy()
        self.by_customer_ = {}

        for customer_id, group in history.groupby("customer_id"):
            self.by_customer_[customer_id] = (
                group["known_on"].to_numpy(),
                group["y"].to_numpy()
            )

        return self

    def transform(self, X):
        df = X.copy()
        rates = []
        counts = []

        for customer_id, purchase_date in zip(
            df["customer_id"], pd.to_datetime(df[date]).to_numpy()
        ):
            # Calculate the overall rate using only outcomes already known
            available = self.labels_[self.known_on_ < purchase_date]
            overall_rate = available.mean() if len(available) else 0.5

            past_labels = np.array([])

            if customer_id in self.by_customer_:
                known_on, labels = self.by_customer_[customer_id]
                past_labels = labels[known_on < purchase_date]

            n = len(past_labels)
            rate = (
                past_labels.sum() + self.prior_strength * overall_rate
            ) / (n + self.prior_strength)

            rates.append(rate)
            counts.append(n)

        df["customer_past_repeat_rate"] = rates
        df["customer_past_labels"] = counts

        return df


history_features = ["customer_past_repeat_rate", "customer_past_labels"]


def build_pipeline_with_history(model, numeric, categorical, history=False, select=False,
                                make_preprocessor=None, vote_selector=None):
    """(customer history) -> preprocessing -> drop constant columns -> (vote selection) -> model.
    Same as the notebook's build_pipeline before the history step was removed."""
    steps = [("history", CustomerHistory())] if history else []
    steps += [("prep", make_preprocessor(numeric, categorical)), ("drop_constant", VarianceThreshold(0.0))]
    if select:
        steps.append(("select", vote_selector()))
    steps.append(("model", model))
    return Pipeline(steps)


# Feature set as it was in Section 3.2.1 (original, engineered and S2_categorical are notebook globals):
# "S3 + customer history": dict(numeric=original + engineered + history_features, categorical=S2_categorical, history=True),

# Relevance on the full training set (Section 2.13, before removal):
#   |r| customer_past_repeat_rate = 0.427, customer_past_labels = 0.288
#
# Result in Section 3.2.1, from an earlier version of the notebook with five time-ordered folds
# (reference = S2 + engineered):
#
# model                 feature set             AUC    F1@0.5  F1*    threshold  ΔAUC vs S2  2·SE   folds better
# logistic regression   S2 (reference)          0.784  0.745   0.752  0.44        0.000       0.000  0/5
# logistic regression   S3 + customer history   0.785  0.747   0.752  0.46        +0.001      0.003  4/5
# k-NN                  S2 (reference)          0.770  0.738   0.740  0.41        0.000       0.000  0/5
# k-NN                  S3 + customer history   0.775  0.741   0.744  0.41        +0.005      0.005  5/5
#
# Logistic regression: no gain (+0.001, inside 2·SE). k-NN: +0.005, equal to 2·SE, so not a clear gain.
# The feature also adds a target-based step and its last known labels end in February 2025, while the test
# period runs to October 2026. It was therefore left out of the final notebook.

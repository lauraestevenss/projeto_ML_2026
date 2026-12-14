# Extra experiment: the customer's past repeat rate as a feature.
# We tested it with the time-ordered validation and it did not improve on S2, so it is not in the final notebook.
#
# Was in an earlier version of the notebook (data preparation, build_pipeline and Section 3.2.1).
# No clear gain over S2, so we removed it from the final notebook.
# This file does not run on its own. To run it, paste the class into the notebook before build_pipeline and use
# build_pipeline_with_history and the feature set below in Section 3.2.1. It uses variables and functions
# defined in the notebook (date, make_preprocessor, original, engineered, S2_categorical, etc.).

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

date = "purchase_date"


class CustomerHistory(TransformerMixin, BaseEstimator):
    """For each purchase, estimates how often the customer bought again in the past,
    using only outcomes that were already known on the purchase date."""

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
            # Overall repeat rate, using only the outcomes known before this purchase
            available = self.labels_[self.known_on_ < purchase_date]
            overall_rate = available.mean() if len(available) else 0.5

            past_labels = np.array([])

            if customer_id in self.by_customer_:
                known_on, labels = self.by_customer_[customer_id]
                past_labels = labels[known_on < purchase_date]

            # Customers with few known outcomes are pulled towards the overall rate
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
    """The notebook's build_pipeline with the optional customer history step at the start."""
    steps = [("history", CustomerHistory())] if history else []
    steps += [("prep", make_preprocessor(numeric, categorical)), ("drop_constant", VarianceThreshold(0.0))]
    if select:
        steps.append(("select", vote_selector()))
    steps.append(("model", model))
    return Pipeline(steps)


# Feature set used in Section 3.2.1:
# "S2 + customer history": dict(numeric=original + engineered + history_features, categorical=S2_categorical, history=True),

# Correlation with the target on all the training data: |r| = 0.427 for customer_past_repeat_rate
# and 0.288 for customer_past_labels.
#
# Results from an earlier version of the notebook, which used five time-ordered folds instead of four
# (so the values are slightly different from the final notebook):
#
# model                 feature set              AUC    F1@0.5  F1*    threshold  ΔAUC vs S2  2·SE   folds better
# logistic regression   S2 (reference)           0.784  0.745   0.752  0.44        0.000       0.000  0/5
# logistic regression   S2 + customer history    0.785  0.747   0.752  0.46        +0.001      0.003  4/5
# k-NN                  S2 (reference)           0.770  0.738   0.740  0.41        0.000       0.000  0/5
# k-NN                  S2 + customer history    0.775  0.741   0.744  0.41        +0.005      0.005  5/5
#
# Logistic regression: +0.001 (2·SE 0.003), no gain. k-NN: +0.005 (2·SE 0.005), also not a clear gain.
# It also uses the target of earlier purchases, and in the test period the known outcomes would be
# more than a year old (last ones from February 2025). Left out of the final notebook.
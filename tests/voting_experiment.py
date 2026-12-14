# Extra experiments: wider random searches and voting, stacking and blending.
# We tested these on dev with the same nested time-ordered CV as the notebook, but did not use them in the 
# final model (see the end of Section 3.5 of the notebook).
#
# This file does not run on its own. To run it, paste the code into the notebook after Section 3.3.2,
# because it uses variables and functions defined there (X_dev, y_dev, FOLDS, TimeFolds, build_pipeline,
# make_preprocessor, S2_numeric, S2_categorical, model_results, search_space, thresholds, random_state, etc.).
#
# Part 1 takes a few seconds: soft vote of the tuned models, using their nested out-of-fold probabilities.
# Part 2 takes about 17 minutes: RandomizedSearchCV with 60 combinations per model, followed by voting, 
# stacking and blending of the tuned models, all inside the same outer folds.

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC


def fold_aucs(p):
    return np.array([roc_auc_score(y_dev[b], p[b]) for _, b in FOLDS])


def compare(name, p, reference):
    """Mean outer AUC, paired difference to the reference with 2·SE, and F1 at the best threshold."""
    d = fold_aucs(p) - fold_aucs(reference)
    seen = np.concatenate([b for _, b in FOLDS])
    f1_star = max(f1_score(y_dev[seen], p[seen] >= t) for t in thresholds)
    return {"": name, "AUC": fold_aucs(p).mean(), "ΔAUC vs L1": d.mean(), "2·SE": 2 * d.std(ddof=1) / np.sqrt(len(d)),
            "folds better": f"{(d > 0).sum()}/{len(d)}", "F1*": f1_star}


# ---------- Part 1: soft voting of the Section 3.3 models (average of the two probabilities) ----------
l1_oof = model_results["Logistic Regression (L1)"]["oof"]
rf_oof = model_results["Random Forest"]["oof"]
vote_oof = (l1_oof + rf_oof) / 2
display(pd.DataFrame([compare("L1", l1_oof, l1_oof), compare("Random Forest", rf_oof, l1_oof),
                      compare("vote L1 + RF", vote_oof, l1_oof)]).set_index("").round(4))
d = fold_aucs(vote_oof) - fold_aucs(rf_oof)
print(f"vote vs Random Forest: ΔAUC {d.mean():+.4f}, 2·SE {2 * d.std(ddof=1) / np.sqrt(len(d)):.4f}")

# Kaggle submission of the soft vote (L1 logistic regression + random forest).
# We made it before removing class_weight from the grids, so the models were slightly different from the final ones.
# Its public score was 0.79805, against 0.78758 for the L1 model at that time.
# We did not choose the final model by the Kaggle score, because that would mean using the test set to make decisions.
# The final choice was made on dev, with the rule of Section 3.3.2 (see the end of Section 3.5 of the notebook).

# ---------- Part 2: 60 random searches, then voting, stacking and blending ----------
def random_candidate(model):
    return build_pipeline(model, S2_numeric, S2_categorical)


scaler_options = [make_preprocessor(S2_numeric, S2_categorical, scaler=s) for s in (RobustScaler(), StandardScaler())]
random_space = {
    "LR-L1": (random_candidate(LogisticRegression(l1_ratio=1, solver="liblinear", random_state=random_state)),
              {"model__C": loguniform(0.01, 10), "model__class_weight": [None, "balanced"], "prep": scaler_options}),
    "LR-L2": (random_candidate(LogisticRegression(max_iter=5000)),
              {"model__C": loguniform(0.001, 10), "model__class_weight": [None, "balanced"], "prep": scaler_options}),
    "RF": (random_candidate(RandomForestClassifier(n_estimators=300, random_state=random_state)),
           {"model__max_features": ["sqrt", 0.15, 0.3, 0.5, 0.8], "model__min_samples_leaf": randint(3, 81),
            "model__max_depth": [None, 4, 6, 8, 12], "model__max_samples": [None, 0.5, 0.7, 0.9],
            "model__criterion": ["gini", "entropy"]}),
    "HGB": (random_candidate(HistGradientBoostingClassifier(early_stopping=False, random_state=random_state)),
            {"model__learning_rate": loguniform(0.01, 0.2), "model__max_iter": randint(50, 401),
             "model__max_leaf_nodes": [3, 4, 6, 8, 15, 31], "model__min_samples_leaf": randint(20, 151),
             "model__l2_regularization": loguniform(1e-3, 30)}),
    "SVC": (random_candidate(SVC(kernel="rbf", cache_size=256)),
            {"model__C": loguniform(0.01, 100), "model__gamma": loguniform(1e-4, 1),
             "model__class_weight": [None, "balanced"], "prep": scaler_options}),
    "MLP": (random_candidate(MLPClassifier(max_iter=500, random_state=random_state)),
            {"model__hidden_layer_sizes": [(8,), (16,), (32,), (64,), (16, 8)], "model__activation": ["relu", "tanh"],
             "model__alpha": loguniform(0.01, 30), "model__learning_rate_init": loguniform(3e-4, 1e-2), "prep": scaler_options}),
}


def score(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def nested_random(pipeline, distributions):
    oof, winners = np.full(len(y_dev), np.nan), []
    for a, b in FOLDS:
        search = RandomizedSearchCV(pipeline, distributions, n_iter=60, random_state=random_state, scoring="roc_auc",
                                    cv=TimeFolds(3), n_jobs=-1).fit(X_dev.iloc[a], y_dev[a])
        oof[b] = score(search, X_dev.iloc[b])
        winners.append(search.best_estimator_)
    return {"oof": oof, "winners": winners}


random_results = {n: nested_random(*space) for n, space in random_space.items()}
rows = [compare(f"{n} (60 draws)", r["oof"], l1_oof) for n, r in random_results.items()]


def combine(kind, members):
    """Members are the winners of each outer fold. Stacking: logistic meta-learner on time-ordered inner folds,
    members refitted on the whole block. Blending: members fitted on the earlier 75% of the block (with the
    90-day gap), meta-learner on the last 25%, members not refitted."""
    oof = np.full(len(y_dev), np.nan)
    for k, (a, b) in enumerate(FOLDS):
        X, y = X_dev.iloc[a].reset_index(drop=True), y_dev[a]
        winners = [random_results[m]["winners"][k] for m in members]
        if kind == "blend":
            cut = X[date].iloc[int(0.75 * len(X))]
            parts = [(np.where(X[date] + pd.Timedelta(days=90) < cut)[0], np.where(X[date] >= cut)[0])]
        else:
            parts = make_time_folds(X, 3)
        meta_X, meta_y = [], []
        for fit_rows, score_rows in parts:
            fitted = [clone(w).fit(X.iloc[fit_rows], y[fit_rows]) for w in winners]
            meta_X.append(np.column_stack([score(m, X.iloc[score_rows]) for m in fitted]))
            meta_y.append(y[score_rows])
        meta = LogisticRegression().fit(np.vstack(meta_X), np.concatenate(meta_y))
        final = fitted if kind == "blend" else winners
        oof[b] = meta.predict_proba(np.column_stack([score(m, X_dev.iloc[b]) for m in final]))[:, 1]
    return oof


combos = {"L1+RF": ["LR-L1", "RF"], "L1+HGB": ["LR-L1", "HGB"], "L1+RF+HGB": ["LR-L1", "RF", "HGB"],
          "L1+RF+MLP": ["LR-L1", "RF", "MLP"], "L1+RF+HGB+MLP": ["LR-L1", "RF", "HGB", "MLP"]}
for n, members in combos.items():
    rows.append(compare(f"vote {n}", np.mean([random_results[m]["oof"] for m in members], axis=0), l1_oof))
    rows += [compare(f"{kind} {n}", combine(kind, members), l1_oof) for kind in ("stack", "blend")]
display(pd.DataFrame(rows).set_index("").round(4))

# Results (4 outer folds, reference = L1 of Section 3.3, AUC 0.785).
# Part 1 with the current grids.
# Part 2 was run before class_weight was removed from the grids (the L1 AUC was 0.785 too).
#
# model                          AUC     ΔAUC vs L1  2·SE    folds better  F1*
# Random Forest (Section 3.3)    0.787   +0.002      0.006   3/4           0.741
# vote L1 + RF (Section 3.3)     0.790   +0.005      0.002   4/4           0.749
# LR-L1 (60 draws)               0.783   -0.002      0.002   0/4           0.743
# LR-L2 (60 draws)               0.786   +0.001      0.002   2/4           0.743
# RF (60 draws)                  0.787   +0.002      0.006   3/4           0.743
# HGB (60 draws)                 0.782   -0.003      0.006   1/4           0.742
# SVC (60 draws)                 0.787   +0.002      0.006   -             -
# MLP (60 draws)                 0.785   +0.000      0.003   2/4           0.743
# vote / stack L1+RF             0.789   +0.004      0.002   4/4           0.747-0.748
# vote / stack L1+RF+HGB+MLP     0.789   +0.004      0.001   4/4           0.747
# blend (any combination)        0.782-0.784  -0.003 to -0.001  inside 2·SE  1-2/4
# The wider searches gave no gain above 2·SE. The soft vote of L1 and RF was better than L1 in all four folds 
# (+0.005, 2·SE 0.002), but it was not different from the random forest alone (+0.003, 2·SE 0.004), so the
# selection rule of Section 3.3.2 would not choose it. The same happens with the stacks that include the RF.
# An earlier version of this vote, made before class_weight was removed from the grids, scored 0.79805 on the
# Kaggle public leaderboard. We kept the L1 model because it is simpler, its coefficients can be read, and the gain of
# is small and was picked among several combinations on the same four folds.

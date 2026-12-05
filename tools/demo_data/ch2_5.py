"""Precomputed data for the Section 2.5 demo (breast cancer diagnosis).

Follows Listing 2.5 of Ch2.5-case-study-breast-cancer-diagnosis.ipynb: 20 random 75/25
train/test splits of the breast cancer data, drawn from RandomState(4190), with bagging
(max_samples=0.5), random forests and ExtraTrees (bootstrap=True) of 2 to 19 trees, each tree
limited by max_leaf_nodes. The notebook runs ensemble size with max_leaf_nodes=8 and, separately,
max_leaf_nodes in [2, 4, 8, 16, 24, 32] with 10 trees; here every pair is run, so the reader can
pick both. Two changes from the notebook, both for repeatability:
- the random-forest model also gets random_state=rng (the notebook's second experiment does this,
  its first does not), and
- the random number generator restarts at seed 4190 for each max_leaf_nodes value, so every value
  sees the same 20 splits.
`BaggingClassifier(base_estimator=...)` is now `BaggingClassifier(estimator=...)`.
Feature importances are averaged over the 20 runs; for bagging they are the average of its trees'
importances, since BaggingClassifier does not report them.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score

N_RUNS = 20
N_ESTIMATOR_RANGE = list(range(2, 20, 1))
N_LEAF_RANGE = [2, 4, 8, 16, 24, 32]
METHODS = ["bag", "rf", "xt"]


def importances(clf, name):
    if name == "bag":
        return np.mean([t.feature_importances_ for t in clf.estimators_], axis=0)
    return clf.feature_importances_


def build():
    dataset = load_breast_cancer()
    X, y = dataset["data"], dataset["target"]
    n_features = X.shape[1]
    S, L = len(N_ESTIMATOR_RANGE), len(N_LEAF_RANGE)

    trn = {m: np.zeros((L, N_RUNS, S)) for m in METHODS}
    tst = {m: np.zeros((L, N_RUNS, S)) for m in METHODS}
    imp = {m: np.zeros((L, S, n_features)) for m in METHODS}

    for li, max_leaf_nodes in enumerate(N_LEAF_RANGE):
        rng = np.random.RandomState(seed=4190)
        for run in range(N_RUNS):
            X_trn, X_tst, y_trn, y_tst = train_test_split(X, y, test_size=0.25, random_state=rng)
            for j, n_estimators in enumerate(N_ESTIMATOR_RANGE):
                models = {
                    "bag": BaggingClassifier(estimator=DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes),
                                             n_estimators=n_estimators, max_samples=0.5, n_jobs=1, random_state=rng),
                    "rf": RandomForestClassifier(max_leaf_nodes=max_leaf_nodes,
                                                 n_estimators=n_estimators, n_jobs=1, random_state=rng),
                    "xt": ExtraTreesClassifier(max_leaf_nodes=max_leaf_nodes, bootstrap=True,
                                               n_estimators=n_estimators, n_jobs=1, random_state=rng),
                }
                for m in METHODS:
                    clf = models[m].fit(X_trn, y_trn)
                    trn[m][li, run, j] = 1 - accuracy_score(y_trn, clf.predict(X_trn))
                    tst[m][li, run, j] = 1 - accuracy_score(y_tst, clf.predict(X_tst))
                    imp[m][li, j] += importances(clf, m) / N_RUNS

    # Absolute correlation of each feature with the diagnosis, as in the notebook's Section 2.5.3
    label_corr = [abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(n_features)]

    return {
        "n_runs": N_RUNS,
        "n_train": len(y_trn),
        "n_test": len(y_tst),
        "n_estimators": N_ESTIMATOR_RANGE,
        "max_leaf_nodes": N_LEAF_RANGE,
        "methods": METHODS,
        "feature_names": list(dataset["feature_names"]),
        "label_corr": label_corr,
        # [method][leaf index][size index], mean over runs, as fractions
        "train_error": {m: trn[m].mean(axis=1) for m in METHODS},
        "test_error": {m: tst[m].mean(axis=1) for m in METHODS},
        "test_error_sd": {m: tst[m].std(axis=1) for m in METHODS},
        # [method][leaf index][size index][feature]
        "importance": {m: imp[m] for m in METHODS},
    }

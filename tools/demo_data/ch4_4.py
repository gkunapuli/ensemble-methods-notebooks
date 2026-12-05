"""Data for the Section 4.4 demo (handwritten digits with AdaBoost).

Follows Ch4.4-case-study-handwritten-digit-classification.ipynb: t-SNE embedding of the
digits to 2D (scaled to [0, 1]), a stratified 80/20 split with random_state=13, AdaBoost
with depth-2 trees, and the notebook's grid search over n_estimators and learning_rate
with 5-fold cross validation and balanced accuracy.

Differences from the notebook, needed so the file is the same on every build:
- TSNE gets random_state=13 (the notebook sets none).
- AdaBoostClassifier gets random_state=13 (the notebook sets none).

For each learning rate in the grid, one model with 500 trees is trained on the training
set. AdaBoost adds trees one at a time, so the first N trees of that model are exactly the
model with n_estimators=N; staged predictions give every setting in the grid.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import AdaBoostClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, make_scorer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 13
RATES = [0.6, 0.8, 1.0]
N_EST = [200, 300, 400, 500]
SNAPSHOTS = [1, 5, 10, 25, 50, 100, 200, 300, 400, 500]  # numbers of trees shown on the map
GRID = 64  # decision-region map resolution


def build():
    X, y = load_digits(return_X_y=True)
    Xemb = TSNE(n_components=2, init='pca', random_state=SEED).fit_transform(X)
    xMin, xMax = np.min(Xemb, axis=0), np.max(Xemb, axis=0)
    Xemb = (Xemb - xMin) / (xMax - xMin)

    idx = np.arange(len(y))
    itrn, itst = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    Xtrn, Xtst, ytrn, ytst = Xemb[itrn], Xemb[itst], y[itrn], y[itst]

    # Grid search, as in the notebook
    stump = DecisionTreeClassifier(max_depth=2)
    ensemble = AdaBoostClassifier(estimator=stump, random_state=SEED)
    scorer = make_scorer(balanced_accuracy_score, greater_is_better=True)
    search = GridSearchCV(ensemble, param_grid={'n_estimators': N_EST, 'learning_rate': RATES},
                          scoring=scorer, cv=5, n_jobs=-1, refit=True)
    search.fit(Xtrn, ytrn)
    cv = {f"{p['learning_rate']}_{p['n_estimators']}": s
          for p, s in zip(search.cv_results_['params'], search.cv_results_['mean_test_score'])}
    best = search.cv_results_['params'][search.best_index_]
    best_test_err = 1 - np.mean(search.best_estimator_.predict(Xtst) == ytst)

    # Region map grid over the unit square (the embedding is scaled to [0, 1])
    g = (np.arange(GRID) + 0.5) / GRID
    gx, gy = np.meshgrid(g, g)  # row j = y value, column i = x value
    G = np.c_[gx.ravel(), gy.ravel()]

    runs = {}
    Xall = Xemb
    for rate in RATES:
        model = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=500,
                                   learning_rate=rate, random_state=SEED).fit(Xtrn, ytrn)
        trn_err = [1 - np.mean(p == ytrn) for p in model.staged_predict(Xtrn)]
        tst_err = [1 - np.mean(p == ytst) for p in model.staged_predict(Xtst)]
        n_fit = len(model.estimators_)
        snaps = {}
        pts_stage = model.staged_predict(Xall)
        grid_stage = model.staged_predict(G)
        for t, (pp, pg) in enumerate(zip(pts_stage, grid_stage), start=1):
            if t in SNAPSHOTS:
                snaps[str(t)] = {'points': ''.join(map(str, pp)), 'grid': ''.join(map(str, pg))}
        runs[str(rate)] = {'trainErr': trn_err, 'testErr': tst_err, 'nTrees': n_fit, 'snapshots': snaps}

    test_set = np.zeros(len(y), dtype=int)
    test_set[itst] = 1
    # 8x8 images of the test digits only (values 0..16 as one hex-like character each: 0-9, a-g)
    digits = '0123456789abcdefg'
    images = {str(i): ''.join(digits[int(v)] for v in X[i]) for i in itst}

    return {
        'note': 'Built by tools/demo_data/ch4_4.py from the Ch4.4 notebook.',
        'X': Xemb, 'y': ''.join(map(str, y)), 'test': ''.join(map(str, test_set)),
        'nTrain': int(len(itrn)), 'nTest': int(len(itst)),
        'rates': RATES, 'nEstimators': N_EST, 'snapshots': SNAPSHOTS, 'grid': GRID,
        'cv': cv, 'best': best, 'bestTestErr': best_test_err,
        'runs': runs, 'images': images,
    }

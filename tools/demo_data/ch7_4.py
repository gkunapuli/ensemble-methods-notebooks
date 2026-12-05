"""Data for the Section 7.4 demo (demand forecasting on the bike sharing data).

The notebook Ch7.4-case-study-demand-prediction.ipynb tunes 18 models with grid and randomized searches.
The searches are slow, and the randomized ones have no fixed seed, so this script does not rerun them.

What is stored, and what is recomputed here:

* Stored: train and test MSE, MAE and R2 of all 18 models, from data/ch07/case-study-results.csv, which the
  notebook wrote when it was last run.
* Stored: the same metrics as printed in the book's Section 7.4 tables, an earlier run of the same code.
  They are typed in below from the book. Comparing the two runs shows how much a score moves between runs.
* Recomputed: the notebook's train/test split and the distribution of the target (casual riders per hour).
* Recomputed: the three GLMs (Listing 7.9). Their grid searches are deterministic and fast, so they are
  rerun exactly as in the notebook to check the stored CSV. Their test predictions are then bootstrapped
  (1,000 resamples of the test set, seed 42) to show how much a test score moves with the test sample alone.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor, Ridge, TweedieRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

# Model families, as grouped in the notebook's final figure (cell 26). The notebook's figure leaves out
# 'LGBM: Quantile'; it is kept here, in the gradient boosting family, because the stored results include it.
FAMILIES = [
    ('Linear models (GLMs)', ['GLM: Linear', 'GLM: Poisson', 'GLM: Tweedie']),
    ('Stacking', ['GLM Stack']),
    ('Random forest', ['RF: Squared Error', 'RF: Poisson']),
    ('Extra Trees', ['XT: Squared Error', 'XT: Poisson']),
    ('Gradient boosting (LightGBM)', ['LGBM: Squared Error', 'LGBM: Absolute Error', 'LGBM: Huber',
                                      'LGBM: Quantile', 'LGBM: Poisson', 'LGBM: Tweedie']),
    ('Newton boosting (XGBoost)', ['XGB: Squared Error', 'XGB: Pseudo Huber', 'XGB: Poisson', 'XGB: Tweedie']),
]

# Printed in the book, Section 7.4 (Train MSE, Train MAE, Train R2, Test MSE, Test MAE, Test R2)
BOOK = {
    'GLM: Linear': [1368.677, 24.964, 0.444, 1270.174, 23.985, 0.447],
    'GLM: Poisson': [1354.006, 21.726, 0.450, 1228.898, 20.641, 0.465],
    'GLM: Tweedie': [1383.374, 21.755, 0.438, 1254.304, 20.661, 0.454],
    'GLM Stack': [975.428, 19.011, 0.604, 927.214, 18.199, 0.596],
    'RF: Squared Error': [497.514, 12.530, 0.798, 487.923, 12.264, 0.788],
    'RF: Poisson': [566.552, 13.081, 0.770, 549.014, 12.684, 0.761],
    'XT: Squared Error': [567.141, 13.911, 0.770, 559.725, 13.700, 0.756],
    'XT: Poisson': [576.096, 13.946, 0.766, 566.706, 13.754, 0.753],
    'XGB: Squared Error': [134.926, 7.227, 0.945, 254.099, 9.475, 0.889],
    'XGB: Pseudo Huber': [335.578, 9.999, 0.864, 360.987, 11.274, 0.843],
    'XGB: Poisson': [181.602, 7.958, 0.926, 250.034, 8.958, 0.891],
    'XGB: Tweedie': [139.167, 6.958, 0.944, 231.110, 8.648, 0.899],
    'LGBM: Squared Error': [184.264, 8.293, 0.925, 260.745, 9.535, 0.887],
    'LGBM: Absolute Error': [302.753, 9.071, 0.877, 321.206, 9.756, 0.860],
    'LGBM: Huber': [744.769, 12.485, 0.698, 702.736, 12.204, 0.694],
    'LGBM: Quantile': [852.409, 18.726, 0.654, 815.393, 18.671, 0.645],
    'LGBM: Poisson': [223.913, 8.776, 0.909, 264.663, 9.215, 0.885],
    'LGBM: Tweedie': [182.309, 8.035, 0.926, 245.714, 8.939, 0.893],
}
METRICS = ['Train MSE', 'Train MAE', 'Train R2', 'Test MSE', 'Test MAE', 'Test R2']


def build():
    # ---- stored results ----
    stored = pd.read_csv('./data/ch07/case-study-results.csv')
    models = []
    for family, names in FAMILIES:
        for name in names:
            row = stored[stored.Method == name].iloc[0]
            models.append({'name': name, 'family': family,
                           'stored': {m: float(row[m]) for m in METRICS},
                           'book': dict(zip(METRICS, BOOK[name]))})

    # ---- the notebook's preprocessing (Listing 7.8) ----
    data = pd.read_csv('./data/ch07/bikesharing.csv')
    labels = data.columns.get_loc('casual')
    features = np.setdiff1d(np.arange(0, len(data.columns), 1), labels)
    trn, tst = train_test_split(data, test_size=0.2, random_state=42)
    Xtrn, ytrn = trn.values[:, features], trn.values[:, labels]
    Xtst, ytst = tst.values[:, features], tst.values[:, labels]
    preprocessor = StandardScaler().fit(Xtrn)
    Xtrn, Xtst = preprocessor.transform(Xtrn), preprocessor.transform(Xtst)

    counts, edges = np.histogram(ytrn, bins=25)
    lcounts, ledges = np.histogram(np.log(1 + ytrn), bins=25)

    # ---- GLMs, rerun exactly as in Listing 7.9 ----
    parameters = {'GLM: Linear': {'alpha': 10 ** np.arange(-4., 1.)},
                  'GLM: Poisson': {'alpha': 10 ** np.arange(-4., 1.)},
                  'GLM: Tweedie': {'alpha': 10 ** np.arange(-4., 1.), 'power': np.linspace(1.1, 1.9, num=5)}}
    glms = {'GLM: Linear': Ridge(), 'GLM: Poisson': PoissonRegressor(max_iter=1000),
            'GLM: Tweedie': TweedieRegressor(max_iter=1000)}
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(ytst), size=(1000, len(ytst)))
    recomputed = {}
    for name, glm in glms.items():
        tuner = GridSearchCV(glm, parameters[name], cv=5, refit=True).fit(Xtrn, ytrn)
        ptrn, ptst = tuner.best_estimator_.predict(Xtrn), tuner.best_estimator_.predict(Xtst)
        r2s = np.array([r2_score(ytst[b], ptst[b]) for b in boot_idx])
        maes = np.array([mean_absolute_error(ytst[b], ptst[b]) for b in boot_idx])
        recomputed[name] = {
            'best_params': {k: float(v) for k, v in tuner.best_params_.items()},
            'metrics': {'Train MSE': mean_squared_error(ytrn, ptrn), 'Train MAE': mean_absolute_error(ytrn, ptrn),
                        'Train R2': r2_score(ytrn, ptrn), 'Test MSE': mean_squared_error(ytst, ptst),
                        'Test MAE': mean_absolute_error(ytst, ptst), 'Test R2': r2_score(ytst, ptst)},
            'boot_r2_95': [float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))],
            'boot_mae_95': [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))],
        }
        stored_row = stored[stored.Method == name].iloc[0]
        recomputed[name]['max_abs_diff_vs_stored'] = float(max(abs(recomputed[name]['metrics'][m] - stored_row[m]) for m in METRICS))

    return {
        'families': [f for f, _ in FAMILIES],
        'models': models,
        'n': int(len(data)), 'n_features': int(len(features)), 'n_train': int(len(ytrn)), 'n_test': int(len(ytst)),
        'target': {'median': float(np.median(ytrn)), 'mean': float(np.mean(ytrn)), 'max': float(np.max(ytrn)),
                   'zeros_train': int(np.sum(ytrn == 0)), 'zeros_test': int(np.sum(ytst == 0)),
                   'hist': {'counts': counts.tolist(), 'edges': edges.tolist()},
                   'log_hist': {'counts': lcounts.tolist(), 'edges': ledges.tolist()}},
        'glm_recomputed': recomputed,
    }

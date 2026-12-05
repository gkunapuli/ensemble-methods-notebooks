"""Data for the Section 5.5 demo (document retrieval with LightGBM).

The notebook Ch5.5-case-study-document-retrieval.ipynb runs a 20-candidate randomized search with
5-fold cross validation for each of four LightGBM models. The DART search alone took about 17 minutes
when the notebook was last run, so this script does not repeat the searches. It reads the scores and
run times the notebook saved in data/LightGBMMetrics.pickle, and takes the best parameters from the
notebook's printed output.

It then refits each model once with its best parameters, on the notebook's data split and with the
notebook's early stopping settings, and records the validation log loss after every boosting round.
That single refit is what RandomizedSearchCV(refit=True) does at the end of the search, so its test
accuracy is checked against the stored test score.
"""
import pickle
import time

import numpy as np
import lightgbm as lgb
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Best parameters printed by the notebook (cells 7, 10, 13 and 16)
BEST = {
    'RF': dict(boosting_type='rf', bagging_fraction=0.5, bagging_freq=5, num_leaves=6),
    'GBDT': dict(boosting_type='gbdt', colsample_bytree=0.40423978313183045, learning_rate=0.25, min_child_samples=148,
                 min_child_weight=1, num_leaves=46, reg_alpha=10, reg_lambda=10, subsample=0.4930894746349534),
    'GOSS': dict(boosting_type='gbdt', data_sample_strategy='goss', learning_rate=0.25, min_child_samples=158,
                 min_child_weight=0.1, num_leaves=32, other_rate=0.4881899834786566, reg_alpha=1, reg_lambda=10,
                 top_rate=0.28140549728612524),
    'DART': dict(boosting_type='dart', colsample_bytree=0.9093482945596503, drop_rate=0.05, learning_rate=0.5,
                 num_leaves=18, reg_alpha=1, reg_lambda=0, subsample=0.76853031174863),
}


def build():
    with open('./data/LightGBMMetrics.pickle', 'rb') as handle:
        stored = pickle.load(handle)

    X, y = load_svmlight_file('./data/ch05/MQ2008/Querylevelnorm.txt')
    Xtrn, Xtst, ytrn, ytst = train_test_split(X, y, test_size=0.2, random_state=42)
    Xtrn, Xval, ytrn, yval = train_test_split(Xtrn, ytrn, test_size=0.2, random_state=42)

    models = {}
    for name, params in BEST.items():
        ens = lgb.LGBMClassifier(n_estimators=1000, max_depth=-1, metric='multi_logloss', random_state=42, verbose=-1, **params)
        start = time.time()
        ens.fit(Xtrn, ytrn, eval_metric='multi_logloss', eval_X=Xval, eval_y=yval, eval_names=['validation set'],
                callbacks=[lgb.early_stopping(25, verbose=False)])
        secs = time.time() - start
        curve = ens.evals_result_['validation set']['multi_logloss']
        models[name] = {
            'params': {k: v for k, v in params.items() if k != 'boosting_type'},
            'cv_acc': stored['cv_scores'][name], 'test_acc': stored['tst_scores'][name], 'run_time': stored['run_times'][name],
            'refit_test_acc': accuracy_score(ytst, ens.predict(Xtst)),
            'refit_rounds': len(curve), 'refit_best': int(ens.best_iteration_) if ens.best_iteration_ else len(curve),
            'refit_seconds': secs, 'val_logloss': curve,
        }

    classes, counts = np.unique(ytst, return_counts=True)
    return {
        'n': int(X.shape[0]), 'n_features': int(X.shape[1]),
        'n_train': int(Xtrn.shape[0]), 'n_val': int(Xval.shape[0]), 'n_test': int(Xtst.shape[0]),
        'test_class_share': dict(zip([str(int(c)) for c in classes], (counts / counts.sum()).tolist())),
        'models': models,
    }

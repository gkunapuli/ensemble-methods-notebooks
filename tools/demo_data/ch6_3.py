"""Data for the Section 6.3/6.4 and 6.5 demo (XGBoost in practice, and XGBoost vs LightGBM for document retrieval).

Follows Ch6.3and6.4-practical-boosting-with-XGBoost.ipynb on the breast cancer data:
- Section 6.3: 20 stumps with XGBClassifier and with xgb.train; test accuracy of both.
- Listing 6.5: training and validation error for 14 learning rates, 10-fold stratified CV, 10 stumps each.
- Listing 6.6 (xgb.cv): 10-fold cross-validated error over 60 rounds of depth-2 trees. The notebook runs it
  for one learning rate (0.25); here it runs for 0.25 and for each of the 14 learning rates of Listing 6.5.
- Listing 6.7: early stopping on one train/validation split, AUC as the metric. The 50-round model is
  trained once without early stopping to record the validation AUC and error after every round, and the
  notebook's early-stopped model is trained for every patience from 1 to 15.

Follows Ch6.5-case-study-document-retrieval.ipynb on LETOR MQ2008:
- The LightGBM results (RF, GBDT, GOSS, DART) are read from data/LightGBMMetrics.pickle, which Ch5.5 saved.
  They are not rerun: the DART search alone took about 17 minutes.
- The XGBoost randomized search (20 candidates, 5-fold CV) is rerun here; it took about 1.5 minutes on the
  machine that built this file. Its scores are checked against the notebook's printed output. The run time
  shown on the page is the one the notebook printed, so all five times come from notebook runs.
"""
import json
import pickle
import re
import time

import numpy as np
import xgboost as xgb
from scipy.stats import randint, uniform
from sklearn.datasets import load_breast_cancer, load_svmlight_file
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier


def practice():
    X, y = load_breast_cancer(return_X_y=True)
    Xtrn, Xtst, ytrn, ytst = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    # Section 6.3: the first XGBoost model, two ways
    ens = XGBClassifier(n_estimators=20, max_depth=1, objective='binary:logistic', verbosity=0)
    ens.fit(Xtrn, ytrn)
    acc_sklearn = accuracy_score(ytst, ens.predict(Xtst))
    ens2 = xgb.train({'max_depth': 1, 'objective': 'binary:logistic'}, xgb.DMatrix(Xtrn, label=ytrn), num_boost_round=20)
    acc_native = accuracy_score(ytst, (ens2.predict(xgb.DMatrix(Xtst)) >= 0.5).astype(int))

    # Listing 6.5: learning rate vs training and validation error
    n_folds = 10
    learning_rates = np.concatenate([np.linspace(0.02, 0.1, num=5), np.linspace(0.2, 1.8, num=9)])
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    trn_err = np.zeros((len(learning_rates), n_folds))
    val_err = np.zeros((len(learning_rates), n_folds))
    for i, rate in enumerate(learning_rates):
        for j, (trn, val) in enumerate(splitter.split(X, y)):
            gbm = XGBClassifier(n_estimators=10, max_depth=1, learning_rate=rate, verbosity=0)
            gbm.fit(X[trn, :], y[trn])
            trn_err[i, j] = (1 - accuracy_score(y[trn], gbm.predict(X[trn, :]))) * 100
            val_err[i, j] = (1 - accuracy_score(y[val], gbm.predict(X[val, :]))) * 100

    # Listing 6.6: xgb.cv, for the notebook's learning rate and for each rate above
    trn = xgb.DMatrix(Xtrn, label=ytrn)
    cv_rates = sorted(set([0.25] + [round(float(r), 2) for r in learning_rates]))
    cv_curves = []
    for rate in cv_rates:
        params = {'learning_rate': rate, 'max_depth': 2, 'objective': 'binary:logistic'}
        res = xgb.cv(params, trn, num_boost_round=60, nfold=10, metrics={'error'}, seed=42)
        cv_curves.append({k: (res[c] * 100).tolist() for k, c in
                          [('trn_mean', 'train-error-mean'), ('trn_std', 'train-error-std'),
                           ('val_mean', 'test-error-mean'), ('val_std', 'test-error-std')]})

    # Listing 6.7: early stopping on one split
    Xtrn, Xval, ytrn, yval = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    full = XGBClassifier(n_estimators=50, max_depth=2, objective='binary:logistic', eval_metric='auc')
    full.fit(Xtrn, ytrn, eval_set=[(Xval, yval)], verbose=False)
    auc = full.evals_result()['validation_0']['auc']
    val_err_round = [(1 - accuracy_score(yval, full.predict(Xval, iteration_range=(0, k)))) * 100 for k in range(1, 51)]
    auc_check = [roc_auc_score(yval, full.predict_proba(Xval, iteration_range=(0, k))[:, 1]) for k in (1, 8, 50)]
    early = []
    for patience in range(1, 16):
        ens = XGBClassifier(n_estimators=50, max_depth=2, objective='binary:logistic', eval_metric='auc',
                            early_stopping_rounds=patience)
        ens.fit(Xtrn, ytrn, eval_set=[(Xval, yval)], verbose=False)
        early.append({'patience': patience, 'trained': len(ens.evals_result()['validation_0']['auc']),
                      'kept': int(ens.best_iteration) + 1,
                      'val_err': (1 - accuracy_score(yval, ens.predict(Xval))) * 100})

    return {
        'n': int(X.shape[0]), 'n_features': int(X.shape[1]),
        'first_model_acc': {'XGBClassifier': acc_sklearn, 'xgb.train': acc_native},
        'learning_rates': learning_rates.tolist(),
        'lr_trn_err': trn_err.mean(axis=1).tolist(), 'lr_val_err': val_err.mean(axis=1).tolist(),
        'cv_rates': cv_rates, 'cv_curves': cv_curves,
        'es_n_train': int(len(ytrn)), 'es_n_val': int(len(yval)),
        'es_auc': auc, 'es_auc_check': auc_check, 'es_val_err': val_err_round, 'early': early,
    }


def retrieval():
    with open('./data/LightGBMMetrics.pickle', 'rb') as handle:
        metrics = pickle.load(handle)

    # The notebook's printed results for XGBoost (the cell that prints `metrics` after the search)
    nb = json.load(open('./Ch6.5-case-study-document-retrieval.ipynb'))
    printed = ''.join(''.join(o.get('text', '')) for c in nb['cells'] if c['cell_type'] == 'code' for o in c.get('outputs', []))
    nb_time = float(re.search(r"'run_times': \{[^}]*'XGB': ([0-9.]+)", printed).group(1))
    nb_cv = float(re.search(r"'cv_scores': \{[^}]*'XGB': np\.float64\(([0-9.]+)\)", printed).group(1))
    nb_tst = float(re.search(r"'tst_scores': \{[^}]*'XGB': ([0-9.]+)", printed).group(1))

    X, y = load_svmlight_file('./data/ch05/MQ2008/Querylevelnorm.txt')
    Xtrn, Xtst, ytrn, ytst = train_test_split(X, y, test_size=0.2, random_state=42)
    xgb_params = {'max_depth': randint(2, 10),
                  'learning_rate': 2**np.linspace(-6, 2, num=5),
                  'min_child_weight': [1e-2, 1e-1, 1, 1e1, 1e2],
                  'colsample_bytree': uniform(loc=0.4, scale=0.6),
                  'reg_alpha': [0, 1e-1, 1, 10, 100],
                  'reg_lambda': [0, 1e-1, 1, 10, 100]}
    start = time.time()
    model = XGBClassifier(booster='gbtree', objective='multi:softmax', eval_metric='merror', n_jobs=-1)
    cv = RandomizedSearchCV(estimator=model, param_distributions=xgb_params, n_iter=20, cv=5,
                            refit=True, random_state=42, verbose=0)
    cv.fit(Xtrn, ytrn, eval_set=[(Xtst, ytst)], verbose=False)
    rerun_time = time.time() - start
    rerun_tst = accuracy_score(ytst, cv.best_estimator_.predict(Xtst))
    assert abs(cv.best_score_ - nb_cv) < 1e-9 and abs(rerun_tst - nb_tst) < 1e-9, 'rerun differs from the notebook'

    models = {}
    for name in ['RF', 'GBDT', 'GOSS', 'DART']:
        models[name] = {'library': 'LightGBM', 'cv_acc': metrics['cv_scores'][name], 'test_acc': metrics['tst_scores'][name],
                        'run_time': metrics['run_times'][name]}
    models['XGB'] = {'library': 'XGBoost', 'cv_acc': float(cv.best_score_), 'test_acc': rerun_tst, 'run_time': nb_time,
                     'rerun_time': rerun_time,
                     'params': {k: (v.item() if hasattr(v, 'item') else v) for k, v in cv.best_params_.items()}}
    classes, counts = np.unique(ytst, return_counts=True)
    return {'n': int(X.shape[0]), 'n_features': int(X.shape[1]), 'n_train': int(Xtrn.shape[0]), 'n_test': int(Xtst.shape[0]),
            'test_class_share': dict(zip([str(int(c)) for c in classes], (counts / counts.sum()).tolist())),
            'models': models}


def build():
    return {'practice': practice(), 'retrieval': retrieval(), 'xgboost_version': xgb.__version__}

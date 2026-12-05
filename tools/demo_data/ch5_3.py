"""Data for the Section 5.3/5.4 demo (practical boosting with LightGBM).

Follows Ch5.3and5.4-practical-boosting-with-lightgbm.ipynb on the breast cancer data:
- Listing 5.5 (lgb.cv): 5-fold cross-validated cross entropy over 100 rounds. The notebook runs it
  for one learning rate (0.25); here it runs for each of the ten learning rates of Listing 5.4.
- Listing 5.4: training and validation error for ten learning rates, 10-fold stratified CV.
- Listing 5.6: early stopping on one train/validation split. The 50-round model is trained once
  without early stopping, and the per-round validation AUC and log loss and the training and
  validation error after each round are saved, so the page can apply early stopping for any
  patience. The notebook's own early-stopped runs (patience 1 to 9) are saved too, as a check.
- Listing 5.7: accuracy of the focal-loss model and the standard model on the validation set.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from scipy.special import expit
from lightgbm import LGBMClassifier, Dataset, cv


def focal_loss(ytrue, ypred, gamma=2.0):
    p = 1 / (1 + np.exp(-ypred))
    return -(1 - ytrue) * p**gamma * np.log(1 - p) - ytrue * (1 - p)**gamma * np.log(p)


def focal_loss_metric(ytrue, ypred):
    return 'focal_loss_metric', np.mean(focal_loss(ytrue, ypred)), False


def focal_loss_objective(ytrue, ypred):
    gamma = 2.0
    p = 1 / (1 + np.exp(-ypred))
    q = 1 - p
    grad = ((1 - ytrue) * (p**(gamma + 1) - gamma * p**gamma * q * np.log(q))
            + ytrue * (gamma * p * q**gamma * np.log(p) - q**(gamma + 1)))
    hess = ((1 - ytrue) * ((gamma + 1) * p**(gamma + 1) * q
                           + gamma * p**(gamma + 1) * q * (np.log(q) + 1)
                           - gamma**2 * p**gamma * q**2 * np.log(q))
            + ytrue * ((gamma + 1) * p * q**(gamma + 1)
                       + gamma * p * q**(gamma + 1) * (np.log(p) + 1)
                       - gamma**2 * p**2 * q**gamma * np.log(p)))
    return grad, hess


def build():
    X, y = load_breast_cancer(return_X_y=True)
    Xtrn, Xtst, ytrn, ytst = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    # Listing 5.4: learning rate vs training and validation error (10-fold stratified CV, 10 rounds)
    learning_rates = np.linspace(0.1, 1.0, num=10)
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    trn_err = np.zeros((10, 10))
    val_err = np.zeros((10, 10))
    for i, rate in enumerate(learning_rates):
        for j, (trn, val) in enumerate(splitter.split(X, y)):
            gbm = LGBMClassifier(boosting_type='gbdt', n_estimators=10, max_depth=1, learning_rate=rate, verbose=-1)
            gbm.fit(X[trn, :], y[trn])
            trn_err[i, j] = (1 - accuracy_score(y[trn], gbm.predict(X[trn, :]))) * 100
            val_err[i, j] = (1 - accuracy_score(y[val], gbm.predict(X[val, :]))) * 100

    # Listing 5.5: lgb.cv curves (5 folds, 100 rounds), one per learning rate
    cv_curves = []
    for rate in learning_rates:
        params = {'boosting_type': 'gbdt', 'learning_rate': float(rate), 'max_depth': 1,
                  'objective': 'cross_entropy', 'verbose': -1, 'seed': 42}
        res = cv(params, Dataset(Xtrn, label=ytrn), num_boost_round=100, nfold=5, stratified=True, shuffle=True, seed=42)
        cv_curves.append({'mean': res['valid cross_entropy-mean'], 'std': res['valid cross_entropy-stdv']})

    # Listing 5.6: early stopping on one split
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    full = LGBMClassifier(boosting_type='gbdt', n_estimators=50, max_depth=1, verbose=-1)
    full.fit(Xt, yt, eval_X=Xv, eval_y=yv, eval_metric='auc')
    ev = full.evals_result_['valid_0']
    per_round = {
        'auc': ev['auc'], 'logloss': ev['binary_logloss'],
        'trn_err': [(1 - accuracy_score(yt, full.predict(Xt, num_iteration=k))) * 100 for k in range(1, 51)],
        'val_err': [(1 - accuracy_score(yv, full.predict(Xv, num_iteration=k))) * 100 for k in range(1, 51)],
    }
    # The notebook's early-stopped runs, kept to check the page's early stopping rule against LightGBM
    check = []
    for rounds in range(1, 21):
        gbm = LGBMClassifier(boosting_type='gbdt', n_estimators=50, max_depth=1, early_stopping=int(rounds), verbose=-1)
        gbm.fit(Xt, yt, eval_X=Xv, eval_y=yv, eval_metric='auc')
        check.append({'rounds': rounds, 'trained': len(gbm.evals_result_['valid_0']['auc']),
                      'best': int(gbm.best_iteration_),
                      'trn_err': (1 - accuracy_score(yt, gbm.predict(Xt))) * 100,
                      'val_err': (1 - accuracy_score(yv, gbm.predict(Xv))) * 100})

    # Listing 5.7: focal loss vs the standard log loss, same settings
    focal = LGBMClassifier(objective=focal_loss_objective, learning_rate=0.25, n_estimators=20, max_depth=1, verbose=-1)
    focal.fit(Xt, yt, eval_X=Xv, eval_y=yv, eval_metric=focal_loss_metric)
    acc_focal = accuracy_score(yv, (expit(focal.predict(Xv, raw_score=True)) > 0.5).astype(float))
    standard = LGBMClassifier(boosting_type='gbdt', learning_rate=0.25, n_estimators=20, max_depth=1, verbose=-1)
    standard.fit(Xt, yt)
    acc_std = accuracy_score(yv, (expit(standard.predict(Xv, raw_score=True)) > 0.5).astype(float))

    return {
        'n': int(len(y)), 'n_train': int(len(yt)), 'n_val': int(len(yv)),
        'learning_rates': learning_rates, 'lr_trn_err': trn_err.mean(axis=1), 'lr_val_err': val_err.mean(axis=1),
        'cv_curves': cv_curves,
        'early': per_round, 'early_check': check,
        'focal': {'acc_focal': acc_focal, 'acc_standard': acc_std,
                  'correct_focal': int(round(acc_focal * len(yv))), 'correct_standard': int(round(acc_std * len(yv)))},
    }

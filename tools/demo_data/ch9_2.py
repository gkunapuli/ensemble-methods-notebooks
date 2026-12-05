"""Precomputed data for the Section 9.2/9.3 demo (global explainability on the bank marketing data).

Uses the models and data that Ch9.2-case-study-data-driven-marketing.ipynb saved in data/ch09/
(an XGBoost model and a random forest, trained on the bank marketing data with `duration` dropped).
Follows Ch9.3-black-box-methods-for-global-explainability.ipynb:
- Listing 9.5: permutation feature importance on the test set, scored with balanced accuracy and
  with recall, n_repeats=30, random_state=7. The notebook does this for XGBoost only; here it is
  also done for the random forest, with the same settings.
- Listing 9.6: partial dependence on the training set, kind='average', response_method='predict_proba'.
  The notebook plots four features for XGBoost; here every feature is computed for both models,
  with kind='both' so that a few individual (ICE) curves can be drawn too. The average is the same
  as kind='average' with the brute-force method.
The built-in feature importances (Ch9.2, Figure 9.6) are included for comparison.

To show readable values, the notebook's preprocessing (Listing 9.3) is repeated on the CSV file to
recover the category names and the MinMaxScaler ranges; the script checks that this reproduces the
saved training and test sets exactly.
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

CAT = ['default', 'housing', 'loan', 'contact', 'poutcome', 'job', 'marital', 'education', 'month', 'day_of_week']
NUM = ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'nr.employed', 'euribor3m']
N_ICE = 25  # individual curves kept per feature


def feature_info():
    """Repeat Listing 9.3 to get category names and scaler ranges, and check against the saved data."""
    df = pd.read_csv('./data/ch09/bank-additional-full.csv', sep=';').drop('duration', axis=1)
    y = df['y']
    X = df.drop('y', axis=1)
    Xtrn, Xtst, _, _ = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)
    dt = ColumnTransformer(transformers=[('categorical', Pipeline(steps=[('encoder', OrdinalEncoder())]), CAT),
                                         ('numerical', Pipeline(steps=[('scaler', MinMaxScaler())]), NUM)])
    A, B = dt.fit_transform(Xtrn), dt.transform(Xtst)
    with open('./data/ch09/bank_marketing_data.pickle', 'rb') as h:
        data = pickle.load(h)
    assert np.abs(A - data['Xtrn'].values).max() == 0 and np.abs(B - data['Xtst'].values).max() == 0
    enc = dt.named_transformers_['categorical'].named_steps['encoder']
    sc = dt.named_transformers_['numerical'].named_steps['scaler']
    info = []
    for f, cats in zip(CAT, enc.categories_):
        info.append({'name': f, 'type': 'cat', 'categories': [str(c) for c in cats]})
    for i, f in enumerate(NUM):
        info.append({'name': f, 'type': 'num', 'min': float(sc.data_min_[i]), 'max': float(sc.data_max_[i])})
    return info, data


def build():
    info, data = feature_info()
    with open('./data/ch09/bank_marketing_models.pickle', 'rb') as h:
        models = pickle.load(h)
    Xtrn, Xtst, ytst = data['Xtrn'], data['Xtst'], data['ytst']
    names = list(Xtrn.columns)
    assert names == [f['name'] for f in info]

    out = {'features': info, 'n_train': len(Xtrn), 'n_test': len(Xtst),
           'test_yes_rate': float(np.mean(ytst)), 'models': {}}
    rng = np.random.RandomState(0)
    ice_rows = np.sort(rng.choice(len(Xtrn), N_ICE, replace=False))
    for key in ['xgb', 'rf']:
        model = models[key]
        pred = model.predict(Xtst)
        m = {'accuracy': accuracy_score(ytst, pred),
             'balanced_accuracy': balanced_accuracy_score(ytst, pred),
             'recall': recall_score(ytst, pred),
             'builtin': model.feature_importances_.astype(float),
             'perm': {}, 'pdp': []}
        for metric in ['balanced_accuracy', 'recall']:
            r = permutation_importance(model, Xtst, ytst, scoring=metric, n_repeats=30, random_state=7)
            m['perm'][metric] = {'mean': r['importances_mean'], 'std': r['importances_std'],
                                 'repeats': r['importances']}  # [feature][repeat]: drop in score
        for f in names:
            r = partial_dependence(model, Xtrn, [f], kind='both', response_method='predict_proba', method='brute')
            m['pdp'].append({'grid': r['grid_values'][0], 'avg': r['average'][0],
                             'ice': r['individual'][0][ice_rows]})
        out['models'][key] = m
    # Distribution of each feature in the training set (on the PDP grid) for a rug under the curve
    out['train_values'] = {f: np.unique(Xtrn[f].values, return_counts=True)[1].tolist()
                           if info[i]['type'] == 'cat' else np.percentile(Xtrn[f].values, [5, 25, 50, 75, 95]).tolist()
                           for i, f in enumerate(names)}
    return out

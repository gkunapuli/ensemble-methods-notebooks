"""Precomputed data for the Section 9.4/9.5 demo (explaining one customer's prediction).

Follows Ch9.4and9.5-black-box-methods-for-local-explainability-and-glass-box-methods.ipynb, using
the XGBoost model and data that Ch9.2 saved in data/ch09/:
- Listing 9.9: LIME, with the notebook's LimeTabularExplainer settings (LIME's defaults: kernel width
  0.75 * sqrt(number of features), continuous features discretized into quartiles) and explain_instance
  defaults (10 features, 5,000 samples). Each weight is the effect of the customer's quartile range
  of a continuous feature, or of their category. The notebook does not
  fix LIME's random seed; here each customer is explained three times, with random_state 1, 2 and 3,
  to show how much LIME's answer moves between runs.
- Listing 9.10: TreeSHAP (shap.TreeExplainer) on the same model. Values are in log-odds.
- Listing 9.11: an Explainable Boosting Machine, trained exactly as in the notebook (positive
  examples weighted 5 to 1; interpret's default random_state=42). Its shape functions (main effects)
  and each customer's term contributions come from the trained model.

Customers: the notebook's test example 3104 (Listings 9.9 to 9.11), its three "interesting" test
examples (26, 14 and 1220, cell 5), and 9 more test customers drawn at random (seed 0) from each
of the four cells of XGBoost's confusion matrix, 40 in all.
"""
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import shap
from interpret.glassbox import ExplainableBoostingClassifier
from lime import lime_tabular
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

# Category names and scaler ranges come from the Section 9.2 data script
_spec = importlib.util.spec_from_file_location('ch9_2', Path(__file__).resolve().parent / 'ch9_2.py')
ch9_2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch9_2)

CAT = ch9_2.CAT
NOTEBOOK_EXAMPLES = [3104, 26, 14, 1220]
PER_CELL = 9
LIME_SEEDS = [1, 2, 3]


def build():
    info, data = ch9_2.feature_info()
    with open('./data/ch09/bank_marketing_models.pickle', 'rb') as h:
        models = pickle.load(h)
    xgb = models['xgb']
    Xtrn, ytrn, Xtst, ytst = data['Xtrn'], data['ytrn'], data['Xtst'], data['ytst']
    names = list(Xtrn.columns)

    proba = xgb.predict_proba(Xtst)[:, 1]
    pred = (proba >= 0.5).astype(int)
    rng = np.random.RandomState(0)
    rows = list(NOTEBOOK_EXAMPLES)
    for yv in [1, 0]:
        for pv in [1, 0]:
            cell = np.setdiff1d(np.where((ytst == yv) & (pred == pv))[0], rows)
            rows += sorted(rng.choice(cell, PER_CELL, replace=False).tolist())

    # LIME, as in Listing 9.9 (the explainer is rebuilt for each seed)
    cat_idx = np.array([CAT.index(f) for f in CAT])
    lime = {}
    for seed in LIME_SEEDS:
        explainer = lime_tabular.LimeTabularExplainer(Xtrn.values, feature_names=names,
                                                      class_names=['Sub?=NO', 'Sub?=YES'],
                                                      categorical_features=cat_idx,
                                                      categorical_names=CAT, random_state=seed)
        lime[seed] = []
        for r in rows:
            exp = explainer.explain_instance(Xtst.iloc[r].values, xgb.predict_proba)
            lime[seed].append({'w': [[int(j), float(v)] for j, v in exp.as_map()[1]],
                               'intercept': float(exp.intercept[1]), 'local_pred': float(exp.local_pred[0]),
                               'score': float(exp.score)})

    # TreeSHAP, as in Listing 9.10
    sv = shap.TreeExplainer(xgb, feature_names=names)(Xtst.iloc[rows].values)

    # EBM, as in Listing 9.11
    wts = np.full_like(ytrn, fill_value=1.0)
    wts[ytrn > 0] = 5.0
    feature_types = ['nominal' if f in CAT else 'continuous' for f in names]
    ebm = ExplainableBoostingClassifier(feature_names=names, feature_types=feature_types)
    ebm.fit(Xtrn, ytrn.astype(int), sample_weight=wts)
    ebm_pred = ebm.predict(Xtst)
    terms = ebm.eval_terms(Xtst.iloc[rows].values)
    g = ebm.explain_global()
    shapes = []
    for i, f in enumerate(names):
        s = g.data(i)
        if info[i]['type'] == 'cat':
            edges = [int(float(n)) for n in s['names']]  # category codes
        else:
            edges = [float(v) for v in s['names']]  # bin edges on the 0-1 scale
        shapes.append({'x': edges, 'score': s['scores'], 'lo': s['lower_bounds'], 'hi': s['upper_bounds']})

    customers = []
    for k, r in enumerate(rows):
        customers.append({
            'row': int(r), 'y': int(ytst[r]), 'x': Xtst.iloc[r].values,
            'xgb_p': float(proba[r]),
            'shap': sv.values[k], 'lime': [lime[s][k] for s in LIME_SEEDS],
            'ebm_terms': terms[k], 'ebm_p': float(ebm.predict_proba(Xtst.iloc[[r]])[0, 1]),
        })
    return {
        'features': info,
        'shap_base': float(np.ravel(sv.base_values)[0]),
        'lime_seeds': LIME_SEEDS,
        'xgb': {'accuracy': accuracy_score(ytst, pred), 'balanced_accuracy': balanced_accuracy_score(ytst, pred),
                'recall': recall_score(ytst, pred)},
        'ebm': {'accuracy': accuracy_score(ytst, ebm_pred), 'balanced_accuracy': balanced_accuracy_score(ytst, ebm_pred),
                'recall': recall_score(ytst, ebm_pred), 'intercept': float(ebm.intercept_[0]),
                'term_names': list(ebm.term_names_), 'term_features': [list(t) for t in ebm.term_features_],
                'term_importances': ebm.term_importances(), 'shapes': shapes},
        'customers': customers,
    }

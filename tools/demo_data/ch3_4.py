"""Precomputed data for the Section 3.4 demo (sentiment analysis by blending).

Follows Ch3.4-case-study-sentiment-analysis.ipynb: stop-word pruning to 5,000 words (Listing 3.11),
tf-idf (Listing 3.12), incremental PCA to 500 components (Listing 3.13), five level-1 models blended
by a neural network on a 20% validation split (Listing 3.14), then each model refit on the full
training set for the error summary (the notebook's last cells).

Differences from the notebook:
- The notebook sets no seeds. Here numpy's global seed is fixed, so every scikit-learn call that
  uses the default random state repeats exactly.
- The intermediate HDF5 files are not written; the same arrays are kept in memory.

The data ships as word counts, not review text, so each sample review is shown by the words the
model sees: its ten highest tf-idf words among the 5,000 kept (words of two or more letters), plus its
star rating.
"""
import re
import time

import nltk
import numpy as np
from sklearn.datasets import load_svmlight_files
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier

DATA = './data/ch03/'
SEED = 42


def prune_vocabulary(data_path, max_features=5000):  # Listing 3.11
    with open('{0}/imdb.vocab'.format(data_path), 'r', encoding='utf8') as vocab_file:
        vocabulary = vocab_file.read().splitlines()
    nltk.download('stopwords', quiet=True)
    stopwords = set(nltk.corpus.stopwords.words("english"))
    to_keep = [True if word not in stopwords else False for word in vocabulary]
    feature_ind = np.where(to_keep)[0]
    return feature_ind[:max_features], vocabulary


def blend_models(level1_estimators, level2_estimator, X, y, use_probabilities=False):  # Listing 3.14
    Xtrn, Xval, ytrn, yval = train_test_split(X, y, test_size=0.2)
    n_estimators = len(level1_estimators)
    n_samples = len(yval)
    Xmeta = np.zeros((n_samples, n_estimators))
    for i, (model, estimator) in enumerate(level1_estimators):
        estimator.fit(Xtrn, ytrn)
        Xmeta[:, i] = estimator.predict(Xval)
    Xmeta = np.hstack([Xval, Xmeta])
    level2_estimator.fit(Xmeta, yval)
    return {'level-1': level1_estimators, 'level-2': level2_estimator, 'use-proba': use_probabilities}


def predict_stacking(X, stacked_model):
    level1_estimators = stacked_model['level-1']
    n_samples, n_estimators = X.shape[0], len(level1_estimators)
    Xmeta = np.zeros((n_samples, n_estimators))
    for i, (model, estimator) in enumerate(level1_estimators):
        Xmeta[:, i] = estimator.predict(X)
    return stacked_model['level-2'].predict(np.hstack([X, Xmeta])), Xmeta


def build():
    t0 = time.time()
    np.random.seed(SEED)
    features, vocabulary = prune_vocabulary(DATA, max_features=5000)

    # Listing 3.12: labels from star ratings, tf-idf on the kept words
    files = ['{0}/{1}/labeledBow.feat'.format(DATA, s) for s in ['train', 'test']]
    Xtrn_bow, rtrn, Xtst_bow, rtst = load_svmlight_files(files)
    ytrn, ytst = (rtrn > 5).astype(float), (rtst > 5).astype(float)
    tfidf = TfidfTransformer()
    Ttrn = tfidf.fit_transform(Xtrn_bow[:, features])
    Ttst = tfidf.transform(Xtst_bow[:, features])
    print('tf-idf done', round(time.time() - t0, 1), 's')

    # Listing 3.13: incremental PCA in chunks of 1000
    pca = IncrementalPCA(n_components=500)
    chunk = 1000
    for i in range(0, Ttrn.shape[0] // chunk):
        pca.partial_fit(Ttrn[i * chunk:(i + 1) * chunk].toarray())
    Xtrn = np.vstack([pca.transform(Ttrn[i:i + chunk].toarray()) for i in range(0, Ttrn.shape[0], chunk)])
    Xtst = np.vstack([pca.transform(Ttst[i:i + chunk].toarray()) for i in range(0, Ttst.shape[0], chunk)])
    print('PCA done', round(time.time() - t0, 1), 's')

    estimators = [('rf', RandomForestClassifier(n_estimators=100, n_jobs=-1)),
                  ('xt', ExtraTreesClassifier(n_estimators=100, n_jobs=-1)),
                  ('lr', LogisticRegression(C=0.01, solver='lbfgs')),
                  ('bnb', BernoulliNB()),
                  ('svm', SGDClassifier(loss='hinge', penalty='l2', alpha=0.01, n_jobs=-1, max_iter=10, tol=None))]
    meta_estimator = MLPClassifier(hidden_layer_sizes=(128, 64, 32), alpha=0.001)

    stacked = blend_models(estimators, meta_estimator, Xtrn, ytrn)
    ypred_trn, _ = predict_stacking(Xtrn, stacked)
    ypred_tst, meta_tst = predict_stacking(Xtst, stacked)
    blend_trn_err = (1 - accuracy_score(ytrn, ypred_trn)) * 100
    blend_tst_err = (1 - accuracy_score(ytst, ypred_tst)) * 100
    print('blending done', round(time.time() - t0, 1), 's', blend_trn_err, blend_tst_err)

    # Scores of the blended model's own level-1 models on the test set (before the refit below)
    names = [m for m, _ in estimators]
    def scores(X):
        out = {}
        for m, est in estimators:
            out[m] = est.decision_function(X) if m == 'svm' else est.predict_proba(X)[:, 1]
        return out
    Xmeta_full = np.hstack([Xtst, meta_tst])
    p_stack = meta_estimator.predict_proba(Xmeta_full)[:, 1]
    s_tst = scores(Xtst)

    level1_acc = {m: float(accuracy_score(ytst, meta_tst[:, i])) for i, m in enumerate(names)}
    votes = meta_tst.sum(axis=1)
    all_agree = float(np.mean((votes == 0) | (votes == len(names))))
    majority = (votes >= 3).astype(float)
    majority_acc = float(accuracy_score(ytst, majority))
    stack_acc = float(accuracy_score(ytst, ypred_tst))

    # Pick a handful of test reviews, each showing a different situation
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(ytst))
    n_words = np.diff(Ttst.indptr)
    correct = meta_tst == ytst[:, None]
    n_right = correct.sum(axis=1)
    stack_right = ypred_tst == ytst
    kinds = [
        ('All five models agree, and they are right.', lambda i: n_right[i] == 5 and ytst[i] == 1),
        ('All five models agree, and they are right.', lambda i: n_right[i] == 5 and ytst[i] == 0),
        ('The models split 3 to 2. The blender sides with the majority.', lambda i: n_right[i] == 3 and stack_right[i]),
        ('Most models are wrong, but the blender gets it right.', lambda i: n_right[i] == 2 and stack_right[i]),
        ('Most models are wrong, but the blender gets it right.', lambda i: n_right[i] == 1 and stack_right[i]),
        ('Most models are right, but the blender gets it wrong.', lambda i: n_right[i] >= 3 and not stack_right[i]),
        ('Every model, and the blender, gets it wrong.', lambda i: n_right[i] == 0 and not stack_right[i]),
    ]
    picked, used = [], set()
    for note, test in kinds:
        for i in order:
            if i in used or not (20 <= n_words[i] <= 90):
                continue
            if test(i):
                used.add(i)
                row = Ttst[i]
                top = [j for j in np.argsort(-row.toarray().ravel())
                       if row[0, j] > 0 and re.fullmatch(r"[a-z][a-z'-]+", vocabulary[features[j]])][:10]
                picked.append({
                    'id': int(i), 'note': note, 'stars': int(rtst[i]), 'label': int(ytst[i]),
                    'words': [vocabulary[features[j]] for j in top],
                    'pred': {m: int(meta_tst[i, k]) for k, m in enumerate(names)},
                    'score': {m: float(s_tst[m][i]) for m in names},
                    'stack': float(p_stack[i]), 'stack_pred': int(ypred_tst[i]),
                })
                break
    print('picked', len(picked), 'reviews')

    # The notebook's error summary: each model refit on the full training set
    trn_err, tst_err, run_time = {}, {}, {}
    for m, est in estimators:
        s = time.time()
        est.fit(Xtrn, ytrn)
        run_time[m] = time.time() - s
        trn_err[m] = (1 - accuracy_score(ytrn, est.predict(Xtrn))) * 100
        tst_err[m] = (1 - accuracy_score(ytst, est.predict(Xtst))) * 100
        print(m, trn_err[m], tst_err[m], round(run_time[m], 1))
    trn_err['blend'], tst_err['blend'] = blend_trn_err, blend_tst_err
    print('total', round(time.time() - t0, 1), 's')

    return {
        'seed': SEED, 'n_train': int(len(ytrn)), 'n_test': int(len(ytst)), 'n_words': 5000, 'n_components': 500,
        'models': names,
        'train_error': trn_err, 'test_error': tst_err,
        'level1_test_accuracy': level1_acc, 'majority_test_accuracy': majority_acc, 'blend_test_accuracy': stack_acc,
        'all_agree': all_agree,
        'reviews': picked,
    }

"""Data for the Section 9.1 demo (glass-box and black-box models).

The models in this demo are trained live in the browser; this file only ships the two data sets
and the notebook's train/test splits (Ch9.1-glassbox-vs-blackbox-models.ipynb):
- Listing 9.1: Iris, train_test_split(test_size=0.15, random_state=3).
- Listing 9.2: breast cancer, standardized with StandardScaler on all 569 tumors, then
  train_test_split(test_size=0.15). The notebook does not fix this split's seed; here it is
  random_state=42. The raw measurements are shipped; the page standardizes them. As in the notebook,
  the labels are flipped (y = 1 - bc.target) so that 1 means malignant, a positive diagnosis.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split


def build():
    iris = load_iris()
    idx = np.arange(len(iris.target))
    itrn, itst = train_test_split(idx, test_size=0.15, random_state=3)
    # Same split as train_test_split(iris.data, iris.target, ...) with the same seed
    assert np.array_equal(train_test_split(iris.data, iris.target, test_size=0.15, random_state=3)[0], iris.data[itrn])

    bc = load_breast_cancer()
    idx = np.arange(len(bc.target))
    btrn, btst = train_test_split(idx, test_size=0.15, random_state=42)
    return {
        'iris': {'features': ['sepal length', 'sepal width', 'petal length', 'petal width'],
                 'classes': ['setosa', 'versicolor', 'virginica'],
                 'X': iris.data, 'y': iris.target, 'train': itrn, 'test': itst},
        'bc': {'features': list(bc.feature_names), 'classes': ['benign', 'malignant'],
               'X': bc.data, 'y': 1 - bc.target, 'train': btrn, 'test': btst},
    }

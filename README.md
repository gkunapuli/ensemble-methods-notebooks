# Jupyter Notebooks for "Ensemble Methods for Machine Learning"

This repository contains companion material: data, Python code and Jupyter notebooks for [Ensemble Methods for Machine Learning (Manning Publications)](https://www.manning.com/books/ensemble-methods-for-machine-learning). The code and notebooks are released under the [MIT license](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/LICENSE).

The notebooks are tested with Python 3.12 and the package versions pinned in [requirements.txt](requirements.txt). To set up an environment:

```
pip install -r requirements.txt
```

Changes since the book's publication are listed in [CHANGELOG.md](CHANGELOG.md).

## List of notebooks

* Chapter 1. Ensemble Methods: Hype or Halleujah?
    * [1.3. Fit vs. Complexity in Machine-Learning Models](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch1.3-fit-vs-complexity.ipynb)
    * [1.4. A Simple Model Averaging Ensemble](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch1.4-model-averaging-example.ipynb)
    
* Chapter 2. Homogeneous Parallel Ensembles: Bagging and Random Forests
   * [2.2, 2.3. Bagging and Random Forest](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch2.2and2.3-bagging-and-random-forest.ipynb)
   * [2.5. Case Study: Breast Cancer Diagnosis](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch2.5-case-study-breast-cancer-diagnosis.ipynb)

* Chapter 3: Heterogeneous Parallel Ensembles: Combining Strong Learners
   * [3.1 Base Estimators for Heterogeneous Ensembles](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch3.1-base-estimators-for-heterogeneous-ensembles.ipynb)
   * [3.2 Combining Predictions by Weighting](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch3.2-combining-predictions-by-weighting.ipynb)
   * [3.3 Combining Predictions by Meta-Learning](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch3.3-combining-predictions-by-meta-learning.ipynb)
   * [3.4 Case Study: Sentiment Analysis](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch3.4-case-study-sentiment-analysis.ipynb)


* Chapter 4: Sequential Ensembles: Boosting
   * [4.1, 4.2 AdaBoost: Adaptive Boosting](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch4.1and4.2-sequential-ensembles-and-Adaboost.ipynb)
   * [4.3 AdaBoost in Practice](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch4.3-AdaBoost-in-practice.ipynb)
   * [4.4 Case Study: Handwritten Digit Classification](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch4.4-case-study-handwritten-digit-classification.ipynb)
   * [4.5 LogitBoost: Boosting with the Logistic Loss](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch4.5-LogitBoost-boosting-with-the-logistic-loss.ipynb)

* Chapter 5: Sequential Ensembles: Gradient Boosting
   * [5.1 Gradient Descent for Minimization](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch5.1-gradient-descent-for-minimization.ipynb)
   * [5.2 Gradient Boosting: Gradient Descent + Boosting](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch5.2-gradient-boosting.ipynb)
   * [5.3, 5.4 LightGBM in Practice](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch5.3and5.4-practical-boosting-with-lightgbm.ipynb)
   * [5.5 Case Study: Document Retrieval](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch5.5-case-study-document-retrieval.ipynb)

* Chapter 6: Sequential Ensembles: Newton Boosting
   * [6.1 Newton's Method for Minimization](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch6.1-newtons-method-for-minimization.ipynb)
   * [6.2 Newton Boosting: Newton's Method + Boosting](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch6.2-newton-boosting.ipynb)
   * [6.3, 6.4 XGBoost in Practice](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch6.3and6.4-practical-boosting-with-XGBoost.ipynb)
   * [6.5 Case Study: Document Retrieval](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch6.5-case-study-document-retrieval.ipynb)

* Chapter 7: Learning with Continuous and Count Labels
	* [7.1 A Brief Review of Regression](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch7.1-regression.ipynb)
    * [7.2, 7.3 Parallel and Sequential Ensembles for Regression](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch7.2-and7.3-parallel-and-sequential-ensembles-for-regression.ipynb)
	* [7.4 Case Study: Demand Forecasting](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch7.4-case-study-demand-prediction.ipynb)

* Chapter 8: Learning with Categorical Features
	* [8.1, 8.2	Encoding and Training with Categorical Features with category_encoders & CatBoost](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch8.1and8.2-encoding-categorical-features_with_category_encoders_and_CatBoost.ipynb)
    * [8.3 Case Study: Income Prediction](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch8.3-case-study-income-prediction.ipynb)
	* [8.4 Encoding High-Cardinality String Features](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch8.4-high-cardinality-categories.ipynb)

* Chapter 9: Explaining Your Ensembles
	* [9.1 What is Interpretability? Black-Box vs. Glass-Box Models](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch9.1-glassbox-vs-blackbox-models.ipynb)
	* [9.2 Case Study: Data-driven Marketing](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch9.2-case-study-data-driven-marketing.ipynb)
	* [9.3 Black-Box Methods for Global Explainability](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch9.3-black-box-methods-for-global-explainability.ipynb)
	* [9.4, 9.5 Black-Box Methods for Local Explainability, Glass-Box Ensembles](https://github.com/gkunapuli/ensemble-methods-notebooks/blob/master/Ch9.4and9.5-black-box-methods-for-local-explainability-and-glass-box-methods.ipynb)

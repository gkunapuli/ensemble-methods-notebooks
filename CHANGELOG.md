# ChangeLog

Changes to the companion notebooks since the book's publication. Newest first.

## Unreleased

### Notebook fixes found while building the demos
- `Ch2.5`: `BaggingClassifier(base_estimator=...)` is now `estimator=` (it failed on current scikit-learn whenever the saved results were missing). `data/ErrorVsNumEstimators.pickle` and `data/ErrorVsNumLeaves.pickle` regenerated.
- `Ch3.2`: Listing 3.6 (entropy weighting) gives weight 0 to a model whose validation predictions are all one class (entropy 0), instead of dividing by zero.
- `Ch4.5`: Listing 4.5 (LogitBoost) keeps p within [1e-10, 1 − 1e-10], so z no longer divides by zero on noisy labels. Predictions and errors on the notebook's data are unchanged.
- `Ch6.2`: Listing 6.3's line search minimizes the regularized logistic loss being boosted, not the squared error to the labels. Previously the steps went to zero after about a dozen trees. Newton boosting and gradient boosting now both reach 8% test error (previously 8% and 12%).
- `Ch6.5`: `data/XGBoostMetrics.pickle` regenerated; the committed copy was from 2023.
- `Ch9.1`: Listing 9.2 flips the breast cancer labels so 1 means malignant. In scikit-learn's data 1 means benign, so the odds chart had every sign reversed.
- `Ch9.4`: Listing 9.9 uses LIME's default settings. With `kernel_width=75` and `discretize_continuous=False`, LIME gave nearly the same top features for every customer.

### Interactive demos
- Demos updated to match the notebook fixes: 6.2 (line search on the boosted loss; both methods reach 8% test error), 9.1 (breast cancer labels flipped so 1 is malignant), 9.4 (LIME with its default settings).
- Interactive demos for every remaining section, Chapters 2 to 9 (26 new pages, 28 in all; 6.3/6.4 and 6.5 share one demo, as do 9.2 and 9.3). Live demos train in the browser and were checked against scikit-learn or the notebook's own code; real-data demos use results precomputed by `tools/demo_data/` scripts or stored by the notebooks. Each page says where it differs from its notebook.
- The front page and README now link every section to its demo. The guided tour runs from 1.3 to 9.4/9.5 with previous and next links on every page.
- Links at the end of each demo wrap onto a second line on narrow screens.
- Shared groundwork for the remaining demos: `docs/assets/lib/ml2d.js` (2D datasets and learners: trees with sample weights and feature subsampling, logistic regression, k-NN; the tree matches scikit-learn's on the same data), new chart helpers in `docs/assets/lib/plot.js` (decision-boundary map, line chart, bar chart), class colors for both themes in `site.css`, a loader for precomputed data (`docs/assets/lib/data.js`), a builder for precomputed demo data (`tools/demo_data/build_demo_data.py`, writing to `docs/data/`), and a guide for building demos (`tools/DEMOS.md`). Existing demos are unchanged.
- Added a light/dark mode button to every page of the site. Pages follow the system setting until the reader picks a mode; the choice is remembered in that browser.
- New demo: Section 1.3, fit vs. complexity (`docs/demos/ch1.3-fit-vs-complexity.html`). Readers switch between a decision tree and a kernel model, turn complexity up and down, and watch training and test R² over 10 random splits. The tour now starts here; README and front page link to it.
- Shared in-browser learners and drawing helpers moved to `docs/assets/lib/` for reuse by all demos; the Section 1.4 demo now uses them (its results are unchanged).
- Added the website front page (`docs/index.html`): the book cover, a short introduction, a "Start the tour" link, and every section with links to its notebook and, where available, its demo. The demo page now links back to the front page and the chapter list.
- README reorganized: badges for the demo site, the book and the license; jump links to each chapter; a table per chapter linking every section to its notebook and, where available, its interactive demo. Fixed the spelling of "Hallelujah" in the Chapter 1 title.
- Added `docs/` for a GitHub Pages site of interactive demos, with a shared page style (light and dark themes).
- First demo: Section 1.4, model averaging (`docs/demos/ch1.4-model-averaging.html`). Six regressors train in the browser on a 1D curve; readers switch models in and out of the average, change the noise, draw new training data, and see test R² for every combination of models.

### Output fixes (December 2026)
- Restored plots missing from 20 notebooks (Ch1.3, Ch1.4, Ch3.1, Ch3.2, Ch3.3, Ch4.1/4.2, Ch4.3, Ch4.4, Ch4.5, Ch5.2, Ch5.3/5.4, Ch6.1, Ch6.2, Ch7.1, Ch7.2/7.3, Ch7.4, Ch9.1, Ch9.2, Ch9.3, Ch9.4/9.5). The earlier re-execution used a non-interactive matplotlib backend, so figures were not saved. These notebooks were re-executed in a fresh environment built from `requirements.txt`.
- `Ch2.5`: the row shuffle used for the data preview now uses a fixed seed (42).
- `Ch9.1`: `LogisticRegression` uses `max_iter=5000` so the saga solver converges (removes a `ConvergenceWarning`).
- `Ch9.2`: the train/test split uses `random_state=42`, so the saved data and models are reproducible. `data/ch09/*.pickle` regenerated; they no longer require `pyarrow` to load. Ch9.3 and Ch9.4/9.5 re-executed against them.
- `data/ch07/case-study-results.csv` regenerated by the re-run of Ch7.4.
- Removed local file paths from warning text in stored outputs (Ch1.4, Ch5.1, Ch5.2, Ch5.5).

### All notebooks
- Added an "Updated December 2026" note at the top of each notebook, listing that notebook's changes and linking here.

### Chapter 1
- Re-executed Chapter 1 notebooks with current libraries; stored outputs refreshed. No code changes were needed.

### Chapter 9
- `Ch9.1`: `np.row_stack` replaced with `np.vstack` (removed in NumPy 2); `LogisticRegression(penalty='l1')` replaced with `l1_ratio=1` (deprecated in scikit-learn 1.8); fixed invalid `\[` escape sequences in regular expressions.
- `Ch9.2`: XGBoost early stopping now uses a validation set split from the training data instead of the test set; removed `use_label_encoder=False`.
- `Ch9.2`: `data/ch09/bank_marketing_data.pickle` and `data/ch09/bank_marketing_models.pickle` regenerated (the old models pickle no longer loads with current scikit-learn). Ch9.3 and Ch9.4/9.5 explain the regenerated models.
- `Ch9.3`: fixed invalid `\[` escape sequences in regular expressions.
- `Ch9.4/9.5`: LIME `exp.show_in_notebook(...)` replaced with `display(HTML(exp.as_html(...)))` (LIME's helper fails with current IPython); the instance is passed as a NumPy array.
- `Ch9.4/9.5`: EBM `feature_types` use `'nominal'` instead of `'categorical'`; EBM is fit on integer labels; `feature_importances_` replaced with `term_importances()` and `term_names_` (current InterpretML).
- `Ch9.4/9.5`: SHAP GitHub link updated to `github.com/shap/shap`.
- Re-executed Chapter 9 notebooks with current libraries; stored outputs refreshed.

### Chapter 8
- `Ch8.1/8.2`: CatBoost early stopping (Listing 8.3) now uses a validation set split from the training data instead of the test set.
- `Ch8.3`: `pd.DataFrame.from_dict([res])` replaced with `pd.DataFrame([res])` (deprecated in pandas 3).
- `Ch8.3`: added `verbose=-1` to `LGBMClassifier` and `verbose=0` to `CatBoostClassifier` to suppress training logs.
- `Ch8.4`: `dirty_cat` replaced with `skrub` (dirty_cat was renamed and no longer imports with current scikit-learn); `SimilarityEncoder(similarity='ngram')` is now `SimilarityEncoder()` (skrub's SimilarityEncoder has no `similarity` parameter; it computes n-gram similarity).
- `Ch8.4`: `OneHotEncoder(sparse=False)` replaced with `OneHotEncoder(sparse_output=False)` (renamed in scikit-learn 1.2).
- `data/ch08/case-study-results.csv` regenerated by the re-run of Ch8.3.
- Re-executed Chapter 8 notebooks with current libraries; stored outputs refreshed.

### Chapter 7
- `Ch7.2/7.3`, `Ch7.4`: LightGBM `fit(eval_set=[(Xtst, ytst)])` replaced with `fit(eval_X=Xtst, eval_y=ytst)`. No early stopping is used, so the test set is only monitored.
- `Ch7.2/7.3`: `pd.DataFrame.from_dict([res])` replaced with `pd.DataFrame([res])` (deprecated in pandas 3).
- `Ch7.2/7.3`: commented out `plt.savefig` calls that wrote to a missing `./figures/` folder; auto-mpg URL comment now uses https.
- `Ch7.4`: added `verbose=-1` to the six `LGBMRegressor` calls (current LightGBM otherwise prints about 130,000 internal warnings; the notebook drops from 11 MB to 0.5 MB).
- `data/ch07/case-study-results.csv` regenerated by the re-run of Ch7.4.
- Re-executed Chapter 7 notebooks with current libraries; stored outputs refreshed.

### Chapter 6
- `Ch6.1`, `Ch6.2`: `cm.get_cmap` replaced with `plt.get_cmap`.
- `Ch6.2`: fixed invalid `\c` escape sequences and the typo "misclassifcation" in plot labels.
- `Ch6.3/6.4`: `ax.set_xticks(..., fontsize=12)` replaced with `set_xticks(...)` plus `tick_params(labelsize=12)` (current matplotlib rejects `fontsize` without labels).
- `Ch6.5`: removed `use_label_encoder=False` (no longer used by XGBoost).
- `data/LightGBMMetrics.pickle` regenerated from the updated Ch5.5 run, so Ch6.5 compares XGBoost against the corrected LightGBM results.
- `Ch6.5`: run-time axis label corrected from "Run Time (%)" to "Run Time (seconds)".
- `Ch6.5`: commented out `plt.savefig` calls that wrote to a missing `./figures/` folder.
- Re-executed Chapter 6 notebooks with current libraries; stored outputs refreshed.

### Chapter 5
- `Ch5.1`, `Ch5.2`: `cm.get_cmap` replaced with `plt.get_cmap`.
- `Ch5.2`: updated LightGBM GitHub link (repository moved to `lightgbm-org/LightGBM`).
- `Ch5.3/5.4`: `lgb.cv` result keys are now `'valid cross_entropy-mean'` and `'valid cross_entropy-stdv'` (LightGBM 4).
- `Ch5.3/5.4`: `fit(eval_set=[(Xval, yval)])` replaced with `fit(eval_X=Xval, eval_y=yval)` (`eval_set` deprecated in LightGBM 4.7).
- `Ch5.3/5.4`: `early_stopping` now receives a Python `int` (LightGBM 4 rejects NumPy integers).
- `Ch5.3/5.4`: the focal loss objective now uses closed-form gradient and Hessian instead of `scipy.misc.derivative` (removed from SciPy). Checked against finite differences.
- `Ch5.3/5.4`: fixed invalid `\g` escape sequence in a plot legend.
- `Ch5.5`: early stopping now uses a validation set split from the training data instead of the test set, so the test set is no longer used during model selection. Results differ from the book.
- `Ch5.5`: `fit(early_stopping_rounds=..., verbose=...)` replaced with `callbacks=[lgb.early_stopping(25), lgb.log_evaluation(100)]` (LightGBM 4).
- `Ch5.5`: `LGBMClassifier(boosting=...)` replaced with `boosting_type=...`; GOSS is now `boosting_type='gbdt', data_sample_strategy='goss'`.
- `Ch5.5`: added `verbose=-1` to the `LGBMClassifier` calls; current LightGBM otherwise prints hundreds of thousands of internal warnings during the searches.
- `Ch5.5`: commented out `plt.savefig` calls that wrote to a missing `./figures/` folder.
- Re-executed Chapter 5 notebooks with current libraries; stored outputs refreshed.

### Chapter 4
- `AdaBoostClassifier(base_estimator=...)` renamed to `estimator=...` (Ch4.1/4.2, Ch4.3, Ch4.4); Ch4.1/4.2 text updated to match.
- `algorithm='SAMME'` removed (Ch4.3, Ch4.4): scikit-learn 1.8 removed the `algorithm` parameter; SAMME is the only algorithm.
- `Ch4.1/4.2`: `algorithm='SAMME.R'` removed from the multi-class example; SAMME.R was removed in scikit-learn 1.6. A comment notes this.
- `Ch4.1/4.2`: `cm.get_cmap` replaced with `plt.get_cmap`; fixed invalid `\e` escape sequences in plot labels.
- `plot_utils.py`: `plot_2d_classifier` accepts `boundary_level` as a number or a list (current matplotlib rejects nested level lists).
- Re-executed Chapter 4 notebooks with current libraries; stored outputs refreshed.

### Chapter 3
- `Ch3.2`: Listing 3.7 (Dempster-Shafer combination) now follows the method it is based on, Rogova (1994) as presented by Kuncheva, Bezdek and Duin (2001), including the decision templates learned from the training set. The printed version used each estimator's probabilities directly, so a single estimator that output exactly 0 or 1 decided the prediction regardless of the others, and an estimator at 0 together with one at 1 produced a tie that always returned Class 0. Over 20 random splits, average test error went from 7.21% to 6.68%. The function now takes `Xtrn, ytrn` and is spelled `combine_using_Dempster_Shafer`; the explanation above the listing and the comparison figure are updated to match.
- `Ch3.2`, `Ch3.3`: `cm.get_cmap(...)` replaced with `plt.get_cmap(...)` (removed from `matplotlib.cm` in matplotlib 3.9).
- `Ch3.2`: updated link to Heskes (1997), "Selecting Weighting Factors in Logarithmic Opinion Pools".
- `Ch3.4`: data path `./data/Ch03/` corrected to `./data/ch03/` (failed on case-sensitive file systems).
- `Ch3.4`: `nltk.download('stopwords')` is now run instead of commented out; it does nothing if the corpus is already present.
- `Ch3.4`: updated scikit-learn naive Bayes API link.
- Re-executed Chapter 3 notebooks with current libraries; stored outputs refreshed.

### Chapter 2
- `Ch2.2and2.3`: `BaggingClassifier(base_estimator=...)` renamed to `estimator=...` (scikit-learn 1.4+).
- `plot_utils.py`: `cm.get_cmap(...)` replaced with `matplotlib.colormaps[...]` (removed in matplotlib 3.9). Shared by Chapters 2 to 6.
- Re-executed Chapter 2 notebooks with current libraries; stored outputs refreshed.

### Repository
- Removed committed `.ipynb_checkpoints/` folder and added a `.gitignore`.
- Removed duplicate notebook `Ch7.2and7.3-parallel-and-sequential-ensembles-for-regression.ipynb`; the README links `Ch7.2-and7.3-parallel-and-sequential-ensembles-for-regression.ipynb`.
- Removed stale backups `data/ErrorVsNumEstimators.pickle.bak`, `data/ErrorVsNumLeaves.pickle.bak`, `data/ch07/case-study-results-old.csv`.
- Replaced `dependencies.txt` with a pinned `requirements.txt` (Python 3.12).
- Updated README setup instructions.
- README notebook links now open GitHub's notebook view instead of nbviewer, which was returning "503: GitHub API rate limit exceeded".

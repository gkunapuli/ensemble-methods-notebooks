# ChangeLog

Changes to the companion notebooks since the book's publication. Newest first.

## Unreleased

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

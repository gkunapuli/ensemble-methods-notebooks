# ChangeLog

Changes to the companion notebooks since the book's publication. Newest first.

## Unreleased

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

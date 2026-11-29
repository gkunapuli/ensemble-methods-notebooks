# ChangeLog

Changes to the companion notebooks since the book's publication. Newest first.

## Unreleased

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

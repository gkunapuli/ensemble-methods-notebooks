# Building an interactive demo

The demos live in `docs/` and are served by GitHub Pages. Each one is a single page in `docs/demos/` with its own script in `docs/assets/`. Use `docs/demos/ch1.4-model-averaging.html` as the template for a new page.

## Files

| What | Where | Name |
|---|---|---|
| Page | `docs/demos/` | `chX.Y-short-name.html` |
| Page script | `docs/assets/` | `short-name.js` |
| Precomputed data (if any) | `docs/data/` | `chX_Y.json`, written by `tools/demo_data/chX_Y.py` |

Shared files (`docs/index.html`, `docs/assets/site.css`, `docs/assets/lib/*`, `README.md`, `CHANGELOG.md`) are changed only in their own pull request, not as part of a demo.

## Shared library

Load only what the page needs, after `theme.js`:

- `lib/ml.js` (`EM`): seeded random numbers (`mulberry32`, `gaussian`), 1D learners (`fitTree`, `fitKNN`, `fitKernel`, `fitPoly`, `fitMLP`), `r2`, `combinations`.
- `lib/ml2d.js` (`EM2D`): 2D data (`makeMoons`, `makeCircles`, `makeBlobs`, `makeXor`, `flipLabels`, `splitData`, `bootstrap`) and learners (`fitTreeND` with sample weights, feature subsampling and Gini or squared-error splits; `fitLogistic`; `fitKNN2D`), plus `accuracy` and `logLoss`. `fitTreeND` matches scikit-learn's `DecisionTreeClassifier` on the same data.
- `lib/plot.js` (`EMPlot`): `boundary` (decision-boundary map with points, optional highlighted points and per-point sizes for sample weights), `lineChart`, `barChart`, plus `el`, `cssVar` and `mix`.
- `lib/data.js` (`EMData`): `EMData.load('chX_Y')` fetches `docs/data/chX_Y.json`.

If a demo needs a learner or chart the library lacks, write it in the page script first. Move it into the library later, in its own pull request, once two demos need it.

## Look and feel

- Follow the 1.3 and 1.4 pages: hero title, numbered steps on the left, sticky figure on the right, links block at the end of the last step (notebook, previous and next demo, the book, all chapters).
- Colors come from the CSS variables in `site.css` (`--class0`, `--class1`, `--ensemble`, `--m-*`, `--plot-*`). No hard-coded colors, so light and dark themes both work. Redraw on the `em-themechange` event.
- Use fixed seeds so the page opens the same way every time.
- Motion should show something changing (a boosting round, a bootstrap draw). Respect `prefers-reduced-motion`.
- Must work at 390 px wide and with the keyboard.

## Writing

- Second person, plain English, short sentences. Titles say what the reader will see, not the method name.
- Every number or claim in the text must be true for what the page shows when it opens. Check each one against the running page. When a claim only holds on average, say so.
- If the demo differs from the notebook (different data, fewer features, a stand-in model), say how in an "About this demo" aside.

## Precomputed data

`tools/demo_data/chX_Y.py` defines `build()`, which returns a dict. It runs with the repository root as the working directory, so the notebook's data paths work. Reuse the notebook's code and seeds. Build with the environment from `requirements.txt`:

    python tools/demo_data/build_demo_data.py chX_Y

Keep each JSON file small (under about 300 KB). The builder rounds floats to five significant digits.

## Checks before a pull request

1. Open the page in light and dark themes, on desktop and at 390 px. No console errors.
2. For a live demo, compare its key numbers with the notebook on the same settings, or with scikit-learn on the same data, and record the comparison in the pull request.
3. Check every sentence of the copy against the page.

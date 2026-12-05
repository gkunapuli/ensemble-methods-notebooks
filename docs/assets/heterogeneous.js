// Shared code for the Chapter 3 demos (Sections 3.1 to 3.3): the notebook's two-moons data,
// six different base learners that run in the browser, the notebook's combination functions,
// and a decision-map painter with 0.5 contours.
// Requires lib/ml.js (EM), lib/ml2d.js (EM2D) and lib/plot.js (EMPlot).
(function () {
  'use strict';
  const { mulberry32, gaussian, solve, mean } = window.EM;
  const { fitTreeND, fitKNN2D } = window.EM2D;
  const { el, mix } = window.EMPlot;

  // ---------- data: scikit-learn's make_moons geometry, with the notebook's three-way split ----------
  function makeMoons(n, noise, seed) {
    const rng = mulberry32(seed), nOut = Math.floor(n / 2), nIn = n - nOut, X = [], y = [];
    for (let i = 0; i < nOut; i++) { const t = Math.PI * i / (nOut - 1); X.push([Math.cos(t), Math.sin(t)]); y.push(0); }
    for (let i = 0; i < nIn; i++) { const t = Math.PI * i / (nIn - 1); X.push([1 - Math.cos(t), 1 - Math.sin(t) - 0.5]); y.push(1); }
    X.forEach(x => { x[0] += noise * gaussian(rng); x[1] += noise * gaussian(rng); });
    return { X, y };
  }
  function shuffled(n, rng) {
    const idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    return idx;
  }
  // As in the notebook: 25% of the data for validation, then 25% of the rest for testing.
  // 600 points give 337 training, 150 validation and 113 test points.
  function notebookSplit(d, seed) {
    const rng = mulberry32(seed + 11), pick = ix => ({ X: ix.map(i => d.X[i]), y: ix.map(i => d.y[i]) });
    const a = shuffled(d.y.length, rng), nVal = Math.ceil(0.25 * a.length);
    const rest = a.slice(nVal), nTst = Math.ceil(0.25 * rest.length);
    return { val: pick(a.slice(0, nVal)), tst: pick(rest.slice(0, nTst)), trn: pick(rest.slice(nTst)) };
  }
  // Stratified k-fold indices (shuffled), like StratifiedKFold(shuffle=True)
  function stratifiedFolds(y, k, seed) {
    const rng = mulberry32(seed + 23), folds = Array.from({ length: k }, () => []);
    [0, 1].forEach(c => {
      const idx = y.map((v, i) => [v, i]).filter(p => p[0] === c).map(p => p[1]);
      shuffled(idx.length, rng).forEach((j, r) => folds[r % k].push(idx[j]));
    });
    return folds.map(f => f.sort((a, b) => a - b));
  }

  // ---------- learners: each returns f(x) -> probability of class 1 ----------
  const sig = z => 1 / (1 + Math.exp(-z));

  // Logistic regression with an unpenalized intercept, solved by Newton's method.
  // Minimizes C * sum(log loss) + 0.5 * |w|^2, the same objective as scikit-learn's LogisticRegression(C).
  function fitLogisticNewton(X, y, C = 1) {
    const d = X[0].length, n = y.length; let w = new Array(d + 1).fill(0); // w[d] is the intercept
    const z = x => w[d] + x.reduce((s, v, j) => s + v * w[j], 0);
    for (let it = 0; it < 50; it++) {
      const g = new Array(d + 1).fill(0), H = Array.from({ length: d + 1 }, () => new Array(d + 1).fill(0));
      for (let i = 0; i < n; i++) {
        const xi = X[i].concat([1]), p = sig(z(X[i])), r = C * (p - y[i]), s = C * p * (1 - p);
        for (let a = 0; a <= d; a++) { g[a] += r * xi[a]; for (let b = 0; b <= d; b++) H[a][b] += s * xi[a] * xi[b]; }
      }
      for (let a = 0; a < d; a++) { g[a] += w[a]; H[a][a] += 1; }
      H[d][d] += 1e-10;
      const step = solve(H, g);
      w = w.map((v, a) => v - step[a]);
      if (Math.max(...step.map(Math.abs)) < 1e-10) break;
    }
    const f = x => sig(z(x));
    f.coef = w.slice(0, d); f.intercept = w[d];
    return f;
  }

  // Kernel logistic regression with an RBF kernel exp(-gamma |x - x'|^2) plus a constant (for the bias).
  // Minimizes C * sum(log loss) + 0.5 * a'Ka by Newton's method: each step solves (C W K + I) delta = -(C (p - y) + a).
  function fitKernelLogistic(X, y, gamma = 1, C = 1) {
    const n = y.length, K = X.map(a => X.map(b => Math.exp(-gamma * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)) + 1));
    let alpha = new Array(n).fill(0);
    for (let it = 0; it < 30; it++) {
      const f = K.map(row => row.reduce((s, v, j) => s + v * alpha[j], 0)), p = f.map(sig);
      const A = K.map((row, i) => row.map((v, j) => C * p[i] * (1 - p[i]) * v + (i === j ? 1 : 0)));
      const rhs = p.map((pi, i) => -(C * (pi - y[i]) + alpha[i]));
      const step = solve(A, rhs);
      alpha = alpha.map((v, i) => v + step[i]);
      if (Math.max(...step.map(Math.abs)) < 1e-8) break;
    }
    return x => sig(X.reduce((s, xi, j) => s + alpha[j] * (Math.exp(-gamma * ((x[0] - xi[0]) ** 2 + (x[1] - xi[1]) ** 2)) + 1), 0));
  }

  // Gaussian naive Bayes (scikit-learn's GaussianNB with var_smoothing = 1e-9)
  function fitGaussianNB(X, y) {
    const d = X[0].length, all = X.map(x => x), eps = 1e-9 * Math.max(...Array.from({ length: d }, (_, j) => {
      const m = mean(all.map(x => x[j])); return mean(all.map(x => (x[j] - m) ** 2));
    }));
    const stats = [0, 1].map(c => {
      const Xc = X.filter((_, i) => y[i] === c), mu = Array.from({ length: d }, (_, j) => mean(Xc.map(x => x[j])));
      const v = mu.map((m, j) => mean(Xc.map(x => (x[j] - m) ** 2)) + eps);
      return { prior: Xc.length / X.length, mu, v };
    });
    const logp = (s, x) => Math.log(s.prior) + x.reduce((t, xj, j) => t - 0.5 * Math.log(2 * Math.PI * s.v[j]) - (xj - s.mu[j]) ** 2 / (2 * s.v[j]), 0);
    return x => { const a = logp(stats[0], x), b = logp(stats[1], x); return 1 / (1 + Math.exp(a - b)); };
  }

  // Random forest: bootstrap samples (as weights), one random feature per split (sqrt of 2 features), probabilities averaged
  function fitForest(X, y, nTrees, maxDepth, seed) {
    const rng = mulberry32(seed + 31), n = y.length, trees = [];
    for (let t = 0; t < nTrees; t++) {
      const w = new Array(n).fill(0);
      for (let i = 0; i < n; i++) w[Math.floor(rng() * n)] += 1;
      trees.push(fitTreeND(X, y, { maxDepth, weights: w, maxFeatures: 1, rng }));
    }
    return x => mean(trees.map(f => f(x)));
  }

  // The six base estimators. The notebook's SVM and Gaussian process are replaced by kernel logistic
  // regression (RBF kernel, gamma = 1) and plain logistic regression.
  const MODELS = [
    { id: 'dt', name: 'Decision tree', note: 'depth 5', color: '--m-dtr', fit: (X, y) => fitTreeND(X, y, { maxDepth: 5 }) },
    { id: 'rbf', name: 'RBF kernel', note: 'kernel logistic regression, γ = 1', color: '--m-krr', fit: (X, y) => fitKernelLogistic(X, y, 1, 1) },
    { id: 'lr', name: 'Logistic regression', note: 'linear', color: '--m-poly', fit: (X, y) => fitLogisticNewton(X, y, 1) },
    { id: '3nn', name: '3-nearest neighbors', note: 'k = 3', color: '--m-knn', fit: (X, y) => fitKNN2D(X, y, 3) },
    { id: 'rf', name: 'Random forest', note: '25 trees of depth 3', color: '--m-gpr', fit: (X, y, seed) => fitForest(X, y, 25, 3, seed) },
    { id: 'gnb', name: 'Gaussian naive Bayes', note: '', color: '--m-mlp', fit: (X, y) => fitGaussianNB(X, y) },
  ];

  // ---------- the notebook's combination functions (Section 3.2) ----------
  // Every function takes per-model probabilities P[m] (one number per example) and returns a 0/1 label per example.
  const hard = p => (p > 0.5 ? 1 : 0); // predict() of a probabilistic classifier
  // Weighted vote: np.round(dot(labels, w / sum(w))); a tie (exactly 0.5) rounds to 0, as does scipy's mode in majority vote.
  function weightedVote(labels, w) {
    const sw = w.reduce((a, b) => a + b, 0);
    return labels.map(row => (row.reduce((s, v, m) => s + v * w[m], 0) / sw > 0.5 + 1e-12 ? 1 : 0));
  }
  function entropy(labels) {
    const n = labels.length, c1 = labels.reduce((a, b) => a + b, 0), ps = [c1 / n, 1 - c1 / n].filter(p => p > 0);
    return -ps.reduce((s, p) => s + p * Math.log2(p), 0);
  }
  // Listing 3.4: weight = validation accuracy, normalized
  function accuracyWeights(valLabels, yval) {
    const m = valLabels[0].length, w = [];
    for (let j = 0; j < m; j++) w.push(mean(valLabels.map((row, i) => (row[j] === yval[i] ? 1 : 0))));
    const s = w.reduce((a, b) => a + b, 0); return w.map(v => v / s);
  }
  // Listing 3.6: weight = 1 / entropy of the model's predicted labels on the validation set, normalized
  function entropyWeights(valLabels) {
    const m = valLabels[0].length, w = [];
    for (let j = 0; j < m; j++) w.push(1 / entropy(valLabels.map(row => row[j])));
    const s = w.reduce((a, b) => a + b, 0); return w.map(v => v / s);
  }
  // Listing 3.7: Dempster-Shafer combination with decision templates (Rogova 1994, as in Kuncheva, Bezdek and Duin 2001).
  // trnP[i][m]: model m's P(y=1) on training example i. Returns templates and a function giving the full breakdown for one example.
  function dsTemplates(trnP, ytrn) {
    const m = trnP[0].length;
    return [0, 1].map(c => {
      const rows = trnP.filter((_, i) => ytrn[i] === c);
      return Array.from({ length: m }, (_, j) => { const p1 = mean(rows.map(r => r[j])); return [1 - p1, p1]; });
    });
  }
  function dsExplain(p, templates) { // p[m]: each model's P(y=1) for one example
    const models = p.map((p1, j) => {
      const profile = [1 - p1, p1];
      const raw = templates.map(T => 1 / (1 + (profile[0] - T[j][0]) ** 2 + (profile[1] - T[j][1]) ** 2));
      const s = raw[0] + raw[1], prox = raw.map(v => v / s);
      const belief = [0, 1].map(c => { const other = 1 - prox[1 - c]; return prox[c] * other / (1 - prox[c] * (1 - other)); });
      return { profile, prox, belief };
    });
    const support = [0, 1].map(c => models.reduce((s, d) => s * d.belief[c], 1));
    return { models, support, label: support[1] > support[0] ? 1 : 0 };
  }

  // ---------- drawing ----------
  const VIEW = { xr: [-1.8, 2.8], yr: [-1.35, 1.85] };
  // Paint a map from grid values (see gridValues): colorAt(i, j) -> CSS color for grid node (i, j).
  // Each node becomes one pixel centred on its position. Returns the scales.
  function paint(svg, nx, ny, colorAt, W, H) {
    const [x0, x1] = VIEW.xr, [y0, y1] = VIEW.yr;
    svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const sx = x => (x - x0) / (x1 - x0) * W, sy = y => H - (y - y0) / (y1 - y0) * H;
    if (colorAt) {
      const cv = document.createElement('canvas'); cv.width = nx; cv.height = ny;
      const ctx = cv.getContext('2d');
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { ctx.fillStyle = colorAt(i, j); ctx.fillRect(i, ny - 1 - j, 1, 1); }
      const dx = W / (nx - 1), dy = H / (ny - 1);
      el('image', { href: cv.toDataURL(), x: -dx / 2, y: -dy / 2, width: W + dx, height: H + dy, preserveAspectRatio: 'none' }, svg);
    }
    return { sx, sy };
  }
  // Values of f on a grid, for contours: grid.v[i][j] at x = x0 + i * dx, y = y0 + j * dy
  function gridValues(f, nx = 93, ny = 65) {
    const [x0, x1] = VIEW.xr, [y0, y1] = VIEW.yr, v = [];
    for (let i = 0; i < nx; i++) { const col = []; for (let j = 0; j < ny; j++) col.push(f([x0 + i / (nx - 1) * (x1 - x0), y0 + j / (ny - 1) * (y1 - y0)])); v.push(col); }
    return { v, nx, ny };
  }
  // Marching squares for the 0.5 level; returns an SVG path in the given scales
  function contourPath(grid, sx, sy, level = 0.5) {
    const { v, nx, ny } = grid, [x0, x1] = VIEW.xr, [y0, y1] = VIEW.yr;
    const X = i => x0 + i / (nx - 1) * (x1 - x0), Y = j => y0 + j / (ny - 1) * (y1 - y0);
    let d = '';
    const lerp = (a, b, va, vb) => a + (level - va) / (vb - va) * (b - a);
    for (let i = 0; i < nx - 1; i++) for (let j = 0; j < ny - 1; j++) {
      const a = v[i][j], b = v[i + 1][j], c = v[i + 1][j + 1], e = v[i][j + 1];
      const pts = [];
      if ((a > level) !== (b > level)) pts.push([lerp(X(i), X(i + 1), a, b), Y(j)]);
      if ((b > level) !== (c > level)) pts.push([X(i + 1), lerp(Y(j), Y(j + 1), b, c)]);
      if ((e > level) !== (c > level)) pts.push([lerp(X(i), X(i + 1), e, c), Y(j + 1)]);
      if ((a > level) !== (e > level)) pts.push([X(i), lerp(Y(j), Y(j + 1), a, e)]);
      for (let k = 0; k + 1 < pts.length; k += 2) d += `M${sx(pts[k][0]).toFixed(1)},${sy(pts[k][1]).toFixed(1)}L${sx(pts[k + 1][0]).toFixed(1)},${sy(pts[k + 1][1]).toFixed(1)}`;
    }
    return d;
  }
  function points(svg, X, y, sx, sy, css, r = 3.6, extra) {
    X.forEach((x, i) => el('circle', Object.assign({ cx: sx(x[0]).toFixed(1), cy: sy(x[1]).toFixed(1), r, fill: y[i] ? css('--class1') : css('--class0'), stroke: css('--bg'), 'stroke-width': 1 }, extra ? extra(i) : {}), svg));
  }
  // Shade for a probability, as in EMPlot.boundary
  function shade(css, p) {
    const t = Math.max(0, Math.min(1, p)), s = Math.abs(t - 0.5) * 2;
    return mix(css('--wash'), t >= 0.5 ? css('--class1') : css('--class0'), 0.15 + 0.45 * s);
  }
  const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  window.CH3 = {
    makeMoons, notebookSplit, stratifiedFolds, MODELS, hard,
    fitLogisticNewton, fitKernelLogistic, fitGaussianNB, fitForest,
    weightedVote, entropy, accuracyWeights, entropyWeights, dsTemplates, dsExplain,
    VIEW, paint, gridValues, contourPath, points, shade, reducedMotion,
  };
})();

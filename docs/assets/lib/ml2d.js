// 2D learners and data for the interactive demos (classification and regression on two features).
// Requires lib/ml.js (window.EM). Everything is seeded so results repeat.
(function () {
  'use strict';
  const { mulberry32, gaussian, mean } = window.EM;

  // ---------- 2D datasets: { X: [[x1, x2], ...], y: [0|1, ...] }, features roughly in [-1.5, 1.5] ----------
  function makeMoons(n, noise, seed) {
    const rng = mulberry32(seed), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, t = Math.PI * rng();
      const x = c === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
      X.push([(x[0] - 0.5) * 1.2 + noise * gaussian(rng), (x[1] - 0.25) * 1.2 + noise * gaussian(rng)]); y.push(c);
    }
    return { X, y };
  }
  function makeCircles(n, noise, seed, factor = 0.5) {
    const rng = mulberry32(seed), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, t = 2 * Math.PI * rng(), r = c === 0 ? 1.2 : 1.2 * factor;
      X.push([r * Math.cos(t) + noise * gaussian(rng), r * Math.sin(t) + noise * gaussian(rng)]); y.push(c);
    }
    return { X, y };
  }
  function makeBlobs(n, noise, seed) {
    const rng = mulberry32(seed), X = [], y = [], centers = [[-0.6, -0.5], [0.6, 0.5]];
    for (let i = 0; i < n; i++) {
      const c = i % 2;
      X.push([centers[c][0] + (0.35 + noise) * gaussian(rng), centers[c][1] + (0.35 + noise) * gaussian(rng)]); y.push(c);
    }
    return { X, y };
  }
  function makeXor(n, noise, seed) {
    const rng = mulberry32(seed), X = [], y = [];
    for (let i = 0; i < n; i++) {
      const a = 2.4 * rng() - 1.2, b = 2.4 * rng() - 1.2;
      X.push([a + noise * gaussian(rng), b + noise * gaussian(rng)]); y.push(a * b > 0 ? 1 : 0);
    }
    return { X, y };
  }
  // Flip a fraction of labels (label noise), seeded
  function flipLabels(y, frac, seed) {
    const rng = mulberry32(seed + 17);
    return y.map(v => (rng() < frac ? 1 - v : v));
  }
  function splitData(d, testFrac, seed) {
    const rng = mulberry32(seed + 5), n = d.y.length, idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const cut = Math.round(n * (1 - testFrac)), pick = ix => ({ X: ix.map(i => d.X[i]), y: ix.map(i => d.y[i]) });
    return { train: pick(idx.slice(0, cut)), test: pick(idx.slice(cut)) };
  }
  function bootstrap(n, rng) { return Array.from({ length: n }, () => Math.floor(rng() * n)); }

  // ---------- CART tree on d features ----------
  // opts: { maxDepth, minLeaf = 1, criterion: 'gini' | 'mse', weights, maxFeatures, rng }
  // Classification ('gini') leaves hold the weighted fraction of class 1; regression ('mse') leaves hold the weighted mean.
  function fitTreeND(X, y, opts = {}) {
    const n = y.length, d = X[0].length;
    const maxDepth = opts.maxDepth ?? 3, minLeaf = opts.minLeaf ?? 1, crit = opts.criterion || 'gini';
    const w = opts.weights || new Array(n).fill(1), rng = opts.rng || mulberry32(1);
    const maxF = Math.min(d, opts.maxFeatures || d);
    function leafValue(idx) {
      let sw = 0, s = 0; idx.forEach(i => { sw += w[i]; s += w[i] * y[i]; });
      return sw > 0 ? s / sw : 0;
    }
    function impurity(sw, s, s2) { // weighted impurity * total weight
      if (sw <= 0) return 0;
      if (crit === 'gini') { const p = s / sw; return sw * 2 * p * (1 - p); }
      return s2 - s * s / sw; // weighted sum of squared deviations
    }
    function build(idx, depth) {
      const value = leafValue(idx);
      if (depth >= maxDepth || idx.length < 2 * minLeaf) return { value };
      let feats = Array.from({ length: d }, (_, j) => j);
      if (maxF < d) { for (let i = d - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [feats[i], feats[j]] = [feats[j], feats[i]]; } feats = feats.slice(0, maxF); }
      let tot = { sw: 0, s: 0, s2: 0 };
      idx.forEach(i => { tot.sw += w[i]; tot.s += w[i] * y[i]; tot.s2 += w[i] * y[i] * y[i]; });
      const parent = impurity(tot.sw, tot.s, tot.s2);
      let best = null;
      for (const f of feats) {
        const s = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
        let L = { sw: 0, s: 0, s2: 0 };
        for (let k = 0; k < s.length - 1; k++) {
          const i = s[k]; L.sw += w[i]; L.s += w[i] * y[i]; L.s2 += w[i] * y[i] * y[i];
          if (k + 1 < minLeaf || s.length - k - 1 < minLeaf) continue;
          if (X[s[k]][f] === X[s[k + 1]][f]) continue;
          const imp = impurity(L.sw, L.s, L.s2) + impurity(tot.sw - L.sw, tot.s - L.s, tot.s2 - L.s2);
          if (!best || imp < best.imp - 1e-12) best = { imp, f, thr: (X[s[k]][f] + X[s[k + 1]][f]) / 2, k, s };
        }
      }
      if (!best || best.imp >= parent - 1e-12) return { value };
      return { f: best.f, thr: best.thr, value, left: build(best.s.slice(0, best.k + 1), depth + 1), right: build(best.s.slice(best.k + 1), depth + 1) };
    }
    const root = build(Array.from({ length: n }, (_, i) => i), 0);
    const predict = x => { let node = root; while (node.left) node = x[node.f] <= node.thr ? node.left : node.right; return node.value; };
    predict.root = root;
    return predict;
  }

  // ---------- logistic regression (2D or any d), plain gradient descent with L2 ----------
  function fitLogistic(X, y, opts = {}) {
    const d = X[0].length, iters = opts.iters || 500, lr = opts.lr || 0.5, l2 = opts.l2 ?? 1e-3, w = opts.weights || X.map(() => 1);
    let b = 0; const v = new Array(d).fill(0); const sw = w.reduce((a, c) => a + c, 0);
    const sig = z => 1 / (1 + Math.exp(-z));
    for (let t = 0; t < iters; t++) {
      const g = new Array(d).fill(0); let gb = 0;
      X.forEach((x, i) => { const r = w[i] * (sig(b + x.reduce((s, xj, j) => s + xj * v[j], 0)) - y[i]); gb += r; x.forEach((xj, j) => { g[j] += r * xj; }); });
      b -= lr * gb / sw; for (let j = 0; j < d; j++) v[j] -= lr * (g[j] / sw + l2 * v[j]);
    }
    const predict = x => sig(b + x.reduce((s, xj, j) => s + xj * v[j], 0));
    predict.coef = v; predict.intercept = b;
    return predict;
  }

  // ---------- k-NN classifier (probability of class 1) ----------
  function fitKNN2D(X, y, k) {
    return x => {
      const dists = X.map((xi, i) => [(xi[0] - x[0]) ** 2 + (xi[1] - x[1]) ** 2, y[i]]).sort((a, b) => a[0] - b[0]);
      return mean(dists.slice(0, k).map(p => p[1]));
    };
  }

  // ---------- metrics ----------
  const accuracy = (y, p, thr = 0.5) => mean(y.map((v, i) => ((p[i] >= thr ? 1 : 0) === v ? 1 : 0)));
  const logLoss = (y, p) => -mean(y.map((v, i) => { const q = Math.min(1 - 1e-12, Math.max(1e-12, p[i])); return v ? Math.log(q) : Math.log(1 - q); }));

  window.EM2D = { makeMoons, makeCircles, makeBlobs, makeXor, flipLabels, splitData, bootstrap, fitTreeND, fitLogistic, fitKNN2D, accuracy, logLoss };
})();

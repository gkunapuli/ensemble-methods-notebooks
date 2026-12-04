// Model averaging demo (Section 1.4). Shared by all three design directions.
// Six different regressors are trained in the browser on a 1D toy problem;
// their predictions are averaged, and R^2 is computed on held-out test points.
(function () {
  'use strict';

  // ---------- seeded randomness ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---------- data ----------
  const truth = x => Math.sin(2.4 * Math.PI * x) + 0.5 * Math.cos(9 * x) * x;
  function makeData(seed, n, noise) {
    const rng = mulberry32(seed), xs = [], ys = [];
    for (let i = 0; i < n; i++) {
      const x = rng();
      xs.push(x); ys.push(truth(x) + noise * gaussian(rng));
    }
    return { xs, ys };
  }

  // ---------- linear algebra ----------
  function solve(A, b) { // Gaussian elimination with partial pivoting
    const n = b.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = M[r][n];
      for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
      x[r] = s / M[r][r];
    }
    return x;
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

  // ---------- the six regressors ----------
  function fitTree(xs, ys, depth) {
    function build(idx, d) {
      const vals = idx.map(i => ys[i]), m = mean(vals);
      if (d === 0 || idx.length < 4) return { leaf: m };
      const s = idx.slice().sort((a, b) => xs[a] - xs[b]);
      let best = null, bestErr = Infinity;
      for (let k = 2; k <= s.length - 2; k++) {
        const L = s.slice(0, k).map(i => ys[i]), R = s.slice(k).map(i => ys[i]);
        const mL = mean(L), mR = mean(R);
        const err = L.reduce((e, v) => e + (v - mL) ** 2, 0) + R.reduce((e, v) => e + (v - mR) ** 2, 0);
        if (err < bestErr) { bestErr = err; best = k; }
      }
      const thr = (xs[s[best - 1]] + xs[s[best]]) / 2;
      return { thr, left: build(s.slice(0, best), d - 1), right: build(s.slice(best), d - 1) };
    }
    const root = build(xs.map((_, i) => i), depth);
    return x => { let n = root; while (n.leaf === undefined) n = x <= n.thr ? n.left : n.right; return n.leaf; };
  }
  function fitKNN(xs, ys, k) {
    return x => {
      const d = xs.map((xi, i) => [Math.abs(xi - x), ys[i]]).sort((a, b) => a[0] - b[0]);
      return mean(d.slice(0, k).map(p => p[1]));
    };
  }
  function fitKernel(xs, ys, gamma, alpha, center) {
    const off = center ? mean(ys) : 0;
    const K = xs.map(a => xs.map(b => Math.exp(-gamma * (a - b) ** 2)));
    K.forEach((r, i) => { r[i] += alpha; });
    const w = solve(K, ys.map(y => y - off));
    return x => off + xs.reduce((s, xi, i) => s + w[i] * Math.exp(-gamma * (xi - x) ** 2), 0);
  }
  function fitPoly(xs, ys, deg) {
    const z = x => 2 * x - 1, feats = x => Array.from({ length: deg + 1 }, (_, p) => z(x) ** p);
    const F = xs.map(feats), m = deg + 1;
    const A = Array.from({ length: m }, (_, i) => Array.from({ length: m }, (_, j) => F.reduce((s, f) => s + f[i] * f[j], 0) + (i === j ? 1e-6 : 0)));
    const b = Array.from({ length: m }, (_, i) => F.reduce((s, f, r) => s + f[i] * ys[r], 0));
    const w = solve(A, b);
    return x => feats(x).reduce((s, f, i) => s + f * w[i], 0);
  }
  function fitMLP(xs, ys, seed) { // 1-16-1 tanh network, full-batch Adam
    const H = 16, rng = mulberry32(seed + 7), n = xs.length;
    const P = { w1: [], b1: [], w2: [], b2: 0 };
    for (let h = 0; h < H; h++) { P.w1.push(gaussian(rng) * 3); P.b1.push(gaussian(rng) * 1.5); P.w2.push(gaussian(rng) * 0.3); }
    const keys = ['w1', 'b1', 'w2'], m = {}, v = {};
    keys.forEach(k => { m[k] = new Array(H).fill(0); v[k] = new Array(H).fill(0); });
    let mb = 0, vb = 0;
    const lr = 0.02, b1 = 0.9, b2 = 0.999, eps = 1e-8, l2 = 1e-3;
    for (let t = 1; t <= 1500; t++) {
      const g = { w1: new Array(H).fill(0), b1: new Array(H).fill(0), w2: new Array(H).fill(0) };
      let gb = 0;
      for (let i = 0; i < n; i++) {
        const a = P.w1.map((w, h) => Math.tanh(w * xs[i] + P.b1[h]));
        const out = a.reduce((s, ah, h) => s + ah * P.w2[h], P.b2);
        const d = 2 * (out - ys[i]) / n;
        gb += d;
        for (let h = 0; h < H; h++) {
          g.w2[h] += d * a[h];
          const da = d * P.w2[h] * (1 - a[h] * a[h]);
          g.w1[h] += da * xs[i]; g.b1[h] += da;
        }
      }
      keys.forEach(k => {
        for (let h = 0; h < H; h++) {
          const gr = g[k][h] + l2 * P[k][h];
          m[k][h] = b1 * m[k][h] + (1 - b1) * gr; v[k][h] = b2 * v[k][h] + (1 - b2) * gr * gr;
          P[k][h] -= lr * (m[k][h] / (1 - b1 ** t)) / (Math.sqrt(v[k][h] / (1 - b2 ** t)) + eps);
        }
      });
      mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb;
      P.b2 -= lr * (mb / (1 - b1 ** t)) / (Math.sqrt(vb / (1 - b2 ** t)) + eps);
    }
    return x => P.w1.reduce((s, w, h) => s + Math.tanh(w * x + P.b1[h]) * P.w2[h], P.b2);
  }

  const MODELS = [
    { id: 'dtr', name: 'Decision tree', note: 'depth 3', fit: (d) => fitTree(d.xs, d.ys, 3) },
    { id: 'knn', name: 'k-nearest neighbors', note: 'k = 4', fit: (d) => fitKNN(d.xs, d.ys, 4) },
    { id: 'krr', name: 'Kernel ridge', note: 'RBF kernel', fit: (d) => fitKernel(d.xs, d.ys, 60, 0.3, false) },
    { id: 'gpr', name: 'Gaussian process', note: 'RBF kernel', fit: (d) => fitKernel(d.xs, d.ys, 150, 0.1, true) },
    { id: 'mlp', name: 'Neural network', note: '16 hidden units', fit: (d, s) => fitMLP(d.xs, d.ys, s) },
    { id: 'poly', name: 'Polynomial', note: 'degree 4', fit: (d) => fitPoly(d.xs, d.ys, 4) },
  ];

  function r2(yTrue, yPred) {
    const m = mean(yTrue);
    const ssr = yTrue.reduce((s, y, i) => s + (y - yPred[i]) ** 2, 0);
    const sst = yTrue.reduce((s, y) => s + (y - m) ** 2, 0);
    return 1 - ssr / sst;
  }
  function combinations(arr, k) {
    if (k === 0) return [[]];
    if (arr.length < k) return [];
    const [h, ...t] = arr;
    return combinations(t, k - 1).map(c => [h, ...c]).concat(combinations(t, k));
  }

  // ---------- SVG helpers ----------
  const NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  // ---------- the demo ----------
  window.initModelAveraging = function (root) {
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const color = id => cssVar('--m-' + id);
    let ensColor, inkColor, gridColor, pointColor;
    function readTheme() {
      ensColor = cssVar('--ensemble'); inkColor = cssVar('--plot-ink');
      gridColor = cssVar('--plot-grid'); pointColor = cssVar('--plot-points');
    }

    const state = { seed: 23, noise: 0.3, on: new Set(MODELS.map(m => m.id)) };
    const q = s => root.querySelector(s);
    const fitSvg = q('[data-plot="fit"]'), comboSvg = q('[data-plot="combo"]');
    const chips = q('[data-role="models"]');

    MODELS.forEach(m => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'model-toggle'; b.dataset.id = m.id;
      b.setAttribute('aria-pressed', 'true');
      b.style.setProperty('--c', color(m.id));
      b.innerHTML = `<span class="swatch"></span><span class="mname">${m.name}</span><span class="mnote">${m.note}</span><span class="mscore" data-score="${m.id}"></span>`;
      b.addEventListener('click', () => {
        if (state.on.has(m.id) && state.on.size === 1) return; // keep at least one model
        state.on.has(m.id) ? state.on.delete(m.id) : state.on.add(m.id);
        b.setAttribute('aria-pressed', state.on.has(m.id));
        draw();
      });
      chips.appendChild(b);
    });

    q('[data-role="noise"]').addEventListener('input', e => {
      state.noise = +e.target.value; q('[data-out="noise"]').textContent = state.noise.toFixed(2); train();
    });
    q('[data-role="resample"]').addEventListener('click', () => { state.seed += 1; train(); });

    let cache = null;
    function train() {
      const data = makeData(state.seed, 40, state.noise);
      const test = makeData(state.seed + 1000, 200, state.noise);
      const grid = Array.from({ length: 160 }, (_, i) => i / 159);
      const preds = {}, testPreds = {};
      MODELS.forEach(m => {
        const f = m.fit(data, state.seed);
        preds[m.id] = grid.map(f); testPreds[m.id] = test.xs.map(f);
      });
      cache = { data, test, grid, preds, testPreds };
      draw();
    }

    function avg(ids, src, len) {
      return Array.from({ length: len }, (_, i) => mean(ids.map(id => src[id][i])));
    }

    function draw() {
      readTheme();
      const { data, test, grid, preds, testPreds } = cache;
      const ids = MODELS.map(m => m.id).filter(id => state.on.has(id));
      const ens = avg(ids, preds, grid.length);
      const ensTest = avg(ids, testPreds, test.xs.length);

      // scores
      MODELS.forEach(m => { q(`[data-score="${m.id}"]`).textContent = 'R² ' + r2(test.ys, testPreds[m.id]).toFixed(2); });
      const ensR2 = r2(test.ys, ensTest);
      const bestSingle = Math.max(...ids.map(id => r2(test.ys, testPreds[id])));
      q('[data-out="ens-r2"]').textContent = ensR2.toFixed(2);
      q('[data-out="best-r2"]').textContent = bestSingle.toFixed(2);
      q('[data-out="count"]').textContent = ids.length;

      // fit plot
      fitSvg.innerHTML = '';
      const W = 640, H = 360, pad = 28;
      fitSvg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = x => pad + x * (W - 2 * pad), sy = y => H / 2 - y * (H / 2 - pad) / 1.6;
      [-1.5, -0.75, 0, 0.75, 1.5].forEach(v => el('line', { x1: pad, x2: W - pad, y1: sy(v), y2: sy(v), stroke: gridColor, 'stroke-width': 1 }, fitSvg));
      data.xs.forEach((x, i) => el('circle', { cx: sx(x), cy: sy(data.ys[i]), r: 3.4, fill: pointColor }, fitSvg));
      const path = arr => 'M' + grid.map((x, i) => `${sx(x).toFixed(1)},${sy(Math.max(-1.75, Math.min(1.75, arr[i]))).toFixed(1)}`).join('L');
      ids.forEach(id => el('path', { d: path(preds[id]), fill: 'none', stroke: color(id), 'stroke-width': 1.6, opacity: 0.75 }, fitSvg));
      el('path', { d: path(ens), fill: 'none', stroke: ensColor, 'stroke-width': 4, 'stroke-linecap': 'round' }, fitSvg);

      // combination plot (all 6 models, every subset size), as in the notebook
      comboSvg.innerHTML = '';
      const CW = 640, CH = 220, cp = 36;
      comboSvg.setAttribute('viewBox', `0 0 ${CW} ${CH}`);
      const all = MODELS.map(m => m.id), stats = [];
      for (let k = 1; k <= all.length; k++) {
        const scores = combinations(all, k).map(c => r2(test.ys, avg(c, testPreds, test.xs.length)));
        const mu = mean(scores), sd = Math.sqrt(mean(scores.map(s => (s - mu) ** 2)));
        stats.push({ k, mu, sd, min: Math.min(...scores), max: Math.max(...scores) });
      }
      const lo = Math.min(...stats.map(s => s.min)) - 0.02, hi = Math.max(...stats.map(s => s.max)) + 0.02;
      const cx = k => cp + (k - 1) * (CW - 2 * cp) / 5, cy = v => CH - cp + 8 - (v - lo) / (hi - lo) * (CH - 2 * cp);
      const band = stats.map(s => `${cx(s.k)},${cy(s.mu + s.sd)}`).concat(stats.slice().reverse().map(s => `${cx(s.k)},${cy(s.mu - s.sd)}`));
      el('polygon', { points: band.join(' '), fill: ensColor, opacity: 0.18 }, comboSvg);
      el('polyline', { points: stats.map(s => `${cx(s.k)},${cy(s.mu)}`).join(' '), fill: 'none', stroke: ensColor, 'stroke-width': 2.5 }, comboSvg);
      stats.forEach(s => {
        el('circle', { cx: cx(s.k), cy: cy(s.mu), r: 4.5, fill: ensColor }, comboSvg);
        const t = el('text', { x: cx(s.k), y: CH - 6, 'text-anchor': 'middle', fill: inkColor, 'font-size': 13 }, comboSvg); t.textContent = s.k;
      });
      // the reader's current combination
      el('circle', { cx: cx(ids.length), cy: cy(ensR2), r: 7, fill: 'none', stroke: inkColor, 'stroke-width': 2 }, comboSvg);
      const lab = el('text', { x: cp - 30, y: cy(hi) + 4, fill: inkColor, 'font-size': 12 }, comboSvg); lab.textContent = hi.toFixed(2);
      const lab2 = el('text', { x: cp - 30, y: cy(lo) + 4, fill: inkColor, 'font-size': 12 }, comboSvg); lab2.textContent = lo.toFixed(2);
    }

    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (cache) draw(); });
    train();
  };
})();

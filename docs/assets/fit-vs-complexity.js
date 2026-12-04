// Fit vs. complexity demo (Section 1.3).
// A decision tree (complexity = depth) or a kernel model (complexity = C) is fit to noisy
// samples of sin(x)/x. Training and test R² are averaged over 10 random 75/25 splits,
// as in the notebook's validation curves.
(function () {
  'use strict';
  const { mulberry32, gaussian, mean, fitTree, fitKernel, r2 } = window.EM;
  const { el } = window.EMPlot;

  const truth = x => (x === 0 ? 1 : Math.sin(x) / x);
  function makeData(seed, outlier) {
    const rng = mulberry32(seed), n = 100, xs = [], ys = [];
    for (let i = 0; i < n; i++) {
      const x = -10 + 20 * i / (n - 1);
      xs.push(x); ys.push(truth(x) + 0.125 * gaussian(rng));
    }
    if (outlier) ys[n - 1] = -0.5; // the notebook's one very noisy point
    return { xs, ys };
  }
  function splits(seed, n, k) { // k random 75/25 train/test splits
    const rng = mulberry32(seed + 99), out = [];
    for (let s = 0; s < k; s++) {
      const idx = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      const cut = Math.round(n * 0.75);
      if (s === 0) { // the split drawn on the fit chart always trains on the noisy last point
        const at = idx.indexOf(n - 1);
        if (at >= cut) [idx[0], idx[at]] = [idx[at], idx[0]];
      }
      out.push({ trn: idx.slice(0, cut).sort((a, b) => a - b), tst: idx.slice(cut).sort((a, b) => a - b) });
    }
    return out;
  }

  const MODELS = {
    tree: {
      label: 'Maximum tree depth', values: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], start: 3,
      fmt: v => String(v), fit: (xs, ys, v) => fitTree(xs, ys, v, 2, 1), // scikit-learn defaults: split any node, leaves of 1
    },
    kernel: {
      label: 'C (weight on the loss)', values: Array.from({ length: 15 }, (_, i) => 10 ** (-3 + i * 0.5)), start: 6,
      fmt: v => String(v >= 1 ? +v.toPrecision(2) : +v.toPrecision(1)),
      fit: (xs, ys, v) => fitKernel(xs, ys, 0.75, 1 / v, true),
    },
  };

  window.initFitVsComplexity = function (root) {
    const q = s => root.querySelector(s);
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const state = { model: 'tree', pos: MODELS.tree.start, seed: 23, outlier: true };
    const slider = q('[data-role="complexity"]');

    root.querySelectorAll('[data-model]').forEach(b => b.addEventListener('click', () => {
      state.model = b.dataset.model; state.pos = MODELS[state.model].start;
      root.querySelectorAll('[data-model]').forEach(x => x.setAttribute('aria-pressed', x === b));
      compute();
    }));
    slider.addEventListener('input', () => { state.pos = +slider.value; draw(); });
    q('[data-role="outlier"]').addEventListener('change', e => { state.outlier = e.target.checked; compute(); });
    q('[data-role="resample"]').addEventListener('click', () => { state.seed += 1; compute(); });
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (cache) draw(); });

    let cache = null;
    function compute() {
      const m = MODELS[state.model], data = makeData(state.seed, state.outlier);
      const sp = splits(state.seed, data.xs.length, 10);
      const pick = (arr, ix) => ix.map(i => arr[i]);
      const curve = m.values.map(v => {
        const tr = [], te = [];
        sp.forEach(({ trn, tst }) => {
          const f = m.fit(pick(data.xs, trn), pick(data.ys, trn), v);
          tr.push(r2(pick(data.ys, trn), pick(data.xs, trn).map(f)));
          te.push(r2(pick(data.ys, tst), pick(data.xs, tst).map(f)));
        });
        return { train: mean(tr), test: mean(te) };
      });
      cache = { data, split: sp[0], curve };
      slider.max = m.values.length - 1; slider.value = state.pos;
      q('[data-out="label"]').textContent = m.label;
      draw();
    }

    function draw() {
      const m = MODELS[state.model], { data, split, curve } = cache, v = m.values[state.pos];
      const ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid'), pts = cssVar('--plot-points');
      const cModel = cssVar('--ensemble'), cTrain = cssVar('--m-gpr'), cTest = cssVar('--m-dtr');
      const pick = (arr, ix) => ix.map(i => arr[i]);
      const f = m.fit(pick(data.xs, split.trn), pick(data.ys, split.trn), v);
      const c = curve[state.pos];
      q('[data-out="value"]').textContent = m.fmt(v);
      q('[data-out="train"]').textContent = c.train.toFixed(2);
      q('[data-out="test"]').textContent = c.test.toFixed(2);
      const bestPos = curve.reduce((b, p, i) => (p.test > curve[b].test ? i : b), 0);
      q('[data-out="best"]').textContent = m.fmt(m.values[bestPos]);

      // fit plot
      const svg = q('[data-plot="fit"]'); svg.innerHTML = '';
      const W = 640, H = 340, pad = 26; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = x => pad + (x + 10) / 20 * (W - 2 * pad), sy = y => pad + (1.25 - y) / 1.9 * (H - 2 * pad);
      [-0.5, 0, 0.5, 1].forEach(t => el('line', { x1: pad, x2: W - pad, y1: sy(t), y2: sy(t), stroke: grid }, svg));
      const gx = Array.from({ length: 400 }, (_, i) => -10 + 20 * i / 399);
      const line = (fn, attrs) => el('path', Object.assign({ d: 'M' + gx.map(x => `${sx(x).toFixed(1)},${sy(Math.max(-0.62, Math.min(1.32, fn(x)))).toFixed(1)}`).join('L'), fill: 'none' }, attrs), svg);
      line(truth, { stroke: ink, 'stroke-width': 1.5, 'stroke-dasharray': '5 5' });
      split.tst.forEach(i => el('circle', { cx: sx(data.xs[i]), cy: sy(data.ys[i]), r: 3.6, fill: 'none', stroke: pts, 'stroke-width': 1.5 }, svg));
      split.trn.forEach(i => el('circle', { cx: sx(data.xs[i]), cy: sy(data.ys[i]), r: 3.4, fill: pts }, svg));
      line(f, { stroke: cModel, 'stroke-width': 3.5, 'stroke-linejoin': 'round' });

      // validation curve
      const cv = q('[data-plot="curve"]'); cv.innerHTML = '';
      const CW = 640, CH = 240, cp = 40; cv.setAttribute('viewBox', `0 0 ${CW} ${CH}`);
      const lo = Math.min(0, ...curve.map(p => p.test)), n = curve.length;
      const cx = i => cp + i * (CW - 2 * cp) / (n - 1), cy = s => cp - 18 + (1 - s) / (1 - lo) * (CH - 2 * cp);
      [0, 0.5, 1].filter(t => t >= lo).forEach(t => {
        el('line', { x1: cp, x2: CW - cp, y1: cy(t), y2: cy(t), stroke: grid }, cv);
        el('text', { x: cp - 8, y: cy(t) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, cv).textContent = t.toFixed(1);
      });
      el('line', { x1: cx(state.pos), x2: cx(state.pos), y1: cy(1) - 6, y2: cy(lo) + 6, stroke: ink, 'stroke-width': 1, 'stroke-dasharray': '3 4' }, cv);
      [['train', cTrain, 'circle'], ['test', cTest, 'rect']].forEach(([k, col, shape]) => {
        el('polyline', { points: curve.map((p, i) => `${cx(i)},${cy(p[k])}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 2.5 }, cv);
        curve.forEach((p, i) => shape === 'circle'
          ? el('circle', { cx: cx(i), cy: cy(p[k]), r: i === state.pos ? 6 : 4, fill: col }, cv)
          : el('rect', { x: cx(i) - (i === state.pos ? 6 : 4), y: cy(p[k]) - (i === state.pos ? 6 : 4), width: i === state.pos ? 12 : 8, height: i === state.pos ? 12 : 8, fill: col }, cv));
      });
      m.values.forEach((val, i) => { if (state.model === 'tree' || i % 2 === 0) el('text', { x: cx(i), y: CH - 8, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, cv).textContent = m.fmt(val); });
    }

    compute();
  };
})();

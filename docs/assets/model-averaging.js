// Model averaging demo (Section 1.4). Shared by all three design directions.
// Six different regressors are trained in the browser on a 1D toy problem;
// their predictions are averaged, and R^2 is computed on held-out test points.
(function () {
  'use strict';
  const { mulberry32, gaussian, mean, fitTree, fitKNN, fitKernel, fitPoly, fitMLP, r2, combinations } = window.EM;
  const { el } = window.EMPlot;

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

  const MODELS = [
    { id: 'dtr', name: 'Decision tree', note: 'depth 3', fit: (d) => fitTree(d.xs, d.ys, 3) },
    { id: 'knn', name: 'k-nearest neighbors', note: 'k = 4', fit: (d) => fitKNN(d.xs, d.ys, 4) },
    { id: 'krr', name: 'Kernel ridge', note: 'RBF kernel', fit: (d) => fitKernel(d.xs, d.ys, 60, 0.3, false) },
    { id: 'gpr', name: 'Gaussian process', note: 'RBF kernel', fit: (d) => fitKernel(d.xs, d.ys, 150, 0.1, true) },
    { id: 'mlp', name: 'Neural network', note: '16 hidden units', fit: (d, s) => fitMLP(d.xs, d.ys, s) },
    { id: 'poly', name: 'Polynomial', note: 'degree 4', fit: (d) => fitPoly(d.xs, d.ys, 4) },
  ];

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

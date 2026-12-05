// Income prediction case study demo (Section 8.3).
// Precomputed data (docs/data/ch8_3.json, built by tools/demo_data/ch8_3.py): category counts from the
// adult data, and the model scores stored by the notebook (data/ch08/case-study-results.csv).
(function () {
  'use strict';
  const { el, cssVar, canvas } = window.EMPlot;

  const ENS = [
    { id: 'RandomForestClassifier', name: 'Random forest' },
    { id: 'LGBMClassifier', name: 'LightGBM' },
    { id: 'XGBClassifier', name: 'XGBoost' },
    { id: 'CatBoostClassifier', name: 'CatBoost' },
  ];
  const ENC = [
    { id: 'OneHotEncoder', name: 'one-hot', color: '--m-gpr', shape: 'circle' },
    { id: 'OrdinalEncoder', name: 'ordinal', color: '--m-knn', shape: 'square' },
    { id: 'TargetEncoder', name: 'greedy target', color: '--m-krr', shape: 'diamond' },
    { id: '', name: 'ordered target statistics (built in)', color: '--m-mlp', shape: 'triangle' },
  ];
  const METRIC_NAMES = { 'Acc': 'accuracy', 'B Acc': 'balanced accuracy', 'F1': 'F1 score' };

  function marker(svg, shape, x, y, r, fill, stroke) {
    const a = { fill, stroke, 'stroke-width': 1.5 };
    if (shape === 'circle') return el('circle', { cx: x, cy: y, r, ...a }, svg);
    if (shape === 'square') return el('rect', { x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, ...a }, svg);
    if (shape === 'diamond') return el('polygon', { points: `${x},${y - r * 1.25} ${x + r * 1.25},${y} ${x},${y + r * 1.25} ${x - r * 1.25},${y}`, ...a }, svg);
    return el('polygon', { points: `${x},${y - r * 1.3} ${x + r * 1.2},${y + r * 0.9} ${x - r * 1.2},${y + r * 0.9}`, ...a }, svg);
  }

  window.initIncomePrediction = function (root, data) {
    const q = s => root.querySelector(s);
    const state = { metric: 'B Acc', split: 'Test', feature: 'workclass' };

    root.querySelectorAll('[data-metric]').forEach(b => b.addEventListener('click', () => { state.metric = b.dataset.metric; draw(); }));
    root.querySelectorAll('[data-split]').forEach(b => b.addEventListener('click', () => { state.split = b.dataset.split; draw(); }));
    const sel = q('[data-role="feature"]');
    data.features.forEach(f => { const o = document.createElement('option'); o.value = f.name; o.textContent = `${f.name} (${f.categories.length} categories)`; sel.appendChild(o); });
    sel.value = state.feature;
    sel.addEventListener('change', () => { state.feature = sel.value; draw(); });

    function drawScores() {
      const key = state.split + ' ' + state.metric, other = (state.split === 'Test' ? 'Train' : 'Test') + ' ' + state.metric;
      const ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid'), bg = cssVar('--wash');
      const svg = canvas(q('[data-plot="scores"]'), 640, 300);
      const vals = data.results.flatMap(r => [r[key], r[other]]);
      const lo = Math.floor(Math.min(...vals) * 100 - 1) / 100, hi = Math.ceil(Math.max(...vals) * 100 + 0.5) / 100;
      const L = 140, R = 620, T = 18, rowH = 62;
      const sx = v => L + (v - lo) / (hi - lo) * (R - L);
      const step = (hi - lo) > 0.08 ? 0.02 : 0.01;
      for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) {
        el('line', { x1: sx(t), x2: sx(t), y1: T - 6, y2: T + rowH * 4 - 10, stroke: grid }, svg);
        el('text', { x: sx(t), y: T + rowH * 4 + 6, 'text-anchor': 'middle', fill: ink, 'font-size': 15 }, svg).textContent = t.toFixed(2);
      }
      ENS.forEach((e, k) => {
        const y = T + k * rowH + rowH / 2 - 10;
        el('text', { x: L - 12, y: y + 5, 'text-anchor': 'end', fill: ink, 'font-size': 17, 'font-weight': 600 }, svg).textContent = e.name;
        const rows = data.results.filter(r => r.ensemble === e.id);
        rows.forEach(r => {
          const enc = ENC.find(c => c.id === r.encoder), off = (ENC.indexOf(enc) % 3 - 1) * 9, c = cssVar(enc.color);
          // faint marker: the other split, joined by a line
          el('line', { x1: sx(r[other]), x2: sx(r[key]), y1: y + off, y2: y + off, stroke: c, 'stroke-width': 1.5, opacity: 0.6 }, svg);
          marker(svg, enc.shape, sx(r[other]), y + off, 4, bg, c);
          marker(svg, enc.shape, sx(r[key]), y + off, 6.5, c, bg);
        });
      });
      // headline: best combination
      const best = data.results.reduce((a, r) => (r[key] > a[key] ? r : a));
      const e = ENS.find(x => x.id === best.ensemble), c = ENC.find(x => x.id === best.encoder);
      q('[data-out="big"]').textContent = best[key].toFixed(3);
      q('[data-out="bigtext"]').innerHTML = `best ${state.split === 'Test' ? 'test' : 'training'} ${METRIC_NAMES[state.metric]}:<br>${e.name}${best.encoder ? ' with ' + c.name + ' encoding' : ''}. Worst: <strong>${Math.min(...data.results.map(r => r[key])).toFixed(3)}</strong>`;
      q('[data-out="h-scores"]').textContent = `${state.split === 'Test' ? 'Test' : 'Training'} ${METRIC_NAMES[state.metric]} (small hollow markers: ${state.split === 'Test' ? 'training' : 'test'} set)`;
      root.querySelectorAll('[data-metric]').forEach(b => b.setAttribute('aria-pressed', b.dataset.metric === state.metric));
      root.querySelectorAll('[data-split]').forEach(b => b.setAttribute('aria-pressed', b.dataset.split === state.split));
    }

    function drawCounts() {
      const f = data.features.find(x => x.name === state.feature), show = Math.min(12, f.categories.length);
      const ink = cssVar('--plot-ink'), c0 = cssVar('--class0'), c1 = cssVar('--class1');
      const rowH = 24, W = 640, L = 170, R = 520, H = show * rowH + 10;
      const svg = canvas(q('[data-plot="counts"]'), W, H);
      const max = f.count[0];
      for (let i = 0; i < show; i++) {
        const y = 4 + i * rowH, n = f.count[i], pos = f.positive[i];
        const wAll = Math.max(1.5, n / max * (R - L)), wPos = pos / max * (R - L);
        el('text', { x: L - 8, y: y + 16, 'text-anchor': 'end', fill: ink, 'font-size': 13 }, svg).textContent = f.categories[i];
        el('rect', { x: L, y: y + 4, width: wAll, height: rowH - 8, fill: c0, rx: 2 }, svg);
        if (wPos > 0) el('rect', { x: L, y: y + 4, width: Math.max(1, wPos), height: rowH - 8, fill: c1, rx: 2 }, svg);
        el('text', { x: L + wAll + 6, y: y + 16, fill: ink, 'font-size': 12 }, svg).textContent = `${n.toLocaleString('en-US')} · ${(100 * pos / n).toFixed(0)}% >50K`;
      }
      const more = f.categories.length - show;
      q('[data-out="h-counts"]').innerHTML = `${f.name}: people per category, ${more > 0 ? 'top 12 of ' + f.categories.length : 'all ' + f.categories.length}` +
        ` <span class="key hi">>50K</span> <span class="key lo">≤50K</span>`;
    }

    function draw() { drawScores(); drawCounts(); }
    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

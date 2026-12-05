// Breast cancer case study demo (Section 2.5).
// Precomputed with tools/demo_data/ch2_5.py: bagging, random forests and ExtraTrees of 2 to 19 trees,
// each tree limited to 2 to 32 leaves, scored on 20 random train/test splits (Listing 2.5).
(function () {
  'use strict';
  const { el } = window.EMPlot;
  const METHODS = {
    bag: { name: 'Bagging', color: '--m-gpr', marker: 'circle' },
    rf: { name: 'Random forest', color: '--m-krr', marker: 'square' },
    xt: { name: 'ExtraTrees', color: '--m-mlp', marker: 'diamond' },
  };
  const TOP = 12;

  window.initBreastCancer = function (root) {
    const q = s => root.querySelector(s);
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sizeSlider = q('[data-role="size"]'), leafSlider = q('[data-role="leaves"]'), growBtn = q('[data-role="grow"]');
    let D = null, timer = null;
    const state = { method: 'rf', size: 10, leaf: 2 }; // leaf is an index into max_leaf_nodes (2 -> 8 leaves)

    root.querySelectorAll('[data-method]').forEach(b => b.addEventListener('click', () => {
      state.method = b.dataset.method;
      root.querySelectorAll('[data-method]').forEach(x => x.setAttribute('aria-pressed', x === b));
      draw();
    }));
    sizeSlider.addEventListener('input', () => { stopGrow(); state.size = +sizeSlider.value; draw(); });
    leafSlider.addEventListener('input', () => { state.leaf = +leafSlider.value; draw(); });
    growBtn.addEventListener('click', () => {
      if (timer) { stopGrow(); return; }
      const last = D.n_estimators[D.n_estimators.length - 1];
      if (reduceMotion.matches) { state.size = last; draw(); return; }
      state.size = D.n_estimators[0]; draw();
      growBtn.textContent = 'Stop'; growBtn.setAttribute('aria-pressed', 'true');
      timer = setInterval(() => { state.size += 1; draw(); if (state.size >= last) stopGrow(); }, 280);
    });
    function stopGrow() { clearInterval(timer); timer = null; growBtn.textContent = 'Grow from 2 to 19 trees'; growBtn.setAttribute('aria-pressed', 'false'); }
    window.addEventListener('em-themechange', () => { if (D) draw(); });
    let rz = null; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (D) drawImportance(); }, 150); });

    const pct = v => (v * 100).toFixed(1) + '%';

    function marker(svg, shape, x, y, r, attrs) {
      if (shape === 'square') return el('rect', Object.assign({ x: x - r, y: y - r, width: 2 * r, height: 2 * r }, attrs), svg);
      if (shape === 'diamond') return el('path', Object.assign({ d: `M${x},${y - r * 1.3}L${x + r * 1.3},${y}L${x},${y + r * 1.3}L${x - r * 1.3},${y}Z` }, attrs), svg);
      return el('circle', Object.assign({ cx: x, cy: y, r }, attrs), svg);
    }

    function drawCurves() {
      const svg = q('[data-plot="error"]'), ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid'), bg = cssVar('--wash');
      const W = 640, H = 300, pad = { l: 44, r: 14, t: 12, b: 34 }, sizes = D.n_estimators;
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const vals = Object.keys(METHODS).flatMap(m => D.test_error[m][state.leaf]).concat(D.train_error[state.method][state.leaf]);
      const hi = Math.ceil(Math.max(...vals) * 100 / 2) * 2 / 100, lo = 0;
      const cx = s => pad.l + (s - sizes[0]) / (sizes[sizes.length - 1] - sizes[0]) * (W - pad.l - pad.r);
      const cy = v => pad.t + (hi - v) / (hi - lo) * (H - pad.t - pad.b);
      const step = hi > 0.12 ? 0.04 : 0.02;
      for (let t = 0; t <= hi + 1e-9; t += step) {
        el('line', { x1: pad.l, x2: W - pad.r, y1: cy(t), y2: cy(t), stroke: grid }, svg);
        el('text', { x: pad.l - 6, y: cy(t) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = Math.round(t * 100) + '%';
      }
      sizes.forEach(s => { if (s % 2 === 0 || s === 19) el('text', { x: cx(s), y: H - 14, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = s; });
      el('text', { x: (pad.l + W - pad.r) / 2, y: H - 1, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = 'number of trees';
      el('line', { x1: cx(state.size), x2: cx(state.size), y1: pad.t, y2: H - pad.b, stroke: ink, 'stroke-dasharray': '3 4' }, svg);
      const pts = arr => arr.map((v, i) => `${cx(sizes[i]).toFixed(1)},${cy(v).toFixed(1)}`).join(' ');
      // the other methods first, faint, then the chosen one on top with its training error dashed
      const order = Object.keys(METHODS).filter(m => m !== state.method).concat([state.method]);
      order.forEach(m => {
        const cur = m === state.method, col = cssVar(METHODS[m].color);
        el('polyline', { points: pts(D.test_error[m][state.leaf]), fill: 'none', stroke: col, 'stroke-width': cur ? 3 : 1.6, opacity: cur ? 1 : 0.5 }, svg);
        if (cur) el('polyline', { points: pts(D.train_error[m][state.leaf]), fill: 'none', stroke: col, 'stroke-width': 2, 'stroke-dasharray': '6 5' }, svg);
        D.test_error[m][state.leaf].forEach((v, i) => {
          const big = cur && sizes[i] === state.size;
          marker(svg, METHODS[m].marker, cx(sizes[i]), cy(v), big ? 6.5 : cur ? 4 : 3, { fill: big ? col : bg, stroke: col, 'stroke-width': 1.6, opacity: cur ? 1 : 0.5 });
        });
      });
    }

    function drawImportance() {
      const svg = q('[data-plot="importance"]'), ink = cssVar('--plot-ink');
      const si = state.size - D.n_estimators[0], imp = D.importance[state.method][state.leaf][si];
      const corrRank = D.label_corr.map((c, i) => [c, i]).sort((a, b) => b[0] - a[0]).slice(0, 10).map(p => p[1]);
      const order = imp.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, TOP);
      const narrow = svg.clientWidth < 480, W = narrow ? 420 : 640, rowH = 24, labelW = narrow ? 165 : 190, H = TOP * rowH + 6, max = Math.max(0.32, order[0][0]), span = W - labelW - 56;
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const cTop = cssVar('--m-krr'), cRest = cssVar('--plot-points');
      order.forEach(([v, i], r) => {
        const y = 3 + r * rowH, isTop = corrRank.includes(i);
        el('text', { x: labelW - 8, y: y + rowH * 0.66, 'text-anchor': 'end', fill: ink, 'font-size': narrow ? 13 : 14 }, svg).textContent = D.feature_names[i];
        el('rect', { x: labelW, y: y + 4, width: Math.max(1, v / max * span), height: rowH - 8, rx: 3, fill: isTop ? cTop : cRest }, svg);
        el('text', { x: labelW + v / max * span + 6, y: y + rowH * 0.66, fill: ink, 'font-size': 13 }, svg).textContent = v.toFixed(3);
      });
      const top10 = imp.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 10).map(p => p[1]);
      q('[data-out="overlap"]').textContent = top10.filter(i => corrRank.includes(i)).length;
      q('[data-out="top-share"]').textContent = (order[0][0] * 100).toFixed(0) + '%';
      q('[data-out="top-name"]').textContent = D.feature_names[order[0][1]];
    }

    function draw() {
      const m = state.method, si = state.size - D.n_estimators[0], leaves = D.max_leaf_nodes[state.leaf];
      sizeSlider.value = state.size; leafSlider.value = state.leaf;
      q('[data-out="size"]').textContent = state.size;
      q('[data-out="leaves"]').textContent = leaves;
      q('[data-out="test"]').textContent = pct(D.test_error[m][state.leaf][si]);
      q('[data-out="train"]').textContent = pct(D.train_error[m][state.leaf][si]);
      q('[data-out="desc"]').textContent = `${METHODS[m].name}, ${state.size} trees of at most ${leaves} leaves`;
      Object.keys(METHODS).forEach(k => { q(`[data-out="te-${k}"]`).textContent = pct(D.test_error[k][state.leaf][si]); });
      drawCurves();
      drawImportance();
    }

    window.EMData.load('ch2_5').then(data => {
      D = data;
      sizeSlider.min = D.n_estimators[0]; sizeSlider.max = D.n_estimators[D.n_estimators.length - 1];
      leafSlider.max = D.max_leaf_nodes.length - 1;
      draw();
    }).catch(err => { q('[data-out="desc"]').textContent = err.message; });
  };
})();

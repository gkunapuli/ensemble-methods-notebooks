// Document retrieval case study demo (Section 5.5).
// Precomputed results (docs/data/ch5_5.json, built by tools/demo_data/ch5_5.py): the notebook's stored accuracy and
// search times for four LightGBM models, and each best model's validation log loss after every boosting round.
(function () {
  'use strict';
  const { el, cssVar } = window.EMPlot;
  const MODELS = [
    { id: 'RF', name: 'Random forest', c: '--m-krr' },
    { id: 'GBDT', name: 'GBDT', c: '--m-gpr' },
    { id: 'GOSS', name: 'GOSS', c: '--m-knn' },
    { id: 'DART', name: 'DART', c: '--m-mlp' },
  ];
  const pct = v => (v * 100).toFixed(1) + '%';

  window.initDocumentRetrieval = function (root, data) {
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const base = Math.max(...Object.values(data.test_class_share));
    const state = { sel: 'DART', round: 1000, anim: null };
    const color = m => cssVar(m.c);

    const chips = q('[data-role="models"]');
    MODELS.forEach(m => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'model-toggle'; b.dataset.id = m.id;
      b.setAttribute('aria-pressed', m.id === state.sel);
      b.style.setProperty('--c', `var(${m.c})`);
      b.innerHTML = `<span class="mname">${m.name}</span><span class="mscore">${pct(data.models[m.id].test_acc)}</span>`;
      b.addEventListener('click', () => { state.sel = m.id; chips.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); draw(); });
      chips.appendChild(b);
    });

    function drawScores() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), inkStrong = cssVar('--ink');
      const svg = q('[data-plot="scores"]'); svg.innerHTML = '';
      const W = 640, H = 440, lab = 110, r = 70; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      // accuracy: axis from 78% to 83%, as in the notebook's figure
      const lo = 0.78, hi = 0.83, ax = v => lab + (v - lo) / (hi - lo) * (W - lab - r);
      el('text', { x: lab, y: 16, fill: inkStrong, 'font-size': 14, 'font-weight': 600 }, svg).textContent = 'Accuracy (axis starts at 78%)';
      [0.78, 0.79, 0.80, 0.81, 0.82, 0.83].forEach(v => {
        el('line', { x1: ax(v), x2: ax(v), y1: 26, y2: 206, stroke: gridC }, svg);
        el('text', { x: ax(v), y: 222, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = Math.round(v * 100) + '%';
      });
      MODELS.forEach((m, i) => {
        const d = data.models[m.id], y = 32 + i * 44, sel = m.id === state.sel;
        el('text', { x: lab - 8, y: y + 22, 'text-anchor': 'end', fill: sel ? inkStrong : ink, 'font-size': 14, 'font-weight': sel ? 700 : 400 }, svg).textContent = m.name;
        el('rect', { x: lab, y: y + 2, width: ax(d.cv_acc) - lab, height: 14, fill: color(m), opacity: 0.45, rx: 2 }, svg);
        el('rect', { x: lab, y: y + 18, width: ax(d.test_acc) - lab, height: 16, fill: color(m), rx: 2, stroke: sel ? inkStrong : 'none', 'stroke-width': 2 }, svg);
        el('text', { x: ax(d.test_acc) + 6, y: y + 31, fill: ink, 'font-size': 12 }, svg).textContent = pct(d.test_acc);
      });
      el('line', { x1: ax(base), x2: ax(base), y1: 26, y2: 206, stroke: inkStrong, 'stroke-width': 2, 'stroke-dasharray': '5 4' }, svg);
      el('text', { x: ax(base) + 4, y: 36, fill: inkStrong, 'font-size': 12 }, svg).textContent = 'always "not relevant"';

      // run time of the whole search (linear axis)
      const tmax = 1100, tx = v => lab + v / tmax * (W - lab - r), top = 260;
      el('text', { x: lab, y: top - 8, fill: inkStrong, 'font-size': 14, 'font-weight': 600 }, svg).textContent = 'Time for the full parameter search, in the notebook';
      [0, 250, 500, 750, 1000].forEach(v => {
        el('line', { x1: tx(v), x2: tx(v), y1: top, y2: top + 4 * 36, stroke: gridC }, svg);
        el('text', { x: tx(v), y: top + 4 * 36 + 16, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = v + ' s';
      });
      const g = data.models.GBDT.run_time;
      MODELS.forEach((m, i) => {
        const d = data.models[m.id], y = top + 4 + i * 36, sel = m.id === state.sel;
        el('text', { x: lab - 8, y: y + 18, 'text-anchor': 'end', fill: sel ? inkStrong : ink, 'font-size': 14, 'font-weight': sel ? 700 : 400 }, svg).textContent = m.name;
        el('rect', { x: lab, y: y + 4, width: Math.max(2, tx(d.run_time) - lab), height: 20, fill: color(m), rx: 2, stroke: sel ? inkStrong : 'none', 'stroke-width': 2 }, svg);
        const ratio = d.run_time / g, note = m.id === 'GBDT' ? '' : ` (${ratio < 1.1 ? ratio.toFixed(2) : ratio.toFixed(1)}× GBDT)`;
        const tl = el('text', { x: Math.min(tx(d.run_time) + 6, W - 4), y: y + 19, 'text-anchor': tx(d.run_time) > W - 200 ? 'end' : 'start', fill: tx(d.run_time) > W - 200 ? cssVar('--bg') : ink, 'font-size': 12 }, svg);
        if (tx(d.run_time) > W - 200) tl.setAttribute('x', tx(d.run_time) - 6);
        tl.textContent = `${d.run_time < 100 ? d.run_time.toFixed(1) : Math.round(d.run_time)} s${note}`;
      });
    }

    function drawCurves() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid');
      const svg = q('[data-plot="curves"]'); svg.innerHTML = '';
      const W = 640, H = 260, p = { l: 48, r: 14, t: 10, b: 34 }; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const lo = 0.52, hi = 0.66, n = 1000;
      const sx = k => p.l + Math.log10(k) / Math.log10(n) * (W - p.l - p.r);
      const sy = v => p.t + (hi - Math.max(lo, Math.min(hi, v))) / (hi - lo) * (H - p.t - p.b);
      [0.54, 0.58, 0.62, 0.66].forEach(v => {
        el('line', { x1: p.l, x2: W - p.r, y1: sy(v), y2: sy(v), stroke: gridC }, svg);
        el('text', { x: p.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v.toFixed(2);
      });
      [1, 10, 100, 1000].forEach(k => { el('text', { x: sx(k), y: H - 14, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = k; });
      el('text', { x: W - p.r, y: H - 1, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = 'boosting round (log scale)';
      const order = MODELS.filter(m => m.id !== state.sel).concat(MODELS.filter(m => m.id === state.sel));
      order.forEach(m => {
        const c = data.models[m.id].val_logloss.slice(0, state.round), sel = m.id === state.sel;
        if (!c.length) return;
        el('polyline', { points: c.map((v, i) => `${sx(i + 1).toFixed(1)},${sy(v).toFixed(1)}`).join(' '), fill: 'none', stroke: color(m), 'stroke-width': sel ? 3.5 : 2, opacity: sel ? 1 : 0.7 }, svg);
        const last = c.length;
        el('circle', { cx: sx(last), cy: sy(c[last - 1]), r: sel ? 5 : 3.5, fill: color(m) }, svg);
        const d = data.models[m.id];
        if (state.round >= d.refit_rounds && d.refit_best < d.refit_rounds) {
          el('circle', { cx: sx(d.refit_best), cy: sy(d.val_logloss[d.refit_best - 1]), r: 5, fill: 'none', stroke: color(m), 'stroke-width': 2 }, svg);
        }
      });
      q('[data-out="round"]').textContent = Math.min(state.round, 1000);
    }

    function draw() {
      const d = data.models[state.sel], m = MODELS.find(x => x.id === state.sel);
      q('[data-out="acc"]').textContent = pct(d.test_acc);
      q('[data-out="name"]').textContent = m.name;
      q('[data-out="time"]').textContent = d.run_time < 100 ? d.run_time.toFixed(1) + ' s' : `${Math.round(d.run_time)} s (${Math.round(d.run_time / 60)} min)`;
      drawScores(); drawCurves();
    }

    function replay() {
      if (state.anim) cancelAnimationFrame(state.anim);
      if (reduce.matches) { state.round = 1000; draw(); return; }
      const t0 = performance.now(), dur = 4000;
      const frame = now => {
        const u = Math.min(1, (now - t0) / dur);
        state.round = Math.max(1, Math.round(10 ** (3 * u))); // rounds grow on the same log scale as the axis
        drawCurves();
        state.anim = u < 1 ? requestAnimationFrame(frame) : null;
      };
      state.anim = requestAnimationFrame(frame);
    }
    q('[data-role="replay"]').addEventListener('click', replay);
    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

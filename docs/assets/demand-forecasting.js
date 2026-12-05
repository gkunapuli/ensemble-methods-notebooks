// Demand forecasting case study (Section 7.4). Precomputed: docs/data/ch7_4.json, built by tools/demo_data/ch7_4.py.
// Scores of 18 models from two runs of the notebook (the stored CSV and the book's printed tables),
// the recomputed target distribution, and recomputed GLMs with bootstrap intervals on the test set.
(function () {
  'use strict';
  const FAMILY_COLORS = ['--m-poly', '--m-mlp', '--m-krr', '--m-gpr', '--m-knn', '--m-dtr'];
  const METRIC = {
    r2: { key: 'R2', label: 'R²', better: 'high', fmt: v => v.toFixed(3) },
    mae: { key: 'MAE', label: 'MAE', better: 'low', fmt: v => v.toFixed(2) },
    mse: { key: 'MSE', label: 'MSE', better: 'low', fmt: v => v.toFixed(0) },
  };

  window.initDemandForecasting = function (root, D) {
    const { el, cssVar } = window.EMPlot;
    const q = s => root.querySelector(s);
    const state = { metric: 'r2', set: 'Test', log: false };
    const famColor = f => cssVar(FAMILY_COLORS[D.families.indexOf(f)]);

    function seg(sel, attr, fn) {
      root.querySelectorAll(sel).forEach(b => b.addEventListener('click', () => {
        root.querySelectorAll(sel).forEach(x => x.setAttribute('aria-pressed', x === b)); fn(b.getAttribute(attr)); draw();
      }));
    }
    seg('[data-metric]', 'data-metric', v => { state.metric = v; });
    seg('[data-set]', 'data-set', v => { state.set = v; });
    seg('[data-hist]', 'data-hist', v => { state.log = v === 'log'; });

    const val = (m, run, set, metric) => m[run][`${set} ${METRIC[metric].key}`];
    function domain(metric) { // fixed per metric, so switching between test and training compares like with like
      const vs = [];
      D.models.forEach(m => ['stored', 'book'].forEach(r => ['Test', 'Train'].forEach(s => vs.push(val(m, r, s, metric)))));
      Object.values(D.glm_recomputed).forEach(g => { if (metric === 'r2') vs.push(...g.boot_r2_95); if (metric === 'mae') vs.push(...g.boot_mae_95); });
      const lo = Math.min(...vs), hi = Math.max(...vs), pad = (hi - lo) * 0.04;
      return [lo - pad, hi + pad];
    }
    function axis(svg, x0, x1, sx, yTop, yBot, ink, grid, metric) {
      const [lo, hi] = domain(metric), step = metric === 'r2' ? 0.1 : metric === 'mae' ? 5 : 250;
      for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
        el('line', { x1: sx(v), x2: sx(v), y1: yTop, y2: yBot, stroke: grid }, svg);
        el('text', { x: sx(v), y: yBot + 14, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = +v.toFixed(2);
      }
    }

    function draw() {
      const ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid'), strong = cssVar('--ink'), bg = cssVar('--bg');
      const M = METRIC[state.metric], set = state.set, [lo, hi] = domain(state.metric);
      const best = D.models.reduce((b, m) => {
        const v = val(m, 'stored', set, state.metric), bv = val(b, 'stored', set, state.metric);
        return (M.better === 'high' ? v > bv : v < bv) ? m : b;
      });
      q('[data-out="big"]').textContent = M.fmt(val(best, 'stored', set, state.metric));
      q('[data-out="metric"]').textContent = `${set === 'Test' ? 'test' : 'training'} ${M.label}`;
      q('[data-out="best"]').textContent = best.name;
      q('[data-out="metric2"]').textContent = `${set === 'Test' ? 'Test' : 'Training'} ${M.label}`;
      q('[data-out="dir"]').textContent = M.better === 'high' ? 'higher is better' : 'lower is better';

      // ---- family summary ----
      const fs = q('[data-plot="families"]'); fs.innerHTML = '';
      const W = 640, labW = 200, rowH = 40, top = 6, H = top + D.families.length * rowH + 22;
      fs.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = v => labW + (v - lo) / (hi - lo) * (W - labW - 16);
      axis(fs, labW, W - 16, sx, top, H - 22, ink, grid, state.metric);
      D.families.forEach((f, k) => {
        const ms = D.models.filter(m => m.family === f), vs = ms.map(m => val(m, 'stored', set, state.metric));
        const y = top + k * rowH + rowH / 2, c = famColor(f);
        const bi = M.better === 'high' ? vs.indexOf(Math.max(...vs)) : vs.indexOf(Math.min(...vs));
        el('text', { x: labW - 10, y: y + 4, 'text-anchor': 'end', fill: strong, 'font-size': 14 }, fs).textContent = f;
        el('line', { x1: sx(Math.min(...vs)), x2: sx(Math.max(...vs)), y1: y, y2: y, stroke: c, 'stroke-width': 10, 'stroke-linecap': 'round', opacity: 0.45 }, fs);
        vs.forEach(v => el('line', { x1: sx(v), x2: sx(v), y1: y - 7, y2: y + 7, stroke: c, 'stroke-width': 2 }, fs));
        el('circle', { cx: sx(vs[bi]), cy: y, r: 7, fill: c, stroke: bg, 'stroke-width': 2 }, fs);
      });

      // ---- every model, both runs ----
      const ms = q('[data-plot="models"]'); ms.innerHTML = '';
      const rH = 24, hH = 28, lW = 190;
      let y = 8; const rows = [];
      D.families.forEach(f => { rows.push({ head: f, y: y + 16 }); y += hH; D.models.filter(m => m.family === f).forEach(m => { rows.push({ m, y: y + rH / 2 }); y += rH; }); });
      const MH = y + 24; ms.setAttribute('viewBox', `0 0 ${W} ${MH}`);
      const mx = v => lW + (v - lo) / (hi - lo) * (W - lW - 16);
      axis(ms, lW, W - 16, mx, 8, MH - 24, ink, grid, state.metric);
      rows.forEach(r => {
        if (r.head) { el('text', { x: 4, y: r.y, fill: strong, 'font-size': 14, 'font-weight': 600 }, ms).textContent = r.head; return; }
        const m = r.m, c = famColor(m.family), vs = val(m, 'stored', set, state.metric), vb = val(m, 'book', set, state.metric);
        el('text', { x: lW - 10, y: r.y + 4, 'text-anchor': 'end', fill: ink, 'font-size': 13 }, ms).textContent = m.name.replace(/^(GLM|RF|XT|XGB|LGBM): /, '');
        const g = D.glm_recomputed[m.name];
        if (g && set === 'Test' && state.metric !== 'mse') {
          const [a, b] = state.metric === 'r2' ? g.boot_r2_95 : g.boot_mae_95;
          el('line', { x1: mx(a), x2: mx(b), y1: r.y, y2: r.y, stroke: c, 'stroke-width': 2 }, ms);
          [a, b].forEach(v => el('line', { x1: mx(v), x2: mx(v), y1: r.y - 6, y2: r.y + 6, stroke: c, 'stroke-width': 2 }, ms));
        }
        el('line', { x1: mx(vs), x2: mx(vb), y1: r.y, y2: r.y, stroke: ink, 'stroke-width': 1.5 }, ms);
        const d = 6, bx = mx(vb);
        el('polygon', { points: `${bx},${r.y - d} ${bx + d},${r.y} ${bx},${r.y + d} ${bx - d},${r.y}`, fill: bg, stroke: c, 'stroke-width': 2 }, ms);
        el('circle', { cx: mx(vs), cy: r.y, r: 5.5, fill: c, stroke: bg, 'stroke-width': 1.5 }, ms);
      });

      // ---- target histogram (recomputed) ----
      const hs = q('[data-plot="hist"]'); hs.innerHTML = '';
      const Hd = state.log ? D.target.log_hist : D.target.hist, HW = 640, HH = 200, hp = { l: 48, r: 10, t: 10, b: 34 };
      hs.setAttribute('viewBox', `0 0 ${HW} ${HH}`);
      const e = Hd.edges, cmax = Math.max(...Hd.counts);
      const hx = v => hp.l + (v - e[0]) / (e[e.length - 1] - e[0]) * (HW - hp.l - hp.r), hy = v => HH - hp.b - v / cmax * (HH - hp.t - hp.b);
      [0, cmax / 2, cmax].forEach(v => {
        el('line', { x1: hp.l, x2: HW - hp.r, y1: hy(v), y2: hy(v), stroke: grid }, hs);
        el('text', { x: hp.l - 6, y: hy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, hs).textContent = Math.round(v).toLocaleString('en-US');
      });
      Hd.counts.forEach((cnt, i) => el('rect', { x: hx(e[i]) + 1, y: hy(cnt), width: Math.max(1, hx(e[i + 1]) - hx(e[i]) - 2), height: HH - hp.b - hy(cnt), fill: cssVar('--m-gpr') }, hs));
      const ticks = state.log ? [0, 1, 2, 3, 4, 5] : [0, 100, 200, 300];
      ticks.forEach(t => { if (t <= e[e.length - 1]) el('text', { x: hx(t), y: HH - 16, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, hs).textContent = t; });
      el('text', { x: HW - hp.r, y: HH - 2, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, hs).textContent = state.log ? 'log(1 + casual riders in the hour)' : 'casual riders in the hour';
    }

    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

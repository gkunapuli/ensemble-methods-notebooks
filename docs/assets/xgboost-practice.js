// XGBoost in practice demo (Sections 6.3, 6.4 and 6.5).
// Precomputed XGBoost and LightGBM results (docs/data/ch6_3.json, built by tools/demo_data/ch6_3.py):
// cross-validated error curves for 15 learning rates, the notebook's learning-rate sweep, per-round
// validation scores with XGBoost's own early-stopped runs, and the document retrieval comparison.
(function () {
  'use strict';
  const { el, cssVar } = window.EMPlot;

  window.initXGBoostPractice = function (root, data) {
    const q = s => root.querySelector(s);
    const P = data.practice, R = data.retrieval;
    const state = { view: 'lr', lrPos: P.cv_rates.indexOf(0.25), patience: 5 };
    const fmt1 = v => v.toFixed(1) + '%';
    const lrLabel = r => String(+r.toFixed(2));

    // ---------- small chart helpers ----------
    function frame(svg, W, H) { svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`); }
    function axisY(svg, ticks, sy, x0, x1, fmt) {
      const ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid');
      ticks.forEach(v => {
        el('line', { x1: x0, x2: x1, y1: sy(v), y2: sy(v), stroke: grid }, svg);
        el('text', { x: x0 - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = fmt(v);
      });
    }
    const text = (svg, x, y, s, opts = {}) => { el('text', Object.assign({ x, y, fill: cssVar('--plot-ink'), 'font-size': 12 }, opts), svg).textContent = s; };
    const poly = (pts, attrs, svg) => el('polyline', Object.assign({ points: pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '), fill: 'none' }, attrs), svg);

    // ---------- view 1: learning rate ----------
    function drawLR() {
      const ens = cssVar('--ensemble'), trnC = cssVar('--m-gpr'), valC = cssVar('--m-dtr'), faint = cssVar('--plot-points');
      const cur = P.cv_curves[state.lrPos], rate = P.cv_rates[state.lrPos];
      const svg = q('[data-plot="main"]'), W = 640, H = 340, p = { l: 48, r: 14, t: 12, b: 36 };
      frame(svg, W, H);
      const n = 60, lo = 0, hi = 40;
      const sx = i => p.l + i / (n - 1) * (W - p.l - p.r), sy = v => p.t + (hi - Math.max(lo, Math.min(hi, v))) / (hi - lo) * (H - p.t - p.b);
      axisY(svg, [0, 10, 20, 30, 40], sy, p.l, W - p.r, v => v + '%');
      [1, 10, 20, 30, 40, 50, 60].forEach(k => text(svg, sx(k - 1), H - 16, k, { 'text-anchor': 'middle' }));
      text(svg, W - p.r, H - 1, 'boosting round', { 'text-anchor': 'end' });
      P.cv_curves.forEach((c, k) => { if (k !== state.lrPos) poly(c.val_mean.map((v, i) => [sx(i), sy(v)]), { stroke: faint, 'stroke-width': 1.1, opacity: 0.55 }, svg); });
      const band = (m, s) => m.map((v, i) => [sx(i), sy(v + s[i])]).concat(m.map((v, i) => [sx(i), sy(v - s[i])]).reverse());
      el('polygon', { points: band(cur.val_mean, cur.val_std).map(pt => pt.join(',')).join(' '), fill: valC, opacity: 0.16 }, svg);
      el('polygon', { points: band(cur.trn_mean, cur.trn_std).map(pt => pt.join(',')).join(' '), fill: trnC, opacity: 0.16 }, svg);
      poly(cur.trn_mean.map((v, i) => [sx(i), sy(v)]), { stroke: trnC, 'stroke-width': 3 }, svg);
      poly(cur.val_mean.map((v, i) => [sx(i), sy(v)]), { stroke: valC, 'stroke-width': 3, 'stroke-dasharray': '7 5' }, svg);
      const best = cur.val_mean.indexOf(Math.min(...cur.val_mean));
      el('circle', { cx: sx(best), cy: sy(cur.val_mean[best]), r: 6, fill: valC, stroke: cssVar('--bg'), 'stroke-width': 2 }, svg);
      q('[data-out="big"]').textContent = fmt1(cur.val_mean[best]);
      q('[data-out="bigtext"]').innerHTML = `lowest 10-fold validation error, at round ${best + 1},<br>learning rate ${lrLabel(rate)}. After 60 rounds: ${fmt1(cur.val_mean[n - 1])}`;
      q('[data-out="h-main"]').innerHTML = 'xgb.cv: <span class="key trn">training</span> and <span class="key val">validation</span> error by round (band: ± one standard deviation; grey: other learning rates)';
      q('[data-out="lr"]').textContent = lrLabel(rate);

      // side: Listing 6.5 sweep, numeric learning-rate axis
      const side = q('[data-plot="side"]'), SW = 640, SH = 220, sp = { l: 48, r: 14, t: 12, b: 36 };
      frame(side, SW, SH);
      const xmax = 1.9, sxl = r => sp.l + r / xmax * (SW - sp.l - sp.r), syl = v => sp.t + (40 - Math.min(40, v)) / 40 * (SH - sp.t - sp.b);
      axisY(side, [0, 20, 40], syl, sp.l, SW - sp.r, v => v + '%');
      [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8].forEach(r => text(side, sxl(r), SH - 16, lrLabel(r), { 'text-anchor': 'middle' }));
      text(side, SW - sp.r, SH - 1, 'learning rate', { 'text-anchor': 'end' });
      el('line', { x1: sxl(rate), x2: sxl(rate), y1: sp.t, y2: SH - sp.b, stroke: ens, 'stroke-dasharray': '3 4', 'stroke-width': 1.5 }, side);
      const lrs = P.learning_rates;
      poly(lrs.map((r, i) => [sxl(r), syl(P.lr_trn_err[i])]), { stroke: trnC, 'stroke-width': 2.5 }, side);
      poly(lrs.map((r, i) => [sxl(r), syl(P.lr_val_err[i])]), { stroke: valC, 'stroke-width': 2.5, 'stroke-dasharray': '7 5' }, side);
      lrs.forEach((r, i) => {
        el('circle', { cx: sxl(r), cy: syl(P.lr_trn_err[i]), r: 4, fill: trnC }, side);
        el('rect', { x: sxl(r) - 4, y: syl(P.lr_val_err[i]) - 4, width: 8, height: 8, fill: valC }, side);
      });
      q('[data-out="h-side"]').innerHTML = 'Listing 6.5: <span class="key trn">training</span> and <span class="key val">validation</span> error after 10 stumps, by learning rate (10 folds)';
    }

    // ---------- view 2: early stopping ----------
    function drawEarly() {
      const ens = cssVar('--ensemble'), valC = cssVar('--m-dtr'), keepC = cssVar('--m-krr'), faint = cssVar('--plot-points');
      const run = P.early[state.patience - 1], auc = P.es_auc, n = auc.length;
      const svg = q('[data-plot="main"]'), W = 640, H = 340, p = { l: 56, r: 14, t: 12, b: 36 };
      frame(svg, W, H);
      const lo = 0.95, hi = 1.0;
      const sx = i => p.l + i / (n - 1) * (W - p.l - p.r), sy = v => p.t + (hi - v) / (hi - lo) * (H - p.t - p.b);
      // rounds trained after the kept round: the cost of patience
      el('rect', { x: sx(run.kept - 1), y: p.t, width: sx(run.trained - 1) - sx(run.kept - 1), height: H - p.t - p.b, fill: valC, opacity: 0.12 }, svg);
      axisY(svg, [0.95, 0.96, 0.97, 0.98, 0.99, 1.0], sy, p.l, W - p.r, v => v.toFixed(2));
      [1, 10, 20, 30, 40, 50].forEach(k => text(svg, sx(k - 1), H - 16, k, { 'text-anchor': 'middle' }));
      text(svg, W - p.r, H - 1, 'boosting round', { 'text-anchor': 'end' });
      poly(auc.map((v, i) => [sx(i), sy(v)]), { stroke: faint, 'stroke-width': 1.5, 'stroke-dasharray': '4 4' }, svg);
      poly(auc.slice(0, run.trained).map((v, i) => [sx(i), sy(v)]), { stroke: ens, 'stroke-width': 3 }, svg);
      auc.slice(0, run.trained).forEach((v, i) => el('circle', { cx: sx(i), cy: sy(v), r: 2.6, fill: ens }, svg));
      el('line', { x1: sx(run.trained - 1), x2: sx(run.trained - 1), y1: p.t, y2: H - p.b, stroke: valC, 'stroke-width': 2 }, svg);
      text(svg, sx(run.trained - 1) + 5, p.t + 12, 'stops', { fill: valC });
      el('circle', { cx: sx(run.kept - 1), cy: sy(auc[run.kept - 1]), r: 7, fill: 'none', stroke: keepC, 'stroke-width': 3 }, svg);
      q('[data-out="big"]').textContent = run.kept;
      q('[data-out="bigtext"]').innerHTML = `trees kept, of ${run.trained} trained, with patience ${run.patience}.<br>Validation AUC ${auc[run.kept - 1].toFixed(5)}, validation error ${fmt1(run.val_err)}`;
      q('[data-out="h-main"]').textContent = 'Validation AUC after each round (dashed: the rounds early stopping never trains)';
      q('[data-out="patience"]').textContent = run.patience;
      q('[data-out="kept"]').textContent = run.kept;
      q('[data-out="trained"]').textContent = run.trained;

      const side = q('[data-plot="side"]'), SW = 640, SH = 220, sp = { l: 48, r: 14, t: 12, b: 36 };
      frame(side, SW, SH);
      const ve = P.es_val_err, ex = i => sp.l + i / (n - 1) * (SW - sp.l - sp.r), ey = v => sp.t + (10 - v) / 10 * (SH - sp.t - sp.b);
      axisY(side, [0, 5, 10], ey, sp.l, SW - sp.r, v => v + '%');
      [1, 10, 20, 30, 40, 50].forEach(k => text(side, ex(k - 1), SH - 16, k, { 'text-anchor': 'middle' }));
      text(side, SW - sp.r, SH - 1, 'boosting round', { 'text-anchor': 'end' });
      poly(ve.map((v, i) => [ex(i), ey(v)]), { stroke: valC, 'stroke-width': 2.5 }, side);
      el('circle', { cx: ex(run.kept - 1), cy: ey(ve[run.kept - 1]), r: 7, fill: 'none', stroke: keepC, 'stroke-width': 3 }, side);
      q('[data-out="h-side"]').textContent = `Validation error after each round, out of ${P.es_n_val} validation tumors (ring: the round kept)`;
    }

    // ---------- view 3: XGBoost vs LightGBM on document retrieval ----------
    const ORDER = ['RF', 'GBDT', 'GOSS', 'DART', 'XGB'];
    const NAMES = { RF: 'Random forest', GBDT: 'GBDT', GOSS: 'GOSS', DART: 'DART', XGB: 'XGBoost' };
    function drawCompare() {
      const ink = cssVar('--plot-ink'), cvC = cssVar('--m-gpr'), tstC = cssVar('--ensemble'), xgbC = cssVar('--m-mlp');
      const svg = q('[data-plot="main"]'), W = 640, H = 300, p = { l: 52, r: 14, t: 14, b: 40 };
      frame(svg, W, H);
      const lo = 0.78, hi = 0.83, base = R.test_class_share['0'];
      const sy = v => p.t + (hi - v) / (hi - lo) * (H - p.t - p.b), slot = (W - p.l - p.r) / ORDER.length;
      axisY(svg, [0.78, 0.79, 0.8, 0.81, 0.82, 0.83], sy, p.l, W - p.r, v => (v * 100).toFixed(0) + '%');
      ORDER.forEach((k, i) => {
        const m = R.models[k], x0 = p.l + i * slot + slot * 0.18, bw = slot * 0.3;
        el('rect', { x: x0, y: sy(m.cv_acc), width: bw, height: sy(lo) - sy(m.cv_acc), fill: k === 'XGB' ? xgbC : cvC, opacity: 0.45, rx: 2 }, svg);
        el('rect', { x: x0 + bw + 2, y: sy(m.test_acc), width: bw, height: sy(lo) - sy(m.test_acc), fill: k === 'XGB' ? xgbC : tstC, rx: 2 }, svg);
        text(svg, x0 + bw + 1, H - 20, NAMES[k], { 'text-anchor': 'middle', 'font-size': 13, fill: cssVar('--ink') });
        text(svg, x0 + bw + 1, H - 5, m.library, { 'text-anchor': 'middle' });
        text(svg, x0 + 1.5 * bw + 2, sy(m.test_acc) - 5, (m.test_acc * 100).toFixed(2), { 'text-anchor': 'middle', fill: cssVar('--ink'), 'font-size': 11 });
      });
      el('line', { x1: p.l, x2: W - p.r, y1: sy(base), y2: sy(base), stroke: ink, 'stroke-dasharray': '6 4', 'stroke-width': 1.5 }, svg);
      text(svg, p.l + 6, sy(base) + 15, `baseline ${(base * 100).toFixed(1)}%`, {});
      const x = R.models.XGB;
      q('[data-out="big"]').textContent = (x.test_acc * 100).toFixed(2) + '%';
      q('[data-out="bigtext"]').innerHTML = `test accuracy of tuned XGBoost.<br>Best LightGBM model (DART): ${(R.models.DART.test_acc * 100).toFixed(2)}%`;
      q('[data-out="h-main"]').innerHTML = 'Accuracy: pale bars are the best 5-fold cross-validation score, solid bars the test score';

      // side: search time, log scale
      const side = q('[data-plot="side"]'), SW = 640, rowH = 34, SH = ORDER.length * rowH + 30, lw = 130;
      frame(side, SW, SH);
      const tmin = 1, tmax = 2000, tx = t => lw + Math.log10(t / tmin) / Math.log10(tmax / tmin) * (SW - lw - 90);
      [1, 10, 100, 1000].forEach(t => {
        el('line', { x1: tx(t), x2: tx(t), y1: 4, y2: SH - 24, stroke: cssVar('--plot-grid') }, side);
        text(side, tx(t), SH - 8, t >= 1000 ? '1,000 s' : t + ' s', { 'text-anchor': 'middle' });
      });
      ORDER.forEach((k, i) => {
        const m = R.models[k], y = 6 + i * rowH;
        text(side, lw - 8, y + rowH * 0.6, NAMES[k], { 'text-anchor': 'end', 'font-size': 13, fill: cssVar('--ink') });
        el('rect', { x: lw, y: y + 5, width: tx(m.run_time) - lw, height: rowH - 14, fill: k === 'XGB' ? xgbC : tstC, rx: 3 }, side);
        text(side, tx(m.run_time) + 6, y + rowH * 0.6, m.run_time >= 100 ? Math.round(m.run_time).toLocaleString('en-US') + ' s' : m.run_time.toFixed(1) + ' s');
      });
      q('[data-out="h-side"]').textContent = 'Time for the whole parameter search when the notebooks were run (log scale)';
    }

    const DRAW = { lr: drawLR, early: drawEarly, compare: drawCompare };
    function draw() {
      root.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === state.view)));
      DRAW[state.view]();
    }
    function setView(v) { if (state.view !== v) { state.view = v; draw(); } }

    const lr = q('[data-role="lr"]');
    lr.max = P.cv_rates.length - 1; lr.value = state.lrPos;
    lr.addEventListener('input', () => { state.lrPos = +lr.value; state.view = 'lr'; draw(); });
    const pat = q('[data-role="patience"]');
    pat.addEventListener('input', () => { state.patience = +pat.value; state.view = 'early'; draw(); });
    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
    // Fill the early stopping readout on load, so it is not blank before that view is opened
    { const r0 = P.early[state.patience - 1]; q('[data-out="kept"]').textContent = r0.kept; q('[data-out="trained"]').textContent = r0.trained; }
    // Follow the reader: the step in the middle of the screen picks the chart.
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(entries => entries.forEach(e => { if (e.isIntersecting) setView(e.target.dataset.step); }), { rootMargin: '-45% 0px -45% 0px' });
      root.querySelectorAll('.step[data-step]').forEach(s => io.observe(s));
    }
    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

// LightGBM in practice demo (Sections 5.3 and 5.4).
// Precomputed LightGBM results on the breast cancer data (docs/data/ch5_3.json, built by tools/demo_data/ch5_3.py):
// cross-validated loss curves for ten learning rates, and per-round validation scores for early stopping.
// Early stopping is applied in the page with LightGBM's rule; the focal loss curve is computed live.
(function () {
  'use strict';
  const { el, cssVar, lineChart } = window.EMPlot;

  // LightGBM's early stopping callback: track the best value of every metric; stop as soon as any metric
  // has gone `patience` rounds without improving, and keep that metric's best round. If training reaches
  // the last round first, keep the best round of the first metric.
  function earlyStop(metrics, patience) {
    const n = metrics[0].values.length, best = metrics.map(() => ({ v: null, it: 0 }));
    for (let i = 0; i < n; i++) {
      metrics.forEach((m, k) => {
        const v = m.values[i], b = best[k];
        if (b.v === null || (m.higher ? v > b.v : v < b.v)) { b.v = v; b.it = i; }
      });
      for (let k = 0; k < metrics.length; k++) if (i - best[k].it >= patience) return { trained: i + 1, best: best[k].it + 1 };
    }
    return { trained: n, best: best[0].it + 1 };
  }
  const focal = (p, g) => -((1 - p) ** g) * Math.log(p);
  window.EMLightGBM = { earlyStop, focal };

  window.initLightGBMPractice = function (root, data) {
    const q = s => root.querySelector(s);
    const state = { view: 'lr', lrPos: 2, patience: 5, gamma: 2 };
    const views = ['lr', 'early', 'focal'];
    const fmtPct = v => v.toFixed(1) + '%';

    function setView(v) {
      if (state.view === v) return;
      state.view = v; draw();
    }

    function drawLR() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), ens = cssVar('--ensemble'), faint = cssVar('--plot-points');
      const curves = data.cv_curves, cur = curves[state.lrPos], lr = data.learning_rates[state.lrPos];
      const svg = q('[data-plot="main"]'); svg.innerHTML = '';
      const W = 640, H = 380, p = { l: 48, r: 14, t: 14, b: 34 }; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const lo = 0.08, hi = 0.40, n = cur.mean.length;
      const sx = i => p.l + i / (n - 1) * (W - p.l - p.r), sy = v => p.t + (hi - Math.max(lo, Math.min(hi, v))) / (hi - lo) * (H - p.t - p.b);
      [0.1, 0.2, 0.3, 0.4].forEach(v => {
        el('line', { x1: p.l, x2: W - p.r, y1: sy(v), y2: sy(v), stroke: gridC }, svg);
        el('text', { x: p.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v.toFixed(1);
      });
      [1, 25, 50, 75, 100].forEach(k => { el('text', { x: sx(k - 1), y: H - 12, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = k; });
      el('text', { x: W - p.r, y: H - 0, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = 'boosting round';
      const line = vals => vals.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
      curves.forEach((c, k) => { if (k !== state.lrPos) el('polyline', { points: line(c.mean), fill: 'none', stroke: faint, 'stroke-width': 1.2, opacity: 0.6 }, svg); });
      const band = cur.mean.map((m, i) => `${sx(i).toFixed(1)},${sy(m + cur.std[i]).toFixed(1)}`).concat(cur.mean.map((m, i) => `${sx(i).toFixed(1)},${sy(m - cur.std[i]).toFixed(1)}`).reverse());
      el('polygon', { points: band.join(' '), fill: ens, opacity: 0.14 }, svg);
      el('polyline', { points: line(cur.mean), fill: 'none', stroke: ens, 'stroke-width': 3 }, svg);
      const bi = cur.mean.indexOf(Math.min(...cur.mean));
      el('circle', { cx: sx(bi), cy: sy(cur.mean[bi]), r: 6, fill: cssVar('--m-dtr'), stroke: cssVar('--bg'), 'stroke-width': 2 }, svg);
      q('[data-out="big"]').textContent = cur.mean[bi].toFixed(3);
      q('[data-out="bigtext"]').innerHTML = `lowest cross-validated cross entropy, at round ${bi + 1},<br>with learning rate ${+lr.toFixed(1)}. After 100 rounds: ${cur.mean[n - 1].toFixed(3)}`;
      q('[data-out="h-main"]').textContent = '5-fold cross entropy by boosting round (band: ± one standard deviation)';
      q('[data-out="lr"]').textContent = +lr.toFixed(1);

      q('[data-out="h-side"]').innerHTML = '10-fold error after 10 rounds, by learning rate: <span class="key train">training</span> and <span class="key test">validation</span>';
      lineChart(q('[data-plot="side"]'), [
        { values: data.lr_trn_err, color: cssVar('--m-gpr'), marker: 'circle' },
        { values: data.lr_val_err, color: cssVar('--m-dtr'), marker: 'square' },
      ], { W: 640, H: 220, current: state.lrPos, labels: data.learning_rates.map(v => (+v.toFixed(1)).toString()), yr: [0, 8], yfmt: v => v + '%' });
    }

    function drawEarly() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), ens = cssVar('--ensemble'), hot = cssVar('--m-dtr');
      const E = data.early, n = E.auc.length;
      const r = earlyStop([{ values: E.auc, higher: true }, { values: E.logloss, higher: false }], state.patience);
      const svg = q('[data-plot="main"]'); svg.innerHTML = '';
      const W = 640, H = 380, p = { l: 52, r: 14, t: 14, b: 34 }; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const lo = 0.88, hi = 1.0;
      const sx = i => p.l + i / (n - 1) * (W - p.l - p.r), sy = v => p.t + (hi - v) / (hi - lo) * (H - p.t - p.b);
      el('rect', { x: sx(r.best - 1), y: p.t, width: Math.max(0, sx(r.trained - 1) - sx(r.best - 1)), height: H - p.t - p.b, fill: hot, opacity: 0.12 }, svg);
      [0.88, 0.92, 0.96, 1.0].forEach(v => {
        el('line', { x1: p.l, x2: W - p.r, y1: sy(v), y2: sy(v), stroke: gridC }, svg);
        el('text', { x: p.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v.toFixed(2);
      });
      [1, 10, 20, 30, 40, 50].forEach(k => { el('text', { x: sx(k - 1), y: H - 12, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = k; });
      el('text', { x: W - p.r, y: H, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = 'boosting round';
      el('polyline', { points: E.auc.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' '), fill: 'none', stroke: ens, 'stroke-width': 1.2, opacity: 0.35 }, svg);
      el('polyline', { points: E.auc.slice(0, r.trained).map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' '), fill: 'none', stroke: ens, 'stroke-width': 3 }, svg);
      el('line', { x1: sx(r.trained - 1), x2: sx(r.trained - 1), y1: p.t, y2: H - p.b, stroke: hot, 'stroke-width': 2, 'stroke-dasharray': '5 4' }, svg);
      el('circle', { cx: sx(r.best - 1), cy: sy(E.auc[r.best - 1]), r: 7, fill: hot, stroke: cssVar('--bg'), 'stroke-width': 2 }, svg);
      const lab = el('text', { x: Math.min(sx(r.trained - 1) + 6, W - p.r - 4), y: H - p.b - 8, 'text-anchor': sx(r.trained - 1) > W - 140 ? 'end' : 'start', fill: hot, 'font-size': 13 }, svg);
      lab.textContent = `stopped after round ${r.trained}`;
      q('[data-out="big"]').textContent = r.best;
      q('[data-out="bigtext"]').innerHTML = `trees kept (best validation AUC).<br>Validation error ${fmtPct(E.val_err[r.best - 1])}; training error ${fmtPct(E.trn_err[r.best - 1])}`;
      q('[data-out="h-main"]').textContent = 'Validation AUC by boosting round (shaded: rounds trained after the best one)';

      q('[data-out="h-side"]').innerHTML = 'Error after each round: <span class="key train">training</span> and <span class="key test">validation</span>';
      lineChart(q('[data-plot="side"]'), [
        { values: E.trn_err, color: cssVar('--m-gpr') },
        { values: E.val_err, color: cssVar('--m-dtr') },
      ], { W: 640, H: 220, current: r.best - 1, labels: E.auc.map((_, i) => String(i + 1)), yr: [0, 40], yfmt: v => v + '%' });
    }

    function drawFocal() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), ens = cssVar('--ensemble'), hot = cssVar('--m-dtr');
      const g = state.gamma, svg = q('[data-plot="main"]'); svg.innerHTML = '';
      const W = 640, H = 380, p = { l: 44, r: 14, t: 14, b: 34 }; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const hi = 5, ps = Array.from({ length: 300 }, (_, i) => 0.001 + i / 299 * 0.999);
      const sx = v => p.l + v * (W - p.l - p.r), sy = v => p.t + (hi - Math.min(hi, v)) / hi * (H - p.t - p.b);
      [0, 1, 2, 3, 4, 5].forEach(v => {
        el('line', { x1: p.l, x2: W - p.r, y1: sy(v), y2: sy(v), stroke: gridC }, svg);
        el('text', { x: p.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v;
      });
      [0, 0.25, 0.5, 0.75, 1].forEach(v => { el('text', { x: sx(v), y: H - 12, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = v; });
      el('text', { x: W - p.r, y: H, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = 'predicted probability of the true class';
      const line = f => ps.map(x => `${sx(x).toFixed(1)},${sy(f(x)).toFixed(1)}`).join(' ');
      el('polyline', { points: line(x => focal(x, 0)), fill: 'none', stroke: ens, 'stroke-width': 2.5, 'stroke-dasharray': '6 5' }, svg);
      el('polyline', { points: line(x => focal(x, g)), fill: 'none', stroke: hot, 'stroke-width': 3.5 }, svg);
      const p9 = 0.9, ratio = (1 - p9) ** g;
      el('line', { x1: sx(p9), x2: sx(p9), y1: p.t, y2: H - p.b, stroke: ink, 'stroke-dasharray': '3 4' }, svg);
      el('circle', { cx: sx(p9), cy: sy(focal(p9, g)), r: 5, fill: hot }, svg);
      q('[data-out="big"]').textContent = ratio >= 0.1 ? Math.round(ratio * 100) + '%' : (ratio * 100).toPrecision(1) + '%';
      q('[data-out="bigtext"]').innerHTML = `of the log loss is left at p = 0.9<br>with γ = ${g}. At p = 0.3: ${Math.round(0.7 ** g * 100)}%`;
      q('[data-out="h-main"]').innerHTML = 'Loss of one example: <span class="key" style="background:var(--ensemble)">log loss</span> and <span class="key test">focal loss</span>';
      q('[data-out="gamma"]').textContent = g;

      q('[data-out="h-side"]').textContent = 'Share of the log loss that focal loss keeps, (1 − p)^γ';
      lineChart(q('[data-plot="side"]'), [{ values: ps.filter((_, i) => i % 6 === 0).map(x => (1 - x) ** g), color: hot }],
        { W: 640, H: 220, yr: [0, 1], yfmt: v => Math.round(v * 100) + '%', labels: ps.filter((_, i) => i % 6 === 0).map(x => (Math.abs(x * 4 - Math.round(x * 4)) < 0.01 ? (Math.round(x * 4) / 4).toString() : '')) });
    }

    function readouts() {
      const E = data.early, r = earlyStop([{ values: E.auc, higher: true }, { values: E.logloss, higher: false }], state.patience);
      q('[data-out="patience"]').textContent = state.patience;
      q('[data-out="kept"]').textContent = r.best;
      q('[data-out="trained"]').textContent = r.trained;
      q('[data-out="es-val"]').textContent = fmtPct(E.val_err[r.best - 1]);
      q('[data-out="lr"]').textContent = +data.learning_rates[state.lrPos].toFixed(1);
      q('[data-out="gamma"]').textContent = state.gamma;
    }

    function draw() {
      readouts();
      root.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === state.view));
      ({ lr: drawLR, early: drawEarly, focal: drawFocal })[state.view]();
    }

    root.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
    q('[data-role="lr"]').addEventListener('input', e => { state.lrPos = +e.target.value; state.view = 'lr'; draw(); });
    q('[data-role="patience"]').addEventListener('input', e => { state.patience = +e.target.value; state.view = 'early'; draw(); });
    q('[data-role="gamma"]').addEventListener('input', e => { state.gamma = +e.target.value; state.view = 'focal'; draw(); });
    // The figure follows the step you are reading.
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(entries => {
        entries.forEach(en => { if (en.isIntersecting && en.target.dataset.step && views.includes(en.target.dataset.step)) setView(en.target.dataset.step); });
      }, { rootMargin: '-45% 0px -45% 0px' });
      root.querySelectorAll('[data-step]').forEach(s => io.observe(s));
    }
    window.addEventListener('em-themechange', draw);
    q('[data-out="focal-acc"]').textContent = `${data.focal.correct_focal} of ${data.n_val}`;
    q('[data-out="std-acc"]').textContent = `${data.focal.correct_standard} of ${data.n_val}`;
    state.view = 'lr'; draw();
  };
})();

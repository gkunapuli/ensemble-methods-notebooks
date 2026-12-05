// Gradient boosting demo (Section 5.2).
// Squared-loss gradient boosting on 1D regression data, as in Listing 5.2: start from F = 0, and at each
// stage fit a shallow regression tree to the residuals y - F (the negative gradient of the squared loss),
// then add learning_rate * tree to F. Trees use scikit-learn's defaults (split any node with 2 or more
// points, leaves of 1 or more), so the ensemble matches GradientBoostingRegressor(init='zero').
(function () {
  'use strict';
  const { mulberry32, gaussian, mean, fitTree } = window.EM;
  const { el, cssVar } = window.EMPlot;

  const truth = x => Math.sin(2 * Math.PI * x) + 0.5 * x;
  function makeData(seed, n, noise) {
    const rng = mulberry32(seed), xs = [], ys = [];
    for (let i = 0; i < n; i++) { const x = rng(); xs.push(x); ys.push(truth(x) + noise * gaussian(rng)); }
    return { xs, ys };
  }
  const mse = (y, p) => mean(y.map((v, i) => (v - p[i]) ** 2));
  const RATES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1];
  const N_STAGES = 100;

  // Fit all stages at once. Returns per-stage trees and predictions on train, test and a plotting grid.
  function boost(train, test, grid, rate, depth) {
    let F = train.xs.map(() => 0), Ft = test.xs.map(() => 0), Fg = grid.map(() => 0);
    const stages = [{ F, Fg, trnMse: mse(train.ys, F), tstMse: mse(test.ys, Ft) }];
    for (let t = 1; t <= N_STAGES; t++) {
      const res = train.ys.map((y, i) => y - F[i]);
      const h = fitTree(train.xs, res, depth, 2, 1);
      F = F.map((v, i) => v + rate * h(train.xs[i]));
      Ft = Ft.map((v, i) => v + rate * h(test.xs[i]));
      Fg = Fg.map((v, i) => v + rate * h(grid[i]));
      stages.push({ res, h, hg: grid.map(h), F, Fg, trnMse: mse(train.ys, F), tstMse: mse(test.ys, Ft) });
    }
    return stages;
  }
  window.EMGradientBoosting = { makeData, boost, truth, RATES };

  window.initGradientBoosting = function (root) {
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const train = makeData(5, 50, 0.3), test = makeData(1005, 300, 0.3);
    const grid = Array.from({ length: 241 }, (_, i) => i / 240);
    const state = { ratePos: 3, depth: 1, t: 1, anim: null, play: null };
    let stages = null;

    function fit() { stages = boost(train, test, grid, RATES[state.ratePos], state.depth); }

    // ---------- drawing ----------
    function draw(blend = 1) {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), pts = cssVar('--plot-points');
      const ens = cssVar('--ensemble'), treeC = cssVar('--m-dtr'), posC = cssVar('--class1'), negC = cssVar('--class0');
      const t = state.t, S = stages[t], P = stages[t - 1], rate = RATES[state.ratePos];
      const svg = q('[data-plot="boost"]'); svg.innerHTML = '';
      const W = 640, H = 560, l = 40, rgt = 12, top1 = 10, h1 = 290, top2 = 340, h2 = 210;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = x => l + x * (W - l - rgt);
      const sy1 = y => top1 + (1.9 - y) / 3.6 * h1, sy2 = y => top2 + h2 / 2 - y / 4.2 * h2;
      const clip = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
      const path = (vals, sy, lo, hi) => 'M' + grid.map((x, i) => `${sx(x).toFixed(1)},${sy(clip(vals[i], lo, hi)).toFixed(1)}`).join('L');

      // panel 1: data and running prediction
      [-1, 0, 1].forEach(v => {
        el('line', { x1: l, x2: W - rgt, y1: sy1(v), y2: sy1(v), stroke: gridC }, svg);
        el('text', { x: l - 6, y: sy1(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v;
      });
      el('text', { x: l + 4, y: top1 + 12, fill: ink, 'font-size': 13 }, svg).textContent = `Prediction after ${t} tree${t === 1 ? '' : 's'}`;
      train.xs.forEach((x, i) => el('circle', { cx: sx(x), cy: sy1(train.ys[i]), r: 3.6, fill: pts }, svg));
      el('path', { d: path(P.Fg, sy1, -1.7, 1.85), fill: 'none', stroke: ens, 'stroke-width': 1.5, 'stroke-dasharray': '5 5', opacity: 0.6 }, svg);
      const Fnow = S.Fg.map((v, i) => P.Fg[i] + blend * (v - P.Fg[i]));
      el('path', { d: path(Fnow, sy1, -1.7, 1.85), fill: 'none', stroke: ens, 'stroke-width': 3.5, 'stroke-linejoin': 'round' }, svg);

      // panel 2: residuals going into this stage, and the tree fitted to them
      el('line', { x1: l, x2: W - rgt, y1: sy2(0), y2: sy2(0), stroke: ink, 'stroke-width': 1 }, svg);
      [-1, 1].forEach(v => {
        el('line', { x1: l, x2: W - rgt, y1: sy2(v), y2: sy2(v), stroke: gridC }, svg);
        el('text', { x: l - 6, y: sy2(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v;
      });
      el('text', { x: l + 4, y: top2 - 8, fill: ink, 'font-size': 13 }, svg).textContent = `Residuals before tree ${t}, and tree ${t} fitted to them`;
      S.res.forEach((rv, i) => {
        const c = rv >= 0 ? posC : negC, y = sy2(clip(rv, -2.1, 2.1));
        el('line', { x1: sx(train.xs[i]), x2: sx(train.xs[i]), y1: sy2(0), y2: y, stroke: c, 'stroke-width': 1.5, opacity: 0.7 }, svg);
        el('circle', { cx: sx(train.xs[i]), cy: y, r: 3.2, fill: c }, svg);
      });
      el('path', { d: path(S.hg, sy2, -2.1, 2.1), fill: 'none', stroke: treeC, 'stroke-width': 3 }, svg);
      if (rate < 1) el('path', { d: path(S.hg.map(v => v * rate), sy2, -2.1, 2.1), fill: 'none', stroke: treeC, 'stroke-width': 1.5, 'stroke-dasharray': '4 4' }, svg);

      // readouts
      q('[data-out="stage"]').textContent = t;
      q('[data-out="stage2"]').textContent = t;
      q('[data-out="trn"]').textContent = S.trnMse.toFixed(3);
      q('[data-out="tst"]').textContent = S.tstMse.toFixed(3);
      q('[data-out="rate"]').textContent = rate;
      q('[data-out="depth"]').textContent = state.depth;
      q('[data-out="rate2"]').textContent = rate;
      q('[data-out="depth2"]').textContent = state.depth;
      q('[data-out="plural"]').textContent = t === 1 ? '' : 's';
      const best = stages.slice(1).reduce((b, s, i) => (s.tstMse < stages[b].tstMse ? i + 1 : b), 1);
      q('[data-out="best"]').textContent = `${best} (${stages[best].tstMse.toFixed(3)})`;
      q('[data-role="stage"]').value = t;

      // error curves
      const cv = q('[data-plot="curve"]');
      const axes = window.EMPlot.lineChart(cv, [
        { values: stages.slice(1).map(s => s.trnMse), color: cssVar('--m-gpr'), name: 'training' },
        { values: stages.slice(1).map(s => s.tstMse), color: cssVar('--m-dtr'), name: 'test', dashed: false },
      ], { W: 640, H: 220, current: t - 1, yfmt: v => v.toFixed(2) });
      [1, 25, 50, 75, 100].forEach(k => { el('text', { x: axes.cx(k - 1), y: 212, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, cv).textContent = k; });
    }

    // ---------- stepping and animation ----------
    function show(t, animate) {
      if (state.anim) cancelAnimationFrame(state.anim);
      const forward = t === state.t + 1;
      state.t = Math.max(1, Math.min(N_STAGES, t));
      if (!animate || !forward || reduce.matches) { draw(1); return; }
      const t0 = performance.now(), dur = 450;
      const frame = now => {
        const u = Math.min(1, (now - t0) / dur);
        draw(u < 1 ? 1 - (1 - u) ** 3 : 1);
        if (u < 1) state.anim = requestAnimationFrame(frame); else state.anim = null;
      };
      state.anim = requestAnimationFrame(frame);
    }
    function stopPlay() { if (state.play) { clearTimeout(state.play); state.play = null; } q('[data-role="play"]').textContent = 'Play'; }
    function startPlay() {
      if (state.t >= N_STAGES) show(1, false);
      q('[data-role="play"]').textContent = 'Pause';
      const tick = () => {
        if (state.t >= N_STAGES) { stopPlay(); return; }
        show(state.t + 1, true);
        // early stages change a lot, so they get more time on screen
        state.play = setTimeout(tick, reduce.matches ? 250 : (state.t < 10 ? 700 : 160));
      };
      state.play = setTimeout(tick, 0);
    }

    q('[data-role="next"]').addEventListener('click', () => { stopPlay(); show(state.t + 1, true); });
    q('[data-role="prev"]').addEventListener('click', () => { stopPlay(); show(state.t - 1, false); });
    q('[data-role="play"]').addEventListener('click', () => (state.play ? stopPlay() : startPlay()));
    q('[data-role="stage"]').addEventListener('input', e => { stopPlay(); show(+e.target.value, false); });
    q('[data-role="rate"]').addEventListener('input', e => { state.ratePos = +e.target.value; fit(); show(state.t, false); });
    root.querySelectorAll('[data-depth]').forEach(b => b.addEventListener('click', () => {
      state.depth = +b.dataset.depth;
      root.querySelectorAll('[data-depth]').forEach(x => x.setAttribute('aria-pressed', x === b));
      fit(); show(state.t, false);
    }));
    window.addEventListener('em-themechange', () => draw(1));
    fit(); show(1, false);
  };
})();

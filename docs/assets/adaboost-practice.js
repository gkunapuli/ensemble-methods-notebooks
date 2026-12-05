// AdaBoost in practice (Section 4.3): learning rate, number of rounds and early stopping.
// AdaBoost with stumps is trained in the browser on noisy moons. Training and validation error are
// averaged over 10 stratified folds, as in Listings 4.3 and 4.4, for every number of rounds up to 200.
(function () {
  'use strict';
  const { mulberry32 } = window.EM;
  const { makeMoons } = window.EM2D;
  const { fitAdaBoost, stagedScores } = window.EMBoost;
  const { boundary, lineChart, el } = window.EMPlot;

  const N = 300, NOISE = 0.35, SEED = 5, T = 200, K = 10, XR = [-2.5, 2.7], YR = [-1.85, 1.85];
  const RATES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

  // Stratified folds: shuffle each class, then deal its points out to the folds in turn.
  function stratifiedFolds(y, k, seed) {
    const rng = mulberry32(seed), fold = new Array(y.length);
    [0, 1].forEach(c => {
      const idx = y.map((v, i) => (v === c ? i : -1)).filter(i => i >= 0);
      for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      idx.forEach((i, r) => { fold[i] = r % k; });
    });
    return fold;
  }
  const errors = (S, y) => S.map(F => F.filter((f, i) => (f > 0 ? 1 : 0) !== y[i]).length / y.length);

  window.initAdaBoostPractice = function (root) {
    const q = s => root.querySelector(s);
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const data = makeMoons(N, NOISE, SEED), fold = stratifiedFolds(data.y, K, SEED);
    const state = { rate: 9, rounds: T };
    const results = {}; // rate index -> { trn, val, best, model }
    const pick = ix => ({ X: ix.map(i => data.X[i]), y: ix.map(i => data.y[i]) });

    // Cross validation for one learning rate, one fold per call so the page stays responsive.
    function* crossValidate(ri) {
      const lr = RATES[ri], trn = new Array(T).fill(0), val = new Array(T).fill(0);
      for (let k = 0; k < K; k++) {
        const a = pick(data.y.map((_, i) => i).filter(i => fold[i] !== k)), b = pick(data.y.map((_, i) => i).filter(i => fold[i] === k));
        const m = fitAdaBoost(a.X, a.y, { rounds: T, lr });
        errors(stagedScores(m, a.X), a.y).forEach((e, t) => { trn[t] += e / K; });
        errors(stagedScores(m, b.X), b.y).forEach((e, t) => { val[t] += e / K; });
        yield;
      }
      let best = 0; val.forEach((v, t) => { if (v < val[best] - 1e-12) best = t; }); // earliest round with the lowest error
      results[ri] = { trn, val, best, model: fitAdaBoost(data.X, data.y, { rounds: T, lr }) };
    }

    // Work queue: the reader's learning rate first, then the others in the background.
    let job = null, jobRate = -1;
    function schedule() {
      if (job) return;
      const next = results[state.rate] ? RATES.findIndex((_, i) => !results[i]) : state.rate;
      if (next < 0) return;
      const g = crossValidate(next); job = g; jobRate = next;
      const run = () => {
        if (job !== g) return; // abandoned: the reader moved to another learning rate
        if (g.next().done) { job = null; jobRate = -1; draw(); schedule(); return; }
        setTimeout(run, 0);
      };
      setTimeout(run, 0);
    }

    const rateIn = q('[data-role="rate"]'), roundsIn = q('[data-role="rounds"]');
    rateIn.addEventListener('input', () => { state.rate = +rateIn.value; draw(); if (!results[state.rate] && jobRate !== state.rate) { job = null; jobRate = -1; schedule(); } });
    roundsIn.addEventListener('input', () => { state.rounds = +roundsIn.value; draw(); });
    q('[data-role="stop"]').addEventListener('click', () => {
      const r = results[state.rate]; if (!r) return;
      state.rounds = r.best + 1; roundsIn.value = state.rounds; draw();
    });
    window.addEventListener('em-themechange', draw);

    function draw() {
      const lr = RATES[state.rate], t = state.rounds, r = results[state.rate];
      q('[data-out="rate"]').textContent = lr.toFixed(1);
      q('[data-out="rounds"]').textContent = t;
      q('[data-out="rounds2"]').textContent = t;
      q('[data-out="rate2"]').textContent = lr.toFixed(1);
      const cTrn = cssVar('--m-gpr'), cVal = cssVar('--m-dtr'), ink = cssVar('--ink');
      if (!r) {
        q('[data-out="val"]').textContent = '…';
        ['trn', 'val2', 'best', 'bestval'].forEach(k => { q(`[data-out="${k}"]`).textContent = '…'; });
        return;
      }
      const m = r.model;
      // shading: AdaBoost's probability estimate 1 / (1 + exp(-2F))
      const f = x => { let F = 0; for (let k = 0; k < t; k++) F += m[k].alpha * m[k].h(x); return 1 / (1 + Math.exp(-2 * F)); };
      boundary(q('[data-plot="map"]'), f, { W: 600, H: 427, xr: XR, yr: YR, res: 90, X: data.X, y: data.y, sizes: data.y.map(() => 3) });

      q('[data-out="val"]').textContent = (100 * r.val[t - 1]).toFixed(1) + '%';
      q('[data-out="trn"]').textContent = (100 * r.trn[t - 1]).toFixed(1) + '%';
      q('[data-out="val2"]').textContent = (100 * r.val[t - 1]).toFixed(1) + '%';
      q('[data-out="best"]').textContent = r.best + 1;
      q('[data-out="bestval"]').textContent = (100 * r.val[r.best]).toFixed(1) + '%';

      const pct = v => (100 * v).toFixed(0) + '%';
      const svg = q('[data-plot="curves"]');
      const ax = lineChart(svg, [{ values: r.trn, color: cTrn }, { values: r.val, color: cVal }],
        { W: 640, H: 230, yr: [0, 0.2], current: t - 1, yfmt: pct });
      [1, 25, 50, 75, 100, 125, 150, 175, 200].forEach(k => { el('text', { x: ax.cx(k - 1), y: 222, 'text-anchor': 'middle', fill: cssVar('--plot-ink'), 'font-size': 12 }, svg).textContent = k; });
      el('circle', { cx: ax.cx(r.best), cy: ax.cy(r.val[r.best]), r: 7, fill: 'none', stroke: ink, 'stroke-width': 2.5 }, svg);
      el('circle', { cx: ax.cx(t - 1), cy: ax.cy(r.val[t - 1]), r: 4.5, fill: cVal }, svg);
      el('circle', { cx: ax.cx(t - 1), cy: ax.cy(r.trn[t - 1]), r: 4.5, fill: cTrn }, svg);

      // lowest validation error for each learning rate, filled in as the background work finishes
      const bestByRate = RATES.map((_, i) => (results[i] ? results[i].val[results[i].best] : NaN));
      const atByRate = RATES.map((_, i) => (results[i] ? results[i].best + 1 : NaN));
      const rs = q('[data-plot="rates"]');
      const fin = bestByRate.filter(Number.isFinite);
      const yr2 = fin.length ? [Math.floor(100 * Math.min(...fin) - 1) / 100, Math.ceil(100 * Math.max(...fin) + 1) / 100] : [0, 0.2];
      const ax2 = lineChart(rs, [{ values: bestByRate, color: cVal, marker: 'square' }],
        { W: 640, H: 200, yr: yr2, current: state.rate, labels: RATES.map(v => v.toFixed(1)), yfmt: pct });
      atByRate.forEach((a, i) => { if (Number.isFinite(a)) el('text', { x: ax2.cx(i), y: ax2.cy(bestByRate[i]) - 12, 'text-anchor': 'middle', fill: cssVar('--plot-ink'), 'font-size': 12 }, rs).textContent = a; });
      q('[data-out="done"]').textContent = bestByRate.filter(Number.isFinite).length;
    }

    draw();
    schedule();
  };
})();

// AdaBoost vs. LogitBoost under label noise (Section 4.5).
// Both are trained in the browser for 20 rounds on two moons with a fraction of labels flipped.
// Point sizes show each point's pull on the next weak learner: the slope of the loss at its margin,
// relative to a point on the boundary (margin 0). AdaBoost: exp(-m). LogitBoost: 2 / (1 + exp(m)).
(function () {
  'use strict';
  const { makeMoons, flipLabels } = window.EM2D;
  const { fitAdaBoost, scoreAt, fitLogitBoost, logitScoreAt } = window.EMBoost;
  const { boundary, el } = window.EMPlot;

  const N = 200, NOISE = 0.125, ROUNDS = 20, XR = [-2.1, 2.1], YR = [-1.4, 1.4];
  const pullAda = m => Math.exp(-m), pullLogit = m => 2 / (1 + Math.exp(m));
  const lossAda = m => Math.exp(-m), lossLogit = m => Math.log(1 + Math.exp(-m)) / Math.LN2;
  const radius = p => Math.min(14, 2 + 3 * Math.sqrt(p));

  window.initLogitBoost = function (root) {
    const q = s => root.querySelector(s);
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const state = { seed: 13, flip: 0.1 };
    let cache = null;

    const slider = q('[data-role="flip"]');
    slider.addEventListener('input', () => { state.flip = +slider.value / 100; q('[data-out="flip"]').textContent = slider.value + '%'; train(); });
    q('[data-role="resample"]').addEventListener('click', () => { state.seed += 1; train(); });
    window.addEventListener('em-themechange', () => { if (cache) draw(); });

    function train() {
      const d = makeMoons(N, NOISE, state.seed), clean = d.y;
      const y = flipLabels(clean, state.flip, state.seed);
      const flipped = y.map((v, i) => (v !== clean[i] ? i : -1)).filter(i => i >= 0);
      const test = makeMoons(1000, NOISE, state.seed + 1000);
      const ada = scoreAt(fitAdaBoost(d.X, y, { rounds: ROUNDS }), ROUNDS);
      const logit = logitScoreAt(fitLogitBoost(d.X, y, { rounds: ROUNDS }), ROUNDS);
      const sign = i => (y[i] ? 1 : -1);
      const mA = d.X.map((x, i) => sign(i) * ada(x)), mL = d.X.map((x, i) => sign(i) * logit(x));
      const testErr = f => test.X.filter((x, i) => (f(x) > 0 ? 1 : 0) !== test.y[i]).length / test.y.length;
      cache = { d, y, flipped, ada, logit, mA, mL, errA: testErr(ada), errL: testErr(logit) };
      draw();
    }

    function draw() {
      const { d, y, flipped, ada, logit, mA, mL, errA, errL } = cache;
      const cA = cssVar('--m-dtr'), cL = cssVar('--m-gpr'), ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid');
      boundary(q('[data-plot="ada"]'), x => 1 / (1 + Math.exp(-2 * ada(x))), { W: 420, H: 280, xr: XR, yr: YR, res: 70, X: d.X, y, highlight: flipped, sizes: mA.map(m => radius(pullAda(m))) });
      boundary(q('[data-plot="logit"]'), x => 1 / (1 + Math.exp(-logit(x))), { W: 420, H: 280, xr: XR, yr: YR, res: 70, X: d.X, y, highlight: flipped, sizes: mL.map(m => radius(pullLogit(m))) });

      // loss shapes, with the flipped points placed at their margins
      const svg = q('[data-plot="loss"]'); svg.innerHTML = '';
      const W = 640, H = 260, P = { l: 40, r: 14, t: 12, b: 34 }, M = 3, YM = 6;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = m => P.l + (m + M) / (2 * M) * (W - P.l - P.r), sy = v => P.t + (1 - Math.min(v, YM) / YM) * (H - P.t - P.b);
      [0, 2, 4, 6].forEach(v => {
        el('line', { x1: P.l, x2: W - P.r, y1: sy(v), y2: sy(v), stroke: grid }, svg);
        el('text', { x: P.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v;
      });
      [-3, -2, -1, 0, 1, 2, 3].forEach(m => { el('text', { x: sx(m), y: H - 16, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = m; });
      el('text', { x: sx(-M) + 2, y: H - 2, fill: ink, 'font-size': 12 }, svg).textContent = '← wrong side (margin < 0)';
      el('text', { x: sx(M) - 2, y: H - 2, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = 'right side (margin > 0) →';
      const curve = (fn, attrs) => {
        const pts = []; for (let k = 0; k <= 240; k++) { const m = -M + 2 * M * k / 240; if (fn(m) <= YM) pts.push(`${sx(m).toFixed(1)},${sy(fn(m)).toFixed(1)}`); } // the curve stops at the top of the chart
        el('polyline', Object.assign({ points: pts.join(' '), fill: 'none' }, attrs), svg);
      };
      curve(m => (m < 0 ? 1 : 0), { stroke: ink, 'stroke-width': 1.5, 'stroke-dasharray': '2 4' });
      curve(lossAda, { stroke: cA, 'stroke-width': 3 });
      curve(lossLogit, { stroke: cL, 'stroke-width': 3, 'stroke-dasharray': '8 5' });
      const dot = (m, fn, col, shape) => {
        const mm = Math.max(-M, Math.min(M, m)), x = sx(mm), yv = sy(fn(mm)), clipped = m < -M || fn(mm) > YM;
        if (shape === 'square') el('rect', { x: x - 4.5, y: yv - 4.5, width: 9, height: 9, fill: clipped ? 'none' : col, stroke: col, 'stroke-width': 2 }, svg);
        else el('circle', { cx: x, cy: yv, r: 4.5, fill: clipped ? 'none' : col, stroke: col, 'stroke-width': 2 }, svg);
      };
      flipped.forEach(i => { dot(mA[i], lossAda, cA, 'circle'); dot(mL[i], lossLogit, cL, 'square'); });

      const avg = a => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
      const fmt = v => (Number.isFinite(v) ? v.toFixed(1) + '×' : '–');
      q('[data-out="nflip"]').textContent = flipped.length;
      q('[data-out="errA"]').textContent = (100 * errA).toFixed(1) + '%';
      q('[data-out="errL"]').textContent = (100 * errL).toFixed(1) + '%';
      q('[data-out="pullA"]').textContent = fmt(avg(flipped.map(i => pullAda(mA[i]))));
      q('[data-out="pullL"]').textContent = fmt(avg(flipped.map(i => pullLogit(mL[i]))));
      q('[data-out="maxA"]').textContent = fmt(Math.max(...mA.map(pullAda)));
      q('[data-out="maxL"]').textContent = fmt(Math.max(...mL.map(pullLogit)));
    }

    train();
  };
})();

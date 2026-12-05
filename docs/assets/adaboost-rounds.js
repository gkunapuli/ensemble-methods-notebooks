// AdaBoost round by round (Sections 4.1 and 4.2).
// AdaBoost with decision stumps (Listing 4.1) is trained in the browser on two moons.
// The reader steps through the rounds: point sizes show the sample weights, the small map shows the
// current stump, and the large map shows the weighted vote of all stumps so far.
(function () {
  'use strict';
  const { makeMoons } = window.EM2D;
  const { fitAdaBoost, stagedScores } = window.EMBoost;
  const { boundary, lineChart } = window.EMPlot;

  const N = 120, NOISE = 0.15, ROUNDS = 30, XR = [-2.1, 2.1], YR = [-1.4, 1.4];
  const radius = (d, n) => Math.min(16, 3.2 * Math.sqrt(d * n)); // equal weights (1/n) give radius 3.2; area grows with weight

  window.initAdaBoostRounds = function (root) {
    const q = s => root.querySelector(s);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const state = { seed: 3, t: 1 };
    let cache = null, timer = null;

    function train() {
      const d = makeMoons(N, NOISE, state.seed);
      const model = fitAdaBoost(d.X, d.y, { rounds: ROUNDS });
      const staged = stagedScores(model, d.X);
      const trainErr = staged.map(F => F.filter((f, i) => (f > 0 ? 1 : 0) !== d.y[i]).length / N);
      // weights after each round's update (what the next stump sees)
      const after = model.map((r, t) => (t + 1 < ROUNDS ? model[t + 1].D : (() => {
        const ys = d.y.map(v => (v ? 1 : -1));
        const D = r.D.map((w, i) => w * Math.exp(-r.alpha * (r.pred[i] === ys[i] ? 1 : -1)));
        const s = D.reduce((a, b) => a + b, 0); return D.map(w => w / s);
      })()));
      cache = { d, model, trainErr, after };
      draw();
    }

    function setRound(t) { state.t = Math.max(1, Math.min(ROUNDS, t)); draw(); }
    function stop() { if (timer) { clearInterval(timer); timer = null; } const b = q('[data-role="play"]'); b.textContent = 'Play'; b.setAttribute('aria-pressed', 'false'); }
    function play() {
      if (timer) { stop(); return; }
      if (state.t >= ROUNDS) state.t = 0;
      const b = q('[data-role="play"]'); b.textContent = 'Pause'; b.setAttribute('aria-pressed', 'true');
      const tick = () => { if (state.t >= ROUNDS) { stop(); return; } setRound(state.t + 1); };
      tick();
      timer = setInterval(tick, reduced.matches ? 1400 : 700);
    }

    q('[data-role="step"]').addEventListener('click', () => { stop(); setRound(state.t + 1); });
    q('[data-role="back"]').addEventListener('click', () => { stop(); setRound(state.t - 1); });
    q('[data-role="play"]').addEventListener('click', play);
    q('[data-role="reset"]').addEventListener('click', () => { stop(); setRound(1); });
    q('[data-role="resample"]').addEventListener('click', () => { stop(); state.seed += 1; state.t = 1; train(); });
    window.addEventListener('em-themechange', () => { if (cache) draw(); });

    function draw() {
      const { d, model, trainErr, after } = cache, t = state.t, r = model[t - 1];
      const ys = d.y.map(v => (v ? 1 : -1));
      const wrong = r.pred.map((p, i) => (p !== ys[i] ? i : -1)).filter(i => i >= 0);
      let sumA = 0; for (let k = 0; k < t; k++) sumA += Math.abs(model[k].alpha);
      const vote = x => { let F = 0; for (let k = 0; k < t; k++) F += model[k].alpha * model[k].h(x); return 0.5 + 0.5 * F / sumA; };

      // the weighted vote of the first t stumps; points sized by the weights after round t
      boundary(q('[data-plot="ensemble"]'), vote, { W: 600, H: 400, xr: XR, yr: YR, res: 90, X: d.X, y: d.y, sizes: after[t - 1].map(w => radius(w, N)) });
      // the stump of round t, on the weights it was trained with; its mistakes are outlined
      boundary(q('[data-plot="stump"]'), x => (r.h(x) > 0 ? 1 : 0), { W: 600, H: 400, xr: XR, yr: YR, res: 90, smooth: false, X: d.X, y: d.y, sizes: r.D.map(w => radius(w, N)), highlight: wrong });
      lineChart(q('[data-plot="error"]'), [
        { values: model.map(m => m.err), color: getComputedStyle(root).getPropertyValue('--m-mlp').trim(), marker: 'square' },
        { values: trainErr, color: getComputedStyle(root).getPropertyValue('--ensemble').trim(), marker: 'circle' },
      ], { W: 640, H: 200, yr: [0, 0.5], current: t - 1, labels: model.map((_, i) => String(i + 1)), yfmt: v => v.toFixed(2) });

      q('[data-out="round"]').textContent = t;
      q('[data-out="round2"]').textContent = t;
      q('[data-out="err"]').textContent = (100 * trainErr[t - 1]).toFixed(1) + '%';
      q('[data-out="stump-err"]').textContent = r.err.toFixed(3);
      q('[data-out="alpha"]').textContent = r.alpha.toFixed(3);
      q('[data-out="stump-err2"]').textContent = r.err.toFixed(3);
      q('[data-out="alpha2"]').textContent = r.alpha.toFixed(3);
      q('[data-out="wrong"]').textContent = wrong.length;
      const mx = Math.max(...after[t - 1]);
      q('[data-out="maxw"]').textContent = (mx * N).toFixed(1);
      q('[data-role="back"]').disabled = t <= 1;
      q('[data-role="step"]').disabled = t >= ROUNDS;
    }

    train();
  };
})();

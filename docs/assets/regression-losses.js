// Loss functions for regression (Section 7.1, with the losses of Section 7.3.1).
// Count data as in the notebook's Poisson example: x uniform on [0, 1.5], y ~ Poisson(exp(x + 0.8)).
// Four unregularized models are fit exactly, every time a point moves:
//   squared error   -> least squares line (closed form)
//   absolute error  -> least absolute deviations line (exact: an optimal line passes through two points,
//                      so every pair of points is tried)
//   Huber loss      -> line minimizing the Huber loss with threshold delta (iteratively reweighted least
//                      squares, run to convergence)
//   Poisson         -> Poisson regression, mean exp(a + b x) (Newton's method on the Poisson deviance)
(function () {
  'use strict';
  const { mulberry32, mean } = window.EM;
  const { el, cssVar } = window.EMPlot;

  const N = 30, X0 = 0, X1 = 1.5, YMAX = 40;
  function poissonDraw(rng, mu) { // Knuth's method; fine for the small means used here
    const L = Math.exp(-mu); let k = 0, p = 1;
    do { k += 1; p *= rng(); } while (p > L);
    return k - 1;
  }
  function makeData(seed) {
    const rng = mulberry32(seed), pts = [];
    for (let i = 0; i < N; i++) { const x = X0 + (X1 - X0) * rng(); pts.push({ x, y: poissonDraw(rng, Math.exp(x + 0.8)) }); }
    pts.sort((a, b) => a.x - b.x);
    return { xs: pts.map(p => p.x), ys: pts.map(p => p.y) };
  }

  // ---------- exact fits; each returns { a, b, f } ----------
  function line(a, b) { return { a, b, f: x => a + b * x }; }
  function wls(xs, ys, w) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    xs.forEach((x, i) => { const wi = w ? w[i] : 1; sw += wi; sx += wi * x; sy += wi * ys[i]; sxx += wi * x * x; sxy += wi * x * ys[i]; });
    const b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx);
    return [(sy - b * sx) / sw, b];
  }
  function fitSquared(xs, ys) { const [a, b] = wls(xs, ys); return line(a, b); }
  function fitAbsolute(xs, ys) {
    let best = null, bestLoss = Infinity;
    for (let i = 0; i < xs.length; i++) for (let j = i + 1; j < xs.length; j++) {
      if (xs[i] === xs[j]) continue;
      const b = (ys[j] - ys[i]) / (xs[j] - xs[i]), a = ys[i] - b * xs[i];
      let s = 0; for (let k = 0; k < xs.length; k++) s += Math.abs(ys[k] - a - b * xs[k]);
      if (s < bestLoss - 1e-9) { bestLoss = s; best = [a, b]; }
    }
    return line(best[0], best[1]);
  }
  const huberLoss = (r, d) => (Math.abs(r) <= d ? 0.5 * r * r : d * (Math.abs(r) - 0.5 * d));
  function fitHuber(xs, ys, delta) {
    let [a, b] = wls(xs, ys);
    for (let it = 0; it < 2000; it++) {
      const w = xs.map((x, i) => { const r = Math.abs(ys[i] - a - b * x); return r <= delta ? 1 : delta / r; });
      const [a2, b2] = wls(xs, ys, w);
      const done = Math.abs(a2 - a) + Math.abs(b2 - b) < 1e-13;
      a = a2; b = b2;
      if (done) break;
    }
    return line(a, b);
  }
  function poissonDeviance(xs, ys, a, b) {
    return xs.reduce((s, x, i) => { const mu = Math.exp(a + b * x), y = ys[i]; return s + 2 * ((y > 0 ? y * Math.log(y / mu) : 0) - (y - mu)); }, 0);
  }
  function fitPoisson(xs, ys) {
    let a = Math.log(Math.max(1e-6, mean(ys))), b = 0, dev = poissonDeviance(xs, ys, a, b);
    for (let it = 0; it < 200; it++) {
      let g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
      xs.forEach((x, i) => { const mu = Math.exp(a + b * x), r = mu - ys[i]; g0 += r; g1 += r * x; h00 += mu; h01 += mu * x; h11 += mu * x * x; });
      const det = h00 * h11 - h01 * h01, da = (h11 * g0 - h01 * g1) / det, db = (h00 * g1 - h01 * g0) / det;
      let t = 1, na, nb, nd;
      do { na = a - t * da; nb = b - t * db; nd = poissonDeviance(xs, ys, na, nb); t /= 2; } while (nd > dev + 1e-12 && t > 1e-10);
      const done = Math.abs(na - a) + Math.abs(nb - b) < 1e-14;
      a = na; b = nb; dev = nd;
      if (done) break;
    }
    return { a, b, f: x => Math.exp(a + b * x) };
  }

  const MODELS = [
    { id: 'sq', name: 'Squared error', color: '--m-gpr', fit: (xs, ys) => fitSquared(xs, ys) },
    { id: 'abs', name: 'Absolute error', color: '--m-dtr', fit: (xs, ys) => fitAbsolute(xs, ys) },
    { id: 'hub', name: 'Huber', color: '--m-krr', fit: (xs, ys, d) => fitHuber(xs, ys, d) },
    { id: 'poi', name: 'Poisson', color: '--m-mlp', fit: (xs, ys) => fitPoisson(xs, ys) },
  ];
  // Loss of one point as a function of its residual r = y - prediction (Poisson: half deviance for label y)
  const LOSS = {
    sq: r => 0.5 * r * r,
    abs: r => Math.abs(r),
    hub: (r, d) => huberLoss(r, d),
    poi: (r, d, y) => { const mu = y - r; if (mu <= 0) return NaN; return (y > 0 ? y * Math.log(y / mu) : 0) - (y - mu); },
  };
  const DELTAS = [0.25, 0.5, 1, 1.5, 2, 3, 5, 10];
  const SEED = 42;

  window.EMRegressionLosses = { makeData, fitSquared, fitAbsolute, fitHuber, fitPoisson, poissonDeviance, huberLoss, SEED, DELTAS };

  window.initRegressionLosses = function (root) {
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const data = makeData(SEED);
    const orig = data.ys.slice();
    const state = { ys: data.ys.slice(), sel: N - 1, deltaPos: 2, on: new Set(MODELS.map(m => m.id)), anim: null };
    const fitSvg = q('[data-plot="fit"]'), lossSvg = q('[data-plot="loss"]');
    const ySlider = q('[data-role="height"]'), pSlider = q('[data-role="point"]'), dSlider = q('[data-role="delta"]');
    const grid = Array.from({ length: 121 }, (_, i) => X0 + (X1 - X0) * i / 120);
    let baseFits = null, fits = null;

    function fitAll(ys) {
      const d = DELTAS[state.deltaPos], out = {};
      MODELS.forEach(m => { out[m.id] = m.fit(data.xs, ys, d); });
      return out;
    }
    function refitBase() { baseFits = fitAll(orig); }
    function refit() { fits = fitAll(state.ys); draw(); }

    // ---------- controls ----------
    const chips = q('[data-role="models"]');
    MODELS.forEach(m => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'model-toggle'; b.dataset.id = m.id; b.setAttribute('aria-pressed', 'true');
      b.style.setProperty('--c', `var(${m.color})`);
      b.innerHTML = `<span class="mname">${m.name}</span><span class="mscore" data-shift="${m.id}"></span>`;
      b.addEventListener('click', () => {
        if (state.on.has(m.id) && state.on.size === 1) return;
        state.on.has(m.id) ? state.on.delete(m.id) : state.on.add(m.id);
        b.setAttribute('aria-pressed', state.on.has(m.id)); draw();
      });
      chips.appendChild(b);
    });
    pSlider.max = N; pSlider.value = state.sel + 1;
    pSlider.addEventListener('input', () => { stopAnim(); state.sel = +pSlider.value - 1; ySlider.value = state.ys[state.sel]; draw(); });
    ySlider.addEventListener('input', () => { stopAnim(); state.ys[state.sel] = +ySlider.value; refit(); });
    dSlider.max = DELTAS.length - 1; dSlider.value = state.deltaPos;
    dSlider.addEventListener('input', () => { state.deltaPos = +dSlider.value; refitBase(); refit(); });
    q('[data-role="outlier"]').addEventListener('click', () => animateTo(35));
    q('[data-role="reset"]').addEventListener('click', () => { stopAnim(); state.ys = orig.slice(); refit(); });

    function stopAnim() { if (state.anim) cancelAnimationFrame(state.anim); state.anim = null; }
    function animateTo(target) {
      stopAnim();
      const i = state.sel, from = state.ys[i];
      if (reduce.matches) { state.ys[i] = target; refit(); return; }
      const t0 = performance.now(), dur = 900;
      const frame = now => {
        const u = Math.min(1, (now - t0) / dur), e = 1 - (1 - u) ** 3;
        state.ys[i] = from + (target - from) * e; refit();
        state.anim = u < 1 ? requestAnimationFrame(frame) : null;
      };
      state.anim = requestAnimationFrame(frame);
    }

    // ---------- dragging on the chart ----------
    const W = 640, H = 380, pad = { l: 40, r: 14, t: 14, b: 34 };
    const sx = x => pad.l + (x - X0) / (X1 - X0) * (W - pad.l - pad.r);
    const sy = y => pad.t + (YMAX - y) / YMAX * (H - pad.t - pad.b);
    const yFromSvg = py => Math.max(0, Math.min(YMAX, YMAX - (py - pad.t) / (H - pad.t - pad.b) * YMAX));
    function svgPoint(evt) {
      const p = fitSvg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
      return p.matrixTransform(fitSvg.getScreenCTM().inverse());
    }
    let dragging = false;
    fitSvg.addEventListener('pointerdown', evt => {
      const t = evt.target.closest('[data-i]'); if (!t) return;
      evt.preventDefault(); stopAnim();
      state.sel = +t.dataset.i; pSlider.value = state.sel + 1; dragging = true;
      fitSvg.setPointerCapture(evt.pointerId);
      state.ys[state.sel] = Math.round(yFromSvg(svgPoint(evt).y) * 10) / 10; refit();
    });
    fitSvg.addEventListener('pointermove', evt => {
      if (!dragging) return;
      state.ys[state.sel] = Math.round(yFromSvg(svgPoint(evt).y) * 10) / 10; refit();
    });
    const end = () => { dragging = false; };
    fitSvg.addEventListener('pointerup', end); fitSvg.addEventListener('pointercancel', end);

    // ---------- drawing ----------
    function shift(id) { // average gap between the current fit and the fit to the original data, over the x range
      return mean(grid.map(x => Math.abs(fits[id].f(x) - baseFits[id].f(x))));
    }
    function draw() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), pts = cssVar('--plot-points'), inkStrong = cssVar('--ink'), bg = cssVar('--bg');
      const delta = DELTAS[state.deltaPos], i = state.sel, ySel = state.ys[i], moved = Math.abs(ySel - orig[i]) > 1e-9;
      ySlider.value = ySel;
      q('[data-out="height"]').textContent = ySel.toFixed(1);
      q('[data-out="orig"]').textContent = orig[i];
      q('[data-out="point"]').textContent = `${i + 1} (x = ${data.xs[i].toFixed(2)})`;
      q('[data-out="delta"]').textContent = delta;
      q('[data-out="delta2"]').textContent = delta;
      MODELS.forEach(m => { q(`[data-shift="${m.id}"]`).textContent = 'moved ' + shift(m.id).toFixed(2); });
      q('[data-out="sq-shift"]').textContent = shift('sq').toFixed(2);
      q('[data-out="abs-shift"]').textContent = shift('abs').toFixed(2);
      q('[data-out="hub-shift"]').textContent = shift('hub').toFixed(2);
      q('[data-out="poi-shift"]').textContent = shift('poi').toFixed(2);

      // fit chart
      fitSvg.innerHTML = ''; fitSvg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      [0, 10, 20, 30, 40].forEach(v => {
        el('line', { x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v), stroke: gridC }, fitSvg);
        el('text', { x: pad.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, fitSvg).textContent = v;
      });
      [0, 0.5, 1, 1.5].forEach(v => { el('text', { x: sx(v), y: H - 12, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, fitSvg).textContent = v; });
      el('text', { x: W - pad.r, y: sy(0) - 6, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, fitSvg).textContent = 'x';
      el('text', { x: pad.l + 6, y: pad.t + 12, fill: ink, 'font-size': 12 }, fitSvg).textContent = 'count, y';
      // where the moved point started
      if (moved) {
        el('circle', { cx: sx(data.xs[i]), cy: sy(orig[i]), r: 5, fill: 'none', stroke: pts, 'stroke-width': 1.5, 'stroke-dasharray': '2 2' }, fitSvg);
        el('line', { x1: sx(data.xs[i]), x2: sx(data.xs[i]), y1: sy(orig[i]), y2: sy(ySel), stroke: pts, 'stroke-dasharray': '2 3' }, fitSvg);
      }
      const clipY = v => Math.max(-1, Math.min(YMAX + 1, v));
      MODELS.filter(m => state.on.has(m.id)).forEach(m => {
        const c = cssVar(m.color);
        if (moved) el('path', { d: 'M' + grid.map(x => `${sx(x).toFixed(1)},${sy(clipY(baseFits[m.id].f(x))).toFixed(1)}`).join('L'), fill: 'none', stroke: c, 'stroke-width': 1.5, 'stroke-dasharray': '4 4', opacity: 0.6 }, fitSvg);
        el('path', { d: 'M' + grid.map(x => `${sx(x).toFixed(1)},${sy(clipY(fits[m.id].f(x))).toFixed(1)}`).join('L'), fill: 'none', stroke: c, 'stroke-width': 3, 'stroke-linejoin': 'round' }, fitSvg);
      });
      data.xs.forEach((x, k) => {
        const g = el('g', { 'data-i': k, style: 'cursor:ns-resize;touch-action:none' }, fitSvg);
        el('circle', { cx: sx(x), cy: sy(state.ys[k]), r: 12, fill: 'transparent' }, g);
        el('circle', { cx: sx(x), cy: sy(state.ys[k]), r: k === i ? 6 : 4.2, fill: k === i ? inkStrong : pts, stroke: bg, 'stroke-width': 1.2 }, g);
        if (k === i) el('circle', { cx: sx(x), cy: sy(state.ys[k]), r: 10, fill: 'none', stroke: inkStrong, 'stroke-width': 1.5 }, g);
      });

      // loss chart: loss of the ringed point as a function of its residual
      const resid = {}; MODELS.forEach(m => { resid[m.id] = ySel - fits[m.id].f(data.xs[i]); });
      const maxR = Math.max(6, ...MODELS.filter(m => state.on.has(m.id)).map(m => Math.abs(resid[m.id]) * 1.15));
      const R = Math.ceil(maxR / 2) * 2, LW = 640, LH = 250, lp = { l: 40, r: 14, t: 12, b: 34 };
      const ytop = R;
      const lx = r => lp.l + (r + R) / (2 * R) * (LW - lp.l - lp.r), ly = v => lp.t + (ytop - v) / ytop * (LH - lp.t - lp.b);
      lossSvg.innerHTML = ''; lossSvg.setAttribute('viewBox', `0 0 ${LW} ${LH}`);
      [0, ytop / 2, ytop].forEach(v => {
        el('line', { x1: lp.l, x2: LW - lp.r, y1: ly(v), y2: ly(v), stroke: gridC }, lossSvg);
        el('text', { x: lp.l - 6, y: ly(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, lossSvg).textContent = +v.toPrecision(3);
      });
      [-R, -R / 2, 0, R / 2, R].forEach(v => { el('text', { x: lx(v), y: LH - 14, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, lossSvg).textContent = +v.toPrecision(3); });
      el('text', { x: LW - lp.r, y: LH - 1, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, lossSvg).textContent = 'residual, y − prediction';
      el('line', { x1: lx(0), x2: lx(0), y1: lp.t, y2: LH - lp.b, stroke: gridC }, lossSvg);
      const rs = Array.from({ length: 401 }, (_, k) => -R + 2 * R * k / 400);
      MODELS.filter(m => state.on.has(m.id)).forEach(m => {
        const c = cssVar(m.color), segs = []; let cur = [];
        rs.forEach(r => {
          const v = LOSS[m.id](r, delta, ySel);
          if (!Number.isFinite(v) || v > ytop * 1.02) { if (cur.length) segs.push(cur); cur = []; return; }
          cur.push(`${lx(r).toFixed(1)},${ly(v).toFixed(1)}`);
        });
        if (cur.length) segs.push(cur);
        segs.forEach(s => el('polyline', { points: s.join(' '), fill: 'none', stroke: c, 'stroke-width': 2.5 }, lossSvg));
        const r = resid[m.id], v = LOSS[m.id](r, delta, ySel);
        if (Number.isFinite(v)) {
          const off = v > ytop;
          el('circle', { cx: lx(r), cy: ly(Math.min(v, ytop)), r: off ? 7 : 5.5, fill: off ? bg : c, stroke: c, 'stroke-width': 2.5 }, lossSvg);
          if (off) el('text', { x: lx(r) + (r > 0 ? -10 : 10), y: ly(ytop) + 16, 'text-anchor': r > 0 ? 'end' : 'start', fill: c, 'font-size': 12 }, lossSvg).textContent = 'loss ' + (+v.toPrecision(3)) + ', off the chart';
        }
      });
    }

    window.addEventListener('em-themechange', () => { if (fits) draw(); });
    refitBase(); refit();
  };
})();

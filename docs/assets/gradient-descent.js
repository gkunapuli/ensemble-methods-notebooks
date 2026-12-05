// Gradient descent demo (Section 5.1).
// A ball rolls downhill on a loss surface: w <- w - eta * gradient(w), with a fixed step size eta.
// Surfaces: the notebook's Branin function (four minima) and the notebook's squared loss of a
// linear classifier on its 200-point make_blobs data (one bowl). The squared loss is quadratic,
// so it is stored exactly as 0.5 w'Aw - b'w + c with A = X'X, b = X'y, c = 0.5 y'y.
(function () {
  'use strict';
  const { el, cssVar, mix } = window.EMPlot;

  // ---------- surfaces ----------
  const a = 1, bB = 5.1 / (4 * Math.PI ** 2), cB = 5 / Math.PI, r = 6, s = 10, t = 1 / (8 * Math.PI);
  const branin = w => a * (w[1] - bB * w[0] ** 2 + cB * w[0] - r) ** 2 + s * (1 - t) * Math.cos(w[0]) + s;
  const braninGrad = w => {
    const inner = w[1] - bB * w[0] ** 2 + cB * w[0] - r;
    return [2 * a * inner * (-2 * bB * w[0] + cB) - s * (1 - t) * Math.sin(w[0]), 2 * a * inner];
  };
  // From the notebook's data: X, y = make_blobs(n_samples=200, centers=[[-1.5, -1.5], [1.5, 1.5]], random_state=42)
  const A = [[705.710723381038, 482.85092271596034], [482.85092271596034, 638.4279090934693]];
  const B = [162.82487246138524, 154.3487649183901], C = 50.0;
  const bowl = w => 0.5 * (w[0] * (A[0][0] * w[0] + A[0][1] * w[1]) + w[1] * (A[1][0] * w[0] + A[1][1] * w[1])) - B[0] * w[0] - B[1] * w[1] + C;
  const bowlGrad = w => [A[0][0] * w[0] + A[0][1] * w[1] - B[0], A[1][0] * w[0] + A[1][1] * w[1] - B[1]];

  const SURFACES = {
    branin: {
      f: branin, g: braninGrad, xr: [-5, 18], yr: [-10, 18], start: [-4, -5],
      levels: [1, 2, 4, 7, 12, 20, 50, 75, 125, 175],
      minima: [[-Math.PI, 12.275], [Math.PI, 2.275], [3 * Math.PI, 2.475], [5 * Math.PI, 12.875]],
      etas: [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25], eta: 6,
    },
    bowl: {
      f: bowl, g: bowlGrad, xr: [-1, 1], yr: [-1, 1], start: [0, -0.99],
      levels: [25, 50, 100, 150, 200, 300, 400, 600, 800, 1000],
      minima: [[0.13534703, 0.13939918]],
      etas: [0.00002, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.0015, 0.0018, 0.002, 0.0025], eta: 3,
    },
  };
  const MAX_STEPS = 300;

  // ---------- marching squares: line segments of f = level on a grid ----------
  function contours(Z, nx, ny, levels) {
    const segs = levels.map(() => []);
    const lerp = (v0, v1, lv) => (lv - v0) / (v1 - v0);
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const v = [Z[j][i], Z[j][i + 1], Z[j + 1][i + 1], Z[j + 1][i]];
      levels.forEach((lv, li) => {
        const pts = [];
        // edges: bottom (0-1), right (1-2), top (2-3), left (3-0); grid coordinates
        const E = [[0, 1, [i, j], [i + 1, j]], [1, 2, [i + 1, j], [i + 1, j + 1]], [2, 3, [i + 1, j + 1], [i, j + 1]], [3, 0, [i, j + 1], [i, j]]];
        E.forEach(([p, q, P, Q]) => {
          if ((v[p] < lv) !== (v[q] < lv)) { const u = lerp(v[p], v[q], lv); pts.push([P[0] + u * (Q[0] - P[0]), P[1] + u * (Q[1] - P[1])]); }
        });
        if (pts.length === 2) segs[li].push(pts);
        else if (pts.length === 4) { segs[li].push([pts[0], pts[1]]); segs[li].push([pts[2], pts[3]]); }
      });
    }
    return segs;
  }

  window.initGradientDescent = function (root) {
    const q = sel => root.querySelector(sel);
    const plot = q('[data-plot="surface"]'), lossSvg = q('[data-plot="loss"]'), slider = q('[data-role="eta"]');
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const W = 640, H = 520, pad = { l: 40, r: 12, t: 12, b: 34 };
    const state = { surface: 'branin', start: SURFACES.branin.start.slice(), etaPos: SURFACES.branin.eta, shown: 0, timer: null };
    let path = [], status = '', bg = null;

    const S = () => SURFACES[state.surface];
    const sx = x => pad.l + (x - S().xr[0]) / (S().xr[1] - S().xr[0]) * (W - pad.l - pad.r);
    const sy = y => H - pad.b - (y - S().yr[0]) / (S().yr[1] - S().yr[0]) * (H - pad.t - pad.b);
    const ix = px => S().xr[0] + (px - pad.l) / (W - pad.l - pad.r) * (S().xr[1] - S().xr[0]);
    const iy = py => S().yr[0] + (H - pad.b - py) / (H - pad.t - pad.b) * (S().yr[1] - S().yr[0]);

    // ---------- run gradient descent with a fixed step size ----------
    function run() {
      const { f, g, xr, yr, etas } = S(), eta = etas[state.etaPos];
      const span = Math.max(xr[1] - xr[0], yr[1] - yr[0]);
      let w = state.start.slice();
      path = [{ w, f: f(w) }]; status = 'max';
      for (let k = 1; k <= MAX_STEPS; k++) {
        const gr = g(w), nw = [w[0] - eta * gr[0], w[1] - eta * gr[1]], fv = f(nw);
        if (!Number.isFinite(fv) || !nw.every(Number.isFinite) || Math.abs(nw[0] - xr[0]) > 20 * span || Math.abs(nw[1] - yr[0]) > 20 * span) {
          path.push({ w: nw.map(v => (Number.isFinite(v) ? v : Math.sign(v || 1) * 1e9)), f: Infinity }); status = 'diverged'; break;
        }
        const moved = Math.hypot(nw[0] - w[0], nw[1] - w[1]);
        path.push({ w: nw, f: fv }); w = nw;
        if (moved <= 1e-5 * span) { status = 'converged'; break; }
      }
    }

    // ---------- background: shaded surface and contour lines (cached per surface and theme) ----------
    function paintBackground() {
      const { f, xr, yr, levels } = S();
      const nx = 161, ny = 161, Z = [];
      for (let j = 0; j < ny; j++) { const row = []; for (let i = 0; i < nx; i++) row.push(f([xr[0] + i / (nx - 1) * (xr[1] - xr[0]), yr[0] + j / (ny - 1) * (yr[1] - yr[0])])); Z.push(row); }
      const flat = Z.flat(), lo = Math.min(...flat), hi = Math.max(...flat);
      const wash = cssVar('--wash'), low = cssVar('--class0');
      const cv = document.createElement('canvas'); cv.width = nx; cv.height = ny;
      const ctx = cv.getContext('2d');
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const u = Math.log(Z[j][i] - lo + 1) / Math.log(hi - lo + 1); // 0 at the lowest point, 1 at the highest
        ctx.fillStyle = mix(wash, low, 0.55 * (1 - u) ** 2);
        ctx.fillRect(i, ny - 1 - j, 1, 1);
      }
      bg = { img: cv.toDataURL(), segs: contours(Z, nx, ny, levels), nx, ny };
    }

    // ---------- drawing ----------
    function draw() {
      const { xr, yr, levels, minima, etas } = S();
      const ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid'), ballC = cssVar('--m-dtr'), trail = cssVar('--ensemble'), startC = cssVar('--ink');
      plot.innerHTML = ''; plot.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const defs = el('defs', {}, plot), clip = el('clipPath', { id: 'gd-clip' }, defs);
      el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b }, clip);
      el('image', { href: bg.img, x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, preserveAspectRatio: 'none' }, plot);
      const gx = i => sx(xr[0] + i / (bg.nx - 1) * (xr[1] - xr[0])), gy = j => sy(yr[0] + j / (bg.ny - 1) * (yr[1] - yr[0]));
      bg.segs.forEach((segs, li) => {
        const d = segs.map(([p, q2]) => `M${gx(p[0]).toFixed(1)},${gy(p[1]).toFixed(1)}L${gx(q2[0]).toFixed(1)},${gy(q2[1]).toFixed(1)}`).join('');
        el('path', { d, fill: 'none', stroke: ink, 'stroke-width': 1, opacity: 0.25 + 0.45 * (1 - li / levels.length) }, plot);
      });
      // axes
      const ticks = (lo, hi) => { const step = (hi - lo) > 10 ? 5 : 0.5, out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(2)); return out; };
      ticks(xr[0], xr[1]).forEach(v => { el('text', { x: sx(v), y: H - pad.b + 18, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, plot).textContent = v; });
      ticks(yr[0], yr[1]).forEach(v => { el('text', { x: pad.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, plot).textContent = v; });
      el('text', { x: W - pad.r, y: H - 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, plot).textContent = 'w₁';
      el('text', { x: 4, y: pad.t + 10, fill: ink, 'font-size': 12 }, plot).textContent = 'w₂';
      el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'none', stroke: grid }, plot);
      // minima
      minima.forEach(m => el('path', { d: `M${sx(m[0]) - 5},${sy(m[1]) - 5}L${sx(m[0]) + 5},${sy(m[1]) + 5}M${sx(m[0]) - 5},${sy(m[1]) + 5}L${sx(m[0]) + 5},${sy(m[1]) - 5}`, stroke: ink, 'stroke-width': 2 }, plot));

      // path so far
      const shown = path.slice(0, state.shown + 1), g = el('g', { 'clip-path': 'url(#gd-clip)' }, plot);
      const clampPx = (v, lo, hi) => Math.max(lo - 4000, Math.min(hi + 4000, v));
      const pts = shown.map(p => `${clampPx(sx(p.w[0]), 0, W).toFixed(1)},${clampPx(sy(p.w[1]), 0, H).toFixed(1)}`);
      el('polyline', { points: pts.join(' '), fill: 'none', stroke: trail, 'stroke-width': 2, 'stroke-linejoin': 'round', opacity: 0.85 }, g);
      shown.forEach((p, i) => { if (i > 0) el('circle', { cx: clampPx(sx(p.w[0]), 0, W), cy: clampPx(sy(p.w[1]), 0, H), r: 2.2, fill: trail }, g); });
      const st = state.start;
      el('rect', { x: sx(st[0]) - 6, y: sy(st[1]) - 6, width: 12, height: 12, fill: startC, stroke: cssVar('--bg'), 'stroke-width': 1.5 }, plot);
      const cur = shown[shown.length - 1];
      el('circle', { cx: clampPx(sx(cur.w[0]), 0, W), cy: clampPx(sy(cur.w[1]), 0, H), r: 8, fill: ballC, stroke: cssVar('--bg'), 'stroke-width': 2 }, g);

      // readouts
      const done = state.shown >= path.length - 1, k = state.shown;
      q('[data-out="loss"]').textContent = Number.isFinite(cur.f) ? (cur.f >= 1000 ? cur.f.toExponential(1) : cur.f.toPrecision(3)) : '∞';
      q('[data-out="steps"]').textContent = k;
      q('[data-out="eta"]').textContent = etas[state.etaPos];
      q('[data-out="start"]').textContent = `(${st[0].toFixed(2)}, ${st[1].toFixed(2)})`;
      let msg = 'Rolling…';
      if (done) msg = status === 'converged' ? `Stopped moving after ${k} steps.` : status === 'diverged' ? `Diverged: step ${k} threw the ball off the map.` : `Still moving after ${MAX_STEPS} steps.`;
      q('[data-out="status"]').textContent = msg;

      // loss by step (log scale)
      const LW = 640, LH = 200, lp = { l: 52, r: 12, t: 12, b: 28 };
      lossSvg.innerHTML = ''; lossSvg.setAttribute('viewBox', `0 0 ${LW} ${LH}`);
      const fin = path.filter(p => Number.isFinite(p.f)).map(p => p.f);
      let lo = Math.log10(Math.min(...fin)), hi = Math.log10(Math.max(...fin));
      lo = Math.floor(lo); hi = Math.max(lo + 1, Math.ceil(hi));
      const n = Math.max(path.length - 1, 10);
      const lx = i => lp.l + i / n * (LW - lp.l - lp.r), ly = v => lp.t + (hi - Math.log10(v)) / (hi - lo) * (LH - lp.t - lp.b);
      for (let e = lo; e <= hi; e++) {
        el('line', { x1: lp.l, x2: LW - lp.r, y1: ly(10 ** e), y2: ly(10 ** e), stroke: grid }, lossSvg);
        el('text', { x: lp.l - 6, y: ly(10 ** e) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, lossSvg).textContent = e >= 4 || e <= -2 ? `1e${e}` : String(10 ** e);
      }
      [0, Math.round(n / 2), n].forEach(i => { el('text', { x: lx(i), y: LH - 8, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, lossSvg).textContent = i; });
      const lpts = shown.filter(p => Number.isFinite(p.f)).map((p, i) => `${lx(i).toFixed(1)},${ly(p.f).toFixed(1)}`);
      el('polyline', { points: lpts.join(' '), fill: 'none', stroke: trail, 'stroke-width': 2.5 }, lossSvg);
      if (Number.isFinite(cur.f)) el('circle', { cx: lx(k), cy: ly(cur.f), r: 5, fill: ballC }, lossSvg);
      else el('text', { x: lx(k - 1) + 6, y: lp.t + 12, fill: ballC, 'font-size': 13 }, lossSvg).textContent = '↑ off the chart';
    }

    // ---------- animation ----------
    function stop() { if (state.timer) { cancelAnimationFrame(state.timer); state.timer = null; } q('[data-role="play"]').textContent = 'Roll'; }
    function play() {
      if (state.shown >= path.length - 1) state.shown = 0;
      if (reduce.matches) { state.shown = path.length - 1; draw(); return; }
      q('[data-role="play"]').textContent = 'Pause';
      let last = 0;
      const tick = ts => {
        if (ts - last > 45) { last = ts; state.shown += 1; draw(); }
        if (state.shown >= path.length - 1) { stop(); draw(); return; }
        state.timer = requestAnimationFrame(tick);
      };
      state.timer = requestAnimationFrame(tick);
    }
    function restart() { stop(); run(); state.shown = 0; draw(); play(); }

    // ---------- controls ----------
    function setSurface(name) {
      stop(); state.surface = name; state.start = S().start.slice(); state.etaPos = S().eta;
      root.querySelectorAll('[data-surface]').forEach(b => b.setAttribute('aria-pressed', b.dataset.surface === name));
      slider.max = S().etas.length - 1; slider.value = state.etaPos;
      paintBackground(); restart();
    }
    root.querySelectorAll('[data-surface]').forEach(b => b.addEventListener('click', () => setSurface(b.dataset.surface)));
    slider.addEventListener('input', () => { state.etaPos = +slider.value; restart(); });
    q('[data-role="play"]').addEventListener('click', () => (state.timer ? stop() : play()));
    q('[data-role="step"]').addEventListener('click', () => { stop(); if (state.shown < path.length - 1) state.shown += 1; draw(); });
    q('[data-role="reset"]').addEventListener('click', () => { state.start = S().start.slice(); restart(); });

    function pickStart(evt) {
      const pt = plot.createSVGPoint(); pt.x = evt.clientX; pt.y = evt.clientY;
      const p = pt.matrixTransform(plot.getScreenCTM().inverse());
      const { xr, yr } = S(), w = [ix(p.x), iy(p.y)];
      if (w[0] < xr[0] || w[0] > xr[1] || w[1] < yr[0] || w[1] > yr[1]) return;
      state.start = w; restart();
    }
    plot.addEventListener('click', pickStart);
    plot.addEventListener('keydown', e => {
      const { xr, yr } = S(), dx = (xr[1] - xr[0]) / 40, dy = (yr[1] - yr[0]) / 40, st = state.start;
      const moves = { ArrowLeft: [-dx, 0], ArrowRight: [dx, 0], ArrowUp: [0, dy], ArrowDown: [0, -dy] };
      if (moves[e.key]) {
        e.preventDefault();
        state.start = [Math.max(xr[0], Math.min(xr[1], st[0] + moves[e.key][0])), Math.max(yr[0], Math.min(yr[1], st[1] + moves[e.key][1]))];
        stop(); run(); state.shown = 0; draw();
      } else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); restart(); }
    });

    window.addEventListener('em-themechange', () => { paintBackground(); draw(); });
    setSurface('branin');
  };
})();

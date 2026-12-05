// Parallel and sequential ensembles for regression (Sections 7.2 and 7.3), on one-feature data.
// Data: the notebook's curve g(x) = exp(-0.5 x) sin(1.25 pi x - 1.414) on [-1, 5] with Gaussian noise,
// plus a share of training points lifted far above the curve (outliers). Test points are clean.
//
// Random forest: each tree is a CART regression tree trained on a bootstrap sample, given as sample weights
// (the bootstrap counts), exactly as scikit-learn's RandomForestRegressor does. With one feature, a random
// forest is bagging. Split criterion 'squared_error' (leaf = weighted mean) or 'absolute_error'
// (leaf = weighted median).
//
// Gradient boosting follows scikit-learn's GradientBoostingRegressor (learning rate 0.1, no subsampling):
// start from the mean (squared) or median (absolute, Huber); fit a squared-error tree to the negative gradient (scikit-learn 1.9 maps 'friedman_mse' to 'squared_error');
// for absolute and Huber losses, replace each leaf value with the best constant for the loss in that leaf
// (median, or median plus the mean clipped difference for Huber). Huber's threshold is the 90th percentile of
// the absolute residuals, recomputed every round.
(function () {
  'use strict';
  const { mulberry32, gaussian, mean } = window.EM;

  const g = x => Math.exp(-0.5 * x) * Math.sin(1.25 * Math.PI * x - 1.414);
  const X0 = -1, X1 = 5, N_TRAIN = 150, N_TEST = 300, N_TREES = 100, RATE = 0.1;

  function makeData(seed, outFrac) {
    const rng = mulberry32(seed);
    const xs = Array.from({ length: N_TRAIN }, () => X0 + (X1 - X0) * rng());
    const clean = xs.map(g), sd = 0.08 * Math.max(...clean); // noise scale as in the notebook
    const ys = clean.map(v => v + sd * gaussian(rng));
    // outliers: a fixed random order of points, the first outFrac of them lifted by 1.5 to 3
    const order = Array.from({ length: N_TRAIN }, (_, i) => i);
    for (let i = N_TRAIN - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const lift = order.map(() => 1.5 + 1.5 * rng());
    const isOut = new Array(N_TRAIN).fill(false);
    order.slice(0, Math.round(outFrac * N_TRAIN)).forEach((i, k) => { ys[i] += lift[k]; isOut[i] = true; });
    const trng = mulberry32(seed + 1000);
    const txs = Array.from({ length: N_TEST }, () => X0 + (X1 - X0) * trng());
    const tys = txs.map(x => g(x) + sd * gaussian(trng));
    return { xs, ys, isOut, test: { xs: txs, ys: tys }, sd };
  }

  // ---------- weighted percentiles, as in scikit-learn ----------
  function wPercentile(vals, w, p, average) { // 'inverted_cdf' (average=false) or 'averaged_inverted_cdf'
    const idx = vals.map((_, i) => i).filter(i => w[i] > 0).sort((a, b) => vals[a] - vals[b]);
    const tot = idx.reduce((s, i) => s + w[i], 0), target = p / 100 * tot;
    let cum = 0;
    for (let k = 0; k < idx.length; k++) {
      cum += w[idx[k]];
      if (cum >= target - 1e-12 * tot) {
        if (average && Math.abs(cum - target) <= 1e-12 * tot && k + 1 < idx.length) return (vals[idx[k]] + vals[idx[k + 1]]) / 2;
        return vals[idx[k]];
      }
    }
    return vals[idx[idx.length - 1]];
  }

  // ---------- CART regression tree on one feature ----------
  // order: indices sorted by x (every node is a contiguous run of it). crit: 'squared_error' | 'absolute_error'
  function fitTree(xs, ys, w, order, maxDepth, crit) {
    const EPS = 2.220446049250313e-16;
    const leaves = [];
    function absDev(vals, ws) { // sum of w|y - median| for a list sorted by value
      let tot = 0; ws.forEach(v => { tot += v; });
      if (tot <= 0) return 0;
      let cum = 0, m = vals[0];
      for (let k = 0; k < vals.length; k++) { cum += ws[k]; if (cum >= tot / 2) { m = vals[k]; break; } }
      let s = 0; for (let k = 0; k < vals.length; k++) s += ws[k] * Math.abs(vals[k] - m);
      return s;
    }
    function leafValue(ix) {
      if (crit === 'absolute_error') return wPercentile(ix.map(i => ys[i]), ix.map(i => w[i]), 50, true);
      let sw = 0, s = 0; ix.forEach(i => { sw += w[i]; s += w[i] * ys[i]; });
      return s / sw;
    }
    function impurity(ix) {
      let sw = 0, s = 0, s2 = 0; ix.forEach(i => { sw += w[i]; s += w[i] * ys[i]; s2 += w[i] * ys[i] * ys[i]; });
      if (crit === 'absolute_error') { const srt = ix.slice().sort((a, b) => ys[a] - ys[b]); return absDev(srt.map(i => ys[i]), srt.map(i => w[i])) / sw; }
      return s2 / sw - (s / sw) ** 2;
    }
    function absErrorPass(seq) { // absolute error about the weighted median after adding each sample of seq in turn
      const n = seq.length, sortedIx = seq.slice().sort((a, b) => ys[a] - ys[b]), rank = new Map();
      sortedIx.forEach((i, r) => rank.set(i, r));
      const tw = new Float64Array(n + 1), twy = new Float64Array(n + 1);
      let maxPow2 = 1; while (maxPow2 <= n) maxPow2 <<= 1; maxPow2 >>= 1;
      let totW = 0, totWY = 0;
      const out = [];
      for (const i of seq) {
        const wi = w[i], wy = wi * ys[i];
        for (let f = rank.get(i) + 1; f <= n; f += f & -f) { tw[f] += wi; twy[f] += wy; }
        totW += wi; totWY += wy;
        // search: smallest rank whose cumulative weight passes half the total
        let target = 0.5 * totW, cur = 0, cw = 0, cwy = 0, bit = maxPow2, eqBit = 0, eqTarget = 0;
        while (bit !== 0) {
          const nx = cur + bit;
          if (nx <= n) {
            const nw = tw[nx];
            if (target === nw) { eqTarget = target; eqBit = bit; break; }
            else if (target > nw) { target -= nw; cur = nx; cw += nw; cwy += twy[nx]; }
          }
          bit >>= 1;
        }
        let idx = cur, prev = cur;
        if (bit !== 0) {
          prev = cur;
          while (bit !== 0) { const nx = prev + bit; if (nx <= n) { const nw = tw[nx]; if (target > nw) { target -= nw; prev = nx; } } bit >>= 1; }
          bit = eqBit; target = eqTarget;
          while (bit !== 0) { const nx = cur + bit; if (nx <= n) { const nw = tw[nx]; if (target >= nw) { target -= nw; cur = nx; cw += nw; cwy += twy[nx]; } } bit >>= 1; }
          idx = cur;
        }
        const yv = r => ys[sortedIx[r]];
        const med = idx !== prev ? (yv(prev) + yv(idx)) / 2 : yv(idx);
        const wr = totW - cw, wyr = totWY - cwy;
        out.push((wyr - med * wr) + (med * cw - cwy));
      }
      return out;
    }
    // For the squared error, sums are formed in the same order as scikit-learn, so near-ties between
    // splits break the same way: the root node sums its samples in their original order, child nodes in
    // order of x, and a child's impurity comes from its parent's split.
    function build(ix, depth, imp) {
      const node = { value: leafValue(ix) };
      if (imp === undefined) {
        if (crit === 'absolute_error') imp = impurity(ix);
        else {
          let sw = 0, s = 0, s2 = 0;
          ix.slice().sort((a, b) => a - b).forEach(i => { sw += w[i]; s += w[i] * ys[i]; s2 += w[i] * ys[i] * ys[i]; });
          imp = s2 / sw - (s / sw) * (s / sw);
        }
      }
      if (depth >= maxDepth || ix.length < 2 || imp <= EPS) { leaves.push(node); node.ix = ix; return node; }
      let best = -Infinity, bestK = -1, impL, impR;
      if (crit === 'absolute_error') {
        // absolute errors of every prefix and suffix, computed as scikit-learn does (Fenwick tree and
        // the pinball-loss identity), so that near-ties between splits break the same way
        const left = absErrorPass(ix), right = absErrorPass(ix.slice().reverse()).reverse();
        let wt = 0; ix.forEach(i => { wt += w[i]; });
        let wl = 0;
        for (let k = 0; k < ix.length - 1; k++) {
          wl += w[ix[k]];
          if (xs[ix[k + 1]] <= xs[ix[k]] + 1e-7) continue;
          const wr = wt - wl, proxy = -wr * (right[k + 1] / wr) - wl * (left[k] / wl);
          if (proxy > best) { best = proxy; bestK = k; }
        }
      } else {
        const tot = depth === 0 ? ix.slice().sort((a, b) => a - b) : ix;
        let wt = 0, st = 0, s2t = 0; tot.forEach(i => { wt += w[i]; st += w[i] * ys[i]; s2t += w[i] * ys[i] * ys[i]; });
        let wl = 0, sl = 0;
        for (let k = 0; k < ix.length - 1; k++) {
          const i = ix[k]; wl += w[i]; sl += w[i] * ys[i];
          if (xs[ix[k + 1]] <= xs[i] + 1e-7) continue;
          const wr = wt - wl, sr = st - sl;
          const proxy = sl * sl / wl + sr * sr / wr; // scikit-learn's proxy for the squared error
          if (proxy > best) { best = proxy; bestK = k; }
        }
        if (bestK >= 0) {
          // scikit-learn resets its criterion and moves to the chosen split from whichever end is nearer
          const m = bestK + 1, n = ix.length;
          let wL = 0, sL = 0, s2L = 0;
          if (m <= n - m) for (let k = 0; k < m; k++) { const i = ix[k]; wL += w[i]; sL += w[i] * ys[i]; }
          else { wL = wt; sL = st; for (let k = n - 1; k >= m; k--) { const i = ix[k]; wL -= w[i]; sL -= w[i] * ys[i]; } }
          for (let k = 0; k < m; k++) { const i = ix[k]; s2L += w[i] * ys[i] * ys[i]; }
          const wR = wt - wL, sR = st - sL, s2R = s2t - s2L;
          impL = s2L / wL - (sL / wL) * (sL / wL); impR = s2R / wR - (sR / wR) * (sR / wR);
        }
      }
      if (bestK < 0) { leaves.push(node); node.ix = ix; return node; }
      node.thr = xs[ix[bestK]] / 2 + xs[ix[bestK + 1]] / 2; // as scikit-learn computes it
      node.left = build(ix.slice(0, bestK + 1), depth + 1, impL);
      node.right = build(ix.slice(bestK + 1), depth + 1, impR);
      return node;
    }
    const root = build(order.filter(i => w[i] > 0), 0); // like scikit-learn, samples with zero weight are left out
    const predict = x => { let n = root; while (n.left) n = x <= n.thr ? n.left : n.right; return n.value; };
    predict.leaves = leaves; predict.root = root;
    return predict;
  }

  const mse = (y, p) => mean(y.map((v, i) => (v - p[i]) ** 2));
  const mae = (y, p) => mean(y.map((v, i) => Math.abs(v - p[i])));

  // ---------- random forest (bagging on one feature) ----------
  function randomForest(data, grid, crit, depth, seed) {
    const { xs, ys, test } = data, n = xs.length, order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
    const rng = mulberry32(seed);
    const sumG = grid.map(() => 0), sumT = test.xs.map(() => 0), stages = [], counts = [];
    for (let t = 1; t <= N_TREES; t++) {
      const w = new Array(n).fill(0);
      for (let k = 0; k < n; k++) w[Math.floor(rng() * n)] += 1;
      counts.push(w);
      const h = fitTree(xs, ys, w, order, depth, crit);
      const hg = grid.map(h);
      hg.forEach((v, i) => { sumG[i] += v; }); test.xs.forEach((x, i) => { sumT[i] += h(x); });
      const Ft = sumT.map(v => v / t);
      stages.push({ Fg: sumG.map(v => v / t), hg, inBag: w, tstMse: mse(test.ys, Ft), tstMae: mae(test.ys, Ft) });
    }
    stages.counts = counts;
    return stages;
  }

  // ---------- gradient boosting ----------
  function gradientBoosting(data, grid, loss, depth) {
    const { xs, ys, test } = data, n = xs.length, order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
    const ones = new Array(n).fill(1);
    const init = loss === 'squared_error' ? mean(ys) : wPercentile(ys, ones, 50, true); // DummyRegressor(strategy='quantile', quantile=0.5)
    let F = xs.map(() => init), Ft = test.xs.map(() => init), Fg = grid.map(() => init);
    const stages = [];
    for (let t = 1; t <= N_TREES; t++) {
      const r = ys.map((y, i) => y - F[i]);
      let grad, delta = null;
      if (loss === 'squared_error') grad = r;
      else if (loss === 'absolute_error') grad = r.map(v => Math.sign(v));
      else { delta = wPercentile(r.map(Math.abs), ones, 90, false); grad = r.map(v => (Math.abs(v) <= delta ? v : delta * Math.sign(v))); }
      const h = fitTree(xs, grad, ones, order, depth, 'squared_error');
      if (loss !== 'squared_error') h.leaves.forEach(leaf => {
        const rv = leaf.ix.map(i => r[i]), m = wPercentile(rv, leaf.ix.map(() => 1), 50, false);
        leaf.value = loss === 'absolute_error' ? m : m + mean(rv.map(v => Math.sign(v - m) * Math.min(delta, Math.abs(v - m))));
      });
      const Fprev = Fg;
      F = F.map((v, i) => v + RATE * h(xs[i]));
      Ft = Ft.map((v, i) => v + RATE * h(test.xs[i]));
      Fg = grid.map((x, i) => Fg[i] + RATE * h(x));
      stages.push({ h, Fg, Fprev, tstMse: mse(test.ys, Ft), tstMae: mae(test.ys, Ft), trnMse: mse(ys, F) });
    }
    stages.init = init;
    return stages;
  }


  // ---------------- the page ----------------
  const LOSSES = {
    rf: [{ id: 'squared_error', name: 'Squared error', note: 'leaf = mean', color: '--m-gpr' }, { id: 'absolute_error', name: 'Absolute error', note: 'leaf = median', color: '--m-dtr' }],
    gb: [{ id: 'squared_error', name: 'Squared error', color: '--m-gpr' }, { id: 'absolute_error', name: 'Absolute error', color: '--m-dtr' }, { id: 'huber', name: 'Huber', color: '--m-krr' }],
  };
  const FRACS = [0, 0.05, 0.1, 0.2], SEED = 7, RF_SEED = 11;

  window.initRegressionEnsembles = function (root) {
    const { el, cssVar, lineChart } = window.EMPlot;
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const grid = Array.from({ length: 241 }, (_, i) => X0 + (X1 - X0) * i / 240);
    const state = { ens: 'rf', loss: { rf: 'squared_error', gb: 'squared_error' }, depth: { rf: 4, gb: 3 }, frac: 0.1, t: N_TREES, play: null };
    let data = null, runs = null;

    function compute() {
      data = makeData(SEED, state.frac);
      runs = {};
      LOSSES[state.ens].forEach(l => {
        runs[l.id] = state.ens === 'rf' ? randomForest(data, grid, l.id, state.depth.rf, RF_SEED) : gradientBoosting(data, grid, l.id, state.depth.gb);
      });
      buildChips(); draw();
    }

    // ---------- controls ----------
    const chips = q('[data-role="losses"]');
    function buildChips() {
      chips.innerHTML = '';
      LOSSES[state.ens].forEach(l => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'model-toggle'; b.style.setProperty('--c', `var(${l.color})`);
        b.setAttribute('aria-pressed', state.loss[state.ens] === l.id);
        b.innerHTML = `<span class="mname">${l.name}</span><span class="mscore" data-score="${l.id}"></span>`;
        b.addEventListener('click', () => { state.loss[state.ens] = l.id; chips.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); draw(); });
        chips.appendChild(b);
      });
    }
    function seg(sel, attr, fn) {
      root.querySelectorAll(sel).forEach(b => b.addEventListener('click', () => {
        root.querySelectorAll(sel).forEach(x => x.setAttribute('aria-pressed', x === b)); fn(b.getAttribute(attr));
      }));
    }
    seg('[data-ens]', 'data-ens', v => { stop(); state.ens = v; syncDepth(); compute(); });
    seg('[data-frac]', 'data-frac', v => { stop(); state.frac = +v; compute(); });
    seg('[data-depth]', 'data-depth', v => { stop(); state.depth[state.ens] = +v; compute(); });
    function syncDepth() { root.querySelectorAll('[data-depth]').forEach(x => x.setAttribute('aria-pressed', +x.dataset.depth === state.depth[state.ens])); }
    const slider = q('[data-role="trees"]');
    slider.max = N_TREES;
    slider.addEventListener('input', () => { stop(); state.t = +slider.value; draw(); });
    q('[data-role="prev"]').addEventListener('click', () => { stop(); state.t = Math.max(1, state.t - 1); draw(); });
    q('[data-role="next"]').addEventListener('click', () => { stop(); state.t = Math.min(N_TREES, state.t + 1); draw(); });
    const playBtn = q('[data-role="play"]');
    playBtn.addEventListener('click', () => {
      if (state.play) { stop(); return; }
      if (reduce.matches) { state.t = N_TREES; draw(); return; }
      if (state.t >= N_TREES) state.t = 0;
      playBtn.textContent = 'Pause';
      const step = () => { state.t += 1; draw(); if (state.t < N_TREES) state.play = setTimeout(step, state.t < 10 ? 350 : 70); else stop(); };
      step();
    });
    function stop() { if (state.play) clearTimeout(state.play); state.play = null; playBtn.textContent = 'Play from tree 1'; }

    // ---------- drawing ----------
    function draw() {
      const ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), pts = cssVar('--plot-points'), outC = cssVar('--class1');
      const ensC = cssVar('--ensemble'), bg = cssVar('--bg');
      const L = LOSSES[state.ens].find(l => l.id === state.loss[state.ens]), lc = cssVar(L.color);
      const S = runs[L.id], cur = S[state.t - 1];
      slider.value = state.t;
      q('[data-out="t"]').textContent = state.t;
      q('[data-out="t2"]').textContent = state.t;
      q('[data-out="plural"]').textContent = state.t === 1 ? '' : 's';
      q('[data-out="ens"]').textContent = state.ens === 'rf' ? 'the random forest' : 'gradient boosting';
      q('[data-out="loss"]').textContent = L.name.toLowerCase();
      q('[data-out="mse"]').textContent = cur.tstMse.toFixed(3);
      q('[data-out="mae"]').textContent = cur.tstMae.toFixed(3);
      LOSSES[state.ens].forEach(l => { const e = chips.querySelector(`[data-score="${l.id}"]`); if (e) e.textContent = 'MSE ' + runs[l.id][state.t - 1].tstMse.toFixed(3); });
      const best = S.reduce((b, s, i) => (s.tstMse < S[b].tstMse ? i : b), 0);
      q('[data-out="best"]').textContent = `${best + 1} (${S[best].tstMse.toFixed(3)})`;
      q('[data-out="depthv"]').textContent = state.depth[state.ens];

      // prediction chart
      const svg = q('[data-plot="fit"]'); svg.innerHTML = '';
      const W = 640, H = 360, pad = { l: 36, r: 12, t: 12, b: 28 }, Y0 = -1.6, Y1 = 4.6;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = x => pad.l + (x - X0) / (X1 - X0) * (W - pad.l - pad.r), sy = y => pad.t + (Y1 - y) / (Y1 - Y0) * (H - pad.t - pad.b);
      const clip = v => Math.max(Y0, Math.min(Y1, v));
      const path = vals => 'M' + grid.map((x, i) => `${sx(x).toFixed(1)},${sy(clip(vals[i])).toFixed(1)}`).join('L');
      [-1, 0, 1, 2, 3, 4].forEach(v => {
        el('line', { x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v), stroke: gridC }, svg);
        el('text', { x: pad.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v;
      });
      [-1, 0, 1, 2, 3, 4, 5].forEach(v => { el('text', { x: sx(v), y: H - 8, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = v; });
      el('path', { d: 'M' + grid.map(x => `${sx(x).toFixed(1)},${sy(g(x)).toFixed(1)}`).join('L'), fill: 'none', stroke: ink, 'stroke-width': 1.5, 'stroke-dasharray': '5 5' }, svg);
      const inBag = state.ens === 'rf' ? cur.inBag : null;
      data.xs.forEach((x, i) => {
        const out = data.isOut[i], faded = inBag && inBag[i] === 0;
        el('circle', { cx: sx(x), cy: sy(clip(data.ys[i])), r: out ? 4.6 : 3.4, fill: out ? 'none' : pts, stroke: out ? outC : 'none', 'stroke-width': 2, opacity: faded ? 0.25 : 1 }, svg);
      });
      if (state.ens === 'rf') el('path', { d: path(cur.hg), fill: 'none', stroke: lc, 'stroke-width': 1.5, opacity: 0.8 }, svg);
      else el('path', { d: path(cur.Fprev), fill: 'none', stroke: lc, 'stroke-width': 1.5, 'stroke-dasharray': '4 4', opacity: 0.8 }, svg);
      el('path', { d: path(cur.Fg), fill: 'none', stroke: lc, 'stroke-width': 3.5, 'stroke-linejoin': 'round' }, svg);

      // test error by number of trees
      const cv = q('[data-plot="curve"]');
      const series = LOSSES[state.ens].map(l => ({ values: runs[l.id].map(s => s.tstMse), color: cssVar(l.color), name: l.name }));
      const all = series.flatMap(s => s.values);
      const axes = lineChart(cv, series, { W: 640, H: 230, current: state.t - 1, yr: [0, Math.max(...all) * 1.05], yfmt: v => v.toFixed(2) });
      cv.querySelectorAll('polyline').forEach((p, k) => { if (LOSSES[state.ens][k].id !== L.id) { p.setAttribute('stroke-width', 1.5); p.setAttribute('opacity', 0.55); } else p.setAttribute('stroke-width', 3); });
      [1, 25, 50, 75, 100].forEach(k => { el('text', { x: axes.cx(k - 1), y: 224, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, cv).textContent = k; });
      el('circle', { cx: axes.cx(state.t - 1), cy: axes.cy(cur.tstMse), r: 5.5, fill: lc, stroke: bg, 'stroke-width': 1.5 }, cv);
    }

    window.addEventListener('em-themechange', () => { if (runs) draw(); });
    syncDepth(); compute();
  };

  window.EMRegressionEnsembles = { g, makeData, fitTree, randomForest, gradientBoosting, wPercentile, X0, X1, N_TREES, RATE };
})();

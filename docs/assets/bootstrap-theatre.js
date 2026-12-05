// Bagging and random forest demo (Sections 2.2 and 2.3).
// Up to 100 decision trees are trained in the browser on 2D moons data. Each tree gets its own
// bootstrap sample (or the whole training set when bootstrap is off), and in random-forest mode each
// split may only use one feature chosen at random. The trees vote by majority, as in Listing 2.2.
(function () {
  'use strict';
  const { mulberry32 } = window.EM;
  const { makeMoons, bootstrap, fitTreeND } = window.EM2D;
  const { el, mix } = window.EMPlot;

  const N_TRAIN = 200, N_TEST = 1000, NOISE = 0.36, MAX_T = 100, RES = 60;
  const XR = [-2.3, 2.3], YR = [-1.6, 1.6], PW = 460, PH = 320;

  // Mean pairwise correlation of the trees' mistakes on the test set (1 = they err on exactly the same points).
  function errorCorrelation(errs) {
    let s = 0, c = 0;
    const stats = errs.map(e => {
      let m = 0; for (let i = 0; i < e.length; i++) m += e[i];
      m /= e.length; let v = 0; for (let i = 0; i < e.length; i++) v += (e[i] - m) ** 2;
      return { m, v };
    });
    for (let a = 0; a < errs.length; a++) for (let b = a + 1; b < errs.length; b++) {
      const ea = errs[a], eb = errs[b], A = stats[a], B = stats[b];
      if (A.v === 0 || B.v === 0) continue;
      let cov = 0; for (let i = 0; i < ea.length; i++) cov += (ea[i] - A.m) * (eb[i] - B.m);
      s += cov / Math.sqrt(A.v * B.v); c++;
    }
    return c ? s / c : NaN;
  }

  // Train MAX_T trees for one mode. Tree t uses the same bootstrap sample in both modes,
  // so bagging and random forest differ only in how features are chosen at each split.
  function buildForest(data, opts) {
    const { train, test } = data, n = train.y.length, trees = [];
    for (let t = 0; t < MAX_T; t++) {
      const rngB = mulberry32(opts.seed * 7919 + t * 104729 + 11);
      const rngF = mulberry32(opts.seed * 3571 + t * 15485863 + 29);
      const idx = opts.boot ? bootstrap(n, rngB) : train.y.map((_, i) => i);
      const counts = new Array(n).fill(0); idx.forEach(i => { counts[i] += 1; });
      const f = fitTreeND(idx.map(i => train.X[i]), idx.map(i => train.y[i]),
        { maxDepth: opts.depth, maxFeatures: opts.mode === 'rf' ? 1 : 2, rng: rngF });
      const testPred = new Uint8Array(test.y.length), err = new Uint8Array(test.y.length);
      let correct = 0;
      test.X.forEach((x, i) => { testPred[i] = f(x) >= 0.5 ? 1 : 0; err[i] = testPred[i] !== test.y[i] ? 1 : 0; correct += 1 - err[i]; });
      const grid = new Uint8Array(RES * RES);
      for (let i = 0; i < RES; i++) for (let j = 0; j < RES; j++) {
        grid[i * RES + j] = f([XR[0] + (i + 0.5) / RES * (XR[1] - XR[0]), YR[0] + (j + 0.5) / RES * (YR[1] - YR[0])]) >= 0.5 ? 1 : 0;
      }
      trees.push({ f, idx, counts, testPred, err, acc: correct / test.y.length, grid });
    }
    // accuracy of the majority vote of the first k trees, k = 1..MAX_T (a tie counts as class 1, as accuracy() does)
    const votes = new Float64Array(test.y.length), curve = [], single = [];
    let accSum = 0;
    trees.forEach((tr, k) => {
      let correct = 0;
      for (let i = 0; i < votes.length; i++) { votes[i] += tr.testPred[i]; correct += ((votes[i] / (k + 1) >= 0.5 ? 1 : 0) === test.y[i]) ? 1 : 0; }
      curve.push(correct / votes.length); accSum += tr.acc; single.push(accSum / (k + 1));
    });
    return { trees, curve, single };
  }

  function makeData(seed) {
    return { train: makeMoons(N_TRAIN, NOISE, seed), test: makeMoons(N_TEST, NOISE, seed + 1) };
  }

  window.initBootstrapTheatre = function (root) {
    const q = s => root.querySelector(s);
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const state = { seed: 4190, depth: 10, T: 25, boot: true, mode: 'bag' };
    let forests = null, data = null, anim = null, playing = false;

    const treesSlider = q('[data-role="trees"]'), depthSlider = q('[data-role="depth"]');
    const stepBtn = q('[data-role="step"]'), playBtn = q('[data-role="play"]');

    // ---------- controls ----------
    root.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
      state.mode = b.dataset.mode;
      root.querySelectorAll('[data-mode]').forEach(x => x.setAttribute('aria-pressed', x === b));
      stop(); draw();
    }));
    q('[data-role="boot"]').addEventListener('change', e => { state.boot = e.target.checked; stop(); compute(); });
    depthSlider.addEventListener('input', () => { state.depth = +depthSlider.value; stop(); compute(); });
    treesSlider.addEventListener('input', () => { stop(); state.T = +treesSlider.value; draw(); });
    stepBtn.addEventListener('click', () => { stopPlay(); if (!anim) step(); });
    playBtn.addEventListener('click', () => { if (playing) { stopPlay(); return; } playing = true; playBtn.textContent = 'Pause'; playBtn.setAttribute('aria-pressed', 'true'); if (state.T >= MAX_T) { state.T = 1; draw(); } if (!anim) step(); });
    q('[data-role="restart"]').addEventListener('click', () => { stop(); state.T = 1; draw(); });
    q('[data-role="resample"]').addEventListener('click', () => { stop(); state.seed += 1; compute(); });
    window.addEventListener('em-themechange', () => { if (forests) draw(); });
    let rz = null; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (forests) drawBars(); }, 150); });

    function stopPlay() { playing = false; playBtn.textContent = 'Play'; playBtn.setAttribute('aria-pressed', 'false'); }
    function stop() { stopPlay(); if (anim) { cancelAnimationFrame(anim.raf); clearTimeout(anim.timer); anim = null; } }

    function compute() {
      data = makeData(state.seed);
      forests = {
        bag: buildForest(data, { seed: state.seed, depth: state.depth, boot: state.boot, mode: 'bag' }),
        rf: buildForest(data, { seed: state.seed, depth: state.depth, boot: state.boot, mode: 'rf' }),
      };
      draw();
    }

    // ---------- the animated step: draw a bootstrap sample, fade in the new tree, add its vote ----------
    function step() {
      if (state.T >= MAX_T) { stopPlay(); return; }
      const tree = forests[state.mode].trees[state.T]; // the next tree (index T is tree number T + 1)
      const fast = playing, drawMs = fast ? 450 : 1600, fadeMs = fast ? 250 : 600;
      if (reduceMotion.matches) { state.T += 1; draw(); next(); return; }
      const counts = new Array(N_TRAIN).fill(0), t0 = performance.now();
      anim = {};
      setTreeCaption(state.T + 1, null);
      const frame = now => {
        const p = Math.min(1, (now - t0) / drawMs), k = state.boot ? Math.floor(p * N_TRAIN) : N_TRAIN;
        for (let i = counts.reduce((a, b) => a + b, 0); i < k; i++) counts[tree.idx[i]] += 1;
        drawTreePanel(null, counts, state.boot && k < N_TRAIN ? tree.idx[k - 1] : -1);
        q('[data-out="drawn"]').textContent = state.boot ? `${k} of ${N_TRAIN} draws` : 'whole training set';
        if (p < 1) { anim.raf = requestAnimationFrame(frame); return; }
        drawTreePanel(tree, counts, -1, fadeMs);
        setTreeCaption(state.T + 1, tree);
        anim.timer = setTimeout(() => { anim = null; state.T += 1; draw(true); next(); }, fadeMs + 80);
      };
      anim.raf = requestAnimationFrame(frame);
    }
    function next() {
      if (!playing) return;
      if (state.T >= MAX_T) { stopPlay(); return; }
      anim = { timer: setTimeout(() => { anim = null; step(); }, reduceMotion.matches ? 60 : 150) };
    }

    // ---------- drawing ----------
    function setTreeCaption(num, tree) {
      q('[data-out="treenum"]').textContent = num;
      const left = tree ? tree.counts.filter(c => c === 0).length : null;
      q('[data-out="left-out"]').textContent = left == null ? '…' : String(left);
      q('[data-out="tree-acc"]').textContent = tree ? tree.acc.toFixed(3) : '…';
    }

    function drawTreePanel(tree, counts, latest, fadeMs) {
      const svg = q('[data-plot="tree"]');
      const { sx, sy } = window.EMPlot.boundary(svg, tree ? tree.f : null, { W: PW, H: PH, xr: XR, yr: YR, res: RES, smooth: false });
      // lighten the tree's hard boundary so the sample's dots stay visible on top of it
      el('rect', { x: 0, y: 0, width: PW, height: PH, fill: cssVar(tree ? '--wash' : '--bg'), opacity: tree ? 0.4 : 1 }, svg);
      const img = svg.querySelector('image');
      if (img && fadeMs) {
        img.style.opacity = '0'; img.style.transition = `opacity ${fadeMs}ms ease-out`;
        requestAnimationFrame(() => requestAnimationFrame(() => { img.style.opacity = '1'; }));
      }
      const c0 = cssVar('--class0'), c1 = cssVar('--class1'), bg = cssVar('--bg'), ink = cssVar('--ink');
      data.train.X.forEach((x, i) => {
        const col = data.train.y[i] ? c1 : c0, n = counts[i];
        if (n === 0) el('circle', { cx: sx(x[0]).toFixed(1), cy: sy(x[1]).toFixed(1), r: 2.6, fill: 'none', stroke: col, 'stroke-width': 1, opacity: 0.45 }, svg);
        else el('circle', { cx: sx(x[0]).toFixed(1), cy: sy(x[1]).toFixed(1), r: (2 + 1.7 * n).toFixed(1), fill: col, stroke: i === latest ? ink : bg, 'stroke-width': i === latest ? 2.5 : 0.8 }, svg);
      });
    }

    function drawVotePanel(T, fade) {
      const svg = q('[data-plot="vote"]'), trees = forests[state.mode].trees.slice(0, T);
      const votes = new Float64Array(RES * RES);
      trees.forEach(tr => { for (let k = 0; k < votes.length; k++) votes[k] += tr.grid[k]; });
      const f = ([x, y]) => {
        const i = Math.min(RES - 1, Math.floor((x - XR[0]) / (XR[1] - XR[0]) * RES)), j = Math.min(RES - 1, Math.floor((y - YR[0]) / (YR[1] - YR[0]) * RES));
        return votes[i * RES + j] / T;
      };
      window.EMPlot.boundary(svg, f, { W: PW, H: PH, xr: XR, yr: YR, res: RES, X: data.train.X, y: data.train.y, sizes: data.train.X.map(() => 3) });
      const img = svg.querySelector('image');
      if (fade && !reduceMotion.matches) { img.style.opacity = '0.55'; img.style.transition = 'opacity 400ms ease-out'; requestAnimationFrame(() => requestAnimationFrame(() => { img.style.opacity = '1'; })); }
    }

    function drawCurve(fr) {
      const svg = q('[data-plot="curve"]'), ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid');
      const cEns = cssVar('--ensemble'), cOne = cssVar('--m-dtr');
      const W = 640, H = 220, pad = { l: 48, r: 14, t: 12, b: 30 };
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const all = fr.curve.concat(fr.single);
      const lo = Math.floor(Math.min(...all) * 50) / 50 - 0.01, hi = Math.ceil(Math.max(...all) * 50) / 50 + 0.01;
      const cx = k => pad.l + (k - 1) / (MAX_T - 1) * (W - pad.l - pad.r), cy = v => pad.t + (hi - v) / (hi - lo) * (H - pad.t - pad.b);
      [lo, (lo + hi) / 2, hi].forEach(t => {
        el('line', { x1: pad.l, x2: W - pad.r, y1: cy(t), y2: cy(t), stroke: grid }, svg);
        el('text', { x: pad.l - 6, y: cy(t) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = t.toFixed(2);
      });
      [1, 20, 40, 60, 80, 100].forEach(k => { el('text', { x: cx(k), y: H - 8, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = k; });
      el('line', { x1: cx(state.T), x2: cx(state.T), y1: pad.t, y2: H - pad.b, stroke: ink, 'stroke-dasharray': '3 4' }, svg);
      const line = (vals, col, dash, upto) => el('polyline', { points: vals.slice(0, upto).map((v, i) => `${cx(i + 1).toFixed(1)},${cy(v).toFixed(1)}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 2.5, 'stroke-dasharray': dash || 'none', opacity: upto < MAX_T ? 1 : 1 }, svg);
      // the part beyond the current number of trees is drawn faintly
      el('polyline', { points: fr.curve.map((v, i) => `${cx(i + 1).toFixed(1)},${cy(v).toFixed(1)}`).join(' '), fill: 'none', stroke: cEns, 'stroke-width': 1.5, opacity: 0.25 }, svg);
      el('polyline', { points: fr.single.map((v, i) => `${cx(i + 1).toFixed(1)},${cy(v).toFixed(1)}`).join(' '), fill: 'none', stroke: cOne, 'stroke-width': 1.5, 'stroke-dasharray': '6 5', opacity: 0.3 }, svg);
      line(fr.single, cOne, '6 5', state.T);
      line(fr.curve, cEns, null, state.T);
      el('circle', { cx: cx(state.T), cy: cy(fr.curve[state.T - 1]), r: 5, fill: cEns }, svg);
    }

    function drawBars() {
      const svg = q('[data-plot="corr"]'), ink = cssVar('--plot-ink'), narrow = svg.clientWidth < 480, W = narrow ? 400 : 640, rowH = 34, labelW = 130;
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${2 * rowH + 6}`);
      [['bag', 'Bagging', '--m-gpr'], ['rf', 'Random forest', '--m-krr']].forEach(([m, label, v], r) => {
        const c = errorCorrelation(forests[m].trees.slice(0, state.T).map(t => t.err)), y = 4 + r * rowH, span = W - labelW - 60;
        const cur = m === state.mode;
        el('text', { x: labelW - 10, y: y + rowH * 0.62, 'text-anchor': 'end', fill: ink, 'font-size': 14, 'font-weight': cur ? 700 : 400 }, svg).textContent = label;
        el('rect', { x: labelW, y: y + 5, width: span, height: rowH - 12, fill: cssVar('--plot-grid'), rx: 3 }, svg);
        if (Number.isFinite(c)) el('rect', { x: labelW, y: y + 5, width: Math.max(1, Math.max(0, c) * span), height: rowH - 12, fill: cssVar(v), rx: 3, opacity: cur ? 1 : 0.55 }, svg);
        q(`[data-out="${m}-corr"]`).textContent = Number.isFinite(c) ? c.toFixed(2) : '–';
        el('text', { x: labelW + span + 8, y: y + rowH * 0.62, fill: ink, 'font-size': 14, 'font-weight': cur ? 700 : 400 }, svg).textContent = Number.isFinite(c) ? c.toFixed(2) : '–';
      });
    }

    function draw(fadeVote) {
      const fr = forests[state.mode], T = state.T, last = fr.trees[T - 1];
      treesSlider.value = T; q('[data-out="T"]').textContent = T; q('[data-out="T2"]').textContent = T;
      depthSlider.value = state.depth; q('[data-out="depth"]').textContent = state.depth;
      stepBtn.disabled = T >= MAX_T;
      q('[data-out="ens-acc"]').textContent = fr.curve[T - 1].toFixed(3);
      q('[data-out="one-acc"]').textContent = fr.single[T - 1].toFixed(3);
      q('[data-out="drawn"]').textContent = state.boot ? `${N_TRAIN} of ${N_TRAIN} draws` : 'whole training set';
      q('[data-out="bag-acc"]').textContent = forests.bag.curve[T - 1].toFixed(3);
      q('[data-out="rf-acc"]').textContent = forests.rf.curve[T - 1].toFixed(3);
      setTreeCaption(T, last);
      drawTreePanel(last, last.counts, -1);
      drawVotePanel(T, fadeVote);
      drawCurve(fr);
      drawBars();
    }

    compute();
  };

  // exposed for checking the numbers outside the page
  window.initBootstrapTheatre.internals = { makeData, buildForest, errorCorrelation, MAX_T, N_TRAIN, N_TEST, NOISE };
})();

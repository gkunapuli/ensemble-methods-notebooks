// Glass-box vs black-box demo (Section 9.1).
// Data: docs/data/ch9_1.json (built by tools/demo_data/ch9_1.py), the notebook's Iris and breast cancer
// data with its train/test splits. Every model is trained here, in the browser:
// - Iris, glass box: the decision tree of Listing 9.1 (entropy, min_samples_leaf=40).
// - Breast cancer, glass box: the L1-penalized logistic regression of Listing 9.2 (C=1), solved with
//   proximal gradient descent (FISTA) to the same optimum scikit-learn's solvers aim for.
// - Both, black box: a random forest with scikit-learn's defaults (100 fully grown Gini trees,
//   bootstrap samples, sqrt(d) features tried at each split), seeded.
(function () {
  'use strict';
  const { mulberry32 } = window.EM;
  const { el, cssVar } = window.EMPlot;

  // ---------- learners ----------
  // Multiclass CART tree. opts: { criterion: 'gini'|'entropy', minLeaf, maxFeatures, rng, weights, order }
  // `order` is the order features are tried in; on an exact tie the first feature tried keeps the split.
  function fitTree(X, y, K, opts = {}) {
    const n = y.length, d = X[0].length, minLeaf = opts.minLeaf || 1, crit = opts.criterion || 'gini';
    const w = opts.weights || new Array(n).fill(1), rng = opts.rng || mulberry32(1);
    const maxF = Math.min(d, opts.maxFeatures || d), order = opts.order || Array.from({ length: d }, (_, j) => j);
    const imp = (c, t) => {
      if (t <= 0) return 0;
      let s = 0;
      for (let k = 0; k < K; k++) { const p = c[k] / t; if (crit === 'gini') s += p * p; else if (p > 0) s -= p * Math.log2(p); }
      return crit === 'gini' ? t * (1 - s) : t * s;
    };
    let nodes = 0;
    function build(idx, depth) {
      const counts = new Array(K).fill(0); let tot = 0, cnt = 0;
      idx.forEach(i => { counts[y[i]] += w[i]; tot += w[i]; cnt += w[i] > 0 ? 1 : 0; });
      const node = { counts, n: tot, depth };
      if (imp(counts, tot) <= 1e-12 || cnt < 2 * minLeaf) return node;
      let feats = order.slice();
      if (maxF < d) { for (let i = d - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [feats[i], feats[j]] = [feats[j], feats[i]]; } feats = feats.slice(0, maxF); }
      let best = null;
      for (const f of feats) {
        const s = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
        const L = new Array(K).fill(0); let lt = 0, ln = 0;
        for (let k = 0; k < s.length - 1; k++) {
          const i = s[k]; L[y[i]] += w[i]; lt += w[i]; ln += 1;
          if (ln < minLeaf || s.length - ln < minLeaf) continue;
          if (X[s[k]][f] === X[s[k + 1]][f]) continue;
          const R = counts.map((c, j) => c - L[j]);
          const v = imp(L, lt) + imp(R, tot - lt);
          if (!best || v < best.v - 1e-9) best = { v, f, thr: (X[s[k]][f] + X[s[k + 1]][f]) / 2, k, s };
        }
      }
      if (!best) return node;
      nodes++;
      node.f = best.f; node.thr = best.thr;
      node.left = build(best.s.slice(0, best.k + 1), depth + 1);
      node.right = build(best.s.slice(best.k + 1), depth + 1);
      return node;
    }
    const root = build(Array.from({ length: n }, (_, i) => i).filter(i => w[i] > 0), 0);
    return { root, nodes, K };
  }
  function treePath(t, x) {
    const path = []; let node = t.root;
    while (node.left) { const goLeft = x[node.f] <= node.thr; path.push({ node, goLeft }); node = goLeft ? node.left : node.right; }
    return { path, leaf: node, proba: node.counts.map(c => c / node.n) };
  }
  function fitForest(X, y, K, seed, nTrees = 100) {
    const rng = mulberry32(seed), n = y.length, maxFeatures = Math.max(1, Math.floor(Math.sqrt(X[0].length)));
    const trees = [];
    for (let t = 0; t < nTrees; t++) {
      const w = new Array(n).fill(0);
      for (let i = 0; i < n; i++) w[Math.floor(rng() * n)] += 1;
      trees.push(fitTree(X, y, K, { criterion: 'gini', maxFeatures, rng, weights: w }));
    }
    return trees;
  }
  // L1-penalized logistic regression, as scikit-learn defines it: minimize ||w||_1 + C * sum(log loss),
  // intercept not penalized. FISTA with a fixed step 1/L.
  function fitL1Logistic(X, y, C = 1) {
    const n = X.length, d = X[0].length;
    // L = C/4 * largest eigenvalue of [X 1]'[X 1], by power iteration
    let v = new Array(d + 1).fill(1), lam = 0;
    for (let it = 0; it < 200; it++) {
      const u = X.map(x => x.reduce((s, xj, j) => s + xj * v[j], v[d]));
      const g = new Array(d + 1).fill(0);
      X.forEach((x, i) => { x.forEach((xj, j) => { g[j] += xj * u[i]; }); g[d] += u[i]; });
      lam = Math.sqrt(g.reduce((s, a) => s + a * a, 0)); v = g.map(a => a / lam);
    }
    const step = 1 / (C * lam / 4);
    let w = new Array(d + 1).fill(0), z = w.slice(), tk = 1;
    const sig = s => 1 / (1 + Math.exp(-s));
    for (let it = 0; it < 20000; it++) {
      const g = new Array(d + 1).fill(0);
      X.forEach((x, i) => { const r = C * (sig(x.reduce((s, xj, j) => s + xj * z[j], z[d])) - y[i]); x.forEach((xj, j) => { g[j] += r * xj; }); g[d] += r; });
      const wn = z.map((zj, j) => {
        const a = zj - step * g[j];
        return j === d ? a : Math.sign(a) * Math.max(0, Math.abs(a) - step);
      });
      const tn = (1 + Math.sqrt(1 + 4 * tk * tk)) / 2;
      let diff = 0;
      z = wn.map((a, j) => { diff = Math.max(diff, Math.abs(a - w[j])); return a + (tk - 1) / tn * (a - w[j]); });
      w = wn; tk = tn;
      if (diff < 1e-10) break;
    }
    return { coef: w.slice(0, d), intercept: w[d] };
  }
  window.EMGlassBox = { fitTree, fitForest, fitL1Logistic, treePath };

  // ---------- the demo ----------
  const FMT = (v, sig = 3) => (Math.abs(v) >= 10 ** sig ? v.toFixed(0) : String(+v.toPrecision(sig)));
  // A value and a threshold, with enough digits that they do not print the same
  function fmtPair(v, t) { for (let sig = 3; sig < 8; sig++) { const a = FMT(v, sig), b = FMT(t, sig); if (a !== b) return [a, b]; } return [FMT(v, 8), FMT(t, 8)]; }
  const pct = v => (v * 100).toFixed(1) + '%';
  const COLORS = { iris: ['--m-gpr', '--m-knn', '--m-mlp'], bc: ['--m-krr', '--m-dtr'] };  // bc classes: benign (0), malignant (1)

  window.initGlassBox = function (root, raw) {
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const state = { ds: 'iris', model: 'glass', ex: { iris: 0, bc: 0 }, tree: 0, shown: 100, anim: null };

    // Prepare both data sets and train every model once
    const D = {};
    ['iris', 'bc'].forEach(key => {
      const r = raw[key], d = r.X[0].length;
      let X = r.X, mu = null, sd = null;
      if (key === 'bc') { // StandardScaler on all 569 tumors, as in Listing 9.2
        mu = new Array(d).fill(0); sd = new Array(d).fill(0);
        X.forEach(x => x.forEach((v, j) => { mu[j] += v / X.length; }));
        X.forEach(x => x.forEach((v, j) => { sd[j] += (v - mu[j]) ** 2 / X.length; }));
        sd = sd.map(Math.sqrt);
        X = X.map(x => x.map((v, j) => (v - mu[j]) / sd[j]));
      }
      const pick = ix => ({ X: ix.map(i => X[i]), raw: ix.map(i => r.X[i]), y: ix.map(i => r.y[i]) });
      D[key] = { ...r, mu, sd, K: r.classes.length, trn: pick(r.train), tst: pick(r.test) };
    });
    const ir = D.iris, bc = D.bc;
    // Listing 9.1. Features are tried from last to first, so on the tie at the root (petal width <= 0.8 and
    // petal length <= 2.45 split the training flowers the same way) the tree keeps petal width, as the notebook's does.
    ir.glass = fitTree(ir.trn.X, ir.trn.y, 3, { criterion: 'entropy', minLeaf: 40, order: [3, 2, 1, 0] });
    bc.glass = fitL1Logistic(bc.trn.X, bc.trn.y, 1);
    ir.forest = fitForest(ir.trn.X, ir.trn.y, 3, 9);
    bc.forest = fitForest(bc.trn.X, bc.trn.y, 2, 9);
    const argmax = a => a.indexOf(Math.max(...a));
    const sig = s => 1 / (1 + Math.exp(-s));
    function predictGlass(key, x) {
      if (key === 'iris') return treePath(ir.glass, x).proba;
      const s = bc.glass.coef.reduce((a, c, j) => a + c * x[j], bc.glass.intercept), p = sig(s);
      return [1 - p, p];
    }
    function predictForest(key, x) {
      const K = D[key].K, p = new Array(K).fill(0), forest = D[key].forest;
      forest.forEach(t => treePath(t, x).proba.forEach((v, k) => { p[k] += v / forest.length; }));
      return p;
    }
    ['iris', 'bc'].forEach(key => {
      const d = D[key];
      d.glassPred = d.tst.X.map(x => argmax(predictGlass(key, x)));
      d.forestPred = d.tst.X.map(x => argmax(predictForest(key, x)));
      d.glassAcc = d.glassPred.filter((p, i) => p === d.tst.y[i]).length / d.tst.y.length;
      d.forestAcc = d.forestPred.filter((p, i) => p === d.tst.y[i]).length / d.tst.y.length;
      d.agree = d.glassPred.filter((p, i) => p === d.forestPred[i]).length;
      d.forestNodes = d.forest.reduce((s, t) => s + t.nodes, 0);
    });
    window.EMGlassBoxModels = D; // for checking against scikit-learn from the console
    const cmp = (d, g) => `${g} ${pct(d.glassAcc)}, forest ${pct(d.forestAcc)}`;
    q('[data-out="iris-cmp"]').textContent = cmp(ir, 'tree');
    q('[data-out="bc-cmp"]').textContent = cmp(bc, 'logistic regression');

    // ---------- controls ----------
    const segDs = q('[data-role="dataset"]'), segModel = q('[data-role="model"]');
    segDs.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      state.ds = b.dataset.ds; segDs.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
      syncExample(); draw(true);
    }));
    segModel.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      state.model = b.dataset.model; segModel.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
      draw(true);
    }));
    const exRange = q('[data-role="example"]'), treeRange = q('[data-role="tree"]');
    exRange.addEventListener('input', () => { state.ex[state.ds] = +exRange.value; draw(true); });
    q('[data-role="prev"]').addEventListener('click', () => { state.ex[state.ds] = (state.ex[state.ds] + D[state.ds].tst.y.length - 1) % D[state.ds].tst.y.length; syncExample(); draw(true); });
    q('[data-role="next"]').addEventListener('click', () => { state.ex[state.ds] = (state.ex[state.ds] + 1) % D[state.ds].tst.y.length; syncExample(); draw(true); });
    treeRange.addEventListener('input', () => { state.tree = +treeRange.value - 1; draw(false); });
    function syncExample() { exRange.max = D[state.ds].tst.y.length - 1; exRange.value = state.ex[state.ds]; }

    // ---------- drawing ----------
    function classColor(k) { return cssVar(COLORS[state.ds][k]); }
    function draw(animate) {
      const key = state.ds, d = D[key], i = state.ex[key], x = d.tst.X[i], yTrue = d.tst.y[i];
      const glass = state.model === 'glass';
      const p = glass ? predictGlass(key, x) : predictForest(key, x), k = argmax(p);
      const noun = key === 'iris' ? 'flower' : 'tumor';
      q('[data-out="pred"]').textContent = d.classes[k];
      q('[data-out="pred"]').style.color = classColor(k);
      q('[data-out="prob"]').textContent = pct(p[k]);
      q('[data-out="actual"]').textContent = d.classes[yTrue];
      q('[data-out="mname"]').textContent = glass ? (key === 'iris' ? 'decision tree' : 'logistic regression') : 'random forest';
      q('[data-out="exlabel"]').textContent = `Test ${noun} ${i + 1} of ${d.tst.y.length}`;
      q('[data-out="nodes"]').textContent = d.forestNodes.toLocaleString('en-US');
      treeRange.disabled = glass;
      if (state.anim) { cancelAnimationFrame(state.anim); state.anim = null; }
      if (glass) { state.shown = 100; key === 'iris' ? drawTree(x, i) : drawLinear(x, i); }
      else if (animate && !reduce.matches) {
        const t0 = performance.now(), dur = 1200;
        const frame = now => { const u = Math.min(1, (now - t0) / dur); state.shown = Math.max(1, Math.round(100 * u)); drawForest(x, i); state.anim = u < 1 ? requestAnimationFrame(frame) : null; };
        state.anim = requestAnimationFrame(frame);
      } else { state.shown = 100; drawForest(x, i); }
      drawCompare();
    }

    function nodeLabel(key, f, thr) { return `${D[key].features[f]} ≤ ${FMT(thr)}`; }
    function rawThr(key, f, thr) { // thresholds of the breast cancer models are on the standardized scale
      return key === 'iris' ? thr : D.bc.mu[f] + thr * D.bc.sd[f];
    }

    // Iris decision tree: diagram on the left, petal measurements on the right
    function drawTree(x, i) {
      const svg = q('[data-plot="trace"]'); svg.innerHTML = '';
      const W = 640, H = 330; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), bg = cssVar('--bg'), edge = cssVar('--edge');
      const { path, leaf } = treePath(ir.glass, x);
      const onPath = new Set(path.map(s => s.node).concat([leaf]));
      // layout: root at top, children below
      // leaves are spread evenly across the width; each question sits above the middle of its two children
      const pos = new Map(), boxW = 128, boxH = 50, leaves = [];
      (function collect(node) { if (node.left) { collect(node.left); collect(node.right); } else leaves.push(node); })(ir.glass.root);
      const gap = leaves.length > 1 ? (340 - 70) / (leaves.length - 1) : 0;
      (function place(node, depth) {
        if (!node.left) { const cx = 70 + leaves.indexOf(node) * gap; pos.set(node, [cx, 40 + depth * 92]); return cx; }
        const cx = (place(node.left, depth + 1) + place(node.right, depth + 1)) / 2;
        pos.set(node, [cx, 40 + depth * 92]); return cx;
      })(ir.glass.root, 0);
      pos.forEach(([cx, cy], node) => {
        if (!node.left) return;
        [[node.left, '≤'], [node.right, '>']].forEach(([c, sgn], j) => {
          const [ex, ey] = pos.get(c), hot = onPath.has(node) && onPath.has(c);
          el('line', { x1: cx, y1: cy + boxH / 2, x2: ex, y2: ey - boxH / 2, stroke: hot ? ink : edge, 'stroke-width': hot ? 3 : 1.5 }, svg);
          el('text', { x: (cx + ex) / 2 + (j ? 8 : -8), y: (cy + boxH / 2 + ey - boxH / 2) / 2 + 4, 'text-anchor': j ? 'start' : 'end', fill: mut, 'font-size': 13 }, svg).textContent = j ? 'no' : 'yes';
        });
      });
      pos.forEach(([cx, cy], node) => {
        const hot = onPath.has(node), isLeaf = !node.left, k = argmax(node.counts);
        el('rect', { x: cx - boxW / 2, y: cy - boxH / 2, width: boxW, height: boxH, rx: 8, fill: isLeaf ? classColor(k) : bg, 'fill-opacity': isLeaf ? (hot ? 1 : 0.35) : 1, stroke: hot ? ink : edge, 'stroke-width': hot ? 3 : 1.5 }, svg);
        const t1 = el('text', { x: cx, y: cy - 4, 'text-anchor': 'middle', fill: isLeaf && hot ? cssVar('--on-accent') : ink, 'font-size': 13, 'font-weight': 600 }, svg);
        t1.textContent = isLeaf ? ir.classes[k] : nodeLabel('iris', node.f, node.thr) + '?';
        const t2 = el('text', { x: cx, y: cy + 15, 'text-anchor': 'middle', fill: isLeaf && hot ? cssVar('--on-accent') : mut, 'font-size': 12 }, svg);
        t2.textContent = `${node.n} training flowers`;
      });
      // scatter: petal length (x) vs petal width (y)
      const L = 445, R = W - 8, T = 14, B = H - 36;
      const sx = v => L + (v - 0.8) / (7.2 - 0.8) * (R - L), sy = v => B - (v - 0) / 2.6 * (B - T);
      [1, 2, 3, 4, 5, 6, 7].forEach(v => { el('line', { x1: sx(v), x2: sx(v), y1: T, y2: B, stroke: gridC }, svg); el('text', { x: sx(v), y: B + 15, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = v; });
      [0, 1, 2].forEach(v => { el('line', { x1: L, x2: R, y1: sy(v), y2: sy(v), stroke: gridC }, svg); el('text', { x: L - 5, y: sy(v) + 4, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = v; });
      el('text', { x: (L + R) / 2, y: H - 2, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = 'petal length (cm)';
      el('text', { x: L - 22, y: T + 2, 'text-anchor': 'start', fill: mut, 'font-size': 12 }, svg).textContent = 'petal width (cm)';
      ir.trn.X.forEach((p, j) => el('circle', { cx: sx(p[2]), cy: sy(p[3]), r: 3.2, fill: classColor(ir.trn.y[j]), opacity: 0.55 }, svg));
      // split lines of the tree, drawn within their region
      (function lines(node, box) {
        if (!node.left) return;
        if (node.f === 3) { el('line', { x1: sx(box.x0), x2: sx(box.x1), y1: sy(node.thr), y2: sy(node.thr), stroke: ink, 'stroke-width': 2.5 }, svg); lines(node.left, { ...box, y1: node.thr }); lines(node.right, { ...box, y0: node.thr }); }
        else if (node.f === 2) { el('line', { x1: sx(node.thr), x2: sx(node.thr), y1: sy(box.y0), y2: sy(box.y1), stroke: ink, 'stroke-width': 2.5 }, svg); lines(node.left, { ...box, x1: node.thr }); lines(node.right, { ...box, x0: node.thr }); }
      })(ir.glass.root, { x0: 0.8, x1: 7.2, y0: 0, y1: 2.6 });
      el('circle', { cx: sx(x[2]), cy: sy(x[3]), r: 7, fill: classColor(ir.tst.y[i]), stroke: ink, 'stroke-width': 3 }, svg);
      // the rule, in words
      const steps = path.map(s => { const [a, b] = fmtPair(x[s.node.f], s.node.thr); return `${ir.features[s.node.f]} is ${a} cm, ${s.goLeft ? 'at most' : 'more than'} ${b}`; });
      q('[data-out="rule"]').innerHTML = `<strong>Rule:</strong> ${steps.join(', and ')}, so the tree says <strong>${ir.classes[argmax(leaf.counts)]}</strong>. Its leaf holds ${leaf.counts.map((c, k) => `${c} ${ir.classes[k]}`).join(', ')} training flowers.`;
    }

    // Breast cancer logistic regression: each feature's contribution to the log-odds, as a waterfall
    function drawLinear(x, i) {
      const svg = q('[data-plot="trace"]'); svg.innerHTML = '';
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid');
      const pos = classColor(1), neg = classColor(0);
      const terms = bc.glass.coef.map((c, j) => ({ j, c, v: c * x[j] })).filter(t => t.c !== 0).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
      const top = terms.slice(0, 8), rest = terms.slice(8), restSum = rest.reduce((s, t) => s + t.v, 0);
      const rows = [{ label: 'intercept', v: bc.glass.intercept }].concat(top.map(t => ({ label: bc.features[t.j], sub: `${FMT(bc.tst.raw[i][t.j])}, ${x[t.j] >= 0 ? '+' : '−'}${Math.abs(x[t.j]).toFixed(1)} sd`, v: t.v })));
      rows.push({ label: `${rest.length} other features`, v: restSum });
      const total = bc.glass.intercept + terms.reduce((s, t) => s + t.v, 0);
      let run = 0; const ext = [0];
      rows.forEach(r => { r.a = run; run += r.v; r.b = run; ext.push(run); });
      const lo = Math.min(...ext) - 0.5, hi = Math.max(...ext) + 0.5;
      const W = 640, rowH = 28, labW = 230, H = (rows.length + 1) * rowH + 40, r0 = 26;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const sx = v => labW + (v - lo) / (hi - lo) * (W - labW - 16);
      const ticks = []; for (let t = Math.ceil(lo / 2) * 2; t <= hi; t += 2) ticks.push(t);
      ticks.forEach(t => { el('line', { x1: sx(t), x2: sx(t), y1: r0 - 6, y2: H - 22, stroke: t === 0 ? mut : gridC, 'stroke-width': t === 0 ? 1.5 : 1 }, svg); el('text', { x: sx(t), y: H - 6, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = t; });
      el('text', { x: labW, y: 14, fill: mut, 'font-size': 12 }, svg).textContent = '← toward benign';
      el('text', { x: W - 16, y: 14, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = 'toward malignant →';
      el('text', { x: labW - 8, y: H - 6, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = 'log-odds of malignant';
      rows.forEach((r, k) => {
        const y = r0 + k * rowH;
        el('text', { x: labW - 8, y: y + (r.sub ? 11 : 17), 'text-anchor': 'end', fill: ink, 'font-size': 13 }, svg).textContent = r.label;
        if (r.sub) el('text', { x: labW - 8, y: y + 24, 'text-anchor': 'end', fill: mut, 'font-size': 11 }, svg).textContent = r.sub;
        const x0 = sx(Math.min(r.a, r.b)), x1 = sx(Math.max(r.a, r.b));
        el('rect', { x: x0, y: y + 5, width: Math.max(1.5, x1 - x0), height: rowH - 10, rx: 3, fill: r.v >= 0 ? pos : neg }, svg);
        if (k < rows.length - 1) el('line', { x1: sx(r.b), x2: sx(r.b), y1: y + rowH - 5, y2: y + rowH + 5, stroke: mut, 'stroke-dasharray': '2 2' }, svg);
        const right = r.v >= 0, tx = right ? x1 + 4 : x0 - 4;
        el('text', { x: tx, y: y + 18, 'text-anchor': right ? 'start' : 'end', fill: mut, 'font-size': 11 }, svg).textContent = (r.v >= 0 ? '+' : '−') + Math.abs(r.v).toFixed(2);
      });
      const yT = r0 + rows.length * rowH;
      el('text', { x: labW - 8, y: yT + 17, 'text-anchor': 'end', fill: ink, 'font-size': 13, 'font-weight': 700 }, svg).textContent = 'total log-odds';
      el('circle', { cx: sx(total), cy: yT + 12, r: 7, fill: total >= 0 ? pos : neg, stroke: ink, 'stroke-width': 2 }, svg);
      el('text', { x: sx(total) + (total > (lo + hi) / 2 ? -12 : 12), y: yT + 17, 'text-anchor': total > (lo + hi) / 2 ? 'end' : 'start', fill: ink, 'font-size': 13, 'font-weight': 700 }, svg).textContent = total.toFixed(2);
      const p = sig(total), nz = terms.length;
      q('[data-out="rule"]').innerHTML = `<strong>Sum:</strong> the intercept plus ${nz} coefficient × measurement terms gives log-odds ${total.toFixed(2)}, so the probability of malignant is 1 / (1 + e<sup>${(-total).toFixed(2)}</sup>) = <strong>${pct(p)}</strong>. The L1 penalty set the other ${30 - nz} coefficients to exactly zero, so those measurements play no part.`;
    }

    // Random forest: a grid of 100 trees colored by their vote, and one tree's path in words
    function drawForest(x, i) {
      const key = state.ds, d = D[key], forest = d.forest;
      const svg = q('[data-plot="trace"]'); svg.innerHTML = '';
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), edge = cssVar('--edge');
      const W = 640, H = 330; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const cell = 29, g0x = 10, g0y = 22;
      el('text', { x: g0x, y: 14, fill: mut, 'font-size': 12 }, svg).textContent = 'Each square is one tree, colored by its vote. Click one to trace it.';
      const votes = new Array(d.K).fill(0); let visited = 0;
      forest.forEach((t, k) => {
        const r = treePath(t, x), v = argmax(r.proba);
        if (k < state.shown) { votes[v] += 1; visited += r.path.length; }
        const cx = g0x + (k % 10) * cell, cy = g0y + Math.floor(k / 10) * cell, sel = k === state.tree;
        const sq = el('rect', { x: cx, y: cy, width: cell - 4, height: cell - 4, rx: 4, fill: k < state.shown ? classColor(v) : 'none', stroke: sel ? ink : edge, 'stroke-width': sel ? 3 : 1, style: 'cursor:pointer' }, svg);
        sq.addEventListener('click', () => { state.tree = k; treeRange.value = k + 1; draw(false); });
        el('title', {}, sq).textContent = `Tree ${k + 1}: ${d.classes[v]}, ${r.path.length} questions`;
      });
      // vote tally
      const bx = 320, bw = W - bx - 70;
      el('text', { x: bx, y: 40, fill: ink, 'font-size': 14, 'font-weight': 600 }, svg).textContent = `Votes from ${state.shown} of 100 trees`;
      d.classes.forEach((c, k) => {
        const y = 56 + k * 34;
        el('text', { x: bx, y: y + 17, fill: ink, 'font-size': 13 }, svg).textContent = c;
        el('rect', { x: bx + 85, y: y + 4, width: Math.max(1, votes[k] / 100 * (bw - 85)), height: 20, rx: 3, fill: classColor(k) }, svg);
        el('text', { x: bx + 85 + votes[k] / 100 * (bw - 85) + 6, y: y + 19, fill: mut, 'font-size': 12 }, svg).textContent = votes[k];
      });
      const yS = 56 + d.K * 34 + 26;
      const lines = [`${d.forestNodes.toLocaleString('en-US')} questions in the whole forest.`, `This ${key === 'iris' ? 'flower' : 'tumor'} was asked ${visited.toLocaleString('en-US')} of them`, state.shown < 100 ? '…' : 'on its way down all 100 trees.'];
      lines.forEach((t, k) => { el('text', { x: bx, y: yS + k * 20, fill: mut, 'font-size': 13 }, svg).textContent = t; });
      // the chosen tree's path, in words
      const t = forest[state.tree], r = treePath(t, x);
      const raw = d.tst.raw[i];
      const steps = r.path.map(s => { const [a, b] = fmtPair(raw[s.node.f], rawThr(key, s.node.f, s.node.thr)); return `${d.features[s.node.f]} ${a} ${s.goLeft ? '≤' : '>'} ${b}`; });
      q('[data-out="rule"]').innerHTML = `<strong>Tree ${state.tree + 1}</strong> asks ${r.path.length} question${r.path.length === 1 ? '' : 's'}: ${steps.join(' → ')} → <strong>${d.classes[argmax(r.proba)]}</strong>. It has ${t.nodes} questions in all; the forest has ${d.forestNodes.toLocaleString('en-US')}.`;
      q('[data-out="treeno"]').textContent = state.tree + 1;
    }

    // Test accuracy of both models on this data set
    function drawCompare() {
      const key = state.ds, d = D[key];
      const svg = q('[data-plot="compare"]'); svg.innerHTML = '';
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid');
      const W = 640, H = 120, lab = 170; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const lo = 0.8, sx = v => lab + (v - lo) / (1 - lo) * (W - lab - 140);
      [0.8, 0.85, 0.9, 0.95, 1].forEach(v => { el('line', { x1: sx(v), x2: sx(v), y1: 4, y2: 84, stroke: gridC }, svg); el('text', { x: sx(v), y: 100, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = Math.round(v * 100) + '%'; });
      el('text', { x: W - 4, y: 117, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = 'test accuracy (axis starts at 80%)';
      [['glass', key === 'iris' ? 'Decision tree' : 'Logistic regression', d.glassAcc], ['black', 'Random forest', d.forestAcc]].forEach(([m, name, acc], k) => {
        const y = 10 + k * 38, sel = state.model === m;
        el('text', { x: lab - 8, y: y + 20, 'text-anchor': 'end', fill: sel ? ink : mut, 'font-size': 14, 'font-weight': sel ? 700 : 400 }, svg).textContent = name;
        el('rect', { x: lab, y: y + 4, width: sx(acc) - lab, height: 24, rx: 3, fill: cssVar('--ensemble'), opacity: sel ? 1 : 0.4 }, svg);
        el('text', { x: sx(acc) + 6, y: y + 21, fill: ink, 'font-size': 13 }, svg).textContent = `${pct(acc)} (${Math.round(acc * d.tst.y.length)} of ${d.tst.y.length})`;
      });
      q('[data-out="agree"]').textContent = `The two models agree on ${d.agree} of ${d.tst.y.length} test ${key === 'iris' ? 'flowers' : 'tumors'}.`;
    }

    window.addEventListener('em-themechange', () => draw(false));
    syncExample();
    draw(false);
  };
})();

// Small machine-learning toolkit shared by the interactive demos.
// Everything runs in the browser; all randomness is seeded so results are repeatable.
(function () {
  'use strict';

  // ---------- seeded randomness ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---------- linear algebra ----------
  function solve(A, b) { // Gaussian elimination with partial pivoting
    const n = b.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = M[r][n];
      for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
      x[r] = s / M[r][r];
    }
    return x;
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

  // ---------- learners (1D inputs) ----------
  function fitTree(xs, ys, depth, minSplit = 4, minLeaf = 2) {
    function build(idx, d) {
      const vals = idx.map(i => ys[i]), m = mean(vals);
      if (d === 0 || idx.length < minSplit) return { leaf: m };
      const s = idx.slice().sort((a, b) => xs[a] - xs[b]);
      let best = null, bestErr = Infinity;
      for (let k = minLeaf; k <= s.length - minLeaf; k++) {
        const L = s.slice(0, k).map(i => ys[i]), R = s.slice(k).map(i => ys[i]);
        const mL = mean(L), mR = mean(R);
        const err = L.reduce((e, v) => e + (v - mL) ** 2, 0) + R.reduce((e, v) => e + (v - mR) ** 2, 0);
        if (err < bestErr) { bestErr = err; best = k; }
      }
      if (best === null) return { leaf: m };
      const thr = (xs[s[best - 1]] + xs[s[best]]) / 2;
      return { thr, left: build(s.slice(0, best), d - 1), right: build(s.slice(best), d - 1) };
    }
    const root = build(xs.map((_, i) => i), depth);
    return x => { let n = root; while (n.leaf === undefined) n = x <= n.thr ? n.left : n.right; return n.leaf; };
  }
  function fitKNN(xs, ys, k) {
    return x => {
      const d = xs.map((xi, i) => [Math.abs(xi - x), ys[i]]).sort((a, b) => a[0] - b[0]);
      return mean(d.slice(0, k).map(p => p[1]));
    };
  }
  function fitKernel(xs, ys, gamma, alpha, center) {
    const off = center ? mean(ys) : 0;
    const K = xs.map(a => xs.map(b => Math.exp(-gamma * (a - b) ** 2)));
    K.forEach((r, i) => { r[i] += alpha; });
    const w = solve(K, ys.map(y => y - off));
    return x => off + xs.reduce((s, xi, i) => s + w[i] * Math.exp(-gamma * (xi - x) ** 2), 0);
  }
  function fitPoly(xs, ys, deg) {
    const z = x => 2 * x - 1, feats = x => Array.from({ length: deg + 1 }, (_, p) => z(x) ** p);
    const F = xs.map(feats), m = deg + 1;
    const A = Array.from({ length: m }, (_, i) => Array.from({ length: m }, (_, j) => F.reduce((s, f) => s + f[i] * f[j], 0) + (i === j ? 1e-6 : 0)));
    const b = Array.from({ length: m }, (_, i) => F.reduce((s, f, r) => s + f[i] * ys[r], 0));
    const w = solve(A, b);
    return x => feats(x).reduce((s, f, i) => s + f * w[i], 0);
  }
  function fitMLP(xs, ys, seed) { // 1-16-1 tanh network, full-batch Adam
    const H = 16, rng = mulberry32(seed + 7), n = xs.length;
    const P = { w1: [], b1: [], w2: [], b2: 0 };
    for (let h = 0; h < H; h++) { P.w1.push(gaussian(rng) * 3); P.b1.push(gaussian(rng) * 1.5); P.w2.push(gaussian(rng) * 0.3); }
    const keys = ['w1', 'b1', 'w2'], m = {}, v = {};
    keys.forEach(k => { m[k] = new Array(H).fill(0); v[k] = new Array(H).fill(0); });
    let mb = 0, vb = 0;
    const lr = 0.02, b1 = 0.9, b2 = 0.999, eps = 1e-8, l2 = 1e-3;
    for (let t = 1; t <= 1500; t++) {
      const g = { w1: new Array(H).fill(0), b1: new Array(H).fill(0), w2: new Array(H).fill(0) };
      let gb = 0;
      for (let i = 0; i < n; i++) {
        const a = P.w1.map((w, h) => Math.tanh(w * xs[i] + P.b1[h]));
        const out = a.reduce((s, ah, h) => s + ah * P.w2[h], P.b2);
        const d = 2 * (out - ys[i]) / n;
        gb += d;
        for (let h = 0; h < H; h++) {
          g.w2[h] += d * a[h];
          const da = d * P.w2[h] * (1 - a[h] * a[h]);
          g.w1[h] += da * xs[i]; g.b1[h] += da;
        }
      }
      keys.forEach(k => {
        for (let h = 0; h < H; h++) {
          const gr = g[k][h] + l2 * P[k][h];
          m[k][h] = b1 * m[k][h] + (1 - b1) * gr; v[k][h] = b2 * v[k][h] + (1 - b2) * gr * gr;
          P[k][h] -= lr * (m[k][h] / (1 - b1 ** t)) / (Math.sqrt(v[k][h] / (1 - b2 ** t)) + eps);
        }
      });
      mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb;
      P.b2 -= lr * (mb / (1 - b1 ** t)) / (Math.sqrt(vb / (1 - b2 ** t)) + eps);
    }
    return x => P.w1.reduce((s, w, h) => s + Math.tanh(w * x + P.b1[h]) * P.w2[h], P.b2);
  }

  // ---------- metrics and helpers ----------
  function r2(yTrue, yPred) {
    const m = mean(yTrue);
    const ssr = yTrue.reduce((s, y, i) => s + (y - yPred[i]) ** 2, 0);
    const sst = yTrue.reduce((s, y) => s + (y - m) ** 2, 0);
    return 1 - ssr / sst;
  }
  function combinations(arr, k) {
    if (k === 0) return [[]];
    if (arr.length < k) return [];
    const [h, ...t] = arr;
    return combinations(t, k - 1).map(c => [h, ...c]).concat(combinations(t, k));
  }

  window.EM = { mulberry32, gaussian, solve, mean, fitTree, fitKNN, fitKernel, fitPoly, fitMLP, r2, combinations };
})();

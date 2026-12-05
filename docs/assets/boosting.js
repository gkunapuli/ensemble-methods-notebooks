// Boosting learners shared by the Chapter 4 demos (Sections 4.1 to 4.5).
// AdaBoost follows Listing 4.1 of the book; LogitBoost follows Listing 4.5.
// Requires lib/ml.js and lib/ml2d.js. Labels are 0/1 here; AdaBoost works with -1/+1 internally.
(function () {
  'use strict';
  const { fitTreeND } = window.EM2D;

  // AdaBoost with weighted decision stumps (Listing 4.1), with an optional learning rate as in
  // scikit-learn's AdaBoostClassifier (SAMME, two classes): alpha_t = lr * 0.5 * log((1 - e) / e).
  // Returns one entry per round: { h (x -> -1|+1), alpha, err (weighted error), D (weights the stump was trained on) }.
  function fitAdaBoost(X, y, opts = {}) {
    const T = opts.rounds || 20, lr = opts.lr ?? 1, depth = opts.depth || 1, n = y.length;
    const ys = y.map(v => (v ? 1 : -1));
    let D = new Array(n).fill(1);
    const out = [];
    for (let t = 0; t < T; t++) {
      const s = D.reduce((a, b) => a + b, 0);
      D = D.map(d => d / s);                                       // normalize the sample weights
      const tree = fitTreeND(X, y, { maxDepth: depth, weights: D }); // weighted stump
      const h = x => (tree(x) > 0.5 ? 1 : -1);                     // ties go to the first class, as in scikit-learn
      const pred = X.map(h);
      let e = 0; pred.forEach((p, i) => { if (p !== ys[i]) e += D[i]; });
      e = Math.min(Math.max(e, 1e-10), 1 - 1e-10);
      const alpha = lr * 0.5 * Math.log((1 - e) / e);              // weak learner weight
      out.push({ h, tree, alpha, err: e, D: D.slice(), pred });
      D = D.map((d, i) => d * Math.exp(-alpha * (pred[i] === ys[i] ? 1 : -1))); // grow the weights of mistakes
    }
    return out;
  }
  // Ensemble score F(x) = sum_t alpha_t h_t(x) after each round, for a set of points: returns T arrays.
  function stagedScores(model, X) {
    const F = new Array(X.length).fill(0), out = [];
    model.forEach(r => { X.forEach((x, i) => { F[i] += r.alpha * r.h(x); }); out.push(F.slice()); });
    return out;
  }
  const scoreAt = (model, t) => x => { let F = 0; for (let k = 0; k < t; k++) F += model[k].alpha * model[k].h(x); return F; };

  // LogitBoost with weighted regression stumps (Listing 4.5).
  // Each round: z = (y - p) / (p (1 - p)), D = p (1 - p), fit a regression stump to z with weights D, F += h, p = sigmoid(F).
  // The working response z is clipped to [-zMax, zMax] (zMax = 4), as Friedman, Hastie and Tibshirani (2000) recommend.
  // Without it, p reaches exactly 0 or 1 on noisy data and Listing 4.5 stops with a division by zero.
  function fitLogitBoost(X, y, opts = {}) {
    const T = opts.rounds || 20, depth = opts.depth || 1, n = y.length, zMax = opts.zMax ?? 4;
    let p = new Array(n).fill(0.5);
    const F = new Array(n).fill(0), out = [];
    for (let t = 0; t < T; t++) {
      const z = y.map((v, i) => Math.max(-zMax, Math.min(zMax, (v - p[i]) / (p[i] * (1 - p[i])))));
      const D = p.map(q => q * (1 - q));
      const h = fitTreeND(X, z, { maxDepth: depth, weights: D, criterion: 'mse' });
      out.push({ h, D, p: p.slice() });
      X.forEach((x, i) => { F[i] += h(x); });
      p = F.map(f => 1 / (1 + Math.exp(-f)));
    }
    return out;
  }
  const logitScoreAt = (model, t) => x => { let F = 0; for (let k = 0; k < t; k++) F += model[k].h(x); return F; };

  window.EMBoost = { fitAdaBoost, stagedScores, scoreAt, fitLogitBoost, logitScoreAt };
})();

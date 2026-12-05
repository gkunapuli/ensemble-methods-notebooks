// Stacking demo (Section 3.3).
// The six base models' probabilities become features for a logistic regression meta-learner.
// Plain stacking (Listing 3.8) builds those features with models that were trained on the same points;
// cross-validated stacking (Listing 3.10) builds them out of fold, with 5 stratified folds.
(function () {
  'use strict';
  const C = window.CH3, { el, barChart } = window.EMPlot;

  window.initStacking = function (root) {
    const q = s => root.querySelector(s);
    const css = name => getComputedStyle(root).getPropertyValue(name).trim();
    const W = 520, H = 362, K = 5;
    const state = { seed: 13, mode: 'plain', on: new Set(C.MODELS.map(m => m.id)), shown: K };
    const chips = q('[data-role="models"]');
    let timer = null;

    C.MODELS.forEach(m => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'model-toggle'; b.dataset.id = m.id; b.setAttribute('aria-pressed', 'true');
      b.innerHTML = `<span class="swatch"></span><span class="mname">${m.name}</span><span class="mnote">${m.note}</span>`;
      b.addEventListener('click', () => {
        if (state.on.has(m.id) && state.on.size === 1) return;
        state.on.has(m.id) ? state.on.delete(m.id) : state.on.add(m.id);
        b.setAttribute('aria-pressed', state.on.has(m.id)); draw();
      });
      chips.appendChild(b);
    });
    root.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
      state.mode = b.dataset.mode;
      if (state.mode === 'cv') play(); else { stop(); state.shown = K; draw(); }
    }));
    q('[data-role="replay"]').addEventListener('click', () => { state.mode = 'cv'; play(); });
    q('[data-role="resample"]').addEventListener('click', () => { state.seed += 1; train(); });

    function stop() { if (timer) clearInterval(timer); timer = null; }
    function play() {
      stop();
      if (C.reducedMotion()) { state.shown = K; draw(); return; }
      state.shown = 1; draw();
      timer = setInterval(() => { state.shown += 1; drawStrips(); if (state.shown >= K) { stop(); draw(); } }, 700);
    }

    let S = null;
    function train() {
      const d = C.makeMoons(600, 0.25, state.seed), { trn, tst } = C.notebookSplit(d, state.seed);
      const fitAll = (X, y) => C.MODELS.map(m => m.fit(X, y, state.seed));
      const full = fitAll(trn.X, trn.y);
      const plain = trn.X.map(x => full.map(f => f(x)));
      const folds = C.stratifiedFolds(trn.y, K, state.seed), oof = trn.X.map(() => null), foldOf = new Array(trn.y.length);
      folds.forEach((val, k) => {
        const vs = new Set(val), tr = trn.y.map((_, i) => i).filter(i => !vs.has(i));
        const fs = fitAll(tr.map(i => trn.X[i]), tr.map(i => trn.y[i]));
        val.forEach(i => { oof[i] = fs.map(f => f(trn.X[i])); foldOf[i] = k; });
      });
      const metaT = tst.X.map(x => full.map(f => f(x)));
      const grids = full.map(f => C.gridValues(f));
      // training points ordered by class, then by fold, for the strips
      const order = trn.y.map((_, i) => i).sort((a, b) => trn.y[a] - trn.y[b] || foldOf[a] - foldOf[b] || a - b);
      S = { trn, tst, plain, oof, metaT, grids, foldOf, order };
      if (state.mode === 'cv') play(); else draw();
    }

    function fitMeta(mode) {
      const cols = C.MODELS.map((m, j) => (state.on.has(m.id) ? j : -1)).filter(j => j >= 0);
      const pick = r => cols.map(j => r[j]);
      const F = (mode === 'plain' ? S.plain : S.oof).map(pick);
      const lr = C.fitLogisticNewton(F, S.trn.y, 1);
      const err = (rows, y) => rows.filter((r, i) => C.hard(lr(pick(r))) !== y[i]).length / y.length;
      return { cols, lr, pick, fitErr: err(mode === 'plain' ? S.plain : S.oof, S.trn.y), tstErr: err(S.metaT, S.tst.y), testLabels: S.metaT.map(r => C.hard(lr(pick(r)))) };
    }
    const pct = e => (100 * e).toFixed(1) + '%';

    function draw() {
      root.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === state.mode));
      C.MODELS.forEach(m => chips.querySelector(`[data-id="${m.id}"]`).style.setProperty('--c', css(m.color)));
      const M = { plain: fitMeta('plain'), cv: fitMeta('cv') }, cur = M[state.mode];
      S.meta = cur;

      // map: the stacked model on the grid
      const g0 = S.grids[0], at = (i, j) => S.grids.map(g => g.v[i][j]);
      const prob = g0.v.map((col, i) => col.map((_, j) => cur.lr(cur.pick(at(i, j)))));
      const svg = q('[data-plot="map"]');
      const { sx, sy } = C.paint(svg, g0.nx, g0.ny, (i, j) => C.shade(css, prob[i][j]), W, H);
      const other = M[state.mode === 'plain' ? 'cv' : 'plain'];
      el('path', { d: C.contourPath({ nx: g0.nx, ny: g0.ny, v: g0.v.map((col, i) => col.map((_, j) => other.lr(other.pick(at(i, j))))) }, sx, sy), stroke: css('--ink'), 'stroke-width': 1.6, 'stroke-dasharray': '5 4', fill: 'none', opacity: 0.8 }, svg);
      el('path', { d: C.contourPath({ nx: g0.nx, ny: g0.ny, v: prob }, sx, sy), stroke: css('--ensemble'), 'stroke-width': 4, fill: 'none', 'stroke-linejoin': 'round' }, svg);
      C.points(svg, S.tst.X, S.tst.y, sx, sy, css, 4.2, i => (cur.testLabels[i] !== S.tst.y[i] ? { stroke: css('--ink'), 'stroke-width': 2.2, r: 5 } : {}));
      q('[data-out="dashed"]').textContent = state.mode === 'plain' ? 'cross-validated stacking' : 'plain stacking';

      q('[data-out="tst"]').textContent = pct(cur.tstErr);
      q('[data-out="fit"]').textContent = pct(cur.fitErr);
      q('[data-out="mode"]').textContent = state.mode === 'plain' ? 'plain stacking' : 'cross-validated stacking';
      q('[data-out="plain-fit"]').textContent = pct(M.plain.fitErr);
      q('[data-out="plain-tst"]').textContent = pct(M.plain.tstErr);
      q('[data-out="cv-fit"]').textContent = pct(M.cv.fitErr);
      q('[data-out="cv-tst"]').textContent = pct(M.cv.tstErr);

      barChart(q('[data-plot="gap"]'), [
        { label: 'Plain: own features', value: 100 * M.plain.fitErr, color: css('--m-gpr') },
        { label: 'Plain: test', value: 100 * M.plain.tstErr, color: css('--m-dtr') },
        { label: 'Cross-val: own features', value: 100 * M.cv.fitErr, color: css('--m-gpr') },
        { label: 'Cross-val: test', value: 100 * M.cv.tstErr, color: css('--m-dtr') },
      ], { W: 520, rowH: 28, labelW: 190, max: Math.max(12, 100 * Math.max(M.plain.fitErr, M.plain.tstErr, M.cv.fitErr, M.cv.tstErr)), fmt: v => v.toFixed(1) + '%' });
      drawStrips();
    }

    // What the meta-learner sees: one strip per model, one column per training point
    function drawStrips() {
      const svg = q('[data-plot="strips"]'), cur = S.meta, n = S.order.length;
      const rowH = 30, labW = 150, stripW = 260, coefW = 100, Wt = labW + stripW + coefW + 10, Ht = 22 + C.MODELS.length * rowH;
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${Wt} ${Ht}`);
      const ink = css('--plot-ink'), feats = state.mode === 'plain' ? S.plain : S.oof;
      // one canvas per model: one pixel per training point, stretched into a strip
      const strip = j => {
        const cv = document.createElement('canvas'); cv.width = n; cv.height = 1;
        const ctx = cv.getContext('2d');
        S.order.forEach((i, c) => {
          const hidden = state.mode === 'cv' && S.foldOf[i] >= state.shown;
          ctx.fillStyle = hidden ? css('--bg') : C.shade(css, feats[i][j]);
          ctx.fillRect(c, 0, 1, 1);
        });
        return cv.toDataURL();
      };
      // canvas rows are stretched to strips with a gap between them
      C.MODELS.forEach((m, j) => {
        const y = 22 + j * rowH, on = state.on.has(m.id);
        const t = el('text', { x: labW - 8, y: y + rowH / 2 + 4, 'text-anchor': 'end', fill: on ? css('--ink') : ink, 'font-size': 13, opacity: on ? 1 : 0.5 }, svg); t.textContent = m.name;
        el('image', { href: strip(j), x: labW, y: y + 3, width: stripW, height: rowH - 6, preserveAspectRatio: 'none' }, svg);
        const k = cur.cols.indexOf(j);
        if (k >= 0) {
          const c = cur.lr.coef[k], x0 = labW + stripW + 10 + coefW / 2, len = Math.min(coefW / 2 - 2, Math.abs(c) / 4 * (coefW / 2));
          el('rect', { x: c >= 0 ? x0 : x0 - len, y: y + 8, width: Math.max(1, len), height: rowH - 16, fill: css(m.color), rx: 2 }, svg);
          const v = el('text', { x: x0 + (c >= 0 ? -4 : 4), y: y + rowH / 2 + 4, 'text-anchor': c >= 0 ? 'end' : 'start', fill: ink, 'font-size': 11 }, svg); v.textContent = c.toFixed(1);
        } else {
          el('text', { x: labW + stripW + 10 + coefW / 2, y: y + rowH / 2 + 4, 'text-anchor': 'middle', fill: ink, 'font-size': 11 }, svg).textContent = 'off';
        }
      });
      // class divider and headers
      const n0 = S.order.filter(i => S.trn.y[i] === 0).length, xd = labW + stripW * n0 / n;
      el('line', { x1: xd, x2: xd, y1: 16, y2: Ht, stroke: css('--ink'), 'stroke-width': 1.5 }, svg);
      el('text', { x: labW + stripW * n0 / n / 2, y: 13, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = 'blue training points';
      el('text', { x: xd + stripW * (n - n0) / n / 2, y: 13, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = 'orange training points';
      el('text', { x: labW + stripW + 10 + coefW / 2, y: 13, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = 'weight';
      const cap = q('[data-out="fold"]');
      if (state.mode === 'plain') cap.textContent = 'Each model predicts the same points it was trained on.';
      else if (state.shown < K) cap.textContent = `Fold ${state.shown} of ${K}: models trained on the other ${K - 1} folds predict these points.`;
      else cap.textContent = `Every point was predicted by models that did not train on it (${K} folds).`;
    }

    window.addEventListener('em-themechange', () => { if (S) draw(); });
    train();
  };
})();

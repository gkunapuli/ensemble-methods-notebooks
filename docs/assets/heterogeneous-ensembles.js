// Heterogeneous ensembles demo (Section 3.1).
// Six different learners are trained in the browser on the notebook's two-moons data. The page shows each
// model's own boundary, a map of where they agree and disagree, and their majority vote.
(function () {
  'use strict';
  const C = window.CH3, { el } = window.EMPlot, { fitTreeND } = window.EM2D;

  window.initHeterogeneousEnsembles = function (root) {
    const q = s => root.querySelector(s);
    const css = name => getComputedStyle(root).getPropertyValue(name).trim();
    const state = { seed: 13, depth: 5, on: new Set(C.MODELS.map(m => m.id)), probe: [0.5, 0.25] };
    const W = 520, H = 362, SW = 260, SH = 181;
    const mapSvg = q('[data-plot="map"]'), chips = q('[data-role="models"]'), small = q('[data-role="small"]');

    // model buttons and small multiples
    C.MODELS.forEach(m => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'model-toggle'; b.dataset.id = m.id; b.setAttribute('aria-pressed', 'true');
      b.style.setProperty('--c', css(m.color));
      b.innerHTML = `<span class="swatch"></span><span class="mname">${m.name}</span><span class="mnote">${m.note}</span><span class="mscore" data-score="${m.id}"></span>`;
      b.addEventListener('click', () => {
        if (state.on.has(m.id) && state.on.size === 1) return; // keep at least one model
        state.on.has(m.id) ? state.on.delete(m.id) : state.on.add(m.id);
        b.setAttribute('aria-pressed', state.on.has(m.id)); draw();
      });
      chips.appendChild(b);
      const fig = document.createElement('figure');
      fig.className = 'mini'; fig.dataset.id = m.id;
      fig.innerHTML = `<figcaption><span class="dot"></span>${m.name} <span class="err" data-mini-err="${m.id}"></span></figcaption><svg role="img" aria-label="${m.name}: its decision boundary"></svg>`;
      small.appendChild(fig);
    });

    const depthIn = q('[data-role="depth"]');
    depthIn.addEventListener('input', () => { state.depth = +depthIn.value; q('[data-out="depth"]').textContent = state.depth; retrain(['dt']); });
    q('[data-role="resample"]').addEventListener('click', () => { state.seed += 1; train(); });

    // probe: click the map, or focus it and use the arrow keys
    function setProbe(p) {
      state.probe = [Math.max(C.VIEW.xr[0], Math.min(C.VIEW.xr[1], p[0])), Math.max(C.VIEW.yr[0], Math.min(C.VIEW.yr[1], p[1]))];
      drawMap(); drawProbe();
    }
    mapSvg.addEventListener('click', e => {
      const r = mapSvg.getBoundingClientRect(), fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
      setProbe([C.VIEW.xr[0] + fx * (C.VIEW.xr[1] - C.VIEW.xr[0]), C.VIEW.yr[1] - fy * (C.VIEW.yr[1] - C.VIEW.yr[0])]);
    });
    mapSvg.addEventListener('keydown', e => {
      const step = 0.1, d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
      if (d) { e.preventDefault(); setProbe([state.probe[0] + d[0], state.probe[1] + d[1]]); }
    });

    let S = null; // data, fitted models, cached grids and test predictions
    function train() {
      const d = C.makeMoons(600, 0.25, state.seed), split = C.notebookSplit(d, state.seed);
      S = { split, f: {}, grid: {}, tst: {} };
      retrain(C.MODELS.map(m => m.id));
    }
    function retrain(ids) {
      const { trn, tst } = S.split;
      ids.forEach(id => {
        const m = C.MODELS.find(x => x.id === id);
        const f = id === 'dt' ? fitTreeND(trn.X, trn.y, { maxDepth: state.depth }) : m.fit(trn.X, trn.y, state.seed);
        S.f[id] = f; S.grid[id] = C.gridValues(f); S.tst[id] = tst.X.map(f).map(C.hard);
      });
      draw();
    }

    const errOf = labels => labels.filter((p, i) => p !== S.split.tst.y[i]).length / labels.length;
    const pct = e => (100 * e).toFixed(1) + '%';

    function vote() {
      const ids = C.MODELS.map(m => m.id).filter(id => state.on.has(id));
      const tstRows = S.split.tst.y.map((_, i) => ids.map(id => S.tst[id][i]));
      const labels = C.weightedVote(tstRows, ids.map(() => 1));
      const split = tstRows.map(r => !r.every(v => v === r[0]));
      return { ids, labels, split };
    }

    function draw() { C.MODELS.forEach(m => chips.querySelector(`[data-id="${m.id}"]`).style.setProperty('--c', css(m.color))); drawMap(); drawSmall(); drawProbe(); }

    function drawMap() {
      const { ids, labels, split } = vote(), n = ids.length, g0 = S.grid[ids[0]];
      // shading: share of models voting for class 1; strong where they agree, pale where they split
      const share = (i, j) => ids.reduce((s, id) => s + C.hard(S.grid[id].v[i][j]), 0) / n;
      const shareTie = (i, j) => { const s = share(i, j); return s === 0.5 ? 0.5 - 1e-9 : s; }; // a tie goes to class 0
      const { sx, sy } = C.paint(mapSvg, g0.nx, g0.ny, (i, j) => C.shade(css, shareTie(i, j)), W, H);
      ids.forEach(id => el('path', { d: C.contourPath(S.grid[id], sx, sy), stroke: css(C.MODELS.find(m => m.id === id).color), 'stroke-width': 1.8, fill: 'none', opacity: 0.9 }, mapSvg));
      const voteGrid = { nx: g0.nx, ny: g0.ny, v: g0.v.map((col, i) => col.map((_, j) => share(i, j))) };
      el('path', { d: C.contourPath(voteGrid, sx, sy, 0.5 + 1e-6), stroke: css('--ensemble'), 'stroke-width': 4, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, mapSvg);
      const tst = S.split.tst;
      C.points(mapSvg, tst.X, tst.y, sx, sy, css, 4.2, i => (split[i] ? { stroke: css('--ink'), 'stroke-width': 2.2, r: 5 } : {}));
      // probe marker
      const px = sx(state.probe[0]), py = sy(state.probe[1]);
      el('circle', { cx: px, cy: py, r: 9, fill: 'none', stroke: css('--ink'), 'stroke-width': 2.5 }, mapSvg);
      el('line', { x1: px - 14, x2: px + 14, y1: py, y2: py, stroke: css('--ink'), 'stroke-width': 1.5 }, mapSvg);
      el('line', { x1: px, x2: px, y1: py - 14, y2: py + 14, stroke: css('--ink'), 'stroke-width': 1.5 }, mapSvg);

      const errs = ids.map(id => errOf(S.tst[id]));
      q('[data-out="vote-err"]').textContent = pct(errOf(labels));
      q('[data-out="count"]').textContent = n;
      q('[data-out="best"]').textContent = pct(Math.min(...errs));
      q('[data-out="worst"]').textContent = pct(Math.max(...errs));
      q('[data-out="split"]').textContent = split.filter(Boolean).length;
      q('[data-out="ntest"]').textContent = tst.y.length;
      C.MODELS.forEach(m => { q(`[data-score="${m.id}"]`).textContent = pct(errOf(S.tst[m.id])); });
    }

    function drawSmall() {
      const trn = S.split.trn;
      C.MODELS.forEach(m => {
        const fig = small.querySelector(`[data-id="${m.id}"]`), svg = fig.querySelector('svg'), g = S.grid[m.id];
        fig.classList.toggle('off', !state.on.has(m.id));
        fig.style.setProperty('--c', css(m.color));
        const { sx, sy } = C.paint(svg, g.nx, g.ny, (i, j) => C.shade(css, g.v[i][j]), SW, SH);
        C.points(svg, trn.X, trn.y, sx, sy, css, 2.2);
        el('path', { d: C.contourPath(g, sx, sy), stroke: css(m.color), 'stroke-width': 3, fill: 'none' }, svg);
        fig.querySelector(`[data-mini-err="${m.id}"]`).textContent = 'test error ' + pct(errOf(S.tst[m.id]));
        if (m.id === 'dt') fig.querySelector('figcaption').firstChild.nextSibling.textContent = `Decision tree, depth ${state.depth} `;
      });
    }

    function drawProbe() {
      const box = q('[data-role="probe"]'), { ids } = vote();
      let ones = 0;
      box.innerHTML = '';
      C.MODELS.forEach(m => {
        const p = S.f[m.id](state.probe), lab = C.hard(p), on = state.on.has(m.id);
        if (on) ones += lab;
        const s = document.createElement('span');
        s.className = 'vote' + (on ? '' : ' off'); s.style.setProperty('--c', css(m.color));
        s.style.setProperty('--k', css(lab ? '--class1' : '--class0'));
        s.innerHTML = `<span class="dot"></span>${m.name}: <strong>${lab ? 'orange' : 'blue'}</strong> (${p.toFixed(2)})`;
        box.appendChild(s);
      });
      const n = ids.length, win = ones > n / 2 ? 'orange' : 'blue';
      q('[data-out="probe-sum"]').textContent = `${ones} of ${n} vote orange, so the vote says ${win}${ones * 2 === n ? ' (a tie goes to blue)' : ''}.`;
    }

    window.addEventListener('em-themechange', () => { if (S) draw(); });
    train();
  };
})();

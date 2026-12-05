// Combining predictions by weighting (Section 3.2).
// The six base models of Section 3.1 are combined by majority vote, accuracy weighting, entropy weighting,
// Dempster-Shafer with decision templates (Listing 3.7), or weights the reader sets.
(function () {
  'use strict';
  const C = window.CH3, { el } = window.EMPlot;
  const lowerName = n => (/^(RBF|Gaussian)/.test(n) ? n : n[0].toLowerCase() + n.slice(1));
  const METHODS = { majority: 'Majority vote', accuracy: 'Accuracy weighting', entropy: 'Entropy weighting', ds: 'Dempster-Shafer', custom: 'Your weights' };

  window.initCombiningByWeighting = function (root) {
    const q = s => root.querySelector(s);
    const css = name => getComputedStyle(root).getPropertyValue(name).trim();
    const W = 520, H = 362, ids = C.MODELS.map(m => m.id);
    const state = { seed: 13, method: 'majority', custom: null, probe: null };
    const mapSvg = q('[data-plot="map"]');

    // method buttons
    root.querySelectorAll('[data-method]').forEach(b => b.addEventListener('click', () => {
      state.method = b.dataset.method;
      if (state.method === 'custom' && !state.custom) state.custom = weightsFor('majority').slice();
      draw();
    }));

    // weight sliders
    const wbox = q('[data-role="weights"]');
    C.MODELS.forEach((m, k) => {
      const row = document.createElement('label'); row.className = 'wrow';
      row.innerHTML = `<span class="wname"><span class="dot"></span>${m.name}</span><input type="range" min="0" max="1" step="0.01" data-w="${k}" aria-label="Weight of ${m.name}"><span class="wval" data-wval="${k}"></span>`;
      row.querySelector('input').addEventListener('input', e => {
        if (state.method !== 'custom') state.custom = weightsFor(state.method === 'ds' ? 'majority' : state.method).slice();
        state.custom[k] = +e.target.value; state.method = 'custom'; draw();
      });
      wbox.appendChild(row);
    });
    q('[data-role="resample"]').addEventListener('click', () => { state.seed += 1; state.probe = null; train(); });

    function setProbe(p) {
      state.probe = [Math.max(C.VIEW.xr[0], Math.min(C.VIEW.xr[1], p[0])), Math.max(C.VIEW.yr[0], Math.min(C.VIEW.yr[1], p[1]))];
      draw();
    }
    mapSvg.addEventListener('click', e => {
      const r = mapSvg.getBoundingClientRect(), fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
      setProbe([C.VIEW.xr[0] + fx * (C.VIEW.xr[1] - C.VIEW.xr[0]), C.VIEW.yr[1] - fy * (C.VIEW.yr[1] - C.VIEW.yr[0])]);
    });
    mapSvg.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
      if (d) { e.preventDefault(); setProbe([state.probe[0] + d[0], state.probe[1] + d[1]]); }
    });

    let S = null;
    function train() {
      const d = C.makeMoons(600, 0.25, state.seed), split = C.notebookSplit(d, state.seed);
      const f = {}, grid = {}, P = { trn: [], val: [], tst: [] };
      C.MODELS.forEach(m => { f[m.id] = m.fit(split.trn.X, split.trn.y, state.seed); grid[m.id] = C.gridValues(f[m.id]); });
      ['trn', 'val', 'tst'].forEach(s => { P[s] = split[s].X.map(x => ids.map(id => f[id](x))); });
      const hardRows = rows => rows.map(r => r.map(C.hard));
      const W0 = {
        majority: ids.map(() => 1 / ids.length),
        accuracy: C.accuracyWeights(hardRows(P.val), split.val.y),
        entropy: C.entropyWeights(hardRows(P.val)),
      };
      const templates = C.dsTemplates(P.trn, split.trn.y);
      S = { split, f, grid, P, W0, templates };
      if (!state.probe) state.probe = defaultProbe();
      draw();
    }
    function weightsFor(method) { return method === 'custom' ? state.custom : S.W0[method]; }

    // The probe starts on a test point where a model is certain (probability 0 or 1) but Dempster-Shafer decides the other way.
    function defaultProbe() {
      const { tst } = S.split;
      let best = null;
      S.P.tst.forEach((p, i) => {
        const ds = C.dsExplain(p, S.templates).label;
        p.forEach((pj, j) => {
          if ((pj === 1 || pj === 0) && pj !== ds && tst.y[i] === ds && (!best || i < best.i)) best = { i, j };
        });
      });
      return best ? tst.X[best.i].slice() : [0.5, 0.25];
    }

    // combined prediction for one example: { label, score } where score in [0, 1] leans to orange
    function combine(p) {
      if (state.method === 'ds') {
        const r = C.dsExplain(p, S.templates); return { label: r.label, score: r.support[1] / (r.support[0] + r.support[1]) };
      }
      const w = weightsFor(state.method), sw = w.reduce((a, b) => a + b, 0) || 1;
      const s = p.reduce((t, pj, j) => t + C.hard(pj) * w[j], 0) / sw;
      return { label: s > 0.5 + 1e-12 ? 1 : 0, score: s };
    }
    const errOf = (labels, y) => labels.filter((v, i) => v !== y[i]).length / y.length;
    const pct = e => (100 * e).toFixed(1) + '%';
    function testError(method) {
      const keep = state.method; state.method = method;
      const e = errOf(S.P.tst.map(p => combine(p).label), S.split.tst.y);
      state.method = keep; return e;
    }

    function draw() {
      root.querySelectorAll('[data-method]').forEach(b => b.setAttribute('aria-pressed', b.dataset.method === state.method));
      const g0 = S.grid[ids[0]], at = (i, j) => ids.map(id => S.grid[id].v[i][j]);
      const comb = g0.v.map((col, i) => col.map((_, j) => combine(at(i, j))));
      const { sx, sy } = C.paint(mapSvg, g0.nx, g0.ny, (i, j) => C.shade(css, comb[i][j].label ? Math.max(0.5, comb[i][j].score) : Math.min(0.5 - 1e-9, comb[i][j].score)), W, H);
      if (state.method !== 'majority') {
        const keep = state.method; state.method = 'majority';
        const mv = { nx: g0.nx, ny: g0.ny, v: g0.v.map((col, i) => col.map((_, j) => combine(at(i, j)).label)) };
        state.method = keep;
        el('path', { d: C.contourPath(mv, sx, sy), stroke: css('--ink'), 'stroke-width': 1.6, 'stroke-dasharray': '5 4', fill: 'none', opacity: 0.8 }, mapSvg);
      }
      el('path', { d: C.contourPath({ nx: g0.nx, ny: g0.ny, v: comb.map(col => col.map(c => c.label)) }, sx, sy), stroke: css('--ensemble'), 'stroke-width': 4, fill: 'none', 'stroke-linejoin': 'round' }, mapSvg);
      const tst = S.split.tst, tl = S.P.tst.map(p => combine(p).label);
      C.points(mapSvg, tst.X, tst.y, sx, sy, css, 4.2, i => (tl[i] !== tst.y[i] ? { stroke: css('--ink'), 'stroke-width': 2.2, r: 5 } : {}));
      const px = sx(state.probe[0]), py = sy(state.probe[1]);
      el('circle', { cx: px, cy: py, r: 9, fill: 'none', stroke: css('--ink'), 'stroke-width': 2.5 }, mapSvg);
      el('line', { x1: px - 14, x2: px + 14, y1: py, y2: py, stroke: css('--ink'), 'stroke-width': 1.5 }, mapSvg);
      el('line', { x1: px, x2: px, y1: py - 14, y2: py + 14, stroke: css('--ink'), 'stroke-width': 1.5 }, mapSvg);

      // numbers
      const err = errOf(tl, tst.y);
      q('[data-out="err"]').textContent = pct(err);
      q('[data-out="method"]').textContent = METHODS[state.method];
      q('[data-out="wrong"]').textContent = tl.filter((v, i) => v !== tst.y[i]).length;
      const singles = ids.map((_, j) => errOf(S.P.tst.map(p => C.hard(p[j])), tst.y));
      q('[data-out="best"]').textContent = pct(Math.min(...singles));
      const tbl = q('[data-role="errors"]'); tbl.innerHTML = '';
      ['majority', 'accuracy', 'entropy', 'ds'].concat(state.custom ? ['custom'] : []).forEach(m => {
        const tr = document.createElement('tr'); if (m === state.method) tr.className = 'on';
        tr.innerHTML = `<td>${METHODS[m]}</td><td>${pct(testError(m))}</td>`; tbl.appendChild(tr);
      });

      // weights
      const w = state.method === 'ds' ? null : weightsFor(state.method), sw = w ? w.reduce((a, b) => a + b, 0) || 1 : 1;
      C.MODELS.forEach((m, k) => {
        const inp = q(`[data-w="${k}"]`); inp.disabled = !w;
        inp.closest('.wrow').style.setProperty('--c', css(m.color));
        if (w) inp.value = w[k];
        q(`[data-wval="${k}"]`).textContent = w ? (w[k] / sw).toFixed(2) : '–';
      });
      q('[data-out="wnote"]').textContent = w ? 'Shown next to each slider: the weight after the weights are scaled to add up to 1.' : 'Dempster-Shafer uses no weights. Pick another method, or drag a slider to start from equal weights.';

      drawDS();
    }

    // Dempster-Shafer breakdown for the probe point
    function drawDS() {
      const p = ids.map(id => S.f[id](state.probe)), r = C.dsExplain(p, S.templates);
      const box = q('[data-role="ds"]');
      const bar = (v, cls) => `<span class="bar ${cls}" style="width:${(100 * v).toFixed(1)}%"></span>`;
      let html = '<table class="ds"><thead><tr><th scope="col">Model</th><th scope="col">P(orange)</th><th scope="col">Proximity to each template</th><th scope="col">Belief blue / orange</th></tr></thead><tbody>';
      r.models.forEach((d, j) => {
        const m = C.MODELS[j];
        html += `<tr style="--c:${css(m.color)}"><td><span class="dot"></span>${m.name}</td><td>${p[j].toFixed(2)}</td>` +
          `<td><span class="pair">${bar(d.prox[0], 'c0')}${bar(d.prox[1], 'c1')}</span><span class="num">${d.prox[0].toFixed(2)} / ${d.prox[1].toFixed(2)}</span></td>` +
          `<td class="num">${d.belief[0].toFixed(2)} / ${d.belief[1].toFixed(2)}</td></tr>`;
      });
      const share = r.support[1] / (r.support[0] + r.support[1]);
      html += `</tbody><tfoot><tr><td colspan="3">Product of the beliefs (support), as a share</td><td class="num">${(1 - share).toFixed(2)} / ${share.toFixed(2)}</td></tr></tfoot></table>`;
      box.innerHTML = html;
      // a model that is certain still leaves the other class some belief
      let note = `Dempster-Shafer says <strong>${r.label ? 'orange' : 'blue'}</strong> here.`;
      const sure = r.models.map((d, j) => ({ d, j })).filter(o => p[o.j] === 0 || p[o.j] === 1);
      if (sure.length) {
        const o = sure.find(s => (p[s.j] === 1 ? 1 : 0) !== r.label) || sure[0], c = p[o.j] === 1 ? 1 : 0;
        note += ` The ${lowerName(C.MODELS[o.j].name)} model gives orange a probability of exactly ${p[o.j].toFixed(0)}, yet its belief in ${c ? 'blue' : 'orange'} is ${o.d.belief[1 - c].toFixed(2)}, not 0.` +
          ((p[o.j] === 1 ? 1 : 0) !== r.label ? ' The other models outweigh it.' : '');
      }
      q('[data-out="ds-note"]').innerHTML = note;
    }

    window.addEventListener('em-themechange', () => { if (S) draw(); });
    train();
  };
})();

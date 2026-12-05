// Global explainability demo (Sections 9.2 and 9.3).
// Precomputed results (docs/data/ch9_2.json, built by tools/demo_data/ch9_2.py) for the notebook's saved
// XGBoost and random forest models on the bank marketing data: built-in importances, permutation
// importances (30 shuffles each, scored with balanced accuracy and with recall), and partial dependence
// with a few individual (ICE) curves for every feature.
(function () {
  'use strict';
  const { el, cssVar } = window.EMPlot;
  const DESC = {
    default: 'has credit in default', housing: 'has a housing loan', loan: 'has a personal loan',
    contact: 'phone type of the last call', poutcome: 'outcome of the previous campaign', job: 'type of job',
    marital: 'marital status', education: 'education', month: 'month of the last call', day_of_week: 'weekday of the last call',
    age: 'age in years', campaign: 'calls to this customer in this campaign', pdays: 'days since a call in an earlier campaign (999: never called)',
    previous: 'calls before this campaign', 'emp.var.rate': 'employment variation rate, quarterly', 'cons.price.idx': 'consumer price index, monthly',
    'cons.conf.idx': 'consumer confidence index, monthly', 'nr.employed': 'number employed in the economy, quarterly (thousands)', euribor3m: '3-month Euribor interest rate, daily (%)',
  };
  const MODELS = { xgb: 'XGBoost', rf: 'random forest' };
  const METRICS = { builtin: 'built-in importance', balanced_accuracy: 'balanced accuracy', recall: 'recall' };

  window.initGlobalExplainability = function (root, data) {
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const F = data.features, nF = F.length;
    const state = { model: 'xgb', metric: 'balanced_accuracy', f: F.findIndex(f => f.name === 'nr.employed'), shown: 30, anim: null };
    const real = (i, v) => (F[i].type === 'num' ? F[i].min + v * (F[i].max - F[i].min) : v);
    const fmtVal = (i, v) => {
      if (F[i].type === 'cat') return F[i].categories[Math.round(v)];
      const r = real(i, v);
      return Math.abs(r) >= 1000 ? r.toFixed(0) : String(+r.toPrecision(4));
    };

    function seg(role, key) {
      q(`[data-role="${role}"]`).querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
        state[key] = b.dataset.v;
        q(`[data-role="${role}"]`).querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
        draw(true);
      }));
    }
    seg('model', 'model'); seg('metric', 'metric');
    const sel = q('[data-role="feature"]');
    F.forEach((f, i) => { const o = document.createElement('option'); o.value = i; o.textContent = f.name; sel.appendChild(o); });
    sel.value = state.f;
    sel.addEventListener('change', () => { state.f = +sel.value; draw(true); });
    q('[data-role="shuffle"]').addEventListener('click', () => draw(true));

    function scores() {
      const m = data.models[state.model];
      if (state.metric === 'builtin') return { mean: m.builtin, std: null };
      return m.perm[state.metric];
    }
    function setFeature(i) { state.f = i; sel.value = i; draw(true); }

    function drawBars() {
      const svg = q('[data-plot="importance"]'); svg.innerHTML = '';
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), ens = cssVar('--ensemble'), hl = cssVar('--m-dtr');
      const s = scores(), order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => s.mean[b] - s.mean[a]);
      const W = 640, rowH = 21, lab = 130, top = 6, H = top + nF * rowH + 24;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const hi = Math.max(...order.map(i => s.mean[i] + (s.std ? s.std[i] : 0))) * 1.05, lo = Math.min(0, ...order.map(i => s.mean[i] - (s.std ? s.std[i] : 0)));
      const sx = v => lab + (v - lo) / (hi - lo) * (W - lab - 60);
      const ticks = niceTicks(lo, hi, 4);
      ticks.forEach(t => { el('line', { x1: sx(t), x2: sx(t), y1: top, y2: top + nF * rowH, stroke: t === 0 ? mut : gridC }, svg); el('text', { x: sx(t), y: H - 6, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = +t.toPrecision(3); });
      order.forEach((i, r) => {
        const y = top + r * rowH, on = i === state.f, v = s.mean[i];
        const g = el('g', { style: 'cursor:pointer' }, svg);
        g.addEventListener('click', () => setFeature(i));
        el('rect', { x: 0, y, width: W, height: rowH, fill: 'transparent' }, g);
        el('text', { x: lab - 8, y: y + 15, 'text-anchor': 'end', fill: on ? ink : mut, 'font-size': 13, 'font-weight': on ? 700 : 400 }, g).textContent = F[i].name;
        el('rect', { x: Math.min(sx(0), sx(v)), y: y + 4, width: Math.max(1, Math.abs(sx(v) - sx(0))), height: rowH - 8, rx: 2, fill: on ? hl : ens, opacity: on ? 1 : 0.55 }, g);
        if (s.std && s.std[i] > 0) {
          el('line', { x1: sx(v - s.std[i]), x2: sx(v + s.std[i]), y1: y + rowH / 2, y2: y + rowH / 2, stroke: ink, 'stroke-width': 1.2 }, g);
        }
        el('text', { x: sx(Math.max(v, 0) + (s.std ? s.std[i] : 0)) + 5, y: y + 15, fill: mut, 'font-size': 11 }, g).textContent = v.toFixed(3);
        el('title', {}, g).textContent = `${F[i].name}: ${DESC[F[i].name]}`;
      });
      q('[data-out="rank"]').textContent = order.indexOf(state.f) + 1;
    }

    // 30 shuffles of the chosen feature: each dot is the test score after one shuffle
    function drawShuffles() {
      const svg = q('[data-plot="shuffle"]'); svg.innerHTML = '';
      const W = 640, H = 104; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), hl = cssVar('--m-dtr');
      const box = q('[data-role="shufflebox"]');
      if (state.metric === 'builtin') { box.hidden = true; return; }
      box.hidden = false;
      const m = data.models[state.model], base = m[state.metric], drops = m.perm[state.metric].repeats[state.f];
      const after = drops.map(dv => base - dv);
      const lo = Math.min(base, ...after), hi = Math.max(base, ...after), pad = Math.max(0.01, (hi - lo) * 0.15);
      const sx = v => 20 + (v - (lo - pad)) / ((hi + pad) - (lo - pad)) * (W - 40);
      const tk = niceTicks(lo - pad, hi + pad, 5), dec = tk.length > 1 ? Math.max(2, -Math.floor(Math.log10(tk[1] - tk[0]) + 1e-9)) : 2;
      tk.forEach(t => { el('line', { x1: sx(t), x2: sx(t), y1: 30, y2: 78, stroke: gridC }, svg); el('text', { x: sx(t), y: 96, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = t.toFixed(dec); });
      el('line', { x1: sx(base), x2: sx(base), y1: 26, y2: 80, stroke: ink, 'stroke-width': 2.5 }, svg);
      el('text', { x: sx(base), y: 20, 'text-anchor': sx(base) > W - 120 ? 'end' : 'middle', fill: ink, 'font-size': 12 }, svg).textContent = `unshuffled ${base.toFixed(3)}`;
      // stack dots that land close together
      const used = [];
      after.slice(0, state.shown).forEach(v => {
        const x = sx(v); let lvl = 0;
        while (used.some(u => u.l === lvl && Math.abs(u.x - x) < 9)) lvl++;
        used.push({ x, l: lvl });
        el('circle', { cx: x, cy: 72 - (lvl % 6) * 8, r: 4, fill: hl, opacity: 0.85 }, svg);
      });
      const meanDrop = m.perm[state.metric].mean[state.f];
      q('[data-out="shuffle-note"]').textContent = `${state.shown} of 30 shuffles of ${F[state.f].name}. Average drop: ${meanDrop.toFixed(3)}.`;
    }

    function drawPdp() {
      const svg = q('[data-plot="pdp"]'); svg.innerHTML = '';
      const W = 640, H = 300, p = { l: 52, r: 16, t: 12, b: 46 }; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), hl = cssVar('--m-dtr'), pts = cssVar('--plot-points');
      const i = state.f, d = data.models[state.model].pdp[i], f = F[i], g = d.grid;
      const all = d.ice.flat().concat(d.avg), lo = Math.max(0, Math.min(...all) - 0.02), hi = Math.min(1, Math.max(...all) + 0.02);
      const sy = v => p.t + (hi - v) / (hi - lo) * (H - p.t - p.b);
      let sx, ticks;
      const x0 = p.l + 10, x1 = W - p.r - 10;
      if (f.type === 'cat') {
        sx = v => x0 + (g.length === 1 ? 0.5 : g.indexOf(v) / (g.length - 1)) * (x1 - x0);
        ticks = g.map(v => [v, f.categories[Math.round(v)]]);
      } else if (f.name === 'pdays') { // 999 means never called before: give it its own slot at the right
        const rv = g.map(v => real(i, v)), maxNear = Math.max(...rv.filter(v => v < 999));
        sx = v => { const r = real(i, v); return r >= 999 ? x1 : x0 + r / maxNear * (x1 - x0 - 50); };
        ticks = [0, 10, 20].map(r => [(r - f.min) / (f.max - f.min), String(r)]).concat([[1, '999 (never)']]);
      } else {
        const rlo = real(i, g[0]), rhi = real(i, g[g.length - 1]);
        sx = v => x0 + (real(i, v) - rlo) / ((rhi - rlo) || 1) * (x1 - x0);
        ticks = niceTicks(rlo, rhi, 6).filter(t => t >= rlo - 1e-9 && t <= rhi + 1e-9).map(t => [(t - f.min) / (f.max - f.min), String(+t.toPrecision(4))]);
      }
      niceTicks(lo, hi, 4).forEach(t => { el('line', { x1: p.l, x2: W - p.r, y1: sy(t), y2: sy(t), stroke: gridC }, svg); el('text', { x: p.l - 6, y: sy(t) + 4, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = t.toFixed(2); });
      const many = ticks.length > 8;
      ticks.forEach(([v, label], k) => {
        const tx = sx(v);
        if (f.type === 'cat' && many) {
          el('text', { x: tx, y: H - p.b + 14, 'text-anchor': 'end', fill: mut, 'font-size': 11, transform: `rotate(-35 ${tx} ${H - p.b + 14})` }, svg).textContent = label;
        } else el('text', { x: tx, y: H - p.b + 16, 'text-anchor': k === ticks.length - 1 && tx > W - 60 ? 'end' : 'middle', fill: mut, 'font-size': 12 }, svg).textContent = label;
      });
      if (f.type !== 'cat') el('text', { x: W - p.r, y: H - 4, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = f.name;
      // pdays = 999 (never called) is not on the same scale as 0 to 27 days, so it is a separate dot, not joined by a line
      const brk = f.name === 'pdays' ? g.length - 1 : g.length;
      const line = vals => g.slice(0, brk).map((v, k) => `${sx(v).toFixed(1)},${sy(vals[k]).toFixed(1)}`).join(' ');
      const cat = f.type === 'cat';
      d.ice.forEach(c => {
        el('polyline', { points: line(c), fill: 'none', stroke: pts, 'stroke-width': 1.2, opacity: 0.6, 'stroke-dasharray': cat ? '3 3' : 'none' }, svg);
        if (brk < g.length) el('circle', { cx: sx(g[brk]), cy: sy(c[brk]), r: 2.5, fill: pts }, svg);
      });
      el('polyline', { points: line(d.avg), fill: 'none', stroke: hl, 'stroke-width': 3.5, 'stroke-dasharray': cat ? '6 4' : 'none' }, svg);
      if (brk < g.length) el('circle', { cx: sx(g[brk]), cy: sy(d.avg[brk]), r: 5, fill: hl }, svg);
      if (cat || g.length <= 12) g.forEach((v, k) => el('circle', { cx: sx(v), cy: sy(d.avg[k]), r: 5, fill: hl }, svg));
      const k0 = d.avg.indexOf(Math.min(...d.avg)), k1 = d.avg.indexOf(Math.max(...d.avg));
      q('[data-out="pdp-range"]').textContent = d.avg[k1] - d.avg[k0] < 0.005
        ? `stays at ${d.avg[k0].toFixed(2)} for every value of ${f.name}`
        : `ranges from ${d.avg[k0].toFixed(2)} (${f.name} = ${fmtVal(i, g[k0])}) to ${d.avg[k1].toFixed(2)} (${f.name} = ${fmtVal(i, g[k1])})`;
    }

    function niceTicks(lo, hi, n) {
      const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
      const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0) || step0;
      const out = []; for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(+t.toFixed(10));
      return out;
    }

    function draw(animate) {
      const m = data.models[state.model], s = scores(), i = state.f;
      q('[data-out="big"]').textContent = s.mean[i].toFixed(3);
      q('[data-out="big-what"]').textContent = state.metric === 'builtin' ? `of ${MODELS[state.model]}'s built-in importance goes to` : `drop in ${MODELS[state.model]}'s test ${METRICS[state.metric]} when you shuffle`;
      root.querySelectorAll('[data-out="fname"]').forEach(e => { e.textContent = F[i].name; });
      q('[data-out="fdesc"]').textContent = DESC[F[i].name];
      q('[data-out="pdp-model"]').textContent = MODELS[state.model];
      q('[data-out="pdp-f"]').textContent = F[i].name;
      q('[data-out="scores"]').textContent = `accuracy ${(m.accuracy * 100).toFixed(1)}%, balanced accuracy ${(m.balanced_accuracy * 100).toFixed(1)}%, recall ${(m.recall * 100).toFixed(1)}%`;
      drawBars(); drawPdp();
      if (state.anim) { cancelAnimationFrame(state.anim); state.anim = null; }
      if (animate && !reduce.matches && state.metric !== 'builtin') {
        const t0 = performance.now(), dur = 1500;
        const frame = now => { const u = Math.min(1, (now - t0) / dur); state.shown = Math.max(1, Math.ceil(30 * u)); drawShuffles(); state.anim = u < 1 ? requestAnimationFrame(frame) : null; };
        state.anim = requestAnimationFrame(frame);
      } else { state.shown = 30; drawShuffles(); }
    }
    window.addEventListener('em-themechange', () => draw(false));
    draw(false);
  };
})();

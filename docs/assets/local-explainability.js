// Local explainability demo (Sections 9.4 and 9.5).
// Precomputed results (docs/data/ch9_4.json, built by tools/demo_data/ch9_4.py) for 40 test customers of the
// bank marketing data: the notebook's XGBoost score, its LIME explanation (three runs with different seeds),
// its TreeSHAP values, and an Explainable Boosting Machine's own term contributions and shape functions.
(function () {
  'use strict';
  const { el, cssVar } = window.EMPlot;
  const pct = v => Math.round(v * 100) + '%';
  const sig = s => 1 / (1 + Math.exp(-s));

  window.initLocalExplainability = function (root, data) {
    const q = s => root.querySelector(s);
    const F = data.features, C = data.customers, nF = F.length;
    const state = { c: 0, seed: 0, f: F.findIndex(f => f.name === 'nr.employed') };
    const real = (i, v) => (F[i].type === 'num' ? F[i].min + v * (F[i].max - F[i].min) : v);
    const fmtVal = (i, v) => {
      if (F[i].type === 'cat') return F[i].categories[Math.round(v)];
      const r = real(i, v);
      return Math.abs(r) >= 1000 ? r.toFixed(0) : String(+r.toPrecision(4));
    };
    const label = (i, x) => `${F[i].name} = ${fmtVal(i, x[i])}`;
    const P = v => (v * 100).toFixed(1) + '%';
    [['ebm', 'acc', 'accuracy'], ['ebm', 'bac', 'balanced_accuracy'], ['ebm', 'rec', 'recall'], ['xgb', 'acc', 'accuracy'], ['xgb', 'bac', 'balanced_accuracy'], ['xgb', 'rec', 'recall']]
      .forEach(([m, k, key]) => { q(`[data-out="${m}-${k}"]`).textContent = P(data[m][key]); });
    const order = C.map((c, k) => k).sort((a, b) => C[a].xgb_p - C[b].xgb_p);

    // ---------- controls ----------
    const seedSeg = q('[data-role="seed"]');
    seedSeg.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      state.seed = +b.dataset.v; seedSeg.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); draw();
    }));
    const step = dlt => { const pos = order.indexOf(state.c); state.c = order[(pos + dlt + C.length) % C.length]; draw(); };
    q('[data-role="prev"]').addEventListener('click', () => step(-1));
    q('[data-role="next"]').addEventListener('click', () => step(1));
    q('[data-role="nb"]').addEventListener('click', () => { state.c = 0; draw(); });
    const sel = q('[data-role="feature"]');
    F.forEach((f, i) => { const o = document.createElement('option'); o.value = i; o.textContent = f.name; sel.appendChild(o); });
    sel.value = state.f;
    sel.addEventListener('change', () => { state.f = +sel.value; draw(); });

    // How often LIME and SHAP name the same top features, over all 40 customers (for the step text)
    const top3 = arr => arr.slice(0, 3).join(', ');
    function limeTop(c, s) { return c.lime[s].w.map(([j]) => F[j].name); }
    function shapTop(c) { return c.shap.map((v, j) => [Math.abs(v), j]).sort((a, b) => b[0] - a[0]).map(([, j]) => F[j].name); }
    function summary() {
      const counts = {};
      C.forEach(c => { const k = top3(limeTop(c, state.seed)); counts[k] = (counts[k] || 0) + 1; });
      const [best, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
      const shapFirst = new Set(C.map(c => shapTop(c)[0]));
      const shapSets = new Set(C.map(c => top3(shapTop(c))));
      q('[data-out="lime-same"]').textContent = n;
      q('[data-out="lime-top"]').textContent = best;
      q('[data-out="shap-sets"]').textContent = shapSets.size;
      q('[data-out="shap-first"]').textContent = shapFirst.size;
    }

    // ---------- drawing ----------
    function drawStrip() {
      const svg = q('[data-plot="strip"]'); svg.innerHTML = '';
      const W = 640, H = 92; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), yes = cssVar('--class1'), no = cssVar('--class0');
      const sx = v => 20 + v * (W - 40);
      [0, 0.25, 0.5, 0.75, 1].forEach(t => { el('line', { x1: sx(t), x2: sx(t), y1: 18, y2: 70, stroke: t === 0.5 ? mut : gridC, 'stroke-dasharray': t === 0.5 ? '4 3' : 'none' }, svg); el('text', { x: sx(t), y: 86, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = pct(t); });
      el('text', { x: sx(0.5) + 4, y: 12, fill: mut, 'font-size': 11 }, svg).textContent = 'predicts yes above 50%';
      const used = [];
      order.forEach(k => {
        const c = C[k], x = sx(c.xgb_p); let lvl = 0;
        while (used.some(u => u.l === lvl && Math.abs(u.x - x) < 10)) lvl++;
        used.push({ x, l: lvl });
        const on = k === state.c;
        const dot = el('circle', { cx: x, cy: 64 - (lvl % 6) * 9, r: on ? 7 : 4.5, fill: c.y ? yes : no, stroke: on ? ink : 'none', 'stroke-width': 2.5, style: 'cursor:pointer' }, svg);
        dot.addEventListener('click', () => { state.c = k; draw(); });
        el('title', {}, dot).textContent = `Test customer ${c.row}: score ${pct(c.xgb_p)}, said ${c.y ? 'yes' : 'no'}`;
      });
    }

    // LIME and SHAP, one row per feature, side by side
    function drawCompare() {
      const c = C[state.c], L = c.lime[state.seed];
      const svg = q('[data-plot="compare"]'); svg.innerHTML = '';
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), yes = cssVar('--class1'), no = cssVar('--class0');
      const lw = new Map(L.w.map(([j, w]) => [j, w]));
      const shapOrder = c.shap.map((v, j) => j).sort((a, b) => Math.abs(c.shap[b]) - Math.abs(c.shap[a]));
      const rows = Array.from(new Set(shapOrder.slice(0, 8).concat(L.w.map(([j]) => j))));
      rows.sort((a, b) => Math.abs(c.shap[b]) - Math.abs(c.shap[a]));
      const W = 640, lab = 200, rowH = 22, top = 36, H = top + rows.length * rowH + 10, colW = (W - lab - 20) / 2;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const cols = [
        { x0: lab, title: 'LIME weight (probability)', get: j => lw.get(j), max: Math.max(...L.w.map(([, w]) => Math.abs(w))) },
        { x0: lab + colW + 20, title: 'SHAP value (log-odds)', get: j => c.shap[j], max: Math.max(...c.shap.map(Math.abs)) },
      ];
      cols.forEach(col => {
        const mid = col.x0 + colW / 2, half = colW / 2 - 34;
        el('text', { x: mid, y: 12, 'text-anchor': 'middle', fill: ink, 'font-size': 13, 'font-weight': 600 }, svg).textContent = col.title;
        el('text', { x: col.x0 + 2, y: 28, fill: mut, 'font-size': 11 }, svg).textContent = '← no';
        el('text', { x: col.x0 + colW - 2, y: 28, 'text-anchor': 'end', fill: mut, 'font-size': 11 }, svg).textContent = 'yes →';
        el('line', { x1: mid, x2: mid, y1: top - 2, y2: H - 6, stroke: mut }, svg);
        rows.forEach((j, r) => {
          const y = top + r * rowH, v = col.get(j);
          if (r % 2 === 0 && col === cols[0]) el('rect', { x: 0, y, width: W, height: rowH, fill: gridC, opacity: 0.5 }, svg);
          if (v === undefined) { el('text', { x: mid - 6, y: y + 15, 'text-anchor': 'end', fill: mut, 'font-size': 11 }, svg).textContent = 'not in top 10'; return; }
          const len = Math.abs(v) / col.max * half;
          el('rect', { x: v >= 0 ? mid : mid - len, y: y + 4, width: Math.max(1, len), height: rowH - 8, rx: 2, fill: v >= 0 ? yes : no }, svg);
          el('text', { x: v >= 0 ? mid + len + 4 : mid - len - 4, y: y + 15, 'text-anchor': v >= 0 ? 'start' : 'end', fill: mut, 'font-size': 11 }, svg).textContent = (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(3);
        });
      });
      rows.forEach((j, r) => { el('text', { x: lab - 8, y: top + r * rowH + 15, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = label(j, c.x); });
      const shapSum = data.shap_base + c.shap.reduce((a, b) => a + b, 0);
      q('[data-out="lime-note"]').textContent = `LIME's local model predicts ${pct(L.local_pred)} (the model says ${pct(c.xgb_p)}) and fits the model's scores near this customer with R² = ${L.score.toFixed(2)}.`;
      q('[data-out="shap-note"]').textContent = `SHAP starts from the average log-odds, ${data.shap_base.toFixed(2)}, and its values add up exactly to the model's log-odds: ${shapSum.toFixed(2)}, a score of ${pct(sig(shapSum))}.`;
    }

    // EBM: this customer's largest terms, then the shape function of the chosen feature
    function drawEbm() {
      const c = C[state.c], E = data.ebm, i = state.f, sh = E.shapes[i];
      const svg = q('[data-plot="ebm"]'); svg.innerHTML = '';
      const ink = cssVar('--ink'), mut = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), yes = cssVar('--class1'), no = cssVar('--class0'), hl = cssVar('--m-dtr');
      const W = 640, H = 300, p = { l: 52, r: 16, t: 26, b: 52 }; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const all = sh.lo.concat(sh.hi), lo = Math.min(...all, 0), hi = Math.max(...all, 0), padY = (hi - lo) * 0.08 || 0.1;
      const sy = v => p.t + (hi + padY - v) / (hi - lo + 2 * padY) * (H - p.t - p.b);
      const xv = c.x[i];
      el('text', { x: p.l, y: 14, fill: ink, 'font-size': 13, 'font-weight': 600 }, svg).textContent = `EBM term for ${F[i].name} (log-odds)`;
      const ticks = niceTicks(lo - padY, hi + padY, 4);
      ticks.forEach(t => { el('line', { x1: p.l, x2: W - p.r, y1: sy(t), y2: sy(t), stroke: t === 0 ? mut : gridC }, svg); el('text', { x: p.l - 6, y: sy(t) + 4, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = +t.toFixed(2); });
      let mine;
      if (F[i].type === 'cat') {
        const n = sh.x.length, bw = (W - p.l - p.r) / n;
        sh.x.forEach((code, k) => {
          const x = p.l + k * bw, v = sh.score[k], on = Math.round(xv) === code;
          el('rect', { x: x + bw * 0.15, y: Math.min(sy(0), sy(v)), width: bw * 0.7, height: Math.max(1, Math.abs(sy(v) - sy(0))), fill: on ? hl : (v >= 0 ? yes : no), opacity: on ? 1 : 0.6, rx: 2 }, svg);
          el('line', { x1: x + bw / 2, x2: x + bw / 2, y1: sy(sh.lo[k]), y2: sy(sh.hi[k]), stroke: ink, 'stroke-width': 1 }, svg);
          const tx = x + bw / 2, ty = H - p.b + 14;
          el('text', { x: tx, y: ty, 'text-anchor': n > 6 ? 'end' : 'middle', fill: on ? ink : mut, 'font-size': 11, 'font-weight': on ? 700 : 400, transform: n > 6 ? `rotate(-35 ${tx} ${ty})` : '' }, svg).textContent = F[i].categories[code];
          if (on) mine = v;
        });
      } else {
        const e = sh.x, rlo = real(i, e[0]), rhi = real(i, e[e.length - 1]);
        const sx = v => p.l + (real(i, v) - rlo) / ((rhi - rlo) || 1) * (W - p.l - p.r);
        let band = [], d = '';
        sh.score.forEach((v, k) => {
          band.push([sx(e[k]), sy(sh.hi[k])], [sx(e[k + 1]), sy(sh.hi[k])]);
          d += (k ? 'L' : 'M') + `${sx(e[k]).toFixed(1)},${sy(v).toFixed(1)}L${sx(e[k + 1]).toFixed(1)},${sy(v).toFixed(1)}`;
          if (xv >= e[k] && (xv < e[k + 1] || k === sh.score.length - 1)) mine = v;
        });
        const lower = sh.score.map((v, k) => [[sx(e[k + 1]), sy(sh.lo[k])], [sx(e[k]), sy(sh.lo[k])]]).reverse().flat();
        el('polygon', { points: band.concat(lower).map(pt => pt.map(n => n.toFixed(1)).join(',')).join(' '), fill: hl, opacity: 0.15 }, svg);
        el('path', { d, fill: 'none', stroke: hl, 'stroke-width': 2.5 }, svg);
        niceTicks(rlo, rhi, 6).forEach(t => { const x = sx((t - F[i].min) / (F[i].max - F[i].min)); el('text', { x, y: H - p.b + 16, 'text-anchor': 'middle', fill: mut, 'font-size': 12 }, svg).textContent = +t.toPrecision(4); });
        el('text', { x: W - p.r, y: H - p.b + 34, 'text-anchor': 'end', fill: mut, 'font-size': 12 }, svg).textContent = F[i].name;
        const cx = sx(Math.min(Math.max(xv, e[0]), e[e.length - 1]));
        el('line', { x1: cx, x2: cx, y1: p.t, y2: H - p.b, stroke: ink, 'stroke-dasharray': '4 3' }, svg);
        el('circle', { cx, cy: sy(mine), r: 6, fill: hl, stroke: ink, 'stroke-width': 2 }, svg);
      }
      el('text', { x: W - p.r, y: 14, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = `this customer: ${fmtVal(i, xv)}, term ${mine >= 0 ? '+' : '−'}${Math.abs(mine).toFixed(3)}`;
      // this customer's largest EBM terms
      const t = c.ebm_terms.map((v, k) => [v, k]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 4);
      const total = E.intercept + c.ebm_terms.reduce((a, b) => a + b, 0);
      q('[data-out="ebm-note"]').textContent = `EBM's score for this customer is ${pct(c.ebm_p)}: intercept ${E.intercept.toFixed(2)} plus ${c.ebm_terms.length} terms gives log-odds ${total.toFixed(2)}. Largest terms: ${t.map(([v, k]) => `${E.term_names[k]} ${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`).join(', ')}.`;
    }

    function niceTicks(lo, hi, n) {
      const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
      const s = [1, 2, 2.5, 5, 10].map(m => m * mag).find(x => x >= step0) || step0;
      const out = []; for (let t = Math.ceil(lo / s) * s; t <= hi + 1e-12; t += s) out.push(+t.toFixed(10));
      return out;
    }

    function draw() {
      const c = C[state.c];
      q('[data-out="score"]').textContent = pct(c.xgb_p);
      q('[data-out="row"]').textContent = c.row;
      q('[data-out="actual"]').textContent = c.y ? 'yes' : 'no';
      q('[data-out="verdict"]').textContent = c.xgb_p >= 0.5 ? 'yes' : 'no';
      q('[data-out="pos"]').textContent = `${order.indexOf(state.c) + 1} of ${C.length}`;
      summary(); drawStrip(); drawCompare(); drawEbm();
    }
    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

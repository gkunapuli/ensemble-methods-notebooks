// SVG drawing helpers shared by the interactive demos.
// Colors come from CSS variables on the page (see site.css), read at draw time so light/dark mode is respected.
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function cssVar(name, node) { return getComputedStyle(node || document.documentElement).getPropertyValue(name).trim(); }
  function hexToRgb(h) { h = h.replace('#', ''); if (h.length === 3) h = h.split('').map(c => c + c).join(''); const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
  function mix(a, b, t) { const A = hexToRgb(a), B = hexToRgb(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(',')})`; }

  // Reset an <svg> and give it a viewBox. Returns the svg.
  function canvas(svg, W, H) { svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`); return svg; }

  // Decision-boundary map for a 2D classifier.
  // f(x) -> probability of class 1. opts: { W, H, xr: [min,max], yr: [min,max], res, smooth (default true; false shows hard cells), X, y, highlight: [indices], sizes: [radius per point] }
  function boundary(svg, f, opts) {
    const W = opts.W || 520, H = opts.H || 420, res = opts.res || 60, [x0, x1] = opts.xr || [-2, 2], [y0, y1] = opts.yr || [-2, 2];
    canvas(svg, W, H);
    const c0 = cssVar('--class0'), c1 = cssVar('--class1'), bg = cssVar('--wash');
    const sx = x => (x - x0) / (x1 - x0) * W, sy = y => H - (y - y0) / (y1 - y0) * H;
    // The shaded map is painted on an offscreen canvas (one pixel per grid cell) and placed as a
    // single scaled <image>, so redrawing it every animation frame stays cheap.
    if (f) {
      const cv = document.createElement('canvas'); cv.width = res; cv.height = res;
      const ctx = cv.getContext('2d');
      for (let i = 0; i < res; i++) for (let j = 0; j < res; j++) {
        const x = x0 + (i + 0.5) / res * (x1 - x0), y = y0 + (j + 0.5) / res * (y1 - y0), p = f([x, y]);
        const t = Math.max(0, Math.min(1, p)), strength = Math.abs(t - 0.5) * 2;
        ctx.fillStyle = mix(bg, t >= 0.5 ? c1 : c0, 0.15 + 0.45 * strength);
        ctx.fillRect(i, res - 1 - j, 1, 1);
      }
      el('image', { href: cv.toDataURL(), x: 0, y: 0, width: W, height: H, preserveAspectRatio: 'none', style: opts.smooth === false ? 'image-rendering:pixelated' : '' }, svg);
    }
    if (opts.X) opts.X.forEach((x, i) => {
      const r = opts.sizes ? opts.sizes[i] : 4.5, hl = opts.highlight && opts.highlight.includes(i);
      el('circle', { cx: sx(x[0]).toFixed(1), cy: sy(x[1]).toFixed(1), r: r.toFixed(2), fill: opts.y[i] ? c1 : c0, stroke: hl ? cssVar('--ink') : cssVar('--bg'), 'stroke-width': hl ? 2.5 : 1 }, svg);
    });
    return { sx, sy };
  }

  // Line chart. series: [{ values, color, name, dashed, marker: 'circle'|'square' }]; opts: { W, H, labels, yr, current, yfmt, xTitle }
  function lineChart(svg, series, opts = {}) {
    const W = opts.W || 640, H = opts.H || 240, pad = { l: 44, r: 16, t: 14, b: 30 };
    canvas(svg, W, H);
    const ink = cssVar('--plot-ink'), grid = cssVar('--plot-grid');
    const n = Math.max(...series.map(s => s.values.length));
    const all = series.flatMap(s => s.values.filter(v => Number.isFinite(v)));
    let [lo, hi] = opts.yr || [Math.min(...all), Math.max(...all)];
    if (hi === lo) { hi += 1; lo -= 1; }
    const cx = i => pad.l + (n === 1 ? 0 : i * (W - pad.l - pad.r) / (n - 1)), cy = v => pad.t + (hi - v) / (hi - lo) * (H - pad.t - pad.b);
    const fmt = opts.yfmt || (v => +v.toPrecision(2));
    [lo, (lo + hi) / 2, hi].forEach(t => {
      el('line', { x1: pad.l, x2: W - pad.r, y1: cy(t), y2: cy(t), stroke: grid }, svg);
      el('text', { x: pad.l - 6, y: cy(t) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = fmt(t);
    });
    if (opts.current != null) el('line', { x1: cx(opts.current), x2: cx(opts.current), y1: pad.t, y2: H - pad.b, stroke: ink, 'stroke-dasharray': '3 4' }, svg);
    series.forEach(s => {
      const pts = s.values.map((v, i) => [i, v]).filter(p => Number.isFinite(p[1]));
      el('polyline', { points: pts.map(([i, v]) => `${cx(i)},${cy(v)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2.5, 'stroke-dasharray': s.dashed ? '6 5' : 'none' }, svg);
      if (s.marker) pts.forEach(([i, v]) => {
        const big = opts.current === i, r = big ? 6 : 3.5;
        if (s.marker === 'square') el('rect', { x: cx(i) - r, y: cy(v) - r, width: 2 * r, height: 2 * r, fill: s.color }, svg);
        else el('circle', { cx: cx(i), cy: cy(v), r, fill: s.color }, svg);
      });
    });
    if (opts.labels) {
      const every = Math.ceil(opts.labels.length / 12);
      opts.labels.forEach((l, i) => { if (i % every === 0) el('text', { x: cx(i), y: H - 8, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = l; });
    }
    return { cx, cy };
  }

  // Horizontal bar chart. items: [{ label, value, color }]; opts: { W, rowH, max }
  function barChart(svg, items, opts = {}) {
    const W = opts.W || 520, rowH = opts.rowH || 26, labelW = opts.labelW || 160, H = items.length * rowH + 8;
    canvas(svg, W, H);
    const ink = cssVar('--plot-ink'), max = opts.max || Math.max(...items.map(d => Math.abs(d.value))) || 1;
    const zero = opts.signed ? labelW + (W - labelW - 50) / 2 : labelW, span = opts.signed ? (W - labelW - 50) / 2 : W - labelW - 50;
    items.forEach((d, i) => {
      const y = 4 + i * rowH, len = Math.abs(d.value) / max * span;
      el('text', { x: labelW - 8, y: y + rowH * 0.65, 'text-anchor': 'end', fill: ink, 'font-size': 13 }, svg).textContent = d.label;
      el('rect', { x: d.value >= 0 ? zero : zero - len, y: y + 4, width: Math.max(1, len), height: rowH - 10, fill: d.color || cssVar('--ensemble'), rx: 3 }, svg);
      el('text', { x: (d.value >= 0 ? zero + len : zero - len) + (d.value >= 0 ? 6 : -6), y: y + rowH * 0.65, 'text-anchor': d.value >= 0 ? 'start' : 'end', fill: ink, 'font-size': 12 }, svg).textContent = (opts.fmt || (v => +v.toPrecision(3)))(d.value);
    });
    return svg;
  }

  window.EMPlot = { el, cssVar, mix, canvas, boundary, lineChart, barChart };
})();

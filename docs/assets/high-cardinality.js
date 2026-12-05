// High-cardinality string categories demo (Section 8.4).
// Precomputed data (docs/data/ch8_4.json, built by tools/demo_data/ch8_4.py): the 385 job titles of the
// employee salaries data, their nearest neighbours under skrub's SimilarityEncoder, MinHashEncoder and
// GapEncoder, a 2D t-SNE map per encoder, and the test R^2 stored in the notebook.
(function () {
  'use strict';
  const { el, cssVar, canvas, barChart } = window.EMPlot;
  const ENC = {
    similarity: { name: 'Similarity', long: 'SimilarityEncoder', color: '--m-gpr', what: 'n-gram similarity' },
    minhash: { name: 'Min-hash', long: 'MinHashEncoder', color: '--m-knn', what: 'share of equal hash values' },
    gap: { name: 'Gap', long: 'GapEncoder', color: '--m-krr', what: 'cosine similarity of topic activations' },
  };

  window.initHighCardinality = function (root, data) {
    const q = s => root.querySelector(s);
    const T = data.titles;
    const state = { enc: 'similarity', title: T.indexOf('Librarian I') };

    const sel = q('[data-role="title"]');
    T.map((t, i) => i).sort((a, b) => data.count[b] - data.count[a] || T[a].localeCompare(T[b])).forEach(i => {
      const o = document.createElement('option'); o.value = i; o.textContent = `${T[i]} (${data.count[i]})`; sel.appendChild(o);
    });
    sel.value = state.title;
    sel.addEventListener('change', () => { state.title = +sel.value; draw(); });

    function setEnc(e) { if (state.enc === e) return; state.enc = e; draw(); }
    root.querySelectorAll('[data-enc]').forEach(b => b.addEventListener('click', () => setEnc(b.dataset.enc)));
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(entries => {
        entries.forEach(en => { if (en.isIntersecting && en.target.dataset.step) setEnc(en.target.dataset.step); });
      }, { rootMargin: '-35% 0px -55% 0px' });
      root.querySelectorAll('[data-step]').forEach(s => io.observe(s));
    }

    function drawMap() {
      const e = state.enc, pts = data.map[e], c = cssVar(ENC[e].color), faint = cssVar('--plot-points'), ink = cssVar('--ink'), bg = cssVar('--wash');
      const W = 640, H = 400, pad = 16;
      const svg = canvas(q('[data-plot="map"]'), W, H);
      const sx = v => pad + v * (W - 2 * pad), sy = v => pad + v * (H - 2 * pad);
      const nb = data.neighbors[e][state.title], me = pts[state.title];
      pts.forEach((p, i) => {
        const r = 2 + Math.sqrt(data.count[i]) * 0.35;
        const dot = el('circle', { cx: sx(p[0]).toFixed(1), cy: sy(p[1]).toFixed(1), r: r.toFixed(1), fill: faint, opacity: 0.55, style: 'cursor:pointer' }, svg);
        el('title', {}, dot).textContent = `${T[i]} (${data.count[i]} employees)`;
        dot.addEventListener('click', () => { state.title = i; sel.value = i; draw(); });
      });
      nb.forEach(j => el('line', { x1: sx(me[0]), y1: sy(me[1]), x2: sx(pts[j][0]), y2: sy(pts[j][1]), stroke: c, 'stroke-width': 1.5, opacity: 0.8 }, svg));
      nb.forEach(j => el('circle', { cx: sx(pts[j][0]), cy: sy(pts[j][1]), r: 5.5, fill: c, stroke: bg, 'stroke-width': 1.5 }, svg));
      el('circle', { cx: sx(me[0]), cy: sy(me[1]), r: 8, fill: ink, stroke: bg, 'stroke-width': 2 }, svg);
      const right = me[0] > 0.6;
      const lab = el('text', { x: sx(me[0]) + (right ? -12 : 12), y: sy(me[1]) - 10, 'text-anchor': right ? 'end' : 'start', fill: ink, 'font-size': 16, 'font-weight': 600, 'paint-order': 'stroke', stroke: bg, 'stroke-width': 4 }, svg);
      lab.textContent = T[state.title];
    }

    function drawNeighbors() {
      const e = state.enc, nb = data.neighbors[e][state.title], s = data.neighbor_sim[e][state.title];
      const items = nb.map((j, k) => ({ label: T[j].length > 34 ? T[j].slice(0, 33) + '…' : T[j], value: s[k], color: cssVar(ENC[e].color) }));
      barChart(q('[data-plot="neighbors"]'), items, { W: 640, rowH: 28, labelW: 300, max: 1, fmt: v => v.toFixed(2) });
      q('[data-out="h-nb"]').textContent = `8 nearest titles to "${T[state.title]}" (${ENC[e].what})`;
      const topics = q('[data-out="topics"]');
      if (e === 'gap') {
        topics.hidden = false;
        topics.innerHTML = 'Strongest Gap topics for this title, each named by its top 3 n-gram words: ' + data.gap_topics[state.title].map(t => `<strong>${t}</strong>`).join(' · ');
      } else topics.hidden = true;
    }

    function draw() {
      const e = state.enc;
      root.querySelectorAll('[data-enc]').forEach(b => b.setAttribute('aria-pressed', b.dataset.enc === e));
      q('[data-out="big"]').textContent = data.notebook_r2[e].toFixed(3);
      q('[data-out="bigtext"]').innerHTML = `test R² of the notebook's XGBoost model<br>with job titles encoded by ${ENC[e].long}`;
      q('[data-out="h-map"]').textContent = `All ${T.length} job titles, placed so that titles the ${ENC[e].name.toLowerCase()} encoder finds similar sit close. Dot size: employees. Click a dot to pick it.`;
      drawMap(); drawNeighbors();
    }
    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

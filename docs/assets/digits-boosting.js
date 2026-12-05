// Handwritten digits with AdaBoost (Section 4.4). Precomputed by tools/demo_data/ch4_4.py:
// a t-SNE embedding of the digits, AdaBoost with depth-2 trees for three learning rates,
// staged predictions at several numbers of rounds, and the notebook's grid search scores.
(function () {
  'use strict';
  const { el, mix } = window.EMPlot;

  window.initDigitsBoosting = function (root) {
    const q = s => root.querySelector(s);
    const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
    const state = { rate: '0.8', snap: 9, mistake: -1 };
    let D = null;

    EMData.load('ch4_4').then(data => {
      D = data;
      D.isTest = D.test.split('').map(Number);
      D.label = D.y.split('').map(Number);
      D.testIdx = D.isTest.map((v, i) => (v ? i : -1)).filter(i => i >= 0);
      buildTable();
      draw();
    }).catch(err => { q('[data-out="err"]').textContent = '!'; const st = q('[data-out="status"]'); st.hidden = false; st.textContent = err.message; });

    root.querySelectorAll('[data-rate]').forEach(b => b.addEventListener('click', () => {
      state.rate = b.dataset.rate; state.mistake = -1;
      root.querySelectorAll('[data-rate]').forEach(x => x.setAttribute('aria-pressed', x === b));
      draw();
    }));
    const slider = q('[data-role="rounds"]');
    slider.addEventListener('input', () => { state.snap = +slider.value; state.mistake = -1; draw(); });
    q('[data-role="mistake"]').addEventListener('click', () => {
      const m = mistakes(); if (!m.length) return;
      state.mistake = (state.mistake + 1) % m.length; draw();
    });
    window.addEventListener('em-themechange', () => { if (D) draw(); });

    const rounds = () => D.snapshots[state.snap];
    const snap = () => D.runs[state.rate].snapshots[String(rounds())];
    function mistakes() {
      const p = snap().points;
      return D.testIdx.filter(i => +p[i] !== D.label[i]);
    }

    function buildTable() {
      const t = q('[data-role="cv"]');
      let html = '<thead><tr><th scope="col">Rate</th>' + D.nEstimators.map(n => `<th scope="col">${n}</th>`).join('') + '</tr></thead><tbody>';
      D.rates.forEach(r => {
        html += `<tr><th scope="row">${r.toFixed(1)}</th>` + D.nEstimators.map(n => {
          const v = D.cv[`${r.toFixed(1)}_${n}`], best = D.best.learning_rate === r && D.best.n_estimators === n;
          return `<td${best ? ' class="best"' : ''}>${v.toFixed(3)}</td>`;
        }).join('') + '</tr>';
      });
      t.innerHTML = html + '</tbody>';
    }

    function draw() {
      if (!D) return;
      const colors = Array.from({ length: 10 }, (_, k) => cssVar('--digit' + k));
      const wash = cssVar('--wash'), ink = cssVar('--ink'), bg = cssVar('--bg');
      const s = snap(), pred = s.points, G = D.grid;
      const W = 600, H = 480, pad = 12, sx = x => pad + x * (W - 2 * pad), sy = y => H - pad - y * (H - 2 * pad);

      // decision regions, one canvas pixel per grid cell
      const svg = q('[data-plot="map"]'); svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const cv = document.createElement('canvas'); cv.width = G; cv.height = G;
      const ctx = cv.getContext('2d');
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
        ctx.fillStyle = mix(wash, colors[+s.grid[j * G + i]], 0.32);
        ctx.fillRect(i, G - 1 - j, 1, 1);
      }
      // the grid covers [0, 1] in both directions; place it on the same scale as the points
      el('image', { href: cv.toDataURL(), x: sx(0), y: sy(1), width: sx(1) - sx(0), height: sy(0) - sy(1), preserveAspectRatio: 'none', style: 'image-rendering:pixelated' }, svg);
      // training digits as small dots, colored by prediction
      D.X.forEach((x, i) => { if (!D.isTest[i]) el('circle', { cx: sx(x[0]).toFixed(1), cy: sy(x[1]).toFixed(1), r: 1.7, fill: colors[+pred[i]], opacity: 0.7 }, svg); });
      // test digits drawn as their true label, colored by the predicted label; mistakes get a ring
      const wrong = mistakes(), focus = state.mistake >= 0 ? wrong[state.mistake] : -1;
      D.testIdx.forEach(i => {
        const x = sx(D.X[i][0]), y = sy(D.X[i][1]);
        if (+pred[i] !== D.label[i]) el('circle', { cx: x.toFixed(1), cy: (y - 4.5).toFixed(1), r: i === focus ? 14 : 9, fill: bg, stroke: ink, 'stroke-width': i === focus ? 3 : 1.5 }, svg);
        el('text', { x: x.toFixed(1), y: y.toFixed(1), 'text-anchor': 'middle', 'font-size': 13, 'font-weight': 700, fill: colors[+pred[i]], 'font-family': 'Bricolage Grotesque, sans-serif' }, svg).textContent = D.label[i];
      });

      // error by rounds for each learning rate
      const rateColors = { '0.6': cssVar('--m-krr'), '0.8': cssVar('--m-mlp'), '1.0': cssVar('--m-dtr') };
      // custom chart: rounds on a log scale so the first rounds get room; error clipped at 30%
      const run = D.runs[state.rate], es = q('[data-plot="error"]');
      const CW = 640, CH = 240, P = { l: 44, r: 14, t: 12, b: 30 }, YMAX = 0.3;
      es.innerHTML = ''; es.setAttribute('viewBox', `0 0 ${CW} ${CH}`);
      const ex = k => P.l + Math.log(k) / Math.log(500) * (CW - P.l - P.r);
      const ey = v => P.t + (1 - Math.min(v, YMAX) / YMAX) * (CH - P.t - P.b);
      const plotInk = cssVar('--plot-ink'), grid = cssVar('--plot-grid');
      [0, 0.1, 0.2, 0.3].forEach(v => {
        el('line', { x1: P.l, x2: CW - P.r, y1: ey(v), y2: ey(v), stroke: grid }, es);
        el('text', { x: P.l - 6, y: ey(v) + 4, 'text-anchor': 'end', fill: plotInk, 'font-size': 12 }, es).textContent = (v === YMAX ? '≥' : '') + (100 * v).toFixed(0) + '%';
      });
      D.snapshots.forEach(k => { el('text', { x: ex(k), y: CH - 8, 'text-anchor': 'middle', fill: plotInk, 'font-size': 12 }, es).textContent = k; });
      el('line', { x1: ex(rounds()), x2: ex(rounds()), y1: P.t, y2: CH - P.b, stroke: plotInk, 'stroke-dasharray': '3 4' }, es);
      const path = vals => vals.map((v, i) => `${ex(i + 1).toFixed(1)},${ey(v).toFixed(1)}`).join(' ');
      el('polyline', { points: path(run.trainErr), fill: 'none', stroke: rateColors[state.rate], 'stroke-width': 2, 'stroke-dasharray': '6 5' }, es);
      D.rates.forEach(r => { const k = r.toFixed(1); el('polyline', { points: path(D.runs[k].testErr), fill: 'none', stroke: rateColors[k], 'stroke-width': k === state.rate ? 3 : 1.5, opacity: k === state.rate ? 1 : 0.7 }, es); });
      el('circle', { cx: ex(rounds()), cy: ey(run.testErr[rounds() - 1]), r: 6, fill: rateColors[state.rate], stroke: bg, 'stroke-width': 2 }, es);

      const err = run.testErr[rounds() - 1];
      q('[data-out="err"]').textContent = (100 * err).toFixed(1) + '%';
      q('[data-out="err2"]').textContent = (100 * err).toFixed(1) + '%';
      q('[data-out="rounds"]').textContent = rounds();
      q('[data-out="rounds2"]').textContent = rounds();
      q('[data-out="rate"]').textContent = state.rate;
      q('[data-out="trnerr"]').textContent = (100 * run.trainErr[rounds() - 1]).toFixed(1) + '%';
      slider.setAttribute('aria-valuetext', rounds() + ' rounds');

      // the selected mistake as its 8 x 8 image
      const img = q('[data-plot="digit"]'); img.innerHTML = ''; img.setAttribute('viewBox', '0 0 80 80');
      const info = q('[data-out="mistake"]');
      if (focus >= 0) {
        const px = D.images[String(focus)];
        for (let k = 0; k < 64; k++) el('rect', { x: (k % 8) * 10, y: Math.floor(k / 8) * 10, width: 10, height: 10, fill: mix(bg, ink, parseInt(px[k], 17) / 16) }, img);
        info.textContent = `Mistake ${state.mistake + 1} of ${wrong.length}: ${D.label[focus] === 8 ? "an" : "a"} ${D.label[focus]} predicted as ${pred[focus]}.`;
      } else {
        el('rect', { x: 0, y: 0, width: 80, height: 80, fill: wash }, img);
        info.textContent = wrong.length ? `${wrong.length} test digits are wrong at this setting.` : 'No test digits are wrong at this setting.';
      }
    }
  };
})();

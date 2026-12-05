// Sentiment analysis case study (Section 3.4), from precomputed results (docs/data/ch3_4.json,
// built by tools/demo_data/ch3_4.py). The reader picks a test review and sees each level-1 model's
// score and the blended prediction, plus the notebook's error summary.
(function () {
  'use strict';
  const { el } = window.EMPlot;
  const NAMES = { rf: 'Random forest', xt: 'Extra trees', lr: 'Logistic regression', bnb: 'Bernoulli naive Bayes', svm: 'Linear SVM (SGD)', blend: 'Blending with a neural network' };
  const COLORS = { rf: '--m-gpr', xt: '--m-krr', lr: '--m-poly', bnb: '--m-mlp', svm: '--m-knn', blend: '--ensemble' };

  window.initSentimentAnalysis = function (root) {
    const q = s => root.querySelector(s);
    const css = name => getComputedStyle(root).getPropertyValue(name).trim();
    let D = null, pick = 0;

    function label(v) { return v ? 'positive' : 'negative'; }

    function drawReview() {
      const r = D.reviews[pick];
      root.querySelectorAll('[data-review]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.review === pick));
      q('[data-out="stars"]').textContent = `${r.stars} of 10 stars, so the true label is ${label(r.label)}.`;
      q('[data-out="words"]').innerHTML = r.words.map(w => `<span class="word">${w}</span>`).join('');
      q('[data-out="note"]').textContent = r.note;
      const rows = q('[data-role="scores"]');
      if (!rows.children.length) {
        D.models.concat(['blend']).forEach(m => {
          const row = document.createElement('div'); row.className = 'srow' + (m === 'blend' ? ' blend' : ''); row.dataset.m = m;
          row.innerHTML = `<span class="sname"><span class="dot"></span>${NAMES[m]}</span><span class="track"><span class="fill"></span><span class="mid"></span></span><span class="sval"></span><span class="verdict"></span>`;
          rows.appendChild(row);
        });
      }
      D.models.concat(['blend']).forEach(m => {
        const row = rows.querySelector(`[data-m="${m}"]`);
        row.style.setProperty('--c', css(COLORS[m]));
        let pred, lean, text;
        if (m === 'blend') { pred = r.stack_pred; lean = r.stack - 0.5; text = `P = ${r.stack.toFixed(2)}`; }
        else if (m === 'svm') { pred = r.pred[m]; lean = Math.max(-0.5, Math.min(0.5, r.score[m] / 2)); text = `margin ${r.score[m].toFixed(2)}`; }
        else { pred = r.pred[m]; lean = r.score[m] - 0.5; text = `P = ${r.score[m].toFixed(3)}`; }
        const fill = row.querySelector('.fill');
        fill.style.left = (50 + Math.min(0, lean) * 100) + '%';
        fill.style.width = Math.abs(lean) * 100 + '%';
        fill.style.background = css(pred ? '--class1' : '--class0');
        row.querySelector('.sval').textContent = text;
        const ok = pred === r.label;
        row.querySelector('.verdict').innerHTML = `${label(pred)} <span class="${ok ? 'ok' : 'bad'}">${ok ? 'right' : 'wrong'}</span>`;
      });
    }

    function drawSummary() {
      const svg = q('[data-plot="errors"]'), ids = D.models.concat(['blend']);
      const W = 560, rowH = 40, labW = 200, H = ids.length * rowH + 26, max = 35, bw = W - labW - 60;
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const ink = css('--plot-ink'), grid = css('--plot-grid');
      [0, 10, 20, 30].forEach(t => {
        const x = labW + t / max * bw;
        el('line', { x1: x, x2: x, y1: 0, y2: H - 20, stroke: grid }, svg);
        el('text', { x, y: H - 6, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = t + '%';
      });
      ids.forEach((m, k) => {
        const y = k * rowH + 4;
        el('text', { x: labW - 8, y: y + rowH / 2 + 2, 'text-anchor': 'end', fill: css('--ink'), 'font-size': 13, 'font-weight': m === 'blend' ? 700 : 400 }, svg).textContent = m === 'blend' ? 'Blending' : NAMES[m];
        [['train_error', '--m-gpr', 0], ['test_error', '--m-dtr', 1]].forEach(([key, col, o]) => {
          const v = D[key][m], w = Math.max(1, v / max * bw), yy = y + 4 + o * 15;
          el('rect', { x: labW, y: yy, width: w, height: 12, fill: css(col), rx: 2 }, svg);
          el('text', { x: labW + w + 5, y: yy + 10, fill: ink, 'font-size': 11 }, svg).textContent = v.toFixed(1) + '%';
        });
      });
      const pct = v => v.toFixed(1) + '%';
      q('[data-out="blend-test"]').textContent = pct(D.test_error.blend);
      q('[data-out="lr-test"]').textContent = pct(D.test_error.lr);
      q('[data-out="maj"]').textContent = pct(100 * (1 - D.majority_test_accuracy));
      q('[data-out="agree"]').textContent = Math.round(100 * D.all_agree) + '%';
    }

    EMData.load('ch3_4').then(d => {
      D = d;
      const box = q('[data-role="reviews"]');
      d.reviews.forEach((r, k) => {
        const b = document.createElement('button'); b.type = 'button'; b.dataset.review = k;
        b.setAttribute('aria-pressed', k === 0);
        b.textContent = `${r.stars}/10 · ${r.words.slice(0, 2).join(', ')}`;
        b.setAttribute('aria-label', `Review rated ${r.stars} of 10, with the words ${r.words.slice(0, 3).join(', ')}`);
        b.addEventListener('click', () => { pick = k; drawReview(); });
        box.appendChild(b);
      });
      drawReview(); drawSummary();
    }).catch(err => { q('[data-out="note"]').textContent = err.message; });

    window.addEventListener('em-themechange', () => { if (D) { drawReview(); drawSummary(); } });
  };
})();

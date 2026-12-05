// Categorical encoding demo (Sections 8.1 and 8.2).
// A small table of loan applicants: one categorical column (city) and a yes/no target (approved).
// Five encoders run live in the browser: one-hot, ordinal, greedy target encoding, leave-one-out
// target encoding and CatBoost's ordered target statistics. The formulas follow category_encoders
// (OneHotEncoder, OrdinalEncoder, MEstimateEncoder, LeaveOneOutEncoder, CatBoostEncoder) and CatBoost.
(function () {
  'use strict';

  // ---------- encoders (pure functions, also run under Node for checking) ----------
  // train, test: arrays of { city, y }. Returns { cats, train: [...], test: [...] }.
  function categories(train) { const c = []; train.forEach(r => { if (!c.includes(r.city)) c.push(r.city); }); return c; }
  function stats(train) {
    const s = {};
    train.forEach(r => { s[r.city] = s[r.city] || { n: 0, sum: 0 }; s[r.city].n++; s[r.city].sum += r.y; });
    return s;
  }
  const meanY = rows => rows.reduce((a, r) => a + r.y, 0) / rows.length;

  const ENCODERS = {
    // category_encoders.OneHotEncoder: one column per category, in order of first appearance; unseen -> all zeros
    onehot(train, test) {
      const cats = categories(train), vec = r => cats.map(c => (c === r.city ? 1 : 0));
      return { cats, train: train.map(vec), test: test.map(vec) };
    },
    // category_encoders.OrdinalEncoder: 1, 2, 3, ... in order of first appearance; unseen -> -1
    ordinal(train, test) {
      const cats = categories(train), code = r => (cats.includes(r.city) ? cats.indexOf(r.city) + 1 : -1);
      return { cats, train: train.map(code), test: test.map(code) };
    },
    // Greedy target encoding with the book's smoothing: (sum of targets + a * p) / (count + a),
    // p = mean target of the training rows (category_encoders.MEstimateEncoder with m = a); unseen -> p
    greedy(train, test, o) {
      const s = stats(train), p = meanY(train), a = o.a;
      const enc = r => (s[r.city] ? (s[r.city].sum + a * p) / (s[r.city].n + a) : p);
      return { cats: categories(train), p, train: train.map(enc), test: test.map(enc) };
    },
    // category_encoders.LeaveOneOutEncoder (no noise): training rows leave their own target out;
    // new rows get the category mean; a category seen once gets p
    loo(train, test) {
      const s = stats(train), p = meanY(train);
      return {
        cats: categories(train), p,
        train: train.map(r => (s[r.city].n > 1 ? (s[r.city].sum - r.y) / (s[r.city].n - 1) : p)),
        test: test.map(r => (s[r.city] && s[r.city].n > 1 ? s[r.city].sum / s[r.city].n : p)),
      };
    },
    // CatBoost ordered target statistics: visit training rows in a random order; each row uses only the rows
    // of its category visited before it: (sum of earlier targets + prior) / (count of earlier rows + 1).
    // New rows use all training rows of their category. With prior = p this is category_encoders.CatBoostEncoder.
    ordered(train, test, o) {
      const p = meanY(train), prior = o.prior === 'mean' ? p : o.prior;
      const seen = {}, out = new Array(train.length), hist = new Array(train.length);
      o.perm.forEach(i => {
        const r = train[i], h = seen[r.city] || { n: 0, sum: 0, rows: [] };
        out[i] = (h.sum + prior) / (h.n + 1); hist[i] = h.rows.slice();
        seen[r.city] = { n: h.n + 1, sum: h.sum + r.y, rows: h.rows.concat([i]) };
      });
      const s = stats(train);
      const enc = r => (s[r.city] ? (s[r.city].sum + prior) / (s[r.city].n + 1) : prior);
      return { cats: categories(train), p, prior, hist, train: out, test: test.map(enc) };
    },
  };

  // How far each training row's own encoded value moves when its own label is flipped.
  function ownLabelShift(name, train, test, o) {
    if (name === 'onehot' || name === 'ordinal') return train.map(() => 0);
    const base = ENCODERS[name](train, test, o).train;
    return train.map((r, i) => {
      const t2 = train.map((q, j) => (j === i ? { city: q.city, y: 1 - q.y } : q));
      return Math.abs(ENCODERS[name](t2, test, o).train[i] - base[i]);
    });
  }

  // Seeded random permutation (Fisher-Yates with mulberry32)
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function permutation(n, seed) {
    const rng = mulberry32(seed), p = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
    return p;
  }

  const CITIES = ['Austin', 'Boston', 'Chicago', 'Denver', 'Eugene', 'Fresno'];
  const TRAIN = [['Austin', 1], ['Boston', 0], ['Chicago', 1], ['Austin', 1], ['Denver', 0], ['Boston', 1], ['Austin', 0],
    ['Eugene', 1], ['Denver', 0], ['Chicago', 0], ['Boston', 0], ['Austin', 1], ['Denver', 0]].map(([city, y]) => ({ city, y }));
  const TEST = [['Austin', 1], ['Boston', 0], ['Chicago', 1], ['Denver', 0], ['Eugene', 0]].map(([city, y]) => ({ city, y }));
  const PERM_SEED = 8;

  const api = { ENCODERS, ownLabelShift, permutation, TRAIN, TEST, PERM_SEED };
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; return; }
  window.EMCategorical = api;

  // ---------- the demo ----------
  window.initCategoricalEncoding = function (root) {
    const q = s => root.querySelector(s);
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const NAMES = { onehot: 'One-hot', ordinal: 'Ordinal', greedy: 'Greedy target', loo: 'Leave-one-out', ordered: 'Ordered (CatBoost)' };
    const state = {
      enc: 'onehot', a: 0, prior: 0.5, seed: PERM_SEED,
      train: TRAIN.map(r => ({ ...r })), test: TEST.map(r => ({ ...r })),
      playing: false, playPos: -1,
    };
    let perm = permutation(state.train.length, state.seed), prev = null, timer = null;
    const opts = () => ({ a: state.a, prior: state.prior, perm });

    const tbody = q('[data-role="rows"]');

    function setEnc(e) {
      if (state.enc === e) return;
      stopPlay(); state.enc = e; prev = null; render();
    }
    root.querySelectorAll('[data-enc]').forEach(b => b.addEventListener('click', () => setEnc(b.dataset.enc)));

    q('[data-role="a"]').addEventListener('input', e => { state.a = +e.target.value; q('[data-out="a"]').textContent = state.a; if (state.enc !== 'greedy') setEnc('greedy'); else render(); });
    root.querySelectorAll('[data-prior]').forEach(b => b.addEventListener('click', () => {
      state.prior = b.dataset.prior === 'mean' ? 'mean' : +b.dataset.prior;
      root.querySelectorAll('[data-prior]').forEach(x => x.setAttribute('aria-pressed', x === b));
      if (state.enc !== 'ordered') setEnc('ordered'); else render();
    }));
    q('[data-role="shuffle"]').addEventListener('click', () => {
      stopPlay(); state.seed += 1; perm = permutation(state.train.length, state.seed);
      if (state.enc !== 'ordered') setEnc('ordered'); else render();
    });
    q('[data-role="play"]').addEventListener('click', () => { if (state.playing) stopPlay(); else startPlay(); });
    q('[data-role="reset"]').addEventListener('click', () => {
      stopPlay(); state.train = TRAIN.map(r => ({ ...r })); state.test = TEST.map(r => ({ ...r })); render();
    });

    function startPlay() {
      if (state.enc !== 'ordered') { state.enc = 'ordered'; prev = null; }
      state.playing = true; state.playPos = 0; render();
      const tick = () => {
        state.playPos += 1;
        if (state.playPos >= perm.length) { stopPlay(); return; }
        render(); timer = setTimeout(tick, reduceMotion ? 1600 : 900);
      };
      timer = setTimeout(tick, reduceMotion ? 1600 : 900);
    }
    function stopPlay() {
      if (timer) clearTimeout(timer); timer = null;
      const was = state.playing; state.playing = false; state.playPos = -1;
      if (was) render();
    }

    function rowControls(tr, r, isTest, idx) {
      const tdC = document.createElement('td');
      const sel = document.createElement('select');
      sel.setAttribute('aria-label', (isTest ? 'New applicant ' : 'Applicant ') + (idx + 1) + ' city');
      CITIES.forEach(c => { const o = document.createElement('option'); o.value = c; o.textContent = c; if (c === r.city) o.selected = true; sel.appendChild(o); });
      sel.addEventListener('change', () => { r.city = sel.value; stopPlay(); render(); });
      tdC.appendChild(sel); tr.appendChild(tdC);
      const tdY = document.createElement('td');
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'yn ' + (r.y ? 'yes' : 'no'); b.textContent = r.y ? 'Yes' : 'No';
      b.setAttribute('aria-label', (isTest ? 'New applicant ' : 'Applicant ') + (idx + 1) + ' approved: ' + (r.y ? 'yes' : 'no') + '. Press to flip.');
      b.addEventListener('click', () => { r.y = 1 - r.y; stopPlay(); render(); });
      tdY.appendChild(b); tr.appendChild(tdY);
    }

    function encCell(td, v, y, enc, res, changed) {
      if (enc === 'onehot') {
        const wrap = document.createElement('span'); wrap.className = 'onehot';
        v.forEach((b, k) => { const s = document.createElement('span'); s.className = 'bit' + (b ? ' on' : ''); s.title = res.cats[k] + ': ' + b; s.textContent = b; wrap.appendChild(s); });
        td.appendChild(wrap);
      } else {
        const num = document.createElement('span'); num.className = 'num'; num.textContent = enc === 'ordinal' ? String(v) : v.toFixed(2); td.appendChild(num);
        if (enc !== 'ordinal') {
          const bar = document.createElement('span'); bar.className = 'bar ' + (y ? 'yes' : 'no');
          bar.style.width = (Math.max(0, Math.min(1, v)) * 100).toFixed(1) + '%';
          const track = document.createElement('span'); track.className = 'track'; track.appendChild(bar); td.appendChild(track);
        }
      }
      if (changed && !reduceMotion) td.classList.add('changed');
      else if (changed) td.classList.add('changed-static');
    }

    function render() {
      const enc = state.enc, o = opts();
      if (perm.length !== state.train.length) perm = permutation(state.train.length, state.seed);
      const res = ENCODERS[enc](state.train, state.test, o);
      const shift = ownLabelShift(enc, state.train, state.test, o);
      const key = v => JSON.stringify(v);
      const changedTrain = prev && prev.enc === enc ? res.train.map((v, i) => key(v) !== key(prev.train[i])) : res.train.map(() => false);
      const changedTest = prev && prev.enc === enc ? res.test.map((v, i) => key(v) !== key(prev.test[i])) : res.test.map(() => false);
      prev = { enc, train: res.train, test: res.test };

      root.querySelectorAll('[data-enc]').forEach(b => b.setAttribute('aria-pressed', b.dataset.enc === enc));
      q('[data-out="enc-head"]').textContent = enc === 'onehot' ? 'One-hot: ' + res.cats.join(', ') : NAMES[enc] + ' encoding';
      q('[data-out="order-head"]').hidden = enc !== 'ordered';
      q('[data-role="play"]').textContent = state.playing ? 'Stop' : 'Play the order';
      q('[data-role="play"]').setAttribute('aria-pressed', state.playing);

      const maxShift = Math.max(...shift), leakRow = maxShift > 1e-9 ? shift.indexOf(maxShift) : -1;
      // training rows; in the ordered view they are listed in the permutation's order
      tbody.innerHTML = '';
      const pos = new Array(perm.length); perm.forEach((i, k) => { pos[i] = k; });
      const order = enc === 'ordered' ? perm.slice() : state.train.map((_, i) => i);
      const cur = state.playing ? perm[state.playPos] : -1;
      const histRows = cur >= 0 ? res.hist[cur] : [];
      const sec = (label) => { const tr = document.createElement('tr'); tr.className = 'sec'; const th = document.createElement('th'); th.colSpan = 5; th.scope = 'colgroup'; th.textContent = label; tr.appendChild(th); tbody.appendChild(tr); };
      sec('Training rows: past applicants');
      order.forEach(i => {
        const r = state.train[i], tr = document.createElement('tr');
        if (i === cur) tr.className = 'current';
        else if (histRows.includes(i)) tr.className = 'history';
        const th = document.createElement('th'); th.scope = 'row'; th.textContent = i + 1; tr.appendChild(th);
        rowControls(tr, r, false, i);
        const td = document.createElement('td'); td.className = 'enc';
        const hidden = state.playing && pos[i] > state.playPos;
        if (hidden) { td.textContent = '·'; td.className = 'enc pending'; }
        else encCell(td, res.train[i], r.y, enc, res, changedTrain[i]);
        if (i === leakRow) td.classList.add('leak');
        tr.appendChild(td);
        const tdO = document.createElement('td'); tdO.className = 'ord'; tdO.hidden = enc !== 'ordered';
        tdO.textContent = enc === 'ordered' ? pos[i] + 1 : ''; tr.appendChild(tdO);
        tbody.appendChild(tr);
      });
      sec('New rows: encoded with the training rows only');
      state.test.forEach((r, i) => {
        const tr = document.createElement('tr'); tr.className = 'newrow';
        const th = document.createElement('th'); th.scope = 'row'; th.textContent = 'N' + (i + 1); tr.appendChild(th);
        rowControls(tr, r, true, i);
        const td = document.createElement('td'); td.className = 'enc';
        encCell(td, res.test[i], r.y, enc, res, changedTest[i]); tr.appendChild(td);
        const tdO = document.createElement('td'); tdO.className = 'ord'; tdO.hidden = enc !== 'ordered'; tr.appendChild(tdO);
        tbody.appendChild(tr);
      });

      // headline: how much a row's own label moves its own encoded value
      const big = q('[data-out="big"]'), text = q('[data-out="bigtext"]');
      const at = leakRow;
      const p = state.train.reduce((a, r) => a + r.y, 0) / state.train.length;
      if (enc === 'onehot' || enc === 'ordinal') {
        big.textContent = res.cats.length;
        text.innerHTML = enc === 'onehot'
          ? 'columns, one per city in the training rows.<br>No labels are used, so nothing leaks.'
          : 'numbers, one per city, in order of first appearance.<br>No labels are used, so nothing leaks.';
      } else {
        big.textContent = maxShift.toFixed(2);
        const r = state.train[at];
        text.innerHTML = maxShift > 1e-9
          ? `largest change in a training row's own value when you flip its own label (row ${at + 1}, ${r.city}).<br>Approval rate p = ${p.toFixed(2)}`
          : `largest change in a training row's own value when you flip its own label: no row sees its own label.<br>Approval rate p = ${p.toFixed(2)}`;
      }
      if (enc === 'ordered' && state.playing) {
        const i = cur, h = res.hist[i], r = state.train[i];
        const ys = h.map(j => state.train[j].y), sum = ys.reduce((a, b) => a + b, 0);
        q('[data-out="play"]').innerHTML = `Step ${state.playPos + 1} of ${perm.length}: row ${i + 1} (${r.city}) sees ${h.length} earlier ${r.city} row${h.length === 1 ? '' : 's'}` +
          ` → (${sum} + ${+res.prior.toFixed(2)}) / (${h.length} + 1) = <strong>${res.train[i].toFixed(2)}</strong>`;
      } else q('[data-out="play"]').textContent = '';
    }

    // The figure follows the step you are reading.
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(entries => {
        entries.forEach(en => { if (en.isIntersecting && en.target.dataset.step) setEnc(en.target.dataset.step); });
      }, { rootMargin: '-35% 0px -55% 0px' });
      root.querySelectorAll('[data-step]').forEach(s => io.observe(s));
    }
    window.addEventListener('em-themechange', () => { prev = null; render(); });
    render();
  };
})();

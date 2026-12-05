// Newton boosting vs gradient boosting demo (Section 6.2).
// Follows Ch6.2-newton-boosting.ipynb, Listing 6.3: boosting stumps on the regularized logistic loss
// L(y, F) = log(1 + exp(-yF)) + 0.1 F^2, labels -1 and 1, on the notebook's moons data and train/test split.
// Newton boosting fits each stump to the Hessian-weighted residuals -g/He; gradient boosting fits it to -g.
// The step for each stump is the notebook's line search, which minimizes the same loss, sum L(y, F + a h),
// over a. That function of a is convex, so the page finds its minimum with Newton's method in one
// variable, in place of scipy's golden-section search.
(function () {
  'use strict';
  const { fitTreeND } = window.EM2D;

  // From the notebook: X, y = make_moons(n_samples=200, noise=0.15, random_state=13); y = 2 * y - 1
  // and train_test_split(X, y, test_size=0.25, random_state=11) (row numbers of the training and test points).
  const MX = [1.695380411566088,-0.24678419596905662,1.235674315565227,-0.6009623567444602,0.7618708395293433,0.5755922680400918,1.3011016494633565,-0.6550329146337036,-1.121591603315742,-0.11702918097220658,1.8406159425340196,0.4701773243141336,0.06377687865793236,0.915704393851947,0.13011800425921127,0.3114349690770363,0.5023906985204827,-0.25024720746344875,-1.0299560103753789,0.06757015478309293,-1.1529127285277416,0.3137024863815653,-0.02594491696030321,0.27158311785856576,-0.6564461542598101,1.0403717133775785,0.594042076840953,0.8905624182323815,-0.04240389838941779,0.4018849886388756,-0.7139013652406478,0.18115339185779922,0.20921924982984547,-0.3989318201200919,-0.9019569324974065,0.4438906848081988,0.02219109087369707,0.38904994727127545,-0.7797042075248123,0.9507641490511253,1.6715453850005815,-0.3514887422000017,0.24065528782014065,-0.3589108163767464,0.6784178807002389,0.8695278726685021,0.8434286631499945,0.28285408302460185,1.4598401510204162,-0.23571183867558532,0.4658133842697862,0.04555583854810202,1.0465266318285358,-0.48307494467962164,1.5997871290193388,-0.5187081179008012,-0.12959873549071882,0.5842470709134123,-0.9022887851181178,0.7698438231035386,-0.787121035071668,0.256171286664319,0.5639784977483414,-0.32501880246112,0.20354866575513603,0.3359100926628413,1.0866582256443023,0.060409067525994065,-0.5263371592476525,0.7490654041277122,0.9184356203847817,0.6917772213190372,-0.9396356548036459,0.3041604165051464,1.0239177256816754,0.5106146575604078,1.9430484466043707,0.3197481529515843,-1.1320866436360513,-0.01478402379126767,0.2656190503902242,-0.315554807495916,-0.5707582633660134,0.7290632946354589,-0.5557085842105746,0.9592658080686485,0.02086822517205939,0.44701705433303474,0.5444665742510073,-0.4036463827155514,0.2483344788980083,0.028161568107045287,-1.2180260401059917,0.2292859844008998,0.8486343848312532,-0.3491799309957621,0.9305745384343839,0.31803722090344394,-1.2052797475773929,0.18439226495312866,0.637581278697064,-0.6584637685592611,-0.14192146797021357,0.8881260117948034,0.7437303881028516,0.5266832445814535,0.001799444664515406,0.7155027805808007,0.6493217214360015,0.7516230938244937,1.1755484025711886,0.3449402704164449,0.6951600120457024,0.3946883133139054,1.5273179810276598,-0.45908318154144434,1.9074624097946846,0.28982437066121486,1.732041664979381,0.07912591375999761,0.4973476209449857,0.983625687314535,-0.0337192222665639,0.9237157356227989,0.6530113536685382,-0.5511174037995121,2.1595555123780255,0.015223993403404322,0.23594737792709458,1.1987987863600362,0.6841085072938553,-0.5910075211979399,0.3582746100753855,0.009693474055517765,0.06500853689441388,0.8429804493513015,1.5716319056804011,-0.30422761651346925,1.702791869246528,-0.07677326206833754,-0.8933634836723079,0.7630033043674745,1.9562297028129982,0.14659939532468902,0.8131147132804404,0.5221361331926306,1.112905342546923,0.22607304359032485,0.23638436114851724,0.5750904512239198,0.1303791360513696,-0.042105390490655266,1.1591671818095526,-0.55137574176943,-1.0534549389782615,0.8759139176584476,0.8973074934716828,0.31385806532499905,1.4720017904742417,-0.5056732319241279,1.6623787871505815,-0.2574973623369394,0.7473684910231532,0.9077759510179014,0.706610760721256,1.0507242853230405,-0.1068969658504707,0.9854028711583681,0.24855011337060084,1.0209878447301879,-0.7090154893125186,0.5750207125581109,1.4234905445530304,-0.27863343171988986,-0.6213717719147561,0.7622840454197896,1.4419097348593686,-0.4911337829394378,1.7174316817535886,-0.11057791313361154,1.944268882054282,0.025544672273249802,0.16357995039257558,-0.34007710148213816,0.060212511521582496,1.17293304461489,-0.13136508745746692,1.019253011373921,0.599219423781618,-0.6467838352223514,1.7362180743370914,0.06315517852116419,-0.29052004041259755,0.7380874915309854,1.2432462529506338,-0.3846752972681414,0.6289350888545242,0.8871880074177497,0.5859529947461987,0.8280188065549297,1.873109520406916,0.3605901413761834,2.1405786400386524,0.2114125564744066,-0.8040034569595118,0.9096435729379255,0.5083916778737899,-0.22692555791630498,0.8283059497014177,0.19559191172008006,0.16040082722547522,-0.13943958907391502,0.7652643819659214,0.9987219478967275,0.8307976708810104,-0.35424271732482676,1.9763421546048945,0.3813177156853611,1.2120952924082173,-0.36368788026099386,0.9883242188088529,0.09013108416120516,0.040073374565167075,0.9724196510397584,-1.0711808670407157,0.6123072323923753,2.0140011950319274,0.03123732289925299,0.951552630209463,-0.6425627558716565,1.8894408239490814,0.2983455753367876,-0.9669646691713492,0.29932896023429667,0.9567892644681034,0.31783834016124524,-0.3789100490976557,0.9751891567917638,0.13822345547952108,0.21443096692783664,-0.1706329837465683,1.095306631611031,0.3006565512146312,0.8037626441113399,0.18285527325188608,0.7196374898757241,0.8590059492462285,0.5147240635156741,0.6782391515571351,0.8334082152963348,0.0554087245097821,-0.10460561477818747,0.29662836769414197,-0.7402510495408336,0.021533332030416127,1.0980189507058098,-0.1573745580368086,1.2778480695744385,0.8934099559339506,-0.6066743526379433,0.16415568916584708,-0.09517587278921188,0.038224116826273136,0.9979003332001465,0.4908209589816463,-0.5802120626739501,0.691019739858091,0.6543245541480945,1.875089224746441,-0.0902055278177672,0.41717947740632016,0.6607755869139634,0.6415101668528641,-0.43407266643624115,1.3149751729405486,-0.462544274176558,0.4250842998379115,0.7391081315441914,-0.7465218818269607,0.6539322077416185,-0.10280694803908982,1.024681283297152,-0.8625311761728621,0.541933034772563,0.04838707146319293,-0.37243633130478365,-0.8928418312846186,0.086594957405107,-0.08645818001333216,0.8135139152376024,-0.8194789620619533,0.45806219146767213,1.1508478953984491,-0.2417734110405825,1.0711278930098198,0.2374844920671481,1.83380347430637,-0.32813096390270846,-0.1691346533752002,0.8334398864730053,1.6722499356026392,-0.2746421755173841,-0.01528871448403004,0.2928871548530787,1.224210624614953,-0.4056791226606976,0.5666819507034049,-0.296345048960111,0.13752917858622676,0.1958680210421871,-0.6927197031807663,0.22717932369504487,0.9831990525209506,0.20492644728634005,0.5101919910543317,-0.20536269797883977,0.5913745097973699,-0.3763048180927477,-0.372447032640427,0.6296129337160874,0.10552873626659517,0.218325734867519,1.8232007008990214,-0.13593344427193318,0.23116794349320158,1.086396436375403,-0.9867569826667495,0.4427084434418519,0.05580656641528872,0.3143549888224062,0.28648683395732777,-0.21730822974280056,0.5024283174752272,-0.588365198337282,0.16269022262281044,0.030742229951583565,0.4438803618132735,0.8556965665010179,1.0250576001008571,0.8251052258443672,-0.31986862425003576,0.7556756501414605,-0.49511486467836063,0.6518652288508537,0.2470132562721728,1.0426787642268294,0.5091661208141939,0.11819537170360928,1.212858236345523,-0.5852868401844471,0.8948582065004633,0.6216328936371348,0.9283262672282492,-0.26873370004491437,0.9275369585634282,0.18302480808106153,1.7895375691422861,0.48695923971006494,0.6421476190973311,-0.32549209758229053,1.8544720520420699,0.2709548959538317,0.8979476014365573,-0.5636474325725421,1.0872870130632717,-0.3709430451551848,1.6306663889452508,-0.4579069514554078,0.7657671385651188,0.0023778779089175944,-0.26820729421090217,1.1318474038814397,-0.6440068075591802,0.7246512093722752,-0.8007336828465746,0.7940197496621505,2.0701619058550613,0.39690062666477444,1.8102156778505134,0.28446328365231804,1.7014352279621436,-0.4352302119904924,0.26739413254746086,-0.3478923738721335,1.0093113314649367,-0.6745068823797645,1.8265233505468164,-0.010042033743373757,1.0714038929082703,-0.5358124361286761,-1.204506303889289,0.2790458668142932,0.9110391950500538,0.7217756944022983,-0.7186408728799946,0.6900770943997837,1.64168133867172,-0.2630826573812706,-1.1410793742421976,0.5096226557335461];
  const MY = '11010101100100101010110011111001100000101001110100100100011100110110110100111001100000101111001101001101010111000111000100000110011010101100001000001011111001101100111100000010101111110000111111100010';
  const TRAIN = [42,154,123,194,150,192,112,156,9,87,165,148,95,188,32,15,122,184,69,128,66,127,51,158,181,113,172,164,118,102,12,179,197,49,64,10,108,168,185,5,121,115,149,58,6,104,99,171,21,35,119,177,146,62,175,141,106,20,85,157,65,57,193,28,4,100,116,31,180,39,38,199,187,59,189,50,84,166,144,147,75,124,105,178,8,40,110,47,48,18,43,17,90,117,19,78,169,72,68,136,131,1,190,133,159,167,7,142,44,27,138,107,89,170,155,23,96,79,182,114,70,67,145,152,196,195,37,74,129,140,34,132,125,45,160,176,92,109,24,82,71,161,76,13,183,81,91,80,191,153];
  const TEST = [174,33,173,186,22,53,134,56,143,94,55,73,130,41,14,63,16,60,111,0,2,46,86,88,61,162,77,126,198,3,135,29,25,26,93,36,83,151,139,120,163,137,30,103,98,11,54,97,101,52];
  const pts = i => [MX[2 * i], MX[2 * i + 1]], lab = i => (MY[i] === '1' ? 1 : -1);
  const DATA = { Xtrn: TRAIN.map(pts), ytrn: TRAIN.map(lab), Xtst: TEST.map(pts), ytst: TEST.map(lab) };

  // Listing 6.2: the regularized logistic loss, its gradient and Hessian
  const grad = (y, F) => -y / (1 + Math.exp(y * F)) + 0.2 * F;
  const hess = (y, F) => Math.exp(y * F) / (1 + Math.exp(y * F)) ** 2 + 0.2;

  // Line search: minimize sum_i L(y_i, F_i + a h_i) over the step a. The first and second derivatives
  // in a are sums of the loss's gradient and Hessian times h_i and h_i^2; the second is always positive.
  function lineSearch(y, F, h) {
    let a = 0;
    for (let it = 0; it < 100; it++) {
      let d1 = 0, d2 = 0;
      for (let i = 0; i < y.length; i++) { const Fi = F[i] + a * h[i]; d1 += grad(y[i], Fi) * h[i]; d2 += hess(y[i], Fi) * h[i] * h[i]; }
      if (d2 <= 0) break;
      const da = d1 / d2; a -= da;
      if (Math.abs(da) < 1e-13 * Math.max(1, Math.abs(a))) break;
    }
    return a;
  }

  // Listing 6.3, recording what each stage did
  function fitBoosting(X, y, nEstimators, useNewton) {
    const n = y.length, F = new Array(n).fill(0), stages = [];
    for (let t = 0; t < nEstimators; t++) {
      const g = y.map((yi, i) => grad(yi, F[i])), He = y.map((yi, i) => hess(yi, F[i]));
      const r = useNewton ? g.map((gi, i) => -gi / He[i]) : g.map(gi => -gi);
      const h = fitTreeND(X, r, { maxDepth: 1, criterion: 'mse' });
      const hreg = X.map(h);
      const a = lineSearch(y, F, hreg);
      stages.push({ a, h, Fbefore: F.slice(), g, He, r });
      for (let i = 0; i < n; i++) F[i] += a * hreg[i];
    }
    return stages;
  }
  const score = (stages, t, x) => { let s = 0; for (let k = 0; k < t; k++) s += stages[k].a * stages[k].h(x); return s; };
  // The notebook predicts sign(F); a score of exactly 0 counts as wrong.
  const error = (stages, t, X, y) => X.reduce((e, x, i) => e + (Math.sign(score(stages, t, x)) === y[i] ? 0 : 1), 0) / y.length;
  window.EMNewtonBoost = { DATA, grad, hess, fitBoosting, score, error };

  const sigmoid = z => 1 / (1 + Math.exp(-z));

  window.initNewtonBoosting = function (root) {
    const { el, cssVar, boundary, lineChart } = window.EMPlot;
    const q = s => root.querySelector(s);
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const T = 25, D = DATA;
    const runs = { nb: fitBoosting(D.Xtrn, D.ytrn, T, true), gb: fitBoosting(D.Xtrn, D.ytrn, T, false) };
    const errs = {};
    ['nb', 'gb'].forEach(k => {
      errs[k] = { trn: [], tst: [] };
      for (let t = 1; t <= T; t++) { errs[k].trn.push(100 * error(runs[k], t, D.Xtrn, D.ytrn)); errs[k].tst.push(100 * error(runs[k], t, D.Xtst, D.ytst)); }
    });
    const all = D.Xtrn.concat(D.Xtst);
    const xr = [Math.min(...all.map(x => x[0])) - 0.25, Math.max(...all.map(x => x[0])) + 0.25];
    const yr = [Math.min(...all.map(x => x[1])) - 0.25, Math.max(...all.map(x => x[1])) + 0.25];
    const state = { t: 1, size: 'weight', timer: null };
    const slider = q('[data-role="stage"]');
    const pct = v => (Math.round(v * 10) / 10).toFixed(1) + '%';

    function drawMap(svg, key) {
      const st = runs[key], t = state.t, s = st[t - 1];
      const W = 400, H = Math.round(W * (yr[1] - yr[0]) / (xr[1] - xr[0]));
      let sizes;
      if (state.size === 'weight') sizes = key === 'nb' ? s.He.map(h => 3.6 * Math.sqrt(1 / h)) : s.He.map(() => 3.6);
      else sizes = s.r.map(r => 1.5 + 4.5 * Math.sqrt(Math.abs(r)));
      const wrong = [];
      D.Xtrn.forEach((x, i) => { if (Math.sign(score(st, t, x)) !== D.ytrn[i]) wrong.push(i); });
      const { sx, sy } = boundary(svg, x => sigmoid(score(st, t, x)), { W, H, xr, yr, res: 70, X: D.Xtrn, y: D.ytrn.map(v => (v > 0 ? 1 : 0)), sizes, highlight: wrong });
      const node = s.h.root;
      if (node.left) {
        const c = cssVar('--ink');
        const a = node.f === 0 ? { x1: sx(node.thr), x2: sx(node.thr), y1: 0, y2: H } : { x1: 0, x2: W, y1: sy(node.thr), y2: sy(node.thr) };
        el('line', Object.assign(a, { stroke: cssVar('--bg'), 'stroke-width': 5, opacity: 0.8 }), svg);
        el('line', Object.assign(a, { stroke: c, 'stroke-width': 2.5, 'stroke-dasharray': '8 5' }), svg);
      }
      svg.setAttribute('aria-label', `${key === 'nb' ? 'Newton' : 'Gradient'} boosting after ${t} trees: decision regions, training points and the split of tree ${t}`);
    }

    function drawResiduals() {
      const svg = q('[data-plot="resid"]'), ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid');
      const cN = cssVar('--m-mlp'), cG = cssVar('--ensemble');
      const W = 640, H = 230, p = { l: 44, r: 12, t: 10, b: 34 }, mr = [-3, 3], vr = [-1, 3.5];
      svg.innerHTML = ''; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const X = m => p.l + (m - mr[0]) / (mr[1] - mr[0]) * (W - p.l - p.r), Y = v => p.t + (vr[1] - v) / (vr[1] - vr[0]) * (H - p.t - p.b);
      const clipV = v => Math.max(vr[0], Math.min(vr[1], v));
      [-1, 0, 1, 2, 3].forEach(v => {
        el('line', { x1: p.l, x2: W - p.r, y1: Y(v), y2: Y(v), stroke: gridC, 'stroke-width': v === 0 ? 2 : 1 }, svg);
        el('text', { x: p.l - 6, y: Y(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = v;
      });
      [-3, -2, -1, 0, 1, 2, 3].forEach(m => { el('text', { x: X(m), y: H - 16, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, svg).textContent = m; });
      el('text', { x: X(-3), y: H - 2, fill: ink, 'font-size': 12 }, svg).textContent = '← wrong side';
      el('text', { x: X(3), y: H - 2, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, svg).textContent = 'right side →   margin y·F';
      el('line', { x1: X(0), x2: X(0), y1: p.t, y2: H - p.b, stroke: gridC, 'stroke-width': 2 }, svg);
      // the two residual curves as functions of the margin m = yF
      const rG = m => 1 / (1 + Math.exp(m)) - 0.2 * m, rN = m => rG(m) / hess(1, m);
      const curve = f => { const pts = []; for (let i = 0; i <= 120; i++) { const m = mr[0] + i / 120 * (mr[1] - mr[0]); pts.push(`${X(m).toFixed(1)},${Y(clipV(f(m))).toFixed(1)}`); } return pts.join(' '); };
      el('polyline', { points: curve(rG), fill: 'none', stroke: cG, 'stroke-width': 1.5, 'stroke-dasharray': '6 4', opacity: 0.7 }, svg);
      el('polyline', { points: curve(rN), fill: 'none', stroke: cN, 'stroke-width': 1.5, opacity: 0.7 }, svg);
      const dots = (key, color, shape) => {
        const s = runs[key][state.t - 1];
        s.Fbefore.forEach((F, i) => {
          const m = D.ytrn[i] * F, v = D.ytrn[i] * s.r[i];
          if (m < mr[0] || m > mr[1]) return;
          if (shape === 'sq') el('rect', { x: X(m) - 3, y: Y(clipV(v)) - 3, width: 6, height: 6, fill: color, opacity: 0.75 }, svg);
          else el('circle', { cx: X(m), cy: Y(clipV(v)), r: 3.4, fill: color, opacity: 0.75 }, svg);
        });
      };
      dots('gb', cG, 'sq'); dots('nb', cN, 'c');
    }

    function draw() {
      const t = state.t;
      drawMap(q('[data-plot="nb"]'), 'nb');
      drawMap(q('[data-plot="gb"]'), 'gb');
      drawResiduals();
      lineChart(q('[data-plot="err"]'), [
        { values: errs.gb.tst, color: cssVar('--ensemble'), dashed: true, marker: 'square' },
        { values: errs.nb.tst, color: cssVar('--m-mlp'), marker: 'circle' },
      ], { W: 640, H: 200, labels: Array.from({ length: T }, (_, i) => i + 1), yr: [0, 25], current: t - 1, yfmt: v => v + '%' });
      q('[data-out="t"]').textContent = t;
      q('[data-out="t2"]').textContent = t;
      q('[data-out="plural"]').textContent = t === 1 ? '' : 's';
      ['nb', 'gb'].forEach(k => {
        q(`[data-out="${k}-trn"]`).textContent = pct(errs[k].trn[t - 1]);
        q(`[data-out="${k}-tst"]`).textContent = pct(errs[k].tst[t - 1]);
        q(`[data-out="${k}-a"]`).textContent = Math.abs(runs[k][t - 1].a) < 5e-4 ? '0.000' : runs[k][t - 1].a.toFixed(3);
      });
      slider.value = t;
    }

    function stop() { if (state.timer) { clearInterval(state.timer); state.timer = null; } q('[data-role="play"]').textContent = 'Play'; }
    function play() {
      if (state.t >= T) state.t = 1;
      if (reduce.matches) { state.t = T; draw(); return; }
      q('[data-role="play"]').textContent = 'Pause'; draw();
      state.timer = setInterval(() => { state.t += 1; draw(); if (state.t >= T) stop(); }, 650);
    }
    q('[data-role="play"]').addEventListener('click', () => (state.timer ? stop() : play()));
    q('[data-role="next"]').addEventListener('click', () => { stop(); if (state.t < T) state.t += 1; draw(); });
    q('[data-role="prev"]').addEventListener('click', () => { stop(); if (state.t > 1) state.t -= 1; draw(); });
    slider.addEventListener('input', () => { stop(); state.t = +slider.value; draw(); });
    root.querySelectorAll('[data-size]').forEach(b => b.addEventListener('click', () => {
      state.size = b.dataset.size;
      root.querySelectorAll('[data-size]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw();
    }));
    window.addEventListener('em-themechange', draw);
    draw();
  };
})();

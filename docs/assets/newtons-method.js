// Newton's method vs gradient descent demo (Section 6.1).
// Both methods follow the notebook Ch6.1-newtons-method-for-minimization.ipynb:
// - Newton descent: w <- w - inv(H) g, full step, stop when the step is at most 1e-3 long or after 100 steps.
// - Gradient descent: unit-length negative gradient (normalized as np.linalg.norm does), step length from scipy.optimize.line_search
//   (strong Wolfe conditions, ported below), 1.0 if the line search fails; same stopping rule.
// Surfaces: the Branin function and the squared loss of a linear classifier on the notebook's
// 200-point make_blobs data, computed from the data as the notebook does.
(function () {
  'use strict';
  const { el, cssVar, mix } = window.EMPlot;

  // ---------- surfaces ----------
  const BA = 1, BB = 5.1 / (4 * Math.PI ** 2), BC = 5 / Math.PI, BR = 6, BS = 10, BT = 1 / (8 * Math.PI);
  const branin = {
    f: w => BA * (w[1] - BB * w[0] ** 2 + BC * w[0] - BR) ** 2 + BS * (1 - BT) * Math.cos(w[0]) + BS,
    g: w => {
      const u = w[1] - BB * w[0] ** 2 + BC * w[0] - BR;
      return [2 * BA * u * (-2 * BB * w[0] + BC) - BS * (1 - BT) * Math.sin(w[0]), 2 * BA * u];
    },
    h: w => {
      const u = w[1] - BB * w[0] ** 2 + BC * w[0] - BR, v = -2 * BB * w[0] + BC;
      const h11 = 2 * BA * v * v - 4 * BA * BB * u - BS * (1 - BT) * Math.cos(w[0]), h12 = 2 * BA * v;
      return [[h11, h12], [h12, 2 * BA]];
    },
  };
  // ---------- arithmetic in numpy's order ----------
  // On the squared loss the line search fits a cubic to a curve that is exactly a parabola, so the step it picks
  // depends on rounding error. To take the same steps as the notebook, the loss and gradient are computed in the
  // same order as numpy and OpenBLAS do on an x86 machine with fused multiply-add (checked bit for bit).
  function twoProd(a, b) {
    const p = a * b, sp = s => { const c = 134217729 * s, hi = c - (c - s); return [hi, s - hi]; };
    const [ah, al] = sp(a), [bh, bl] = sp(b);
    return [p, ((ah * bh - p) + ah * bl + al * bh) + al * bl];
  }
  function fma(a, b, c) { // a * b + c with one rounding
    const [p, e] = twoProd(a, b), s = p + c, bb = s - p, t = (p - (s - bb)) + (c - bb);
    return s + (t + e);
  }
  const dot2 = (u, v) => fma(u[1], v[1], u[0] * v[0]);
  function pairwiseSum(a, lo, n) { // numpy's pairwise summation
    if (n < 8) { let s = -0; for (let i = 0; i < n; i++) s += a[lo + i]; return s; }
    if (n <= 128) {
      const r = a.slice(lo, lo + 8); let i;
      for (i = 8; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += a[lo + i + k];
      let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
      for (; i < n; i++) res += a[lo + i];
      return res;
    }
    let n2 = Math.floor(n / 2); n2 -= n2 % 8;
    return pairwiseSum(a, lo, n2) + pairwiseSum(a, lo + n2, n - n2);
  }

  // From the notebook: X, y = make_blobs(n_samples=200, n_features=2, centers=[[-1.5, -1.5], [1.5, 1.5]], random_state=42)
  const BX = [-0.09720568906390081,-2.901851062792281,-1.6923609647811224,-1.1984526576663876,-0.034351231078445954,-1.7257763004865356,1.8227185603380895,0.672769056447677,-1.285906255869796,-2.745738778711988,-0.5845978822979259,-1.1712488903403155,-1.4417912815540002,-2.6429702978306233,0.7696333682828633,1.7164585895819748,0.838213535231612,2.352433334796224,1.1847307553596544,2.2589692204932676,-0.687474177605802,-0.14375997142917707,0.573069528421917,1.4404746439382,-1.4869981081220929,-0.04646592284268314,0.5184913489520491,1.9621034742632708,-1.97917423784529,-1.685658976663817,3.6330333746562666,-0.4520877995225019,-1.223309200669981,-0.6728167509639762,1.569802084990019,1.1146864031382397,-2.3895144296255233,-2.3158102849654383,-1.2725400653958705,-0.1928572457175719,-1.9606387709597874,-0.4428777737810843,-1.4003486349123588,-2.0034756541161993,-1.4082392234644976,-3.487568914600893,2.3254163489880297,2.3135096360006386,1.4809837920973112,0.49747063536219116,1.2918777496427247,1.0069990653411671,1.4790984060358519,1.617327383308782,-1.2495071496541235,-1.1535517905030244,-2.5128311203344236,-1.185752667404726,1.9129314542756244,0.9362754471960253,1.9438194281462284,2.2746340534293368,-0.2131345290908775,2.853872374165413,1.5455718399038139,0.8483996523941829,-2.8281860488984307,-1.3031387641308765,-2.0443827245251827,-1.389077410290134,-1.719671887837512,-1.1428874284882535,2.6581108735000676,2.2916626939629356,-2.1800247215784907,-1.2677463028389964,2.015047686306048,5.352731490654721,0.6745028032074885,1.1786141583470067,1.0599555133030163,1.6307405772860912,1.7449665711087228,0.9930568246288702,-2.408024075521211,-2.9123037013352917,2.0470973811700377,1.2978073475661058,-1.5358260391099516,0.06464365581400622,2.1901439917111123,1.0987795281141637,-2.1006386899188048,-1.7916937497932768,-1.138363974952366,-2.1451197546051244,2.2472936051232617,2.110370265433465,-0.677455087896811,-2.7208436499710222,-2.4905363251306882,-2.066297729602772,-0.35717718548497945,-0.7480669673132259,3.6221561970126332,2.532465260551147,-1.5771017094141042,-1.1588480251833562,2.0049872789804573,2.3657551941701214,1.69905969557347,0.8997831228412053,2.4751197334177513,1.3529426184978615,-1.2580377284339659,-3.413280244657798,1.8577873603482833,2.0607845263682343,-2.4194242342338033,0.04993440501753943,-1.5347117697052433,-2.6686780376195323,-0.019369965954013413,1.0157659271337487,2.9412732890661157,0.06413784882056062,2.951143607795042,2.459270826085207,-0.8523114618993075,0.02302985640802535,-0.46900047750404905,-0.5687198808838014,-2.6509935774223026,-1.124301981654328,3.1324113039316352,0.06985862203936732,1.3482149049644168,2.0883172064845765,1.5969959649927181,2.0951570254369134,1.025054688839044,0.8466707674262881,-1.764656833237956,1.2201691665896188,-1.138604394491586,0.0380365664659692,-0.5251425866576072,1.6864543147694278,-1.0267623754264552,-1.5728289126568729,-1.8921081531321575,-2.9635149481321186,-0.9131429061997297,0.6904556258099785,1.5758045581937263,0.8228382884878883,2.181952971294964,1.189733243406544,-1.175916030605205,-1.8850822804163165,-1.2401172057515764,-0.7181771282226896,1.2823187967727798,2.59877685198719,-2.029760203767039,-0.9867325668866439,1.7240924818104169,1.5125924007817948,-1.203879722935424,-1.2389447278201107,2.6631637521549596,1.510233061019587,-1.4029224506519595,-0.5313550094671108,3.6531824575115563,0.7326524371119505,2.31286211883896,2.129628841923612,1.3912398515431423,1.9017117220989415,-0.6864827826303302,-2.730864316433955,1.3854601547473822,2.7378163119734618,-1.6156482823882405,-1.8011036955892887,0.740867338446302,1.6503937864762077,-0.02210595525848391,-2.0182702182736474,0.781555778747564,1.2865528482881528,2.679440120721287,1.0308243478952952,-1.9694743859349522,-0.9574399564140353,-0.7615334200045896,-1.3286317188100294,-1.2911364049952445,-3.459670123879776,1.6135173452512481,2.1621306745210465,-0.7089680529569531,-2.409387454794739,2.805478807154329,1.5210038416327591,2.3576596232020193,1.340061470036573,-1.7234627853258508,-0.785999505907908,-2.1769220003059586,-0.8883237111591321,0.7271747854624282,1.2631813932599911,-1.946514952067021,-0.6436012056765277,-2.562303713726105,-1.0264075693648185,-1.1563817104315386,-3.263040155362734,-3.4187712152990413,-1.526513875449217,1.5642800190954627,0.4222552220706939,2.0150352672086598,2.013785950912209,1.48148686400761,1.2113413610798616,-3.2249178325130328,-2.062287529240973,-2.101706612229397,0.3522781845089378,3.265454240281097,1.9049817109609555,0.05191565850267588,0.09253622562344477,-2.6913034972026484,-0.8434463913661703,0.17976679297935783,3.3314587658543537,3.6898029332176723,0.6917017146448485,0.7074792615672993,1.385263558533101,3.8146585666735087,-0.36726519259174806,0.7846962907400318,2.179597748934676,0.6777796044335685,1.7436872114919124,1.8241663524884422,1.3698569456323155,-2.3084936028931877,-2.0017570435845364,2.4540017634932023,2.151391251305798,0.2391160456649548,2.417861947054776,2.372320636720678,1.6833420057383517,0.601585328651642,1.9919191715065057,1.8109075655980047,2.975356216949552,-2.283253292336237,-1.8220615162056757,-0.67793984000551,0.39679298265394736,-1.513497224737934,-2.5577109289559004,-2.736950710878082,-2.8204566130842763,-1.7412673400690726,0.47561235866571017,-2.3392175232226387,-1.8092123758512146,0.493982618500298,0.28581138721226784,-2.4746816702273216,-0.712915396257548,0.6602781578192239,0.9006073545559778,2.070890510693167,2.635565640180599,1.8570154859650474,0.8070904047393458,0.9106352430557885,2.3496020970210245,-1.8427145165267695,-2.302277269221619,-0.8743326522349938,-2.3571575564162828,0.36577451114475656,-1.0261670790882125,-1.1687365685964362,-0.5244548728776408,-0.34140442099259594,-2.3206823183517105,-1.326819074148818,-1.1146826202711633,1.4877532271530853,0.6027456285141685,-4.119745104089745,-0.6780974956247762,0.12233063204290895,0.5621749600848772,-0.9780584343831024,-1.203015326766814,-3.0506634310661327,-1.4314370251939728,3.086016816145352,0.26218450117315095,1.5976760985488316,0.7269902161445335,0.6710049890779277,0.9398189598030304,-2.2020530938773524,-1.8276621465977683,2.1862601903745134,-0.11271587118965165,1.5245101742589426,1.9979982912454497,-1.4397697900589737,0.9632421124852861,1.8417559757771595,3.3761708392158862,0.3861859012105302,-1.325422187168161,-1.4324717953120762,-2.924748186213457,-1.4948865433575391,-1.7345871333751468,0.2997035929442238,1.1654987641590515,-0.6238957243098069,0.974244978319239,3.6439440893253257,2.133919022318011,0.6817793167665275,3.5923872756854602,2.777664895788425,0.9084286111641701,-1.4129529317618288,-1.7990073504658675,-3.1074832345612275,-1.3153661414676958,2.45042383818605,0.9230963443375969,-2.570892498061112,-1.0175275847568148,-1.572010121580334,-0.49646710210797584,-2.606334974006028,-2.696206624080671,1.0280681342105664,2.588950596967366,0.07921281550739145,-0.7325652708470912,1.0289616943816773,1.7320499373576363,-2.9153707420504142,-1.920645322765359,-1.0032858469887673,-1.6382643011711846,1.0146364521708966,1.5818741393863225,-1.2069275267013189,-2.214351418026368,-1.7453881160028706,-2.2537361643574894,1.7809918677350327,0.8773004801794062,-0.5366238707556782,-1.0872190730635016,2.124119817052155,2.12834550926428,-1.6612857116660091,-1.0959491431854615,-2.9785219903674274,-2.2198442083947088,2.0193465142411724,3.0327389130025777,-1.734153374723336,-1.7341369569491805,2.583051243175277,2.5538020520349027,1.2474318486068396,0.2522168180351505,-2.346793718068405,-3.0148472246858646,-1.9634176928124623,-1.965729753570257,-1.2424496092772357,-1.5744459157661672,2.3995998754332506,1.8072995208766094,2.7669111491866225,0.7923305343812193,-2.383857436201133,-1.346274894054472];
  const BY = '00010001110101010100000111100111100010111101010010001011101001110001111001000110010101011101010110001011001000011100110111111101111100001010111100000010100111011010001111100100010100100101001011000110';
  const NB = BY.length, XTX = [[705.710723381038, 482.85092271596034], [482.85092271596034, 638.4279090934693]];
  const resid = w => { const r = new Array(NB); for (let i = 0; i < NB; i++) r[i] = +BY[i] - fma(BX[2 * i], w[0], BX[2 * i + 1] * w[1]); return r; };
  const squared = {
    f: w => 0.5 * pairwiseSum(resid(w).map(v => v * v), 0, NB),         // 0.5 * np.sum((y - np.dot(X, w))**2)
    g: w => {                                                            // -np.dot(X.T, (y - np.dot(X, w)))
      const r = resid(w), out = [0, 0];
      for (let j = 0; j < 2; j++) { let s = 0; for (let i = 0; i < NB; i += 2) s += fma(BX[2 * i + j], r[i], BX[2 * i + 2 + j] * r[i + 1]); out[j] = -s; }
      return out;
    },
    h: () => XTX,                                                        // np.dot(X.T, X)
  };

  const SURFACES = {
    branin: Object.assign({
      xr: [-5, 18], yr: [-10, 18], start: [2, -5],
      levels: [1, 2, 4, 7, 12, 20, 50, 75, 125, 175],
      minima: [[-Math.PI, 12.275], [Math.PI, 2.275], [3 * Math.PI, 2.475], [5 * Math.PI, 12.875]],
      presets: [{ label: 'Notebook start (2, −5)', w: [2, -5] }, { label: 'Saddle trap (5, 7)', w: [5, 7] }, { label: 'Other valley (−4, −5)', w: [-4, -5] }],
    }, branin),
    squared: Object.assign({
      xr: [-1, 1], yr: [-1, 1], start: [0, -0.99],
      levels: [25, 50, 100, 150, 200, 300, 400, 600, 800, 1000],
      minima: [[0.13534703, 0.13939918]],
      presets: [{ label: 'Notebook start (0, −0.99)', w: [0, -0.99] }],
    }, squared),
  };
  const MAX_ITER = 100, TOL = 1e-3;

  // ---------- scipy.optimize.line_search (line_search_wolfe2 with its defaults: c1 = 1e-4, c2 = 0.9, maxiter = 10) ----------
  const fin = v => Number.isFinite(v);
  function cubicmin(a, fa, fpa, b, fb, c, fc) {
    const C = fpa, db = b - a, dc = c - a, denom = (db * dc) ** 2 * (db - dc);
    if (denom === 0) return null;
    const r0 = fb - fa - C * db, r1 = fc - fa - C * dc;
    let A = fma(dc ** 2, r0, -(db ** 2) * r1), B = fma(-(dc ** 3), r0, db ** 3 * r1); // np.dot(d1, [r0, r1])
    A /= denom; B /= denom;
    const radical = B * B - 3 * A * C;
    if (A === 0 || radical < 0 || ![A, B, radical].every(fin)) return null;
    const x = a + (-B + Math.sqrt(radical)) / (3 * A);
    return fin(x) ? x : null;
  }
  function quadmin(a, fa, fpa, b, fb) {
    const db = b - a, den = db * db;
    if (den === 0) return null;
    const B = (fb - fa - fpa * db) / den;
    if (B === 0 || !fin(B)) return null;
    const x = a - fpa / (2 * B);
    return fin(x) ? x : null;
  }
  function zoom(aLo, aHi, phiLo, phiHi, dLo, phi, dphi, phi0, d0, c1, c2) {
    let phiRec = phi0, aRec = 0, aj = null, cchk = 0;
    for (let i = 0; ; i++) {
      const dalpha = aHi - aLo, a = dalpha < 0 ? aHi : aLo, b = dalpha < 0 ? aLo : aHi;
      if (i > 0) { cchk = 0.2 * dalpha; aj = cubicmin(aLo, phiLo, dLo, aHi, phiHi, aRec, phiRec); }
      if (i === 0 || aj === null || aj > b - cchk || aj < a + cchk) {
        const qchk = 0.1 * dalpha;
        aj = quadmin(aLo, phiLo, dLo, aHi, phiHi);
        if (aj === null || aj > b - qchk || aj < a + qchk) aj = aLo + 0.5 * dalpha;
      }
      const phiJ = phi(aj);
      if (phiJ > phi0 + c1 * aj * d0 || phiJ >= phiLo) {
        phiRec = phiHi; aRec = aHi; aHi = aj; phiHi = phiJ;
      } else {
        const dJ = dphi(aj);
        if (Math.abs(dJ) <= -c2 * d0) return aj;
        if (dJ * (aHi - aLo) >= 0) { phiRec = phiHi; aRec = aHi; aHi = aLo; phiHi = phiLo; } else { phiRec = phiLo; aRec = aLo; }
        aLo = aj; phiLo = phiJ; dLo = dJ;
      }
      if (i + 1 > 10) return null;
    }
  }
  function lineSearch(f, g, x, p) {
    const c1 = 1e-4, c2 = 0.9;
    const at = a => [x[0] + a * p[0], x[1] + a * p[1]];
    const phi = a => f(at(a));
    const dphi = a => dot2(g(at(a)), p);
    const phi0 = phi(0), d0 = dot2(g(x), p);
    let a0 = 0, a1 = 1, phiA0 = phi0, phiA1 = phi(a1), dA0 = d0;
    for (let i = 0; i < 10; i++) {
      if (a1 === 0) return null;
      if (phiA1 > phi0 + c1 * a1 * d0 || (phiA1 >= phiA0 && i > 0)) return zoom(a0, a1, phiA0, phiA1, dA0, phi, dphi, phi0, d0, c1, c2);
      const dA1 = dphi(a1);
      if (Math.abs(dA1) <= -c2 * d0) return a1;
      if (dA1 >= 0) return zoom(a1, a0, phiA1, phiA0, dA1, phi, dphi, phi0, d0, c1, c2);
      a0 = a1; a1 = 2 * a1; phiA0 = phiA1; phiA1 = phi(a1); dA0 = dA1;
    }
    return a1; // scipy returns the last trial step (with a warning) when it runs out of iterations
  }

  // ---------- the notebook's two methods ----------
  function newton(S, start) {
    let w = start.slice();
    const path = [w];
    let status = 'max';
    for (let k = 1; k <= MAX_ITER; k++) {
      const gr = S.g(w), H = S.h(w), det = H[0][0] * H[1][1] - H[0][1] * H[1][0];
      if (det === 0 || !fin(det)) { status = 'singular'; break; }
      const d = [-(H[1][1] * gr[0] - H[0][1] * gr[1]) / det, -(-H[1][0] * gr[0] + H[0][0] * gr[1]) / det];
      const nw = [w[0] + d[0], w[1] + d[1]];
      path.push(nw);
      const moved = Math.sqrt(dot2([nw[0] - w[0], nw[1] - w[1]], [nw[0] - w[0], nw[1] - w[1]]));
      w = nw;
      if (!nw.every(fin)) { status = 'diverged'; break; }
      if (moved <= TOL) { status = 'converged'; break; }
    }
    return { path, status };
  }
  function gradientDescent(S, start) {
    let w = start.slice();
    const path = [w];
    let status = 'max';
    for (let k = 1; k <= MAX_ITER; k++) {
      const gr = S.g(w), n = Math.sqrt(dot2(gr, gr));
      if (n === 0) { status = 'converged'; break; }
      const p = [-gr[0] / n, -gr[1] / n];
      let a = lineSearch(S.f, S.g, w, p);
      if (a === null) a = 1.0;
      const nw = [w[0] + a * p[0], w[1] + a * p[1]];
      path.push(nw);
      const diff = [nw[0] - w[0], nw[1] - w[1]];
      w = nw;
      if (Math.sqrt(dot2(diff, diff)) <= TOL) { status = 'converged'; break; }
    }
    return { path, status };
  }
  // What kind of point did a run stop at? Uses the Hessian's eigenvalues there.
  function pointKind(S, w) {
    const H = S.h(w), tr = H[0][0] + H[1][1], det = H[0][0] * H[1][1] - H[0][1] * H[1][0];
    if (det < 0) return 'saddle';
    return tr > 0 ? 'minimum' : 'maximum';
  }
  window.EMNewton = { SURFACES, newton, gradientDescent, lineSearch, pointKind };

  // ---------- marching squares on a regular grid: segments of Z = level, in grid coordinates ----------
  function isolines(Z, nx, ny, level) {
    const out = [];
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const c = [[i, j, Z[j][i]], [i + 1, j, Z[j][i + 1]], [i + 1, j + 1, Z[j + 1][i + 1]], [i, j + 1, Z[j + 1][i]]];
      const hits = [];
      for (let e = 0; e < 4; e++) {
        const p = c[e], q = c[(e + 1) % 4];
        if ((p[2] < level) !== (q[2] < level)) { const t = (level - p[2]) / (q[2] - p[2]); hits.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
      }
      if (hits.length >= 2) out.push([hits[0], hits[1]]);
      if (hits.length === 4) out.push([hits[2], hits[3]]);
    }
    return out;
  }

  window.initNewtonsMethod = function (root) {
    const q = s => root.querySelector(s);
    const plot = q('[data-plot="surface"]'), lossSvg = q('[data-plot="loss"]');
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const W = 640, H = 540, pad = { l: 40, r: 12, t: 12, b: 34 }, NG = 141;
    const state = { surface: 'branin', start: [2, -5], k: 0, layer: 'height', model: true, timer: null };
    let runs = null, cache = {};

    const S = () => SURFACES[state.surface];
    const sx = x => pad.l + (x - S().xr[0]) / (S().xr[1] - S().xr[0]) * (W - pad.l - pad.r);
    const sy = y => H - pad.b - (y - S().yr[0]) / (S().yr[1] - S().yr[0]) * (H - pad.t - pad.b);
    const gx = i => S().xr[0] + i / (NG - 1) * (S().xr[1] - S().xr[0]);
    const gy = j => S().yr[0] + j / (NG - 1) * (S().yr[1] - S().yr[0]);
    const segPath = segs => segs.map(([a, b]) => `M${sx(gx(a[0])).toFixed(1)},${sy(gy(a[1])).toFixed(1)}L${sx(gx(b[0])).toFixed(1)},${sy(gy(b[1])).toFixed(1)}`).join('');
    const maxSteps = () => Math.max(runs.nt.path.length, runs.gd.path.length) - 1;

    function run() {
      runs = { nt: newton(S(), state.start), gd: gradientDescent(S(), state.start) };
    }

    // ---------- background layers, cached per surface and theme ----------
    function paintLayers() {
      const s = S(), Z = [];
      for (let j = 0; j < NG; j++) { const row = []; for (let i = 0; i < NG; i++) row.push(s.f([gx(i), gy(j)])); Z.push(row); }
      const flat = Z.flat(), lo = Math.min(...flat), hi = Math.max(...flat);
      const wash = cssVar('--wash'), low = cssVar('--class0'), bad = cssVar('--m-dtr');
      const canvasFrom = (n, paint) => { const cv = document.createElement('canvas'); cv.width = n; cv.height = n; paint(cv.getContext('2d')); return cv.toDataURL(); };
      const height = canvasFrom(NG, ctx => {
        for (let j = 0; j < NG; j++) for (let i = 0; i < NG; i++) {
          const u = Math.log(Z[j][i] - lo + 1) / Math.log(hi - lo + 1);
          ctx.fillStyle = mix(wash, low, 0.55 * (1 - u) ** 2); ctx.fillRect(i, NG - 1 - j, 1, 1);
        }
      });
      // Where is the Hessian not positive definite? Striped on top of a pale wash.
      const R = 280, curv = canvasFrom(R, ctx => {
        for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) {
          const w = [s.xr[0] + (i + 0.5) / R * (s.xr[1] - s.xr[0]), s.yr[0] + (j + 0.5) / R * (s.yr[1] - s.yr[0])];
          const Hm = s.h(w), pd = Hm[0][0] > 0 && Hm[0][0] * Hm[1][1] - Hm[0][1] * Hm[1][0] > 0;
          ctx.fillStyle = pd ? wash : ((i + (R - 1 - j)) % 8 < 3 ? mix(wash, bad, 0.75) : mix(wash, bad, 0.22));
          ctx.fillRect(i, R - 1 - j, 1, 1);
        }
      });
      // Where does Newton end from each start?
      const M = 70, counts = { minimum: 0, saddle: 0, far: 0, other: 0 }, colors = { minimum: low, saddle: bad, far: cssVar('--m-knn'), other: cssVar('--plot-points') };
      const ends = canvasFrom(M, ctx => {
        for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
          const w = [s.xr[0] + (i + 0.5) / M * (s.xr[1] - s.xr[0]), s.yr[0] + (j + 0.5) / M * (s.yr[1] - s.yr[0])];
          const r = newton(s, w), e = r.path[r.path.length - 1];
          let kind = 'other';
          if (r.status === 'converged') {
            const k = pointKind(s, e), inside = e[0] >= s.xr[0] && e[0] <= s.xr[1] && e[1] >= s.yr[0] && e[1] <= s.yr[1];
            kind = k === 'saddle' ? 'saddle' : k === 'minimum' ? (inside ? 'minimum' : 'far') : 'other';
          }
          counts[kind] += 1;
          ctx.fillStyle = mix(wash, colors[kind], 0.5); ctx.fillRect(i, M - 1 - j, 1, 1);
        }
      });
      const levelSegs = s.levels.map(lv => isolines(Z, NG, NG, lv));
      cache = { height, curv, ends, levelSegs, counts, total: M * M };
    }

    // ---------- Newton's local quadratic model at w: q(v) = f + g'(v - w) + 0.5 (v - w)'H(v - w) ----------
    function modelLines(w) {
      const s = S(), f0 = s.f(w), gr = s.g(w), Hm = s.h(w);
      const det = Hm[0][0] * Hm[1][1] - Hm[0][1] * Hm[1][0];
      if (det === 0) return null;
      const d = [-(Hm[1][1] * gr[0] - Hm[0][1] * gr[1]) / det, -(-Hm[1][0] * gr[0] + Hm[0][0] * gr[1]) / det];
      const qf = v => { const a = v[0] - w[0], b = v[1] - w[1]; return f0 + gr[0] * a + gr[1] * b + 0.5 * (Hm[0][0] * a * a + 2 * Hm[0][1] * a * b + Hm[1][1] * b * b); };
      const centre = [w[0] + d[0], w[1] + d[1]], qc = qf(centre), span = Math.abs(f0 - qc);
      const Z = [];
      for (let j = 0; j < NG; j++) { const row = []; for (let i = 0; i < NG; i++) row.push(qf([gx(i), gy(j)])); Z.push(row); }
      const bowl = Hm[0][0] > 0 && det > 0;
      const levels = span < 1e-9 ? [] : bowl ? [0.04, 0.2, 0.5, 1].map(t => qc + t * span) : [-1, -0.4, 0.4, 1].map(t => qc + t * span);
      return { segs: levels.map(lv => isolines(Z, NG, NG, lv)), centre, bowl, through: levels.length - 1 };
    }

    function draw() {
      const s = S(), ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), bgC = cssVar('--bg');
      const ntC = cssVar('--m-mlp'), gdC = cssVar('--ensemble');
      plot.innerHTML = ''; plot.setAttribute('viewBox', `0 0 ${W} ${H}`);
      const clip = el('clipPath', { id: 'nm-clip' }, el('defs', {}, plot));
      el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b }, clip);
      const img = { height: cache.height, curvature: cache.curv, ends: cache.ends }[state.layer];
      el('image', { href: img, x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, preserveAspectRatio: 'none', style: state.layer === 'ends' ? 'image-rendering:pixelated' : '' }, plot);
      cache.levelSegs.forEach((segs, li) => el('path', { d: segPath(segs), fill: 'none', stroke: ink, 'stroke-width': 1, opacity: 0.2 + 0.4 * (1 - li / s.levels.length) }, plot));
      // axes
      const step = s.xr[1] - s.xr[0] > 10 ? 5 : 0.5;
      for (let v = Math.ceil(s.xr[0] / step) * step; v <= s.xr[1] + 1e-9; v += step) el('text', { x: sx(v), y: H - pad.b + 18, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, plot).textContent = +v.toFixed(1);
      for (let v = Math.ceil(s.yr[0] / step) * step; v <= s.yr[1] + 1e-9; v += step) el('text', { x: pad.l - 6, y: sy(v) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, plot).textContent = +v.toFixed(1);
      el('text', { x: W - pad.r, y: H - 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, plot).textContent = 'w₁';
      el('text', { x: 4, y: pad.t + 10, fill: ink, 'font-size': 12 }, plot).textContent = 'w₂';
      el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'none', stroke: gridC }, plot);
      s.minima.forEach(m => el('path', { d: `M${sx(m[0]) - 5},${sy(m[1]) - 5}l10,10M${sx(m[0]) - 5},${sy(m[1]) + 5}l10,-10`, stroke: ink, 'stroke-width': 2 }, plot));

      const g = el('g', { 'clip-path': 'url(#nm-clip)' }, plot);
      const clampPx = v => Math.max(-5000, Math.min(5000, v));
      const pt = w => [clampPx(sx(w[0])), clampPx(sy(w[1]))];
      const k = state.k, ntK = Math.min(k, runs.nt.path.length - 1), gdK = Math.min(k, runs.gd.path.length - 1);
      const cur = runs.nt.path[ntK];

      // quadratic model at Newton's current point (only while Newton still has a step to take)
      let model = null;
      if (state.model && ntK < runs.nt.path.length - 1) model = modelLines(cur);
      if (model) {
        model.segs.forEach((segs, li) => el('path', { d: segPath(segs), fill: 'none', stroke: ntC, 'stroke-width': li === model.through ? 2 : 1.4, 'stroke-dasharray': '5 4', opacity: li === model.through ? 1 : 0.75 }, g));
        const [cx, cy] = pt(model.centre);
        el('path', { d: `M${cx - 9},${cy}h18M${cx},${cy - 9}v18`, stroke: ntC, 'stroke-width': 3 }, g);
      }

      const drawPath = (path, n, color, dashed) => {
        const pts = path.slice(0, n + 1).map(pt);
        el('polyline', { points: pts.map(p => p.map(v => v.toFixed(1)).join(',')).join(' '), fill: 'none', stroke: color, 'stroke-width': 2.5, 'stroke-dasharray': dashed ? '7 5' : 'none', 'stroke-linejoin': 'round' }, g);
        pts.forEach((p, i) => { if (i > 0) el('circle', { cx: p[0], cy: p[1], r: 3, fill: color }, g); });
        const last = pts[pts.length - 1];
        return last;
      };
      const gdLast = drawPath(runs.gd.path, gdK, gdC, true);
      const ntLast = drawPath(runs.nt.path, ntK, ntC, false);
      el('rect', { x: sx(state.start[0]) - 6, y: sy(state.start[1]) - 6, width: 12, height: 12, fill: cssVar('--ink'), stroke: bgC, 'stroke-width': 1.5 }, plot);
      el('circle', { cx: gdLast[0], cy: gdLast[1], r: 7, fill: gdC, stroke: bgC, 'stroke-width': 2 }, g);
      el('circle', { cx: ntLast[0], cy: ntLast[1], r: 8, fill: ntC, stroke: bgC, 'stroke-width': 2 }, g);

      // readouts
      const ntN = runs.nt.path.length - 1, gdN = runs.gd.path.length - 1;
      const ntEnd = runs.nt.path[ntN], gdEnd = runs.gd.path[gdN];
      const fmtW = w => `(${w[0].toFixed(2)}, ${w[1].toFixed(2)})`;
      const inside = w => w[0] >= s.xr[0] && w[0] <= s.xr[1] && w[1] >= s.yr[0] && w[1] <= s.yr[1];
      const describe = (r, w) => {
        if (r.status !== 'converged') return r.status === 'max' ? `is still moving after ${MAX_ITER} steps` : 'failed (the Hessian could not be inverted)';
        const kind = pointKind(s, w);
        const where = inside(w) ? fmtW(w) : `${fmtW(w)}, off the map`;
        return kind === 'minimum' ? `stops at a minimum, ${where}` : kind === 'saddle' ? `stops at a saddle point, ${where}` : `stops at a maximum, ${where}`;
      };
      q('[data-out="nt-steps"]').textContent = ntN;
      q('[data-out="gd-steps"]').textContent = gdN;
      q('[data-out="nt-steps2"]').textContent = ntN;
      q('[data-out="gd-steps2"]').textContent = gdN;
      q('[data-out="nt-end"]').textContent = `Newton ${describe(runs.nt, ntEnd)}, f = ${s.f(ntEnd).toFixed(3)}.`;
      q('[data-out="gd-end"]').textContent = `Gradient descent ${describe(runs.gd, gdEnd)}, f = ${s.f(gdEnd).toFixed(3)}.`;
      q('[data-out="k"]').textContent = k;
      q('[data-out="start"]').textContent = fmtW(state.start);
      let mtxt = '';
      if (!state.model) mtxt = 'Model hidden.';
      else if (!model) mtxt = ntK >= ntN ? 'Newton has stopped, so there is no next step to model.' : 'The model cannot be drawn here.';
      else mtxt = model.bowl ? 'At Newton’s current point the model is a bowl. The cross is its bottom: the next Newton step lands there.' : 'At Newton’s current point the model is a saddle, not a bowl. The cross is the saddle’s centre, and Newton steps there anyway.';
      q('[data-out="model"]').textContent = mtxt;
      const c = cache.counts, pct = v => Math.round(100 * v / cache.total);
      const parts = [[c.minimum, 'reach a minimum on the map'], [c.saddle, 'stop at a saddle point'], [c.far, 'jump to a minimum off the map'], [c.other, 'do something else']].filter(p => p[0] > 0);
      q('[data-out="ends"]').textContent = 'Newton from every start on this map: ' + parts.map(p => `${pct(p[0])}% ${p[1]}`).join(', ') + '.';

      drawLoss(ntK, gdK);
    }

    function drawLoss(ntK, gdK) {
      const s = S(), ink = cssVar('--plot-ink'), gridC = cssVar('--plot-grid'), ntC = cssVar('--m-mlp'), gdC = cssVar('--ensemble');
      const LW = 640, LH = 200, lp = { l: 52, r: 12, t: 12, b: 28 };
      lossSvg.innerHTML = ''; lossSvg.setAttribute('viewBox', `0 0 ${LW} ${LH}`);
      const fn = runs.nt.path.map(s.f), fg = runs.gd.path.map(s.f), all = fn.concat(fg).filter(v => v > 0 && fin(v));
      const lo = Math.floor(Math.log10(Math.min(...all))), hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(...all))));
      const n = Math.max(maxSteps(), 5);
      const lx = i => lp.l + i / n * (LW - lp.l - lp.r), ly = v => lp.t + (hi - Math.log10(Math.max(v, 10 ** lo))) / (hi - lo) * (LH - lp.t - lp.b);
      for (let e = lo; e <= hi; e++) {
        el('line', { x1: lp.l, x2: LW - lp.r, y1: ly(10 ** e), y2: ly(10 ** e), stroke: gridC }, lossSvg);
        el('text', { x: lp.l - 6, y: ly(10 ** e) + 4, 'text-anchor': 'end', fill: ink, 'font-size': 12 }, lossSvg).textContent = e >= 4 || e <= -2 ? `1e${e}` : String(+(10 ** e).toFixed(2));
      }
      [0, Math.round(n / 2), n].forEach(i => { el('text', { x: lx(i), y: LH - 8, 'text-anchor': 'middle', fill: ink, 'font-size': 12 }, lossSvg).textContent = i; });
      const line = (vals, K, color, dashed) => {
        el('polyline', { points: vals.slice(0, K + 1).map((v, i) => `${lx(i).toFixed(1)},${ly(v).toFixed(1)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2.5, 'stroke-dasharray': dashed ? '7 5' : 'none' }, lossSvg);
        el('circle', { cx: lx(K), cy: ly(vals[K]), r: 5, fill: color }, lossSvg);
      };
      line(fg, gdK, gdC, true);
      line(fn, ntK, ntC, false);
    }

    // ---------- animation ----------
    const playBtn = q('[data-role="play"]');
    function stop() { if (state.timer) { clearInterval(state.timer); state.timer = null; } playBtn.textContent = 'Run both'; }
    function play() {
      if (state.k >= maxSteps()) state.k = 0;
      if (reduce.matches) { state.k = maxSteps(); draw(); return; }
      playBtn.textContent = 'Pause';
      draw();
      state.timer = setInterval(() => {
        state.k += 1; draw();
        if (state.k >= maxSteps()) stop();
      }, 380);
    }
    function restart(animate) { stop(); run(); state.k = 0; draw(); if (animate) play(); }

    // ---------- controls ----------
    const presetBox = q('[data-role="presets"]');
    function buildPresets() {
      presetBox.innerHTML = '';
      S().presets.forEach(p => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'resample ghost'; b.textContent = p.label;
        b.addEventListener('click', () => { state.start = p.w.slice(); restart(true); });
        presetBox.appendChild(b);
      });
    }
    function setSurface(name) {
      stop(); state.surface = name; state.start = S().start.slice();
      root.querySelectorAll('[data-surface]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.surface === name)));
      buildPresets(); paintLayers(); restart(false);
    }
    root.querySelectorAll('[data-surface]').forEach(b => b.addEventListener('click', () => setSurface(b.dataset.surface)));
    root.querySelectorAll('[data-layer]').forEach(b => b.addEventListener('click', () => {
      state.layer = b.dataset.layer;
      root.querySelectorAll('[data-layer]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw();
    }));
    q('[data-role="model"]').addEventListener('change', e => { state.model = e.target.checked; draw(); });
    playBtn.addEventListener('click', () => (state.timer ? stop() : play()));
    q('[data-role="step"]').addEventListener('click', () => { stop(); if (state.k < maxSteps()) state.k += 1; draw(); });
    q('[data-role="back"]').addEventListener('click', () => { stop(); if (state.k > 0) state.k -= 1; draw(); });

    function pickStart(evt) {
      const p = plot.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
      const v = p.matrixTransform(plot.getScreenCTM().inverse()), s = S();
      const w = [s.xr[0] + (v.x - pad.l) / (W - pad.l - pad.r) * (s.xr[1] - s.xr[0]), s.yr[0] + (H - pad.b - v.y) / (H - pad.t - pad.b) * (s.yr[1] - s.yr[0])];
      if (w[0] < s.xr[0] || w[0] > s.xr[1] || w[1] < s.yr[0] || w[1] > s.yr[1]) return;
      state.start = w; restart(true);
    }
    plot.addEventListener('click', pickStart);
    plot.addEventListener('keydown', e => {
      const s = S(), dx = (s.xr[1] - s.xr[0]) / 46, dy = (s.yr[1] - s.yr[0]) / 56;
      const moves = { ArrowLeft: [-dx, 0], ArrowRight: [dx, 0], ArrowUp: [0, dy], ArrowDown: [0, -dy] };
      if (moves[e.key]) {
        e.preventDefault();
        const st = state.start;
        state.start = [Math.max(s.xr[0], Math.min(s.xr[1], st[0] + moves[e.key][0])), Math.max(s.yr[0], Math.min(s.yr[1], st[1] + moves[e.key][1]))];
        restart(false);
      } else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); restart(true); }
    });

    window.addEventListener('em-themechange', () => { paintLayers(); draw(); });
    setSurface('branin');
  };
})();

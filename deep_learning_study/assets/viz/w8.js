/* 8주차 시각화: VAE 재매개변수화, 1차원 GAN, 2차원 확산, 격자 미로 Q-러닝, 양자화 */
(function () {
  'use strict';
  const text = (ctx, s, x, y, o = {}) => {
    const pal = V.pal();
    ctx.font = o.font || (o.bold ? V.FONT_B : V.FONT); ctx.fillStyle = o.color || pal.text;
    ctx.textAlign = o.align || 'center'; ctx.textBaseline = 'middle'; ctx.fillText(s, x, y); ctx.textBaseline = 'alphabetic';
  };
  const SM = '11px "Noto Sans KR", sans-serif';
  const gaussian = (x, m, s) => Math.exp(-.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

  /* ===== 1. VAE: 인코더의 분포와 KL ===== */
  V.register('vae-latent', el => {
    const ui = V.shell(el, {
      title: 'VAE의 잠재 분포: 복원과 KL의 줄다리기', desc: '이미지 네 장의 인코더 분포 q(z|x)를 1차원 잠재 축에 그렸다. 점선은 사전분포 N(0, 1)이다. 고른 이미지의 평균과 표준편차를 바꿔 본다.',
      how: ['산 모양 하나가 이미지 하나의 분포다. 디코더는 여기서 뽑은 z로 원래 이미지를 복원해야 한다. 분포가 겹치는 곳에서는 어느 이미지인지 헷갈린다.', '아래 띠는 z마다 가장 그럴듯한 이미지의 색이다. 회색은 어느 이미지의 분포도 닿지 않는 빈 곳으로, 여기서 뽑으면 디코더가 무엇을 그릴지 모른다.', 'KL은 고른 분포가 N(0, 1)과 다른 정도, 겹침은 다른 이미지와 섞이는 정도다.'],
      try: ['σ를 0에 가깝게 줄이면 겹침은 사라지지만 KL이 커지고 회색이 늘어난다. 오토인코더가 하는 일이다.', 'μ = 0, σ = 1로 맞추면 KL은 0이 되지만 다른 분포와 완전히 겹쳐 복원할 수 없다(사후 붕괴).', '"모두 정리"를 눌러 네 분포가 사전분포를 나눠 가진 상태를 본다. VAE가 학습으로 찾는 타협이다.']
    });
    const cv = ui.canvas(ui.body, 280, { label: '잠재 분포' });
    let Q = [[-3.2, .25], [-.6, .3], [.9, .25], [3.4, .3]], sel = 3; const NAME = ['A', 'B', 'C', 'D'];
    ui.select({ label: '이미지', options: NAME.map((n, i) => [i, n]), value: 3, onChange: v => { sel = +v; sm.value = Q[sel][0]; ss.value = Q[sel][1]; draw(); } });
    const sm = ui.slider({ label: '평균 μ', min: -4, max: 4, step: .1, value: 3.4, fmt: v => v.toFixed(1), onInput: v => { Q[sel][0] = v; draw(); } });
    const ss = ui.slider({ label: '표준편차 σ', min: .05, max: 1.5, step: .05, value: .3, fmt: v => v.toFixed(2), onInput: v => { Q[sel][1] = v; draw(); } });
    ui.button({ label: '모두 정리', primary: true, onClick: () => { Q = [[-1.4, .4], [-.42, .32], [.42, .32], [1.4, .4]]; sm.value = Q[sel][0]; ss.value = Q[sel][1]; draw(); } });
    ui.button({ label: '처음으로', onClick: () => { Q = [[-3.2, .25], [-.6, .3], [.9, .25], [3.4, .3]]; sm.value = Q[sel][0]; ss.value = Q[sel][1]; draw(); } });
    const kl = ([m, s]) => .5 * (m * m + s * s - 1 - 2 * Math.log(s));
    function draw() {
      const pal = V.pal(); cv.size(); const c = cv.ctx, W = cv.w, H = cv.h, b = H - 64, X = z => 10 + (z + 4.5) / 9 * (W - 20), top = Math.min(3, Math.max(1.4, ...Q.map(q => .4 / q[1])));
      const Y = p => b - Math.min(p, top) / top * (b - 14);
      c.setLineDash([5, 4]); c.strokeStyle = pal.text2; c.lineWidth = 1.6; c.beginPath(); for (let i = 0; i <= 200; i++) { const z = -4.5 + 9 * i / 200; c.lineTo(X(z), Y(gaussian(z, 0, 1))); } c.stroke(); c.setLineDash([]);
      Q.forEach((q, k) => { c.beginPath(); c.moveTo(X(-4.5), b); for (let i = 0; i <= 400; i++) { const z = -4.5 + 9 * i / 400; c.lineTo(X(z), Y(gaussian(z, q[0], q[1]))); } c.lineTo(X(4.5), b); c.closePath(); c.fillStyle = V.rgba(pal.series[k], k === sel ? .38 : .18); c.fill(); c.strokeStyle = pal.series[k]; c.lineWidth = k === sel ? 2.6 : 1.4; c.stroke(); text(c, NAME[k], X(q[0]), b - 14, { bold: true, color: pal.series[k] }); });
      let empty = 0; for (let i = 0; i < 300; i++) { const z = -4.5 + 9 * (i + .5) / 300, p = Q.map(q => gaussian(z, q[0], q[1])), m = Math.max(...p), cover = m > .05; if (!cover) empty += gaussian(z, 0, 1) * 9 / 300; c.fillStyle = cover ? V.rgba(pal.series[p.indexOf(m)], .75) : pal.surface3; c.fillRect(X(z) - (W - 20) / 600, b + 10, (W - 20) / 300 + .8, 16); }
      [-4, -2, 0, 2, 4].forEach(z => text(c, z, X(z), b + 40, { font: SM, color: pal.muted })); text(c, 'z', W - 8, b + 56, { font: SM, color: pal.muted });
      const q = Q[sel]; let ov = 0; for (let i = 0; i < 400; i++) { const z = q[0] + q[1] * (-4 + 8 * (i + .5) / 400), p = Q.map(r => gaussian(z, r[0], r[1])), s = p.reduce((a, v) => a + v, 0); ov += p[sel] * (1 - p[sel] / s) * q[1] * 8 / 400; }
      ui.setRO(`${NAME[sel]}: KL = ${kl(q).toFixed(2)},  다른 이미지와 겹침 ${(100 * ov).toFixed(0)}%   |   네 이미지의 KL 평균 ${(Q.reduce((a, r) => a + kl(r), 0) / 4).toFixed(2)},  N(0, 1)에서 뽑을 때 빈 곳에 떨어질 확률 ${(100 * empty).toFixed(0)}%`);
    }
    draw(); V.onEnv(el, draw);
  });

  /* ===== 2. 1차원 GAN ===== */
  V.register('gan-1d', el => {
    const ui = V.shell(el, {
      title: '1차원 GAN: 두 신경망의 경기', desc: '실제 분포(회색)를 흉내 내도록 생성자를 학습한다. 생성자와 판별자는 모두 작은 신경망이고, 이 화면에서 실제로 학습된다.',
      how: ['회색 막대: 실제 데이터, 파란 막대: 생성자가 만든 표본, 붉은 선: 판별자가 "실제"라고 볼 확률 D(x)(오른쪽 축, 0~1).', '두 분포가 같아지면 판별자는 어디서나 0.5를 낸다.'],
      try: ['"학습"을 눌러 파란 막대가 회색 쪽으로 옮겨 가는 모습을 본다.', '학습 비율을 "1 : 10"으로 바꾸고 다시 시작한다. 생성자가 앞서가면 모든 표본이 한 점에 뭉친다(모드 붕괴). 판별자가 그 점을 가짜로 알아채면 생성자는 다른 봉우리로 통째로 옮겨 가기를 되풀이한다.', '비율을 "5 : 1"로 하면 판별자가 늘 앞서면서도 생성자에게 쓸모 있는 기울기를 주는지 본다.']
    });
    const cv = ui.canvas(ui.body, 300, { label: '1차원 GAN' }); const HN = 24, B = 96, LR = .008;
    let mode = 'two', kD = 1, kG = 1, seed = 1, step = 0, G, D, run = false, r;
    function net(rr, i, o) { const m = (a, b, s) => Array.from({ length: a }, () => Float64Array.from({ length: b }, () => V.gauss(rr) * s)); const P = [m(i, HN, 1 / Math.sqrt(i)), m(1, HN, .5), m(HN, HN, 1 / Math.sqrt(HN)), m(1, HN, .1), m(HN, o, 1 / Math.sqrt(HN)), m(1, o, 0)]; return { P, M: P.map(p => p.map(q => new Float64Array(q.length))), S: P.map(p => p.map(q => new Float64Array(q.length))), t: 0 }; }
    function fwd(N, X) { const [W1, b1, W2, b2, W3, b3] = N.P, lay = (X, W, b, act) => X.map(x => { const o = new Float64Array(b[0].length); for (let j = 0; j < o.length; j++) { let s = b[0][j]; for (let i = 0; i < x.length; i++) s += x[i] * W[i][j]; o[j] = act ? Math.tanh(s) : s; } return o; }); const a = lay(X, W1, b1, 1), h = lay(a, W2, b2, 1), y = lay(h, W3, b3, 0); return { X, a, h, y }; }
    function back(N, c, dy) { const g = N.P.map(p => p.map(q => new Float64Array(q.length))), n = dy.length, dX = []; for (let k = 0; k < n; k++) { const step1 = (inp, d, W, gi, bi) => { const di = new Float64Array(inp.length); for (let j = 0; j < d.length; j++) { g[bi][0][j] += d[j]; for (let i = 0; i < inp.length; i++) { g[gi][i][j] += inp[i] * d[j]; di[i] += W[i][j] * d[j]; } } return di; }; let d = step1(c.h[k], dy[k], N.P[4], 4, 5); d = d.map((v, i) => v * (1 - c.h[k][i] ** 2)); d = step1(c.a[k], d, N.P[2], 2, 3); d = d.map((v, i) => v * (1 - c.a[k][i] ** 2)); dX.push(step1(c.X[k], d, N.P[0], 0, 1)); } return [g, dX]; }
    function adam(N, g) { N.t++; const c1 = 1 - .5 ** N.t, c2 = 1 - .999 ** N.t; N.P.forEach((p, a) => p.forEach((q, i) => { for (let j = 0; j < q.length; j++) { const m = N.M[a][i][j] = .5 * N.M[a][i][j] + .5 * g[a][i][j], s = N.S[a][i][j] = .999 * N.S[a][i][j] + .001 * g[a][i][j] ** 2; q[j] -= LR * (m / c1) / (Math.sqrt(s / c2) + 1e-8); } })); }
    const sg = v => 1 / (1 + Math.exp(-v)), real = n => Array.from({ length: n }, () => mode === 'one' ? [1.2 + .5 * V.gauss(r)] : r() < .5 ? [-1.8 + .35 * V.gauss(r)] : [1.8 + .35 * V.gauss(r)]), noise = n => Array.from({ length: n }, () => [V.gauss(r), V.gauss(r)]);
    function train() { for (let k = 0; k < kD; k++) { const R = real(B), F = fwd(G, noise(B)).y, c = fwd(D, R.concat(F)); adam(D, back(D, c, c.y.map((y, i) => [(sg(y[0]) - (i < B ? 1 : 0)) / B]))[0]); } for (let k = 0; k < kG; k++) { const cg = fwd(G, noise(B)), cd = fwd(D, cg.y), dx = back(D, cd, cd.y.map(y => [(sg(y[0]) - 1) / B]))[1]; adam(G, back(G, cg, dx)[0]); } step++; }
    function reset() { r = V.rng(seed * 7919 + 13); G = net(r, 2, 1); D = net(r, 1, 1); step = 0; draw(); }
    ui.select({ label: '실제 분포', options: [['two', '봉우리 두 개'], ['one', '봉우리 한 개']], value: mode, onChange: v => { mode = v; reset(); } });
    ui.select({ label: '학습 비율 (판별자 : 생성자)', options: [['1,1', '1 : 1 (균형)'], ['1,10', '1 : 10 (생성자가 앞섬)'], ['5,1', '5 : 1 (판별자가 앞섬)']], value: '1,1', onChange: v => { [kD, kG] = v.split(',').map(Number); reset(); } });
    const bt = ui.button({ label: '학습', primary: true, onClick: () => { run = !run; bt.setLabel(run ? '멈춤' : '학습'); if (run) loop(); } });
    ui.button({ label: '다시 시작', onClick: () => { seed++; reset(); } });
    function loop() { if (!run || !el.isConnected) return; for (let i = 0, m = kG > 1 ? 1 : kD > 1 ? 3 : 6; i < m; i++) train(); draw(); if (step >= (kG > 1 ? 600 : 2400)) { run = false; bt.setLabel('학습'); return; } requestAnimationFrame(loop); }
    function draw() {
      const pal = V.pal(); cv.size(); const c = cv.ctx, W = cv.w, H = cv.h, l = 34, rr = 34, b = H - 34, X = v => l + (v + 4) / 8 * (W - l - rr), NB = 48, hist = A => { const h = new Array(NB).fill(0); A.forEach(a => { const i = Math.floor((a[0] + 4) / 8 * NB); if (i >= 0 && i < NB) h[i]++; }); return h.map(v => v / A.length * NB / 8); };
      const sr = r; r = V.rng(99); const R = hist(real(3000)), Z = fwd(G, noise(1500)).y, F = hist(Z); r = sr; const top = Math.max(1, Math.min(2.4, Math.max(...R, ...F))), Y = p => b - Math.min(p, top) / top * (b - 16), bw = (W - l - rr) / NB;
      R.forEach((v, i) => { c.fillStyle = V.rgba(pal.muted, .4); c.fillRect(l + i * bw, Y(v), bw - 1, b - Y(v)); }); F.forEach((v, i) => { c.fillStyle = V.rgba(pal.series[0], .55); c.fillRect(l + i * bw, Y(v), bw - 1, b - Y(v)); });
      const xs = V.linspace(-4, 4, 160), dy = fwd(D, xs.map(v => [v])).y.map(v => sg(v[0])); c.strokeStyle = pal.series[1]; c.lineWidth = 2.4; c.beginPath(); xs.forEach((v, i) => c.lineTo(X(v), b - dy[i] * (b - 16))); c.stroke();
      c.strokeStyle = V.rgba(pal.series[1], .5); c.lineWidth = 1; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(l, b - .5 * (b - 16)); c.lineTo(W - rr, b - .5 * (b - 16)); c.stroke(); c.setLineDash([]);
      c.strokeStyle = pal.border2; c.beginPath(); c.moveTo(l, b); c.lineTo(W - rr, b); c.stroke(); [-4, -2, 0, 2, 4].forEach(v => text(c, v, X(v), b + 13, { font: SM, color: pal.muted })); [0, .5, 1].forEach(v => text(c, v, W - rr + 14, b - v * (b - 16), { font: SM, color: pal.series[1] })); text(c, 'D(x)', W - rr - 6, 9, { font: SM, color: pal.series[1], align: 'right' });
      const left = Z.filter(z => z[0] < 0).length / Z.length, md = Z.reduce((s, z) => s + z[0], 0) / Z.length, sd = Math.sqrt(Z.reduce((s, z) => s + (z[0] - md) ** 2, 0) / Z.length);
      ui.setRO(`스텝 ${step}   생성 표본: 평균 ${md.toFixed(2)}, 표준편차 ${sd.toFixed(2)}` + (mode === 'two' ? `, 왼쪽 봉우리 쪽 ${(100 * left).toFixed(0)}% · 오른쪽 ${(100 - 100 * left).toFixed(0)}% (실제는 표준편차 1.83, 50 : 50)` : ' (실제는 평균 1.20, 표준편차 0.50)'));
    }
    ui.legend(ui.body, [{ color: '#9aa0a8', label: '실제 데이터' }, { color: V.pal().series[0], label: '생성 표본' }, { color: V.pal().series[1], label: '판별자 D(x)' }]);
    reset(); for (let i = 0; i < 60; i++) train(); draw(); V.onEnv(el, draw);
  });

  /* ===== 3. 2차원 확산 ===== */
  V.register('diffusion-2d', el => {
    const ui = V.shell(el, {
      title: '2차원 점으로 보는 확산 과정', desc: '왼쪽은 데이터에 잡음을 섞어 가는 순방향, 오른쪽은 순수한 잡음에서 시작해 되돌아오는 역방향이다. 데이터가 점 몇백 개뿐이라 최적의 잡음 예측을 신경망 없이 식으로 정확히 계산했다.',
      how: ['시간 막대는 두 그림에 함께 적용된다. t = 0이 깨끗한 데이터, t = 100이 거의 완전한 정규분포다.', '오른쪽의 화살표는 그 위치에서 모델이 가리키는 방향(깨끗한 데이터의 추정 쪽)이다. 이 방향을 배우는 것이 확산 모델의 학습이다.'],
      try: ['"역방향 재생"을 눌러 무작위 점들이 모양을 되찾는 과정을 본다.', 't가 클 때는 화살표가 모두 가운데를 향하고, 작아질수록 가까운 모양 쪽으로 갈라진다. 큰 구조가 먼저, 세부가 나중에 정해진다.', '두 그림의 같은 t에서 점들의 퍼진 모양이 비슷한지 비교한다. 역방향이 순방향의 분포를 거꾸로 따라간다는 뜻이다.']
    });
    const row = ui.row(2), c1 = ui.canvas(ui.panel(row, '순방향: 데이터 → 잡음'), 0, { aspect: 1, minH: 220, maxH: 340 }), c2 = ui.canvas(ui.panel(row, '역방향: 잡음 → 데이터'), 0, { aspect: 1, minH: 220, maxH: 340 });
    const N = 260, T = 100; let shape = 'moons', t = 0, D, E, path, run = false, seed = 4;
    const ab = i => { const f = u => Math.cos((u / T + .008) / 1.008 * Math.PI / 2) ** 2; return Math.max(1e-4, f(i) / f(0)); };
    const SH = { moons: g => { const a = Math.PI * g(); return g() < .5 ? [Math.cos(a) - .5, Math.sin(a) - .25] : [.5 - Math.cos(a), .25 - Math.sin(a)]; }, ring: g => { const a = 2 * Math.PI * g(), r = g() < .7 ? 1.25 : .45; return [r * Math.cos(a), r * Math.sin(a)]; }, spiral: g => { const u = Math.sqrt(g()), a = 3.2 * Math.PI * u; return [1.4 * u * Math.cos(a), 1.4 * u * Math.sin(a)]; }, five: g => { const k = Math.floor(5 * g()) * 2 * Math.PI / 5; return [1.15 * Math.cos(k + .3) + .1 * V.gauss(g), 1.15 * Math.sin(k + .3) + .1 * V.gauss(g)]; } };
    const x0hat = (x, i) => { const a = ab(i), s2 = 1 - a + .0016 * a, w = []; let m = -1e9; for (const d of D) { const q = -((x[0] - Math.sqrt(a) * d[0]) ** 2 + (x[1] - Math.sqrt(a) * d[1]) ** 2) / (2 * s2); w.push(q); if (q > m) m = q; } let s = 0, u = 0, v = 0; w.forEach((q, k) => { const e = Math.exp(q - m); s += e; u += e * D[k][0]; v += e * D[k][1]; }); return [u / s, v / s]; };
    function build() { const g = V.rng(seed * 101 + 7); D = Array.from({ length: N }, () => SH[shape](g)); E = Array.from({ length: N }, () => [V.gauss(g), V.gauss(g)]); let X = Array.from({ length: N }, () => [V.gauss(g), V.gauss(g)]); path = []; path[T] = X; for (let i = T; i > 0; i--) { const a = ab(i), p = i > 1 ? ab(i - 1) : 1; X = X.map(x => { const h = x0hat(x, i), e = [(x[0] - Math.sqrt(a) * h[0]) / Math.sqrt(1 - a), (x[1] - Math.sqrt(a) * h[1]) / Math.sqrt(1 - a)]; return [Math.sqrt(p) * h[0] + Math.sqrt(1 - p) * e[0], Math.sqrt(p) * h[1] + Math.sqrt(1 - p) * e[1]]; }); path[i - 1] = X; } }
    ui.select({ label: '데이터', options: [['moons', '초승달 두 개'], ['ring', '고리'], ['spiral', '나선'], ['five', '무리 다섯']], value: shape, onChange: v => { shape = v; build(); draw(); } });
    const sl = ui.slider({ label: '시간 t', min: 0, max: T, step: 1, value: 60, fmt: v => v, onInput: v => { t = v; draw(); } });
    const play = (from, to) => { run = true; t = from; const s = Math.sign(to - from); (function f() { if (!run || !el.isConnected) return; sl.value = t; draw(); if (t === to) { run = false; return; } t += s; setTimeout(f, 38); })(); };
    ui.button({ label: '순방향 재생', onClick: () => { run = false; setTimeout(() => play(0, T), 60); } }); ui.button({ label: '역방향 재생', primary: true, onClick: () => { run = false; setTimeout(() => play(T, 0), 60); } }); ui.button({ label: '새 잡음', onClick: () => { seed++; build(); draw(); } });
    function draw() {
      const pal = V.pal(), a = ab(t), F = D.map((d, k) => [Math.sqrt(a) * d[0] + Math.sqrt(1 - a) * E[k][0], Math.sqrt(a) * d[1] + Math.sqrt(1 - a) * E[k][1]]);
      [[c1, F, 0], [c2, path[t], 1]].forEach(([cv, P, k]) => { cv.size(); const c = cv.ctx, s = Math.min(cv.w, cv.h), ox = (cv.w - s) / 2, X = v => ox + s / 2 + v * s / 6, Y = v => s / 2 - v * s / 6; c.strokeStyle = pal.border; c.lineWidth = 1; c.strokeRect(ox + .5, .5, s - 1, s - 1);
        if (k && t > 0) { for (let i = -2.5; i <= 2.5; i += .5) for (let j = -2.5; j <= 2.5; j += .5) { const h = x0hat([i, j], t), dx = h[0] - i, dy = h[1] - j, n = Math.hypot(dx, dy) || 1, L = Math.min(.36, .22 * n); V.arrowPx(c, X(i), Y(j), X(i + dx / n * L), Y(j + dy / n * L), V.rgba(pal.muted, .65), 1, 4); } }
        c.fillStyle = V.rgba(pal.series[k ? 0 : 2], .75); P.forEach(p => { c.beginPath(); c.arc(X(p[0]), Y(p[1]), 2.3, 0, 7); c.fill(); }); });
      ui.setRO(`t = ${t}:  ᾱ = ${a.toFixed(3)}  →  x_t = ${Math.sqrt(a).toFixed(2)}·x₀ + ${Math.sqrt(1 - a).toFixed(2)}·ε`);
    }
    t = 60; build(); draw(); V.onEnv(el, draw);
  });

  /* ===== 4. 격자 미로 Q-러닝 ===== */
  V.register('gridworld', el => {
    const ui = V.shell(el, {
      title: 'Q-러닝: 시행착오로 미로 풀기', desc: '왼쪽 위에서 출발해 목표(+1)에 닿으면 끝난다. 함정(−1)에 빠져도 끝난다. 한 걸음마다 −0.02를 받는다. 칸을 누르면 벽을 세우거나 허문다.',
      how: ['칸의 색은 그 칸에서 기대하는 보상의 합 max Q(s, a)다. 파랑이 클수록 좋은 칸, 빨강은 나쁜 칸이다.', '화살표는 Q값이 가장 큰 행동이다. 아직 가 보지 않은 칸에는 화살표가 없다. 아래 곡선은 에피소드마다 받은 보상의 합(이동 평균)이다.'],
      try: ['"1번"씩 눌러 목표 바로 옆 칸부터 값이 생기고 거꾸로 번져 나가는 것을 본다.', '할인율을 0.5로 낮추면 멀리 있는 칸의 값이 거의 0이 된다. 먼 보상을 무시하기 때문이다.', 'ε을 0으로 두고 처음부터 학습하면 어떻게 되는지, 학습이 끝난 뒤 길목에 벽을 세우면 다시 적응하는지 본다.']
    });
    const row = ui.row(2), cv = ui.canvas(ui.panel(row, '미로와 가치'), 0, { aspect: .84, minH: 240, maxH: 340 }), c2 = ui.canvas(ui.panel(row, '에피소드 보상 (이동 평균 20)'), 0, { aspect: .84, minH: 200, maxH: 340 });
    const R = 6, C = 7, DIR = [[-1, 0], [0, 1], [1, 0], [0, -1]]; let wall = new Set([8, 9, 15, 24, 25, 26, 32, 19]), trap = new Set([17, 37]), goal = 41, start = 0, Q, eps = .15, gam = .95, alpha = .3, hist = [], r = V.rng(5), agent = null;
    const reset = () => { Q = Array.from({ length: R * C }, () => [0, 0, 0, 0]); hist = []; r = V.rng(5); agent = null; draw(); };
    const move = (s, a) => { const y = Math.floor(s / C) + DIR[a][0], x = s % C + DIR[a][1], n = y * C + x; return y < 0 || y >= R || x < 0 || x >= C || wall.has(n) ? s : n; };
    const best = s => { const m = Math.max(...Q[s]), c = [0, 1, 2, 3].filter(a => Q[s][a] === m); return c[Math.floor(r() * c.length)]; };
    function episode() { let s = start, G = 0; for (let k = 0; k < 200; k++) { const a = r() < eps ? Math.floor(4 * r()) : best(s), n = move(s, a), end = n === goal || trap.has(n), rew = n === goal ? 1 : trap.has(n) ? -1 : -.02; Q[s][a] += alpha * (rew + (end ? 0 : gam * Math.max(...Q[n])) - Q[s][a]); G += rew; s = n; if (end) break; } hist.push(G); }
    ui.button({ label: '1번', onClick: () => { episode(); draw(); } }); ui.button({ label: '50번', primary: true, onClick: () => { for (let i = 0; i < 50; i++) episode(); draw(); } }); ui.button({ label: '500번', onClick: () => { for (let i = 0; i < 500; i++) episode(); draw(); } }); ui.button({ label: '처음으로', onClick: reset });
    ui.slider({ label: '탐험 ε', min: 0, max: 1, step: .05, value: .15, fmt: v => v.toFixed(2), onInput: v => { eps = v; } }); ui.slider({ label: '할인율 γ', min: .5, max: 1, step: .05, value: .95, fmt: v => v.toFixed(2), onInput: v => { gam = v; } });
    const geo = () => { const s = Math.min(cv.w / C, cv.h / R); return [s, (cv.w - s * C) / 2]; };
    function greedy() { let s = start; const p = [s]; for (let k = 0; k < 60; k++) { const q = Q[s], m = Math.max(...q); if (q.every(v => v === 0)) return [p, false]; s = move(s, q.indexOf(m)); p.push(s); if (s === goal) return [p, true]; if (trap.has(s)) return [p, false]; } return [p, false]; }
    function draw() {
      const pal = V.pal(); cv.size(); c2.size(); const c = cv.ctx, [s, ox] = geo(), [path, ok] = greedy();
      for (let i = 0; i < R * C; i++) { const x = ox + (i % C) * s, y = Math.floor(i / C) * s, v = Math.max(...Q[i]), seen = Q[i].some(q => q !== 0); c.fillStyle = wall.has(i) ? pal.text2 : i === goal ? pal.ok : trap.has(i) ? pal.bad : seen ? V.cmapCss('div', .5 + .5 * V.clamp(v, -1, 1)) : pal.surface2; c.fillRect(x + 1, y + 1, s - 2, s - 2);
        if (wall.has(i)) continue; if (i === goal || trap.has(i)) { text(c, i === goal ? '목표' : '함정', x + s / 2, y + s / 2, { bold: true, color: pal.dark ? '#111' : '#fff' }); continue; }
        if (seen) { const a = Q[i].indexOf(v), d = DIR[a], cx = x + s / 2, cy = y + s * .42, dark = !pal.dark && v > .55 || pal.dark && v > .45, col = dark ? (pal.dark ? '#111' : '#fff') : pal.text; V.arrowPx(c, cx - d[1] * s * .17, cy - d[0] * s * .17, cx + d[1] * s * .2, cy + d[0] * s * .2, col, 2, 6); text(c, v.toFixed(2), cx, y + s * .82, { font: '10px "JetBrains Mono", monospace', color: col }); } if (i === start) text(c, '출발', x + s / 2, y + (seen ? s * .13 : s / 2), { font: '10px "Noto Sans KR", sans-serif', color: pal.text2 }); }
      if (ok) { c.strokeStyle = pal.series[3]; c.lineWidth = 3; c.globalAlpha = .75; c.beginPath(); path.forEach(q => c.lineTo(ox + (q % C + .5) * s, (Math.floor(q / C) + .5) * s)); c.stroke(); c.globalAlpha = 1; }
      const M = hist.map((_, i) => { const w = hist.slice(Math.max(0, i - 19), i + 1); return w.reduce((a, b) => a + b, 0) / w.length; }), P = V.plot(c2, { x: [0, Math.max(50, hist.length)], y: [Math.min(-1.5, ...M.slice(0, 400)), 1.05], xlabel: '에피소드', ylabel: '보상 합' }).axes({ zero: true }); if (M.length > 1) P.line(M.map((v, i) => [i + 1, v]), pal.series[0], 2);
      ui.setRO(`에피소드 ${hist.length}회.  ` + (ok ? `지금의 정책은 ${path.length - 1}걸음 만에 목표에 닿는다` : '지금의 정책은 아직 목표에 닿지 못한다'));
    }
    cv.drag({ down: (x, y) => { const [s, ox] = geo(), i = Math.floor(y / s) * C + Math.floor((x - ox) / s); if (x < ox || x >= ox + s * C || i < 0 || i >= R * C || i === start || i === goal || trap.has(i)) return; wall.has(i) ? wall.delete(i) : wall.add(i); draw(); } });
    reset(); for (let i = 0; i < 12; i++) episode(); draw(); V.onEnv(el, draw);
  });

  /* ===== 5. 양자화 ===== */
  V.register('quantization', el => {
    const ui = V.shell(el, {
      title: '양자화: 실수를 몇 개의 눈금에 맞추기', desc: '가중치 4,000개를 b비트 정수로 바꿨다가 되돌린다. 눈금의 간격은 배율 s = 범위 / (2^(b−1) − 1)이고, 값은 가장 가까운 눈금으로 옮겨진다.',
      how: ['위: 가중치의 분포(회색)와 쓸 수 있는 눈금(파란 선). 빨간 영역은 범위를 벗어나 잘리는 값이다.', '아래: 원래 값(가로)과 되돌린 값(세로)의 계단. 계단이 촘촘할수록 오차가 작다.'],
      try: ['비트를 8에서 2까지 줄이며 오차가 한 비트마다 약 두 배씩 커지는지 본다.', '"이상값 있음"으로 바꾸면 값 하나 때문에 간격이 넓어져 대부분의 가중치가 눈금 몇 개에 몰린다.', '이때 범위를 줄이면 이상값은 잘리지만 나머지의 오차가 크게 줄어, 전체 오차가 오히려 작아지는 지점이 있다.']
    });
    const row = ui.row(1), c1 = ui.canvas(ui.panel(row, '가중치의 분포와 눈금'), 170), c2 = ui.canvas(ui.panel(row, '원래 값 → 되돌린 값'), 200);
    let bits = 4, clip = 1, out = false, W;
    const make = () => { const g = V.rng(11); W = Array.from({ length: 4000 }, () => .12 * V.gauss(g)); if (out) { W[0] = 1.5; W[1] = -1.4; W[2] = 1.3; } }; make();
    ui.slider({ label: '비트 수', min: 2, max: 8, step: 1, value: 4, fmt: v => v, onInput: v => { bits = v; draw(); } }); ui.slider({ label: '범위 (최댓값의 배수)', min: .1, max: 1, step: .05, value: 1, fmt: v => '×' + v.toFixed(2), onInput: v => { clip = v; draw(); } }); ui.toggle({ label: '이상값 있음', value: false, onChange: v => { out = v; make(); draw(); } });
    const rms = (q, s) => Math.sqrt(W.reduce((a, w) => a + (w - V.clamp(Math.round(w / s), -q, q) * s) ** 2, 0) / W.length);
    function draw() {
      const pal = V.pal(), mx = Math.max(...W.map(Math.abs)), q = 2 ** (bits - 1) - 1, rg = mx * clip, s = rg / q, lim = mx * 1.06; c1.size(); c2.size();
      const c = c1.ctx, w = c1.w, h = c1.h - 22, X = v => 8 + (v + lim) / (2 * lim) * (w - 16), NB = 90, H = new Array(NB).fill(0); W.forEach(v => H[Math.min(NB - 1, Math.floor((v + lim) / (2 * lim) * NB))]++); const top = Math.max(...H);
      if (clip < 1) { c.fillStyle = V.rgba(pal.series[1], .13); c.fillRect(X(-lim), 0, X(-rg) - X(-lim), h); c.fillRect(X(rg), 0, X(lim) - X(rg), h); }
      H.forEach((v, i) => { if (!v) return; const y = Math.max(2, Math.sqrt(v / top) * (h - 6)); c.fillStyle = V.rgba(pal.muted, .45); c.fillRect(8 + i * (w - 16) / NB, h - y, (w - 16) / NB - 1, y); });
      c.strokeStyle = V.rgba(pal.series[0], bits > 6 ? .35 : .8); c.lineWidth = 1; for (let k = -q; k <= q; k++) { c.beginPath(); c.moveTo(X(k * s), 0); c.lineTo(X(k * s), h); c.stroke(); } [-lim, 0, lim].forEach((v, i) => text(c, (v / 1.06).toFixed(2), X(v / 1.06), h + 12, { font: SM, color: pal.muted }));
      const P = V.plot(c2, { x: [-lim, lim], y: [-lim, lim], xlabel: '원래 값', ylabel: '되돌린 값' }).axes({ zero: true }); P.line([[-lim, -lim], [lim, lim]], pal.muted, 1, [4, 4]); const L = []; for (let i = 0; i <= 1200; i++) { const v = -lim + 2 * lim * i / 1200; L.push([v, V.clamp(Math.round(v / s), -q, q) * s]); } P.line(L, pal.series[0], 2);
      const sd = Math.sqrt(W.reduce((a, v) => a + v * v, 0) / W.length), used = new Set(W.map(v => V.clamp(Math.round(v / s), -q, q))).size;
      ui.setRO(`눈금 ${2 * q + 1}개 (실제로 쓰인 것 ${used}개), 간격 ${s.toFixed(4)}.  평균 오차(RMS) ${rms(q, s).toFixed(4)} = 가중치 표준편차의 ${(100 * rms(q, s) / sd).toFixed(1)}%.  크기는 float32의 ${(100 * bits / 32).toFixed(0)}%`);
    }
    draw(); V.onEnv(el, draw);
  });

  V.modsReady.push('w8');
})();

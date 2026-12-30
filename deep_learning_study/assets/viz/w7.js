/* 7주차 시각화: 셀프 어텐션(QKV), 문장 어텐션과 마스크, 트랜스포머 블록, 위치 인코딩, LoRA, 이미지 패치 */
(function () {
  'use strict';
  const fmt = V.fmt;
  const text = (ctx, s, x, y, o = {}) => {
    const pal = V.pal();
    ctx.font = o.font || (o.bold ? V.FONT_B : V.FONT); ctx.fillStyle = o.color || pal.text;
    ctx.textAlign = o.align || 'center'; ctx.textBaseline = 'middle'; ctx.fillText(s, x, y); ctx.textBaseline = 'alphabetic';
  };
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const matmul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
  const T_ = A => A[0].map((_, j) => A.map(r => r[j]));

  /* ===== 1. QKV 계산 단계 ===== */
  V.register('qkv', el => {
    const ui = V.shell(el, {
      title: '스케일드 점곱 어텐션: 행렬로 따라가기',
      desc: '토큰 4개(차원 3)의 셀프 어텐션을 단계마다 실제 숫자로 보인다. 질의 하나를 고르면 그 행이 어떻게 계산되는지 강조된다.',
      how: ['위 줄은 입력에서 만든 질의 Q, 키 K, 값 V다(토큰마다 한 행, d_k = 2). 아래 줄은 점수 QKᵀ, √d_k로 나누고 소프트맥스한 가중치 A, 출력 AV다.', '파랑은 양수, 빨강은 음수이고 진할수록 크기가 크다. 강조된 행이 고른 질의의 계산이다.'],
      try: ['질의를 바꿔 가며 점수가 가장 큰 키와 가중치가 가장 큰 칸이 같은지 확인한다.', '점수 배율을 4로 올리면 가중치가 한 칸에 몰리고, 0.1로 내리면 균등해진다. √d_k로 나누는 일이 이 배율을 조절하는 것이다.', 'causal 마스크를 켜면 미래 칸의 점수가 −∞가 되고, 남은 칸의 가중치가 다시 합 1이 된다.']
    });
    const tok = ['그', '배우', '연기', '좋다'];
    const X = [[1, .2, 0], [.8, 1, .1], [.1, .9, .6], [-.4, .3, 1.2]];
    const WQ = [[1.2, -.3], [.1, .9], [-.5, .8]], WK = [[.4, .2], [1.1, .3], [-.2, 1.0]], WV = [[1, 0], [.3, .8], [-.2, 1]];
    const cv = ui.canvas(ui.body, 360, { label: 'QKV 행렬 계산' });
    let row = 0, scale = 1, causal = false;
    ui.select({ label: '질의', options: tok.map((t, i) => [i, t]), value: 0, onChange: v => { row = +v; draw(); } });
    ui.slider({ label: '점수 배율', min: .1, max: 4, step: .1, value: 1, fmt: v => '×' + v.toFixed(1), onInput: v => { scale = v; draw(); } });
    ui.toggle({ label: 'causal 마스크', value: false, onChange: v => { causal = v; draw(); } });
    function grid(ctx, M, x, y, cw, ch, o) {
      const pal = V.pal(), mx = o.max || Math.max(...M.flat().filter(isFinite).map(Math.abs), 1e-6);
      text(ctx, o.title, x + M[0].length * cw / 2, y - (o.cols ? 28 : 14), { bold: true });
      if (o.cols) o.cols.forEach((c, j) => text(ctx, c, x + (j + .5) * cw, y - 10, { font: '11px "Noto Sans KR", sans-serif', color: pal.muted }));
      M.forEach((r, i) => {
        if (o.rows) text(ctx, o.rows[i], x - 6, y + (i + .5) * ch, { align: 'right', font: '11px "Noto Sans KR", sans-serif', color: (o.hl === i) ? pal.accent : pal.muted });
        r.forEach((v, j) => {
          ctx.fillStyle = !isFinite(v) ? pal.surface3 : o.prob ? V.cmapCss('mag', Math.sqrt(v)) : V.cmapCss('div', .5 + .5 * V.clamp(v / mx, -1, 1));
          ctx.fillRect(x + j * cw, y + i * ch, cw - 1.5, ch - 1.5);
          const strong = o.prob ? v > .3 : Math.abs(v / mx) > .75;
          text(ctx, isFinite(v) ? v.toFixed(2) : '−∞', x + (j + .5) * cw, y + (i + .5) * ch, { font: V.MONO, color: isFinite(v) && strong ? (pal.dark ? '#111' : '#fff') : pal.text });
        });
      });
      if (o.hl !== undefined) { ctx.strokeStyle = pal.accent; ctx.lineWidth = 2.2; ctx.strokeRect(x - 1.5, y + o.hl * ch - 1.5, M[0].length * cw + 1.5, ch + 1.5); }
    }
    function draw() {
      const narrow = cv.el.parentElement.clientWidth < 480; cv.hOpt = narrow ? 540 : 364; cv.size();
      const ctx = cv.ctx, W = cv.w;
      const Q = matmul(X, WQ), K = matmul(X, WK), Vv = matmul(X, WV), S = matmul(Q, T_(K));
      const hide = (i, j) => causal && j > i, Z = S.map((r, i) => r.map((v, j) => hide(i, j) ? -Infinity : v * scale / Math.SQRT2));
      const A = Z.map(softmax), O = matmul(A, Vv), S2 = S.map((r, i) => r.map((v, j) => hide(i, j) ? -Infinity : v));
      const ch = 27, y1 = 34, y2 = y1 + 4 * ch + 62, cw = narrow ? Math.min(44, (W - 96) / 6) : 46;
      const g1 = (W - 6 * cw) / (narrow ? 3 : 4);
      grid(ctx, Q, narrow ? g1 * .9 : g1, y1, cw, ch, { title: 'Q (4×2)', rows: tok, hl: row });
      grid(ctx, K, (narrow ? 1.85 : 2) * g1 + 2 * cw, y1, cw, ch, { title: 'K (4×2)', rows: tok });
      grid(ctx, Vv, (narrow ? 2.8 : 3) * g1 + 4 * cw, y1, cw, ch, { title: 'V (4×2)', rows: tok });
      let yEnd;
      if (narrow) {
        const y3 = y2 + 4 * ch + 62, x0 = 36; yEnd = y3 + 4 * ch;
        grid(ctx, S2, x0, y2, cw, ch, { title: '점수 QKᵀ', rows: tok, cols: tok, hl: row });
        grid(ctx, A, x0, y3, cw, ch, { title: '가중치 A', rows: tok, cols: tok, prob: true, hl: row });
        grid(ctx, O, W - 2 * cw - 4, y3, cw, ch, { title: '출력 AV', hl: row });
      } else {
        const g2 = (W - 10 * cw) / 4; yEnd = y2 + 4 * ch;
        grid(ctx, S2, g2, y2, cw, ch, { title: '점수 QKᵀ', rows: tok, cols: tok, hl: row });
        grid(ctx, A, 2 * g2 + 4 * cw, y2, cw, ch, { title: '가중치 A', cols: tok, prob: true, hl: row });
        grid(ctx, O, 3 * g2 + 8 * cw, y2, cw, ch, { title: '출력 AV', hl: row });
      }
      const a = A[row], best = a.indexOf(Math.max(...a));
      text(ctx, `출력("${tok[row]}") = ` + a.map((v, j) => v > .0005 ? `${v.toFixed(2)}·V(${tok[j]})` : null).filter(Boolean).join(' + '), W / 2, yEnd + 26, { font: narrow ? '11px "Noto Sans KR", sans-serif' : V.FONT, color: V.pal().text2 });
      ui.setRO(`"${tok[row]}"이(가) 가장 많이 보는 토큰: "${tok[best]}" (${a[best].toFixed(2)}).  가중치의 합 ${a.reduce((p, q) => p + q, 0).toFixed(2)}`);
    }
    draw(); V.onEnv(el, draw);
  });

  /* ===== 2. 문장 어텐션과 마스크 ===== */
  // 토큰마다 (종류, 가리키는 토큰)을 정해 점수를 손으로 설계한 예시. 학습된 모델의 값이 아니다.
  const SENT = {
    a: { name: '그 배우는 연기가 좋았고 그는 상을 받았다', t: ['그', '배우는', '연기가', '좋았고', '그는', '상을', '받았다', '<pad>'], link: { 0: [[1, 2.5]], 1: [[0, 1], [3, 1]], 2: [[1, 1.8], [3, 1.6]], 3: [[2, 2.6], [1, 1]], 4: [[1, 3.2], [0, 1.2]], 5: [[6, 2.2]], 6: [[4, 2.4], [5, 2.4], [1, 1]] } },
    b: { name: '스토리는 별로지만 음악은 정말 좋다', t: ['스토리는', '별로지만', '음악은', '정말', '좋다', '<pad>', '<pad>'], link: { 0: [[1, 2.6]], 1: [[0, 2.6], [4, 1]], 2: [[4, 2.6]], 3: [[4, 2.8]], 4: [[2, 2.8], [3, 1.6]] } }
  };
  V.register('attention', el => {
    const ui = V.shell(el, {
      title: '문장 속의 어텐션과 마스크',
      desc: '토큰을 누르면 그 토큰(질의)이 다른 토큰에 주는 가중치를 선의 굵기로 보인다. 가중치는 설명을 위해 사람이 설계한 예시이고, 마스크의 효과는 실제 식 그대로 계산한다.',
      how: ['왼쪽: 고른 토큰에서 나가는 선의 굵기와 숫자가 가중치다. 오른쪽: 모든 질의(행)의 가중치 행렬이다.', '패딩 마스크를 끄면 뜻 없는 <pad>에도 가중치가 간다. causal 마스크를 켜면 행렬의 오른쪽 위가 비고 각 행의 합은 여전히 1이다.'],
      try: ['"그는"을 눌러 "배우는"에 가중치가 몰리는지 본다. causal 마스크를 켜도 남아 있는 이유를 생각한다.', '"배우는"을 누르고 causal 마스크를 켠다. 뒤에 오는 "좋았고"에 주던 가중치가 앞쪽 토큰에 다시 나뉜다.', '패딩 마스크를 끄고 켜며 숫자가 어떻게 달라지는지 비교한다.']
    });
    const row = ui.row(2), c1 = ui.canvas(ui.panel(row, '고른 질의의 가중치'), 0, { aspect: .95, minH: 270, maxH: 360 }), c2 = ui.canvas(ui.panel(row, '가중치 행렬 A (행: 질의, 열: 키)'), 0, { aspect: .95, minH: 270, maxH: 360 });
    let key = 'a', sel = 4, causal = false, padm = true;
    ui.select({ label: '문장', options: Object.entries(SENT).map(([k, v]) => [k, v.name]), value: key, onChange: v => { key = v; sel = v === 'a' ? 4 : 4; draw(); } });
    ui.toggle({ label: '패딩 마스크', value: true, onChange: v => { padm = v; draw(); } });
    ui.toggle({ label: 'causal 마스크', value: false, onChange: v => { causal = v; draw(); } });
    function weights() {
      const S = SENT[key], n = S.t.length;
      return S.t.map((_, i) => {
        const z = Array.from({ length: n }, (_, j) => i === j ? .8 : 0); (S.link[i] || []).forEach(([j, v]) => { z[j] = v; });
        return softmax(z.map((v, j) => (padm && S.t[j] === '<pad>') || (causal && j > i) ? -1e9 : v));
      });
    }
    const lab = t => t === '<pad>' ? '⟨pad⟩' : t;
    function draw() {
      const pal = V.pal(), S = SENT[key], n = S.t.length, A = weights(); c1.size(); c2.size();
      const c = c1.ctx, W = c1.w, H = c1.h, y = i => 22 + i * (H - 44) / (n - 1), xl = W * .3, xr = W * .7;
      for (let j = 0; j < n; j++) { const w = A[sel][j]; if (w < .004) continue; c.strokeStyle = V.rgba(pal.accent, .18 + .8 * w); c.lineWidth = .8 + 11 * w; c.beginPath(); c.moveTo(xl + 6, y(sel)); c.lineTo(xr - 6, y(j)); c.stroke(); }
      for (let i = 0; i < n; i++) {
        text(c, lab(S.t[i]), xl, y(i), { align: 'right', bold: i === sel, color: i === sel ? pal.accent : S.t[i] === '<pad>' ? pal.muted : pal.text });
        const w = A[sel][i]; text(c, lab(S.t[i]), xr, y(i), { align: 'left', bold: w > .3, color: w < .004 ? pal.border2 : pal.text }); text(c, w < .0005 ? '0' : w.toFixed(2), W - 4, y(i), { align: 'right', font: V.MONO, color: w > .3 ? pal.accent : pal.muted });
      }
      const m = c2.ctx, left = 62, top = 26, cs = Math.min((c2.w - left - 4) / n, (c2.h - top - 4) / n);
      A.forEach((r, i) => { r.forEach((w, j) => { m.fillStyle = V.cmapCss('mag', Math.sqrt(w)); m.fillRect(left + j * cs, top + i * cs, cs - 1.2, cs - 1.2); }); text(m, lab(S.t[i]), left - 6, top + (i + .5) * cs, { align: 'right', font: '11px "Noto Sans KR", sans-serif', color: i === sel ? pal.accent : pal.text2 }); text(m, lab(S.t[i]).slice(0, 2), left + (i + .5) * cs, top - 10, { font: '10.5px "Noto Sans KR", sans-serif', color: pal.muted }); });
      m.strokeStyle = pal.accent; m.lineWidth = 2; m.strokeRect(left - 1, top + sel * cs - 1, n * cs + .5, cs + .5);
      const top3 = A[sel].map((w, j) => [w, j]).sort((p, q) => q[0] - p[0]).slice(0, 3).filter(p => p[0] > .01);
      ui.setRO(`질의 "${lab(S.t[sel])}": ` + top3.map(([w, j]) => `${lab(S.t[j])} ${w.toFixed(2)}`).join(', ') + `   (행의 합 ${A[sel].reduce((p, q) => p + q, 0).toFixed(2)})`);
    }
    c1.drag({ down: (x, y) => { const n = SENT[key].t.length; sel = V.clamp(Math.round((y - 22) / ((c1.h - 44) / (n - 1))), 0, n - 1); draw(); } });
    draw(); V.onEnv(el, draw);
  });

  /* ===== 3. 트랜스포머 블록 ===== */
  const num = n => Math.round(n).toLocaleString('en-US');
  V.register('transformer-block', el => {
    const ui = V.shell(el, {
      title: '트랜스포머 블록: 무엇이 어디로 흐르는가',
      desc: '블록 하나의 데이터 흐름이다. 상자를 누르면 하는 일, 출력 형상, 파라미터 수가 나온다. 슬라이더로 모델의 크기를 바꾼다.',
      how: ['왼쪽: 아래에서 위로 흐른다. 바깥쪽 굵은 선이 잔차 연결(지름길)이고, ⊕에서 더해진다.', '오른쪽: 파라미터가 어디에 있는지 보여 주는 막대다. 토큰 임베딩은 출력층과 공유한다고 본다.'],
      try: ['헤드 수를 바꿔도 파라미터 수가 변하지 않는 것을 확인한다.', '차원 d를 두 배로 하면 블록의 파라미터가 약 네 배가 된다.', 'Post-LN으로 바꾸면 지름길 위에 LN이 놓인다. 입력이 그대로 끝까지 전달되지 않는다.', 'GPT-2 small(d = 768, h = 12, 12층)에 맞추면 전체가 약 1억 2,400만 개가 된다.']
    });
    const row = ui.row(2), c1 = ui.canvas(ui.panel(row, '블록의 데이터 흐름'), 430), p2 = ui.panel(row, '파라미터의 위치'), c2 = ui.canvas(p2, 190);
    const info = document.createElement('div'); info.style.cssText = 'font-size:13.5px;line-height:1.75;margin-top:10px;min-height:120px'; p2.appendChild(info);
    let d = 256, h = 8, L = 6, pre = true, sel = 'mha', boxes = [];
    ui.select({ label: '정규화 위치', options: [['pre', 'Pre-LN (요즘)'], ['post', 'Post-LN (원 논문)']], value: 'pre', onChange: v => { pre = v === 'pre'; draw(); } });
    ui.slider({ label: '차원 d', min: 0, max: 5, step: 1, value: 2, fmt: v => [64, 128, 256, 512, 768, 1024][v], onInput: v => { d = [64, 128, 256, 512, 768, 1024][v]; draw(); } });
    ui.slider({ label: '헤드 h', min: 0, max: 4, step: 1, value: 3, fmt: v => [1, 2, 4, 8, 16][v], onInput: v => { h = [1, 2, 4, 8, 16][v]; draw(); } });
    ui.slider({ label: '블록 수 L', min: 1, max: 24, step: 1, value: 6, fmt: v => v, onInput: v => { L = v; draw(); } });
    const VOC = 50257, TM = 1024;
    const DESC = {
      in: () => ['입력', `토큰마다 길이 ${d}인 벡터. 형상 (T, ${d}). 첫 블록에는 토큰 임베딩 + 위치 정보가 들어온다.`, 0],
      ln1: () => ['층 정규화', `토큰마다 벡터의 평균을 0, 분산을 1로 맞추고 γ, β를 적용한다. 형상은 그대로 (T, ${d}).`, 2 * d],
      mha: () => ['멀티헤드 어텐션', `토큰끼리 정보를 섞는다. 헤드 ${h}개가 각각 ${d / h}차원에서 따로 본다. 가중치 (${h}, T, T), 출력 (T, ${d}).`, 4 * d * d + 4 * d],
      add1: () => ['더하기 (잔차)', '어텐션의 출력을 지름길로 온 입력에 더한다. 파라미터가 없다.', 0],
      ln2: () => ['층 정규화', `FFN 쪽의 층 정규화. 형상 (T, ${d}).`, 2 * d],
      ffn: () => ['FFN', `토큰마다 따로 ${d} → ${4 * d} → ${d}. 가운데에 GELU. 토큰끼리는 섞이지 않는다.`, 8 * d * d + 5 * d],
      add2: () => ['더하기 (잔차)', 'FFN의 출력을 더한다. 이 결과가 다음 블록의 입력이다.', 0],
      out: () => ['출력', `형상 (T, ${d}). 입력과 같으므로 블록을 몇 개든 쌓을 수 있다.`, 0]
    };
    function draw() {
      const pal = V.pal(); c1.size(); c2.size(); const c = c1.ctx, W = c1.w, H = c1.h, x = W * .46, bw = Math.min(170, W * .5), sx = x + bw / 2 + 30;
      const seq = pre ? ['in', 'ln1', 'mha', 'add1', 'ln2', 'ffn', 'add2', 'out'] : ['in', 'mha', 'add1', 'ln1', 'ffn', 'add2', 'ln2', 'out'];
      const Y = {}; seq.forEach((k, i) => { Y[k] = H - 22 - i * (H - 44) / 7; }); boxes = [];
      c.strokeStyle = pal.text2; c.lineWidth = 1.5; for (let i = 0; i + 1 < seq.length; i++) V.arrowPx(c, x, Y[seq[i]] - 14, x, Y[seq[i + 1]] + 15, pal.text2, 1.4, 6);
      const skip = (from, to) => { const y0 = Y[from] - 22, y1 = Y[to]; c.strokeStyle = pal.accent; c.lineWidth = 3; c.beginPath(); c.moveTo(x, y0); c.lineTo(sx, y0); c.lineTo(sx, y1); c.lineTo(x + 18, y1); c.stroke(); V.arrowPx(c, x + 24, y1, x + 13, y1, pal.accent, 3, 8); };
      skip('in', 'add1'); skip(pre ? 'add1' : 'ln1', 'add2');
      text(c, '지름길', sx + 6, (Y.in + Y.add1) / 2, { align: 'left', font: '11px "Noto Sans KR", sans-serif', color: pal.accent });
      const names = { in: '입력 x', ln1: 'LN', mha: '멀티헤드 어텐션', ln2: 'LN', ffn: 'FFN', out: '출력 (다음 블록으로)' };
      seq.forEach(k => {
        const y = Y[k], on = k === sel;
        if (k.startsWith('add')) { c.beginPath(); c.arc(x, y, 12, 0, 7); c.fillStyle = on ? pal.accentSoft : pal.surface; c.fill(); c.strokeStyle = on ? pal.accent : pal.text2; c.lineWidth = on ? 2.4 : 1.5; c.stroke(); text(c, '+', x, y + 1, { bold: true }); boxes.push([k, x - 16, y - 16, 32, 32]); return; }
        if (k === 'in' || k === 'out') { text(c, names[k], x, y, { bold: on, color: on ? pal.accent : pal.text }); boxes.push([k, x - bw / 2, y - 14, bw, 28]); return; }
        const w = k.startsWith('ln') ? bw * .55 : bw; c.fillStyle = on ? pal.accentSoft : pal.surface2; c.strokeStyle = on ? pal.accent : pal.border2; c.lineWidth = on ? 2.4 : 1.3;
        c.beginPath(); c.rect(x - w / 2, y - 15, w, 30); c.fill(); c.stroke(); text(c, names[k], x, y, { bold: !k.startsWith('ln') }); boxes.push([k, x - w / 2, y - 15, w, 30]);
      });
      const att = L * (4 * d * d + 4 * d), ff = L * (8 * d * d + 5 * d), ln = L * 4 * d + 2 * d, emb = VOC * d + TM * d, tot = att + ff + ln + emb;
      const b = c2.ctx, rows = [['임베딩 (어휘 50,257 + 위치 1,024)', emb, 2], [`어텐션 × ${L}`, att, 0], [`FFN × ${L}`, ff, 1], ['층 정규화', ln, 4]];
      rows.forEach(([n, v, k], i) => { const y = 14 + i * 44, w = (c2.w - 8) * v / tot; text(b, n, 2, y, { align: 'left', font: '12px "Noto Sans KR", sans-serif' }); text(b, `${num(v)} (${(100 * v / tot).toFixed(1)}%)`, c2.w - 2, y, { align: 'right', font: V.MONO, color: pal.text2 }); b.fillStyle = pal.surface3; b.fillRect(2, y + 11, c2.w - 8, 12); b.fillStyle = pal.series[k]; b.fillRect(2, y + 11, Math.max(1.5, w), 12); });
      const [t, s, p] = DESC[sel](); info.innerHTML = `<b>${t}</b><br>${s}<br><span class="muted">파라미터 ${p ? num(p) + '개 (블록 하나)' : '없음'}</span>`;
      ui.setRO(`블록 하나 ${num(12 * d * d + 13 * d)}개,  전체 ${num(tot)}개 (약 ${(tot / 1e6).toFixed(1)}M)`);
    }
    c1.drag({ down: (px, py) => { const b = boxes.find(([, x, y, w, hh]) => px >= x - 4 && px <= x + w + 4 && py >= y - 4 && py <= y + hh + 4); if (b) { sel = b[0]; draw(); } } });
    draw(); V.onEnv(el, draw);
  });

  /* ===== 4. 위치 인코딩 ===== */
  V.register('pos-encoding', el => {
    const ui = V.shell(el, {
      title: '사인파 위치 인코딩', desc: '왼쪽은 위치(세로)마다 더해지는 벡터(가로)이고, 오른쪽은 고른 위치의 벡터와 다른 모든 위치의 벡터를 점곱한 값이다.',
      how: ['왼쪽 그림의 한 행이 한 위치의 인코딩이다. 파랑은 양수, 빨강은 음수다. 왼쪽 차원은 위치가 바뀔 때마다 빠르게, 오른쪽 차원은 천천히 변한다.', '오른쪽 곡선의 꼭대기는 언제나 고른 위치에 있고, 모양은 위치를 바꿔도 같다. 점곱이 두 위치의 간격에만 의존하기 때문이다.'],
      try: ['위치를 옮기며 오른쪽 곡선이 모양을 유지한 채 평행이동하는지 본다.', '밑을 100으로 줄이면 모든 차원이 빠르게 진동해, 먼 위치끼리 점곱이 다시 커져 헷갈리기 시작한다.', '차원을 8로 줄이면 위치를 구별하는 정보가 줄어 곡선이 울퉁불퉁해진다.']
    });
    const row = ui.row(2), c1 = ui.canvas(ui.panel(row, '인코딩 (행: 위치 0~63, 열: 차원)'), 300), c2 = ui.canvas(ui.panel(row, '고른 위치와의 점곱'), 300);
    let d = 64, pos = 20, base = 10000; const T = 64;
    ui.slider({ label: '위치', min: 0, max: 63, step: 1, value: 20, fmt: v => v, onInput: v => { pos = v; draw(); } });
    ui.slider({ label: '차원 d', min: 1, max: 5, step: 1, value: 4, fmt: v => 2 ** (v + 2), onInput: v => { d = 2 ** (v + 2); draw(); } });
    ui.select({ label: '밑', options: [[100, '100'], [10000, '10,000 (논문)']], value: 10000, onChange: v => { base = +v; draw(); } });
    const pe = p => Array.from({ length: d }, (_, i) => { const w = 1 / base ** (2 * Math.floor(i / 2) / d); return i % 2 ? Math.cos(p * w) : Math.sin(p * w); });
    function draw() {
      const pal = V.pal(); c1.size(); c2.size(); const E = Array.from({ length: T }, (_, p) => pe(p)), c = c1.ctx, l = 26, cw = (c1.w - l - 2) / d, ch = (c1.h - 22) / T;
      E.forEach((r, p) => r.forEach((v, i) => { c.fillStyle = V.cmapCss('div', .5 + .5 * v); c.fillRect(l + i * cw, p * ch, cw + .6, ch + .6); }));
      c.strokeStyle = pal.text; c.lineWidth = 2; c.strokeRect(l, pos * ch - 1, d * cw, ch + 2); [0, 20, 40, 60].forEach(p => text(c, p, l - 5, (p + .5) * ch, { align: 'right', font: '10.5px sans-serif', color: pal.muted }));
      text(c, '차원 0', l, c1.h - 9, { align: 'left', font: '10.5px "Noto Sans KR", sans-serif', color: pal.muted }); text(c, `차원 ${d - 1}`, c1.w - 2, c1.h - 9, { align: 'right', font: '10.5px "Noto Sans KR", sans-serif', color: pal.muted });
      const dot = E.map(r => r.reduce((s, v, i) => s + v * E[pos][i], 0)), P = V.plot(c2, { x: [0, 63], y: [Math.min(-2, ...dot) * 1.05, d / 2 * 1.08], xlabel: '위치', ylabel: '점곱' }).axes({ zero: true });
      P.line(dot.map((v, i) => [i, v]), pal.series[0], 2.4); P.line([[pos, Math.min(-2, ...dot)], [pos, d / 2]], pal.series[1], 1.4, [4, 4]);
      ui.setRO(`위치 ${pos}: 자기 자신과의 점곱 ${(d / 2).toFixed(1)}, 옆 칸 ${dot[Math.min(63, pos + 1)].toFixed(1)}, 10칸 떨어진 곳 ${dot[pos + 10 < T ? pos + 10 : pos - 10].toFixed(1)}`);
    }
    draw(); V.onEnv(el, draw);
  });

  /* ===== 5. LoRA ===== */
  V.register('lora', el => {
    const ui = V.shell(el, {
      title: 'LoRA: 바꿀 양을 좁은 행렬 두 개로 나타낸다', desc: '미세조정으로 가중치를 바꿔야 할 양 ΔW(16×16)를 두 행렬의 곱 BA로 근사한다. ΔW는 랭크 3짜리 변화에 작은 잡음을 더해 만든 예시다.',
      how: ['왼쪽부터 목표 ΔW, 랭크 r로 만든 최선의 근사 BA, 남은 오차다. 파랑은 양수, 빨강은 음수다.', '아래 숫자는 실제 크기의 층(d × d)에서 학습할 파라미터 수를 비교한 것이다.'],
      try: ['r을 1부터 늘리며 오차가 언제 급히 줄어드는지 본다. ΔW의 진짜 랭크인 3에서 거의 사라진다.', '차원 d를 4,096으로 올리면 r = 8인 LoRA는 전체의 0.4%만 학습한다.', '잡음을 키우면 r을 늘려야만 오차가 준다. 바꿔야 할 양이 저랭크가 아니면 LoRA도 한계가 있다.']
    });
    const row = ui.row(3), cs = ['목표 ΔW', 'BA (랭크 r)', '오차 ΔW − BA'].map(t => ui.canvas(ui.panel(row, t), 0, { aspect: 1, minH: 120, maxH: 230 }));
    const N = 16; let r = 2, noise = .1, dim = 768;
    ui.slider({ label: '랭크 r', min: 1, max: 16, step: 1, value: 2, fmt: v => v, onInput: v => { r = v; draw(); } });
    ui.slider({ label: '잡음', min: 0, max: 1, step: .05, value: .1, fmt: v => v.toFixed(2), onInput: v => { noise = v; draw(); } });
    ui.select({ label: '층의 차원 d', options: [[768, '768'], [2048, '2,048'], [4096, '4,096']], value: 768, onChange: v => { dim = +v; draw(); } });
    function target() { const g = V.rng(7), U = Array.from({ length: 3 }, () => Array.from({ length: N }, () => V.gauss(g))), Vv = Array.from({ length: 3 }, () => Array.from({ length: N }, () => V.gauss(g))); return Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => [1, .7, .5].reduce((s, a, k) => s + a * U[k][i] * Vv[k][j], 0) + noise * V.gauss(g))); }
    function lowrank(M, k) {                                 // 거듭제곱 반복으로 특잇값을 하나씩 뺀다
      const R = M.map(q => q.slice()), A = M.map(q => q.map(() => 0)), g = V.rng(3);
      for (let t = 0; t < k; t++) { let v = Array.from({ length: N }, () => V.gauss(g)), u; for (let it = 0; it < 60; it++) { u = R.map(q => q.reduce((s, a, j) => s + a * v[j], 0)); const nu = Math.hypot(...u) || 1; u = u.map(a => a / nu); v = v.map((_, j) => R.reduce((s, q, i) => s + q[j] * u[i], 0)); const nv = Math.hypot(...v) || 1; if (it < 59) v = v.map(a => a / nv); } for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { A[i][j] += u[i] * v[j]; R[i][j] -= u[i] * v[j]; } }
      return [A, R];
    }
    const fro = M => Math.sqrt(M.flat().reduce((s, v) => s + v * v, 0));
    function draw() {
      const M = target(), [A, R] = lowrank(M, r), mx = Math.max(...M.flat().map(Math.abs));
      [M, A, R].forEach((X, k) => { const cv = cs[k]; cv.size(); const s = Math.min(cv.w, cv.h) / N, ox = (cv.w - s * N) / 2; X.forEach((q, i) => q.forEach((v, j) => { cv.ctx.fillStyle = V.cmapCss('div', .5 + .5 * V.clamp(v / mx, -1, 1)); cv.ctx.fillRect(ox + j * s, i * s, s - .7, s - .7); })); });
      const full = dim * dim, lo = 2 * dim * r; ui.setRO(`남은 오차 ${(100 * fro(R) / fro(M)).toFixed(1)}%.  d = ${num(dim)}인 층: 전체 ${num(full)}개, LoRA 2dr = ${num(lo)}개 (${(100 * lo / full).toFixed(2)}%)`);
    }
    draw(); V.onEnv(el, draw);
  });

  /* ===== 6. 이미지 패치 토큰 ===== */
  V.register('vit-patches', el => {
    const ui = V.shell(el, {
      title: '이미지를 패치 토큰으로 자르기', desc: '224×224 이미지를 P×P 조각으로 잘라 한 줄로 펴면 토큰의 열이 된다. 패치를 누르면 몇 번째 토큰인지 보인다.',
      how: ['왼쪽: 원본 위의 격자. 강조된 칸이 고른 패치다. 오른쪽: 왼쪽 위부터 차례로 편 토큰의 열(앞부분).', '트랜스포머에게 이미지는 이 토큰의 열이다. 어떤 패치가 위아래로 이웃했는지는 위치 임베딩으로 배워야 한다.'],
      try: ['패치 크기를 32 → 16 → 8로 줄이면 토큰 수가 네 배씩 늘고, 어텐션 행렬은 열여섯 배씩 커진다.', '세로로 붙어 있는 두 패치를 차례로 눌러 번호가 얼마나 떨어져 있는지 본다.']
    });
    const row = ui.row(2), c1 = ui.canvas(ui.panel(row, '원본과 패치 격자'), 0, { aspect: 1, minH: 200, maxH: 320 }), c2 = ui.canvas(ui.panel(row, '토큰의 열 (행을 바꿔 가며 표시)'), 0, { aspect: 1, minH: 200, maxH: 320 });
    let P = 32, sel = 24;
    ui.select({ label: '패치 크기 P', options: [[56, '56'], [32, '32 (ViT-B/32)'], [16, '16 (ViT-B/16)'], [8, '8']], value: 32, onChange: v => { const o = 224 / P, y = Math.floor(sel / o) / o, x = (sel % o) / o; P = +v; const n = 224 / P; sel = Math.floor(y * n) * n + Math.floor(x * n); draw(); } });
    const img = document.createElement('canvas'); img.width = img.height = 224;
    (function () { const g = img.getContext('2d'); let q = g.createLinearGradient(0, 0, 0, 140); q.addColorStop(0, '#7db4e8'); q.addColorStop(1, '#dcebf7'); g.fillStyle = q; g.fillRect(0, 0, 224, 140); g.fillStyle = '#f5cf57'; g.beginPath(); g.arc(178, 42, 20, 0, 7); g.fill(); g.fillStyle = '#5f7f9f'; g.beginPath(); g.moveTo(0, 140); g.lineTo(60, 70); g.lineTo(110, 140); g.fill(); g.fillStyle = '#7893ad'; g.beginPath(); g.moveTo(70, 140); g.lineTo(140, 84); g.lineTo(224, 140); g.fill(); g.fillStyle = '#6fa35c'; g.fillRect(0, 138, 224, 86); g.fillStyle = '#c9b08a'; g.beginPath(); g.moveTo(96, 224); g.lineTo(112, 160); g.lineTo(126, 160); g.lineTo(158, 224); g.fill(); g.fillStyle = '#d9604c'; g.fillRect(40, 124, 56, 44); g.fillStyle = '#8c3b2e'; g.beginPath(); g.moveTo(32, 126); g.lineTo(68, 96); g.lineTo(104, 126); g.fill(); g.fillStyle = '#fff3d6'; g.fillRect(50, 134, 13, 13); g.fillRect(74, 134, 13, 13); g.fillStyle = '#5a3a24'; g.fillRect(61, 150, 13, 18); g.fillStyle = '#5b4630'; g.fillRect(180, 130, 9, 34); g.fillStyle = '#3f7d43'; g.beginPath(); g.arc(184, 116, 24, 0, 7); g.fill(); })();
    function draw() {
      const pal = V.pal(); c1.size(); c2.size(); const n = 224 / P, s = Math.min(c1.w, c1.h), k = s / 224, a = c1.ctx, b = c2.ctx; a.imageSmoothingEnabled = b.imageSmoothingEnabled = true;
      a.drawImage(img, 0, 0, s, s); a.strokeStyle = 'rgba(255,255,255,.75)'; a.lineWidth = P < 16 ? .5 : 1; for (let i = 0; i <= n; i++) { a.beginPath(); a.moveTo(i * P * k, 0); a.lineTo(i * P * k, s); a.moveTo(0, i * P * k); a.lineTo(s, i * P * k); a.stroke(); }
      const sx = sel % n, sy = Math.floor(sel / n); a.strokeStyle = pal.series[1]; a.lineWidth = 3; a.strokeRect(sx * P * k, sy * P * k, P * k, P * k);
      const per = P >= 56 ? 4 : P >= 32 ? 7 : 9, gap = 4, t = (Math.min(c2.w, c2.h) - gap * (per - 1)) / per - 2, rows = Math.floor((c2.h + 2) / (t + 16)), page = per * rows, st = Math.floor(sel / page) * page;
      for (let i = 0; i < page && st + i < n * n; i++) { const id = st + i, x = (i % per) * (t + gap) + 2, y = Math.floor(i / per) * (t + 16) + 2; b.drawImage(img, (id % n) * P, Math.floor(id / n) * P, P, P, x, y, t, t); if (id === sel) { b.strokeStyle = pal.series[1]; b.lineWidth = 3; b.strokeRect(x, y, t, t); } text(b, id, x + t / 2, y + t + 8, { font: '10px sans-serif', color: id === sel ? pal.series[1] : pal.muted }); }
      ui.setRO(`토큰 ${n}×${n} = ${num(n * n)}개, 토큰 하나 = ${P}×${P}×3 = ${num(P * P * 3)}개의 수.  어텐션 행렬 ${num((n * n) ** 2)}칸.  고른 패치: ${sel}번 (${sy + 1}행 ${sx + 1}열)`);
    }
    c1.drag({ down: (x, y) => { const s = Math.min(c1.w, c1.h), n = 224 / P; if (x < s && y < s) { sel = Math.floor(y / s * n) * n + Math.floor(x / s * n); draw(); } } });
    draw(); V.onEnv(el, draw);
  });

  V.modsReady.push('w7');
})();

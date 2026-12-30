/* 7주차 시각화: 셀프 어텐션 계산(QKV), 문장 어텐션과 마스크 */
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

  V.modsReady.push('w7');
})();

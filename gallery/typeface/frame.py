# -*- coding: utf-8 -*-
"""글자틀 — 굵기를 알고 자리를 나눈다.

1세대 hangul.py 의 가장 큰 결함: **세로 자리값이 전부 상수**였다.
획 굵기 34 에서 눈으로 맞춘 숫자라, 읽히는 굵기(58~70)로 올리면
속공간이 무너진다 (획 69 에서 속공간의 44% 가 획보다 좁아졌다).

2세대는 세로를 **예산으로 나눈다.**
  · 자모마다 '세로로 최소 몇 w 가 필요한가' 를 선언한다 (NEED).
    ㄹ 은 가로줄기 셋 + 속공간 둘 = 5w, ㅎ 은 꼭지+줄기+고리 = 5.6w.
  · 띠(band) 들이 그 최소를 먼저 가져가고, 남는 높이를 grow 비율로 나눈다.
  · 모자라면 비례로 줄이고, 검사기가 잡아낸다.

가로(x) 는 1세대가 Pretendard 실측으로 맞춘 값을 그대로 쓴다.
세로만 다시 짠다.

기준: Pretendard 는 속공간 최소변이 획 굵기의 0.78배 아래로 내려가지
않는다 (표본 1200자, 94%가 1.0배 이상, 중앙값 1.55배).
"""

import hangul
import skel

A = 880.0                     # 자폭
TOP = hangul.TOP * A          # 796
BOT = hangul.BOT * A          # -75
LEFT = hangul.LEFT
RIGHT = hangul.RIGHT

# 자모가 세로로 요구하는 최소 먹물 높이 = A + B x (속공간 하한).
# 눈대중이 아니라 역산이다. 예를 들어 ㅂ 은
#   아래 속공간 = 0.47h - hw >= floor x w  ->  먹물 >= 3.0 + 2.13 x floor
# 속공간 하한은 성격마다 다르다:
#   본문 고딕 0.78 (Pretendard 실측 하한 0.85, 나눔고딕 0.81)
#   손글씨   0.55 (개구 0.70, 나눔붓 0.66, 나눔펜 0.40)
#   임팩트   0.18 (Black Han Sans 실측 0.18)
NEED_AB = {
    'ㄱ': (2.40, 0.00), 'ㄴ': (2.40, 0.00), 'ㄷ': (2.00, 1.00),
    'ㄹ': (3.20, 2.30), 'ㅁ': (2.20, 1.00), 'ㅂ': (3.00, 2.13),
    'ㅅ': (2.60, 0.00), 'ㅇ': (2.20, 1.00), 'ㅈ': (3.60, 0.00),
    'ㅊ': (4.60, 0.00), 'ㅋ': (2.77, 1.89), 'ㅌ': (3.20, 2.30),
    'ㅍ': (2.20, 1.00), 'ㅎ': (5.10, 1.00),
}

FLOOR = 0.78                  # 속공간 하한 (w 배수) — 기본값은 본문 고딕
GAP = 1.00                    # 요소 사이 최소 틈 (w 배수)
TICK = 1.15                   # 짧은기둥 최소 길이 (w 배수)


def _one(key, floor):
    a, b = NEED_AB.get(key, (2.5, 1.0))
    return a + b * floor


def need(key, st=None):
    floor = (st or {}).get('floor', FLOOR)
    if key in skel.PAIRS:
        a, b = skel.PAIRS[key]
        return max(_one(a, floor), _one(b, floor))
    return _one(key, floor)


def bands(lo, hi, items):
    """위에서 아래로 띠를 나눈다. items = [(최소높이, 늘림비중), ...]

    최소의 합이 공간을 넘으면 비례로 줄인다 (검사기가 경고한다).
    돌려주는 값은 items 순서대로 (y0, y1).
    """
    total = hi - lo
    base = sum(m for m, _ in items)
    if base > total and base > 0:
        k = total / base
        sizes = [m * k for m, _ in items]
    else:
        extra = total - base
        gw = sum(g for _, g in items) or 1.0
        sizes = [m + extra * g / gw for m, g in items]
    out, y = [], hi
    for s in sizes:
        out.append((y - s, y))
        y -= s
    return out


# ── 짜임 ───────────────────────────────────────────────────────────
def _p(st):
    """성격에서 글자틀 값을 꺼낸다."""
    return (st.get('gap', GAP), st.get('tick', TICK),
            st.get('top', hangul.TOP) * A, st.get('bot', hangul.BOT) * A)


def layout(ch, st):
    parts = hangul.decompose(ch)
    if not parts:
        return None
    cho, jung, jong = parts
    w = st['w']
    hw = w * st.get('hw', 1.0)
    form = hangul.V_FORMS[jung]
    k = form['kind']
    has = bool(jong)
    elems = []

    if k == 'V':
        return _vert(cho, jung, jong, form, st, w, hw)
    if k == 'H':
        return _horz(cho, jung, jong, form, st, w, hw)
    return _mixed(cho, jung, jong, form, st, w, hw)


def _vert(cho, jung, jong, form, st, w, hw):
    """가로모임 — 기둥이 오른쪽. 세로 여유가 넉넉한 짜임."""
    gap, tick, TOPy, BOTy = _p(st)
    cho_top = st.get('cho_top', 0.895) * A

    has = bool(jong)
    elems = []
    if has:
        jb, gb, cb = bands(BOTy, TOPy, [
            (need(cho, st) * w, 1.0),
            (gap * w, 0.30),
            (need(jong, st) * w, 0.85),
        ][::-1])[::-1] if False else bands(BOTy, TOPy, [
            (need(cho, st) * w, 1.0),          # 위: 초성
            (gap * w, 0.30),               # 틈
            (need(jong, st) * w, 0.85),        # 아래: 받침
        ])
        cho_box = (LEFT * A, jb[0], form['cho_r'] * A, jb[1])
        jtop = cb[1]
        y0, y1 = jtop + gap * w * 0.55, TOPy
        jong_box = (hangul.JONG_X[hangul.JONG_GROUP[jung]][0] * A, BOTy,
                    hangul.JONG_X[hangul.JONG_GROUP[jung]][1] * A, cb[1])
    else:
        # 민글자: Pretendard 실측 0.101 ~ 0.805
        cy = st.get('cho_v', (0.101, 0.805))
        cho_box = (LEFT * A, cy[0] * A, form['cho_r'] * A, cy[1] * A)
        y0, y1 = BOTy, TOPy
        jong_box = None

    for x in form['stems']:
        elems.append(('stem', x * A, y0, y1))
    elems += _bars(form, y0, y1)
    return {'cho': (cho, cho_box), 'jung': elems,
            'jong': (jong, jong_box) if has else None}


def _bars(form, y0, y1, shift=0.0, scale=1.0):
    out = []
    stems = form['stems']
    for d, h in form['bars']:
        yy = y0 + (y1 - y0) * (h * scale)
        if d > 0:
            out.append(('bar', stems[0] * A, RIGHT * A, yy))
        elif d < 0:
            out.append(('bar', (form['reach'] + shift) * A, stems[0] * A, yy))
        else:
            out.append(('bar', stems[0] * A, stems[1] * A, yy))
    return out


def _horz(cho, jung, jong, form, st, w, hw):
    """세로모임 — 가로줄기가 아래. 세로가 가장 빡빡한 짜임."""
    gap, tick, TOPy, BOTy = _p(st)
    cho_top = st.get('cho_top', 0.895) * A

    has = bool(jong)
    down = form['tick'] < 0
    flat = form['tick'] == 0
    vneed = hw + (0 if flat else tick * w)
    top = cho_top
    bot = BOTy if (has or not down) else st.get('desc', -0.105) * A

    if has:
        cb, g1, vb, g2, jb = bands(BOTy, top, [
            (need(cho, st) * w, 1.0),
            (gap * w, 0.22),
            (vneed, 0.30),
            (gap * w, 0.22),
            (need(jong, st) * w, 0.85),
        ])
    else:
        cb, g1, vb = bands(bot, top, [
            (need(cho, st) * w, 1.0),
            (gap * w, 0.25),
            (vneed, 0.55),
        ])
        jb = None

    elems = []
    x0, x1 = hangul.H_SPAN[0] * A, hangul.H_SPAN[1] * A
    if flat:
        bar_y = (vb[0] + vb[1]) / 2
    elif down:
        bar_y = vb[1] - hw / 2
    else:
        bar_y = vb[0] + hw / 2
    elems.append(('bar', x0, x1, bar_y))
    for t in form['at']:
        xx = x0 + (x1 - x0) * t
        if down:
            elems.append(('tick', xx, vb[0], bar_y))
        elif not flat:
            elems.append(('tick', xx, bar_y, vb[1]))

    cx0, cx1 = hangul.CHO_X_H[has]
    cho_box = (cx0 * A, cb[0], cx1 * A, cb[1])
    jong_box = None
    if has:
        gx = hangul.JONG_X[hangul.JONG_GROUP[jung]]
        jong_box = (gx[0] * A, BOTy, gx[1] * A, jb[1])
    return {'cho': (cho, cho_box), 'jung': elems,
            'jong': (jong, jong_box) if has else None}


def _mixed(cho, jung, jong, form, st, w, hw):
    """섞임모임 — 가로줄기는 왼쪽 아래, 기둥은 오른쪽.

    ㅝ·ㅞ 의 왼쪽 곁줄기는 초성의 내려오는 다리를 가로지르기 쉽다.
    1세대는 빈 띠를 '찾아' 끼워 넣다가 자리가 없으면 초성 위에 얹어 버렸다.
    2세대는 곁줄기에 **제 띠를 미리 배정**한다. 자리는 언제나 있다.
    """
    gap, tick, TOPy, BOTy = _p(st)
    cho_top = st.get('cho_top', 0.895) * A

    has = bool(jong)
    hform = hangul.V_FORMS[form['h']]
    vform = hangul.V_FORMS[form['v']]
    down = hform['tick'] < 0
    flat = hform['tick'] == 0
    vneed = hw + (0 if flat else tick * w * 0.85)
    if down and not jong:
        # 민글자의 ㅜ 는 짧은기둥이 길다. Pretendard '뭬' 는 가로줄기가 0.40 자폭,
        # 기둥이 거기서 베이스라인까지 내려온다. 굵기로만 정하면 너무 짧아진다.
        vneed = max(vneed, hw + 0.30 * A)
    lefts = [h for d, h in vform['bars'] if d < 0]
    nl = len(lefts)
    top = cho_top

    # ㅝ·ㅞ 의 왼쪽 곁줄기는 ㅜ **가로줄기 아래**, 짧은기둥 옆에 온다.
    # Pretendard·나눔고딕 '뭬' 를 래스터로 떠 보면 둘 다 그렇다.
    #     ####################. .###   <- ㅜ 가로줄기
    #               ###.         .###  <- ㅜ 짧은기둥
    #               ###.  ###########  <- ㅔ 곁줄기 (가로줄기 아래)
    # 그러므로 ㅜ 계열에서는 곁줄기에 따로 띠를 내주지 않는다.
    # ㅡ 계열(ㅢ)과 ㅗ 계열(ㅘㅙㅚ)만 위쪽 빈 띠를 쓴다.
    side_below = down and nl > 0
    items = [(need(cho, st) * w, 1.0), (gap * w, 0.22)]
    i_side = None
    if nl and not side_below:
        i_side = len(items)
        items.append((nl * hw + (nl - 1) * gap * w, 0.12))
        items.append((gap * w, 0.22))
    i_v = len(items)
    items.append((vneed, 0.25))
    if has:
        items.append((gap * w, 0.22))
        items.append((need(jong, st) * w, 0.85))
    # ㅜ 계열 민글자에서는 짧은기둥이 **베이스라인에서 멈춘다.**
    # Pretendard '뭬' 실측: 가로줄기 0.40 자폭 · 짧은기둥 0.40 ~ 0 · 곁줄기 0.24.
    # 띠를 글자틀 바닥까지 내리면 ㅜ 가 통째로 가라앉아 곁줄기 자리까지 눌린다.
    band_bot = 0.0 if (down and not has) else BOTy
    bb = bands(band_bot, top, items)
    cb, vb = bb[0], bb[i_v]
    jb = bb[-1] if has else None

    stems = list(vform['stems'])
    sy0 = (jb[1] + gap * w * 0.55) if has else BOTy
    elems = [('stem', x * A, sy0, TOPy) for x in stems]

    bar_x1 = (min(stems) - hangul.M_GAP) * A
    bx0 = (hangul.H_SPAN[0] - 0.01) * A
    if flat:
        bar_y = (vb[0] + vb[1]) / 2
    elif down:
        bar_y = vb[1] - hw / 2
    else:
        bar_y = vb[0] + hw / 2
    elems.append(('bar', bx0, bar_x1, bar_y))
    for t in hform['at']:
        tx = bx0 + (bar_x1 - bx0) * (0.34 if len(hform['at']) == 1 else t)
        if down:
            elems.append(('tick', tx, vb[0], bar_y))
        elif not flat:
            elems.append(('tick', tx, bar_y, vb[1]))

    # 오른쪽·연결형 곁줄기는 기둥 사이에 그대로
    for d, h in vform['bars']:
        if d < 0:
            continue
        yy = sy0 + (TOPy - sy0) * h
        elems.append(('bar', stems[0] * A, RIGHT * A, yy) if d > 0
                     else ('bar', stems[0] * A, stems[1] * A, yy))
    # 왼쪽 곁줄기
    if nl and side_below:
        # ㅜ 가로줄기에서 1.85w 아래 (Pretendard 실측: 0.40 -> 0.24 자폭,
        # 제 획 굵기로 재면 가운데끼리 1.85배, 먹물 사이 0.85배)
        base = bar_y - 1.85 * w
        base = max(base, vb[0] + hw * 0.8)
        for i in range(nl):
            elems.append(('bar', vform['reach'] * A, stems[0] * A,
                          base - i * (hw + gap * w * 0.8)))
    elif nl:
        s0, s1 = bb[i_side]
        for i in range(nl):
            yy = s1 - hw / 2 - (s1 - s0 - hw) * (i / max(nl - 1, 1) if nl > 1 else 0)
            elems.append(('bar', vform['reach'] * A, stems[0] * A, yy))

    cho_box = ((LEFT + 0.045) * A, cb[0],
               bar_x1 - hangul.M_CHO_INSET * A, cb[1])
    jong_box = None
    if has:
        gx = hangul.JONG_X[hangul.JONG_GROUP[jung]]
        jong_box = (gx[0] * A, BOTy, gx[1] * A, jb[1])
    return {'cho': (cho, cho_box), 'jung': elems,
            'jong': (jong, jong_box) if has else None}

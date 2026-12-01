# -*- coding: utf-8 -*-
"""자모 뼈대 — 낱자를 중심선으로 정의한다.

1세대와 다른 점
  · 자모가 사각형 다각형이 아니라 **중심선**이다. 굵기는 pen 이 입힌다.
  · 자모마다 **제 비율**과 허용 범위를 갖는다. 상자가 그 밖이면 늘이지 않고
    멈추고, 쓰지 않은 공간을 레이아웃에 돌려준다.
  · 획 끝은 상자로 자르지 않는다. 획에 수직인 단면(butt)으로 끝난다.
  · ㅅ·ㅈ·ㅊ 의 다리는 비대칭이다. 왼쪽은 짧고 가파르게, 오른쪽은 길고 넓게.
  · ㅇ·ㅎ 의 고리는 상자를 채운다. 원으로 끌어당기지 않는다 —
    1세대는 그 때문에 '활·홀' 에서 고리가 선 한 줄로 무너졌다.

허용 비율은 Pretendard 실측에서 가져왔다 (초성 가로/세로 0.66 ~ 1.96).

builder(box, st) -> pen 요소 목록 (실좌표).
box 는 **먹물이 들어갈 상자**다. 중심선은 w/2 만큼 안으로 들어간다.
"""

import pen

# 자모: (제 비율, 최소배, 최대배, builder)
# 제 비율은 가로/세로. 최소·최대는 그 배수.
_ASPECT = {
    'ㄱ': 1.00, 'ㄴ': 1.00, 'ㄷ': 1.00, 'ㄹ': 0.94, 'ㅁ': 1.00,
    'ㅂ': 0.98, 'ㅅ': 1.06, 'ㅇ': 1.00, 'ㅈ': 1.06, 'ㅊ': 1.02,
    'ㅋ': 1.00, 'ㅌ': 0.97, 'ㅍ': 1.10, 'ㅎ': 0.96,
}
LO, HI = 0.68, 1.90              # Pretendard 실측 범위


def _in(box, w):
    """먹물 상자 → 중심선 상자. 양쪽에서 w/2 들어간다."""
    x0, y0, x1, y1 = box
    h = w / 2.0
    if x1 - x0 <= w * 1.05 or y1 - y0 <= w * 1.05:
        # 상자가 굵기에 비해 너무 작다. 찌그러뜨리지 말고 최소한을 남긴다.
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ex = max((x1 - x0) / 2 - h, w * 0.06)
        ey = max((y1 - y0) / 2 - h, w * 0.06)
        return (cx - ex, cy - ey, cx + ex, cy + ey)
    return (x0 + h, y0 + h, x1 - h, y1 - h)


def _caps(els, cap):
    """성격이 정한 획 끝으로 바꾼다. 일부러 butt 로 둔 것은 건드리지 않는다."""
    if cap == 'square':
        return els
    return [(e[0], e[1], e[2], cap) if (e[0] == 'L' and e[3] == 'square') else e
            for e in els]


def _u(box, w, skel, st=None):
    """단위 뼈대를 먹물 상자에 앉힌다.

    st['round'] 가 0 보다 크면 중심선의 모서리를 둥글린다 (w 배수).
    손글씨 성격은 여기서 획이 흐르게 된다.
    """
    st = st or {}
    r = st.get('round', 0.0) * w
    return _caps(pen.place(skel, _in(box, w), r), st.get('cap', 'square'))


# ── 기본 자음 ──────────────────────────────────────────────────────
def _giyeok(box, st):
    return _u(box, st['w'], [pen.L((0, 1), (1, 1), (1, 0))], st)


def _nieun(box, st):
    return _u(box, st['w'], [pen.L((0, 1), (0, 0), (1, 0))], st)


def _digeut(box, st):
    return _u(box, st['w'], [pen.L((1, 1), (0, 1), (0, 0), (1, 0))], st)


def _rieul(box, st):
    # 한 붓으로 쓴다: 위 가로 → 오른쪽 내려 → 가운데 가로 → 왼쪽 내려 → 아래 가로
    return _u(box, st['w'], [pen.L((0, 1), (1, 1), (1, .5), (0, .5), (0, 0), (1, 0))], st)


def _mieum(box, st):
    return _u(box, st['w'], [pen.L((0, 0), (0, 1), (1, 1), (1, 0), closed=True)], st)


def _bieup(box, st):
    return _u(box, st['w'], [pen.L((0, 1), (0, 0), (1, 0), (1, 1)),
                             pen.L((0, .47), (1, .47))], st)


def _pl(st, skel, box):
    r = st.get('round', 0.0) * st['w']
    return _caps(pen.place(skel, box, r), st.get('cap', 'square'))


def _siot_legs(box, st, top=1.0):
    """비대칭 ㅅ 다리. 오른쪽 다리는 왼쪽 획에서 갈라져 나온다."""
    b = _in(box, st['w'])
    t = st.get('siot_branch', 0.26)
    sp = st.get('siot_spread', 0.0)
    ax, ay = .5, top
    lx = 0.0 - sp
    bx, by = ax + (lx - ax) * t, ay + (0 - ay) * t
    rx = 1.0 + sp
    return _pl(st, [pen.L((ax, ay), (lx, 0)), pen.L((bx, by), (rx, 0))], b)


def _siot(box, st):
    return _siot_legs(box, st, 1.0)


def _ieung(box, st):
    b = _in(box, st['w'])
    return pen.place([pen.O(.5, .5, .5, .5)], b)


def _jieut(box, st):
    b = _in(box, st['w'])
    return _pl(st, [pen.L((0, 1), (1, 1))], b) + _siot_legs(box, st, 1.0)


def _crown(box, st, bar):
    """ㅊ·ㅎ 의 꼭지와 가로줄기. (요소들, 가로줄기 먹물 아래끝) 을 돌려준다."""
    w = st['w']; hw = w * st.get('hw', 1.0)
    x0, y0, x1, y1 = box
    h = y1 - y0
    tick = min(max(0.15 * h, w * 0.85), w * 1.30)
    bar_y = y1 - hw / 2 - tick
    cx = (x0 + x1) / 2
    # 꼭지는 가로줄기 **위에만** 얹힌다. 네모 캡을 쓰면 줄기 아래로 w/2 더
    # 내려가 십자가처럼 보인다. 그래서 butt 로 끊는다.
    el = _caps([pen.L((cx, y1), (cx, bar_y), cap='butt'),
                pen.L((x0 + w / 2, bar_y), (x1 - w / 2, bar_y))], st.get('cap', 'square'))
    return el, bar_y - hw / 2


def _chieut(box, st):
    el, under = _crown(box, st, True)
    x0, y0, x1, y1 = box
    return el + _siot_legs((x0, y0, x1, under + st['w'] * .5), st, 1.0)


def _hieut(box, st):
    """고리를 상자에 맞춘다. 1세대처럼 원으로 끌어당기지 않는다."""
    w = st['w']
    el, under = _crown(box, st, True)
    x0, y0, x1, y1 = box
    gap = w * 0.42
    top = under - gap
    rh = (top - y0) / 2 - w / 2
    rw = (x1 - x0) / 2 - w / 2
    if rh < w * 0.10:                      # 자리가 없다 → 틈과 꼭지를 줄여 짜낸다
        top = under - w * 0.14
        rh = max((top - y0) / 2 - w / 2, w * 0.08)
    return el + [pen.O((x0 + x1) / 2, y0 + w / 2 + rh, rw, rh)]


def _kiyeok(box, st):
    b = _in(box, st['w'])
    return _pl(st, [pen.L((0, 1), (1, 1), (1, 0)), pen.L((0, .47), (1, .47))], b)


def _tieut(box, st):
    b = _in(box, st['w'])
    return _pl(st, [pen.L((1, 1), (0, 1), (0, 0), (1, 0)), pen.L((0, .5), (1, .5))], b)


def _pieup(box, st):
    b = _in(box, st['w'])
    return _pl(st, [pen.L((0, 1), (1, 1)), pen.L((0, 0), (1, 0)),
                      pen.L((.27, 1), (.27, 0)), pen.L((.73, 1), (.73, 0))], b)


BUILD = {
    'ㄱ': _giyeok, 'ㄴ': _nieun, 'ㄷ': _digeut, 'ㄹ': _rieul, 'ㅁ': _mieum,
    'ㅂ': _bieup, 'ㅅ': _siot, 'ㅇ': _ieung, 'ㅈ': _jieut, 'ㅊ': _chieut,
    'ㅋ': _kiyeok, 'ㅌ': _tieut, 'ㅍ': _pieup, 'ㅎ': _hieut,
}

PAIRS = {
    'ㄲ': ('ㄱ', 'ㄱ'), 'ㄸ': ('ㄷ', 'ㄷ'), 'ㅃ': ('ㅂ', 'ㅂ'),
    'ㅆ': ('ㅅ', 'ㅅ'), 'ㅉ': ('ㅈ', 'ㅈ'),
    'ㄳ': ('ㄱ', 'ㅅ'), 'ㄵ': ('ㄴ', 'ㅈ'), 'ㄶ': ('ㄴ', 'ㅎ'),
    'ㄺ': ('ㄹ', 'ㄱ'), 'ㄻ': ('ㄹ', 'ㅁ'), 'ㄼ': ('ㄹ', 'ㅂ'),
    'ㄽ': ('ㄹ', 'ㅅ'), 'ㄾ': ('ㄹ', 'ㅌ'), 'ㄿ': ('ㄹ', 'ㅍ'),
    'ㅀ': ('ㄹ', 'ㅎ'), 'ㅄ': ('ㅂ', 'ㅅ'),
}


PAIR_LO = 0.30       # 겹자음 반쪽은 훨씬 좁아질 수 있다.
                     # 가로모임에서 ㅃ 은 ㅂ 과 같은 상자를 둘로 나눠 쓰므로
                     # 반쪽의 가로/세로가 0.32 까지 내려간다. 홑자음 한계(0.68)를
                     # 그대로 적용하면 높이가 잘려 나간다.


def aspect(key):
    if key in PAIRS:
        a, b = PAIRS[key]
        return (_ASPECT[a] + _ASPECT[b]) * 1.07      # 둘을 나란히 → 두 배보다 조금 좁게
    return _ASPECT.get(key, 1.0)


def draw(key, box, st, align=(0.5, 0.5)):
    """낱자 하나를 먹물 상자에 그린다.

    상자를 다 쓰지 않을 수 있다. 돌려주는 used 는 실제로 쓴 상자 —
    레이아웃이 이걸 보고 남은 공간을 회수한다.
    """
    lo = st.get('aspect_lo', LO)
    hi = st.get('aspect_hi', HI)
    if key in PAIRS:
        # 겹자음은 제 상자를 다 쓴다. 비율은 반쪽에서 따진다.
        a, b = PAIRS[key]
        x0, y0, x1, y1 = box
        g = (x1 - x0) * st.get('pair_gap', 0.11)
        half = (x1 - x0 - g) / 2
        hst = dict(st); hst['aspect_lo'] = min(lo, PAIR_LO)
        ea, ua = draw(a, (x0, y0, x0 + half, y1), hst, (1.0, 0.5))
        eb, ub = draw(b, (x1 - half, y0, x1, y1), hst, (0.0, 0.5))
        used = (ua[0], min(ua[1], ub[1]), ub[2], max(ua[3], ub[3]))
        return ea + eb, used
    used = pen.fit(box, aspect(key), lo, hi, align[0], align[1])
    fn = BUILD.get(key)
    return (fn(used, st) if fn else []), used

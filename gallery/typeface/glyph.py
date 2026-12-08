# -*- coding: utf-8 -*-
"""2세대 렌더러 — 짜임(자리표) 을 뼈대로 옮기고 굵기를 입힌다.

1세대의 render.py 를 대신한다. 자리표는 frame (굵기를 아는 글자틀),
자모 그리기는 skel + pen 이 맡는다.

모음의 기둥·줄기는 레이아웃이 먹물 끝을 직접 정하므로 cap='butt' 다.
자음은 제 상자를 채워야 하므로 cap='square' (skel 기본값).
"""

import math, hangul, frame, skel, pen

ADVANCE = 880.0          # 자폭 (좌표 단위). em 은 upm 에서 정한다.
SPACE = 300.0            # 띄어쓰기
UPM = 1000               # 폰트 em. 자폭 = 880/1000 = 0.88em


def advance(ch, st=None):
    st = st or {}
    return (st.get('space', SPACE) if ch == ' '
            else st.get('advance', ADVANCE))


def _wobble(ch, st, el):
    """음절마다 조금씩 흔든다 — 손글씨는 글자가 글줄 위에서 춤춘다.

    나눔펜·나눔붓·개구 실측: 윗선이 ±0.06~0.08 자폭, 아랫선이 ±0.11~0.12 자폭
    흔들린다. 기계 글꼴(Black Han Sans ±0.001)과 갈리는 가장 큰 차이다.

    음절 코드에서 값을 뽑으므로 같은 글자는 언제나 같은 모양이다.
    """
    j = st.get('wobble') or {}
    slant = st.get('slant', 0.0)      # 오른쪽으로 기운 정도 (도)
    gscale = st.get('gscale', 1.0)    # 글자를 자폭 안에서 줄인다 = 여백
    if not j and not slant and gscale == 1.0:
        return el
    h = ((ord(ch) * 2654435761) ^ (int(st.get('salt', 0)) * 374761393)) & 0xFFFFFFFF
    def r(k):
        return (((h >> (k * 5)) & 1023) / 511.5) - 1.0
    A = st.get('advance', ADVANCE)
    dx = r(0) * j.get('x', 0.0) * A
    dy = r(1) * j.get('y', 0.0) * A
    sy = gscale * (1.0 + r(2) * j.get('h', 0.0))
    sx = gscale * (1.0 + r(3) * j.get('w', 0.0))
    th = math.radians(r(4) * j.get('rot', 0.0))
    sh = math.tan(math.radians(slant))
    cx, cy = A / 2, A * 0.42
    co, si = math.cos(th), math.sin(th)
    def t(p):
        x, y = (p[0] - cx) * sx, (p[1] - cy) * sy
        x, y = x * co - y * si, x * si + y * co
        return (cx + x + y * sh + dx, cy + y + dy)      # 기울이기는 마지막에
    out = []
    for e in el:
        if e[0] == 'L':
            out.append(('L', [t(p) for p in e[1]], e[2], e[3]))
        else:
            c = t((e[1], e[2]))
            out.append(('O', c[0], c[1], e[3] * sx, e[4] * sy))
    return out


def elements(ch, st, variant=None):
    """음절 하나의 뼈대 요소 목록.

    variant 를 주면 **같은 글자의 다른 벌**을 그린다. 글 안에서 '가' 가
    세 번 나오면 세 번 다 다르게 쓰이도록 하기 위한 것이다.
    """
    if variant is not None:
        st = dict(st); st['salt'] = variant
    L = frame.layout(ch, st)
    if not L:
        return []
    # 문맥 — 같은 자모라도 어떤 모음을 만나는지, 받침인지에 따라 꼴이 달라진다
    _c, _v, _j = hangul.decompose(ch)
    cx_cho = dict(role='cho', vcls=hangul.vclass(_v), vowel=_v, has_jong=bool(_j))
    cx_jong = dict(role='jong', vcls=hangul.vclass(_v), vowel=_v, has_jong=True)

    el = []
    cho, cbox = L['cho']
    e, _ = skel.draw(cho, cbox, st, align=st.get('cho_align', (0.5, 0.5)), ctx=cx_cho)
    el += e

    for s in L['jung']:
        vc = st.get('vcap', 'butt')
        if s[0] in ('stem', 'tick'):
            _, x, y0, y1 = s
            el.append(pen.L((x, y0), (x, y1), cap=vc))
        elif s[0] == 'bar':
            _, x0, x1, y = s
            el.append(pen.L((x0, y), (x1, y), cap=vc))

    if L['jong']:
        jong, jbox = L['jong']
        e, _ = skel.draw(jong, jbox, st, align=st.get('jong_align', (0.5, 0.5)), ctx=cx_jong)
        el += e
    return _wobble(ch, st, el)


def glyph(ch, st, variant=None):
    if variant is not None:
        st = dict(st); st['salt'] = variant
    return pen.ink(elements(ch, st), st)


def path(ch, st, variant=None):
    return pen.to_svg_path(*glyph(ch, st, variant))


def bounds(ch, st, variant=None):
    return pen.bounds(*glyph(ch, st, variant))


def variants(st):
    """이 성격이 가진 벌 수. 1 이면 같은 글자는 늘 같은 모양이다."""
    return max(1, int(st.get('n_variants', 1)))


def run(text, st):
    """글 한 줄을 (글자, 벌, 자폭) 로 풀어 준다.

    같은 글자가 다시 나오면 다음 벌을 쓴다. 글 안에서 '가' 가 반복돼도
    같은 모양이 되풀이되지 않는다.
    """
    n = variants(st)
    seen = {}
    out = []
    for ch in text:
        if ch == ' ':
            out.append((ch, None, st.get('space', SPACE)))
            continue
        v = seen.get(ch, 0)
        seen[ch] = v + 1
        out.append((ch, v % n, st.get('advance', ADVANCE)))
    return out

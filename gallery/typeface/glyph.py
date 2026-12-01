# -*- coding: utf-8 -*-
"""2세대 렌더러 — 짜임(자리표) 을 뼈대로 옮기고 굵기를 입힌다.

1세대의 render.py 를 대신한다. 자리표는 frame (굵기를 아는 글자틀),
자모 그리기는 skel + pen 이 맡는다.

모음의 기둥·줄기는 레이아웃이 먹물 끝을 직접 정하므로 cap='butt' 다.
자음은 제 상자를 채워야 하므로 cap='square' (skel 기본값).
"""

import frame, skel, pen

ADVANCE = 880.0          # 자폭 (좌표 단위). em 은 upm 에서 정한다.
SPACE = 300.0            # 띄어쓰기
UPM = 1000               # 폰트 em. 자폭 = 880/1000 = 0.88em


def advance(ch):
    return SPACE if ch == ' ' else ADVANCE


def elements(ch, st):
    """음절 하나의 뼈대 요소 목록."""
    L = frame.layout(ch, st)
    if not L:
        return []
    el = []
    cho, cbox = L['cho']
    e, _ = skel.draw(cho, cbox, st, align=st.get('cho_align', (0.5, 0.5)))
    el += e

    for s in L['jung']:
        if s[0] in ('stem', 'tick'):
            _, x, y0, y1 = s
            el.append(pen.L((x, y0), (x, y1), cap='butt'))
        elif s[0] == 'bar':
            _, x0, x1, y = s
            el.append(pen.L((x0, y), (x1, y), cap='butt'))

    if L['jong']:
        jong, jbox = L['jong']
        e, _ = skel.draw(jong, jbox, st, align=st.get('jong_align', (0.5, 0.5)))
        el += e
    return el


def glyph(ch, st):
    return pen.ink(elements(ch, st), st)


def path(ch, st):
    return pen.to_svg_path(*glyph(ch, st))


def bounds(ch, st):
    return pen.bounds(*glyph(ch, st))

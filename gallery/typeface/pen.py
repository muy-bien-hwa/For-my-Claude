# -*- coding: utf-8 -*-
"""붓 — 중심선(뼈대)에 굵기를 입혀 윤곽을 만든다.

1세대는 자모를 '사각형 다각형의 합집합'으로 그렸다. 그래서
  · 굵기를 바꾸면 비례가 따라 틀어졌고
  · 획 끝을 상자로 잘라 평평한 단면이 생겼으며
  · 모서리 가공을 얹을 자리가 없었다.

2세대는 자모를 **중심선**으로 정의하고 굵기를 나중에 입힌다.
굵기는 매개변수이므로 가변 폰트로 가는 길이 열린다.

좌표
  뼈대는 단위 사각형 (0,0)~(1,1) 안에서 정의한다. y 는 위가 +.
  place() 가 이것을 글자틀 위 실제 상자로 옮긴다.

광학 보정
  같은 굵기로 그으면 가로획이 세로획보다 두꺼워 보인다.
  y 를 1/hw 배로 늘여 놓고 오프셋한 뒤 되돌리면 가로획만 hw 배로 얇아진다.
  기하는 그대로이고 굵기만 비등방이 된다.
"""

import math
import pyclipper

SCALE = 128.0          # 클리퍼는 정수만 다룬다
MITER = 2.6


# ── 뼈대 요소 ──────────────────────────────────────────────────────
# ('L', [(x,y), ...], closed, cap)   꺾은선. closed 면 닫힌 고리 (ㅁ)
# ('O', cx, cy, rx, ry)              타원 고리 — 참된 베지에로 남는다
#
# cap 'square' 끝에서 w/2 더 나간다. 뼈대 상자를 w/2 들여 두면 먹물이
#              상자를 정확히 채운다. 자음의 기본값.
# cap 'butt'   중심선 끝에서 딱 끝난다. 모음의 기둥·줄기처럼 레이아웃이
#              먹물 끝을 직접 정하는 경우에 쓴다.
# cap 'round'  둥글게 끝난다. 손글씨처럼 부드러운 성격에 쓴다.

def L(*pts, **kw):
    return ('L', list(pts), bool(kw.get('closed', False)), kw.get('cap', 'square'))


def O(cx, cy, rx, ry):
    return ('O', cx, cy, rx, ry)


# ── 상자에 앉히기 ──────────────────────────────────────────────────
def fit(box, aspect, lo, hi, ax=0.5, ay=0.5):
    """상자 안에 주어진 가로세로비로 자리를 잡는다.

    상자를 꽉 채우려 하되, 결과 비율이 [aspect*lo, aspect*hi] 를 벗어나면
    **늘이지 않는다.** 대신 그 한계에서 멈추고 남는 쪽을 비운다.
    돌려주는 값은 실제로 쓴 상자 — 레이아웃이 남은 공간을 회수할 수 있다.

    ax, ay 는 남는 공간이 생겼을 때의 정렬 (0 왼/아래, 1 오른/위).
    """
    x0, y0, x1, y1 = box
    tw, th = x1 - x0, y1 - y0
    if tw <= 0 or th <= 0:
        return box
    want = max(aspect * lo, min(aspect * hi, tw / th))
    if want >= tw / th:        # 폭이 모자란다 → 폭에 맞춘다
        w, h = tw, tw / want
    else:                      # 높이가 모자란다 → 높이에 맞춘다
        w, h = th * want, th
    px = x0 + (tw - w) * ax
    py = y0 + (th - h) * ay
    return (px, py, px + w, py + h)


def smooth(pts, r, closed=False, n=5):
    """꺾은선의 모서리를 반지름 r 로 둥글린다.

    손글씨는 붓이 모서리에서 멈추지 않는다. 중심선 자체를 둥글리면
    획이 흐르듯 이어진다 — 자모를 곡선으로 다시 그리지 않아도 된다.
    """
    if len(pts) < 3 or r <= 0:
        return list(pts)
    out = [] if closed else [pts[0]]
    rng = range(len(pts)) if closed else range(1, len(pts) - 1)
    for i in rng:
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
        v1 = (a[0] - b[0], a[1] - b[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        l1 = math.hypot(*v1) or 1.0
        l2 = math.hypot(*v2) or 1.0
        d = min(r, l1 * 0.48, l2 * 0.48)
        p1 = (b[0] + v1[0] / l1 * d, b[1] + v1[1] / l1 * d)
        p2 = (b[0] + v2[0] / l2 * d, b[1] + v2[1] / l2 * d)
        out.append(p1)
        for j in range(1, n):                       # 이차 베지에로 모서리를 깎는다
            t = j / n
            u = 1 - t
            out.append((u * u * p1[0] + 2 * u * t * b[0] + t * t * p2[0],
                        u * u * p1[1] + 2 * u * t * b[1] + t * t * p2[1]))
        out.append(p2)
    if not closed:
        out.append(pts[-1])
    return out


def place(skel, box, round_r=0.0):
    """단위 뼈대를 실제 상자로 옮긴다."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    out = []
    for e in skel:
        if e[0] == 'L':
            q = [(x0 + px * w, y0 + py * h) for px, py in e[1]]
            if round_r > 0:
                q = smooth(q, round_r, e[2])
            out.append(('L', q, e[2], e[3]))
        else:
            _, cx, cy, rx, ry = e
            out.append(('O', x0 + cx * w, y0 + cy * h, rx * w, ry * h))
    return out


# ── 굵기 입히기 ────────────────────────────────────────────────────
def _offset(paths_closed, w, k):
    """꺾은선 목록에 굵기 w 를 입힌다. k 는 세로 늘임(광학 보정).

    열린 획은 ET_OPENSQUARE 로 끝낸다. 중심선 끝에서 w/2 만큼 더 나가
    **획에 수직인 평면**으로 끝난다. 그래서 뼈대 상자를 w/2 안으로
    들여 두면 먹물이 제 상자를 정확히 채운다.
    1세대처럼 상자로 잘라내지 않으므로 다리 끝이 뭉툭해지지 않는다.
    """
    if not paths_closed:
        return []
    pco = pyclipper.PyclipperOffset(MITER, 0.2)
    for pts, closed, cap in paths_closed:
        ip = [(int(round(x * SCALE)), int(round(y * k * SCALE))) for x, y in pts]
        if closed and len(ip) > 2 and ip[0] == ip[-1]:
            ip = ip[:-1]
        et = (pyclipper.ET_CLOSEDLINE if closed else
              pyclipper.ET_OPENSQUARE if cap == 'square' else
              pyclipper.ET_OPENROUND if cap == 'round' else pyclipper.ET_OPENBUTT)
        pco.AddPath(ip, pyclipper.JT_MITER, et)
    sol = pco.Execute(w / 2.0 * SCALE)
    return [[(x / SCALE, y / SCALE / k) for x, y in c] for c in sol]


def _signed(c):
    return sum(c[i][0] * c[(i + 1) % len(c)][1] - c[(i + 1) % len(c)][0] * c[i][1]
               for i in range(len(c))) / 2.0


def _area(c):
    return abs(_signed(c))


def clean(contours, w):
    """이음매에 남는 바늘 같은 조각을 버린다.

    획 둘이 비스듬히 만나면 클리퍼가 넓이 0 에 가까운 슬리버를 남긴다.
    눈에는 안 보이지만 윤곽에는 남아 폰트 품질과 검사를 망친다.
    """
    t = (w * 0.07) ** 2
    return [c for c in contours if len(c) >= 3 and _area(c) > t]


def union(contours):
    if not contours:
        return []
    pc = pyclipper.Pyclipper()
    pc.AddPaths([[(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in c]
                 for c in contours], pyclipper.PT_SUBJECT, True)
    sol = pc.Execute(pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
    return [[(x / SCALE, y / SCALE) for x, y in c] for c in sol]


_K = 0.5522847498307936          # 원을 베지에로 근사하는 상수


def _ellipse(cx, cy, rx, ry, reverse=False):
    """참된 타원 하나. [('M',pt), ('C',p1,p2,p3), ...]"""
    kx, ky = rx * _K, ry * _K
    pts = [(cx + rx, cy), (cx, cy + ry), (cx - rx, cy), (cx, cy - ry)]
    ctl = [((cx + rx, cy + ky), (cx + kx, cy + ry)),
           ((cx - kx, cy + ry), (cx - rx, cy + ky)),
           ((cx - rx, cy - ky), (cx - kx, cy - ry)),
           ((cx + kx, cy - ry), (cx + rx, cy - ky))]
    cmds = [('M', pts[0])]
    for i in range(4):
        cmds.append(('C', ctl[i][0], ctl[i][1], pts[(i + 1) % 4]))
    if reverse:
        pts2 = [c[-1] for c in cmds[1:]]
        rev = [('M', cmds[0][1])]
        for i in range(3, -1, -1):
            c = cmds[i + 1]
            start = cmds[i][1] if i == 0 else cmds[i][-1]
            rev.append(('C', c[2], c[1], start))
        return rev
    return cmds


def ring(cx, cy, rx, ry, w, over=0.0):
    """고리 하나. 바깥·안쪽 타원 (안쪽은 역방향) 을 돌려준다."""
    rx, ry = rx + over, ry + over
    out = [_ellipse(cx, cy, rx + w / 2, ry + w / 2)]
    ix, iy = rx - w / 2, ry - w / 2
    if ix > w * 0.12 and iy > w * 0.12:
        out.append(_ellipse(cx, cy, ix, iy, reverse=True))
    return out


def ink(elems, st):
    """뼈대 목록 → (다각형 윤곽, 베지에 윤곽).

    st: w 획 굵기 · hw 가로획 비율 · overshoot 원 오버슛 · ring_lo/ring_hi 고리 비율 한계
    """
    w = st['w']
    k = 1.0 / st.get('hw', 1.0)
    lines, bez = [], []
    for e in elems:
        if e[0] == 'L':
            lines.append((e[1], e[2], e[3]))
        else:
            _, cx, cy, rx, ry = e
            # 고리도 제 비율 한계를 지킨다. 납작한 상자에서 선이 되지 않게.
            lo, hi = st.get('ring_lo', 0.72), st.get('ring_hi', 1.55)
            a = max(lo, min(hi, (rx / ry) if ry else 1.0))
            if rx / max(ry, 1e-6) > a:
                rx = ry * a
            elif rx / max(ry, 1e-6) < a:
                ry = rx / a
            bez.extend(ring(cx, cy, rx, ry, w, st.get('overshoot', 0.0) * min(rx, ry)))
    polys = clean(union(_offset(lines, w, k)), w) if lines else []
    return polys, bez


# ── SVG ────────────────────────────────────────────────────────────
def to_svg_path(polys, bez):
    out = []
    for c in polys:
        if len(c) < 3:
            continue
        out.append('M' + ' '.join('%.2f %.2f' % p for p in c) + 'Z')
    for cmds in bez:
        d = ''
        for c in cmds:
            if c[0] == 'M':
                d += 'M%.2f %.2f' % c[1]
            else:
                d += 'C%.2f %.2f %.2f %.2f %.2f %.2f' % (c[1] + c[2] + c[3])
        out.append(d + 'Z')
    return ' '.join(out)


def bounds(polys, bez):
    xs = [x for c in polys for x, _ in c] + [p[0] for b in bez for c in b for p in c[1:]]
    ys = [y for c in polys for _, y in c] + [p[1] for b in bez for c in b for p in c[1:]]
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None

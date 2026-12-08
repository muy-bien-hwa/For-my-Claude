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


# ── 운필 — 획을 따라 굵기가 변한다 ─────────────────────────────────
# 기필(起筆) 붓을 대는 곳 · 행필(行筆) 지나가는 중간 · 수필(收筆) 거두는 끝.
# 셋의 굵기가 다르다. 이것이 손글씨와 기하 글꼴을 가르는 가장 큰 차이다.
#
# 실측 (300px 래스터, 획 방향으로 돌려 세로 두께를 셈)
#   나눔손글씨 붓  ㅡ ▄▅▆▇█████▇▇▆▆▅▄▂  변조 4.4배   ㅣ 변조 6.8배
#   나눔손글씨 펜  ㅡ ▅▇████████████▇▅  변조 1.8배
#   개구          ㅡ ▇███▇█▇█▇▇█████▇  변조 1.2배   ← 디자인된 손글씨
#   나눔고딕       ㅡ ████████████████  변조 1.1배
#
# 붓은 들어가서(기필) 눌렀다가(행필) 들어올리며 뺀다(수필).
# 정점이 앞쪽 1/3 에 있고 끝으로 갈수록 가늘어진다.


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def wprofile(st, w):
    """획을 따라가는 굵기 함수. 없으면 일정한 굵기."""
    m = st.get('mod')
    if not m:
        return lambda t: w
    e = m.get('entry', 1.0)        # 기필 — 붓을 대는 곳
    pk = m.get('peak', 0.32)       # 정점 자리
    top = m.get('top', 1.0)        # 행필 — 가장 두꺼운 곳
    ex = m.get('exit', 1.0)        # 수필 — 거두는 끝
    def f(t):
        if t <= pk:
            r = e + (top - e) * _smoothstep(t / pk if pk > 0 else 1.0)
        else:
            r = top + (ex - top) * _smoothstep((t - pk) / (1 - pk) if pk < 1 else 1.0)
        return w * r
    return f


def _seed(pts, salt=0):
    """획의 좌표에서 씨앗을 뽑는다.

    salt 는 **변이 번호**다. 같은 글자라도 salt 가 다르면 다르게 그려진다.
    0 이면 지금까지와 똑같다.
    """
    h = 2166136261 ^ (int(salt) * 2654435761 & 0xFFFFFFFF)
    for x, y in (pts[0], pts[-1], pts[len(pts) // 2]):
        for v in (x, y):
            h = ((h ^ (int(v * 13.7) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def _rand(h, k):
    return (((h >> (k * 7)) & 2047) / 1023.5) - 1.0


_FREQ = (0.9, 1.9, 3.1)
_AMP = (1.0, 0.46, 0.22)


def _ripple(h, t, off=0):
    """0 을 중심으로 부드럽게 흔들리는 값. 낮은 주파수 셋을 겹친다."""
    s = 0.0
    for i, (f, a) in enumerate(zip(_FREQ, _AMP)):
        ph = _rand(h, i * 3 + 1 + off) * math.pi
        s += a * math.sin(2 * math.pi * f * t + ph)
    return s / sum(_AMP)


def jitter_nodes(pts, amp, salt=0):
    """뼈대의 꼭짓점을 흔든다.

    획 가운데만 흔들면(wiggle) 양 끝이 묶여 있어 전체 윤곽은 여전히
    반듯하다. ㅁ 이 아무리 떨려도 직사각형으로 보이는 까닭이다.
    꼭짓점을 옮겨야 네모가 찌그러진다.

    옮기는 양은 **그 자리의 좌표**에서 뽑는다. 그래서 두 획이 한 점에서
    만나면 둘 다 같은 양만큼 움직여 여전히 붙어 있다.
    """
    if amp <= 0:
        return pts
    out = []
    for x, y in pts:
        h = 2166136261 ^ (int(salt) * 40503 & 0xFFFFFFFF)
        for v in (round(x / 3.0), round(y / 3.0)):
            h = ((h ^ (int(v) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        out.append((x + _rand(h, 0) * amp, y + _rand(h, 2) * amp))
    return out


def wiggle(q, amp, h):
    """획을 옆으로 꾸불꾸불 밀어낸다.

    사람이 그은 선은 곧지 않다. 나눔붓의 'ㅡ' 는 길이의 0.036 만큼 휜다.
    양 끝은 제자리에 묶어 둔다. 그러지 않으면 획과 획이 만나지 못한다.
    """
    if amp <= 0:
        return q
    n = len(q)
    out = []
    for i, p in enumerate(q):
        t = i / (n - 1)
        a = q[max(i - 1, 0)]
        b = q[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / d, dx / d
        hold = math.sin(math.pi * t) ** 0.55        # 양 끝은 묶는다
        e = amp * _ripple(h, t) * hold
        out.append((p[0] + nx * e, p[1] + ny * e))
    return out


def bow(q, amt, h):
    """획을 한쪽으로 활처럼 휜다.

    wiggle 은 파동이라 휘는 방향이 들쭉날쭉해 직선 구간이 결국 직선으로
    남는다. 손으로 그은 선은 대개 **한 방향으로** 휜다.
    휘는 쪽은 씨앗이 정하므로 획마다 다르고 늘 같다.
    """
    if amt <= 0:
        return q
    n = len(q)
    sgn = 1.0 if (h >> 17) & 1 else -1.0
    k = sgn * (0.55 + 0.45 * abs(_rand(h, 6)))
    L = sum(math.hypot(q[i+1][0] - q[i][0], q[i+1][1] - q[i][1]) for i in range(n - 1))
    out = []
    for i, p in enumerate(q):
        t = i / (n - 1)
        a = q[max(i - 1, 0)]
        b = q[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / d, dx / d
        e = amt * L * k * math.sin(math.pi * t)
        out.append((p[0] + nx * e, p[1] + ny * e))
    return out


def _resample(pts, n):
    """중심선을 길이 기준으로 고르게 다시 찍는다."""
    L = [0.0]
    for i in range(1, len(pts)):
        L.append(L[-1] + math.hypot(pts[i][0] - pts[i-1][0], pts[i][1] - pts[i-1][1]))
    T = L[-1]
    if T <= 0:
        return [pts[0]] * n
    out, j = [], 0
    for i in range(n):
        s = T * i / (n - 1)
        while j < len(L) - 2 and L[j+1] < s:
            j += 1
        seg = L[j+1] - L[j] or 1.0
        u = (s - L[j]) / seg
        out.append((pts[j][0] + (pts[j+1][0] - pts[j][0]) * u,
                    pts[j][1] + (pts[j+1][1] - pts[j][1]) * u))
    return out


def overrun(pts, d, salt=0):
    """획 끝을 제 방향으로 늘이거나 줄인다.

    손으로 쓰면 어떤 모서리는 획이 지나쳐 엇갈리고 어떤 모서리는 모자라
    벌어진다. ㅁ 도 ㅂ 도 ㅇ 도 꼭 닫혀 있지 않다. 그 글자로 읽히면 된다.
    늘 지나치기만 하면 그것대로 또 고른 모양이 된다.

    늘이고 줄이는 양은 **그 끝점의 좌표**에서 뽑는다. 한 점에서 만나는
    두 획은 따로 움직이므로 모서리가 엇갈리거나 벌어진다.
    """
    if d <= 0 or len(pts) < 2:
        return pts
    def ext(a, b, k):
        h = 2166136261 ^ (int(salt) * 97613 & 0xFFFFFFFF)
        for v in (round(a[0] / 2.0), round(a[1] / 2.0), k):
            h = ((h ^ (int(v) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        # -0.55 ~ +1.0 : 대개 지나치고 가끔 모자란다
        f = 0.225 + 0.775 * _rand(h, 1)
        dx, dy = a[0] - b[0], a[1] - b[1]
        L = math.hypot(dx, dy) or 1.0
        s = min(d * f, L * 0.42)
        return (a[0] + dx / L * s, a[1] + dy / L * s)
    return [ext(pts[0], pts[1], 1)] + list(pts[1:-1]) + [ext(pts[-1], pts[-2], 2)]


def vstroke(pts, wfn, n=56, cap='round', wig=0.0, wmod=0.0, ref=0.0,
            over=0.0, bend=0.0, salt=0):
    """굵기가 변하는 획 하나를 윤곽 다각형으로. 중심선 양옆으로 법선만큼 민다.

    wig  중심선을 옆으로 흔드는 양 (획 길이 대비)
    wmod 굵기에 얹는 잔물결 (0 이면 매끈한 운필 곡선 그대로)
    """
    q = _resample(overrun(pts, over, salt), n)
    h = _seed(pts, salt)
    if bend > 0:
        q = bow(q, bend, h)
    L = sum(math.hypot(q[i+1][0]-q[i][0], q[i+1][1]-q[i][1]) for i in range(n-1))
    if wig > 0:
        q = wiggle(q, wig * L, h)
    # 짧은 획은 변조가 덜하다. 붓이 누르고 들 틈이 없기 때문이다.
    # 이걸 안 하면 받침의 짧은 획이 실처럼 가늘어져 글자가 안 읽힌다.
    kk = min(1.0, L / max(ref, 1e-6)) if ref else 1.0
    left, right = [], []
    for i, p in enumerate(q):
        t = i / (n - 1)
        a = q[max(i - 1, 0)]
        b = q[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / d, dx / d
        hh = wfn(t) / 2.0
        if kk < 1.0:
            hh = (wfn(0.5) * (1 - kk) + wfn(t) * kk) / 2.0
        if wmod > 0:
            hh *= 1.0 + wmod * _ripple(h, t, off=7)
        if cap == 'round' and (i == 0 or i == n - 1):
            hh *= 0.82                      # 끝을 살짝 오므려 둥글게 맺는다
        left.append((p[0] + nx * hh, p[1] + ny * hh))
        right.append((p[0] - nx * hh, p[1] - ny * hh))
    return left + right[::-1]


def tilt_stroke(pts, deg):
    """제 무게중심을 축으로 세로 밀기. 가로획은 기울고 세로획은 그대로다.

    궁체 필사본의 수평 획이 10~12도 올라간다. 손글씨 글꼴 실측도
    나눔붓 +11도 · 나눔펜 +14도. 기계 글꼴은 0도다.
    """
    if not deg:
        return pts
    k = math.tan(math.radians(deg))
    cx = sum(p[0] for p in pts) / len(pts)
    return [(x, y + (x - cx) * k) for x, y in pts]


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
    deg = st.get('tilt', 0.0)
    lines, bez, var = [], [], []
    salt = int(st.get('salt', 0))
    jit = st.get('node_jitter', 0.0) * w
    for e in elems:
        if e[0] == 'L':
            q = jitter_nodes(e[1], jit, salt) if jit else e[1]
            q = tilt_stroke(q, deg) if (deg and not e[2]) else q
            if st.get('mod') and not e[2] and len(q) >= 2:
                var.append((q, e[3]))        # 굵기가 변하는 획
            else:
                lines.append((q, e[2], e[3]))
        elif st.get('mod'):
            # 손글씨의 ㅇ 은 한 번에 돌려 긋는다. 시작과 끝의 굵기가 다르고
            # 끝이 시작을 살짝 지나쳐 겹친다. 균일한 타원 고리는 기계적이다.
            _, cx, cy, rx, ry = e
            lo, hi = st.get('ring_lo', 0.72), st.get('ring_hi', 2.05)
            a = max(lo, min(hi, (rx / ry) if ry else 1.0))
            if rx / max(ry, 1e-6) > a:
                rx = ry * a
            else:
                ry = rx / a
            o = st.get('overshoot', 0.0) * min(rx, ry)
            rx, ry = rx + o, ry + o
            st0 = math.radians(st.get('ring_start', 118.0))
            sw = math.radians(st.get('ring_sweep', 372.0))
            # 손으로 그린 고리는 타원이 아니다. 반지름이 돌아가며 들쭉날쭉하고
            # 긴 축이 조금 기울어 있다. 완벽한 타원은 바로 기계로 읽힌다.
            rw = st.get('ring_wobble', 0.0)
            rt = math.radians(st.get('ring_tilt', 0.0))
            hh = _seed([(cx, cy), (rx, ry), (cx + rx, cy)], salt)
            # 고리의 맺음은 셋 중 하나다. 손으로 그린 ㅇ 은 늘 같은 방식으로
            # 닫히지 않는다 — 지나쳐 겹치거나, 딱 맞거나, 벌어진 채로 남는다.
            r3 = (hh >> 11) % 10
            lo_, hi_ = st.get('ring_over', (385.0, 402.0)) if r3 < 4 else \
                       st.get('ring_fit', (357.0, 365.0)) if r3 < 7 else \
                       st.get('ring_open', (318.0, 346.0))
            sw = math.radians(lo_ + (hi_ - lo_) * (abs(_rand(hh, 5))))
            ct, stn = math.cos(rt), math.sin(rt)
            n = 56
            ring_pts = []
            for i in range(n):
                a = st0 + sw * i / (n - 1)
                k2 = 1.0 + rw * _ripple(hh, i / (n - 1) * 0.9, off=3)
                ex, ey = rx * k2 * math.cos(a), ry * k2 * math.sin(a)
                ring_pts.append((cx + ex * ct - ey * stn, cy + ex * stn + ey * ct))
            var.append((ring_pts, 'round'))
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
    cs = _offset(lines, w, k) if lines else []
    if var:
        wf = wprofile(st, w)
        for q, cap in var:
            # 세로로 늘였다 줄여 가로획만 얇게 (광학 보정) — 오프셋과 같은 원리
            qs = [(x, y * k) for x, y in q]
            o = vstroke(qs, wf, cap=('round' if cap == 'round' else 'butt'),
                        wig=st.get('wiggle', 0.0), wmod=st.get('wiggle_w', 0.0),
                        ref=st.get('mod_ref', 0.0),
                        over=st.get('overrun', 0.0) * w,
                        bend=st.get('bow', 0.0), salt=salt)
            cs.append([(x, y / k) for x, y in o])
    polys = clean(union(cs), w) if cs else []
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

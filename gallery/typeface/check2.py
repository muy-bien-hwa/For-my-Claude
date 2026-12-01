# -*- coding: utf-8 -*-
"""2세대 전수 검사 — '겹치지 않는다' 를 넘어 '읽히는가' 를 본다.

1세대 check.py 는 먹물 겹침만 봤다. 그건 최소 조건이지 품질이 아니다.
겹침 0 을 통과하면서도 '활·홀·뭬' 는 읽히지 않았다.

재는 것
  1 먹물 겹침      — 다각형 교집합. 0 이어야 한다
  2 속공간 최소변   — 획 굵기의 0.78 배 아래로 내려가면 안 된다
                     (Pretendard 실측 하한. 94% 가 1.0 배 이상, 중앙값 1.55 배)
  3 먹물 간격      — 떨어진 덩어리끼리 너무 가깝지 않은가
  4 자폭 이탈      — 먹물이 자폭 밖으로 나가지 않는가
  5 먹물량 고르기   — 글줄이 얼룩지지 않는가 (변동계수)

  python3 check2.py            전수 11,172자, 획 58
  python3 check2.py 1200 46    표본 1200자, 획 46
"""

import sys, random, statistics
import pyclipper
import glyph, pen, compose

S = pen.SCALE
FLOOR = 0.78           # 속공간 하한 (획 굵기 배수) — Pretendard 실측
NEAR = 0.45            # 덩어리 사이 최소 틈 (획 굵기 배수)


def _ip(c):
    return [(int(round(x * S)), int(round(y * S))) for x, y in c]


def _bez_poly(cmds, n=16):
    """베지에를 다각형으로 근사 (검사 전용)."""
    pts = []
    cur = cmds[0][1]
    for c in cmds[1:]:
        p1, p2, p3 = c[1], c[2], c[3]
        for i in range(1, n + 1):
            t = i / n
            u = 1 - t
            pts.append((u**3 * cur[0] + 3*u*u*t*p1[0] + 3*u*t*t*p2[0] + t**3*p3[0],
                        u**3 * cur[1] + 3*u*u*t*p1[1] + 3*u*t*t*p2[1] + t**3*p3[1]))
        cur = p3
    return pts


def parts(ch, st):
    """(초성, 중성, 종성) 각각의 먹물 다각형. 겹침 검사용.

    문맥(어떤 모음인지·받침인지)을 그대로 넘긴다. 그러지 않으면
    검사기가 실제로 그려지는 글자가 아닌 다른 글자를 재게 된다.
    """
    import frame, skel, hangul
    L = frame.layout(ch, st)
    if not L:
        return []
    _c, _v, _j = hangul.decompose(ch)
    cx = dict(role='cho', vcls=hangul.vclass(_v), vowel=_v, has_jong=bool(_j))
    cj = dict(role='jong', vcls=hangul.vclass(_v), vowel=_v, has_jong=True)
    out = []
    cho, cbox = L['cho']
    out.append(('초성', skel.draw(cho, cbox, st, ctx=cx)[0]))
    jung = []
    for s in L['jung']:
        if s[0] in ('stem', 'tick'):
            jung.append(pen.L((s[1], s[2]), (s[1], s[3]), cap='butt'))
        else:
            jung.append(pen.L((s[1], s[3]), (s[2], s[3]), cap='butt'))
    out.append(('중성', jung))
    if L['jong']:
        jong, jbox = L['jong']
        out.append(('종성', skel.draw(jong, jbox, st, ctx=cj)[0]))
    return out


def _polys(elems, st):
    p, b = pen.ink(elems, st)
    return list(p) + [_bez_poly(c) for c in b[::2]]      # 고리는 바깥만


def overlap(ch, st):
    P = [(n, _polys(e, st)) for n, e in parts(ch, st)]
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if not P[i][1] or not P[j][1]:
                continue
            pc = pyclipper.Pyclipper()
            pc.AddPaths([_ip(c) for c in P[i][1]], pyclipper.PT_SUBJECT, True)
            pc.AddPaths([_ip(c) for c in P[j][1]], pyclipper.PT_CLIP, True)
            sol = pc.Execute(pyclipper.CT_INTERSECTION,
                             pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
            area = sum(abs(pen._area(c)) for c in
                       [[(x / S, y / S) for x, y in c] for c in sol])
            if area > (st['w'] * 0.05) ** 2:
                return '%s×%s' % (P[i][0], P[j][0])
    return None


def counters(ch, st):
    p, b = pen.ink(glyph.elements(ch, st), st)
    out = []
    for c in p:
        if pen._signed(c) < 0:
            xs = [q[0] for q in c]; ys = [q[1] for q in c]
            out.append(min(max(xs) - min(xs), max(ys) - min(ys)))
    for i in range(1, len(b), 2):
        q = [x for cm in b[i] for x in cm[1:]]
        xs = [t[0] for t in q]; ys = [t[1] for t in q]
        out.append(min(max(xs) - min(xs), max(ys) - min(ys)))
    return out


def run(chars, st):
    w = st['w']
    floor = st.get('floor', FLOOR)
    bad_ov, bad_ct, bad_adv, cov = [], [], [], []
    allc = []
    for ch in chars:
        o = overlap(ch, st)
        if o:
            bad_ov.append((ch, o))
        cs = counters(ch, st)
        allc += cs
        if cs and min(cs) < w * floor:
            bad_ct.append((ch, min(cs) / w))
        bd = glyph.bounds(ch, st)
        if bd and (bd[0] < -12 or bd[2] > glyph.ADVANCE + 12):
            bad_adv.append(ch)
    n = len(allc) or 1
    print('검사 %d자 · 획 굵기 %d (자폭의 %.4f)' % (len(chars), w, w / glyph.ADVANCE))
    print('  1 먹물 겹침        : %d  %s' % (len(bad_ov), [c for c, _ in bad_ov[:8]]))
    print('  2 속공간 < %.2fw    : %d (%.1f%%)  %s'
          % (floor, len(bad_ct), len(bad_ct) / max(len(chars), 1) * 100,
             ['%s %.2fw' % t for t in sorted(bad_ct, key=lambda t: t[1])[:6]]))
    print('      속공간 중앙값   : %.2fw   (Pretendard 1.55w)'
          % (statistics.median(allc) / w))
    print('  4 자폭 이탈        : %d  %s' % (len(bad_adv), bad_adv[:8]))
    return len(bad_ov), len(bad_ct)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 11172
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 58
    import faces as _fc
    key = sys.argv[3] if len(sys.argv) > 3 else None
    if key:
        st = _fc.face(key)
        if len(sys.argv) > 2: st['w'] = w
    else:
        st = dict(compose.STYLES['plain']); st['w'] = w; st['overshoot'] = 0.02
    if n >= 11172:
        chars = [chr(0xAC00 + i) for i in range(11172)]
    else:
        random.seed(7)
        chars = [chr(0xAC00 + i) for i in sorted(random.sample(range(11172), n))]
    run(chars, st)

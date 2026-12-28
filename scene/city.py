"""City-wide layout: from city/plan.json lay out ward walls, lanes, courtyards, palaces, pagodas, city walls and street trees. Computes positions only and doesn't touch Blender; the grey model and the finished film share it.
Origin at the Zhuque Avenue centerline inside Mingde Gate, +X east, +Y north, meters. The middle block of the West Market (the sample) is left empty for market.py to fill.
There's no survey of how courtyards were divided; it follows the textual rule of a crossroads inside each ward, then cross lanes, 16 sub-blocks in all. The size of each household is inference.
"""

import json
import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIND = ['正房', '厢房', '门屋', '草屋', '大殿', '楼', '塔', '城楼', '方台', '廊', '台基']
KI = {k: i for i, k in enumerate(KIND)}


class Lay:
    def __init__(s, seed=1):
        s.r = np.random.default_rng(seed)
        s.b = []
        s.w = []
        s.t = []
        s.f = []  # Buildings, walls, trees, field plots

    def house(s, k, x, y, rz, L, D, H, z=0.0):
        s.b.append((KI[k], x, y, z, rz, L, D, H))

    def wall(s, x0, y0, x1, y1, h, t, m=0):
        if math.hypot(x1 - x0, y1 - y0) > 0.4:
            s.w.append((x0, y0, x1, y1, h, t, m))

    def box(s, x0, y0, x1, y1, h, t, m=0, gaps=()):
        """Four walls, gaps=[(side,center,width)], sides S N W E."""
        for side, a, b, c in (('S', x0, x1, y0), ('N', x0, x1, y1), ('W', y0, y1, x0), ('E', y0, y1, x1)):
            q = a
            for g in sorted((g for g in gaps if g[0] == side), key=lambda g: g[1]):
                s.wall(*((q, c, g[1] - g[2] / 2, c) if side in 'SN' else (c, q, c, g[1] - g[2] / 2)), h, t, m)
                q = g[1] + g[2] / 2
            s.wall(*((q, c, b, c) if side in 'SN' else (c, q, c, b)), h, t, m)

    def tree(s, x, y, sc=1.0, k=0):
        s.t.append((x, y, sc, k))

    # ---- Courtyards ----
    def yard(s, x0, x1, y0, y1, rich=0.0):
        r = s.r
        w, d = x1 - x0, y1 - y0
        cx = (x0 + x1) / 2
        if w < 7 or d < 9:
            return
        poor = r.uniform() < 0.20 * (1 - rich)
        s.box(x0, y0, x1, y1, 1.9 if poor else 2.3, 0.45, 0, [('S', cx + (w * 0.18 if r.uniform() < 0.4 else 0), 2.0)])
        H = '草屋' if poor else '正房'
        courts = 1 if d < 34 else 2 if d < 62 else 3
        dd = d / courts
        for c in range(courts):
            a = y0 + c * dd
            b = a + dd
            L = min(w - 2.2, float(r.uniform(8, 11.5) if not rich else r.uniform(11, 17)))
            D = min(dd * 0.26, float(r.uniform(5.2, 6.6) + 1.6 * rich))
            h = float(r.uniform(3.0, 3.5) + 0.8 * rich)
            s.house(H, cx + r.uniform(-0.6, 0.6), b - D / 2 - 1.2, 0, L, D, h)
            fw = float(r.uniform(3.6, 4.4))
            fl = min(dd * 0.42, float(r.uniform(6, 10)))
            fy = b - D - 2.6 - fl / 2
            if w > 11.5 and fl > 4:
                if r.uniform() < 0.82:
                    s.house(
                        '草屋' if poor and r.uniform() < 0.7 else '厢房',
                        x0 + fw / 2 + 0.9,
                        fy,
                        math.pi / 2,
                        fl,
                        fw,
                        h * 0.84,
                    )
                if r.uniform() < 0.70:
                    s.house(
                        '草屋' if poor and r.uniform() < 0.7 else '厢房',
                        x1 - fw / 2 - 0.9,
                        fy,
                        -math.pi / 2,
                        fl,
                        fw,
                        h * 0.84,
                    )
            if r.uniform() < (0.35 if c == 0 else 0.75) + 0.4 * rich:
                s.house('门屋', cx + r.uniform(-1, 1), a + 2.6, 0, min(w - 2, float(r.uniform(5, 8.5))), 3.4, 2.8)
            if r.uniform() < 0.42:
                s.tree(
                    cx + r.uniform(-w * 0.22, w * 0.22),
                    (a + b) / 2 + r.uniform(-3, 2) - 1,
                    float(r.uniform(0.55, 0.95)),
                    int(r.integers(6)),
                )
        if rich > 0.6 and w > 34:  # Garden
            for _ in range(int(r.integers(4, 11))):
                s.tree(
                    r.uniform(x0 + 3, x1 - 3),
                    r.uniform(y0 + 4, y1 - 3),
                    float(r.uniform(0.6, 1.05)),
                    int(r.integers(6)),
                )

    def block(s, x0, x1, y0, y1, rich=0.0, dens=0.93):
        """One sub-block: several rows of courtyards with narrow east-west lanes between them."""
        r = s.r
        y = y0
        while y < y1 - 11:
            d = float(r.uniform(20, 32) + rich * r.uniform(0, 45))
            d = d if y1 - (y + d) > 14 else y1 - y
            x = x0
            while x < x1 - 6.5:
                w = float(r.uniform(11, 19) + rich * r.uniform(3, 42))
                w = w if x1 - (x + w) > 8 else x1 - x
                if r.uniform() < dens:
                    s.yard(x + 0.15, x + w - 0.15, y + 0.2, y + d - 0.2, rich)
                elif r.uniform() < 0.6:
                    s.f.append((x, y, x + w, y + d, 1))
                    [
                        s.tree(r.uniform(x, x + w), r.uniform(y, y + d), float(r.uniform(0.5, 0.9)), int(r.integers(6)))
                        for _ in range(int(r.integers(1, 4)))
                    ]
                x += w
                if r.uniform() < 0.13:
                    x += float(r.uniform(2.0, 3.4))
            y += d + float(r.uniform(2.6, 4.6))

    def temple(s, x0, x1, y0, y1, tower=None, big=1.0):
        r = s.r
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, d = x1 - x0, y1 - y0
        s.box(x0, y0, x1, y1, 3.2, 0.9, 1, [('S', cx, 9)])
        s.house('大殿', cx, y0 + 8, 0, 22 * big, 9, 5.6, 0.6)
        n = max(2, int(d // 85))
        iw = min(w * 0.5, 96 * big)
        for i in range(n):
            y = y0 + d * (i + 1) / (n + 0.55)
            s.house('大殿', cx, y, 0, (38 - 5 * i) * big, (19 - 2 * i) * big, (8.2 - i) * big, 1.5 * big)
            for sg in (-1, 1):
                s.house(
                    '厢房',
                    cx + sg * iw / 2,
                    y - d / (n + 0.55) / 2 + 2,
                    sg * -math.pi / 2,
                    d / (n + 0.55) * 0.82,
                    6.5,
                    3.6,
                )
                s.house('正房', cx + sg * (iw / 4 + 10 * big), y + 2, 0, iw / 2 - 20 * big - 4, 6, 3.5)
        for sg in (-1, 1):  # Side compounds on both sides
            a, b = (x0 + 4, cx - iw / 2 - 9) if sg < 0 else (cx + iw / 2 + 9, x1 - 4)
            if b - a > 18:
                s.block(a, b, y0 + 6, y1 - 6, 0.35, 0.86)
        for _ in range(int(w * d / 900)):
            s.tree(
                r.uniform(cx - iw / 2 + 6, cx + iw / 2 - 6),
                r.uniform(y0 + 14, y1 - 6),
                float(r.uniform(0.7, 1.15)),
                int(r.integers(6)),
            )
        if tower:
            s.house('塔', *tower)


def rows_of_trees(L, x0, y0, x1, y1, st=8.5, keep=0.93, sc=(0.8, 1.15)):
    n = int(math.hypot(x1 - x0, y1 - y0) / st)
    r = L.r
    for i in range(n):
        if r.uniform() < keep:
            t = (i + 0.5 + r.uniform(-0.12, 0.12)) / n
            L.tree(
                x0 + (x1 - x0) * t + r.uniform(-0.5, 0.5),
                y0 + (y1 - y0) * t + r.uniform(-0.5, 0.5),
                float(r.uniform(*sc)),
                int(r.integers(6)),
            )


def ward(L, q, hole=None):
    r = L.r
    x0, x1, y0, y1 = q['x0'], q['x1'], q['y0'], q['y1']
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cross = '十字' in q['cross']
    n = q['name']
    farm = q['use'][0] == '农'
    rich = 0.75 if q['use'][0] == '官' else 0.0
    g = [('W', cy, 8), ('E', cy, 8)] + ([('S', cx, 8), ('N', cx, 8)] if cross else [])
    L.box(x0, y0, x1, y1, 3.1, 2.6, 1, g)
    for sd, c, _ in g:
        a = dict(W=(x0, cy, math.pi / 2), E=(x1, cy, -math.pi / 2), S=(cx, y0, 0), N=(cx, y1, 0))[sd]
        L.house('城楼', *a, 13, 6.5, 4.0, 3.6)
    if n == '靖善':
        L.temple(x0 + 14, x1 - 14, y0 + 14, y1 - 14, big=1.25)
        return  # Daxingshan Temple fills a whole ward
    X = [(x0 + 17, cx - 7.5), (cx + 7.5, x1 - 17)] if cross else [(x0 + 17, x1 - 17)]
    Y = [(y0 + 17, cy - 7.5), (cy + 7.5, y1 - 17)]
    for ix, (a, b) in enumerate(X):
        for iy, (c, d) in enumerate(Y):
            key = (n, ix, iy)
            T = dict(
                [
                    (('晋昌', 1, 0), ('慈恩', None)),
                    (('安仁', 0, 1), ('荐福', None)),
                    (('崇业', 0, 0), ('玄都', None)),
                    (('延康', 0, 0), ('西明', None)),
                    (('新昌', 0, 0), ('青龙', None)),
                    (('永阳', 1, 0), ('庄严', None)),
                    (('和平', 1, 0), ('总持', None)),
                    (('义宁', 1, 1), ('大秦', None)),
                ]
            ).get(key)
            if T:
                tw = {
                    '慈恩': ((a + b) / 2 + 4, c + (d - c) * 0.62, 0, 0, 25, 25, 64),
                    '荐福': ((a + b) / 2, c + (d - c) * 0.36, 0, 0, 11.4, 11.4, 45),
                    '庄严': ((a + b) / 2 + 70, c + (d - c) * 0.5, 0, 0, 36, 36, 97),
                    '总持': ((a + b) / 2 - 70, c + (d - c) * 0.5, 0, 0, 34, 34, 92),
                }.get(T[0])
                L.temple(a + 2, b - 2, c + 2, d - 2, (tw[0], tw[1], 0, tw[4], tw[4], tw[6]) if tw else None)
                continue
            mx, my = (a + b) / 2, (c + d) / 2
            lane = 2.6  # Then the cross lanes
            nx = 2 if b - a > 300 else 1
            xs = [(a, mx - lane), (mx + lane, b)] if nx == 2 or not cross else [(a, b)]
            if not cross and b - a > 420:
                k = 4
                e = np.linspace(a, b, k + 1)
                xs = [(e[i] + (lane if i else 0), e[i + 1] - (lane if i < k - 1 else 0)) for i in range(k)]
            for xa, xb in xs:
                for ya, yb in ((c, my - lane), (my + lane, d)):
                    if farm:
                        near = max(0, 1 - abs((ya + yb) / 2 - cy) / 140)
                        L.f.append((xa, ya, xb, yb, 2))
                        for _ in range(int(r.poisson(1.6 + 1.5 * near))):
                            w, dd = r.uniform(16, 34), r.uniform(20, 34)
                            px, py = r.uniform(xa, xb - w), r.uniform(ya, max(ya + 1, yb - dd))
                            L.yard(px, px + w, py, min(py + dd, yb), 0.0)
                            [
                                L.tree(
                                    px + r.uniform(-6, w + 6),
                                    py + r.uniform(-6, dd + 6),
                                    float(r.uniform(0.6, 1.0)),
                                    int(r.integers(6)),
                                )
                                for _ in range(5)
                            ]
                    else:
                        L.block(
                            xa,
                            xb,
                            ya,
                            yb,
                            rich if r.uniform() < 0.6 else rich * 0.3 + (0.25 if r.uniform() < 0.15 else 0),
                            0.94,
                        )
    for a, b, c, d in ((x0 + 20, cy - 6.3, x1 - 20, cy - 6.3), (x0 + 20, cy + 6.3, x1 - 20, cy + 6.3)) + (
        ((cx - 6.3, y0 + 20, cx - 6.3, y1 - 20), (cx + 6.3, y0 + 20, cx + 6.3, y1 - 20)) if cross else ()
    ):
        rows_of_trees(L, a, b, c, d, 11, 0.62, (0.6, 0.95))


def fill(L, x0, x1, y0, y1, near, k=0):
    """Land behind the market streets: cut irregularly into pieces a few dozen meters across, mixing rows of shops (both orientations), warehouse-inn courtyards, and open yards for stacking goods and selling animals. near(x,y,margin) = area occupied by the sample."""
    r = L.r
    w, h = x1 - x0, y1 - y0
    if max(w, h) > r.uniform(48, 88):
        g = float(r.uniform(2.6, 4.6))
        f = float(r.uniform(0.34, 0.66))
        if w > h * r.uniform(0.8, 1.25):
            m = x0 + w * f
            fill(L, x0, m - g / 2, y0, y1, near, k + 1)
            fill(L, m + g / 2, x1, y0, y1, near, k + 1)
        else:
            m = y0 + h * f
            fill(L, x0, x1, y0, m - g / 2, near, k + 1)
            fill(L, x0, x1, m + g / 2, y1, near, k + 1)
        return
    if w < 9 or h < 9:
        return
    hit = any(near(x, y, 4) for x in np.linspace(x0, x1, 8) for y in np.linspace(y0, y1, 8))
    u = r.uniform()
    H = math.pi / 2
    if u < 0.46 or hit:
        V = r.uniform() < (0.85 if hit else 0.5)
        L0, L1, A, B_ = (y0, y1, x0, x1) if V else (x0, x1, y0, y1)
        p = A + 2.6
        while p < B_ - 2.4:
            pair = p + 5.2 < B_ - 2.4 and r.uniform() < 0.8
            for e, ro in (((0, 1), (5.0, -1)) if pair else ((0, 1 if r.uniform() < 0.5 else -1),)):
                t = L0 + float(r.uniform(0, 3))
                D = float(r.uniform(4.2, 5.2))
                Hh = float(r.uniform(2.6, 3.2))
                while t < L1 - 4:
                    q = min(float(r.uniform(4.6, 12.5)), L1 - t)
                    m = t + q / 2
                    x, y = (p + e, m) if V else (m, p + e)
                    if not near(x, y, 3) and r.uniform() < 0.95:
                        L.house(
                            '楼' if r.uniform() < 0.03 else '草屋' if r.uniform() < 0.15 else '厢房',
                            x,
                            y,
                            (ro * H if V else (0 if ro < 0 else math.pi)),
                            q,
                            D + float(r.uniform(-0.4, 0.4)),
                            Hh + float(r.uniform(-0.2, 0.35)),
                        )
                    t += q + (float(r.uniform(1.6, 5.0)) if r.uniform() < 0.16 else 0.06)
            p += (5.0 if pair else 0) + 5.2 + float(r.uniform(2.8, 6.5))
    elif u < 0.84:
        L.block(x0, x1, y0, y1, float(r.choice([0.0, 0.15, 0.35])), 0.95)
    else:
        for _ in range(int(w * h / 260)):
            x, y = float(r.uniform(x0 + 4, x1 - 4)), float(r.uniform(y0 + 4, y1 - 4))
            e = min(x - x0, x1 - x, y - y0, y1 - y)
            if e < 9:
                L.house(
                    '草屋',
                    x,
                    y,
                    float(r.choice([0, H])),
                    float(r.uniform(4, 8)),
                    float(r.uniform(3, 4.2)),
                    float(r.uniform(2.2, 2.7)),
                )
        [
            L.tree(float(r.uniform(x0, x1)), float(r.uniform(y0, y1)), float(r.uniform(0.6, 1.0)), int(r.integers(6)))
            for _ in range(int(w * h / 420))
        ]
    [
        L.tree(x, y, float(r.uniform(0.5, 0.9)), int(r.integers(6)))
        for _ in range(int(w * h / 700) + 1)
        for x, y in [(float(r.uniform(x0, x1)), float(r.uniform(y0, y1)))]
        if not near(x, y, 4)
    ]


def market(L, q, hole):
    """The two markets: streets in a # grid, a ring of shops facing the street, rows back to back inside. hole=(x0,x1,y0,y1) is the sample, already built by market.py."""
    r = L.r
    x0, x1, y0, y1 = q['x0'], q['x1'], q['y0'], q['y1']
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = q['street'] / 2
    vx = [cx - 163.5, cx + 163.5]
    hy = [cy - 154.5, cy + 154.5]
    inh = lambda x, y, m=0: hole and hole[0] - m < x < hole[1] + m and hole[2] - m < y < hole[3] + m
    hx, hy_ = (hole[0] + 560, hole[2] + 84) if hole else (0, 0)
    near = lambda x, y, m=0: bool(hole) and (
        abs(x - hx) < 86 + m and -92 - m < y - hy_ < 130 + m or inh(x, y) and abs(x - hx) < 22 + m
    )
    gs = [('S', v, 9) for v in vx] + [('N', v, 9) for v in vx] + [('W', h, 9) for h in hy] + [('E', h, 9) for h in hy]
    L.box(x0, y0, x1, y1, 4.4, 3.6, 1, gs)
    for sd, c, _ in gs:
        a = dict(W=(x0, c, math.pi / 2), E=(x1, c, -math.pi / 2), S=(c, y0, 0), N=(c, y1, 0))[sd]
        L.house('城楼', *a, 20, 8, 5.0, 6.4)
        ux, uy = (0, 1) if sd in 'WE' else (1, 0)
        [L.house('方台', a[0] + ux * g * 8.6, a[1] + uy * g * 8.6, a[2], 9.2, 9.4, 6.4) for g in (-1, 1)]
    ex = [x0 + 16, vx[0] - s, vx[0] + s, vx[1] - s, vx[1] + s, x1 - 16]
    ey = [y0 + 16, hy[0] - s, hy[0] + s, hy[1] - s, hy[1] + s, y1 - 16]
    for i in range(3):
        for j in range(3):
            a, b, c, d = ex[2 * i] + 1.9, ex[2 * i + 1] - 1.9, ey[2 * j] + 1.9, ey[2 * j + 1] - 1.9

            def row(p, q_, fn):
                t = p
                while t < q_ - 4:
                    w = float(r.uniform(4.6, 9.4))
                    u = fn(t + w / 2)
                    t += w + (float(r.uniform(1.6, 2.6)) if r.uniform() < 0.12 else 0.05)
                    if not inh(u[0], u[1]):
                        L.house(
                            '楼' if r.uniform() < 0.05 else '草屋' if r.uniform() < 0.12 else '厢房',
                            u[0],
                            u[1],
                            u[2],
                            w,
                            float(r.uniform(4, 5.2)),
                            float(r.uniform(2.7, 3.3)),
                        )

            row(a, b, lambda t: (t, c + 2.4, 0))
            row(a, b, lambda t: (t, d - 2.4, math.pi))
            row(c + 6, d - 6, lambda t: (a + 2.4, t, -math.pi / 2))
            row(c + 6, d - 6, lambda t: (b - 2.4, t, math.pi / 2))
            fill(L, a + 6.2, b - 6.2, c + 6.2, d - 6.2, near)
    for v in vx:
        for sg in (-1, 1):
            n0 = len(L.t)
            rows_of_trees(L, v + sg * 7.2, y0 + 18, v + sg * 7.2, y1 - 18, 10, 0.8)
            L.t[n0:] = [t for t in L.t[n0:] if not inh(t[0], t[1], 2)]
    for h in hy:
        for sg in (-1, 1):
            n0 = len(L.t)
            rows_of_trees(L, x0 + 18, h + sg * 7.2, x1 - 18, h + sg * 7.2, 10, 0.8)
            L.t[n0:] = [t for t in L.t[n0:] if not inh(t[0], t[1], 2)]


from palace import palace


def build(seed=7, keep=True):
    P = json.load(open(R + '/city/plan.json'))
    L = Lay(seed)
    o = P['outer']
    W, E, N = o['x0'], o['x1'], o['y1']
    hx, hy = P['hero']['x'], P['hero']['y']
    hole = (hx - 560, hx + 294, hy - 84, hy + 338)
    for q in P['wards']:
        ward(L, q)
    for q in P['markets']:
        market(L, q, hole if keep and q['name'] == '西市' else None)
    for q in P['palaces']:
        palace(L, q)
    # Outer city wall and twelve gates
    by = dict(S=[], N=[], W=[], E=[])
    for n, x, y in P['gates']:
        sd = 'S' if y == 0 else 'W' if x <= W + 1 else 'E' if x >= E - 1 else None
        if sd:
            by[sd].append((sd, x if sd == 'S' else y, 44 if n == '明德门' else 20))
            L.house('方台', x, y, 0 if sd == 'S' else math.pi / 2, 56 if n == '明德门' else 34, 19, 10.5)
            L.house(
                '城楼',
                x,
                y,
                0 if sd == 'S' else math.pi / 2,
                50 if n == '明德门' else 28,
                15 if n == '明德门' else 12,
                8 if n == '明德门' else 6.5,
                10.5,
            )
    for sd in 'SWE':
        L.box(*((W, 0, E, 0) if sd == 'S' else (W, 0, W, N) if sd == 'W' else (E, 0, E, N)), 0, 0) if 0 else None
    for sd, a, b, c in (('S', W, E, 0), ('W', 0, N, W), ('E', 0, N, E)):
        q = a
        for _, g, w in sorted(by[sd], key=lambda g: g[1]) + [(0, b + 10, 20)]:
            L.wall(*((q, c, g - w / 2, c) if sd == 'S' else (c, q, c, g - w / 2)), 9.5, 11, 2)
            q = g + w / 2
    xb = 1410.15
    L.wall(W, N, -xb, N, 9.5, 11, 2)
    L.wall(xb, N, E, N, 9.5, 11, 2)
    # Street trees: one row each outside the ward walls and along the ditches
    C = P['cols']
    Rw = P['rows']
    for q in P['wards'] + P['markets']:
        a, b, c, d = q['x0'], q['x1'], q['y0'], q['y1']
        for z in ((a - 7, c, a - 7, d), (b + 7, c, b + 7, d), (a, c - 7, b, c - 7), (a, d + 7, b, d + 7)):
            rows_of_trees(L, *z, 8.8, 0.90)
    for sg in (-1, 1):
        rows_of_trees(L, sg * 52, 30, sg * 52, 5290, 8.2, 0.95, (0.9, 1.2))
        rows_of_trees(L, sg * 60, 30, sg * 60, 5290, 8.2, 0.9, (0.8, 1.1))
    x0, x1 = -xb, xb
    rows_of_trees(L, x0, 5300, x1, 5300, 8.5, 0.9)
    rows_of_trees(L, W, 5205, E, 5205, 8.5, 0.5)
    # Qujiang Pool, fields and villages outside the city
    r = L.r
    L.f.append((3850, -350, 4600, 520, 3))
    L.f += [
        (
            x,
            15800 + 900 * math.sin(x / 5200) + 500 * math.sin(x / 2100 + 1),
            x + 420,
            16500 + 900 * math.sin(x / 5200) + 500 * math.sin(x / 2100 + 1),
            3,
        )
        for x in range(-24000, 24000, 400)
    ]  # Wei River
    for _ in range(170):
        x, y = r.uniform(-9500, 9500), r.uniform(-6500, 14500)
        if W - 250 < x < E + 250 and -250 < y < N + 250 or (1300 < x < 3300 and N - 100 < y < N + 2500):
            continue
        for _ in range(int(r.integers(5, 26))):
            a, b = x + r.normal(0, 70), y + r.normal(0, 55)
            L.yard(a, a + r.uniform(13, 24), b, b + r.uniform(18, 28), 0.0)
            L.tree(a + r.uniform(-12, 12), b - 4, float(r.uniform(0.6, 1.1)), int(r.integers(6)))
    for _ in range(15000):
        x, y = r.uniform(-9500, 9500), r.uniform(-6500, 14500)
        if not (W - 40 < x < E + 40 and -40 < y < N + 40):
            L.tree(x, y, float(r.uniform(0.6, 1.2)), int(r.integers(6)))
    # No trees in front of city gates, ward gates or market gates
    B = np.array(L.b, np.float32)
    g = B[B[:, 0] == KI['城楼']][:, 1:3]
    T = np.array(L.t, np.float32)
    keep = np.ones(len(T), bool)
    for q in g:
        keep &= np.abs(T[:, :2] - q).max(1) > 11
    f = np.array(L.f, np.float32)
    pd = f[(f[:, 4] == 3) & (f[:, 1] < 14000)]
    il = f[f[:, 4] == 6]  # No trees in the pools; islands are fine
    for q in pd:
        keep &= ~(
            (
                np.abs((T[:, 0] - (q[0] + q[2]) / 2) / ((q[2] - q[0]) / 2 + 1)) ** 2.8
                + np.abs((T[:, 1] - (q[1] + q[3]) / 2) / ((q[3] - q[1]) / 2 + 1)) ** 2.8
                < 1
            )
            & ~np.any(
                [
                    ((T[:, 0] - (e[0] + e[2]) / 2) / ((e[2] - e[0]) / 2 - 3)) ** 2
                    + ((T[:, 1] - (e[1] + e[3]) / 2) / ((e[3] - e[1]) / 2 - 3)) ** 2
                    < 1
                    for e in il
                ],
                0,
            )
        )
    L.t = T[keep]
    return dict(b=B, w=np.array(L.w, np.float32), t=np.array(L.t, np.float32), f=np.array(L.f, np.float32), plan=P)


if __name__ == '__main__':
    import time

    t = time.time()
    D = build()
    print(
        'houses',
        len(D['b']),
        'wall segments',
        len(D['w']),
        'trees',
        len(D['t']),
        'fields and ponds',
        len(D['f']),
        '%.1fs' % (time.time() - t),
    )
    np.savez_compressed(R + '/city/layout.npz', **{k: v for k, v in D.items() if k != 'plan'})
    print({k: int((D['b'][:, 0] == i).sum()) for i, k in enumerate(KIND)})

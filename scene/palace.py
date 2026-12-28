"""Palace City, Imperial City, Daming Palace and Xingqing Palace. The order of gates and halls on the central axis, the widths of the Taiji Palace / Eastern Palace / Yeting Palace split, the Hanyuan Hall with its two pavilions, the three linked halls of the Linde Hall and the size of the Taiye Pool follow texts and excavations;
the boundaries of the offices and compounds on either side are not surveyed, so they are inferred as small blocks nested in large ones, separated by lanes, with no two alike in size, orientation or density.
"""

import math
import numpy as np

H = math.pi / 2


class Pal:
    def __init__(s, L, seed):
        s.L = L
        s.r = np.random.default_rng(seed)
        s.b0 = len(L.b)
        s.f0 = len(L.f)
        s.T = []

    def u(s, a, b):
        return float(s.r.uniform(a, b))

    def h(s, *a):
        s.L.house(*a)

    def pave(s, x0, y0, x1, y1, k=4):
        s.L.f.append((x0, y0, x1, y1, k))

    # ---- Galleries, platforms, halls ----
    def lang(s, x0, y0, x1, y1, face, D=5.2, Hh=3.7, z=0.0):
        """One gallery: face = direction of the open side (radians, 0 = south)"""
        l = math.hypot(x1 - x0, y1 - y0)
        if l > 4:
            s.h('廊', (x0 + x1) / 2, (y0 + y1) / 2, face, l, D, Hh, z)

    def ring(s, x0, x1, y0, y1, gates=(), D=5.2, Hh=3.7):
        """A ring of galleries, open inward; gates=[(side,position,width,gate type,gate length)]"""
        for sd, a, b, c, fc in (
            ('S', x0, x1, y0 + D / 2, 2 * H),
            ('N', x0, x1, y1 - D / 2, 0.0),
            ('W', y0 + D, y1 - D, x0 + D / 2, H),
            ('E', y0 + D, y1 - D, x1 - D / 2, -H),
        ):
            q = a
            for g in sorted((g for g in gates if g[0] == sd), key=lambda g: g[1]) + [(sd, b, 0, None, 0)]:
                e = g[1] - g[2] / 2
                s.lang(*((q, c, e, c) if sd in 'SN' else (c, q, c, e)), fc, D, Hh)
                q = g[1] + g[2] / 2
                if g[3]:
                    s.h(
                        g[3],
                        *((g[1], c) if sd in 'SN' else (c, g[1])),
                        0.0 if sd in 'SN' else H,
                        g[4],
                        7.5 if g[3] == '城楼' else 5.5,
                        5.2 if g[3] == '城楼' else 4.0,
                        0.3
                    )

    def hall(s, x, y, l, d, h, plat=1.5, rz=0.0, steps=True):
        a, b = (l + 7 + plat * 2, d + 7 + plat * 2)
        s.h('台基' if steps else '方台', x, y, rz, a, b, plat)
        s.h('大殿', x, y + (0 if rz else 0.5), rz, l, d, h, plat)

    def court(
        s,
        cx,
        y0,
        y1,
        w,
        hall,
        at=0.66,
        gate=('门屋', 12.0),
        ngate=None,
        ears=True,
        rear=0.0,
        sides=0.0,
        trees=0,
        D=5.4,
        axis=9.0,
    ):
        """One hall courtyard: a ring of galleries, a gate in the middle of the south side, the hall toward the north, flanked by side halls."""
        l, d, h, p = hall
        x0, x1 = cx - w / 2, cx + w / 2
        g = [('S', cx, gate[1] * 0.9, gate[0], gate[1])]
        if ngate:
            g.append(('N', cx, ngate[1] * 0.9, ngate[0], ngate[1]))
        s.ring(x0, x1, y0, y1, g, D, 3.6 + l * 0.012)
        y = y0 + (y1 - y0) * at
        s.hall(cx, y, l, d, h, p)
        s.pave(cx - axis / 2, y0 + D, cx + axis / 2, y - d / 2 - p - 4)
        s.pave(cx - l * 0.62, y - d / 2 - p - 14, cx + l * 0.62, y - d / 2 - p - 3)
        if ears and w - l > 46:
            e = min((w - l) / 2 - 20, 24)
            [s.h('大殿', cx + sg * (l / 2 + 10 + e / 2), y + 2, 0, e, d * 0.55, h * 0.62, p * 0.4) for sg in (-1, 1)]
        if rear:
            s.h('正房', cx, min(y + d / 2 + 16, y1 - D - 7), 0, rear, 8, 4.6, 0.4)
        if sides:
            [
                s.h('大殿', cx + sg * (w / 2 - D - 10), y0 + (y - y0) * 0.46, -sg * H, sides, 9, 5.0, 0.8)
                for sg in (-1, 1)
            ]
        for _ in range(trees):
            s.T.append((cx + s.u(-w / 2 + 12, w / 2 - 12), s.u(y0 + 10, y1 - 8), s.u(0.6, 1.0), 0.0))

    # ---- Offices and compounds: large blocks cut into small ones ----
    def split(s, x0, x1, y0, y1, style, mw=88.0, md=74.0, lane=5.0, depth=0):
        w, d = x1 - x0, y1 - y0
        if w < 16 or d < 16:
            return
        kw, kd = w / mw, d / md
        if max(kw, kd) > 1.05 + s.u(0, 0.35):
            t = s.u(0.36, 0.64)
            g = lane * s.u(0.7, 1.5) if depth < 2 else (0.0 if s.u(0, 1) < 0.35 else lane * s.u(0.5, 0.9))
            if kw > kd:
                c = x0 + w * t
                s.split(x0, c - g / 2, y0, y1, style, mw, md, lane, depth + 1)
                s.split(c + g / 2, x1, y0, y1, style, mw, md, lane, depth + 1)
            else:
                c = y0 + d * t
                s.split(x0, x1, y0, c - g / 2, style, mw, md, lane, depth + 1)
                s.split(x0, x1, c + g / 2, y1, style, mw, md, lane, depth + 1)
            return
        s.cell(x0, x1, y0, y1, style)

    def cell(s, x0, x1, y0, y1, style):
        w, d = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        L = s.L
        q = s.u(0, 1)
        big = w > 52 and d > 50
        P = dict(
            宫=(0.42, 0.68, 0.78, 0.965),
            署=(0.10, 0.76, 0.90, 0.975),
            库=(0.0, 0.18, 0.94, 0.96),
            园=(0.12, 0.22, 0.24, 0.99),
        )[style]
        if q < P[0] and big:  # small hall courtyard
            l = min(w * 0.5, s.u(20, 31))
            s.court(
                cx + s.u(-0.03, 0.03) * w,
                y0,
                y1,
                w,
                (l, l * 0.42, s.u(5.2, 6.6), s.u(0.9, 1.7)),
                s.u(0.58, 0.7),
                ('门屋', s.u(9, 14)),
                None,
                w > 85,
                s.u(0.4, 0.6) * l if d > 66 else 0.0,
                0.0 if w < 70 or s.u(0, 1) < 0.6 else s.u(14, 22),
                int(s.r.integers(0, 7)),
                4.8,
                s.u(4, 8),
            )
            return
        if q < P[1]:  # office courtyard: gate, main hall, rear hall, uneven side wings
            gx = cx + s.u(-0.12, 0.12) * w
            L.box(x0, y0, x1, y1, s.u(2.8, 3.7), 0.7, 0, [('S', gx, 4.5)])
            s.h('门屋', gx, y0 + 2.6, 0, s.u(8, 14), 5, 3.7)
            n = max(1, int(round(d / s.u(30, 42))))
            dd = d / n
            W = min(w - 6, s.u(17, 30))
            for k in range(n):
                y = y0 + dd * (k + 1) - s.u(6.5, 10)
                l = W * (1 if k == 0 else s.u(0.7, 1.1))
                l = min(l, w - 5)
                s.h(
                    '正房' if l < 18 or s.u(0, 1) < 0.5 else '大殿',
                    cx + s.u(-1.5, 1.5),
                    y,
                    0,
                    l,
                    s.u(7.5, 10),
                    s.u(4.3, 5.4),
                    s.u(0.3, 0.8),
                )
                fl = dd - s.u(17, 22)
                if fl > 8:
                    for sg in (-1, 1):
                        if s.u(0, 1) < 0.86:
                            s.h(
                                '厢房',
                                cx + sg * (w / 2 - s.u(4, 6)),
                                y0 + dd * k + fl / 2 + s.u(5, 8),
                                -sg * H,
                                fl * s.u(0.7, 1.0),
                                s.u(5, 6.4),
                                s.u(3.4, 4.1),
                            )
                if w > l + 26 and s.u(0, 1) < 0.6:
                    sg = 1 if s.u(0, 1) < 0.5 else -1
                    s.h('正房', cx + sg * (l / 2 + (w - l) / 4), y, 0, (w - l) / 2 - 7, 6, 3.8, 0.2)
            for _ in range(int(s.r.integers(1, 6))):
                s.T.append((s.u(x0 + 4, x1 - 4), s.u(y0 + 6, y1 - 4), s.u(0.55, 1.0), 0.0))
            if s.u(0, 1) < 0.35:
                s.pave(cx - w * 0.2, y0 + 7, cx + w * 0.2, y0 + dd * 0.6, 5)
            return
        if q < P[2]:  # storehouses and quarters: rows of long buildings
            L.box(x0, y0, x1, y1, 3.2, 0.8, 1, [('S', cx, 6)])
            ew = s.u(0, 1) < 0.6
            a, b = (d, w) if ew else (w, d)
            st = s.u(11.5, 17.0)
            m = max(1, int((a - 8) // st))
            o = (a - (m - 1) * st) / 2
            for k in range(m):
                if s.u(0, 1) < 0.07:
                    continue
                t = o + k * st
                l = (b - 8) * s.u(0.72, 1.0)
                e = s.u(-0.5, 0.5) * (b - 8 - l)
                s.h(
                    '厢房',
                    *((cx + e, y0 + t) if ew else (x0 + t, cy + e)),
                    0 if ew else (H if s.u(0, 1) < 0.5 else -H),
                    l,
                    s.u(6.5, 8.4),
                    s.u(3.4, 4.4),
                    0.2
                )
            return
        if q < P[3]:  # Garden
            L.box(x0, y0, x1, y1, 2.9, 0.6, 0, [('S', cx, 4)])
            s.pave(x0 + 1, y0 + 1, x1 - 1, y1 - 1, 7)
            px, py = s.u(x0 + w * 0.3, x1 - w * 0.3), s.u(y0 + d * 0.3, y1 - d * 0.35)
            if w > 38 and d > 38:
                rx, ry = w * s.u(0.14, 0.24), d * s.u(0.14, 0.24)
                L.f.append((px - rx, py - ry, px + rx, py + ry, 3))
                s.h('门屋', px + rx + 6, py, H, 7, 5, 3.4, 0.5)
            s.h('正房', cx, y1 - 7, 0, min(w - 8, s.u(12, 20)), 7, 4.2, 0.4)
            s.grove(x0 + 3, x1 - 3, y0 + 3, y1 - 3, int(w * d / s.u(110, 190)))
            return
        L.box(x0, y0, x1, y1, 3.0, 0.8, 1, [('S', cx, 6)])
        s.pave(x0 + 2, y0 + 2, x1 - 2, y1 - 2, 5)  # polo field, drill ground
        s.h('正房', cx, y1 - 6, 0, min(w - 8, 18), 7, 4.2, 0.6)

    def grove(s, x0, x1, y0, y1, n, sc=(0.65, 1.15)):
        """Clumped woodland: spread outward from a few centres, not sprinkled evenly."""
        if n < 1:
            return
        k = max(1, int(n / 14))
        C = [(s.u(x0, x1), s.u(y0, y1), s.u(8, 26)) for _ in range(k)]
        for _ in range(n):
            a, b, q = C[int(s.r.integers(k))]
            x, y = a + s.r.normal(0, q), b + s.r.normal(0, q)
            s.T.append((min(max(x, x0), x1) + s.u(-2, 2), min(max(y, y0), y1) + s.u(-2, 2), s.u(*sc), 0.0))

    def isle(s, x0, y0, x1, y1):
        s.L.f.append((x0, y0, x1, y1, 6))

    def close(s):
        """Keep trees out of buildings, ponds and paved walks."""
        if not s.T:
            return
        T = np.array(s.T)
        B = np.array(s.L.b[s.b0 :])
        ok = np.ones(len(T), bool)
        B = B[(B[:, 5] < 200)]
        for i in range(0, len(T), 2000):
            q = T[i : i + 2000]
            d = q[:, None, :2] - B[None, :, 1:3]
            c, z = np.cos(B[:, 4]), np.sin(B[:, 4])
            u = d[..., 0] * c + d[..., 1] * z
            v = -d[..., 0] * z + d[..., 1] * c
            ok[i : i + 2000] = ~((np.abs(u) < B[:, 5] / 2 + 2.2) & (np.abs(v) < B[:, 6] / 2 + 2.4)).any(1)
        for f in s.L.f[s.f0 :]:
            if f[4] == 3:
                a, b = (f[0] + f[2]) / 2, (f[1] + f[3]) / 2
                ok &= ~(
                    (np.abs(T[:, 0] - a) / ((f[2] - f[0]) / 2 + 2)) ** 2.6
                    + (np.abs(T[:, 1] - b) / ((f[3] - f[1]) / 2 + 2)) ** 2.6
                    < 1
                ) | np.array(
                    [any(g[4] == 6 and g[0] < x < g[2] and g[1] < y < g[3] for g in s.L.f[s.f0 :]) for x, y in T[:, :2]]
                )
            elif f[4] == 4:
                ok &= ~((T[:, 0] > f[0] - 1) & (T[:, 0] < f[2] + 1) & (T[:, 1] > f[1] - 1) & (T[:, 1] < f[3] + 1))
        for x, y, sc, _ in T[ok]:
            s.L.tree(float(x), float(y), float(sc), int(s.r.integers(6)))


def gate(p, x, y, l, d=15.0, base=11.0, rz=0.0, que=0.0):
    """City gate: a tower on a masonry base. que>0 adds flanking que towers."""
    p.h('方台', x, y, rz, l + 15, d + 9, base)
    p.h('城楼', x, y, rz, l, d, 7.5, base)
    for sg in (-1, 1):
        if que:
            X, Y = x + sg * que, y - 22
            p.h('方台', X, Y, 0, 17, 20, base + 1)
            p.h('楼', X, Y, 0, 14, 11, 5.0, base + 1)
            p.h('方台', x + sg * que, y - 6, 0, 9, 14, base)


def gongcheng(L, q):
    p = Pal(L, 31)
    X0, X1, Y0, Y1 = q['x0'], q['x1'], q['y0'], q['y1']
    y = lambda t: Y0 + t
    W, E = X0 + 702.5, X1 - 832.8
    ax = (E + X1) / 2  # Yeting Palace 702.5 m, Eastern Palace 832.8 m: excavation figures
    L.box(
        X0,
        Y0,
        X1,
        Y1,
        11.0,
        14,
        2,
        [
            ('S', 0, 30),
            ('S', 250, 12),
            ('S', -250, 12),
            ('S', ax, 20),
            ('N', -20, 22),
            ('N', 360, 12),
            ('N', ax, 14),
            ('W', y(760), 12),
        ],
    )
    L.wall(W, Y0, W, Y1, 9.0, 8, 2)
    L.wall(E, Y0, E, Y1, 9.0, 8, 2)
    gate(p, 0, Y0, 48, 17, 11.5, 0, 64)
    [gate(p, sg * 250, Y0, 20, 9, 11) for sg in (-1, 1)]
    gate(p, ax, Y0, 32, 12, 11)
    gate(p, -20, Y1, 34, 12, 11)
    gate(p, 360, Y1, 18, 9, 11)
    gate(p, ax, Y1, 20, 9, 11)
    # ---- Taiji Palace axis: Chengtian Gate, Jiade Gate, Taiji Gate, Taiji Hall, Zhuming Gate, Liangyi Gate, Liangyi Hall, Ganlu Gate, Ganlu Hall, Yanjia Hall, Chengxiang Hall, Xuanwu Gate
    for x in (-1, 1):
        p.lang(x * 118, y(16), x * 118, y(150), -x * H, 6.2, 4.4)
    p.pave(-9, y(10), 9, y(150))
    p.h('城楼', 0, y(152), 0, 32, 11, 6.2, 0.9)
    [p.lang(sg * 18, y(152), sg * 118, y(152), 2 * H, 6, 4.2) for sg in (-1, 1)]
    p.court(0, y(160), y(262), 226, (20, 9, 5.4, 0.8), 0.55, ('门屋', 2.0), ('城楼', 46), False, 0.0, 0.0, 0, 6.0, 13)
    p.L.b.pop() if False else None
    p.court(0, y(268), y(462), 262, (60, 26, 11.5, 4.2), 0.72, ('门屋', 2.0), ('城楼', 26), True, 0.0, 34.0, 0, 6.4, 15)
    [p.h('楼', sg * 102, y(300), 0, 16, 12, 6.4, 2.2) for sg in (-1, 1)]
    p.pave(-70, y(300), 70, y(368), 5)
    p.court(0, y(470), y(540), 170, (24, 9, 5.6, 0.9), 0.6, ('门屋', 2.0), ('城楼', 28), False, 0.0, 0.0, 4, 5.6, 9)
    p.court(0, y(546), y(704), 206, (44, 19, 9.2, 2.8), 0.68, ('门屋', 2.0), None, True, 26.0, 24.0, 6, 6.0, 10)
    p.court(160, y(566), y(700), 104, (27, 11.5, 6.8, 1.5), 0.64, ('门屋', 13), None, False, 16.0, 0.0, 5)
    p.court(
        -160, y(574), y(704), 104, (25, 11, 6.6, 1.4), 0.62, ('门屋', 12), None, False, 17.0, 0.0, 6
    )  # Wanchun, Qianqiu
    p.pave(W + 8, y(711), E - 8, y(727), 5)
    p.h('城楼', 0, y(734), 0, 28, 10, 5.8, 0.8)  # the Yongxiang lane runs east to west
    p.court(0, y(740), y(884), 188, (40, 17, 8.6, 2.4), 0.66, ('门屋', 2.0), ('门屋', 14), True, 22.0, 22.0, 8, 6.0, 9)
    p.court(150, y(748), y(872), 98, (26, 11, 6.6, 1.4), 0.6, ('门屋', 12), None, False, 15.0, 0.0, 7)
    p.court(
        -154, y(744), y(866), 102, (24, 11, 6.4, 1.3), 0.64, ('门屋', 11), None, False, 14.0, 0.0, 6
    )  # Shenlong, Anren
    p.court(-8, y(894), y(1012), 150, (33, 14, 7.4, 1.8), 0.62, ('门屋', 13), None, True, 18.0, 0.0, 10)
    p.court(10, y(1026), y(1122), 120, (27, 12, 6.8, 1.5), 0.6, ('门屋', 12), None, False, 0.0, 0.0, 9)
    # the two Secretariats, History Office, Hongwen Institute, Wude Hall, Baifu Hall...: on both sides of the axis
    p.court(395, y(500), y(660), 150, (36, 16, 8.0, 2.0), 0.64, ('城楼', 18), None, True, 22.0, 18.0, 6)
    p.court(-420, y(520), y(680), 140, (31, 13, 7.0, 1.7), 0.66, ('门屋', 14), None, True, 20.0, 16.0, 5)
    p.split(136, E - 12, y(14), y(262), '署', 92, 80)
    p.split(W + 12, -136, y(14), y(262), '署', 96, 78)
    p.split(150, E - 12, y(272), y(488), '署', 78, 70)
    p.split(W + 12, -150, y(272), y(506), '署', 84, 72)
    p.split(220, 308, y(506), y(704), '宫', 80, 72)
    p.split(-338, -222, y(526), y(704), '宫', 74, 66)
    p.split(480, E - 12, y(500), y(704), '库', 90, 80)
    p.split(W + 12, -500, y(520), y(704), '宫', 84, 78)
    p.split(208, E - 12, y(736), y(960), '宫', 82, 74)
    p.split(W + 12, -214, y(736), y(930), '宫', 90, 76)
    p.split(-214, -96, y(894), y(1010), '宫', 80, 70)
    # north garden: the Four Seas pools, Lingyan Pavilion, Wangyun Pavilion, rockery pond
    for a in ((-300, 1010, -110, 1120), (-150, 1190, 60, 1330), (-430, 1180, -260, 1390), (300, 1050, 455, 1260)):
        L.f.append((a[0], y(a[1]), a[2], y(a[3]), 3))
    p.isle(-75, y(1235), -25, y(1280))
    p.h('楼', -50, y(1258), 0, 11, 9, 4.6, 0.8)
    p.isle(352, y(1130), 392, y(1172))
    p.h('门屋', 372, y(1150), 0, 9, 6, 3.6, 0.7)
    p.hall(200, y(1130), 24, 13, 6.0, 2.2)
    p.h('楼', 200, y(1130), 0, 20, 11, 5.4, 2.2)
    p.court(505, y(980), y(1110), 104, (26, 11, 6.4, 1.4), 0.62, ('门屋', 12), None, False, 0.0, 0.0, 8)
    p.court(175, y(1210), y(1330), 110, (28, 12, 6.6, 1.5), 0.63, ('门屋', 12), None, False, 16.0, 0.0, 9)
    p.h('门屋', -210, y(1215), 0, 9, 6, 3.6, 1.0)
    p.h('门屋', -345, y(1405), 0, 10, 6, 3.6, 0.6)
    p.pave(W + 10, y(1010), E - 10, y(1478), 7)
    p.split(-690, -450, y(950), y(1150), '园', 95, 90)
    p.split(480, E - 12, y(1130), y(1330), '园', 90, 90)
    p.lang(W + 30, y(1440), -120, y(1440), 0)
    p.lang(90, y(1440), 330, y(1440), 0)
    p.grove(W + 16, E - 16, y(1015), y(1430), 620)
    # ---- Eastern Palace: Jiafu Gate, Chongming Gate, Jiade Hall, Chongjiao Hall, Lizheng Hall, Guangtian Hall, Cheng'en Hall, Xuande Gate
    p.pave(ax - 7, y(12), ax + 7, y(150))
    p.h('城楼', ax, y(154), 0, 28, 10, 6.0, 0.8)
    [p.lang(ax + sg * 16, y(154), ax + sg * 92, y(154), 2 * H) for sg in (-1, 1)]
    p.court(ax, y(162), y(340), 196, (48, 20, 9.4, 2.8), 0.68, ('门屋', 2.0), ('门屋', 16), True, 0.0, 26.0, 2, 6.0, 11)
    p.court(ax, y(350), y(478), 158, (34, 15, 7.6, 1.9), 0.62, ('门屋', 14), None, True, 20.0, 0.0, 7)
    p.court(ax - 6, y(490), y(626), 166, (36, 15, 7.8, 1.9), 0.65, ('门屋', 14), None, True, 22.0, 20.0, 8)
    p.court(ax + 4, y(640), y(752), 142, (30, 13, 7.0, 1.6), 0.62, ('门屋', 13), None, False, 18.0, 0.0, 8)
    p.court(ax, y(764), y(872), 128, (27, 12, 6.6, 1.4), 0.6, ('门屋', 12), None, False, 0.0, 0.0, 9)
    p.split(E + 12, ax - 108, y(14), y(470), '署', 88, 76)
    p.split(ax + 108, X1 - 14, y(14), y(420), '署', 90, 74)
    p.split(E + 12, ax - 92, y(480), y(880), '宫', 84, 76)
    p.split(ax + 94, X1 - 14, y(430), y(880), '宫', 88, 72)
    p.split(E + 12, X1 - 14, y(894), y(1130), '宫', 104, 86)
    L.f.append((ax - 190, y(1190), ax + 40, y(1350), 3))
    p.isle(ax - 100, y(1250), ax - 60, y(1290))
    p.h('门屋', ax - 80, y(1270), 0, 9, 6, 3.6, 0.6)
    p.pave(E + 10, y(1140), X1 - 10, y(1478), 7)
    p.court(ax + 200, y(1170), y(1300), 120, (28, 12, 6.6, 1.5), 0.6, ('门屋', 12), None, True, 0.0, 0.0, 10)
    p.grove(E + 16, X1 - 18, y(1150), y(1460), 330)
    # ---- Yeting Palace: Palace Domestic Service at the south end, rows of small courts for palace women in the middle, the Great Granary at the north end
    p.split(X0 + 12, W - 12, y(14), y(270), '署', 80, 70)
    mid = (X0 + W) / 2
    for a, b in ((X0 + 12, mid - 6), (mid + 6, W - 12)):
        t = 280.0
        while t < 1010:
            e = p.u(58, 96)
            if p.u(0, 1) < 0.22:
                p.split(a, b, y(t), y(t + e), '署' if p.u(0, 1) < 0.5 else '库', 78, 66)
            else:
                L.block(a, b, y(t), y(t + e), 0.16, 0.97)
            t += e + p.u(5, 8)
    p.split(X0 + 14, W - 14, y(1110), y(1470), '库', 120, 104)
    rows(L, mid, y(276), mid, y(1010), 11, 0.6)
    p.close()


def rows(L, x0, y0, x1, y1, st=8.5, keep=0.9, sc=(0.75, 1.1)):
    n = int(math.hypot(x1 - x0, y1 - y0) / st)
    for i in range(n):
        if L.r.uniform() < keep:
            t = (i + 0.5) / n
            L.tree(
                x0 + (x1 - x0) * t + L.r.uniform(-0.5, 0.5),
                y0 + (y1 - y0) * t + L.r.uniform(-0.5, 0.5),
                float(L.r.uniform(*sc)),
                int(L.r.integers(6)),
            )


def huangcheng(L, q):
    """Imperial City: seven north–south streets and five east–west; Imperial Ancestral Temple in the southeast corner, Altar of Soil and Grain in the southwest, the rest ministries and offices. The northernmost cross street is over 200 m wide and left empty."""
    p = Pal(L, 47)
    x0, x1, y0, y1 = q['x0'], q['x1'], q['y0'], q['y1']
    gs = [
        ('S', 0, 26),
        ('S', -830, 14),
        ('S', 830, 14),
        ('W', y0 + 640, 12),
        ('E', y0 + 640, 12),
        ('W', y1 - 120, 12),
        ('E', y1 - 120, 12),
    ]
    L.box(x0, y0, x1, y1, 10.5, 11, 2, gs)
    gate(p, 0, y0, 46, 17, 10.5)
    [gate(p, sg * 830, y0, 26, 11, 10.5) for sg in (-1, 1)]
    [gate(p, x, y, 20, 9, 10.5, H) for x in (x0, x1) for y in (y0 + 640, y1 - 120)]
    xs = [x0 + 24, -830 - 15, -830 + 15, -425, -399, -50, 50, 399, 425, 830 - 15, 830 + 15, x1 - 24]
    ys = [y0 + 26, y0 + 252, y0 + 468, y0 + 700, y0 + 938, y0 + 1160, y0 + 1392, y1 - 226]
    for i in range(7):
        c, d = ys[i] + (8 if i else 4), ys[i + 1] - 9
        for j in range(0, 12, 2):
            a, b = xs[j], xs[j + 1]
            if i == 0 and j in (0, 10):  # Altar of Soil and Grain, Ancestral Temple: shrines among trees
                cx, cy = (a + b) / 2, (c + d) / 2
                L.box(a, c, b, d, 4.2, 1.6, 1, [('S', cx, 12), ('N', cx, 8)])
                p.pave(a + 2, c + 2, b - 2, d - 2, 7)
                p.pave(cx - 6, c + 4, cx + 6, cy - 40)
                if j:
                    p.court(
                        cx,
                        c + 44,
                        d - 16,
                        210,
                        (52, 17, 7.6, 2.2),
                        0.68,
                        ('城楼', 22),
                        None,
                        False,
                        0.0,
                        30.0,
                        0,
                        6.0,
                        10,
                    )
                    p.h('楼', cx - 150, c + 80, 0, 12, 9, 4.4, 0.6)
                else:
                    [
                        L.box(
                            cx - t,
                            cy - t,
                            cx + t,
                            cy + t,
                            2.6,
                            0.9,
                            1,
                            [(k, cx if k in 'SN' else cy, 8) for k in 'SNWE'],
                        )
                        for t in (58,)
                    ]
                    p.h('方台', cx, cy, 0, 34, 34, 2.4)
                    p.h('方台', cx, cy, 0, 20, 20, 3.8)
                    p.h('大殿', cx, d - 24, 0, 26, 11, 6.0, 1.0)
                p.grove(a + 8, b - 8, c + 8, d - 8, 260, (0.85, 1.3))
                continue
            if j in (4, 6) and i == 4:  # large offices such as the Department of State Affairs
                cx = (a + b) / 2
                p.court(cx, c, d, b - a - 4, (38, 16, 7.8, 1.8), 0.66, ('城楼', 20), None, True, 28.0, 26.0, 8, 5.6, 9)
                continue
            p.split(
                a,
                b,
                c,
                d,
                '库' if L.r.uniform() < 0.16 else '署',
                float(L.r.uniform(74, 118)),
                float(L.r.uniform(62, 92)),
                6.0,
            )
        if i:
            [
                rows(L, sg * a, ys[i] - 3, sg * b, ys[i] - 3, 12, 0.75)
                for sg in (-1, 1)
                for a, b in ((52, 394), (430, 812), (848, x1 - 34))
            ]  # no trees at junctions; the middle of the imperial way stays clear
    for sg in (-1, 1):
        rows(L, sg * 42, y0 + 24, sg * 42, y1 - 236, 9, 0.92)
        rows(L, sg * 412, y0 + 24, sg * 412, y1 - 236, 11, 0.7)
        rows(L, sg * (830 + 11), y0 + 30, sg * (830 + 11), y1 - 236, 11, 0.7)
    p.pave(-7, y0 + 12, 7, y1 - 14, 5)
    [rows(L, sg * 54, y1 - 222, sg * (x1 - 40), y1 - 222, 13, 0.45) for sg in (-1, 1)]
    p.close()


def daming(L, q):
    p = Pal(L, 59)
    P = q['poly']
    [L.wall(*P[i], *P[(i + 1) % len(P)], 9, 10, 2) for i in range(len(P))]
    bx, y0 = P[0]
    cx = bx + 640
    y = lambda t: y0 + t
    ex = lambda t: float(np.interp(y0 + t, [8651.7, 9951.7, 10907.7], [3114, 2910, 2575])) - 14
    gate(p, cx, y0, 62, 18, 11.5)
    [gate(p, cx + o, y0, 18, 9, 10.5) for o in (-420, 430)]
    gate(p, cx - 60, 10907.7, 30, 11, 11)
    # Danfeng Gate to Hanyuan Hall: a 600 m forecourt crossed by the Longshou Canal
    p.pave(cx - 24, y(14), cx + 24, y(520), 5)
    L.f.append((bx + 14, y(150), cx - 30, y(161), 3))
    L.f.append((cx + 30, y(150), ex(150), y(161), 3))
    [rows(L, cx + sg * 70, y(30), cx + sg * 70, y(470), 10, 0.9) for sg in (-1, 1)]
    p.split(bx + 30, cx - 130, y(40), y(138), '库', 130, 92)
    p.split(cx + 140, ex(100) - 60, y(40), y(138), '署', 120, 92)
    p.grove(bx + 30, cx - 110, y(180), y(420), 260)
    p.grove(cx + 110, ex(300) - 20, y(180), y(420), 300)
    for sg in (-1, 1):
        p.court(
            cx + sg * 250, y(400), y(520), 130, (38, 14, 7.2, 1.6), 0.6, ('门屋', 14), None, False, 0.0, 0.0, 3
        )  # east and west audience halls
    # Hanyuan Hall: high platform, Dragon Tail ramps, the Xiangluan and Qifeng pavilions linked by flying galleries
    y1 = y(610)
    p.h('方台', cx, y1 - 6, 0, 150, 74, 4.0)
    p.h('方台', cx, y1, 0, 112, 56, 8.0)
    p.h('台基', cx, y1 + 4, 0, 80, 42, 3.4, 8.0)
    p.h('大殿', cx, y1 + 4, 0, 67, 29, 13, 11.4)
    for k in range(12):
        p.h('方台', cx, y1 - 46 - k * 5.4, 0, 30, 5.8, 8.0 - k * 0.66)  # Dragon Tail ramps
    for sg in (-1, 1):
        X = cx + sg * 108
        p.h('方台', X, y1 - 46, 0, 26, 30, 13)
        p.h('楼', X, y1 - 46, 0, 20, 15, 7.0, 13)
        p.h('方台', cx + sg * 78, y1 - 2, 0, 42, 9, 8.5)
        p.lang(cx + sg * 42, y1, cx + sg * 100, y1, 0, 6.5, 4.2, 8.5)
        p.h('方台', X, y1 - 14, 0, 9, 44, 8.5)
        p.lang(X, y1 - 34, X, y1 + 4, -sg * H, 6.5, 4.2, 8.5)
    # cross wall in line with Hanyuan Hall, the Jinwu guard compounds on both sides and the trees before the hall
    L.wall(bx + 12, y(590), cx - 122, y(590), 6.5, 3, 1)
    L.wall(cx + 122, y(590), ex(590), y(590), 6.5, 3, 1)
    p.h('城楼', cx - 200, y(590), 0, 18, 9, 5.4, 0.6)
    p.h('城楼', cx + 200, y(590), 0, 18, 9, 5.4, 0.6)
    p.split(bx + 18, cx - 180, y(604), y(796), '署', 104, 86)
    p.split(cx + 180, ex(790), y(604), y(796), '署', 108, 90)
    p.grove(cx - 170, cx - 40, y(690), y(796), 50)
    p.grove(cx + 40, cx + 170, y(690), y(796), 46)
    p.court(cx - 430, y(410), y(560), 150, (32, 14, 7.2, 1.6), 0.62, ('门屋', 14), None, True, 20.0, 18.0, 6)
    p.court(cx + 440, y(400), y(556), 160, (33, 14, 7.2, 1.6), 0.62, ('门屋', 14), None, True, 20.0, 18.0, 6)
    p.split(bx + 18, cx - 520, y(400), y(576), '库', 90, 80)
    p.split(cx + 540, ex(570), y(390), y(576), '署', 100, 84)
    for a in range(30, 585, 45):
        p.pave(bx + 16, y(a), cx - 66, y(a + 45.5), 7) if a > 165 else 0
        p.pave(cx + 66, y(a), ex(a + 45) - 6, y(a + 45.5), 7) if a > 165 else 0
    # Xuanzheng, Zichen and Yanying halls, Penglai, Hanliang
    L.wall(bx + 12, y(806), cx - 24, y(806), 6.5, 3, 1)
    L.wall(cx + 24, y(806), ex(806), y(806), 6.5, 3, 1)
    p.pave(cx - 14, y(660), cx + 14, y(800), 5)
    p.court(cx, y(806), y(985), 320, (60, 25, 11.0, 3.4), 0.66, ('城楼', 44), ('城楼', 26), True, 0.0, 34.0, 2, 6.6, 15)
    p.pave(cx - 90, y(830), cx + 90, y(892), 5)
    p.court(cx, y(996), y(1130), 210, (48, 20, 9.4, 2.8), 0.64, ('门屋', 2.0), None, True, 26.0, 24.0, 5, 6.0, 11)
    p.court(cx - 190, y(1010), y(1130), 110, (30, 13, 7.0, 1.7), 0.62, ('门屋', 13), None, False, 18.0, 0.0, 5)
    p.court(cx + 8, y(1150), y(1290), 190, (42, 17, 8.6, 2.4), 0.64, ('门屋', 16), None, True, 24.0, 20.0, 9)
    p.court(cx - 4, y(1306), y(1420), 170, (38, 15, 8.0, 2.2), 0.66, ('门屋', 14), None, True, 0.0, 0.0, 10)
    p.court(cx + 200, y(1160), y(1284), 116, (29, 12, 6.8, 1.6), 0.62, ('门屋', 12), None, False, 16.0, 0.0, 7)
    p.court(cx - 196, y(1150), y(1280), 118, (28, 12, 6.8, 1.6), 0.6, ('门屋', 12), None, False, 16.0, 0.0, 8)
    p.split(bx + 18, cx - 172, y(822), y(990), '署', 98, 80)
    p.split(cx + 172, ex(990), y(822), y(990), '署', 100, 82)
    p.split(bx + 18, cx - 256, y(1004), y(1290), '宫', 100, 84)
    p.split(cx + 270, ex(1290), y(1004), y(1290), '宫', 96, 80)
    p.split(cx + 120, ex(1140), y(1004), y(1140), '宫', 90, 80) if False else None
    p.split(cx + 118, cx + 262, y(1004), y(1140), '宫', 90, 80)
    # Taiye Pool: west pool about 484×310, smaller east pool, Penglai island in the water; a long run of galleries on the south shore
    L.f.append((cx - 270, y(1470), cx + 214, y(1780), 3))
    L.f.append((cx + 262, y(1500), cx + 452, y(1690), 3))
    L.f.append((cx + 190, y(1580), cx + 290, y(1604), 3))
    p.isle(cx - 70, y(1575), cx + 50, y(1665))
    p.hall(cx - 10, y(1622), 22, 11, 6.0, 1.6)
    p.h('门屋', cx + 26, y(1600), 0, 8, 5.5, 3.4, 0.8)
    p.lang(cx - 262, y(1444), cx - 20, y(1444), 0)
    p.lang(cx + 20, y(1444), cx + 240, y(1444), 0)
    p.lang(cx - 290, y(1452), cx - 290, y(1640), H)
    [p.pave(bx + 16, y(a), ex(a + 45) - 6, y(a + 45.5), 7) for a in range(1430, 2215, 45)]
    # Linde Hall: front, middle and rear halls linked on a two-tier platform, towers east and west, a large gallery ring
    mx = bx + 180
    p.ring(mx - 92, mx + 96, y(1395), y(1610), [('S', mx, 16, '城楼', 20), ('E', y(1500), 12, '门屋', 12)], 6.4, 4.4)
    p.h('方台', mx, y(1505), H, 132, 78, 2.6)
    p.h('台基', mx, y(1505), 0, 66, 108, 2.8, 2.6)
    p.h('大殿', mx, y(1472), 0, 58, 19, 9.0, 5.4)
    p.h('大殿', mx, y(1500), 0, 58, 26, 12.0, 5.4)
    p.h('大殿', mx, y(1532), 0, 58, 20, 9.4, 5.4)
    [p.h('楼', mx + sg * 46, y(1512), 0, 15, 12, 6.4, 6.0) for sg in (-1, 1)]
    p.pave(mx - 50, y(1404), mx + 50, y(1440), 5)
    # Sanqing Hall, Dafu Hall, Shicui Hall, Hanbing...: scattered north and west of the pool
    p.court(bx + 190, y(2000), y(2150), 130, (34, 20, 8.4, 6.0), 0.6, ('门屋', 14), None, False, 0.0, 0.0, 8)
    p.court(bx + 170, y(1690), y(1830), 130, (33, 14, 7.4, 1.9), 0.62, ('门屋', 13), None, True, 18.0, 0.0, 10)
    p.court(cx - 60, y(1880), y(2010), 150, (32, 14, 7.2, 1.8), 0.62, ('门屋', 13), None, True, 20.0, 0.0, 10)
    p.court(cx + 300, y(1800), y(1930), 130, (30, 13, 7.0, 1.7), 0.6, ('门屋', 12), None, False, 16.0, 0.0, 12)
    p.split(cx + 330, ex(1480), y(1320), y(1480), '宫', 96, 84)
    p.split(cx - 250, cx + 240, y(2060), y(2200), '库', 110, 90)
    p.hall(cx + 380, y(2080), 26, 13, 6.6, 3.0)
    p.grove(bx + 20, ex(2200), y(1440), y(2235), 900)
    p.close()


def xingqing(L, q):
    p = Pal(L, 71)
    x0, x1, y0, y1 = q['x0'], q['x1'], q['y0'], q['y1']
    cx = (x0 + x1) / 2
    L.box(x0, y0, x1, y1, 8, 6, 2, [('W', y0 + 800, 14), ('E', y0 + 800, 10), ('S', cx - 60, 12)])
    gate(p, x0, y0 + 800, 22, 10, 8.5, H)
    gate(p, cx - 60, y0, 20, 9, 8.5)
    L.f.append((cx - 450, y0 + 150, cx + 450, y0 + 600, 3))
    p.isle(cx + 120, y0 + 330, cx + 210, y0 + 400)
    p.h('楼', x0 + 110, y0 + 60, 0, 44, 14, 7, 2)
    p.h('楼', x0 + 60, y0 + 116, H, 34, 14, 7, 2)
    p.hall(cx + 165, y0 + 365, 20, 10, 5.6, 1.2)
    p.pave(x0 + 8, y0 + 8, x1 - 8, y0 + 660, 7)
    p.court(cx - 250, y0 + 680, y0 + 830, 170, (40, 17, 8.2, 2.2), 0.64, ('城楼', 18), None, True, 22.0, 20.0, 6)
    p.court(cx - 20, y0 + 850, y0 + 990, 160, (36, 15, 7.6, 1.9), 0.62, ('门屋', 14), None, True, 20.0, 0.0, 8)
    p.split(x0 + 16, cx - 350, y0 + 676, y1 - 16, '宫', 98, 82)
    p.split(cx - 150, x1 - 16, y0 + 676, y0 + 836, '宫', 100, 80)
    p.split(cx - 340, cx - 116, y0 + 850, y1 - 16, '宫', 92, 80)
    p.split(cx + 76, x1 - 16, y0 + 850, y1 - 16, '宫', 96, 84)
    p.split(cx - 104, cx + 66, y0 + 1004, y1 - 16, '园', 80, 80)
    p.grove(x0 + 16, x1 - 16, y0 + 16, y0 + 655, 420)
    p.close()


def palace(L, q):
    dict(宫城=gongcheng, 皇城=huangcheng, 大明宫=daming, 兴庆宫=xingqing)[q['name']](L, q)

"""Pottery shop and wine shop"""

import math
import numpy as np
from kit_goods_lib import *
import kit_goods_lib as L


def guan(H, R, mat_, rg, n=48, res=0.009, **k):
    """One jar: returns (M, radius, profile)"""
    kw = dict(
        zs=rg.uniform(0.56, 0.68),
        rb=rg.uniform(0.50, 0.62),
        rn=rg.uniform(0.42, 0.60),
        hn=rg.uniform(0.05, 0.11),
        th=0.006 + R * 0.03,
        p=rg.uniform(0.75, 1.0),
        q=rg.uniform(0.8, 1.1),
        lip=0.004 + R * 0.035,
    )
    kw.update(k)
    met = mat_ in ('iron', 'copper', 'bronze')
    gl = mat_ in ('glaze_white', 'celadon', 'sancai', 'glaze_brown', 'glaze_black')
    foot = k.get('foot', 0.035 if gl else 0.0)
    kw['foot'] = foot
    pf = jar(H, R, **kw)
    m = M()
    s = int(rg.integers(1e6))
    v = rg.uniform(0.82, 1.12)
    lathe(
        m,
        pf,
        n,
        mat_,
        (v, v * rg.uniform(0.97, 1.02), v * rg.uniform(0.94, 1.03)),
        ridge=0.0004 if met else 0.0006 + R * 0.0022 if not gl else 0.0003 + R * 0.0008,
        rfreq=rg.uniform(170, 300) * (1.5 if gl else 1),
        wob=rg.uniform(0.004, 0.013),
        chip=0 if met else int(rg.choice([0, 0, 1, 2] if R > 0.12 else [0, 0, 0, 0, 0, 0, 1])),
        seed=s,
        res=res,
        tintf=glz(H * rg.uniform(0.10, 0.26), H * 0.05, s) if gl else None,
        lean=rg.normal() * 0.008,
    )
    return m, R * 1.01, pf


def wan(D, H, kind, mat_, rg, n=40, s=None, chip=None):
    m = M()
    s = int(rg.integers(1e6)) if s is None else s
    v = rg.uniform(0.85, 1.1)
    lathe(
        m,
        bowl(D, H, kind),
        n,
        mat_,
        (v, v, v * 0.98),
        ridge=0.0004,
        rfreq=320,
        wob=0.006,
        chip=(
            0
            if mat_ in ('iron', 'copper', 'bronze', 'wood')
            else int(rg.choice([0] * 9 + [1])) if chip is None else chip
        ),
        seed=s,
        res=0.006,
        k_chip=0.006,
        tintf=(
            glz(H * rg.uniform(0.12, 0.30), 0.006, s)
            if mat_ in ('glaze_white', 'celadon', 'sancai', 'glaze_brown', 'glaze_black')
            else None
        ),
    )
    return m


def stack(m, x, y, z, D, H, kind, mat_, rg, n, step=None, lean=0.012, face_down=False):
    """Stack of bowls: nested one in another, leaning more the higher it gets"""
    st = step or H * 0.27 + 0.0045
    px, py = x, y
    for i in range(n):
        b = wan(D * rg.uniform(0.985, 1.012), H, kind, mat_, rg)
        tl = rg.normal(0, 1.6, 2)
        m.join(
            b, R3(tl[0] + (180 if face_down else 0), tl[1], rg.uniform(0, 360)), (px, py, z + (H if face_down else 0))
        )
        px += rg.normal() * lean * 0.12
        py += rg.normal() * lean * 0.12
        z += st * rg.uniform(0.97, 1.10)
    return z + H


def tie(m, x, y, z0, z1, R, rg, r=0.004):
    """A stack of bowls tied crosswise with straw rope"""
    a0 = rg.uniform(0, 3.14)
    for a in (a0, a0 + 1.57):
        d = np.array([math.cos(a), math.sin(a)])
        q = np.array(
            [
                (-0.55, z0 + 0.002),
                (-1.02, z0 + (z1 - z0) * 0.12 + 0.03),
                (-1.03, z1 - 0.012),
                (-0.9, z1 + 0.004),
                (0, z1 - 0.002),
                (0.9, z1 + 0.004),
                (1.03, z1 - 0.012),
                (1.02, z0 + (z1 - z0) * 0.12 + 0.03),
                (0.55, z0 + 0.002),
            ]
        )
        P = np.stack([x + q[:, 0] * R * d[0], y + q[:, 0] * R * d[1], q[:, 1]], 1)
        rope(m, spline(P, 0.012), r, 'straw', (0.8, 0.72, 0.6), strands=2, pitch=9, sides=7)


# ================= Pottery shop =================
@goods('potvat', '陶瓷', '地上', '灰陶大瓮', 4)
def _(m, i, rg):
    H, R = [(0.78, 0.34), (0.66, 0.33), (0.72, 0.30), (0.60, 0.29)][i]
    q, r, pf = guan(
        H,
        R,
        ['clay', 'clay_coarse', 'clay', 'clay'][i],
        rg,
        96,
        0.012,
        rn=[0.60, 0.52, 0.66, 0.56][i],
        zs=[0.62, 0.66, 0.58, 0.64][i],
        rb=0.50,
        hn=0.075,
        lip=0.018,
        depth=0.9,
    )
    if i in (1, 3):
        for k in range(4):
            ear(
                q,
                on_prof(pf, H * 0.83),
                H * 0.83,
                k * math.pi / 2 + 0.3,
                0.034,
                0.010,
                'clay_coarse' if i == 1 else 'clay',
                (0.95,) * 3,
            )
    for k in range(3 if i != 2 else 0):  # A few incised lines on the shoulder
        z = H * (0.70 + 0.035 * k)
        q_ = on_prof(pf, z)
        ring(q, q_ - 0.004, z, 0.0032, 'clay' if i != 1 else 'clay_coarse', (0.8,) * 3, k, False)
    m.join(q)
    if i == 0:
        b = wan(0.30, 0.10, 'round', 'clay', rg, 56)
        m.join(b, R3(180 + 4, 3, 0), (0.02, 0, H + 0.088))
    if i == 2:
        straw(m, 40, 0.42, rg, 0.002)


@goods('potvatgroup', '陶瓷', '地上', '一组大瓮小罐，铺口前堆放，垫草', 3)
def _(m, i, rg):
    L_ = [
        [
            (0, 0.05, 0.74, 0.32, 'clay'),
            (0.62, 0.12, 0.60, 0.27, 'clay_coarse'),
            (0.30, -0.42, 0.36, 0.19, 'clay'),
            (-0.40, -0.34, 0.28, 0.15, 'glaze_brown'),
            (0.74, -0.36, 0.24, 0.13, 'clay_red'),
        ],
        [
            (-0.32, 0.1, 0.62, 0.28, 'clay'),
            (0.30, 0.14, 0.70, 0.30, 'clay'),
            (0, -0.36, 0.34, 0.18, 'clay_coarse'),
            (0.44, -0.36, 0.26, 0.15, 'glaze_brown'),
            (-0.46, -0.38, 0.30, 0.15, 'clay'),
        ],
        [
            (-0.50, 0.1, 0.56, 0.26, 'clay_coarse'),
            (0.04, 0.12, 0.66, 0.28, 'clay'),
            (0.58, 0.10, 0.54, 0.25, 'clay'),
            (-0.22, -0.34, 0.30, 0.16, 'glaze_black'),
            (0.20, -0.38, 0.34, 0.17, 'clay'),
        ],
    ][i]
    for x, y, H, R, mt in L_:
        q, _, _ = guan(H, R, mt, rg, 72, 0.011, depth=0.8)
        m.join(q, R3(rg.normal() * 1.0, rg.normal() * 1.0, rg.uniform(0, 360)), (x, y, 0))
    if i == 1:
        q, _, _ = guan(0.24, 0.13, 'clay', rg, 56, 0.01, depth=0.8)
        m.join(q, R3(0, 96, rg.uniform(40, 80)), (0.02, -0.70, 0.125))
    straw(m, 110, 0.75, rg, 0.002)


@goods('potbasin', '陶瓷', '地上', '灰陶盆摞', 3)
def _(m, i, rg):
    for x, y, D, n in [
        [(0, 0, 0.46, 6), (0.46, 0.05, 0.38, 4)],
        [(0, 0, 0.40, 8)],
        [(-0.24, 0, 0.42, 3), (0.22, 0.04, 0.44, 7), (0.02, -0.36, 0.34, 2)],
    ][i]:
        z = 0
        for k in range(n):
            H = D * 0.30
            b = M()
            P = bowl(D * rg.uniform(0.98, 1.02), H, 'round', 0.010, 0.52, 0.006)
            P = P[:7] + [(D / 2 + 0.012, H - 0.006), (D / 2 + 0.016, H), (D / 2 - 0.004, H + 0.003)] + P[10:]
            v = rg.uniform(0.8, 1.15)
            lathe(
                b,
                P,
                72,
                ['clay', 'clay_coarse'][int(rg.random() < 0.25)],
                (v, v, v),
                ridge=0.0012,
                rfreq=170,
                wob=0.012,
                chip=int(rg.integers(0, 3)),
                seed=int(rg.integers(1e6)),
                res=0.010,
            )
            m.join(
                b,
                R3(rg.normal() * 1.6, rg.normal() * 1.6, rg.uniform(0, 360)),
                (x + rg.normal() * 0.006, y + rg.normal() * 0.006, z),
            )
            z += 0.030 * rg.uniform(0.95, 1.2)
    straw(m, 40, 0.4, rg, 0.002)


def shelf_jars(m, rg, W, spec):
    """spec: [(H,R,material,count)]: a row of jars on a shelf, similar in size but not identical"""
    it = []
    for H, R, mt, n in spec:
        for _ in range(n):
            k = rg.uniform(0.90, 1.10)
            q, r, pf = guan(H * k, R * k * rg.uniform(0.95, 1.05), mt, rg, 44, 0.008)
            if rg.random() < 0.45:
                s = H * 0.06
                [
                    ear(q, on_prof(pf, H * k * 0.80), H * k * 0.80, a * math.pi / 2, s, s * 0.27, mt, (0.9, 0.9, 0.9))
                    for a in range(4)
                ]
            it.append((q, r))
    rg.shuffle(it)
    x = 0
    row(m, it, W, rg, jy=0.015)


@goods('potjar', '陶瓷', '架上', '灰陶、黑釉、褐釉小罐一排', 4)
def _(m, i, rg):
    shelf_jars(
        m,
        rg,
        *[
            (1.05, [(0.24, 0.105, 'clay', 3), (0.20, 0.09, 'glaze_brown', 2)]),
            (1.0, [(0.17, 0.075, 'glaze_black', 3), (0.18, 0.08, 'glaze_brown', 2), (0.15, 0.07, 'clay', 1)]),
            (0.95, [(0.28, 0.115, 'clay', 2), (0.23, 0.10, 'clay_red', 2)]),
            (0.80, [(0.14, 0.062, 'glaze_brown', 4), (0.13, 0.060, 'clay', 2)]),
        ][i]
    )


def bottle(H, R, mat_, rg, n=44):
    """Dish-mouthed / long-necked bottle"""
    rn = 0.20
    dish = rg.random() < 0.55
    P = (
        [(0, 0), (R * 0.45, 0), (R * 0.60, 0), (R * 0.60, 0.008), (R * 0.57, 0.016)]
        + [
            (R * (0.57 + 0.43 * math.sin(t * 1.5708) ** 0.95), 0.016 + H * (0.40 * t - 0.02 * (1 - t)))
            for t in np.linspace(0.15, 1, 7)
        ]
        + [
            (R * (rn + (1 - rn) * math.cos(a) ** 1.12), H * (0.416 + 0.27 * math.sin(a)))
            for a in np.linspace(0.2, 1.42, 8)
        ]
        + [(R * 0.19, H * 0.74), (R * 0.20, H * 0.86)]
        + (
            [
                (R * 0.25, H * 0.90),
                (R * 0.44, H * 0.935),
                (R * 0.46, H * 0.985),
                (R * 0.445, H),
                (R * 0.42, H * 0.985),
                (R * 0.38, H * 0.94),
                (R * 0.17, H * 0.90),
            ]
            if dish
            else [
                (R * 0.27, H * 0.94),
                (R * 0.40, H * 0.985),
                (R * 0.42, H),
                (R * 0.38, H * 0.998),
                (R * 0.24, H * 0.95),
                (R * 0.15, H * 0.90),
            ]
        )
        + [(R * 0.14, H * 0.75), (R * 0.12, H * 0.68)]
    )
    m = M()
    s = int(rg.integers(1e6))
    v = rg.uniform(0.88, 1.1)
    lathe(
        m,
        P,
        n,
        mat_,
        (v,) * 3,
        ridge=0.0005,
        rfreq=260,
        wob=0.006,
        chip=int(rg.choice([0] * 9 + [1])),
        seed=s,
        res=0.007,
        k_chip=0.006,
        tintf=glz(H * 0.10, 0.010, s),
    )
    return m, R


def ewer(H, R, mat_, rg, n=48):
    """Ewer: swelling belly, flared mouth, short spout, strap handle"""
    q, r, pf = guan(
        H, R, mat_, rg, n, 0.007, zs=0.44, rb=0.62, rn=0.34, hn=0.26, rl=0.52, q=1.15, lip=0.003, flare=0.25, depth=0.4
    )
    z = H * 0.62
    Rz = on_prof(pf, z)
    ln = R * 0.42
    P = [
        np.array([Rz - 0.012, 0, z - 0.004]),
        np.array([Rz + ln * 0.45, 0, z + 0.016]),
        np.array([Rz + ln, 0, z + 0.045]),
    ]
    tube(q, spline(P, 0.005), [R * 0.17, R * 0.14, R * 0.105], mat_, (1, 1, 1), sides=12, caps=True)
    zt = H * 0.93
    Rt = on_prof(pf, H * 0.86)
    zb = H * 0.55
    Rb = on_prof(pf, zb)
    strap_handle(
        q,
        [
            [-Rt + 0.006, 0, zt - 0.02],
            [-Rt - R * 0.22, 0, zt - 0.006],
            [-Rt - R * 0.60, 0, zt - H * 0.09],
            [-Rb - R * 0.16, 0, zb + H * 0.10],
            [-Rb + 0.004, 0, zb],
        ],
        R * 0.13,
        mat_,
    )
    return q, R * 1.25


@goods('potwhite', '陶瓷', '架上', '白瓷罐、瓶、注子成排', 4)
def _(m, i, rg):
    mt = 'glaze_white'
    F = dict(
        g=lambda: guan(0.21 * rg.uniform(0.9, 1.1), 0.092 * rg.uniform(0.92, 1.08), mt, rg, 48, 0.008)[:2],
        b=lambda: bottle(0.27 * rg.uniform(0.9, 1.1), 0.075, mt, rg),
        e=lambda: ewer(0.215 * rg.uniform(0.95, 1.05), 0.078, mt, rg),
        s=lambda: guan(0.115 * rg.uniform(0.9, 1.1), 0.058, mt, rg, 40, 0.006)[:2],
    )
    K_ = ['gbgeg', 'sssssss', 'ebgbe', 'gsbsgs'][i]
    row(m, [F[c]() for c in K_], [1.05, 1.0, 1.0, 1.1][i], rg)


@goods('potceladon', '陶瓷', '架上', '青瓷罐、盘口瓶、注子成排', 3)
def _(m, i, rg):
    mt = 'celadon'
    F = dict(
        g=lambda: guan(0.22 * rg.uniform(0.9, 1.1), 0.098 * rg.uniform(0.92, 1.08), mt, rg, 48, 0.008)[:2],
        b=lambda: bottle(0.30 * rg.uniform(0.9, 1.1), 0.082, mt, rg),
        e=lambda: ewer(0.21 * rg.uniform(0.95, 1.05), 0.080, mt, rg),
        s=lambda: guan(0.12 * rg.uniform(0.9, 1.1), 0.062, mt, rg, 40, 0.006)[:2],
    )
    row(m, [F[c]() for c in ['bgbg', 'gsegs', 'ssbssb'][i]], [0.95, 1.0, 1.05][i], rg)


@goods('potbowl', '陶瓷、酒肆、食店', '架上', '粗瓷碗盏成摞排开', 5)
def _(m, i, rg):
    S = [
        [('glaze_white', 'flare', 0.145, 0.045, (6, 9, 4, 8, 7))],
        [('celadon', 'round', 0.150, 0.058, (7, 5, 8, 6))],
        [('glaze_brown', 'round', 0.135, 0.055, (8, 6, 9, 5, 7))],
        [('glaze_white', 'dish', 0.170, 0.034, (10, 7, 12, 6))],
        [('celadon', 'flare', 0.125, 0.040, (9, 7)), ('glaze_white', 'flare', 0.140, 0.045, (6, 8, 5))],
    ][i]
    x = 0
    m2 = M()
    for mt, kd, D, H, ns in S:
        for n in ns:
            y = rg.normal() * 0.012
            z = stack(m2, x + D / 2, y, 0, D, H, kd, mt, rg, n)
            if rg.random() < 0.22:
                tie(m2, x + D / 2, y, 0, z, D / 2, rg, 0.0032)
            x += D + rg.uniform(0.012, 0.05)
            if D < 0.15 and rg.random() < 0.5:
                stack(m2, x - D * 0.5 - 0.02, -0.0 + (-0.09), 0, D * 0.8, H * 0.85, kd, mt, rg, 2) if False else None
    m.join(m2, None, (-x / 2, 0, 0))


@goods('potbowlbundle', '陶瓷', '地上、柜台', '草绳捆的碗包，横卧成垛，夹稻草', 3)
def _(m, i, rg):
    N = [(3, 2), (4, 3), (2, 1)][i][0]
    lv = [2, 3, 1][i]
    D = 0.155
    ln = 0.24

    def bun():
        b = M()
        mt = ['glaze_white', 'celadon', 'glaze_brown'][int(rg.choice(3, p=[0.5, 0.25, 0.25]))]
        z = stack(b, 0, 0, 0, D, 0.052, 'round', mt, rg, 13, step=0.0155)
        tie(b, 0, 0, 0, z, D / 2, rg, 0.0045)
        tie(b, 0, 0, 0, z, D / 2, rg, 0.0045)
        for q in (0.3, 0.72):
            ring(b, D / 2 - 0.004, z * q, 0.0045, 'straw', (0.75, 0.68, 0.55), int(rg.integers(99)), True)
        return b, z

    for l in range(lv):
        for k in range(N - l):
            b, h = bun()
            x = (k - (N - l - 1) / 2) * (D + 0.012)
            c = M()
            c.join(b, R3(0, 0, rg.uniform(0, 360)), (0, 0, -h / 2))
            m.join(
                c,
                R3(90 if rg.random() < 0.5 else -90, 0, rg.normal() * 3),
                (x, rg.normal() * 0.008, D / 2 + 0.004 + l * (D + 0.008) * 0.87),
            )
    # Center it: laid on its side it extends along y
    A = m.allv()
    cy = (A[:, 1].max() + A[:, 1].min()) / 2
    for p in m.P:
        p[0][:, 1] -= cy
    straw(m, 90, 0.3, rg, 0.002, box_=np.array([N * 0.09, 0.17]))
    [
        straw(m, 26, 0.3, rg, D * (0.87 * l + 0.62), box_=np.array([(N - l) * 0.07, 0.11]), L=(0.06, 0.16), zj=0.02)
        for l in range(1, lv)
    ]


@goods('potsancai', '陶瓷', '架上', '三彩小件，少量点缀', 2)
def _(m, i, rg):
    mt = 'sancai'

    def plate():
        q = M()
        D = 0.20
        P = bowl(D, 0.028, 'dish', 0.006, 0.55, 0.004)
        lathe(q, P, 56, mt, (1, 1, 1), ridge=0.0003, seed=int(rg.integers(1e6)), res=0.006, wob=0.005)
        for k in range(3):
            a = k * 2.094
            tube(
                q,
                spline(
                    [
                        [0.06 * math.cos(a), 0.06 * math.sin(a), 0.002],
                        [0.078 * math.cos(a), 0.078 * math.sin(a), -0.014],
                        [0.070 * math.cos(a), 0.070 * math.sin(a), -0.030],
                    ],
                    0.004,
                ),
                [0.012, 0.010, 0.006],
                mt,
                (0.8, 0.8, 0.8),
                sides=8,
            )
        o = M()
        o.join(q, None, (0, 0, 0.034))
        return o, D / 2

    g = lambda k=1.0: guan(0.17 * k, 0.085 * k, mt, rg, 48, 0.007, rn=0.42, zs=0.6, hn=0.06, foot=0.05)[:2]
    row(
        m,
        [
            [g(), plate(), g(0.75), ewer(0.19, 0.07, mt, rg), g(0.9)],
            [g(1.15), g(0.7), bottle(0.24, 0.07, mt, rg), plate()],
        ][i],
        [1.0, 0.85][i],
        rg,
    )


@goods('potcrate', '陶瓷', '地上、柜台', '敞口木箱垫草装瓷器', 3)
def _(m, i, rg):
    w, d, h = [(0.70, 0.46, 0.26), (0.56, 0.40, 0.22), (0.80, 0.50, 0.24)][i]
    crate(m, w, d, h, rg)
    z = h * 0.55
    x = np.linspace(-w / 2 + 0.02, w / 2 - 0.02, 22)
    y = np.linspace(-d / 2 + 0.02, d / 2 - 0.02, 16)
    X, Y = np.meshgrid(x, y, indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    Z = z - 0.05 + 0.02 * vnoise(P, 9, i, 2)
    F, _, _ = gridf(22, 16)
    m.add(np.c_[P[:, :2], Z], F[:, ::-1], None, 'straw', (0.35, 0.32, 0.27))
    mt = ['glaze_white', 'celadon', 'glaze_white'][i]
    for k in range(9 if i != 1 else 6):
        nx = 4 if i != 1 else 3
        cx = (-w / 2 + 0.09) + (k % nx) * (w - 0.18) / (nx - 1)
        cy = (-d / 2 + 0.10) + (k // nx) * (d - 0.20) / 1.0 if k // nx < 2 else 0
        if k // nx >= 2:
            continue
        if rg.random() < 0.45:
            q = guan(0.17, 0.075, mt, rg, 40, 0.008)[0]
            m.join(q, R3(rg.normal() * 8, rg.normal() * 8, rg.uniform(0, 360)), (cx, cy, z - 0.05))
        else:
            q0 = M()
            stack(q0, 0, 0, 0, 0.14, 0.048, 'round', mt, rg, 7)
            q = M()
            q.join(q0, None, (0, 0, -0.075))
            m.join(
                q,
                R3(0, 0, rg.normal() * 20 + (0 if rg.random() < 0.5 else 180)) @ R3(0, rg.uniform(70, 86), 0),
                (cx * 0.82, cy, z + 0.03),
            )
    straw(m, 230, 0.3, rg, z - 0.01, box_=np.array([w / 2 - 0.06, d / 2 - 0.05]), zj=0.06, flatten=0.35)
    straw(m, 40, 0.3, rg, 0.002, box_=np.array([w / 2 + 0.12, d / 2 + 0.12]))


def crate(m, w, d, h, rg, slat=3, lid=False, th=0.016, tint=(0.9, 0.85, 0.8)):
    """Slatted wooden crate: four corner posts, slat boards per side with gaps"""
    bh = h / slat
    t = np.asarray(tint)
    for s in (-1, 1):
        for k in range(slat):
            z = bh * (k + 0.5)
            g = 0.010 + 0.006 * rg.random()
            box(
                m,
                (w, th, bh - g),
                'wood',
                R3(0, rg.normal() * 0.35, 0),
                (rg.normal() * 0.003, s * (d / 2 - th / 2), z),
                t * rg.uniform(0.7, 1.15),
                seed=int(rg.integers(1e6)),
                warp=0.004,
            )
            box(
                m,
                (th, d - 2 * th, bh - g),
                'wood',
                R3(rg.normal() * 0.35, 0, 0),
                (s * (w / 2 - th / 2), 0, z),
                t * rg.uniform(0.7, 1.15),
                seed=int(rg.integers(1e6)),
                warp=0.004,
            )
        for s2 in (-1, 1):
            box(
                m,
                (0.032, 0.032, h),
                'wood',
                None,
                (s * (w / 2 - th - 0.016), s2 * (d / 2 - th - 0.016), h / 2),
                t * 0.8,
                seed=int(rg.integers(1e6)),
            )
    n = max(3, int(d / 0.12))
    for k in range(n):
        box(
            m,
            (w - 0.02, d / n - 0.006, 0.012),
            'wood',
            None,
            (0, -d / 2 + (k + 0.5) * d / n, 0.012),
            t * rg.uniform(0.6, 0.9),
            seed=int(rg.integers(1e6)),
        )


# ================= Wine shop =================
def tan(rg, H=None, R=None, cap=None, wr=None, mat_=None):
    """Wine jar: small mouth, full shoulder, mud or cloth seal, straw rope"""
    H = H or rg.uniform(0.40, 0.48)
    R = R or H * rg.uniform(0.38, 0.43)
    mt = mat_ or ['glaze_brown', 'clay', 'glaze_black', 'clay_coarse'][int(rg.choice(4, p=[0.45, 0.25, 0.15, 0.15]))]
    q, r, pf = guan(
        H,
        R,
        mt,
        rg,
        72,
        0.010,
        zs=rg.uniform(0.60, 0.68),
        rn=rg.uniform(0.30, 0.36),
        rb=0.60,
        hn=0.07,
        lip=0.008,
        rl=0.40,
        depth=0.2,
    )
    rm = R * 0.40
    cap = cap or ('mud' if rg.random() < 0.6 else 'cloth')
    s = int(rg.integers(1e6))
    if cap == 'mud':
        mudcap(q, rm, H - 0.014, s, rg.uniform(0.042, 0.058), np.array([1, 1, 1]) * rg.uniform(0.8, 1.1))
    elif cap == 'cloth':
        clothcap(
            q,
            rm,
            H,
            s,
            ['hemp', 'burlap', 'hemp'][int(rg.integers(3))],
            [(0.75, 0.66, 0.54), (0.55, 0.48, 0.40), (0.55, 0.27, 0.19)][int(rg.choice(3, p=[0.5, 0.38, 0.12]))],
            pf=pf,
        )
    wr = rg.random() < 0.6 if wr is None else wr
    if wr:
        wrap(q, pf, H * 0.10, H * rg.uniform(0.42, 0.62), rg.uniform(6, 10), 0.0065, s)
    ring(q, on_prof(pf, H * 0.90), H * 0.90, 0.006, 'straw', (0.62, 0.55, 0.45), s, turns=2.0)
    if rg.random() < 0.4:
        [
            ear(q, on_prof(pf, H * 0.80), H * 0.80, a * math.pi / 2 + 0.4, 0.026, 0.007, mt, (0.9, 0.9, 0.9))
            for a in range(4)
        ]
    return q, R, H


@goods('winejar', '酒肆', '地上', '酒坛堆：泥封、布封、草绳', 5)
def _(m, i, rg):
    for x, y, z in [
        [(0, 0, 0)],
        [(-0.20, 0.02, 0), (0.22, 0.0, 0), (0.02, -0.36, 0)],
        [(-0.42, 0.05, 0), (0, 0.05, 0), (0.41, 0.04, 0), (-0.21, -0.32, 0), (0.23, -0.33, 0)],
        [(-0.40, 0, 0), (0, 0, 0), (0.40, 0, 0), (-0.20, 0.0, 1), (0.20, 0.0, 1)],
        [(-0.21, 0.18, 0), (0.21, 0.18, 0), (-0.21, -0.20, 0), (0.21, -0.20, 0), (0, 0, 1)],
    ][i]:
        q, R, H = tan(rg, **(dict(H=0.45, R=0.188) if i >= 3 else {}))
        m.join(
            q,
            R3(rg.normal() * 1.3, rg.normal() * 1.3, rg.uniform(0, 360)),
            (x + rg.normal() * 0.008, y + rg.normal() * 0.008, z * 0.445),
        )
    if i in (2, 3):
        straw(m, 60, 0.55, rg, 0.002)


@goods('winelu', '酒肆', '地上', '酒垆：土台里埋着大酒瓮，当垆卖酒', 2)
def _(m, i, rg):
    n = [3, 2][i]
    W, D, H = [(2.1, 0.78, 0.62), (1.5, 0.80, 0.66)][i]
    holes = [((k - (n - 1) / 2) * (W / n), 0.02 + rg.normal() * 0.02, 0.235) for k in range(n)]
    nx, ny = int(W / 0.02), int(D / 0.02)
    x = np.linspace(-W / 2, W / 2, nx)
    y = np.linspace(-D / 2, D / 2, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    e = np.minimum(W / 2 - np.abs(P[:, 0]), D / 2 - np.abs(P[:, 1]))
    Z = H + 0.010 * vnoise(P, 3, i, 3) + 0.004 * vnoise(P, 14, i + 3, 3) - 0.030 * (1 - sm(e, 0, 0.045)) ** 2
    for hx, hy, hr in holes:
        Z -= np.where(np.hypot(P[:, 0] - hx, P[:, 1] - hy) < hr - 0.02, 0.12, 0)
        Z += 0.018 * np.exp(-(((np.hypot(P[:, 0] - hx, P[:, 1] - hy) - hr) / 0.03) ** 2))
    wear = np.exp(-(((P[:, 1] + D * 0.30) / 0.12) ** 2)) * 0.35 + 0.0
    F, _, _ = gridf(nx, ny)
    m.add(np.c_[P[:, :2], Z], F[:, ::-1], None, 'mud', np.ones((len(P), 3)) * (1 - wear[:, None] * 0.5))
    # Four walls
    per = np.r_[
        np.c_[x, 0 * x - D / 2], np.c_[0 * y + W / 2, y], np.c_[x[::-1], 0 * x + D / 2], np.c_[0 * y - W / 2, y[::-1]]
    ]
    Zt = np.r_[Z.reshape(nx, ny)[:, 0], Z.reshape(nx, ny)[-1], Z.reshape(nx, ny)[::-1, -1], Z.reshape(nx, ny)[0, ::-1]]
    nz = 26
    t = np.linspace(0, 1, nz)
    Q = []
    nr = np.r_[
        np.tile([0, -1.0], (nx, 1)), np.tile([1.0, 0], (ny, 1)), np.tile([0, 1.0], (nx, 1)), np.tile([-1.0, 0], (ny, 1))
    ]
    for k in range(nz):
        p = np.c_[per, Zt * t[k]]
        o = 0.012 * vnoise(p, 3.5, i + 7, 3) + 0.006 * vnoise(p, 13, i + 8, 3) + 0.035 * np.exp(-t[k] * 9) - 0.0 * t[k]
        o = o * sm(1 - t[k], 0, 0.12)
        Q.append(np.c_[per + nr * o[:, None], Zt * t[k]])
    V = np.concatenate(Q)
    F, _, _ = gridf(nz, len(per), True)
    col = 1 - 0.45 * np.exp(-V[:, 2] / 0.10) - 0.25 * np.clip(vnoise(V, 2.5, i + 11, 4), 0, 1)
    uv = None
    m.add(V, F, None, 'mud', np.ones((len(V), 3)) * col[:, None])
    for k, (hx, hy, hr) in enumerate(holes):
        q, _, pf = guan(
            0.60,
            0.30,
            ['clay', 'clay_coarse', 'clay'][k],
            rg,
            80,
            0.011,
            rn=0.74,
            zs=0.55,
            hn=0.09,
            rl=0.80,
            lip=0.018,
            depth=0.7,
        )
        m.join(q, None, (hx, hy, H - 0.60 + 0.085))
        zc = H + 0.085
        if k == 0:
            m_ = M()
            clothcap(m_, 0.235, 0.60, k + i, 'hemp', (0.72, 0.62, 0.50), 0.06, 0.05, pf=pf)
            m.join(m_, None, (hx, hy, H - 0.60 + 0.085))
        elif k == 1:
            for s in (-1, 1):
                box(
                    m,
                    (0.255, 0.52, 0.020),
                    'wood',
                    R3(0, 0, rg.normal() * 3 + 8),
                    (hx + s * 0.13 * math.cos(0.14), hy + s * 0.13 * math.sin(0.14), zc + 0.012),
                    (0.8, 0.75, 0.7),
                    seed=k * 3 + s,
                    warp=0.004,
                )
            ladle(m, (hx + 0.05, hy - 0.06, zc + 0.028), rg)
        else:
            a = np.arange(40) / 40 * 6.2832
            r_ = np.linspace(0, 1, 8)[:, None]
            V = np.stack(
                [(0.21 * r_ * np.cos(a)).ravel() + hx, (0.21 * r_ * np.sin(a)).ravel() + hy, np.full(320, zc - 0.10)], 1
            )
            F, _, _ = gridf(8, 40, True)
            m.add(V, F, None, 'winewater', (0.30, 0.26, 0.17))
    b = M()
    stack(b, 0, 0, 0, 0.13, 0.045, 'round', 'glaze_brown', rg, 5)
    m.join(b, None, (W / 2 - 0.13, -D / 2 + 0.14, H))
    b = M()
    stack(b, 0, 0, 0, 0.13, 0.045, 'round', 'celadon', rg, 2)
    m.join(b, None, (-W / 2 + 0.12, -D / 2 + 0.13, H))


def ladle(m, t, rg, mat_='bamboo', a=None):
    """Bamboo-tube wine dipper"""
    q = M()
    r = 0.034
    h = 0.085
    P = [(0, 0), (r * 0.9, 0), (r, 0.003), (r, h), (r - 0.004, h + 0.001), (r - 0.005, h * 0.5), (0.001, 0.008)]
    lathe(q, P, 24, mat_, (0.8, 0.75, 0.65), ridge=0, wob=0.01, res=0.012)
    tube(
        q,
        spline(
            [
                [r - 0.002, 0, 0.02],
                [r + 0.001, 0, 0.16],
                [r - 0.004, 0, 0.34],
                [r - 0.020, 0, 0.36],
                [r - 0.034, 0, 0.345],
            ],
            0.02,
        ),
        0.0065,
        mat_,
        (0.85, 0.8, 0.7),
        sides=8,
    )
    a = rg.uniform(20, 60) if a is None else a
    m.join(q, R3(0, 0, a) @ R3(0, 90, 0) @ R3(0, 0, 180), np.asarray(t) + np.array([0, 0, r]))


@goods('winecup', '酒肆', '柜台', '酒具一摊：注子、酒盏、木盘、酒提', 4)
def _(m, i, rg):
    mt = ['glaze_white', 'celadon', 'glaze_brown', 'glaze_white'][i]
    tray(m, 0.52, 0.34, rg)
    q, _ = ewer(0.215, 0.078, mt, rg)
    m.join(q, R3(0, 0, rg.uniform(-60, 30)), (-0.12, 0.05, 0.012))
    if i % 2:
        q, _ = bottle(0.27, 0.078, mt, rg)
        m.join(q, None, (0.04, 0.09, 0.012))
    for k in range(5):
        m.join(
            wan(0.092, 0.036, 'round', mt, rg, 36),
            R3(0, 0, rg.uniform(0, 360)),
            (0.02 + 0.105 * (k % 3) + rg.normal() * 0.008, -0.03 - 0.10 * (k // 3) + rg.normal() * 0.008, 0.012),
        )
    q = M()
    stack(q, 0, 0, 0, 0.092, 0.036, 'round', mt, rg, 5)
    m.join(q, None, (0.19, 0.08, 0.012))
    q, _, _ = tan(rg, H=0.22, cap='cloth', wr=False, mat_='clay')
    m.join(q, None, (-0.38, 0.03, 0))
    ladle(m, (0.33, -0.05, 0), rg, a=100)


def tray(m, w, d, rg, t=(0, 0, 0), h=0.026, tint=(0.62, 0.52, 0.44)):
    q = M()
    n = 3
    for k in range(n):
        box(
            q,
            (w, d / n - 0.0015, 0.010),
            'wood',
            None,
            (0, -d / 2 + (k + 0.5) * d / n, 0.007),
            np.asarray(tint) * rg.uniform(0.85, 1.1),
            seed=int(rg.integers(1e6)),
            bev=0.0015,
        )
    for s in (-1, 1):
        box(q, (w + 0.012, 0.011, h), 'wood', None, (0, s * d / 2, h / 2), tint, seed=5, bev=0.003)
        box(q, (0.011, d, h), 'wood', None, (s * w / 2, 0, h / 2), tint, seed=6, bev=0.003)
    m.join(q, None, t)


@goods('winebottle', '酒肆', '架上', '小酒坛、盘口瓶、注子成排', 4)
def _(m, i, rg):
    it = []
    for c in ['ttbtt', 'bbebbb', 'tettet', 'ttttt'][i]:
        if c == 't':
            q, R, H = tan(rg, H=rg.uniform(0.20, 0.26), wr=rg.random() < 0.4)
            it.append((q, R))
        elif c == 'b':
            it.append(
                bottle(
                    0.29 * rg.uniform(0.9, 1.1),
                    0.078,
                    ['celadon', 'glaze_brown', 'glaze_white'][int(rg.integers(3))],
                    rg,
                )
            )
        else:
            it.append(ewer(0.21, 0.08, ['glaze_brown', 'celadon'][int(rg.integers(2))], rg))
    row(m, it, [1.05, 1.1, 1.1, 1.0][i], rg)


@goods('wineskin', '酒肆', '挂着（挂点 z=0，向下垂）', '皮酒囊、葫芦串', 3)
def _(m, i, rg):
    if i < 2:
        for x, s in ([(0, 1.0)] if i == 0 else [(-0.17, 0.8), (0.12, 1.0)]):
            H = 0.46 * s
            q = M()
            U = lambda U_: 1.0
            prof = [
                (0, 0),
                (0.05 * s, 0.004),
                (0.105 * s, 0.05 * s),
                (0.125 * s, 0.14 * s),
                (0.105 * s, 0.25 * s),
                (0.060 * s, 0.34 * s),
                (0.030 * s, 0.40 * s),
                (0.026 * s, 0.43 * s),
                (0.034 * s, 0.455 * s),
                (0.030 * s, 0.462 * s),
                (0.018 * s, 0.455 * s),
                (0.016 * s, 0.43 * s),
            ]
            lathe(
                q,
                prof,
                56,
                'leather',
                (0.55, 0.42, 0.34),
                ridge=0.0,
                wob=0.03,
                oval=0.16,
                seed=i * 7 + int(s * 10),
                res=0.010,
            )
            ring(q, 0.028 * s, 0.415 * s, 0.004, 'rope', (0.5, 0.42, 0.33), 2, turns=3.0)
            tube(q, [[0, 0, 0.44 * s], [0, 0, 0.49 * s]], [0.017 * s, 0.020 * s], 'wood', (0.8, 0.7, 0.6), sides=12)
            zz = 0.10 + 0.05 * rg.random()
            m.join(q, None, (x, 0, -zz - 0.49 * s))
            rope(
                m,
                spline([[x + 0.03 * s, 0, -zz - 0.07 * s], [x + 0.012, 0, -zz * 0.5], [x, 0, -0.0]], 0.02),
                0.005,
                'rope',
                (0.6, 0.5, 0.4),
            )
            rope(
                m,
                spline([[x - 0.03 * s, 0, -zz - 0.07 * s], [x - 0.012, 0, -zz * 0.5], [x, 0, -0.0]], 0.02),
                0.005,
                'rope',
                (0.6, 0.5, 0.4),
            )
    else:
        for k in range(5):
            gourd(
                m,
                ((-1) ** k * 0.055 + rg.normal() * 0.01, rg.normal() * 0.03, -0.22 - 0.10 * k),
                rg,
                0.066 + 0.014 * rg.random(),
            )
        rope(m, spline([[0, 0, 0], [0.008, 0, -0.3], [0, 0, -0.68]], 0.02), 0.004, 'rope', (0.6, 0.5, 0.4))


def gourd(m, t, rg, r=0.09):
    q = M()
    H = r * 3.3
    P = [
        (0, 0),
        (r * 0.5, 0.004),
        (r * 0.93, H * 0.14),
        (r, H * 0.25),
        (r * 0.86, H * 0.39),
        (r * 0.44, H * 0.51),
        (r * 0.35, H * 0.56),
        (r * 0.50, H * 0.66),
        (r * 0.55, H * 0.75),
        (r * 0.36, H * 0.85),
        (r * 0.13, H * 0.91),
        (r * 0.08, H * 0.95),
        (r * 0.06, H),
        (0, H),
    ]
    g_ = rg.uniform(0.75, 1.1)
    lathe(
        q, P, 40, 'horn', (0.36 * g_, 0.235 * g_, 0.10 * g_), ridge=0, wob=0.03, seed=int(rg.integers(1e6)), res=0.008
    )
    m.join(q, R3(rg.normal() * 8, rg.normal() * 8, rg.uniform(0, 360)), np.asarray(t) - [0, 0, H / 2])

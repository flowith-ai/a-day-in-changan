"""Spices, medicinal herbs, dry goods, beans and millet"""

import math
import numpy as np
from kit_goods_lib import *
from kit_goods_pot import guan, wan, tray, crate, stack

SK = [
    ('burlap', (0.80, 0.70, 0.56)),
    ('burlap', (0.66, 0.56, 0.43)),
    ('sack', (0.78, 0.66, 0.50)),
    ('burlap', (0.52, 0.43, 0.32)),
    ('goathair', (1.1, 0.98, 0.84)),
    ('sack', (0.62, 0.50, 0.36)),
]


def opensack(m, kind, H, R, rg, x=0, y=0, rot=None, ov=None):
    q = M()
    mt, ti = SK[int(rg.integers(len(SK)))]
    ov = rg.uniform(0.86, 1.0) if ov is None else ov
    r, h = sack(q, H, R, mt, np.asarray(ti) * rg.uniform(0.85, 1.1), rg, roll=rg.uniform(0.06, 0.095), oval=ov)
    fl = STUFF[kind][3] in ('petal', 'curl', 'chip', 'rod')
    grainfill(q, kind, r * 1.02, H - 0.050, R * rg.uniform(0.34, 0.52) + 0.02, rg, oval=ov, rim=q.rim)
    if kind in ('turmeric', 'millet', 'wheat', 'rice', 'soy', 'mung') and rg.random() < 0.55:
        scoop(q, (rg.uniform(-0.2, 0.2) * r, -0.25 * r, H + 0.02), rg)
    m.join(q, R3(rg.normal() * 1.5, rg.normal() * 1.5, rg.uniform(-25, 25) if rot is None else rot), (x, y, 0))


def scoop(m, t, rg):
    """Wooden scoop, half buried in the grain"""
    q = M()
    n = 14
    a = np.linspace(-2.0, 2.0, n)
    x = np.linspace(0, 1, 8)[:, None]
    r = 0.034 + 0.014 * x
    Y = r * np.sin(a)
    Z = -r * np.cos(a) * (0.9 - 0.25 * x)
    X = 0.13 * x * np.ones(n)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F, _, _ = gridf(8, n)
    W = V * [1, 0.88, 0.88] + [0, 0, 0.001]
    k = len(V)
    q.add(np.vstack([V, W]), np.vstack([F, F[:, ::-1] + k]), None, 'wood', (0.95, 0.85, 0.72))
    tube(
        q,
        [[0.004, 0, 0], [-0.06, 0, 0.004], [-0.115, 0, 0.010]],
        [0.0085, 0.0095, 0.0115],
        'pole',
        (1.0, 0.9, 0.75),
        sides=8,
    )
    m.join(q, R3(0, rg.uniform(28, 50), rg.uniform(20, 160)), t)


@goods('spicesack', '香料干货', '地上', '敞口布袋：胡椒、姜黄、红花、花椒、桂皮、荜拨、丁香、乳香…', 6)
def _(m, i, rg):
    S = [
        ('pepper', 'turmeric', 'safflower'),
        ('sichuan', 'cumin', 'cinnamon'),
        ('turmeric', 'longpepper', 'frankincense'),
        ('safflower', 'pepper', 'sandal'),
        ('cumin', 'clove', 'nutmeg'),
        ('cinnamon', 'turmeric', 'pepper'),
    ][i]
    x = 0
    for k, s in enumerate(S):
        R = rg.uniform(0.185, 0.225)
        opensack(m, s, rg.uniform(0.34, 0.52), R, rg, x + R, rg.normal() * 0.03 + (0.06 if k == 1 else 0))
        x += 2.24 * R
    for p in m.P:
        p[0][:, 0] -= x / 2


@goods('beansack', '香料干货、食店', '地上', '敞口布袋：粟、麦、黄豆、赤豆、绿豆、稻米', 4)
def _(m, i, rg):
    S = [
        ('millet', 'soy', 'redbean'),
        ('wheat', 'mung', 'blackbean'),
        ('rice', 'millet'),
        ('soy', 'wheat', 'millet', 'redbean'),
    ][i]
    x = 0
    for k, s in enumerate(S):
        R = rg.uniform(0.20, 0.25)
        opensack(m, s, rg.uniform(0.36, 0.58), R, rg, x + R, rg.normal() * 0.03 + 0.07 * (k % 2))
        x += 2.22 * R
    for p in m.P:
        p[0][:, 0] -= x / 2


def bowlheap(m, kind, D, rg, t=(0, 0, 0), mt=None):
    """A heap in a pottery or wooden bowl"""
    H = D * 0.34
    mt = mt or ['clay', 'glaze_brown', 'clay_coarse', 'glaze_white'][int(rg.integers(4))]
    q = wan(D, H, 'round', mt, rg, 48)
    grainfill(q, kind, D * 0.45, H * 0.72, D * rg.uniform(0.16, 0.26), rg, scoop=False)
    m.join(q, R3(0, 0, rg.uniform(0, 360)), t)


@goods('spicetray', '香料干货', '柜台', '柜台上的浅木格盘，冒尖的各色香料', 5)
def _(m, i, rg):
    S = [
        ('pepper', 'turmeric', 'safflower', 'cumin'),
        ('sichuan', 'clove', 'frankincense', 'myrrh'),
        ('nutmeg', 'longpepper', 'turmeric', 'sappan'),
        ('raisin', 'lotus', 'jujube', 'walnut'),
        ('salt', 'sesame', 'fungus', 'driedginger'),
    ][i]
    w = 0.245
    d = 0.36
    for k, s in enumerate(S):
        q = M()
        tray(q, w - 0.008, d, rg, h=0.050)
        grainfill(q, s, (w - 0.03) / 2, 0.020, 0.055 + 0.03 * rg.random(), rg, oval=(d - 0.035) / (w - 0.03))
        # Fill the four corners
        x = np.linspace(-1, 1, 14)
        X, Y = np.meshgrid(x, x, indexing='ij')
        z = 0.030 + 0.004 * vnoise(np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1), 4, k, 2)
        F, _, _ = gridf(14, 14)
        st = STUFF[s]
        q.add(
            np.c_[X.ravel() * (w - 0.022) / 2, Y.ravel() * (d - 0.02) / 2, z],
            F[:, ::-1],
            None,
            'millet' if st[0] == 'millet' else st[0],
            np.asarray(st[1]) * (0.7 if st[3] else 1),
        )
        if st[3]:
            b = st[3]
            l = st[4]
            n = int(min(500, w * d / (l * l * 0.8)))
            P = np.c_[rg.uniform(-1, 1, (n, 2)) * [(w - 0.03) / 2, (d - 0.03) / 2], np.full(n, 0.032 + l * 0.12)]
            scatter(
                q,
                base(b),
                P,
                align(rots(n, rg, 0.3), np.tile([0, 0, 1.0], (n, 1))),
                l * rg.uniform(0.8, 1.15, n),
                st[0],
                st[1],
                rg,
                0.22,
            )
        m.join(q, R3(0, 0, rg.normal() * 1.2), ((k - (len(S) - 1) / 2) * (w + 0.012), rg.normal() * 0.006, 0))


@goods('spicebowl', '香料干货', '架上、柜台', '陶碗盛的香料样品一排', 3)
def _(m, i, rg):
    S = [
        ('turmeric', 'pepper', 'safflower', 'sichuan', 'frankincense'),
        ('clove', 'nutmeg', 'cumin', 'myrrh', 'longpepper', 'turmeric'),
        ('salt', 'redbean', 'mung', 'sesame', 'lotus'),
    ][i]
    n = len(S)
    for k, s in enumerate(S):
        bowlheap(
            m, s, 0.165 if n < 6 else 0.15, rg, ((k - (n - 1) / 2) * (0.19 if n < 6 else 0.172), rg.normal() * 0.012, 0)
        )


def packet(m, w, rg, t=(0, 0, 0), R=None):
    """Paper packet: square parcel, tied crosswise with hemp cord"""
    h = w * 0.33
    n = 18
    hue = np.array([(1, 1, 1), (0.86, 0.78, 0.66), (1.02, 0.95, 0.80), (0.74, 0.66, 0.56)][int(rg.integers(4))])
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, u, indexing='ij')
    rr = np.maximum(np.abs(X), np.abs(Y))
    dome = (
        (1 - 0.30 * rr**8)
        * (1 - 0.07 * np.exp(-((X / 0.07) ** 2)) - 0.07 * np.exp(-((Y / 0.07) ** 2)))
        * (1 + 0.05 * np.exp(-(((X - Y) / 0.05) ** 2)) * (rr > 0.2) - 0.05 * np.exp(-(((X + Y * 0.9) / 0.04) ** 2)))
    )
    s = int(rg.integers(1e6))
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    nz = vnoise(P, 2.6, s, 3).reshape(n, n)
    k = 1 - 0.10 * (1 - rr) * 0 - 0.05 * np.abs(X * Y)
    V = np.stack([X * w / 2 * k, Y * w / 2 * k, h * (dome * 0.92 + 0.06 * nz * rr)], -1).reshape(-1, 3)
    F, _, _ = gridf(n, n)
    q = M()
    q.add(V, F[:, ::-1], None, 'paper', hue)
    q.add(
        np.c_[V[:, :2] * [0.97, 0.97], np.where(rr.ravel() > 0.99, V[:, 2], V[:, 2] * 0 + 0.002)],
        F,
        None,
        'paper',
        hue * 0.9,
    )
    e = np.r_[np.c_[u, 0 * u - 1], np.c_[0 * u + 1, u], np.c_[u[::-1], 0 * u + 1], np.c_[0 * u - 1, u[::-1]]]
    zt = []
    for a, b in e:
        i = int(round((a + 1) / 2 * (n - 1)))
        j = int(round((b + 1) / 2 * (n - 1)))
        zt.append(V[i * n + j])
    zt = np.array(zt)
    Q = [zt * [1, 1, f] + np.c_[e * w * 0.030 * math.sin(f * 3.14), 0 * e[:, 0]] for f in (0, 0.25, 0.5, 0.75, 1.0)]
    F, _, _ = gridf(5, len(e), True)
    q.add(np.concatenate(Q), F, None, 'paper', hue * 0.95)
    g = h * 0.86
    for ax in (0, 1):
        pp = np.array(
            [
                (-0.52, 0.0),
                (-0.525, g * 0.6),
                (-0.40, g * 0.93),
                (0, g + 0.002),
                (0.40, g * 0.93),
                (0.525, g * 0.6),
                (0.52, 0.0),
            ]
        )
        L_ = np.zeros((7, 3))
        L_[:, ax] = pp[:, 0] * w
        L_[:, 2] = pp[:, 1]
        rope(q, spline(L_, 0.008), 0.0016, 'rope', (1.1, 1.0, 0.85), strands=2, sides=6)
    for sg in (1, -1):
        rope(
            q,
            spline(
                [
                    [0, 0, g + 0.003],
                    [sg * 0.018, 0.010 * sg, g + 0.012],
                    [sg * 0.026, -0.008, g + 0.003],
                    [0, 0, g + 0.004],
                ],
                0.006,
            ),
            0.0015,
            'rope',
            (1.1, 1.0, 0.85),
            strands=2,
            sides=6,
        )
    m.join(q, R3(0, 0, rg.uniform(-14, 14)) if R is None else R, t)


@goods('spicepacket', '香料干货', '架上', '纸包药材成摞', 4)
def _(m, i, rg):
    x = 0
    n = [7, 6, 8, 5][i]
    for k in range(n):
        w = rg.uniform(0.105, 0.150)
        z = 0
        for _ in range(int(rg.integers(1, 5))):
            packet(m, w * rg.uniform(0.95, 1.02), rg, (x + w / 2 + rg.normal() * 0.004, rg.normal() * 0.012, z))
            z += w * 0.33 * 0.93
        x += w + rg.uniform(0.006, 0.03)
    for p in m.P:
        p[0][:, 0] -= x / 2


@goods('spicejar', '香料干货', '架上', '小药罐成排：布封、木塞、挂木签', 4)
def _(m, i, rg):
    it = []
    mt = [['glaze_brown'], ['clay', 'glaze_brown'], ['glaze_white'], ['celadon', 'glaze_black']][i]
    n = [7, 6, 7, 6][i]
    H0, R0 = [(0.155, 0.066), (0.19, 0.078), (0.145, 0.062), (0.175, 0.074)][i]
    for k in range(n):
        H, R = H0 * rg.uniform(0.94, 1.06), R0 * rg.uniform(0.94, 1.05)
        q, r, pf = guan(H, R, mt[k % len(mt)], rg, 44, 0.007, rn=0.52, hn=0.10, rl=0.60, zs=0.60)
        if rg.random() < 0.7:
            clothcap(
                q,
                R * 0.60,
                H,
                int(rg.integers(1e6)),
                ['hemp', 'hemp', 'burlap'][int(rg.integers(3))],
                [(0.70, 0.60, 0.47), (0.50, 0.43, 0.35), (0.30, 0.30, 0.33), (0.50, 0.26, 0.18)][
                    int(rg.choice(4, p=[0.4, 0.3, 0.15, 0.15]))
                ],
                0.022,
                0.026,
                pf=pf,
            )
        else:
            tube(q, [[0, 0, H - 0.012], [0, 0, H + 0.016]], [R * 0.50, R * 0.56], 'wood', (0.9, 0.8, 0.7), sides=20)
        if rg.random() < 0.5:  # Wooden tag
            z = H * 0.62
            a = -math.pi / 2
            r_ = on_prof(pf, z) + 0.004
            box(
                q,
                (0.022, 0.0025, 0.060),
                'wood',
                R3(-8, rg.normal() * 5, 0),
                (0, -r_ - 0.002, z - 0.014),
                (1.25, 1.12, 0.9),
                bev=0.0006,
                seed=k,
            )
            rope(
                q,
                spline(
                    [
                        [0, -r_ - 0.002, z + 0.014],
                        [0.006, -r_ * 0.96, z + 0.03],
                        [0, -on_prof(pf, H * 0.90) - 0.003, H * 0.90],
                    ],
                    0.006,
                ),
                0.0012,
                'rope',
                (1, 0.9, 0.8),
                strands=2,
                sides=6,
            )
            m2 = M()
            m2.join(q, R3(0, 0, rg.normal() * 14))
            q = m2
            it.append((q, r, 0))
            continue
        it.append((q, r, 1))
    W = [1.02, 1.0, 0.98, 0.95][i]
    tw = sum(2 * r for _, r, _ in it)
    g = (W - tw) / (n - 1)
    x = -W / 2
    for q, r, sp in it:
        m.join(q, R3(0, 0, rg.uniform(0, 360)) if sp else None, (x + r, rg.normal() * 0.008, 0))
        x += 2 * r + g


@goods('spicebasket', '香料干货', '地上、柜台', '笸箩晒着的干货：干姜、桂皮、胡桃、菌子', 4)
def _(m, i, rg):
    k = ['driedginger', 'cinnamon', 'fungus', 'sappan'][i]
    R = [0.27, 0.26, 0.25, 0.26][i]
    w, z0, h = poluo(m, R, 0.075, rg)
    grainfill(m, k, R * 0.93, 0.050, 0.075, rg, scoop=False, dens=1.35)
    if i == 0:
        for a in range(9):
            q = rg.uniform(0, 6.28)
            r = R * 0.55 * math.sqrt(rg.random())
            putph(
                m,
                'food_ginger_01',
                900,
                R=R3(90 + rg.normal() * 20, rg.normal() * 20, rg.uniform(0, 360)),
                t=(r * math.cos(q), r * math.sin(q), 0.125 - 0.10 * r / R),
                sc=rg.uniform(0.20, 0.27),
                center=True,
                tint=(0.95, 0.80, 0.62),
            )


@goods('spiceherb', '香料干货', '挂着（挂点 z=0，向下垂）', '干药草把，倒挂一杆', 3)
def _(m, i, rg):
    W = [1.1, 0.9, 0.7][i]
    tube(
        m,
        [[-W / 2, 0, -0.012], [-W / 6, 0.004, -0.018], [W / 6, -0.003, -0.017], [W / 2, 0, -0.010]],
        [0.013, 0.014, 0.012],
        'bamboo',
        (0.8, 0.72, 0.6),
        sides=10,
        step=0.05,
    )
    x = -W / 2 + 0.08
    while x < W / 2 - 0.06:
        c = [(0.20, 0.17, 0.085), (0.26, 0.20, 0.10), (0.145, 0.145, 0.065), (0.23, 0.135, 0.07)][int(rg.integers(4))]
        L_ = rg.uniform(0.30, 0.48)
        z = -0.05 - rg.random() * 0.03
        rope(
            m,
            spline([[x, 0.016, -0.004], [x, 0, 0.004], [x, -0.016, -0.01], [x, -0.005, z]], 0.01),
            0.0025,
            'rope',
            (0.8, 0.7, 0.6),
        )
        n = int(rg.integers(26, 38))
        ring_ = M()
        ring(m_ := ring_, 0.017, 0, 0.003, 'rope', (0.85, 0.75, 0.6), int(rg.integers(99)), False, 3.0)
        m.join(ring_, None, (x, 0, z - 0.02))
        lp = []
        for k in range(n):
            a = rg.uniform(0, 6.28)
            s = rg.uniform(0.3, 1) * 0.085
            d = np.array([math.cos(a), math.sin(a), 0])
            l = L_ * rg.uniform(0.6, 1.08)
            P = spline(
                [
                    [x, 0, z + 0.045] + d * 0.012,
                    [x, 0, z - 0.02] + d * 0.010,
                    [x, 0, z - l * 0.45] + d * s * 0.55 + rg.normal(0, 0.006, 3),
                    [x, 0, z - l] + d * s + rg.normal(0, 0.012, 3),
                ],
                l / 9,
            )
            tube(
                m,
                P,
                np.linspace(0.0016, 0.0009, len(P)),
                'grain',
                np.asarray(c) * rg.uniform(0.7, 1.2),
                sides=4,
                caps=False,
            )
            lp.append(P[2:])
        lp = np.concatenate(lp)
        q = np.repeat(lp, 4, 0)
        q = q + rg.normal(0, 0.008, q.shape)
        scatter(
            m,
            base('petal'),
            q,
            rots(len(q), rg),
            rg.uniform(0.018, 0.042, len(q)),
            'leaf',
            np.asarray(c) * 1.0,
            rg,
            0.35,
        )
        x += rg.uniform(0.13, 0.19)

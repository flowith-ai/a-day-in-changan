"""Ironware (iron) and bamboo and wooden sundries (wood)"""

import math
import numpy as np
from kit_goods_lib import *
from kit_goods_pot import guan, wan, ewer, tray, crate, bottle, gourd

W_ = np.array([0.92, 0.84, 0.74])


def strips(m, A, B, th, mat_='iron', tint=(1, 1, 1), edge=None):
    """Blade: A spine line, B edge line (each n×2, XY plane), spine thickness th, tapering to zero at the edge. edge=material of the cutting edge"""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    n = len(A)
    z = lambda P, h: np.c_[P, np.full(n, h)]
    M_ = A * 0.25 + B * 0.75
    F = gridf(2, n)[0]
    fl = np.cross(np.r_[A[1] - A[0], 0], np.r_[B[0] - A[0], 0])[2] > 0
    for P, Q, h0, h1, mt in ((A, M_, th / 2, th * 0.32, mat_), (M_, B, th * 0.32, 0, edge or mat_)):
        for s in (1, -1):
            V = np.vstack([z(P, s * h0), z(Q, s * h1)])
            m.add(V, F if (s > 0) != fl else F[:, ::-1], np.r_[P, Q][:, ::-1], mt, tint, 0.5, False)
    V = np.vstack([z(A, -th / 2), z(A, th / 2)])
    m.add(V, F if fl else F[:, ::-1], None, mat_, tint, 0.5, False)
    for e in (0, -1):
        C = np.array([[*A[e], th / 2], [*A[e], -th / 2], [*B[e], 0]])
        m.add(np.vstack([C, C]), np.array([[0, 1, 2], [5, 4, 3]]), None, mat_, tint, 0.5, False)


def knife(m, rg, R=None, t=(0, 0, 0), L_=None, w=None, kind=None):
    """Kitchen knife, small ring-pommel knife. Extends along +Y, handle at -Y"""
    q = M()
    k = kind or ('cleaver' if rg.random() < 0.35 else 'knife')
    L_ = L_ or (rg.uniform(0.17, 0.21) if k == 'cleaver' else rg.uniform(0.16, 0.26))
    w = w or (rg.uniform(0.075, 0.095) if k == 'cleaver' else rg.uniform(0.024, 0.034))
    u = np.linspace(0, 1, 14)
    if k == 'cleaver':
        A = np.c_[0 * u + w * 0.5, u * L_]
        B = np.c_[-w * 0.5 + 0.006 * (u * 2 - 1) ** 2, u * L_]
    else:
        A = np.c_[w * 0.4 - 0.35 * w * np.maximum(u - 0.75, 0) ** 1.5 * 4, u * L_]
        B = np.c_[
            A[:, 0] - w * np.minimum(1, np.sqrt(np.maximum(1 - ((u - 0.55) / 0.455) ** 2 * (u > 0.55), 0)) + 0.02),
            u * L_,
        ]
    strips(q, A, B, 0.0042, 'iron', (1.1, 1.05, 1.0), 'steel')
    if rg.random() < 0.55:
        tube(
            q,
            [[w * 0.15, 0.012, 0], [w * 0.15, -0.05, 0], [w * 0.12, -0.115, 0]],
            [0.011, 0.0135, 0.012],
            'pole',
            (0.55, 0.45, 0.36),
            sides=9,
        )
        ring(r_ := M(), 0.0125, 0, 0.0022, 'iron', (1, 1, 1), 0, False)
        q.join(r_, R3(90, 0, 0), (w * 0.15, -0.004, 0))
    else:
        a = np.linspace(0, 2 * np.pi, 19)
        tube(q, [[w * 0.15, 0.01, 0], [w * 0.15, -0.085, 0]], [0.0065, 0.0055], 'iron', sides=7)
        tube(
            q,
            np.c_[w * 0.15 + 0.017 * np.sin(a), -0.102 + 0.017 * np.cos(a), 0 * a],
            0.0042,
            'iron',
            sides=6,
            caps=False,
        )
    m.join(q, R, t)


def shears(m, rg, L_=0.15, R=None, t=(0, 0, 0)):
    """Spring shears: one iron bar bent into a figure-8 spring, two blades. Laid in the XY plane with the tip pointing -Y"""
    q = M()
    s = L_ / 0.15
    u = np.linspace(0, 1, 10)
    op = 0.008 * s
    for sg in (1, -1):
        A = np.c_[sg * (0.016 - 0.010 * u**1.3) * s + sg * op * 0.5, -u * L_]
        B = np.c_[sg * (0.002 - 0.001 * u) * s + sg * op * (1 - u) * 0.2 - sg * 0.004 * s * (1 - u) * 0, -u * L_]
        r_ = M()
        strips(r_, A, B, 0.0036 * s, 'iron', (1.05, 1, 1), 'steel')
        q.join(r_, None, (0, 0, sg * 0.0022 * s))
    P = (
        np.array(
            [
                [0.012, 0, 0.002],
                [0.004, 0.028, 0.003],
                [-0.014, 0.056, 0.002],
                [-0.026, 0.088, 0],
                [-0.020, 0.118, 0],
                [0, 0.132, 0],
                [0.020, 0.118, 0],
                [0.026, 0.088, 0],
                [0.014, 0.056, -0.002],
                [-0.004, 0.028, -0.003],
                [-0.012, 0, -0.002],
            ]
        )
        * s
    )
    tube(q, spline(P, 0.006 * s), 0.0036 * s, 'iron', (1.1, 1.02, 0.98), sides=8, flat=(1.5, 0.8))
    m.join(q, R, t)


def sickle(m, rg, R=None, t=(0, 0, 0)):
    """Sickle: curved blade in a wooden handle, handle along -Y"""
    q = M()
    u = np.linspace(0, 1, 18)
    a = u * 2.2
    r = rg.uniform(0.105, 0.13)
    w = 0.030 * (1 - u**2.2) + 0.002
    C = np.c_[r - r * np.cos(a), r * np.sin(a)]
    N = np.c_[-np.cos(a), np.sin(a)]
    strips(q, C, C - N * w[:, None], 0.004, 'iron', (1.1, 1.05, 1), 'steel')
    tube(
        q,
        [[0.012, 0.02, 0], [0.010, -0.12, 0.003], [0.004, -0.30, 0]],
        [0.0125, 0.012, 0.0145],
        'pole',
        np.array([0.85, 0.72, 0.58]) * rg.uniform(0.8, 1.1),
        sides=9,
        step=0.04,
    )
    m.join(q, R, t)


def axe(m, rg, R=None, t=(0, 0, 0), helve=True):
    """Axe: wedge-shaped iron head with a transverse socket; handle runs along +Y to its end"""
    q = M()
    s = rg.uniform(0.85, 1.1)
    Y = np.array([-0.028, 0.028])
    X = np.linspace(-0.035, 0.115, 8)
    w = np.interp(X, [-0.035, 0.03, 0.115], [0.026, 0.027, 0.047])
    th = np.interp(X, [-0.035, 0.03, 0.115], [0.021, 0.019, 0.001])
    V = np.concatenate([np.stack([X, sy * w, sz * th], 1) for sy, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    n = 8
    F = []
    for a in range(4):
        b = (a + 1) % 4
        F += [[a * n + i, b * n + i, b * n + i + 1, a * n + i + 1] for i in range(n - 1)]
    F += [[3 * n, 2 * n, n, 0], [n - 1, 2 * n - 1, 3 * n - 1, 4 * n - 1]]
    F = np.array(F)
    q.add(V[:, :] * s, F[:, ::-1], None, 'iron', (1.1, 1.05, 1), None, False)
    u = np.linspace(-1, 1, 6)
    if helve:
        L_ = rg.uniform(0.42, 0.62)
        tube(
            q,
            [[0, 0.05, 0], [0, -0.1, 0], [0.006, -L_ * 0.6, 0], [0.0, -L_, 0]],
            [0.0135, 0.0145, 0.015, 0.017],
            'pole',
            np.array([0.95, 0.8, 0.62]) * rg.uniform(0.75, 1.1),
            sides=10,
            step=0.04,
            flat=(1.25, 0.85),
        )
    m.join(q, R, t)


def hoe(m, rg, R=None, t=(0, 0, 0), L_=1.25, kind=0):
    """Hoe, rake, spade. Handle points up along +Z, head at the bottom"""
    q = M()
    tube(
        q,
        [[0, 0, 0.0], [0.004, 0.003, L_ * 0.4], [-0.004, 0.0, L_ * 0.8], [0, 0, L_]],
        [0.0155, 0.0165, 0.016, 0.0145],
        'pole',
        np.array([0.95, 0.82, 0.66]) * rg.uniform(0.75, 1.1),
        sides=10,
        step=0.08,
    )
    if kind == 0:
        u = np.linspace(-1, 1, 9)
        w = 0.085
        g = M()
        A = np.c_[u * w * 0.55, 0 * u]
        B = np.c_[u * w * (1 + 0.05 * (1 - u * u)), -0.16 - 0.012 * (1 - u * u)]
        strips(g, A, B, 0.007, 'iron', (1.1, 1, 0.95), 'steel')
        q.join(g, R3(72, 0, 0), (0, -0.015, 0.045))
        tube(q, [[0, 0.02, 0.05], [0, -0.02, 0.048]], 0.022, 'iron', sides=10)
    elif kind == 1:  # Spade: wooden blade shod with an iron edge
        box(q, (0.17, 0.022, 0.24), 'wood', None, (0, 0, 0.06), (0.8, 0.7, 0.58), bev=0.008, seed=3)
        g = M()
        u = np.linspace(-1, 1, 13)
        A = np.c_[u * 0.093, 0.02 + 0.055 * np.abs(u) ** 6]
        B = np.c_[u * 0.098, -0.075 - 0.022 * (1 - u * u)]
        strips(g, A, B, 0.015, 'iron', (1.1, 1, 0.95), 'steel')
        q.join(g, R3(90, 0, 0), (0, 0, -0.03))
    else:  # Iron-toothed rake
        box(q, (0.30, 0.03, 0.035), 'wood', None, (0, 0, 0.02), (0.8, 0.7, 0.58), bev=0.004, seed=4)
        [
            tube(
                q,
                spline([[x, 0, 0.02], [x, -0.05, 0.01], [x + 0.002, -0.10, -0.035]], 0.02),
                [0.006, 0.0055, 0.003],
                'iron',
                (1.1, 1, 0.95),
                sides=6,
            )
            for x in np.linspace(-0.13, 0.13, 7)
        ]
    m.join(q, R, t)


def share(m, rg, R, t):
    """Plowshare: triangular iron share"""
    q = M()
    g = rg.uniform(0.85, 1.1)
    u = np.linspace(-1, 1, 17)
    v = np.linspace(0, 1, 9)
    U, V = np.meshgrid(u, v, indexing='ij')
    X = U * (0.115 * (1 - V) ** 0.8 + 0.004) * g
    Y = V * 0.27 * g
    Z = (0.052 * (1 - V) ** 0.6 * np.sqrt(np.maximum(1 - U * U, 0)) + 0.004) * g
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F = gridf(17, 9)[0]
    q.add(P, F[:, ::-1], None, 'iron', (1.15, 1, 0.92))
    q.add(P * [1, 1, 0.0] + [0, 0, 0.0], F, None, 'iron', (0.8, 0.75, 0.7))
    m.join(q, R, t)


def wok(m, D, H, rg, R=None, t=(0, 0, 0), ears=2):
    """Iron wok: curved belly, upright lugs on the rim"""
    q = M()
    r = D / 2
    cap = lambda u: (1 - math.sqrt(1 - (u * 0.93) ** 2)) / (1 - math.sqrt(1 - 0.93**2))
    P = (
        [(0, 0), (r * 0.22, H * cap(0.22))]
        + [(r * u, H * cap(u)) for u in (0.40, 0.58, 0.74, 0.88, 0.97)]
        + [(r + 0.004, H - 0.002), (r + 0.006, H + 0.003), (r - 0.002, H + 0.004)]
        + [(r * u - 0.004, H * cap(u) + 0.005) for u in (0.95, 0.86, 0.72, 0.55, 0.36, 0.18)]
        + [(0.001, 0.006)]
    )
    v = rg.uniform(0.8, 1.25)
    lathe(
        q,
        P,
        64,
        'iron',
        (v, v * 0.97, v * 0.93),
        ridge=0.0003,
        rfreq=120,
        wob=0.008,
        seed=int(rg.integers(1e6)),
        res=0.012,
    )
    for k in range(ears):
        a = k * math.pi + 0.2
        d = np.array([math.cos(a), math.sin(a), 0])
        p = np.array([-d[1], d[0], 0])
        c = d * r + np.array([0, 0, H])
        tube(
            q,
            spline(
                [
                    c - p * 0.035,
                    c - p * 0.032 + [0, 0, 0.030],
                    c + [0, 0, 0.044],
                    c + p * 0.032 + [0, 0, 0.030],
                    c + p * 0.035,
                ],
                0.008,
            ),
            0.0062,
            'iron',
            (v, v * 0.96, v * 0.9),
            sides=8,
        )
    m.join(q, R, t)


def cauldron(m, R_, H, rg, R=None, t=(0, 0, 0), legs=0, mt='iron'):
    """Cauldron: in-curved mouth, round bottom, a wide flange around the waist; legs=3 is a footed cheng pan"""
    q = M()
    P = (
        [
            (0, 0),
            (R_ * 0.35, H * 0.03),
            (R_ * 0.68, H * 0.14),
            (R_ * 0.90, H * 0.32),
            (R_ * 0.985, H * 0.50),
            (R_ * 1.0, H * 0.535),
            (R_ * 1.20, H * 0.55),
            (R_ * 1.215, H * 0.565),
            (R_ * 1.0, H * 0.585),
            (R_ * 0.95, H * 0.72),
            (R_ * 0.83, H * 0.88),
            (R_ * 0.76, H * 0.94),
            (R_ * 0.79, H * 0.99),
            (R_ * 0.80, H),
            (R_ * 0.75, H * 0.985),
            (R_ * 0.72, H * 0.93),
            (R_ * 0.80, H * 0.85),
            (R_ * 0.92, H * 0.68),
            (R_ * 0.95, H * 0.5),
            (R_ * 0.85, H * 0.30),
            (R_ * 0.5, H * 0.10),
            (0.001, H * 0.06),
        ]
        if not legs
        else [
            (0, 0),
            (R_ * 0.5, H * 0.03),
            (R_ * 0.86, H * 0.16),
            (R_ * 0.98, H * 0.45),
            (R_ * 1.0, H * 0.85),
            (R_ * 1.06, H * 0.97),
            (R_ * 1.07, H),
            (R_ * 1.02, H * 0.99),
            (R_ * 0.95, H * 0.85),
            (R_ * 0.93, H * 0.45),
            (R_ * 0.80, H * 0.2),
            (R_ * 0.45, H * 0.08),
            (0.001, H * 0.06),
        ]
    )
    v = rg.uniform(0.8, 1.25)
    lathe(
        q, P, 72, mt, (v, v * 0.96, v * 0.92), ridge=0.0004, rfreq=90, wob=0.008, seed=int(rg.integers(1e6)), res=0.010
    )
    q2 = M()
    lh = H * 0.75 if legs else 0
    for k in range(legs):
        a = k * 2.094 + 0.5
        d = np.array([math.cos(a), math.sin(a), 0])
        tube(
            q,
            spline(
                [
                    d * R_ * 0.80 + [0, 0, H * 0.16],
                    d * R_ * 1.02 + [0, 0, -H * 0.15],
                    d * R_ * 1.00 + [0, 0, -lh * 0.8],
                    d * R_ * 1.12 + [0, 0, -lh],
                ],
                0.012,
            ),
            [0.015, 0.012, 0.010, 0.013],
            mt,
            (v, v * 0.95, v * 0.9),
            sides=9,
        )
    if legs:
        d = np.array([1, 0, 0])
        tube(
            q,
            spline([[R_, 0, H * 0.7], [R_ * 1.7, 0, H * 0.95], [R_ * 2.6, 0, H * 1.12]], 0.02),
            [0.011, 0.010, 0.012],
            mt,
            (v, v * 0.95, v * 0.9),
            sides=8,
            flat=(1.4, 0.7),
        )
    q2.join(q, None, (0, 0, lh))
    m.join(q2, R, t)
    return lh + H


# ================= Ironware =================
@goods('ironpot', '铁器', '地上（_04 柜台）', '铁锅、铁釜成摞，三足铛', 4)
def _(m, i, rg):
    if i == 0:
        z = 0
        for k in range(6):
            wok(
                m,
                0.56 - 0.012 * k,
                0.17,
                rg,
                R3(rg.normal() * 2, rg.normal() * 2, rg.uniform(0, 360)),
                (rg.normal() * 0.008, rg.normal() * 0.008, z),
            )
            z += 0.030
        z = 0
        for k in range(4):
            wok(m, 0.40, 0.13, rg, R3(rg.normal() * 2, rg.normal() * 2, rg.uniform(0, 360)), (0.52, 0.05, z), 1)
            z += 0.026
    elif i == 1:
        for x, y, R_, H in ((-0.36, 0.05, 0.20, 0.30), (0.14, 0.10, 0.22, 0.33), (-0.08, -0.36, 0.15, 0.22)):
            cauldron(m, R_, H, rg, R3(rg.normal() * 3, rg.normal() * 3, 0), (x, y, 0.012))
            ring(q := M(), R_ * 0.42, 0.012, 0.012, 'straw', (0.75, 0.66, 0.52), 3, False, 2.0)
            m.join(q, None, (x, y, 0))
        cauldron(m, 0.13, 0.10, rg, R3(0, 0, -50), (0.42, -0.32, 0), 3)
        straw(m, 50, 0.6, rg, 0.002)
    elif i == 2:  # An upside-down stack with one more leaning against it
        z = 0
        for k in range(5):
            wok(m, 0.52, 0.16, rg, R3(180 + rg.normal() * 1.5, rg.normal() * 1.5, rg.uniform(0, 360)), (0, 0, 0.20 + z))
            z += 0.030
        wok(m, 0.62, 0.19, rg, R3(72, 0, 14), (0.44, 0.06, 0.31))
        cauldron(m, 0.15, 0.21, rg, None, (-0.42, -0.12, 0.006))
    else:
        cauldron(m, 0.11, 0.085, rg, R3(0, 0, 25), (-0.26, 0.02, 0), 3)
        cauldron(m, 0.12, 0.17, rg, None, (0.02, 0.06, 0))
        z = 0
        for k in range(4):
            wok(m, 0.27, 0.075, rg, R3(rg.normal() * 2, rg.normal() * 2, rg.uniform(0, 360)), (0.30, -0.02, z), 2)
            z += 0.022


def pegbar(m, W, rg, z=0.0, mat_='pole', tint=(0.8, 0.7, 0.58), r=0.013):
    tube(
        m,
        [[-W / 2, 0, z - 0.013], [0, 0.003, z - 0.017], [W / 2, 0, z - 0.012]],
        [r, r * 1.08, r],
        mat_,
        tint,
        sides=10,
        step=0.06,
    )


def hook(m, x, rg, z=0.0, L_=0.05, mt='rope'):
    """Rope loop / iron hook on a crossbar, returns the hanging point z"""
    if mt == 'rope':
        rope(
            m,
            spline(
                [
                    [x, 0.016, z - 0.012],
                    [x, 0, z + 0.004],
                    [x, -0.016, z - 0.012],
                    [x + 0.002, -0.004, z - L_],
                    [x - 0.002, 0.004, z - L_ - 0.002],
                    [x, 0.016, z - 0.012],
                ],
                0.01,
            ),
            0.0019,
            'rope',
            (0.8, 0.7, 0.58),
            strands=2,
            sides=6,
        )
    else:
        tube(
            m,
            spline(
                [
                    [x, 0.017, z - 0.018],
                    [x, 0.010, z + 0.002],
                    [x, -0.010, z + 0.002],
                    [x, -0.018, z - 0.018],
                    [x, -0.012, z - L_ * 0.7],
                    [x, 0, z - L_],
                    [x, 0.012, z - L_ + 0.010],
                ],
                0.006,
            ),
            0.0026,
            'iron',
            (1.1, 1, 0.95),
            sides=6,
        )
    return z - L_


def hangtools(m, W, rg, kinds, z=0.0):
    """A rail of hanging goods: shears, knives, sickles, ladles"""
    x = -W / 2 + 0.05
    k = 0
    while x < W / 2 - 0.04:
        s = kinds[k % len(kinds)]
        zz = hook(m, x, rg, z, rg.uniform(0.035, 0.06), 'rope' if rg.random() < 0.6 else 'iron')
        rz = rg.normal() * 14
        if s == 'shears':
            L_ = rg.uniform(0.12, 0.20)
            shears(m, rg, L_, R3(0, 0, rz) @ R3(90, 0, 0), (x, -0.004, zz - L_ * 0.86))
            x += rg.uniform(0.075, 0.10)
        elif s == 'knife':
            L_ = rg.uniform(0.16, 0.24)
            knife(m, rg, R3(0, 0, rz) @ R3(-90, 0, 0), (x, -0.004, zz - 0.115), L_, kind='knife')
            x += rg.uniform(0.06, 0.085)
        elif s == 'cleaver':
            knife(m, rg, R3(0, 0, rz) @ R3(-90, 0, 0), (x, -0.004, zz - 0.115), kind='cleaver')
            x += rg.uniform(0.11, 0.13)
        elif s == 'sickle':
            sickle(m, rg, R3(0, 0, rz) @ R3(90, 0, 0) @ R3(0, 0, 180), (x, -0.004, zz - 0.29))
            x += rg.uniform(0.17, 0.21)
        elif s == 'ladle':
            q = M()
            L_ = rg.uniform(0.26, 0.34)
            tube(
                q,
                spline([[0, 0, 0], [0.002, 0, -L_ * 0.6], [0, -0.006, -L_ * 0.92], [0, -0.030, -L_]], 0.02),
                [0.005, 0.0045, 0.0045, 0.006],
                'iron',
                (1.1, 1, 0.95),
                sides=7,
                flat=(1.5, 0.7),
            )
            r = 0.045
            b = M()
            lathe(
                b,
                [
                    (0, 0),
                    (r * 0.6, 0.004),
                    (r * 0.92, 0.016),
                    (r, 0.030),
                    (r - 0.002, 0.031),
                    (r * 0.88, 0.017),
                    (r * 0.55, 0.006),
                    (0.001, 0.003),
                ],
                28,
                'iron',
                (1.1, 1, 0.95),
                ridge=0,
                res=0.007,
            )
            q.join(b, R3(25, 0, 0), (0, -0.065, -L_ - 0.020))
            m.join(q, R3(0, 0, rz * 0.5), (x, 0, zz + 0.004))
            x += rg.uniform(0.10, 0.13)
        k += 1


@goods('irontoolrow', '铁器', '挂着（挂点 z=0 是横杆，货往下垂）', '一杆交股剪、刀、镰、铁勺', 5)
def _(m, i, rg):
    W = [1.0, 1.1, 0.9, 1.2, 0.7][i]
    pegbar(m, W, rg)
    hangtools(
        m,
        W,
        rg,
        [
            ['shears'],
            ['knife', 'knife', 'cleaver'],
            ['sickle'],
            ['shears', 'knife', 'ladle', 'sickle', 'shears', 'cleaver'],
            ['ladle', 'ladle', 'shears'],
        ][i],
    )


@goods('ironrack', '铁器', '地上（铺口木架，靠墙或立在门边）', '木架两层横杆，挂剪、刀、镰、勺', 3)
def _(m, i, rg):
    W = [1.10, 0.90, 1.30][i]
    H = [1.35, 1.20, 1.45][i]
    tn = np.array([0.80, 0.70, 0.60])
    for s in (-1, 1):
        tube(
            m,
            [[s * W / 2, -0.20, 0], [s * W / 2 + 0.004, -0.03, H * 0.55], [s * W / 2, 0.0, H + 0.05]],
            [0.019, 0.017, 0.015],
            'pole',
            tn,
            sides=9,
            step=0.08,
        )
        tube(
            m,
            [[s * W / 2, 0.24, 0], [s * W / 2 - 0.004, 0.06, H * 0.7], [s * W / 2, 0.02, H]],
            [0.018, 0.016, 0.014],
            'pole',
            tn * 0.9,
            sides=9,
            step=0.08,
        )
        tube(m, [[s * W / 2, -0.15, 0.22], [s * W / 2, 0.20, 0.21]], 0.012, 'pole', tn * 0.9, sides=8)
        for z in (H - 0.02, H * 0.50):
            ring(q := M(), 0.026, 0, 0.0036, 'rope', (0.8, 0.7, 0.58), int(rg.integers(99)), True, 3.0)
            m.join(q, R3(0, 0, rg.uniform(0, 360)), (s * W / 2, -0.02 if z < H * 0.6 else 0, z))
    for z, y, kd in (
        (H, -0.004, [['knife', 'shears', 'cleaver', 'knife'], ['shears'], ['sickle', 'ladle', 'sickle']][i]),
        (H * 0.51, -0.055, [['ladle', 'shears', 'knife'], ['sickle'], ['shears', 'cleaver', 'shears', 'knife']][i]),
    ):
        q = M()
        pegbar(q, W + 0.10, rg)
        hangtools(q, W - 0.04, rg, kd)
        m.join(q, None, (0, y, z))


@goods('ironboard', '铁器', '柜台', '木板上铺布，摆开的刀、交股剪、斧头', 3)
def _(m, i, rg):
    W, D = [(0.90, 0.42), (0.80, 0.40), (1.0, 0.44)][i]
    box(m, (W, D, 0.022), 'wood', None, (0, 0, 0.011), (0.8, 0.7, 0.6), seed=i)
    mt, tc = [('hemp', (0.50, 0.42, 0.34)), ('burlap', (0.8, 0.72, 0.6)), ('hemp', (0.24, 0.26, 0.31))][i]
    x = np.linspace(-1, 1, 40)
    X, Y = np.meshgrid(x * (W / 2 - 0.02), x * (D / 2 - 0.015), indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    m.add(
        np.c_[
            P[:, :2] + 0.006 * np.stack([vnoise(P, 9, 3, 2), vnoise(P, 9, 4, 2)], 1),
            0.0245 + 0.0035 * np.clip(vnoise(P, 11, 5, 3) + 0.3, 0, 1),
        ],
        gridf(40, 40)[0][:, ::-1],
        P[:, :2],
        mt,
        tc,
    )
    z = 0.031
    if i == 0:
        for k in range(9):
            knife(
                m,
                rg,
                R3(0, 0, rg.normal() * 4) @ R3(0, rg.choice([0, 180]), 0),
                (-W / 2 + 0.07 + k * 0.092, -0.055 + rg.normal() * 0.008, z),
                kind='cleaver' if k % 4 == 2 else 'knife',
            )
    elif i == 1:
        for k in range(14):
            L_ = rg.uniform(0.10, 0.17)
            shears(
                m,
                rg,
                L_,
                R3(0, 0, rg.normal() * 7),
                (-W / 2 + 0.07 + (k % 7) * 0.108, 0.02 - (k // 7) * 0.19 + 0.10, z),
            )
    else:
        for k in range(4):
            axe(m, rg, R3(0, 0, 40 + rg.normal() * 3), (-W / 2 + 0.10 + k * 0.165, 0.13, z + 0.018), k % 2 == 0)
        for k in range(3):
            shears(m, rg, 0.13, R3(0, 0, 90 + rg.normal() * 8), (W / 2 - 0.17, 0.13 - k * 0.12, z))


@goods('irontool', '铁器', '地上（_01、_02 靠墙斜立，墙面约在 y=+0.35）', '锄、锸、铁耙，犁铧、斧头堆', 4)
def _(m, i, rg):
    if i < 2:
        for k in range([7, 5][i]):
            kd = [0, 1, 0, 2, 0, 1, 2][k] if i == 0 else [1, 0, 2, 1, 0][k]
            L_ = rg.uniform(1.15, 1.45)
            x = (k - [3, 2][i]) * rg.uniform(0.115, 0.135)
            hoe(
                m,
                rg,
                R3(0, 0, rg.normal() * 6) @ R3(0, rg.normal() * 2.5, 0) @ R3(-13 - rg.random() * 2, 0, 0),
                (x, -0.02 + rg.normal() * 0.02, [0.04, 0.115, 0.05][kd]),
                L_,
                kd,
            )
    elif i == 2:
        [
            share(
                m,
                rg,
                R3(0, 0, rg.normal() * 5) @ R3(rg.uniform(16, 26) if k % 5 else 2, rg.normal() * 3, 0),
                (((k // 5) - 0.5) * 0.30 + rg.normal() * 0.01, 0.26 - 0.105 * (k % 5), 0.004 + (0.020 if k % 5 else 0)),
            )
            for k in range(10)
        ]
    else:
        for k in range(8):
            axe(
                m,
                rg,
                R3(0, 0, 90 + rg.normal() * 9 + (180 if k % 2 else 0)),
                (rg.normal() * 0.02 + (0.16 if k % 2 else -0.16), ((k % 4) - 1.5) * 0.10, 0.022 + 0.045 * (k // 4)),
                True,
            )


@goods('copperware', '铁器', '架上', '铜注子、铜罐、铜盆、铜碗成排', 4)
def _(m, i, rg):
    mt = ['bronze', 'copper', 'bronze', 'copper'][i]
    it = []
    for c in ['egbe', 'bgeb', 'ddgd', 'egeg'][i]:
        if c == 'e':
            q, r = ewer(0.24 * rg.uniform(0.9, 1.1), 0.083, mt, rg)
        elif c == 'g':
            q, r, _ = guan(0.20 * rg.uniform(0.9, 1.1), 0.092, mt, rg, 52, 0.007)
        elif c == 'b':
            q, r = bottle(0.28 * rg.uniform(0.9, 1.1), 0.074, mt, rg)
        else:
            q = M()
            z = 0
            r = 0.13
            [
                q.join(
                    wan(0.25, 0.085, 'round', mt, rg, 56),
                    R3(rg.normal() * 1.5, rg.normal() * 1.5, 0),
                    (0, 0, 0.022 * k),
                )
                for k in range(int(rg.integers(2, 5)))
            ]
        it.append((q, r))
    row(m, it, [1.0, 0.95, 1.05, 0.95][i], rg, jy=0.012)


def mirror(m, D, rg, R, t, back=True):
    """Bronze mirror. Back faces +Z: knob, high-relief inner zone, raised rib, outer zone, plain rim; front polished"""
    n = 40
    k = 120
    r = np.maximum(np.linspace(0, 1, n), 0.002)[:, None]
    a = np.arange(k) / k * 2 * np.pi
    kd = int(rg.integers(2))
    lob = 1 + (0.045 * np.abs(np.cos(a * 4)) ** 0.7 - 0.03 if kd else 0 * a)
    s = int(rg.integers(1e6))
    P = np.stack([(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel(), 0 * (r * a).ravel()], 1)
    w = np.abs(vnoise(P, 8.5, s, 2)).reshape(n, k)
    bz = lambda c, w_: np.exp(-(((r - c) / w_) ** 2))
    inn = sm(r, 0.16, 0.20) * (1 - sm(r, 0.52, 0.56))
    ou = sm(r, 0.60, 0.63) * (1 - sm(r, 0.80, 0.83))
    z = (
        0.0035
        + 0.012 * np.sqrt(np.clip(1 - (r / 0.11) ** 2, 0, 1))
        + inn * (0.0055 * sm(w, 0.05, 0.28) * (1 + 0.4 * np.cos(a * 5 + s)))
        + 0.0045 * bz(0.575, 0.022)
        + ou * (0.0035 * np.maximum(np.cos(a * 16 + np.sin(r * 26) * 1.2), 0) + 0.003 * sm(w, 0.05, 0.25))
        + 0.0055 * sm(r, 0.84, 0.87)
    )
    V = np.stack(
        [r * np.cos(a) * lob * D / 2, r * np.sin(a) * lob * D / 2, z * D / 0.17 * np.where(r > 0.985, 0.6, 1)], -1
    ).reshape(-1, 3)
    F = gridf(n, k, True)[0]
    q = M()
    hi = np.clip(z / 0.010, 0, 1).reshape(-1, 1)
    q.add(V, F, None, 'bronze', np.array([0.72, 0.74, 0.70]) * (0.45 + 0.75 * hi))
    q.add(V * [1, 1, 0], F[:, ::-1], None, 'mirror', (1, 1, 1))
    e = np.arange(k)
    T_ = V.reshape(n, k, 3)[-1]
    q.add(np.vstack([T_ * [1, 1, 0], T_]), gridf(2, k, True)[0], None, 'bronze', (0.6, 0.6, 0.55))
    m.join(q, R, t)


def mstand(m, D, rg, t, front=True, rz=0.0):
    """Mirror stand: small wooden frame, mirror leaning on it"""
    q = M()
    h = D * 0.95
    for s in (-1, 1):
        tube(q, [[s * D * 0.32, -0.035, 0], [s * D * 0.27, 0.030, h]], 0.006, 'wood', (0.55, 0.42, 0.32), sides=7)
    tube(q, [[0, 0.085, 0], [0, 0.030, h]], 0.006, 'wood', (0.55, 0.42, 0.32), sides=7)
    tube(q, [[-D * 0.27, 0.030, h], [D * 0.27, 0.030, h]], 0.006, 'wood', (0.55, 0.42, 0.32), sides=7)
    tube(q, [[-D * 0.36, -0.034, 0.022], [D * 0.36, -0.034, 0.022]], 0.0075, 'wood', (0.55, 0.42, 0.32), sides=7)
    mirror(
        q, D, rg, R3(0, 0, 0) @ R3(90 - 18 if not front else -90 - 18, 0, 0), (0, -0.022 + 0.010, 0.030 + D / 2 * 0.96)
    )
    m.join(q, R3(0, 0, rz), t)


@goods('coppermirror', '铁器', '架上、柜台', '铜镜：架上斜搁，正面磨亮、背面高浮雕', 3)
def _(m, i, rg):
    n = [4, 5, 3][i]
    for k in range(n):
        D = rg.uniform(0.13, 0.21) if i < 2 else rg.uniform(0.20, 0.25)
        mstand(
            m,
            D,
            rg,
            ((k - (n - 1) / 2) * [0.24, 0.21, 0.32][i], rg.normal() * 0.01, 0),
            (k + i) % 3 == 0,
            rg.normal() * 8,
        )
    if i == 1:
        mirror(m, 0.12, rg, R3(3, 2, 0), (0.0, -0.115, 0.0))
        mirror(m, 0.10, rg, R3(3, 2, 0), (0.19, -0.12, 0.0))


@goods('ironlamp', '铁器、陶瓷', '架上（_04 高灯台放地上）', '灯盏：瓷灯、陶灯、铁灯台', 4)
def _(m, i, rg):
    def lamp(H, mt, fl=True):
        q = M()
        b = 0.052 * (H / 0.2) ** 0.4
        lathe(
            q,
            [
                (0, 0),
                (b * 0.9, 0),
                (b, 0.006),
                (b * 0.96, 0.013),
                (b * 0.45, 0.022),
                (0.014, 0.036),
                (0.011, H * 0.45),
                (0.016, H * 0.5),
                (0.011, H * 0.55),
                (0.012, H - 0.040),
                (0.022, H - 0.030),
                (0.050, H - 0.008),
                (0.054, H),
                (0.051, H + 0.001),
                (0.030, H - 0.018),
                (0.001, H - 0.021),
            ],
            48,
            mt,
            (1, 1, 1),
            ridge=0.0003,
            seed=int(rg.integers(1e6)),
            res=0.006,
            tintf=glz(0.012, 0.004, 3) if mt in ('glaze_white', 'celadon', 'glaze_brown') else None,
        )
        lathe(
            q,
            [(0.001, H - 0.0125), (0.028, H - 0.0128), (0.035, H - 0.0118)],
            24,
            'winewater',
            (0.10, 0.055, 0.012),
            ridge=0,
            wob=0,
            res=0.006,
        )
        tube(
            q,
            spline(
                [[0.0, 0, H - 0.014], [0.025, 0.004, H - 0.011], [0.050, 0.006, H + 0.003], [0.057, 0.006, H + 0.007]],
                0.006,
            ),
            0.0022,
            'straw',
            (0.5, 0.42, 0.3),
            sides=5,
        )
        tube(q, [[0.052, 0.006, H + 0.004], [0.059, 0.006, H + 0.009]], 0.0026, 'soot', sides=5)
        return q, 0.062

    if i < 3:
        row(
            m,
            [
                lamp(
                    rg.uniform(0.13, 0.24),
                    (
                        ['glaze_white', 'clay', 'celadon'][i]
                        if rg.random() < 0.7
                        else ['glaze_brown', 'iron', 'glaze_white'][i]
                    ),
                )
                for _ in range([6, 7, 6][i])
            ],
            [0.95, 1.0, 0.9][i],
            rg,
            jy=0.012,
        )
    else:
        q, _ = lamp(0.95, 'iron')
        m.join(q)
        for k in range(3):
            a = k * 2.094 + 0.4
            d = np.array([math.cos(a), math.sin(a), 0])
            tube(
                m,
                spline([d * 0.02 + [0, 0, 0.10], d * 0.10 + [0, 0, 0.075], d * 0.17 + [0, 0, 0.0]], 0.015),
                [0.009, 0.008, 0.011],
                'iron',
                (1.1, 1, 0.95),
                sides=8,
            )


def strapband(m, P, w, mat_='hide', tint=(1, 1, 1), th=0.0032):
    tube(m, spline(P, 0.012), w, mat_, tint, sides=8, caps=True, flat=(th / w, 1.0))


@goods('ironleather', '铁器', '挂着（挂点 z=0 是横杆）；_04 架上', '皮具：革带、皮囊、皮条；成卷的熟皮', 4)
def _(m, i, rg):
    if i == 3:

        def hroll(w, R_, c):  # A roll of tanned hide: lying flat, uneven ends, a leather thong around the middle
            q = M()
            n = 110
            tn = rg.uniform(2.6, 3.8)
            a = np.linspace(0, 2 * np.pi * tn, n)
            rr = 0.010 + (R_ - 0.010) * a / a[-1] + 0.0016 * np.sin(a * 2.1 + R_ * 99)
            u = np.linspace(-1, 1, 16)
            s_ = int(rg.integers(1e6))
            ed = w / 2 * (1 + 0.10 * vnoise(np.c_[a * 0.55, 0 * a, 0 * a], 1, s_, 3))
            ed2 = w / 2 * (1 + 0.10 * vnoise(np.c_[a * 0.55, 0 * a + 5, 0 * a], 1, s_, 3))
            X = np.where(u[None] > 0, ed[:, None], ed2[:, None]) * u[None]
            pin = 1 - 0.13 * np.exp(-((X / 0.028) ** 2)) * np.linspace(0.3, 1, n)[:, None]
            wb = 0.004 * vnoise(
                np.stack([X.ravel() * 9, np.repeat(np.cos(a), 16), np.repeat(np.sin(a), 16)], 1), 1.4, s_ + 3, 3
            ).reshape(n, 16)
            V = np.stack(
                [
                    X,
                    (rr[:, None] * pin + wb) * np.cos(a)[:, None],
                    (rr[:, None] * pin + wb) * np.sin(a)[:, None] * 0.86,
                ],
                -1,
            ).reshape(-1, 3)
            F = gridf(n, 16)[0]
            q.add(V, F[:, ::-1], None, 'hide', c)
            nr_ = np.repeat(np.stack([0 * a, np.cos(a), np.sin(a)], 1), 16, 0)
            q.add(V - nr_ * 0.0022, F, None, 'hide', np.asarray(c) * [1.5, 1.6, 1.7])
            g = M()
            ring(g, R_ * 0.87, 0, 0.0030, 'hide', (0.7, 0.65, 0.6), int(rg.integers(99)), True, 2.0)
            q.join(g, R3(0, 90, 0))
            return q

        R_ = 0.048
        x0 = -0.30
        for xc in (-0.27, 0.27):
            for j, nn in enumerate((3, 2, 1) if xc < 0 else (3, 2)):
                for k in range(nn):
                    m.join(
                        hroll(
                            rg.uniform(0.38, 0.46),
                            R_ * rg.uniform(0.92, 1.04),
                            np.array([1, 1, 1])
                            * rg.uniform(0.65, 1.6)
                            * [1, rg.uniform(0.9, 1.05), rg.uniform(0.8, 1.1)],
                        ),
                        R3(0, 0, rg.normal() * 3) @ R3(rg.uniform(-60, 60) * 0 + rg.normal() * 8, 0, 0),
                        (xc + rg.normal() * 0.012, (k - (nn - 1) / 2) * 2 * R_ * 1.0, R_ * 0.88 + j * R_ * 1.55),
                    )
        return
    W = [1.0, 0.9, 1.1][i]
    pegbar(m, W, rg)
    x = -W / 2 + 0.07
    while x < W / 2 - 0.05:
        c = np.array([1, rg.uniform(0.94, 1.08), rg.uniform(0.85, 1.2)]) * rg.uniform(0.6, 1.5)
        k = ['belt', 'bag', 'thong'][int(rg.integers(3))] if i == 2 else ['belt', 'bag'][i]
        if k == 'belt':
            L_ = rg.uniform(0.38, 0.50)
            w = 0.014
            for s in range(int(rg.integers(1, 4))):
                d = s * 0.010
                y0 = -0.018 - d * 0.35
                strapband(
                    m,
                    [
                        [x + d, 0.018, -0.30 - L_ * rg.uniform(0.2, 0.4)],
                        [x + d, 0.020, -0.05],
                        [x + d, 0.012, -0.001],
                        [x + d, -0.012, -0.001],
                        [x + d, y0, -0.05],
                        [x + d + 0.003, y0, -L_],
                    ],
                    w,
                    'hide',
                    c,
                )
                a = np.linspace(0, 2 * np.pi, 15)
                tube(
                    m,
                    np.c_[x + d + 0.003 + 0.017 * np.cos(a), 0 * a + y0 - 0.003, -L_ - 0.012 + 0.014 * np.sin(a)],
                    0.0026,
                    'bronze',
                    sides=6,
                    caps=False,
                )
                [
                    m.join(b_ := M())
                    or box(
                        b_,
                        (0.017, 0.003, 0.017),
                        'bronze',
                        None,
                        (x + d + 0.001, y0 - 0.003, -0.10 - j * 0.055),
                        (1, 1, 1),
                        bev=0.001,
                    )
                    or m.join(b_)
                    for j in range(int((L_ - 0.14) / 0.055))
                ]
            x += rg.uniform(0.085, 0.12)
        elif k == 'bag':
            w, h = rg.uniform(0.13, 0.18), rg.uniform(0.15, 0.19)
            zz = -0.24 - rg.random() * 0.06
            s = int(rg.integers(1e6))
            q = M()
            blob(
                q,
                (w, 0.060, h),
                'hide',
                s,
                0.05,
                2.2,
                22,
                c,
                (0, 0, 0),
                shape=lambda U: 1
                / np.maximum(
                    (np.abs(U[:, 0]) ** 2.5 + np.abs(U[:, 2]) ** (2.2 + 1.6 * (U[:, 2] > 0)) + np.abs(U[:, 1]) ** 2.2)
                    ** (1 / 2.5),
                    0.4,
                )
                * 0.97,
            )
            u = np.linspace(-1, 1, 16)
            v = np.linspace(0, 1, 10)
            U, V_ = np.meshgrid(u, v, indexing='ij')
            X = U * w * 0.49 * (1 - 0.25 * V_**2)
            Zf = h * 0.45 - V_ * h * 0.50 * (1 - 0.55 * U**2 * V_)
            Y = -0.036 * np.sqrt(np.clip(V_ * 3, 0, 1)) - 0.006 * (1 - U * U) - 0.003
            Pp = np.stack([X, Y, Zf], -1).reshape(-1, 3)
            q.add(Pp, gridf(16, 10)[0], None, 'hide', c * 0.82)
            q.add(Pp + [0, 0.0025, 0], gridf(16, 10)[0][:, ::-1], None, 'hide', c * 0.6)
            tube(q, [[0, -0.050, -h * 0.02], [0, -0.056, -h * 0.12]], 0.007, 'bronze', sides=7, flat=(1.4, 0.5))
            m.join(q, R3(0, rg.normal() * 4, rg.normal() * 9), (x + 0.04, 0, zz))
            [
                strapband(
                    m,
                    spline(
                        [
                            [x + 0.04 + s_ * w * 0.45, 0, zz + h * 0.38],
                            [x + 0.04 + s_ * 0.03, -0.006 * s_, zz * 0.45],
                            [x + 0.04, 0.0, -0.0005],
                        ],
                        0.03,
                    ),
                    0.007,
                    'hide',
                    c * 0.8,
                    0.003,
                )
                for s_ in (-1, 1)
            ]
            x += w + rg.uniform(0.02, 0.05)
        else:
            for s in range(9):
                L_ = rg.uniform(0.35, 0.6)
                d = rg.normal() * 0.012
                strapband(
                    m,
                    [
                        [x + d, 0.018, -L_ * rg.uniform(0.6, 0.95)],
                        [x + d * 0.6, 0.018, -0.04],
                        [x + d * 0.4, 0, 0.0],
                        [x + d * 0.6, -0.018, -0.04],
                        [x + d * 1.5, -0.018 - rg.random() * 0.01, -L_],
                    ],
                    0.0045,
                    'hide',
                    c * rg.uniform(0.85, 1.1),
                    0.0025,
                )
            x += 0.10


# ================= Bamboo and wooden sundries =================
def staves(m, R0, R1, H, rg, n=18, th=0.013, tint=W_, zb=0.03, ears=False, mat_='wood', oval=1.0):
    """Coopered bucket: R0 at the bottom, R1 at the mouth. ears=two raised ear staves"""
    q = M()
    s0 = int(rg.integers(1e6))
    zz = np.linspace(0, 1, 6)
    for k in range(n):
        a0, a1 = (k + 0.0) * 2 * np.pi / n + 0.002, (k + 1) * 2 * np.pi / n - 0.002
        a = np.linspace(a0, a1, 5)
        h = H * (1 + rg.normal() * 0.004)
        e = ears and k in (0, n // 2)
        h = H * 1.32 if e else h
        tc = np.asarray(tint) * rg.uniform(0.72, 1.15)
        dr = rg.normal() * 0.0010
        r = lambda z, off: R0 + (R1 - R0) * z * h / H + off + dr - 0.0022 * np.array([1, 0.15, 0, 0.15, 1])[None]
        Z = np.outer(zz * h, np.ones(5))
        of = rg.uniform(0, 3, 2)
        for off, sg in ((0, 1), (-th, -1)):
            Rr = r(zz[:, None], off)
            V = np.stack([Rr * np.cos(a), Rr * np.sin(a) * oval, Z], -1).reshape(-1, 3)
            F = gridf(6, 5)[0]
            uv = np.stack([np.outer(np.ones(6), a * R1), Z], -1).reshape(-1, 2) + of
            q.add(
                V,
                F[:, ::-1] if sg > 0 else F,
                uv,
                mat_,
                tc * (1 - 0.35 * np.exp(-Z.reshape(-1, 1) / 0.03)) if sg > 0 else tc * 0.7,
                0.5,
            )
        for z_, fl in ((1, 0), (0, 1)):
            V = np.concatenate(
                [
                    np.stack(
                        [
                            r(np.array([[z_]]), o)[0] * np.cos(a),
                            r(np.array([[z_]]), o)[0] * np.sin(a) * oval,
                            np.full(5, z_ * h),
                        ],
                        -1,
                    )
                    for o in (0, -th)
                ]
            )
            F = gridf(2, 5)[0]
            q.add(V, F if fl else F[:, ::-1], None, 'wood_end', tc, 0.5, False)
    rb = R0 + (R1 - R0) * zb / H - th
    nb = 5
    a = np.linspace(0, 2 * np.pi, 49)
    V = np.concatenate(
        [
            np.stack(
                [
                    (R0 + (R1 - R0) * z_ - th * 0.5) * np.cos(a),
                    (R0 + (R1 - R0) * z_ - th * 0.5) * np.sin(a) * oval,
                    0 * a + z_ * H * 0.985,
                ],
                1,
            )
            for z_ in (0.01, 0.5, 1.0)
        ]
    )
    q.add(V, gridf(3, 49)[0], None, 'soot')
    V = np.vstack(
        [[0, 0, zb - 0.004], np.c_[(rb + 0.004) * np.cos(a), (rb + 0.004) * np.sin(a) * oval, 0 * a + zb - 0.004]]
    )
    j = np.arange(1, 49)
    q.add(V, np.stack([0 * j, j, j + 1], 1), None, 'soot')
    # Bottom board
    for k in range(nb):
        y0, y1 = -rb + 2 * rb * k / nb + 0.001, -rb + 2 * rb * (k + 1) / nb - 0.001
        y = np.linspace(y0, y1, 6)
        x = np.sqrt(np.maximum(rb * rb - y * y, 0))
        V = np.concatenate([np.c_[-x, y * oval, 0 * y + zb], np.c_[x, y * oval, 0 * y + zb]])
        q.add(V, gridf(2, 6)[0], V[:, [1, 0]] + k * 0.3, mat_, np.asarray(tint) * rg.uniform(0.6, 0.85), 0.5, False)
    m.join(q)


def hoop(m, R, z, rg, kind='bamboo', r=0.0055, oval=1.0):
    a = np.linspace(0, 2 * np.pi, 61)
    P = np.c_[R * np.cos(a), R * np.sin(a) * oval, z + 0.002 * np.sin(a * 2 + rg.uniform(0, 6))]
    if kind == 'bamboo':
        rope(
            m,
            P,
            r,
            'bamboo',
            np.array([0.62, 0.55, 0.44]) * rg.uniform(0.8, 1.1),
            strands=3,
            pitch=5,
            sides=9,
            step=0.010,
        )
    else:
        tube(m, P, r, 'iron', (1.1, 1, 0.9), sides=6, caps=False, flat=(0.35, 1.6))


def bucket(R1, H, rg, bail=True, tint=None):
    q = M()
    R0 = R1 * rg.uniform(0.80, 0.88)
    tn = W_ * rg.uniform(0.7, 1.05) if tint is None else tint
    staves(q, R0, R1, H, rg, 16, 0.013, tn, 0.035, ears=bail)
    for f in (0.14, 0.80):
        hoop(q, R0 + (R1 - R0) * f + 0.004, H * f, rg, 'bamboo' if rg.random() < 0.75 else 'iron')
    if bail:
        a = np.pi / 16
        z = H * 1.24
        r = R0 + (R1 - R0) * 1.24 - 0.006
        d = np.array([math.cos(a), math.sin(a), 0])
        tube(
            q,
            [d * -(r + 0.022) + [0, 0, z], d * (r + 0.022) + [0, 0, z]],
            [0.0125, 0.015, 0.0125],
            'pole',
            (0.8, 0.68, 0.55),
            sides=10,
            step=0.05,
        )
    return q, R1 + 0.02


@goods('woodbucket', '竹木杂货', '地上', '箍桶匠的木桶：竹篾箍、提梁，成摞、带扁担', 4)
def _(m, i, rg):
    if i == 0:
        for x, y, R1, H in ((-0.24, 0, 0.155, 0.27), (0.14, 0.06, 0.165, 0.28), (-0.03, -0.30, 0.135, 0.22)):
            q, _ = bucket(R1, H, rg)
            m.join(q, R3(0, 0, rg.uniform(0, 360)), (x, y, 0))
    elif i == 1:
        for x in (-0.20, 0.20):
            z = 0
            for k in range(3):
                q, _ = bucket(0.17, 0.27, rg, False)
                m.join(q, R3(rg.normal(), rg.normal(), rg.uniform(0, 360)), (x, 0, z))
                z += 0.085
    elif i == 2:
        q, _ = bucket(0.16, 0.27, rg)
        m.join(q, R3(0, 0, 40), (-0.2, 0.02, 0))
        q, _ = bucket(0.16, 0.27, rg)
        m.join(q, R3(90, 0, 20) @ R3(0, 0, 12), (0.20, -0.02, 0.170))
    else:
        for s in (-1, 1):
            q, _ = bucket(0.165, 0.28, rg)
            m.join(q, R3(0, 0, 90 + rg.normal() * 15), (s * 0.34, 0, 0))
        box(m, (1.45, 0.050, 0.020), 'wood', R3(0, 0, 3), (0, 0, 0.40), (0.95, 0.8, 0.62), bev=0.008, warp=0.02, seed=4)


@goods('woodtub', '竹木杂货', '地上', '木盆：大盆套小盆、立靠', 3)
def _(m, i, rg):
    def tub(R1, H):
        q = M()
        staves(q, R1 * 0.90, R1, H, rg, 22, 0.016, W_ * rg.uniform(0.7, 1.05), 0.03)
        [hoop(q, R1 * (0.90 + 0.10 * f) + 0.004, H * f, rg, r=0.006) for f in (0.2, 0.75)]
        return q

    if i == 0:
        m.join(tub(0.34, 0.17))
        m.join(tub(0.26, 0.14), R3(2, 3, 40), (0.01, 0, 0.034))
        m.join(tub(0.19, 0.12), R3(-2, 2, 10), (0, 0.02, 0.068))
    elif i == 1:
        m.join(tub(0.30, 0.15), R3(77, 0, 8), (0.0, 0.10, 0.305))
        m.join(tub(0.24, 0.14), None, (0.10, -0.26, 0))
    else:
        [
            m.join(tub(0.27, 0.13), R3(rg.normal() * 1.5, rg.normal() * 1.5, rg.uniform(0, 360)), (0, 0, k * 0.048))
            for k in range(5)
        ]


def bask(R, h, rg, ns=26, mat_='wicker', f=0.74, p=0.0135, wr=0.0047, tint=(0.92, 0.85, 0.76)):
    q = M()
    basket(
        q,
        [(R * f, 0.004), (R * (f * 0.4 + 0.6), h * 0.30), (R * 0.96, h * 0.75), (R, h)],
        ns,
        p,
        wr,
        mat_,
        np.asarray(tint) * rg.uniform(0.8, 1.12),
        (1, 1),
        int(rg.integers(1e6)),
        rimr=0.011,
    )
    return q


@goods('woodbasket', '竹木杂货', '地上', '竹筐、柳条筐成摞', 5)
def _(m, i, rg):
    if i == 0:
        [
            m.join(
                bask(0.25, 0.27, rg),
                R3(rg.normal() * 2.5, rg.normal() * 2.5, rg.uniform(0, 360)),
                (rg.normal() * 0.01, rg.normal() * 0.01, 0.062 * k),
            )
            for k in range(5)
        ]
    elif i == 1:
        m.join(bask(0.27, 0.34, rg, 30, 'bamboo', 0.72, 0.017, 0.0062), None, (-0.30, 0.04, 0))
        m.join(bask(0.22, 0.26, rg, 26, 'bamboo', 0.72, 0.016, 0.0058), None, (0.24, 0.08, 0))
        m.join(bask(0.17, 0.17, rg), None, (0, -0.32, 0))
    elif i == 2:
        [
            m.join(
                bask(0.22, 0.20, rg), R3(rg.normal() * 2.5, rg.normal() * 2.5, rg.uniform(0, 360)), (x, 0, 0.050 * k)
            )
            for x, n in ((-0.24, 6), (0.24, 4))
            for k in range(n)
        ]
    elif i == 3:
        m.join(bask(0.24, 0.28, rg, 28, 'bamboo', 0.74, 0.016, 0.0058), R3(0, 94, -25), (0.02, 0, 0.256))
        m.join(bask(0.24, 0.28, rg, 28, 'bamboo', 0.74, 0.016, 0.0058), R3(180, 0, 0), (-0.44, 0.05, 0.28))
        m.join(bask(0.20, 0.22, rg, 26, 'bamboo', 0.74, 0.016, 0.0055), R3(180 + 4, 3, 0), (-0.44, 0.05, 0.40))
    else:
        for x in (-0.24, 0.0, 0.24):
            q = M()
            putph(q, 'wicker_basket_02' if False else 'wicker_basket_01', 9000, sc=1.05, tint=(1.2, 1.08, 0.95))
            m.join(q, R3(0, 0, 90 + rg.normal() * 5), (x * 1.15, 0, 0))


@goods('woodwinnow', '竹木杂货', '地上（靠墙斜立，墙面约在 y=+0.2）；_03 平摞', '笸箩、簸箩成摞', 3)
def _(m, i, rg):
    if i < 2:
        y = 0
        for k in range([4, 5][i]):
            R = rg.uniform(0.25, 0.31) * (1 - 0.05 * k)
            q = M()
            poluo(q, R, 0.065, rg)
            m.join(
                q,
                R3(0, 0, rg.normal() * 5) @ R3(76 + rg.normal() * 2, 0, 0) @ R3(0, 0, rg.uniform(0, 360)),
                (rg.normal() * 0.05 + (0.32 * (k % 2) if i else 0), -0.045 * k + 0.05, R * 0.985),
            )
    else:
        for k in range(7):
            q = M()
            poluo(q, 0.27, 0.065, rg)
            m.join(
                q,
                R3(rg.normal() * 2, rg.normal() * 2, rg.uniform(0, 360)),
                (rg.normal() * 0.012, rg.normal() * 0.012, 0.026 * k),
            )


@goods('woodpack', '竹木杂货', '地上', '背篓：深筐、草绳背带', 3)
def _(m, i, rg):
    for x, y, rz in [[(0, 0, 10)], [(-0.24, 0.03, -15), (0.22, -0.02, 30)], [(0, 0, -20)]][i]:
        q = M()
        R = rg.uniform(0.19, 0.22)
        h = rg.uniform(0.46, 0.54)
        basket(
            q,
            [(R * 0.60, 0.004), (R * 0.72, h * 0.25), (R * 0.92, h * 0.70), (R, h)],
            26,
            0.0165,
            0.0056,
            'bamboo',
            np.array([0.85, 0.76, 0.62]) * rg.uniform(0.8, 1.1),
            (1, 0.86),
            int(rg.integers(1e6)),
            rimr=0.012,
        )
        for s in (-1, 1):
            tube(
                q,
                spline(
                    [
                        [s * 0.07, 0.86 * R * 0.93, h * 0.80],
                        [s * 0.085, 0.86 * R + 0.07, h * 0.62],
                        [s * 0.095, 0.86 * R * 0.95 + 0.055, h * 0.36],
                        [s * 0.085, 0.80 * R * 0.80, h * 0.18],
                    ],
                    0.015,
                ),
                0.014,
                'straw',
                (0.85, 0.76, 0.6),
                sides=8,
                flat=(1.0, 0.35),
            )
        if i == 2:
            grainfill(q, 'driedginger', R * 0.74, h * 0.90, 0.07, rg, scoop=False)
        m.join(q, R3(0, 0, rz), (x, y, 0))


@goods('woodtable', '竹木杂货', '地上、柜台', '矮案：曲足案、板足案，摞放', 3)
def _(m, i, rg):
    def an(w, d, h, k):
        q = M()
        tn = W_ * rg.uniform(0.55, 0.85)
        box(
            q,
            (w, d * 0.5 - 0.001, 0.022),
            'wood',
            None,
            (0, -d / 4, h - 0.011),
            tn,
            seed=int(rg.integers(1e6)),
            warp=0.003,
        )
        box(
            q,
            (w, d * 0.5 - 0.001, 0.022),
            'wood',
            None,
            (0, d / 4, h - 0.011),
            tn * 0.93,
            seed=int(rg.integers(1e6)),
            warp=0.003,
        )
        [
            box(q, (0.018, d + 0.004, 0.038), 'wood', None, (s * (w / 2), 0, h - 0.006), tn * 0.85, seed=3)
            for s in (-1, 1)
        ]
        for s in (-1, 1):
            x = s * w * 0.40
            if k:
                [
                    tube(
                        q,
                        spline(
                            [
                                [x - s * 0.05, y, h - 0.022],
                                [x + s * 0.015, y, h * 0.66],
                                [x - s * 0.012, y, h * 0.32],
                                [x + s * 0.012, y, 0.026],
                            ],
                            0.02,
                        ),
                        [0.011, 0.010, 0.009, 0.010],
                        'wood',
                        tn * 0.9,
                        sides=8,
                        flat=(0.8, 1.2),
                    )
                    for y in np.linspace(-d * 0.38, d * 0.38, 5)
                ]
                box(q, (0.040, d * 0.92, 0.028), 'wood', None, (x + s * 0.010, 0, 0.014), tn * 0.85, seed=5)
            else:
                box(q, (0.020, d * 0.84, h - 0.022), 'wood', None, (x, 0, (h - 0.022) / 2), tn * 0.9, seed=7)
        return q

    if i == 0:
        m.join(an(0.92, 0.42, 0.29, 1))
    elif i == 1:
        m.join(an(0.86, 0.40, 0.27, 1))
        m.join(an(0.80, 0.38, 0.25, 1), R3(180, 0, 2), (0.01, 0, 0.27 + 0.25))
    else:
        m.join(an(0.80, 0.36, 0.24, 0))
        m.join(an(0.62, 0.32, 0.20, 0), R3(0, 0, 4), (-0.02, 0, 0.241))


def huchuang(rg, W=0.48, H=0.40, D=0.34):
    """Folding stool: two crossed wooden frames, woven cord seat"""
    q = M()
    tn = W_ * rg.uniform(0.6, 0.95)
    A = [(-D / 2, H), (D / 2, 0.018)]
    for k, (w, s) in enumerate(((W, 1), (W - 0.05, -1))):
        tube(
            q, [[-W / 2 - 0.02, s * -D / 2, H], [W / 2 + 0.02, s * -D / 2, H]], 0.0165, 'wood', tn, sides=10, step=0.08
        )
        tube(
            q,
            [[-w / 2 - 0.012, s * D / 2, 0.016], [w / 2 + 0.012, s * D / 2, 0.016]],
            0.016,
            'wood',
            tn * 0.9,
            sides=10,
            step=0.08,
        )
        [
            tube(
                q,
                [
                    [t * (w / 2 - 0.03), s * -D / 2, H],
                    [t * (w / 2 - 0.03), 0, H / 2],
                    [t * (w / 2 - 0.03), s * D / 2, 0.016],
                ],
                0.0125,
                'wood',
                tn * 0.95,
                sides=9,
            )
            for t in (-1, 1)
        ]
    [
        tube(q, [[t * (W / 2 - 0.062), 0, H * 0.507], [t * (W / 2 - 0.012), 0, H * 0.507]], 0.006, 'iron', sides=7)
        for t in (-1, 1)
    ]
    n = 13
    X = np.linspace(-W / 2 + 0.055, W / 2 - 0.055, n)
    for x in X:
        rope(
            q,
            spline(
                [
                    [x, -D / 2 - 0.018, H - 0.004],
                    [x, -D / 2, H + 0.019],
                    [x, -D * 0.2, H - 0.018],
                    [x, 0, H - 0.028],
                    [x, D * 0.2, H - 0.018],
                    [x, D / 2, H + 0.019],
                    [x, D / 2 + 0.018, H - 0.004],
                ],
                0.012,
            ),
            0.0052,
            'rope',
            np.array([1, 0.9, 0.75]) * rg.uniform(0.85, 1.1),
            strands=2,
            sides=7,
        )
    for j, y in enumerate(np.linspace(-D * 0.30, D * 0.30, 6)):
        zc = H - 0.028 + 0.036 * (abs(y) / (D * 0.5)) ** 2 + 0.0
        rope(
            q,
            np.array(
                [
                    [x_, y, zc + 0.0045 * (-1) ** (k_ + j)]
                    for k_, x_ in enumerate(np.linspace(X[0] - 0.012, X[-1] + 0.012, 2 * n))
                ]
            ),
            0.0042,
            'rope',
            (0.95, 0.85, 0.70),
            strands=2,
            sides=6,
        )
    return q


@goods('woodstool', '竹木杂货', '地上', '胡床（交足折凳）、条凳', 4)
def _(m, i, rg):
    if i == 0:
        m.join(huchuang(rg), R3(0, 0, 12))
    elif i == 1:
        m.join(huchuang(rg), R3(0, 0, -20), (-0.32, 0, 0))
        m.join(huchuang(rg, 0.44, 0.37), R3(0, 0, 30), (0.32, 0.05, 0))
    else:
        for k in range([1, 2][i - 2]):
            q = M()
            L_ = rg.uniform(0.95, 1.15)
            tn = W_ * rg.uniform(0.6, 0.95)
            H = 0.44
            box(
                q,
                (L_, 0.165, 0.042),
                'wood',
                None,
                (0, 0, H - 0.021),
                tn,
                bev=0.006,
                warp=0.006,
                seed=int(rg.integers(1e6)),
            )
            for s in (-1, 1):
                P = []
                for t in (-1, 1):
                    a = np.array([s * L_ * 0.36, t * 0.045, H - 0.03])
                    b = np.array([s * L_ * 0.44, t * 0.135, 0])
                    tube(
                        q,
                        [a, (a + b) / 2, b],
                        [0.021, 0.020, 0.018],
                        'wood',
                        tn * 0.9,
                        sides=4,
                        flat=(1.1, 1.1),
                        smooth=False,
                    )
                    P.append(a + (b - a) * 0.55)
                tube(q, P, 0.012, 'wood', tn * 0.85, sides=8)
            m.join(q, R3(180, 0, 3) if k else None, (0, 0.01, H * 2 + 0.001) if k else (0, 0, 0))


@goods('woodladder', '竹木杂货', '地上（斜靠墙，墙面约在 y=+0.6）', '木梯、竹梯', 3)
def _(m, i, rg):
    H = [2.5, 2.9, 2.1][i]
    mt = ['pole', 'bamboo', 'pole'][i]
    tn = W_ * [0.85, 1, 0.7][i]
    lean = 0.55
    w = 0.21
    rail = lambda s, z: np.array([s * (w - 0.035 * z / H) + 0.006 * math.sin(z * 2 + s), lean * z / H, z])
    for s in (-1, 1):
        tube(
            m,
            [rail(s, z) for z in np.linspace(0, H, 9)],
            [0.026, 0.023, 0.020],
            mt,
            tn * rg.uniform(0.85, 1.1),
            sides=11,
        )
    n = int(H / 0.29)
    for k in range(n):
        z = 0.26 + k * (H - 0.42) / (n - 1) + rg.normal() * 0.008
        a, b = rail(-1, z), rail(1, z)
        d = (b - a) / np.linalg.norm(b - a)
        tube(
            m,
            [a - d * 0.045, (a + b) / 2, b + d * 0.045],
            [0.0145, 0.016, 0.0145],
            mt,
            tn * rg.uniform(0.75, 1.1),
            sides=9,
        )
        [
            ring(g := M(), 0.030, 0, 0.0035, 'rope', (0.85, 0.75, 0.6), k, False, 2.0) or m.join(g, None, c)
            for c in ((a, b) if k % 2 == 0 else ())
        ]


@goods('woodpole', '竹木杂货', '地上（斜靠墙，墙面约在 y=+0.45）', '扁担一捆、竹竿一捆', 4)
def _(m, i, rg):
    def lean(P, ang, x, y):
        return

    if i < 2:
        for k in range([7, 5][i]):
            L_ = rg.uniform(1.45, 1.75)
            box(
                m,
                (0.046, 0.018, L_),
                'wood' if rg.random() < 0.6 else 'bamboo',
                R3(0, 0, rg.normal() * 18) @ R3(-13, rg.normal() * 1.6, 0),
                (
                    (k - [3, 2][i]) * 0.062 + rg.normal() * 0.01,
                    0.02 + L_ / 2 * math.sin(math.radians(13)) + rg.normal() * 0.012,
                    L_ / 2 * math.cos(math.radians(13)) + 0.006,
                ),
                W_ * rg.uniform(0.7, 1.15),
                bev=0.007,
                warp=0.02,
                seed=int(rg.integers(1e6)),
            )
    else:
        n = [16, 11][i - 2]
        L0 = [2.7, 3.2][i - 2]
        R = R3(-9, 0, 0)
        q = M()
        c = []
        for k in range(n):
            a = k * 2.4
            r = 0.034 * math.sqrt(k) * 1.0
            L_ = L0 * rg.uniform(0.86, 1.05)
            rr = rg.uniform(0.015, 0.022)
            nz_ = (
                np.arange(0.10 + 0.12 * rg.random(), L_ - 0.05, 0.25)
                + rg.normal(0, 0.012, len(np.arange(0.10, L_ - 0.05, 0.25)) + 2)[
                    : len(np.arange(0.10 + 0.0, L_ - 0.05, 0.25))
                ][:0].sum()
            )
            z = np.unique(
                np.r_[
                    0,
                    L_,
                    np.concatenate([[c - 0.014, c - 0.004, c, c + 0.003, c + 0.007, c + 0.018, c + 0.12] for c in nz_]),
                ]
            )
            z = z[(z >= 0) & (z <= L_)]
            dn = z[:, None] - nz_[None]
            dn = dn[np.arange(len(z)), np.abs(dn).argmin(1)]
            rad = (
                rr
                * (1 - 0.35 * z / L_)
                * (1 + 0.13 * np.exp(-((dn / 0.0045) ** 2)) - 0.05 * np.exp(-(((dn - 0.007) / 0.003) ** 2)))
            )
            sp = 1 + 0.35 * z / L_
            bx, by = rg.normal(0, 0.02, 2)
            tube(
                q,
                np.c_[r * math.cos(a) * sp + bx * (z / L_) ** 2, r * math.sin(a) * sp + by * (z / L_) ** 2, z],
                rad,
                'bamboo',
                (
                    np.array([0.80, 0.78, 0.55]) * rg.uniform(0.75, 1.15)
                    if rg.random() < 0.4
                    else np.array([1, 0.92, 0.75]) * rg.uniform(0.75, 1.1)
                ),
                sides=9,
            )
            T_ = q.P[-3][4]
            T_ *= np.repeat(
                1 - 0.62 * np.exp(-(((dn - 0.004) / 0.004) ** 2)) + 0.18 * np.exp(-(((dn - 0.016) / 0.006) ** 2)), 9
            )[:, None]
        R_ = 0.034 * math.sqrt(n - 1) * 0.93 + 0.016
        [
            ring(q, R_ * (1 + 0.35 * z / L0), z, 0.006, 'straw', (0.8, 0.72, 0.58), int(z * 10), True, 3.0)
            for z in (0.45, 1.5)
        ]
        m.join(q, R, (0, 0, 0.02))


@goods('woodfirewood', '竹木杂货', '地上', '柴捆：劈柴、枝条，草绳捆，摞放', 4)
def _(m, i, rg):
    def bundle(L_, Rb, rs, rg):
        q = M()
        n = int(0.80 * Rb * Rb / (np.mean(rs) ** 2))
        X = disk(n, Rb - 0.012, rg)
        for k in range(n):
            r = rg.uniform(*rs)
            l = L_ * rg.uniform(0.84, 1.08)
            x = np.linspace(-l / 2, l / 2, 8)
            s = int(rg.integers(9999))
            w = (
                np.stack([vnoise(np.c_[x * 2.2, 0 * x + j * 9, 0 * x + k], 1, s, 2) for j in range(2)], 1)
                * 0.028
                * (0.3 + np.abs(x / l * 2))[:, None]
            )
            sp = rg.random() < 0.5
            w = w * (0.35 if sp else 1)
            pin = 1 - 0.10 * np.exp(-(((np.abs(x) - L_ * 0.24) / 0.06) ** 2))
            tube(
                q,
                np.c_[x + rg.normal() * 0.02, X[k, 0] * pin + w[:, 0], X[k, 1] * pin + w[:, 1]],
                r * np.linspace(1.08, 0.85, 8) * (1.25 if sp else 1),
                'wood' if sp else 'bark',
                np.array([1.05, 0.86, 0.62] if sp else [1, 0.95, 0.9]) * rg.uniform(0.65, 1.2),
                sides=5 if sp else 9,
                smooth=not sp,
                flat=(1.15, 0.8) if sp else None,
            )
        for x in (-L_ * 0.24, L_ * 0.24):
            ring(g := M(), Rb * 0.95, 0, 0.0075, 'straw', (0.58, 0.52, 0.43), int(rg.integers(99)), True, 2.0)
            q.join(g, R3(0, 90, 0), (x, 0, 0))
        return q

    B = [
        [(0, 0, 0.0)],
        [(0, -0.21, 0), (0, 0.21, 0), (0, 0, 0.335)],
        [(0, 0, 0)],
        [(0, -0.16, 0), (0, 0.17, 0), (0.02, 0.0, 0.27), (-0.72, 0, 0)],
    ][i]
    Rb = [0.20, 0.19, 0.17, 0.155][i]
    rs = [(0.014, 0.026), (0.012, 0.024), (0.006, 0.011), (0.009, 0.020)][i]
    L_ = [0.72, 0.68, 0.95, 0.62][i]
    for x, y, z in B:
        m.join(bundle(L_, Rb, rs, rg), R3(0, 0, rg.normal() * 4) @ R3(rg.uniform(0, 360), 0, 0), (x, y, Rb + 0.004 + z))


@goods('woodwheel', '竹木杂货', '地上（_01、_02 靠墙斜立，墙面约在 y=+0.4；_03 平放）', '大车轮', 3)
def _(m, i, rg):
    from kit_animals_cart import wheel, RW

    if i < 2:
        for k in range([1, 2][i]):
            m.join(
                wheel(1, 11 + i * 3 + k, 18, rot=rg.uniform(0, 0.3)),
                R3(0, 0, rg.normal() * 4) @ R3(-14, 0, 0) @ R3(0, 0, -90),
                (0.10 * k + 0.0, -0.20 * k + 0.12 + 0.0, RW * math.cos(math.radians(14)) + 0.01),
            )
    else:
        m.join(wheel(1, 17, 18), R3(0, -90 + 2, 30), (0, 0, 0.215))


def luding(m, w, d, h, rg, t=(0, 0, 0), rz=0.0, tint=None, fit=True):
    """Chest with a truncated-pyramid lid: four beveled faces, copper corner fittings, lock"""
    q = M()
    tn = W_ * rg.uniform(0.42, 0.85) if tint is None else np.asarray(tint)
    hb = h * 0.68
    crate_ = []
    nb = 2
    th = 0.014
    for s in (-1, 1):
        for k in range(nb):
            z = hb * (k + 0.5) / nb
            box(
                q,
                (w, th, hb / nb - 0.0012),
                'wood',
                None,
                (0, s * (d / 2 - th / 2), z),
                tn * rg.uniform(0.9, 1.08),
                seed=int(rg.integers(1e6)),
                bev=0.0015,
            )
            box(
                q,
                (th, d - 2 * th, hb / nb - 0.0012),
                'wood',
                None,
                (s * (w / 2 - th / 2), 0, z),
                tn * rg.uniform(0.9, 1.08),
                seed=int(rg.integers(1e6)),
                bev=0.0015,
            )
    box(q, (w + 0.012, d + 0.012, 0.014), 'wood', None, (0, 0, 0.007), tn * 0.8, seed=5, bev=0.003)
    c = h * 0.13
    z0, z1, z2 = hb + 0.002, hb + h * 0.17, h
    W2, D2 = w / 2 + 0.003, d / 2 + 0.003
    q0 = [(-W2, -D2), (W2, -D2), (W2, D2), (-W2, D2)]
    q1 = [(-W2 + c, -D2 + c), (W2 - c, -D2 + c), (W2 - c, D2 - c), (-W2 + c, D2 - c)]
    L0, L1, L2 = [np.array([[*p, z] for p in a]) for a, z in ((q0, z0), (q0, z1), (q1, z2))]
    for A, B in ((L0, L1), (L1, L2)):
        for k in range(4):
            k2 = (k + 1) % 4
            V = np.array([A[k], A[k2], B[k2], B[k]])
            l = np.linalg.norm(A[k2] - A[k])
            hh = np.linalg.norm(B[k] - A[k])
            q.add(
                V,
                np.array([[0, 1, 2, 3]]),
                np.array([[0, 0], [0, l], [hh, l], [hh, 0]]) + rg.uniform(0, 2, 2),
                'wood',
                tn * rg.uniform(0.92, 1.08),
                0.5,
                False,
            )
    q.add(L2, np.array([[0, 1, 2, 3]]), L2[:, [1, 0]], 'wood', tn, 0.5, False)
    e = 0.0025
    if fit:
        for a, b in ((-1, -1), (1, -1)):
            for z, hh in ((0.05, 0.075), (hb - 0.035, 0.06)):
                box(
                    q,
                    (0.036, 0.0025, hh * 0.62),
                    'bronze',
                    None,
                    (a * (w / 2 - 0.017), b * (d / 2 + e * 0.6), z),
                    (0.7, 0.7, 0.65),
                    bev=0.001,
                )
                box(
                    q,
                    (0.0025, 0.036, hh * 0.62),
                    'bronze',
                    None,
                    (a * (w / 2 + e * 0.6), b * (d / 2 - 0.017), z),
                    (0.7, 0.7, 0.65),
                    bev=0.001,
                )
        box(q, (0.036, 0.004, 0.055), 'bronze', None, (0, -d / 2 - 0.004, hb), (0.7, 0.7, 0.64), bev=0.0015)
        tube(
            q,
            [[-0.026, -d / 2 - 0.012, hb - 0.010], [0.026, -d / 2 - 0.012, hb - 0.010]],
            0.005,
            'bronze',
            (0.8, 0.78, 0.7),
            sides=8,
        )
    m.join(q, R3(0, 0, rz), t)


@goods('woodchest', '竹木杂货', '地上（_04 架上）', '木箱：板条货箱、盝顶箱摞', 4)
def _(m, i, rg):
    if i == 0:
        crate(m, 0.62, 0.42, 0.36, rg, 3, True)
        q = M()
        crate(q, 0.52, 0.36, 0.28, rg, 3, True)
        m.join(q, R3(0, 0, 7), (0.02, 0, 0.385))
    elif i == 1:
        luding(m, 0.62, 0.40, 0.36, rg)
        luding(m, 0.42, 0.29, 0.24, rg, (0.03, 0.01, 0.361), 6)
    elif i == 2:
        luding(m, 0.52, 0.36, 0.33, rg, (-0.32, 0, 0), 4)
        q = M()
        crate(q, 0.50, 0.38, 0.40, rg, 4)
        m.join(q, None, (0.30, 0.02, 0))
        luding(m, 0.34, 0.24, 0.20, rg, (-0.30, 0, 0.331), -8, (0.40, 0.20, 0.13))
    else:
        x = -0.42
        [
            luding(m, w, 0.19 * rg.uniform(0.9, 1.1), h, rg, (xx, 0, 0), rg.normal() * 5, c)
            for xx, w, h, c in (
                (-0.38, 0.24, 0.16, None),
                (-0.10, 0.20, 0.13, (0.42, 0.19, 0.12)),
                (0.13, 0.18, 0.17, (0.20, 0.17, 0.15)),
                (0.38, 0.25, 0.15, None),
            )
        ]
        luding(m, 0.15, 0.11, 0.09, rg, (-0.38, 0, 0.161), 8, (0.36, 0.17, 0.11))


def coil(R, r, rg, turns=9, layers=2, mt='rope', tint=(1, 0.92, 0.8)):
    """Coiled rope: turns laid staggered on each other"""
    q = M()
    n = turns * layers
    a = np.linspace(0, n * 2 * np.pi, n * 40)
    k = a / (2 * np.pi)
    lay = np.floor(k / turns)
    f = k % turns
    f = np.where(lay % 2 == 0, f, turns - f)
    s = int(rg.integers(1e6))
    ns = lambda j: vnoise(np.c_[a * 0.45, 0 * a + j * 7, 0 * a], 1, s, 2)
    R_ = R - lay * r * 1.9 - 0 * f + ns(1) * r * 1.6
    z = r + f * r * 1.80 + ns(2) * r * 0.9
    rope(
        q,
        np.stack([R_ * np.cos(a), R_ * np.sin(a), np.maximum(z, r)], 1),
        r,
        mt,
        np.asarray(tint) * rg.uniform(0.8, 1.12),
        strands=3,
        pitch=8,
        sides=9,
        step=r * 0.9,
    )
    return q


@goods('woodrope', '竹木杂货', '地上、柜台（_03 挂着，挂点 z=0）', '麻绳、草绳盘', 4)
def _(m, i, rg):
    if i == 0:
        m.join(coil(0.20, 0.0125, rg, 7, 3))
        m.join(coil(0.16, 0.009, rg, 8, 3), R3(3, 2, 0), (0.42, 0.03, 0))
        m.join(coil(0.15, 0.009, rg, 6, 2), R3(2, -3, 0), (0.41, 0.02, 0.135))
    elif i == 1:
        [
            m.join(
                coil(0.17, 0.010, rg, 5, 3, ['rope', 'straw'][k % 2], (1, 0.9, 0.76)),
                R3(rg.normal() * 3, rg.normal() * 3, rg.uniform(0, 360)),
                (rg.normal() * 0.012, rg.normal() * 0.012, 0.095 * k),
            )
            for k in range(4)
        ]
    elif i == 2:
        W = 0.95
        pegbar(m, W, rg, r=0.016)
        x = -W / 2 + 0.11
        while x < W / 2 - 0.08:
            q = M()
            n = int(rg.integers(7, 11))
            L_ = rg.uniform(0.26, 0.36)
            r = rg.uniform(0.006, 0.010)
            a = np.linspace(0, n * 2 * np.pi, n * 36)
            s = int(rg.integers(1e6))
            ns = lambda j: vnoise(np.c_[a * 0.16, 0 * a + j * 7, 0 * a], 1, s, 2)
            k = a / (2 * np.pi)
            wx = 0.078 * (1 + 0.9 * ns(3))
            X = wx * np.sin(a) * (1 - 0.55 * np.clip(np.cos(a), 0, 1))
            Z = -L_ / 2 + 0.0 + np.cos(a) * (L_ / 2 * (1 + 0.26 * ns(1)))
            Y = (k / n - 0.5) * 0.045 + 0.045 * ns(2)
            rope(
                q,
                np.stack([X, Y, Z + 0.0], 1),
                r,
                ['rope', 'straw'][int(rg.random() < 0.35)],
                np.array([1, 0.92, 0.78]) * rg.uniform(0.75, 1.1),
                strands=3,
                pitch=8,
                sides=9,
                step=r * 0.9,
            )
            rope(
                m,
                spline(
                    [
                        [x, 0.018, -0.015],
                        [x, 0, 0.006],
                        [x, -0.018, -0.015],
                        [x, -0.010, -0.055],
                        [x, 0.010, -0.055],
                        [x, 0.018, -0.015],
                    ],
                    0.01,
                ),
                0.003,
                'rope',
                (0.8, 0.7, 0.55),
            )
            m.join(q, R3(0, 0, rg.normal() * 12), (x, 0, -0.040))
            x += rg.uniform(0.17, 0.21)
    else:
        m.join(coil(0.24, 0.018, rg, 5, 3, 'rope', (0.85, 0.76, 0.62)))


def matroll(L_, Ro, rg, mt='mat', tint=(0.85, 0.76, 0.62), n=170):
    q = M()
    turns = rg.uniform(5, 8)
    a = np.linspace(0, turns * 2 * np.pi, n)
    p = (Ro - 0.022) / turns
    r = 0.022 + p * a / (2 * np.pi) + 0.0015 * np.sin(a * 2.3)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(r * np.cos(a)), np.diff(r * np.sin(a))))]
    x = np.linspace(-L_ / 2, L_ / 2, 14)
    X = np.outer(np.ones(n), x) + 0.006 * np.outer(np.sin(a * 0.8), np.ones(14))
    V = np.stack([X, np.outer(r * np.cos(a), np.ones(14)), np.outer(r * np.sin(a), np.ones(14)) * 0.94], -1).reshape(
        -1, 3
    )
    uv = np.stack([np.outer(np.ones(n), x), np.outer(s, np.ones(14))], -1).reshape(-1, 2)
    F = gridf(n, 14)[0]
    q.add(V, F[:, ::-1], uv, mt, tint)
    rd = np.outer(np.ones(1), [0, 0, 0])
    W = V * [1, 1, 1]
    c = np.repeat(np.stack([0 * a, np.cos(a), np.sin(a) * 0.94], 1), 14, 0)
    q.add(V - c * 0.0022, F, uv, mt, np.asarray(tint) * 0.75)
    for x_ in (-L_ * 0.30, L_ * 0.30):
        ring(g := M(), Ro * 0.99, 0, 0.004, 'straw', (0.8, 0.72, 0.58), int(rg.integers(99)), True, 2.0)
        q.join(g, R3(0, 90, 0), (x_, 0, 0))
    return q


@goods('woodmat', '竹木杂货', '地上（_02 靠墙立着，墙面约在 y=+0.2）', '席卷：竹席、苇席成卷', 3)
def _(m, i, rg):
    if i == 1:
        for k in range(6):
            L_ = rg.uniform(1.1, 1.7)
            m.join(
                matroll(
                    L_,
                    rg.uniform(0.05, 0.075),
                    rg,
                    ['mat', 'mat_fine'][int(rg.random() < 0.4)],
                    np.array([0.85, 0.76, 0.62]) * rg.uniform(0.7, 1.15),
                ),
                R3(0, 0, rg.normal() * 20) @ R3(-7 + rg.normal() * 1.5, rg.normal() * 2, 0) @ R3(0, 90, 0),
                ((k - 2.5) * 0.145, 0.05 + rg.normal() * 0.02, L_ / 2 * 0.992),
            )
    else:
        rows = [[4, 3, 2], [3, 2]][i // 2]
        Ro = 0.068
        [
            m.join(
                matroll(
                    [1.35, 1.05][i // 2] * rg.uniform(0.95, 1.04),
                    Ro * rg.uniform(0.92, 1.02),
                    rg,
                    ['mat', 'mat_fine'][int(rg.random() < 0.35)],
                    np.array([0.85, 0.76, 0.62]) * rg.uniform(0.7, 1.15),
                ),
                R3(0, 0, rg.normal() * 1.5) @ R3(rg.uniform(0, 360), 0, 0),
                (rg.normal() * 0.02, (k - (n - 1) / 2) * 2 * Ro * 1.02, Ro + j * Ro * 1.72),
            )
            for j, n in enumerate(rows)
            for k in range(n)
        ]


@goods('woodbroom', '竹木杂货', '地上（靠墙立着，墙面约在 y=+0.35）', '扫帚、竹帚', 2)
def _(m, i, rg):
    for k in range([4, 3][i]):
        q = M()
        L_ = rg.uniform(0.85, 1.15)
        tube(
            q,
            [[0, 0, 0.38], [0.003, 0, 0.38 + L_ * 0.5], [0, 0, 0.38 + L_]],
            [0.013, 0.012, 0.011],
            'bamboo',
            (0.95, 0.88, 0.7),
            sides=9,
            step=0.06,
        )
        n = 150
        a = rg.uniform(0, 6.28, n)
        s = np.sqrt(rg.random(n))
        for j in range(n):
            d = np.array([math.cos(a[j]), math.sin(a[j]) * 0.55, 0])
            l = rg.uniform(0.85, 1.1)
            tube(
                q,
                spline(
                    [
                        [*(d[:2] * 0.020 * s[j]), 0.50],
                        [*(d[:2] * 0.032 * s[j]), 0.36],
                        [*(d[:2] * 0.085 * s[j]), 0.20],
                        [*(d[:2] * (0.13 + 0.03 * rg.normal()) * s[j]), 0.42 - 0.42 * l + 0.004 + 0.03 * rg.random()],
                    ],
                    0.07,
                ),
                [0.0020, 0.0018, 0.0010],
                'straw' if i == 0 else 'bamboo',
                np.array([0.75, 0.62, 0.44]) * rg.uniform(0.6, 1.2),
                sides=4,
                caps=False,
            )
        [ring(q, r_, z, 0.004, 'rope', (0.8, 0.7, 0.55), k, False, 4.0) for z, r_ in ((0.44, 0.026), (0.33, 0.036))]
        m.join(q, R3(0, 0, rg.normal() * 25) @ R3(-13, rg.normal() * 3, 0), ((k - 1.5) * 0.24, 0.02, 0.004))


@goods('woodsmall', '竹木杂货', '架上', '木碗、木勺、梳篦、葫芦瓢、小漆盒成排', 5)
def _(m, i, rg):
    def bowls(x, D, n):
        z = 0
        for k in range(n):
            m.join(
                wan(D, D * 0.36, 'round', 'wood', rg, 48),
                R3(rg.normal() * 2, rg.normal() * 2, rg.uniform(0, 360)),
                (x, rg.normal() * 0.006, z),
                tint=np.array([0.85, 0.68, 0.52]) * rg.uniform(0.8, 1.1),
            )
            z += D * 0.115

    def jarof(x, k):
        q, r, pf = guan(
            0.16, 0.065, ['clay', 'glaze_brown'][k % 2], rg, 40, 0.008, rn=0.8, hn=0.08, rl=0.86, zs=0.55, depth=0.9
        )
        [
            putph(
                q,
                'wooden_spoon',
                700,
                R=R3(0, 0, b) @ R3(rg.uniform(5, 14), 0, 0) @ ax,
                t=(0.018 * math.sin(math.radians(b)), -0.018 * math.cos(math.radians(b)), 0.012 - lo * 0.85),
                sc=rg.uniform(0.75, 0.95),
                tint=(1.1, 0.95, 0.78),
            )
            for b in rg.uniform(0, 360, 7)
        ]
        m.join(q, None, (x, 0, 0))

    sp = np.concatenate([v[0] for v in ph('wooden_spoon', 700).values()])
    la = int(np.argmax(np.ptp(sp, axis=0)))
    ax = {0: R3(0, -90, 0), 1: R3(90, 0, 0), 2: np.eye(3)}[la]
    b0 = sp @ ax.T
    flip = (
        np.ptp(b0[b0[:, 2] > np.percentile(b0[:, 2], 80)][:, :2], axis=0).max()
        < np.ptp(b0[b0[:, 2] < np.percentile(b0[:, 2], 20)][:, :2], axis=0).max()
    )
    ax = R3(180, 0, 0) @ ax if flip else ax
    lo = (sp @ ax.T)[:, 2].min()

    def box_(x, D, h, c):
        q = M()
        lathe(
            q,
            [
                (0, 0),
                (D / 2 - 0.002, 0),
                (D / 2, 0.003),
                (D / 2, h * 0.62),
                (D / 2 + 0.0015, h * 0.625),
                (D / 2 + 0.0015, h - 0.006),
                (D / 2 - 0.006, h),
                (0.001, h + 0.001),
            ],
            56,
            'lacquer',
            c,
            ridge=0,
            wob=0.003,
            res=0.006,
        )
        m.join(q, None, (x, 0, 0))

    def comb(x, y, rz):
        q = M()
        w = 0.085
        u = np.linspace(-1, 1, 24)
        A = np.c_[u * w / 2, 0.052 * np.sqrt(np.maximum(1 - (u * 0.86) ** 2, 0))]
        B = np.c_[u * w / 2, 0 * u + 0.018 * (1 - 0 * u)]
        V = np.vstack([np.c_[A, 0 * u + 0.006], np.c_[B, 0 * u + 0.006]])
        F = gridf(2, 24)[0]
        q.add(V, F[:, ::-1], None, 'wood', (0.75, 0.55, 0.38))
        q.add(V * [1, 1, 0], F, None, 'wood', (0.6, 0.45, 0.3))
        E = np.vstack([np.c_[A, 0 * u], np.c_[A, 0 * u + 0.006]])
        q.add(E, F[:, ::-1], None, 'wood', (0.75, 0.55, 0.38))
        [
            tube(q, [[xx, 0.019, 0.003], [xx, -0.028, 0.003]], [0.0013, 0.0008], 'wood', (0.75, 0.55, 0.38), sides=4)
            for xx in np.linspace(-w / 2 + 0.003, w / 2 - 0.003, 22)
        ]
        m.join(q, R3(0, 0, rz), (x, y, 0.001))

    if i == 0:
        [
            bowls(x, D, n)
            for x, D, n in ((-0.42, 0.16, 6), (-0.22, 0.17, 8), (0, 0.15, 5), (0.20, 0.18, 7), (0.42, 0.15, 6))
        ]
    elif i == 1:
        bowls(-0.36, 0.17, 7)
        jarof(-0.16, 0)
        jarof(0.02, 1)
        bowls(0.21, 0.15, 5)
        bowls(0.39, 0.16, 8)
    elif i == 2:
        [
            box_(x, D, h, c)
            for x, D, h, c in (
                (-0.40, 0.17, 0.09, (0.115, 0.022, 0.014)),
                (-0.21, 0.13, 0.07, (0.016, 0.011, 0.009)),
                (-0.03, 0.18, 0.10, (0.016, 0.011, 0.009)),
                (0.17, 0.14, 0.08, (0.115, 0.022, 0.014)),
                (0.37, 0.19, 0.095, (0.05, 0.022, 0.013)),
            )
        ]
        box_(-0.03 + 0.0, 0.0001 + 0.12, 0.0, (0.1, 0.02, 0.01)) if False else None
    elif i == 3:
        [gourd(m, ((k - 2) * 0.20, 0, 1.65 * g_), rg, g_) for k in range(5) for g_ in [rg.uniform(0.055, 0.075)]]
    else:
        tray(m, 0.74, 0.27, rg)
        q = M()
        m_ = m
        for k in range(14):
            comb((k % 7 - 3) * 0.100, 0.045 - (k // 7) * 0.115, rg.normal() * 6)

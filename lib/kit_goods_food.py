"""Food shop: flatbreads, steamed buns, ovens, fruit, hanging meat, scallions and garlic"""

import math
import numpy as np
from kit_goods_lib import *
from kit_goods_pot import guan, wan, tray, crate, stack
from kit_goods_spice import packet


def bing(m, D, rg, t=(0, 0, 0), R=None, thick=0.030, stamp=True):
    """Flatbread: thick rim, thin center, stamped holes in the middle, sprinkled sesame, oven scorch marks"""
    n = 30
    k = 72
    r = np.maximum(np.sin(np.linspace(0, 1, n) ** 0.9 * np.pi / 2), 0.002)[:, None]
    a = np.arange(k) / k * 2 * np.pi
    s = int(rg.integers(1e6))
    P = np.stack([(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel(), 0 * (r * a).ravel()], 1)
    w = vnoise(P, 2.2, s, 4).reshape(n, k)
    w2 = vnoise(P, 7, s + 1, 3).reshape(n, k)
    out = (
        1
        + 0.035 * np.sin(a * 2 + s)
        + 0.02 * np.sin(a * 3 + s * 2)
        + 0.015 * vnoise(np.stack([np.cos(a), np.sin(a), 0 * a], 1), 3, s, 2)
    )
    rim = np.exp(-(((r - 0.83) / 0.15) ** 2))
    eg = np.sqrt(np.clip(1 - (np.maximum(r - 0.80, 0) / 0.2) ** 2.4, 0, 1))
    puff = 1 + 0.30 * vnoise(np.stack([np.cos(a), np.sin(a), 0 * a], 1), 1.7, s + 9, 2)[None]
    top = thick * 0.36 + thick * ((0.10 + 0.54 * rim) * puff + 0.13 * w + 0.08 * w2) * eg
    if stamp:
        q = sm(0.70 - r, 0, 0.05)
        ph = np.cos(a * 8 + s) * np.cos(r * 30)
        top = top - 0.0035 * q * np.maximum(ph, 0) ** 2 - 0.003 * np.exp(-(((r - 0.42) / 0.03) ** 2))
    X = np.stack([r * np.cos(a) * out * D / 2, r * np.sin(a) * out * D / 2, top], -1)
    B = X.copy()
    B[:, :, 2] = 0.001 + (thick * 0.36 - 0.001) * (
        1 - np.sqrt(np.clip(1 - (np.maximum(r - 0.84, 0) / 0.16) ** 2.2, 0, 1))
    ) * np.ones(k)
    warp = 0.012 * (P[:, 0] * math.cos(s) + 0) ** 2 + 0.006 * w.ravel() * 0
    q = M()
    F, _, _ = gridf(n, k, True)
    br = np.clip(
        0.42 * rim * (1 + 1.2 * w)
        + 0.40 * np.clip(w, 0, 1)
        + 0.6 * sm(w2, 0.18, 0.5) * (0.35 + rim)
        - 0.25 * sm(r, 0.93, 1),
        0,
        1,
    ).reshape(-1, 1)
    c0, c1 = np.array([1.02, 1.06, 1.12]), np.array([0.52, 0.38, 0.30])
    tc = c0 * (1 - br) + c1 * br
    v = rg.uniform(0.82, 1.08)
    q.add(X.reshape(-1, 3) + np.c_[0 * warp, 0 * warp, warp], F, None, 'bread', tc * v, None)
    q.add(
        B.reshape(-1, 3) + np.c_[0 * warp, 0 * warp, warp], F[:, ::-1], None, 'bread', np.array([0.62, 0.48, 0.36]) * v
    )
    ns = 110
    Q = disk(ns, D / 2 * 0.8, rg)
    i = np.clip((np.hypot(*Q.T) / (D / 2) * (n - 1)).astype(int), 0, n - 1)
    j = ((np.arctan2(Q[:, 1], Q[:, 0]) % (2 * np.pi)) / (2 * np.pi) * k).astype(int) % k
    z = X[i, j, 2] + warp.reshape(n, k)[i, j]
    scatter(
        q,
        base('seed'),
        np.c_[Q, z + 0.0004],
        rots(ns, rg, 0.15),
        rg.uniform(0.0036, 0.0048, ns),
        'grain',
        (0.56, 0.47, 0.33),
        rg,
    )
    m.join(q, (R3(0, 0, rg.uniform(0, 360)) if R is None else np.asarray(R)), t)


def bingstack(m, x, y, z, n, D, rg):
    for k in range(n):
        bing(
            m,
            D * rg.uniform(0.95, 1.05),
            rg,
            (x + rg.normal() * 0.007, y + rg.normal() * 0.007, z),
            R3(rg.normal() * 1.8, rg.normal() * 1.8, rg.uniform(0, 360)),
        )
        z += 0.0235 * rg.uniform(0.95, 1.15)
    return z


@goods('foodbing', '食店', '柜台、架上（_03 平码架上）', '胡饼成摞：笸箩、木板、平码', 4)
def _(m, i, rg):
    if i == 0:
        poluo(m, 0.27, 0.065, rg)
        [bingstack(m, x, y, 0.012, n, 0.22, rg) for x, y, n in ((-0.11, 0.05, 6), (0.12, 0.06, 5), (0.0, -0.13, 3))]
        bing(m, 0.22, rg, (0.03, 0.03, 0.165), R3(9, -7, 20))
    elif i == 1:
        box(m, (0.78, 0.40, 0.026), 'wood', None, (0, 0, 0.013), (0.95, 0.85, 0.75), bev=0.004, seed=3)
        [bingstack(m, x, y, 0.026, n, 0.23, rg) for x, y, n in ((-0.25, 0.0, 7), (0.0, 0.03, 9), (0.25, -0.01, 5))]
    elif i == 2:
        [
            bingstack(m, x, rg.normal() * 0.01, 0, n, 0.205, rg)
            for x, n in ((-0.42, 8), (-0.20, 6), (0.02, 9), (0.23, 4), (0.44, 7))
        ]
    else:
        poluo(m, 0.25, 0.07, rg)
        a0 = rg.uniform(0, 6)
        for k in range(9):
            a = a0 + k * 0.70
            bing(
                m,
                0.20,
                rg,
                (0.135 * math.cos(a), 0.135 * math.sin(a), 0.030 + 0.010 * k * 0.6),
                R3(0, 0, math.degrees(a)) @ R3(0, -16 + rg.normal() * 4, 0) @ R3(0, 0, rg.uniform(0, 360)),
            )
        for k in range(3):
            bing(
                m,
                0.20,
                rg,
                (rg.normal() * 0.03, rg.normal() * 0.03, 0.105 + 0.022 * k),
                R3(rg.normal() * 7, rg.normal() * 7, 0),
            )


def dome(m, prof, mat_, tintf, rg, n=120, amp=0.014, res=0.016, sq=None):
    """Mud-daubed oven body: surface of revolution + hand-smeared unevenness"""
    P = spline(np.c_[np.asarray(prof, float), np.zeros(len(prof))], res)[:, :2]
    a = np.arange(n) / n * 2 * np.pi
    V = np.stack([P[:, :1] * np.cos(a), P[:, :1] * np.sin(a), P[:, 1:] * np.ones(n)], -1).reshape(-1, 3)
    s = int(rg.integers(1e6))
    if sq:
        e = (np.abs(np.cos(a)) ** sq[1] + np.abs(np.sin(a)) ** sq[1]) ** (-1 / sq[1])
        kk = (
            sm(np.hypot(V[:, 0], V[:, 1]), sq[0], sq[0] + 0.10)
            * np.tile(np.arange(len(P)) <= np.argmax(P[:, 1]) + 0, (n, 1)).T.ravel()
        )
        V[:, :2] *= (1 + (np.tile(e, len(P)) - 1) * kk)[:, None]
    w = amp * vnoise(V, 3.2, s, 3) + amp * 0.4 * vnoise(V, 12, s + 1, 3)
    r = np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-6)
    V[:, :2] *= (1 + w / np.maximum(r, 0.1))[:, None]
    V[:, 2] += w * 0.5 * (V[:, 2] > 0.03)
    F, _, _ = gridf(len(P), n, True)
    m.add(V, F, None, mat_, tintf(V))
    return P


def firemouth(m, yf, w, h, z0=0.02):
    """Stoke hole: dark opening face + a mud lip around it. yf(x)=y of the oven front"""
    n = 20
    U, T = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, 14), indexing='ij')
    X = U * w * 0.88
    Z = z0 + T * h * 0.9 * np.sqrt(np.maximum(1 - (U * 0.92) ** 2, 0))
    m.add(np.stack([X, yf(X) - 0.010, Z], -1).reshape(-1, 3), gridf(n, 14)[0], None, 'soot', (1, 1, 1))
    b = np.linspace(0, np.pi, 18)
    x = w * np.cos(b)
    tube(m, np.stack([x, yf(x) - 0.004, z0 + h * np.sin(b)], 1), 0.020, 'mud', (0.50, 0.44, 0.38), sides=10)


def logs(m, n, rg, y0=-0.40, x=0.0, L=(0.35, 0.60), sp=0.09):
    """Firewood stuffed into the stoke hole: split logs and twigs"""
    for k in range(n):
        l = rg.uniform(*L)
        a = rg.normal() * 0.20
        r = rg.uniform(0.010, 0.021)
        x0 = x + rg.uniform(-1, 1) * sp
        t = np.linspace(0, 1, 7)[:, None]
        d = np.array([math.sin(a), -math.cos(a), 0])
        P = np.array([x0, y0, 0.03 + r + rg.random() * 0.05]) + d * l * t
        P[:, 2] = P[:, 2] * (1 - t[:, 0]) + t[:, 0] * (r + 0.002 + 0.012 * rg.random())
        P += np.stack(
            [vnoise(np.c_[t * 2.2, 0 * t, 0 * t + k], 1, int(rg.integers(999)) + j, 2) for j in range(3)], 1
        ) * [0.022, 0.01, 0.004]
        tube(m, P, [r * 0.9, r, r * 0.95, r * 0.8], 'bark', np.array([1, 0.96, 0.9]) * rg.uniform(0.7, 1.2), sides=9)


@goods('foodoven', '食店', '地上', '烤胡饼的馕坑：泥炉（_01）、方土台（_02）、炭火、炉壁贴饼，旁边码着出炉的饼', 2)
def _(m, i, rg):
    H, Ro, Rm = [(0.82, 0.56, 0.215), (0.70, 0.50, 0.20)][i]
    S = None if i == 0 else (0.33, 9)
    if i == 0:
        prof = [
            (Ro * 1.06, 0),
            (Ro * 1.03, 0.08),
            (Ro * 0.99, H * 0.35),
            (Ro * 0.93, H * 0.68),
            (Ro * 0.80, H * 0.90),
            (Ro * 0.62, H * 0.985),
            (Rm + 0.055, H * 1.02),
            (Rm + 0.012, H * 1.015),
        ]
    else:
        prof = [
            (Ro * 1.04, 0),
            (Ro * 1.02, 0.07),
            (Ro * 1.0, H * 0.4),
            (Ro * 0.985, H * 0.90),
            (Ro * 0.96, H * 0.975),
            (Ro * 0.90, H),
            (Ro * 0.70, H),
            (Rm + 0.10, H + 0.004),
            (Rm + 0.055, H + 0.022),
            (Rm + 0.012, H + 0.024),
        ]
    prof += [
        (Rm - 0.006, H * 0.97),
        (Rm + 0.02, H * 0.88),
        (Rm + 0.10, H * 0.62),
        (Rm + 0.13, H * 0.35),
        (Rm + 0.10, H * 0.14),
    ]

    def ti(V):
        r = np.hypot(V[:, 0], V[:, 1])
        so = np.exp(-((np.abs(r - Rm) / 0.10) ** 2)) * sm(V[:, 2], H * 0.8, H * 1.0) * (1.0 + 0.5 * vnoise(V, 6, 3, 3))
        ins = (V[:, 2] < H * 0.99) & (r < Rm + 0.14) & (r < Ro * 0.72)
        c = np.ones((len(V), 3)) * (1 - 0.40 * np.exp(-V[:, 2] / 0.12))[:, None]
        k = np.clip(so * 0.85, 0, 0.85)[:, None]
        c = c * (1 - k) + np.array([0.10, 0.085, 0.075]) * k
        c[ins] = c[ins] * [0.30, 0.24, 0.20]
        w = np.clip(vnoise(V * [1, 1, 0.5], 3.4, 8, 4) * 1.4, 0, 0.5)[:, None]
        c = c * (1 - w * 0.6)
        yy = np.exp(-((V[:, 0] / 0.15) ** 2 + ((V[:, 2] - 0.27) / 0.14) ** 2)) * (V[:, 1] < 0)
        c = c * (1 - 0.70 * yy[:, None])
        return c * np.array([1.0, 0.93, 0.85])

    dome(m, prof, 'mud', ti, rg, n=180 if S is None else 240, sq=S, res=0.011)
    a = np.arange(48) / 48 * 2 * np.pi
    r = np.linspace(0, 1, 12)[:, None]
    P = np.stack(
        [((Rm + 0.11) * r * np.cos(a)).ravel(), ((Rm + 0.11) * r * np.sin(a)).ravel(), (0 * r * a + H * 0.16).ravel()],
        1,
    )
    P[:, 2] += 0.03 * vnoise(P, 9, 5, 3)
    F, _, _ = gridf(12, 48, True)
    m.add(P, F, None, 'ash', (1, 1, 1))
    n = 150
    Q = disk(n, Rm + 0.08, rg)
    scatter(
        m,
        base('lump'),
        np.c_[Q, np.full(n, H * 0.16 + 0.02)],
        rots(n, rg),
        rg.uniform(0.03, 0.065, n),
        'ember',
        (1, 1, 1),
        rg,
        0.5,
    )
    for k in range(7):  # Stuck to the oven wall
        a_ = k * 0.9 + 0.3
        z = H * (0.70 if k % 2 else 0.56)
        r_ = np.interp(z, [H * 0.35, H * 0.62, H * 0.88], [Rm + 0.13, Rm + 0.10, Rm + 0.02]) - 0.012
        bing(
            m,
            0.19,
            rg,
            (r_ * math.cos(a_), r_ * math.sin(a_), z),
            R3(0, 0, math.degrees(a_)) @ R3(0, -90 + 8, 0) @ R3(0, 0, rg.uniform(0, 360)),
        )
    yf = (
        (lambda x: -np.sqrt(np.maximum((Ro * 1.035) ** 2 - np.asarray(x) ** 2, 0)) - 0.004)
        if i == 0
        else (lambda x: np.asarray(x) * 0 - Ro * 1.03)
    )
    firemouth(m, yf, 0.12, 0.19)
    logs(m, 4, rg, -Ro * 0.98)
    if i == 0:  # A tray of flatbreads on a low stump beside the oven; iron hook leaning
        q = M()
        (
            blob(
                q,
                (0.40, 0.38, 0.62),
                'pole',
                5,
                0.05,
                2.4,
                18,
                (0.75, 0.66, 0.56),
                (0, 0, 0),
                shape=lambda U: np.minimum(
                    1 / np.maximum(np.abs(U[:, 2]), 0.45) * 0.45 * 1.0, 1 / np.maximum(np.hypot(U[:, 0], U[:, 1]), 0.75)
                ),
            )
            if False
            else tube(
                q,
                [[0, 0, 0.0], [0.004, 0, 0.12], [0, 0.004, 0.26], [0.002, 0, 0.36]],
                [0.20, 0.185, 0.18, 0.182],
                'pole',
                (0.72, 0.63, 0.54),
                sides=28,
            )
        )
        w = M()
        poluo(w, 0.25, 0.06, rg)
        [bingstack(w, x, y, 0.012, n_, 0.21, rg) for x, y, n_ in ((-0.10, 0.04, 5), (0.11, 0.05, 4), (0.0, -0.12, 3))]
        q.join(w, None, (0, 0, 0.362))
        m.join(q, None, (Ro + 0.33, -0.10, 0))
        tube(
            m,
            [[-Ro * 1.12, -0.10, 0.0], [-Ro * 0.985, -0.085, H * 0.55], [-Ro * 0.80, -0.07, H * 1.12]],
            [0.007, 0.007, 0.008],
            'iron',
            (1, 1, 1),
            sides=8,
            step=0.06,
        )
    else:
        [
            bingstack(m, x, y, H + 0.004, n_, 0.21, rg)
            for x, y, n_ in ((-0.40, -0.36, 8), (-0.42, -0.13, 5), (-0.17, -0.42, 6), (0.42, 0.40, 7))
        ]
        tube(
            m,
            [[0.52, -0.45, H + 0.012], [0.20, -0.40, H + 0.030], [-0.02, -0.36, H + 0.034]],
            [0.007, 0.007, 0.006],
            'iron',
            (1, 1, 1),
            sides=8,
            step=0.06,
        )
        b = wan(0.17, 0.075, 'round', 'clay_coarse', rg, 48)
        m.join(b, None, (0.36, -0.33, H))


def steamer(m, x, y, z, R, rg, n, lid=True):
    """Bamboo steamer: bamboo strip walls, hoops, slatted bottom"""
    h = R * 0.46
    for k in range(n + (1 if lid else 0)):
        q = M()
        L_ = k == n
        hh = h * (0.55 if L_ else 1)
        v = rg.uniform(0.78, 1.05)
        a = np.arange(73) / 72 * 2 * np.pi
        ns = 9
        for r_, sg in ((R, 1), (R - 0.010, -1)):
            V = np.stack([np.stack([r_ * np.cos(a), r_ * np.sin(a), np.full(73, zz)], 1) for zz in (0, hh)]).reshape(
                -1, 3
            )
            F, ii, jj = gridf(2, 73)
            uv = np.stack(
                [
                    np.stack([ii * hh, a[jj] * R], -1),
                    np.stack([ii * hh, a[jj + 1] * R], -1),
                    np.stack([(ii + 1) * hh, a[jj + 1] * R], -1),
                    np.stack([(ii + 1) * hh, a[jj] * R], -1),
                ],
                1,
            )
            q.add(V, F if sg > 0 else F[:, ::-1], uv, 'bamboo', np.array([0.80, 0.70, 0.56]) * v)
        for zz, w in ((hh - 0.010, 0.014), (0.010, 0.014)):
            tube(
                q,
                np.stack([(R + 0.003) * np.cos(a), (R + 0.003) * np.sin(a), 0 * a + zz], 1),
                w * 0.6,
                'bamboo',
                np.array([0.70, 0.60, 0.46]) * v,
                sides=8,
                caps=False,
                flat=(0.35, 1.0),
            )
        tube(
            q,
            np.stack([(R - 0.005) * np.cos(a), (R - 0.005) * np.sin(a), 0 * a + hh], 1),
            0.0055,
            'bamboo',
            np.array([0.72, 0.62, 0.48]) * v,
            sides=6,
            caps=False,
        )
        for j in range(3):
            b = rg.uniform(0, 6.28)
            rope(
                q,
                np.array(
                    [
                        [(R + 0.012) * math.cos(b), (R + 0.012) * math.sin(b), 0.0],
                        [(R + 0.012) * math.cos(b), (R + 0.012) * math.sin(b), hh],
                    ]
                ),
                0.002,
                'rope',
                (0.8, 0.7, 0.55),
            )
        if L_:  # Steamer lid: slightly domed woven top
            r = np.linspace(0, 1, 16)[:, None]
            V = np.stack(
                [
                    ((R - 0.004) * r * np.cos(a[:-1])).ravel(),
                    ((R - 0.004) * r * np.sin(a[:-1])).ravel(),
                    (hh + 0.026 * (1 - r**2) * np.ones(72)).ravel(),
                ],
                1,
            )
            q.add(V, gridf(16, 72, True)[0], V[:, :2], 'mat', np.array([0.85, 0.76, 0.62]) * v)
            tube(
                q,
                spline(
                    [[-0.03, 0, hh + 0.022], [-0.022, 0, hh + 0.045], [0.022, 0, hh + 0.045], [0.03, 0, hh + 0.022]],
                    0.01,
                ),
                0.005,
                'bamboo',
                (0.7, 0.6, 0.45),
                sides=8,
            )
        else:
            for j in range(int(2 * R / 0.022)):
                xx = -R + 0.014 + j * 0.022
                l = math.sqrt(max((R - 0.012) ** 2 - xx * xx, 0))
                tube(
                    q,
                    [[xx, -l, 0.012], [xx, l, 0.012]],
                    0.006,
                    'bamboo',
                    (0.6, 0.5, 0.38),
                    sides=5,
                    flat=(1.4, 0.5),
                    caps=False,
                )
        m.join(
            q,
            R3(rg.normal() * 0.5, rg.normal() * 0.5, rg.uniform(0, 360)),
            (x + rg.normal() * 0.004, y + rg.normal() * 0.004, z),
        )
        z += hh + 0.002
    return z


def mantou(m, D, rg, t):
    s = int(rg.integers(1e6))
    blob(
        m,
        (D, D * rg.uniform(0.94, 1.05), D * 0.78),
        'dough',
        s,
        0.035,
        1.8,
        16,
        (1, 1, 1),
        (t[0], t[1], t[2] + D * 0.30),
        R3(0, 0, rg.uniform(0, 360)),
        shape=lambda U: np.where(U[:, 2] < -0.45, 0.45 / np.maximum(-U[:, 2], 0.45), 1.0),
    )


@goods('foodsteam', '食店', '地上（_01 带灶）、柜台', '蒸笼成摞，蒸饼', 3)
def _(m, i, rg):
    if i == 0:
        H, Ro = 0.62, 0.42
        dome(
            m,
            [
                (Ro * 1.05, 0),
                (Ro * 1.02, 0.10),
                (Ro * 0.99, H * 0.5),
                (Ro * 0.96, H * 0.9),
                (Ro * 0.90, H),
                (Ro * 0.62, H + 0.004),
                (Ro * 0.55, H - 0.03),
            ],
            'mud',
            lambda V: np.ones((len(V), 3))
            * (1 - 0.40 * np.exp(-V[:, 2] / 0.12) - 0.35 * np.clip(vnoise(V, 2.6, 4, 4), 0, 1))[:, None]
            * [1, 0.94, 0.86],
            rg,
        )
        lathe(
            m,
            [
                (0, H - 0.10),
                (0.20, H - 0.07),
                (0.27, H + 0.01),
                (0.31, H + 0.045),
                (0.325, H + 0.050),
                (0.315, H + 0.056),
                (0.26, H + 0.02),
                (0.18, H - 0.05),
                (0.001, H - 0.07),
            ],
            72,
            'iron',
            (1, 1, 1),
            ridge=0,
            res=0.015,
        )
        steamer(m, 0, 0, H + 0.045, 0.27, rg, 4)
        firemouth(
            m, lambda x: -np.sqrt(np.maximum((Ro * 1.03) ** 2 - np.asarray(x) ** 2, 0)) - 0.004, 0.135, 0.225, 0.03
        )
        logs(m, 6, rg, -0.40)
    elif i == 1:
        steamer(m, -0.19, 0, 0, 0.19, rg, 3)
        z = steamer(m, 0.22, 0.02, 0, 0.18, rg, 1, False)
        [
            mantou(m, 0.085, rg, (0.22 + x, 0.02 + y, 0.030))
            for x, y in (
                (0, 0),
                (0.09, 0.02),
                (-0.09, -0.01),
                (0.045, -0.085),
                (-0.05, 0.085),
                (0.05, 0.09),
                (-0.045, -0.09),
            )
        ]
    else:
        poluo(m, 0.27, 0.06, rg)
        [
            mantou(m, 0.092, rg, (x * 0.095 + (y % 2) * 0.047 - 0.19, y * 0.083 - 0.17, 0.012))
            for y in range(5)
            for x in range(5)
            if (x * 0.095 + (y % 2) * 0.047 - 0.19) ** 2 + (y * 0.083 - 0.17) ** 2 < 0.205**2
        ]
        [
            mantou(m, 0.092, rg, (x * 0.095 - 0.10 + (y % 2) * 0.045, y * 0.085 - 0.09, 0.078))
            for y in range(3)
            for x in range(3)
        ]


# ================= Fruit =================
def fruitheap(m, kind, R, z0, hh, rg, wall=None, box_=None, n=70, t=(0, 0, 0)):
    """Fruit pile: stacked by a dropped-ball rule"""
    D = {'pomegranate': (0.088, 0.45), 'pear': (0.066, 0.6), 'apple': (0.050, 0.6), 'melon': (0.13, 0.45)}[kind]
    h = (
        cone(R, hh, z0)
        if box_ is None
        else (lambda x, y: z0 + hh * max(0, 1 - max(abs(x) / box_[0], abs(y) / box_[1]) ** 2.2))
    )
    P = heap(D[0] / 2 * rg.uniform(0.88, 1.10, n), h, R, rg, box_=box_, floor=0.012, wall=wall)
    for x, y, z, r in P:
        c = (x + t[0], y + t[1], z + t[2])
        if kind == 'pomegranate':
            u = rg.random()
            putph(
                m,
                'food_pomegranate_01',
                1300,
                R=R3(0, 0, rg.uniform(0, 360)) @ R3(rg.uniform(15, 85), 0, 0) @ R3(0, 0, rg.uniform(0, 360)),
                t=c,
                sc=2 * r / 0.108,
                center=True,
                tint=(
                    (0.86, 1.5 + 0.9 * u, 1.0 + 0.5 * u) if rg.random() < 0.70 else (0.80, 2.6 + 0.8 * u, 1.0 + 0.3 * u)
                ),
            )
        elif kind == 'pear':
            k = 'abcde'[int(rg.integers(5))]
            putph(
                m,
                'food_pears_asian_01',
                4200,
                [k],
                R=rrot(rg),
                t=c,
                sc=2 * r / 0.074,
                center=True,
                tint=(1.10, 0.98, 0.78) if rg.random() < 0.7 else (1.18, 0.92, 0.60),
            )
        elif kind == 'apple':
            putph(
                m,
                'food_apple_01',
                900,
                R=rrot(rg),
                t=c,
                sc=2 * r / 0.090,
                center=True,
                tint=[(0.62, 1.55, 0.55), (0.78, 1.35, 0.60), (0.70, 1.05, 0.70), (0.62, 0.80, 0.70)][
                    int(rg.choice(4, p=[0.35, 0.3, 0.2, 0.15]))
                ],
            )
        else:
            melon(m, 2 * r, rg, c)
    return P


def melon(m, D, rg, t, R=None, kind=None):
    """Melon: ribs, netting, stem"""
    k = int(rg.integers(3)) if kind is None else kind
    q = M()
    H = D * rg.uniform(1.05, 1.45)
    a0 = rg.uniform(0, 6)
    A, B = [
        ((0.52, 0.36, 0.085), (0.30, 0.27, 0.075)),
        ((0.30, 0.31, 0.115), (0.13, 0.19, 0.065)),
        ((0.55, 0.47, 0.24), (0.40, 0.36, 0.15)),
    ][k]
    nr = 10

    def tf(V, s, a):
        w = vnoise(V, 16, int(a0 * 100), 3)
        st = 0.5 + 0.5 * np.cos(a * nr + a0)
        st = sm(st + 0.35 * w, 0.55, 0.85)[:, None]
        g = sm(np.abs(vnoise(V, 42, 5, 2)), 0.0, 0.07)[:, None]
        c = np.asarray(A) * (1 - st) + np.asarray(B) * st
        return c * (1 + 0.35 * (1 - g) * (k != 1))

    P = (
        [(0, 0)]
        + [(D / 2 * math.sin(t_) ** 0.92, H / 2 * (1 - math.cos(t_))) for t_ in np.linspace(0.25, 2.95, 14)]
        + [(0.004, H * 1.0), (0.001, H)]
    )
    lathe(q, P, 60, 'fruit', (1, 1, 1), ridge=0, wob=0.02, seed=int(rg.integers(1e6)), res=0.008, tintf=tf)
    V = q.P[0][0]
    a = np.arctan2(V[:, 1], V[:, 0])
    V[:, :2] *= (1 + 0.022 * np.cos(a * nr + a0))[:, None]
    tube(
        q,
        spline([[0, 0, H - 0.003], [0.003, 0.002, H + 0.012], [0.012, 0.004, H + 0.022]], 0.004),
        [0.005, 0.0035, 0.0045],
        'grain',
        (0.20, 0.16, 0.07),
        sides=7,
    )
    Q = M()
    Q.join(q, None, (0, 0, -H / 2))
    m.join(Q, rrot(rg) if R is None else R, t)


def container(m, k, R, rg):
    """Fruit containers: poluo shallow round basket / wb1 square willow basket / bowl large pottery basin / deep deep basket. Returns (radius, bottom, rim height, wall, box)"""
    if k == 'poluo':
        w, z, h = poluo(m, R, 0.075, rg)
        return R * 0.97, z, h, w, None
    if k == 'pen':
        b = M()
        P = bowl(R * 2, R * 0.52, 'round', 0.010, 0.52, 0.006)
        lathe(
            b,
            P,
            72,
            'clay' if rg.random() < 0.6 else 'clay_coarse',
            (1, 1, 1),
            ridge=0.001,
            rfreq=170,
            seed=int(rg.integers(1e6)),
            res=0.010,
        )
        m.join(b)
        return (
            R * 0.95,
            0.012,
            R * 0.52,
            (
                lambda z: np.interp(
                    z, [0, R * 0.10, R * 0.26, R * 0.52, R * 2], np.array([0.45, 0.62, 0.80, 0.95, 0.98]) * R
                )
            ),
            None,
        )
    if k == 'deep':
        h = R * 1.05
        basket(
            m,
            [(R * 0.72, 0.004), (R * 0.84, h * 0.30), (R * 0.95, h * 0.75), (R, h)],
            30,
            0.0125,
            0.0044,
            'wicker',
            (0.9, 0.84, 0.76),
            (1, 1),
            int(rg.integers(1e6)),
            rimr=0.011,
        )
        return (
            R * 0.96,
            0.012,
            h,
            (lambda z: np.interp(z, [0, h * 0.3, h * 0.75, h, h * 3], np.array([0.70, 0.82, 0.92, 0.96, 0.99]) * R)),
            None,
        )
    if k == 'wb1':
        sc = R / 0.19
        putph(m, 'wicker_basket_01', 9000, sc=sc, tint=(1.25, 1.1, 0.95))
        return R * 1.2, 0.012, 0.117 * sc, None, (0.155 * sc, 0.112 * sc)


def fruit(m, kind, cont, R, rg, over=0.8, n=80):
    r, z, h, w, bx = container(m, cont, R, rg)
    fruitheap(m, kind, r, h * 0.86, r * over, rg, wall=w, box_=bx, n=n)


def leaves(m, n, R, z, rg, c=(0.085, 0.125, 0.035), L=(0.05, 0.09), t=(0, 0)):
    """Leaves scattered among the fruit"""
    u = np.linspace(0, 1, 8)
    w = 0.24 * np.sin(u * np.pi) ** 0.8 * (1 - 0.3 * u)
    V = np.concatenate(
        [
            np.c_[u - 0.5, w, 0.10 * np.sin(u * 3) - 0.02],
            np.c_[u - 0.5, 0 * u, 0.10 * np.sin(u * 3) - 0.07 * np.sin(u * np.pi)],
            np.c_[u - 0.5, -w, 0.10 * np.sin(u * 3) - 0.02],
        ]
    )
    F = gridf(3, 8)[0]
    Q = disk(n, R, rg)
    zz = np.array([z(x, y) for x, y in Q]) if callable(z) else np.full(n, z)
    scatter(m, [(V, F)], np.c_[Q + np.asarray(t), zz], rots(n, rg, 0.45), rg.uniform(*L, n), 'leaf', c, rg, 0.3)


@goods('foodpomegranate', '食店', '柜台、地上', '石榴：笸箩、方筐、陶盆', 3)
def _(m, i, rg):
    fruit(m, 'pomegranate', ['poluo', 'wb1', 'pen'][i], [0.25, 0.21, 0.23][i], rg, [0.72, 0.5, 0.7][i], [62, 44, 52][i])


@goods('foodpear', '食店', '柜台、地上', '梨：笸箩、深筐、方筐', 3)
def _(m, i, rg):
    fruit(m, 'pear', ['poluo', 'deep', 'wb1'][i], [0.25, 0.21, 0.21][i], rg, [0.70, 0.55, 0.5][i], [110, 150, 80][i])
    leaves(m, 9, 0.15, lambda x, y: [0.17, 0.31, 0.20][i] - 0.35 * math.hypot(x, y), rg)


@goods('foodapple', '食店', '柜台、地上', '林檎（小果）：陶盆、笸箩', 2)
def _(m, i, rg):
    fruit(m, 'apple', ['pen', 'poluo'][i], [0.20, 0.24][i], rg, 0.62, [130, 150][i])


@goods('foodmelon', '食店', '地上、柜台', '甜瓜堆：席上一堆、大筐', 3)
def _(m, i, rg):
    if i == 1:
        r, z, h, w, _ = container(m, 'deep', 0.27, rg)
        fruitheap(m, 'melon', r, h * 0.92, 0.20, rg, wall=lambda z: w(z) - 0.028, n=30)
    else:
        mat2(m, [1.15, 0, 0.95][i], [0.85, 0, 0.7][i], rg)
        P = fruitheap(m, 'melon', [0.44, 0, 0.34][i], 0.01, [0.42, 0, 0.34][i], rg, n=[46, 0, 26][i])


def mat2(m, w, d, rg):
    x = np.linspace(-w / 2, w / 2, 40)
    y = np.linspace(-d / 2, d / 2, 30)
    X, Y = np.meshgrid(x, y, indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    Z = 0.004 + 0.006 * np.clip(vnoise(P, 4, int(w * 100), 3), 0, 1)
    m.add(np.c_[P[:, :2], Z], gridf(40, 30)[0][:, ::-1], P[:, :2], 'mat', (0.72, 0.64, 0.52))


@goods('foodjujube', '食店、香料干货', '柜台、地上', '枣、胡桃：笸箩和深筐冒尖', 4)
def _(m, i, rg):
    k = ['jujube', 'walnut', 'jujube', 'walnut'][i]
    r, z, h, w, _ = container(m, ['poluo', 'poluo', 'deep', 'deep'][i], [0.24, 0.25, 0.19, 0.20][i], rg)
    D = 0.0275 if k == 'jujube' else 0.037
    P = heap(
        D / 2 * rg.uniform(0.85, 1.1, 300 if k == 'jujube' else 190),
        cone(r, 0.085, h * 0.80),
        r,
        rg,
        tries=20,
        wall=w,
        floor=0.8 * h * 0.62 if i > 1 else 0.012,
    )
    st = STUFF[k]
    zf = h * (0.66 if i < 2 else 0.87)
    grainfill(m, k, float(w(zf)) - D * 0.45, zf, 0.075, rg, scoop=False, dens=1.1)
    n = len(P)
    scatter(m, base(k), P[:, :3] + [0, 0, 0.004], rots(n, rg), P[:, 3] * 2 * 1.02, st[0], st[1], rg, 0.3)


def bunch(m, L_, rg, t, R, col):
    """A bunch of grapes"""
    q = M()
    n = int(46 * L_ / 0.17)
    r = 0.0088
    P = []
    for k in range(900):
        z = -rg.random() ** 0.8 * L_
        w = 0.045 * (1 - (-z / L_) ** 1.6) * (0.55 + 0.45 * min(1, -z / 0.03)) + 0.008
        a = rg.uniform(0, 6.28)
        s = w * math.sqrt(rg.uniform(0.35, 1))
        p = np.array([s * math.cos(a), s * math.sin(a) * 0.8, z])
        if all(np.linalg.norm(p - x) > r * 1.75 for x in P):
            P.append(p)
        if len(P) >= n:
            break
    P = np.array(P)
    scatter(
        q,
        base('berry'),
        P,
        rots(len(P), rg, 0.5),
        2 * r * rg.uniform(0.85, 1.12, len(P)),
        'grape',
        np.asarray(col),
        rg,
        0.22,
    )
    tube(
        q,
        spline([[0, 0, -L_ * 0.8], [0, 0.004, -0.02], [0, 0, 0.03], [0.012, 0, 0.045]], 0.02),
        0.0022,
        'grain',
        (0.17, 0.14, 0.06),
        sides=6,
    )
    m.join(q, R, t)


def vineleaf(m, s, rg, t, R):
    n = 60
    a = np.arange(n) / n * 2 * np.pi
    rr = 0.55 + 0.45 * np.abs(np.cos(a * 2.5)) ** 0.55
    rr *= 1 + 0.05 * np.sin(a * 22)
    rr *= 1 - 0.55 * np.exp(-(((a - np.pi) / 0.22) ** 2))
    r = np.linspace(0, 1, 6)[:, None]
    X = r * rr * np.cos(a)
    Y = r * rr * np.sin(a)
    Z = 0.10 * np.sin(a * 5) * r**2 + 0.12 * r**2 * np.sin(a + rg.uniform(0, 6))
    m.add(
        (np.stack([X, Y, Z], -1).reshape(-1, 3) * s) @ np.asarray(R).T + np.asarray(t),
        gridf(6, n, True)[0],
        None,
        'leaf',
        np.array([0.085, 0.125, 0.032]) * rg.uniform(0.7, 1.3),
    )


@goods('foodgrape', '食店', '柜台', '葡萄：笸箩、方筐里成串，带叶', 3)
def _(m, i, rg):
    cols = [(0.060, 0.020, 0.045), (0.23, 0.27, 0.085), (0.060, 0.020, 0.045)][i]
    r, z, h, w, bx = container(m, ['poluo', 'wb1', 'pen'][i], [0.24, 0.20, 0.20][i], rg)
    for k in range([13, 10, 11][i]):
        a = k * 2.4
        q = 0.62 * r * math.sqrt((k + 0.5) / 13)
        x, y = (
            (q * math.cos(a), q * math.sin(a))
            if bx is None
            else (rg.uniform(-1, 1) * bx[0] * 0.7, rg.uniform(-1, 1) * bx[1] * 0.5)
        )
        c = cols if not (i == 2 and k % 3 == 0) else (0.24, 0.27, 0.09)
        bunch(
            m,
            rg.uniform(0.13, 0.19),
            rg,
            (x, y, h * 0.55 + 0.075 * (1 - q / r) + 0.004 * k + 0.045),
            R3(0, 0, math.degrees(a)) @ R3(0, rg.uniform(60, 82), 0),
            c,
        )
    for k in range(6):
        a = rg.uniform(0, 6.28)
        q = r * rg.uniform(0.5, 0.95)
        vineleaf(
            m,
            rg.uniform(0.05, 0.075),
            rg,
            (q * math.cos(a), q * math.sin(a) * (1 if bx is None else 0.7), h + 0.02 + 0.03 * rg.random()),
            rots(1, rg, 0.5)[0],
        )


@goods('foodfruitrow', '食店', '架上', '小碗小筐盛的果子、枣、胡桃一排', 3)
def _(m, i, rg):
    S = [
        ('pear', 'jujube', 'pomegranate', 'walnut'),
        ('apple', 'raisin', 'pear', 'jujube', 'lotus'),
        ('pomegranate', 'walnut', 'apple', 'jujube'),
    ][i]
    n = len(S)
    W = 0.27 if n == 4 else 0.215
    for k, s in enumerate(S):
        q = M()
        R = W * 0.46
        if s in ('pear', 'apple', 'pomegranate'):
            r, z, h, w, _ = container(q, 'poluo' if rg.random() < 0.5 else 'pen', R, rg)
            fruitheap(q, s, r, h * 0.8, R * 0.75, rg, wall=w, n=34)
        else:
            b = wan(R * 2, R * 0.62, 'round', ['clay', 'glaze_brown', 'clay_coarse'][int(rg.integers(3))], rg, 56)
            q.join(b)
            grainfill(q, s, R * 0.90, R * 0.44, R * 0.42, rg, scoop=False, dens=1.2)
        m.join(q, R3(0, 0, rg.uniform(0, 360)), ((k - (n - 1) / 2) * W, rg.normal() * 0.008, 0))


# ================= Hung and bundled =================
def strip(m, x, L_, rg, kind=0, hook=0.05):
    """A strip of dried meat: flat, twisted, streaks of fat and lean"""
    q = M()
    P = spline(
        [
            [0, 0, 0],
            [rg.normal() * 0.008, rg.normal() * 0.008, -L_ * 0.33],
            [rg.normal() * 0.014, rg.normal() * 0.010, -L_ * 0.7],
            [rg.normal() * 0.012, rg.normal() * 0.010, -L_],
        ],
        0.012,
    )
    w = 0.024 + 0.018 * rg.random()
    t = np.linspace(0, 1, len(P))
    r = w * (
        0.45
        + 0.75 * np.sin(np.clip(t * 0.92 + 0.06, 0, 1) * np.pi) ** 0.6 * (1 + 0.25 * np.sin(t * 5 + rg.uniform(0, 6)))
    )
    r[0] *= 0.55
    r[-1] *= 0.12
    r[-2] *= 0.62
    r[-3] *= 0.88
    tube(q, P, r, 'meat', (1, 1, 1), sides=18, caps=False, flat=(1.0, 0.42))
    V = q.P[0][0]
    s = int(rg.integers(1e6))
    tw = V[:, 2] * rg.uniform(-5, 5)
    c, sn = np.cos(tw), np.sin(tw)
    V[:, :2] = np.stack([c * V[:, 0] - sn * V[:, 1], sn * V[:, 0] + c * V[:, 1]], 1)
    V += np.stack([vnoise(V, 22, s + i, 3) for i in range(3)], 1) * 0.006
    f = sm(vnoise(V * [1, 1, 0.20], 58, s + 7, 3), 0.10, 0.34)[:, None]
    md = np.array([0.078, 0.026, 0.017]) * rg.uniform(0.7, 1.35)
    wr = vnoise(V * [1, 1, 0.35], 95, s + 9, 2)
    V[:, :2] *= (1 + 0.10 * wr)[:, None]
    q.P[0][4][:] = (md * (1 - f) + np.array([0.25, 0.155, 0.078]) * f) * (1 + 0.35 * wr[:, None])
    [p[4].__setitem__(slice(None), md) for p in q.P[1:]]
    m.join(q, None, (x, 0, -hook))
    rope(
        m,
        spline([[x, 0.014, -0.010], [x, 0, 0.006], [x, -0.014, -0.010], [x, 0, -hook - 0.008]], 0.01),
        0.0022,
        'rope',
        (0.7, 0.6, 0.5),
        strands=2,
        sides=6,
    )


def leg(m, x, rg, L_=0.52):
    """Air-dried leg of lamb"""
    q = M()
    P = [
        [0, 0, 0],
        [0.004, 0, -0.10],
        [0.0, 0.006, -0.20],
        [-0.010, 0.012, -0.32],
        [-0.012, 0.012, -0.44],
        [-0.005, 0.004, -L_],
    ]
    tube(
        q,
        spline(P, 0.012),
        [0.013, 0.014, 0.018, 0.034, 0.062, 0.075, 0.060, 0.003],
        'meat',
        (1, 1, 1),
        sides=26,
        flat=(1.0, 0.62),
        caps=False,
    )
    V = q.P[0][0]
    s = int(rg.integers(1e6))
    V += np.stack([vnoise(V, 9, s + i, 4) for i in range(3)], 1) * 0.013
    f = sm(vnoise(V * [1, 1, 0.5], 14, s + 7, 3) + 0.25 * sm(V[:, 2], -0.30, -0.12), 0.10, 0.40)[:, None]
    md = np.array([0.085, 0.030, 0.019]) * rg.uniform(0.75, 1.3)
    wr = vnoise(V * [1, 1, 0.4], 60, s + 9, 3)
    V[:, :2] *= (1 + 0.035 * wr)[:, None]
    q.P[0][4][:] = (md * (1 - f) + np.array([0.30, 0.195, 0.105]) * f) * (1 + 0.35 * wr[:, None])
    [p[4].__setitem__(slice(None), md) for p in q.P[1:]]
    for a in (0.006, -0.006):
        tube(
            q,
            [[a, 0, 0.004], [a * 1.4, 0, 0.030], [a * 1.6, 0, 0.040]],
            [0.008, 0.007, 0.011],
            'horn',
            (0.55, 0.47, 0.34),
            sides=10,
        )
    m.join(q, R3(rg.normal() * 4, rg.normal() * 4, rg.uniform(0, 360)), (x, 0, -0.10))
    rope(
        m,
        spline([[x, 0.014, -0.010], [x, 0, 0.006], [x, -0.014, -0.010], [x, 0, -0.105]], 0.01),
        0.003,
        'rope',
        (0.7, 0.6, 0.5),
    )


@goods('foodmeat', '食店', '挂着（挂点 z=0 是横杆，货往下垂）', '一杆干肉、风羊腿', 4)
def _(m, i, rg):
    W = [1.1, 0.9, 1.2, 0.8][i]
    tube(
        m,
        [[-W / 2, 0, -0.013], [0, 0.003, -0.018], [W / 2, 0, -0.012]],
        [0.014, 0.015, 0.013],
        'pole',
        (0.8, 0.7, 0.6),
        sides=10,
        step=0.06,
    )
    x = -W / 2 + 0.06
    k = 0
    while x < W / 2 - 0.05:
        if (i == 1 and k % 2 == 0) or (i == 2 and k % 4 == 1):
            leg(m, x + 0.03, rg, rg.uniform(0.46, 0.56))
            x += 0.155
        else:
            strip(m, x, rg.uniform(0.30, 0.55), rg)
            x += rg.uniform(0.062, 0.095)
        k += 1


@goods('foodgarlic', '食店、香料干货', '挂着（挂点 z=0，向下垂）', '蒜辫', 3)
def _(m, i, rg):
    for x, L_ in [[(0, 0.75)], [(-0.11, 0.62), (0.10, 0.78)], [(-0.22, 0.60), (0, 0.80), (0.20, 0.66)]][i]:
        n = int(L_ / 0.0165)
        B_ = base('garlic')
        P = []
        Rm = []
        for k in range(n):
            a = k * 2.4 + rg.normal() * 0.3
            z = -0.12 - k * 0.0158
            d = np.array([math.cos(a) * 1.1, math.sin(a) * 0.85, 0])
            P.append(np.array([x, 0, z]) + d * rg.uniform(0.027, 0.036) + rg.normal(0, 0.003, 3))
            u = nrm(-d * 0.75 + np.array([0, 0, 0.8]) + rg.normal(0, 0.15, 3))
            Rm.append(align(rots(1, rg, 0.1), u[None])[0])
        scatter(m, B_, np.array(P), np.array(Rm), rg.uniform(0.040, 0.056, n), 'garlic', (0.55, 0.48, 0.41), rg, 0.18)
        scatter(
            m,
            base('petal'),
            np.array(P) + rg.normal(0, 0.014, (n, 3)),
            rots(n, rg),
            rg.uniform(0.02, 0.04, n),
            'straw',
            (0.95, 0.88, 0.75),
            rg,
            0.2,
        )
        for j in range(3):
            t = np.linspace(0, 1, 40)
            a = t * L_ / 0.034 * 1.6 + j * 2.094
            tube(
                m,
                np.stack([x + 0.011 * np.cos(a), 0.011 * np.sin(a), -0.03 - t * (L_ + 0.06)], 1),
                0.0065,
                'straw',
                (0.80, 0.72, 0.58),
                sides=6,
                caps=False,
                flat=(1.4, 0.7),
            )
        for j in range(14):
            a = rg.uniform(0, 6.28)
            tube(
                m,
                spline(
                    [
                        [x, 0, -0.10],
                        [x + 0.008 * math.cos(a), 0.008 * math.sin(a), -0.05],
                        [x + 0.02 * math.cos(a), 0.02 * math.sin(a), 0.0 + 0.02 * rg.random()],
                    ],
                    0.02,
                ),
                0.002,
                'straw',
                (0.85, 0.78, 0.62),
                sides=4,
                caps=False,
            )
        ring(q := M(), 0.015, -0.055, 0.0035, 'rope', (0.8, 0.7, 0.55), 3, False, 3.0)
        m.join(q, None, (x, 0, 0))
        rope(m, [[x, 0, -0.05], [x, 0, 0]], 0.003, 'rope', (0.8, 0.7, 0.55))


@goods('foodscallion', '食店', '柜台、地上', '葱捆、韭把', 3)
def _(m, i, rg):
    def bun(L_, n, r0, cw, cg, q):
        for k in range(n):
            a = rg.uniform(0, 6.28)
            s = 0.040 * math.sqrt(rg.random()) * (n / 30) ** 0.5
            y, z = s * math.cos(a), s * math.sin(a)
            j = rg.normal() * 0.012
            l = L_ * rg.uniform(0.9, 1.05)
            P = spline(
                [
                    [j, y * 1.1, z * 1.1],
                    [j + l * 0.25, y * 0.85, z * 0.85],
                    [j + l * 0.55, y * 1.0, z * 0.9 - 0.004],
                    [j + l, y * 1.7 + rg.normal() * 0.012, z * 1.2 - 0.018 + rg.normal() * 0.008],
                ],
                l / 12,
            )
            t = np.linspace(0, 1, len(P))
            tube(
                q,
                P,
                r0 * np.interp(t, [0, 0.04, 0.12, 0.4, 1], [1.15, 1.35, 1.0, 1.0, 0.55]) * rg.uniform(0.8, 1.15),
                'leaf',
                (1, 1, 1),
                sides=8,
                caps=True,
            )
            T = q.P[-3][4]
            w = sm(np.repeat(t, 8) + rg.normal() * 0.03, 0.22, 0.42)[:, None]
            T[:] = np.asarray(cw) * (1 - w) + np.asarray(cg) * rg.uniform(0.75, 1.2) * w
            for _ in range(5):
                b = rg.normal(0, 0.006, 3)
                tube(
                    q,
                    spline(
                        [
                            [j, y * 1.1, z * 1.1],
                            [j - 0.010, y * 1.1 + b[1], z * 1.1 + b[2]],
                            [j - 0.022, y * 1.1 + b[1] * 2.2, z * 1.1 + b[2] * 2.2],
                        ],
                        0.008,
                    ),
                    0.0006,
                    'grain',
                    (0.40, 0.33, 0.22),
                    sides=3,
                    caps=False,
                )
        for x in (L_ * 0.24, L_ * 0.50):
            tt = np.linspace(0, 1, 60)
            a = tt * 2 * np.pi * 2.5
            R = 0.043 * (n / 30) ** 0.5
            rope(
                q,
                np.stack([x + 0.012 * tt, R * np.cos(a), R * np.sin(a)], 1),
                0.0032,
                'straw',
                (0.8, 0.72, 0.58),
                strands=2,
                sides=6,
            )

    N = [3, 5, 4][i]
    for k in range(N):
        q = M()
        if i == 2 and k >= 2:
            bun(0.30, 46, 0.0024, (0.42, 0.45, 0.27), (0.060, 0.105, 0.026), q)
        else:
            bun(rg.uniform(0.50, 0.60), 24, 0.0062, (0.58, 0.57, 0.45), (0.075, 0.125, 0.040), q)
        lv = k // 3
        m.join(
            q,
            R3(0, 0, 90 + rg.normal() * 5) @ R3(rg.uniform(0, 360), 0, 0),
            ((k % 3 - 1 + 0.5 * lv) * 0.105, -0.26, 0.045 + 0.07 * lv),
        )

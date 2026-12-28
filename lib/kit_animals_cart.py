"""Tang two-shaft cart: large wooden wheels (eighteen spokes, six-piece felloe, long hub with iron bands), cart bed, arched rolled-mat tilt. Cart local frame: axle center at (0,0,RW), front facing -Y."""

import numpy as np
import math
import kit_wares as K
from kit_wares import R3, nrm, sm

RW = 0.76
TW = 0.70
ZF = 0.90  # Wheel radius, half track, floor height of the cart bed
WOOD = (0.86, 0.80, 0.74)


def felloe(m, a0, a1, R, h=0.088, w=0.064, off=0.0, tint=(1, 1, 1), seed=0, var=0.5):
    """One felloe segment, around the X axis"""
    n = 26
    a = np.linspace(a0, a1, n)
    b = 0.007
    hw, hh = w / 2, h / 2
    pr = np.array(
        [
            (-hw + b, -hh),
            (hw - b, -hh),
            (hw, -hh + b),
            (hw, hh - b),
            (hw - b, hh),
            (-hw + b, hh),
            (-hw, hh - b),
            (-hw, -hh + b),
        ]
    )
    r0 = R - hh
    nz = K.vnoise(np.stack([np.cos(a) * R * 6, np.sin(a) * R * 6, np.full(n, seed * 3.0)], 1), 1.6, seed, 3)
    nz2 = K.vnoise(np.stack([np.cos(a) * R * 6, np.sin(a) * R * 6, np.full(n, seed * 3.0 + 9)], 1), 3, seed, 2)
    V = np.zeros((n, 8, 3))
    r = (
        r0
        + pr[None, :, 1]
        + (pr[None, :, 1] > 0) * nz[:, None] * 0.005
        - (pr[None, :, 1] > 0) * np.maximum(nz2[:, None], 0.1) * 0.007
    )
    V[:, :, 0] = off + pr[None, :, 0] * (1 + 0.03 * nz2[:, None])
    V[:, :, 1] = r * np.cos(a)[:, None]
    V[:, :, 2] = r * np.sin(a)[:, None]
    F, i, j = K.gridf(n, 8, True)
    per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(pr, -1, 0) - pr, axis=1))]
    of = seed * 0.37
    uv = (
        np.stack(
            [
                np.stack([per[j], a[i] * R], -1),
                np.stack([per[j + 1], a[i] * R], -1),
                np.stack([per[j + 1], a[i + 1] * R], -1),
                np.stack([per[j], a[i + 1] * R], -1),
            ],
            1,
        )
        + of
    )
    m.add(V.reshape(-1, 3), F, uv, 'wood', tint, var, False)
    for e in (0, -1):
        f = np.array([[0, 1, 2, 7], [7, 2, 3, 6], [6, 3, 4, 5]])
        f = f if e == 0 else f[:, ::-1]
        m.add(V[e], f, pr[f], 'wood_end', tint, var, False)


def wheel(sg, seed=0, n=18, R=RW, rot=0.0):
    """sg=+1 right wheel (outer side +X). Axis is X"""
    m = K.M()
    rg = np.random.default_rng(seed)
    dish = 0.030 * sg
    ns = 6
    gap = 0.0045 / R
    for k in range(ns):
        a = k * 2 * np.pi / ns + rot
        t = np.array(WOOD) * (1.35, 1.32, 1.25) if k == (seed % ns) else np.array(WOOD) * rg.uniform(0.82, 1.08)
        felloe(m, a + gap, a + 2 * np.pi / ns - gap, R, off=dish, tint=t, seed=seed * 10 + k, var=rg.random())
        # Iron cramps across the joints
        c = np.array(
            [dish + sg * 0.0325, (R - 0.050 + 0.012 * rg.normal() * 0.5) * math.cos(a), (R - 0.050) * math.sin(a)]
        )
        m2 = K.M()
        K.box(m2, (0.004, 0.075, 0.013), 'iron', bev=0.0015, seed=k, tint=(1.3, 1.1, 0.95))
        m.join(m2, R3(math.degrees(a) + 90 + rg.normal() * 5, 0, 0), c)
    for k in range(n):
        a = (k + 0.5) * 2 * np.pi / n + rot + rg.normal() * 0.006
        d = np.array([0, math.cos(a), math.sin(a)])
        q = np.array([0, -math.sin(a), math.cos(a)])
        p0 = d * 0.095
        p1 = d * (R - 0.080) + np.array([dish, 0, 0])
        P = [p0 + (p1 - p0) * t for t in np.linspace(0, 1, 7)]
        P = np.array(P) + q * rg.normal() * 0.004 * np.sin(np.linspace(0, np.pi, 7))[:, None]
        r = np.array([0.024, 0.0255, 0.0245, 0.0215, 0.0195, 0.0190, 0.0190]) * rg.uniform(0.93, 1.07)
        K.tube(
            m,
            P,
            r,
            'wood',
            np.array(WOOD) * rg.uniform(0.75, 1.18),
            sides=8,
            step=0.05,
            caps=False,
            smooth=True,
            flat=(0.86, 1.12) if abs(K.frames(P)[1][0] @ np.array([1, 0, 0])) > 0.5 else (1.12, 0.86),
        )
    h = K.M()
    pr = [
        (0.036, -0.205),
        (0.066, -0.205),
        (0.074, -0.195),
        (0.082, -0.13),
        (0.108, -0.062),
        (0.120, -0.045),
        (0.122, 0),
        (0.120, 0.045),
        (0.106, 0.065),
        (0.080, 0.14),
        (0.070, 0.200),
        (0.063, 0.212),
        (0.036, 0.212),
        (0.034, 0.15),
    ]
    K.lathe(h, pr, 40, 'wood', np.array(WOOD) * 0.72, ridge=0.0004, wob=0.008, seed=seed, uvs=1.0)
    for z, r in ((-0.186, 0.078), (0.186, 0.0745), (-0.078, 0.106), (0.080, 0.104)):
        K.tube(
            h,
            [(r * math.cos(t), r * math.sin(t), z) for t in np.linspace(0, 2 * np.pi, 41)],
            0.0062,
            'iron',
            sides=6,
            caps=False,
            flat=(0.5, 2.4) if 1 else None,
        )
    m.join(h, R3(0, 90 if sg > 0 else -90, 0), (0, 0, 0))
    return m


def age(m, seed=0, mud=True):
    """Weathering: wood grayed overall, uneven tones, shine where hands and wear polish it, mud on the felloes and underside"""
    for i, p in enumerate(m.P):
        if p[3] not in ('wood', 'pole', 'plank', 'wood_end', 'pole_end', 'bamboo', 'bamboo_end'):
            continue
        V = p[0]
        n = K.vnoise(V, 3.1, seed + 1, 3)
        n2 = K.vnoise(V, 11, seed + 2, 3)
        g = (0.5 + 0.5 * np.clip(n * 1.6, -1, 1))[:, None]
        t = p[4] * (1 + 0.22 * n2)[:, None] * (0.80 + 0.30 * g)
        gr = t.mean(1, keepdims=True) * np.array([1.03, 1.0, 0.93])
        p[4] = t * (0.55) + gr * 0.45
        if mud:
            r = np.hypot(V[:, 1], V[:, 2] - RW)
            rim = (np.abs(np.abs(V[:, 0]) - TW) < 0.09) * sm(r, RW - 0.12, RW - 0.03)
            low = sm(0.55 - V[:, 2], 0, 0.5) * 0.35
            k = np.clip((rim * 0.75 + low) * (1 + 0.7 * n2), 0, 0.85)[:, None]
            p[4] = p[4] * (1 - k) + np.array([1.02, 0.86, 0.66]) * (0.95 + 0.25 * n[:, None]) * k
            hub = (np.exp(-((r / 0.10) ** 2)) * (np.abs(V[:, 0]) > 0.45) * 0.55)[:, None]
            p[4] = p[4] * (1 - hub) + np.array([0.16, 0.13, 0.11]) * hub
    return m


def hoop_xy(u, w, z0, z1):
    """Arched tilt cross-section: u∈[0,1] left to right"""
    a = np.pi * (1 - u)
    c, s = np.cos(a), np.sin(a)
    return w * np.sign(c) * np.abs(c) ** 0.80, z0 + (z1 - z0) * np.abs(s) ** 0.72


def canopy(m, y0, y1, w, z0, z1, seed=0):
    rg = np.random.default_rng(seed)
    for k, y in enumerate(np.linspace(y0 + 0.20, y1 - 0.20, 5)):
        u = np.linspace(0, 1, 25)
        x, z = hoop_xy(u, w - 0.012, z0, z1 - 0.010)
        K.tube(
            m,
            np.stack([x, np.full(25, y) + 0.012 * np.sin(u * 3 + k), z], 1),
            0.0105,
            'bamboo',
            (0.8, 0.76, 0.7),
            sides=8,
            caps=False,
        )
        for s in (1, -1):
            K.tube(
                m,
                [(s * (w - 0.012), y, z0 + 0.02), (s * (w - 0.02), y, z0 - 0.30)],
                0.0105,
                'bamboo',
                (0.8, 0.76, 0.7),
                sides=8,
            )
    for u in (0.10, 0.27, 0.5, 0.73, 0.90):
        x, z = hoop_xy(np.array([u]), w - 0.026, z0, z1 - 0.026)
        K.tube(
            m,
            [(x[0], y0 + 0.04, z[0]), (x[0] + 0.006, (y0 + y1) / 2, z[0] - 0.008), (x[0], y1 - 0.04, z[0])],
            0.008,
            'bamboo',
            (0.72, 0.7, 0.64),
            sides=8,
            step=0.1,
        )
    # Three mats overlapping front to back, each rear one over the one ahead
    ny = y1 - y0
    ov = 0.09
    L = (ny + 2 * ov) / 3
    for k in range(3):
        a = y0 + k * (L - ov)
        nu, nv = 88, 26
        u = np.linspace(0, 1, nu)
        v = np.linspace(0, 1, nv)
        U, Vv = np.meshgrid(u, v, indexing='ij')
        lift = 0.004 + 0.0055 * (k % 2) + 0.002 * k
        x, z = hoop_xy(U, w + lift, z0 - 0.05, z1 + lift)
        y = a + Vv * L
        P = np.stack([x, y, z], -1)
        sag = 0.5 - 0.5 * np.cos((y - y0 - 0.20) / ((y1 - y0 - 0.4) / 4) * 2 * np.pi)
        nr = np.stack([np.cos(np.pi * (1 - U)), 0 * U, np.sin(np.pi * (1 - U))], -1)
        nz = K.vnoise(P.reshape(-1, 3), 2.6, seed + k, 3).reshape(U.shape)
        nz2 = K.vnoise(P.reshape(-1, 3), 7, seed + k + 9, 2).reshape(U.shape)
        P = P - nr * (0.014 * sag + 0.012 * nz + 0.005 * nz2 - 0.006)[..., None]
        ed = np.minimum(Vv, 1 - Vv) * L
        P = P + nr * (np.exp(-((ed / 0.035) ** 2)) * (0.012 * np.maximum(nz2, -0.3) + 0.004))[..., None]
        e2 = np.minimum(U, 1 - U)
        P[..., 1] += 0.006 * K.vnoise(P.reshape(-1, 3), 9, seed + k + 3, 2).reshape(U.shape) * (ed < 0.02)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1))]
        F, i, j = K.gridf(nu, nv)
        uv = (
            np.stack(
                [
                    np.stack([s[i], v[j] * L], -1),
                    np.stack([s[i], v[j + 1] * L], -1),
                    np.stack([s[i + 1], v[j + 1] * L], -1),
                    np.stack([s[i + 1], v[j] * L], -1),
                ],
                1,
            )
            + k * 0.37
        )
        tn = np.array([(0.88, 0.86, 0.82), (1.02, 0.99, 0.92), (0.80, 0.78, 0.75)][k])
        V = P.reshape(-1, 3)
        m.add(V, F, uv, 'mat', tn * (1 + 0.10 * nz.reshape(-1, 1)), 0.5)
        for jj in (0, nv - 1):
            K.tube(
                m,
                P[:, jj] + nr[:, jj] * 0.002,
                0.0062,
                'bamboo',
                (0.75, 0.68, 0.55),
                sides=6,
                caps=False,
                flat=(1.6, 0.7),
            )
    # Bamboo strips and ropes holding them down
    for u in (0.035, 0.965, 0.30, 0.70):
        x, z = hoop_xy(np.array([u]), w + 0.022, z0 - 0.05, z1 + 0.024)
        K.tube(
            m,
            [(x[0], y0 + 0.03, z[0]), (x[0] * 1.004, (y0 + y1) / 2, z[0] + 0.004), (x[0], y1 - 0.03, z[0])],
            0.0085,
            'bamboo',
            (0.86, 0.8, 0.7),
            sides=8,
            step=0.1,
            flat=(1.4, 0.7),
        )
    for y in (y0 + 0.20, (y0 + y1) / 2 - 0.05, y1 - 0.22):
        u = np.linspace(0.0, 1, 40)
        x, z = hoop_xy(u, w + 0.030, z0 - 0.10, z1 + 0.031)
        K.rope(m, np.stack([x, np.full(40, y) + 0.02 * np.sin(u * 9 + y), z], 1), 0.0062, tint=(0.85, 0.8, 0.72))


def lash(m, c, ax, r, n=4, rr=0.0055, seed=0, tint=(0.8, 0.75, 0.66)):
    """A few turns of rope around axis ax at point c"""
    ax = nrm(ax)
    a = nrm(np.cross(ax, [0.3, 0.2, 1.0]))
    b = np.cross(ax, a)
    t = np.linspace(0, 2 * np.pi * n, 18 * n)
    K.rope(
        m,
        np.asarray(c)
        + np.outer(np.cos(t) * r, a)
        + np.outer(np.sin(t) * r, b)
        + np.outer((t / (2 * np.pi) - n / 2) * rr * 2.05, ax),
        rr,
        tint=tint,
    )


def curtain(m, x0, x1, y, z1, drop, seed=0, mat='hemp', tint=(1, 1, 1), bow=0.03):
    nu, nv = 60, 24
    u = np.linspace(0, 1, nu)
    v = np.linspace(0, 1, nv)
    U, Vv = np.meshgrid(u, v, indexing='ij')
    rg = np.random.default_rng(seed)
    ph = rg.uniform(0, 6, 4)
    f = (
        np.sin(U * 2 * np.pi * 4.3 + ph[0] + 0.8 * np.sin(U * 7 + ph[1])) * 0.5
        + np.sin(U * 2 * np.pi * 9.1 + ph[2]) * 0.2
    )
    Y = y + f * (0.018 + 0.045 * Vv) + bow * Vv
    X = x0 + (x1 - x0) * (U + 0.012 * np.sin(U * 20 + ph[3]) * Vv)
    Z = z1 - drop * Vv * (1 + 0.02 * np.sin(U * 11 + ph[1])) - 0.02 * np.sin(np.pi * U)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F, i, j = K.gridf(nu, nv)
    w = abs(x1 - x0) * 1.25
    uv = np.stack(
        [
            np.stack([u[i] * w, v[j] * drop], -1),
            np.stack([u[i] * w, v[j + 1] * drop], -1),
            np.stack([u[i + 1] * w, v[j + 1] * drop], -1),
            np.stack([u[i + 1] * w, v[j] * drop], -1),
        ],
        1,
    )
    m.add(V, F, uv, mat, tint, 0.5)


def cart(
    xtip=0.425,
    ztip=1.05,
    ytip=-2.9,
    y0=-0.98,
    y1=0.88,
    W=0.52,
    rail=0.40,
    roof=None,
    seed=0,
    rot=(0.1, 0.27),
    closed=True,
):
    """Cart body. Returns M (axle center at (0,0,RW))"""
    m = K.M()
    rg = np.random.default_rng(seed)
    tn = lambda a=0.82, b=1.12: np.array(WOOD) * rg.uniform(a, b)
    for s, r in ((1, rot[0]), (-1, rot[1])):
        m.join(wheel(s, seed * 2 + (s > 0), rot=r), None, (s * TW, 0, RW))
    K.box(m, (2 * TW - 0.30, 0.10, 0.10), 'wood', t=(0, 0, RW), tint=tn(0.7, 0.8), bev=0.012, seed=seed)
    for s in (1, -1):
        K.tube(m, [(s * (TW - 0.17), 0, RW), (s * (TW + 0.27), 0, RW)], [0.038, 0.031], 'wood', tn(0.6, 0.7), sides=14)
        K.box(m, (0.016, 0.012, 0.13), 'iron', R=R3(8, 0, 0), t=(s * (TW + 0.243), 0, RW), bev=0.003)
        K.box(
            m,
            (0.11, 0.15, ZF - RW - 0.10),
            'wood',
            t=(s * 0.43, 0, (ZF - 0.05 + RW + 0.05) / 2),
            tint=tn(),
            bev=0.01,
            seed=seed + s,
        )
        z0 = ZF - 0.045
        P = K.spline(
            [
                (s * 0.43, y1 + 0.05, z0),
                (s * 0.43, 0, z0),
                (s * 0.432, y0, z0 + 0.002),
                (s * (0.45 + 0.008 * rg.normal()), y0 - 0.6, z0 + (ztip - z0) * 0.28),
                (
                    s * (0.452 * 0.4 + (xtip + 0.02) * 0.6 + 0.008 * rg.normal()),
                    (y0 + ytip) / 2 - 0.25,
                    z0 + (ztip - z0) * 0.68,
                ),
                (s * (xtip + 0.005), ytip + 0.35, ztip - 0.01),
                (s * xtip, ytip, ztip),
            ],
            0.04,
        )
        K.tube(
            m,
            P,
            [0.047, 0.048, 0.047, 0.043, 0.038, 0.034],
            'pole',
            np.array((0.80, 0.74, 0.68)) * rg.uniform(0.9, 1.1),
            sides=14,
        )
    for y in np.linspace(y0 + 0.05, y1 - 0.05, 6):
        K.box(
            m,
            (2 * W + 0.06, 0.052, 0.045),
            'wood',
            t=(0, y, ZF - 0.025 + 0.045),
            tint=tn(),
            warp=0.006,
            seed=seed + int(y * 50) + 99,
        )
    n = 8
    w = 2 * W / n
    for k in range(n):
        K.box(
            m,
            (w - 0.006 - abs(rg.normal()) * 0.003, y1 - y0 + rg.uniform(-0.03, 0.04), 0.022),
            'plank' if k % 3 else 'wood',
            t=(-W + w * (k + 0.5), (y0 + y1) / 2 + rg.uniform(-0.015, 0.015), ZF + 0.032),
            tint=tn(0.75, 1.2),
            warp=0.008,
            seed=seed * 31 + k,
            bev=0.003,
        )
    zf = ZF + 0.043
    top = zf + rail
    for s in (1, -1):
        for y in np.linspace(y0 + 0.05, y1 - 0.05, 5):
            K.box(
                m,
                (0.038, 0.042, rail + 0.11),
                'wood',
                R=R3(0, rg.normal() * 0.5, 0),
                t=(s * (W + 0.005), y, zf + rail / 2 - 0.03),
                tint=tn(),
                seed=seed + int(y * 77),
                bev=0.005,
            )
        K.tube(
            m,
            [
                (s * (W + 0.005), y0 - 0.06, top),
                (s * (W + 0.012), 0, top + 0.004),
                (s * (W + 0.005), y1 + 0.05, top - 0.003),
            ],
            0.024,
            'pole',
            tn(),
            sides=10,
            step=0.15,
        )
        K.box(
            m,
            (0.022, y1 - y0, 0.034),
            'wood',
            t=(s * (W + 0.004), (y0 + y1) / 2, zf + rail * 0.48),
            tint=tn(),
            seed=seed + 7,
        )
        for y in np.linspace(y0 + 0.10, y1 - 0.10, 21):
            K.tube(
                m,
                [
                    (s * (W + 0.004 + 0.004 * rg.normal()), y + rg.normal() * 0.004, zf - 0.03),
                    (s * (W + 0.004), y + rg.normal() * 0.006, top - 0.01),
                ],
                0.0078 * rg.uniform(0.85, 1.15),
                'bamboo',
                (0.62, 0.58, 0.52),
                sides=7,
            )
        for y in (y0 + 0.05, y1 - 0.05):
            lash(m, (s * (W + 0.005), y, top), (0, 1, 0), 0.034, 4, seed=1)
    if closed:
        for y in (y0 + 0.02,):
            K.tube(m, [(-W, y, zf + 0.24), (W, y, zf + 0.24)], 0.02, 'pole', tn(), sides=10, step=0.2)
            for x in np.linspace(-W + 0.06, W - 0.06, 13):
                K.tube(
                    m,
                    [(x, y, zf - 0.02), (x + rg.normal() * 0.004, y, zf + 0.24)],
                    0.0075,
                    'bamboo',
                    (0.62, 0.58, 0.52),
                    sides=7,
                )
    if roof:
        canopy(m, y0 - roof[0], y1 + roof[1], W + 0.015, top - 0.02, top + roof[2], seed)
    return age(m, seed), zf


def strap(m, P, N, w=0.045, th=0.006, mat='leather', tint=(1, 1, 1), step=0.015):
    """Flat strap: follows P, N is the outward normal"""
    P = np.asarray(P, float)
    N = nrm(N)
    Q, t = K.resample(P, step)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    N = np.stack([np.interp(t, d, N[:, i]) for i in range(3)], 1)
    T = nrm(np.gradient(Q, axis=0))
    B = nrm(np.cross(T, N))
    N = nrm(np.cross(B, T))
    n = len(Q)
    for _ in range(6):
        Q[1:-1] = 0.5 * Q[1:-1] + 0.25 * (Q[2:] + Q[:-2])
    pr = np.array([(-0.5, 0), (-0.47, 1), (-0.2, 1.12), (0.2, 1.12), (0.47, 1), (0.5, 0), (0.2, -0.1), (-0.2, -0.1)])
    wob = 1 + 0.05 * np.sin(t * 23)[:, None]
    V = (
        Q[:, None]
        + (pr[None, :, 0] * w * wob)[..., None] * B[:, None]
        + (pr[None, :, 1] * th * np.ones((n, 1)))[..., None] * N[:, None]
    )
    F, i, j = K.gridf(n, 8, True)
    u = pr[:, 0] * w
    uv = np.stack(
        [
            np.stack([u[j], t[i]], -1),
            np.stack([u[(j + 1) % 8], t[i]], -1),
            np.stack([u[(j + 1) % 8], t[i + 1]], -1),
            np.stack([u[j], t[i + 1]], -1),
        ],
        1,
    )
    m.add(V.reshape(-1, 3), F, uv, mat, tint)


def lids(m, p, n, r, tint, up=(0, 0, 1), fw=(0, -1, 0), o1=20, o2=-24, mat='leather'):
    """Eyelids: upper and lower pieces on a sphere, leaving an almond-shaped slit"""
    n = nrm(n)
    fw = nrm(np.asarray(fw, float) - n * (np.asarray(fw, float) @ n))
    u = np.cross(n, fw)
    u = u * np.sign(u @ np.asarray(up, float))
    a = np.radians(np.linspace(-88, 88, 25))
    for sg, o in ((1, o1), (-1, o2)):
        el = np.stack([np.radians(o * np.cos(a) ** 0.7 * 1.0 + sg * k) for k in np.linspace(0, 78, 9)])
        rr = r * np.r_[1.10, 1.20, 1.22, 1.18, 1.14, 1.08, 1.02, 0.96, 0.9][:, None]
        V = p + rr[..., None] * (
            (np.cos(el) * np.cos(a))[..., None] * n
            + (np.cos(el) * np.sin(a))[..., None] * fw
            + np.sin(el)[..., None] * u
        )
        F, i, j = K.gridf(9, 25)
        F = F if (np.cross(fw, u) @ n) * sg > 0 else F[:, ::-1]
        e = np.repeat(np.r_[0.35, 0.6, 0.85, 1, 1, 1, 1, 1, 1], 25)[:, None]
        m.add(V.reshape(-1, 3), F, None, mat, np.asarray(tint) * e, 0.5)


def backcloth(
    m,
    bv,
    y0,
    y1,
    th,
    off,
    mat='felt',
    tint=(1, 1, 1),
    oz=0.95,
    cx=0.0,
    seed=0,
    nu=60,
    nv=46,
    thick=0.012,
    uvs=1.0,
    sag=0.012,
    hang=0.0,
):
    """Felt/blanket draped over the back: fitted by casting rays from inside the body outward, with thickness at the edges. th=angle it reaches down each side (radians)"""
    from mathutils import Vector

    a = np.linspace(-th, th, nv)
    y = np.linspace(y0, y1, nu)
    P = np.zeros((nu, nv, 3))
    N = np.zeros((nu, nv, 3))
    for j, t in enumerate(a):
        d = np.array([math.sin(t), 0, math.cos(t)])
        last = None
        for i, yy in enumerate(y):
            o = np.array([cx, yy, oz])
            h = bv.ray_cast(Vector(o), Vector(d))
            r = (np.array(h[0]) - o) @ d if h[0] else last
            last = r
            P[i, j] = o + d * r
            N[i, j] = d
    r = ((P - np.array([cx, 0, oz])) * N).sum(-1)
    y_ = P[:, :, 1]
    for _ in range(10):
        r[1:-1, 1:-1] = np.maximum(r[1:-1, 1:-1], (r[2:, 1:-1] + r[:-2, 1:-1] + r[1:-1, 2:] + r[1:-1, :-2]) / 4)
    n1 = K.vnoise(P.reshape(-1, 3), 4, seed, 3).reshape(nu, nv)
    n2 = K.vnoise(P.reshape(-1, 3), 13, seed + 1, 2).reshape(nu, nv)
    U = np.linspace(-1, 1, nv)[None]
    Vv = np.linspace(-1, 1, nu)[:, None]
    ed = np.maximum(np.abs(U) * np.ones((nu, 1)), np.abs(Vv) * np.ones((1, nv)))
    r = r + off + sag * n1 + 0.004 * n2 + 0.012 * sm(ed, 0.85, 1) * np.maximum(n1, -0.2)
    Q = np.stack(
        [
            cx + N[..., 0] * r,
            y_ + 0.02 * K.vnoise(P.reshape(-1, 3), 3, seed + 4, 2).reshape(nu, nv) * np.abs(Vv) ** 3,
            oz + N[..., 2] * r - hang * np.abs(U) ** 4,
        ],
        -1,
    )
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[nu // 2], axis=0), axis=1))]
    F, i, j = K.gridf(nu, nv)
    g = lambda a, b: np.stack([y[a], s[b]], -1)
    uv = np.stack([g(i, j), g(i, j + 1), g(i + 1, j + 1), g(i + 1, j)], 1) * uvs
    e = (1 - 0.35 * sm(ed, 0.93, 1))[..., None].reshape(-1, 1)
    F2 = F[:, ::-1]
    m.add(Q.reshape(-1, 3), F2, uv[:, ::-1], mat, np.asarray(tint) * e, 0.5)
    q2 = Q - N * thick
    bnd = np.r_[
        [(i, 0) for i in range(nu)],
        [(nu - 1, j) for j in range(1, nv)],
        [(i, nv - 1) for i in range(nu - 2, -1, -1)],
        [(0, j) for j in range(nv - 2, -1, -1)],
    ]
    A = Q[bnd[:, 0], bnd[:, 1]]
    Bb = q2[bnd[:, 0], bnd[:, 1]]
    E = np.stack([A, Bb], 1).reshape(-1, 3)
    F, i, j = K.gridf(len(A), 2)
    m.add(E, np.concatenate([F, F[:, ::-1]]), None, mat, np.asarray(tint) * 0.55, 0.5)
    return Q, N

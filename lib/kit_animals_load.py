"""Camel pack gear: felt pads, saddle rolls, wooden poles and boards, large side bales, rolled carpets, silk bundles, leather water bag, copper ewer, girth, breast strap, breeching, halter, nose peg, camel bell."""

import numpy as np
import math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import kit_wares as K
import kit_animals_body as B
from kit_wares import nrm, sm

S = B.S


def hull2(P):
    P = sorted(set(map(tuple, np.round(P, 5))))

    def half(P):
        h = []
        for p in P:
            while (
                len(h) > 1
                and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0
            ):
                h.pop()
            h.append(p)
        return h

    return np.array(half(P)[:-1] + half(P[::-1])[:-1])


def section(V, F, ax, pos):
    """Intersection points of the plane coord[ax]=pos with the mesh (unordered)"""
    E = np.unique(np.sort(np.concatenate([F[:, [k, (k + 1) % F.shape[1]]] for k in range(F.shape[1])]), 1), axis=0)
    a, b = V[E[:, 0]], V[E[:, 1]]
    m = (a[:, ax] - pos) * (b[:, ax] - pos) < 0
    a, b = a[m], b[m]
    t = ((pos - a[:, ax]) / (b[:, ax] - a[:, ax]))[:, None]
    return a + (b - a) * t


def ringhull(P, ax, off, extra=None):
    o = [i for i in range(3) if i != ax]
    q = P[:, o]
    q = q if extra is None else np.vstack([q, extra])
    h = hull2(q)
    c = h.mean(0)
    d = nrm(h - c)
    h = h + d * off
    out = np.zeros((len(h), 3))
    out[:, o] = h
    out[:, ax] = P[:, ax].mean()
    return np.vstack([out, out[:1]])


def bale(m, key, size, bands, mat, tint, R=None, t=(0, 0, 0), rope_t=(1, 1, 1), rr=0.009, seed=0, wrap=True, **kw):
    """Rope-tied bale, local coordinates (thickness x, length y, height z)"""
    V, F, UV = K.cloth_bag(key, size, bands, seed=seed, **kw)
    R = np.eye(3) if R is None else R
    mm = K.M()
    w = K.vnoise(V, 5, seed + 4, 3)[:, None]
    h = np.abs(V).max(0)
    e = np.sort(np.abs(V) / h, 1)[:, 1]
    n3 = K.vnoise(V, 2.3, seed + 8, 4)
    n4 = K.vnoise(V, 11, seed + 9, 3)
    gv = np.zeros(len(V))
    for ax, pos, hw in bands:
        gv = np.maximum(gv, np.exp(-(((V[:, ax] - pos) / (hw * 1.5)) ** 2)))
    k = np.clip(
        0.55 * sm(e + 0.12 * n4, 0.55, 0.86) + 0.45 * gv + 0.55 * sm(n3, 0.12, 0.5) * (0.6 + 0.8 * n4), 0, 0.85
    )[:, None]
    du = np.clip(sm(n3 * -1 + 0.4 * n4, 0.05, 0.5) * 0.5 + sm(-V[:, 2] / h[2], 0.45, 1) * 0.35, 0, 0.7)[:, None]
    tc = np.asarray(tint) * (1 + 0.14 * w)
    tc = tc * (1 - k) + tc * np.array([0.42, 0.37, 0.32]) * k
    tc = tc * (1 - du) + (tc * 0.6 + np.array([0.62, 0.50, 0.36]) * 0.24) * du
    mm.add(V, F, UV, mat, tc)
    if wrap:
        for ax, pos, hw in bands:
            P = section(V, F, ax, pos)
            rg = np.random.default_rng(seed * 97 + int(abs(pos) * 1000) + (pos < 0))
            for k in range(2 if hw > 0.02 else 1):
                pth = ringhull(P, ax, rr * 0.55)
                pth[:, ax] += (k - 0.5) * rr * 2.1 * (hw > 0.02) + 0.006 * np.sin(
                    np.arange(len(pth)) * 0.7 + rg.uniform(0, 6)
                )
                K.rope(mm, pth, rr, tint=rope_t)
    m.join(mm, R, t)
    return mm, V


def silk_bolt(m, L=0.54, r=0.05, tint=(1, 1, 1), R=None, t=(0, 0, 0), seed=0):
    rg = np.random.default_rng(seed)
    mm = K.M()
    n = 28
    a = np.arange(n) / n * 2 * np.pi
    rr = r * (1 + 0.05 * np.cos(a - rg.uniform(0, 6)) ** 3 + 0.02 * np.sin(a * 3 + rg.uniform(0, 6)))
    x = np.linspace(-L / 2, L / 2, 9)
    V = np.stack(
        [np.stack([np.full(n, xx), (rr + rg.normal(0, 0.0008)) * np.cos(a), (rr) * np.sin(a)], -1) for xx in x]
    )
    F, i, j = K.gridf(9, n, True)
    uv = np.stack(
        [
            np.stack([j / n * 0.35, x[i]], -1),
            np.stack([(j + 1) / n * 0.35, x[i]], -1),
            np.stack([(j + 1) / n * 0.35, x[i + 1]], -1),
            np.stack([j / n * 0.35, x[i + 1]], -1),
        ],
        1,
    )
    mm.add(V.reshape(-1, 3), F, uv, 'silk', tint)
    k = 11
    q = np.linspace(1, 0.06, k)  # Rings of silk layers at the ends
    for sg in (-1, 1):
        E = np.stack(
            [
                np.stack(
                    [
                        np.full(n, sg * (L / 2 + (0.003 if ii % 2 else -0.002) * (ii > 0))),
                        rr * qq * np.cos(a),
                        rr * qq * np.sin(a),
                    ],
                    -1,
                )
                for ii, qq in enumerate(q)
            ]
        )
        F, i, j = K.gridf(k, n, True)
        F = F if sg < 0 else F[:, ::-1]
        mm.add(
            E.reshape(-1, 3),
            F,
            E.reshape(-1, 3)[:, 1:],
            'silk',
            np.asarray(tint) * np.repeat(np.where(np.arange(k) % 2, 0.55, 1.0), n)[:, None],
        )
    m.join(mm, R, t)


def silk_stack(m, rows=(4, 3, 2), L=0.54, r=0.05, R=None, t=(0, 0, 0), seed=0, tied=True):
    rg = np.random.default_rng(seed)
    mm = K.M()
    cols = [
        (1, 1, 1),
        (1.05, 1, 0.92),
        (0.95, 0.9, 0.8),
        (0.62, 0.42, 0.20),
        (0.35, 0.095, 0.06),
        (0.13, 0.17, 0.27),
        (0.85, 0.80, 0.68),
        (1, 0.96, 0.86),
        (0.55, 0.50, 0.30),
    ]
    P = []
    for z, nr in enumerate(rows):
        for i in range(nr):
            y = (i - (nr - 1) / 2) * r * 2.02
            h = r + z * r * 1.76
            P.append((y, h))
            silk_bolt(
                mm,
                L * rg.uniform(0.96, 1.03),
                r * rg.uniform(0.92, 1.02),
                cols[rg.choice(len(cols), p=[0.2, 0.16, 0.14, 0.07, 0.07, 0.07, 0.12, 0.12, 0.05])],
                K.R3(rg.uniform(0, 360)),
                (rg.normal(0, 0.008), y, h),
                rg.integers(1e6),
            )
    if tied:
        C = np.array([(p[0] + r * math.cos(a), p[1] + r * math.sin(a)) for p in P for a in np.linspace(0, 6.28, 16)])
        for x in (-L * 0.27, L * 0.27):
            h = hull2(C)
            c = h.mean(0)
            h = h + nrm(h - c) * 0.005
            K.rope(mm, np.vstack([np.c_[np.full(len(h), x), h], [x, *h[0]]]), 0.006)
    m.join(mm, R, t)


def rolled(m, L=1.2, r=0.10, mat='carpet', tint=(1, 1, 1), R=None, t=(0, 0, 0), seed=0, ties=2, thick=0.008):
    """Rolled carpet/felt, axis along y"""
    rg = np.random.default_rng(seed)
    N = r / thick * 0.72
    ph = np.arange(0, N * 2 * np.pi, 2 * np.pi / 40)
    rr = r - thick * (N - ph / 2 / np.pi) * 1.0
    rr = np.maximum(rr, 0.008)
    y = np.linspace(-L / 2, L / 2, 16)
    mm = K.M()
    w = 1 + 0.03 * np.sin(ph * 2 + 1)[:, None] * np.ones(16)
    arc = np.r_[0, np.cumsum(rr[1:] * np.diff(ph))]
    dy = 0.010 * np.sin(ph * 0.37 + rg.uniform(0, 6))[:, None] * np.sign(y) * (np.abs(y) > L * 0.45)
    nz = K.vnoise(
        np.stack(np.broadcast_arrays(np.cos(ph)[:, None] * 0.5, y[None] * 3, np.sin(ph)[:, None] * 0.5), -1).reshape(
            -1, 3
        ),
        2.2,
        seed,
        3,
    ).reshape(len(ph), 16)
    rw = rr[:, None] * w * (1 + 0.10 * nz)
    bow = 0.020 * np.cos(y / L * np.pi * 2.2 + rg.uniform(0, 3))
    V = np.stack([rw * np.cos(ph)[:, None] * 1.05 + bow * 0.5, y[None] + dy, rw * np.sin(ph)[:, None] * 0.93 + bow], -1)
    F, i, j = K.gridf(len(ph), 16)
    g = lambda a, b: np.stack([y[b], arc[a]], -1)
    uv = np.stack([g(i, j), g(i, j + 1), g(i + 1, j + 1), g(i + 1, j)], 1)
    ew = (1 - 0.45 * sm(np.abs(y) / (L / 2), 0.86, 1))[None, :] * (1 + 0.22 * nz)
    mm.add(V.reshape(-1, 3), F, uv, mat, np.asarray(tint) * ew.reshape(-1, 1))
    for e in (0, -1):
        A = V[:, e]
        Bv = A * 1.0
        ce = np.stack([np.cos(ph), 0 * ph, np.sin(ph)], -1)
        Bv = A - ce * thick * 0.82
        q = np.stack([A, Bv], 1).reshape(-1, 3)
        F, i, j = K.gridf(len(ph), 2)
        F = F if e == -1 else F[:, ::-1]
        mm.add(
            q,
            F,
            q[:, [0, 2]],
            'felt',
            np.asarray(tint)
            * np.tile([[0.62], [0.36]], (len(ph), 1))
            * (1 + 0.25 * np.sin(np.repeat(ph, 2) * 1.7))[:, None],
        )
    for k in range(ties):
        yy = (k - (ties - 1) / 2) * L * 0.52
        a = np.linspace(0, 2 * np.pi, 30)
        K.rope(
            mm,
            np.stack(
                [(r * 1.035 + 0.004) * np.cos(a), np.full(30, yy) + 0.01 * np.sin(a), (r * 1.035 + 0.004) * np.sin(a)],
                -1,
            ),
            0.006,
        )
    m.join(mm, R, t)


def waterskin(m, L=0.5, w=0.20, R=None, t=(0, 0, 0), seed=0, tint=(0.9, 0.8, 0.7)):
    """Water bag made of a whole sheepskin, mouth at +z"""
    mm = K.M()
    sh = lambda U: np.where(U[:, 2] > 0.55, 1 - 0.55 * sm(U[:, 2], 0.55, 0.95), 1) * (1 + 0.10 * sm(-U[:, 2], 0.2, 0.9))
    K.blob(mm, (w, w * 1.15, L), 'leather', seed, 0.10, 2.4, 18, tint, shape=sh)
    z = L * 0.36
    K.tube(mm, [(0, 0, z - 0.03), (0, 0, z + 0.05), (0.01, 0, z + 0.09)], [0.032, 0.022, 0.030], 'leather', tint)
    a = np.linspace(0, 18.8, 40)
    K.rope(mm, np.stack([0.025 * np.cos(a), 0.025 * np.sin(a), z + 0.02 + a * 0.0016], -1), 0.004)
    for s in (-1, 1):
        K.tube(
            mm,
            [(0, s * w * 0.42, -L * 0.30), (0, s * w * 0.62, -L * 0.40), (0, s * w * 0.70, -L * 0.52)],
            [0.030, 0.018, 0.012],
            'leather',
            tint,
        )
    m.join(mm, R, t)


def ewer(m, R=None, t=(0, 0, 0), mat='copper', s=1.0, seed=0):
    """Ewer with handle and spout"""
    mm = K.M()
    K.lathe(
        mm,
        [
            (0, 0),
            (0.05, 0),
            (0.046, 0.012),
            (0.030, 0.024),
            (0.034, 0.04),
            (0.072, 0.085),
            (0.084, 0.13),
            (0.070, 0.18),
            (0.034, 0.225),
            (0.026, 0.27),
            (0.034, 0.30),
            (0.044, 0.305),
            (0.040, 0.300),
            (0.022, 0.27),
            (0.020, 0.2),
        ],
        40,
        mat,
        seed=seed,
        ridge=0.0003,
    )
    K.tube(
        mm,
        K.spline([(0.036, 0, 0.292), (0.085, 0, 0.29), (0.105, 0, 0.22), (0.082, 0, 0.14)], 0.01),
        0.006,
        mat,
        flat=(1.6, 0.8),
    )
    m.join(mm, R, t, s)


def bell(m, R=None, t=(0, 0, 0), s=1.0):
    mm = K.M()
    K.lathe(
        mm,
        [
            (0, 0.10),
            (0.018, 0.10),
            (0.030, 0.085),
            (0.040, 0.04),
            (0.052, 0),
            (0.049, -0.002),
            (0.036, 0.04),
            (0.026, 0.08),
            (0, 0.09),
        ][::-1],
        32,
        'bronze',
        ridge=0.0002,
    )
    K.tube(
        mm,
        K.spline([(-0.012, 0, 0.098), (-0.012, 0, 0.120), (0.012, 0, 0.120), (0.012, 0, 0.098)], 0.006),
        0.004,
        'bronze',
    )
    K.tube(mm, [(0, 0, 0.07), (0.004, 0, -0.02)], [0.004, 0.008], 'iron')
    m.join(mm, R, t, s)


def load_camel(name, V, F, R, J, W, NR, c):
    m = K.M()
    sd = {'walk': 1, 'stand': 2, 'kneel': 3}[name]
    rg = np.random.default_rng(sd * 11)
    mid = J['mid']
    ax = np.array([J['mid'][0] + 0.01, 0, mid[2] - 0.10])
    bv = BVHTree.FromPolygons(V.tolist(), F.tolist())
    Rb = BVHTree.FromPolygons((R * 1.0).tolist(), F.tolist())

    def rad(dy, th):
        o = Vector((ax[0] * 0 + mid[0] + 0.0, mid[1] + dy, ax[2]))
        d = Vector((math.sin(th), 0, math.cos(th)))
        h = bv.ray_cast(o, d)
        if h[0] is None:
            return 0.4, 0, o, d
        r = R[F[h[2]]].mean(0)
        zb = np.interp(r[1], [-0.7, 0, 0.7, 1.7, 2.4], [4.72, 4.72, 4.6, 4.65, 4.45])
        return h[3], (r[2] - zb) * (abs(th) < 1.0), o, d

    # ---- Two felt pads
    def blanket(y0, y1, thm, off, mat_, tint, scal, nu=74, nv=70, uvs=1.0):
        dy = np.linspace(y0, y1, nu)
        v = np.linspace(-1, 1, nv)
        r = np.zeros((nu, nv))
        hh = np.zeros((nu, nv))
        TH = np.zeros((nu, nv))
        for i, d in enumerate(dy):
            e = 2 * (d - y0) / (y1 - y0) - 1
            tm = thm * (1 - 0.35 * abs(e) ** 5) + scal * abs(math.sin(math.pi * d / 0.105))
            for j, q in enumerate(v):
                TH[i, j] = q * tm
                r[i, j], hh[i, j], _, _ = rad(d, q * tm)
        hole = hh > 0.30
        r2 = r.copy()
        for _ in range(3):
            p = np.pad(r2, 1, mode='edge')
            r2 = np.where(hole, r2, (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4 * r2) / 8)
        P = np.stack([np.sin(TH) * 1, dy[:, None] * np.ones(nv), np.cos(TH)], -1)
        nz = K.vnoise(
            np.stack([dy[:, None] * np.ones(nv), TH * 0.5, TH * 0], -1).reshape(-1, 3), 7, sd + int(off * 999), 3
        ).reshape(nu, nv)
        rt = r2 + off + nz * 0.010
        X = lambda rr: np.stack(
            [
                mid[0] + rr * np.sin(TH),
                mid[1]
                + dy[:, None] * np.ones(nv)
                + 0.010 * np.sin(TH * 23) * (np.abs(np.linspace(-1, 1, nu))[:, None] > 0.97),
                ax[2] + rr * np.cos(TH),
            ],
            -1,
        )
        G, i, j = K.gridf(nu, nv)
        ok = ~(hole[i, j] | hole[i + 1, j] | hole[i, j + 1] | hole[i + 1, j + 1])
        G = G[ok]
        T = X(rt).reshape(-1, 3)
        Bo = X(rt - 0.016).reshape(-1, 3)
        arc = (TH * r2.mean()).reshape(-1)
        uv = np.stack([arc, (dy[:, None] * np.ones(nv)).reshape(-1)], -1) * uvs
        ey = np.abs(np.linspace(-1, 1, nu))[:, None]
        stain = np.clip(
            (1 - 0.50 * sm(np.abs(TH) + 0.10 * nz, thm * 0.72, thm * 1.02))
            * (1 - 0.42 * sm(ey + 0.06 * nz, 0.86, 1))
            * (1 + 0.25 * nz),
            0.25,
            1.4,
        )[..., None].reshape(-1, 1)
        m.add(T, G, uv, mat_, np.asarray(tint) * stain, 0.5)
        E = {}
        for q in G:
            for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
                k = (min(a, b), max(a, b))
                E[k] = None if k in E else (a, b)
        ed = np.array([e for e in E.values() if e])
        n = len(T)
        m.add(
            np.vstack([T, Bo]),
            np.stack([ed[:, 1], ed[:, 0], ed[:, 0] + n, ed[:, 1] + n], 1),
            np.vstack([uv, uv + 0.01]),
            mat_,
            np.asarray(tint) * 0.8,
            0.5,
        )

    blanket(
        -0.78,
        0.56,
        math.radians(99),
        0.016,
        'felt',
        {'walk': (1.0, 0.95, 0.88), 'stand': (0.62, 0.55, 0.47), 'kneel': (1.1, 1.0, 0.86)}[name],
        0.075,
    )
    blanket(
        -0.70,
        0.46,
        math.radians(72),
        0.034,
        'carpet',
        {'walk': (1, 1, 1), 'stand': (1.0, 1.05, 1.2), 'kneel': (1.25, 0.9, 0.75)}[name],
        0,
    )
    # ---- Saddle rolls and wooden poles
    px = 0.245
    tops = []
    for d in np.linspace(-0.66, 0.42, 12):
        for s in (1, -1):
            h = bv.ray_cast(Vector((mid[0] + s * (px + 0.045), mid[1] + d, 3)), Vector((0, 0, -1)))
            tops.append(h[0].z if h[0] else 0)
    zb = np.percentile(tops, 75) + 0.03
    for s in (1, -1):
        y = np.linspace(-0.72, 0.50, 26)
        q = np.stack(
            [
                mid[0] + s * (px + 0.055 + 0.012 * np.sin(y * 6 + s)),
                mid[1] + y,
                zb + 0.045 + 0.010 * np.sin(y * 9 + sd),
            ],
            -1,
        )
        K.tube(
            m,
            q,
            0.066 * (1 + 0.05 * np.sin(np.linspace(0, 40, 26))) * np.r_[0.72, 0.95, np.ones(22), 0.95, 0.72],
            'burlap',
            (0.80, 0.70, 0.58),
            16,
            uvs=1,
        )
        for d in np.arange(-0.62, 0.45, 0.18):
            a = np.linspace(0, 6.6, 20)
            K.rope(
                m,
                np.stack(
                    [
                        mid[0] + s * (px + 0.055) + 0.071 * np.cos(a),
                        mid[1] + d + a * 0.004,
                        zb + 0.045 + 0.071 * np.sin(a),
                    ],
                    -1,
                ),
                0.005,
            )
        K.tube(
            m,
            np.stack(
                [
                    mid[0] + s * (px + 0.03 + 0.008 * np.sin(y * 4 + sd)),
                    mid[1] + np.linspace(-0.90, 0.70, 26),
                    zb + 0.135 + 0.010 * np.cos(y * 3 + s),
                ],
                -1,
            ),
            np.linspace(0.026, 0.021, 26) * (1 + 0.05 * np.sin(np.arange(26) * 1.9)),
            'pole',
            (1, 0.95, 0.9),
            14,
        )
        for k, d in enumerate((-0.50, -0.17, 0.12, 0.36)):
            K.box(
                m,
                (0.020, 0.09 + 0.02 * rg.random(), 0.40),
                'wood',
                K.R3(0, s * (20 + rg.uniform(-2, 2)), rg.uniform(-2, 2)),
                (mid[0] + s * (px + 0.128), mid[1] + d, zb - 0.035),
                (0.95, 0.88, 0.8),
                warp=0.003,
                seed=k + sd,
            )
    pole = lambda s: np.array(
        [
            (mid[0] + s * (px + 0.03) + 0.028 * math.cos(a), zb + 0.135 + 0.028 * math.sin(a))
            for a in np.linspace(0, 6.28, 12)
        ]
    )
    for d in (-0.82, -0.12, 0.60):  # Cross ropes between the two poles
        a = pole(1)
        b = pole(-1)
        h = hull2(np.vstack([a, b]))
        h = h + nrm(h - h.mean(0)) * 0.006
        q = np.c_[h[:, 0], np.full(len(h), mid[1] + d), h[:, 1]]
        q = np.vstack([q, q[:1]])
        for k in range(3):
            K.rope(m, q + [0, (k - 1) * 0.017, 0], 0.007)
    # ---- Large side bales
    fl = lambda s, z: (lambda h: abs(h[0].x - mid[0]) if h[0] else 0.42)(
        bv.ray_cast(Vector((mid[0], mid[1] - 0.05, z)), Vector((s, 0, 0)))
    )
    BG = {
        'walk': [
            (
                'b1',
                (0.42, 1.14, 0.70),
                [(1, -0.27, 0.022), (1, 0.25, 0.022), (2, 0.02, 0.018)],
                'burlap',
                (0.50, 0.44, 0.36),
            ),
            (
                'b2',
                (0.40, 1.08, 0.68),
                [(1, -0.24, 0.022), (1, 0.27, 0.022), (2, -0.03, 0.018)],
                'hemp',
                (0.52, 0.47, 0.40),
            ),
        ],
        'stand': [
            ('b3', (0.45, 1.15, 0.74), [(1, -0.30, 0.02), (1, 0, 0.02), (1, 0.30, 0.02)], 'goathair', (1.0, 0.95, 0.9)),
            (
                'b4',
                (0.43, 1.10, 0.70),
                [(1, -0.28, 0.02), (1, 0.02, 0.02), (1, 0.31, 0.02)],
                'goathair',
                (1.5, 1.2, 0.9),
            ),
        ],
        'kneel': [
            ('b5', (0.38, 1.0, 0.58), [(1, -0.24, 0.022), (1, 0.24, 0.022)], 'hemp', (0.44, 0.37, 0.28)),
            (
                'b6',
                (0.40, 1.04, 0.60),
                [(1, -0.25, 0.022), (1, 0.25, 0.022), (2, 0, 0.018)],
                'burlap',
                (0.40, 0.35, 0.30),
            ),
        ],
    }[name]
    for s, (key, size, bands, mt, ti) in zip((1, -1), BG):
        zc = zb + 0.10 - size[2] / 2
        fx = fl(s, zc)
        tilt = s * rg.uniform(-5, -2)
        bx = mid[0] + s * (max(fx, px) + 0.055 + size[0] / 2)
        by = mid[1] - 0.10 + rg.uniform(-0.03, 0.03)
        Rm = K.R3(rg.uniform(-3, 3), tilt, rg.uniform(-3, 3))
        _, bV = bale(
            m, key, size, bands, mt, ti, Rm, (bx, by, zc), seed=sd * 7 + (s > 0), pressure=4, slack=0.07, shrink=0.22
        )
        w = bV @ Rm.T + [bx, by, zc]
        q = K.cloth_bag(key, size)[1]
        for d in (-0.36, 0.34):  # Ropes slinging the bales from the poles
            P = section(w, q, 1, by + d * size[1] / 1.0)
            if len(P) < 6:
                continue
            pth = ringhull(P, 1, 0.006, pole(s))
            K.rope(m, pth, 0.010)
            K.rope(m, pth + [0, 0.021, 0], 0.010)
        for d in (0.0,):
            P = section(w, q, 1, by + d)
            pth = ringhull(P, 1, 0.006, pole(s))
            K.rope(
                m,
                pth + np.c_[np.zeros(len(pth)), 0.10 * np.sin(np.linspace(0, 6.28, len(pth))), np.zeros(len(pth))],
                0.007,
            )
    # ---- On top: carpet rolls, silk bundles
    ztop = zb + 0.165
    if name == 'walk':
        rolled(
            m,
            1.18,
            0.090,
            'carpet',
            (0.95, 0.95, 0.95),
            K.R3(2, 0, 2.5),
            (mid[0] + px + 0.16, mid[1] - 0.10, ztop + 0.10),
            1,
        )
        rolled(
            m,
            1.05,
            0.085,
            'felt',
            (0.60, 0.54, 0.46),
            K.R3(0, 0, -2),
            (mid[0] - px - 0.15, mid[1] - 0.04, ztop + 0.075),
            2,
        )
        silk_stack(m, (3, 2), 0.62, 0.047, K.R3(0, 0, 3), (mid[0], mid[1] - 0.125, ztop - 0.012), 3)
        waterskin(m, 0.46, 0.19, K.R3(8, 0, 0), (mid[0] + px + 0.33, mid[1] + 0.60, zb - 0.18), 4)
        K.rope(
            m,
            [
                (mid[0] + px + 0.03, mid[1] + 0.63, zb + 0.15),
                (mid[0] + px + 0.16, mid[1] + 0.62, zb + 0.10),
                (mid[0] + px + 0.33, mid[1] + 0.60, zb + 0.02),
            ],
            0.006,
        )
        ewer(m, K.R3(12, 0, 30), (mid[0] - px - 0.32, mid[1] + 0.62, zb - 0.30), s=1.05)
        K.rope(
            m,
            [
                (mid[0] - px - 0.03, mid[1] + 0.62, zb + 0.15),
                (mid[0] - px - 0.22, mid[1] + 0.63, zb + 0.10),
                (mid[0] - px - 0.32, mid[1] + 0.60, zb - 0.02),
            ],
            0.005,
        )
    if name == 'stand':
        bale(
            m,
            'b7',
            (0.62, 0.36, 0.30),
            [(0, -0.17, 0.02), (0, 0.17, 0.02)],
            'hemp',
            (0.72, 0.61, 0.46),
            K.R3(0, 0, 4),
            (mid[0], mid[1] - 0.125, ztop + 0.10),
            seed=71,
            pressure=5,
        )
        rolled(
            m,
            1.15,
            0.095,
            'carpet',
            (1.1, 1.0, 0.9),
            K.R3(0, 0, -2),
            (mid[0] - px - 0.17, mid[1] - 0.08, ztop + 0.09),
            5,
        )
        silk_stack(m, (3, 2, 1), 0.60, 0.045, K.R3(0, 0, 90), (mid[0] + px + 0.17, mid[1] - 0.14, ztop - 0.01), 6)
        waterskin(m, 0.5, 0.2, K.R3(5, 0, 0), (mid[0] - px - 0.36, mid[1] + 0.62, zb - 0.20), 7, (0.75, 0.62, 0.5))
        K.rope(
            m,
            [
                (mid[0] - px - 0.03, mid[1] + 0.63, zb + 0.15),
                (mid[0] - px - 0.2, mid[1] + 0.62, zb + 0.10),
                (mid[0] - px - 0.36, mid[1] + 0.62, zb + 0.03),
            ],
            0.006,
        )
    if name == 'kneel':
        silk_stack(m, (4, 3), 0.62, 0.046, K.R3(0, 0, -3), (mid[0], mid[1] - 0.125, ztop - 0.012), 9)
        rolled(
            m,
            1.10,
            0.09,
            'felt',
            (0.62, 0.50, 0.38),
            K.R3(0, 0, 2),
            (mid[0] + px + 0.15, mid[1] - 0.06, ztop + 0.08),
            8,
        )
        waterskin(m, 0.44, 0.18, K.R3(5, 0, 0), (mid[0] + px + 0.33, mid[1] + 0.60, zb - 0.16), 9)
        K.rope(
            m,
            [
                (mid[0] + px + 0.03, mid[1] + 0.63, zb + 0.15),
                (mid[0] + px + 0.18, mid[1] + 0.62, zb + 0.10),
                (mid[0] + px + 0.33, mid[1] + 0.60, zb + 0.03),
            ],
            0.006,
        )

    # ---- Girth, breast strap, breeching
    def ray(o, d, off):
        h = bv.ray_cast(Vector(o), Vector(d))
        return (np.array(h[0]) + nrm(np.array(d)) * off) if h[0] else None

    for d in ((-0.13, 0.16) if name != 'kneel' else (-0.13,)):
        pts = (
            [(mid[0] + px + 0.05, mid[1] + d, zb + 0.12)]
            + [
                ray((mid[0], mid[1] + d, ax[2]), (math.sin(a), 0, math.cos(a)), 0.020)
                for a in np.linspace(1.0, 2 * math.pi - 1.0, 34)
            ]
            + [(mid[0] - px - 0.05, mid[1] + d, zb + 0.12)]
        )
        q = np.array([p for p in pts if p is not None])
        [K.rope(m, q + [0, k * 0.022, 0], 0.009) for k in (0, 1)]
    ch = J['chs']
    o = (ch[0], ch[1] + 0.05, ch[2] - 0.27 if name != 'kneel' else ch[2] - 0.12)
    pts = (
        [(mid[0] + px + 0.03, mid[1] - 0.84, zb + 0.12)]
        + [ray(o, (math.sin(a), -math.cos(a), 0.10 * abs(math.sin(a))), 0.026) for a in np.linspace(1.02, -1.02, 24)]
        + [(mid[0] - px - 0.03, mid[1] - 0.84, zb + 0.12)]
    )
    q = K.spline(np.array([p for p in pts if p is not None])[::2], 0.02)
    K.tube(m, q, 0.013, 'leather', (0.75, 0.65, 0.55), 10, flat=(0.42, 1.35))
    o = (J['pel'][0], J['pel'][1] - 0.25, J['pel'][2] - 0.10)
    pts = (
        [(mid[0] + px + 0.03, mid[1] + 0.62, zb + 0.12)]
        + [ray(o, (math.sin(a), math.cos(a), -0.02 - 0.10 * math.cos(a)), 0.026) for a in np.linspace(1.1, -1.1, 26)]
        + [(mid[0] - px - 0.03, mid[1] + 0.62, zb + 0.12)]
    )
    q = K.spline(np.array([p for p in pts if p is not None])[::2], 0.02)
    K.tube(m, q, 0.012, 'leather', (0.8, 0.7, 0.6), 10, flat=(0.42, 1.3))
    # ---- Halter: draw the lines in the rest pose, then carry them to the current pose
    dz = B.ZK * (1 - B.LEG)
    N = B.normals(V, F)

    def onhead(P, off=0.007):
        out = []
        for p in P:
            h = Rb.find_nearest(Vector(p))
            f = F[h[2]]
            a, b, cc = R[f]
            v0, v1, v2 = b - a, cc - a, np.array(h[0]) - a
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
            q = d00 * d11 - d01 * d01
            v = (d11 * d20 - d01 * d21) / q
            w = (d00 * d21 - d01 * d20) / q
            bc = np.array([1 - v - w, v, w])
            out.append(bc @ V[f] + nrm(bc @ N[f]) * off)
        return np.array(out)

    def ring(p0, n, k=40, rmax=1.2):
        """Loop around the head in the plane through p0 with normal n (rest coordinates, p0 given in source y,z)"""
        c0 = np.array([B.head_cx(np.array(p0[0])), p0[0], p0[1] - dz])
        n = nrm(np.array([0, *n]))
        u = np.array([1.0, 0, 0])
        v = np.cross(n, u)
        out = []
        for a in np.linspace(0, 2 * np.pi, k, endpoint=False):
            h = Rb.ray_cast(Vector(c0), Vector(u * math.cos(a) + v * math.sin(a)), rmax)
            if h[0]:
                out.append(np.array(h[0]))
        return np.array(out)

    nb = ring((-3.72, 5.18), (1, 0.12))
    hb = ring((-2.98, 5.12), (1, -0.55))
    rt = {'walk': (0.55, 0.30, 0.22), 'stand': (1, 1, 1), 'kneel': (0.45, 0.42, 0.50)}[name]
    for q in (nb, hb):
        p = onhead(q, 0.008)
        K.rope(m, np.vstack([p, p[:1]]), 0.0075, tint=rt)
    for s in (1, -1):
        pk = lambda q, z: q[np.argmin(np.where((q[:, 0] - B.head_cx(q[:, 1])) * s > 0, abs(q[:, 2] + dz - z), 9))]
        a = pk(nb, 5.02)
        b = pk(hb, 4.90)
        L = np.linspace(a, b, 14)
        L[:, 0] += s * 0.15 * np.sin(np.linspace(0, np.pi, 14))
        K.rope(m, onhead(L, 0.009), 0.0065, tint=rt)
        K.blob(m, (0.024, 0.024, 0.024), 'rope', s + 3, 0.1, 2, 8, np.array(rt) * 0.8, onhead([a], 0.010)[0])
    pg = np.array([B.head_cx(np.array(-4.05)), -4.05, 5.255 - dz])
    a = onhead([pg + [0.3, 0, 0]], 0.0)[0]
    b = onhead([pg - [0.3, 0, 0]], 0.0)[0]
    d = nrm(a - b)
    K.tube(
        m,
        [a + d * 0.030, a + d * 0.022, a, b, b - d * 0.022, b - d * 0.030],
        [0.004, 0.008, 0.005, 0.005, 0.008, 0.004],
        'wood',
        (1.1, 1, 0.85),
        10,
    )
    chin = onhead([(B.head_cx(np.array(-3.95)), -3.95, 4.70 - dz)], 0.03)[0] - np.array([0, 0, 0.05])
    for e in (a + d * 0.012, b - d * 0.012):
        K.rope(m, K.spline([e, (e * 0.5 + chin * 0.5) + d * 0.02 * np.sign((e - chin) @ d), chin], 0.01), 0.0045)
    # Lead rope: hangs from the lower jaw and ties back to the left front pole end
    e = np.array([mid[0] + px + 0.03, mid[1] - 0.86, zb + 0.15])
    lo = {'walk': 0.62, 'stand': 0.70, 'kneel': 0.42}[name]
    k = np.linspace(0, 1, 40)
    q = chin + (e - chin) * k[:, None]
    q[:, 2] -= lo * 4 * k * (1 - k) * (1.05 - 0.35 * k)
    q[:, 0] += 0.22 * np.sin(k * np.pi)
    q[:, 2] = np.maximum(q[:, 2], 0.02)
    K.rope(m, q, 0.0085)
    K.blob(m, (0.05, 0.05, 0.045), 'rope', 5, 0.15, 3, 8, (0.9, 0.9, 0.9), e)
    K.blob(m, (0.034, 0.034, 0.034), 'rope', 6, 0.15, 3, 8, (0.9, 0.9, 0.9), chin)
    # Camel bell
    n2, n3 = J['nk2'], J['nk3']
    o = J['nk2'] * 0.55 + J['nk1'] * 0.45
    t_ = nrm(J['nk2'] - J['nk1'])
    u = nrm(np.cross(t_, [0, 0, 1]))
    v = np.cross(u, t_)
    q = []
    for a in np.linspace(0, 2 * np.pi, 30, endpoint=False):
        h = bv.ray_cast(Vector(o), Vector(u * math.cos(a) + v * math.sin(a)), 0.6)
        if h[0]:
            q.append(np.array(h[0]) + (u * math.cos(a) + v * math.sin(a)) * (0.030 + 0.05 * max(0, -math.sin(a))))
    q = np.array(q)
    K.tube(m, np.vstack([q, q[:1]]), 0.012, 'goathair', (2.2, 0.9, 0.6), 8, flat=(0.5, 1.3))
    lowp = q[q[:, 2].argmin()]
    bell(m, K.R3(0, 0, 20), lowp + [0, -0.005, -0.135], 1.25)
    ob = m.build('camel_' + name + '_load', c)
    Vt, Ft = m.tri_soup()
    print('LOAD', name, 'tris', m.tris(), flush=True)
    return BVHTree.FromPolygons(Vt.tolist(), Ft.tolist())

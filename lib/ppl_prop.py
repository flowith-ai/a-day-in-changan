"""Things people carry: shoulder pole and baskets, sacks, bolts of cloth, bamboo baskets, water jars, bundles. All built directly on the posed person, in world coordinates."""

import numpy as np
import math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import ppl_core as C
import ppl_parts as P
import ppl_mat as M
import ppl_cloth as K


def at0(n, d=0.2, f=0.2):
    return dict(dirt=np.full(n, d), sweat=np.zeros(n), fade=np.full(n, f), seam=np.zeros(n))


def wood():
    return M.plain(
        '旧竹木', (0.30, 0.20, 0.105), 0.55, var=0.45, scale=9.0, stretch=(14, 1.2, 14), bump=0.35, dust=0.25
    )


def rope():
    return M.plain('麻绳', (0.33, 0.255, 0.155), 0.95, var=0.4, scale=260.0, bump=1.0, dust=0.3)


def rope_path(a, b, n=14, sag=0.0, r=0.004):
    t = np.linspace(0, 1, n)[:, None]
    X = np.asarray(a) * (1 - t) + np.asarray(b) * t
    X[:, 2] -= sag * 4 * (t * (1 - t))[:, 0]
    return P.tube(X, r * (1 + 0.10 * np.sin(np.arange(n) * 2.1)), 7)


def lathe(prof, n=40, seed=0, wob=0.012):
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 3)
    return P.revolve(
        prof, n, wob=lambda th, i: wob * (math.sin(2 * th + ph[0]) + 0.5 * math.sin(3 * th + ph[1] + i * 0.4))
    )


def weave(X, uv, n, pitch=0.016, amp=0.0022):
    """Basket wall: horizontal splits woven over and under the stakes, with real relief"""
    c = X.copy()
    th = np.arctan2(X[:, 1], X[:, 0])
    row = np.floor(uv[:, 1] / pitch)
    w = np.cos(th * n / 2 + row * np.pi) * amp + 0.0010 * np.cos(uv[:, 1] / pitch * 2 * np.pi)
    r = np.hypot(X[:, 0], X[:, 1])
    c[:, 0] *= (r + w) / np.maximum(r, 1e-6)
    c[:, 1] *= (r + w) / np.maximum(r, 1e-6)
    return c


def basket(r0=0.17, r1=0.225, h=0.24, seed=0):
    """Bamboo basket: outer wall, inner wall, wrapped rim. Origin at the bottom"""
    k = 16
    ou = [(0.001, 0.0), (r0 * 0.6, 0.0), (r0 * 0.95, 0.002)] + [
        (r0 + (r1 - r0) * (t**0.75) + 0.012 * math.sin(t * math.pi), 0.004 + h * t) for t in np.linspace(0, 1, k)
    ]
    inn = [(r - 0.007, z) for r, z in ou[::-1][:-2]] + [(0.001, 0.012)]
    X, Q, uv = lathe(ou, 96, seed, 0.010)
    X = weave(X, uv, 26)
    X2, Q2, uv2 = lathe(inn, 48, seed, 0.010)
    rm = []
    n = 90
    th = np.linspace(0, 2 * np.pi, n + 1)
    T = P.tube(
        np.stack([(r1) * np.cos(th), (r1) * np.sin(th), h + 0.004 + 0.003 * np.sin(th * 3 + seed)], 1),
        0.0095 * (1 + 0.13 * np.sin(th * n / 2.2)),
        8,
        cap=False,
    )
    X, Q, uv = P.join([(X, Q, uv), (X2, Q2, uv2), T])
    return X, Q, uv


def heap(r, z, h, size=0.036, n=70, seed=0, flat=0.85):
    """Fruit and vegetables heaped to a point: placed one by one, pushing each other apart"""
    rng = np.random.default_rng(seed)
    pts = []
    parts = []
    tries = 0
    while len(pts) < n and tries < 6000:
        tries += 1
        a = rng.uniform(0, 6.28)
        s = size * rng.uniform(0.80, 1.15)
        q = math.sqrt(rng.uniform(0, 1)) * (r - s * 1.05)
        c = np.array([q * math.cos(a), q * math.sin(a), z + h * (1 - (q / r) ** 1.6) + rng.uniform(-0.012, 0.012)])
        if all(np.linalg.norm(c - p) > (s + t) * 0.80 for p, t in pts):
            pts.append((c, s))
    for i, (c, s) in enumerate(pts):
        R = C.euler(*rng.uniform(-60, 60, 3))
        X, Q = P.ellipsoid([0, 0, 0], np.array([s, s, s * flat * 1.25]), n=(12, 8))
        t = X[:, 2] / s
        X[:, :2] *= (1 - 0.16 * np.clip(t, -1, 1))[:, None]
        parts.append((X @ R.T + c, Q, np.c_[np.full(len(X), rng.random()), X[:, 2] * 8]))
    return P.join(parts)


def cover(p, o, r, z, h, mat, name, seed=0, side=0.62):
    """Cloth over the basket mouth: actually draped and hanging"""
    E, Qe = P.ellipsoid([0, 0, z], np.array([r * 0.92, r * 0.92, h]), n=(28, 14))
    th = np.linspace(0, 2 * np.pi, 49)
    T, Qt, _ = P.tube(np.stack([r * np.cos(th), r * np.sin(th), np.full(49, z)], 1), 0.010, 6, cap=False)
    X, Q, _ = P.join([(E + 0.010 * np.sin(E[:, :1] * 70 + seed) * np.sin(E[:, 1:2] * 64), Qe), (T, Qt)])
    Q = np.array(Q)
    F = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]].astype(np.int32)
    m = int(side / 2 / 0.011)
    u = np.arange(-m, m + 1) * 0.011
    A = np.stack(np.meshgrid(u, u, indexing='ij'), -1)
    g = K.Grid()
    g.sheet(A[:, ::-1], 0)
    P2, S, Qc = g.done()
    c = K.Cloth()
    a = 0.4 + seed
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q = P2 @ R.T + [0.02, -0.015]
    c.X = np.c_[q, np.full(len(q), z + h + 0.012)]
    K.finish(c, P2, Qc, 0.011, bend=3e-5)
    Y, _ = K.simulate(
        c, [X] * 150, F, np.zeros(len(F), np.int32), thick=0.004, self_d=0.006, fit=4, mu=0.35, damp=0.998
    )
    Y = K.smooth(Y, Qc, 1)
    Y, Qc, uv, at = P.rim(Y, Qc, P2, at0(len(Y), 0.35, 0.4), depth=0.006, th=0.0014)
    P.mesh(f'{p.name}_{name}', Y + o, Qc, p.col, mat, uv, at)


def fruit(name, a, b, rough=0.45):
    """Pears, radishes and the like: each a slightly different color"""
    g = M.N(name)
    u = g.n('SeparateXYZ', {'Vector': g.n('UVMap', uv_map='pat').outputs[0]}).outputs[0]
    oc = g.n('TexCoord').outputs['Object']
    c = g.mix(u, a, b)
    c = g.mix(g.math('MULTIPLY', g.ramp(g.noise(oc, 90.0, 4, 0.6), 0.5, 0.75), 0.45), c, tuple(np.array(b) * 0.45))
    c = g.mix(g.math('MULTIPLY', g.ramp(g.noise(oc, 14.0, 4, 0.6), 0.45, 0.8), 0.35), c, M.DUST)
    return g.done(
        g.n(
            'BsdfPrincipled',
            {
                'Base Color': c,
                'Roughness': rough,
                'Specular IOR Level': 0.35,
                'Subsurface Weight': 0.08,
                'Subsurface Scale': 0.01,
                'Normal': g.n('Bump', {'Height': g.noise(oc, 120.0, 3), 'Strength': 0.25, 'Distance': 0.002}).outputs[
                    0
                ],
            },
        )
    )


def top_at(p, x, y, parts=None):
    """Find the body/clothing surface height by searching from above"""
    T = BVHTree.FromPolygons(*[a.tolist() for a in p._allsolid()])
    r = T.ray_cast(Vector((x, y, 3.0)), Vector((0, 0, -1)), 4.0)
    return r[0][2] if r[0] is not None else None


def add(p, name, parts, mat, smooth=True, d=0.2):
    X, Q, uv = P.join(parts) if isinstance(parts, list) else parts
    return P.mesh(f'{p.name}_{name}', X, Q, p.col, mat, uv, at0(len(X), d), smooth)


def pole(
    p,
    x,
    y0=0.0,
    L=1.72,
    sag=0.05,
    rest=None,
    dirx=0.0,
    basket_z=(0.20, 0.17),
    drop=None,
    contents=('杏', '布'),
    seed=0,
    shift=0.0,
    load='筐',
):
    """Shoulder pole across the shoulder with a basket at each end. x: where it rests on the shoulder; returns the point on the pole at y"""
    z = rest if rest is not None else top_at(p, x, y0) + 0.010
    f = lambda y: np.array([x + dirx * (y - y0), y, z - sag * ((y - y0) / (L / 2)) ** 2 * (1 + 0.10 * np.sign(y - y0))])
    t = np.linspace(-0.5, 0.5, 40) * L + y0 + shift
    pts = np.array([f(y) for y in t])
    w = 0.021 * (1 - 0.35 * np.abs(np.linspace(-1, 1, 40)) ** 2)
    add(
        p,
        '扁担',
        P.tube(pts, w, 12, flat=0.55 if False else 1.0, up=np.array([1.0, 0, 0])),
        M.plain('扁担竹', (0.215, 0.150, 0.082), 0.78, var=0.55, scale=9.0, stretch=(14, 1.2, 14), bump=0.6, dust=0.45),
    )
    bm = M.straw('竹筐', (0.36, 0.255, 0.125), 0.016, dust=0.45)
    rp = rope()
    rs = []
    bs = []
    for i, e in enumerate((-1, 1)):
        yp = y0 + shift + e * (L / 2 - 0.05)
        c = f(yp)
        h = 0.23
        if load == '柴':
            o = np.array([c[0] + 0.006 * e, yp, c[2] - 0.60])
            R = axes([0.12 * e, 1.0, 0.03 * e], [0, 0, 1])
            (X, Q, uv), r_, top = bundle(o, R, seed=seed + i)
            add(p, '柴' + str(i), (X, Q, uv), bark())
            rs.append(r_)
            for a in top:
                rs.append(rope_path(c - np.array([0, 0, 0.012]), a, 12, -0.003))
            rs.append(
                P.tube(
                    np.stack(
                        [
                            c[0] + 0.026 * np.cos(np.linspace(0, 6.28, 14)),
                            np.full(14, yp),
                            c[2] + 0.026 * np.sin(np.linspace(0, 6.28, 14)),
                        ],
                        1,
                    ),
                    0.005,
                    7,
                    cap=False,
                )
            )
            continue
        if True:
            pass
        r1 = 0.215
        zb = basket_z[i]
        o = np.array([c[0], yp, zb])
        X, Q, uv = basket(0.165, r1, h, seed + i)
        bs.append((X + o, Q, uv))
        knot = c - np.array([0, 0, 0.012])
        ring = np.linspace(0, 2 * np.pi, 14)
        rs.append(
            P.tube(
                np.stack(
                    [
                        c[0] + 0.024 * np.cos(ring),
                        np.full(14, yp) + 0.004 * np.sin(ring * 3),
                        c[2] + 0.024 * np.sin(ring),
                    ],
                    1,
                ),
                0.0045,
                7,
                cap=False,
            )
        )
        for a in range(4):
            th = a * np.pi / 2 + 0.6
            e1 = o + np.array([r1 * math.cos(th) * 1.0, r1 * math.sin(th) * 1.0, h])
            rs.append(
                rope_path(
                    knot + np.array([math.cos(th), math.sin(th), 0]) * 0.008, e1 + np.array([0, 0, 0.017]), 16, -0.004
                )
            )
            q = (
                [(r1, h + 0.017), (r1 + 0.008, h + 0.0145), (r1 + 0.0135, h + 0.004), (r1 + 0.0095, h - 0.008)]
                + [
                    (0.165 + 0.05 * s**0.75 + 0.012 * math.sin(s * math.pi) + 0.0065, 0.004 + h * s)
                    for s in np.linspace(0.93, 0.03, 14)
                ]
                + [(0.163, -0.004), (0.12, -0.005), (0.0, -0.005)]
            )
            rs.append(
                P.tube(np.array([o + np.array([r * math.cos(th), r * math.sin(th), z]) for r, z in q]), 0.004, 6)
            )  # Ropes go over the basket rim, hug the wall and cradle the bottom
        rs.append(
            P.tube(
                knot + np.array([[0, 0, 0.02], [0.003, 0, 0], [-0.004, 0.002, -0.02], [0, 0, -0.03]]),
                np.array([0.008, 0.012, 0.012, 0.007]),
                8,
            )
        )
        kd = contents[i]
        if kd == '布':
            cover(
                p,
                o,
                r1,
                h,
                0.075,
                M.cloth('筐盖布', M.pal('生麻', '灰', '旧靛', '褐'), 'hemp', seed=seed + 0.5, trans=0.0, dirt=1.0),
                '盖布' + str(i),
                seed + i,
            )
            continue
        X, Q, uv = heap(
            r1 - 0.004,
            h * 0.84,
            0.085,
            dict(梨=0.031, 杏=0.021, 瓜=0.050)[kd],
            dict(梨=95, 杏=210, 瓜=34)[kd],
            seed + i,
        )
        add(
            p,
            '筐里' + str(i),
            (X + o, Q, uv),
            dict(
                梨=lambda: fruit('梨', (0.36, 0.27, 0.09), (0.27, 0.26, 0.09)),
                杏=lambda: fruit('杏', (0.45, 0.22, 0.055), (0.42, 0.28, 0.08)),
                瓜=lambda: fruit('瓜', (0.13, 0.16, 0.055), (0.22, 0.21, 0.07)),
            )[kd](),
        )
    if bs:
        add(p, '筐', bs, bm)
    add(p, '筐绳', rs, rp)
    return f


def sack(c, R, size=(0.20, 0.36, 0.13), seed=0, n=(56, 44)):
    """Sack full of grain: flat pillow shape. The -y end is gathered and tied with a tuft of cloth showing, the +y end is sewn flat; the weight slumps the fabric into folds"""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 8)
    a, b = n
    X = []
    uv = []
    vs = list(np.linspace(1, -1, b + 1)) + [-1.05, -1.10, -1.16, -1.21, -1.25]
    for v in vs:
        g = np.clip((-v - 0.70) / 0.30, 0, 1)
        g = g * g * (3 - 2 * g)
        fl = np.clip((-v - 1.03) / 0.22, 0, 1)
        e = np.clip((v - 0.80) / 0.20, 0, 1)
        for j in range(a):
            th = 2 * np.pi * j / a
            sq = (1 - abs(max(min(v, 1), -1)) ** 4.5) ** 0.5
            cx = math.copysign(abs(math.cos(th)) ** 0.75, math.cos(th))
            cz = math.copysign(abs(math.sin(th)) ** 0.9, math.sin(th))
            x = size[0] * cx * (0.88 + 0.12 * sq)
            z = size[2] * cz * ((1 - e**2) * 0.97 + 0.03) * (1 - 0.25 * max(-v, 0) ** 3)
            w = (
                0.010 * math.sin(3 * th + ph[0] + v * 2)
                + 0.007 * math.sin(5 * v * 3 + ph[1] + th)
                + 0.005 * math.sin(9 * th + ph[2] + v * 7) * min(v * v, 1)
                + 0.004 * math.sin(17 * th + ph[3]) * min(abs(v) ** 3, 1)
            )
            r = 0.021 + 0.030 * fl
            pl = 1 + (0.10 + 0.22 * fl) * math.sin(9 * th + ph[4] + 2 * fl) + 0.08 * math.sin(4 * th + ph[5])
            x = x * (1 + w * 3) * (1 - g) + g * r * math.cos(th) * pl
            z = z * (1 + w * 4) * (1 - g) + g * r * 0.8 * math.sin(th) * pl
            fold = (g * (1 - g) * 4) * 0.010 * math.sin(15 * th + ph[6])
            rr = math.hypot(x, z) + 1e-6
            X.append((x * (1 + fold / rr), v * size[1] * (1 + 0.02 * math.cos(2 * th) * (1 - g)), z * (1 + fold / rr)))
            uv.append((th * size[0] * 0.8, v * size[1]))
    m = len(vs)
    Q = [
        (i * a + j, (i + 1) * a + j, (i + 1) * a + (j + 1) % a, i * a + (j + 1) % a)
        for i in range(m - 1)
        for j in range(a)
    ]
    Q += [(j, j + 1, a - 1 - j - 1, a - 1 - j) for j in range(a // 2 - 1)]
    k = (m - 1) * a
    Q += [(k + j, k + a - 1 - j, k + a - 2 - j, k + j + 1) for j in range(a // 2 - 1)]
    X = np.array(X)
    return X @ np.asarray(R).T + np.asarray(c), Q, np.array(uv)


def bolt(c, R, L=0.52, r=0.045, flat=0.62, seed=0, n=36):
    """A rolled bolt of cloth: a flattened roll, layered edges at both ends, a loose unpressed tail outside"""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 3)
    parts = []
    X = []
    uv = []
    m = 14
    for i in range(m):
        y = (-0.5 + i / (m - 1)) * L
        for j in range(n):
            th = 2 * np.pi * j / n
            q = r * (
                1
                + 0.035 * math.sin(2 * th + ph[0] + y * 5)
                + 0.016 * math.sin(5 * th + ph[1] + y * 9)
                + 0.05 * max(0, math.cos(th - 1.1 - 0.25 * y)) ** 40
                + 0.012 * math.sin(y * 47 + ph[2] + th)
            )
            X.append((q * math.cos(th), y, q * math.sin(th) * flat))
            uv.append((th * r, y))
    Q = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(m - 1)
        for j in range(n)
    ]
    parts.append((np.array(X), Q, np.array(uv)))
    for e in (-1, 1):  # Ends: rings of recessed cloth edges
        rr = np.linspace(1, 0.04, 16)
        Y = []
        u2 = []
        for a, q in enumerate(rr):
            for j in range(n):
                th = 2 * np.pi * j / n
                Y.append(
                    (
                        r * q * math.cos(th),
                        e * (L / 2 - (0.0035 if a % 2 else 0.0) * (a > 0)),
                        r * q * math.sin(th) * flat,
                    )
                )
                u2.append((q * r, th * r))
        Qe = [
            (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)[::e]
            for i in range(15)
            for j in range(n)
        ]
        parts.append((np.array(Y), Qe, np.array(u2)))
    X, Q, uv = P.join(parts)
    return X @ np.asarray(R).T + np.asarray(c), Q, uv


def palm_pt(p, s, d=0.085, n=0.028):
    """Palm position and axes (final pose)"""
    D, q = p.R.fk[-1]
    i = p.b.bi['hand_' + s]
    f, nn = C.hand_axes(p.b, s)
    f = D[i] @ f
    nn = D[i] @ nn
    return q[i] + f * d * p.k + nn * n * p.k, f, nn


def wrist(pt, fing, palm, k=1.0, d=0.085, n=0.028):
    return np.asarray(pt) - C.unit(fing) * d * k - C.unit(palm) * n * k


def axes(y, z):
    """Placement matrix with y as the long axis and z as thickness (column vectors)"""
    y = C.unit(y)
    z = np.asarray(z, float)
    z = C.unit(z - y * (z @ y))
    return np.stack([np.cross(y, z), y, z], 1)


def bundle(c, R, L=0.74, r=0.145, n=44, seed=0):
    """A bundle of firewood: branches of uneven thickness and length, slightly bent and scarred, tied with two ropes. Branches push apart until none intersect, ropes sit outside the outermost ones. Returns (wood), (ropes), and the points on top of the two ropes where carrying cords can be tied"""
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(seed)
    m = 15
    ys = np.linspace(-0.56, 0.56, m) * L
    pts = []
    k = 0
    while len(pts) < n and k < 9000:
        k += 1
        a = rng.uniform(0, 6.28)
        s = rng.uniform(0.0075, 0.019)
        q = math.sqrt(rng.uniform(0, 1)) * (r - s)
        p = np.array([q * math.cos(a), q * math.sin(a) * 0.86])
        if all(np.hypot(*(p - o)) > (s + t) * 0.97 for o, t in pts):
            pts.append((p, s))
    n = len(pts)
    A = np.array([p for p, _ in pts])
    S0 = np.array([s for _, s in pts])
    t = ys / L
    e0 = -0.5 * rng.uniform(0.84, 1.06, n) + rng.uniform(-0.05, 0.05, n)
    e1 = 0.5 * rng.uniform(0.84, 1.06, n) + rng.uniform(-0.05, 0.05, n)
    rad = S0[:, None] * np.linspace(1.08, 0.84, m)[None] * (1 + np.clip(0.09 * rng.normal(0, 1, (n, m)), -0.16, 0.16))
    rad[::2] = rad[::2, ::-1]
    w = np.cumsum(rng.normal(0, 0.0040, (n, m, 2)), 1)
    w -= w.mean(1, keepdims=True)
    bend = rng.normal(0, 0.013, (n, 2))
    X = A[:, None] * (1 + 0.10 * (2 * np.abs(t))[None, :, None]) + bend[:, None] * (4 * t * t - 0.4)[None, :, None] + w
    X0 = X.copy()
    iu, ju = np.triu_indices(n, 1)
    tie = np.exp(-(((np.abs(t) - 0.24) / 0.10) ** 2))
    for it in range(
        700
    ):  # Squeeze: two sticks touching in a cross-section each give way by half; pull in where the ropes are; keep each one smooth
        X[:, 1:-1] += (
            0.12 * (0.5 * (X[:, :-2] + X[:, 2:]) - X[:, 1:-1]) - 0.12 * (0.5 * (X0[:, :-2] + X0[:, 2:]) - X0[:, 1:-1])
            if it < 600
            else 0
        )
        if it < 600:
            X *= (1 - 0.0035 * tie)[None, :, None]
        d = X[iu] - X[ju]
        g = np.linalg.norm(d, axis=2)
        o = np.maximum((rad[iu] + rad[ju]) * 1.03 + 0.0004 - g, 0)
        u = d / np.maximum(g, 1e-6)[..., None]
        D = np.zeros_like(X)
        C_ = np.zeros((n, m))
        np.add.at(D, iu, u * o[..., None] * 0.5)
        np.add.at(D, ju, -u * o[..., None] * 0.5)
        np.add.at(C_, iu, o > 0)
        np.add.at(C_, ju, o > 0)
        X += D / np.maximum(C_, 1)[..., None] * 1.5
    d = np.linalg.norm(X[iu] - X[ju], axis=2) - (rad[iu] + rad[ju])
    print('  firewood bundle', n, 'sticks, tightest gap %.1f mm' % (d.min() * 1000), flush=True)
    parts = []
    ip = lambda y, V: np.stack([np.interp(y, ys, V[:, q]) for q in range(V.shape[1])], 1)
    for i in range(n):
        y = np.r_[e0[i] * L, ys[(ys > e0[i] * L + 0.012) & (ys < e1[i] * L - 0.012)], e1[i] * L]
        q = ip(y, np.c_[X[i], rad[i]])
        T = P.tube(np.c_[q[:, 0], y, q[:, 1]], q[:, 2], 7)
        parts.append((T[0] @ np.asarray(R).T + c, T[1], np.c_[T[2][:, 0] + rng.uniform(0, 9), T[2][:, 1]]))
    ro = []
    top = []
    th = np.linspace(0, 2 * np.pi, 15)[:-1]
    rr = 0.0050
    for y in (-0.24 * L, 0.24 * L):
        Z = []
        for dy in (-0.010, 0, 0.012, 0.022):
            for i in range(n):
                if e0[i] * L < y + dy < e1[i] * L:
                    q = ip(np.array([y + dy]), np.c_[X[i], rad[i]])[0]
                    Z.append(q[:2] + (q[2] + rr + 0.0006) * np.stack([np.cos(th), np.sin(th)], 1))
        Z = np.concatenate(Z)
        H = Z[ConvexHull(Z).vertices]
        H = np.r_[H, H[:1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]
        q = np.linspace(0, s[-1], 72)
        H = np.stack([np.interp(q, s, H[:, 0]), np.interp(q, s, H[:, 1])], 1)
        for d in (0, 0.0115):
            T = P.tube(np.c_[H[:, 0], np.full(len(H), y + d), H[:, 1]], rr, 6, cap=False)
            ro.append((T[0] @ np.asarray(R).T + c, T[1], T[2]))
        up = H[np.argmax(H[:, 1] - 0.6 * np.abs(H[:, 0]))]
        top.append(np.array([up[0], y + 0.006, up[1] + 0.004]) @ np.asarray(R).T + c)
        kn = P.tube(
            np.array(
                [
                    [up[0] - 0.012, y + 0.006, up[1] + 0.001],
                    [up[0], y + 0.007, up[1] + 0.006],
                    [up[0] + 0.013, y + 0.004, up[1] + 0.001],
                ]
            ),
            np.array([0.006, 0.0085, 0.006]),
            8,
        )
        ro.append((kn[0] @ np.asarray(R).T + c, kn[1], kn[2]))
    return P.join(parts), P.join(ro), top


def bark():
    return M.plain('柴', (0.165, 0.120, 0.080), 0.9, var=0.6, scale=22.0, stretch=(5, 0.8, 5), bump=1.0, dust=0.45)


def jar(h=0.26, r=0.125, seed=0, mouth=0.055):
    """Pottery jar: throwing rings, rim"""
    prof = [(0.001, 0), (r * 0.62, 0), (r * 0.66, 0.006)]
    for t in np.linspace(0.04, 1, 26):
        prof.append(
            (
                (
                    r * (0.64 + 0.36 * math.sin(min(1, t * 1.55) * math.pi / 2))
                    if t < 0.62
                    else mouth + (r - mouth) * math.cos((t - 0.62) / 0.38 * math.pi / 2) ** 0.8
                ),
                h * t,
            )
        )
    prof += [
        (mouth * 1.02, h * 1.03),
        (mouth * 1.28, h * 1.075),
        (mouth * 1.30, h * 1.09),
        (mouth * 1.12, h * 1.095),
        (mouth * 0.9, h * 1.05),
        (mouth * 0.85, h * 0.95),
        (mouth * 1.4, h * 0.8),
    ]
    return lathe(prof, 40, seed, 0.012)


def pottery(name='灰陶', c=(0.20, 0.185, 0.165)):
    return M.plain(name, c, 0.8, var=0.28, scale=11.0, stretch=(1, 1, 6), bump=0.35, dust=0.35)


def stick(p, a, b, r=0.013, seed=0, name='拐杖'):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 24)[:, None]
    w = np.cumsum(rng.normal(0, 0.0028, (24, 3)), 0)
    w -= w[0] * (1 - t) + w[-1] * t
    X = np.asarray(a) * (1 - t) + np.asarray(b) * t + w
    add(
        p,
        name,
        P.tube(X, r * (1 + 0.10 * np.sin(np.arange(24) * 1.7 + seed)) * np.linspace(0.82, 1.12, 24), 10),
        wood(),
    )

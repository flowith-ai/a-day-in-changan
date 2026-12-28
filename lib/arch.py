"""Building parts and house types for Tang market shops. See docs/evidence.md for the sources.
A house's origin is on the ground at the middle of the front column row; the front faces -Y and the body extends toward +Y. Each house type returns (MB, list of goods positions).
"""

import numpy as np
import math
import mb as B
from mb import MB, beam, log, grid, wall, mat4, noise3, nrm, TEX

R = lambda a, b: float(B.rng.uniform(a, b))


# ---------- Tiles ----------
def _tube(L=0.36, r=0.066, th=0.015, n=8):
    m = MB()
    a = np.linspace(0, np.pi, n + 1)
    rr = np.array([r * 0.93, r, r])
    y = np.array([0, 0.03, L])
    V = np.stack([np.stack([-q * np.cos(a), np.full(n + 1, yy), q * np.sin(a)], 1) for q, yy in zip(rr, y)]).reshape(
        -1, 3
    )
    k = n + 1
    F = [(i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1) for i in range(2) for j in range(n)]
    U = [[(V[q][0], V[q][1]) for q in f] for f in F]
    m.add(V, F, U, 'tile', 0.5, True)
    q = r - th
    W = np.concatenate(
        [
            np.stack([-r * np.cos(a), np.full(k, L), r * np.sin(a)], 1),
            np.stack([-q * np.cos(a), np.full(k, L), q * np.sin(a)], 1),
        ]
    )
    F = [(j, k + j, k + j + 1, j + 1) for j in range(n)]
    m.add(W, F, [[(W[p][0], W[p][2]) for p in f] for f in F], 'tile')
    return m


def _pan(L=0.36, w=0.25, sag=0.042, th=0.016, n=6, flip=False):
    m = MB()
    x = np.linspace(-0.5, 0.5, n + 1)
    z = sag * (4 * x * x) * (1 if not flip else -1) + (sag if flip else 0)
    k = n + 1
    V = np.concatenate(
        [np.stack([x * w * (0.94 if i == 0 else 1), np.full(k, yy), z], 1) for i, yy in enumerate((0, L))]
        + [np.stack([x * w, np.full(k, L), z - th], 1)]
    )
    F = [(j, k + j, k + j + 1, j + 1) for j in range(n)]
    m.add(V, F, [[(V[q][0], V[q][1]) for q in f] for f in F], 'tile', 0.5, True)
    F = [(k + j, 2 * k + j, 2 * k + j + 1, k + j + 1) for j in range(n)]
    m.add(V, F, [[(V[q][0], V[q][2]) for q in f] for f in F], 'tile')
    return m


def _wadang(r=0.068):
    """Lotus eaves tile end: rim, eight petals, central seed pod. Faces +Y."""
    m = MB()
    n = 32
    a = np.arange(n) / n * 2 * np.pi
    pr = [(1, 0), (1, 0.012), (0.86, 0.013), (0.80, 0.004), (0.70, 0.0045)]
    rs = []
    for q, h in pr:
        rs.append(np.stack([q * r * np.cos(a), np.full(n, h), q * r * np.sin(a)], 1))
    pet = 0.5 + 0.5 * np.abs(np.cos(a * 4))
    for q, h in ((0.55, 0.011), (0.36, 0.010)):
        rs.append(np.stack([q * r * np.cos(a), h * pet * 0.9 + 0.003, q * r * np.sin(a)], 1))
    for q, h in ((0.25, 0.003), (0.2, 0.012), (0.001, 0.013)):
        rs.append(np.stack([q * r * np.cos(a), np.full(n, h), q * r * np.sin(a)], 1))
    V = np.concatenate(rs)
    F = [
        (i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n)
        for i in range(len(rs) - 1)
        for j in range(n)
    ]
    m.add(V, F, [[(V[q][0], V[q][2]) for q in f] for f in F], 'tile', 0.5, True)
    return m


TUBE, PAN, PANR, DANG = _tube(), _pan(), _pan(flip=True), _wadang()
PITCH = 0.235


class Slope:
    """One roof slope. o=midpoint of the eave (tile underside), s=direction along the eave, d=horizontal direction into the house, z(q)=height gain at horizontal distance q from the eave."""

    def __init__(S, o, s, d, zf, lift=None):
        S.o = np.asarray(o, float)
        S.s = np.asarray(s, float)
        S.d = np.asarray(d, float)
        S.zf = zf
        S.lift = lift or (lambda s, q: 0 * q)

    def P(S, s, q, off=0.0):
        s = np.asarray(s, float)
        q = np.asarray(q, float)
        s, q = np.broadcast_arrays(s, q)
        e = 0.01
        dz = (S.zf(q + e) - S.zf(q - e)) / (2 * e)
        c = 1 / np.sqrt(1 + dz * dz)
        N = np.stack([-S.d[0] * dz * c, -S.d[1] * dz * c, c], -1)
        Q = S.o + S.s * s[..., None] + S.d * q[..., None]
        Q[..., 2] += S.zf(q) + S.lift(s, q)
        return Q + N * np.asarray(off)[..., None] if np.ndim(off) else Q + N * off

    def M(S, s, q, off, tilt=0.0, yaw=None):
        """Tile local frame: Y down the slope, Z along the upward normal."""
        e = 0.02
        Q = S.P(s, q, off)
        T = S.P(s, np.asarray(q) - e, off) - Q
        T /= np.linalg.norm(T, axis=-1, keepdims=True)
        X0 = np.broadcast_to(np.cross(S.s, (0, 0, 1.0)), T.shape)
        W = np.broadcast_to(S.s, T.shape)
        Z = np.cross(W, T)
        Z = np.where(Z[..., 2:] < 0, -Z, Z)
        X = np.cross(T, Z)
        tilt = np.broadcast_to(tilt, Q.shape[:-1])[..., None]
        T2 = T * np.cos(tilt) + Z * np.sin(tilt)
        Z2 = Z * np.cos(tilt) - T * np.sin(tilt)
        if yaw is not None:
            y = yaw[..., None]
            T3 = T2 * np.cos(y) + X * np.sin(y)
            X = X * np.cos(y) - T2 * np.sin(y)
            T2 = T3
        return mat4(X, T2, Z2, Q)


def tiles(mb, S, half, qmax, kind='tube', ends=True, wear=1.0, sag=None, smin=None):
    """qmax(s): how far up each tile row can go. kind: tube=round and flat tiles, pan=flat tiles laid concave and convex."""
    n = int(2 * half / PITCH)
    ss = (np.arange(n + 1) - n / 2) * PITCH
    pm = []
    pv = []
    tm = []
    tv = []
    wm = []
    wv = []
    base = R(0.25, 0.6)

    def var(s, q, k):
        N = noise3(np.stack([s * 0.9, q * 0.9, np.full_like(q, base * 30)], -1), 1.3)[:, 0]
        return np.clip(
            base + 0.28 * N + B.rng.normal(0, 0.15, len(q)) + (B.rng.uniform(size=len(q)) < 0.03) * 0.3, 0, 1
        )

    for i, s in enumerate(ss):
        for typ in ('pan', 'cap'):
            s0 = s + (PITCH / 2 if typ == 'pan' else 0)
            if abs(s0) > half:
                continue
            top = qmax(s0)
            if top < 0.2:
                continue
            ex = (0.175 if typ == 'pan' else (0.335 if kind == 'tube' else 0.2)) * 0.93
            q = np.arange(-0.0, top - 0.12, ex)
            if not len(q):
                continue
            m = len(q)
            qq = q + (0.36 * 0.93)
            jit = lambda a: B.rng.normal(0, a * wear, m)
            slip = (B.rng.uniform(size=m) < 0.012 * wear) * B.rng.uniform(0.03, 0.09, m)
            M = S.M(
                np.full(m, s0) + jit(0.004),
                qq - slip + jit(0.006),
                (0.016 if typ == 'pan' else 0.036 if kind == 'tube' else 0.05) + jit(0.003),
                tilt=(0.055 if typ == 'pan' else 0.015 if kind == 'tube' else 0.05) + jit(0.012),
                yaw=jit(0.022),
            )
            v = var(np.full(m, s0), q, 0)
            (pm if typ == 'pan' else tm).append(M)
            (pv if typ == 'pan' else tv).append(v)
            if ends and typ == 'cap' and kind == 'tube':
                e = M[:1].copy()
                e[:, :3, 3] += e[:, :3, 1] * 0.36 + e[:, :3, 2] * 0.0
                wm.append(e)
                wv.append(v[:1])
    c = np.concatenate
    mb.inst(PAN, c(pm), var=c(pv))
    mb.inst(TUBE if kind == 'tube' else PANR, c(tm), var=c(tv))
    if wm:
        mb.inst(DANG, c(wm), var=c(wv))


def ridge(mb, p, h=0.17, w=0.19, cap=True):
    """Stacked-tile ridge: courses of flat tiles along polyline p, capped with round tiles."""
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    L = d[-1]
    at = lambda x: np.stack([np.interp(x, d, p[:, i]) for i in range(3)], -1)
    k = max(2, int(h / 0.034))
    for i in range(k):
        x = -R(0, 0.2)
        while x < L:
            a, b = max(x, 0), min(x + 0.31, L)
            x += 0.315
            if b - a < 0.05:
                continue
            z = i * 0.034 + 0.012
            ww = w * (1 - 0.12 * i / k)
            o = np.array([0, 0, z + R(-0.002, 0.002)])
            beam(
                mb, at(a) + o, at(b) + o, ww + R(-0.012, 0.012), 0.022, 'tile', ch=0.004, warp=0.0, seg=9, endmat='tile'
            )
    (
        beam(mb, p[0] + (0, 0, h / 2), p[-1] + (0, 0, h / 2), w * 0.72, h * 0.95, 'earth', seg=9, endmat='earth')
        if len(p) == 2
        else None
    )
    if cap:
        x = np.arange(0.0, L - 0.1, 0.335)
        Q = at(x) + (0, 0, h + 0.0)
        T = at(np.minimum(x + 0.2, L)) - at(np.minimum(x + 0.2, L) - 0.1)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        X = np.cross(T, (0, 0, 1.0))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        mb.inst(TUBE, mat4(X, T, np.cross(X, T), Q), var=np.clip(B.rng.normal(0.45, 0.15, len(x)), 0, 1))


# ---------- Bracket sets, doors, windows, railings ----------
def dou(mb, c, w=0.2, h=0.13, d=None, mat='wood', yaw=0):
    d = d or w
    m = MB()
    z = [0, 0.4 * h * 0.35, 0.4 * h * 0.75, 0.4 * h, h]
    f = [0.72, 0.75, 0.86, 1, 1]
    V = []
    F = []
    for zz, k in zip(z, f):
        V += [
            (-w / 2 * k, -d / 2 * k, zz),
            (w / 2 * k, -d / 2 * k, zz),
            (w / 2 * k, d / 2 * k, zz),
            (-w / 2 * k, d / 2 * k, zz),
        ]
    for i in range(4):
        for j in range(4):
            F.append((i * 4 + j, i * 4 + (j + 1) % 4, i * 4 + 4 + (j + 1) % 4, i * 4 + 4 + j))
    F += [(3, 2, 1, 0), (16, 17, 18, 19)]
    s = TEX[mat][0]
    o = B.rng.uniform(0, 5, 2)
    m.add(V, F, [[((V[q][0] + V[q][1]) / s + o[0], V[q][2] / s + o[1]) for q in f] for f in F], mat, R(0, 1))
    mb.merge(m, B.rotz(yaw, c))


def gong(mb, c, ax, L=0.75, h=0.13, w=0.1, mat='wood'):
    """Bracket arm: lower corners of both ends rounded in four facets. c is the center of the underside, ax the direction."""
    ax = nrm(ax)
    sd = np.cross((0, 0, 1.0), ax)
    x = np.r_[
        -L / 2,
        -L / 2 + 0.035,
        -L / 2 + 0.08,
        -L / 2 + 0.14,
        -L / 2 + 0.21,
        0,
        L / 2 - 0.21,
        L / 2 - 0.14,
        L / 2 - 0.08,
        L / 2 - 0.035,
        L / 2,
    ]
    b = np.array([0.58, 0.36, 0.18, 0.06, 0, 0, 0, 0.06, 0.18, 0.36, 0.58]) * h
    V = []
    F = []
    k = len(x)
    for y in (-w / 2, w / 2):
        for i in range(k):
            V += [np.asarray(c) + ax * x[i] + sd * y + (0, 0, b[i]), np.asarray(c) + ax * x[i] + sd * y + (0, 0, h)]
    f = lambda a, i, t: a * 2 * k + i * 2 + t
    for i in range(k - 1):
        F += [
            (f(0, i, 0), f(0, i + 1, 0), f(0, i + 1, 1), f(0, i, 1)),
            (f(1, i + 1, 0), f(1, i, 0), f(1, i, 1), f(1, i + 1, 1)),
            (f(1, i, 0), f(1, i + 1, 0), f(0, i + 1, 0), f(0, i, 0)),
            (f(0, i, 1), f(0, i + 1, 1), f(1, i + 1, 1), f(1, i, 1)),
        ]
    F += [
        (f(1, 0, 0), f(0, 0, 0), f(0, 0, 1), f(1, 0, 1)),
        (f(0, k - 1, 0), f(1, k - 1, 0), f(1, k - 1, 1), f(0, k - 1, 1)),
    ]
    V = np.array(V)
    s = TEX[mat][0]
    o = B.rng.uniform(0, 5, 2)
    t = V - np.asarray(c)
    U = np.stack([t[:, 2] / s + t @ sd / s + o[0], t @ ax / s + o[1]], 1)
    mb.add(V, F, U[np.array(F)], mat, R(0, 1))


def renzi(mb, c, ax, w=0.95, h=0.34, mat='wood'):
    """Inverted-V strut: two legs splayed outward, a common intercolumnar support in Tianbao-era murals."""
    ax = nrm(ax)
    sd = np.cross((0, 0, 1.0), ax)
    t = np.linspace(0, 1, 9)
    for g in (-1, 1):
        x = g * (0.03 + (w / 2 - 0.03) * t**1.35)
        z = h * (1 - t) ** 1.25
        T = np.gradient(np.stack([x, z], 1), axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.stack([-T[:, 1], T[:, 0]], 1) * 0.045
        V = []
        for y in (-0.04, 0.04):
            for q in (-1, 1):
                V.append(
                    np.asarray(c)
                    + ax * (x + q * N[:, 0])[:, None]
                    + sd * y
                    + np.array([0, 0, 1.0]) * (z + q * N[:, 1])[:, None]
                )
        V = np.concatenate(V)
        n = 9
        F = []
        for i in range(n - 1):
            for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)):
                F.append((a * n + i, b * n + i, b * n + i + 1, a * n + i + 1))
        s = TEX[mat][0]
        mb.add(V, F, [[((V[q] @ ax) / s, V[q][2] / s) for q in f] for f in F], mat, R(0, 1))


def lattice(mb, x0, x1, y, z0, z1, mat='wood', back=None):
    """Lattice window: square bars split diagonally, sharp edge facing out."""
    beam(mb, (x0, y, z0 + 0.04), (x1, y, z0 + 0.04), 0.09, 0.08, mat)
    beam(mb, (x0, y, z1 - 0.04), (x1, y, z1 - 0.04), 0.09, 0.08, mat)
    beam(mb, (x0 + 0.04, y, z0), (x0 + 0.04, y, z1), 0.08, 0.09, mat, up=(0, 1, 0))
    beam(mb, (x1 - 0.04, y, z0), (x1 - 0.04, y, z1), 0.08, 0.09, mat, up=(0, 1, 0))
    n = max(3, int((x1 - x0 - 0.16) / 0.098))
    for i in range(n):
        x = x0 + 0.08 + (i + 0.5) * (x1 - x0 - 0.16) / n + R(-0.004, 0.004)
        beam(
            mb,
            (x, y, z0 + 0.08),
            (x + R(-0.004, 0.004), y, z1 - 0.08),
            0.043,
            0.043,
            mat,
            up=(1, 1, 0),
            ch=0.003,
            seg=2,
            caps=(0, 0),
        )
    if back:
        grid(
            mb,
            lambda u, v: np.stack([x0 + u * (x1 - x0), np.full_like(u, y + 0.12), z0 + v * (z1 - z0)], -1),
            1,
            1,
            back,
            x1 - x0,
            z1 - z0,
        )


def boards(mb, x0, x1, y, z0, z1, mat='plank', w=0.24, th=0.035, miss=0.0, lean=0):
    x = x0
    while x < x1 - 0.03:
        ww = min(w * R(0.8, 1.15), x1 - x)
        if x1 - x - ww < 0.06:
            ww = x1 - x
        if R(0, 1) >= miss:
            beam(
                mb,
                (x + ww / 2, y + R(-0.006, 0.006), z0 + R(0, 0.012)),
                (x + ww / 2, y + lean + R(-0.006, 0.006), z1 - R(0, 0.02)),
                ww - 0.006,
                th,
                mat,
                up=(0, 1, 0),
                ch=0.004,
                seg=0.8,
                warp=0.0015,
            )
        x += ww


def door(mb, xc, y, z0, w=1.5, h=2.1, open_=(0.0, 0.0), mat='wood', pl='plank_br'):
    for sx in (-1, 1):
        beam(
            mb,
            (xc + sx * (w / 2 + 0.06), y, z0),
            (xc + sx * (w / 2 + 0.06), y, z0 + h + 0.12),
            0.12,
            0.12,
            mat,
            up=(0, 1, 0),
        )
    beam(mb, (xc - w / 2 - 0.2, y, z0 + h + 0.06), (xc + w / 2 + 0.2, y, z0 + h + 0.06), 0.12, 0.13, mat)
    beam(mb, (xc - w / 2, y, z0 + 0.06), (xc + w / 2, y, z0 + 0.06), 0.1, 0.12, mat)
    for sx, a in zip((-1, 1), open_):
        m = MB()
        lw = w / 2 - 0.01
        boards(m, 0, lw, 0, 0.02, h - 0.02, pl, 0.2, 0.045)
        for z in (0.35, h / 2, h - 0.3):
            beam(m, (0, 0.045, z), (lw, 0.045, z), 0.05, 0.09, mat)
        for z in (0.35, h / 2, h - 0.3):
            for i in range(6):
                stud(m, (lw * (i + 0.5) / 6, -0.024, z))
        M = B.rotz(a * sx if sx > 0 else 0)
        if sx < 0:
            M = B.rotz(a, (xc - w / 2, y + 0.03, z0 + 0.06))
        else:
            Q = np.eye(4)
            Q[0, 0] = -1
            M = B.rotz(-a, (xc + w / 2, y + 0.03, z0 + 0.06)) @ Q
        for i, p in enumerate(m.P):
            if sx > 0:
                m.P[i] = (p[0], p[1][:, ::-1], p[2][:, ::-1], p[3], p[4], p[5])
        mb.merge(m, M)


def stud(mb, c, r=0.022):
    a = np.arange(8) / 8 * 2 * np.pi
    V = (
        [(c[0] + r * np.cos(t), c[1], c[2] + r * np.sin(t)) for t in a]
        + [(c[0] + r * 0.7 * np.cos(t), c[1] - r * 0.6, c[2] + r * 0.7 * np.sin(t)) for t in a]
        + [(c[0], c[1] - r * 0.8, c[2])]
    )
    F = [(i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i) for i in range(8)]
    mb.add(V, F, np.zeros((8, 4, 2)), 'iron', 0.5, True)
    T = [(8 + i, 8 + (i + 1) % 8, 16) for i in range(8)]
    mb.add(V, T, np.zeros((8, 3, 2)), 'iron', 0.5, True)


def rail(mb, p0, p1, h=0.78, mat='wood_red', post=1.35):
    """Single balustrade: posts, handrail, middle rail and base rail, with hooked lattice panels between."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    ax = (p1 - p0) / L
    n = max(1, round(L / post))
    up = np.array([0, 0, 1.0])
    log(mb, p0 - ax * 0.12 + up * h, p1 + ax * 0.12 + up * h, 0.034, mat=mat, seg=1)
    beam(mb, p0 + up * (h * 0.70), p1 + up * (h * 0.70), 0.075, 0.045, mat)
    beam(mb, p0 + up * 0.06, p1 + up * 0.06, 0.085, 0.09, mat)
    for i in range(n + 1):
        p = p0 + ax * L * i / n
        beam(mb, p, p + up * (h + 0.09), 0.085, 0.085, mat, up=ax)
        if i == n:
            break
        a = L / n
        q = lambda x, z: p + ax * (0.05 + x * (a - 0.1)) + up * (0.1 + z * (h * 0.70 - 0.12))
        for (x0, z0), (x1, z1) in [
            ((0, 0.62), (0.36, 0.62)),
            ((0.36, 0.62), (0.36, 0.25)),
            ((0.36, 0.25), (0.72, 0.25)),
            ((0.18, 0), (0.18, 0.36)),
            ((0.18, 0.36), (0.0, 0.36)),
            ((0.54, 1), (0.54, 0.62)),
            ((0.54, 0.62), (1, 0.62)),
            ((0.72, 0.25), (0.72, 0)),
            ((0.86, 0.62), (0.86, 0.25)),
            ((0.86, 0.25), (1, 0.25)),
            ((0.2, 1), (0.2, 0.62)),
        ]:
            beam(mb, q(x0, z0), q(x1, z1), 0.035, 0.035, mat, up=(ax if x0 == x1 else up), ch=0.003, seg=9, caps=(0, 0))
        beam(
            mb, p + ax * a / 2 + up * (h * 0.70), p + ax * a / 2 + up * h, 0.045, 0.045, mat, up=ax, seg=9, caps=(0, 0)
        )


def brickrow(mb, p0, p1, z0, courses, out, mat='brick', ex=0.0):
    """A run of coursed brickwork. out=outward normal. Bricks about 34×17×6 cm (Tang bar bricks)."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    ax = (p1 - p0) / L
    out = nrm(out)
    for c in range(courses):
        x = -(0.17 if c % 2 else 0)
        while x < L - 0.02:
            a, b = max(x, 0), min(x + 0.335, L)
            x += 0.343
            if b - a < 0.05:
                continue
            o = out * (R(-0.006, 0.006) + ex - 0.085) + np.array([0, 0, z0 + c * 0.066 + 0.03])
            beam(
                mb,
                p0 + ax * a + o,
                p0 + ax * b + o,
                0.17,
                0.058,
                mat,
                ch=0.006,
                warp=0,
                seg=9,
                var=float(np.clip(B.rng.normal(0.45, 0.22), 0, 1)),
                endmat=mat,
            )


# ---------- Shopfronts ----------
def gable_roof(mb, W, yf, yb, D, H, rise, kind, ovx=0.5, under='reed', k=0.24):
    """Gable roof. yf/yb are the front and back eave overhangs. Returns a function giving the tile underside height at y."""
    yr = D / 2
    ends = [(-yf, -1), (D + yb, 1)]
    half = W / 2 + ovx
    zeave = H + 0.21 - 0.0
    rs = MB()
    zr = None
    surf = {}
    for ye, sg in ends:
        run = abs(ye - yr)
        ov = run - D / 2
        slope = rise / (D / 2)
        ztop = H + 0.30 + rise
        ze = ztop - slope * run * (1 - 0.0) * 0.93
        zf = lambda q, run=run, ze=ze, ztop=ztop: ztop + (ze - ztop) * ((1 - q / run) + k * (1 - q / run) * (q / run))
        S = Slope((0, ye, 0), (1, 0, 0), (0, -sg, 0), zf)
        surf[sg] = (S, run)
        if kind in ('tube', 'pan'):
            tiles(rs, S, half, lambda s, run=run: run, kind)
        # Roof boarding / reed matting, rafters, eave edge
        q = lambda u: u * run
        grid(
            rs,
            lambda u, v, S=S: S.P((u - 0.5) * 2 * half, 0.0 + v * run, -0.028),
            4,
            10,
            under,
            2 * half,
            run,
            smooth=True,
            flip=(sg < 0),
        )
        n = int(2 * half / 0.235)
        for i in range(n + 1):
            x = -half + 0.06 + i * (2 * half - 0.12) / n + R(-0.012, 0.012)
            a = S.P(x, 0.02 + R(0, 0.02), -0.075)
            b = S.P(x, ov + 0.05, -0.075)
            c = S.P(x, run - 0.03, -0.075)
            rr = R(0.038, 0.046)
            log(rs, a, b, rr * 0.96, rr, 'wood', 9, 0.6, caps=(1, 0))
            log(rs, b, c, rr, rr * 0.95, 'wood', 7, 0.9, caps=(0, 0))
        beam(rs, S.P(-half, 0.03, -0.012), S.P(half, 0.03, -0.012), 0.05, 0.05, 'wood', seg=0.6, warp=0.004)
        if kind == 'thatch':
            thatch(rs, S, half, run)
        # Bargeboard
        for sx in (-1, 1):
            t = np.linspace(0, 1, 9)
            for a, b in zip(t[:-1], t[1:]):
                beam(
                    rs,
                    S.P(sx * (half - 0.01), a * run, -0.12),
                    S.P(sx * (half - 0.01), b * run + 0.012, -0.12),
                    0.035,
                    0.2,
                    'wood',
                    seg=9,
                    var=0.45,
                    caps=(1, 1),
                )
            if kind != 'thatch':
                x = np.arange(0, run - 0.1, 0.31)
                rs.inst(
                    TUBE,
                    S.M(np.full(len(x), sx * (half - 0.05)), x + 0.33, 0.062, tilt=0.015),
                    var=np.clip(B.rng.normal(0.45, 0.15, len(x)), 0, 1),
                )
    ztop = H + 0.30 + rise
    if kind != 'thatch':
        ridge(rs, [(-half + 0.02, yr, ztop + 0.0), (half - 0.02, yr, ztop + 0.0)], h=0.17 if kind == 'tube' else 0.12)
    # Purlins
    for y, z in ((0, H + 0.12), (D, H + 0.12), (yr, ztop - 0.235)):
        log(rs, (-half + 0.05, y, z), (half - 0.05, y, z), 0.082, 0.09, 'wood', 12, 0.8, rough=0.02)
    A = R(0.015, 0.05)
    for V, *_ in rs.P:
        V[:, 2] -= (
            A * np.clip(1 - (V[:, 0] / half) ** 2, 0, 1)
            + 0.014 * np.sin(V[:, 0] * 1.9 + A * 200)
            + 0.010 * np.sin(V[:, 1] * 2.7 + V[:, 0])
        ) * np.clip((V[:, 2] - H) / 0.4, 0, 1)
    mb.merge(rs)

    def under_z(y):
        S, run = surf[-1 if y <= yr else 1]
        q = (y + yf) if y <= yr else (D + yb - y)
        return float(S.zf(np.array(q))) - 0.09

    return under_z, ztop


_blade = None


def thatch(mb, S, half, run):
    """Thatch roof: a thick straw layer plus loose individual stalks."""
    f = lambda u, v: S.P(
        (u - 0.5) * 2 * half,
        v * run,
        0.05 + 0.10 * np.minimum(1, v * 8) + 0.03 * noise3(np.stack([u * half * 2, v * run, 0 * u], -1), 1.6)[..., 0],
    )
    grid(mb, f, int(half * 8), int(run * 5), 'thatch', 2 * half, run, 0.4, flip=(S.d[1] > 0))
    e = lambda u, v: S.P((u - 0.5) * 2 * half, -0.03 * v, 0.055 - 0.0 + 0.0 - (v * 0.13) + 0.02 * np.sin(u * 60))
    grid(mb, e, int(half * 10), 2, 'thatch', 2 * half, 0.15, 0.25, flip=(S.d[1] < 0))
    N = int(half * 2 * run * 420)
    s = B.rng.uniform(-half, half, N)
    q = B.rng.uniform(0, run, N)
    q[: N // 5] = B.rng.uniform(0, 0.12, N // 5)
    m = MB()
    L = 1.0
    m.add(
        [(-0.5, 0, 0), (0.5, 0, 0), (0.35, L, 0.0), (-0.35, L, 0.0)],
        [(0, 1, 2, 3)],
        [[(0, 0), (0.004, 0), (0.004, 0.3), (0, 0.3)]],
        'thatch',
    )
    M = S.M(
        s,
        q,
        0.155 * np.minimum(1, 0.45 + q * 5) + B.rng.uniform(-0.01, 0.03, N),
        tilt=B.rng.normal(0.05, 0.07, N),
        yaw=B.rng.normal(0, 0.22, N),
    )
    M[:, :3, 0] *= B.rng.uniform(0.005, 0.011, N)[:, None]
    M[:, :3, 1] *= B.rng.uniform(0.14, 0.34, N)[:, None]
    mb.inst(m, M, var=B.rng.uniform(0, 1, N))


def shop(
    sd,
    W=7.0,
    D=3.6,
    H=2.85,
    bays=3,
    roof='tube',
    front=None,
    wallm='lime',
    plat=0.2,
    rise=None,
    red=False,
    shelf=True,
    yf=0.95,
):
    """Street-front shop: 4–10 m wide, a little over 3 m deep, floor about 20 cm above the road (all from the excavations of the two markets)."""
    B.seed(sd)
    m = MB()
    w = 'wood_red' if red else 'wood'
    rise = rise or D * R(0.24, 0.29)
    H0 = plat
    H = H0 + H
    so = []
    r = B.rng.dirichlet(np.full(bays, 60))
    xs = np.r_[0, np.cumsum(r)] * W - W / 2
    cr = R(0.105, 0.125)
    # Platform: rammed-earth core, faced with brick or retained by timber
    wall(
        m,
        -W / 2 - 0.42,
        W / 2 + 0.42,
        -yf + 0.22,
        D + 0.3,
        -0.15,
        plat - 0.004,
        'earth',
        step=0.35,
        amp=0.008,
        edge=0.03,
    )
    if R(0, 1) < 0.6:
        brickrow(m, (-W / 2 - 0.42, -yf + 0.2, 0), (W / 2 + 0.42, -yf + 0.2, 0), plat - 0.14, 2, (0, -1, 0), ex=0.03)
    else:
        beam(
            m,
            (-W / 2 - 0.4, -yf + 0.2, plat - 0.05),
            (W / 2 + 0.4, -yf + 0.2, plat - 0.05),
            0.1,
            0.13,
            'wood',
            ch=0.02,
            warp=0.01,
        )
    grid(m, lambda u, v: np.stack([-W / 2 + u * W, 0.0 + v * D, np.full_like(u, H0 + 0.004)], -1), 6, 4, 'floor', W, D)
    lean = [(R(-0.012, 0.012), R(-0.008, 0.008)) for _ in xs]
    for x, l in zip(xs, lean):
        for y in (0, D):
            log(
                m,
                (x, y, H0 - 0.02),
                (x + l[0], y + l[1], H + 0.02),
                cr,
                cr * 0.93,
                w,
                16,
                0.35,
                rough=0.018,
                bulge=0.004,
            )
            wall(
                m,
                x - 0.19,
                x + 0.19,
                y - 0.19,
                y + 0.19,
                H0 - 0.1,
                H0 + 0.045,
                'stone',
                step=0.2,
                amp=0.004,
                edge=0.015,
            )
    # Front and back architraves, projecting beam ends
    for y in (0, D):
        beam(m, (-W / 2 - 0.02, y, H - 0.14), (W / 2 + 0.02, y, H - 0.14), 0.1, 0.2, w, ch=0.012, warp=0.006)
        beam(m, (-W / 2 - 0.35, y, H + 0.035), (W / 2 + 0.35, y, H + 0.035), 0.16, 0.07, w)
    for x in xs:
        beam(m, (x, -0.32, H + 0.0), (x, D + 0.32, H + 0.0), 0.13, 0.2, w, ch=0.012)
    uz, zt = gable_roof(m, W, yf, 0.6, D, H, rise, roof, ovx=0.42, under='reed' if not red else 'plank')
    # Gable walls: plastered mud brick, inverted-V braces and king post exposed above
    for sx in (-1, 1):
        xx = sx * W / 2
        wall(m, xx - 0.12, xx + 0.12, 0.08, D - 0.08, H0 - 0.05, H - 0.12, wallm, step=0.2, amp=0.014, edge=0.01)

        def f(u, v, xx=xx, sx=sx):
            y = 0.02 + u * (D - 0.04)
            t = np.array([uz(a) for a in y.ravel()]).reshape(y.shape) - 0.02
            z = H + 0.08 + v * np.maximum(t - H - 0.08, 0.01)
            return np.stack([np.full_like(u, xx + sx * 0.035), y, z], -1)

        for e in (1, -1):
            grid(
                m, lambda u, v, e=e: f(u, v) + np.array([e * 0.03 * sx, 0, 0]), 10, 3, wallm, D, rise, flip=(sx * e < 0)
            )
        beam(m, (xx + sx * 0.08, D / 2, H + 0.05), (xx + sx * 0.08, D / 2, zt - 0.3), 0.12, 0.12, w, up=(0, 1, 0))
        for g in (-1, 1):
            beam(
                m,
                (xx + sx * 0.08, D / 2 + g * D * 0.33, H + 0.1),
                (xx + sx * 0.08, D / 2 + g * 0.05, zt - 0.34),
                0.07,
                0.12,
                w,
            )
    wall(m, -W / 2, W / 2, D - 0.1, D + 0.1, H0 - 0.05, H - 0.12, wallm, step=0.25, amp=0.014, edge=0.01, top=False)
    wall(m, -W / 2 + 0.03, W / 2 - 0.03, D - 0.02, D + 0.02, H + 0.05, H + 0.34, wallm, step=0.4, amp=0.004)
    wall(m, -W / 2 + 0.03, W / 2 - 0.03, -0.02, 0.02, H + 0.05, H + 0.34, wallm, step=0.4, amp=0.004)
    for g in np.linspace(-W / 2 + 0.2, W / 2 - 0.2, 2):
        pass
    # Bays along the front
    kinds = front or [
        ['open', 'open', 'window', 'boards', 'door', 'half'][B.rng.choice(6, p=[0.36, 0.2, 0.12, 0.12, 0.12, 0.08])]
        for _ in range(bays)
    ]
    zl = H - 0.24
    hd = H0 + R(2.02, 2.15)
    for i, k in enumerate(kinds):
        a, b = xs[i] + cr * 0.9, xs[i + 1] - cr * 0.9
        c = (a + b) / 2
        beam(m, (a, 0, H0 + 0.05), (b, 0, H0 + 0.05), 0.1, 0.1, w, ch=0.015)
        if k != 'open' or R(0, 1) < 0.5:
            beam(m, (a, 0, hd + 0.05), (b, 0, hd + 0.05), 0.09, 0.1, w)
            if zl - hd > 0.2:
                if R(0, 1) < 0.65:
                    wall(m, a, b, -0.02, 0.03, hd + 0.1, zl, wallm, step=0.3, amp=0.004, edge=0.004)
                else:
                    lattice(m, a, b, 0, hd + 0.1, zl, w, back='dark')
        top = hd if (k != 'open') else zl
        if k == 'window':
            zs = H0 + 0.85
            wall(m, a, b, -0.06, 0.07, H0 + 0.1, zs, wallm, step=0.2, amp=0.01, edge=0.01)
            beam(m, (a, -0.01, zs + 0.03), (b, -0.01, zs + 0.03), 0.18, 0.07, w)
            ww = min(b - a - 0.3, 1.5)
            lattice(m, c - ww / 2, c + ww / 2, 0, zs + 0.07, hd, w)
            for q0, q1 in ((a, c - ww / 2), (c + ww / 2, b)):
                (
                    wall(m, q0, q1, -0.03, 0.04, zs + 0.07, hd, wallm, step=0.2, amp=0.006, edge=0.004)
                    if q1 - q0 > 0.08
                    else None
                )
        elif k == 'door':
            ww = min(b - a - 0.5, 1.5)
            door(m, c, 0, H0 + 0.08, ww, hd - H0 - 0.2, (R(0, 1.45), R(0, 1.3)), w)
            for q0, q1 in ((a, c - ww / 2 - 0.12), (c + ww / 2 + 0.12, b)):
                boards(m, q0, q1, 0.0, H0 + 0.1, hd, 'plank_br') if q1 - q0 > 0.08 else None
        elif k == 'boards':
            n0 = a + (b - a) * R(0.35, 0.75)
            boards(m, a, n0, 0, H0 + 0.1, hd, 'plank', 0.26, 0.035)
            so.append(dict(t='lean', p=(n0 + 0.25, 0.18, H0), w=0.6))
        elif k == 'half':
            boards(m, a, b, 0, H0 + 0.1, H0 + 0.95, 'plank', 0.24)
            beam(m, (a, 0, H0 + 0.98), (b, 0, H0 + 0.98), 0.14, 0.06, w)
        if k in ('open', 'boards', 'half'):
            a2 = a if k != 'boards' else n0
            if b - a2 > 1.0 and R(0, 1) < 0.72:  # Counter: mud-brick base topped with boards
                h = R(0.62, 0.8)
                y0 = 0.32 if k != 'half' else 0.1
                wall(
                    m,
                    a2 + 0.1,
                    b - 0.1,
                    y0,
                    y0 + 0.55,
                    H0,
                    H0 + h - 0.05,
                    wallm if R(0, 1) < 0.6 else 'earth',
                    step=0.2,
                    amp=0.012,
                    edge=0.015,
                )
                boards_h(m, a2 + 0.05, b - 0.05, y0 - 0.06, y0 + 0.62, H0 + h - 0.03)
                so.append(dict(t='counter', p=((a2 + b) / 2, y0 + 0.28, H0 + h), w=b - a2 - 0.3, d=0.55))
            else:
                so.append(dict(t='floor', p=((a2 + b) / 2, 0.9, H0), w=b - a2 - 0.3, d=1.1))
    if shelf:
        for i in range(bays):
            a, b = xs[i] + 0.22, xs[i + 1] - 0.22
            y = D - 0.33
            for z in (0.55, 1.05, 1.55):
                boards_h(m, a, b, y - 0.17, y + 0.19, H0 + z)
                so.append(dict(t='shelf', p=((a + b) / 2, y, H0 + z + 0.03), w=b - a - 0.1, d=0.32))
            for x in (a + 0.04, b - 0.04):
                for yy in (y - 0.15, y + 0.17):
                    beam(m, (x, yy, H0), (x, yy, H0 + 1.75), 0.05, 0.05, 'wood', up=(0, 1, 0))
    so.append(dict(t='porch', p=(0, -0.45, H0), w=W - 0.4, d=0.55, xs=xs.tolist(), kinds=kinds))
    return m, dict(sockets=so, W=W, D=D, H=H, eave=uz(-yf + 0.05), yf=yf, seed=sd, xs=xs.tolist(), kinds=kinds)


def boards_h(mb, x0, x1, y0, y1, z, mat='plank_br', th=0.03, w=0.2):
    n = max(1, round((y1 - y0) / w))
    for i in range(n):
        beam(
            mb,
            (x0 + R(-0.02, 0.02), y0 + (i + 0.5) * (y1 - y0) / n, z),
            (x1 + R(-0.02, 0.02), y0 + (i + 0.5) * (y1 - y0) / n, z + R(-0.003, 0.003)),
            (y1 - y0) / n - 0.005,
            th,
            mat,
            ch=0.004,
            seg=0.9,
            warp=0.002,
        )


# ---------- Multi-storey: bracket sets, hip-and-gable roof, balcony platform ----------
def corner_lift(half, A=0.08, w=1.7):
    return lambda s, q: A * np.clip((np.abs(s) - (half - w)) / w, 0, 1.2) ** 2 * np.clip(1 - q / 2.2, 0, 1)


def hip(mb, cx, cy, bx, by, z0, zf, top=None, gx=None, rq=1.2, kind='tube', mat='wood', lift=0.08):
    """Eaves on all four sides. bx/by=half length and half width at the eave; top=horizontal distance tiled inward from the eave (skirt roof); gx=half width of the gable end (full roof). rq=horizontal distance from eave to eave columns."""
    for (ox, oy), s, d, half, oth in (
        ((0, -by), (1, 0, 0), (0, 1, 0), bx, by),
        ((0, by), (1, 0, 0), (0, -1, 0), bx, by),
        ((bx, 0), (0, 1, 0), (-1, 0, 0), by, bx),
        ((-bx, 0), (0, 1, 0), (1, 0, 0), by, bx),
    ):
        S = Slope((cx + ox, cy + oy, z0), s, d, zf, corner_lift(half, lift))
        main = d[1] != 0
        if gx is None:
            qm = lambda t, half=half: min(top, half - abs(t))
        elif main:
            qm = lambda t, half=half: oth if abs(t) < gx else max(0, half - abs(t))
        else:
            qm = lambda t, half=half: min(bx - gx, half - abs(t))
        tiles(mb, S, half - 0.02, qm, kind)
        Q = top if gx is None else (oth if main else bx - gx)
        lim = rq + 0.4
        n = int(2 * half / 0.25)
        for i in range(n + 1):
            t = -half + 0.08 + i * (2 * half - 0.16) / n
            q1 = min(qm(t), lim)
            if q1 < 0.15:
                continue
            r = 0.047
            log(mb, S.P(t, 0.04, -0.085), S.P(t, q1, -0.085), r * 0.95, r, mat, 9, 0.8, caps=(1, 0), endmat='woodend')
        # Roof boarding cut into strips along the tile rows
        m = 40
        e = np.linspace(-half, half, m + 1)

        def und(u, v, S=S, qm=qm, half=half):
            t = (u - 0.5) * 2 * half
            q = np.vectorize(qm)(np.clip(t, -half + 0.001, half - 0.001))
            return S.P(t, v * np.minimum(q, lim + 0.6), -0.034)

        grid(mb, und, m, 4, 'plank', 2 * half, lim, 0.4, flip=not ((d[1] > 0) or (d[0] < 0)))
        for a, b in zip(e[:-1], e[1:]):
            beam(mb, S.P(a, 0.04, -0.02), S.P(b, 0.04, -0.02), 0.06, 0.055, mat, seg=9, caps=(0, 0))
    qh = top if gx is None else bx - gx
    for sx in (-1, 1):
        for sy in (-1, 1):
            S = Slope((cx, cy + sy * by, z0), (1, 0, 0), (0, -sy, 0), zf, corner_lift(bx, lift))
            q = np.linspace(0.10, qh, 12)
            P = S.P(sx * (bx - q), q, 0.03)
            ridge(mb, P[::-1], h=0.15, w=0.17)
            a = S.P(sx * (bx - 0.02), 0.02, -0.13)
            b = S.P(sx * (bx - rq - 0.3), rq + 0.3, -0.17)
            beam(mb, b, a, 0.14, 0.18, mat)


def hall(
    mb,
    cx,
    cy,
    W,
    D,
    z0,
    h,
    nx,
    ny,
    w='wood_red',
    wallm='lime',
    fronts=None,
    skirt=False,
    eave=1.25,
    rise=0.5,
    gxin=1.25,
    infill=True,
):
    """One hall storey: columns, architraves, simple batou jiaoxiang brackets with inverted-V struts between, eaves. skirt=True builds only a skirt roof. Returns the top height."""
    X = np.linspace(-W / 2, W / 2, nx + 1)
    Y = np.linspace(-D / 2, D / 2, ny + 1)
    H = z0 + h
    cr = 0.15
    T = H + 0.62
    per = [(x, y) for x in X for y in Y if abs(x) == W / 2 or abs(y) == D / 2]
    for x, y in per:
        log(mb, (cx + x, cy + y, z0), (cx + x * 0.997, cy + y * 0.995, H), cr, cr * 0.9, w, 18, 0.4, rough=0.012)
        dou(mb, (cx + x, cy + y, H), 0.34, 0.2, mat=w)
        ax = (1, 0, 0) if abs(y) == D / 2 else (0, 1, 0)
        on = [ax] + ([(0, 1, 0)] if abs(x) == W / 2 and abs(y) == D / 2 else [])
        for a in on:
            gong(mb, (cx + x, cy + y, H + 0.13), a, 0.92, 0.15, 0.11, w)
            for k in (-0.38, 0, 0.38):
                dou(mb, (cx + x + a[0] * k, cy + y + a[1] * k, H + 0.27), 0.17, 0.11, mat=w)
        n = (0, np.sign(y), 0) if abs(y) == D / 2 else (np.sign(x), 0, 0)
        n = np.array(n, float)
        p = np.array([cx + x, cy + y, H + 0.2])
        beam(mb, p - n * 0.5, p + n * 0.42, 0.11, 0.15, w)
    for p, q, ax, nn in [
        ((-W / 2, -D / 2), (W / 2, -D / 2), 0, nx),
        ((-W / 2, D / 2), (W / 2, D / 2), 0, nx),
        ((-W / 2, -D / 2), (-W / 2, D / 2), 1, ny),
        ((W / 2, -D / 2), (W / 2, D / 2), 1, ny),
    ]:
        a = np.array([cx + p[0], cy + p[1], 0.0])
        b = np.array([cx + q[0], cy + q[1], 0.0])
        e = (b - a) / np.linalg.norm(b - a)
        out = np.array([0, np.sign(p[1]), 0]) if ax == 0 else np.array([np.sign(p[0]), 0, 0])
        k = np.array([0, 0, 1.0])
        beam(mb, a + k * (H - 0.13), b + k * (H - 0.13), 0.13, 0.24, w)
        beam(mb, a - e * 0.3 + k * (H + 0.46), b + e * 0.3 + k * (H + 0.46), 0.11, 0.16, w)
        log(mb, a - e * 0.42 + k * (H + 0.60), b + e * 0.42 + k * (H + 0.60), 0.08, mat=w)
        L = np.linalg.norm(b - a)
        for i in range(nn):
            c = a + e * L * (i + 0.5) / nn + k * H
            renzi(mb, c + k * 0.0, e, 0.95, 0.27, w)
            dou(mb, c + k * 0.27, 0.17, 0.11, mat=w, yaw=0 if ax == 0 else math.pi / 2)
            f = lambda u, v, i=i: a + e * ((i + u) * L / nn)[..., None] + k * (H - 0.02 + v * 0.42)[..., None]
            grid(
                mb,
                lambda u, v: f(u, v) - out * 0.02,
                2,
                1,
                wallm,
                L / nn,
                0.42,
                flip=(ax == 0 and out[1] > 0) or (ax == 1 and out[0] < 0),
            )
            grid(
                mb,
                lambda u, v: f(u, v) + out * (-0.03),
                2,
                1,
                wallm,
                L / nn,
                0.42,
                flip=not ((ax == 0 and out[1] > 0) or (ax == 1 and out[0] < 0)),
            )
            if not infill:
                continue
            kd = (fronts or {}).get((ax, int(np.sign(out[ax == 0 and 1 or 0])), i), 'wall')
            m2 = MB()
            w2 = L / nn - 2 * cr * 0.95
            th = h - 0.25
            if kd == 'open':
                pass
            elif kd == 'window':
                wall(m2, -w2 / 2, w2 / 2, -0.07, 0.07, 0, 0.95, wallm, step=0.25, amp=0.008)
                beam(m2, (-w2 / 2, 0, 0.99), (w2 / 2, 0, 0.99), 0.17, 0.08, w)
                lattice(m2, -w2 / 2 + 0.25, w2 / 2 - 0.25, 0, 1.03, min(2.15, th - 0.1), w)
                for sgn in (-1, 1):
                    wall(
                        m2,
                        min(sgn * w2 / 2, sgn * (w2 / 2 - 0.25)),
                        max(sgn * w2 / 2, sgn * (w2 / 2 - 0.25)),
                        -0.04,
                        0.04,
                        1.03,
                        min(2.15, th - 0.1),
                        wallm,
                        step=0.3,
                        amp=0.004,
                    )
                beam(m2, (-w2 / 2, 0, min(2.15, th - 0.1) + 0.05), (w2 / 2, 0, min(2.15, th - 0.1) + 0.05), 0.1, 0.1, w)
                if th > 2.4:
                    wall(m2, -w2 / 2, w2 / 2, -0.04, 0.04, min(2.15, th - 0.1) + 0.1, th, wallm, step=0.3, amp=0.005)
            elif kd == 'door':
                door(m2, 0, 0, 0.0, min(1.9, w2 - 0.5), min(2.25, th - 0.2), (R(0.6, 1.45), R(0.6, 1.45)), w)
                g = min(1.9, w2 - 0.5) / 2 + 0.12
                for sgn in (-1, 1):
                    boards(
                        m2,
                        min(sgn * g, sgn * w2 / 2),
                        max(sgn * g, sgn * w2 / 2),
                        0,
                        0.05,
                        min(2.25, th - 0.2) + 0.1,
                        'plank_br',
                    )
                if th > 2.5:
                    wall(m2, -w2 / 2, w2 / 2, -0.04, 0.04, min(2.25, th - 0.2) + 0.13, th, wallm, step=0.3, amp=0.005)
            else:
                wall(m2, -w2 / 2, w2 / 2, -0.08, 0.08, 0, th, wallm, step=0.25, amp=0.01)
            # Wall panels sit flush against beams and columns, and the hand-made unevenness would open a gap. Pad behind with a thin core reaching a few cm into them (leaves the random sequence untouched)
            sl = lambda x0, x1, za, zb: wall(m2, x0, x1, -0.022, 0.022, za, zb, wallm, step=0.6, amp=0, edge=0, var=0.5)
            if kd == 'wall':
                sl(-w2 / 2 - 0.07, w2 / 2 + 0.07, 0.02, th + 0.07)
            elif kd == 'window':
                zt_ = min(2.15, th - 0.1)
                sl(-w2 / 2 - 0.07, w2 / 2 + 0.07, 0.02, 0.985)
                sl(-w2 / 2 - 0.07, -w2 / 2 + 0.235, 0.985, zt_ + 0.05)
                sl(w2 / 2 - 0.235, w2 / 2 + 0.07, 0.985, zt_ + 0.05)
                if th > 2.4:
                    sl(-w2 / 2 - 0.07, w2 / 2 + 0.07, zt_ + 0.05, th + 0.07)
            elif kd == 'door' and th > 2.5:
                sl(-w2 / 2 - 0.07, w2 / 2 + 0.07, min(2.25, th - 0.2) + 0.11, th + 0.07)
            ang = math.atan2(e[1], e[0])
            if ax == 0 and out[1] > 0:
                ang += math.pi
            if ax == 1:
                ang = math.pi / 2 if out[0] > 0 else -math.pi / 2
            cc = a + e * L * (i + 0.5) / nn
            mb.merge(m2, B.rotz(ang, (cc[0], cc[1], z0)))
    ze = H + 0.72 - eave * 0.36
    if skirt:
        Q = eave + 0.12
        zf = lambda q: q * 0.36 + 0.05 * q * q
        hip(mb, cx, cy, W / 2 + eave, D / 2 + eave, ze, zf, top=Q, rq=eave, mat=w)
        return ze + float(zf(Q))
    run = D / 2 + eave
    zf = lambda q: 0.36 * q + (rise - 0.36) * q * q / (run)
    bx = W / 2 + eave
    gx = W / 2 - gxin + 0.35
    hip(mb, cx, cy, bx, D / 2 + eave, ze, zf, gx=gx, rq=eave, mat=w)
    zt = ze + zf(run)
    ridge(mb, [(cx - gx - 0.12, cy, zt + 0.02), (cx + gx + 0.12, cy, zt + 0.02)], h=0.36, w=0.24)
    for sx in (-1, 1):
        q0 = bx - gx
        yy = run - q0

        def f(u, v, sx=sx):
            y = (u - 0.5) * 2 * yy
            top = zf(run - np.abs(y)) - 0.05
            lo = zf(np.full_like(y, q0)) + 0.05
            return np.stack(
                [np.full_like(y, cx + sx * (gx - 0.38)), cy + y, ze + lo + v * np.maximum(top - lo, 0.0)], -1
            )

        grid(mb, f, 16, 4, wallm, 2 * yy, 1.2, flip=(sx < 0))
        for g in (-1, 1):
            t = np.linspace(0, 1, 8)
            y = g * yy * (1 - t)
            z = ze + zf(run - np.abs(y)) - 0.10
            for i in range(7):
                beam(
                    mb,
                    (cx + sx * (gx + 0.0), cy + y[i], z[i]),
                    (cx + sx * (gx + 0.0), cy + y[i + 1], z[i + 1]),
                    0.045,
                    0.24,
                    w,
                    seg=9,
                )
            ridge(
                mb,
                np.stack([np.full(8, cx + sx * (gx - 0.06)), cy + y[::-1], ze + zf(run - np.abs(y[::-1])) + 0.04], 1),
                h=0.14,
                w=0.16,
            )
        beam(
            mb,
            (cx + sx * (gx - 0.33), cy - yy * 0.55, ze + zf(np.array(q0)) + 0.42),
            (cx + sx * (gx - 0.33), cy + yy * 0.55, ze + zf(np.array(q0)) + 0.42),
            0.1,
            0.18,
            w,
        )
        beam(
            mb,
            (cx + sx * (gx - 0.33), cy, ze + zf(np.array(q0)) + 0.45),
            (cx + sx * (gx - 0.33), cy, zt - 0.2),
            0.14,
            0.14,
            w,
            up=(0, 1, 0),
        )
    return zt


def tavern(sd=5, W=10.2, D=7.2, nx=3, w='wood_red', h1=3.0, h2=2.55, wallm='lime', F=None, F2=None):
    """Two-storey wine house at the crossroads: skirt roof below, balcony platform and balustrade above, hip-and-gable roof. Shops were not allowed owl-tail ornaments, so the ridge ends are finished with tiles only. Origin at the middle of the front column row."""
    B.seed(sd)
    m = MB()
    cy = D / 2
    P = 0.34
    wall(m, -W / 2 - 1.05, W / 2 + 1.05, -1.05, D + 1.05, -0.2, P - 0.006, 'earth', step=0.5, amp=0.006)
    for a, b, o in (
        ((-W / 2 - 1.05, -1.05), (W / 2 + 1.05, -1.05), (0, -1, 0)),
        ((W / 2 + 1.05, -1.05), (W / 2 + 1.05, D + 1.05), (1, 0, 0)),
        ((-W / 2 - 1.05, D + 1.05), (-W / 2 - 1.05, -1.05), (-1, 0, 0)),
    ):
        brickrow(m, (*a, 0), (*b, 0), 0, 5, o, ex=0.05)
    grid(
        m,
        lambda u, v: np.stack([-W / 2 - 1 + u * (W + 2), -1 + v * (D + 2), np.full_like(u, P + 0.003)], -1),
        8,
        6,
        'floor',
        W,
        D,
    )
    F = F or {
        (0, -1, 0): 'open',
        (0, -1, 1): 'open',
        (0, -1, 2): 'window',
        (1, 1, 0): 'open',
        (1, 1, 1): 'window',
        (1, -1, 0): 'window',
    }
    z = hall(m, 0, cy, W, D, P, h1, nx, 2, w=w, wallm=wallm, fronts=F, skirt=True, eave=1.2)
    z2 = z + 0.30
    out = 0.72
    bx, by = W / 2 - 0.12 + out, D / 2 - 0.12 + out
    for s in (-1, 1):
        beam(m, (-bx, cy + s * (by - 0.05), z2 - 0.12), (bx, cy + s * (by - 0.05), z2 - 0.12), 0.12, 0.2, w)
        beam(m, (s * (bx - 0.05), cy - by, z2 - 0.12), (s * (bx - 0.05), cy + by, z2 - 0.12), 0.12, 0.2, w)
    for x in np.arange(-bx + 0.3, bx, 0.62):
        for s in (-1, 1):
            beam(m, (x, cy + s * (by - 1.1), z2 - 0.24), (x, cy + s * (by + 0.1), z2 - 0.24), 0.1, 0.13, w)
    for y in np.arange(-by + 0.3, by, 0.62):
        for s in (-1, 1):
            beam(m, (s * (bx - 1.1), cy + y, z2 - 0.24), (s * (bx + 0.1), cy + y, z2 - 0.24), 0.1, 0.13, w)
    for y in np.arange(-by, by - 0.01, 0.26):
        beam(m, (-bx, cy + y + 0.13, z2), (bx, cy + y + 0.13, z2 + R(-0.003, 0.003)), 0.253, 0.045, 'plank_br', seg=1.5)
    c = [
        (-bx + 0.08, cy - by + 0.08),
        (bx - 0.08, cy - by + 0.08),
        (bx - 0.08, cy + by - 0.08),
        (-bx + 0.08, cy + by - 0.08),
    ]
    for i in range(4):
        rail(m, (*c[i], z2 + 0.03), (*c[(i + 1) % 4], z2 + 0.03), h=0.82, mat=w)
    W2, D2 = W - 0.5, D - 0.5
    F2 = F2 or {
        (0, -1, 0): 'open',
        (0, -1, 1): 'open',
        (0, -1, 2): 'open',
        (1, 1, 0): 'open',
        (1, 1, 1): 'window',
        (1, -1, 0): 'window',
        (0, 1, 1): 'window',
    }
    zt = hall(m, 0, cy, W2, D2, z2 + 0.03, h2, nx, 2, w=w, wallm=wallm, fronts=F2, eave=1.35, rise=0.56, gxin=1.5)
    # Half-rolled bamboo blind
    for x in ((np.arange(nx) + 0.5) / nx - 0.5) * W2:
        h = R(0.5, 1.1)
        y = cy - D2 / 2 + 0.02
        zz = z2 + h2 - 0.2
        grid(
            m,
            lambda u, v: np.stack([x - 1.2 + u * 2.4, np.full_like(u, y) + 0.01 * np.sin(v * 9), zz - v * h], -1),
            2,
            8,
            'reed',
            2.5,
            h,
        )
        log(m, (x - 1.28, y - 0.02, zz - h), (x + 1.28, y - 0.02, zz - h), 0.06, mat='reed', n=12, endmat='reed')
    return m, dict(W=W, D=D, z2=z2 + 0.05, top=zt, sockets=[dict(t='floor2', p=(0, cy, z2 + 0.05), w=W2 - 1, d=D2 - 1)])


def gate(sd=9, W=26, D=9, hb=6.2):
    """Ward and market gatehouse: rammed-earth piers with a passage, topped by a hip-and-gable gate tower. For distant views."""
    B.seed(sd)
    m = MB()
    for x0, x1 in ((-W / 2, -2.6), (2.6, W / 2)):
        wall(m, x0, x1, 0, D, -0.2, hb, 'rammed', step=0.5, amp=0.045, edge=0.1)
    wall(m, -2.7, 2.7, 0, D, 4.4, hb, 'rammed', step=0.7, amp=0.02)
    for y in np.arange(0.4, D, 1.1):
        for s in (-1, 1):
            beam(m, (s * 2.5, y, 0), (s * 2.5, y, 3.6), 0.3, 0.3, 'wood_red', up=(0, 1, 0))
            beam(m, (s * 2.5, y, 3.6), (s * 1.3, y, 4.35), 0.26, 0.26, 'wood_red')
        beam(m, (-1.4, y, 4.35), (1.4, y, 4.35), 0.26, 0.26, 'wood_red')
    c = [(-W / 2 + 0.3, 0.3), (W / 2 - 0.3, 0.3), (W / 2 - 0.3, D - 0.3), (-W / 2 + 0.3, D - 0.3)]
    for i in range(4):
        rail(m, (*c[i], hb), (*c[(i + 1) % 4], hb), h=0.85, post=1.8)
    zt = hall(
        m,
        0,
        D / 2,
        15,
        5.6,
        hb + 0.1,
        3.0,
        5,
        2,
        fronts={(0, -1, i): ('door' if i == 2 else 'window') for i in range(5)},
        eave=1.6,
        rise=0.6,
        gxin=1.4,
    )
    return m, dict(W=W, D=D, top=zt, sockets=[])


def coped_wall(sd, L, h=2.6, th=0.9, mat='rammed'):
    """Rammed-earth yard wall / market wall, capped with tiles or mud. Runs along +X."""
    B.seed(sd)
    m = MB()
    wall(m, 0, L, -th / 2, th / 2, -0.2, h, mat, step=0.3, amp=0.03, edge=0.05, topslump=0.0)
    for g in (-1, 1):
        S = Slope((L / 2, g * (th / 2 + 0.22), h - 0.02), (1, 0, 0), (0, -g, 0), lambda q: 0.5 * q)
        tiles(m, S, L / 2, lambda s: th / 2 + 0.2, 'pan', wear=1.6)
        grid(m, lambda u, v: S.P((u - 0.5) * L, v * (th / 2 + 0.22), -0.02), int(L), 2, 'earth', L, 0.6, flip=(g < 0))
    ridge(m, [(0, 0, h + 0.5 * (th / 2 + 0.22) - 0.03), (L, 0, h + 0.5 * (th / 2 + 0.22) - 0.03)], h=0.07)
    return m, dict(sockets=[])


def shed(sd, W=5, D=3, H=2.2):
    """Straw shed for the backyard."""
    B.seed(sd)
    m = MB()
    for x in np.linspace(-W / 2, W / 2, 3):
        for y in (0, D):
            log(
                m,
                (x, y, -0.1),
                (x + R(-0.06, 0.06), y + R(-0.05, 0.05), H),
                R(0.06, 0.085),
                R(0.05, 0.07),
                'wood',
                10,
                0.5,
                rough=0.05,
            )
    for y in (0, D):
        log(m, (-W / 2 - 0.2, y, H), (W / 2 + 0.2, y, H), 0.06, 0.05, 'wood', 9)
    gable_roof(m, W, 0.5, 0.5, D, H - 0.15, D * 0.33, 'thatch', ovx=0.3)
    return m, dict(sockets=[dict(t='floor', p=(0, D / 2, 0), w=W - 1, d=D - 1)])

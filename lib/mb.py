"""Geometry building blocks: collect all of a building's components with numpy, then merge into one mesh. Each face carries var (0-1) for per-piece color variation in the material."""

import bpy
import numpy as np
import math

rng = np.random.default_rng(1)


def seed(s):
    global rng
    rng = np.random.default_rng(s)


# Real texture size (m); n>0 means the image holds n vertical-grain boards and each member takes only one, so board seams don't end up on beams
TEX = {
    'wood': (0.62, 0),
    'wood_red': (0.62, 0),
    'plank': (1.5, 5),
    'plank_br': (2.0, 9),
    'earth': (2.0, 0),
    'lime': (1.6, 0),
    'rammed': (2.4, 0),
    'brick': (1, 0),
    'tile': (1, 0),
    'stone': (1.2, 0),
    'reed': (1.6, 0),
    'thatch': (1.6, 0),
    'floor': (2.1, 0),
    'iron': (1, 0),
    'woodend': (1, 0),
    'dark': (1, 0),
}
_h = np.random.default_rng(7).uniform(-1, 1, (1 << 16, 3))


def _vn(P):
    i = np.floor(P).astype(np.int64)
    f = P - i
    f = f * f * (3 - 2 * f)
    r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                k = ((i[..., 0] + a) * 73856093 ^ (i[..., 1] + b) * 19349663 ^ (i[..., 2] + c) * 83492791) & 65535
                w = (
                    (f[..., 0] if a else 1 - f[..., 0])
                    * (f[..., 1] if b else 1 - f[..., 1])
                    * (f[..., 2] if c else 1 - f[..., 2])
                )
                r = r + _h[k] * w[..., None]
    return r


def noise3(P, f=1.0):
    """Smooth 3D displacement noise (two layers of lattice value noise). Same position gives same value, so seams don't split; aperiodic, no visible grid."""
    P = np.asarray(P, float) * f
    return _vn(P) * 0.75 + _vn(P * 2.13 + 17.3) * 0.35


def nrm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class MB:
    def __init__(s):
        s.P = []

    def add(s, V, F, UV, mat, var=0.5, smooth=False):
        F = np.asarray(F, int)
        s.P.append(
            (
                np.asarray(V, float).reshape(-1, 3),
                F,
                np.asarray(UV, float).reshape(len(F), F.shape[1], 2),
                mat,
                np.array(np.broadcast_to(np.asarray(var, float), (len(F),))),
                smooth,
            )
        )

    def merge(s, o, M=None):
        for V, F, U, m, v, sm in o.P:
            if M is not None:
                V = V @ M[:3, :3].T + M[:3, 3]
            s.P.append((V, F, U, m, v, sm))

    def inst(s, tpl, M, mat=None, var=None):
        """tpl=MB template; M=(N,4,4); var=(N,)"""
        M = np.asarray(M, float)
        N = len(M)
        if not N:
            return
        var = np.full(N, 0.5) if var is None else np.asarray(var, float)
        off = rng.uniform(0, 7, (N, 1, 1, 2))
        for V, F, U, m, v, sm in tpl.P:
            W = np.einsum('nij,vj->nvi', M[:, :3, :3], V) + M[:, None, :3, 3]
            FF = (F[None] + np.arange(N)[:, None, None] * len(V)).reshape(-1, F.shape[1])
            s.P.append(
                (W.reshape(-1, 3), FF, (U[None] + off).reshape(-1, F.shape[1], 2), mat or m, np.repeat(var, len(F)), sm)
            )

    def tris(s):
        return sum(len(F) * (F.shape[1] - 2) for _, F, *_ in s.P)

    def build(s, name, mats, coll=None):
        names = []
        for p in s.P:
            if p[3] not in names:
                names.append(p[3])
        vo = 0
        co = []
        li = []
        ls = []
        uv = []
        mi = []
        va = []
        sm = []
        lo = 0
        for V, F, U, m, v, smo in s.P:
            k = F.shape[1]
            co.append(V)
            li.append((F + vo).ravel())
            ls.append(lo + np.arange(len(F)) * k)
            uv.append(U.reshape(-1, 2))
            mi.append(np.full(len(F), names.index(m)))
            va.append(v)
            sm.append(np.full(len(F), smo))
            vo += len(V)
            lo += F.size
        me = bpy.data.meshes.new(name)
        co = np.concatenate(co)
        li = np.concatenate(li)
        ls = np.concatenate(ls)
        me.vertices.add(len(co))
        me.vertices.foreach_set('co', co.astype('f').ravel())
        me.loops.add(len(li))
        me.loops.foreach_set('vertex_index', li.astype('i'))
        me.polygons.add(len(ls))
        me.polygons.foreach_set('loop_start', ls.astype('i'))
        me.polygons.foreach_set('material_index', np.concatenate(mi).astype('i'))
        me.polygons.foreach_set('use_smooth', np.concatenate(sm))
        u = me.uv_layers.new(name='UVMap')
        u.data.foreach_set('uv', np.concatenate(uv).astype('f').ravel())
        a = me.attributes.new('var', 'FLOAT', 'FACE')
        a.data.foreach_set('value', np.concatenate(va).astype('f'))
        for n in names:
            me.materials.append(mats[n])
        me.update(calc_edges=True)
        o = bpy.data.objects.new(name, me)
        (coll or bpy.context.scene.collection).objects.link(o)
        return o


def frame(p0, p1, up=(0, 0, 1)):
    d = np.asarray(p1, float) - p0
    L = np.linalg.norm(d)
    t = d / L
    s = np.cross(t, up)
    if np.linalg.norm(s) < 1e-3:
        s = np.cross(t, (1, 0, 0))
    s = nrm(s)
    return L, t, s, np.cross(s, t)


def _tube(mb, rings, peri, mat, L, var, smooth, sides=None, endmat='woodend', caps=(1, 1)):
    n, k = rings.shape[:2]
    sz, npl = TEX[mat]
    V = rings.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    j2 = (j + 1) % k
    F = np.stack([i * k + j, i * k + j2, (i + 1) * k + j2, (i + 1) * k + j], 1)
    al = np.linspace(0, L, n) / (sz * (2.6 if mat in ('wood', 'wood_red') else 1)) + rng.uniform(0, 9)
    if npl and sides is not None:  # Pick one board per face
        a0 = np.zeros(k)
        a1 = np.zeros(k)
        pk = rng.integers(0, npl, 4)
        for q in range(k):
            w = peri[q + 1] - peri[q]
            f = min(0.86, w / (sz / npl))
            st = rng.uniform(0.07, 0.93 - f) if sides[q] >= 0 else 0.3
            a0[q] = (pk[abs(sides[q]) % 4] + st) / npl
            a1[q] = a0[q] + f / npl
    elif mat in (
        'wood',
        'wood_red',
    ):  # The left half of the texture has horizontal notches that would visibly repeat; only use the right half, back and forth
        o = rng.uniform(0, 9)
        T = lambda a: 0.54 + 0.42 * np.abs((a / 0.42) % 2 - 1)
        a0 = T(o + peri[:-1] / sz)
        a1 = T(o + peri[1:] / sz)
    else:
        o = rng.uniform(0, 9)
        a0 = o + peri[:-1] / sz
        a1 = o + peri[1:] / sz
    U = np.stack(
        [
            np.stack([a0[j], al[i]], -1),
            np.stack([a1[j], al[i]], -1),
            np.stack([a1[j], al[i + 1]], -1),
            np.stack([a0[j], al[i + 1]], -1),
        ],
        1,
    )
    mb.add(V, F, U, mat, var, smooth)
    for e, r in enumerate((rings[0], rings[-1])):
        if not caps[e]:
            continue
        c = r.mean(0)
        W = np.vstack([r, c[None]])
        jj = np.arange(k)
        G = np.stack([jj, (jj + 1) % k, np.full(k, k)], 1)
        if e == 0:
            G = G[:, ::-1]
        ex = nrm(r[0] - c)
        t = np.cross(ex, r[k // 4] - c)
        ey = nrm(np.cross(t, ex))
        q = np.stack([(W - c) @ ex, (W - c) @ ey], 1)
        mb.add(W, G, q[G], endmat, rng.uniform())


def beam(
    mb,
    p0,
    p1,
    w,
    h,
    mat='wood',
    up=(0, 0, 1),
    ch=0.007,
    warp=0.003,
    seg=0.7,
    var=None,
    endmat='woodend',
    caps=(1, 1),
    taper=1.0,
):
    """Square timber. w is the width, h the height along up. Bevelled, with a slight natural bend."""
    p0 = np.asarray(p0, float)
    L, t, s, u = frame(p0, p1, up)
    n = max(2, int(L / seg) + 2)
    a, b = w / 2, h / 2
    c = min(ch, a * 0.45, b * 0.45)
    pr = np.array(
        [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]
    )
    x = np.linspace(0, 1, n)
    wa = rng.normal(size=4) * warp * min(L, 4)
    off = np.stack([wa[0] * np.sin(x * 3.1 + wa[1] * 300), wa[2] * np.sin(x * 3.1 + wa[3] * 300)], 1)
    k = np.linspace(1, taper, n)
    R = (
        p0
        + t * (x * L)[:, None, None]
        + s * (pr[None, :, 0] * k[:, None] + off[:, :1])[..., None]
        + u * (pr[None, :, 1] * k[:, None] + off[:, 1:])[..., None]
    )
    e = np.linalg.norm(np.roll(pr, -1, 0) - pr, axis=1)
    _tube(
        mb,
        R,
        np.r_[0, np.cumsum(e)],
        mat,
        L,
        rng.uniform() if var is None else var,
        False,
        sides=[0, -1, 1, -1, 2, -1, 3, -1],
        endmat=endmat,
        caps=caps,
    )


def log(
    mb, p0, p1, r0, r1=None, mat='wood', n=14, seg=0.5, rough=0.012, var=None, endmat='woodend', caps=(1, 1), bulge=0
):
    """Round timber. Radius varies; it wasn't turned on a lathe."""
    p0 = np.asarray(p0, float)
    r1 = r0 if r1 is None else r1
    L, t, s, u = frame(p0, p1)
    m = max(2, int(L / seg) + 2)
    x = np.linspace(0, 1, m)
    a = np.arange(n) / n * 2 * np.pi
    r = (r0 + (r1 - r0) * x + bulge * np.sin(x * np.pi))[:, None] * (
        1
        + rough
        * (
            np.sin(a * 2 + x[:, None] * 3 + rng.uniform(0, 6))
            + 0.6 * np.sin(a * 3 - x[:, None] * 5 + rng.uniform(0, 6))
        )
    )
    wa = rng.normal(size=2) * rough * r0 * 2 * np.sin(x * 3.1)[:, None]
    R = (
        p0
        + t * (x * L)[:, None, None]
        + s * (r * np.cos(a) + wa[:, :1])[..., None]
        + u * (r * np.sin(a) + wa[:, 1:])[..., None]
    )
    _tube(
        mb,
        R,
        np.linspace(0, 2 * np.pi * max(r0, r1), n + 1),
        mat,
        L,
        rng.uniform() if var is None else var,
        True,
        endmat=endmat,
        caps=caps,
    )


def grid(mb, f, nu, nv, mat, su, sv, var=0.5, smooth=True, flip=False, uvo=None):
    """Surface f(u,v)->(...,3); su/sv are the real lengths in meters in both directions (for texturing)."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij')
    V = f(u, v).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    k = nv + 1
    F = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], 1)
    sz = TEX[mat][0]
    o = rng.uniform(0, 9, 2) if uvo is None else np.asarray(uvo, float)
    T = np.stack([u.ravel() * su / sz + o[0], v.ravel() * sv / sz + o[1]], 1)
    if flip:
        F = F[:, ::-1]
    mb.add(V, F, T[F], mat, var, smooth)


def wall(mb, x0, x1, y0, y1, z0, z1, mat='earth', step=0.22, amp=0.014, edge=0.02, var=None, topslump=0, top=True):
    """Hand-built wall: subdivide a box, push it around with continuous noise and round the edges. topslump makes the wall top uneven."""
    lo = np.array([x0, y0, z0])
    hi = np.array([x1, y1, z1])
    d = hi - lo
    c = (lo + hi) / 2
    var = rng.uniform() if var is None else var

    def fin(P):
        Q = P.copy()
        near = np.minimum(np.abs(P - lo), np.abs(hi - P)) < 1e-6
        e = near[..., 0].astype(int) + near[..., 1]
        w = (e >= 2)[..., None]
        Q[..., :2] -= np.where(
            w,
            np.sign(P[..., :2] - c[:2])
            * np.minimum(edge * (1.2 + 0.8 * np.sin(P[..., 2:3] * 5 + P[..., :1] * 9)), d[:2] * 0.3),
            0,
        )
        tp = near[..., 2] & (P[..., 2] > c[2])
        s = noise3(P, 0.8)[..., 0]
        Q[..., 2] -= np.where(tp, edge + topslump * (0.5 + 0.5 * s), 0)
        g = noise3(P, 1.7) * amp + noise3(P, 6) * amp * 0.35
        g[..., 2] *= 0.3
        g = np.where((near[..., 2] & (P[..., 2] < c[2]))[..., None], 0, g)
        return Q + g

    n = np.maximum(1, (d / step).astype(int))

    def face(a, b, fixed, val, flip):
        def f(u, v):
            P = np.zeros(u.shape + (3,))
            P[..., a] = lo[a] + u * d[a]
            P[..., b] = lo[b] + v * d[b]
            P[..., fixed] = val
            return fin(P)

        grid(
            mb, f, n[a], n[b], mat, d[a], d[b], var, flip=flip, uvo=(lo[a] / TEX[mat][0] + var * 7, lo[b] / TEX[mat][0])
        )

    face(0, 2, 1, y0, False)
    face(0, 2, 1, y1, True)
    face(1, 2, 0, x1, False)
    face(1, 2, 0, x0, True)
    if top:
        face(0, 1, 2, z1, False)


def mat4(X, Y, Z, O):
    M = np.zeros(np.shape(O)[:-1] + (4, 4))
    M[..., :3, 0] = X
    M[..., :3, 1] = Y
    M[..., :3, 2] = Z
    M[..., :3, 3] = O
    M[..., 3, 3] = 1
    return M


def rotz(a, o=(0, 0, 0)):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, o[0]], [s, c, 0, o[1]], [0, 0, 1, o[2]], [0, 0, 0, 1.0]])

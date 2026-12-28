"""Prop building blocks: accumulating meshes, twisting rope, cloth-solved bundles, lathing, weaving, materials. Shared by the pack gear and the shop goods.
Each vertex carries tint (color multiplier) and var (per-piece random); for material names see mat(). Units: meters."""

import bpy
import numpy as np
import math
import os
import glob
from kit_animals_fur import vnoise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = ROOT + '/assets/ph/tex/'
CA = ROOT + '/assets/goods/work/'
os.makedirs(CA, exist_ok=True)


def nrm(a):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def sm(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def R3(rx=0, ry=0, rz=0):
    from mathutils import Euler

    return np.array(Euler((math.radians(rx), math.radians(ry), math.radians(rz))).to_matrix())


class M:
    """A pile of parts. After add you can move it as a whole, then merge it into another pile."""

    def __init__(s):
        s.P = []

    def add(s, V, F, UV=None, mat='wood', tint=(1, 1, 1), var=None, smooth=True):
        V = np.asarray(V, float).reshape(-1, 3)
        F = np.asarray(F, int)
        k = F.shape[1]
        if UV is None:
            UV = V[F][:, :, :2]
        UV = np.asarray(UV, float)
        UV = UV[F] if UV.shape == (len(V), 2) else UV.reshape(len(F), k, 2)
        tint = np.asarray(tint, float)
        tint = np.broadcast_to(tint, (len(V), 4 if tint.shape[-1] == 4 else 3)).copy()
        var = np.broadcast_to(
            np.asarray(np.random.default_rng(len(s.P) * 7 + len(V)).random() if var is None else var, float), (len(V),)
        ).copy()
        s.P.append([V, F, UV, mat, tint, var, smooth])
        return s

    def join(s, o, R=None, t=(0, 0, 0), sc=1.0, tint=None, var=None):
        R = np.eye(3) if R is None else np.asarray(R)
        for V, F, U, m, ti, va, smo in o.P:
            s.P.append(
                [
                    V @ (R.T) * sc + np.asarray(t, float),
                    F,
                    U,
                    m,
                    ti * (1 if tint is None else np.r_[np.asarray(tint, float), [1] * (ti.shape[1] - 3)]),
                    va if var is None else np.full(len(V), var),
                    smo,
                ]
            )
        return s

    def allv(s):
        return np.concatenate([p[0] for p in s.P])

    def tris(s):
        return sum(len(p[1]) * (p[1].shape[1] - 2) for p in s.P)

    def tri_soup(s):
        V = []
        F = []
        n = 0
        for p in s.P:
            f = p[1]
            f = f if f.shape[1] == 3 else np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
            V.append(p[0])
            F.append(f + n)
            n += len(p[0])
        return np.concatenate(V), np.concatenate(F)

    def build(s, name, coll):
        mats = []
        [mats.append(p[3]) for p in s.P if p[3] not in mats]
        vo = lo = 0
        co = []
        li = []
        ls = []
        uv = []
        mi = []
        ti = []
        va = []
        smo = []
        for V, F, U, m, t, v, sf in s.P:
            k = F.shape[1]
            co.append(V)
            li.append((F + vo).ravel())
            ls.append(lo + np.arange(len(F)) * k)
            uv.append(U.reshape(-1, 2))
            mi.append(np.full(len(F), mats.index(m)))
            ti.append(t)
            va.append(v)
            smo.append(np.full(len(F), sf))
            vo += len(V)
            lo += F.size
        co, li, ls = [np.concatenate(a) for a in (co, li, ls)]
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(co))
        me.vertices.foreach_set('co', co.astype('f').ravel())
        me.loops.add(len(li))
        me.loops.foreach_set('vertex_index', li.astype('i'))
        me.polygons.add(len(ls))
        me.polygons.foreach_set('loop_start', ls.astype('i'))
        me.polygons.foreach_set('material_index', np.concatenate(mi).astype('i'))
        me.polygons.foreach_set('use_smooth', np.concatenate(smo))
        u = me.uv_layers.new(name='UVMap')
        u.data.foreach_set('uv', np.concatenate(uv).astype('f').ravel())
        a = me.attributes.new('tint', 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set(
            'color',
            np.concatenate([t if t.shape[1] == 4 else np.c_[t, np.ones(len(t))] for t in ti]).astype('f').ravel(),
        )
        a = me.attributes.new('var', 'FLOAT', 'POINT')
        a.data.foreach_set('value', np.concatenate(va).astype('f'))
        for n in mats:
            me.materials.append(mat(n))
        me.update(calc_edges=True)
        me.validate(clean_customdata=False)
        o = bpy.data.objects.new(name, me)
        coll.objects.link(o)
        return o


# ---------------- Shapes ----------------
def gridf(n, k, wrap_k=False, wrap_n=False):
    i, j = np.meshgrid(np.arange(n if wrap_n else n - 1), np.arange(k if wrap_k else k - 1), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    i2 = (i + 1) % n
    j2 = (j + 1) % k
    return np.stack([i * k + j, i * k + j2, i2 * k + j2, i2 * k + j], 1), i, j


def frames(P):
    """Parallel transport frames along a polyline"""
    P = np.asarray(P, float)
    T_ = np.gradient(P, axis=0)
    T_ = nrm(T_)
    a = np.array([0, 0, 1.0]) if abs(T_[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    u = nrm(np.cross(T_[0], a))
    U = [u]
    for i in range(1, len(P)):
        v = U[-1] - T_[i] * (U[-1] @ T_[i])
        U.append(nrm(v))
    U = np.array(U)
    return T_, U, np.cross(T_, U)


def resample(P, step):
    P = np.asarray(P, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(3, int(d[-1] / step) + 1)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P[:, i]) for i in range(3)], 1), t


def spline(P, step=0.02, closed=False):
    """Catmull-Rom curve through the points"""
    P = np.asarray(P, float)
    Q = np.vstack([P[-1], P, P[:2]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        t = np.linspace(0, 1, 12, endpoint=False)[:, None]
        a, b, c, d = Q[i - 1 : i + 3]
        out.append(0.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    out = np.vstack(out + [Q[-2][None]])
    return resample(out, step)[0]


def rope(
    m, P, r=0.008, mat_='rope', tint=(1, 1, 1), strands=3, pitch=7.0, sides=12, step=None, fray=True, closed=False
):
    """Twisted rope: three-lobed cross-section, rotating along its length"""
    P, t = resample(P, step or max(r * 1.1, 0.006))
    T_, U, W = frames(P)
    a = np.arange(sides) / sides * 2 * np.pi
    tw = t / (r * pitch) * 2 * np.pi / 1.0
    rr = r * (0.80 + 0.26 * np.abs(np.cos((a[None] * strands) / 2 + tw[:, None] * 0.5)))
    rr *= 1 + 0.06 * np.sin(t * 37)[:, None]
    V = P[:, None] + rr[..., None] * (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None])
    F, i, j = gridf(len(P), sides, True)
    uv = np.stack(
        [
            np.stack([j / sides, t[i] / r / 12], -1),
            np.stack([(j + 1) / sides, t[i] / r / 12], -1),
            np.stack([(j + 1) / sides, t[i + 1] / r / 12], -1),
            np.stack([j / sides, t[i + 1] / r / 12], -1),
        ],
        1,
    )
    sh = (rr / r - 0.80) / 0.26
    m.add(V, F, uv, mat_, np.asarray(tint) * (0.42 + 0.62 * sh.reshape(-1, 1)))
    return m


def tube(
    m, P, r, mat_='wood', tint=(1, 1, 1), sides=12, step=None, caps=True, uvs=1.0, smooth=True, var=None, flat=None
):
    """Tube along a path; r may be an array (interpolated by path length); flat=(width factor, thickness factor)"""
    P0 = np.asarray(P, float)
    P, t = resample(P0, step) if step else (P0, np.r_[0, np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=1))])
    r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r))
    T_, U, W = frames(P)
    a = np.arange(sides) / sides * 2 * np.pi
    fx, fy = flat or (1, 1)
    V = P[:, None] + r[:, None, None] * (
        np.cos(a)[None, :, None] * U[:, None] * fx + np.sin(a)[None, :, None] * W[:, None] * fy
    )
    F, i, j = gridf(len(P), sides, True)
    c = 2 * np.pi * r.mean()
    uv = (
        np.stack(
            [
                np.stack([j / sides * c, t[i]], -1),
                np.stack([(j + 1) / sides * c, t[i]], -1),
                np.stack([(j + 1) / sides * c, t[i + 1]], -1),
                np.stack([j / sides * c, t[i + 1]], -1),
            ],
            1,
        )
        * uvs
    )
    m.add(V, F, uv, mat_, tint, var, smooth)
    if caps:
        for e, s in ((0, 1), (-1, -1)):
            C = np.vstack([V[e], P[e][None]])
            j = np.arange(sides)
            f = np.stack([j, (j + 1) % sides, np.full(sides, sides)], 1)
            f = f[:, ::-1] if s == 1 else f
            q = np.c_[np.cos(a), np.sin(a)] * r[e]
            q = np.vstack([q, [0, 0]])
            m.add(
                C,
                f,
                q * uvs,
                'wood_end' if mat_ == 'bark' else mat_ + '_end' if mat_ in ('wood', 'pole', 'bamboo') else mat_,
                tint,
                var,
                False,
            )
    return m


def box(
    m, size, mat_='wood', R=None, t=(0, 0, 0), tint=(1, 1, 1), bev=0.004, warp=0.0, var=None, seg=0.12, seed=0, uvs=1.0
):
    """A slightly warped plank or block with bevels. Grain runs along the long side (the v of the uv)"""
    s = np.asarray(size, float) / 2
    ax = int(np.argmax(s))
    o = [i for i in range(3) if i != ax]
    b = min(bev, s[o[0]] * 0.45, s[o[1]] * 0.45)
    n = max(2, int(s[ax] * 2 / seg) + 1)
    x = np.linspace(-s[ax], s[ax], n)
    x = np.r_[x[0], x[0] + b, x[1:-1], x[-1] - b, x[-1]] if n >= 2 else x
    w, h = s[o[0]], s[o[1]]
    pr = np.array(
        [(-w + b, -h), (w - b, -h), (w, -h + b), (w, h - b), (w - b, h), (-w + b, h), (-w, h - b), (-w, -h + b)]
    )
    k = np.ones(len(x))
    V = np.zeros((len(x), 8, 3))
    V[:, :, ax] = x[:, None]
    e = np.zeros(len(x))
    e[0] = e[-1] = b
    V[:, :, o[0]] = np.sign(pr[:, 0]) * np.maximum(np.abs(pr[:, 0])[None] - e[:, None], 0)
    V[:, :, o[1]] = np.sign(pr[:, 1]) * np.maximum(np.abs(pr[:, 1])[None] - e[:, None], 0)
    rg = np.random.default_rng(seed + int(abs(s.sum()) * 1e4))
    if warp:
        q = x / s[ax]
        V[:, :, o[0]] += (warp * rg.normal() * (q**2 - 0.5))[:, None]
        V[:, :, o[1]] += (warp * rg.normal() * (q**2 - 0.5))[:, None]
    F, i, j = gridf(len(x), 8, True)
    per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(pr, -1, 0) - pr, axis=1))]
    of = rg.uniform(0, 3, 2)
    uv = (
        np.stack(
            [
                np.stack([per[j], x[i]], -1),
                np.stack([per[j + 1], x[i]], -1),
                np.stack([per[j + 1], x[i + 1]], -1),
                np.stack([per[j], x[i + 1]], -1),
            ],
            1,
        )
        * uvs
        + of
    )
    par = 1 if ((o[1] - o[0]) % 3 == 1 and ax in (0, 2)) else 0
    vf = np.cross(np.eye(3)[o[0]], np.eye(3)[o[1]])[ax]
    F = F if vf < 0 else F[:, ::-1]
    uv = uv if vf < 0 else uv[:, ::-1]
    v = rg.random() if var is None else var
    RR = np.eye(3) if R is None else np.asarray(R)
    Vt = V.reshape(-1, 3) @ RR.T + np.asarray(t, float)
    m.add(Vt, F, uv, mat_, tint, v, False)
    for ei, rv in ((0, vf > 0), (len(x) - 1, vf < 0)):
        C = Vt.reshape(len(x), 8, 3)[ei]
        f = np.array([[0, 1, 2, 7], [7, 2, 3, 6], [6, 3, 4, 5]])
        f = f[:, ::-1] if not rv else f
        m.add(C, f, (pr * uvs + of)[f], 'wood_end' if mat_ in ('wood', 'plank') else mat_, tint, v, False)
    return m


def lathe(
    m,
    prof,
    n=64,
    mat_='clay',
    tint=(1, 1, 1),
    ridge=0.0006,
    rfreq=260,
    wob=0.012,
    chip=0,
    seed=0,
    uvs=1.0,
    oval=0.0,
    lean=0.0,
    closed_top=False,
    tintf=None,
    res=0.008,
    var=None,
    k_chip=0.012,
):
    """Turned (wheel-thrown) ware: prof=[(r,z)...] goes from the outside of the base center up, over the rim and back inside. Has throwing rings, slight out-of-roundness and rim chips. tintf(V,s)->color"""
    pr = np.asarray(prof, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    # Smooth through the points
    P = spline(np.c_[pr, np.zeros(len(pr))], res)[:, :2]
    P[:, 0] = np.maximum(P[:, 0], 1e-4)
    rg = np.random.default_rng(seed)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    a = np.arange(n) / n * 2 * np.pi
    r = P[:, 0][:, None] * np.ones(n)
    z = P[:, 1][:, None] * np.ones(n)
    it = int(np.argmax(P[:, 1]))
    top = P[it, 1]
    H = max(top, 1e-3)
    r = r * (
        1
        + wob
        * (np.sin(a * 2 + rg.uniform(0, 6) + z / H * 1.3) * 0.6 + np.sin(a * 3 + rg.uniform(0, 6) - z / H * 2) * 0.4)
    )
    r = (
        r
        + ridge
        * np.sin(s * rfreq + np.sin(s * rfreq * 0.13 + rg.uniform(0, 6)) * 2)[:, None]
        * sm(P[:, 0], 0.01, 0.03)[:, None]
        * (np.arange(len(P)) <= it + 3)[:, None]
    )
    r *= 1 + oval * np.cos(a * 2 + rg.uniform(0, 6))
    V = np.stack([r * np.cos(a) + lean * z, r * np.sin(a), z], -1)
    # Uneven rim and chips
    nr = np.exp(-(((s - s[it]) / 0.012) ** 2))[:, None]
    V[:, :, 2] += nr * np.sin(a * 2 + rg.uniform(0, 6)) * 0.004 * H
    for _ in range(chip):
        c = rg.uniform(0, 6.28)
        w = rg.uniform(0.04, 0.12) * (0.12 / max(P[it, 0], 0.03)) ** 0.5
        V[:, :, 2] -= (
            np.exp(-(((np.angle(np.exp(1j * (a - c)))) / w) ** 4))[None]
            * np.exp(-(((s - s[it]) / k_chip) ** 2))[:, None]
            * k_chip
            * rg.uniform(0.6, 1.2)
        )
    F, i, j = gridf(len(P), n, True)
    c = 2 * np.pi * P[:, 0].max()
    uv = (
        np.stack(
            [
                np.stack([j / n * c, s[i]], -1),
                np.stack([(j + 1) / n * c, s[i]], -1),
                np.stack([(j + 1) / n * c, s[i + 1]], -1),
                np.stack([j / n * c, s[i + 1]], -1),
            ],
            1,
        )
        * uvs
    )
    VV = V.reshape(-1, 3)
    t = (
        np.broadcast_to(np.asarray(tint, float), (len(VV), 3))
        if tintf is None
        else np.array(tintf(VV, np.repeat(s / s[it], n), np.tile(a, len(P))))
    )
    t = t if tintf is None else np.c_[t[:, :3] * np.asarray(tint, float), t[:, 3:]]
    m.add(VV, F, uv, mat_, t, var if var is not None else rg.random())
    return m


def blob(
    m,
    size,
    mat_='skin',
    seed=0,
    amp=0.08,
    freq=2.2,
    n=20,
    tint=(1, 1, 1),
    t=(0, 0, 0),
    R=None,
    uvs=1.0,
    var=None,
    shape=None,
    oct=3,
):
    """Noisy ellipsoid (fruit, stones, flatbread). shape(U)->extra radial factor"""
    k = n * 2
    th = np.linspace(0, np.pi, n + 1)
    ph = np.arange(k) / k * 2 * np.pi
    U = np.stack(
        [np.sin(th)[:, None] * np.cos(ph), np.sin(th)[:, None] * np.sin(ph), np.cos(th)[:, None] * np.ones(k)], -1
    ).reshape(-1, 3)
    r = 1 + amp * vnoise(U, freq, seed, oct)
    if shape is not None:
        r = r * shape(U)
    V = U * r[:, None] * np.asarray(size) / 2
    F, i, j = gridf(n + 1, k, True)
    s = np.asarray(size).mean() * 1.57
    uv = (
        np.stack(
            [
                np.stack([j / k * 2, i / n], -1),
                np.stack([(j + 1) / k * 2, i / n], -1),
                np.stack([(j + 1) / k * 2, (i + 1) / n], -1),
                np.stack([j / k * 2, (i + 1) / n], -1),
            ],
            1,
        )
        * s
        * uvs
    )
    V = V @ (np.eye(3) if R is None else np.asarray(R)).T + np.asarray(t, float)
    m.add(V, F[:, ::-1], uv[:, ::-1], mat_, tint, var)
    return m


# ---------------- Cloth-simulated bundles ----------------
def cloth_bag(
    key,
    size,
    bands=(),
    pressure=6,
    shrink=0.30,
    slack=0.10,
    frames_=36,
    res=0.022,
    ground=False,
    pin=None,
    seed=0,
    bend=0.6,
    rnd=0.35,
    grav=0.0,
):
    """Inflated cloth bundle cinched by ropes. bands=[(axis,position,half-width)...] are where the ropes bite. Returns V,F,UV (per corner). Result is cached."""
    f = CA + f'bag_{key}.npz'
    if os.path.exists(f):
        d = np.load(f)
        return d['V'], d['F'], d['UV']
    sx, sy, sz = size
    nx, ny, nz = [max(4, int(s / res)) for s in size]
    idx = {}
    V = []
    F = []
    UV = []

    def vid(p):
        k = tuple(np.round(p, 5))
        if k not in idx:
            idx[k] = len(V)
            V.append(p)
        return idx[k]

    o = np.random.default_rng(seed).uniform(0, 3, 2)
    for ax, (u, v, nu, nv) in enumerate([(1, 2, ny, nz), (2, 0, nz, nx), (0, 1, nx, ny)]):
        for sg in (-1, 1):
            for i in range(nu):
                for j in range(nv):
                    q = []
                    t = []
                    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[ax] = sg * size[ax] / 2
                        p[u] = ((i + a) / nu - 0.5) * size[u]
                        p[v] = ((j + b) / nv - 0.5) * size[v]
                        q.append(vid(p))
                        t.append((p[u] + ax * 1.3 + o[0], p[v] + sg * 0.7 + o[1]))
                    if sg < 0:
                        q = q[::-1]
                        t = t[::-1]
                    F.append(q)
                    UV.append(t)
    V = np.array(V)
    F = np.array(F)
    UV = np.array(UV)
    V0 = V.copy()
    h = np.array(size) / 2
    e = nrm(V / h)
    r = rnd
    V = V * (1 - r) + e * h * r * 1.12  # Round the corners
    V += np.stack([vnoise(V, 7, seed + i, 2) for i in range(3)], 1) * 0.012
    sc = bpy.context.scene
    me = bpy.data.meshes.new('bag')
    me.from_pydata(V.tolist(), [], F.tolist())
    ob = bpy.data.objects.new('bag', me)
    sc.collection.objects.link(ob)
    g = ob.vertex_groups.new(name='sh')
    w = np.zeros(len(V))
    for ax, pos, hw in bands:
        w = np.maximum(w, np.exp(-(((V0[:, ax] - pos) / hw) ** 4)))
    for lv in range(1, 11):
        i = np.where(np.round(w * 10) == lv)[0]
        if len(i):
            g.add(i.tolist(), lv / 10, 'REPLACE')
    md = ob.modifiers.new('c', 'CLOTH')
    cs = md.settings
    cs.quality = 6
    cs.mass = 0.25
    cs.tension_stiffness = cs.compression_stiffness = 25
    cs.shear_stiffness = 12
    cs.bending_stiffness = bend
    cs.air_damping = 2
    cs.tension_damping = cs.compression_damping = 10
    cs.use_pressure = True
    cs.uniform_pressure_force = pressure
    cs.vertex_group_shrink = 'sh'
    cs.shrink_min = -slack
    cs.shrink_max = shrink
    cs.effector_weights.gravity = grav
    md.collision_settings.use_collision = bool(ground)
    md.collision_settings.use_self_collision = False
    if pin is not None:
        p = ob.vertex_groups.new(name='pin')
        i = np.where(pin(V0))[0]
        p.add(i.tolist(), 1, 'REPLACE')
        cs.vertex_group_mass = 'pin'
    pl = None
    if ground:
        bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, ground if ground is not True else -h[2]))
        pl = bpy.context.object
        pl.modifiers.new('c', 'COLLISION')
        pl.collision.thickness_outer = 0.004
        pl.collision.cloth_friction = 30
    md.point_cache.frame_start = 1
    md.point_cache.frame_end = frames_
    for fr in range(1, frames_ + 1):
        sc.frame_set(fr)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        out = np.empty(len(V) * 3, 'f')
        ev.data.vertices.foreach_get('co', out)
    out = out.reshape(-1, 3).astype(float)
    bpy.data.objects.remove(ob, do_unlink=True)
    if pl:
        bpy.data.objects.remove(pl, do_unlink=True)
    sc.frame_set(1)
    np.savez(f, V=out, F=F, UV=UV)
    return out, F, UV


# ---------------- Materials ----------------
DUST = (0.33, 0.26, 0.185)
PHD = ROOT + '/assets/goods/ph/'


def mat(name):
    m = bpy.data.materials.get('W_' + name)
    return m or MAKE(name)


class NT:
    def __init__(s, name):
        s.m = bpy.data.materials.new('W_' + name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.out = s.n('ShaderNodeOutputMaterial')
        s.b = s.n('ShaderNodeBsdfPrincipled')
        s.l(s.b.outputs[0], s.out.inputs[0])
        s.b.inputs['Specular IOR Level'].default_value = 0.3
        s.uv = s.n('ShaderNodeUVMap').outputs[0]
        s.obj = s.n('ShaderNodeTexCoord').outputs['Object']
        a = s.n('ShaderNodeAttribute')
        a.attribute_name = 'tint'
        s.tint = a.outputs['Color']
        s.msk = a.outputs['Alpha']
        a = s.n('ShaderNodeAttribute')
        a.attribute_name = 'var'
        s.var = a.outputs['Fac']
        g = s.n('ShaderNodeNewGeometry')
        x = s.n('ShaderNodeSeparateXYZ')
        s.l(g.outputs['Normal'], x.inputs[0])
        s.up = x.outputs[2]
        s.pt = g.outputs['Pointiness']

    def n(s, k, **p):
        x = s.t.nodes.new(k)
        [setattr(x, a, v) for a, v in p.items()]
        return x

    def l(s, a, b):
        s.t.links.new(a, b)

    def v(s, sock, x):
        if hasattr(x, 'is_output'):
            s.l(x, sock)
        else:
            sock.default_value = (*x, 1) if isinstance(x, (tuple, list)) and len(x) == 3 and sock.type == 'RGBA' else x

    def math(s, op, a, b=0.0, c=None):
        x = s.n('ShaderNodeMath', operation=op)
        s.v(x.inputs[0], a)
        s.v(x.inputs[1], b)
        if c is not None:
            s.v(x.inputs[2], c)
        return x.outputs[0]

    def mix(s, f, a, b, mode='MIX'):
        x = s.n('ShaderNodeMix', data_type='RGBA', blend_type=mode, clamp_factor=True)
        s.v(x.inputs[0], f)
        s.v(x.inputs[6], a)
        s.v(x.inputs[7], b)
        return x.outputs[2]

    def ramp(s, x, a, b, lo=0.0, hi=1.0):
        r = s.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP')
        s.v(r.inputs[0], x)
        r.inputs[1].default_value = a
        r.inputs[2].default_value = b
        r.inputs[3].default_value = lo
        r.inputs[4].default_value = hi
        return r.outputs[0]

    def noise(s, scale, det=5, rough=0.6, vec=None, dist=0.0, stretch=None):
        x = s.n('ShaderNodeTexNoise')
        x.inputs['Scale'].default_value = scale
        x.inputs['Detail'].default_value = det
        x.inputs['Roughness'].default_value = rough
        x.inputs['Distortion'].default_value = dist
        vec = s.obj if vec is None else vec
        if stretch:
            q = s.n('ShaderNodeVectorMath', operation='MULTIPLY')
            s.l(vec, q.inputs[0])
            q.inputs[1].default_value = stretch
            vec = q.outputs[0]
        s.l(vec, x.inputs['Vector'])
        return x.outputs[0]

    def img(s, name, kind, scale=1.0):
        p = T + name + '/' + kind + '.jpg'
        p = p if os.path.exists(p) else sorted(glob.glob(T + name + f'/{name}_{kind}_*.jpg'))[0]
        x = s.n('ShaderNodeTexImage')
        x.image = bpy.data.images.load(p, check_existing=True)
        if kind != 'diff':
            x.image.colorspace_settings.name = 'Non-Color'
        q = s.n('ShaderNodeVectorMath', operation='SCALE')
        s.l(s.uv, q.inputs[0])
        q.inputs[3].default_value = scale
        s.l(q.outputs[0], x.inputs[0])
        return x.outputs[0]

    def hsv(s, c, sat=1.0, val=1.0, h=0.5):
        x = s.n('ShaderNodeHueSaturation')
        x.inputs['Hue'].default_value = h
        x.inputs['Saturation'].default_value = sat
        x.inputs['Value'].default_value = val
        s.v(x.inputs['Color'], c)
        return x.outputs[0]

    def bump(s, h, st=0.4, d=0.01, nm=None):
        x = s.n('ShaderNodeBump')
        x.inputs['Strength'].default_value = st
        x.inputs['Distance'].default_value = d
        s.l(h, x.inputs['Height'])
        if nm is not None:
            s.l(nm, x.inputs['Normal'])
        return x.outputs[0]

    def nmap(s, name, st=1.0, scale=1.0):
        x = s.n('ShaderNodeNormalMap')
        x.inputs['Strength'].default_value = st
        s.l(s.img(name, 'nor', scale), x.inputs['Color'])
        return x.outputs[0]

    def tinted(s, c, lo=0.8, hi=1.18):
        return s.mix(1.0, s.mix(1.0, c, s.tint, 'MULTIPLY'), s.mix(s.var, (lo,) * 3, (hi,) * 3), 'MULTIPLY')

    def dust(s, c, top=0.5, amt=0.25, scale=6):
        n = s.noise(scale, 6, 0.7)
        f = s.math(
            'MULTIPLY', s.math('ADD', s.math('MULTIPLY', s.ramp(s.up, 0.2, 0.95), top), amt), s.ramp(n, 0.32, 0.68)
        )
        return s.mix(f, c, DUST)

    def fin(s, c, rough=0.85, nm=None, **k):
        s.v(s.b.inputs['Base Color'], c)
        s.v(s.b.inputs['Roughness'], rough)
        if nm is not None:
            s.l(nm, s.b.inputs['Normal'])
        for a, v in k.items():
            s.v(s.b.inputs[a.replace('_', ' ')], v)
        return s.m


def cloth(name, tex, scale, sat, val, base=None, top=0.35, amt=0.2, nst=1.0, sheen=0.25):
    t = NT(name)
    c = t.hsv(t.img(tex, 'diff', scale), sat, val)
    c = t.mix(1.0, c, base, 'MULTIPLY') if base else c
    c = t.tinted(c)
    st = t.noise(4, 7, 0.7)
    c = t.mix(t.ramp(st, 0.45, 0.75, 0, 0.55), c, t.mix(1.0, c, (0.45, 0.40, 0.34), 'MULTIPLY'))
    c = t.dust(c, top, amt)
    m = t.fin(c, 0.92, t.bump(t.noise(14, 5, 0.65), 0.35, 0.01, t.nmap(tex, nst, scale)))
    t.b.inputs['Sheen Weight'].default_value = sheen
    t.b.inputs['Sheen Roughness'].default_value = 0.6
    return m


def MAKE(k):
    if k.startswith('ph:'):
        t = NT(k)
        i = k[3:]
        d = PHD + i + '/textures/' + i + '_'
        uv = t.uv

        def im(a, data=True):
            if not os.path.exists(d + a + '_1k.jpg'):
                return None
            x = t.n('ShaderNodeTexImage')
            x.image = bpy.data.images.load(d + a + '_1k.jpg', check_existing=True)
            t.l(uv, x.inputs[0])
            if data:
                x.image.colorspace_settings.name = 'Non-Color'
            return x.outputs[0]

        food = i.startswith('food')
        c = t.mix(
            1.0, t.mix(1.0, im('diff', False), t.tint, 'MULTIPLY'), t.mix(t.var, (0.78,) * 3, (1.16,) * 3), 'MULTIPLY'
        )
        c = t.dust(c, 0.10 if food else 0.38, 0.05 if food else 0.14, 12)
        nm = t.n('ShaderNodeNormalMap')
        t.l(im('nor_gl'), nm.inputs['Color'])
        r = im('rough')
        kw = {}
        if r is None:
            q = t.n('ShaderNodeSeparateColor')
            t.l(im('arm'), q.inputs[0])
            r = q.outputs[1]
            kw = dict(Metallic=q.outputs[2])
        r = t.math('MULTIPLY_ADD', r, 0.8, 0.22)
        return t.fin(c, r, nm.outputs[0], Subsurface_Weight=0.06 if food else 0.0, Subsurface_Scale=0.004, **kw)
    if k == 'hemp':
        return cloth(k, 'rough_linen', 2.1, 0.55, 0.95, (0.84, 0.71, 0.54), top=0.30, amt=0.16, nst=2.0)
    if k == 'burlap':
        return cloth(k, 'hessian_230', 2.2, 0.75, 0.95, (1.0, 0.92, 0.80))
    if k == 'sack':
        return cloth(k, 'hessian_230', 3.2, 0.55, 1.05, (0.98, 0.93, 0.80), nst=1.3)
    if k == 'felt':
        t = NT(k)
        n = t.noise(130, 6, 0.75)
        c = t.tinted((0.42, 0.355, 0.27))
        c = t.mix(t.ramp(n, 0.35, 0.7, 0, 0.5), c, t.mix(1.0, c, (0.55, 0.5, 0.45), 'MULTIPLY'))
        c = t.mix(t.ramp(t.noise(5, 6, 0.7), 0.42, 0.7, 0, 0.6), c, t.mix(1.0, c, (0.5, 0.42, 0.33), 'MULTIPLY'))
        m = t.fin(t.dust(c, 0.3, 0.2), 0.95, t.bump(n, 0.7, 0.004, t.bump(t.noise(16, 4, 0.6), 0.4, 0.012)))
        t.b.inputs['Sheen Weight'].default_value = 0.5
        return m
    if (
        k == 'carpet'
    ):  # Plain-weave wool blanket: uneven horizontal stripes along uv.v with diamond bands between; old, faded, muddy
        t = NT(k)
        s = t.n('ShaderNodeSeparateXYZ')
        t.l(t.uv, s.inputs[0])
        u = s.outputs[0]
        v = t.math('ADD', s.outputs[1], t.math('MULTIPLY', t.math('SUBTRACT', t.noise(22, 4, 0.7), 0.5), 0.014))
        p = t.math('FRACT', t.math('MULTIPLY', u, 1.9))
        r = t.n('ShaderNodeValToRGB')
        r.color_ramp.interpolation = 'CONSTANT'
        e = r.color_ramp.elements
        A, Bc, C, E_, G = (
            (0.105, 0.036, 0.026),
            (0.225, 0.17, 0.105),
            (0.032, 0.038, 0.055),
            (0.070, 0.043, 0.028),
            (0.20, 0.105, 0.042),
        )
        cs = [
            (0, A),
            (0.13, Bc),
            (0.155, C),
            (0.21, Bc),
            (0.23, A),
            (0.34, E_),
            (0.37, G),
            (0.40, E_),
            (0.47, Bc),
            (0.49, C),
            (0.60, C),
            (0.63, Bc),
            (0.65, A),
            (0.78, G),
            (0.80, A),
            (0.86, E_),
            (0.93, Bc),
            (0.95, E_),
        ]
        e[0].position, e[0].color = cs[0][0], (*cs[0][1], 1)
        e[1].position, e[1].color = cs[1][0], (*cs[1][1], 1)
        for a, b in cs[2:]:
            x = e.new(a)
            x.color = (*b, 1)
        p = t.math('ADD', p, t.math('MULTIPLY', t.math('SUBTRACT', t.noise(26, 3, 0.7), 0.5), 0.012))
        t.l(p, r.inputs[0])
        zz = t.math('PINGPONG', t.math('MULTIPLY', v, 13.0), 0.5)
        dia = t.math(
            'LESS_THAN',
            t.math('ABSOLUTE', t.math('SUBTRACT', t.math('PINGPONG', t.math('MULTIPLY', u, 17.0), 0.5), zz)),
            0.12,
        )
        inb = t.math('MULTIPLY', dia, t.math('MULTIPLY', t.math('GREATER_THAN', p, 0.49), t.math('LESS_THAN', p, 0.63)))
        c = t.mix(inb, r.outputs[0], Bc)
        w = t.n('ShaderNodeTexWave', bands_direction='X')
        w.inputs['Scale'].default_value = 70
        t.l(t.uv, w.inputs[0])
        c = t.mix(t.math('MULTIPLY', w.outputs[1], 0.45), c, t.mix(1.0, c, (0.45, 0.45, 0.45), 'MULTIPLY'))
        f = t.noise(6, 8, 0.72)
        c = t.mix(t.ramp(f, 0.35, 0.7, 0.12, 0.55), c, (0.16, 0.12, 0.085))
        m = t.fin(
            t.dust(t.tinted(c), 0.45, 0.30),
            0.95,
            t.bump(w.outputs[1], 0.5, 0.002, t.bump(t.noise(60, 6, 0.75), 0.6, 0.005)),
        )
        t.b.inputs['Sheen Weight'].default_value = 0.4
        return m
    if k == 'goathair':  # Goat-hair sack: dark brown with thin off-white stripes
        t = NT(k)
        s = t.n('ShaderNodeSeparateXYZ')
        t.l(t.uv, s.inputs[0])
        p = t.math(
            'FRACT', t.math('ADD', t.math('MULTIPLY', s.outputs[0], 3.4), t.math('MULTIPLY', t.noise(9, 3, 0.6), 0.03))
        )
        r = t.n('ShaderNodeValToRGB')
        r.color_ramp.interpolation = 'CONSTANT'
        e = r.color_ramp.elements
        e[0].color = (0.045, 0.030, 0.022, 1)
        e[1].position = 0.42
        e[1].color = (0.27, 0.21, 0.145, 1)
        for a, b in (
            (0.47, (0.060, 0.036, 0.024)),
            (0.52, (0.27, 0.21, 0.145)),
            (0.57, (0.045, 0.030, 0.022)),
            (0.80, (0.15, 0.06, 0.035)),
            (0.86, (0.045, 0.030, 0.022)),
        ):
            x = e.new(a)
            x.color = (*b, 1)
        t.l(p, r.inputs[0])
        c = t.mix(1.0, r.outputs[0], t.hsv(t.img('hessian_230', 'diff', 2.4), 0.3, 1.9), 'MULTIPLY')
        m = t.fin(
            t.dust(t.tinted(c), 0.35, 0.25),
            0.95,
            t.bump(t.noise(18, 5, 0.65), 0.35, 0.008, t.nmap('hessian_230', 1.2, 2.4)),
        )
        t.b.inputs['Sheen Weight'].default_value = 0.4
        return m
    if k == 'silk':
        t = NT(k)
        w = t.noise(60, 4, 0.6, t.uv, stretch=(1, 0.05, 1))
        c = t.mix(t.ramp(w, 0.3, 0.7, 0, 0.35), (0.62, 0.53, 0.38), (0.46, 0.38, 0.26))
        c = t.dust(t.tinted(c), 0.18, 0.10)
        return t.fin(
            c,
            0.42,
            t.bump(w, 0.25, 0.002, t.bump(t.noise(20, 3, 0.5), 0.2, 0.004)),
            Specular_IOR_Level=0.5,
            Sheen_Weight=0.3,
        )
    if (
        k == 'lacquer'
    ):  # Old lacquer: worn through at the rim and bottom edge, shiny where handled and dull elsewhere, fine scratches
        t = NT(k)
        f = t.noise(22, 7, 0.7)
        g = t.noise(4, 5, 0.65)
        s = t.noise(60, 3, 0.6, stretch=(1, 1, 9))
        c = t.tinted(t.mix(t.ramp(g, 0.3, 0.7), (0.72,) * 3, (1.12, 1.08, 1.05)), 0.85, 1.15)
        c = t.mix(t.ramp(s, 0.60, 0.72, 0, 0.45), c, t.mix(1.0, c, (2.2, 2.0, 1.8), 'MULTIPLY'))
        e = t.math('MULTIPLY', t.ramp(t.pt, 0.505, 0.56, 0, 1), t.ramp(f, 0.35, 0.60, 0.25, 1))
        c = t.mix(e, c, (0.085, 0.052, 0.030))
        c = t.mix(t.ramp(f, 0.62, 0.76, 0, 0.7), c, (0.070, 0.045, 0.028))
        r = t.math('ADD', t.ramp(g, 0.3, 0.7, 0.30, 0.52), t.math('MULTIPLY', e, 0.30))
        return t.fin(
            t.dust(c, 0.45, 0.20, 14), r, t.bump(f, 0.16, 0.002, t.bump(s, 0.10, 0.0008)), Specular_IOR_Level=0.5
        )
    if k == 'leather':
        t = NT(k)
        c = t.hsv(t.img('brown_leather', 'diff', 2.5), 0.66, 0.54)
        c = t.tinted(c)
        c = t.mix(t.ramp(t.noise(6, 7, 0.7), 0.4, 0.72, 0, 0.7), c, t.mix(1.0, c, (0.36, 0.31, 0.27), 'MULTIPLY'))
        return t.fin(
            t.dust(c, 0.3, 0.15),
            t.ramp(t.noise(9, 4, 0.6), 0.3, 0.7, 0.42, 0.72),
            t.bump(t.noise(12, 6, 0.7), 0.4, 0.008, t.nmap('brown_leather', 1.0, 2.5)),
        )
    if k == 'rope':
        t = NT(k)
        f = t.noise(40, 4, 0.7, t.uv, stretch=(6, 1.2, 1))
        c = t.mix(t.ramp(f, 0.3, 0.7), (0.19, 0.14, 0.085), (0.42, 0.335, 0.215))
        c = t.tinted(c)
        return t.fin(t.dust(c, 0.2, 0.12, 20), 0.95, t.bump(f, 0.8, 0.002))
    if k in ('wood', 'pole', 'plank'):
        tx, sc_, sa, va = {
            'wood': ('rough_wood', 1.6, 0.55, 0.70),
            'pole': ('fine_grained_wood', 2.0, 0.6, 0.62),
            'plank': ('weathered_brown_planks', 0.55, 0.6, 0.85),
        }[k]
        t = NT(k)
        c = t.hsv(t.img(tx, 'diff', sc_), sa, va)
        c = t.mix(1.0, c, (1.25, 1.05, 0.86), 'MULTIPLY')
        c = t.tinted(c, 0.7, 1.25)
        g = t.noise(9, 8, 0.7)
        c = t.mix(t.ramp(g, 0.45, 0.75, 0, 0.6), c, t.mix(1.0, c, (0.38, 0.34, 0.3), 'MULTIPLY'))
        e = t.ramp(t.pt, 0.51, 0.56, 0, 0.45)
        c = t.mix(e, c, (0.36, 0.29, 0.20))
        return t.fin(
            t.dust(c, 0.45, 0.18),
            t.ramp(g, 0.3, 0.7, 0.6, 0.88),
            t.bump(t.noise(60, 4, 0.7, t.uv, stretch=(5, 0.4, 1)), 0.35, 0.003, t.nmap(tx, 1.0, sc_)),
        )
    if k in ('wood_end', 'pole_end'):
        t = NT(k)
        w = t.n('ShaderNodeTexWave', wave_type='RINGS', rings_direction='SPHERICAL')
        w.inputs['Scale'].default_value = 60
        w.inputs['Distortion'].default_value = 2
        w.inputs['Detail'].default_value = 3
        t.l(t.uv, w.inputs[0])
        c = t.mix(w.outputs[1], (0.11, 0.075, 0.045), (0.23, 0.165, 0.105))
        return t.fin(t.dust(t.tinted(c), 0.3, 0.2), 0.92, t.bump(w.outputs[1], 0.4, 0.002))
    if k in ('bamboo', 'bamboo_end', 'wicker', 'straw'):
        t = NT(k)
        f = t.noise(50, 5, 0.7, t.uv, stretch=(8, 0.5, 1))
        a, b = {
            'bamboo': ((0.30, 0.20, 0.085), (0.50, 0.37, 0.18)),
            'bamboo_end': ((0.28, 0.19, 0.09), (0.40, 0.29, 0.15)),
            'wicker': ((0.16, 0.095, 0.045), (0.36, 0.24, 0.125)),
            'straw': ((0.30, 0.21, 0.09), (0.56, 0.43, 0.22)),
        }[k]
        c = t.mix(t.ramp(f, 0.3, 0.7), a, b)
        c = t.tinted(c, 0.6, 1.3)
        c = t.mix(t.ramp(t.noise(8, 6, 0.7), 0.45, 0.72, 0, 0.6), c, t.mix(1.0, c, (0.4, 0.34, 0.28), 'MULTIPLY'))
        return t.fin(
            t.dust(c, 0.35, 0.12), t.ramp(f, 0.3, 0.7, 0.5, 0.8), t.bump(f, 0.5, 0.0015), Specular_IOR_Level=0.4
        )
    if k in (
        'mat',
        'mat_fine',
        'wickerweave',
    ):  # Mats: twill herringbone; basket walls: over-one under-one. uv in meters, each split has its own shade
        t = NT(k)
        w, n, a, b = {
            'mat': (0.0135, 2, (0.30, 0.215, 0.10), (0.52, 0.41, 0.235)),
            'mat_fine': (0.006, 2, (0.36, 0.27, 0.14), (0.56, 0.45, 0.27)),
            'wickerweave': (0.010, 1, (0.17, 0.105, 0.05), (0.38, 0.26, 0.135)),
        }[k]
        q = t.n('ShaderNodeSeparateXYZ')
        wv = t.n('ShaderNodeVectorMath', operation='ADD')
        nz = t.n('ShaderNodeTexNoise')
        nz.inputs['Scale'].default_value = 7
        t.l(t.uv, nz.inputs['Vector'])
        z = t.n('ShaderNodeVectorMath', operation='SCALE')
        t.l(nz.outputs[1], z.inputs[0])
        z.inputs[3].default_value = 0.012
        t.l(t.uv, wv.inputs[0])
        t.l(z.outputs[0], wv.inputs[1])
        t.l(wv.outputs[0], q.inputs[0])
        u, v = [t.math('MULTIPLY', q.outputs[i], 1 / w) for i in (0, 1)]
        iu, iv = t.math('FLOOR', u), t.math('FLOOR', v)
        fu, fv = t.math('FRACT', u), t.math('FRACT', v)
        hu = t.math('PINGPONG', iu, 16.0) if n == 2 else iu
        on = t.math('LESS_THAN', t.math('FLOORED_MODULO', t.math('ADD', hu, iv), float(2 * n)), float(n) - 0.01)
        pr = lambda f: t.math(
            'SUBTRACT',
            1.0,
            t.math('POWER', t.math('ABSOLUTE', t.math('SUBTRACT', t.math('MULTIPLY', f, 2.0), 1.0)), 5.0),
        )
        h = t.math('ADD', t.math('MULTIPLY', on, pr(fu)), t.math('MULTIPLY', t.math('SUBTRACT', 1.0, on), pr(fv)))
        wn = []
        for i, sd in ((iu, 3.1), (iv, 57.7)):
            x = t.n('ShaderNodeTexWhiteNoise', noise_dimensions='1D')
            t.v(x.inputs['W'], t.math('ADD', i, sd))
            wn.append(x.outputs[0])
        g1 = t.noise(60, 4, 0.7, t.uv, stretch=(6, 0.4, 1))
        g2 = t.noise(60, 4, 0.7, t.uv, stretch=(0.4, 6, 1))
        mxf = lambda f, x, y: t.math('ADD', t.math('MULTIPLY', f, x), t.math('MULTIPLY', t.math('SUBTRACT', 1.0, f), y))
        r = t.math('ADD', t.math('MULTIPLY', mxf(on, wn[0], wn[1]), 0.65), t.math('MULTIPLY', mxf(on, g1, g2), 0.45))
        c = t.mix(t.ramp(r, 0.1, 0.95), a, b)
        c = t.mix(on, c, t.mix(1.0, c, (0.80, 0.77, 0.72), 'MULTIPLY'))
        c = t.mix(t.ramp(h, 0.0, 0.75, 0.85, 0), c, t.mix(1.0, c, (0.22, 0.18, 0.14), 'MULTIPLY'))
        c = t.tinted(c, 0.8, 1.15)
        st = t.noise(2.2, 7, 0.72)
        c = t.mix(t.ramp(st, 0.42, 0.72, 0, 0.75), c, t.mix(1.0, c, (0.42, 0.37, 0.31), 'MULTIPLY'))
        c = t.mix(t.ramp(t.noise(30, 5, 0.7), 0.62, 0.75, 0, 0.5), c, (0.20, 0.16, 0.11))
        return t.fin(
            t.dust(c, 0.45, 0.12),
            t.ramp(r, 0.2, 0.9, 0.55, 0.82),
            t.bump(h, 0.8, w * 0.16, t.bump(t.noise(9, 4, 0.6), 0.35, 0.012)),
            Specular_IOR_Level=0.35,
        )
    if k == 'millet':  # Millet and sesame: 2 mm grains
        t = NT(k)
        vo = t.n('ShaderNodeTexVoronoi')
        vo.inputs['Scale'].default_value = 430
        vo.inputs['Randomness'].default_value = 0.9
        t.l(t.obj, vo.inputs[0])
        q = t.n('ShaderNodeSeparateColor')
        t.l(vo.outputs['Color'], q.inputs[0])
        c = t.tinted((1, 1, 1), 0.9, 1.1)
        c = t.mix(1.0, c, t.mix(q.outputs[0], (0.62, 0.56, 0.48), (1.28, 1.22, 1.12)), 'MULTIPLY')
        c = t.mix(t.ramp(vo.outputs[0], 0.35, 0.75, 0, 0.75), c, t.mix(1.0, c, (0.35, 0.28, 0.20), 'MULTIPLY'))
        h = t.math('SUBTRACT', 1.0, vo.outputs[0])
        return t.fin(c, 0.7, t.bump(h, 0.9, 0.0016, t.bump(t.noise(24, 4, 0.6), 0.3, 0.006)))
    if k == 'paper':
        t = NT(k)
        f = t.noise(40, 6, 0.7)
        c = t.tinted(t.mix(t.ramp(f, 0.3, 0.7), (0.40, 0.31, 0.19), (0.52, 0.42, 0.275)), 0.8, 1.12)
        return t.fin(t.dust(c, 0.18, 0.10), 0.85, t.bump(t.noise(22, 5, 0.7), 0.55, 0.004, t.bump(f, 0.3, 0.001)))
    if k == 'dough':
        t = NT(k)
        f = t.noise(14, 5, 0.6)
        c = t.tinted(t.mix(t.ramp(f, 0.3, 0.7), (0.62, 0.55, 0.42), (0.70, 0.64, 0.52)), 0.9, 1.06)
        return t.fin(
            t.dust(c, 0.06, 0.03),
            0.62,
            t.bump(f, 0.15, 0.004, t.bump(t.noise(120, 3, 0.6), 0.12, 0.0008)),
            Subsurface_Weight=0.15,
            Subsurface_Scale=0.006,
        )
    if k == 'garlic':
        t = NT(k)
        f = t.noise(60, 5, 0.7, stretch=(1, 1, 0.25))
        c = t.tinted(t.mix(t.ramp(f, 0.35, 0.65), (0.88, 0.80, 0.80), (1.05, 1.04, 1.0)), 0.85, 1.1)
        return t.fin(
            t.dust(c, 0.10, 0.10, 14), 0.5, t.bump(f, 0.35, 0.0015), Subsurface_Weight=0.06, Subsurface_Scale=0.004
        )
    if k == 'grape':
        t = NT(k)
        f = t.noise(55, 5, 0.7)
        c = t.mix(t.ramp(f, 0.35, 0.7, 0.08, 0.42), t.tinted((1, 1, 1), 0.7, 1.5), (0.24, 0.235, 0.25))
        return t.fin(c, t.ramp(f, 0.35, 0.7, 0.28, 0.6), Subsurface_Weight=0.12, Subsurface_Scale=0.005)
    if k == 'soot':
        t = NT(k)
        return t.fin((0.008, 0.007, 0.006), 0.95)
    if k == 'ember':
        t = NT(k)
        f = t.noise(26, 5, 0.7)
        c = t.mix(t.ramp(f, 0.4, 0.6), (0.03, 0.027, 0.025), (0.22, 0.20, 0.185))
        m = t.fin(c, 0.95, t.bump(f, 0.6, 0.004))
        t.v(t.b.inputs['Emission Color'], (1.0, 0.20, 0.03))
        t.v(t.b.inputs['Emission Strength'], t.math('MULTIPLY', t.ramp(t.noise(14, 4, 0.6), 0.52, 0.66), 2.2))
        return m
    if k == 'winewater':
        t = NT(k)
        return t.fin(t.tinted((1, 1, 1)), 0.03, t.bump(t.noise(6, 2, 0.5), 0.05, 0.004), Specular_IOR_Level=0.5)
    if k == 'horn':
        t = NT(k)
        f = t.noise(30, 5, 0.7, t.uv, stretch=(4, 0.6, 1))
        c = t.mix(t.ramp(f, 0.35, 0.7, 0, 0.6), t.tint, t.mix(1.0, t.tint, (0.5, 0.42, 0.34), 'MULTIPLY'))
        return t.fin(c, t.ramp(f, 0.3, 0.7, 0.38, 0.6), t.bump(f, 0.4, 0.002), Specular_IOR_Level=0.5)
    if k in ('clay', 'clay_red', 'clay_coarse'):  # Grey pottery, red pottery, coarse pottery
        t = NT(k)
        f = t.noise(26, 8, 0.72)
        g = t.noise(3.2, 6, 0.68)
        s = t.noise(170, 3, 0.6)
        a, b = {
            'clay': ((0.095, 0.092, 0.088), (0.235, 0.225, 0.205)),
            'clay_red': ((0.165, 0.088, 0.056), (0.295, 0.170, 0.110)),
            'clay_coarse': ((0.15, 0.105, 0.07), (0.31, 0.23, 0.16)),
        }[k]
        c = t.mix(t.ramp(g, 0.3, 0.7), a, b)
        c = t.mix(t.ramp(f, 0.45, 0.72, 0, 0.45), c, t.mix(1.0, c, (1.6, 1.5, 1.35), 'MULTIPLY'))
        c = t.mix(t.ramp(s, 0.62, 0.72, 0, 0.5), c, (0.40, 0.36, 0.30))
        c = t.tinted(c, 0.78, 1.2)
        e = t.ramp(t.pt, 0.52, 0.58, 0, 0.5)
        c = t.mix(e, c, (0.36, 0.33, 0.28))
        ln = t.noise(9, 5, 0.7, stretch=(1, 1, 14))
        return t.fin(
            t.dust(c, 0.55, 0.24), 0.88, t.bump(f, 0.35, 0.003, t.bump(ln, 0.35, 0.004, t.bump(s, 0.25, 0.001)))
        )
    if k in ('glaze_white', 'celadon', 'sancai', 'glaze_brown', 'glaze_black'):
        t = NT(k)
        f = t.noise(20, 6, 0.65)
        g = t.noise(4, 5, 0.6)
        cr = t.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE')
        cr.inputs['Scale'].default_value = 95
        t.l(t.obj, cr.inputs[0])
        ln = t.math(
            'ADD', t.msk, t.math('MULTIPLY', t.math('SUBTRACT', t.noise(22, 3, 0.55, stretch=(1, 1, 0.3)), 0.5), 0.55)
        )
        bare = t.ramp(ln, 0.47, 0.51, 1, 0)
        thick = t.math('MULTIPLY', t.ramp(ln, 0.50, 0.62, 1, 0), t.math('SUBTRACT', 1.0, bare))
        run = t.noise(34, 4, 0.6, stretch=(1, 1, 0.12))
        if k == 'sancai':
            q = t.noise(9, 3, 0.5, stretch=(1, 1, 0.32), dist=0.5)
            w = t.noise(13, 3, 0.5, vec=t.obj, stretch=(1.1, 0.9, 0.22), dist=0.4)
            c = t.mix(t.ramp(q, 0.46, 0.54), (0.50, 0.40, 0.24), (0.30, 0.115, 0.022))
            c = t.mix(t.ramp(w, 0.54, 0.60), c, (0.048, 0.098, 0.036))
            c = t.mix(t.ramp(run, 0.62, 0.72, 0, 0.6), c, (0.50, 0.42, 0.27))
            c = t.tinted(c, 0.85, 1.12)
        else:
            a, b = {
                'glaze_white': ((0.46, 0.405, 0.31), (0.60, 0.555, 0.455)),
                'celadon': ((0.125, 0.135, 0.070), (0.245, 0.245, 0.145)),
                'glaze_brown': ((0.030, 0.016, 0.009), (0.105, 0.050, 0.021)),
                'glaze_black': ((0.008, 0.007, 0.006), (0.028, 0.020, 0.014)),
            }[k]
            c = t.tinted(t.mix(t.ramp(g, 0.3, 0.7), a, b), 0.82, 1.12)
            c = t.mix(
                t.ramp(run, 0.4, 0.75, 0, 0.35),
                c,
                t.mix(1.0, c, (0.62, 0.60, 0.50) if k != 'glaze_black' else (2.4, 1.7, 1.1), 'MULTIPLY'),
            )
            c = t.mix(t.math('MULTIPLY', thick, 0.55), c, t.mix(1.0, c, (0.55, 0.52, 0.40), 'MULTIPLY'))
        if k in ('glaze_white', 'celadon'):
            c = t.mix(t.ramp(cr.outputs[0], 0, 0.012, 0.28, 0), c, t.mix(1.0, c, (0.45, 0.38, 0.28), 'MULTIPLY'))
        e = t.ramp(t.pt, 0.53, 0.60, 0, 0.55)
        c = t.mix(e, c, (0.34, 0.27, 0.18))
        c = t.mix(t.ramp(f, 0.56, 0.74, 0, 0.45), c, t.mix(1.0, c, (0.55, 0.47, 0.37), 'MULTIPLY'))
        bd = t.mix(
            t.ramp(t.noise(30, 7, 0.7), 0.3, 0.7),
            {'celadon': (0.19, 0.125, 0.075), 'glaze_white': (0.38, 0.30, 0.205)}.get(k, (0.27, 0.185, 0.115)),
            {'celadon': (0.29, 0.21, 0.135), 'glaze_white': (0.50, 0.42, 0.31)}.get(k, (0.38, 0.28, 0.185)),
        )
        c = t.mix(bare, c, bd)
        r = t.math('MAXIMUM', t.ramp(f, 0.35, 0.7, 0.20, 0.52), t.math('MULTIPLY', bare, 0.9))
        gl = t.math('SUBTRACT', 1.0, bare)
        return t.fin(
            t.dust(c, 0.38, 0.13, 9),
            r,
            t.bump(
                t.math('ADD', f, t.math('MULTIPLY', gl, 0.8)),
                0.22,
                0.0025,
                t.bump(t.noise(7, 4, 0.6, stretch=(1, 1, 6)), 0.12, 0.004),
            ),
            Specular_IOR_Level=0.5,
            Coat_Weight=t.math('MULTIPLY', gl, 0.22),
            Coat_Roughness=0.18,
        )
    if k in ('iron', 'copper', 'bronze'):
        t = NT(k)
        f = t.noise(24, 8, 0.72)
        s = t.noise(120, 4, 0.7)
        if k == 'iron':
            c = t.mix(
                t.math('MULTIPLY', t.ramp(f, 0.44, 0.74), t.ramp(t.noise(4, 4, 0.6), 0.35, 0.65, 0.35, 1.0)),
                (0.034, 0.031, 0.029),
                (0.088, 0.048, 0.029),
            )
            return t.fin(
                t.dust(t.tinted(c), 0.3, 0.12), t.ramp(f, 0.35, 0.65, 0.48, 0.85), t.bump(s, 0.4, 0.0015), Metallic=0.55
            )
        a, b = (
            ((0.30, 0.125, 0.062), (0.105, 0.052, 0.032))
            if k == 'copper'
            else ((0.29, 0.19, 0.085), (0.085, 0.065, 0.038))
        )
        c = t.mix(t.ramp(f, 0.35, 0.65), a, b)
        c = t.mix(t.ramp(t.noise(13, 7, 0.75), 0.62, 0.72, 0, 0.55), c, (0.075, 0.13, 0.095))
        return t.fin(
            t.tinted(c),
            t.ramp(f, 0.35, 0.65, 0.30, 0.62),
            t.bump(s, 0.25, 0.0012),
            Metallic=t.ramp(f, 0.45, 0.7, 0.95, 0.45),
        )
    if k in ('bark', 'bark_end'):  # Twigs with bark on
        t = NT(k)
        f = t.noise(46, 6, 0.72, t.uv, stretch=(3.2, 0.55, 1))
        g = t.noise(9, 5, 0.65)
        c = t.mix(t.ramp(f, 0.32, 0.66), (0.050, 0.035, 0.024), (0.165, 0.120, 0.080))
        c = t.mix(t.ramp(g, 0.50, 0.72, 0, 0.65), c, (0.20, 0.175, 0.135))
        c = t.tinted(c, 0.7, 1.25)
        return t.fin(t.dust(c, 0.22, 0.08, 14), 0.93, t.bump(f, 0.9, 0.004, t.bump(g, 0.3, 0.006)))
    if k in ('mirror', 'steel'):  # Polished bronze mirror, ground blade: bright with dark blotches
        t = NT(k)
        f = t.noise(16, 7, 0.7)
        s = t.noise(90, 4, 0.7, t.uv, stretch=(1, 0.1, 1))
        a, b = (
            ((0.56, 0.47, 0.33), (0.20, 0.15, 0.085)) if k == 'mirror' else ((0.36, 0.35, 0.34), (0.10, 0.075, 0.055))
        )
        w = t.ramp(f, 0.48, 0.72)
        c = t.tinted(t.mix(w, a, b), 0.9, 1.08)
        return t.fin(
            c,
            t.math(
                'ADD',
                t.math('MULTIPLY', w, 0.38),
                t.ramp(s, 0.3, 0.7, 0.12, 0.24) if k == 'mirror' else t.ramp(s, 0.3, 0.7, 0.26, 0.42),
            ),
            t.bump(t.noise(5, 3, 0.5), 0.05, 0.003),
            Metallic=t.ramp(f, 0.55, 0.75, 0.97, 0.5),
        )
    if k == 'hide':  # Tanned leather: creased grain side, yellowish brown
        t = NT(k)
        f = t.noise(38, 6, 0.7)
        g = t.noise(5, 6, 0.65)
        c = t.tinted(t.mix(t.ramp(g, 0.3, 0.7), (0.160, 0.103, 0.066), (0.090, 0.056, 0.037)), 0.75, 1.2)
        c = t.mix(t.ramp(f, 0.55, 0.72, 0, 0.5), c, t.mix(1.0, c, (0.45, 0.38, 0.32), 'MULTIPLY'))
        return t.fin(
            t.dust(c, 0.28, 0.10, 14),
            t.ramp(f, 0.3, 0.7, 0.45, 0.75),
            t.bump(f, 0.5, 0.003, t.bump(t.noise(150, 3, 0.6), 0.3, 0.0008)),
        )
    if k in ('bread', 'mud', 'ash'):
        t = NT(k)
        f = t.noise(16, 7, 0.68)
        s = t.noise(70, 4, 0.7)
        if k == 'bread':
            c = t.mix(t.ramp(f, 0.32, 0.68), (0.52, 0.335, 0.155), (0.27, 0.115, 0.038))
            c = t.mix(t.ramp(s, 0.66, 0.74, 0, 0.8), c, (0.60, 0.49, 0.31))
            return t.fin(t.tinted(c), 0.72, t.bump(f, 0.5, 0.006, t.bump(s, 0.4, 0.002)), Specular_IOR_Level=0.35)
        a, b = (
            ((0.315, 0.24, 0.158), (0.385, 0.30, 0.205)) if k == 'mud' else ((0.05, 0.045, 0.04), (0.16, 0.145, 0.125))
        )
        c = t.tinted(t.mix(t.ramp(f, 0.3, 0.7), a, b))
        st = t.noise(60, 4, 0.7, stretch=(1, 1, 4))
        c = t.mix(t.ramp(st, 0.62, 0.74, 0, 0.5), c, (0.5, 0.41, 0.27))
        return t.fin(c, 0.95, t.bump(f, 0.7, 0.012, t.bump(s, 0.5, 0.004)))
    if k in ('fruit', 'grain', 'meat', 'leaf', 'paste'):  # Color comes entirely from tint
        t = NT(k)
        f = t.noise(30, 6, 0.7)
        s = t.noise(160, 3, 0.6)
        c = t.tinted((1, 1, 1), 0.75, 1.25) if k != 'grain' else t.tinted((1, 1, 1), 0.55, 1.45)
        c = t.mix(t.ramp(f, 0.45, 0.72, 0, 0.5), c, t.mix(1.0, c, (0.52, 0.42, 0.34), 'MULTIPLY'))
        r = {'fruit': 0.42, 'grain': 0.75, 'meat': 0.5, 'leaf': 0.6, 'paste': 0.85}[k]
        c = c if k == 'leaf' else t.mix(t.ramp(s, 0.66, 0.74, 0, 0.35), c, t.mix(1.0, c, (1.7, 1.6, 1.4), 'MULTIPLY'))
        return t.fin(
            t.dust(c, 0.15, 0.06, 14),
            r,
            t.bump(f, 0.3, 0.003, t.bump(s, 0.3, 0.001)),
            Subsurface_Weight=0.08 if k in ('fruit', 'meat') else 0.0,
            Subsurface_Scale=0.004,
        )
    raise KeyError(k)


# ---------------- Weaving ----------------
def basket(
    m,
    prof,
    ns=28,
    pitch=0.013,
    wr=0.0045,
    mat_='wicker',
    tint=(1, 1, 1),
    oval=(1, 1),
    seed=0,
    flat=(0.62, 1.35),
    stake=0.0045,
    rim=True,
    sag=0.02,
    bottom=True,
    per=3,
    sides=5,
    rimr=0.011,
    every=1,
):
    """A really woven basket: vertical stakes + over-one under-one weft + wrapped rim. prof=[(r,z)...] from base to mouth"""
    rg = np.random.default_rng(seed)
    pr = np.asarray(prof, float)
    P = spline(np.c_[pr, np.zeros(len(pr))], 0.006)[:, :2]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    L = s[-1]
    ph = rg.uniform(0, 6.28, 4)
    ox, oy = oval

    def at(sv, a, off=0.0):
        r = np.interp(sv, s, P[:, 0]) + off
        z = np.interp(sv, s, P[:, 1])
        k = 1 + sag * (np.sin(a * 2 + ph[0]) * 0.6 + np.sin(a * 3 + ph[1]) * 0.4) * z / max(P[-1, 1], 1e-3)
        return np.stack(
            [r * k * np.cos(a) * ox, r * k * np.sin(a) * oy, z + sag * 0.35 * np.sin(a * 2 + ph[2]) * z], -1
        )

    ns += ns % 2
    nr = int(L / pitch)
    na = ns * per
    a = np.arange(na) / na * 2 * np.pi
    amp = stake * 0.55 + wr * flat[0] * 0.75
    b = np.arange(sides) / sides * 2 * np.pi
    cu, su = np.cos(b) * wr * flat[0], np.sin(b) * wr * flat[1]
    for i in range(0, nr, every):
        sv = (i + 0.5) * pitch + rg.normal() * pitch * 0.06
        off = amp * np.cos(ns / 2 * a + np.pi * (i % 2))
        q = at(sv + 0.0008 * np.sin(a * 5 + i), a, off)
        q2 = at(np.minimum(sv + 0.004, L), a, off)
        ax = nrm(q2 - at(sv, a, off))
        rd = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        rd = nrm(rd - (rd * ax).sum(1)[:, None] * ax)
        sc = 1 + rg.normal() * 0.10
        V = q[:, None] + sc * (cu[None, :, None] * rd[:, None] + su[None, :, None] * ax[:, None])
        F, ii, jj = gridf(na, sides, True, True)
        c = a * P[:, 0].max()
        g = lambda x, y: np.stack(
            [(y / sides) * 0.02 + 0 * x, x / na * 2 * np.pi * np.interp(sv, s, P[:, 0]) + i * 0.31], -1
        )
        uv = np.stack([g(ii, jj), g(ii, jj + 1), g(ii + 1, jj + 1), g(ii + 1, jj)], 1)
        dk = 0.70 + 0.30 * np.clip(
            np.tile(cu / (wr * flat[0]), na) * 0.8 + np.repeat(off / amp, sides) * 0.35 + 0.2, 0, 1
        )
        m.add(V.reshape(-1, 3), F, uv, mat_, np.asarray(tint) * rg.uniform(0.72, 1.15) * dk[:, None], rg.random())
    for k in range(ns):
        an = 2 * np.pi * k / ns
        sv = np.linspace(0, L, max(6, int(L / 0.04)))
        tube(
            m,
            at(sv, np.full(len(sv), an)),
            stake,
            mat_,
            np.asarray(tint) * rg.uniform(0.6, 0.9),
            sides=5,
            caps=False,
            smooth=True,
        )
    if rim:
        n = ns * 3
        ar = np.arange(n + 1) / n * 2 * np.pi
        core = at(np.full(n + 1, L), ar)
        tube(m, core, rimr, mat_, np.asarray(tint) * 0.75, sides=8, caps=False)
        nt = int(ns * 2.6)
        t = np.linspace(0, 1, nt * 10 + 1)
        A = t * 2 * np.pi
        C = at(np.full(len(t), L), A)
        rd = np.stack([np.cos(A), np.sin(A), 0 * A], 1)
        w = t * nt * 2 * np.pi
        rr = rimr + wr * 0.4
        tube(
            m,
            C + rd * (np.cos(w) * rr)[:, None] + np.array([0, 0, 1]) * (np.sin(w) * rr)[:, None],
            wr * 0.95,
            mat_,
            np.asarray(tint),
            sides=5,
            caps=False,
            flat=(0.7, 1.2),
        )
    if bottom:
        r0 = P[0, 0]
        for i in range(int(r0 / pitch)):
            r = (i + 0.5) * pitch
            k = max(12, int(r * 2 * np.pi / 0.012))
            t = np.arange(k + 1) / k * 2 * np.pi
            tube(
                m,
                np.stack(
                    [r * np.cos(t) * ox, r * np.sin(t) * oy, P[0, 1] + 0.002 * np.cos(t * 8 + np.pi * (i % 2))], -1
                ),
                wr,
                mat_,
                np.asarray(tint) * rg.uniform(0.7, 1.05),
                sides=4,
                caps=False,
            )
    return at


def drape(m, fz, x0, x1, y0, y1, mat_='hemp', tint=(1, 1, 1), n=60, seed=0, amp=0.006, uvs=1.0, ell=None):
    """Cloth draped over something: z=fz(x,y), edges hang down"""
    x = np.linspace(x0, x1, n)
    y = np.linspace(y0, y1, n)
    X, Y = np.meshgrid(x, y, indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    wv = vnoise(P, 4, seed, 2) * 0.02
    X = X + wv.reshape(n, n)
    Y = Y + vnoise(P, 4, seed + 1, 2).reshape(n, n) * 0.02
    if ell:
        a, b, zt, dome = ell
        rho = np.maximum(np.hypot(X / a, Y / b), 1e-6)
        th = np.arctan2(Y / b, X / a)
        mr = (a + b) / 2
        over = np.maximum(rho - 1, 0) * mr
        fd = (np.sin(th * 9 + seed) + 0.6 * np.sin(th * 17 + seed * 2) + 0.4 * np.sin(th * 5 + 1)) * sm(over, 0.0, 0.10)
        k = 1 + (0.10 * (1 - np.exp(-over / 0.03)) + 0.055 * fd * np.minimum(over / 0.08, 1.6)) * 0.5
        ins = rho < 1
        Zb = np.where(ins, zt + dome * np.sqrt(np.maximum(1 - rho**2, 0)), zt - over * 0.96 + 0.0)
        X = np.where(ins, X, a * np.cos(th) * k)
        Y = np.where(ins, Y, b * np.sin(th) * k)
        fz = lambda *_: Zb
    Z = fz(X, Y) + amp * (vnoise(P, 16, seed + 2, 3) + 0.8 * np.abs(vnoise(P, 7, seed + 3, 2))).reshape(n, n)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F, i, j = gridf(n, n)
    d = np.stack([x, x], 0)
    g = lambda a, b: np.stack([x[a], y[b]], -1)
    uv = np.stack([g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)], 1) * uvs
    F = np.stack([F[:, 0], F[:, 3], F[:, 2], F[:, 1]], 1)
    m.add(V, F, uv, mat_, tint)
    return V.reshape(n, n, 3)

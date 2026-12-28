"""Boots and shoes, futou, head cloths, hats, buns, beards, belts, accessories, and small helpers for writing into Blender."""

import bpy
import numpy as np
import math
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import ppl_core as C
import ppl_cloth as K


# ---------- Write into Blender ----------
def mesh(name, X, Q, col, mat=None, uv=None, attrs={}, smooth=True, uvname='pat'):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(X).tolist(), [], [list(map(int, q)) for q in Q])
    o = bpy.data.objects.new(name, me)
    col.objects.link(o)
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    if uv is not None:
        l = me.uv_layers.new(name=uvname)
        uv = np.asarray(uv)
        if len(uv) == len(X):
            vi = np.zeros(len(me.loops), int)
            me.loops.foreach_get('vertex_index', vi)
            uv = uv[vi]
        l.data.foreach_set('uv', uv.astype(np.float32).ravel())
    for k, v in attrs.items():
        set_attr(o, k, v)
    if mat:
        me.materials.append(mat)
    return o


def set_attr(o, k, v):
    a = o.data.attributes.get(k) or o.data.attributes.new(k, 'FLOAT', 'POINT')
    a.data.foreach_set('value', np.asarray(v, np.float32))


def bind(o, rig, W, bones):
    """Add armature weights to the mesh so it follows the skeleton"""
    for i, n in enumerate(bones):
        ix = np.where(W[:, i] > 0.004)[0]
        if len(ix) == 0:
            continue
        g = o.vertex_groups.new(name=n)
        for v in ix:
            g.add([int(v)], float(W[v, i]), 'REPLACE')
    m = o.modifiers.new('Armature', 'ARMATURE')
    m.object = rig
    o.parent = rig


def bone_parent(o, rig, bone):
    """Hang rigidly from one bone; o's vertices are written as rest pose positions"""
    pb = rig.data.bones[bone]
    o.parent = rig
    o.parent_type = 'BONE'
    o.parent_bone = bone
    o.matrix_parent_inverse = (pb.matrix_local @ Matrix.Translation((0, pb.length, 0))).inverted()


def curves(name, strands, rad, col, mat, tip=0.25):
    """strands: (n,k,3); rad: radius (m), scalar or (n,)"""
    S = np.asarray(strands, np.float32)
    n, k, _ = S.shape
    d = bpy.data.hair_curves.new(name)
    d.add_curves([k] * n)
    d.position_data.foreach_set('vector', S.ravel())
    r = np.broadcast_to(np.asarray(rad, np.float32).reshape(-1, 1), (n, k)) * np.linspace(1, tip, k)[None]
    a = d.attributes.get('radius') or d.attributes.new('radius', 'FLOAT', 'POINT')
    a.data.foreach_set('value', r.astype(np.float32).ravel())
    d.materials.append(mat)
    o = bpy.data.objects.new(name, d)
    col.objects.link(o)
    return o


def rim(X, Q, uv, attrs, depth=0.012, th=0.0025, skip=None):
    """Turn a hem on all free edges: cloth has thickness, so edges don't look like paper."""
    X = np.asarray(X)
    N = K.vnormals(X, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]).astype(np.int32))
    Xs = [X]
    Qs = [Q]
    us = [uv]
    at = {k: [v] for k, v in attrs.items()}
    n = len(X)
    nb = [[] for _ in range(n)]
    for l in K.boundary_loops(Q):
        l = np.array(l)
        if len(l) < 8 or (skip is not None and skip[l].mean() > 0.5):
            continue
        c = np.roll(X[l], 1, 0) - np.roll(X[l], -1, 0)
        t = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
        inn = np.cross(N[l], t)
        # Inward: the side toward the adjacent face center
        a = X[l] - N[l] * th * 2
        b = X[l] - N[l] * th * 2 + inn * depth
        m = np.arange(len(l))
        qc = X[Q].mean(1)
        s0 = n
        Xs += [a, b]
        us += [uv[l], uv[l]]
        for k, v in attrs.items():
            at[k] += [v[l], v[l]]
        i0 = l
        i1 = s0 + m
        i2 = s0 + len(l) + m
        j = np.roll(m, -1)
        Qs += [np.stack([i0[j], i0, i1, i1[j]], 1), np.stack([i1[j], i1, i2, i2[j]], 1)]
        n += 2 * len(l)
    return np.concatenate(Xs), np.concatenate(Qs), np.concatenate(us), {k: np.concatenate(v) for k, v in at.items()}


def tube(P, r, n=8, flat=1.0, up=None, cap=True):
    """Sweep a tube along a polyline. r can be per point; flat<1 squashes it into a strap. Returns X,Q,uv"""
    P = np.asarray(P, float)
    k = len(P)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    r = np.broadcast_to(np.asarray(r, float), (k,))
    u = np.array(up if up is not None else ([0, 0, 1] if abs(T[0][2]) < 0.9 else [0, 1, 0]), float)
    X = []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    uv = []
    for i in range(k):
        a = np.cross(T[i], u)
        a /= max(np.linalg.norm(a), 1e-9)
        b = np.cross(a, T[i])
        u = b if up is None else u
        for j in range(n):
            th = 2 * np.pi * j / n
            X.append(P[i] + r[i] * (math.cos(th) * a * flat + math.sin(th) * b))
            uv.append((s[i], r[i] * th))
    Q = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(k - 1)
        for j in range(n)
    ]
    if cap:
        Q += [tuple(range(n))[::-1], tuple((k - 1) * n + j for j in range(n))]
    return np.array(X), Q, np.array(uv)


def revolve(prof, n=48, wob=None, ell=(1, 1)):
    """prof: [(r,z)...]"""
    X = []
    uv = []
    s = 0
    for i, (r, z) in enumerate(prof):
        if i:
            s += math.hypot(r - prof[i - 1][0], z - prof[i - 1][1])
        for j in range(n):
            th = 2 * np.pi * j / n
            q = 1 + (wob(th, i) if wob else 0)
            X.append((r * q * math.cos(th) * ell[0], r * q * math.sin(th) * ell[1], z))
            uv.append((th * max(p[0] for p in prof) * 0.7, s))
    Q = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(prof) - 1)
        for j in range(n)
    ]
    return np.array(X), Q, np.array(uv)


# ---------- Feet ----------
def voxel(X, F, size, smooth=8, col=None):
    me = bpy.data.meshes.new('vx')
    me.from_pydata(X.tolist(), [], F.tolist())
    o = bpy.data.objects.new('vx', me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new('r', 'REMESH')
    m.mode = 'VOXEL'
    m.voxel_size = size
    if smooth:
        q = o.modifiers.new('s', 'SMOOTH')
        q.iterations = smooth
        q.factor = 0.5
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    V = np.array([v.co[:] for v in e.vertices])
    Q = np.array(
        [list(p.vertices)[:4] if len(p.vertices) >= 4 else list(p.vertices) + [p.vertices[2]] for p in e.polygons]
    )
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(me)
    return V, Q


def footwear(b, s, top=0.27, grow=0.007, sole=0.012, size=0.0065, upturn=0.012, seed=0, toe_cap=0.0):
    """Inflate boots/shoes from the foot in the rest pose. Returns X,Q,weights."""
    k = b.H / 1.7
    V = b.V
    bone = [b.bi[x + s] for x in ('foot_', 'ball_', 'calf_')]
    sel = b.isbody & (b.W[:, bone].sum(1) > 0.5) & (V[:, 2] < (top + 0.05) * k)
    keep = np.zeros(len(V), bool)
    keep[sel] = True
    F = b.F[keep[b.F].all(1)]
    used = np.unique(F)
    mp = np.full(len(V), -1)
    mp[used] = np.arange(len(used))
    X = V[used].copy()
    F = mp[F].astype(np.int32)
    N = K.vnormals(X, F)
    X = X + N * grow
    # Cap
    e = {}
    for t in F:
        for a in range(3):
            e[(t[a], t[(a + 1) % 3])] = 1
    bd = [(a, c) for (a, c) in e if (c, a) not in e]
    c0 = len(X)
    X = np.r_[X, [X[[a for a, _ in bd]].mean(0)]]
    F = np.r_[F, [(c, a, c0) for a, c in bd]]
    X, Q = voxel(X, F, size, 10)
    j = C.joints(b)
    ax = (j['ball_' + s] - j['foot_' + s])[:2]
    ax /= np.linalg.norm(ax)
    y = (X[:, :2] - j['ball_' + s][:2]) @ ax
    L = max(y.max(), 1e-3)
    low = np.clip((0.016 - X[:, 2]) / 0.02, 0, 1)
    lat = np.stack([-ax[1], ax[0]])
    x = (X[:, :2] - j['ball_' + s][:2]) @ lat
    X[:, 2] = np.where(X[:, 2] < 0.016, -sole + (X[:, 2] > 0.004) * sole * 0.9, X[:, 2])
    X[:, 2] += upturn * np.clip(y / L, 0, 1) ** 2.2
    cut = X[:, 2] < top * k
    Q = Q[cut[Q].all(1)]
    u = np.unique(Q)
    m2 = np.full(len(X), -1)
    m2[u] = np.arange(len(u))
    X = X[u]
    Q = m2[Q]
    for l in K.boundary_loops(Q):
        X[l, 2] = np.where(
            X[l, 2] > top * k - 0.02,
            top * k + 0.006 * np.sin(np.arctan2(X[l, 1] - j['foot_' + s][1], X[l, 0] - j['foot_' + s][0])),
            X[l, 2],
        )
    # Bunched folds at the ankle
    z = X[:, 2]
    ank = j['foot_' + s][2]
    N = K.vnormals(X, np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]].astype(np.int32))
    rng = np.random.default_rng(seed + (1 if s == 'l' else 2))
    ph = rng.uniform(0, 6, 3)
    th = np.arctan2(X[:, 1] - j['foot_' + s][1], X[:, 0] - j['foot_' + s][0])
    if top > 0.15:
        X = (
            X
            + N
            * (
                np.exp(-(((z - ank - 0.035) / 0.05) ** 2))
                * 0.0032
                * np.sin(z * 190 + 2.2 * np.sin(th + ph[0]) + ph[1])
                * (0.5 + 0.5 * np.sin(th * 1.5 + ph[2]))
                + 0.004 * np.sin(z * 42 + th * 1.7 + ph[2]) * (z > ank)
            )[:, None]
        )
    kd = BVHTree.FromPolygons(V.tolist(), b.F[keep[b.F].all(1)].tolist())
    W = np.zeros((len(X), len(b.bones)))
    FF = b.F[keep[b.F].all(1)]
    for i, p in enumerate(X):
        co, n, t, d = kd.find_nearest(Vector(p))
        f = FF[t]
        W[i] = np.array(K._cp(np.array(co), V[f[0]], V[f[1]], V[f[2]])) @ b.W[f]
    return X, Q, W / W.sum(1, keepdims=True)


# ---------- Head ----------
def head_rig(b):
    m = b.isbody & (b.W[:, [b.bi['head'], b.bi['neck_01']]].sum(1) > 0.5)
    k = m[b.F].all(1)
    F = b.F[k]
    return F


def face(b):
    """Face rulers: mouth, nose base, chin, ears, brows, top of head"""
    V = b.V
    lip = V[b.grp['lips']]
    ear = V[b.grp['ears']]
    f = {}
    f['lip_top'], f['lip_bot'] = lip[:, 2].max(), lip[:, 2].min()
    f['lip_w'] = lip[:, 0].max()
    f['mouth'] = np.array([0, lip[:, 1].min(), (lip[:, 2].max() + lip[:, 2].min()) / 2])
    f['ear_y'] = ear[:, 1].mean()
    f['ear_x'] = np.abs(ear[:, 0]).max()
    f['ear_top'], f['ear_bot'] = ear[:, 2].max(), ear[:, 2].min()
    m = (
        b.isbody
        & (np.abs(V[:, 0]) < 0.004)
        & (V[:, 1] < f['mouth'][1] + 0.03)
        & (V[:, 2] < f['lip_bot'])
        & (V[:, 2] > f['lip_bot'] - 0.07)
    )
    q = V[m]
    front = q[q[:, 1] < q[:, 1].min() + 0.012]
    f['chin'] = front[:, 2].min()
    e = [o for k, o in b.parts.items() if k == 'Eyes'][0]
    ev = np.array([v.co[:] for v in e.data.vertices])
    f['eye_z'] = ev[:, 2].mean()
    f['top'] = b.H
    f['eye_y'] = ev[:, 1].min()
    hd = b.isbody & (V[:, 2] > f['eye_z'])
    f['back_y'] = V[hd, 1].max()
    f['front_y'] = V[hd, 1].min()
    f['cy'] = (f['back_y'] + f['front_y']) / 2
    return f


def ellipsoid(c, r, rotm=np.eye(3), n=(18, 12), fn=None):
    X = []
    Q = []
    a, b_ = n
    for i in range(b_ + 1):
        ph = -np.pi / 2 + np.pi * i / b_
        for j in range(a):
            th = 2 * np.pi * j / a
            p = np.array([math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)])
            X.append(np.asarray(c) + rotm @ (p * r))
    Q = [
        (i * a + j, i * a + (j + 1) % a, (i + 1) * a + (j + 1) % a, (i + 1) * a + j)
        for i in range(b_)
        for j in range(a)
    ]
    return np.array(X), np.array(Q)


def drape_head(
    b,
    fc,
    lobes=[],
    h=0.0055,
    R=0.25,
    shift=(0, 0.01),
    band=(0.030, 0.0),
    grow=0.006,
    pad=0.006,
    bend=2e-5,
    frames=80,
    seed=0,
    hang=0.0,
    tie=None,
    fit=0.72,
    edge=0.004,
    drop=0.0,
):
    """Head cloth/futou: a square of cloth over head and frame, tied tight around the forehead-occiput ring; folds form on their own. band=(front height above eyes, back height above eyes)"""
    F = head_rig(b)
    V = b.V.copy()
    N = K.vnormals(V, F)
    V = V + N * pad
    Fs = [F]
    Ps = [np.zeros(len(F), int)]
    n = len(V)
    Xs = [V]
    for i, (c, r, rm) in enumerate(lobes):
        X, Q = ellipsoid(c, r, rm)
        Xs.append(X)
        Fs.append(np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]] + n)
        Ps.append(np.full(2 * len(Q), 1 + i % 4))
        n += len(X)
    V = np.concatenate(Xs)
    F = np.concatenate(Fs).astype(np.int32)
    P = np.concatenate(Ps).astype(np.int32)
    top = V[np.unique(F)][:, 2].max()
    m = int(R / h)
    u = np.arange(-m, m + 1) * h
    A = np.stack(np.meshgrid(u, u, indexing='ij'), -1)
    g = K.Grid()
    g.sheet(A[:, ::-1], 0)
    P2, S, Q = g.done(drop=lambda P, S: np.hypot(P[:, 0], P[:, 1]) > R)
    c = K.Cloth()
    cy = fc['cy'] + shift[1]
    c.X = np.stack([P2[:, 0] + shift[0], P2[:, 1] + cy, np.full(len(P2), top + 0.012) - np.hypot(*P2.T) ** 2 * 0.5], 1)
    rr = np.hypot(*P2.T)
    ta = np.arctan2(P2[:, 1], P2[:, 0])
    bk = np.clip((np.sin(ta) - 0.25) / 0.6, 0, 1)
    sf = fit * (1 - bk * 0.75) * (1 + 0.12 * np.sin(ta * 3 + seed))
    a_ = 0.105
    q = np.minimum(rr / a_, 1.75)
    ro = rr * (1 - sf) + a_ * np.sin(q) * sf + np.maximum(rr - 1.75 * a_, 0) * sf * 0.3
    R3 = np.stack([ro * np.cos(ta), ro * np.sin(ta), -a_ * (1 - np.cos(q)) * sf], 1)
    K.finish(c, P2, Q, h, bend=bend, shear=4e-5, rest3=R3)
    zf, zb = fc['eye_z'] + band[0], fc['eye_z'] + band[1]
    yf, yb = fc['front_y'], fc['back_y']
    tilt = math.degrees(math.atan2(zf - zb, yb - yf))
    Rm = C.rot('x', -tilt)
    o = np.array([0, fc['cy'], (zf + zb) / 2])
    loc = (V - o) @ Rm
    near = np.abs(loc[:, 2]) < 0.012
    hm = np.zeros(len(V), bool)
    hm[np.unique(head_rig(b))] = True
    near &= hm
    nb = 72
    th = np.arange(nb) / nb * 2 * np.pi
    U = np.stack([np.cos(th), np.sin(th)], 1)
    ear = (
        (np.abs(V[:, 0]) > fc['ear_x'] - 0.016)
        & (V[:, 1] < fc['ear_y'] + 0.03)
        & (V[:, 1] > fc['ear_y'] - 0.03)
        & (V[:, 2] < fc['ear_top'] + 0.004)
    )
    sup = (loc[near & ~ear][:, :2] @ U.T).max(0)
    r = np.min(np.stack([np.roll(sup, -k) / np.cos(abs(k) * 2 * np.pi / nb) for k in range(-14, 15)]), 0)
    B = np.concatenate([Rm.T, o[None]])
    belt = dict(
        rad=r,
        mat=lambda f: B,
        half=0.0075,
        gap=lambda f: 0.0045 + 0.13 * max(0, 1 - f / 22.0),
        fr=0.97,
        mask=np.ones(len(P2), bool),
    )
    belts = [belt]
    if tie:  # (height above head top, half-width x, half-depth y, center shift back, tilt)
        dz, rx, ry, bk, tl = tie
        Rt = C.rot('x', tl)
        ot = np.array([0, fc['cy'] + bk, fc['top'] + dz])
        Bt = np.concatenate([Rt.T, ot[None]])
        belts.append(
            dict(
                rad=rx * ry / np.sqrt((ry * np.cos(th)) ** 2 + (rx * np.sin(th)) ** 2),
                mat=lambda f: Bt,
                half=0.007,
                gap=lambda f: 0.0015 + (0.12 if f < 26 else 0.12 * max(0, 1 - (f - 26) / 34.0)),
                fr=0.3,
                mask=np.hypot(P2[:, 0], P2[:, 1]) < 0.15,
            )
        )
    X, _ = K.simulate(
        c, [V] * frames, F, P, belts=belts, thick=grow * 0.5, mu=0.35, self_d=0.0042, fit=4, drag=2.0, damp=0.995
    )
    l = (X - o) @ Rm
    te = np.arctan2(l[:, 1], l[:, 0])
    ok = l[:, 2] > -0.010 - hang + edge * (np.sin(te * 2 + seed * 1.7) * 0.6 + np.sin(te * 5 + seed) * 0.4)
    Q = Q[ok[Q].all(1)]
    # Outer rim radius table (angle, height): the wraps follow it
    zs = np.linspace(-0.012, 0.050, 16)
    used = np.unique(Q)
    lu = l[used]
    rm_ = np.zeros((nb, len(zs)))
    ti = (te[used] / (2 * np.pi) * nb).astype(int) % nb
    ru = np.hypot(lu[:, 0], lu[:, 1])
    for a in range(nb):
        near_ = np.minimum((ti - a) % nb, (a - ti) % nb) <= 1
        for zi, z in enumerate(zs):
            m_ = near_ & (np.abs(lu[:, 2] - z) < 0.0055)
            rm_[a, zi] = np.percentile(ru[m_], 70) if m_.any() else np.nan
    base = np.where(np.isnan(rm_[:, 3]), r + 0.006, rm_[:, 3])[:, None]
    rm_ = np.where(np.isnan(rm_), base, rm_)
    from scipy import ndimage as nd

    rm_ = nd.gaussian_filter(rm_, (1.6, 0.8), mode=('wrap', 'nearest'))
    return X, Q, P2, dict(o=o, R=Rm, r=r, tilt=tilt, rm=rm_, zs=zs)


def wraps(info, n=3, seed=0, w=(0.013, 0.0055), lift=0.006, slant=0.007, th=0.0016, nth=180, nv=11):
    """Wraps tied across the forehead: each runs at a slant with its own width and tightness, folds angled along the pull."""
    from scipy import ndimage as nd

    rng = np.random.default_rng(seed + 5)
    parts = []
    zs = info['zs']
    rm = info['rm']
    nb = len(rm)
    for i in range(n):
        th_ = np.arange(nth) / nth * 2 * np.pi
        front = np.clip(0.5 - 0.5 * np.sin(th_), 0, 1)  # 1=front 0=back of head
        sg = 1 if (i + seed) % 2 else -1
        ph = rng.uniform(0, 6.28, 5)
        zc = (
            lift * (i * 0.9) * front
            + sg * slant * np.cos(th_) * rng.uniform(0.7, 1.2) * (0.35 + 0.65 * front)
            + 0.0022 * np.sin(3 * th_ + ph[0])
            + 0.0012 * np.sin(8 * th_ + ph[1])
        )
        hw = (
            (w[1] + (w[0] - w[1]) * front**1.2)
            * rng.uniform(0.8, 1.15)
            * (1 + 0.16 * np.sin(2 * th_ + ph[2]) + 0.08 * np.sin(7 * th_ + ph[3]))
        )
        X = []
        uv = []
        v = np.linspace(-1, 1, nv)
        for a in range(nth):
            for q in v:
                z = zc[a] + q * hw[a]
                r = (
                    nd.map_coordinates(
                        rm,
                        [[th_[a] / (2 * np.pi) * nb], [(z - zs[0]) / (zs[1] - zs[0])]],
                        order=1,
                        mode='grid-wrap' if False else 'nearest',
                    )[0]
                    if nb * th_[a] / (2 * np.pi) < nb - 1
                    else rm[-1, int(np.clip((z - zs[0]) / (zs[1] - zs[0]), 0, len(zs) - 1))]
                )
                fold = (
                    np.sin(q * 5.5 + sg * th_[a] * 2.2 + ph[4]) * 0.0009
                    + np.sin(q * 11 - sg * th_[a] * 3.1 + ph[0]) * 0.0005
                )
                e = 1 - abs(q) ** 6
                d = 0.0006 + th * (1 + 0.35 * i) * e + fold * e
                X.append(((r + d) * np.cos(th_[a]), (r + d) * np.sin(th_[a]), z))
                uv.append((th_[a] * 0.1, z + i * 0.05))
        Q = [
            (a * nv + j, ((a + 1) % nth) * nv + j, ((a + 1) % nth) * nv + j + 1, a * nv + j + 1)
            for a in range(nth)
            for j in range(nv - 1)
        ]
        parts.append((np.array(X) @ info['R'].T + info['o'], Q, np.array(uv)))
    return join(parts)


def lobes_tang(fc, h=0.060, w=0.027, lean=10, gap=0.022, back=0.022):
    """The inner frame of a Tianbao futou: two lobes, rounded top, tipped slightly forward"""
    c = np.array([0, fc['cy'] + back, fc['top'] + 0.000])
    return [
        (
            (sg * gap * 0.85, c[1] - 0.0, c[2] + h * 0.35),
            np.array([w, 0.040, h * 0.72]),
            C.rot('x', lean) @ C.rot('y', sg * 5),
        )
        for sg in (1, -1)
    ]


def band_ring(info, half=0.0065, th=0.0013, n=96, wob=0.0014, seed=0, grow=0.0042, uvk=1.0):
    r = info['r']
    rng = np.random.default_rng(seed)
    th_ = np.arange(n) / n * 2 * np.pi
    rr = np.interp(th_, np.arange(len(r) + 1) / len(r) * 2 * np.pi, np.r_[r, r[0]]) + grow
    ph = rng.uniform(0, 6, 4)
    X = []
    uv = []
    prof = [
        (0, -half),
        (th, -half * 0.8),
        (th * 1.3, -half * 0.2),
        (th * 0.7, half * 0.1),
        (th * 1.2, half * 0.5),
        (th * 0.8, half),
        (0, half),
    ]
    for d, z in prof:
        w = wob * (np.sin(3 * th_ + ph[0] + z * 90) + np.sin(7 * th_ + ph[1] + z * 200) * 0.5)
        a = np.stack(
            [(rr + d + w) * np.cos(th_), (rr + d + w) * np.sin(th_), z + wob * 1.5 * np.sin(2 * th_ + ph[2])], 1
        )
        X.append(a @ info['R'].T + info['o'])
        uv.append(np.stack([th_ * 0.1, np.full(n, z)], 1))
    m = len(prof)
    Q = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(m - 1)
        for j in range(n)
    ]
    return np.concatenate(X), Q, np.concatenate(uv)


def undercap(b, info, g=0.0035, lo=-0.004):
    """A scalp-hugging liner under the frame so no light shows through gaps in the futou"""
    F = head_rig(b)
    V = b.V
    N = K.vnormals(V, F)
    l = (V - info['o']) @ info['R']
    k = l[:, 2] > lo
    F = F[k[F].all(1)]
    u = np.unique(F)
    mp = np.full(len(V), -1)
    mp[u] = np.arange(len(u))
    return (V + N * g)[u], mp[F]


def strip_grid(L, w0, w1, h=0.007):
    nx = max(2, int(round(max(w0, w1) / h)))
    ny = int(L / h)
    t = np.linspace(0, 1, ny + 1)
    w = w0 + (w1 - w0) * t
    u = np.linspace(-0.5, 0.5, nx + 1)
    P = np.stack([u[None] * w[:, None], np.repeat(-t[:, None] * L, nx + 1, 1)], -1)
    g = K.Grid()
    I = g.sheet(P, 0)
    P2, S, Q = g.done()
    return P2, Q, I


# ---------- Hair and beard ----------
def scatter(V, F, wfn, n, rng):
    """Scatter points on the skin by a density function (tested per point, not per triangle)"""
    T = V[F]
    ar = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    m = np.maximum(np.maximum(wfn(T.mean(1)), wfn(T[:, 0])), np.maximum(wfn(T[:, 1]), wfn(T[:, 2])))
    m = np.maximum(m, wfn(T[:, :2].mean(1))) > 0
    p = ar * m
    if p.sum() <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    i = rng.choice(len(F), n * 14, p=p / p.sum())
    u = rng.random((n * 14, 2))
    f = u.sum(1) > 1
    u[f] = 1 - u[f]
    X = T[i, 0] + (T[i, 1] - T[i, 0]) * u[:, :1] + (T[i, 2] - T[i, 0]) * u[:, 1:]
    w = np.clip(wfn(X), 0, 1)
    ok = np.where(rng.random(len(X)) < w)[0][:n]
    X = X[ok]
    i = i[ok]
    N = np.cross(T[i, 1] - T[i, 0], T[i, 2] - T[i, 0])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return X, N, w[ok]


def grow(X, N, L, dirn, k=7, lift=0.35, grav=0.5, curl=0.0, clump=0.0, rng=None, nclump=40):
    """Grow k-point strands from skin points. dirn: (n,3) combing direction"""
    n = len(X)
    L = np.broadcast_to(L, (n,))
    d = C.unit(1) if False else dirn / np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-9)
    v = d * (1 - lift) + N * lift
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    P = [X - N * 0.001]
    st = (L / (k - 1))[:, None]
    ph = rng.uniform(0, 6.28, (n, 3))
    for i in range(1, k):
        t = i / (k - 1)
        v = v * (1 - 0.35) + d * 0.35
        v = v + np.array([0, 0, -1]) * grav * 0.18
        v = v + curl * np.sin(ph + t * 9) * 0.5
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        P.append(P[-1] + v * st)
    S = np.stack(P, 1)
    if clump > 0 and n > nclump:
        g = rng.choice(n, nclump, replace=False)
        own = ((X[:, None] - X[None, g]) ** 2).sum(-1).argmin(1)
        G = S[g][own]
        t = np.linspace(0, 1, k)[None, :, None]
        S = S + (G - S) * t**1.3 * clump
    return S


def outside(b, S, gap=0.0005):  # Hair and beard must not go into the face
    F = head_rig(b)
    T = BVHTree.FromPolygons(b.V.tolist(), F.tolist())
    S = S.copy()
    n, k, _ = S.shape
    for i in range(n):
        for a in range(1, k):
            co, nn, _, d = T.find_nearest(Vector(S[i, a]))
            q = (Vector(S[i, a]) - co).dot(nn)
            g = gap + 0.0012 * a / k
            if q < g:
                S[i, a:] += np.array(nn) * (g - q)
    return S


def beard(b, fc, style, rng, length=1.0, dens=1.0):
    return [outside(b, S) for S in _beard(b, fc, style, rng, length, dens)]


def _beard(b, fc, style, rng, length=1.0, dens=1.0):
    """style: any combination of 'm' moustache, 'g' chin beard, 'j' jawline sideburns, 'c' cheek whiskers; returns a list of strands"""
    F = head_rig(b)
    V = b.V
    mz = (fc['lip_top'] + fc['lip_bot']) / 2
    out = []
    my = fc['mouth'][1]
    cz = fc['chin']
    dep = lambda c: c[:, 1] - my
    if 'm' in style:
        lw = fc['lip_w']

        def f(c):  # Upper edge thins toward the nose, a light parting at the philtrum, outer corners thin too
            ax = np.abs(c[:, 0]) / lw
            lo = fc['lip_top'] - 0.0015 - 0.010 * np.clip(ax - 0.55, 0, 1)
            hi = fc['lip_top'] + 0.0115 - 0.004 * ax
            t = (c[:, 2] - lo) / np.maximum(hi - lo, 1e-4)
            return (
                (ax < 1.18)
                * (t > 0)
                * (t < 1)
                * (dep(c) < 0.03)
                * np.clip(1.15 - t * 0.95, 0, 1)
                * np.clip((1.2 - ax) / 0.35, 0, 1)
                * (1 - 0.65 * np.exp(-((c[:, 0] / 0.0025) ** 2)))
            )

        X, N, w = scatter(V, F, f, int(620 * dens), rng)
        sg = np.sign(X[:, 0] + rng.normal(0, 0.002, len(X)))[:, None]
        d = np.concatenate(
            [
                sg * (0.45 + np.abs(X[:, :1]) * 30) + rng.normal(0, 0.16, (len(X), 1)),
                np.full((len(X), 1), -0.30),
                -0.8 + rng.normal(0, 0.12, (len(X), 1)),
            ],
            1,
        )
        out.append(
            grow(
                X,
                N,
                length * rng.uniform(0.005, 0.0125, len(X)) * (1 + (np.abs(X[:, 0]) / lw) ** 2 * 0.8),
                d,
                lift=0.22,
                grav=0.5,
                clump=0.35,
                rng=rng,
                nclump=60,
            )
        )
    if 'g' in style:
        f = (
            lambda c: np.clip(1.15 - np.abs(c[:, 0]) / 0.021, 0, 1) ** 1.4
            * np.clip((fc['lip_bot'] - 0.002 - c[:, 2]) / 0.010, 0, 1)
            * (c[:, 2] < fc['lip_bot'] - 0.004)
            * (c[:, 2] > cz - 0.012)
            * (dep(c) < 0.035)
            * np.where(c[:, 2] > cz + 0.012, (np.abs(c[:, 0]) < 0.009) * 0.45, 1.0)
        )
        X, N, w = scatter(V, F, f, int(520 * dens), rng)
        d = np.tile([0, -0.12, -1.0], (len(X), 1)) + np.concatenate([-X[:, :1] * 14, np.zeros((len(X), 2))], 1)
        q = np.clip(1 - (X[:, 2] - cz) / 0.035, 0.25, 1)
        out.append(
            grow(
                X,
                N,
                length * rng.uniform(0.010, 0.050, len(X)) ** 1.0 * q,
                d + rng.normal(0, 0.10, (len(X), 3)),
                k=9,
                lift=0.25,
                grav=0.7,
                curl=0.10,
                clump=0.45,
                rng=rng,
                nclump=30,
            )
        )
    if 'j' in style or 'c' in style:
        full = 'c' in style

        def f(c):
            ax = np.abs(c[:, 0])
            jl = cz + np.clip((c[:, 1] - my) / (fc['ear_y'] - my), 0, 1) ** 1.3 * (fc['ear_bot'] - cz + 0.004)
            up = np.where(
                c[:, 1] < fc['ear_y'] - 0.028,
                mz
                - 0.004
                + (0.016 if full else -0.006) * np.clip((c[:, 1] - my) / 0.05, 0, 1)
                + 0.03 * np.clip((c[:, 1] - my - 0.05) / 0.03, 0, 1),
                fc['ear_top'] - 0.02,
            )
            lo = jl - 0.014
            soft = np.clip((up - c[:, 2]) / 0.012, 0, 1) * np.clip((c[:, 2] - lo) / 0.006, 0.25, 1)
            return (
                soft
                * (c[:, 2] > lo)
                * (c[:, 2] < up)
                * (c[:, 1] < fc['ear_y'] - 0.006)
                * (c[:, 1] > my + 0.002)
                * np.where((ax < fc['lip_w'] * 1.05) & (c[:, 2] > fc['lip_bot'] - 0.006), 0, 1.0)
            )

        X, N, w = scatter(V, F, f, int((4200 if full else 2200) * dens), rng)
        d = np.tile([0, -0.35, -1.0], (len(X), 1)) + rng.normal(0, 0.22, (len(X), 3))
        lo = np.clip((mz - X[:, 2]) / 0.05, 0.15, 1)
        out.append(
            grow(
                X,
                N,
                length * rng.uniform(0.012, 0.030 if full else 0.018, len(X)) * (0.45 + lo * 1.1),
                d,
                k=7,
                lift=0.42,
                grav=0.45,
                curl=0.28 if full else 0.08,
                clump=0.45,
                rng=rng,
                nclump=160,
            )
        )
    return out


def hairline(b, fc, rng, info=None, n=2600, L=(0.012, 0.026), nape=True):
    """Temple hair and short hair at the back showing under the futou or hat."""
    F = head_rig(b)
    V = b.V

    def f(c):
        side = (
            (np.abs(c[:, 0]) > 0.045)
            * (c[:, 1] < fc['ear_y'] - 0.004)
            * (c[:, 1] > fc['ear_y'] - 0.030)
            * (c[:, 2] < fc['eye_z'] + 0.05)
            * (c[:, 2] > fc['eye_z'] - 0.022)
        )
        bk = (
            (c[:, 1] > fc['ear_y'] + 0.012)
            * (c[:, 2] > fc['ear_bot'] - 0.012 + (np.abs(c[:, 0]) > 0.045) * 0.012)
            * (c[:, 2] < fc['eye_z'] + 0.06)
        )
        return side * 1.0 + bk * (1.0 if nape else 0.0)

    X, N, w = scatter(V, F, f, n, rng)
    d = np.where((X[:, 1] > fc['ear_y'])[:, None], np.array([[0, 0.25, 0.75]]), np.array([[0, 0.35, -0.9]]))
    return grow(X, N, rng.uniform(*L, len(X)), d, k=5, lift=0.10, grav=0.0, clump=0.25, rng=rng, nclump=120)


def scalp_attr(b, fc, cap_lo=None):
    """Darkening of scalp/temples: 0..1"""
    V = b.V
    a = np.zeros(len(V))
    a[b.grp['scalp']] = 1.0
    a[b.grp['ears']] = 0
    y, z, x = V[:, 1], V[:, 2], np.abs(V[:, 0])
    hm = b.W[:, b.bi['head']] > 0.4
    side = (
        np.clip((z - (fc['eye_z'] - 0.020)) / 0.02, 0, 1)
        * np.clip((y - (fc['ear_y'] - 0.034)) / 0.010, 0, 1)
        * (y < fc['ear_y'])
        * (x > 0.05)
    )
    a = np.maximum(a, side * hm * 0.9)
    e = b.obj.data.edges
    E = np.zeros(len(e) * 2, int)
    e.foreach_get('vertices', E)
    E = E.reshape(-1, 2)
    for _ in range(2):
        s = a.copy()
        c = np.ones(len(a))
        np.add.at(s, E[:, 0], a[E[:, 1]])
        np.add.at(c, E[:, 0], 1)
        np.add.at(s, E[:, 1], a[E[:, 0]])
        np.add.at(c, E[:, 1], 1)
        a = s / c
    a[b.grp['ears']] = 0
    return a


# ---------- Waist ----------
def belt_ring(s, X, mask, rad, mat, half=0.011, th=0.0035, grow=0.001, n=120, q=80, seed=0, sag=0.004):
    """Leather belt: one loop along the outer edge of the cinched cloth"""
    B = mat(len(s.frames) - 1)
    l = (X[mask] - B[3]) @ B[:3].T
    r0 = np.hypot(l[:, 0], l[:, 1])
    m = (np.abs(l[:, 2]) < half * 1.6) & (
        r0
        < np.interp(
            (np.arctan2(l[:, 1], l[:, 0]) / (2 * np.pi) % 1) * len(rad), np.arange(len(rad) + 1), np.r_[rad, rad[0]]
        )
        + 0.032
    )
    l = l[m]
    a = (np.arctan2(l[:, 1], l[:, 0]) / (2 * np.pi) * n).astype(int) % n
    r = np.hypot(l[:, 0], l[:, 1])
    base = np.interp(np.arange(n) / n * len(rad), np.arange(len(rad) + 1), np.r_[rad, rad[0]])
    out = base + 0.006
    for i in range(n):
        d = np.minimum((a - i) % n, (i - a) % n) <= 2
        if d.any():
            out[i] = max(np.percentile(r[d], q), base[i] + 0.004)
    for _ in range(6):
        out = np.maximum(
            (np.roll(out, 1) + out * 2 + np.roll(out, -1)) / 4,
            out * 0.0 + (np.roll(out, 1) + out * 2 + np.roll(out, -1)) / 4,
        )
    out = out + grow
    ang = np.arange(n) / n * 2 * np.pi
    Xs = []
    uv = []
    prof = [(-0.002, -half), (th * 0.8, -half), (th, -half * 0.7), (th, half * 0.7), (th * 0.8, half), (-0.002, half)]
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6)
    for d, z in prof:
        zz = z - sag * np.sin(ang + ph) * 0 - sag * (-np.sin(ang) * 0.5 + 0.5) + 0.0015 * np.sin(3 * ang + ph)
        Xs.append(np.stack([(out + d) * np.cos(ang), (out + d) * np.sin(ang), zz], 1) @ B[:3] + B[3])
        uv.append(np.stack([ang * 0.14, np.full(n, z)], 1))
    m = len(prof)
    Q = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(m - 1)
        for j in range(n)
    ]

    def at(theta, out_=0.0, dz=0.0):
        r_ = np.interp((theta / (2 * np.pi) % 1) * n, np.arange(n + 1), np.r_[out, out[0]]) + th + out_
        p = np.array([r_ * math.cos(theta), r_ * math.sin(theta), dz - sag * (-math.sin(theta) * 0.5 + 0.5)])
        nrm = np.array([math.cos(theta), math.sin(theta), 0])
        return p @ B[:3] + B[3], nrm @ B[:3], B[2]

    return np.concatenate(Xs), Q, np.concatenate(uv), at


def plate(c, n, up, w, h, t, bev=0.25):
    """Small square plates such as belt plaques and buckles"""
    n = C.unit(n)
    up = C.unit(up - n * (up @ n))
    a = np.cross(up, n)
    X = []
    for z, s in ((0, 1), (t * 0.7, 1), (t, 1 - bev)):
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            X.append(c + a * x * w / 2 * s + up * y * h / 2 * s + n * z)
    Q = [
        (i * 4 + j, i * 4 + (j + 1) % 4, (i + 1) * 4 + (j + 1) % 4, (i + 1) * 4 + j) for i in range(2) for j in range(4)
    ] + [(8, 9, 10, 11)]
    return np.array(X), Q


def join(parts):
    """parts: [(X,Q[,uv])] merged into one mesh"""
    X = []
    Q = []
    U = []
    n = 0
    for p in parts:
        X.append(p[0])
        Q += [tuple(int(i) + n for i in q) for q in p[1]]
        U.append(p[2] if len(p) > 2 and p[2] is not None else np.zeros((len(p[0]), 2)))
        n += len(p[0])
    return np.concatenate(X), Q, np.concatenate(U)


# ---------- Hats, straw sandals, buns ----------
def headband(b, fc, band):
    """One ring around the head: returns o,R,r(θ). band=(front rim height above eyes, back rim height)"""
    zf, zb = fc['eye_z'] + band[0], fc['eye_z'] + band[1]
    tilt = math.degrees(math.atan2(zf - zb, fc['back_y'] - fc['front_y']))
    R = C.rot('x', -tilt)
    o = np.array([0, fc['cy'], (zf + zb) / 2])
    V = b.V
    hm = np.zeros(len(V), bool)
    hm[np.unique(head_rig(b))] = True
    l = (V - o) @ R
    ear = (
        (np.abs(V[:, 0]) > fc['ear_x'] - 0.016)
        & (V[:, 1] < fc['ear_y'] + 0.03)
        & (V[:, 1] > fc['ear_y'] - 0.03)
        & (V[:, 2] < fc['ear_top'] + 0.004)
    )
    m = hm & (np.abs(l[:, 2]) < 0.012) & ~ear
    nb = 72
    th = np.arange(nb) / nb * 2 * np.pi
    U = np.stack([np.cos(th), np.sin(th)], 1)
    sup = (l[m][:, :2] @ U.T).max(0)
    r = np.min(np.stack([np.roll(sup, -k) / np.cos(abs(k) * 2 * np.pi / nb) for k in range(-14, 15)]), 0)
    return dict(o=o, R=R, r=r, tilt=tilt)


def hat(info, prof, n=72, grow=0.006, wob=0.0025, seed=0, sq=1.0, bend=(0, 0), round_=0.0, ell=1.0):
    """Hat: prof=[(extra radius dr on top of the scaled head girth, height z, roundness 0..1)...] running from inside to outside; bend: tip leans front/back or sideways"""
    rng = np.random.default_rng(seed)
    r = info['r'] + grow
    th = np.arange(n) / n * 2 * np.pi
    r = np.interp(th, np.arange(len(r) + 1) / len(r) * 2 * np.pi, np.r_[r, r[0]])
    ph = rng.uniform(0, 6.28, 6)
    X = []
    uv = []
    s = 0
    zmax = max(p[2] for p in prof)
    rm = r.mean()
    for i, (f, dr, z, c) in enumerate(prof):
        if i:
            s += math.hypot((f - prof[i - 1][0]) * rm + dr - prof[i - 1][1], z - prof[i - 1][2])
        ri = (r * (1 - c) + rm * c) * f + dr
        w = wob * (
            np.sin(2 * th + ph[0] + z * 14)
            + 0.7 * np.sin(3 * th + ph[1] - z * 21)
            + 0.4 * np.sin(7 * th + ph[2] + z * 33)
        )
        t = max(z, 0) / max(zmax, 1e-6)
        zz = z + wob * 1.6 * np.sin(2 * th + ph[3]) * min(1, abs(dr) * 20 + 0.3)
        X.append(
            np.stack(
                [
                    (ri + w * min(1, f * 2 + 0.2)) * np.cos(th) + bend[0] * t**1.8,
                    (ri + w * min(1, f * 2 + 0.2)) * np.sin(th) + bend[1] * t**1.8,
                    zz,
                ],
                1,
            )
        )
        uv.append(np.stack([th * rm, np.full(n, s)], 1))
    m = len(prof)
    Q = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(m - 1)
        for j in range(n)
    ]
    return np.concatenate(X) @ info['R'].T + info['o'], Q, np.concatenate(uv)


def hull2(P):
    P = np.unique(np.round(P, 5), axis=0)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(it):
        o = []
        for p in it:
            while (
                len(o) > 1
                and (o[-1][0] - o[-2][0]) * (p[1] - o[-2][1]) - (o[-1][1] - o[-2][1]) * (p[0] - o[-2][0]) <= 0
            ):
                o.pop()
            o.append(p)
        return o

    a = half(P)
    c = half(P[::-1])
    return np.array(a[:-1] + c[:-1])


def resample(P, n, closed=True):
    Q = np.r_[P, P[:1]] if closed else P
    e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, e[-1], n + 1)[:-1] if closed else np.linspace(0, e[-1], n)
    return np.stack([np.interp(t, e, Q[:, i]) for i in range(Q.shape[1])], 1)


def sandals(b, s, sole=0.012, seed=0):
    """Straw sandals: plaited sole + a few cord loops + a ring above the ankle"""
    V = b.V
    ft = b.isbody & (b.W[:, [b.bi['foot_' + s], b.bi['ball_' + s]]].sum(1) > 0.5)
    X = V[ft]
    j = C.joints(b)
    ax = (j['ball_' + s] - j['foot_' + s])[:2]
    ax /= np.linalg.norm(ax)
    lat = np.array([-ax[1], ax[0]])
    o = j['ball_' + s][:2]
    Y = (X[:, :2] - o) @ ax
    Z = X[:, 2]
    A = (X[:, :2] - o) @ lat
    k = b.H / 1.7
    low = Z < 0.022
    H = resample(hull2(np.stack([A[low], Y[low]], 1)), 48)
    c = H.mean(0)
    d = H - c
    H = c + d * (1 + 0.006 / np.linalg.norm(d, axis=1, keepdims=True))
    parts = []
    rng = np.random.default_rng(seed)
    P = []
    uv = []
    for f, z in ((1, 0.004), (1.015, -0.004), (1.0, -sole), (0.0, -sole)):
        q = c + (H - c) * f
        P.append(np.stack([*(o + q[:, :1] * lat + q[:, 1:] * ax).T, np.full(48, z)], 1))
        uv.append(q * 1.0)
    q = c + (H - c) * 0.0
    P.insert(0, np.stack([*(o + q[:, :1] * lat + q[:, 1:] * ax).T, np.full(48, 0.002)], 1))
    uv.insert(0, q)
    P = np.concatenate(P)
    Q = [
        (i * 48 + a, i * 48 + (a + 1) % 48, (i + 1) * 48 + (a + 1) % 48, (i + 1) * 48 + a)
        for i in range(4)
        for a in range(48)
    ]
    parts.append((P, Q, np.concatenate(uv)))
    y0, y1 = Y.min(), Y.max()
    for t, zc, sl, r in (
        (0.80, 0, 0.25, 0.0032),
        (0.68, 0, -0.3, 0.0032),
        (0.56, 0, 0.35, 0.0030),
        (0.30, 0.03, 1.0, 0.0030),
    ):
        yc = y0 + (y1 - y0) * t
        m = np.abs(Y + sl * Z - (yc + sl * zc)) < 0.006
        if m.sum() < 6:
            continue
        h = hull2(np.stack([A[m], Z[m]], 1))
        h = resample(h, 28)
        cc = h.mean(0)
        dd = h - cc
        h = cc + dd * (1 + (r * 0.9) / np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-6))
        h[:, 1] = np.maximum(h[:, 1], -0.002)
        y = yc + sl * zc - sl * h[:, 1]
        L = np.stack([*(o + h[:, :1] * lat + y[:, None] * ax).T, h[:, 1]], 1)
        L = np.r_[L, L[:1]]
        T = tube(L, r, 6, cap=False)
        parts.append(T)
    m = (np.abs(V[:, 2] - 0.095 * k) < 0.006) & b.isbody & (b.W[:, [b.bi['calf_' + s], b.bi['foot_' + s]]].sum(1) > 0.5)
    h = resample(hull2(V[m][:, :2]), 28)
    cc = h.mean(0)
    h = cc + (h - cc) * 1.05
    L = np.c_[h, 0.095 * k + 0.004 * np.sin(np.arange(28) * 0.45)]
    parts.append(tube(np.r_[L, L[:1]], 0.003, 6, cap=False))
    X, Q, uv = join(parts)
    W = near_weights(b, X, ft | m)
    return X, Q, uv, W


def near_weights(b, X, keep):
    F = b.F[keep[b.F].all(1)]
    T = BVHTree.FromPolygons(b.V.tolist(), F.tolist())
    W = np.zeros((len(X), len(b.bones)))
    for i, p in enumerate(X):
        co, n, t, d = T.find_nearest(Vector(p))
        f = F[t]
        W[i] = np.array(K._cp(np.array(co), b.V[f[0]], b.V[f[1]], b.V[f[2]])) @ b.W[f]
    return W / W.sum(1, keepdims=True)


def hairshell(b, fc, thick=0.012, side=0.010, top=0.006, back=0.006, knot=(0, 0.03, 0.02), low=0.0, seed=0, part=0.0):
    """Combed-up hair: the scalp pushed outward, fading into the skin at the hairline; UVs follow the combing direction toward the bun. knot: bun center relative to (0,cy,head top)"""
    V = b.V
    F = head_rig(b)
    a = np.zeros(len(V), bool)
    a[b.grp['scalp']] = True
    ears = np.zeros(len(V), bool)
    ears[b.grp['ears']] = True
    x, y, z = V.T
    ax = np.abs(x)
    sb = (z > fc['eye_z'] - 0.022 - low) & (y > fc['ear_y'] - 0.030) & (ax > 0.045)
    a |= sb & ~ears & (b.W[:, b.bi['head']] > 0.5)
    a |= (
        (y > fc['ear_y'] + 0.008)
        & (z > fc['ear_bot'] - 0.016 + 0.010 * (ax > 0.04))
        & (b.W[:, [b.bi['head'], b.bi['neck_01']]].sum(1) > 0.6)
        & ~ears
    )
    F = F[a[F].all(1)]
    u = np.unique(F)
    mp = np.full(len(V), -1)
    mp[u] = np.arange(len(u))
    X = V[u].copy()
    T = mp[F]
    N = K.vnormals(V, head_rig(b))[u]
    # Distance to the hairline
    cnt = {}
    for t in T:
        for i in range(3):
            e = (min(t[i], t[(i + 1) % 3]), max(t[i], t[(i + 1) % 3]))
            cnt[e] = cnt.get(e, 0) + 1
    bd = np.unique([v for e, c in cnt.items() if c == 1 for v in e])
    d = np.sqrt(((X[:, None] - X[bd][None]) ** 2).sum(-1).min(1))
    rl = 0.026 + 0.050 * np.clip((X[:, 1] - fc['ear_y']) / 0.03, 0, 1) * np.clip(
        (fc['ear_top'] + 0.03 - X[:, 2]) / 0.05, 0, 1
    )
    s = np.clip(d / rl, 0, 1)
    s = np.sqrt(1 - (1 - s) ** 2)
    k0 = np.array([knot[0], fc['cy'] + knot[1], fc['top'] + knot[2]])
    x, y, z = X.T
    th = (
        thick
        + side * np.clip((np.abs(x) - 0.045) / 0.03, 0, 1) * np.clip((fc['ear_top'] + 0.05 - z) / 0.05, 0, 1)
        + top * np.clip((z - fc['eye_z'] - 0.05) / 0.05, 0, 1)
        + back * np.clip((y - fc['ear_y'] - 0.03) / 0.05, 0, 1)
    )
    v = X - k0
    ang = np.arctan2(v[:, 0], -v[:, 1])
    dist = np.linalg.norm(v, axis=1)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 4)
    w = 0.0016 * np.sin(ang * 21 + ph[0]) + 0.0011 * np.sin(ang * 47 + ph[1])
    if part:
        th = th - part * np.exp(-((x / 0.006) ** 2)) * (y < fc['cy'] + 0.02)
    X = X + N * ((th + w) * s - 0.0012 * (1 - s))[:, None]
    return X, T, np.stack([dist, ang * 0.09], 1)


def coil(c, ax, R=0.028, r=0.018, turns=1.7, rise=0.012, lean=0.0, seed=0, n=60, flat=1.0):
    """A coiled hank of hair"""
    ax = C.unit(ax)
    a = C.unit(np.cross(ax, [0, 1, 0.2]))
    q = np.cross(ax, a)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    th = t * turns * 2 * np.pi + rng.uniform(0, 6)
    RR = R * (1 - 0.55 * t**1.5)
    P = (
        np.asarray(c)
        + RR[:, None] * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * q)
        + (t * rise * turns)[:, None] * ax
    )
    rr = r * (1 - 0.35 * t) * (1 + 0.05 * np.sin(th * 3))
    rr[:3] *= np.array([0.4, 0.7, 0.9])
    rr[-4:] *= np.array([0.95, 0.8, 0.6, 0.3])
    X, Q, uv = tube(P, rr, 16)
    return X, Q, uv


def layhair(X, Q, uv, n, rng, L=(0.03, 0.09), k=9, lift=0.0007, fly=0.05):
    """Lay a layer of real strands along UV.x over the hair shell and bun: hugging the surface with a few flyaways, so the silhouette is no longer a smooth rim"""
    from mathutils.bvhtree import BVHTree

    X = np.asarray(X, float)
    uv = np.asarray(uv, float)
    T = np.array([(f[0], f[j], f[j + 1]) for f in Q for j in range(1, len(f) - 1)], int)
    P = X[T]
    U = uv[T]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    u1, u2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
    det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]
    ok = (np.abs(det) > 1e-12) & (np.abs(U[:, :, 1].max(1) - U[:, :, 1].min(1)) < 0.05)
    D = (e1 * u2[:, 1:2] - e2 * u1[:, 1:2]) * np.sign(det)[:, None]
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    cr = np.cross(e1, e2)
    ar = np.linalg.norm(cr, axis=1)
    N = cr / np.maximum(ar, 1e-12)[:, None]
    N *= np.where((N * (P.mean(1) - X.mean(0))).sum(1) < 0, -1, 1)[:, None]
    if not ok.any():
        return np.zeros((0, k, 3))
    C0 = P[ok].mean(1)
    D0 = D[ok]
    bad = np.where(~ok)[0]
    for i in bad:
        D[i] = D0[((C0 - P[i].mean(0)) ** 2).sum(1).argmin()]
    B = BVHTree.FromPolygons([tuple(p) for p in X], [tuple(int(j) for j in t) for t in T])
    i = rng.choice(len(T), n, p=ar / ar.sum())
    r = rng.random((n, 2))
    f = r.sum(1) > 1
    r[f] = 1 - r[f]
    S = P[i, 0] + e1[i] * r[:, :1] + e2[i] * r[:, 1:]
    out = np.zeros((n, k, 3))
    le = rng.uniform(*L, n)
    up = rng.gamma(1.6, lift / 1.6, n) + 0.0002
    fl = rng.random(n) < fly
    sg = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    wob = rng.normal(0, 0.05, (n, 3))
    for a in range(n):
        p = S[a]
        j = i[a]
        d = D[j] * sg[a] + wob[a]
        st = le[a] / (k - 1)
        for q in range(k):
            t = q / (k - 1)
            h = (
                up[a] * (math.sin(math.pi * min(1.0, t * 1.15)) * 0.9 + 0.1)
                if not fl[a]
                else up[a] + 0.007 * t**2.2 * (le[a] / 0.06)
            )
            out[a, q] = p + N[j] * h
            z = B.find_nearest(tuple(p + d * st))
            if z[0] is None:
                out[a, q + 1 :] = out[a, q]
                break
            p = np.array(z[0])
            j = z[2]
            e = D[j] * sg[a] + wob[a]
            if e @ d < 0:
                e = -(D[j] * sg[a]) + wob[a]
            d = 0.55 * d + 0.45 * e
            d -= N[j] * (d @ N[j])
            d /= max(np.linalg.norm(d), 1e-9)
    return out

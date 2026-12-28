"""Awnings, shop banners, silks, blankets, sacks -> kit/cloth.blend. Without arguments, rebuilds everything; with collection name prefixes, builds only those (for debugging, not saved).
Method: every piece of cloth is settled with a cloth simulation and frozen (cut to real loom widths, loaded at real tie points), then patches, frayed edges and loose threads are added; patterns are drawn in code.
"""

import bpy
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit_pc_util import *

pi = math.pi
FU = 0.54  # A Tang bolt was about one chi eight cun wide, roughly 54 cm; all seams follow this
TX = 'assets/cloth'  # Pattern textures drawn by the code


# ==================== Cloth simulation ====================
def grid(nx, ny, w, h):
    """Flat cloth: returns points (ny*nx,3), cloth-space coordinates (m), quads. x across, y from 0 to -h"""
    x = np.linspace(-w / 2, w / 2, nx)
    y = np.linspace(0, h, ny)
    Y, X = np.meshgrid(y, x, indexing='ij')
    return np.stack([X, -Y, 0 * X], -1).reshape(-1, 3), np.stack([X + w / 2, Y], -1).reshape(-1, 2), grid_faces(ny, nx)


def simulate(
    rest,
    F,
    start,
    pins=(),
    end=None,
    frames=90,
    move=25,
    colliders=(),
    mass=0.35,
    tens=25,
    bend=1.2,
    shear=8,
    damp=6,
    air=1.5,
    quality=8,
    selfc=False,
    pressure=None,
    shrink=0.0,
    wind=None,
    ground=False,
    friction=8,
    cdist=0.006,
    sews=None,
    snap=None,
    gravity=1.0,
):
    """rest sets the true size of the cloth, start is where it begins, pins are carried from start to end. Returns the settled points"""
    sc = bpy.context.scene
    t0 = time.time()
    g0 = sc.gravity.copy()
    sc.gravity = (0, 0, -9.81 * gravity)
    tmp = bpy.data.collections.new('_sim')
    sc.collection.children.link(tmp)
    me = bpy.data.meshes.new('_c')
    me.from_pydata(
        np.asarray(rest).tolist(),
        [] if sews is None else [tuple(map(int, e)) for e in sews],
        [tuple(map(int, f)) for f in F],
    )
    o = bpy.data.objects.new('_c', me)
    tmp.objects.link(o)
    o.shape_key_add(name='rest')
    end = start if end is None else end
    for nm, V in (('a', start), ('b', end)):
        k = o.shape_key_add(name=nm)
        k.data.foreach_set('co', np.asarray(V, np.float32).ravel())
    K = me.shape_keys.key_blocks
    for f, a, b in ((1, 1, 0), (1 + move, 0, 1)):
        for nm, v in (('a', a), ('b', b)):
            K[nm].value = v
            K[nm].keyframe_insert('value', frame=f)
    if len(pins):
        vg = o.vertex_groups.new(name='pin')
        vg.add([int(i) for i in pins], 1.0, 'REPLACE')
    m = o.modifiers.new('c', 'CLOTH')
    s = m.settings
    s.quality = quality
    s.mass = mass * 1.0
    s.tension_stiffness = tens
    s.compression_stiffness = tens
    s.shear_stiffness = shear
    s.bending_stiffness = bend
    s.tension_damping = damp
    s.compression_damping = damp
    s.shear_damping = damp
    s.bending_damping = 0.5
    s.air_damping = air
    s.rest_shape_key = K['rest']
    if len(pins):
        s.vertex_group_mass = 'pin'
    if pressure:
        s.use_pressure = True
        s.uniform_pressure_force = pressure
    if shrink:
        s.shrink_min = shrink
    if sews is not None:
        s.use_sewing_springs = True
        s.sewing_force_max = 8
    c = m.collision_settings
    c.use_collision = bool(colliders) or ground
    c.distance_min = cdist
    c.collision_quality = 4
    c.friction = friction
    c.use_self_collision = selfc
    c.self_distance_min = cdist * 0.8
    cols = []
    for ob in list(colliders) + ([_plane()] if ground else []):
        if isinstance(ob, tuple):
            me2 = bpy.data.meshes.new('_k')
            me2.from_pydata(np.asarray(ob[0]).tolist(), [], [tuple(map(int, f)) for f in ob[1]])
            ob = bpy.data.objects.new('_k', me2)
        tmp.objects.link(ob)
        ob.modifiers.new('k', 'COLLISION')
        ob.collision.thickness_outer = 0.004
        ob.collision.cloth_friction = friction
        cols.append(ob)
    if wind:
        bpy.ops.object.effector_add(type='WIND')
        e = bpy.context.object
        [q.objects.unlink(e) for q in list(e.users_collection)]
        tmp.objects.link(e)
        e.field.strength = wind[0]
        e.field.noise = wind[2]
        e.field.flow = 0.3
        e.rotation_euler = wind[1]
    m.point_cache.frame_start = 1
    m.point_cache.frame_end = frames
    sc.frame_start = 1
    sc.frame_end = frames
    snaps = []
    for f in range(1, frames + 1):
        sc.frame_set(f)
        if snap and f in snap:
            snaps.append(_grab(o, len(rest)))
    V = _grab(o, len(rest))
    for ob in list(tmp.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.collections.remove(tmp)
    sc.gravity = g0
    sc.frame_set(1)
    print(
        f'  simulated {len(rest)} points {frames} frames {time.time()-t0:.0f}s lowest {V[:,2].min():.2f} finite {np.isfinite(V).all()}',
        flush=True,
    )
    return (V, snaps) if snap else V


def _grab(o, n):
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = e.to_mesh()
    V = np.empty(n * 3, np.float32)
    m.vertices.foreach_get('co', V)
    e.to_mesh_clear()
    return V.reshape(-1, 3).astype(float)


def _plane(s=8):
    me = bpy.data.meshes.new('_g')
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    return bpy.data.objects.new('_g', me)


def capsule(a, b, r, K=12, n=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = n or max(int(np.linalg.norm(b - a) / 0.06), 2)
    g = Geo()
    tube(g, a + (b - a) * np.linspace(0, 1, n)[:, None], r, K, cap=False)
    return np.concatenate(g.V), np.concatenate(g.F4)


# ==================== Cloth post-processing ====================
def up2(V, nx, ny, k=2):
    """Bicubic refinement of a regular grid"""

    def one(A, k):
        n = A.shape[0]
        t = np.linspace(0, n - 1, (n - 1) * k + 1)
        i = np.clip(t.astype(int), 0, n - 2)
        f = (t - i).reshape((-1,) + (1,) * (A.ndim - 1))
        P = np.concatenate([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]])
        a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
        return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)

    A = one(V.reshape(ny, nx, -1), k)
    A = one(A.transpose(1, 0, 2), k).transpose(1, 0, 2)
    return A


def normals(A):
    return nrm(np.cross(np.gradient(A, axis=1), np.gradient(A, axis=0)))


class Sheet:
    """A settled piece of cloth: grid points A(ny,nx,3) + cloth-space coordinates UV (m). Can sample any point, cut holes, add patches, emit loose threads"""

    def __init__(s, A, w, h, seed=0):
        s.A = A
        s.ny, s.nx = A.shape[:2]
        s.w, s.h = w, h
        s.N = normals(A)
        s.r = np.random.default_rng(seed)
        s.uv = np.stack(np.meshgrid(np.linspace(0, w, s.nx), np.linspace(0, h, s.ny)), -1)

    def at(s, u, v, B=None):
        B = s.A if B is None else B
        x = np.clip(np.asarray(u) / s.w, 0, 1) * (s.nx - 1)
        y = np.clip(np.asarray(v) / s.h, 0, 1) * (s.ny - 1)
        i = np.minimum(x.astype(int), s.nx - 2)
        j = np.minimum(y.astype(int), s.ny - 2)
        f = (x - i)[..., None]
        g = (y - j)[..., None]
        return (B[j, i] * (1 - f) + B[j, i + 1] * f) * (1 - g) + (B[j + 1, i] * (1 - f) + B[j + 1, i + 1] * f) * g

    def crumple(s, amp=0.0022, scale=9.0):
        """Set creases of old cloth: distinct fold ridges, not uniform noise"""
        U = s.uv.reshape(-1, 2)
        a = Noise(s.r, 2, scale * 0.5, 20)(U)
        b = Noise(s.r, 2, scale * 1.3, 24)(U)
        c = Noise(s.r, 2, 1.1, 12)(U)
        h = (1 - np.abs(a) * 2.2).clip(-1) * 0.7 + (1 - np.abs(b) * 2).clip(-1) * 0.4
        s.A = s.A + s.N * ((h * np.clip(0.6 + 0.9 * c, 0.1, 1.5)).reshape(s.ny, s.nx) * amp)[..., None]
        s.N = normals(s.A)
        return s

    def emit(s, g, mat=0, fray=0.0, holes=(), seams=(), sides='lrtb', **at):
        """Build the faces. fray=depth of edge fraying; holes=[(u,v,r)]. Loose threads hang at the torn spots."""
        U = s.uv
        e = np.full(U.shape[:2], 1.0)
        d = {'l': U[..., 0], 'r': s.w - U[..., 0], 't': U[..., 1], 'b': s.h - U[..., 1]}
        e = np.min([d[k] for k in sides], 0) if sides else e
        keep = np.ones(U.shape[:2], bool)
        if fray:
            n1 = Noise(s.r, 2, 3.0, 16)(U.reshape(-1, 2)).reshape(e.shape)
            n2 = Noise(s.r, 2, 16.0, 20)(U.reshape(-1, 2)).reshape(e.shape)
            keep &= e > fray * (np.clip(n1 - 0.75, 0, 1) * 3.5 + np.clip(n2, 0, 1) * 0.24 * (n1 > 0.25)) - 1e-6
        for hu, hv, hr in holes:
            th = np.arctan2(U[..., 1] - hv, U[..., 0] - hu)
            q = np.hypot((U[..., 0] - hu) * 1.0, (U[..., 1] - hv) * 0.6)
            keep &= q > hr * (1 + 0.35 * np.sin(3 * th + hu * 9) + 0.2 * np.sin(7 * th + hv * 5))
        F = grid_faces(s.ny, s.nx)
        k = keep.ravel()
        F = F[k[F].all(1)]
        # Loose threads on the border
        cnt = {}
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
        Es = np.sort(E, 1)
        u, c = np.unique(Es, axis=0, return_counts=True)
        B = u[c == 1]
        P = s.A.reshape(-1, 3)
        N = s.N.reshape(-1, 3)
        Uf = U.reshape(-1, 2)
        s.uv0 = Uf
        seam = np.zeros(len(Uf))
        for ax, p in seams:
            seam = np.maximum(seam, np.exp(-(((Uf[:, ax] - p) / 0.007) ** 2)))
        if fray or len(holes):  # Smear edge points along the edge so it doesn't show grid steps
            P = P.copy()
            Uf = Uf.copy()
            on = np.zeros(len(P), bool)
            on[B.ravel()] = 1
            gi, gj = np.divmod(np.arange(len(P)), s.nx)
            on &= (gi > 0) & (gi < s.ny - 1) & (gj > 0) & (gj < s.nx - 1)
            dg = np.bincount(B.ravel(), minlength=len(P))
            for _ in range(5):
                for Q in (P, Uf):
                    S_ = np.zeros_like(Q)
                    np.add.at(S_, B[:, 0], Q[B[:, 1]])
                    np.add.at(S_, B[:, 1], Q[B[:, 0]])
                    o_ = on & (dg == 2)
                    Q[o_] = Q[o_] * 0.45 + 0.55 * S_[o_] / 2
        P2 = P + N * (seam * 0.0028)[:, None]
        bnd = np.zeros(len(P))
        bnd[B.ravel()] = 1
        used = np.unique(F)
        mp = np.full(len(P), -1)
        mp[used] = np.arange(len(used))
        at = {k_: (v[used] if np.ndim(v) else v) for k_, v in at.items()}
        g.add(
            P2[used],
            mp[F],
            uv=Uf[used],
            mat=mat,
            edge=np.minimum(e.ravel()[used], 1.0),
            seam=seam[used],
            bnd=bnd[used],
            **at,
        )
        s.B = B
        return s

    def threads(s, g, mat, dens=60, L=(0.008, 0.05), r=0.00045, tint=0.5):
        B = s.B
        P = s.A.reshape(-1, 3)
        N = s.N.reshape(-1, 3)
        ln = np.linalg.norm(P[B[:, 0]] - P[B[:, 1]], axis=1)
        n = int(ln.sum() * dens)
        c = s.uv0.mean(0)
        for i in s.r.choice(len(B), n, p=ln / ln.sum()):
            a, b = B[i]
            p = P[a] + (P[b] - P[a]) * s.r.uniform()
            o = nrm(np.cross(P[b] - P[a], N[a]))
            q = nrm(s.uv0[a] - c)
            l = s.r.uniform(*L) * s.r.uniform(0.3, 1)
            d = o * s.r.choice([-1, 1]) * 0.6 + s.r.normal(0, 0.5, 3)
            t = np.linspace(0, 1, 5)[:, None]
            tube(
                g,
                p + d * t * l * 0.6 + np.array([0, 0, -1.0]) * (t**1.3) * l + s.r.normal(0, 0.0012, (5, 3)) * t,
                np.linspace(r, r * 0.5, 5),
                3,
                mat=mat,
                tint=tint + s.r.uniform(-0.2, 0.2),
            )

    def patch(s, g, u, v, w, h, rot=0.0, side=1, mat=0, thr=None, off=0.0022, tint=0.5, n=0.012, **at):
        """Patch: hugs the cloth, uneven corners, a ring of stitches around it"""
        nx, ny = max(int(w / n), 6), max(int(h / n), 6)
        a = np.linspace(-0.5, 0.5, nx)
        b = np.linspace(-0.5, 0.5, ny)
        X, Y = np.meshgrid(a, b)
        j = Noise(s.r, 2, 1.2, 8)
        X2 = X * w * (1 + 0.06 * np.sin(Y * 5 + rot * 7))
        Y2 = Y * h * (1 + 0.07 * np.cos(X * 4 + rot * 3))
        X2 = X2 + 0.012 * j(np.stack([X, Y], -1).reshape(-1, 2) * 2).reshape(X.shape)
        c, q = math.cos(rot), math.sin(rot)
        U = u + X2 * c - Y2 * q
        V = v + X2 * q + Y2 * c
        ed = np.minimum(np.minimum(X + 0.5, 0.5 - X) * w, np.minimum(Y + 0.5, 0.5 - Y) * h)
        N = s.at(U, V, s.N)
        puff = off * side * (1 + 0.9 * np.clip(ed / 0.03, 0, 1) * (1 + 0.5 * np.sin(U * 60) * np.cos(V * 47)))
        P = s.at(U, V) + N * puff[..., None]
        g.add(
            P.reshape(-1, 3),
            grid_faces(ny, nx),
            uv=np.stack([X * w + u * 3.1, Y * h + v * 2.3], -1).reshape(-1, 2),
            mat=mat,
            edge=np.maximum(ed.ravel(), 0.02),
            seam=np.exp(-((ed.ravel() / 0.006) ** 2)) * 0.6,
            tint=tint,
            bnd=0,
            **at,
        )
        if thr is not None:
            per = (
                [(t, -0.5) for t in np.linspace(-0.48, 0.48, int(w / 0.022))]
                + [(t, 0.5) for t in np.linspace(-0.48, 0.48, int(w / 0.022))]
                + [(-0.5, t) for t in np.linspace(-0.48, 0.48, int(h / 0.022))]
                + [(0.5, t) for t in np.linspace(-0.48, 0.48, int(h / 0.022))]
            )
            for x, y in per:
                k = np.array([0.93, 1.055]) + s.r.normal(0, 0.012, 2)
                xx = x * w * k
                yy = y * h * k
                uu = u + xx * c - yy * q + s.r.normal(0, 0.0015)
                vv = v + xx * q + yy * c
                p = s.at(uu, vv) + s.at(uu, vv, s.N) * side * (off * 2 + 0.0008)
                m = p.mean(0) + s.at(uu, vv, s.N).mean(0) * side * 0.0012
                tube(g, np.array([p[0], m, p[1]]), 0.0007, 4, mat=thr, tint=0.3)


def rope(g, P, r=0.006, mat=1, n=None, tint=0.5, sag=0.0):
    """Three-strand rope: three thin strands actually twisted together"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    n = n or int(np.clip(L / (r * 1.3), 6, 900))
    C = smooth_path(P, n) if len(P) > 2 else P[0] + (P[-1] - P[0]) * np.linspace(0, 1, n)[:, None]
    if sag:
        C = C - np.array([0, 0, 1.0]) * (sag * 4 * np.linspace(0, 1, n) * (1 - np.linspace(0, 1, n)))[:, None]
    T, A, B = frames(C)
    w = np.linspace(0, L / (r * 7.5), n) * 2 * pi
    for k in range(3):
        a = w + k * 2 * pi / 3
        tube(
            g,
            C + (A * np.cos(a)[:, None] + B * np.sin(a)[:, None]) * r * 0.52,
            r * 0.56,
            5,
            mat=mat,
            uvs=(1, 60),
            tint=tint,
        )


def loops(g, c, ax, R, r=0.0045, turns=3, mat=1, rng=None, tint=0.5, tail=0.1):
    """A few turns of rope around a pole, leaving two ends"""
    ax = nrm(ax)
    a = nrm(np.cross(ax, [0.3, 0.2, 1.0] if abs(ax[2]) < 0.8 else [1.0, 0, 0]))
    b = np.cross(ax, a)
    t = np.linspace(0, turns * 2 * pi, turns * 14)
    x = (t / (2 * pi) - turns / 2) * r * 2.05 + (rng.normal(0, r * 0.35, len(t)) if rng is not None else 0)
    tube(
        g,
        np.asarray(c) + ax * x[:, None] + (a * np.cos(t)[:, None] + b * np.sin(t)[:, None]) * (R + r * 0.8),
        r,
        6,
        mat=mat,
        uvs=(1, 60),
        tint=tint,
    )
    if rng is not None and tail:
        for s in (-1, 1):
            d = nrm(a * rng.normal(0, 1) + b * rng.normal(0, 1) + ax * s * 0.4)
            p = np.asarray(c) + nrm(d - ax * (d @ ax)) * (R + r * 1.5)
            l = tail * rng.uniform(0.5, 1.3)
            q = np.linspace(0, 1, 7)[:, None]
            tube(
                g,
                p + d * q * 0.03 + np.array([0, 0, -1.0]) * q**1.4 * l + rng.normal(0, 0.004, (7, 3)) * q,
                r * np.linspace(1, 0.9, 7),
                6,
                mat=mat,
                uvs=(1, 60),
                tint=tint,
            )


def lash(g, p, c, R, rng, r=0.0034, mat=1):
    """Tie a point of the cloth to a pole: two taut turns of cord over the pole, a small knot at the cloth edge, two loose ends"""
    x, y, z = p
    dy, dz = y - c[0], z - c[1]
    d = math.hypot(dy, dz)
    q = R + r
    th = math.atan2(dz, dy)
    al = math.acos(min(q / max(d, 1e-6), 1.0))
    for k in (-1, 1):
        a = np.linspace(th + al, th + 2 * pi - al, 18)
        X = x + k * r * 1.05 + np.linspace(-1, 1, 20) * rng.normal(0, 0.004)
        Y = np.concatenate([[y], c[0] + q * np.cos(a), [y]])
        Z = np.concatenate([[z], c[1] + q * np.sin(a), [z]])
        tube(g, np.stack([X, Y, Z], -1), r, 6, mat=mat, uvs=(1, 60), tint=0.5)
    loops(g, (x, y, z + 0.004), (rng.normal(0, 0.3), rng.normal(0, 0.3), 1), 0.0052, r, 2, mat, rng, tail=0.075)


def pole(g, a, b, r, rng, mat=2, taper=0.8, crook=0.012, tint=None):
    """Peeled wooden pole: bent, knotty, thinner at the top"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    n = max(int(L / 0.022), 8)
    t = np.linspace(0, 1, n)
    T = nrm(b - a)
    A = nrm(np.cross(T, [0.13, 0.9, 0.2]))
    B = np.cross(T, A)
    n1, n2 = Noise(rng, 1, 1.6, 6), Noise(rng, 1, 1.6, 6)
    e = np.sin(pi * t)
    C = (
        a
        + (b - a) * t[:, None]
        + (A * n1(t[:, None] * L * 0.35)[:, None] + B * n2(t[:, None] * L * 0.35)[:, None]) * (crook * L * e)[:, None]
    )
    K = 20
    th = np.linspace(0, 2 * pi, K + 1)
    R = r * (1 - (1 - taper) * t)
    nz = Noise(rng, 3, 1.0, 16)
    X = C[:, None] + R[:, None, None] * (A * np.cos(th)[None, :, None] + B * np.sin(th)[None, :, None])
    q = np.stack(
        [
            np.cos(th)[None] * np.ones((n, 1)) * 1.4,
            np.sin(th)[None] * np.ones((n, 1)) * 1.4,
            np.broadcast_to((t * L * 2.2)[:, None], (n, K + 1)),
        ],
        -1,
    )
    d = nz(q) * 0.05
    for _ in range(int(L * 1.6) + 1):
        kz, ka, kr = rng.uniform(0.05, 0.95) * L, rng.uniform(0, 2 * pi), rng.uniform(0.6, 1.1) * r
        dd = np.hypot((t * L - kz)[:, None] * 0.7, np.angle(np.exp(1j * (th - ka)))[None] * r) / kr
        d = d + 0.16 * np.exp(-(dd**2) * 2.5) - 0.10 * np.exp(-(dd**2) * 14)
    X = X + (X - C[:, None]) * d[..., None]
    uv = np.stack(
        [
            np.broadcast_to(th / (2 * pi) * 0.35 + rng.uniform(), (n, K + 1)),
            np.broadcast_to((t * L * 0.9)[:, None] + rng.uniform(), (n, K + 1)),
        ],
        -1,
    )
    tint = rng.uniform() if tint is None else tint
    g.add(X.reshape(-1, 3), grid_faces(n, K + 1), uv=uv.reshape(-1, 2), mat=mat, tint=tint, edge=1.0)
    for e_ in (0, -1):
        g.add(
            np.concatenate([X[e_, :-1], [C[e_] + (T if e_ else -T) * r * 0.12]]),
            np.array([[i, (i + 1) % K, K] if e_ else [(i + 1) % K, i, K] for i in range(K)]),
            uv=np.stack([np.append(np.cos(th[:-1]), 0) * 0.05 + 0.5, np.append(np.sin(th[:-1]), 0) * 0.05 + 0.5], -1),
            mat=mat,
            tint=tint * 0.5,
            edge=1.0,
        )
    return C, R


# ==================== Materials ====================
_m = {}


def cloth_mat(
    name,
    col,
    weave='hessian_380',
    tile=0.27,
    fade=None,
    stain=0.5,
    dirt=0.5,
    trans=0.30,
    rough=0.9,
    sheen=0.15,
    panel=0.18,
    wear=0.4,
    pat=None,
    nor=0.8,
    satin=0.0,
    strip=FU,
    weft=0,
    bright=1.0,
    slub=0.8,
    fadeamt=0.85,
    sat=1.0,
):
    """Cloth. UVs are in meters. Weave from a scanned texture; base color + per-width shade + sun bleaching + water rings + dirt at edges and corners + whitened crease ridges. pat=(image, repeats per meter, …) is the pattern."""
    if name in _m:
        return _m[name]
    m, n = material(name)
    uv = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    s = n('ShaderNodeSeparateXYZ', i={0: uv})
    u, v = s.outputs[0], s.outputs[1]
    tint, edge, seam = n.attr('tint'), n.attr('edge'), n.attr('seam')
    rnd = n('ShaderNodeObjectInfo').outputs['Random']
    wv = n('ShaderNodeMapping', i={0: uv, 3: (1 / tile,) * 3}).outputs[0]
    T = n.tex(ph(weave, 'diff'), wv)
    g = n('ShaderNodeRGBToBW', i={0: T}).outputs[0]
    a = pixels(ph(weave, 'diff'))
    mean = float(a[::16, ::16].mean())
    lin = mean**2.2 if mean > 0.04 else mean
    g = n.m('POWER', n.m('DIVIDE', g, lin), 0.95 if not satin else 0.8)
    g = n.m('MINIMUM', g, 1.7)
    if pat:
        P = n.tex(pat[0], n('ShaderNodeMapping', i={0: uv, 3: (1 / pat[1], 1 / pat[2], 1)}).outputs[0])
        base = n.mix(n.ramp(n.noise(3.0, 5, 0.6, uv), 0.3, 0.75, 0, pat[3] if len(pat) > 3 else 0.3), P, fade or col)
    else:
        base = col
    if sat != 1:
        base = n.hsv(base, 0.5, sat, 1.0)
    # Each width has its own shade (not cut from one bolt)
    cell = n(
        'ShaderNodeTexWhiteNoise',
        noise_dimensions='2D',
        i={
            0: n(
                'ShaderNodeCombineXYZ',
                i={
                    0: n.m('FLOOR', n.m('DIVIDE', v if weft else u, strip)),
                    1: n.m('FLOOR', n.m('MULTIPLY', tint, 23.7)),
                },
            )
        },
    ).outputs[0]
    base = n.hsv(
        base,
        n.ramp(cell, 0, 1, 0.5 - 0.012, 0.5 + 0.012, False),
        n.ramp(cell, 0, 1, 1 - panel * 0.7, 1 + panel * 0.4, False),
        n.ramp(cell, 0, 1, 1 - panel, 1 + panel, False),
    )
    if fade:
        base = n.mix(
            n.m(
                'MULTIPLY',
                n.ramp(n.noise(1.3, 6, 0.62, uv, dist=0.4), 0.34, 0.68, 0.05, fadeamt),
                n.ramp(n.noise(60, 4, 0.7, uv), 0.25, 0.7, 0.55, 1.0),
            ),
            base,
            fade,
        )
    base = n.mix(n.m('MULTIPLY', tint, 0.0), base, base) if False else base
    # Water stains: rings with dark edges
    w = n.noise(1.6, 5, 0.55, n('ShaderNodeVectorMath', operation='ADD', i={0: uv, 1: (3.7, 1.9, 0)}).outputs[0])
    ring = n.ramp(n.m('ABSOLUTE', n.m('SUBTRACT', w, 0.56)), 0.018, 0.0)
    ring2 = n.ramp(n.m('ABSOLUTE', n.m('SUBTRACT', w, 0.63)), 0.012, 0.0)
    inn = n.ramp(w, 0.545, 0.60)
    base = n.mix(
        n.m('MULTIPLY', n.m('MAXIMUM', ring, n.m('MULTIPLY', ring2, 0.6)), 0.55 * stain, clamp=True),
        base,
        n.mix(1.0, base, (0.52, 0.42, 0.30), 'MULTIPLY'),
    )
    base = n.mix(n.m('MULTIPLY', inn, 0.35 * stain), base, n.mix(1.0, base, (0.80, 0.72, 0.58), 'MULTIPLY'))
    # Dirt: edges, hem, patches of dull black here and there
    dn = n.noise(4.5, 7, 0.68, uv)
    de = n.m('MULTIPLY', n.ramp(edge, 0.20, 0.0), n.ramp(dn, 0.30, 0.62))
    dg = n.m(
        'MULTIPLY',
        n.ramp(
            n.noise(2.1, 7, 0.7, n('ShaderNodeVectorMath', operation='ADD', i={0: uv, 1: (9.1, 4.2, 0)}).outputs[0]),
            0.52,
            0.74,
        ),
        0.6,
    )
    base = n.mix(
        n.m('MULTIPLY', n.m('MAXIMUM', de, dg), dirt, clamp=True),
        base,
        n.mix(0.55, n.mix(1.0, base, (0.45, 0.38, 0.30), 'MULTIPLY'), (0.16, 0.125, 0.085)),
    )
    # Whitened crease ridges, seam impressions
    geo = n('ShaderNodeNewGeometry')
    pt = n.ramp(geo.outputs['Pointiness'], 0.505, 0.56)
    base = n.mix(n.m('MULTIPLY', pt, 0.45 * wear), base, n.mix(0.6, base, (0.52, 0.47, 0.39)))
    base = n.mix(n.m('MULTIPLY', seam, 0.35), base, n.mix(1.0, base, (0.55, 0.50, 0.44), 'MULTIPLY'))
    up = n('ShaderNodeSeparateXYZ', i={0: geo.outputs['Normal']}).outputs[2]
    base = n.mix(
        n.m('MULTIPLY', n.ramp(up, 0.5, 1.0), n.ramp(n.noise(7, 5, 0.6, uv), 0.3, 0.8, 0.04, 0.30 * dirt)),
        base,
        (0.40, 0.32, 0.225),
    )
    # Hand-spun yarn is uneven: slubs along warp and weft
    sl = lambda a, b, o: n.noise(
        1.0, 3, 0.6, n('ShaderNodeMapping', i={0: uv, 1: (o, o * 0.7, 0), 3: (a, b, 1)}).outputs[0]
    )
    y1, y2 = (sl(330, 3.0, 0.3), sl(3.0, 330, 0.8)) if not satin else (sl(500, 1.2, 0.3), sl(2.2, 430, 0.8))
    yy = n.m('ADD', n.m('MULTIPLY', y1, 0.5 if not satin else 0.25), n.m('MULTIPLY', y2, 0.5 if not satin else 0.75))
    g = n.m('MULTIPLY', g, n.m('ADD', 1 - slub * 0.95, n.m('MULTIPLY', yy, slub * 1.9)))
    col2 = n.mix(1.0, base, n('ShaderNodeCombineColor', i={0: g, 1: g, 2: g}).outputs[0], 'MULTIPLY')
    col2 = n.hsv(col2, 0.5, 1.0, bright)
    nm = n('ShaderNodeNormalMap', uv_map='UVMap', i={'Strength': nor, 'Color': n.tex(ph(weave, 'nor'), wv, True)})
    bp = n(
        'ShaderNodeBump',
        i={'Strength': 0.35, 'Distance': 0.0006, 'Height': n.noise(24, 5, 0.6, uv, dist=0.8), 'Normal': nm},
    )
    bp = (
        n(
            'ShaderNodeBump',
            i={
                'Strength': 0.55 * min(slub * 1.3, 1),
                'Distance': 0.0008 if not satin else 0.00035,
                'Height': yy,
                'Normal': bp,
            },
        )
        if slub
        else bp
    )
    p = n(
        'ShaderNodeBsdfPrincipled',
        i={
            'Base Color': col2,
            'Roughness': rough,
            'Specular IOR Level': 0.25 if not satin else 0.5,
            'Sheen Weight': sheen,
            'Sheen Roughness': 0.5,
            'Normal': bp,
        },
    )
    if satin:
        p.inputs['Roughness'].default_value = rough
        p.inputs['Specular IOR Level'].default_value = 0.42
        p.inputs['Sheen Weight'].default_value = 0.10
        p.inputs['Sheen Roughness'].default_value = 0.35
    x = p
    if trans:
        x = n(
            'ShaderNodeMixShader',
            i={
                0: trans,
                1: p,
                2: n('ShaderNodeBsdfTranslucent', i={'Color': n.hsv(col2, 0.5, 1.12, 1.25), 'Normal': bp}),
            },
        )
    finish(n, x)
    _m[name] = m
    return m


def wood_mat():
    if 'wood' in _m:
        return _m['wood']
    m, n = material('M_pole')
    uv = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    tint = n.attr('tint')
    T = n.tex(ph('rough_wood', 'diff'), uv)
    g = n('ShaderNodeRGBToBW', i={0: T}).outputs[0]
    g = n.m('MULTIPLY', n.m('POWER', g, 0.75), 2.6)
    pos = n('ShaderNodeTexCoord').outputs['Object']
    c = n.mix(n.m('FRACT', n.m('MULTIPLY', tint, 3.3)), (0.27, 0.215, 0.155), (0.235, 0.215, 0.19))
    c = n.mix(0.8, c, n('ShaderNodeCombineColor', i={0: g, 1: g, 2: g}).outputs[0], 'MULTIPLY')
    st = n.noise(1.0, 6, 0.65, n('ShaderNodeMapping', i={0: uv, 3: (38, 2.6, 1)}).outputs[0])
    c = n.mix(n.ramp(st, 0.55, 0.72, 0, 0.7), c, (0.075, 0.06, 0.045))
    c = n.mix(n.ramp(n.noise(5, 5, 0.6, pos), 0.45, 0.75, 0, 0.4), c, (0.36, 0.315, 0.255))
    z = n('ShaderNodeSeparateXYZ', i={0: pos}).outputs[2]
    c = n.mix(
        n.ramp(n.m('ADD', z, n.m('MULTIPLY', n.noise(9, 4, 0.6, pos), -0.3)), 0.25, -0.1, 0, 0.6),
        c,
        (0.30, 0.235, 0.16),
    )
    hand = n.ramp(n.m('ABSOLUTE', n.m('SUBTRACT', z, 1.25)), 0.45, 0.1, 0, 0.35)
    c = n.mix(hand, c, n.mix(1.0, c, (0.62, 0.52, 0.42), 'MULTIPLY'))
    b = n('ShaderNodeBump', i={'Strength': 0.6, 'Distance': 0.004, 'Height': n.m('ADD', st, g)})
    finish(
        n, n('ShaderNodeBsdfPrincipled', i={'Base Color': c, 'Roughness': 0.8, 'Specular IOR Level': 0.3, 'Normal': b})
    )
    _m['wood'] = m
    return m


def rope_mat(name='M_rope', a=(0.34, 0.265, 0.165), b=(0.22, 0.175, 0.12)):
    if name in _m:
        return _m[name]
    m, n = material(name)
    uv = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    s = n('ShaderNodeSeparateXYZ', i={0: uv})
    f = n.noise(
        1.0,
        4,
        0.6,
        n(
            'ShaderNodeCombineXYZ',
            i={
                0: n.m('ADD', n.m('MULTIPLY', s.outputs[0], 9), n.m('MULTIPLY', s.outputs[1], 0.9)),
                1: n.m('MULTIPLY', s.outputs[1], 0.25),
            },
        ),
    )
    c = n.mix(n.attr('tint'), a, b)
    c = n.mix(1.0, c, n.mix(f, (0.45, 0.43, 0.40), (1.5, 1.5, 1.45)), 'MULTIPLY')
    finish(
        n,
        n(
            'ShaderNodeBsdfPrincipled',
            i={
                'Base Color': c,
                'Roughness': 0.95,
                'Specular IOR Level': 0.15,
                'Normal': n('ShaderNodeBump', i={'Strength': 0.7, 'Distance': 0.0008, 'Height': f}),
            },
        ),
    )
    _m[name] = m
    return m


# ==================== Awnings ====================
RAW = (0.50, 0.415, 0.29)
RAWF = (0.60, 0.53, 0.41)
INDIGO = (0.075, 0.115, 0.17)
INDIGOF = (0.215, 0.265, 0.30)
OCHRE = (0.40, 0.255, 0.115)
OCHREF = (0.50, 0.385, 0.225)
GREY = (0.33, 0.305, 0.265)
GREYF = (0.47, 0.44, 0.385)
MADDER = (0.27, 0.085, 0.055)
MADDERF = (0.40, 0.21, 0.15)
BROWN = (0.20, 0.135, 0.085)


def awning(
    name,
    seed,
    w=4.0,
    d=2.25,
    hb=2.95,
    hf=2.45,
    val=0.22,
    col='raw',
    tie=0.42,
    slack=0.022,
    gather=0.02,
    mid=False,
    frontbar=True,
    guy=False,
    patches=5,
    holes=0,
    fray=0.02,
    npost=2,
    seamdir=0,
    prop=None,
    mass=0.35,
    bend=4.0,
    cuts=None,
    stain=0.7,
    lashed=True,
    side=None,
):
    """Origin on the ground directly below the wall edge; the cloth extends from the wall toward -Y."""
    rng = np.random.default_rng(seed)
    c = coll(name)
    slope = math.hypot(d, hb - hf)
    gather = gather if lashed else 0.003
    H = slope * (1 + slack) + val
    W = w * (1 + gather)
    step = 0.024
    nx, ny = int(W / step) + 1, int(H / step) + 1
    rest, uv, F = grid(nx, ny, W, H)
    U = uv[:, 0] - W / 2
    V = uv[:, 1]
    # Start: a slightly taut slope with the front edge hanging down
    k = np.clip(V / (slope * (1 + slack)), 0, 1)
    over = np.maximum(V - slope * (1 + slack), 0)
    zb = lambda x: hb + 0.02 * np.sin(x * 1.7 + seed)
    zf = (
        lambda x: hf
        + (0.03 * np.sin(x * 1.1 + seed * 2) if lashed else 0.010 * (x + w / 2) / w)
        - (0 if frontbar else 0.10 * (1 - (2 * x / w) ** 2))
    )
    X = U / (1 + gather)
    end = np.stack([X, -d * k - 0.035 * np.minimum(over / 0.03, 1), zb(X) * (1 - k) + zf(X) * k + 0.035 - over], -1)
    start = end + np.array([0, 0, 1.0]) * (0.10 * np.sin(k * pi)[:, None])
    wob = Noise(np.random.default_rng(seed + 90), 2, 2.6, 14)(np.stack([U, V * 0.55], -1))
    start[:, 1] += 0.012 * wob * (over > 0) * np.clip(over / 0.10, 0, 1)
    start[:, 2] += 0.010 * wob * (over <= 0) + rng.normal(0, 0.0004, len(U))
    start[:, 0] = (
        U  # Long-wave undulation only: per-point jitter would be kept by the cloth sim as rest shape and come out lumpy all over
    )
    row = lambda v: int(round(v / H * (ny - 1)))
    rf = row(slope * (1 + slack))
    pins = []
    ties = []
    nb = int(w / tie) + 1

    def tiept(j, x, zz, yy):
        i = int(round((x * (1 + gather) + W / 2) / W * (nx - 1)))
        i = min(max(i, 0), nx - 1)
        for di in (0, 1):
            for dj in (0, 1):
                q = min(j + dj, ny - 1) * nx + min(i + di, nx - 1)
                pins.append(q)
                end[q] = [x + di * 0.012, yy, zz]
        ties.append((x, yy, zz))

    for x in np.linspace(-w / 2 + 0.02, w / 2 - 0.02, nb) + np.r_[0, rng.normal(0, 0.05, nb - 2), 0]:
        tiept(0, x, float(zb(x)) - (0.045 if lashed else -0.03) - abs(rng.normal(0, 0.015)), -0.03)
    if frontbar:
        if lashed:
            for x in np.linspace(-w / 2 + 0.02, w / 2 - 0.02, nb + 1) + np.r_[0, rng.normal(0, 0.05, nb - 1), 0]:
                tiept(rf, x, float(zf(x)) - 0.03 - abs(rng.normal(0, 0.01)), -d + 0.05)
        else:
            for i in range(nx):
                q = rf * nx + i
                x = X[i]
                pins.append(q)
                end[q] = [x, -d, float(zf(x)) + 0.041]
    else:
        for x in np.linspace(-w / 2 + 0.02, w / 2 - 0.02, npost):
            tiept(rf, x, hf, -d + 0.03)
    if prop:
        pu, pv, pz = prop
        q0 = row(pv) * nx + int((pu / W + 0.5) * nx)
        r2 = np.hypot(U - pu, V - pv)
        s = np.where(r2 < 0.05)[0]
        pins += list(s)
        zc = end[q0, 2] + pz
        end[s, 2] = zc - r2[s] * 0.3
        start[s, 2] += pz * 0.5
    V1 = simulate(
        rest,
        F,
        start,
        sorted(set(pins)),
        end,
        frames=85,
        move=22,
        mass=mass,
        bend=bend,
        tens=30,
        shear=10,
        air=2.0,
        quality=9,
        colliders=(
            [capsule((-w / 2 - 0.2, -d, hf), (w / 2 + 0.2, -d, hf), 0.03)] if (frontbar and lashed is False) else []
        ),
    )
    sh = Sheet(up2(V1, nx, ny), W, H, seed).crumple(0.0017, 8.0)
    g = Geo()
    pal = dict(
        raw=(RAW, RAWF),
        indigo=(INDIGO, INDIGOF),
        ochre=(OCHRE, OCHREF),
        grey=(GREY, GREYF),
        mix=(GREY, RAWF),
        madder=(MADDER, MADDERF),
    )[col]
    A = cloth_mat(
        'M_awn_' + name[-2:],
        pal[0],
        fade=pal[1],
        stain=stain,
        dirt=0.65,
        trans=0.36,
        nor=1.5,
        panel=0.32 if col == 'mix' else 0.16,
        weft=seamdir,
    )
    P2 = cloth_mat('M_patch_raw', (0.50, 0.42, 0.30), fade=RAWF, stain=0.3, trans=0.42)
    P3 = cloth_mat('M_patch_ind', (0.13, 0.175, 0.225), fade=(0.26, 0.30, 0.32), stain=0.3, trans=0.36)
    P4 = cloth_mat('M_patch_brn', (0.29, 0.205, 0.135), fade=(0.40, 0.32, 0.22), stain=0.3, trans=0.36)
    mats = (A, rope_mat(), wood_mat(), P2, P3, P4, rope_mat('M_thread', (0.42, 0.34, 0.23), (0.26, 0.21, 0.15)))
    L = W if not seamdir else H
    seams = [(seamdir, x) for x in np.arange(FU, L - 0.08, FU)]
    hl = [(rng.uniform(0.4, W - 0.4), rng.uniform(0.3, H - 0.3), rng.uniform(0.018, 0.055)) for _ in range(holes)]
    if cuts:
        hl += cuts
    sh.emit(g, 0, fray=fray, holes=hl, seams=seams, tint=rng.uniform())
    sh.threads(g, 6, 45)
    for _ in range(patches):
        sh.patch(
            g,
            rng.uniform(0.3, W - 0.3),
            rng.uniform(0.25, H - 0.25),
            rng.uniform(0.10, 0.34),
            rng.uniform(0.09, 0.28),
            rng.normal(0, 0.25),
            side=int(rng.choice([-1, -1, 1])),
            mat=int(rng.choice([3, 3, 4, 5])),
            thr=6,
            tint=rng.uniform(),
        )
    # Poles and ropes
    pole(g, (-w / 2 - 0.22, 0, hb), (w / 2 + 0.20, 0.01, hb + 0.015), 0.032, rng, crook=0.006)
    if frontbar:
        pole(g, (-w / 2 - 0.25, -d, hf), (w / 2 + 0.22, -d, hf + 0.01), 0.030, rng, crook=0.006 if lashed else 0.0012)
    px = np.linspace(-w / 2 + 0.05, w / 2 - 0.05, npost)
    for x in px:
        lean = rng.normal(0, 0.03)
        top = hf + (0.10 if frontbar else 0.12)
        y0 = -d - 0.045 if frontbar else -d - 0.02
        pole(
            g,
            (x + lean, y0 - (0.03 if frontbar else 0.10), -0.25),
            (x, y0, top + rng.uniform(0.02, 0.16)),
            0.040,
            rng,
            crook=0.008,
        )
        if frontbar:
            loops(g, (x, -d - 0.02, hf), (1, 0, 0), 0.062, 0.006, 3, 1, rng)
            loops(g, (x, -d - 0.03, hf + 0.005), (0, 0.25, 1), 0.058, 0.006, 3, 1, rng)
        else:
            loops(g, (x, -d - 0.01, hf - 0.01), (0, 0, 1), 0.040, 0.006, 4, 1, rng, tail=0.18)
        if guy:
            gx = x + np.sign(x or 1) * 0.35
            e = np.array([gx, -d - 1.05, 0.0])
            rope(g, [(x, -d - 0.02, hf + 0.02), e + [0, 0, 0.03]], 0.006, 1, sag=0.03)
            pole(g, e + [0, -0.05, 0.16], e + [0, 0.06, -0.15], 0.022, rng, taper=0.7)
            loops(g, e + [0, -0.015, 0.06], (0, -0.3, 1), 0.021, 0.006, 3, 1, rng)
    for x, y, z in ties:  # Short cords tying on the cloth
        back = y > -0.5
        R = 0.032
        z0 = float(hb if back else hf)
        y0 = 0.0 if back else -d
        if not frontbar and not back:
            continue
        if lashed or back:
            lash(g, (x, y, z), (y0, z0 + 0.004), R, rng)
    if prop:
        q = sh.at(np.array([pu + W / 2]), np.array([pv]))[0]
        pole(g, (q[0] + rng.normal(0, 0.05), q[1] + 0.05, -0.2), (q[0], q[1], q[2] - 0.012), 0.034, rng)
    if side is not None:  # A curtain hanging on one side against the afternoon sun
        sx = side * (w / 2 - 0.02)
        hw = d * 0.86
        hh = 1.25
        n1, n2 = int(hw * 1.12 / 0.026) + 1, int(hh / 0.026) + 1
        r_, u_, f_ = grid(n1, n2, hw * 1.12, hh)
        top_ = lambda y: hb + (hf - hb) * (-y / d) - 0.05
        s0 = np.stack(
            [np.full(len(r_), sx) + 0.02 * np.sin(u_[:, 0] * 14), -(u_[:, 0] / 1.12 + 0.10), 0 * u_[:, 0]], -1
        )
        s0[:, 2] = [top_(y) for y in s0[:, 1]]
        s0[:, 2] -= u_[:, 1]
        pn = [i for i in range(n1) if (i % int(0.24 / 0.026)) < 2 or i > n1 - 3]
        V2 = simulate(r_, f_, s0, pn, s0, frames=70, move=5, mass=0.35, bend=0.8, wind=(120, (0, pi / 2 * side, 0), 3))
        sh2 = Sheet(up2(V2, n1, n2), hw * 1.12, hh, seed + 1).crumple(0.002)
        sh2.emit(g, 3, fray=0.025, seams=[(0, FU), (0, 2 * FU)], sides='lrb', tint=0.7)
        sh2.threads(g, 6, 60)
        sh2.patch(g, 0.6, 0.7, 0.2, 0.16, 0.1, 1, 4, 6)
    obj(name, g.mesh(name, mats), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


AWN = dict(
    C_awning_01=dict(seed=1, w=4.0, d=2.2, col='raw', patches=6, holes=1),
    C_awning_02=dict(
        seed=2,
        w=3.4,
        d=2.1,
        hb=2.8,
        hf=2.35,
        col='indigo',
        frontbar=False,
        guy=True,
        val=0.0,
        slack=0.02,
        patches=3,
        fray=0.03,
    ),
    C_awning_03=dict(
        seed=3,
        w=4.8,
        d=2.4,
        hb=3.05,
        hf=2.35,
        col='mix',
        npost=3,
        patches=9,
        holes=2,
        prop=(0.7, 1.25, 0.13),
        stain=0.9,
    ),
    C_awning_04=dict(seed=4, w=3.2, d=2.0, hb=2.85, hf=2.4, col='ochre', val=0.30, lashed=False, patches=3, side=1),
    C_awning_05=dict(
        seed=5,
        w=4.2,
        d=2.5,
        hb=2.95,
        hf=2.5,
        col='grey',
        slack=0.075,
        gather=0.035,
        patches=7,
        holes=4,
        fray=0.05,
        stain=1.3,
        tie=0.6,
    ),
    C_awning_06=dict(
        seed=6,
        w=5.0,
        d=2.2,
        hb=3.0,
        hf=2.5,
        col='raw',
        seamdir=1,
        val=0.34,
        lashed=False,
        npost=3,
        patches=4,
        stain=1.0,
    ),
)


# ==================== Reed-mat shed ====================
def mat_tex():
    """Herringbone reed mat: individual split, flattened reed strips, over two under two, changing direction at intervals"""
    p = TX + '/mat_diff.jpg'
    if os.path.exists(os.path.join(ROOT, p)) and os.path.exists(os.path.join(ROOT, TX + '/mat_nor.jpg')):
        return
    r = np.random.default_rng(8)
    N = 2048
    q = 16
    m = N // q
    I = np.arange(m)
    i, j = np.meshgrid(I, I, indexing='ij')
    fl = ((j // 16) % 2) * 2 - 1
    over = ((i * fl + j) % 4) < 2
    ov = np.kron(over, np.ones((q, q)))
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    fx = (x % q + 0.5) / q - 0.5
    fy = (y % q + 0.5) / q - 0.5
    prof = lambda f: np.sqrt(np.clip(1 - (f / 0.52) ** 2, 0, 1)) ** 0.7

    def nz(sx, sy):
        a = r.normal(size=(N, N))
        f = np.fft.rfft2(a)
        ky = np.fft.fftfreq(N)[:, None]
        kx = np.fft.rfftfreq(N)[None]
        b = np.fft.irfft2(f * np.exp(-2 * (pi * sy * ky) ** 2 - 2 * (pi * sx * kx) ** 2), (N, N))
        return b / b.std()

    fv, fh = nz(1.0, 30), nz(30, 1.0)
    cv = r.normal(0, 1, m)[x // q] + 0.35 * nz(3, 90)
    ch = r.normal(0, 1, m)[y // q] + 0.35 * nz(90, 3)
    hv = prof(fx) * (0.62 + 0.38 * np.cos(((y / q + 0.5) % 4 - 2 + (x // q) % 4) * pi / 4 * 0)) + 0.04 * fv
    hh = prof(fy) + 0.04 * fh
    H = np.where(ov > 0, hv, hh)
    # Slightly lower where it passes underneath
    b = blur_wrap(ov, 3.0)
    H = H * 0.75 + 0.25 * np.where(ov > 0, b, 1 - b) * 1.0
    c = np.where(ov > 0, cv, ch) * 0.10 + np.where(ov > 0, fv, fh) * 0.05
    base = np.array([0.72, 0.61, 0.42])
    old = np.array([0.50, 0.41, 0.29])
    t = np.clip(0.45 + c * 2.0 + 0.22 * nz(160, 160), 0, 1)[..., None]
    C = (old * (1 - t) + base * t) * (1 + c[..., None] * 0.6) * (0.42 + 0.58 * np.clip(H * 1.25, 0, 1))[..., None]
    C = C * (1 - 0.35 * (nz(9, 9) > 2.4))[..., None]
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * 2.6
    gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * 2.6
    n = nrm(np.stack([-gx, -gy, np.ones_like(gx)], -1))
    save_img('mat_d', C, p)
    save_img('mat_n', n * 0.5 + 0.5, TX + '/mat_nor.jpg', True)


def reed_mat():
    if 'reed' in _m:
        return _m['reed']
    mat_tex()
    m, n = material('M_reedmat')
    uv = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    c = n.tex(TX + '/mat_diff.jpg', uv)
    tint = n.attr('tint')
    edge = n.attr('edge')
    c = n.mix(n.ramp(n.noise(1.7, 6, 0.65, uv), 0.4, 0.68, 0, 0.75), c, n.mix(1.0, c, (0.62, 0.60, 0.60), 'MULTIPLY'))
    c = n.mix(n.m('MULTIPLY', tint, 0.55), c, n.mix(1.0, c, (0.78, 0.80, 0.86), 'MULTIPLY'))
    c = n.mix(n.ramp(n.noise(4, 6, 0.7, uv), 0.55, 0.75, 0, 0.5), c, (0.115, 0.095, 0.07))
    c = n.mix(n.ramp(edge, 0.10, 0.0, 0, 0.45), c, (0.13, 0.105, 0.075))
    nm = n('ShaderNodeNormalMap', uv_map='UVMap', i={'Strength': 1.0, 'Color': n.tex(TX + '/mat_nor.jpg', uv, True)})
    p = n('ShaderNodeBsdfPrincipled', i={'Base Color': c, 'Roughness': 0.55, 'Specular IOR Level': 0.4, 'Normal': nm})
    t = n('ShaderNodeBsdfTranslucent', i={'Color': c})
    finish(n, n('ShaderNodeMixShader', i={0: 0.13, 1: p, 2: t}))
    _m['reed'] = m
    return m


def matshade(
    name,
    seed,
    w=4.0,
    d=2.3,
    hb=2.8,
    hf=2.4,
    mats=(
        (-1.05, -1.02, 2.25, 1.62, 0.02),
        (1.05, -0.98, 2.25, 1.6, -0.035),
        (-1.0, 0.10, 2.3, 1.55, -0.02),
        (1.08, 0.12, 2.2, 1.6, 0.04),
    ),
    npur=5,
    flap=True,
):
    rng = np.random.default_rng(seed)
    c = coll(name)
    g = Geo()
    M = (reed_mat(), rope_mat(), wood_mat())
    cols = []
    z = lambda y: hb + (hf - hb) * (-y / d)
    pole(g, (-w / 2 - 0.2, 0, hb - 0.03), (w / 2 + 0.2, 0, hb - 0.02), 0.033, rng)
    pole(g, (-w / 2 - 0.25, -d, hf - 0.03), (w / 2 + 0.2, -d, hf - 0.045), 0.033, rng)
    cols += [
        ((-w / 2 - 0.2, 0, hb - 0.03), (w / 2 + 0.2, 0, hb - 0.02), 0.033),
        ((-w / 2 - 0.25, -d, hf - 0.03), (w / 2 + 0.2, -d, hf - 0.045), 0.033),
    ]
    pur = np.linspace(-w / 2, w / 2, npur) + rng.normal(0, 0.06, npur)
    for x in pur:
        a, b = (x, 0.10, z(0.10) + 0.030), (x + rng.normal(0, 0.08), -d - rng.uniform(0.10, 0.35), z(-d - 0.2) + 0.030)
        pole(g, a, b, 0.021, rng, crook=0.012)
        cols.append((a, b, 0.021))
        loops(g, (x, -d, hf + 0.0), (1, 0, 0.2), 0.05, 0.004, 2, 1, rng, tail=0.08)
        loops(g, (x, 0, hb + 0.0), (1, 0, 0.2), 0.05, 0.004, 2, 1, rng, tail=0.08)
    for x in np.linspace(-w / 2 + 0.05, w / 2 - 0.05, 2 if w < 4.5 else 3):
        pole(g, (x + rng.normal(0, 0.04), -d - 0.09, -0.25), (x, -d - 0.065, hf + 0.12), 0.042, rng)
        loops(g, (x, -d - 0.03, hf - 0.03), (1, 0, 0), 0.075, 0.006, 4, 1, rng)
    cc = [capsule(*q) for q in cols]
    for k, (mx, my, mw, mh, ro) in enumerate(mats):
        st = 0.035
        nx, ny = int(mw / st) + 1, int(mh / st) + 1
        rest, uv, F = grid(nx, ny, mw, mh)
        P = rest @ rotz(ro).T + [mx, my, 0]
        X, Y = P[:, 0], P[:, 1]
        al = (hb - hf) / d
        xs = pur
        q = np.clip(np.searchsorted(xs, X) - 1, 0, len(xs) - 2)
        f = (X - xs[q]) / (xs[q + 1] - xs[q])
        bay = np.array([rng.uniform(0.028, 0.075) for _ in xs])
        n1 = Noise(rng, 2, 0.8, 10)
        sag = np.where((f >= 0) & (f <= 1), bay[q] * np.sin(np.clip(f, 0, 1) * pi) ** 1.2, 0) * (
            0.55 + 0.45 * np.sin(np.clip(-Y / d, 0, 1) * pi)
        )
        ox = np.maximum(np.maximum(xs[0] - X, X - xs[-1]), 0)
        oy = np.maximum(-Y - d - 0.02, 0)
        dr = 0.95 * ox**1.35 + 0.9 * oy**1.25 + 1.6 * np.sqrt(ox * oy)
        cur = n1(P[:, :2] * 1.3) * 0.020
        V = np.stack([X + 0.0 * ox, Y + 0.25 * dr * (oy > 0), z(Y) + 0.030 + 0.024 + 0.013 * k - sag - dr + cur], -1)
        A = up2(V, nx, ny)
        sh = Sheet(A, mw, mh, seed + k)
        bn = Noise(sh.r, 2, 0.9, 10)(sh.uv.reshape(-1, 2)).reshape(A.shape[:2])
        e = np.min([sh.uv[..., 0], mw - sh.uv[..., 0], sh.uv[..., 1], mh - sh.uv[..., 1]], 0)
        sh.A = sh.A + np.array([0, 0, 1.0]) * ((bn * 0.034 + 0.004) * np.exp(-e / 0.12))[..., None]
        sh.N = normals(sh.A)
        sh.emit(
            g,
            0,
            fray=0.05,
            holes=[(rng.uniform(0.4, mw - 0.4), rng.uniform(0.4, mh - 0.4), rng.uniform(0.03, 0.08))] if k == 1 else (),
            tint=rng.uniform(),
        )
        B = sh.B
        Pp = sh.A.reshape(-1, 3)
        Nn = sh.N.reshape(-1, 3)
        ce = sh.uv0.mean(0)
        for i in rng.choice(len(B), 420):  # Loose strip ends at the edges
            a, b = B[i]
            o = nrm(np.cross(Pp[b] - Pp[a], Nn[a]))
            q = np.array([o @ (Pp[a] - sh.at(ce[0], ce[1]))])
            o = o * (1 if q[0] > 0 else -1)
            l = rng.uniform(0.01, 0.075) * rng.uniform(0.4, 1)
            s = nrm(np.cross(o, Nn[a]))
            t = np.linspace(-0.25, 1, 4)[:, None]
            x = (
                Pp[a]
                + o * l * t
                + s * rng.normal(0, 0.12) * l * t
                + np.array([0, 0, 1.0]) * rng.normal(-0.1, 0.22) * l * np.maximum(t, 0) ** 1.5
                + Nn[a] * 0.001
            )
            w_ = 0.0036
            V_ = np.stack([x - s * w_, x + s * w_], 1).reshape(-1, 3)
            u0 = rng.integers(0, 128) / 128
            g.add(
                V_,
                grid_faces(4, 2),
                uv=np.stack([np.tile([u0, u0 + 0.0078], 4), np.repeat(np.linspace(0, 0.004, 4), 2) + 0.5 / 128], -1),
                mat=0,
                tint=rng.uniform(),
                edge=1,
            )
        for _ in range(4):
            u_, v_ = rng.uniform(0.1, mw - 0.1), rng.uniform(0.1, mh - 0.1)
            p = sh.at(np.array([u_, u_ + 0.03]), np.array([v_, v_]))
            n_ = sh.at(np.array([u_]), np.array([v_]), sh.N)[0]
            loops(g, p.mean(0) - [0, 0, 0.03], (0, 1, 0), 0.034, 0.003, 2, 1, rng, tail=0.05)
    obj(name, g.mesh(name, M), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


# ==================== Patterns (drawn in code, after Tang brocades, in faded colors) ====================
def _hex(h):
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)]) / 255


class Pat:
    """Draw on an n×m grid of weave points, then upscale: the blocky stepped edges are what drawloom work looks like"""

    def __init__(s, nx, ny, ground):
        s.nx, s.ny = nx, ny
        s.x, s.y = np.meshgrid((np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny)
        s.asp = ny / nx
        s.im = np.ones((ny, nx, 3)) * _hex(ground)

    def rel(s, cx, cy):
        dx = (s.x - cx + 0.5) % 1 - 0.5
        dy = ((s.y - cy + 0.5) % 1 - 0.5) * s.asp
        return dx, dy

    def lay(s, m, c):
        s.im = np.where((m > 0)[..., None], _hex(c), s.im)

    def flower(s, cx, cy, R, n, c, amp=0.28, p=1.0, rot=0.0, out=None, ow=0.012):
        dx, dy = s.rel(cx, cy)
        r = np.hypot(dx, dy)
        t = np.arctan2(dy, dx) + rot
        b = R * (1 - amp + amp * np.abs(np.cos(n * t / 2)) ** p)
        if out:
            s.lay(b + ow - r, out)
        s.lay(b - r, c)

    def cloudpetal(s, cx, cy, R0, R1, n, w, c, rot=0.0, out=None, ow=0.009, tip=0.35):
        """A ring of scroll petals: each with two round shoulders and a point in the middle"""
        dx, dy = s.rel(cx, cy)
        r = np.hypot(dx, dy)
        t = (np.arctan2(dy, dx) + rot + pi / n) % (2 * pi / n) - pi / n
        q = (r - R0) / (R1 - R0)
        a = np.abs(t) * r
        hw = w * np.where(
            q < 0.62,
            np.sin(np.clip(q / 0.62, 0, 1) * pi * 0.5) ** 0.6,
            np.clip(1 - (q - 0.62) / 0.38, 0, 1) ** 0.55 * (1 - tip * np.sin(np.clip((q - 0.62) / 0.38, 0, 1) * pi)),
        )
        d = np.where((q > 0) & (q < 1), hw - a, -1)
        if out:
            s.lay(np.where((q > -0.05) & (q < 1.08), hw + ow - a, -1) * ((q > 0) & (q < 1.08)), out)
        s.lay(d, c)

    def pearls(s, cx, cy, R, n, pr, c, band=None, bw=0.0, edge=None):
        dx, dy = s.rel(cx, cy)
        r = np.hypot(dx, dy)
        if edge:
            s.lay(bw + 0.012 - np.abs(r - R), edge)
        if band:
            s.lay(bw - np.abs(r - R), band)
        for k in range(n):
            a = 2 * pi * k / n
            s.lay(pr - np.hypot(dx - R * math.cos(a), dy - R * math.sin(a)), c)

    def save(s, name, k=4, seed=0, var=0.05):
        r = np.random.default_rng(seed)
        im = np.kron(s.im, np.ones((k, k, 1)))
        h, w = im.shape[:2]
        fl = np.repeat(r.normal(0, 1, (h // k, 1)), k, 0) * 0.6 + np.repeat(r.normal(0, 1, (1, w // k)), k, 1) * 0.4
        pt = np.kron(r.normal(0, 1, (s.ny, s.nx)), np.ones((k, k)))
        yy, xx = np.meshgrid(np.arange(h) % k, np.arange(w) % k, indexing='ij')
        rib = 1 - 0.10 * (yy == 0) - 0.05 * (xx == 0)
        save_img(name, im * (1 + var * (fl * 0.6 + pt * 0.7))[..., None] * rib[..., None], f'{TX}/{name}.jpg')
        return f'{TX}/{name}.jpg'


def patterns():
    P = {}

    def have(n):
        P[n] = f'{TX}/{n}.jpg'
        return os.path.exists(os.path.join(ROOT, P[n]))

    if not have('baoxiang'):
        a = Pat(270, 270, 'a8604a')  # Baoxiang rosettes on a faded madder-red ground
        for cx, cy in ((0.5, 0.5),):
            a.cloudpetal(cx, cy, 0.20, 0.47, 8, 0.105, '8f9a86', out='e0cfaa')
            a.cloudpetal(cx, cy, 0.22, 0.42, 8, 0.066, '5f7884', out='d9c79f')
            a.cloudpetal(cx, cy, 0.24, 0.36, 8, 0.034, 'dfd0ac')
            a.cloudpetal(cx, cy, 0.10, 0.31, 8, 0.074, 'c98f62', rot=pi / 8, out='ead9b4')
            a.cloudpetal(cx, cy, 0.12, 0.26, 8, 0.045, '9c4f3e', rot=pi / 8, out='e6d3ab')
            a.flower(cx, cy, 0.135, 8, '6d8472', 0.24, out='ead9b4')
            a.flower(cx, cy, 0.085, 8, 'd8b57c', 0.3, rot=0.2, out='7d4436')
            a.pearls(cx, cy, 0.045, 8, 0.011, 'efe2c2')
            a.flower(cx, cy, 0.022, 6, '8b3f34', 0.1)
        a.cloudpetal(0, 0, 0.03, 0.20, 4, 0.075, '7f917f', rot=pi / 4, out='e0cfaa')
        a.cloudpetal(0, 0, 0.03, 0.17, 4, 0.045, 'c98f62', out='e4d2aa')
        a.flower(0, 0, 0.052, 8, 'dcc08a', 0.3, out='7d4436')
        a.save('baoxiang', 6, 1)
    if not have('lianzhu'):
        b = Pat(270, 270, 'b08a4c')  # Pearl-roundel medallions on a yellow ground
        for (
            cx,
            cy,
        ) in ((0.5, 0.5),):
            b.pearls(cx, cy, 0.385, 20, 0.034, 'ebdfc0', band='4e6270', bw=0.052, edge='e6d7b0')
            b.lay(0.318 - np.hypot(*b.rel(cx, cy)), '9d5240')
            b.cloudpetal(cx, cy, 0.10, 0.295, 8, 0.066, 'd9c79c', out='5d7280')
            b.cloudpetal(cx, cy, 0.14, 0.25, 8, 0.034, '6f8a78')
            b.flower(cx, cy, 0.125, 8, '4e6270', 0.25, rot=pi / 8, out='ead9b4')
            b.flower(cx, cy, 0.08, 8, 'c98a55', 0.28, out='ead9b4')
            b.flower(cx, cy, 0.03, 6, 'ebdfc0', 0.1)
        for k in range(4):
            a_ = k * pi / 2
            b.flower(
                0.5 + 0.385 * math.cos(a_),
                0.5 + 0.385 * math.sin(a_),
                0.062,
                4,
                '9d5240',
                0.3,
                rot=pi / 4,
                out='ebdfc0',
            )
            b.flower(0.5 + 0.385 * math.cos(a_), 0.5 + 0.385 * math.sin(a_), 0.028, 4, 'ebdfc0', 0.3)
        b.cloudpetal(0, 0, 0.03, 0.205, 4, 0.072, '60796c', rot=pi / 4, out='e6d7b0')
        b.cloudpetal(0, 0, 0.03, 0.15, 4, 0.042, '9d5240', out='e6d7b0')
        b.flower(0, 0, 0.045, 8, 'ebdfc0', 0.3)
        b.save('lianzhu', 6, 2)
    if not have('jiaoxie'):
        r = np.random.default_rng(5)
        n = 900
        y, x = np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing='ij')
        D = np.zeros((n, n))
        m = 8
        for i in range(m):  # Fish-roe tie-dye: tiny tied squares in staggered rows, forming a diamond lattice
            for j in range(m * 1):
                for ox, oy in ((0, 0), (0.5, 0.5)):
                    cx, cy = ((i + ox) / m + r.normal(0, 0.0035)) % 1, ((j + oy) / m + r.normal(0, 0.0035)) % 1
                    dx = (x - cx + 0.5) % 1 - 0.5
                    dy = (y - cy + 0.5) % 1 - 0.5
                    a = r.uniform(-0.2, 0.2)
                    u = dx * math.cos(a) - dy * math.sin(a)
                    v = dx * math.sin(a) + dy * math.cos(a)
                    q = (np.abs(u) ** 2.6 + np.abs(v) ** 2.6) ** (1 / 2.6)
                    R = 0.0235 * r.uniform(0.78, 1.2)
                    ring = np.exp(-(((q - R) / (0.0085 * r.uniform(0.8, 1.3))) ** 2)) * r.uniform(0.65, 1)
                    D = np.maximum(
                        D, ring * (1 + 0.35 * np.sin(np.arctan2(v, u) * r.integers(7, 12) + r.uniform(0, 6)))
                    )
        D = np.clip(D + 0.10 * blur_wrap(r.normal(size=(n, n)), 5) * 8, 0, 1)[..., None]
        g = np.array(_hex('4d6275')) * (1 + 0.10 * blur_wrap(r.normal(size=(n, n)), 40)[..., None] * 50)
        im = g * (1 - D) + _hex('d8d3c0') * D
        save_img('jiaoxie', np.kron(im, np.ones((2, 2, 1))), P['jiaoxie'])
    if not have('xiaohua'):
        c = Pat(256, 256, 'd3c096')  # Small clamp-resist-dyed rosettes, scattered crosswise
        for cx, cy in ((0.25, 0.25), (0.75, 0.75)):
            c.flower(cx, cy, 0.125, 8, '8d9c84', 0.30, out='a67a52')
            c.flower(cx, cy, 0.085, 8, 'b8674f', 0.3, rot=pi / 8)
            c.flower(cx, cy, 0.045, 6, 'e6d5a8', 0.25)
        for cx, cy in ((0.75, 0.25), (0.25, 0.75)):
            c.cloudpetal(cx, cy, 0.02, 0.115, 4, 0.038, '6f828a', rot=pi / 4, out='c9a877')
            c.flower(cx, cy, 0.026, 4, 'b8674f', 0.25)
        c.save('xiaohua', 6, 3, 0.03)
    if not have('ling'):
        d = Pat(
            256, 256, 'c2b083'
        )  # Self-colored diamond damask: the figure shows only through warp/weft sheen, with a very slight color difference
        dx, dy = d.rel(0.5, 0.5)
        q = np.abs(dx) + np.abs(dy) * 1.0
        for a, b_ in ((0.50, 0.44), (0.36, 0.33), (0.26, 0.17)):
            d.lay(np.where((q < a) & (q > b_), 1, -1), 'd4c497')
        d.flower(0.5, 0.5, 0.10, 4, 'd4c497', 0.35)
        d.flower(0, 0, 0.10, 4, 'd4c497', 0.35)
        d.save('ling', 6, 4, 0.025)
    if not have('yunjian'):
        n = 512
        y = np.linspace(0, 1, n, endpoint=False)
        cs = [
            'b7654f',
            'c98b70',
            'dcb89a',
            'e6d6b4',
            'cfcfa8',
            '93a487',
            '6d8781',
            '56707c',
            '93a3a0',
            'd9cfae',
            'd6b06f',
            'b98a4c',
            'd6b06f',
            'e6d6b4',
            'dcb89a',
            'c98b70',
        ]
        k = (y * len(cs)).astype(int)
        im = np.array([_hex(cs[i]) for i in k])[None].repeat(128, 0)
        d = Pat(128, 128, 'e6d6b4')
        fl = np.zeros((128, n))
        X, Y = np.meshgrid(y, np.arange(128) / 128)
        for i in range(0, 16, 1):
            u = (X - (i + 0.5) / 16) * n / 8
            v = ((Y * 4 + (i % 2) * 0.5) % 1 - 0.5) * 32 / 4
            if i % 2:
                fl = np.maximum(fl, (np.abs(u) + np.abs(v) < 2.6) * 1.0)
        im = np.where(fl[..., None] > 0, _hex('efe4c8') * 0.6 + im * 0.4, im)
        r = np.random.default_rng(4)
        im = im * (1 + 0.04 * r.normal(size=(1, n, 1))) * (1 + 0.05 * r.normal(size=(128, 1, 1)))
        save_img('yunjian', np.kron(im, np.ones((4, 4, 1))), P['yunjian'])

    def rug(name, nx, ny, gr, fn, seed):
        if have(name):
            return
        a = Pat(nx, ny, gr)
        fn(a)
        r = np.random.default_rng(seed)
        lazy = np.repeat(r.normal(0, 1, (ny, 1, 1)), nx, 1)
        k = np.ones(5) / 5
        lazy[:, 0, 0] = np.convolve(lazy[:, 0, 0], k, 'same') * 1.6
        a.im = a.im * (1 + 0.07 * lazy + 0.09 * r.normal(size=(ny, nx, 1)))
        K = 4
        im = np.kron(a.im, np.ones((K, K, 1)))
        yy, xx = np.meshgrid(np.arange(ny * K) % K, np.arange(nx * K) % K, indexing='ij')
        im = im * (1 - 0.16 * (yy == 0) - 0.10 * (xx == 0))[..., None]
        save_img(name, im, P[name])

    def border(a, w0, w1, c):
        x = np.minimum(a.x, 1 - a.x) * a.nx
        y = np.minimum(a.y, 1 - a.y) * a.ny
        e = np.minimum(x, y)
        a.lay(np.where((e >= w0) & (e < w1), 1, -1), c)
        return e

    def r1(a):  # Pile rug with stepped diamonds
        X = a.x * a.nx
        Y = a.y * a.ny
        border(a, 0, 5, '5a3a30')
        border(a, 5, 9, 'd8c49a')
        e = border(a, 9, 33, '3f5262')
        s_ = ((X + Y) // 1).astype(int)
        t = np.where(np.minimum(X, a.nx - X) < np.minimum(Y, a.ny - Y), Y, X)
        m = (e >= 9) & (e < 33)
        z = np.abs(((t) % 24) - 12) + np.abs(e - 21)
        a.lay(np.where(m & (z < 11) & (z > 7), 1, -1), 'd8c49a')
        a.lay(np.where(m & (z < 5), 1, -1), 'b5603f')
        border(a, 33, 36, 'd8c49a')
        border(a, 36, 40, '5a3a30')
        for cy in (0.27, 0.5, 0.73):
            q = (np.abs(X - a.nx / 2) // 4 + np.abs(Y - cy * a.ny) // 4) * 4
            for R, c in ((44, '3f5262'), (38, 'd8c49a'), (32, '8c7a48'), (24, 'a8452f'), (15, 'd8c49a'), (9, '3f5262')):
                a.lay(R - q, c)
        for cy in (0.16, 0.385, 0.615, 0.84):
            for cx in (0.27, 0.73):
                q = (np.abs(X - cx * a.nx) // 3 + np.abs(Y - cy * a.ny) // 3) * 3
                a.lay(15 - q, 'c99a55')
                a.lay(8 - q, '3f5262')

    def r2(a):  # Striped plain weave
        cs = ['8a4534', '8a4534', 'c9ad7a', '4a5b66', 'c9ad7a', '6b4a35', '6b4a35', 'c08a4e', 'd9c8a2', '4a5b66']
        Y = (a.y * a.ny).astype(int)
        b = (Y // 11) % len(cs)
        a.im = np.array([_hex(c) for c in cs])[b]
        X = (a.x * a.nx).astype(int)
        z = np.abs((X % 18) - 9) + np.abs((Y % 11) - 5)
        a.lay(np.where((b % 5 == 2) & (z < 6), 1, -1), '8a4534')
        a.lay(np.where((b % 5 == 0) & (z < 4), 1, -1), 'd9c8a2')

    def r3(a):  # Old rug: indigo pomegranate sprigs on a natural camel-hair ground
        X = a.x * a.nx
        Y = a.y * a.ny
        border(a, 0, 4, '47382c')
        e = border(a, 10, 24, '8a6a47')
        t = np.where(np.minimum(X, a.nx - X) < np.minimum(Y, a.ny - Y), Y, X)
        w = 17 + 4 * np.sin(t * 2 * pi / 22)
        a.lay(np.where((e >= 10) & (e < 24) & (np.abs(e - w) < 1.6), 1, -1), 'd6c39a')
        for i in range(4):
            for j in range(7):
                a.flower(
                    (i + 0.5) / 4 * 0.80 + 0.10,
                    (j + 0.5 + 0.5 * (i % 2)) / 7.5 * 0.86 + 0.05,
                    0.072,
                    8,
                    '5a4a55' if (i + j) % 2 else '7f4638',
                    0.3,
                    out='d6c39a',
                    ow=0.012,
                )
                a.flower(
                    (i + 0.5) / 4 * 0.80 + 0.10, (j + 0.5 + 0.5 * (i % 2)) / 7.5 * 0.86 + 0.05, 0.03, 4, 'd6c39a', 0.3
                )

    rug('rug_red', 300, 480, '9a4231', r1, 1)
    rug('rug_kilim', 260, 440, '8a4534', r2, 2)
    rug('rug_camel', 280, 440, 'a88760', r3, 3)
    return P


def jiu_tex():
    """Regular-script 酒 (wine): its ten strokes written here in stroke order, stamped out with a slanted brush tip, with pressure and lift; the ink soaks into the cloth, with dry-brush streaks in the strokes"""
    p = TX + '/jiu.png'
    if os.path.exists(os.path.join(ROOT, p)):
        return p
    # Per stroke: a list of (x,y,brush width), y up
    S = [
        [(0.165, 0.905, 0.012), (0.205, 0.875, 0.046), (0.250, 0.825, 0.074), (0.268, 0.782, 0.052)],
        [(0.060, 0.672, 0.012), (0.100, 0.645, 0.044), (0.145, 0.597, 0.070), (0.160, 0.560, 0.048)],
        [
            (0.088, 0.175, 0.040),
            (0.122, 0.150, 0.078),
            (0.150, 0.185, 0.066),
            (0.190, 0.285, 0.040),
            (0.238, 0.405, 0.022),
            (0.272, 0.487, 0.008),
        ],
        [
            (0.350, 0.818, 0.036),
            (0.378, 0.822, 0.062),
            (0.450, 0.833, 0.044),
            (0.650, 0.856, 0.040),
            (0.830, 0.873, 0.046),
            (0.905, 0.872, 0.072),
            (0.940, 0.850, 0.044),
        ],
        [
            (0.392, 0.640, 0.036),
            (0.408, 0.612, 0.064),
            (0.416, 0.500, 0.048),
            (0.424, 0.300, 0.048),
            (0.434, 0.120, 0.058),
            (0.438, 0.060, 0.046),
        ],
        [
            (0.412, 0.602, 0.030),
            (0.520, 0.618, 0.038),
            (0.720, 0.642, 0.042),
            (0.815, 0.655, 0.052),
            (0.862, 0.640, 0.078),
            (0.872, 0.585, 0.064),
            (0.872, 0.400, 0.060),
            (0.868, 0.200, 0.064),
            (0.862, 0.080, 0.074),
            (0.852, 0.030, 0.046),
        ],
        [
            (0.548, 0.838, 0.030),
            (0.556, 0.770, 0.050),
            (0.552, 0.660, 0.046),
            (0.536, 0.560, 0.040),
            (0.505, 0.470, 0.026),
            (0.470, 0.412, 0.008),
        ],
        [
            (0.690, 0.846, 0.030),
            (0.698, 0.770, 0.052),
            (0.694, 0.620, 0.046),
            (0.694, 0.500, 0.044),
            (0.712, 0.446, 0.048),
            (0.760, 0.432, 0.050),
            (0.800, 0.446, 0.034),
            (0.806, 0.480, 0.012),
        ],
        [
            (0.496, 0.300, 0.034),
            (0.530, 0.303, 0.052),
            (0.640, 0.314, 0.038),
            (0.745, 0.324, 0.050),
            (0.780, 0.316, 0.036),
        ],
        [(0.436, 0.106, 0.034), (0.500, 0.112, 0.050), (0.660, 0.126, 0.040), (0.850, 0.140, 0.048)],
    ]
    N = 768
    Y, X = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N, indexing='ij')
    D = np.full((N, N), 1e3)
    r = np.random.default_rng(3)
    ca, sa = math.cos(0.78), math.sin(0.78)
    for k, st in enumerate(S):
        a = np.array(st, float)
        q = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a[:, :2], axis=0).T))])
        n = max(int(q[-1] / 0.0022), 30)
        C = smooth_path(a, n) if len(a) > 2 else a
        C = np.stack([np.interp(np.linspace(0, 1, 260), np.linspace(0, 1, len(C)), C[:, i_]) for i_ in range(3)], -1)
        C[:, 2] *= 1 + 0.05 * np.interp(np.linspace(0, 1, 260), np.linspace(0, 1, 9), r.normal(size=9))
        for x, y, w in C:
            w = max(w, 0.004) * 1.12
            m = int((w + 0.02) * N)
            i0, j0 = int(y * N), int(x * N)
            sl = (slice(max(i0 - m, 0), i0 + m), slice(max(j0 - m, 0), j0 + m))
            dx, dy = X[sl] - x, Y[sl] - y
            u = dx * ca - dy * sa
            v = dx * sa + dy * ca
            D[sl] = np.minimum(D[sl], (np.abs(u / (w * 0.60)) ** 2.4 + np.abs(v / (w * 0.43)) ** 2.4) ** (1 / 2.4) - 1)
    nz = blur_wrap(r.normal(size=(N, N)), 1.6) * 5.6
    big = blur_wrap(r.normal(size=(N, N)), 30) * 105
    dry = np.clip(big * 0.5 + 0.5, 0, 1)
    st = blur_wrap(r.normal(size=(N, N)), 1.2) * 4
    A = sstep(0.10, -0.10, D + nz * 0.05) * np.clip(
        1 - 0.42 * sstep(0.8, 1.9, st + nz * 0.3) * sstep(0.55, 1.0, dry), 0.0, 1
    )
    save_img('jiu', np.repeat(A[..., None], 3, 2), p, True)
    return p


# ==================== Shop banners ====================
def banner(
    name,
    seed,
    w,
    h,
    col,
    pole_h=3.6,
    arm=0.75,
    wind=55,
    tails=0,
    jiu=False,
    border=None,
    mass=0.16,
    frames=75,
    crossbar=True,
    az=0.5,
    n=1,
):
    """Long strip of cloth on an upright pole. Origin at the foot of the pole. Frozen at one moment in a light breeze."""
    rng = np.random.default_rng(seed)
    c = coll(name)
    g = Geo()
    mats = [
        col(),
        rope_mat(),
        wood_mat(),
        rope_mat('M_thread', (0.42, 0.34, 0.23), (0.26, 0.21, 0.15)),
        border() if border else col(),
    ]
    pole(g, (0, 0, -0.35), (rng.normal(0, 0.04), rng.normal(0, 0.04), pole_h), 0.036, rng, taper=0.62, crook=0.006)
    zt = pole_h - 0.16
    yb = -arm
    pole(g, (0, 0.14, zt - 0.02), (0, -arm - w / 2 - 0.05, zt + 0.05), 0.017, rng)
    loops(g, (0, 0, zt), (1, 0.2, 0.5), 0.045, 0.0045, 4, 1, rng, tail=0.12)
    rope(g, [(0, -arm - w * 0.3, zt + 0.05), (0, -0.02, pole_h - 0.02)], 0.004, 1)
    for q in range(n):
        yb = -arm + 0
        zz = zt - 0.085 - q * (h + 0.12)
        st = 0.0215
        nx, ny = int(w / st) + 1, int(h / st) + 1
        rest, uv, F = grid(nx, ny, w, h)
        U = uv[:, 0] - w / 2
        t_ = np.minimum(uv[:, 1] / 0.5, 1)
        w1 = Noise(np.random.default_rng(seed + q * 7 + 50), 2, 1.0, 12)
        S = np.stack(
            [
                (
                    0.021 * np.sin(U / w * 2 * pi * 1.35 + uv[:, 1] * 1.1 + seed)
                    + 0.014 * w1(np.stack([U * 3.2, uv[:, 1] * 0.9], -1))
                )
                * t_,
                yb + U,
                zz - uv[:, 1] * (0.985 if q < n - 1 else 1),
            ],
            -1,
        )
        pn = list(range(nx))
        pn += list(range(nx * (ny - 1), nx * ny)) if q < n - 1 else []
        if tails:  # The lower half is cut into several tails
            cut = int(ny * 0.42)
            kp = []
            edges = [int(round(k * (nx - 1) / tails)) for k in range(1, tails)]
            F = np.array([f for f in F if not ((f[0] // nx) >= cut and (f[0] % nx) in [e_ for e_ in edges])])
        V = simulate(
            rest,
            F,
            S,
            pn,
            S,
            frames=frames,
            move=2,
            mass=mass,
            bend=0.35,
            tens=18,
            shear=5,
            air=1.2,
            quality=7,
            wind=(wind, (0, pi / 2 * 0.97, az), 6.0),
            selfc=False,
        )
        A = up2(V, nx, ny)
        sh = Sheet(A, w, h, seed).crumple(0.0004, 7.0)
        if tails:
            for e_ in edges:
                pass
        B0 = len(g.F4)
        sh.emit(
            g,
            0,
            fray=0.018 if not border else 0.008,
            sides='b',
            seams=[(1, 0.035)],
            tint=rng.uniform(),
            holes=[
                (e_ / (nx - 1) * w + 0.5 * w / (nx - 1), h * (0.42 + 0.58 * t_), 0.0062)
                for e_ in (edges if tails else ())
                for t_ in np.linspace(0.02, 1, 110)
            ]
            + [(rng.choice([0.0, w]), rng.uniform(0.25, 0.95) * h, rng.uniform(0.006, 0.011)) for _ in range(2)],
        )
        sh.threads(g, 3, 55, (0.006, 0.035))
        if border:
            for u, v, ww, hh in ((w / 2, 0.045, w * 0.995, 0.09), (w / 2, h - 0.06, w * 0.995, 0.11)):
                sh.patch(g, u, v, ww, hh, 0, 1, 4, None, 0.0012, tint=0.5)
                sh.patch(g, u, v, ww, hh, 0, -1, 4, None, 0.0012, tint=0.5)
        g_j = None
        if jiu:
            s_ = w * 0.80
            sh.patch(g, w / 2, h * 0.36, s_, s_, 0, 1, 5, None, 0.0005, n=0.008)
            g.uv[-1] = np.stack(
                np.meshgrid(np.linspace(1, 0, max(int(s_ / 0.008), 6)), np.linspace(1, 0, max(int(s_ / 0.008), 6))), -1
            ).reshape(-1, 2)
            sh.patch(g, w / 2, h * 0.36, s_, s_, 0, -1, 5, None, 0.0005, n=0.008)
            g.uv[-1] = np.stack(
                np.meshgrid(np.linspace(0, 1, max(int(s_ / 0.008), 6)), np.linspace(1, 0, max(int(s_ / 0.008), 6))), -1
            ).reshape(-1, 2)
        rd = np.stack([np.zeros(12), np.linspace(-w / 2 - 0.05, w / 2 + 0.05, 12) + yb, np.full(12, zz + 0.004)], -1)
        pole(g, rd[0], rd[-1], 0.0105, rng, crook=0.004)
        for y in (-w * 0.42, -w * 0.0, w * 0.42):
            rope(
                g,
                [(0, yb + y, zz + 0.012), (0, yb + y * (0.85 if q == 0 else 1), zz + (0.10 if q == 0 else 0.172))],
                0.0032,
                1,
            )
            loops(g, (0, yb + y, zz), (0, 1, 0), 0.0105, 0.0028, 3, 1, rng, tail=0.05)
        # A thin rod weights the hem so it doesn't flap wildly
        if not tails and h > 1.0:
            e0 = sh.at(np.linspace(0.0, w, 14), np.full(14, h - 0.012))
            tube(g, e0, 0.0065, 8, mat=2, uvs=(0.1, 1), tint=0.3, cap=True)
    if jiu:
        mats.append(jiu_mat())
    obj(name, g.mesh(name, mats), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


def jiu_mat():
    m, n = material('M_jiu')
    t = n.tex(jiu_tex(), n('ShaderNodeUVMap', uv_map='UVMap').outputs[0], True)
    p = n(
        'ShaderNodeBsdfPrincipled', i={'Base Color': (0.030, 0.027, 0.024), 'Roughness': 0.9, 'Specular IOR Level': 0.2}
    )
    f = n('ShaderNodeSeparateColor', i={0: t}).outputs[0]
    lp = n('ShaderNodeLightPath').outputs['Is Shadow Ray']
    finish(
        n,
        n(
            'ShaderNodeMixShader',
            i={
                0: n.m('MULTIPLY', n.m('MULTIPLY', f, 0.93), n.m('SUBTRACT', 1.0, lp)),
                1: n('ShaderNodeBsdfTransparent'),
                2: p,
            },
        ),
    )
    return m  # Two layers of cloth, lettered on each side, so backlight doesn't show one through the other


def HEMP(nm, a, b, **k):
    return lambda: cloth_mat(nm, a, fade=b, **{**dict(stain=0.45, dirt=0.40, trans=0.34, strip=9.0, nor=1.6), **k})


BAN = dict(
    C_banner_01=dict(
        seed=11,
        w=0.50,
        h=1.45,
        col=HEMP('M_ban_raw', (0.52, 0.44, 0.31), (0.62, 0.55, 0.43)),
        jiu=True,
        border=HEMP('M_ban_ind', INDIGO, INDIGOF, trans=0.2),
        wind=2600,
        az=1.2,
    ),
    C_banner_02=dict(
        seed=12,
        w=0.40,
        h=2.1,
        col=HEMP('M_ban_ind2', (0.095, 0.135, 0.18), (0.24, 0.285, 0.31)),
        pole_h=4.1,
        wind=3400,
        az=1.28,
    ),
    C_banner_03=dict(
        seed=13, w=0.54, h=1.7, col=HEMP('M_ban_ochre', OCHRE, OCHREF), pole_h=3.9, tails=3, wind=1500, az=1.05
    ),
    C_banner_04=dict(
        seed=14,
        w=0.52,
        h=0.62,
        col=HEMP('M_ban_mad', (0.30, 0.115, 0.075), (0.43, 0.255, 0.185)),
        pole_h=3.4,
        n=2,
        wind=2600,
        az=1.1,
    ),
    C_banner_05=dict(
        seed=15,
        w=0.62,
        h=1.15,
        col=HEMP('M_ban_grey', (0.36, 0.33, 0.275), (0.52, 0.485, 0.41)),
        pole_h=3.3,
        wind=3800,
        az=-1.25,
        arm=0.6,
    ),
)

# ==================== Silks ====================
SILK = dict(
    cream=((0.58, 0.51, 0.385),),
    yellow=((0.50, 0.37, 0.16),),
    pink=((0.44, 0.21, 0.16),),
    moss=((0.215, 0.235, 0.13),),
    blue=((0.12, 0.165, 0.205),),
    brown=((0.25, 0.155, 0.09),),
    white=((0.62, 0.585, 0.50),),
)


def silk(k, pat=None):
    P = dict(
        baoxiang=('M_silk_bx', 0.27, 0.27),
        lianzhu=('M_silk_lz', 0.27, 0.27),
        jiaoxie=('M_silk_jx', 0.54, 0.54),
        xiaohua=('M_silk_xh', 0.18, 0.18),
        ling=('M_silk_ling', 0.11, 0.11),
        yunjian=('M_silk_yj', 0.54, 0.27),
    )
    if pat:
        nm, a, b = P[pat]
        return cloth_mat(
            nm,
            (0.5, 0.45, 0.35),
            weave='crepe_satin',
            tile=0.26,
            stain=0.12,
            dirt=0.18,
            trans=0.14,
            rough=0.38 if pat != 'jiaoxie' else 0.62,
            satin=1,
            panel=0,
            wear=0.12,
            slub=0.24,
            sat=1.0 if pat == 'jiaoxie' else 0.70,
            fadeamt=0.10 if pat == 'jiaoxie' else 0.30,
            pat=(patterns()[pat], a, b, 0.08),
            fade=(0.55, 0.48, 0.36),
            nor=0.5,
            strip=9.0,
        )
    return cloth_mat(
        'M_silk_' + k,
        SILK[k][0],
        weave='crepe_satin',
        tile=0.26,
        stain=0.08,
        dirt=0.12,
        trans=0.16,
        rough=0.34,
        satin=1,
        panel=0.10,
        wear=0.10,
        slub=0.24,
        nor=0.5,
        strip=9.0,
    )


def roll(g, c, ax, L, R, rng, mat, flap=0.0, turns=None, flat=0.9, seg=44, core=0.012, thick=None):
    """A rolled bolt of silk: actually rolled layer by layer, spiral visible at the ends; slightly flattened, ends uneven"""
    ax = nrm(ax)
    up = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.8 else np.array([0, 1.0, 0])
    a = nrm(np.cross(ax, up))
    b = np.cross(a, ax)
    th = thick or rng.uniform(0.0035, 0.0055)
    turns = (R - core) / th
    m = int(turns * seg)
    t = np.linspace(0, turns * 2 * pi, m)
    r = core + th * t / (2 * pi)
    nz = Noise(rng, 2, 0.55, 14)
    wob = 1 + 0.028 * nz(np.stack([np.cos(t) * 1.2, np.sin(t) * 1.2 + t * 0.03], -1))
    r = r * wob
    ph0 = rng.uniform(0, 2 * pi)
    X = np.cos(t + ph0) * r
    Y = np.sin(t + ph0) * r * flat
    nl = int(max(L / 0.03, 8))
    s = np.linspace(-0.5, 0.5, nl)
    tele = 0.0035 * Noise(rng, 1, 1.2, 8)(t[:, None] * 0.35) + 0.004 * np.sin(t * 0.11)
    n2 = Noise(rng, 3, 1.0, 18)
    out = np.clip((t - (turns - 1.6) * 2 * pi) / (2 * pi), 0, 1)
    V = np.asarray(c) + ax * (s[None, :, None] * L + tele[:, None, None]) + a * X[:, None, None] + b * Y[:, None, None]
    q = np.stack(np.broadcast_arrays(np.cos(t)[:, None] * 1.6, np.sin(t)[:, None] * 1.6, s[None] * L * 9), -1)
    d = (0.0022 * n2(q) + 0.0012 * np.sin(s * L * 70 + n2(q) * 4)) * out[:, None]
    rad = nrm(a * X[:, None] + b * Y[:, None])
    V = V + rad[:, None] * d[..., None]
    # Keep only the outer turn and a half and a short section at each end: the unseen inside gets no faces
    F = grid_faces(m, nl)
    i = F[:, 0] // nl
    j = F[:, 0] % nl
    keep = (i > m - int(1.7 * seg)) | (j < 1) | (j > nl - 3)
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    uv = np.stack(np.broadcast_arrays(s[None] * L + L / 2, arc[:, None]), -1)
    F = F[keep]
    us = np.unique(F)
    mp = np.full(m * nl, -1)
    mp[us] = np.arange(len(us))
    ti = rng.uniform()
    ed = np.where((np.arange(m * nl) % nl == 0) | (np.arange(m * nl) % nl == nl - 1), 0.16, 0.3)
    g.add(V.reshape(-1, 3)[us], mp[F], uv=uv.reshape(-1, 2)[us], mat=mat, tint=ti, edge=ed[us], seam=0)
    return V[-1]


def folded(g, c, rng, mat, w=0.54, d=0.32, h=0.06, yaw=0.0, n=None):
    """A stack of folded silk: several doublings, rounded folds facing front, layers nested inside; corners slump, layers uneven"""
    n = n or max(int(round(h / rng.uniform(0.018, 0.030))), 1)
    hs = rng.uniform(0.75, 1.3, n)
    hs *= h / hs.sum()
    z0 = 0
    ti = rng.uniform()
    nz = Noise(rng, 2, 0.9, 14)
    n3 = Noise(rng, 3, 1.0, 14)
    n4 = Noise(rng, 3, 1.6, 18)
    nl = 32
    s = np.concatenate(
        [np.linspace(-0.5, -0.44, 4)[:-1], np.linspace(-0.44, 0.44, nl - 6), np.linspace(0.44, 0.5, 4)[1:]]
    )
    Zm = 0
    M = rotz(yaw).T
    for k in range(n):
        H = hs[k]
        zc = z0 + H / 2
        z0 += H
        y0, y1 = -d / 2 + rng.normal(0, 0.008), d / 2 + rng.normal(0, 0.010)
        sh = rng.normal(0, 0.006)
        pl = max(int(H / 0.0055), 2)
        f0 = rng.uniform(0.8, 1.5)
        for q in range(pl):
            R = H / 2 * 0.97 * (1 - q / pl)
            yf = y0 + R * f0
            back = np.linspace(y1 + rng.normal(0, 0.003), yf, 13)
            a = np.linspace(0, pi, 11)[1:-1]
            Y0 = np.concatenate([back, yf - np.sin(a) * R * f0, back[::-1]])
            Z0 = np.concatenate([0 * back + R, np.cos(a) * R, 0 * back - R]) + zc
            m = len(Y0)
            arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(Y0), np.diff(Z0)))])
            X = np.broadcast_to(s[None] * w + sh + rng.normal(0, 0.0012), (m, nl))
            Y = np.broadcast_to(Y0[:, None], X.shape) + 0.006 * n3(
                np.stack([X * 5, np.broadcast_to(Y0[:, None] * 3, X.shape), np.full(X.shape, k * 7.0)], -1)
            )
            rz = Z0[:, None] / h
            ex = np.clip((np.abs(X) / (w / 2) - 0.70) / 0.30, 0, 1)
            ey = np.clip((np.abs(Y) / (d / 2) - 0.70) / 0.30, 0, 1)
            sag = (ex**2 * 0.16 + ey**2 * 0.10 + ex * ey * 0.15) * h * np.clip(rz, 0, None) ** 0.8
            Z = (
                Z0[:, None]
                - sag
                + 0.0020
                * n4(np.stack([X * 7, Y * 9, np.broadcast_to(Z0[:, None] * 9, X.shape)], -1))
                * (0.4 + rz)
                * (1 - 0.8 * q / pl)
                + h * 0.05 * rz * nz(np.stack([X.ravel() * 2.6, Y.ravel() * 2.6], -1)).reshape(X.shape)
            )
            V = np.stack([X, Y, Z], -1) @ M + np.asarray(c)
            F = grid_faces(m, nl)
            j = F[:, 0] % nl
            F = F if q == 0 else F[(j < 3) | (j >= nl - 4)]
            us = np.unique(F)
            mp = np.full(m * nl, -1)
            mp[us] = np.arange(len(us))
            g.add(
                V.reshape(-1, 3)[us],
                mp[F],
                uv=np.stack(np.broadcast_arrays(s[None] * w + w / 2, (arc + k * 0.37)[:, None]), -1).reshape(-1, 2)[us],
                mat=mat,
                tint=ti,
                edge=0.3,
                seam=0,
            )
            Zm = max(Zm, Z.max())
    return Zm


def board(g, a, b, t, rng, mat=2):
    """Wooden board: a,b opposite corners, thickness t, knocked-round edges, uneven faces"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lx, ly = b[0] - a[0], b[1] - a[1]
    nx, ny = max(int(lx / 0.04), 4), max(int(ly / 0.04), 4)
    x = np.concatenate([[0, 0.006], np.linspace(0.02, lx - 0.02, nx), [lx - 0.006, lx]])
    y = np.concatenate([[0, 0.006], np.linspace(0.02, ly - 0.02, ny), [ly - 0.006, ly]])
    X, Y = np.meshgrid(x, y)
    e = np.minimum(np.minimum(X, lx - X), np.minimum(Y, ly - Y))
    nz = Noise(rng, 2, 0.8, 12)
    z = 0.0016 * nz(np.stack([X * 2, Y * 9], -1).reshape(-1, 2)).reshape(X.shape) - 0.004 * np.exp(-e / 0.004)
    sw = lx >= ly
    uv = np.stack([Y, X] if sw else [X, Y], -1).reshape(-1, 2) * 0.9 + rng.uniform(0, 1, 2)
    ti = rng.uniform()
    top = np.stack([X + a[0], Y + a[1], a[2] + z], -1)
    bot = np.stack([X + a[0], Y + a[1], a[2] - t - z], -1)
    n_ = X.shape
    F = grid_faces(*n_)
    g.add(top.reshape(-1, 3), F, uv=uv, mat=mat, tint=ti, edge=1)
    g.add(bot.reshape(-1, 3), F[:, ::-1], uv=uv + 0.3, mat=mat, tint=ti, edge=1)
    for S in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)):
        p, q = top[S], bot[S]
        k = len(p)
        g.add(
            np.concatenate([p, q]),
            grid_faces(2, k),
            uv=np.stack(
                [
                    np.tile(np.linspace(0, t, 2)[:, None], (1, k)).ravel() * 0.9 + 0.2,
                    np.tile(np.linspace(0, max(lx, ly), k), 2) * 0.9,
                ],
                -1,
            ),
            mat=mat,
            tint=ti,
            edge=1,
        )


def drape(
    g,
    mat,
    w,
    h,
    over,
    z,
    y0,
    rng,
    seed,
    slack=0.0,
    thick=0.0,
    mass=0.12,
    bend=0.25,
    x0=0.0,
    table=None,
    folds=0.06,
    tens=16,
    crum=0.0009,
    threads=None,
    frames=70,
):
    """A length draped over a rail or table edge: over=how much hangs behind the rod. The cloth can slide a little on the rod, so the hem gathers naturally"""
    st = 0.02
    W = w
    H = h
    nx, ny = int(W / st) + 1, int(H / st) + 1
    rest, uv, F = grid(nx, ny, W, H)
    v = uv[:, 1]
    R = 0.030
    arc = pi * R
    k = over
    gx = (uv[:, 0] - W / 2) * (1 - folds)
    wn = Noise(rng, 2, 1.0, 10)
    wig = 0.030 * wn(np.stack([uv[:, 0] * 5.5, v * 0.35], -1)) + 0.012 * wn(np.stack([uv[:, 0] * 12 + 9, v * 0.5], -1))
    skew = rng.normal(0, 0.03)
    a = np.clip((v - k) / arc, 0, 1) * pi
    Y = np.where(v < k, R, np.where(v < k + arc, R * np.cos(a), -R))
    Z = np.where(v < k, z - (k - v), np.where(v < k + arc, z + R * np.sin(a), z - (v - k - arc)))
    w_ = np.clip(np.abs(v - k - arc / 2) / 0.35, 0, 1) * wig
    S = np.stack(
        [x0 + gx + skew * np.abs(v - k - arc / 2), y0 + Y + np.sign(Y) * np.abs(w_) + np.sign(Y) * 0.004, Z], -1
    ) + rng.normal(0, 0.0006, (len(v), 3))
    pn = np.where(np.abs(v - k - arc / 2) < st * 0.8)[0]
    V = simulate(
        rest,
        F,
        S,
        pn,
        S,
        frames=frames,
        move=2,
        mass=mass,
        bend=bend,
        tens=tens,
        shear=4,
        air=2.0,
        damp=4,
        quality=7,
        colliders=[capsule((x0 - W, y0, z), (x0 + W, y0, z), R - 0.004, 16)],
        wind=(40, (pi / 2, 0, rng.uniform(-1, 1)), 5),
    )
    V[:, 1] += 0.045 * np.clip((k - v) / 0.18, 0, 1)
    sh = Sheet(up2(V, nx, ny), W, H, seed).crumple(crum, 9.0)
    return sh


def fuzz(g, sh, mat, n, L=0.006, off=0.0, side=1, w=0.0009):
    """Pile: individual short strands, just to fuzz the rug surface and silhouette"""
    r = sh.r
    u, v = r.uniform(0, sh.w, n), r.uniform(0, sh.h, n)
    p = sh.at(u, v)
    N = sh.at(u, v, sh.N) * side
    d = nrm(N * 0.8 + r.normal(0, 0.6, (n, 3)) + np.array([0, 0, -0.45]))
    s = nrm(np.cross(d, r.normal(size=(n, 3)))) * w
    l = L * r.uniform(0.5, 1.3, n)[:, None]
    p = p + N * off
    V = np.stack([p - s, p + s, p + d * l], 1).reshape(-1, 3)
    g.add(
        V,
        np.arange(3 * n).reshape(-1, 3),
        uv=np.repeat(np.stack([u, v], -1), 3, 0),
        mat=mat,
        tint=0.5,
        edge=0.3,
        seam=0,
    )


def rug_mat(k, size):
    nm = 'M_' + k
    return cloth_mat(
        nm,
        (0.4, 0.3, 0.2),
        weave='wool_boucle',
        tile=0.16,
        stain=0.35,
        dirt=0.55,
        trans=0,
        rough=1.0,
        sheen=0.35,
        panel=0,
        wear=0.5,
        slub=0,
        sat=0.84,
        fadeamt=0.42,
        pat=(patterns()[k], size[0], size[1], 0.10),
        fade=(0.40, 0.31, 0.21),
        nor=1.0,
        strip=9.0,
    )


def rugsheet(g, sh, mat, thick=0.010, n=60000, fringe=True, thr=1, L=0.0048):
    """A rug with thickness: front, back and four edges, pile on the front, tassels at both ends"""
    r = sh.r
    A, N = sh.A, sh.N
    F = grid_faces(sh.ny, sh.nx)
    nz = Noise(r, 2, 14, 24)(sh.uv.reshape(-1, 2)).reshape(sh.ny, sh.nx) * 0.0011
    ti = 0.5
    top = A + N * (thick / 2 + nz)[..., None]
    bot = A - N * (thick / 2)
    F = grid_faces(sh.ny, sh.nx)
    uv = sh.uv.reshape(-1, 2)
    e = np.min([sh.uv[..., 0], sh.w - sh.uv[..., 0], sh.uv[..., 1], sh.h - sh.uv[..., 1]], 0).ravel()
    g.add(top.reshape(-1, 3), F, uv=uv, mat=mat, tint=ti, edge=e, seam=0)
    g.add(bot.reshape(-1, 3), F[:, ::-1], uv=uv, mat=mat, tint=ti, edge=e * 0.3, seam=0)
    for S in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)):
        p, q = top[S], bot[S]
        k = len(p)
        g.add(
            np.concatenate([p, (p + q) / 2 + nrm((p - A[sh.ny // 2, sh.nx // 2])) * thick * 0.35, q]),
            grid_faces(3, k),
            uv=np.concatenate([sh.uv[S]] * 3),
            mat=mat,
            tint=ti,
            edge=0.02,
            seam=0,
        )
    if n:
        s2 = Sheet(top, sh.w, sh.h, 3)
        fuzz(g, s2, mat, n, L, w=0.0006)
    if fringe:
        for v in (0, sh.h):
            for u in np.arange(0.01, sh.w - 0.005, 0.016):
                p = sh.at(np.array([u]), np.array([v]))[0]
                q = sh.at(np.array([u]), np.array([abs(v - 0.03)]))[0]
                d = nrm(p - q)
                l = r.uniform(0.05, 0.085)
                t = np.linspace(0, 1, 6)[:, None]
                o = r.normal(0, 0.10, 3)
                zf = p + d * t * l * 0.55 + np.array([0, 0, -1.0]) * t**1.3 * l * 0.75 + o * t * l
                zf[:, 2] = np.maximum(zf[:, 2], 0.004)
                for _ in range(3):
                    tube(
                        g,
                        zf + r.normal(0, 0.0016, 3) + r.normal(0, 0.0035, (6, 3)) * t,
                        np.linspace(0.0013, 0.0009, 6),
                        4,
                        mat=thr,
                        uvs=(1, 60),
                        tint=r.uniform(0, 0.5),
                    )


def frame(g, rng, w, z, y=0.0, foot=0.32):
    """Drying rack: a crossbar on two forked legs"""
    pole(g, (-w / 2 - 0.12, y, z), (w / 2 + 0.12, y, z + 0.01), 0.026, rng, crook=0.004)
    for s in (-1, 1):
        for k in (-1, 1):
            pole(
                g,
                (s * (w / 2 + 0.02 + 0.015 * k), y + k * foot, -0.02),
                (s * (w / 2 + 0.02 + 0.015 * k), y - k * 0.055, z + 0.13),
                0.022,
                rng,
            )
        loops(g, (s * (w / 2 + 0.02), y, z + 0.025), (1, 0, 0), 0.040, 0.0045, 3, 1, rng, tail=0.12)
        pole(g, (s * (w / 2 + 0.02), y - foot * 0.8, 0.42), (s * (w / 2 + 0.02), y + foot * 0.8, 0.44), 0.014, rng)


def bolts(name, seed, kind):
    rng = np.random.default_rng(seed)
    c = coll(name)
    g = Geo()
    ks = ['cream', 'white', 'yellow', 'pink', 'moss', 'blue', 'brown']
    ps = ['baoxiang', 'lianzhu', 'jiaoxie', 'xiaohua', 'ling']
    mats = (
        [None, rope_mat(), wood_mat()]
        + [silk(k) for k in ks]
        + [silk(None, p) for p in ps]
        + [cloth_mat('M_bolt_hemp', RAW, fade=RAWF, stain=0.2, dirt=0.3, trans=0.1, strip=9.0)]
    )
    mats[0] = mats[3]
    pick = lambda p=(0.24, 0.15, 0.13, 0.09, 0.05, 0.08, 0.04, 0.04, 0.03, 0.05, 0.03, 0.04, 0.03): 3 + int(
        rng.choice(13, p=np.array(p) / sum(p))
    )

    def pile(cx, cy, z0, rows, L=0.54, ax=(0, 1, 0), jit=0.02):
        ax = nrm(ax)
        sx = nrm(np.cross(ax, [0, 0, 1.0]))
        prev = None
        for k in range(rows):
            n = rows - k
            R = rng.uniform(0.040, 0.056, n) if prev is None else None
            cur = []
            if prev is None:
                x = 0
                for r_ in R:
                    cur.append((x + r_, z0 + r_ * 0.92, r_))
                    x += 2 * r_ + 0.002
                mid = x / 2
                cur = [(a - mid, b, r_) for a, b, r_ in cur]
            else:
                for (x1, z1, r1), (x2, z2, r2) in zip(prev[:-1], prev[1:]):
                    r_ = rng.uniform(0.038, 0.052)
                    d1, d2 = (r1 + r_) * 0.955, (r2 + r_) * 0.955
                    D = math.hypot(x2 - x1, z2 - z1)
                    a = (d1 * d1 - d2 * d2 + D * D) / (2 * D)
                    h = math.sqrt(max(d1 * d1 - a * a, 1e-6))
                    ux, uz = (x2 - x1) / D, (z2 - z1) / D
                    cur.append((x1 + ux * a - uz * h, z1 + uz * a + ux * h, r_))
            for x, z, r_ in cur:
                roll(
                    g,
                    np.array([cx, cy, z]) + sx * x + ax * rng.normal(0, jit),
                    ax + rng.normal(0, 0.012, 3) * [1, 1, 0],
                    L * rng.uniform(0.96, 1.02),
                    r_,
                    rng,
                    pick(),
                    flat=0.95,
                )
            prev = cur

    def stack(cx, cy, z, n, yaw=0, w=0.54, d=0.30):
        for _ in range(n):
            h = rng.uniform(0.045, 0.095)
            z += (
                folded(
                    g,
                    (cx + rng.normal(0, 0.010), cy + rng.normal(0, 0.012), z),
                    rng,
                    pick(),
                    w * rng.uniform(0.94, 1.0),
                    d * rng.uniform(0.92, 1.06),
                    h,
                    yaw + rng.normal(0, 0.035),
                )
                * 0.97
            )
        return z

    if kind == 'pile':
        pile(0, 0, 0, 5)
    elif kind == 'stacks':
        stack(-0.60, 0, 0, 7)
        stack(0.0, 0.02, 0, 5)
        stack(0.58, -0.01, 0, 9)
    elif kind == 'mixed':
        stack(-0.33, 0, 0, 5, 0.05)
        pile(0.33, 0, 0, 3)
        roll(g, (-0.30, -0.02, 0.0), (1, 0.08, 0), 0.55, 0.048, rng, pick(), flat=0.95)
    elif kind == 'shelf':
        W, D = 1.7, 0.60
        for x in (-W / 2 + 0.04, W / 2 - 0.04):
            for y in (-D / 2 + 0.04, D / 2 - 0.04):
                pole(g, (x, y, 0), (x, y, 1.75), 0.026, rng, crook=0.004, taper=0.95)
        for z in (0.22, 0.72, 1.22):
            for y in np.linspace(-D / 2, D / 2 - 0.2, 3):
                board(g, (-W / 2, y + 0.004, z), (W / 2, y + 0.196, z), 0.022, rng)
            for y in (-D / 2 + 0.04, D / 2 - 0.04):
                pole(g, (-W / 2 - 0.03, y, z - 0.040), (W / 2 + 0.03, y, z - 0.040), 0.017, rng, crook=0.003)
        pile(-0.42, 0, 0.222, 3)
        stack(0.17, 0, 0.222, 5)
        stack(0.60, 0, 0.222, 4, w=0.40)
        stack(-0.52, 0, 0.722, 6)
        pile(0.10, 0, 0.722, 3)
        stack(0.60, 0, 0.722, 5, w=0.44)
        pile(-0.50, 0, 1.222, 3)
        stack(0.06, 0, 1.222, 6)
        roll(g, (0.52, -0.02, 1.272), (1, 0.1, 0), 0.54, 0.05, rng, pick(), flat=0.95)
        roll(g, (0.55, 0.10, 1.27), (1, -0.06, 0), 0.54, 0.047, rng, pick(), flat=0.95)
    else:  # Table: bolts laid on top, one pulled open and hanging over the front
        W, D, Z = 1.8, 0.72, 0.66
        for y in np.linspace(-D / 2, D / 2 - 0.24, 3):
            board(g, (-W / 2, y + 0.003, Z), (W / 2, y + 0.237, Z), 0.032, rng)
        for x in (-W / 2 + 0.14, W / 2 - 0.14):
            for y in (-D / 2 + 0.09, D / 2 - 0.09):
                pole(g, (x * 1.03, y * 1.12, 0), (x, y, Z - 0.03), 0.028, rng, crook=0.003)
            pole(g, (x, -D / 2 + 0.05, 0.22), (x, D / 2 - 0.05, 0.22), 0.018, rng)
            pole(g, (x, -D / 2 + 0.02, Z - 0.052), (x, D / 2 - 0.02, Z - 0.052), 0.02, rng)
        stack(-0.60, 0.06, Z, 6)
        pile(0.58, 0.05, Z, 3)
        roll(g, (-0.02, 0.18, Z + 0.055), (1, 0.04, 0), 0.55, 0.055, rng, 8, flat=0.95)
        w_, h_ = 0.54, 1.15
        st = 0.02
        nx, ny = int(w_ / st) + 1, int(h_ / st) + 1
        rest, uv, F = grid(nx, ny, w_, h_)
        v = uv[:, 1]
        rr = 0.016
        pf = lambda q, o: (
            lambda a: (
                np.where(q < L0, 0.18 - q, -D / 2 + rr - (rr + o) * np.sin(a)),
                np.where(
                    q < L0,
                    Z + o,
                    np.where(q < L0 + rr * pi / 2, Z - rr + (rr + o) * np.cos(a), Z - rr - (q - L0 - rr * pi / 2)),
                ),
            )
        )(np.clip((q - L0) / rr, 0, pi / 2))
        L0 = 0.18 + D / 2 - rr
        yy, zz = pf(v, 0.010)
        wn = Noise(rng, 2, 1.0, 10)(np.stack([uv[:, 0] * 5, v * 0.4], -1))
        S = np.stack(
            [
                (uv[:, 0] - w_ / 2) * 0.97 - 0.02 + 0.03 * np.sin(v * 4),
                yy - np.where(v > L0 + 0.03, np.abs(wn) * 0.03, 0),
                zz + np.where(v < L0, np.abs(wn) * 0.006, 0),
            ],
            -1,
        )
        qs = np.linspace(-0.1, L0 + rr * 2 + 0.05, 60)
        cy, cz = pf(qs, 0.0)
        cx = np.linspace(-0.5, 0.5, 30)
        C_ = np.stack([np.tile(cx, 60), np.repeat(cy, 30), np.repeat(cz, 30)], -1)
        col = (C_, grid_faces(60, 30)[:, ::-1])
        V = simulate(
            rest,
            F,
            S,
            list(range(nx)),
            S,
            frames=70,
            move=2,
            mass=0.12,
            bend=0.35,
            tens=16,
            shear=4,
            air=2,
            quality=8,
            colliders=[col],
            cdist=0.003,
            friction=5,
        )
        sh = Sheet(up2(V, nx, ny), w_, h_, seed).crumple(0.0008)
        sh.emit(g, 8, fray=0.0, sides='lrb', tint=0.2)
    obj(name, g.mesh(name, mats), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


def hang(name, seed, items, z=2.12, gap=0.06):
    rng = np.random.default_rng(seed)
    c = coll(name)
    g = Geo()
    mats = [silk(*i[0]) for i in items]
    k = len(mats)
    mats += [rope_mat(), wood_mat(), rope_mat('M_thread', (0.42, 0.34, 0.23), (0.26, 0.21, 0.15))]
    g2 = Geo()
    W = sum(i[1] for i in items) * 0.95 + gap * (len(items) - 1)
    x = -W / 2
    for j, (s_, w, h, ov) in enumerate(items):
        sh = drape(g, j, w, h, ov, z, 0, rng, seed + j, x0=x + w * 0.475, folds=rng.uniform(0.05, 0.13))
        sh.emit(g, j, fray=0.006, sides='tb', tint=rng.uniform())
        sh.threads(g, k + 2, 16, (0.004, 0.02), 0.0003)
        x += w * 0.95 + gap
    fr = Geo()
    frame(fr, rng, W + 0.1, z)
    g.F4 += [f + g.n for f in fr.F4]
    g.F3 += [f + g.n for f in fr.F3]
    g.m4 += [m + k - 1 for m in fr.m4]
    g.m3 += [m + k - 1 for m in fr.m3]
    g.V += fr.V
    g.uv += fr.uv
    g.uv2 += fr.uv2
    for a in set(list(g.at) + list(fr.at)):
        g.at.setdefault(a, [np.zeros(g.n)])
        g.at[a] += fr.at.get(a, [np.zeros(fr.n)])
    g.n += fr.n
    obj(name, g.mesh(name, mats), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


def rug(name, seed, kind):
    rng = np.random.default_rng(seed)
    c = coll(name)
    g = Geo()
    mats = [
        rug_mat('rug_red', (1.25, 2.0)),
        rope_mat('M_fringe', (0.50, 0.43, 0.32), (0.36, 0.29, 0.20)),
        wood_mat(),
        rug_mat('rug_kilim', (1.1, 1.85)),
        rug_mat('rug_camel', (1.2, 1.9)),
        rope_mat(),
    ]

    def rolled(cx, y, z, R, L, m, ax=(0, 1, 0), turns=None):
        """Rolled rug: layers 1 cm thick, rings visible at the ends"""
        size = {0: (1.25, 2.0), 3: (1.1, 1.85), 4: (1.2, 1.9)}[m]
        ax = nrm(np.asarray(ax, float))
        up = np.array([0, 0, 1.0])
        a = nrm(np.cross(ax, up))
        b = np.cross(a, ax)
        th = 0.0125
        N = (R - 0.02) / th
        k = int(N * 40)
        t = np.linspace(0, N * 2 * pi, k)
        r = (0.02 + th * t / (2 * pi)) * (1 + 0.02 * np.sin(t * 2.0 + seed))
        X = np.cos(t + z * 9 + cx * 7) * r
        Y = np.sin(t + z * 9 + cx * 7) * r * 0.93
        nl = int(L / 0.022)
        s = np.linspace(-0.5, 0.5, nl)
        nz = Noise(rng, 2, 1.0, 12)
        te = 0.006 * Noise(rng, 1, 0.8, 8)(t[:, None] * 0.3)
        A = (
            np.array([cx, y, z])
            + ax * (s[None, :, None] * L + te[:, None, None])
            + a * X[:, None, None]
            + b * Y[:, None, None]
        )
        A = (
            A
            + nrm(a * X[:, None] + b * Y[:, None])[:, None]
            * (
                0.004
                * nz(np.stack(np.broadcast_arrays(np.cos(t)[:, None] * 2, s[None] * L * 3), -1).reshape(-1, 2)).reshape(
                    k, nl
                )
                * np.clip((t - (N - 1.3) * 2 * pi), 0, 1)[:, None]
            )[..., None]
        )
        arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
        sh = Sheet(A, size[0], size[1], seed)
        sh.uv = np.stack(np.broadcast_arrays((s[None] + 0.5) * size[0], (size[1] - (arc[-1] - arc))[:, None]), -1)
        top = sh.A + sh.N * 0.005
        bot = sh.A - sh.N * 0.005
        F = grid_faces(k, nl)
        i = F[:, 0] // nl
        j = F[:, 0] % nl
        kp = (i > k - 60) | (j < 2) | (j > nl - 4)
        for Q, fl, off in ((top, 1, 0), (bot, -1, 0)):
            f = F[kp][:, ::fl]
            us = np.unique(f)
            mp = np.full(k * nl, -1)
            mp[us] = np.arange(len(us))
            g.add(Q.reshape(-1, 3)[us], mp[f], uv=sh.uv.reshape(-1, 2)[us], mat=m, tint=0.5, edge=0.25, seam=0)
        for jj in (0, nl - 1):
            u = sh.uv[:, jj]
            g.add(
                np.concatenate(
                    [top[:, jj], (top[:, jj] + bot[:, jj]) / 2 + ax * (0.004 if jj else -0.004), bot[:, jj]]
                ),
                grid_faces(3, k),
                uv=np.concatenate([u] * 3),
                mat=m,
                tint=0.5,
                edge=0.02,
                seam=0,
            )
        k_ = nl
        g.add(
            np.concatenate([top[-1], A[-1] + nrm(top[-1] - top[-2]) * 0.004, bot[-1]]),
            grid_faces(3, k_),
            uv=np.concatenate([sh.uv[-1]] * 3),
            mat=m,
            tint=0.5,
            edge=0.05,
            seam=0,
        )
        out = 1 if ((top[-1, nl // 2] - A[0, nl // 2]) @ (sh.N[-1, nl // 2])) > 0 else -1
        s3 = Sheet((top if out > 0 else bot)[-42:], size[0], r[-1] * 2 * pi, 4)
        s3.N = s3.N * (1 if (s3.N[20, nl // 2] @ (s3.A[20, nl // 2] - np.array([cx, y, z]))) > 0 else -1)
        V0 = g.n
        fuzz(g, s3, m, 34000, 0.0042, w=0.0006)
        fu = g.uv[-1]
        fu[:, 1] = size[1] - s3.h + fu[:, 1]
        for q in (-0.27, 0.27):
            p = np.array([cx, y, z]) + ax * q * L
            loops(g, p, ax, R * 1.0 + 0.004, 0.0055, 2, 5, rng, tail=0.12)
        return R

    if kind == 'bar':  # Draped over the rail
        sh = drape(
            g, 0, 1.25, 2.0, 0.62, 1.62, 0, rng, seed, mass=1.6, bend=14, tens=45, folds=0.012, crum=0.0004, frames=60
        )
        rugsheet(g, sh, 0, 0.010, 90000)
        fr = Geo()
        frame(fr, rng, 1.45, 1.62)
        fr.m4 = [np.where(m == 1, 5, m) for m in fr.m4]
        fr.m3 = [np.where(m == 1, 5, m) for m in fr.m3]
        g.merge(fr)
    elif kind == 'rolls':
        r1, r2, r3 = 0.115, 0.105, 0.10
        rolled(-0.115, 0, r1 * 0.93, r1, 1.25, 0)
        rolled(0.108, 0.03, r2 * 0.93, r2, 1.2, 4)
        rolled(0.0, -0.02, r1 * 0.93 + 0.178, r3, 1.1, 3)
        rolled(-0.36, 0.05, 0.105 * 0.93, 0.105, 1.15, 3, ax=(0.06, 1, 0))
    elif kind == 'stack':  # Folded in three and stacked, the top one hanging down
        z = 0
        for k, m in enumerate([4, 0, 3, 4, 0, 3]):
            size = {0: (1.25, 2.0), 3: (1.1, 1.85), 4: (1.2, 1.9)}[m]
            w = size[0] * 0.5
            d = size[1] / 4
            n = 4
            th = 0.026
            s0 = len(g.V)
            f0_ = len(g.F4)
            nb = g.n
            folded(
                g,
                (rng.normal(0, 0.014), rng.normal(0, 0.014), z),
                rng,
                m,
                w=w * 1.55,
                d=d * 1.0,
                h=n * th,
                yaw=rng.normal(0, 0.04),
                n=2,
            )
            [u_.__setitem__((slice(None), 0), u_[:, 0] / (w * 1.55) * size[0]) for u_ in g.uv[s0:]]
            uv = np.concatenate(g.uv[s0:])
            V = np.concatenate(g.V[s0:])
            F = np.concatenate([f_ for f_ in g.F4[f0_:] if len(f_) > 900])
            q = rng.integers(0, len(F), 22000)
            f = F[q] - nb
            a_, b_ = rng.uniform(0, 1, (2, 22000, 1))
            P = (
                V[f[:, 0]] * (1 - a_) * (1 - b_)
                + V[f[:, 1]] * a_ * (1 - b_)
                + V[f[:, 2]] * a_ * b_
                + V[f[:, 3]] * (1 - a_) * b_
            )
            Nn = nrm(np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 3]] - V[f[:, 0]]))
            o = np.sign(((P - [0, 0, z + n * th / 2]) * [0.3, 1, 4] * Nn).sum(1))[:, None]
            dd = nrm(Nn * o + rng.normal(0, 0.5, P.shape))
            s_ = nrm(np.cross(dd, rng.normal(size=P.shape))) * 0.0006
            g.add(
                np.stack([P - s_, P + s_, P + dd * 0.0048], 1).reshape(-1, 3),
                np.arange(66000).reshape(-1, 3),
                uv=np.repeat(uv[f[:, 0]], 3, 0),
                mat=m,
                tint=0.5,
                edge=0.3,
                seam=0,
            )
            z += n * th * 1.0
    else:  # Flat-weave rug hung from a high rod, fully spread
        sh = drape(
            g, 3, 1.1, 1.85, 0.16, 2.05, 0, rng, seed, mass=0.7, bend=3.0, tens=30, folds=0.03, crum=0.0010, frames=60
        )
        rugsheet(g, sh, 3, 0.0045, 20000, L=0.0035)
        fr = Geo()
        frame(fr, rng, 1.3, 2.05)
        fr.m4 = [np.where(m == 1, 5, m) for m in fr.m4]
        fr.m3 = [np.where(m == 1, 5, m) for m in fr.m3]
        g.merge(fr)
    obj(name, g.mesh(name, mats), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


# ==================== Sacks ====================
def sack_mat(k=0):
    return cloth_mat(
        'M_sack_%d' % k,
        [(0.27, 0.19, 0.10), (0.235, 0.18, 0.11), (0.20, 0.14, 0.08)][k],
        weave='hessian_230',
        tile=0.27,
        fade=[(0.37, 0.285, 0.17), (0.32, 0.26, 0.175), (0.27, 0.205, 0.13)][k],
        stain=0.9,
        dirt=0.8,
        trans=0.06,
        wear=0.7,
        nor=1.3,
        strip=9.0,
        panel=0.0,
        sheen=0.25,
        slub=0.35,
    )


def tubemesh(nu, prof):
    """Surface-of-revolution mesh: prof=[(r,z)…] bottom to top, bottom closed. Returns points, faces, cloth-space coordinates"""
    P = np.asarray(prof, float)
    th = np.arange(nu) * 2 * pi / nu
    V = np.stack(
        [P[:, :1] * np.cos(th)[None], P[:, :1] * np.sin(th)[None], np.broadcast_to(P[:, 1:], (len(P), nu))], -1
    ).reshape(-1, 3)
    return V, grid_faces(len(P), nu, True), th


def sack_out(g, V, nu, nv, H, W, rng, mat, thr, tint=None, seam=0.25):
    """Ring mesh -> cloth surface with duplicated seam points; refine, wrinkle, build faces"""
    A = V.reshape(nv, nu, 3)
    A = np.concatenate([A, A[:, :1]], 1)
    pad = np.concatenate([A[:, -4:-1], A, A[:, 1:4]], 1)
    U = up2(pad.reshape(-1, 3), pad.shape[1], nv)
    U = U[:, 6:-6]
    sh = Sheet(U, W, H, int(rng.integers(1e6)))
    N = normals(np.concatenate([U[:, -4:-1], U, U[:, 1:4]], 1))[:, 3:-3]
    ce = U.mean((0, 1))
    if ((U - ce) * N).sum(-1).mean() < 0:
        N = -N
    sh.N = N
    a = np.concatenate([[0], np.cumsum(np.full(sh.nx - 1, 2 * pi / (sh.nx - 1)))])
    q = np.stack(np.broadcast_arrays(np.cos(a)[None] * 1.1, np.sin(a)[None] * 1.1, sh.uv[..., 1] * 5), -1)
    n1, n2 = Noise(rng, 3, 1.5, 20), Noise(rng, 3, 3.4, 24)
    d = (1 - np.abs(n1(q)) * 2.2) * 0.0035 + (1 - np.abs(n2(q)) * 2) * 0.0016
    sh.A = U + N * d[..., None]
    ti = rng.uniform() if tint is None else tint
    g.add(
        sh.A.reshape(-1, 3),
        grid_faces(sh.ny, sh.nx),
        uv=sh.uv.reshape(-1, 2),
        mat=mat,
        tint=ti,
        edge=np.minimum(sh.uv[..., 1], H - sh.uv[..., 1]).ravel() + 0.03,
        seam=0,
    )
    if seam is not None:  # One side seam, overcast in coarse thread
        j = int(sh.nx * seam) + 1
        L = sh.A[:, j]
        n_ = N[:, j]
        tube(g, L + n_ * 0.002, 0.0032, 6, mat=mat, tint=ti, uvs=(0.01, 1), edge=0.3)
        for i in range(2, sh.ny - 2, 2):
            p = L[i]
            t = nrm(sh.A[i, j + 1] - sh.A[i, j - 1])
            tube(
                g,
                np.array([p - t * 0.008 + n_[i] * 0.003, p + n_[i] * 0.0065, p + t * 0.008 + n_[i] * 0.003]),
                0.0011,
                4,
                mat=thr,
                uvs=(1, 60),
                tint=0.4,
            )
    return sh


def inflate(nu, H, W, start, rng, colliders, press=6.0, frames=90, mass=0.5, pins=(), end=None, bend=1.6, dens=0.0):
    pass


def pillow(L, W, rng, cen, yaw, cols, press=9.0, frames=80, tilt=0.0):
    """A full, sewn-shut sack lying down: two pieces of cloth joined on four sides, stuffed full, squashed against the sack below and the ground"""
    st = 0.030
    nu = int(2 * W / st) // 2 * 2
    nv = int(L / st) + 1
    th = np.arange(nu) * 2 * pi / nu
    hw = W / 2
    per = np.arange(nu) / nu
    t = np.linspace(0, 1, nv)
    f = per * 2
    X = np.where(f < 1, -hw + 2 * hw * f, hw - 2 * hw * (f - 1))
    zz = np.where(f < 1, -1.0, 1.0)
    e = np.minimum(np.minimum(t, 1 - t) * L / 0.10, 1)
    ex = np.minimum((hw - np.abs(X)) / 0.06, 1)
    R = np.stack(
        [
            np.broadcast_to(X[None], (nv, nu)),
            np.broadcast_to((t * L - L / 2)[:, None], (nv, nu)),
            zz[None] * (0.006 + 0.0 * e[:, None] * ex[None]),
        ],
        -1,
    ).reshape(-1, 3)
    S = R.copy()
    S[:, 2] = (
        zz[None] * (0.012 + 0.055 * np.sqrt(np.clip(e, 0, 1))[:, None] * np.sqrt(np.clip(ex, 0, 1))[None])
    ).ravel()
    F = [*grid_faces(nv, nu, True)]
    # Both ends: join matching points straight into faces to close them
    for r_, s in ((0, 1), (nv - 1, -1)):
        for i in range(nu // 2 - 1):
            a, b = i, i + 1
            c_, d_ = nu - 1 - i - 1, nu - 1 - i
            q = [r_ * nu + a, r_ * nu + b, r_ * nu + c_, r_ * nu + d_]
            F.append(q[::-1] if s > 0 else q)
    M = rotz(yaw) @ rotx(tilt)
    S = S @ M.T + np.asarray(cen)
    V = simulate(
        R,
        F,
        S,
        frames=frames,
        move=2,
        colliders=cols,
        ground=True,
        mass=0.55,
        bend=1.4,
        tens=28,
        shear=12,
        air=2.0,
        damp=8,
        pressure=press,
        friction=30,
        cdist=0.006,
        quality=7,
    )
    A = V.reshape(nv, nu, 3)
    m = A[:, ::-1]
    for r_, k in ((0, 1.0), (-1, 1.0), (1, 0.55), (-2, 0.55), (2, 0.15), (-3, 0.15)):
        A[r_] = (
            A[r_] * (1 - k / 2) + m[r_].copy() * k / 2
            if k < 1
            else (A[r_] + m[r_]) / 2 + np.where((np.arange(nu) < nu // 2)[:, None], -1, 1) * [0, 0, 0.0022]
        )  # The two pieces stitched together at the mouth
    return A.reshape(-1, 3), nu, nv, L, 2 * W, (A.reshape(-1, 3).copy(), np.array(F))


def grains(g, rng, cx, cy, z0, R, hump, mat, n=5200, s=(0.0033, 0.0016), flat=0.0, sq=1.0):
    """Grain showing at the mouth: individual kernels on the surface"""
    nr, na = 22, 60
    q = np.linspace(0, 1, nr)
    a = np.arange(na) * 2 * pi / na
    nz = Noise(rng, 2, 2.5, 14)
    f = lambda x, y, r_: z0 + hump * (1 - r_**2) + 0.008 * nz(np.stack([x * 6, y * 6], -1))
    X = np.outer(q, np.cos(a)) * R
    Y = np.outer(q, np.sin(a)) * R * sq
    Z = f(X.ravel(), Y.ravel(), np.repeat(q, na))
    g.add(np.stack([X.ravel() + cx, Y.ravel() + cy, Z - 0.003], -1), grid_faces(nr, na, True), mat=mat, tint=0.3)
    r_ = np.sqrt(rng.uniform(0, 1, n))
    t = rng.uniform(0, 2 * pi, n)
    x, y = r_ * np.cos(t) * R, r_ * np.sin(t) * R * sq
    z = f(x, y, r_) + rng.uniform(-0.001, 0.0022, n)
    d = nrm(np.stack([rng.normal(size=n), rng.normal(size=n), rng.normal(0, 0.35, n)], -1))
    u = nrm(np.cross(d, rng.normal(size=(n, 3))))
    v = np.cross(d, u)
    C = np.stack([x + cx, y + cy, z], -1)
    k = rng.uniform(0.8, 1.2, n)[:, None]
    L, W = s[0] * k, s[1] * k
    ring = lambda c0, r0: [c0 + (u * math.cos(b) + v * math.sin(b)) * r0 for b in np.arange(5) * 2 * pi / 5]
    V = np.stack([C - d * L] + ring(C - d * L * 0.45, W * 0.9) + ring(C + d * L * 0.4, W) + [C + d * L], 1)
    K = 12
    F = []
    for i in range(5):
        j = (i + 1) % 5
        F += [[0, 1 + j, 1 + i], [1 + i, 1 + j, 6 + j], [1 + i, 6 + j, 6 + i], [6 + i, 6 + j, 11]]
    g.add(
        V.reshape(-1, 3),
        (np.arange(n)[:, None, None] * K + np.array(F)).reshape(-1, 3),
        mat=mat,
        tint=np.repeat(rng.uniform(0, 1, n), K),
    )


def grain_mat(k):
    c = {
        'wheat': ((0.44, 0.28, 0.115), (0.60, 0.43, 0.215)),
        'millet': ((0.56, 0.39, 0.10), (0.67, 0.50, 0.18)),
        'bean': ((0.055, 0.045, 0.035), (0.11, 0.085, 0.06)),
        'jujube': ((0.075, 0.017, 0.010), (0.135, 0.034, 0.018)),
    }[k]
    nm = 'M_grain_' + k
    if nm not in _m:
        m, n = material(nm)
        finish(
            n,
            n(
                'ShaderNodeBsdfPrincipled',
                i={'Base Color': n.mix(n.attr('tint'), *c), 'Roughness': 0.5, 'Specular IOR Level': 0.4},
            ),
        )
        _m[nm] = m
    return _m[nm]


def open_sack(
    g, rng, cx, cy, R, H, fill, mat, thr, gm, cuff=0.12, hump=0.035, yaw=0.0, s=(0.0033, 0.0016), n=5200, half=False
):
    """Open sack: the cloth sits over the grain pile and slumps, the mouth rolled outward"""
    nu = 64
    body = lambda t: np.interp(t, [0, 0.10, 0.35, 0.7, 1.0], [0.80, 1.01, 1.07, 1.0, 0.93])
    # The grain body acts as the support
    nb = 26
    zb = np.linspace(0.004, fill, nb)
    kr = 48
    cthr = np.arange(kr) * 2 * pi / kr
    nz = Noise(rng, 3, 0.9, 12)
    Bx = np.stack(
        [
            np.outer(R * body(zb / fill), np.cos(cthr)),
            np.outer(R * body(zb / fill), np.sin(cthr)) * 0.90,
            np.broadcast_to(zb[:, None], (nb, kr)),
        ],
        -1,
    )
    Bx[..., :2] *= (1 + 0.045 * nz(Bx * [7, 7, 5]))[..., None]
    tip = np.array([[0, 0, fill + 0.004]])
    V0 = np.concatenate([Bx.reshape(-1, 3), tip, [[0, 0, 0.0]]])
    F0 = [*grid_faces(nb, kr, True)]
    F3 = [[(nb - 1) * kr + i, (nb - 1) * kr + (i + 1) % kr, nb * kr] for i in range(kr)] + [
        [(i + 1) % kr, i, nb * kr + 1] for i in range(kr)
    ]
    ext = 1.14
    Hs = H * ext
    st = 0.021
    top = fill + (0.03 if not half else 0.0)
    prof = [(0.012, 0.0)] + [(r_, 0.004) for r_ in np.linspace(0.04, R * 0.92, int(R * 0.9 / st))]
    nbt = len(prof)
    hs = np.linspace(0.012, top + 0.02, int(top * ext / st))
    prof += [(R * 1.09, z) for z in hs]
    k = int(cuff / st)
    if not half:
        prof += [
            (R * 1.09 + 0.028 * math.sin(min(a, pi / 2)), top + 0.02 + 0.022 * math.sin(a))
            for a in np.linspace(0.4, pi * 0.8, 4)
        ] + [(R * 1.09 + 0.045 + 0.03 * q, top + 0.02 - 0.014 - cuff * q) for q in np.linspace(0.12, 1, k)]
    else:
        prof += [
            (R * (1.09 - 0.35 * q), top + 0.02 + (H - fill) * q) for q in np.linspace(0.1, 1, int((H - fill) / st))
        ]
    V, F, th = tubemesh(nu, prof)
    nv = len(prof)
    L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(prof), axis=0).T))])
    wr = 0.010 * np.sin(th * 7 + rng.uniform(0, 6)) + 0.007 * np.sin(th * 13 + rng.uniform(0, 6))
    V[:, :2] *= 1 + (np.tile(wr, nv) * np.repeat(np.clip(np.arange(nv) / nv - 0.2, 0, 1) * 3, nu) / R)[:, None]
    V[:, 1] *= 0.92
    ang = rng.uniform(0, 6.28)
    if half:
        z = V[:, 2]
        q = np.clip((z - top) / (H - fill + 0.01), 0, 1)
        V[:, 0] += 0.17 * q**1.4 * math.cos(ang)
        V[:, 1] += 0.17 * q**1.4 * math.sin(ang)
    rest = V.copy()
    z = rest[:, 2]
    rest[:, 2] = np.where(np.repeat(np.arange(nv) >= nbt, nu), z * 1.0, z)
    rest[:, 2] = np.where(np.repeat((np.arange(nv) >= nbt) & (np.arange(nv) < nbt + len(hs)), nu), z * ext, rest[:, 2])
    up_ = np.repeat(np.arange(nv) >= nbt + len(hs), nu)
    rest[:, 2] += up_ * (top + 0.02) * (ext - 1)
    kt = nbt + len(hs) + (1 if not half else -2)
    V[kt * nu : (kt + 1) * nu, 2] += 0.014 * np.sin(th * 3 + ang) + 0.008 * np.sin(th * 5 + ang * 2)
    pn = list(range(nu * 2)) + list(range(kt * nu, (kt + 1) * nu))
    W_ = simulate(
        rest,
        F,
        V,
        pn,
        V,
        frames=75,
        move=2,
        colliders=[(V0, F0), (V0, F3)],
        ground=True,
        mass=0.5,
        bend=0.9,
        tens=26,
        shear=9,
        air=2,
        damp=6,
        friction=25,
        cdist=0.005,
        quality=8,
    )
    W_ = W_ @ rotz(yaw).T + [cx, cy, 0]
    g_ = Geo()
    sack_out(g_, W_, nu, nv, L[-1], 2 * pi * R * 1.05, rng, mat, thr)
    g.merge(g_)
    c_ = W_.reshape(nv, nu, 3)[nbt + len(hs) - 2]
    ctr = c_.mean(0)
    rr = np.linalg.norm((c_ - ctr)[:, :2], axis=1).max()
    grains(g, rng, ctr[0], ctr[1], min(fill, ctr[2] + 0.01) - 0.012, rr * 1.0, hump, gm, n, s, sq=0.92)


def tied_sack(g, rng, cx, cy, R, H, mat, thr, lean=(0, 0), press=7.0, cols=()):
    """A full, tied, standing sack: cinched at the neck, with a ruffle of cloth flaring above"""
    nu = 60
    st = 0.024
    neck = H * 0.80
    prof = [(0.012, 0.0)] + [(r_, 0.003) for r_ in np.linspace(0.04, R * 0.95, int(R * 0.92 / st))]
    nb = len(prof)
    hs = np.linspace(0.015, H, int(H / st))
    prof += [(R, z) for z in hs]
    V, F, th = tubemesh(nu, prof)
    nv = len(prof)
    L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(prof), axis=0).T))])
    kn = nb + int(neck / H * len(hs))
    z = V[:, 2]
    r = np.hypot(V[:, 0], V[:, 1])
    q = np.where(z < neck, 1 - 0.86 * sstep(neck * 0.62, neck, z), 0.14 + 0.62 * sstep(neck, H, z))
    S = V.copy()
    a = np.arctan2(V[:, 1], V[:, 0])
    ru = 1 + 0.22 * np.sin(a * 8 + rng.uniform(0, 6)) * sstep(neck * 0.7, neck, z)
    S[:, :2] *= (q * ru)[:, None]
    S[:, 2] = np.where(z > neck * 0.62, neck * 0.62 + (z - neck * 0.62) * 0.93, z)
    lx = np.array([lean[0], lean[1], 0.0])
    S += lx * (z / H)[:, None] ** 1.3
    pn = [i for k in (kn, kn + 1) for i in range(k * nu, (k + 1) * nu)]
    E = S.copy()
    E[pn, 2] -= 0.045
    bott = list(range(nu))
    W_ = simulate(
        V,
        F,
        S,
        pn + bott,
        E,
        frames=85,
        move=20,
        colliders=list(cols),
        ground=True,
        mass=0.5,
        bend=1.1,
        tens=28,
        shear=10,
        air=2,
        damp=7,
        pressure=press,
        friction=25,
        cdist=0.005,
        quality=8,
    )
    W0 = W_ + [cx, cy, 0]
    sack_out(g, W0, nu, nv, L[-1], 2 * pi * R, rng, mat, thr)
    ring = W0.reshape(nv, nu, 3)[kn : kn + 2].reshape(-1, 3)
    c_ = ring.mean(0)
    up_ = nrm(W0.reshape(nv, nu, 3)[kn + 3].mean(0) - W0.reshape(nv, nu, 3)[kn - 3].mean(0))
    rr = np.percentile(np.linalg.norm(ring - c_, axis=1), 70)
    loops(g, c_, up_, rr * 0.95, 0.0045, 4, 1, rng, tail=0.16)
    return W0, F


def sacks(name, seed, kind):
    rng = np.random.default_rng(seed)
    c = coll(name)
    g = Geo()
    mats = [
        sack_mat(0),
        rope_mat(),
        grain_mat('wheat'),
        sack_mat(1),
        sack_mat(2),
        rope_mat('M_thread', (0.42, 0.34, 0.23), (0.26, 0.21, 0.15)),
        grain_mat('millet'),
        grain_mat('bean'),
        grain_mat('jujube'),
    ]
    if kind == 'tied':
        tied_sack(g, rng, 0, 0, 0.225, 0.98, 0, 5, (0.03, -0.05))
    elif kind == 'open':
        open_sack(g, rng, 0, 0, 0.235, 0.62, 0.50, 3, 5, 2)
    elif kind == 'pile':
        cols = []
        lay = [
            (-0.62, 0, 0.15, 0.03),
            (0.0, 0.03, 0.15, -0.04),
            (0.62, -0.02, 0.15, 0.05),
            (-0.31, 0.01, 0.44, 0.05),
            (0.32, -0.02, 0.44, -0.08),
            (0.02, 0.03, 0.72, 0.12),
        ]
        for x, y, z, yw in lay:
            V, nu, nv, L, W, k = pillow(0.92, 0.60, rng, (x, y, z + 0.03), yw, list(cols), press=rng.uniform(21, 30))
            cols.append(k)
            sack_out(g, V, nu, nv, L, W, rng, int(rng.choice([0, 3, 4])), 5, seam=float(rng.choice([0, 0.49])))
            A = V.reshape(nv, nu, 3)
            [ends(g, A[e], rng, 5) for e in (0, -1)]
    elif kind == 'pair':
        W0, F = tied_sack(g, rng, -0.26, 0.06, 0.21, 0.86, 4, 5, (0.02, 0.03))
        V, nu, nv, L, W, k = pillow(0.85, 0.56, rng, (0.36, -0.05, 0.17), 0.35, [], press=26)
        sack_out(g, V, nu, nv, L, W, rng, 0, 5, seam=0.49)
        [ends(g, V.reshape(nv, nu, 3)[e], rng, 5) for e in (0, -1)]
    else:
        open_sack(g, rng, -0.30, 0.05, 0.21, 0.50, 0.40, 0, 5, 6, cuff=0.10, hump=0.05, n=9000, s=(0.0014, 0.0012))
        open_sack(g, rng, 0.27, 0.0, 0.22, 0.72, 0.34, 3, 5, 7, half=True, hump=0.02, n=4200, s=(0.0042, 0.0034))
        open_sack(g, rng, -0.02, -0.46, 0.19, 0.42, 0.33, 4, 5, 8, cuff=0.08, hump=0.05, n=1100, s=(0.0125, 0.0082))
    obj(name, g.mesh(name, mats), c)
    print(f'{name}: {g.tris()/1e3:.0f}k triangles', flush=True)


def ends(g, R, rng, thr):
    """Coarse thread joining the two pieces of cloth at the mouth"""
    n = len(R)
    a = R[: n // 2]
    b = R[n // 2 :][::-1]
    m = (a + b) / 2
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))])
    k = int(d[-1] / 0.022)
    s = np.linspace(0, d[-1], k)
    P = np.stack([np.interp(s, d, m[:, i]) for i in range(3)], -1)
    z = P + np.array([0, 0, 0.007]) * ((np.arange(k) % 2) * 2 - 1)[:, None]
    tube(g, z, 0.0016, 5, mat=thr, uvs=(1, 60), tint=0.4)


JOBS = {}
for k_, v_ in AWN.items():
    JOBS[k_] = (awning, v_)
JOBS['C_matshade_01'] = (matshade, dict(seed=21))
JOBS['C_matshade_02'] = (
    matshade,
    dict(
        seed=22,
        w=3.2,
        d=2.0,
        hb=2.65,
        hf=2.35,
        npur=4,
        mats=((-0.75, 0.06, 1.7, 2.2, 0.03), (0.80, 0.02, 1.75, 2.15, -0.04)),
    ),
)
for k_, v_ in BAN.items():
    JOBS[k_] = (banner, v_)
for i_, q_ in enumerate(['pile', 'stacks', 'mixed', 'shelf', 'table']):
    JOBS['C_bolts_%02d' % (i_ + 1)] = (bolts, dict(seed=31 + i_, kind=q_))
JOBS['C_hang_01'] = (
    hang,
    dict(
        seed=41,
        items=[
            ((None, 'baoxiang'), 0.54, 1.95, 0.25),
            ((None, 'jiaoxie'), 0.54, 2.1, 0.5),
            (('cream',), 0.54, 1.8, 0.3),
        ],
    ),
)
JOBS['C_hang_02'] = (hang, dict(seed=42, items=[((None, 'lianzhu'), 0.54, 2.0, 0.35), (('moss',), 0.54, 1.75, 0.3)]))
JOBS['C_hang_03'] = (
    hang,
    dict(
        seed=43,
        items=[
            ((None, 'xiaohua'), 0.54, 1.9, 0.3),
            (('yellow',), 0.54, 2.1, 0.55),
            ((None, 'ling'), 0.54, 1.85, 0.2),
            (('blue',), 0.54, 1.7, 0.3),
        ],
    ),
)
JOBS['C_hang_04'] = (
    hang,
    dict(
        seed=44, items=[(('pink',), 0.54, 2.0, 0.4), ((None, 'yunjian'), 0.54, 1.9, 0.3), (('white',), 0.54, 2.0, 0.35)]
    ),
)
for i_, q_ in enumerate(['bar', 'rolls', 'stack', 'kilim']):
    JOBS['C_rug_%02d' % (i_ + 1)] = (rug, dict(seed=51 + i_, kind=q_))
for i_, q_ in enumerate(['tied', 'open', 'pile', 'pair', 'three']):
    JOBS['C_sack_%02d' % (i_ + 1)] = (sacks, dict(seed=61 + i_, kind=q_))
PARTS = os.path.join(ROOT, 'out/cloth_parts')


def main(only=None):
    for k, (f, v) in JOBS.items():
        if not only or any(k.startswith(o) for o in only):
            f(k, **v)


def join(names):
    """Merge the separately simulated parts into one file, unifying materials and textures with the same name"""
    for k in names:
        with bpy.data.libraries.load(f'{PARTS}/{k}.blend', link=False) as (a, b):
            b.collections = [k]
        bpy.context.scene.collection.children.link(bpy.data.collections[k])
    for B in (bpy.data.images, bpy.data.materials):
        first = {}
        for x in sorted(B, key=lambda x: x.name):
            k = os.path.basename(x.filepath) if isinstance(x, bpy.types.Image) else x.name.split('.')[0]
            if k in first:
                x.user_remap(first[k])
                B.remove(x)
            else:
                first[k] = x
                x.name = k


if __name__ == '__main__':
    import subprocess

    bpy.ops.wm.read_factory_settings(use_empty=True)
    a = sys.argv[sys.argv.index('--') + 1 :] if '--' in sys.argv else []
    if a and a[0] == 'part':  # Subprocesses: each builds a few and saves separately
        for k in a[1:]:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            _m.clear()
            f, v = JOBS[k]
            f(k, **v)
            os.makedirs(PARTS, exist_ok=True)
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=f'{PARTS}/{k}.blend', compress=True)
    elif a and a[0] == 'join':
        join(list(JOBS))
        save_kit('cloth')
    else:
        mat_tex()
        patterns()
        jiu_tex()
        ks = list(JOBS)
        n = 7
        [os.remove(os.path.join(PARTS, f)) for f in (os.listdir(PARTS) if os.path.isdir(PARTS) else [])]
        ps = [
            subprocess.Popen(
                [
                    bpy.app.binary_path,
                    '-b',
                    '--factory-startup',
                    '--python-use-system-env',
                    '--python-exit-code',
                    '1',
                    '--python',
                    os.path.abspath(__file__),
                    '--',
                    'part',
                ]
                + ks[i::n]
            )
            for i in range(n)
        ]
        assert not any(p.wait() for p in ps), 'some parts were not built'
        join(ks)
        save_kit('cloth')

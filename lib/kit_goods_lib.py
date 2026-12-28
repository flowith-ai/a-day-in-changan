"""Shared building blocks for hard shop goods: registry, parts from Poly Haven models, ceramic shapes, stacking."""

import bpy
import numpy as np
import os
import math
import kit_wares as K
from kit_wares import M, R3, sm, vnoise, lathe, tube, rope, box, blob, basket, nrm, gridf, spline

ROOT = K.ROOT
CA = K.CA
REG = []


def goods(name, trade, place, note, n):
    """Register: name=item, trade=trade, place=where it fits, note=description, n=number of variants. The decorated function f(m,i,rg) accumulates into m"""

    def d(f):
        for i in range(n):
            REG.append((f'G_{name}_{i+1:02d}', trade, place, note, f, i))
        return f

    return d


# ---------------- Model parts ----------------
_ph = {}


def ph(name, tris=None):
    """Objects of a Poly Haven model -> {object name:(V,F,UV)}, triangulated, optionally decimated; cached as npz"""
    k = (name, tris)
    if k in _ph:
        return _ph[k]
    f = f'{CA}ph_{name}_{tris}.npz'
    if not os.path.exists(f):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=f'{K.PHD}{name}/m.gltf')
        obs = [o for o in bpy.data.objects if o not in before]
        ms = [o for o in obs if o.type == 'MESH']
        tot = sum(len(o.data.polygons) for o in ms)
        out = {}
        for o in ms:
            md = o.modifiers.new('t', 'TRIANGULATE')
            if tris and tot > tris:
                md = o.modifiers.new('d', 'DECIMATE')
                md.ratio = tris / tot
            ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
            me = ev.to_mesh()
            V = np.empty(len(me.vertices) * 3, 'f')
            me.vertices.foreach_get('co', V)
            V = V.reshape(-1, 3)
            Mx = np.array(o.matrix_world)
            V = V @ Mx[:3, :3].T + Mx[:3, 3]
            F = np.empty(len(me.loops), 'i')
            me.loops.foreach_get('vertex_index', F)
            U = np.empty(len(me.loops) * 2, 'f')
            me.uv_layers[0].data.foreach_get('uv', U)
            n = o.name.replace(name, '').strip('_') or 'm'
            out[n + '|V'] = V
            out[n + '|F'] = F.reshape(-1, 3)
            out[n + '|U'] = U.reshape(-1, 3, 2)
            ev.to_mesh_clear()
        for o in obs:
            bpy.data.objects.remove(o, do_unlink=True)
        for b in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
            [b.remove(x) for x in list(b) if x.users == 0]
        np.savez_compressed(f, **out)
    d = np.load(f)
    _ph[k] = {n[:-2]: (d[n].astype(float), d[n[:-2] + '|F'], d[n[:-2] + '|U']) for n in d.files if n.endswith('|V')}
    return _ph[k]


def putph(
    m, name, tris=None, parts=None, R=None, t=(0, 0, 0), sc=1.0, tint=(1, 1, 1), center=False, var=None, rng=None
):
    q = ph(name, tris)
    R = np.eye(3) if R is None else np.asarray(R)
    A = np.concatenate([v[0] for n, v in q.items() if parts is None or n in parts])
    c = (A.min(0) + A.max(0)) / 2 if center else np.zeros(3)
    va = np.random.default_rng(len(m.P) * 13 + 5).random() if var is None else var
    for n, (V, F, U) in q.items():
        if parts is None or n in parts:
            m.add((V - c) * sc @ R.T + np.asarray(t, float), F, U, 'ph:' + name, tint, va)
    return m


def rrot(rg):
    from mathutils import Quaternion

    q = rg.normal(size=4)
    return np.array(Quaternion(q / np.linalg.norm(q)).to_matrix())


# ---------------- Piles ----------------
def heap(rs, h, rad, rg, tries=28, box_=None, floor=0.0, wall=None):
    """Stack by a dropped-ball rule: radius list rs, h(x,y)=height limit of the pile surface, rad=horizontal extent (circle) or box_=(half width x, half width y). wall(z)->inner radius of the basket wall at that height. Returns [(x,y,z,r)]"""
    P = np.zeros((0, 4))
    fl = floor if callable(floor) else (lambda x, y: np.full(np.shape(x), float(floor)))
    for r in rs:
        if box_ is not None:
            X = rg.uniform(-1, 1, (tries, 2)) * (np.array(box_) - r)
        else:
            a = rg.uniform(0, 6.283, tries)
            q = np.sqrt(rg.random(tries)) * (rad - r)
            X = np.stack([q * np.cos(a), q * np.sin(a)], 1)

        def sup(X):
            z = fl(X[:, 0], X[:, 1]) + r
            if len(P):
                d = np.hypot(X[:, None, 0] - P[None, :, 0], X[:, None, 1] - P[None, :, 1])
                s = (r + P[None, :, 3]) * 0.97
                zz = np.where(d < s, P[None, :, 2] + np.sqrt(np.maximum(s * s - d * d, 0)), -9)
                z = np.maximum(z, zz.max(1))
            return z

        z = sup(X)
        st = r * 0.5
        if wall is not None and box_ is None:
            for _ in range(4):
                L = np.hypot(*X.T)
                k = np.minimum(1, np.maximum(wall(z) - r, 0) / np.maximum(L, 1e-6))
                X = X * k[:, None]
                z = sup(X)
        for _ in range(9):  # Roll downhill
            best = X.copy()
            bz = z.copy()
            for a in np.linspace(0, 6.283, 7)[:-1] + rg.random():
                Y = X + st * np.array([np.cos(a), np.sin(a)])
                if box_ is not None:
                    Y = np.clip(Y, -(np.array(box_) - r), np.array(box_) - r)
                else:
                    L = np.hypot(*Y.T)
                    lim = (rad - r) if wall is None else np.maximum(wall(z) - r, 0.0)
                    k = np.minimum(1, lim / np.maximum(L, 1e-6))
                    Y = Y * np.reshape(k, (-1, 1))
                w = sup(Y)
                g = w < bz - 1e-5
                best[g] = Y[g]
                bz[g] = w[g]
            X, z = best, bz
            st *= 0.75
        top = np.array([h(x, y) for x, y in X]) - z - r * 0.4
        ok = top > 0
        if not ok.any():
            continue
        if wall is not None and box_ is None:
            ok &= np.hypot(*X.T) <= np.maximum(wall(z) - r * 0.93, 1e-4)
        if not ok.any():
            continue
        i = np.argmin(np.where(ok, z - 0.0 * top, 9))
        P = np.vstack([P, [X[i, 0], X[i, 1], z[i], r]])
    return P


def cone(R, H, z0, rp=1.25, fl=0.12):
    """Conical pile surface: radius R, height H, slightly rounded tip"""
    return lambda x, y: z0 + H * np.maximum(1 - (np.sqrt((np.hypot(x, y) / R) ** 2 + fl * fl) - fl * 0.6), 0)


def heap_surf(
    m, R, H, z0, mat_, tint, n=46, seed=0, amp=0.05, oval=(1, 1), fine=0.0, tint2=None, scoop=None, t=(0, 0, 0)
):
    """Surface of a powder / fine-grain heap: cone, angle of repose, small slumps and scoop hollows"""
    r = np.linspace(0, 1, n)[:, None]
    a = np.arange(n * 2) / (n * 2) * 2 * np.pi
    x = r * np.cos(a)
    y = r * np.sin(a)
    P = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
    z = 1 - (np.sqrt(r**2 + 0.014) - 0.07) / 1.0
    z = np.clip(z, 0, 1) * np.ones(len(a))
    z = (
        z.ravel()
        + amp * vnoise(P, 3.1, seed, 3) * (1 - 0.6 * r * np.ones(len(a))).ravel()
        + fine * vnoise(P, 30, seed + 1, 2)
    )
    if scoop:
        sx, sy, sr = scoop
        z -= 0.45 * np.exp(-((P[:, 0] - sx) ** 2 + (P[:, 1] - sy) ** 2) / sr**2)
    V = np.stack([P[:, 0] * R * oval[0], P[:, 1] * R * oval[1], z0 + H * z], 1) + np.asarray(t, float)
    F, i, j = gridf(n, n * 2, True)
    uv = np.stack([V[F][:, :, 0], V[F][:, :, 1]], -1)
    w = vnoise(P, 5, seed + 3, 4)[:, None]
    tc = np.asarray(tint) * (1 + 0.22 * w)
    if tint2 is not None:
        k = sm(vnoise(P, 9, seed + 7, 4), 0.0, 0.4)[:, None]
        tc = tc * (1 - k) + np.asarray(tint2) * k
    m.add(V, F, uv, mat_, tc, 0.5)
    return lambda X, Y: np.interp(
        np.hypot(X / oval[0], Y / oval[1]) / R,
        np.linspace(0, 1, n),
        z0 + H * np.clip(1 - (np.sqrt(np.linspace(0, 1, n) ** 2 + 0.014) - 0.07), 0, 1),
    )


# ---------------- Ceramic shapes ----------------
def jar(
    H, R, zs=0.62, rb=0.55, rn=0.5, hn=0.08, rl=None, th=0.012, p=0.85, q=1.0, foot=0.0, depth=0.5, lip=0.010, flare=0.0
):
    """Jar profile: H height, R max radius, zs relative height of the max diameter, rb base/max, rn neck/max, hn relative neck height, rl mouth/neck. Outside first, then inside"""
    rl = rn * 1.12 if rl is None else rl
    zf = foot
    zn = 1 - hn
    o = [(0.0, 0.0), (rb * 0.55, 0.0), (rb * 0.97, 0.0)]
    if foot:
        o += [(rb, 0.006 / H), (rb, zf * 0.8), (rb * 0.94, zf)]
    else:
        o += [(rb * 1.0, 0.010 / H)]
    for t in np.linspace(0.12, 1, 8):
        o.append((rb + (1 - rb) * math.sin(t * math.pi / 2) ** p, zf + (zs - zf) * t))
    for t in np.linspace(0.15, 1, 7):
        a = t * math.pi / 2
        o.append((rn + (1 - rn) * max(math.cos(a), 0) ** q, zs + (zn - zs) * math.sin(a)))
    P = [(a * R, b * H) for a, b in o]
    P += [
        (rn * R * (1 + flare * 0.3), H * (zn + hn * 0.45)),
        (rl * R - lip * 0.3, H - lip * 1.3),
        (rl * R + lip * 0.35, H - lip * 0.7),
        (rl * R + lip * 0.1, H - lip * 0.05),
        (rl * R - lip * 0.7, H - lip * 0.15),
        (rn * R - th, H * (zn + hn * 0.4)),
        (rn * R - th, H * zn - th * 0.2),
    ]
    O = np.array(P[2 : len(o)])
    zi = H * (foot + 0.03) + (1 - depth) * H * zs * 0.9
    for z in np.linspace(H * zn - th * 1.5, zi + th, 9):
        P.append((max(np.interp(z, O[:, 1], O[:, 0]) - th * 1.25, 0.01), z))
    P += [(P[-1][0] * 0.8, zi), (0.001, zi)]
    return P


def bowl(D, H, kind='flare', th=0.0045, foot=0.42, fh=0.007):
    """Bowls and cups: flare open with slanted wall (Xing-ware style), round curved belly, dish shallow plate. Disc foot"""
    R = D / 2
    rf = R * foot
    c = {
        'flare': [(0.30, 0.18), (0.62, 0.50), (0.86, 0.80)],
        'round': [(0.38, 0.10), (0.74, 0.36), (0.95, 0.74)],
        'dish': [(0.45, 0.12), (0.78, 0.35), (0.92, 0.68)],
    }[kind]
    P = (
        [(0, 0.002), (rf * 0.8, 0.0), (rf, 0.001), (rf, fh)]
        + [(rf + (R - rf) * a, fh + (H - fh) * b) for a, b in c]
        + [(R - 0.001, H - 0.002), (R + 0.0008, H), (R - th * 0.7, H + 0.0002)]
        + [(rf + (R - rf) * a - th * 0.9, fh + (H - fh) * b + th * 0.6) for a, b in c[::-1]]
        + [(rf * 0.7, fh + th), (0.001, fh + th * 0.9)]
    )
    return P


def glz(zl, amp=0.012, seed=0):
    """Glaze line mask: bare body below height zl"""

    def f(V, s, a):
        r = np.random.default_rng(seed)
        w = amp * (
            np.sin(a * 2 + r.uniform(0, 6)) * 0.5
            + np.sin(a * 5 + r.uniform(0, 6)) * 0.35
            + np.sin(a * 9 + r.uniform(0, 6)) * 0.2
        )
        return np.c_[np.ones((len(V), 3)), np.clip((V[:, 2] - zl - w) * 20 + 0.5, 0, 3)]

    return f


def ear(m, R, z, an, s=0.022, w=0.0055, mat_='clay', tint=(1, 1, 1), up=True):
    """Lugs on the shoulder (small loop ears), vertical"""
    t = np.linspace(-1.35, 1.35, 11)
    d = np.array([math.cos(an), math.sin(an), 0])
    C = d * R + np.array([0, 0, z])
    P = C + d[None] * (np.cos(t) * s * 0.95 - 0.004)[:, None] + np.array([0, 0, 1.0]) * (np.sin(t) * s)[:, None]
    tube(m, P, w, mat_, tint, sides=7, caps=False, flat=(1.35, 0.75))


def strap_handle(m, P, w=0.012, mat_='clay', tint=(1, 1, 1), th=0.42):
    tube(m, spline(P, 0.006), w, mat_, tint, sides=10, caps=True, flat=(1.0, th))


def on_prof(prof, z):
    """Profile radius at height z"""
    a = np.asarray(prof)
    i = int(np.argmax(a[:, 1]))
    a = a[2 : i + 1]
    return np.interp(z, a[:, 1], a[:, 0])


def wrap(
    m, prof, z0, z1, turns, r=0.007, seed=0, mat_='straw', tint=(0.62, 0.55, 0.45), off=0.7, wob=0.012, step=0.0075
):
    """Straw rope around the body: spirals up the profile, unevenly tight"""
    rg = np.random.default_rng(seed)
    n = int(turns * 40) + 1
    a = np.linspace(0, turns * 2 * np.pi, n) + rg.uniform(0, 6)
    z = np.linspace(z0, z1, n) + wob * vnoise(np.c_[a * 0.35, a * 0, a * 0], 1, seed, 3)
    R = on_prof(prof, z) + r * off
    rope(m, np.stack([R * np.cos(a), R * np.sin(a), z], 1), r, mat_, tint, strands=2, pitch=9, sides=8, step=step)


def ring(m, R, z, r=0.006, mat_='straw', tint=(0.62, 0.55, 0.45), seed=0, tail=True, turns=1.0):
    rg = np.random.default_rng(seed)
    a = np.linspace(0, turns * 2 * np.pi, int(turns * 44) + 1) + rg.uniform(0, 6)
    zz = z + np.linspace(0, (turns - 1) * r * 1.9, len(a)) + 0.002 * np.sin(a * 3)
    rope(
        m,
        np.stack([(R + r * 0.6) * np.cos(a), (R + r * 0.6) * np.sin(a), zz], 1),
        r,
        mat_,
        tint,
        strands=2,
        pitch=9,
        sides=8,
        step=0.0065,
    )
    if tail:
        d = np.array([math.cos(a[-1]), math.sin(a[-1]), 0])
        t = np.array([-d[1], d[0], 0])
        for s in (1, -1):
            L = rg.uniform(0.04, 0.09)
            rope(
                m,
                spline(
                    [
                        d * (R + r) + [0, 0, z],
                        d * (R + r * 3.2) + t * s * 0.018 + [0, 0, z - 0.004],
                        d * (R + r * 2.6) + t * s * 0.026 + [0, 0, z - L],
                    ],
                    0.01,
                ),
                r * 0.8,
                mat_,
                tint,
                strands=2,
                pitch=9,
                sides=7,
            )


def mudcap(m, rm, z, seed=0, h=0.055, tint=(1, 1, 1)):
    """Mud seal: a cake of mud over the jar mouth, hand-smoothed, cracked at the edge"""
    n = 26
    r = np.maximum(np.linspace(0, 1, n), 0.002)[:, None]
    a = np.arange(48) / 48 * 2 * np.pi
    P = np.stack([(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel(), 0 * (r * a).ravel()], 1)
    w = vnoise(P, 2.4, seed, 3).reshape(n, 48)
    q = 1 + 0.10 * vnoise(np.stack([np.cos(a), np.sin(a), 0 * a], 1), 1.6, seed + 2, 2)
    Rr = rm * 1.46
    h = h * min(1, rm / 0.075 + 0.15)
    x = np.where(r < 0.86, r / 0.86, 1.0)
    prof = np.where(r < 0.86, h * (1 - 0.32 * x**3.2), h * 0.68 * (1 - (r - 0.86) / 0.14) - 0.012)
    cr = np.abs(vnoise(P, 3.3, seed + 5, 2).reshape(n, 48))
    V = np.stack(
        [
            Rr * r * np.cos(a) * q * (1 + 0.03 * w),
            Rr * r * np.sin(a) * q * (1 + 0.03 * w),
            z + prof * (1 + 0.16 * w) - 0.006 * np.exp(-((cr / 0.03) ** 2)) * sm(r, 0.3, 0.6),
        ],
        -1,
    ).reshape(-1, 3)
    F, i, j = gridf(n, 48, True)
    m.add(
        V,
        F,
        None,
        'mud',
        np.asarray(tint) * (1 - 0.45 * np.exp(-((cr / 0.035) ** 2)) * sm(r, 0.3, 0.6)).reshape(-1, 1),
        None,
    )


def clothcap(m, rm, z, seed=0, mat_='hemp', tint=(0.8, 0.72, 0.6), sk=0.05, hang=0.045, pf=None):
    """Cloth over the jar mouth, tied at the neck. pf=jar profile: the cloth skirt spreads on the shoulder"""
    n = 34
    k = 72
    r = np.maximum(np.linspace(0, 1, n), 0.002)[:, None]
    a = np.arange(k) / k * 2 * np.pi
    rg = np.random.default_rng(seed)
    f = (
        np.sin(a * 9 + rg.uniform(0, 6))
        + 0.6 * np.sin(a * 14 + rg.uniform(0, 6))
        + 0.4 * np.sin(a * 5 + rg.uniform(0, 6))
    )
    s = r * (rm * 1.12 + hang + sk * (1 + 0.18 * np.sin(a * 2 + rg.uniform(0, 6)) + 0.12 * np.sin(a * 4 + 1)))
    top = rm * 1.13
    d = np.maximum(s - top, 0)
    nk = hang
    tuck = np.exp(-(((d - nk * 0.75) / (nk * 0.33)) ** 2))
    R_ = (
        np.minimum(s, top)
        + 0.004
        - tuck * 0.010
        + sm(d, nk * 0.8, nk + sk) * (0.020 + 0.010 * f)
        + 0.0022 * f * sm(d, 0.0, nk * 0.6)
    )
    Z = (
        z
        + 0.012 * (1 - (np.minimum(s, top) / top) ** 2) * (1 + 0.35 * r * np.sin(a * 2 + 1))
        + 0.004 * r * (1 - r) * 4 * np.sin(a * 6 + seed)
        - d * 0.93
        + sm(d, nk, nk + sk) * 0.006
    )
    if pf is not None:
        for _ in range(
            2
        ):  # The cloth skirt rests on the shoulder: radius no less than the jar body, length roughly conserved
            Rj = on_prof(pf, np.minimum(Z, z - 0.002).ravel()).reshape(Z.shape)
            ex = np.maximum(Rj + 0.006 + 0.004 * (1 + f * 0.5) * sm(d, nk * 0.9, nk + sk) - R_, 0) * (d > nk * 0.5)
            R_ = R_ + ex
            Z = Z + np.minimum(ex * 0.55, np.maximum(d - nk * 0.8, 0) * 0.7)
    V = np.stack([R_ * np.cos(a), R_ * np.sin(a), Z], -1).reshape(-1, 3)
    F, i, j = gridf(n, k, True)
    m.add(V, F, (np.stack([(s * np.cos(a)).ravel(), (s * np.sin(a)).ravel()], 1)), mat_, tint)
    rk = rm * 1.06 if pf is None else max(rm * 1.02, float(on_prof(pf, z - nk * 0.8)) + 0.003)
    ring(m, rk, z - nk * 0.8, 0.0045, 'rope', (0.8, 0.75, 0.7), seed, turns=2.0)


def straw(m, n, rad, rg, z=0.0, L=(0.08, 0.25), box_=None, tint=(1, 1, 1), r=0.0014, zj=0.012, flatten=0.12, c=(0, 0)):
    """Loose straw: thin stems, slightly bent"""
    for _ in range(n):
        if box_ is not None:
            x, y = rg.uniform(-1, 1, 2) * box_
        else:
            a = rg.uniform(0, 6.283)
            q = rad * math.sqrt(rg.random())
            x, y = q * math.cos(a), q * math.sin(a)
        l = rg.uniform(*L)
        a = rg.uniform(0, 6.283)
        d = np.array([math.cos(a), math.sin(a), rg.normal() * flatten])
        b = np.array([-d[1], d[0], rg.normal() * 0.5]) * l * rg.normal() * 0.10
        p = np.array([x + c[0], y + c[1], z + rg.random() * zj])
        tube(
            m,
            (
                np.array([p - d * l / 2, p + b, p + d * l / 2])
                if False
                else spline(
                    [
                        p - d * l / 2 + [0, 0, abs(d[2]) * l / 2],
                        p + b + [0, 0, abs(d[2]) * l / 2],
                        p + d * l / 2 + [0, 0, abs(d[2]) * l / 2],
                    ],
                    l / 5,
                )
            ),
            r * rg.uniform(0.7, 1.4),
            'straw',
            np.asarray(tint) * rg.uniform(0.7, 1.15),
            sides=4,
            caps=False,
            flat=(1.5, 0.7),
        )


def row(m, items, W, rg, y=0.0, jy=0.02, z=0.0, jr=180, gap=None):
    """A row: items=[(M,radius)], spread across width W"""
    tw = sum(2 * r for _, r in items)
    g = (W - tw) / max(len(items) - 1, 1) if gap is None else gap
    x = -(tw + g * (len(items) - 1)) / 2
    for q, r in items:
        m.join(q, R3(0, 0, rg.uniform(-jr, jr)), (x + r + rg.normal() * min(g, 0.02) * 0.2, y + rg.uniform(-jy, jy), z))
        x += 2 * r + g
    return m


# ---------------- Loose grains ----------------
def ico(sub=1):
    import bmesh

    b = bmesh.new()
    bmesh.ops.create_icosphere(b, subdivisions=sub, radius=0.5)
    V = np.array([v.co[:] for v in b.verts])
    F = np.array([[v.index for v in f.verts] for f in b.faces])
    b.free()
    return V, F


def rots(n, rg, up=None):
    """n random rotation matrices; up=amount of lean (radians), None=fully random"""
    q = rg.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    R = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        1,
    )
    if up is None:
        return R
    a = rg.uniform(0, 6.283, n)
    c, s = np.cos(a), np.sin(a)
    O = 0 * a
    I = O + 1
    Z = np.stack([np.stack([c, -s, O], -1), np.stack([s, c, O], -1), np.stack([O, O, I], -1)], 1)
    t = rg.normal(0, up, n)
    c, s = np.cos(t), np.sin(t)
    X = np.stack([np.stack([I, O, O], -1), np.stack([O, c, -s], -1), np.stack([O, s, c], -1)], 1)
    return Z @ X


def align(R, Nm):
    """Rotate local z to the normals Nm(n,3)"""
    z = nrm(Nm)
    a = np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    x = nrm(np.cross(a, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], -1) @ R


def scatter(m, bases, P, R, S, mat_, tint, rg, jit=0.15, uvs=1.0):
    """Scatter small items in bulk. bases=[(V,F),...] picked at random; P(n,3) R(n,3,3) S(n) or (n,3); tint=(3,) or (n,3)"""
    n = len(P)
    S = np.asarray(S, float)
    S = S[:, None] if S.ndim == 1 else S
    T = np.broadcast_to(np.asarray(tint, float), (n, 3)) * rg.uniform(1 - jit, 1 + jit, (n, 1))
    k = rg.integers(0, len(bases), n)
    for b, (V, F) in enumerate(bases):
        i = np.where(k == b)[0]
        if not len(i):
            continue
        W = np.einsum('nij,nvj->nvi', R[i], V[None] * S[i][:, None]) + P[i][:, None]
        nv = len(V)
        FF = (F[None] + np.arange(len(i))[:, None, None] * nv).reshape(-1, F.shape[1])
        uv = np.tile(V[F][:, :, :2], (len(i), 1, 1)) * uvs
        m.add(W.reshape(-1, 3), FF, uv, mat_, np.repeat(T[i], nv, 0), np.repeat(rg.random(len(i)), nv))


def disk(n, R, rg, z=None, edge=0.98):
    """Scatter points evenly on a disk (sunflower sequence + jitter, no clumping)"""
    k = np.arange(n) + 0.5
    r = R * edge * np.sqrt(k / n)
    a = k * 2.399963 + rg.uniform(0, 6)
    j = R * 1.1 / math.sqrt(max(n, 1))
    return np.stack([r * np.cos(a) + rg.normal(0, j * 0.35, n), r * np.sin(a) + rg.normal(0, j * 0.35, n)], 1)


def fnorm(f, X, e=0.004):
    dx = (f(X[:, 0] + e, X[:, 1]) - f(X[:, 0] - e, X[:, 1])) / (2 * e)
    dy = (f(X[:, 0], X[:, 1] + e) - f(X[:, 0], X[:, 1] - e)) / (2 * e)
    return nrm(np.stack([-dx, -dy, np.ones(len(X))], 1))


_B = {}


def base(k):
    """Shape of a small item: three or four random individuals"""
    if k in _B:
        return _B[k]
    out = []
    for s in range(4):
        if k == 'tiny':
            V, F = ico(1)
            V = V * (1 + 0.10 * vnoise(V, 3, s, 1)[:, None])
        elif k == 'bean':
            V, F = ico(1)
            V = V * [1.0, 0.72, 0.62] * (1 + 0.05 * vnoise(V, 3, s, 1)[:, None])
            V[:, 1] -= 0.10 * np.exp(-((V[:, 0] / 0.18) ** 2))
        elif k == 'seed':
            V, F = ico(1)
            V = V * [1.0, 0.40, 0.36]
            V[:, 2] += 0.06 * V[:, 0] ** 2
        elif k == 'jujube':
            V, F = ico(2)
            U = V * 2
            w = (
                1
                - 0.16 * np.abs(np.sin(6 * np.arctan2(U[:, 1], U[:, 2]) + 4 * vnoise(U, 2, s, 2))) * (1 - U[:, 0] ** 2)
                + 0.07 * vnoise(U, 4, s + 5, 2)
            )
            V = V * w[:, None] * [1.35, 0.92, 0.88]
        elif k == 'walnut':
            V, F = ico(3)
            U = V * 2
            w = (
                1
                + 0.03 * vnoise(U, 3, s, 2)
                - 0.10 * np.clip(1 - np.abs(vnoise(U * [0.55, 1, 1], 4.6, s + 3, 2)) * 5, 0, 1)
                + 0.09 * np.exp(-((U[:, 1] / 0.09) ** 2))
            )
            V = V * w[:, None] * [1.08, 0.97, 0.98]
        elif k == 'lump':
            V, F = ico(2)
            U = V * 2
            w = 1 + 0.38 * vnoise(U, 1.6, s, 3)
            V = V * w[:, None] * [1.15, 0.9, 0.8]
        elif k == 'berry':
            V, F = ico(2)
            V = V * [1, 1, 1.06]
        elif k == 'chip':
            q = np.array([[-0.5, -0.5, 0], [0.5, -0.42, 0], [0.45, 0.5, 0], [-0.42, 0.44, 0]]) * [1, 0.45 + 0.2 * s, 1]
            V = np.vstack([q + [0, 0, 0.05], q - [0, 0, 0.05]])
            V[:, 2] += 0.10 * V[:, 0] * (-1) ** s
            F = np.array(
                [[0, 1, 2], [0, 2, 3], [6, 5, 4], [7, 6, 4]]
                + [t for i in range(4) for t in ([i, i + 4, (i + 1) % 4], [(i + 1) % 4, i + 4, (i + 1) % 4 + 4])]
            )
        elif k == 'petal':  # Safflower threads, petals
            x = np.linspace(-0.5, 0.5, 5)
            w = np.array([0.03, 0.07, 0.08, 0.06, 0.02]) * (1 + 0.3 * s)
            z = 0.10 * np.sin(x * 4 + s) + 0.06 * s * x
            V = np.concatenate([np.c_[x, w, z], np.c_[x, -w, z + 0.02]])
            F = np.array([t for i in range(4) for t in ([i, i + 5, i + 1], [i + 1, i + 5, i + 6])])
        elif k == 'rod':  # Long pepper, short sticks
            q = M()
            P = [[-0.5, 0, 0], [-0.25, 0.02 * s, 0.02], [0, 0.03 * s, 0.0], [0.25, 0.01 * s, -0.01], [0.5, 0, 0.01]]
            tube(q, P, [0.05, 0.10, 0.115, 0.10, 0.04], 'grain', sides=8, caps=False)
            V, F = q.tri_soup()
            V = V * (1 + 0.06 * vnoise(V, 18, s, 2)[:, None])
        elif k == 'curl':  # Cinnamon quills: rolled thin sheets
            a = np.linspace(0, 4.6 + 0.5 * s, 14)
            r = 0.10 + 0.012 * a
            x = np.linspace(-0.5, 0.5, 5)
            X, A = np.meshgrid(x, a, indexing='ij')
            Rr = 0.10 + 0.012 * A + 0.01 * np.sin(X * 5 + s)
            V = np.stack([X + 0.02 * np.sin(A * 3), Rr * np.cos(A), Rr * np.sin(A)], -1).reshape(-1, 3)
            F, _, _ = gridf(5, 14)
            W = V.copy()
            W[:, 1:] *= 0.86
            n = len(V)
            F = np.vstack([F, F[:, ::-1] + n])
            V = np.vstack([V, W])
            F = np.vstack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        elif k == 'garlic':
            V, F = ico(4)
            U = V * 2
            a = np.arctan2(U[:, 1], U[:, 0])
            w = (
                1.04
                - 0.17 * (1 - np.abs(np.sin(a * (3 + s * 0.5) + s)) ** 0.55) * np.maximum(1 - U[:, 2] ** 2, 0) ** 0.5
                + 0.02 * np.sin(a * 31)
            )
            V = V * np.c_[w, w, np.ones(len(w)) * 0.82]
            t = np.clip(U[:, 2] - 0.72, 0, 1)
            V[:, :2] *= (1 - t * 1.8)[:, None]
            V[:, 2] += t * 1.1 * 0.5
        out.append((V, F))
    _B[k] = out
    return out


# ---------------- Open sacks, baskets, trays ----------------
def sack(m, H, R, mat_, tint, rg, roll=0.075, n=208, sq=0.10, oval=1.0):
    """Open grain sack: rim rolled outward, grain bulging the body, folds running down from the rim, creased at the base. Returns inner radius of the mouth and rim height"""
    s = int(rg.integers(1e6))
    g = np.random.default_rng(s)
    a = np.arange(n) / n * 2 * np.pi
    ph = g.uniform(0, 6.28, 12)
    circ = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    lean = g.normal(0, 0.022, 2)
    fold = lambda q, sd: (1 - np.abs(vnoise(circ * q + [0, 0, sd], 1, s + sd, 2)) * 3.2)  # Sharp-ridged folds
    f1 = np.clip(fold(5.2, 1), -0.6, 1)
    f2 = np.clip(fold(9.5, 2), -0.6, 1)
    f3 = np.clip(fold(7.0, 3), -0.6, 1)
    lump = lambda z: np.stack([vnoise(np.c_[circ * 2.1, np.full(n, zz * 4.2)], 1, s + 5, 2) for zz in z])
    rh = 1 + 0.32 * vnoise(circ * 1.7, 1, s + 6, 2)
    hz = 0.020 * vnoise(circ * 1.3, 1, s + 7, 2) + 0.008 * vnoise(circ * 4, 1, s + 8, 2)

    def surf(prof, kind, res=0.0075):
        P = spline(np.c_[np.asarray(prof, float), np.zeros(len(prof))], res)[:, :2]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        z0 = P[:, 1]
        r = P[:, 0][:, None] * (1 + sq * 0.5 * np.cos(a * 4 + ph[3]) + 0.045 * np.sin(a * 2 + ph[4]))
        t = (z0 / H)[:, None]
        if kind == 'body':
            r = r + R * (
                0.075 * lump(z0) * sm(t, 0.02, 0.25)
                + 0.050 * f1 * sm(t, 0.45, 0.95)
                + 0.022 * f2 * sm(t, 0.70, 0.97)
                + 0.040 * f3 * (1 - sm(t, 0.03, 0.22)) * sm(t, 0, 0.03)
            )
            z = z0[:, None] + hz * sm(t, 0.4, 1)
        else:  # Turned-down rim: fold length varies around it, slumped in places
            u = (d / d[-1])[:, None]
            r = r + R * (
                0.075 * lump(np.full(len(z0), H)) + 0.050 * f1 + 0.030 * f2 * np.sin(np.pi * np.clip(u * 1.1, 0, 1))
            )
            z = H + hz + (z0[:, None] - H) * np.where(z0[:, None] < H, rh, 1.0) + 0.006 * f2 * np.sin(np.pi * u)
        x, y = r * np.cos(a), r * np.sin(a) * oval
        V = np.stack([x + lean[0] * z / H * 2, y + lean[1] * z / H * 2, z], -1)
        Q = V.reshape(-1, 3)
        Q = (
            Q
            + np.c_[vnoise(Q * [1, 1, 1.8], 10, s + 11, 2), vnoise(Q * [1, 1, 1.8], 10, s + 12, 2), 0 * Q[:, 0]]
            * 0.0045
            * sm(Q[:, 2], 0.0, 0.04)[:, None]
        )
        Wq = Q + np.stack([vnoise(Q, 6, s + 20 + k_, 2) for k_ in range(3)], 1) * 0.05
        cr = (
            np.clip(1 - np.abs(vnoise(Wq * [1, 1, 0.75], 8.5, s + 13, 2)) * 4.2, 0, 1) ** 1.5
            + 0.55 * np.clip(1 - np.abs(vnoise(Wq * [1, 1, 1.3], 17, s + 14, 2)) * 4, 0, 1) ** 1.5
        )
        am = (
            (0.30 + 0.70 * np.clip(vnoise(Q, 3.2, s + 15, 2) * 2 + 0.5, 0, 1))
            * sm(Q[:, 2], 0.0, 0.03)
            * (1.15 if kind == 'body' else 0.6)
        )
        rd = np.c_[nrm(Q[:, :2]), 0 * Q[:, :1]]
        Q = Q + rd * (0.0065 * cr * am)[:, None]
        F, i, j = gridf(len(P), n, True)
        c = 2 * np.pi * R
        uv = np.stack(
            [
                np.stack([j / n * c, d[i]], -1),
                np.stack([(j + 1) / n * c, d[i]], -1),
                np.stack([(j + 1) / n * c, d[i + 1]], -1),
                np.stack([j / n * c, d[i + 1]], -1),
            ],
            1,
        )
        dk = (
            (1 - 0.42 * np.exp(-Q[:, 2] / 0.045))
            * (1 - 0.38 * np.clip(vnoise(Q, 3.4, s + 4, 4) * 1.6, 0, 1))
            * (1 - 0.16 * np.clip(-np.tile(f1, len(P)), 0, 1) * sm(Q[:, 2] / H, 0.5, 0.9))
            * (0.93 + 0.20 * np.clip(cr * am, 0, 1))
        )
        m.add(Q, F, uv, mat_, np.asarray(tint) * dk[:, None], 0.5)

    surf(
        [
            (0, 0.004),
            (R * 0.7, 0.003),
            (R * 0.95, 0.008),
            (R * 1.05, 0.030),
            (R * 1.09, H * 0.20),
            (R * 1.09, H * 0.38),
            (R * 1.04, H * 0.62),
            (R * 0.985, H * 0.82),
            (R * 0.965, H * 0.97),
        ],
        'body',
    )
    surf(
        [
            (R * 0.985, H - roll * 0.92),
            (R * 1.030, H - roll * 1.04),
            (R * 1.068, H - roll * 0.92),
            (R * 1.078, H - roll * 0.50),
            (R * 1.060, H - 0.010),
            (R * 1.015, H + 0.007),
            (R * 0.965, H + 0.001),
            (R * 0.935, H - roll * 0.5),
            (R * 0.925, H - roll * 1.5),
        ],
        'roll',
    )
    rr = R * 0.925 * (1 + sq * 0.5 * np.cos(a * 4 + ph[3]) + 0.045 * np.sin(a * 2 + ph[4])) + R * (
        0.075 * lump(np.full(1, H))[0] + 0.050 * f1
    )
    m.rim = (rr, lean * 2)
    return R * 0.92, H


def grainfill(m, kind, R, z0, H, rg, t=(0, 0, 0), oval=1.0, scoop=True, dens=1.0, rim=None):
    """A heaped pile of something in a sack or tray. For kind see STUFF"""
    q = M()
    mat_, tint, tint2, b, sz, n, fine = STUFF[kind]
    s = int(rg.integers(1e6))
    sc = (rg.uniform(-0.4, 0.4), rg.uniform(-0.7, -0.3), 0.22) if scoop and rg.random() < 0.6 else None
    N = 46
    heap_surf(
        q,
        R,
        H,
        z0,
        'millet' if kind in ('millet', 'sesame') else mat_,
        np.asarray(tint) * (0.55 if b else 1),
        N,
        s,
        0.07,
        (1, oval),
        fine,
        None if tint2 is None else np.asarray(tint2) * (0.55 if b else 1),
        sc,
    )
    V = q.P[-1][0]
    k = N * 2
    Zg = V[:, 2].reshape(N, k)

    def f(X, Y):
        r = np.clip(np.hypot(X, Y / oval) / R, 0, 1) * (N - 1)
        a = (np.arctan2(Y / oval, X) % (2 * np.pi)) / (2 * np.pi) * k
        i = np.minimum(r.astype(int), N - 2)
        j = a.astype(int) % k
        u = r - i
        v = a - a.astype(int)
        return (Zg[i, j] * (1 - v) + Zg[i, (j + 1) % k] * v) * (1 - u) + (
            Zg[i + 1, j] * (1 - v) + Zg[i + 1, (j + 1) % k] * v
        ) * u

    if b:
        l = sz if np.isscalar(sz) else sz[0]
        A = math.pi * R * R * oval * math.sqrt(1 + (H / R) ** 2)
        cn = int(min(n, A / (l * l * (0.62 if b in ('tiny', 'bean', 'berry', 'walnut') else 0.30))) * dens)
        X = disk(cn, R, rg)
        X[:, 1] *= oval
        Nn = fnorm(f, X)
        rr = rots(cn, rg) if b in ('tiny', 'berry', 'walnut', 'lump') else align(rots(cn, rg, 0.35), Nn)
        S = l * rg.uniform(0.78, 1.18, cn)
        T = np.asarray(tint) * np.ones((cn, 3))
        if tint2 is not None:
            w = rg.random((cn, 1)) < 0.35
            T = np.where(w, np.asarray(tint2), T)
        up = 0.22 if b in ('tiny', 'bean', 'berry', 'walnut', 'jujube', 'lump', 'garlic') else 0.12
        P = np.c_[X, f(X[:, 0], X[:, 1])] + Nn * (l * up * rg.uniform(0.4, 1.3, (cn, 1)))
        scatter(q, base(b), P, rr, S, mat_, T, rg, 0.22)
    if rim is not None:  # Follow the actual shape of the mouth (not round, with folds) so nothing pokes through
        rr, ln = rim
        k = len(rr)
        for p in q.P:
            V = p[0]
            a = (np.arctan2(V[:, 1] / oval, V[:, 0]) % (2 * np.pi)) / (2 * np.pi) * k
            i = a.astype(int) % k
            u = a - np.floor(a)
            V[:, :2] *= ((rr[i] * (1 - u) + rr[(i + 1) % k] * u) * 0.975 / R)[:, None]
            V[:, :2] += ln
    m.join(q, None, t)
    return f


# name: material, main color, secondary color, grain shape, size, max count, fine noise
STUFF = dict(
    pepper=('grain', (0.045, 0.030, 0.022), (0.090, 0.060, 0.040), 'tiny', 0.0056, 5200, 0),
    turmeric=('paste', (0.41, 0.225, 0.048), (0.34, 0.17, 0.032), None, 0, 0, 0.02),
    safflower=('grain', (0.42, 0.075, 0.020), (0.55, 0.20, 0.035), 'petal', 0.017, 4200, 0.05),
    cumin=('grain', (0.22, 0.165, 0.075), (0.30, 0.24, 0.12), 'seed', 0.0085, 5000, 0),
    cinnamon=('grain', (0.20, 0.095, 0.045), (0.27, 0.14, 0.07), 'curl', 0.070, 160, 0),
    sichuan=('grain', (0.19, 0.045, 0.026), (0.12, 0.050, 0.030), 'tiny', 0.0058, 4600, 0),
    longpepper=('grain', (0.095, 0.062, 0.044), (0.13, 0.09, 0.06), 'rod', 0.034, 520, 0),
    clove=('grain', (0.085, 0.042, 0.024), (0.12, 0.06, 0.03), 'rod', 0.015, 2200, 0),
    frankincense=('fruit', (0.62, 0.48, 0.25), (0.52, 0.36, 0.15), 'lump', 0.017, 900, 0),
    myrrh=('fruit', (0.17, 0.065, 0.028), (0.26, 0.12, 0.045), 'lump', 0.019, 750, 0),
    sandal=('grain', (0.38, 0.24, 0.13), (0.30, 0.17, 0.085), 'chip', 0.040, 520, 0),
    sappan=('grain', (0.33, 0.10, 0.05), (0.26, 0.08, 0.04), 'chip', 0.036, 600, 0),
    lotus=('grain', (0.50, 0.41, 0.27), (0.42, 0.32, 0.19), 'bean', 0.0125, 1500, 0),
    nutmeg=('grain', (0.25, 0.17, 0.105), (0.18, 0.115, 0.07), 'lump', 0.023, 600, 0),
    salt=('fruit', (0.56, 0.53, 0.48), (0.48, 0.44, 0.39), 'lump', 0.020, 800, 0),
    soy=('grain', (0.50, 0.36, 0.155), (0.44, 0.30, 0.12), 'bean', 0.0085, 2600, 0),
    blackbean=('grain', (0.022, 0.018, 0.018), (0.034, 0.024, 0.022), 'bean', 0.0095, 2200, 0),
    redbean=('grain', (0.20, 0.035, 0.022), (0.15, 0.030, 0.022), 'bean', 0.0080, 2800, 0),
    mung=('grain', (0.115, 0.135, 0.040), (0.15, 0.16, 0.06), 'bean', 0.0060, 4200, 0),
    wheat=('grain', (0.42, 0.28, 0.125), (0.34, 0.21, 0.09), 'seed', 0.0078, 5200, 0),
    millet=('millet', (0.55, 0.39, 0.13), (0.48, 0.32, 0.10), None, 0, 0, 0.004),
    sesame=('millet', (0.50, 0.43, 0.31), (0.42, 0.35, 0.24), None, 0, 0, 0.004),
    rice=('grain', (0.60, 0.55, 0.45), (0.54, 0.48, 0.38), 'seed', 0.0070, 5600, 0),
    jujube=('fruit', (0.088, 0.0175, 0.0105), (0.055, 0.013, 0.009), 'jujube', 0.024, 520, 0),
    walnut=('grain', (0.27, 0.175, 0.085), (0.19, 0.115, 0.055), 'walnut', 0.036, 240, 0),
    raisin=('fruit', (0.085, 0.035, 0.030), (0.15, 0.12, 0.045), 'jujube', 0.0125, 1900, 0),
    driedginger=('grain', (0.44, 0.35, 0.225), (0.36, 0.27, 0.16), 'lump', 0.034, 320, 0),
    fungus=('grain', (0.050, 0.034, 0.026), (0.09, 0.062, 0.045), 'chip', 0.040, 520, 0),
)


def poluo(m, R, h, rg, ns=40, oval=(1, 1), tint=(0.95, 0.9, 0.82), wr=0.0036, pitch=0.0095):
    """Shallow round basket / tray. Returns (inner radius function, bottom height, rim height)"""
    basket(
        m,
        [(R * 0.74, 0.004), (R * 0.88, h * 0.22), (R * 0.97, h * 0.62), (R, h)],
        ns,
        pitch,
        wr,
        'wicker',
        tint,
        oval,
        int(rg.integers(1e6)),
        stake=0.0032,
        rimr=0.0085,
        sag=0.012,
    )
    a = np.arange(48) / 48 * 2 * np.pi
    r = np.linspace(0, 1, 8)[:, None]
    V = np.stack(
        [
            (R * 0.76 * r * np.cos(a) * oval[0]).ravel(),
            (R * 0.76 * r * np.sin(a) * oval[1]).ravel(),
            np.full(8 * 48, 0.0045),
        ],
        1,
    )
    F, _, _ = gridf(8, 48, True)
    m.add(V, F[:, ::-1] if False else F, V[:, :2], 'wickerweave', np.asarray(tint) * 0.8)
    return (
        (lambda z: np.interp(z, [0, h * 0.22, h * 0.62, h, h * 3], np.array([0.72, 0.85, 0.94, 0.97, 0.99]) * R)),
        0.008,
        h,
    )

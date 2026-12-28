"""Fur: every strand is grown directly in numpy and written out as Blender hair curves. Length, lay and color come from the zoning function; clumping, curl and molt patches are all here."""

import bpy
import numpy as np
from mathutils import kdtree, Vector, noise as mnoise
from mathutils.bvhtree import BVHTree


def vnoise(P, scale, seed=0, oct=3):
    """Value noise -1..1 (vectorized)"""
    P = np.asarray(P, float) * scale + seed * 17.31
    out = np.zeros(len(P))
    amp = 1
    tot = 0
    for o in range(oct):
        i = np.floor(P).astype(np.int64)
        f = P - i
        u = f * f * (3 - 2 * f)
        acc = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    h = (
                        (i[:, 0] + dx) * 374761393
                        + (i[:, 1] + dy) * 668265263
                        + (i[:, 2] + dz) * 2147483647
                        + o * 1013
                        + seed * 7919
                    )
                    h = (h ^ (h >> 13)) * 1274126177
                    h = (h ^ (h >> 16)) & 0xFFFFFF
                    acc = acc + (h / 0xFFFFFF * 2 - 1) * (u[:, 0] if dx else 1 - u[:, 0]) * (
                        u[:, 1] if dy else 1 - u[:, 1]
                    ) * (u[:, 2] if dz else 1 - u[:, 2])
        out += acc * amp
        tot += amp
        amp *= 0.5
        P = P * 2.03 + 5.1
    return out / tot


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def sample(V, F, dens, rng):
    """dens: strands per square meter (vertex field)"""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    w = ar * dens[F].mean(1)
    n = rng.poisson(w)
    f = np.repeat(np.arange(len(F)), n)
    u, v = rng.random(len(f)), rng.random(len(f))
    s = u + v > 1
    u[s], v[s] = 1 - u[s], 1 - v[s]
    return f, np.stack([1 - u - v, u, v], 1)


def make(name, V, F, N, fld, rng, mat, K=5, cover=None, cover_d=0.07, clump=0.02, seed=0, widen=1.0, above=None):
    """fld: dict of vertex fields dens(strands/m²) len(m) lift(0 flat on skin, 1 upright) flow(n,3) droop(gravity bend) wav(curl amplitude/length) cl(clumping 0-1) col(n,3) tip(n,3) rad(m)"""
    f, bc = sample(V, F, fld['dens'], rng)
    I = F[f]
    g = lambda a: (a[I] * bc.reshape(len(bc), 3, *[1] * (a.ndim - 1))).sum(1)
    P = g(V)
    Nn = nrm(g(N))
    L = g(fld['len'])
    if cover is not None:
        keep = np.ones(len(P), bool)
        for i in range(len(P)):
            h = cover.ray_cast(Vector(P[i] - Nn[i] * 0.02), Vector(Nn[i]), cover_d + 0.02)
            if h[0] is not None:
                keep[i] = False
        I, bc, P, Nn, L = I[keep], bc[keep], P[keep], Nn[keep], L[keep]
    n = len(P)
    L = L * rng.uniform(0.62, 1.18, n)
    lift = np.clip(g(fld['lift']) + rng.normal(0, 0.10, n), 0.03, 1.1)
    fl = g(fld['flow'])
    fl = nrm(fl - (fl * Nn).sum(1)[:, None] * Nn)
    dro, wav, cl, rad = g(fld['droop']), g(fld['wav']), g(fld['cl']), g(fld['rad'])
    # A little low-frequency disorder in the lay
    B = np.cross(Nn, fl)
    an = vnoise(P, 9, seed + 3, 2) * 0.7 + rng.normal(0, 0.16, n)
    fl = fl * np.cos(an)[:, None] + B * np.sin(an)[:, None]
    d = nrm(fl * np.sqrt(np.maximum(1 - np.minimum(lift, 1) ** 2, 0))[:, None] + Nn * lift[:, None])
    G = np.array([0, 0, -1.0])
    pts = np.empty((n, K, 3))
    pts[:, 0] = P - Nn * 0.002
    st = (L / (K - 1))[:, None]
    b2 = np.cross(d, Nn)
    b2 = nrm(b2 + 1e-6)
    ph = rng.uniform(0, 6.28, n)
    for k in range(1, K):
        t = k / (K - 1)
        d = nrm(d + (G * dro[:, None] + fl * 0.25 * (lift > 0.35)[:, None]) * (1.0 / (K - 1)) * 2.2)
        pts[:, k] = pts[:, k - 1] + d * st
    # Clumping: each strand finds its nearest clump strand and pulls its tip toward that strand's tip
    if clump and cl.max() > 0:
        area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2
        cs = g(fld['csz']) if 'csz' in fld else np.full(n, clump)
        nc = max(8, min(n // 4, int(area * n / max(n, 1) / clump**2)))
        c = rng.choice(n, min(nc, n), replace=False)
        kd = kdtree.KDTree(len(c))
        [kd.insert(P[j], int(j)) for j in c]
        kd.balance()
        own = np.array([kd.find(p)[1] for p in P])
        rat = np.minimum(L[own] / L, 1.6)
        cw = pts[own] - P[own][:, None]
        cw = cw * np.clip(L / np.maximum(L[own], 1e-5), 0.4, 1.5)[:, None, None] + P[own][:, None]
        a = wav * L * 0.5
        ph2 = ph[own]
        for k in range(1, K):
            t = k / (K - 1)
            w = (cl * t**0.8)[:, None]
            pts[:, k] = pts[:, k] * (1 - w) + cw[:, k] * w
            s = np.sin(ph2 + t * 6.0) * a * t
            c_ = np.cos(ph2 * 1.7 + t * 5.0) * a * t
            pts[:, k] += B * s[:, None] + Nn * c_[:, None] * 0.6
    cb = np.ones(n)
    if clump and cl.max() > 0:
        q = rng.normal(0, 1, n)
        cb = 1 + np.clip(q[own], -1.8, 1.8) * 0.20 * np.clip(cl * 1.3, 0, 1)
    pts[:, 1:] += rng.normal(0, 0.035, (n, K - 1, 3)) * (L[:, None] * np.linspace(0.3, 1, K - 1))[:, :, None]
    if (
        above
    ):  # Short close coat: strands must not sink into the skin (height measured from the tangent plane at the root)
        h = ((pts - P[:, None]) * Nn[:, None]).sum(2)
        lo = np.linspace(0, 1, K) ** 0.7 * (above * rng.uniform(0.35, 1.4, n))[:, None] - np.where(
            np.arange(K) == 0, 0.002, 0
        )
        pts += Nn[:, None] * np.maximum(lo - h, 0)[:, :, None]
    # Don't poke into the ground
    pts[:, :, 2] = np.maximum(pts[:, :, 2], 0.003 + rng.random((n, 1)) * 0.01)
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([K] * n)
    cu.points.foreach_set('position', pts.astype('f').ravel())
    r = (rad * rng.uniform(0.7, 1.25, n) * widen)[:, None] * np.array(
        [1 - 0.82 * (k / (K - 1)) ** 1.6 for k in range(K)]
    )[None]
    at = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT')
    at.data.foreach_set('value', r.astype('f').ravel())
    col = g(fld['col'])
    tip = g(fld['tip'])
    br = (np.clip(1 + rng.normal(0, 0.16, n) + vnoise(P, 28, seed + 9, 2) * 0.18, 0.5, 1.6) * cb)[:, None]
    gr = rng.random(n) < 0.05
    col = np.where(gr[:, None], col * 1.6 + 0.006, col)
    for nm, c in (('hroot', col * br), ('htip', tip * br)):
        a = cu.attributes.new(nm, 'FLOAT_COLOR', 'CURVE')
        a.data.foreach_set('color', np.concatenate([np.clip(c, 0.003, 0.95), np.ones((n, 1))], 1).astype('f').ravel())
    cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu)
    return o, n


def fur_mat(name='M_fur', rough=0.5, coat=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    out = N('ShaderNodeOutputMaterial')
    h = N('ShaderNodeBsdfHairPrincipled')
    try:
        h.model = 'CHIANG'
    except Exception:
        pass
    h.parametrization = 'COLOR'
    h.inputs['Roughness'].default_value = rough
    h.inputs['Radial Roughness'].default_value = 0.62
    h.inputs['Random Roughness'].default_value = 0.2 if 'Random Roughness' in h.inputs else 0
    a = N('ShaderNodeAttribute')
    a.attribute_name = 'hroot'
    b = N('ShaderNodeAttribute')
    b.attribute_name = 'htip'
    hi = N('ShaderNodeHairInfo')
    mx = N('ShaderNodeMix')
    mx.data_type = 'RGBA'
    ra = N('ShaderNodeMapRange')
    ra.inputs[1].default_value = 0.15
    ra.inputs[2].default_value = 0.95
    L = nt.links.new
    L(hi.outputs['Intercept'], ra.inputs[0])
    L(ra.outputs[0], mx.inputs[0])
    L(a.outputs['Color'], mx.inputs[6])
    L(b.outputs['Color'], mx.inputs[7])
    oi = N('ShaderNodeObjectInfo')
    hv = N('ShaderNodeHueSaturation')
    mr = N('ShaderNodeMapRange')
    mr.inputs[3].default_value = 0.78
    mr.inputs[4].default_value = 1.26
    L(oi.outputs['Random'], mr.inputs[0])
    L(mr.outputs[0], hv.inputs['Value'])
    ms = N('ShaderNodeMapRange')
    ms.inputs[3].default_value = 1.04
    ms.inputs[4].default_value = 0.80
    L(oi.outputs['Random'], ms.inputs[0])
    L(ms.outputs[0], hv.inputs['Saturation'])
    L(mx.outputs[2], hv.inputs['Color'])
    L(hv.outputs[0], h.inputs['Color'])
    L(h.outputs[0], out.inputs[0])
    return m


def merge(name, objs):
    """Merge several fur batches into one curves object (so the Object Info random value matches across one animal)"""
    ds = [o.data for o in objs]
    sz = []
    A = {k: [] for k in ('position', 'radius', 'hroot', 'htip')}
    for d in ds:
        n = len(d.curves)
        q = np.empty(n, 'i')
        d.curves.foreach_get('points_length', q)
        sz.append(q)
        m = len(d.points)
        for k, f, c in (('position', 'vector', 3), ('radius', 'value', 1), ('hroot', 'color', 4), ('htip', 'color', 4)):
            a = np.empty((n if k[0] == 'h' else m) * c, 'f')
            d.attributes[k].data.foreach_get(f, a)
            A[k].append(a)
    sz = np.concatenate(sz)
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves(sz.tolist())
    for k, f in (('position', 'vector'), ('radius', 'value'), ('hroot', 'color'), ('htip', 'color')):
        a = cu.attributes.get(k) or cu.attributes.new(
            k, 'FLOAT' if k == 'radius' else 'FLOAT_COLOR', 'POINT' if k == 'radius' else 'CURVE'
        )
        a.data.foreach_set(f, np.concatenate(A[k]))
    cu.materials.append(ds[0].materials[0])
    for o in objs:
        d = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.hair_curves.remove(d)
    return bpy.data.objects.new(name, cu), len(sz)

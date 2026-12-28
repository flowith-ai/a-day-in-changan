"""Fix interpenetration: tuck hair into hats; make the shawl follow the clothes without breaking into the skirt; lift patches and collar trim onto the cloth; give squatting and sitting people an underlayer so no black holes show; then measure whether props stab into the body. Used in ppl_anim.bake."""

import bpy
import numpy as np
import scipy.sparse as S
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import ppl_cloth as K

HAT = ('斗笠', '毡帽', '胡帽', '幞头', '头巾')


def tri(o):
    o.data.calc_loop_triangles()
    t = np.empty(len(o.data.loop_triangles) * 3, np.int32)
    o.data.loop_triangles.foreach_get('vertices', t)
    return t.reshape(-1, 3)


def graph(o):
    n = len(o.data.vertices)
    e = np.empty(len(o.data.edges) * 2, np.int32)
    o.data.edges.foreach_get('vertices', e)
    e = e.reshape(-1, 2)
    A = S.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
    A = A + A.T
    return S.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def bvh(V, T):
    return BVHTree.FromPolygons(V.tolist(), T.tolist())


def hair_in_hat(D, c, co, gap=0.004):
    """Looking out from the center of the head, any hair hit after the hat is pressed inside the hat"""
    H = [o for o in D.objects if o.type == 'MESH' and any(h in o.name for h in HAT)]
    if not H:
        return
    B = [bvh(co(o), tri(o)) for o in H]
    n = 0

    def clamp(X):
        k = 0
        for i, x in enumerate(X):
            d = x - c
            r = np.linalg.norm(d)
            if r < 1e-4:
                continue
            d = d / r
            h = min(
                (q[3] for q in (b.ray_cast(Vector(c), Vector(d), r + gap + 0.03) for b in B) if q[0] is not None),
                default=9.0,
            )
            if r > h - gap:
                X[i] = c + d * max(h - gap, 0.02)
                k += 1
        return X, k

    for o in D.objects:
        nm = o.name.split('_', 2)[-1]
        if o.type == 'CURVES' and not nm.startswith('须'):
            a = o.data.attributes['position'].data
            X = np.empty(len(a) * 3)
            a.foreach_get('vector', X)
            M = np.array(o.matrix_world)
            X, k = clamp(X.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
            a.foreach_set('vector', ((X - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T).astype('f').ravel())
            n += k
        elif o.type == 'MESH' and nm.startswith(('发', '簪')):
            M = np.array(o.matrix_world)
            X, k = clamp(co(o))
            o.data.vertices.foreach_set('co', ((X - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T).ravel())
            o.data.update()
            n += k
    print('  hair points pulled inside the hat', n, flush=True)


def band_over(D, c, co, H, gap=0.0025):
    """The wraps tied around head cloths and futou: wherever the covering cloth and liner underneath poke outside a band, press them back inside it so no ragged teeth show at the edges. Several layers share one mesh, handled per connected piece"""
    from scipy.sparse.csgraph import connected_components as cc

    for o in D.objects:
        if o.type != 'MESH' or not o.name.split('_', 2)[-1].startswith('幞头'):
            continue
        X = co(o)
        T = tri(o)
        G = graph(o)
        k, l = cc(G, directed=False)
        L = (X - c) @ np.linalg.qr(np.asarray(H)[:3, :3])[0]
        N = np.bincount(l)
        E = np.array([np.ptp(L[l == i], axis=0) if N[i] > 30 else np.zeros(3) for i in range(k)])
        W = [i for i in range(k) if min(E[i, 0], E[i, 1]) > 0.10 and E[i, 2] < 0.075]
        U = [i for i in range(k) if i not in W and min(E[i, 0], E[i, 1]) > 0.10]
        if not W or not U:
            print(
                '  could not separate the band',
                o.name,
                [(int(N[i]), E[i].round(3).tolist()) for i in np.where(N > 30)[0]],
                flush=True,
            )
            continue
        B = bvh(X, T[np.isin(l[T[:, 0]], W)])
        d = X - c
        r = np.linalg.norm(d, axis=1)
        d /= np.maximum(r, 1e-6)[:, None]
        a = np.zeros(len(X))
        u = np.isin(l, U)
        for i in np.where(u)[0]:
            q = B.ray_cast(Vector(c), Vector(d[i]), 0.3)
            if q[0] is not None and r[i] > q[3] - gap:
                a[i] = r[i] - q[3] + gap
        f = a.copy()
        for _ in range(3):
            f = np.maximum(a, G @ f)  # Neighboring points ease in too, leaving no step
        M = np.array(o.matrix_world)
        X = X - d * (np.minimum(f, 0.014) * u)[:, None]
        o.data.vertices.foreach_set('co', ((X - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T).ravel())
        o.data.update()
        print(
            '  cloth points pulled under the band',
            int((a > 0).sum()),
            'deepest %.1f mm' % (a.max() * 1000),
            'band',
            len(W),
            'base cloth',
            len(U),
            flush=True,
        )


def over(Y, G, V, T, gap=0.0035, cap=0.02, it=3):
    """Patches on the garment: lift the points sunk into it, smoothing the lift across the patch"""
    b = bvh(V, T)
    N = K.vnormals(V, T)
    Y = Y.copy()
    for _ in range(it):
        a = np.zeros(len(Y))
        nn = np.zeros_like(Y)
        for i, x in enumerate(Y):
            q, n, t, d = b.find_nearest(Vector(x), cap)
            if q is None:
                continue
            f = T[t]
            u = np.clip(np.array(K._cp(np.array(q), *V[f])), 0, 1)
            n = u @ N[f]
            n /= max(np.linalg.norm(n), 1e-9)
            nn[i] = n
            e = x - np.array(q)
            h = e @ n
            if h < gap and np.linalg.norm(e - h * n) < 0.004 + 0.35 * abs(h):
                a[i] = gap - h
        if a.max() < 4e-4:
            break
        s = a.copy()
        for _ in range(3):
            s = np.maximum(a, G @ s)
        nn = 0.4 * nn + 0.6 * (G @ nn)
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        Y += nn * s[:, None]
    return Y


class Drape:
    """Shawl: move slowly as a whole with the clothes underneath (displacement heavily smoothed over the cloth), then push it outside the skirt and garments"""

    def __init__(s, o, X, Vo, To):
        s.X = X
        s.G = graph(o)
        s.T = To
        b = bvh(Vo, To)
        s.I = np.zeros((len(X), 3), int)
        s.u = np.zeros((len(X), 3))
        s.V0 = Vo
        s.nb = None
        for i, x in enumerate(X):
            q, _, t, d = b.find_nearest(Vector(x))
            f = To[t]
            u = np.clip(np.array(K._cp(np.array(q), *Vo[f])), 0, 1)
            s.I[i] = f
            s.u[i] = u / u.sum()

    def sm(s, D, n):
        for _ in range(n):
            D = 0.4 * D + 0.6 * (s.G @ D)
        return D

    def push(s, Y, B, ax, zt, g):
        """First compute the push per point, then move points within a hand span (including the other layer lying on them) together: pushing each separately flattens the layers into one and shreds the edges"""
        A = np.zeros((len(Y), 3))
        for i, x in enumerate(Y):
            if x[2] < zt:  # Hanging parts: move horizontally outside the skirt surface
                d = np.r_[x[:2] - ax, 0]
                d /= np.linalg.norm(d)
                h = B.ray_cast(Vector(x + d * 0.15), Vector(-d), 0.30)
                if h[0] is not None:
                    k = (np.array(h[0]) - x) @ d + g
                    A[i] = d * max(k, 0)
            else:
                q, n, t, _ = B.find_nearest(Vector(x), 0.06)
                if q is not None:
                    n = np.array(n)
                    A[i] = n * max(g - (x - np.array(q)) @ n, 0)
        if s.nb is None:
            from scipy.spatial import cKDTree

            P = cKDTree(s.X).query_pairs(0.055, output_type='ndarray')
            r = np.linalg.norm(s.X[P[:, 0]] - s.X[P[:, 1]], axis=1)
            n = len(s.X)
            i = np.r_[P[:, 0], P[:, 1], np.arange(n)]
            j = np.r_[P[:, 1], P[:, 0], np.arange(n)]
            w = np.r_[np.tile(1 - np.clip((r - 0.02) / 0.035, 0, 1) ** 2, 2), np.ones(n)]
            o = np.lexsort((j, i))
            s.nb = (j[o], w[o], np.r_[0, np.cumsum(np.bincount(i, minlength=n))[:-1]])
            W = S.csr_matrix((w, (i, j)), (n, n))
            s.nw = S.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
        j, w, st = s.nb
        m = np.linalg.norm(A, axis=1)
        M = np.maximum.reduceat(m[j] * w, st)
        D = s.nw @ A
        D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
        return Y + D * M[:, None]

    def all(s, Vk, surf, zt, g=0.007):
        """Vk: outer cloth for each pose; surf: (points, faces) of the actually rendered garment for each pose"""
        out = []
        Bs = [bvh(*q) for q in surf]
        ax = [q[0][q[0][:, 2] < zt][:, :2].mean(0) for q in surf]
        for V, B, a in zip(Vk, Bs, ax):
            D = s.sm(np.einsum('ni,nij->nj', s.u, V[s.I] - s.V0[s.I]), 90)
            Y = s.X + D
            for _ in range(3):
                Y = s.push(Y, B, a, zt, g)
                Y = s.X + s.sm(Y - s.X, 4)
            out.append(Y)
        out = np.array(out)
        out = 0.25 * np.roll(out, 1, 0) + 0.5 * out + 0.25 * np.roll(out, -1, 0)
        r = []
        for Y, B, a in zip(out, Bs, ax):
            for q in (6, 3, 2):
                Y = s.push(Y, B, a, zt, g)
                Y = s.X + s.sm(Y - s.X, q)  # End the last pass with smoothing: better slightly closer than ragged edges
            r.append(Y)
        return r


def lining(p, V, F, lift, depth=0.006):
    """When squatting or sitting a gap opens between trouser waist and robe, and with no body inside it's a black hole: add a lining of the trouser fabric"""
    b = p.b
    tr = next((o for o in p.col.objects if o.type == 'MESH' and '_裤' in o.name), None)
    if tr is None:
        return
    dom = b.W.argmax(1)
    ok = np.isin(
        dom, [b.bi[x] for x in ('pelvis', 'spine_01', 'spine_02', 'thigh_l', 'thigh_r') if x in b.bi]
    ) & np.asarray(b.isbody)
    f = F[ok[F].all(1)]
    u = np.unique(f)
    mp = np.full(len(V), -1)
    mp[u] = np.arange(len(u))
    X = (V - K.vnormals(V, F) * depth)[u]
    me = bpy.data.meshes.new(p.name + '_衬裤')
    me.from_pydata(X.tolist(), [], mp[f].tolist())
    me.materials.append(tr.data.materials[0])
    uv = me.uv_layers.new(name='UVMap')
    l = np.empty(len(me.loops), int)
    me.loops.foreach_get('vertex_index', l)
    uv.data.foreach_set('uv', X[l][:, [0, 2]].astype('f').ravel())
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    o = bpy.data.objects.new(p.name + '_衬裤', me)
    p.col.objects.link(o)
    o.location.z = lift
    print('  added under-trousers', len(f), flush=True)


def stab(name, X, V, F, sel, what):
    """How deep props stab into the body (mm)"""
    f = F[sel[F].all(1)]
    b = bvh(V, f)
    m = 0.0
    w = None
    for x in X:
        q, n, t, d = b.find_nearest(Vector(x), 0.06)
        if q is not None:
            h = (np.array(q) - x) @ np.array(n)
            if h > m and h > 0.9 * d:
                m = h
                w = x
    return round(m * 1000, 1), (None if w is None else np.round(w, 2).tolist())


def despike(o, X, L, miss, tol=0.008, cap=0.04):
    """When the garment follows the simulated cloth, a few points latch onto the wrong layer and the edge breaks into saw teeth: pick out only those points (displacement disagrees with neighbors, at most 4%) and fill them from surrounding displacement; large areas that are really moving are left alone"""
    from scipy.sparse.linalg import splu

    G = graph(o)
    n = len(X)
    D = np.array([y - X for y in L])
    ok = (~miss).astype(float)
    w = np.asarray(G @ ok).ravel()
    r = np.zeros(n)
    for d in D:
        m = (G @ (d * ok[:, None])) / np.maximum(w, 1e-9)[:, None]
        r = np.maximum(r, np.where(w > 0.2, np.linalg.norm(d - m, axis=1), 0))
    while (r > tol).mean() > cap:
        tol *= 1.25
    bad = miss | (r > tol)
    a = np.asarray(G @ (bad.astype(float))).ravel()
    bad |= a > 0.6
    B_ = np.where(bad)[0]
    F_ = np.where(~bad)[0]
    if not len(B_):
        return L
    I = S.identity(len(B_))
    lu = splu((I * (1 + 1e-6) - G[B_][:, B_]).tocsc())
    Gf = G[B_][:, F_]
    out = []
    for d in D:
        d = d.copy()
        d[B_] = lu.solve(np.asarray(Gf @ d[F_]))
        out.append(X + d)
    print(
        '  edges smoothed',
        o.name,
        'levelled',
        len(B_),
        '/',
        n,
        'wrong layer',
        int(miss.sum()),
        'threshold %.0f mm' % (tol * 1000),
        flush=True,
    )
    return out


def sunk(L, S_, o):
    """How many patch points are still buried in the clothes (fraction in the worst phase)"""
    r = 0
    for y, (V, T) in list(zip(L, S_))[::4]:
        b = bvh(V, T)
        k = 0
        for x in y:
            q, n, t, d = b.find_nearest(Vector(x), 0.03)
            if q is not None and (x - np.array(q)) @ np.array(n) < -0.0005:
                k += 1
        r = max(r, k / len(y))
    return r


def tuck_hem(o, p, L, S2, X0, zb, gap=0.007):
    """The part of the top tucked into the skirt (below the waist, not sleeves): press it inside the skirt surface in every pose so it doesn't poke through"""
    b = p.b
    V = p.R.V[-1]
    q = bvh(V, np.asarray(p.R.F))
    dom = b.W.argmax(1)
    arm = {
        i
        for i, x in enumerate(b.bones)
        if any(k in x for k in ('arm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
    }
    F = np.asarray(p.R.F)
    sel = []
    for i in np.where(X0[:, 2] < zb + 0.03)[0]:
        t = q.find_nearest(Vector(X0[i]))[2]
        if t is not None and dom[F[t][0]] not in arm:
            sel.append(i)
    if not sel:
        return L
    out = []
    n = 0
    for Y, (Vs, Ts) in zip(L, S2):
        B = bvh(Vs, Ts)
        Y = Y.copy()
        c = Vs[:, :2].mean(0)
        for i in sel:
            d = np.r_[Y[i, :2] - c, 0]
            r = np.linalg.norm(d)
            d /= max(r, 1e-6)
            h = B.ray_cast(Vector((c[0], c[1], Y[i, 2])), Vector(d), 0.8)
            if h[0] is not None and r > h[3] - gap:
                Y[i, :2] = c + d[:2] * max(h[3] - gap, 0.02)
                n += 1
        out.append(Y)
    print('  tucked into the skirt', o.name, 'points', len(sel), 'moved in total', n, flush=True)
    return out


def no_sleeve(p, X0s, Tris):
    """Outer cloth triangles minus the sleeves: the shawl is blocked only by torso and skirt, and arms swing in front of it"""
    b = p.b
    F = np.asarray(p.R.F)
    q = bvh(p.R.V[-1], F)
    dom = b.W.argmax(1)
    arm = np.array(
        [
            any(k in x for k in ('lowerarm', 'upperarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
            for x in b.bones
        ]
    )
    a = np.concatenate([np.array([arm[dom[F[q.find_nearest(Vector(x))[2]][0]]] for x in X]) for X in X0s])
    return Tris[~a[Tris].any(1)]

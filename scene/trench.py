"""Replace the brick ditches in wide.blend with Tianbao-era earth ditches and remove the late Tang stone slab bridges. The large base file is not re-saved: the modified ground, debris and plank bridges go into a small separate file, swapped in at render time.
Usage: tools/bl.sh scene/trench.py   generates data/trench.blend; apply() in scene/film.py swaps it in"""

import bpy
import sys
import os
import time
import pickle
import numpy as np

sys.path.insert(0, 'scene')
import look
import ground as G
import moat
import mb as B

R = look.ROOT
OUT = R + '/data/trench.blend'
HX, HY = -3024.3, 4794.6
T0 = time.time()
GROUND = ['街面_' + k for k in ('近', '北', '南', '西', '东')]


def log(*a):
    print(f'[{time.time()-T0:5.1f}s] ditch', *a, flush=True)


def trees_near():
    q = [
        (o.location.x - HX, o.location.y - HY)
        for o in bpy.data.objects
        if o.instance_type == 'COLLECTION' and o.instance_collection and o.name[:5] in ('T_hua', 'T_yu_')
    ]
    q = np.array(q)
    x, y = q.T
    k = (moat.dist(x, y) < 1.6) & (x > -625) & (x < 312) & (y > -95) & (y < 362)
    return q[k]


def mesh(name, x, y, H, mat):
    me = bpy.data.meshes.new(name)
    nx, ny = x.shape
    V = np.stack([x, y, H], -1).reshape(-1, 3).astype('f')
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    F = np.stack([i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1], 1)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.astype('i').ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', (np.arange(len(F)) * 4).astype('i'))
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.materials.append(mat)
    me.update(calc_edges=True)
    return me


def skirt(name, x, y, H, mat):
    P = np.stack([x, y, H], -1)
    E = [P[0], P[-1], P[:, 0], P[:, -1]]
    Q = []
    for e in E:
        dn = np.array([0, 0, -0.3])
        Q.append(np.stack([e[:-1], e[1:], e[1:] + dn, e[:-1] + dn], 1).reshape(-1, 3))
    Q = np.concatenate(Q)
    me = bpy.data.meshes.new(name)
    me.from_pydata(Q.tolist(), [], np.arange(len(Q)).reshape(-1, 4).tolist())
    me.materials.append(mat)
    return me


def crowd_xy():
    Z = np.load(R + '/data/crowd24.npz')
    X = Z['X']
    x, y = X[:, 0] - HX, X[:, 1] - HY
    k = (x > -70) & (x < 312) & (y > -95) & (y < 62) & (moat.dist(x, y) < 1.5)
    return np.unique(np.c_[x[k], y[k]].round(1), axis=0)


def bridges(m, h, TR, shops, CR):
    """A few old planks across the ditch at shop doors (inference: the ditch is 0.9 m wide, so carrying goods needs planks). Avoid trees, stalls, parked animal carts and standing people."""
    B.seed(9)
    r = np.random.default_rng(31)
    OB = []
    n = 0
    for o in bpy.data.objects:
        if o.instance_type == 'COLLECTION' and o.instance_collection and o.name[:2] in ('A_', 'C_'):
            x, y = o.location.x - HX, o.location.y - HY
            OB.append((x, y, 1.9 if o.name[:2] == 'A_' else 0.0))
    OB = np.array([q for q in OB if q[2] > 0 and moat.dist(np.array(q[0]), np.array(q[1])) < 2.6]).reshape(-1, 3)
    S = []
    for q in shops:
        x, y, rz = q['x'], q['y'], q['rz']
        ew = abs(abs(y) - 9.75) < 0.6 and abs(x) > 12
        if not (ew or abs(abs(x) - 9.75) < 0.6) or not (-70 < x < 298 and -92 < y < 62):
            continue
        t, s = (x, np.sign(y)) if ew else (y, np.sign(x))
        if r.uniform() > 0.55:
            continue
        S.append((ew, s, t + r.uniform(-1.1, 1.1), r.uniform(0.85, 1.7)))
    for ew, s, t, w in S:
        P = lambda a, b: (b, a) if ew else (a, b)  # a = across the ditch, b = along the street
        px, py = P(s * moat.C, t)
        if abs(t) < 9.6 or np.min(np.hypot(TR[:, 0] - px, TR[:, 1] - py)) < w / 2 + 0.55:
            continue
        if len(OB) and (np.hypot(OB[:, 0] - px, OB[:, 1] - py) < OB[:, 2] + w / 2).any():
            continue
        ca, cb = (CR[:, 1], CR[:, 0]) if ew else (CR[:, 0], CR[:, 1])
        if ((np.abs(ca * s - moat.C) < 0.86) & (np.abs(cb - t) < w / 2 + 0.3)).any():
            continue
        k = max(3, int(round(w / 0.27)))
        hi = max(h(*P(s * (moat.C - 0.68), t)), h(*P(s * (moat.C + 0.68), t)))
        for i in range(k):
            c = t - w / 2 + (i + 0.5) * w / k
            a0, a1 = moat.C - 0.70 + r.uniform(-0.09, 0.09), moat.C + 0.70 + r.uniform(-0.09, 0.09)
            z0, z1 = max(h(*P(s * a0, c)), hi - 0.03) + 0.022 + r.uniform(0, 0.012), max(
                h(*P(s * a1, c)), hi - 0.03
            ) + 0.022 + r.uniform(0, 0.012)
            sk = r.normal(0, 0.006)
            B.beam(
                m,
                (*P(s * a0, c - sk), z0),
                (*P(s * a1, c + sk), z1),
                w / k - r.uniform(0.006, 0.018),
                0.055,
                'plank',
                ch=0.009,
                seg=0.35,
                warp=0.010,
                endmat='woodend',
            )
        for e in (-1, 1):  # a sleeper under the plank ends so the ditch edge does not collapse
            a = moat.C + e * 0.53
            z = min(h(*P(s * a, t - w / 2)), h(*P(s * a, t + w / 2)), hi) - 0.045
            B.beam(
                m,
                (*P(s * a, t - w / 2 - 0.12), z),
                (*P(s * a, t + w / 2 + 0.12), z),
                0.10,
                0.09,
                'plank',
                ch=0.02,
                seg=0.4,
                warp=0.012,
                endmat='woodend',
            )
        n += 1
    log('plank bridges', n, 'candidates', len(S))
    return n


def under(me, c=0.05):
    """Where a wall top rises above the tiles, push it down to four or five centimetres below them. Returns (vertex indices, new heights)."""
    nm = [m.name.split('.')[0] if m else '' for m in me.materials]
    F = len(me.polygons)
    mi = np.empty(F, 'i')
    me.polygons.foreach_get('material_index', mi)
    lt = np.empty(F, 'i')
    me.polygons.foreach_get('loop_total', lt)
    vi = np.empty(len(me.loops), 'i')
    me.loops.foreach_get('vertex_index', vi)
    co = np.empty(len(me.vertices) * 3, 'f')
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    L = np.repeat(mi, lt)
    pick = lambda names: np.unique(vi[np.isin(L, [i for i, n in enumerate(nm) if n in names])])
    t = co[pick(('灰瓦', '茅草'))]
    w = pick(('墙_白灰', '墙_黄泥', '灰砖'))
    if not len(t) or not len(w):
        return None
    lo = co.min(0)[:2] - 0.3
    N = np.ceil((co.max(0)[:2] + 0.3 - lo) / c).astype(int) + 1
    G_ = np.full(N, 99.0)
    i = ((t[:, :2] - lo) / c).astype(int)
    np.minimum.at(G_, (i[:, 0], i[:, 1]), t[:, 2])
    P = np.pad(G_, 1, constant_values=99.0)
    G_ = np.where(
        G_ < 50, G_, np.min([P[1 + a : 1 + a + N[0], 1 + b : 1 + b + N[1]] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
    )
    j = ((co[w, :2] - lo) / c).astype(int)
    r = G_[j[:, 0], j[:, 1]]
    k = (r < 50) & (co[w, 2] > r - 0.004) & (co[w, 2] < r + 0.25)
    return (w[k], (r[k] - 0.045).astype('f')) if k.any() else None


def build():
    import wide

    bpy.ops.wm.open_mainfile(filepath=wide.BL)
    pl, (TN, TE) = pickle.load(open(R + '/data/block.pkl', 'rb'))
    TR = trees_near()
    CR = crowd_xy()
    log('trees', len(TR), 'people by the ditch', len(CR))
    new = []
    soil = bpy.data.objects['街面_近'].data.materials[0]
    hh = lambda x, y: G.height(x, y, TN, TE)
    h1 = lambda x, y: float(hh(np.array([[float(x)]]), np.array([[float(y)]]))[0, 0])
    # near patch: keep all footprints, recompute only the ditch strip
    me = bpy.data.objects['街面_近'].data
    n = len(me.vertices)
    co = np.empty(n * 3, 'f')
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    X, Y = np.unique(co[:, 0].round(4)), np.unique(co[:, 1].round(4))
    ny = int(np.flatnonzero(np.abs(np.diff(co[:, 0])) > 1e-4)[0]) + 1
    nx = n // ny
    P = co.reshape(nx, ny, 3).astype(float)
    x, y, H = P[..., 0], P[..., 1], P[..., 2].copy()
    a, b = np.abs(x), np.abs(y)
    old = np.zeros_like(H, bool)
    for p, q in ((a, b), (b, a)):
        old |= (q > 7.80) & (np.abs(p - 7.31) < 0.47)
    H[old] = hh(x, y)[old]
    H -= moat.cut(x, y, TR)
    log('near', nx, ny, 'recomputed', int(old.sum()))
    new += [('街面_近', mesh('街面_近', x, y, H, soil)), ('街面_近_裙边', skirt('街面_近_裙边', x, y, H, soil))]
    # refine the ditch edges to 5 cm where the camera can get close, coarser far away: refining the whole street costs over 2 GB more, and exceeding machine memory makes it three times slower
    lin = lambda a, b, s_: np.linspace(a, b, int(abs(b - a) / s_) + 1)
    two = lambda a, m, b, s1, s2: np.r_[lin(a, m, s1)[:-1], lin(m, b, s2)]
    J = dict(
        北=(None, two(13.95, 60, 360, 0.12, 0.5)),
        南=(None, lin(-90, -25.95, 0.10)),
        西=(two(-620, -90, -12.95, 0.5, 0.12), None),
        东=(lin(12.95, 310, 0.12), None),
    )
    w = moat.axis(-10.4, 10.4, 0.25, 0.05, 0.75)
    for k, (X, Y) in J.items():
        X = w if X is None else X
        Y = w if Y is None else Y
        x, y = np.meshgrid(X, Y, indexing='ij')
        H = hh(x, y) - moat.cut(x, y, TR)
        new += [
            ('街面_' + k, mesh('街面_' + k, x, y, H, soil)),
            (f'街面_{k}_裙边', skirt(f'街面_{k}_裙边', x, y, H, soil)),
        ]
        log(k, x.shape)
    # debris: same rules as before, with straw litter on the ditch floor too; stretches of standing water in the ditch
    names = ['pebble', 'straw', 'plank', 'woodend']
    M = dict(zip(names, [bpy.data.materials[k] for k in ('碎石', '草屑', '木_灰板', '木_端头')]))
    g = G.height
    G.CUT = lambda x, y: moat.cut(x, y, TR)
    m = G.litter(TN, TE, -9.2, 9.2, -26, 9, 1.0)
    G.CUT = None
    bridges(m, h1, TR, pl, CR)
    o = m.build('近景碎屑', M)
    new.append(('近景碎屑', o.data))
    bpy.data.objects.remove(o)
    log('litter', m.tris())
    V = []
    F = []

    def strip(ax, s, t0, t1, lv):
        t = np.linspace(t0, t1, int((t1 - t0) / 0.5) + 2)
        for e in (-0.34, 0.34):
            for q in t:
                V.append((s * (moat.C + e), q, lv) if ax == 'y' else (q, s * (moat.C + e), lv))
        k = len(t)
        b = len(V) - 2 * k
        F.extend((b + i, b + i + 1, b + k + i + 1, b + k + i) for i in range(k - 1))

    for s in (-1, 1):
        strip('y', s, moat.C, 60, -0.415)
        strip('y', s, -90, -moat.C, -0.415)
        strip('x', s, moat.C, moat.END - 1.5, -0.415)
        strip('x', s, -90, -moat.C, -0.415)
    me = bpy.data.meshes.new('沟水')
    me.from_pydata(V, [], F)
    me.materials.append(bpy.data.materials['水'])
    new.append(('沟水', me))
    # drop grass left floating after digging, and leaves pressed into the ditch, onto the new ground
    mv = []
    for o in bpy.data.objects:
        if o.instance_type == 'COLLECTION' and o.instance_collection and o.name[:2] == 'W_':
            x, y = o.location.x - HX, o.location.y - HY
            if o.location.z < 0.4 and -625 < x < 312 and -95 < y < 362 and moat.dist(np.array(x), np.array(y)) < 0.75:
                mv.append((o.name, h1(x, y) - float(moat.cut(np.array([[x]]), np.array([[y]]), TR)[0, 0]) - 0.012))
    lf = bpy.data.objects['落叶'].data
    n = len(lf.vertices)
    co = np.empty(n * 3, 'f')
    lf.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    L = co.reshape(-1, 9, 3)
    c = L[:, 0]
    k = (moat.dist(c[:, 0], c[:, 1]) < 0.75) & (c[:, 2] < 0.4)
    x, y = c[k, 0].astype(float)[None], c[k, 1].astype(float)[None]
    z = hh(x, y) - moat.cut(x, y, TR)
    L[k, :, 2] += (z[0] + 0.008 - c[k, 2])[:, None]
    q = lf.copy()
    q.vertices.foreach_set('co', L.reshape(-1).astype('f'))
    new.append(('落叶', q))
    log(
        'grass',
        len(mv),
        'fallen leaves',
        int(k.sum()),
        'leaf origins',
        [round(v, 2) for v in bpy.data.objects['落叶'].location],
    )
    # the ring of loose soil around tree roots used to lie flat over the ditch: follow the new ground and stop at the ditch edge
    heap = []
    for o in [
        o
        for o in bpy.data.objects
        if o.name.startswith('T_litter') and o.instance_type == 'COLLECTION' and o.instance_collection
    ]:
        x0, y0 = o.location.x - HX, o.location.y - HY
        if not (-625 < x0 < 312 and -95 < y0 < 362) or moat.dist(np.array(x0), np.array(y0)) > 2.4:
            continue
        src = [q for q in o.instance_collection.all_objects if q.type == 'MESH'][0].data
        q = src.copy()
        n = len(q.vertices)
        co = np.empty(n * 3, 'f')
        q.vertices.foreach_get('co', co)
        M = np.array(o.matrix_world)
        w = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3] - [HX, HY, 0]
        F = len(q.polygons)
        mi = np.empty(F, 'i')
        q.polygons.foreach_get('material_index', mi)
        lt = np.empty(F, 'i')
        q.polygons.foreach_get('loop_total', lt)
        vi = np.empty(len(q.loops), 'i')
        q.loops.foreach_get('vertex_index', vi)
        soilv = np.zeros(n, bool)
        soilv[vi[np.repeat(mi == [m.name for m in q.materials].index('M_pit_soil'), lt)]] = True
        z = float(M[2, 3])
        f = np.clip((moat.side(w[:, 0], w[:, 1]) + 0.62) / 0.34, 0, 1)
        f = f * f * (3 - 2 * f)
        g = hh(w[None, :, 0], w[None, :, 1])[0] - moat.cut(w[None, :, 0], w[None, :, 1], TR)[0]
        r = w[:, 2] - z
        w[:, 2] = np.where(
            soilv, (z + r) * (1 - f) + (g - 0.12) * f, (z + r) * (1 - f) + (g + np.clip(r, 0.004, 0.03)) * f
        )
        q.vertices.foreach_set('co', w.astype('f').ravel())
        q.name = '堆'
        far_ = y0 > 10
        if far_:  # for the few trees far from the camera keep only the fallen leaves
            import bmesh

            bm = bmesh.new()
            bm.from_mesh(q)
            si = [m.name for m in q.materials].index('M_pit_soil')
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index == si], context='FACES')
            bm.to_mesh(q)
            bm.free()
        new.append((f'堆_{len(heap)}', q))
        heap.append(o.name)
    log('loose soil under trees', len(heap))
    roof = {}
    for me in {o.data for o in bpy.data.objects if o.type == 'MESH' and o.name[0] == '铺'}:
        q = under(me)
        if q is not None:
            roof[me.name] = q
    log('wall tops through the tiles', {k: len(v[0]) for k, v in roof.items()})
    np.savez(R + '/data/wall_tops.npz', **{f'{k}|{i}': v[i] for k, v in roof.items() for i in (0, 1)})
    O = []
    for nm, me in new:
        ms = [a.name for a in me.materials]
        q = bpy.data.objects.new('新_' + nm, me)
        for i, a in enumerate(ms):
            me.materials[i] = bpy.data.materials.get('占_' + a) or bpy.data.materials.new('占_' + a)
        O.append(q)
    O[0]['草'] = pickle.dumps((mv, heap)).hex()
    bpy.data.libraries.write(OUT, set(O), fake_user=True, compress=False)
    log('saved', os.path.getsize(OUT) >> 20, 'MB')


def apply():
    """Swap the new ground into the open wide.blend."""
    with bpy.data.libraries.load(OUT, link=False) as (a, b):
        b.objects = [n for n in a.objects if n.startswith('新_')]
    root = bpy.data.objects['街面_近']
    W = root.matrix_world.copy()
    mv = []
    for q in b.objects:
        nm = q.name.split('.')[0][2:]
        me = q.data
        for i, a in enumerate(me.materials):
            me.materials[i] = bpy.data.materials[a.name.split('.')[0][2:]]
        if '草' in q:
            mv, heap = pickle.loads(bytes.fromhex(q['草']))
        o = bpy.data.objects.get(nm)
        if o is None:
            o = bpy.data.objects.new(nm, me)
            o.matrix_world = W
            bpy.context.scene.collection.objects.link(o)
        else:
            old = o.data
            o.data = me
            if not old.users:
                bpy.data.meshes.remove(old)  # still uses memory if not deleted
        bpy.data.objects.remove(q)
    for n, z in mv:
        bpy.data.objects[n].location.z = z
    for n in heap:
        bpy.data.objects.remove(bpy.data.objects[n])
    Z = np.load(R + '/data/wall_tops.npz')
    for k in {a.split('|')[0] for a in Z.files}:
        me = bpy.data.meshes[k]
        co = np.empty(len(me.vertices) * 3, 'f')
        me.vertices.foreach_get('co', co)
        co[Z[k + '|0'] * 3 + 2] = Z[k + '|1']
        me.vertices.foreach_set('co', co)
        me.update()
    for n, dy in (('A_camel_kneel.002', -0.45), ('A_cart_empty.002', 0.45), ('A_cart_empty.003', -0.25)):
        bpy.data.objects[n].location.y += dy  # used to hang half over the ditch
    bpy.context.view_layer.update()
    log('swapped in', len(b.objects), 'grass', len(mv))


if __name__ == '__main__':
    build()

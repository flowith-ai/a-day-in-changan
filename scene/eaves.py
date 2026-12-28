"""Loose straw on the thatched roofs hovered a few centimetres above the eaves and stood up like a brush, which shows when you look up from below. Lay every blade down along the slope. Only for the shops people can walk up to."""

import bpy
import numpy as np
import time
from mathutils.bvhtree import BVHTree

AT = (-2880.0, 4795.0)
FAR = 230.0
FLAT = 0.22  # the area around the street viewpoints, in metres; keep only a fifth of the lift at the tips


def lower(me):
    k = [i for i, m in enumerate(me.materials) if m and m.name.split('.')[0] == '茅草']
    n = len(me.polygons)
    if not k:
        return 0, 0.0
    mi = np.empty(n, 'i4')
    me.polygons.foreach_get('material_index', mi)
    ls = np.empty(n, 'i4')
    me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(n, 'i4')
    me.polygons.foreach_get('loop_total', lt)
    lv = np.empty(len(me.loops), 'i4')
    me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3, 'f4')
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    use = np.bincount(lv, minlength=len(co))
    T = np.flatnonzero(np.isin(mi, k) & (lt == 4))
    F = lv[ls[T][:, None] + np.arange(4)]
    b = (use[F] == 1).all(1)
    G, F = F[~b], F[b]  # single quads are loose straw, connected ones are the roof
    if not len(G) or not len(F):
        return 0, 0.0
    t = BVHTree.FromPolygons(co.tolist(), G.tolist())
    n = 0
    top = 0.0
    D = (0, 0, -1)
    for f in F:
        p = co[f]
        h = [t.ray_cast((x, y, z + 1.5), D, 3.0) for x, y, z in p]
        k = [i for i in range(4) if h[i][0] is not None and abs(h[i][1].z) > 0.5]
        if not k:  # the whole blade hangs out past the roof: pull it in to the nearest point of the eave
            r = [t.find_nearest(q) for q in p]
            g = [v[3] for v in r]
            if min(g) < 9 and max(g) > 0.03:
                co[f] = [np.array(v[0]) + (q - np.array(v[0])) * min(1.0, 0.02 / max(v[3], 1e-6)) for q, v in zip(p, r)]
                n += 1
                top = max(top, max(g))
            continue
        # the end that sticks out past the eave has no roof under it: extend the slope outwards
        g = np.array(
            [
                p[i][2]
                - (
                    h[i][0].z
                    if i in k
                    else (lambda q, m: q.z - (m.x * (p[i][0] - q.x) + m.y * (p[i][1] - q.y)) / m.z)(
                        *min((h[j] for j in k), key=lambda r: (r[0].x - p[i][0]) ** 2 + (r[0].y - p[i][1]) ** 2)[:2]
                    )
                )
                for i in range(4)
            ]
        )
        m = g.min()
        if g.max() < 0.03:
            continue
        new = np.minimum(0.004 + (g - m) * FLAT, 0.05) - (np.array([0 if i in k else 0.02 for i in range(4)]))
        co[f, 2] += np.minimum(new - g, 0)
        n += 1
        top = max(top, float(g.max()))  # lie along the slope with just a little lift; ends past the eave droop slightly
    me.vertices.foreach_set('co', co.ravel())
    me.update()
    return n, top


def apply():
    t = time.time()
    n = c = 0
    w = 0.0
    done = set()
    for o in bpy.context.scene.collection.all_objects:
        q = o.instance_collection.objects if o.instance_type == 'COLLECTION' and o.instance_collection else [o]
        x, y = o.matrix_world.translation[:2]
        for p in q:
            if (
                p.type != 'MESH'
                or p.data.name in done
                or not any(m and m.name.split('.')[0] == '茅草' for m in p.data.materials)
            ):
                continue
            if o is p and abs(x) < 1 and abs(y) < 1:  # coordinates baked into the mesh: use its own centre
                a = np.empty(len(p.data.vertices) * 3, 'f4')
                p.data.vertices.foreach_get('co', a)
                x, y = a.reshape(-1, 3)[:, :2].mean(0)
            if max(abs(x - AT[0]), abs(y - AT[1])) > FAR:
                continue
            done.add(p.data.name)
            k, m = lower(p.data)
            n += k
            c += 1
            w = max(w, m)
            print('  ', o.name, p.data.name, 'laid flat', k, 'highest was %.3f' % m, '(%.0f,%.0f)' % (x, y), flush=True)
    print('eaves', c, 'shops', n, 'blades, highest was %.3f m' % w, '%.1fs' % (time.time() - t), flush=True)

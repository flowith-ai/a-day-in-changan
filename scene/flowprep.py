"""Base map for routing pedestrians: from the assembled scene, take West Market obstacles (cells with something 0.25–2 m above ground), road height, standing people and parked animals. Saved to city/ground.npz"""

import bpy
import sys
import time
import numpy as np

sys.path.insert(0, 'scene')
import look
import wide
import live

T = time.time()
bpy.ops.wm.open_mainfile(filepath=wide.BL)
HX, HY = wide.HX, wide.HY
X0, X1, Y0, Y1 = -130.0, 410.0, -345.0, 130.0
S = 0.1
nx, ny = int((X1 - X0) / S), int((Y1 - Y0) / S)
occ = np.zeros((nx, ny), bool)
gz = np.full((nx, ny), np.nan, 'f')
C = {}


def tri(me):
    k = me.name
    if k not in C:
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3, 'f')
        me.vertices.foreach_get('co', V)
        I = np.empty(len(me.loop_triangles) * 3, 'i')
        me.loop_triangles.foreach_get('vertices', I)
        C[k] = (V.reshape(-1, 3), I.reshape(-1, 3))
    return C[k]


def pts(V, I, st=0.09):
    """Scatter points on faces: vertices for small triangles, subdivide large ones by edge length"""
    P = V[I]
    e = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1)
    n = np.minimum(np.ceil(e / st).astype(int), 260)
    o = [V]
    for a, b in ((2, 3), (4, 5), (6, 8), (9, 14), (15, 25), (26, 50), (51, 110), (111, 260)):
        q = P[(n >= a) & (n <= b)]
        if len(q):
            i, j = np.meshgrid(np.arange(b + 1), np.arange(b + 1), indexing='ij')
            s = i + j <= b
            w = np.stack([i[s], j[s], b - i[s] - j[s]], 1) / b
            [
                o.append(np.einsum('kc,tcd->ktd', w, q[t : t + max(1, int(4e6 / len(w)))]).reshape(-1, 3))
                for t in range(0, len(q), max(1, int(4e6 / len(w))))
            ]
    return o


PC = {}


def cloud(ob):
    """Scatter points on this object's faces, deduplicated on a 4 cm grid; computed once per kind"""
    k = ob.data.name if not ob.modifiers else ob.name
    if k not in PC:
        me = ob.evaluated_get(dg).data if ob.modifiers else ob.data
        V, I = tri(me)
        if not len(V):
            PC[k] = (np.zeros((0, 3), 'f'), V)
            return PC[k]
        z = np.linalg.norm(np.array(ob.matrix_world)[:3, 2])
        I = I[(V[I][:, :, 2].min(1) * z < 2.3)] if not ob.matrix_world.to_euler().x else I
        q = np.concatenate(pts(V, I)) if len(I) else V[:1]
        q = np.round(q / 0.04).astype('i4')
        PC[k] = (np.unique(q, axis=0).astype('f') * 0.04, V)
    return PC[k]


def add(ob, M, ground):
    if ob.type != 'MESH' or ob.hide_render or not len(ob.data.polygons):
        return
    M = np.array(M)
    p, V = cloud(ob) if not ground else (tri(ob.data)[0],) * 2
    if not len(p):
        return
    c = (p[:: max(1, len(p) // 400)] @ M[:3, :3].T + M[:3, 3]) - [HX, HY, 0]
    if c[:, 0].max() < X0 or c[:, 0].min() > X1 or c[:, 1].max() < Y0 or c[:, 1].min() > Y1:
        return
    p = p @ M[:3, :3].T.astype('f') + (M[:3, 3] - [HX, HY, 0]).astype('f')
    i = ((p[:, 0] - X0) / S).astype(int)
    j = ((p[:, 1] - Y0) / S).astype(int)
    k = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    i, j, z = i[k], j[k], p[k, 2]
    if ground:
        gz[i, j] = z
    else:
        b = (z > 0.3) & (z < 2.0)
        occ[i[b], j[b]] = True


dg = bpy.context.evaluated_depsgraph_get()
ST = []
n = {}
for o in list(bpy.data.objects):
    b = o.name.split('.')[0]
    if o.users_scene == () and not o.instance_collection:
        continue
    if o.instance_type == 'COLLECTION' and o.instance_collection:
        c = live.base(o.instance_collection.name)
        if c[:2] in ('P_', 'A_'):
            ST.append((c, np.array(o.matrix_world)))
        if c[:2] == 'P_' or c in ('A_camel_walk', 'A_ox_cart', 'A_donkey'):
            continue
        if abs(o.location.x - HX - (X0 + X1) / 2) < 300 and abs(o.location.y - HY - (Y0 + Y1) / 2) < 270:
            n[c[:2]] = n.get(c[:2], 0) + 1
            [
                add(q, np.array(o.matrix_world) @ np.array(q.matrix_world), False)
                for q in o.instance_collection.all_objects
            ]
    elif b.endswith('_阵') and o.type == 'MESH':  # point-cloud instances: houses, walls, trees
        src = [x for x in o.modifiers[0].node_group.nodes if x.type == 'OBJECT_INFO'][0].inputs['Object'].default_value
        m = len(o.data.vertices)
        q = np.empty(m * 3, 'f')
        o.data.vertices.foreach_get('co', q)
        q = q.reshape(-1, 3)
        r = np.empty(m * 3, 'f')
        s = np.empty(m * 3, 'f')
        o.data.attributes['rot'].data.foreach_get('vector', r)
        o.data.attributes['scl'].data.foreach_get('vector', s)
        r = r.reshape(-1, 3)[:, 2]
        s = s.reshape(-1, 3)
        l = q - [HX, HY, 0]
        for i in np.flatnonzero((l[:, 0] > X0 - 15) & (l[:, 0] < X1 + 15) & (l[:, 1] > Y0 - 15) & (l[:, 1] < Y1 + 15)):
            c_, z_ = np.cos(r[i]), np.sin(r[i])
            add(
                src,
                np.array(
                    [
                        [c_ * s[i, 0], -z_ * s[i, 1], 0, q[i, 0]],
                        [z_ * s[i, 0], c_ * s[i, 1], 0, q[i, 1]],
                        [0, 0, s[i, 2], q[i, 2]],
                        [0, 0, 0, 1],
                    ]
                ),
                False,
            )
    elif o.type == 'MESH' and b[:2] in ('街面', '市外', '城内') and '裙边' not in b:
        add(o, o.matrix_world, b[:2] == '街面')
    elif (
        o.type == 'MESH'
        and b
        not in (
            '炊烟',
            '云影',
            '水',
            '田',
            '园',
            '苑',
            '沙地',
            '砖地',
            '城外地',
            '城内地',
            '渭河',
            '渭河滩',
            '终南山',
            '朱雀大街',
        )
        and not b.startswith(('池', '岛'))
        and max(o.dimensions) < 900
    ):
        n[b[:2]] = n.get(b[:2], 0) + 1
        add(o, o.matrix_world, False)
print(n, 'parts', len(PC), '%.0fs' % (time.time() - T), flush=True)
np.savez_compressed(
    look.ROOT + '/city/ground.npz',
    occ=np.packbits(occ),
    shape=occ.shape,
    gz=gz.astype('f2'),
    box=[X0, X1, Y0, Y1],
    S=S,
    kind=np.array([k for k, _ in ST]),
    M=np.array([m for _, m in ST]),
)
print('ground map %.0fs' % (time.time() - T), occ.mean(), np.isfinite(gz).mean(), len(ST))

"""Export the cloth of the shop-name banner (world coordinates, converted to the web's x east, y up, z south) so the web page can project the visitor's text onto the real folds.
Called by panorama.py while it has the base file open: cloth.dump()"""

import bpy
import json
import numpy as np
import look

AT = (-3024.3 - 8.0, 4794.6 - 15.2)


def dump():
    f = look.ROOT + '/walk/page/cloth.json'
    E = [
        o
        for o in bpy.data.objects
        if o.name.startswith('C_banner_03') and abs(o.location.x - AT[0]) < 0.2 and abs(o.location.y - AT[1]) < 0.2
    ]
    print('banner that carries the shop name', len(E), flush=True)
    if not E:
        return
    e = E[0]
    bpy.context.view_layer.update()
    for o in e.instance_collection.all_objects:
        if o.type != 'MESH':
            continue
        me = o.data
        M = np.array(e.matrix_world @ o.matrix_world)
        n = len(me.vertices)
        co = np.empty(n * 3, 'f')
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, 'i')
        me.loop_triangles.foreach_get('loops', T)
        mi = np.empty(len(me.loop_triangles), 'i')
        me.loop_triangles.foreach_get('material_index', mi)
        vi = np.empty(len(me.loops), 'i')
        me.loops.foreach_get('vertex_index', vi)
        uv = np.empty(len(me.loops) * 2, 'f')
        me.uv_layers['UVMap'].data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)
        L = T.reshape(-1, 3)[mi == 0].ravel()
        if not len(L):
            continue
        K, inv = np.unique(np.c_[vi[L], np.round(uv[L] * 1e4)].astype(int), axis=0, return_inverse=True)
        P = co[K[:, 0]]
        at = lambda n: [x for x in np.array(e['zi']).ravel()] if 'zi' in e else None
        json.dump(
            dict(
                p=[round(float(v), 4) for q in P for v in (q[0], q[2], -q[1])],
                t=[round(float(v) / 1e4, 4) for q in K for v in q[1:]],
                i=inv.ravel().tolist(),
                name=o.name,
                zi=at(0),
            ),
            open(f, 'w'),
        )
        print('cloth', len(P), len(L) // 3, P.min(0), P.max(0), 'lettering cell', at(0), flush=True)
        return

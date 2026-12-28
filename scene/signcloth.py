"""The banner with the shop name: replaced by one that sways. One posed cloth per frame; the one in use is moved into place while the rest stay underground, so the city is not re-uploaded. film.py attaches it with hook=signcloth."""

import bpy
import numpy as np
import sway
from mathutils import Matrix

S = {}
PARK = Matrix.Translation((0, 0, -900.0))
AT = (-3024.3 - 8.0, 4794.6 - 15.2)
T0 = 2040


def apply(F):
    E = [
        o
        for o in bpy.data.objects
        if o.name.startswith('C_banner_03') and abs(o.location.x - AT[0]) < 0.2 and abs(o.location.y - AT[1]) < 0.2
    ]
    print('banner', [(o.name, o.type, tuple(round(v, 3) for v in o.location)) for o in E])
    e = E[0]
    M = e.matrix_world.copy()
    col = bpy.context.scene.collection
    S['M'] = M
    S['f'] = {}
    for o in e.instance_collection.all_objects:
        if o.type != 'MESH':
            continue
        me = o.data
        n = len(me.vertices)
        co = np.empty(n * 3, 'f')
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        mi = np.empty(len(me.polygons), 'i')
        me.polygons.foreach_get('material_index', mi)
        ls = np.empty(len(mi), 'i')
        me.polygons.foreach_get('loop_start', ls)
        lt = np.empty(len(mi), 'i')
        me.polygons.foreach_get('loop_total', lt)
        vi = np.empty(len(me.loops), 'i')
        me.loops.foreach_get('vertex_index', vi)
        uv = np.empty(len(vi) * 2, 'f')
        me.uv_layers[0].data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)
        cloth = np.repeat(mi == 0, lt)
        w = np.zeros(n, bool)
        w[vi[cloth]] = True
        q = np.zeros((n, 2))
        q[vi[cloth]] = uv[cloth]
        print('cloth points', w.sum(), 'others', (~w).sum(), [m.name for m in me.materials])
        for f in F:
            d = me.copy()
            c = co.copy()
            c[w] += sway.off(q[w, 0], q[w, 1], (f - T0) / 24)
            d.vertices.foreach_set('co', c.ravel())
            d.update()
            a = [bpy.data.objects.new(f'幌_{f}_{j}', d) for j in (0, 1)]
            for x in a:
                col.objects.link(x)
                x.matrix_world = PARK
            S['f'].setdefault(f, []).append((a[0], o.matrix_world.copy()))
    bpy.data.objects.remove(e)
    S['on'] = []


def frame(f):
    for o in S['on']:
        o.matrix_world = PARK
    S['on'] = []
    for o, m in S['f'][f]:
        o.matrix_world = S['M'] @ m
        S['on'].append(o)

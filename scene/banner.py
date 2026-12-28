"""The banner that carries the visitor's shop name. The original is cut into three tails, which would slice the letters. Make a separate copy for this one spot, sew the cuts shut and keep the folds."""

import bpy
import bmesh
from mathutils.kdtree import KDTree


def sew(e):
    old = e.instance_collection
    c = bpy.data.collections.new(old.name + '_whole')
    n = 0
    for o in old.objects:
        q = o.copy()
        c.objects.link(q)
        if o.type != 'MESH' or 'UVMap' not in o.data.uv_layers:
            continue
        me = q.data = o.data.copy()
        b = bmesh.new()
        b.from_mesh(me)
        b.verts.ensure_lookup_table()
        L = b.loops.layers.uv['UVMap']
        S = {}
        for f in b.faces:
            if f.material_index:
                continue
            for l in f.loops:
                u, v = l[L].uv
                a = l.vert
                if 0.16 < u < 0.40 and any(x.is_boundary for x in a.link_edges):
                    S.setdefault((round(u * 1e3), round(v * 1e3)), (a, f, l))
        for x, y in ((173, 194), (367, 389)):  # where the two edges of each cut sit on the cloth, in mm
            V = sorted({v for u, v in S if u == x} & {v for u, v in S if u == y})
            for v, w in zip(V, V[1:]):
                if w - v > 13:
                    continue
                k = [(x, v), (y, v), (y, w), (x, w)]
                r = [S[i] for i in k]
                try:
                    f = b.faces.new([i[0] for i in r], r[0][1])
                except ValueError:
                    continue
                f.smooth = True
                n += 1
                for l, i in zip(f.loops, r):
                    l.copy_from(i[2])
                if f.normal.length == 0:
                    f.normal_update()
                if f.normal.dot(r[0][1].normal) < 0:
                    f.normal_flip()
        uv = {}
        [uv.__setitem__(l.vert, l[L].uv.copy()) for f in b.faces if f.material_index == 0 for l in f.loops]
        h = [
            x
            for x in b.edges
            if x.is_boundary and all(v in uv and 0.165 < uv[v][0] < 0.395 and uv[v][1] < 1.6 for v in x.verts)
        ]  # two small holes are left at the top of the cuts
        for f in bmesh.ops.holes_fill(b, edges=h, sides=60)['faces']:
            f.material_index = 0
            f.smooth = True
            n += 1
            for l in f.loops:
                l[L].uv = uv[l.vert]
        t = KDTree(len(b.verts))
        up = {}
        for f in b.faces:
            if f.material_index == 0:
                for l in f.loops:
                    up[l.vert.index] = l[L].uv.copy()
        for i in up:
            t.insert(b.verts[i].co, i)
        t.balance()
        m = [i for i, x in enumerate(me.materials) if x and x.name.startswith('M_thread')]
        D = []  # the cuts are gone, so the frayed threads along them go too
        for f in b.faces:
            if f.material_index in m:
                u = up[t.find(f.calc_center_median())[1]]
                0.13 < u[0] < 0.43 and u[1] > 0.5 and u[1] < 1.68 and D.append(f)
        bmesh.ops.delete(b, geom=D, context='FACES')
        print('  removed loose threads', len(D), flush=True)
        b.to_mesh(me)
        b.free()
        me.update()
    print('  sewed', n, 'faces', flush=True)
    e.instance_collection = c

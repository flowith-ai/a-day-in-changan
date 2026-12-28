"""Grey model of the whole camera route: simple blocks for the entire city, to check pacing, composition and visible cheats.
Usage: tools/bl.sh scene/grey.py -- start end step [width]   writes out/grey/frame.jpg; the first run saves out/grey.blend
"""

import bpy
import sys
import os
import json
import math
import numpy as np
import time

sys.path.insert(0, 'scene')
import look

R = look.ROOT
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:5.1f}s]', *a, flush=True)


A = [a for a in sys.argv[sys.argv.index('--') + 1 :] if a != '--']
f0, f1, st = map(int, A[:3])
W = int(A[3]) if len(A) > 3 else 960
B = R + '/out/grey.blend'


def mesh(n, V, F, col, smooth=False):
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(map(float, v)) for v in V], [], F)
    m = bpy.data.materials.get('c%s' % (col,)) or bpy.data.materials.new('c%s' % (col,))
    m.diffuse_color = (*col, 1)
    me.materials.append(m)
    o = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def join(parts, n):
    """parts: [(V,F,colour)] combined into one multi-material block"""
    V = []
    F = []
    mi = []
    cs = []
    for v, f, c in parts:
        if c not in cs:
            cs.append(c)
        b = len(V)
        V += list(v)
        F += [tuple(i + b for i in q) for q in f]
        mi += [cs.index(c)] * len(f)
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(map(float, v)) for v in V], [], F)
    for c in cs:
        m = bpy.data.materials.get('c%s' % (c,)) or bpy.data.materials.new('c%s' % (c,))
        m.diffuse_color = (*c, 1)
        me.materials.append(m)
    me.polygons.foreach_set('material_index', mi)
    o = bpy.data.objects.new(n, me)
    return o


def box(x0, x1, y0, y1, z0, z1, c):
    return (
        [
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ],
        [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)],
        c,
    )


def gable(x, y, z, r, c):
    return (
        [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z), (-x, 0, z + r), (x, 0, z + r)],
        [(0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4), (3, 2, 1, 0)],
        c,
    )


def hip(x, y, z, r, c, k=0.55):
    return (
        [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z), (-x * k, 0, z + r), (x * k, 0, z + r)],
        [(0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4), (3, 2, 1, 0)],
        c,
    )


WL = (0.74, 0.71, 0.66)
RF = (0.27, 0.28, 0.29)
TH = (0.50, 0.44, 0.34)
RD = (0.52, 0.33, 0.27)
EA = (0.66, 0.58, 0.47)
GR = (0.62, 0.56, 0.47)
TR = (0.36, 0.42, 0.31)
PP = (0.80, 0.45, 0.25)
WT = (0.36, 0.47, 0.52)
FD = (0.50, 0.52, 0.36)


def protos():
    P = {}
    P['正房'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 1, WL), gable(0.56, 0.70, 1, 0.52, RF)], 'k正房')
    P['厢房'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 1, WL), gable(0.55, 0.70, 1, 0.45, RF)], 'k厢房')
    P['门屋'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 1, WL), gable(0.55, 0.72, 1, 0.42, RF)], 'k门屋')
    P['草屋'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 0.95, EA), gable(0.57, 0.72, 0.95, 0.6, TH)], 'k草屋')
    P['大殿'] = join([box(-0.45, 0.45, -0.42, 0.42, 0, 0.8, RD), hip(0.56, 0.62, 0.8, 0.62, RF)], 'k大殿')
    P['楼'] = join(
        [
            box(-0.5, 0.5, -0.5, 0.5, 0, 0.95, WL),
            hip(0.58, 0.66, 0.95, 0.2, RF, 0.8),
            box(-0.44, 0.44, -0.42, 0.42, 1.1, 1.8, RD),
            hip(0.56, 0.64, 1.8, 0.5, RF),
        ],
        'k楼',
    )
    P['城楼'] = join([box(-0.45, 0.45, -0.42, 0.42, 0, 0.8, RD), hip(0.56, 0.66, 0.8, 0.6, RF)], 'k城楼')
    P['方台'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 1, EA)], 'k方台')
    p = []
    n = 7
    for i in range(n):
        w = 0.5 * (1 - 0.62 * i / n)
        z = i / n * 0.93
        p += [
            box(-w, w, -w, w, z, z + 0.93 / n * 0.82, EA),
            hip(w * 1.16, w * 1.16, z + 0.93 / n * 0.8, 0.03, RF, 0.85),
        ]
    P['塔'] = join(p + [box(-0.02, 0.02, -0.02, 0.02, 0.93, 1, EA)], 'k塔')
    P['墙0'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 0.93, WL), gable(0.5, 0.95, 0.93, 0.13, RF)], 'k墙0')
    P['墙1'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 0.94, EA), gable(0.5, 0.62, 0.94, 0.12, RF)], 'k墙1')
    P['墙2'] = join([box(-0.5, 0.5, -0.5, 0.5, 0, 1, EA)], 'k墙2')
    for i in range(3):
        r = np.random.default_rng(i)
        import bmesh

        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        V = np.array([v.co for v in bm.verts])
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        bm.free()
        V = V * (1 + r.normal(0, 0.10, len(V)))[:, None] * [3.3, 3.3, 2.7] + [0, 0, 6.2]
        t = box(-0.16, 0.16, -0.16, 0.16, 0, 5, (0.35, 0.29, 0.23))
        P['树%d' % i] = join([(V, F, TR), t], 'k树%d' % i)
    P['人'] = join(
        [box(-0.21, 0.21, -0.13, 0.13, 0, 1.42, PP), box(-0.1, 0.1, -0.1, 0.1, 1.46, 1.7, (0.3, 0.25, 0.22))], 'k人'
    )
    return P


def inst(name, ob, pos, rz, sc):
    """Point-cloud instancing: tens of thousands of bays share a single mesh"""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pos))
    me.vertices.foreach_set('co', np.asarray(pos, np.float32).ravel())
    rot = np.zeros((len(pos), 3), np.float32)
    rot[:, 2] = rz
    for a, v in (('rot', rot), ('scl', np.asarray(sc, np.float32))):
        q = me.attributes.new(a, 'FLOAT_VECTOR', 'POINT')
        q.data.foreach_set('vector', v.ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    g = bpy.data.node_groups.new('G_' + name, 'GeometryNodeTree')
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = g.nodes.new
    l = g.links.new
    i = N('NodeGroupInput')
    u = N('NodeGroupOutput')
    p = N('GeometryNodeInstanceOnPoints')
    oi = N('GeometryNodeObjectInfo')
    oi.inputs['Object'].default_value = ob
    oi.inputs['As Instance'].default_value = True
    a = N('GeometryNodeInputNamedAttribute')
    a.data_type = 'FLOAT_VECTOR'
    a.inputs[0].default_value = 'rot'
    b = N('GeometryNodeInputNamedAttribute')
    b.data_type = 'FLOAT_VECTOR'
    b.inputs[0].default_value = 'scl'
    e = N('FunctionNodeEulerToRotation')
    l(i.outputs[0], p.inputs['Points'])
    l(oi.outputs['Geometry'], p.inputs['Instance'])
    l(a.outputs[0], e.inputs[0])
    l(e.outputs[0], p.inputs['Rotation'])
    l(b.outputs[0], p.inputs['Scale'])
    l(p.outputs[0], u.inputs[0])
    m = o.modifiers.new('g', 'NODES')
    m.node_group = g
    return o


def build():
    import city
    import route

    look.reset()
    D = city.build()
    P = protos()
    hid = bpy.data.collections.new('原件')
    bpy.context.scene.collection.children.link(hid)
    [hid.objects.link(o) for o in P.values()]
    hid.hide_viewport = False
    for o in P.values():
        o.location = (0, 0, -500)
    b = D['b']
    for i, k in enumerate(city.KIND):
        q = b[b[:, 0] == i]
        if len(q):
            inst('屋_' + k, P[k], q[:, 1:4], q[:, 4], q[:, 5:8])
    w = D['w']
    mid = np.c_[(w[:, 0] + w[:, 2]) / 2, (w[:, 1] + w[:, 3]) / 2, np.zeros(len(w))]
    L = np.hypot(w[:, 2] - w[:, 0], w[:, 3] - w[:, 1])
    a = np.arctan2(w[:, 3] - w[:, 1], w[:, 2] - w[:, 0])
    for m in range(3):
        k = w[:, 6] == m
        inst(f'墙_{m}', P[f'墙{m}'], mid[k], a[k], np.c_[L[k] + w[k, 5] * 0.8, w[k, 5], w[k, 4]])
    t = D['t']
    r = np.random.default_rng(3)
    rz = r.uniform(0, 6.28, len(t))
    for m in range(3):
        k = t[:, 3] % 3 == m
        inst(
            f'树_{m}',
            P[f'树{m}'],
            np.c_[t[k, :2], np.zeros(k.sum())],
            rz[k],
            np.repeat(t[k, 2:3], 3, 1) * r.uniform(0.85, 1.15, (k.sum(), 3)),
        )
    # sample block: position and size of every bay from the real assembly
    X = json.load(open(R + '/out/boxes.json'))
    O = np.array([route.HX, route.HY, 0])
    acc = {}
    for q in X['b']:
        lo, hi, s = np.array(q['lo']), np.array(q['hi']), np.array(q['s'])
        if q['p'][1] > 347 or abs(q['p'][0] - 303) < 2 and -12 < q['p'][1] < 2:
            continue  # outside the market is handled by the city layout; the east wall leaves room for the East Gate
        c = (lo + hi) / 2
        ca, sa = math.cos(q['rz']), math.sin(q['rz'])
        px = q['p'][0] + c[0] * ca - c[1] * sa
        py = q['p'][1] + c[0] * sa + c[1] * ca
        d = (hi - lo) * s
        k = {'铺': '厢房', '酒': '楼', '小': '楼', '隔': '墙1', '草': '草屋', '市': '墙1'}[q['n'][0]]
        if q['n'] == '市门':
            k = '城楼'
        f = {
            '厢房': (1.1, 1.4, 1.45),
            '楼': (1.16, 1.3, 2.3),
            '草屋': (1.14, 1.44, 1.55),
            '墙1': (1, 1.24, 1.06),
            '城楼': (1.12, 1.3, 1.4),
        }[k]
        acc.setdefault(k, []).append((px + O[0], py + O[1], 0, q['rz'], d[0] / f[0], d[1] / f[1], d[2] / f[2]))
    for k, v in acc.items():
        v = np.array(v)
        inst('样_' + k, P[k], v[:, :3], v[:, 3], v[:, 4:])
    pp = np.load(R + '/city/route24.npz')['p']
    low = pp[pp[:, 2] < 3.6][::4]
    free = (
        lambda x, y, d=1.35: ((low[:, 0] - x) ** 2 + (low[:, 1] - y) ** 2).min() > d * d
    )  # leave a corridor for the camera
    T = [q for q in X['i'] if q['n'][:2] == 'T_']
    H = [q for q in X['i'] if q['n'][:2] == 'P_' and free(q['p'][0] + O[0], q['p'][1] + O[1])]
    A_ = [q for q in X['i'] if q['n'][:2] == 'A_' or q['n'][:2] == 'C_']
    inst(
        '样_树',
        P['树0'],
        np.array([q['p'] for q in T]) + O,
        [q['rz'] for q in T],
        [[(q['hi'][2] - q['lo'][2]) * q['s'] / 8.9] * 3 for q in T],
    )
    inst(
        '样_人', P['人'], np.array([q['p'] for q in H]) + O, [q['rz'] for q in H], [[1, 1, q['hi'][2] / 1.7] for q in H]
    )
    if A_:
        c = join([box(-0.5, 0.5, -0.5, 0.5, 0, 1, (0.60, 0.50, 0.36))], 'k畜')
        hid.objects.link(c)
        c.location = (0, 0, -500)
        inst(
            '样_畜',
            c,
            np.array([q['p'] for q in A_]) + O,
            [q['rz'] for q in A_],
            [np.maximum(np.array(q['hi']) - np.array(q['lo']), 0.05) * q['s'] for q in A_],
        )
    # scatter people along Zhuque Avenue, the East Street and the lane
    n = []
    g = np.random.default_rng(5)
    for _ in range(2600):
        n.append((g.normal(0, 24), g.uniform(2300, 5290)))
    for _ in range(420):
        n.append((route.HX + g.uniform(90, 300), route.HY + g.uniform(-6.5, 6.5)))
    for _ in range(26):
        n.append((route.HX + g.uniform(-25, -19), route.HY + g.uniform(-110, -46)))
    for _ in range(5000):
        q = D['plan']['wards'][int(g.integers(108))]
        n.append((g.uniform(q['x0'], q['x1']), (q['y0'] + q['y1']) / 2 + g.normal(0, 3)))
    n = np.array([q for q in n if free(*q)])
    inst('路人', P['人'], np.c_[n, np.zeros(len(n))], g.uniform(0, 6.28, len(n)), np.ones((len(n), 3)))
    # ground
    S = 60000
    mesh('地', [(-S, -S, -0.3), (S, -S, -0.3), (S, S, -0.3), (-S, S, -0.3)], [(0, 1, 2, 3)], FD)
    o = D['plan']['outer']
    mesh('城内', [(o['x0'], 0, 0), (o['x1'], 0, 0), (o['x1'], o['y1'], 0), (o['x0'], o['y1'], 0)], [(0, 1, 2, 3)], GR)
    for kd, c, z in ((1, (0.52, 0.53, 0.38), 0.06), (2, (0.55, 0.55, 0.38), 0.05), (3, WT, 0.10)):
        F = D['f'][D['f'][:, 4] == kd]
        V = []
        Q = []
        for i, (a_, b_, c_, d_, _) in enumerate(F):
            V += [(a_, b_, z), (c_, b_, z), (c_, d_, z), (a_, d_, z)]
            Q.append((4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3))
        mesh(f'田{kd}', V, Q, c)
    # Zhongnan Mountains: about 25 km south of the city, main peak 1800–1900 m above it
    import ground as G

    nx, ny = 260, 60
    x = np.linspace(-46000, 46000, nx)
    y = np.linspace(-20500, -46000, ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    s = np.clip((-20500 - yy) / 9000, 0, 1)
    s = s * s * (3 - 2 * s)
    h = G.fbm(xx / 7000, yy / 7000, 6, 4, 0.5)
    rd = 1 - np.abs(G.fbm(xx / 5200 + 9, yy / 5200, 5, 11, 0.52))
    z = s * (420 + 1500 * np.clip(rd, 0, 1.1) ** 2 + 520 * h)
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    mesh(
        '终南山',
        np.stack([xx, yy, z], -1).reshape(-1, 3),
        np.stack([i * ny + j, i * ny + j + 1, (i + 1) * ny + j + 1, (i + 1) * ny + j], 1).tolist(),
        (0.42, 0.46, 0.40),
    )
    log('built')
    bpy.ops.wm.save_as_mainfile(filepath=B, compress=False)


if not os.path.exists(B) or 'rebuild' in A:
    build()
else:
    bpy.ops.wm.open_mainfile(filepath=B)
sc = bpy.context.scene
Z = np.load(R + '/city/route24.npz')
p, u = Z['p'], Z['u']
cam = look.camera((0, 0, 10), (0, 10, 10), 24)
c = cam.data
c.clip_end = 90000
r = sc.render
r.engine = 'BLENDER_WORKBENCH'
r.resolution_x = W
r.resolution_y = W * 9 // 16
r.resolution_percentage = 100
r.image_settings.file_format = 'JPEG'
r.image_settings.quality = 90
sc.view_settings.view_transform = 'Standard'
sh = sc.display.shading
sh.light = 'STUDIO'
sh.color_type = 'MATERIAL'
sh.show_shadows = bool(True)
sh.shadow_intensity = 0.42
sh.show_cavity = True
sh.cavity_type = 'BOTH'
sh.show_object_outline = False
sh.show_specular_highlight = False
az, el = math.radians(246), math.radians(34)
sc.display.light_direction = (-math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))
sc.display.render_aa = '8'
if '近' in A:  # on low-flying segments keep only houses near the route so shadows stay affordable
    g = p[f0 : min(f1, len(p)) : 12]
    for o in bpy.data.objects:
        if 'rot' in getattr(o.data, 'attributes', {}) and not o.name.startswith('样_'):
            me = o.data
            n = len(me.vertices)
            q = np.empty(n * 3, 'f')
            me.vertices.foreach_get('co', q)
            q = q.reshape(-1, 3)
            at = {k: np.empty(n * 3, 'f') for k in ('rot', 'scl')}
            [me.attributes[k].data.foreach_get('vector', v) for k, v in at.items()]
            k = np.zeros(n, bool)
            for w in g:
                k |= np.hypot(q[:, 0] - w[0], q[:, 1] - w[1]) < max(420, 45 * w[2])
            me.clear_geometry()
            me.vertices.add(int(k.sum()))
            me.vertices.foreach_set('co', q[k].ravel())
            for nme, v in at.items():
                me.attributes.new(nme, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', v.reshape(-1, 3)[k].ravel())
            me.update()
    log('left', sum(len(o.data.vertices) for o in bpy.data.objects if 'rot' in getattr(o.data, 'attributes', {})))
wd = bpy.data.worlds.new('w')
sc.world = wd
wd.color = (0.52, 0.62, 0.72)
os.makedirs(R + '/out/grey', exist_ok=True)
from mathutils import Vector

for f in range(f0, min(f1, len(p)), st):
    if 'resume' in A and os.path.exists(R + f'/out/grey/{f:05d}.jpg'):
        continue
    low = p[f, 2] < 45
    sh.show_shadows = bool(low)
    sc.display.render_aa = 'FXAA' if low else '8'  # shadows cost the most time; skip them when too high to be seen
    c.clip_start = max(0.05, p[f, 2] * 0.02)
    cam.location = p[f]
    cam.rotation_euler = Vector(u[f]).to_track_quat('-Z', 'Y').to_euler()
    r.filepath = R + f'/out/grey/{f:05d}.jpg'
    t = time.time()
    bpy.ops.render.render(write_still=True)
    if (f - f0) // st % 40 == 0:
        log(f, 'frame %.2fs' % (time.time() - t))

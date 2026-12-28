"""Animated people: a full cycle of poses for every action in kit/anim is loaded into the scene; each frame only moves objects without changing meshes, so the city is not re-uploaded.
30 fps: each cycle is resampled to 30 frames (one pose per frame, none repeated or skipped); the schedule is data/crowd.npz (from scene/crowd.py). Walking has motion blur. Without a schedule, people in the base file become straight-line walkers, for speed tests.
"""

import bpy
import os
import math
import time
import json
import numpy as np
import look
from mathutils import Matrix

R = look.ROOT
OUT = R + '/kit/anim/'
PARK = Matrix.Translation((0, 0, -900.0))
IDLE = ('P_03', 'P_04', 'P_08', 'P_09', 'P_10', 'P_11', 'P_12', 'P_18', 'P_19')


def base(n):
    return n.split('.')[0]


def color_by_object(m):
    """Clothing colour used to come from the object random number; pooled objects are reused by different people and would flicker. Read the object colour instead: red channel for the top, green for trousers/skirt, blue for head cloth and shoes, alpha for skin."""
    if m.get('活') or not m.node_tree:
        return
    m['活'] = 1
    nt = m.node_tree
    n = m.name
    k = (
        'Alpha'
        if '皮肤' in n
        else 'Green' if any(c in n for c in '裤裙') else 'Blue' if any(c in n for c in '巾幞帽笠鞋履靴') else 'Red'
    )
    for l in list(nt.links):
        if l.from_node.bl_idname == 'ShaderNodeObjectInfo' and l.from_socket.name == 'Random':
            oi = l.from_node
            to = l.to_socket
            if k == 'Alpha':
                nt.links.new(oi.outputs['Alpha'], to)
            else:
                s = nt.nodes.new('ShaderNodeSeparateColor')
                nt.links.new(oi.outputs['Color'], s.inputs[0])
                nt.links.new(s.outputs[k], to)


DYE = dict(
    袍1=(
        (0.305, 0.236, 0.146),
        (0.185, 0.115, 0.074),
        (0.130, 0.172, 0.222),
        (0.175, 0.122, 0.080),
        (0.205, 0.092, 0.068),
    ),
    袍2=(
        (0.200, 0.195, 0.185),
        (0.355, 0.310, 0.240),
        (0.072, 0.102, 0.148),
        (0.060, 0.046, 0.037),
        (0.420, 0.380, 0.310),
    ),
    袍17=((0.355, 0.31, 0.24), (0.40, 0.32, 0.195), (0.150, 0.175, 0.196), (0.33, 0.275, 0.195), (0.205, 0.178, 0.146)),
)  # the most common walker types were all brown and grey: mix in blue-green, faded madder and white hemp


def redye():
    for n, c in DYE.items():
        m = bpy.data.materials.get(n + '_活')
        r = (
            [
                x
                for x in m.node_tree.nodes
                if x.type == 'VALTORGB'
                and x.color_ramp.interpolation == 'CONSTANT'
                and len(x.color_ramp.elements) == len(c)
            ]
            if m
            else []
        )
        for x in r[:1]:
            for e, q in zip(x.color_ramp.elements, c):
                e.color = (*q, 1)
        print('  recoloured', n, len(r))


def static_people():
    """Pull out the people in the base file and return [(kind, 4x4)]. Walking animals and lead ropes are removed too; the schedule has animated ones"""
    for o in [
        o
        for o in bpy.data.objects
        if base(o.name) == '缰绳'
        or o.instance_type == 'COLLECTION'
        and o.instance_collection
        and base(o.instance_collection.name) in ('A_camel_walk', 'A_ox_cart', 'A_donkey')
    ]:
        bpy.data.objects.remove(o)
    S = [
        o
        for o in bpy.data.objects
        if o.instance_type == 'COLLECTION' and o.instance_collection and base(o.instance_collection.name)[:2] == 'P_'
    ]
    q = [(base(o.instance_collection.name), np.array(o.matrix_world)) for o in S]
    [bpy.data.objects.remove(o) for o in S]
    return q


_T = {}


def nrm(k, X, ph, _c={}):
    """Vertex normals of the original model in this pose (angle-weighted, as in Blender). The reduced model uses them directly so shading is unchanged"""
    if (k, ph) in _c:
        return _c[k, ph]
    if k not in _T:
        z = np.load(f'{R}/data/lod/{k}_src.npz')
        _T[k] = z['cv'][z['T']]
    T = _T[k]
    a, b, c = (X[T[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    u = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)
    e = [u(b - a), u(c - b), u(a - c)]
    o = np.zeros_like(X)
    for i in range(3):
        w = np.arccos(np.clip(-(e[i] * e[i - 1]).sum(1), -1, 1))
        o += np.stack([np.bincount(T[:, i], n[:, j] * w, len(X)) for j in range(3)], 1)
    o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-20)
    len(_c) > 3 and _c.clear()
    _c[k, ph] = o.astype('f4')
    return _c[k, ph]


def lite(me, k, l):
    """Reduced model: all its vertices come from the original, so every walking pose can be taken directly; seams, materials and UVs are kept (made by out/v3/lod_make.py)"""
    z = np.load(f'{R}/data/lod/{k}.npz')
    T, m, sm = z[f'T{l}'], z[f'm{l}'], z[f's{l}']
    assert int(z['nv']) == len(me.vertices), k
    cv = np.empty(len(me.loops), 'i4')
    me.loops.foreach_get('vertex_index', cv)
    uv = np.empty(len(me.loops) * 2, 'f4')
    me.uv_layers[0].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    vs, I = np.unique(cv[T.ravel()], return_inverse=True)
    n = len(T)
    d = bpy.data.meshes.new(f'{k}_精{l}')
    d.vertices.add(len(vs))
    d.loops.add(n * 3)
    d.polygons.add(n)
    d.polygons.foreach_set('loop_start', np.arange(n) * 3)
    d.loops.foreach_set('vertex_index', I.ravel().astype('i4'))
    [d.materials.append(x) for x in me.materials]
    d.polygons.foreach_set('material_index', m)
    co = np.empty(len(me.vertices) * 3, 'f4')
    me.vertices.foreach_get('co', co)
    d.vertices.foreach_set('co', co.reshape(-1, 3)[vs].ravel())
    d.update(calc_edges=True)
    d.polygons.foreach_set('use_smooth', sm)
    d.uv_layers.new(name=me.uv_layers[0].name).data.foreach_set('uv', uv[T.ravel()].ravel())
    for a in me.attributes:
        if (
            a.domain != 'POINT'
            or a.name[0] == '.'
            or a.name == 'position'
            or a.data_type not in ('FLOAT', 'FLOAT_COLOR')
        ):
            continue
        c, q = (1, 'value') if a.data_type == 'FLOAT' else (4, 'color')
        x = np.empty(len(me.vertices) * c, 'f4')
        a.data.foreach_get(q, x)
        d.attributes.new(a.name, a.data_type, 'POINT').data.foreach_set(q, x.reshape(-1, c)[vs].ravel())
    d.update()
    return d, vs


class Live:
    LOD = (
        2.0,
        7.5,
        20.0,
        70.0,
    )  # distances for switching to the next LOD: errors of 1, 2.8, 6.5 and 22 mm, under half a pixel on screen
    STILL = False  # True = everyone frozen on one frame (for behind-the-scenes), no position keyframes
    HAIR = 95.0
    FUR = 95.0
    NEARI = 16.0  # how close hair and animal fur are drawn (farther they are under four pixels, no visible difference); how close standing people change pose every frame

    def __init__(s, plan, F, P, U, lens, W, far=1800.0):
        t = time.time()
        s.p = plan
        s.far = far
        s.P, s.U, s.L = P, U, lens
        s.W = W
        s.D = {}
        s.pool = {}
        s.hair = {}
        s.used = []
        s.col = bpy.data.collections.new('活人')
        bpy.context.scene.collection.children.link(s.col)
        need = {}
        hneed = {}
        s.use = {}
        s.F = list(F)
        for f in F:
            c = {}
            h = {}
            for k, ph, M, near, _, r, v, l in s.at(f):
                g = (ph, l)
                i = c.get((k, g), 0)
                c[k, g] = i + 1
                s.use.setdefault((0, k, g, i), []).append((f, M[:3, 3], v, r))
                if near and s.D[k]['hair']:
                    fv = s.D[k]['FV'] is not None
                    q = (k, ph if fv else 0)
                    j = h.get(q, 0)
                    h[q] = j + 1
                    s.use.setdefault((1, *q, j), []).append((f, (M if fv else M @ s.D[k]['H'][ph])[:3, 3], v, r))
            for q, v in c.items():
                need[q] = max(need.get(q, 0), v)
            for q, v in h.items():
                hneed[q] = max(hneed.get(q, 0), v)
        mats = {}
        own = {}
        mine = {}
        for m in list(bpy.data.materials):
            mats.setdefault(base(m.name), m)
        for n, m in list(mats.items()):
            if m.node_tree and any(
                l.from_node.bl_idname == 'ShaderNodeObjectInfo' and l.from_socket.name == 'Random'
                for l in m.node_tree.links
            ):
                own[n] = m
        kinds = sorted({k for k, _ in need})
        nm = nv = 0
        for k in kinds:
            old = set(bpy.data.materials)
            with bpy.data.libraries.load(f'{OUT}{k}.blend', link=False) as (a, b):
                b.objects = a.objects
            me = [o for o in b.objects if o.type == 'MESH'][0]
            hr = [o for o in b.objects if o.type != 'MESH']
            V = s.D[k]['V']
            for o in b.objects:
                for i, x in enumerate(o.data.materials):
                    if not x:
                        continue
                    n = base(x.name)
                    c = n.endswith('_活') and n or n
                    if (
                        n in own
                    ):  # per-object random materials: animated people get their own copies, goods elsewhere are unaffected
                        if n not in mine:
                            mine[n] = own[n].copy()
                            mine[n].name = n + '_活'
                        o.data.materials[i] = mine[n]
                    elif n in mats:
                        o.data.materials[i] = mats[n]
                    else:
                        mats[n] = x
                        print('  new materials', x.name)
            B = {0: (me.data, None)}
            for q, g in sorted(q for q in need if q[0] == k):
                ph, l = g
                if l not in B:
                    B[l] = lite(me.data, k, l)
                d = B[l][0].copy()
                d.vertices.foreach_set('co', (V[ph] if B[l][1] is None else V[ph][B[l][1]]).ravel())
                if l:
                    d.attributes.new('custom_normal', 'FLOAT_VECTOR', 'POINT').data.foreach_set(
                        'vector', nrm(k, V[ph], ph)[B[l][1]].ravel()
                    )
                d.update()
                nm += 1
                nv += len(d.vertices)
                s.pool[k, g] = [
                    s.obj(f'{k}_{ph}_{l}', d) for _ in range(max(2, need[k, g]))
                ]  # at least two users: the renderer bakes positions into the vertices of a single-user mesh
            if hr and s.D[k]['FV'] is None:
                s.hair[k, 0] = [s.obj(k + '_发', hr[0].data) for _ in range(max(2, hneed.get((k, 0), 0)))]
            elif hr:  # animal fur deforms with the body, one copy per pose
                for (q, ph), c in hneed.items():
                    if q == k:
                        d = hr[0].data.copy()
                        d.attributes['position'].data.foreach_set('vector', s.D[k]['FV'][ph].ravel())
                        s.hair[k, ph] = [s.obj(f'{k}_毛{ph}', d) for _ in range(max(2, c))]
            bpy.data.objects.remove(me)
            [bpy.data.objects.remove(o) for o in hr]
        for m in {x for v in s.pool.values() for o in v[:1] for x in o.data.materials if x} | {
            x for v in s.hair.values() for o in v[:1] for x in o.data.materials if x
        }:
            color_by_object(m)
        for (
            m
        ) in bpy.data.materials:  # animal fur looked frosted against the light: tone down the white surface reflection
            for x in (m.node_tree.nodes if m.name.startswith('M_fur') and m.node_tree else []):
                if x.type == 'BSDF_HAIR_PRINCIPLED':
                    x.model = 'HUANG'
                    x.inputs['IOR'].default_value = 1.4
                    x.inputs['Roughness'].default_value = 0.6
                    for q, v in (('Reflection', 0.22), ('Transmission', 0.5), ('Secondary Reflection', 0.6)):
                        x.inputs[q].default_value = v
                if x.type == 'MAP_RANGE' and abs(x.inputs['To Min'].default_value - 0.78) < 0.01:
                    x.inputs['To Min'].default_value = 0.52
                    x.inputs['To Max'].default_value = 0.84
        redye()
        s.STILL or s.move()
        print(
            f'live people: {len(kinds)} kinds {nm} meshes {nv/1e6:.1f} million points {sum(map(len,s.pool.values()))} slots, hair {sum(map(len,s.hair.values()))} {time.time()-t:.1f}s',
            flush=True,
        )

    def obj(s, n, d):
        o = bpy.data.objects.new(n, d)
        o.matrix_world = PARK
        s.col.objects.link(o)
        return o

    def move(s):
        """Keyframe the positions of walking objects (one before and one after each frame) so the renderer knows their motion while the shutter is open"""
        n = 0
        for (h, k, ph, i), u in s.use.items():
            if min(q[3] for q in u) > 60 or max(np.abs(q[2]).max() for q in u) < 1e-5:
                continue
            o = (s.hair if h else s.pool)[k, ph][i]
            T = []
            C = []
            I = []
            last = None
            for f, p, v, r in u:
                if last is not None and f > last + 1:
                    T.append(last + 0.45)
                    C.append((0, 0, -900.0))
                    I.append(0)
                if last is None:
                    T.append(f - 0.5)
                    C.append((0, 0, -900.0))
                    I.append(0)
                T += [f - 0.4, f + 0.4]
                C += [p - 0.4 * v, p + 0.4 * v]
                I += [1, 0]
                last = f
            T.append(last + 0.45)
            C.append((0, 0, -900.0))
            I.append(0)
            a = bpy.data.actions.new('走')
            sl = a.slots.new('OBJECT', '走')
            cb = a.layers.new('走').strips.new(type='KEYFRAME').channelbag(sl, ensure=True)
            C = np.array(C, float)
            T = np.array(T, float)
            for d in range(3):
                fc = cb.fcurves.new('location', index=d)
                kp = fc.keyframe_points
                kp.add(len(T))
                kp.foreach_set('co', np.stack([T, C[:, d]], 1).ravel())
                kp.foreach_set('interpolation', I)
                fc.update()
            o.animation_data_create()
            o.animation_data.action = a
            o.animation_data.action_slot = sl
            n += 1
        print('with motion blur', n)

    def kind(s, k):
        if k not in s.D:
            z = np.load(f'{OUT}{k}.npz')
            N = int(z['N'])
            h = int(z['hold'])
            N3 = max(1, round(N * h * 1.25))
            t = np.arange(N3) * N / N3
            i = t.astype(int)
            w = (t - i)[:, None, None].astype('f4')

            def cyc(a):  # the cycle wraps around; cubic interpolation to 30 frames
                if N == 1:
                    return a
                a = a.astype('f4')
                g = lambda o: a[(i + o) % N]
                p, q, r, u = g(-1), g(0), g(1), g(2)
                return q + 0.5 * w * (r - p + w * (2 * p - 5 * q + 4 * r - u + w * (3 * (q - r) + u - p)))

            H = cyc(z['H']).astype(float) if 'H' in z and N > 1 else z['H'] if 'H' in z else None
            s.D[k] = dict(
                V=cyc(z['V']),
                H=H,
                FV=cyc(z['FV']) if 'FV' in z and z['FV'].size else None,
                N=N3,
                v=float(z['v']),
                hold=h,
            )
            s.D[k]['hair'] = s.D[k]['H'] is not None or s.D[k]['FV'] is not None
        return s.D[k]

    @staticmethod
    def step(N, r):
        """The farther away, the sparser the stored poses (position still updates every frame). A person is 136 px tall at 16 m, 24 px at 90 m, 7 px at 300 m. Levels nest, so switching does not pop"""
        if N >= 100:
            return 1 if r < 8 else 2 if r < 16 else 4 if r < 90 else 20 if r < 300 else N  # standing, moves slowly
        return 1 if r < 16 or N < 2 else 2 if r < 90 else 4 if r < 300 else 8

    def at(s, f):
        """Who to draw this frame: (kind, copy index, 4x4, hair or not, colour, distance, distance per frame)"""
        p, u = s.P[f], s.U[f]
        L = float(s.L[f]) if s.L is not None else 24.0
        t = 36.0 / L / 2
        A = s.p
        on = np.flatnonzero((A['f0'] <= f) & (A['f1'] > f))
        e = A['o'][on] + f - A['f0'][on]
        X = A['X'][e]
        g0 = A['o'][on]
        g1 = g0 + A['f1'][on] - A['f0'][on] - 1
        a_, b_ = np.maximum(e - 1, g0), np.minimum(e + 1, g1)
        vel = (A['X'][b_][:, :3].astype(float) - A['X'][a_][:, :3]) / np.maximum(b_ - a_, 1)[:, None]
        d = X[:, :3] + [0, 0, 0.9] - p
        r = np.linalg.norm(d, axis=1)
        fw = d @ u
        rt = np.array([u[1], -u[0], 0])
        rt /= max(np.linalg.norm(rt), 1e-6)
        up = np.cross(rt, u)
        m = 12.0
        k = (r < s.far) & (
            (r < 14) | ((fw > -2) & (np.abs(d @ rt) < fw * t + m) & (np.abs(d @ up) < fw * t * 9 / 16 + m))
        )
        for i, x, q, v in zip(on[k], X[k], r[k], vel[k]):
            n = str(A['kind'][i])
            D = s.kind(n)
            ph = int((f + A['ph'][i]) % D['N'])
            ph -= ph % s.step(D['N'], q)
            a = x[3]
            c, z = math.cos(a), math.sin(a)
            g = A['sc'][i]
            M = np.array([[c * g, -z * g, 0, x[0]], [z * g, c * g, 0, x[1]], [0, 0, g, x[2]], [0, 0, 0, 1.0]])
            yield n, ph, M, q < (s.FUR if D['FV'] is not None else s.HAIR), A['col'][i], q, v, (
                sum(q * min(1.0, 24.0 / L) >= x for x in s.LOD) if n[0] in 'PA' else 0
            )

    def place(s, f):
        for o in s.used:
            o.matrix_world = PARK
        s.used = []
        c = {}
        h = {}
        n = 0
        for k, ph, M, near, col, _, _, l in s.at(f):
            w = (k, (ph, l))
            i = c.get(w, 0)
            c[w] = i + 1
            o = s.pool[w][i]
            o.matrix_world = Matrix(M.tolist())
            o.color = col
            s.used.append(o)
            n += 1
            if near and s.D[k]['hair']:
                fv = s.D[k]['FV'] is not None
                g = (k, ph if fv else 0)
                if g in s.hair:
                    j = h.get(g, 0)
                    h[g] = j + 1
                    o = s.hair[g][j]
                    o.matrix_world = Matrix((M if fv else M @ s.D[k]['H'][ph]).tolist())
                    s.used.append(o)
        return n


def straight(Q, P, F, seed=5):
    """For speed tests: standing people stay put; walkers move in a straight line, passing their base-file position at the moment the camera is closest."""
    r = np.random.default_rng(seed)
    K = []
    X = []
    ph = []
    sc = []
    f0, f1 = min(F), max(F) + 1
    n = f1 - f0
    for k, M in Q:
        g = float(np.linalg.norm(M[:3, 2]))
        a = math.atan2(M[1, 0], M[0, 0])
        x = np.repeat(np.array([[*M[:3, 3], a]], 'f'), n, 0)
        if k not in IDLE:
            v = float(np.load(f'{OUT}{k}.npz')['v']) * g
            t = np.arange(n) - n / 2
            x[:, 0] += math.sin(a) * v * t
            x[:, 1] -= math.cos(a) * v * t
        K.append(k)
        X.append(x)
        ph.append(int(r.integers(0, 9999)))
        sc.append(g)
    m = len(K)
    return dict(
        kind=np.array(K),
        f0=np.full(m, f0),
        f1=np.full(m, f1),
        o=np.arange(m) * n,
        X=np.concatenate(X),
        ph=np.array(ph),
        sc=np.array(sc, 'f'),
        col=r.uniform(size=(m, 4)).astype('f'),
    )

"""Animal walk cycles: camel (pacing gait), ox cart (four hooves in turn, wheels rolling with it), donkey (the model's own walk action).
Each is baked into one loop of poses with constant point order, same format as ppl_anim: kit/anim/A_xx.blend (动_ body and load, 毛_ fur) + A_xx.npz (V, FV).
Usage: tools/bl.sh lib/anim_beasts.py camel|ox|donkey|rope"""

import bpy
import sys
import os
import math
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_animals_body as B
import kit_animals_quad as Q
import look

sys.path.insert(0, __import__('ppl_cloth')._L)
from scipy.spatial import cKDTree as KD

R = look.ROOT
OUT = R + '/kit/anim/'
VEL = 0.52 * 2 / 27  # Distance per frame (m): same speed as the person leading the animal
SP = dict(
    camel=dict(
        col='A_camel_walk',
        body='camel_walk',
        bones=B.BONES,
        N=54,
        duty=0.60,
        cf=0.05,
        ch=0.10,
        dz=-0.045,
        lift=(0.15, 0.12),
        off=dict(hL=0.0, fL=-0.10, hR=0.5, fR=0.40),
        roll=2.2,
        bob=0.012,
        hum=0.97,
        fl=0.20,
        hflex=0.14,
        tx=0.17,
        nod=2.4,
        thin=(0.55, 0.30),
        fur=6,
    ),
    ox=dict(
        col='A_ox_cart',
        body='ox',
        bones=Q.BO,
        N=35,
        duty=0.66,
        cf=0.06,
        ch=0.06,
        dz=-0.02,
        lift=(0.09, 0.08),
        off=dict(hL=0.0, fL=-0.27, hR=0.5, fR=0.23),
        roll=0.8,
        bob=0.006,
        hum=0.97,
        fl=0.20,
        hflex=0.12,
        tx=0.13,
        nod=1.5,
        thin=(0.5, 0.35),
        fur=9,
    ),
)
LEG = dict(
    f=('scap', 'hum', 'rad', 'mc', 'ft', 'sho', 'elb', 'car', 'fet', 'toe'),
    h=('', 'fem', 'tib', 'mt', 'hft', 'hip', 'sti', 'hoc', 'hfe', 'hto'),
)


def rx(d, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([d[0], c * d[1] - s * d[2], s * d[1] + c * d[2]])


def rows(o):
    x = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get('co', x)
    return x.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]


def ik(T, F, a, b, side):
    """Planar two-segment chain: from T to F, first segment length a, second b, joint bulging toward side (+1 back, -1 forward). Coordinates (y,z)"""
    v = F - T
    d = np.linalg.norm(v)
    d = np.clip(d, abs(a - b) + 1e-3, a + b - 1e-3)
    e = v / np.linalg.norm(v)
    c = np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1)
    n = np.array([-e[1], e[0]])
    n = n if n[0] * side > 0 else -n
    return T + a * (c * e + math.sqrt(1 - c * c) * n)


def pyc(ph, xs, ys):
    x = np.r_[np.array(xs) - 1, xs, np.array(xs) + 1]
    y = np.tile(ys, 3)
    return float(np.interp(ph % 1, x, y))


def cycle(p, J, V0):
    """-> per step (bone directions, root translation, root rotation, how high each leg should be off the ground)"""
    out = []
    N = p['N']
    L = VEL * N * p['duty']
    d = p['duty']
    miss = 0
    for k in range(N):
        t = k / N
        w = 2 * np.pi * t
        ro = math.radians(p['roll']) * math.sin(w + 0.9)
        pit = math.radians(0.5) * math.sin(2 * w)
        Rr = np.array(B.rot((0, 0, 1), (math.sin(ro), math.sin(pit), math.cos(ro))))
        ya = math.radians(0.8) * math.sin(w)
        Rr = np.array([[math.cos(ya), -math.sin(ya), 0], [math.sin(ya), math.cos(ya), 0], [0, 0, 1]]) @ Rr
        c = np.array([0, 0.3, J['mid'][2]])
        pel = np.array(J['pel'])
        root = c + Rr @ (pel - c) - pel + [0.012 * math.sin(w + 0.9), 0, p['dz'] + p['bob'] * math.cos(2 * w + 0.6)]
        W = lambda n: Rr @ (np.array(J[n]) - pel) + pel + root
        D = {}
        clr = {}
        for leg, o in p['off'].items():
            f = leg[0] == 'f'
            s = leg[1]
            sc, l1, l2, l3, l4, n0, n1, n2, n3, n4 = [(q + s if q else '') for q in LEG[leg[0]]]
            ph = (t - o) % 1 if False else (t + (-o)) % 1
            g = lambda a, b: np.linalg.norm(np.array(J[a]) - J[b])
            A, Bq, C, E = g(n0, n1), g(n1, n2), g(n2, n3), g(n3, n4)
            sx = 1 if s == 'L' else -1
            if ph < d:
                y = -L / 2 + L * ph / d
                z = 0.0
                q = 0.0
            else:
                q = (ph - d) / (1 - d)
                h0, h1, m = L / 2, -L / 2, L / d * (1 - d)
                y = (
                    (2 * q**3 - 3 * q * q + 1) * h0
                    + (q**3 - 2 * q * q + q) * m
                    + (-2 * q**3 + 3 * q * q) * h1
                    + (q**3 - q * q) * m
                )
                z = p['lift'][0 if f else 1] * math.sin(math.pi * q**0.85)
            clr[leg] = z
            top = W(n0)
            if f:  # Shoulder blades swing fore and aft with the legs
                a = math.radians(pyc(ph, [0, d * 0.5, d, (1 + d) / 2], [-9, 0, 9, 2]))
                sd = Rr @ (np.array(J[n0]) - J[sc])
                sd = rx(sd, a)
                D[sc] = sd
                top = W(sc) + sd
            yc = J['shoL'][1] * 0.5 + J['shoR'][1] * 0.5 + p['cf'] if f else (J['hipL'][1] + J['hipR'][1]) / 2 + p['ch']
            e0 = -30.0 if f else -32.0
            el = math.radians(
                pyc(
                    ph,
                    [0, 0.1, d - 0.17, d, d + (1 - d) * 0.35, d + (1 - d) * 0.8],
                    [e0 + 6, e0, e0 - 6, e0 - 42, e0 - 58, e0 - 6],
                )
            )
            toe = np.array([yc + y - 0.06, z + p['toe'][leg]])
            fet = toe + E * np.array([math.cos(el), -math.sin(el)])
            T2 = top[1:]
            bump = math.sin(math.pi * q**0.75) ** 1.1 if ph >= d else 0.0
            full = (Bq + C) * 0.996
            dist = np.linalg.norm(fet - T2)
            if f:
                r = full * (1 - p['fl'] * bump)
                r = np.clip(r, dist - A * 0.985, full)
            else:
                r = np.clip(max((Bq + C) * (p['hum'] - 0.03 - p['hflex'] * bump), dist - A * 0.975), 0, full)
            r = max(r, abs(dist - A) + 0.01) if dist > A else r
            r = min(r, full)
            el_ = ik(T2, fet, A, r, 1 if f else -1)
            miss = max(miss, np.linalg.norm(fet - T2) - (A + r))
            mid = ik(el_, fet, Bq, C, -1 if f else 1)
            foot = mid + (fet - mid) / np.linalg.norm(fet - mid) * C
            zt = T2[1]
            zz = lambda y_z: sx * p['tx'] + (top[0] - sx * p['tx']) * np.clip((y_z[1] - 0.1) / (zt - 0.1), 0, 1)
            P = [top] + [np.array([zz(q_), *q_]) for q_ in (el_, mid, foot)]
            D[l1] = P[1] - P[0]
            D[l2] = P[2] - P[1]
            D[l3] = P[3] - P[2]
            D[l4] = np.array([sx * 0.12, -math.cos(el), math.sin(el)])
        nd = p['nod']
        bn = {b[0]: b for b in p['bones']}
        for n, am, pz in (
            ('nk1', 0.8, 0.0),
            ('nk2', 1.0, 0.3),
            ('nk3', -0.5, 0.6),
            ('nk4', -0.8, 0.8),
            ('head', -0.9, 1.0),
            ('tl1', 2.5, 0.5),
            ('tl2', 5.0, 1.0),
            ('tl3', 6.0, 1.5),
        ):
            if n in bn:
                v = np.array(J[bn[n][2]]) - J[bn[n][1]]
                v = rx(v, math.radians(nd * am * 0.8) * math.sin(2 * w + pz))
                a = math.radians(nd * (3.0 if n[:2] == 'tl' else 0.35) * (1 if n[:2] == 'tl' else 0.7)) * math.sin(
                    w + pz
                )
                D[n] = np.array(
                    [
                        (
                            math.cos(a) * v[0] - math.sin(a) * v[1]
                            if n[:2] != 'tl'
                            else v[0] + math.sin(a) * np.linalg.norm(v)
                        ),
                        math.sin(a) * v[0] + math.cos(a) * v[1] if n[:2] != 'tl' else v[1],
                        v[2],
                    ]
                )
        out.append(({n: v / np.linalg.norm(v) for n, v in D.items()}, root, Rr, clr))
    print('  out of reach by at most %.3f m' % max(miss, 0), flush=True)
    return out


def thin(o, k):
    if k >= 1:
        return
    m = o.modifiers.new('减', 'DECIMATE')
    m.ratio = k
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        bpy.ops.object.modifier_apply(modifier=m.name)


def fur(o, step, Mw):
    """Thin the fur to 1/step and thicken what's left. Returns new curves data, point positions, and for each point the root of its strand"""
    d = o.data
    n = len(d.curves)
    q = np.empty(n, 'i')
    d.curves.foreach_get('points_length', q)
    st = np.r_[0, np.cumsum(q)[:-1]]
    pt = len(d.points)
    x = np.empty(pt * 3)
    d.attributes['position'].data.foreach_get('vector', x)
    x = x.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
    r = np.empty(pt)
    d.attributes['radius'].data.foreach_get('value', r)
    rng = np.random.default_rng(3)
    keep = np.flatnonzero(rng.uniform(size=n) < 1 / step)
    idx = np.concatenate([np.arange(st[i], st[i] + q[i], 2 if q[i] >= 7 else 1) for i in keep])
    m = np.array([len(range(0, q[i], 2 if q[i] >= 7 else 1)) for i in keep])
    cu = bpy.data.hair_curves.new('毛')
    cu.add_curves(m.tolist())
    for k in ('hroot', 'htip'):
        a = np.empty(n * 4, 'f')
        d.attributes[k].data.foreach_get('color', a)
        (cu.attributes.get(k) or cu.attributes.new(k, 'FLOAT_COLOR', 'CURVE')).data.foreach_set(
            'color', a.reshape(-1, 4)[keep].ravel()
        )
    (cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT')).data.foreach_set(
        'value', (r[idx] * step**0.5 * 1.12).astype('f')
    )
    cu.materials.append(d.materials[0])
    X = x[idx]
    root = np.repeat(X[np.r_[0, np.cumsum(m)[:-1]]], m, 0)
    cu.attributes['position'].data.foreach_set('vector', X.astype('f').ravel())
    return cu, X, root


def join(M, name):
    new = []
    for i, o in enumerate(M):
        me = o.data
        a = me.attributes.new('src', 'INT', 'POINT')
        a.data.foreach_set('value', np.arange(o['n0'], o['n0'] + len(me.vertices), dtype=np.int32))
        L = me.uv_layers
        act = next((l.name for l in L if l.active_render), None)
        if act and act != 'UVMap':
            if 'UVMap' in L:
                L['UVMap'].name = 'UV旧'
            me.uv_layers[act].name = 'UVMap'
        new.append(o)
    with bpy.context.temp_override(
        active_object=new[0], object=new[0], selected_objects=new, selected_editable_objects=new
    ):
        bpy.ops.object.join()
    q = new[0]
    q.name = q.data.name = '动_' + name
    src = np.empty(len(q.data.vertices), np.int32)
    q.data.attributes['src'].data.foreach_get('value', src)
    q.data.attributes.remove(q.data.attributes['src'])
    if 'UVMap' in q.data.uv_layers:
        q.data.uv_layers['UVMap'].active_render = True
    return q, src


def save(name, q, V, cu, FV, v, **kw):
    q.data.vertices.foreach_set('co', V[0].astype('f').ravel())
    q.data.update()
    q.matrix_world = np.eye(4).tolist()
    keep = {q}
    if cu:
        h = bpy.data.objects.new('毛_' + name, cu)
        bpy.context.scene.collection.objects.link(h)
        keep.add(h)
    np.savez_compressed(
        OUT + name + '.npz',
        V=V.astype('f'),
        FV=FV.astype('f') if FV is not None else np.zeros((0,)),
        N=len(V),
        v=v,
        hold=1,
        **kw,
    )
    bpy.data.libraries.write(OUT + name + '.blend', keep, path_remap='ABSOLUTE', fake_user=True)
    print(
        f'  {name} {len(V)} poses {V.shape[1]} points {sum(len(x.vertices)-2 for x in q.data.polygons)} triangles, fur {0 if FV is None else FV.shape[1]} points v={v*24:.2f}m/s',
        flush=True,
    )


def open_(col):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(R + '/kit/animals.blend', link=False) as (a, b):
        b.collections = [col]
    c = b.collections[0]
    bpy.context.scene.collection.children.link(c)
    bpy.context.view_layer.update()
    return c


def quad(k):
    p = SP[k]
    c = open_(p['col'])
    z = np.load(f'{B.WK}{k}_walk.npz', allow_pickle=True)
    V0, J, W0 = z['V'], {a: np.array(b) for a, b in z['J'].item().items()}, z['W']
    O = {o.name: o for o in c.objects}
    body = O[p['body']]
    T = np.array(body.matrix_world)[:3, 3]
    assert np.abs(rows(body) - T - V0).max() < 0.03, 'point order differs'
    BN = [b[0] for b in p['bones']]
    bi = {n: i for i, n in enumerate(BN)}
    kd = KD(V0)
    p['toe'] = {l: J[LEG[l[0]][9] + l[1]][2] for l in p['off']}
    M = [o for o in c.objects if o.type == 'MESH']
    X = []
    WW = []
    n0 = 0
    wheel = None
    trunk = [i for i, n in enumerate(BN) if n[:2] not in ('nk', 'he')]
    for o in M:
        if o == body:
            thin(o, p['thin'][0])
        elif len(o.data.vertices) > 5000:
            thin(o, p['thin'][1])
        x = rows(o) - T
        o['n0'] = n0
        n0 += len(x)
        i = kd.query(x)[1]
        w = W0[i].copy()
        if 'load' in o.name or 'gear' in o.name:
            s = w[:, trunk].sum(1)
            w[:, trunk] = 0
            w[:, bi['spB']] = s
            far = (
                smooth(x[:, 1], J['nk2'][1] + 0.05, J['nk1'][1] + 0.25)[:, None]
                if k == 'camel'
                else (x[:, 1] > J['nk1'][1] - 0.02)[:, None] * 1.0
            )
            e = np.zeros(len(BN))
            e[bi['spB']] = 1
            w = w * (1 - far) + e * far
            if k == 'ox':  # The cart is rigid: pull the wheels out and spin them separately
                AY = 2.30
                RW = 0.76
                hub = (np.abs(np.abs(x[:, 0] - x[:, 0].mean() * 0) - 0.70) < 0.24) & (
                    np.hypot(x[:, 1] - AY, x[:, 2] - RW) < RW + 0.03
                )
                wheel = (o['n0'], o, hub, AY, RW)
        elif 'eye' in o.name or 'horn' in o.name:
            w[:] = 0
            w[:, bi['head']] = 1
        X.append(x)
        WW.append(w)
    if wheel:  # Find wheels by connected parts: a part counts only if it lies entirely inside the wheel cylinder
        n_, o, hub, AY, RW = wheel
        m = len(hub)
        e = np.array([v for q in o.data.edges for v in q.vertices]).reshape(-1, 2)
        import scipy.sparse as S

        _, lab = S.csgraph.connected_components(S.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), False)
        allin = np.ones(lab.max() + 1)
        np.minimum.at(allin, lab, hub * 1.0)
        wh = np.flatnonzero(allin[lab] > 0) + n_
        print('  wheel points', len(wh), '/', m, flush=True)
    F_ = [o for o in c.objects if o.type == 'CURVES' and 'fur' in o.name][0]
    Mw = np.array(F_.matrix_world)
    Mw[:3, 3] -= T
    cu, FX, root = fur(F_, p['fur'], Mw)
    nb = n0
    X = np.concatenate(X + [FX])
    WW = np.concatenate(WW + [W0[kd.query(root)[1]]])
    WW /= WW.sum(1, keepdims=True)
    C = cycle(p, J, V0)
    leg = {l: WW[:, [bi[q + l[1]] for q in LEG[l[0]][1:5]]].sum(1) for l in p['off']}
    ft = {l: (WW[:, bi[LEG[l[0]][4] + l[1]]] > 0.6) & (np.arange(len(X)) < nb) for l in leg}
    Vs = []
    slip = []
    for D, root_, Rr, clr in C:
        Y, _ = B.pose(X, WW, J, D, root_, Rr, p['bones'])
        for l in leg:  # Set each hoof sole at its target height, blending the difference upward from the hoof
            e = clr[l] - np.percentile(Y[ft[l], 2], 1.5)
            top = J['elb' + l[1]][2] if l[0] == 'f' else J['sti' + l[1]][2]
            Y[:, 2] += e * np.clip((top - Y[:, 2]) / top, 0, 1) * leg[l]
            slip.append(e)
        Y[:nb, 2] = np.maximum(Y[:nb, 2], 0) if k == 'camel' else Y[:nb, 2]
        if wheel:
            a = round(VEL * p['N'] / wheel[4] / (2 * math.pi / 18)) * (2 * math.pi / 18) * len(Vs) / p['N']
            q = X[wh] - [0, wheel[3], wheel[4]]
            ca, sa = math.cos(a), math.sin(a)
            Y[wh] = np.c_[q[:, 0], ca * q[:, 1] - sa * q[:, 2], sa * q[:, 1] + ca * q[:, 2]] + [0, wheel[3], wheel[4]]
        Vs.append(Y + T)
    slip = np.array(slip).reshape(len(C), -1)
    print(
        '  ground contact moved, mm',
        (slip * 1000).round().astype(int).min(0),
        (slip * 1000).round().astype(int).max(0),
        list(leg),
        flush=True,
    )
    Vs = np.array(Vs)
    q, src = join(M, 'A_' + k)
    V = Vs[:, :nb][:, src]
    FV = Vs[:, nb:]
    print('  wheel seam', round((VEL * p['N'] / wheel[4]) / (2 * math.pi / 18), 3) if wheel else '', flush=True)
    save(
        'A_' + k,
        q,
        V,
        cu,
        FV,
        VEL,
        nos=np.array(
            [
                (B.pose(np.array([J['nos']]), np.eye(len(BN))[[bi['head']]], J, D, r, Rr, p['bones'])[0][0] + T)
                for D, r, Rr, _ in C
            ]
        ),
    )


smooth = B.smooth


def donkey():
    c = open_('A_donkey')
    z = np.load(B.WK + 'donkey_walk8.npz', allow_pickle=True)
    V0 = z['V']
    X_ = z['X'].item()
    O = {o.name: o for o in c.objects}
    T = np.array(O['donkey'].matrix_world)[:3, 3]
    assert np.abs(rows(O['donkey']) - T - V0).max() < 0.03
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=B.SRC + 'd839c0/m.glb')
    new = [o for o in bpy.data.objects if o not in before]
    sc = bpy.context.scene
    arm = [o for o in new if o.type == 'ARMATURE'][0]
    act = [a for a in bpy.data.actions if a.name.lower().startswith('walk')][0]
    arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    arm.animation_data.action = act
    arm.animation_data.action_slot = act.slots[0]
    o = [o for o in new if o.type == 'MESH' and len(o.data.vertices) > 2000][0]
    sc.frame_set(8)
    dg = bpy.context.evaluated_depsgraph_get()
    BN = [b.name for b in arm.data.bones]
    pm = lambda: np.array([np.array(arm.matrix_world @ arm.pose.bones[n].matrix) for n in BN])
    P8 = pm()
    jn = {n: P8[i][:3, 3] for i, n in enumerate(BN)}
    S = Q.SDK
    cc = np.median([jn[n] - np.array(v) / S for n, v in X_['J'].items() if n in jn], 0)
    P, Fp = B.arrays(o.evaluated_get(dg).data)
    Mw = np.array(o.matrix_world)
    P = ((P @ Mw[:3, :3].T + Mw[:3, 3]) - cc) * S
    G = {g.index: BN.index(g.name) for g in o.vertex_groups if g.name in BN}
    Wp = np.zeros((len(P), len(BN)))
    for v in o.data.vertices:
        for g in v.groups:
            if g.group in G:
                Wp[v.index, G[g.group]] += g.weight
    print('  alignment error', np.abs(KD(P).query(V0[::50])[0]).mean().round(4), flush=True)
    body = O['donkey']
    (Wb,) = Q.surfmap(P, Fp, V0, Wp)
    Wb /= np.maximum(Wb.sum(1, keepdims=True), 1e-9)
    me_e = np.array([v for e in body.data.edges for v in e.vertices]).reshape(-1, 2)
    import scipy.sparse as SS

    A = SS.csr_matrix((np.ones(len(me_e)), (me_e[:, 0], me_e[:, 1])), (len(V0),) * 2)
    A = A + A.T
    A = SS.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(10):
        Wb = 0.5 * Wb + 0.5 * (A @ Wb)
    kd = KD(V0)
    M = [o_ for o_ in c.objects if o_.type == 'MESH']
    X = []
    W = []
    n0 = 0
    neck = [i for i, n in enumerate(BN) if Q.dk_group(n) in ('neck', 'head', 'jaw', 'ear')]
    head = [i for i, n in enumerate(BN) if Q.dk_group(n) == 'head']
    sp = int(np.argmax(Wb[(np.abs(V0[:, 1]) < 0.15) & (V0[:, 2] > V0[:, 2].max() * 0.45)].sum(0)))
    print('  spine', BN[sp], flush=True)
    for o_ in M:
        if o_ == body:
            thin(o_, 0.55)
        elif len(o_.data.vertices) > 5000:
            thin(o_, 0.35)
        x = rows(o_) - T
        o_['n0'] = n0
        n0 += len(x)
        w = Wb[kd.query(x)[1]].copy()
        if 'gear' in o_.name:
            e = np.zeros(len(BN))
            e[sp] = 1
            far = smooth(x[:, 1], -0.62, -0.42)[:, None]
            w = w * (1 - far) + e * far
        elif 'eye' in o_.name:
            w = np.repeat(w.mean(0)[None], len(w), 0)
        X.append(x)
        W.append(w)
    F_ = O['donkey_fur']
    m4 = np.array(F_.matrix_world)
    m4[:3, 3] -= T
    cu, FX, root = fur(F_, 7, m4)
    nb = n0
    X = np.concatenate(X + [FX])
    W = np.concatenate(W + [Wb[kd.query(root)[1]]])
    W /= W.sum(1, keepdims=True)
    iP = np.linalg.inv(P8)
    f0, f1 = act.frame_range
    Q0 = X / S + cc

    def at(f):
        sc.frame_set(int(f), subframe=f - int(f))
        D = pm() @ iP
        Y = np.einsum('vn,nij,vj->vi', W, D[:, :3, :3], Q0, optimize=True) + W @ D[:, :3, 3]
        return (Y - cc) * S

    hf = [i for i, n in enumerate(BN) if Q.dk_group(n) in ('fhoof', 'hhoof')]
    pr = np.linspace(f0, f1, 49)[:-1]
    tr = []
    for f in pr:
        sc.frame_set(int(f), subframe=f - int(f))
        tr.append((pm()[hf][:, :3, 3] - cc) * S)
    tr = np.array(tr)
    vy = (np.roll(tr, -1, 0) - np.roll(tr, 1, 0))[:, :, 1] / 2
    low = tr[:, :, 2] < np.percentile(tr[:, :, 2], 35, axis=0) + 0.012
    sv = np.median(vy[low])
    stride = sv * 48
    N = int(round(stride / VEL))
    print(f'  source cycle travels {stride:.2f} m ({f1-f0:.1f} frames) -> {N} poses', flush=True)
    N = max(20, min(N, 40))
    Vs = np.array([at(f0 + (f1 - f0) * k / N) for k in range(N)])
    g = np.array([v[:nb, 2].min() for v in Vs])
    print('  hoof sole', (g * 1000).round(), flush=True)
    Vs[..., 2] -= np.median(g)
    Vs += T
    for q in new:
        bpy.data.objects.remove(q, do_unlink=True)
    q, src = join(M, 'A_donkey')
    np.set_printoptions(precision=2)
    save('A_donkey', q, Vs[:, :nb][:, src], cu, Vs[:, nb:], VEL)


def rope():
    """Lead ropes: one from the hand to the muzzle; in a camel train, one from the rear camel's muzzle to the pack frame ahead. All in the animal's own coordinates"""
    from mathutils import Vector
    import mats

    def nose(k):
        z = np.load(OUT + f'A_{k}.npz')
        print(k, 'muzzle travel', np.ptp(z['nos'], 0).round(3) if 'nos' in z else '')
        return z['nos'].mean(0) if 'nos' in z else np.array([-0.03, -1.0, 0.92])

    def go(name, pts, **kw):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cu = bpy.data.curves.new('r', 'CURVE')
        cu.dimensions = '3D'
        cu.bevel_depth = 0.0068
        cu.bevel_resolution = 2
        cu.resolution_u = 9
        sp = cu.splines.new('BEZIER')
        sp.bezier_points.add(len(pts) - 1)
        for b, p in zip(sp.bezier_points, pts):
            b.co = Vector(p)
            b.handle_left_type = b.handle_right_type = 'AUTO'
        o = bpy.data.objects.new('r', cu)
        bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.update()
        me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        q = bpy.data.objects.new('动_' + name, me)
        bpy.context.scene.collection.objects.link(q)
        t = mats.NT('缰绳')
        me.materials.clear()
        me.materials.append(t.fin(t.mix(t.noise(240, 3, 0.6, t.obj), (0.10, 0.075, 0.045), (0.30, 0.235, 0.155)), 0.9))
        save(name, q, rows(q)[None], None, None, VEL, **kw)

    for k, d in (('camel', 1.25), ('donkey', 0.95)):
        m = nose(k)
        h = np.array([m[0] + 0.36, m[1] - d, 0])
        g = lambda *p: h + p
        go(
            'R_' + k,
            [
                g(-0.17, -0.50, 0.93),
                g(-0.185, -0.46, 1.045),
                g(-0.33, -0.16, 1.00),
                g(-0.40, 0.42, 0.95 if k == 'camel' else 0.82),
                m + [0, 0.03, -0.05],
            ],
            man=h,
        )
    m = nose('camel')
    e = np.array([0.05, -GAP + 1.02, 1.36])
    t = np.linspace(0, 1, 7)[:, None]
    P = (m + [0, 0.03, -0.06]) * (1 - t) + e * t
    P[:, 2] -= 0.55 * (4 * t * (1 - t))[:, 0]
    go('R_link', P)


GAP = 4.4  # Spacing between consecutive animals in the train
if __name__ == '__main__':
    for k in [a for a in sys.argv[sys.argv.index('--') + 1 :] if a != '--']:
        t = time.time()
        print(k, flush=True)
        donkey() if k == 'donkey' else rope() if k == 'rope' else quad(k)
        print(f'{k} done {time.time()-t:.0f}s', flush=True)

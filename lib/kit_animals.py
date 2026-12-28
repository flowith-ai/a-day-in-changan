"""Animals and carts -> kit/animals.blend. Without arguments, rebuilds from scratch."""

import bpy
import numpy as np
import os
import sys
import math
from mathutils import Vector, Matrix, kdtree
from mathutils.bvhtree import BVHTree
import kit_animals_body as B
import kit_animals_fur as FU
from kit_animals_body import smooth, normals, new_mesh, D

ROOT = B.ROOT


def coll(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def skin_mat(name='M_hide', sc=55, amt=0.55):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes['Principled BSDF']
    N = nt.nodes.new
    L = nt.links.new
    a = N('ShaderNodeAttribute')
    a.attribute_name = 'col'
    r = N('ShaderNodeAttribute')
    r.attribute_name = 'rgh'
    n = N('ShaderNodeTexNoise')
    n.inputs['Scale'].default_value = sc
    n.inputs['Detail'].default_value = 6
    tc = N('ShaderNodeTexCoord')
    L(tc.outputs['Object'], n.inputs['Vector'])
    mx = N('ShaderNodeMix')
    mx.data_type = 'RGBA'
    mx.blend_type = 'MULTIPLY'
    mx.inputs[0].default_value = amt
    rmp = N('ShaderNodeValToRGB')
    rmp.color_ramp.elements[0].position = 0.3
    rmp.color_ramp.elements[0].color = (0.35, 0.35, 0.35, 1)
    rmp.color_ramp.elements[1].position = 0.7
    rmp.color_ramp.elements[1].color = (1, 1, 1, 1)
    L(n.outputs[0], rmp.inputs[0])
    L(a.outputs['Color'], mx.inputs[6])
    L(rmp.outputs[0], mx.inputs[7])
    L(mx.outputs[2], b.inputs['Base Color'])
    L(r.outputs['Fac'], b.inputs['Roughness'])
    bp = N('ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.5
    bp.inputs['Distance'].default_value = 0.004
    L(n.outputs[0], bp.inputs['Height'])
    L(bp.outputs[0], b.inputs['Normal'])
    return m


def body_obj(name, V, F, col, rgh, c, mat=None):
    me = new_mesh(name, V, F)
    me.shade_smooth()
    a = me.attributes.new('col', 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set('color', np.concatenate([np.clip(col, 0.002, 0.9), np.ones((len(V), 1))], 1).astype('f').ravel())
    a = me.attributes.new('rgh', 'FLOAT', 'POINT')
    a.data.foreach_set('value', rgh.astype('f'))
    me.materials.append(mat or skin_mat())
    o = bpy.data.objects.new(name, me)
    c.objects.link(o)
    return o


BN = [b[0] for b in B.BONES]


def camel_fields(V, F, R, J, W, NR, look):
    """Zoning: returns the vertex fields for fur and the skin color"""
    N = normals(V, F)
    w = lambda *k: W[:, [BN.index(i) for i in k]].sum(1)
    LR = lambda k: w(k + 'L', k + 'R')
    x, y, z = R.T
    head = w('head')
    neck = w('nk1', 'nk2', 'nk3', 'nk4')
    spine = w('spB', 'spF')
    scap, hum, rad, mc, ft = [LR(k) for k in ('scap', 'hum', 'rad', 'mc', 'ft')]
    fem, tib, mt, hft = [LR(k) for k in ('fem', 'tib', 'mt', 'hft')]
    tl1, tl2 = w('tl1'), w('tl2')
    Jr = B.joints()
    t = np.zeros_like(V)
    flow = np.zeros_like(V)
    for i, (n, a, b, p) in enumerate(B.BONES):
        r = Jr[b] - Jr[a]
        t += W[:, i : i + 1] * (r / np.linalg.norm(r))
        q = J[b] - J[a]
        q = q / np.linalg.norm(q)
        s = {'sp': 0}.get(n[:2], 1)
        s = -1 if n.startswith('nk') or n == 'head' else s
        flow += W[:, i : i + 1] * (q * s if s else np.array([0, 1.0, -0.35]))
    t = FU.nrm(t)
    dors = np.stack([0 * x, t[:, 2], -t[:, 1]], 1)
    du = (NR * dors).sum(1)
    under = smooth(-du, -0.15, 0.7) * neck
    over = smooth(du, 0.35, 0.95) * neck
    zb = np.interp(y, [-0.7, 0, 0.7, 1.7, 2.4], [4.72, 4.72, 4.6, 4.65, 4.45])
    hump = smooth(z, zb + 0.25, zb + 0.95) * (y > -0.9) * (y < 2.5)
    fe = B.head_feats(R)
    poll = (
        np.clip(head + 0.4 * w('nk4'), 0, 1)
        * smooth(y, -3.32, -3.0)
        * smooth(NR[:, 2] + 0.35 * NR[:, 1], 0.05, 0.6)
        * smooth(fe['de'], 0.14, 0.26)
    )
    jaw = np.clip(head + 0.5 * w('nk4'), 0, 1) * smooth(y, -3.55, -3.15) * smooth(-NR[:, 2], -0.1, 0.7)
    face = head * (1 - smooth(y, -3.35, -2.9))
    chest = smooth(-y, 0.9, 1.35) * (1 - neck) * (1 - head) * smooth(z, 2.3, 2.8) * (spine + scap + hum)
    belly = spine * smooth(-NR[:, 2], 0.3, 0.9)
    Lm = (
        0.034 * spine
        + 0.044 * scap
        + 0.048 * hum
        + 0.055 * rad
        + 0.020 * mc
        + 0.012 * ft
        + 0.034 * fem
        + 0.022 * tib
        + 0.018 * mt
        + 0.012 * hft
        + 0.035 * tl1
        + 0.12 * tl2
        + 0.007 * head
        + 0.030 * neck
    )
    along = w('nk1') * 0.75 + w('nk2') * 1 + w('nk3') * 1 + w('nk4') * 0.75
    cuff = rad * smooth(z, 1.62, 1.95)
    Lm += (
        look['beard'] * under * along
        + look['mane'] * over
        + look['tuft'] * hump
        + 0.095 * poll
        + look['beard'] * 0.55 * jaw
        + 0.05 * chest
        + 0.035 * belly
        + look['cuff'] * cuff
        + 0.03 * hum * look.get('shag', 1)
    )
    # Early-summer molt
    nz = FU.vnoise(R, 1.25, look['seed'], 3)
    zone = np.clip(spine + 0.8 * fem + 0.5 * scap + 0.5 * tib + 0.35 * neck * (1 - under), 0, 1) * (1 - hump * 0.7)
    mo = smooth(nz, look['molt'], look['molt'] + 0.12) * zone
    edge = np.exp(-(((nz - look['molt'] + 0.05) / 0.06) ** 2)) * zone
    Lm = (
        Lm
        * (1 - 0.62 * mo)
        * (1 + 1.1 * edge * look.get('ragged', 1))
        * (1 + 0.22 * FU.vnoise(R, 2.2, look['seed'] + 1))
        * look.get('len', 1)
    )
    lift = (
        0.30
        + 0.18 * hump
        + 0.25 * under
        + 0.25 * over
        + 0.35 * poll
        + 0.1 * cuff
        - 0.14 * face
        - 0.12 * mc
        - 0.12 * mt
        - 0.12 * ft
    )
    droop = np.clip(
        0.12
        + 1.1 * under
        + 0.45 * over
        + 0.7 * cuff
        + 0.35 * hump
        + 0.6 * belly
        + 0.7 * edge
        + 0.9 * tl2
        + 0.3 * chest,
        0,
        1.3,
    )
    base = np.array(look['base'])
    dark = np.array(look['dark'])
    lite = np.array(look['lite'])
    lo = FU.vnoise(R, 0.8, look['seed'] + 2)[:, None]
    dk = np.clip(
        0.75 * hump
        + 0.55 * under
        + 0.5 * over * 0.8
        + 0.85 * cuff
        + 0.6 * poll
        + 0.4 * tl2
        + 0.70 * mc
        + 0.55 * mt
        + 0.35 * tib
        + 0.8 * ft
        + 0.8 * hft
        + 0.25 * jaw,
        0,
        1,
    )[:, None]
    pale = np.clip(0.6 * belly + 0.5 * fem * smooth(np.abs(NR[:, 0]), 0, 0.5) * 0 + 0.35 * tib, 0, 1)[:, None]
    col = base * (1 - dk) + dark * dk
    col = col * (1 - pale) + lite * pale
    col = col * (1 + 0.22 * lo)
    m = (mo * 0.75)[:, None]
    col = col * (1 - m) + np.array(look['moltc']) * m
    muz = (head * (1 - smooth(y, -3.9, -3.3)))[:, None]
    col = col * (1 - 0.45 * muz) + np.array([0.20, 0.155, 0.12]) * 0.45 * muz
    sk = np.array(look['dark']) * 0.45
    eyd = (np.exp(-((fe['de'] / 0.17) ** 2)) * fe['hd'] * 0.85)[:, None]
    col = col * (1 - eyd) + sk * eyd
    du_ = ((1 - smooth(V[:, 2], 0.03, 0.34)) * (0.42 + 0.25 * FU.vnoise(V, 9, look['seed'] + 6)))[:, None]
    col = col * (1 - du_) + np.array([0.27, 0.21, 0.145]) * du_
    tip = col * (1.35 + 0.25 * np.clip(Lm / 0.1, 0, 1))[:, None] + np.array([0.02, 0.012, 0.004])
    eye = np.zeros(len(V))
    fld = dict(
        len=Lm,
        lift=lift,
        droop=droop,
        flow=flow,
        wav=np.clip(0.10 + 0.35 * np.clip(Lm / 0.12, 0, 1), 0, 0.5),
        cl=np.clip(0.45 + 0.4 * smooth(Lm, 0.02, 0.08), 0, 0.88),
        rad=np.interp(Lm, [0.004, 0.03, 0.12, 0.25], [0.00038, 0.00055, 0.00075, 0.0009]),
        col=col,
        tip=tip,
    )
    skin = np.array(look['skin']) * np.ones((len(V), 1))
    mixs = np.clip(0.72 - 0.5 * mo - 0.35 * muz[:, 0] - 0.4 * ft - 0.4 * hft, 0, 0.8)[:, None]
    sc = skin * (1 - mixs) + col * mixs
    sc = sc * (1 - du_) + np.array([0.25, 0.195, 0.135]) * du_
    call = (np.exp(-(((z - 1.55) / 0.22) ** 2)) * (rad + mc) * smooth(-NR[:, 1], 0.2, 0.8))[:, None]
    sc = sc * (1 - 0.6 * call) + np.array([0.09, 0.075, 0.065]) * 0.6 * call
    dk2 = (
        np.clip(
            np.exp(-((fe['dm'] / 0.022) ** 2)) * np.maximum(smooth(np.abs(NR[:, 0]), 0.1, 0.3), fe['y'] < -4.2)
            + np.exp(-((fe['dn'] / 0.026) ** 2)) * smooth(np.abs(NR[:, 0]), 0.1, 0.35)
            + np.exp(-((fe['de'] / 0.11) ** 2)) * smooth(np.abs(NR[:, 0]), 0.2, 0.4),
            0,
            1,
        )
        * fe['hd']
    )
    sc = sc * (1 - 0.93 * dk2[:, None]) + np.array([0.018, 0.011, 0.009]) * 0.93 * dk2[:, None]
    nail = (smooth(-y + 0, 0, 1) * 0 + smooth(ft + hft, 0.6, 0.95) * smooth(0.34 - z, 0, 0.12))[:, None]
    sc = sc * (1 - 0.5 * nail) + np.array([0.10, 0.08, 0.065]) * 0.5 * nail
    return N, fld, sc, dict(low=mc + mt + ft + hft, mo=mo, fe=fe, dk2=dk2, head=head, face=face, ft=ft + hft)


LOOK = {  # Linear color
    'walk': dict(
        seed=3,
        base=(0.180, 0.116, 0.068),
        dark=(0.050, 0.033, 0.022),
        lite=(0.30, 0.215, 0.14),
        moltc=(0.125, 0.092, 0.068),
        skin=(0.10, 0.072, 0.056),
        beard=0.20,
        mane=0.08,
        tuft=0.13,
        cuff=0.10,
        molt=0.10,
    ),
    'stand': dict(
        seed=11,
        base=(0.222, 0.162, 0.104),
        dark=(0.082, 0.054, 0.035),
        lite=(0.35, 0.265, 0.18),
        moltc=(0.155, 0.12, 0.092),
        skin=(0.125, 0.098, 0.08),
        beard=0.17,
        mane=0.07,
        tuft=0.11,
        cuff=0.09,
        molt=-0.02,
        ragged=1.4,
    ),
    'kneel': dict(
        seed=23,
        base=(0.195, 0.117, 0.060),
        dark=(0.052, 0.031, 0.018),
        lite=(0.30, 0.195, 0.11),
        moltc=(0.125, 0.085, 0.058),
        skin=(0.10, 0.068, 0.05),
        beard=0.24,
        mane=0.10,
        tuft=0.15,
        cuff=0.12,
        molt=0.22,
    ),
}


def eyes(V, F, R, c, name, r=0.0235):
    bv = BVHTree.FromPolygons(R.tolist(), F.tolist())
    m = bpy.data.materials.get('M_eye')
    if not m:
        m = bpy.data.materials.new('M_eye')
        m.use_nodes = True
        b = m.node_tree.nodes['Principled BSDF']
        b.inputs['Base Color'].default_value = (0.012, 0.007, 0.004, 1)
        b.inputs['Roughness'].default_value = 0.08
    out = []
    for s in (1, -1):
        h = bv.ray_cast(Vector((s * 1.2 - 0.1, B.EYE[0], B.EYE[1] - B.ZK * (1 - B.LEG))), Vector((-s, 0, 0)))
        if h[0] is None:
            continue
        f = F[h[2]]
        p = V[f].mean(0)
        n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        n /= np.linalg.norm(n)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=r, location=p - n * r * 0.50)
        o = bpy.context.object
        o.name = name + '_eye'
        o.data.materials.append(m)
        bpy.ops.object.shade_smooth()
        for q in o.users_collection:
            q.objects.unlink(o)
        c.objects.link(o)
        out.append(p)
    return out


def lashes(ey, V, F, N, c, rng):
    P = []
    Q = []
    for p in ey:
        i = np.argmin(np.linalg.norm(V - p, axis=1))
        n = N[i]
        up = np.array([0, 0, 1.0])
        up -= n * (up @ n)
        up /= np.linalg.norm(up)
        sd = np.cross(n, up)
        for k in range(90):
            t = rng.uniform(-1, 1)
            a = p + n * 0.012 + sd * t * 0.024 + up * (0.017 - 0.010 * t * t)
            d = n * 1 + up * rng.uniform(-0.25, 0.25) + sd * t * 0.7
            d /= np.linalg.norm(d)
            L = rng.uniform(0.018, 0.032)
            P.append([a, a + d * L * 0.5, a + d * L - up * 0.007])
    cu = bpy.data.hair_curves.new('lash')
    cu.add_curves([3] * len(P))
    cu.points.foreach_set('position', np.array(P, 'f').ravel())
    r = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT')
    r.data.foreach_set('value', np.tile([0.0006, 0.0005, 0.0001], len(P)).astype('f'))
    for nm in ('hroot', 'htip'):
        a = cu.attributes.new(nm, 'FLOAT_COLOR', 'CURVE')
        a.data.foreach_set('color', np.tile([0.012, 0.008, 0.006, 1], len(P)).astype('f'))
    cu.materials.append(FU.fur_mat())
    c.objects.link(bpy.data.objects.new('lash', cu))
    return len(P)


def nail_mat():
    m = bpy.data.materials.get('M_nail')
    if not m:
        m = bpy.data.materials.new('M_nail')
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes['Principled BSDF']
        b.inputs['Roughness'].default_value = 0.55
        n = nt.nodes.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = 60
        r = nt.nodes.new('ShaderNodeValToRGB')
        r.color_ramp.elements[0].color = (0.035, 0.027, 0.022, 1)
        r.color_ramp.elements[1].color = (0.13, 0.105, 0.08, 1)
        nt.links.new(n.outputs[0], r.inputs[0])
        nt.links.new(r.outputs[0], b.inputs['Base Color'])
    return m


def nails(V, R, W, J, c, name):
    """Two toenails per foot: a flat nail set into each side of the toe end"""
    for a, b, k in (
        ('fetL', 'toeL', 'ftL'),
        ('fetR', 'toeR', 'ftR'),
        ('hfeL', 'htoL', 'hftL'),
        ('hfeR', 'htoR', 'hftR'),
    ):
        w = W[:, BN.index(k)] > 0.7
        Q = V[w]
        d = J[b] - J[a]
        d = np.array([d[0], d[1], 0])
        d /= np.linalg.norm(d)
        s = np.array([-d[1], d[0], 0])
        ce = (Q.min(0) + Q.max(0)) / 2
        for sg in (1, -1):
            t = (Q - ce) @ s * sg
            q = Q[(t > 0.006) & (Q[:, 2] < 0.075) & (Q[:, 2] > 0.022)]
            if len(q) < 5:
                continue
            tip = q[((q - ce) @ d).argmax()]
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=16, ring_count=10, radius=1, location=tip - d * 0.012 + np.array([0, 0, 0.004])
            )
            o = bpy.context.object
            o.name = f'{name}_nail'
            o.scale = (0.017, 0.030, 0.014)
            o.rotation_euler = (math.radians(26), 0, math.atan2(d[1], d[0]) + math.pi / 2)
            bpy.ops.object.shade_smooth()
            o.data.materials.append(nail_mat())
            for u in o.users_collection:
                u.objects.unlink(o)
            c.objects.link(o)


def camel(name, load=True):
    V, F, R, J, W, NR = B.camel_pose(name)
    c = coll('A_camel_' + name)
    lk = LOOK[name]
    N, fld, sc, ex = camel_fields(V, F, R, J, W, NR, lk)
    rng = np.random.default_rng(lk['seed'])
    ey = eyes(V, F, R, c, 'camel_' + name)
    body = body_obj('camel_' + name, V, F, sc, 0.62 + 0.25 * (1 - ex['face']), c)
    cover = None
    if load:
        import kit_animals_load as LD

        cover = LD.load_camel(name, V, F, R, J, W, NR, c)
    lg = smooth(fld['len'], 0.038, 0.055)
    dens = np.ones(len(V))
    near = np.ones(len(V))
    for p in ey:
        near *= smooth(np.linalg.norm(V - p, axis=1), 0.020, 0.034)
    bare = (
        near
        * (1 - 0.95 * np.clip(ex['dk2'] * 1.4, 0, 1))
        * (1 - 0.9 * smooth(ex['ft'], 0.6, 0.95) * smooth(0.10 - V[:, 2], 0, 0.05))
    )
    mat = FU.fur_mat()
    tot = 0
    o, n = FU.make(
        'fur_short',
        V,
        F,
        N,
        dict(fld, dens=30000 * (1 - lg) * bare * (1 + 1.6 * ex['head'] + 0.8 * ex['low'])),
        rng,
        mat,
        K=4,
        cover=cover,
        clump=0.014,
        seed=lk['seed'],
    )
    obs = [o]
    o, n = FU.make(
        'fur_long',
        V,
        F,
        N,
        dict(fld, dens=22000 * lg * bare),
        rng,
        mat,
        K=9,
        cover=cover,
        clump=0.03,
        seed=lk['seed'] + 5,
    )
    obs.append(o)
    o, tot = FU.merge('camel_fur', obs)
    c.objects.link(o)
    n = lashes(ey, V, F, N, c, rng)
    tot += n
    nails(V, R, W, J, c, name)
    print('CAMEL', name, 'faces', len(F), 'hairs', tot, flush=True)
    return c


# ---------------- Ox ----------------
OX = dict(
    seed=5,
    base=(0.168, 0.100, 0.050),
    dark=(0.060, 0.035, 0.021),
    lite=(0.37, 0.285, 0.180),
    skin=(0.135, 0.088, 0.058),
)


def dustmix(col, V, z1, amt, seed, c=(0.27, 0.21, 0.145)):
    d = ((1 - smooth(V[:, 2], 0.02, z1)) * (amt + 0.28 * FU.vnoise(V, 9, seed + 6)))[:, None]
    d = np.clip(d, 0, 0.9)
    return col * (1 - d) + np.array(c) * d, d


def flowdir(W, J, BO, NR, down=-0.35, rev=('nk',)):
    fl = np.zeros((len(W), 3))
    for i, (n, a, b, p) in enumerate(BO):
        q = J[b] - J[a]
        q = q / np.linalg.norm(q)
        s = 0 if n[:2] == 'sp' else -1 if n[:2] in rev else 1
        fl += W[:, i : i + 1] * (q * s if s else np.array([0, 1.0, down]))
    return fl


def ox_fields(V, F, R, J, W, NR, X, lk):
    import kit_animals_quad as Q

    N = normals(V, F)
    BO, BNq = Q.BO, Q.BON
    w = lambda *k: W[:, [BNq.index(i) for i in k]].sum(1)
    LR = lambda k: w(k + 'L', k + 'R')
    x, y, z = R.T
    sd = lk['seed']
    vn = lambda sc, k, o=3: FU.vnoise(R, sc, sd + k, o)
    head = w('head')
    neck = w('nk1', 'nk2')
    spine = w('spB', 'spF')
    scap, hum, rad, mc, ft, fem, tib, mt, hft = [
        LR(k) for k in ('scap', 'hum', 'rad', 'mc', 'ft', 'fem', 'tib', 'mt', 'hft')
    ]
    tl1, tl2, tl3 = w('tl1'), w('tl2'), w('tl3')
    # Head coordinate: along the nose bridge, 0 (poll) → 1 (nose tip)
    a = Q.JO['pol']
    b = Q.JO['nos']
    ax = (b - a) / np.linalg.norm(b - a)
    t = (R - a) @ ax / np.linalg.norm(b - a)
    fr = Q.headrot  # noqa
    muz = head * smooth(t, 0.86, 0.99)
    ring = head * smooth(t, 0.70, 0.84) * (1 - muz)
    eyc = X['eyes']
    de = np.min([np.linalg.norm(V - e, axis=1) for e in eyc], axis=0)
    poll = (
        np.clip(head + 0.6 * w('nk2'), 0, 1)
        * np.exp(-(((t - 0.08) / 0.16) ** 2))
        * smooth(NR[:, 2] - 0.6 * NR[:, 1], -0.1, 0.7)
    )
    earm = np.min([np.linalg.norm(R - e, axis=1) for e in (X['earL0'], X['earR0'])], axis=0)
    ear = (
        head
        * (1 - smooth(earm, 0.17, 0.24))
        * smooth(
            np.abs(
                (R - (X['earL0'] + X['earR0']) / 2)
                @ ((X['earL0'] - X['earR0']) / np.linalg.norm(X['earL0'] - X['earR0']))
            ),
            0.24,
            0.30,
        )
    )
    under = smooth(-NR[:, 2], 0.1, 0.8)
    belly = spine * under
    brisk = smooth(1.35 - z, 0, 0.3) * smooth(-y, 0.6, 0.9) * (1 - rad) * (1 - mc) * (1 - ft) * (1 - head)
    low = mc + mt + ft + hft
    sw = smooth(1.05 - z, 0, 0.2) * (tl2 + tl3)
    Lm = (
        0.0125 * spine
        + 0.013 * (scap + hum)
        + 0.0155 * neck
        + 0.0115 * (rad + fem)
        + 0.010 * tib
        + 0.009 * low
        + 0.0075 * head
        + 0.012 * (tl1 + tl2)
        + 0.03 * tl3
        + 0.030 * poll
        + 0.012 * brisk
        + 0.007 * belly
        + 0.014 * ear
        + 0.20 * sw
    )
    Lm *= 1 + 0.20 * vn(2.2, 1)
    hoof = smooth(ft + hft, 0.6, 0.9) * smooth(0.105 - z, 0, 0.03)
    lift = 0.16 + 0.30 * poll + 0.25 * ear + 0.10 * brisk + 0.1 * sw
    droop = np.clip(0.10 + 0.25 * brisk + 0.9 * sw + 0.1 * poll, 0, 1.2)
    base, dark, lite = [np.array(lk[k]) for k in ('base', 'dark', 'lite')]
    lo = vn(0.7, 2)[:, None]
    mid = vn(2.6, 3)[:, None]
    dk = np.clip(
        0.55 * neck * smooth(NR[:, 2], -0.5, 0.5)
        + 0.35 * scap * smooth(z, 1.7, 2.2)
        + 0.35 * hum * smooth(-y, 0.5, 0.9)
        + 0.45 * poll
        + 0.75 * sw
        + 0.35 * rad * smooth(-NR[:, 1], 0, 0.7)
        + 0.30 * tib * smooth(NR[:, 1], 0, 0.7)
        + 0.35 * np.exp(-((np.abs(x - 0.03) / 0.07) ** 2)) * spine * smooth(NR[:, 2], 0.5, 0.9),
        0,
        1,
    )[:, None]
    pale = np.clip(
        0.75 * belly
        + 0.55 * (rad + tib + fem) * smooth(-np.abs(x - 0.03) + 0.30, -0.03, 0.10)
        + 0.45 * low
        + 0.85 * ring
        + 0.65 * np.exp(-((de / 0.034) ** 2)) * head
        + 0.4 * ear * 0
        + 0.35 * brisk * under,
        0,
        1,
    )[:, None]
    col = base * (1 - dk) + dark * dk
    col = col * (1 - pale) + lite * pale
    col = col * (1 + 0.34 * lo + 0.20 * mid)
    lgm = np.clip(low + rad + tib + 0.6 * fem + 0.5 * hum + neck * 0.3, 0, 1)[:, None]
    sk1 = FU.vnoise(R * np.array([10, 2.6, 15]), 1, sd + 21, 3)[:, None]
    sk2 = FU.vnoise(R * np.array([14, 14, 3]), 1, sd + 22, 3)[:, None]
    col = col * (1 + 0.34 * (sk1 * (1 - lgm) + sk2 * lgm))
    wm = (smooth(vn(1.6, 31), 0.05, 0.4) * spine * smooth(NR[:, 2], -0.2, 0.6))[:, None]
    col = col * (1 - 0.35 * wm) + np.array([0.30, 0.235, 0.16]) * 0.35 * wm
    # Mud and dung patches on the rump and thighs
    st = (
        smooth(vn(3.2, 8), 0.12, 0.35)
        * np.clip(fem + tib + 0.4 * spine * smooth(y, 0.8, 1.4), 0, 1)
        * smooth(1.75 - z, 0, 0.5)
        * 0.6
    )[:, None]
    col = col * (1 - st) + np.array([0.115, 0.085, 0.052]) * st
    rub = ((np.exp(-(((y + 1.12) / 0.12) ** 2)) * neck * smooth(NR[:, 2], 0.3, 0.8))) * 0.0
    col, du = dustmix(col, V, 0.42, 0.45, sd)
    tip = col * 1.42 + np.array([0.02, 0.012, 0.004])
    fld = dict(
        len=Lm,
        lift=lift,
        droop=droop,
        flow=flowdir(W, J, BO, NR),
        wav=np.clip(0.05 + 0.9 * poll + 0.25 * sw, 0, 0.8),
        cl=np.clip(0.24 + 0.5 * poll + 0.55 * sw - 0.05 * head, 0, 0.85),
        rad=np.interp(Lm, [0.004, 0.012, 0.03, 0.2], [0.00028, 0.00036, 0.00048, 0.0006]),
        col=col,
        tip=tip,
    )
    skin = np.array(lk['skin'])
    mx = np.clip(0.80 - 0.35 * ring - 0.2 * belly - 0.6 * muz, 0, 0.85)[:, None]
    sc = skin * (1 - mx) + col * 0.92 * mx
    m = muz[:, None]
    mu = np.array([0.115, 0.070, 0.052]) * (1 + 0.35 * vn(5, 11)[:, None])
    sc = sc * (1 - m) + mu * m
    q = (np.exp(-((de / 0.024) ** 2)) * head)[:, None]
    sc = sc * (1 - 0.92 * q) + np.array([0.020, 0.013, 0.010]) * 0.92 * q
    h = hoof[:, None]
    sc = sc * (1 - h) + np.array([0.095, 0.075, 0.058]) * (0.8 + 0.6 * vn(6, 13, 2)[:, None]) * h
    # Nostrils: paint the hollows black
    cav = np.clip(-X['cav'], 0, 1)[:, None] * np.clip(muz + ring, 0, 1)[:, None]
    sc = sc * (1 - 0.9 * cav) + np.array([0.012, 0.007, 0.006]) * 0.9 * cav
    rgh = 0.80 - 0.38 * muz - 0.15 * hoof
    bare = (1 - 0.97 * smooth(muz, 0.35, 0.8)) * (1 - hoof) * smooth(de, 0.017, 0.026)
    return N, fld, sc, rgh, dict(bare=bare, dens=1 + 1.2 * head + 0.8 * low + 0.6 * poll, poll=poll)


def cavity(V, F, it=10):
    """Concave (-) / convex (+): difference from the smoothed mesh"""
    N = normals(V, F)
    d = ((V - B.lap(V, F, np.ones(len(V)), it)) * N).sum(1)
    return np.clip(d / 0.0022, -1, 1)


def ox_body(c, name='ox'):
    import kit_animals_quad as Q
    import kit_wares as K

    V, F, R, J, W, NR, X = Q.ox_pose('walk')
    r = Q.ox_rest()[4]
    X = dict(X, earL0=r['earL'], earR0=r['earR'], cav=cavity(V, F))
    N, fld, sc, rgh, ex = ox_fields(V, F, R, J, W, NR, X, OX)
    rng = np.random.default_rng(OX['seed'])
    body_obj(name, V, F, sc, rgh, c, skin_mat('M_hide_short', 210, 0.5))
    m = bpy.data.materials.get('M_eye')
    q_ = []
    for p in X['eyes']:
        i = np.argsort(np.linalg.norm(V - p, axis=1))[:40]
        n = FU.nrm(N[i].mean(0))
        q_.append((V[i].mean(0) - n * 0.0105, n, sc[i].mean(0)))
    X['eyes'] = [a[0] for a in q_]
    for p in X['eyes']:
        if not m:
            eyemat()
            m = bpy.data.materials['M_eye']
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=0.0205, location=p)
        o = bpy.context.object
        o.name = name + '_eye'
        o.data.materials.append(m)
        bpy.ops.object.shade_smooth()
        [q.objects.unlink(o) for q in o.users_collection]
        c.objects.link(o)
    import kit_animals_cart as CT

    h = K.M()
    fwd = FU.nrm(J['nos'] - J['pol'])
    for p, n, cc in q_:
        CT.lids(h, p, n, 0.0200, cc * np.array([0.80, 0.72, 0.66]), fw=fwd, o1=27, o2=-27, mat='horn')
    ctr = np.mean([hv.mean(0) for hv, _ in X['horns']], 0)
    for hv, hf in X['horns']:
        # Shortening: scale about the horn root; the parts far from the head are the tips
        d0 = np.linalg.norm(hv - J['pol'], axis=1)
        rt = hv[d0 < np.percentile(d0, 12)].mean(0)
        k = np.linalg.norm(hv - rt, axis=1)
        k = k / k.max()
        P = rt + (hv - rt) * np.array([0.72, 0.72, 0.72])
        P += (hv - hv.mean(0)) * 0
        nz = np.sin(k * 46 + K.vnoise(P, 30, 1, 2) * 2) * np.exp(-k * 3.2) * 0.0009
        P = P + B.normals(hv, hf) * nz[:, None]
        tc = np.where(k[:, None] < 0.55, np.array([[0.27, 0.215, 0.15]]) * (1 - 0.0 * k[:, None]), 0) + np.where(
            k[:, None] >= 0.55,
            np.array([[0.27, 0.215, 0.15]]) * (1 - smooth(k, 0.55, 0.95))[:, None]
            + np.array([[0.045, 0.036, 0.03]]) * smooth(k, 0.55, 0.95)[:, None],
            0,
        )
        h.add(P, hf, np.c_[np.arctan2(P[:, 0] - rt[0], P[:, 1] - rt[1]) * 0.04, k * 0.3], 'horn', tc, 0.5)
    h.build(name + '_horns', c)
    return V, F, R, J, W, NR, X, N, fld, ex, rng


def ox_fur(c, V, F, N, fld, ex, rng, cover, seed):
    mat = FU.fur_mat('M_fur_short', 0.34)
    lg = smooth(fld['len'], 0.030, 0.045)
    obs = []
    for nm, dn, K_, cl, sd in (
        ('ox_fur_short', 88000 * (1 - lg) * ex['bare'] * ex['dens'], 3, 0.016, seed),
        ('ox_fur_long', 34000 * lg * ex['bare'] * (1 + 1.0 * (fld['len'] > 0.08)), 8, 0.02, seed + 5),
    ):
        o, n = FU.make(nm, V, F, N, dict(fld, dens=dn), rng, mat, K=K_, cover=cover, clump=cl, seed=sd, above=0.0024)
        obs.append(o)
    o, n = FU.merge('ox_fur', obs)
    c.objects.link(o)
    return n


def eyemat():
    m = bpy.data.materials.new('M_eye')
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (0.012, 0.007, 0.004, 1)
    b.inputs['Roughness'].default_value = 0.08


def ox_test():
    c = coll('A_ox_test')
    V, F, R, J, W, NR, X, N, fld, ex, rng = ox_body(c)
    print('OX', len(F), ox_fur(c, V, F, N, fld, ex, rng, None, 5))


def ox_cart():
    """Ox cart with a matting tilt. The whole group has its origin at the ground center, heading -Y"""
    import kit_animals_cart as CT
    import kit_animals_load as LD
    import kit_wares as K
    from kit_wares import R3

    c = coll('A_ox_cart')
    V, F, R, J, W, NR, X, N, fld, ex, rng = ox_body(c)
    bv = BVHTree.FromPolygons(V.tolist(), F.tolist())
    yk = V[(np.abs(R[:, 1] + 1.10) < 0.02) & (R[:, 2] > 2.0)][:, 1].mean()
    P = LD.section(V, F, 1, yk)
    P = P[P[:, 2] > 0.55]
    top = P[:, 2].max()
    cx = P[P[:, 2] > top - 0.03][:, 0].mean()
    zt = top - 0.30
    AY = 2.30
    m = K.M()
    body, zf = CT.cart(ztip=zt, ytip=yk - AY - 0.05, xtip=0.375, roof=(0.26, 0.16, 0.66), seed=3)
    m.join(body, None, (cx, AY, 0))
    # Yoke: a curved timber in front of the hump, both ends lashed to the shaft tips; a felt pad underneath
    u = np.linspace(-1, 1, 9)
    yz = lambda u: np.stack(
        [
            cx + u * 0.395,
            np.full_like(u, yk) - 0.012 * np.cos(u * 3),
            zt + 0.055 + (top + 0.058 - zt - 0.055) * np.clip(1 - np.abs(u) ** 1.9, 0, 1),
        ],
        -1,
    )
    K.tube(
        m,
        K.spline(yz(u), 0.02),
        [0.026, 0.034, 0.040, 0.046, 0.050, 0.046, 0.040, 0.034, 0.026],
        'pole',
        (0.62, 0.55, 0.47),
        sides=16,
        flat=(1.05, 0.95),
    )
    q = np.linspace(-0.52, 0.52, 22)
    pad = yz(q)
    for k, dy in enumerate((-0.03, 0.03)):
        K.tube(m, pad - [0, dy, 0.034], 0.026, 'felt', (0.62, 0.55, 0.46), sides=12, flat=(1.2, 0.8))
    for uu in (-0.42, -0.15, 0.15, 0.42):
        p = yz(np.array([uu]))[0]
        CT.lash(m, p - [0, 0, 0.018], (1, 0, 0.0), 0.062, 2, 0.005, seed=1)
    for s in (1, -1):
        p = np.array([cx + s * 0.378, yk - 0.015, zt + 0.02])
        CT.lash(m, p, (0, 1, 0), 0.056, 4, 0.0065, seed=s)
        CT.lash(m, p + [0, 0.02, 0.01], (1, 0.2, 0.3), 0.058, 3, 0.0065, seed=s + 4)
        K.rope(
            m,
            K.spline(
                [
                    p + [s * 0.05, 0, 0.02],
                    p + [s * 0.075, 0.01, -0.05],
                    p + [s * 0.066, 0.02, -0.16],
                    p + [s * 0.07, 0.02, -0.22],
                ],
                0.01,
            ),
            0.0062,
        )

    # Neck strap (rope under the neck)
    def ray(o, d, off):
        h = bv.ray_cast(Vector(o), Vector(d))
        return (np.array(h[0]) + nrm_(np.array(d)) * off) if h[0] else None

    nrm_ = FU.nrm
    o = np.array([cx, yk + 0.05, (top + P[:, 2].min()) / 2])
    a = np.linspace(math.radians(118), math.radians(242), 26)
    pts = (
        [np.array([cx + 0.35, yk, zt + 0.02])]
        + [ray(o, (math.sin(t), -0.05, math.cos(t)), 0.022) for t in a]
        + [np.array([cx - 0.35, yk, zt + 0.02])]
    )
    pts = np.array([p for p in pts if p is not None])
    K.tube(
        m, K.spline(pts[::2] if len(pts) % 2 else pts, 0.02), 0.013, 'leather', (0.55, 0.46, 0.38), 10, flat=(0.5, 1.5)
    )
    # Back band: a wide leather strap over the back holding up both shafts, with a felt patch under it
    yy = 0.06
    o = np.array([cx, yy, 1.0])
    a = np.linspace(-1.5, 1.5, 40)
    hit = np.array([ray(o, (math.sin(t), 0, math.cos(t)), 0.016) for t in a])
    nn = FU.nrm(hit - o)
    top_ = np.abs(a) < 0.75
    [
        CT.strap(m, hit[top_] - nn[top_] * 0.010 + [0, dy, 0], nn[top_], 0.065, 0.009, 'felt', (0.40, 0.32, 0.24))
        for dy in (-0.055, 0, 0.055)
    ]
    k = (np.abs(hit[:, 0] - cx) < 0.36) | (np.abs(a) < 1.15)
    hs = hit[k]
    ns = nn[k]
    q = np.vstack(
        [[cx - 0.452, yy, 0.955], [cx - 0.462, yy, 0.995], hs, [cx + 0.462, yy, 0.995], [cx + 0.452, yy, 0.955]]
    )
    CT.strap(
        m,
        q,
        np.vstack([[-1, 0, 0], [-1, 0, 0.2], ns, [1, 0, 0.2], [1, 0, 0]]),
        0.045,
        0.006,
        'leather',
        (0.60, 0.50, 0.42),
    )
    # Nose rope: wooden peg in the septum -> along the cheek to behind the horns -> over the neck -> tied to the left shaft
    Rb = BVHTree.FromPolygons(R.tolist(), F.tolist())
    a0, b0 = __import__('kit_animals_quad').JO['pol'], __import__('kit_animals_quad').JO['nos']
    Xr = X
    sdx = (Xr['earL0'] - Xr['earR0']) / np.linalg.norm(Xr['earL0'] - Xr['earR0'])
    axn = (b0 - a0) / np.linalg.norm(b0 - a0)
    sdx = sdx - axn * (sdx @ axn)
    sdx /= np.linalg.norm(sdx)
    upn = np.cross(sdx, axn)
    upn = upn if upn @ np.array([0, -1, 0.3]) > 0 else -upn
    Lh = np.linalg.norm(b0 - a0)

    def surf(t, ang, off=0.006):
        """A point on the head: t along the nose bridge, ang around it (0=front, ±90=cheeks)"""
        ce = a0 + axn * Lh * t - upn * 0.10
        d = upn * math.cos(math.radians(ang)) + sdx * math.sin(math.radians(ang))
        h = Rb.ray_cast(Vector(ce), Vector(d))
        f = F[h[2]]
        a_, b_, c_ = R[f]
        v0, v1, v2 = b_ - a_, c_ - a_, np.array(h[0]) - a_
        q = (v0 @ v0) * (v1 @ v1) - (v0 @ v1) ** 2
        v = ((v1 @ v1) * (v2 @ v0) - (v0 @ v1) * (v2 @ v1)) / q
        w = ((v0 @ v0) * (v2 @ v1) - (v0 @ v1) * (v2 @ v0)) / q
        bc = np.array([1 - v - w, v, w])
        return bc @ V[f] + FU.nrm(bc @ N[f]) * off

    pl = [surf(1.0, s * 52, 0.004) for s in (1, -1)]
    d = FU.nrm(pl[0] - pl[1])
    K.tube(
        m,
        [pl[0] + d * 0.02, pl[0] + d * 0.012, pl[0], pl[1], pl[1] - d * 0.012, pl[1] - d * 0.02],
        [0.004, 0.009, 0.006, 0.006, 0.009, 0.004],
        'wood',
        (1.0, 0.85, 0.65),
        10,
    )
    for s, p in zip((1, -1), pl):
        w = [p + d * s * 0.012] + [
            surf(t, s * g) for t, g in ((0.86, 66), (0.70, 66), (0.52, 62), (0.36, 60), (0.20, 64), (0.08, 70))
        ]
        K.rope(m, K.spline(w, 0.012), 0.0062)
    br = [surf(0.52, g, 0.007) for g in np.linspace(-64, 64, 13)]
    K.rope(m, K.spline(br, 0.012), 0.0062)
    br = [surf(0.86, g, 0.007) for g in np.linspace(66, 294, 20)]
    K.rope(m, K.spline(br, 0.012), 0.0062)
    e = surf(0.08, -70, 0.012)
    nk = ray((cx, yk - 0.16, top - 0.18), (-0.75, 0, 0.55), 0.012)
    end = np.array([cx - 0.392, yk + 0.42, zt - 0.005])
    K.rope(
        m,
        K.spline(
            [
                e,
                (e + nk) / 2 + [-0.03, 0, -0.05],
                nk,
                np.array([cx - 0.30, yk + 0.05, top - 0.14]),
                np.array([cx - 0.38, yk + 0.22, zt - 0.05]),
                end,
            ],
            0.012,
        ),
        0.0062,
    )
    CT.lash(m, end, (0, 1, 0), 0.045, 4, 0.0062, seed=9)
    # Cargo in the cart: hemp sacks, rolled mats, baskets
    zz = zf
    T = lambda x, y, z: (cx + x, AY + y, z)
    LD.bale(
        m,
        'ox_a',
        (0.40, 0.62, 0.36),
        [(1, -0.16, 0.03), (1, 0.16, 0.03)],
        'sack',
        (0.62, 0.55, 0.45),
        R3(0, 0, 82),
        T(-0.20, -0.62, zz + 0.17),
        seed=31,
    )
    LD.bale(
        m,
        'ox_b',
        (0.38, 0.58, 0.34),
        [(1, 0, 0.03)],
        'burlap',
        (0.62, 0.55, 0.46),
        R3(0, 0, 96),
        T(0.12, -0.18, zz + 0.16),
        seed=32,
    )
    LD.bale(
        m,
        'ox_a',
        (0.40, 0.62, 0.36),
        [(1, -0.16, 0.03), (1, 0.16, 0.03)],
        'hemp',
        (0.40, 0.35, 0.28),
        R3(0, 90, 85),
        T(-0.12, 0.30, zz + 0.20),
        seed=33,
    )
    LD.bale(
        m,
        'ox_b',
        (0.38, 0.58, 0.34),
        [(1, 0, 0.03)],
        'sack',
        (0.52, 0.44, 0.35),
        R3(4, 3, -88),
        T(-0.05, -0.38, zz + 0.46),
        seed=34,
    )
    LD.rolled(m, 1.0, 0.085, 'mat', (0.9, 0.85, 0.8), R3(0, 0, 4), T(0.37, -0.42, zz + 0.09), 41, thick=0.010)
    LD.rolled(m, 1.0, 0.075, 'felt', (0.75, 0.62, 0.48), R3(0, 0, -3), T(0.36, 0.38, zz + 0.08), 42)
    CT.curtain(m, cx - 0.40, cx + 0.40, AY + 0.95, zf + 0.40 + 0.50, 0.40, 7, 'hemp', (0.62, 0.56, 0.50), bow=-0.02)
    m.build('ox_cart_gear', c)
    Vt, Ft = m.tri_soup()
    near = Vt[:, 1] < 1.4
    cover = BVHTree.FromPolygons(Vt.tolist(), Ft[near[Ft].all(1)].tolist())
    n = ox_fur(c, V, F, N, fld, ex, rng, cover, 5)
    cy = (V[:, 1].min() + AY + 1.0) / 2
    for ob in c.objects:
        ob.location = (ob.location[0] - cx, ob.location[1] - cy, ob.location[2])
    print('OXCART body', len(F), 'gear', m.tris(), 'hair', n, 'len', V[:, 1].min() - cy, flush=True)


def cart_empty():
    """Empty freight cart, shaft tips resting on the ground"""
    import kit_animals_cart as CT
    import kit_animals_load as LD
    import kit_wares as K
    from kit_wares import R3

    c = coll('A_cart_empty')
    m = K.M()
    b, zf = CT.cart(ztip=0.97, ytip=-2.75, y0=-0.92, y1=0.92, W=0.54, rail=0.30, seed=8, rot=(0.33, 0.05), closed=False)
    ax = np.array([0, 0, CT.RW])
    rg = np.random.default_rng(4)
    LD.rolled(b, 0.95, 0.075, 'mat', (0.85, 0.8, 0.74), R3(0, 0, 86), (0.02, 0.62, zf + 0.075), 43, thick=0.010, ties=2)
    t = np.linspace(0, 2 * np.pi * 5.5, 240)
    K.rope(
        b,
        np.stack(
            [
                -0.22 + (0.15 - 0.012 * np.sin(t * 0.31)) * np.cos(t),
                -0.50 + (0.13 + 0.01 * np.sin(t * 0.7)) * np.sin(t),
                zf + 0.012 + 0.0022 * t + 0.004 * np.sin(t * 2.3),
            ],
            -1,
        ),
        0.0095,
    )
    for _ in range(170):
        p = np.array([rg.uniform(-0.48, 0.48), rg.uniform(-0.85, 0.85), zf + 0.004 + abs(rg.normal()) * 0.012])
        a = rg.uniform(0, 6.28)
        L = rg.uniform(0.06, 0.22)
        d = np.array([math.cos(a), math.sin(a), rg.normal() * 0.05]) * L / 2
        K.tube(b, [p - d, p + [0, 0, 0.006], p + d], 0.0016, 'straw', sides=4, caps=False)
    lo = min(p[0][(p[0][:, 1] < -2.0)][:, 2].min() for p in b.P if (p[0][:, 1] < -2.0).any())
    D_ = 2.70
    th = math.asin((CT.RW - 0.02) / math.hypot(D_, lo - CT.RW)) + math.atan2(lo - CT.RW, D_)
    # The wheels don't rotate with the rest: after the whole body is tilted they've only changed phase and are still round
    m.join(b, R3(math.degrees(th), 0, 0), ax - R3(math.degrees(th), 0, 0) @ ax)
    P = m.allv()
    tip = P[P[:, 1] < -2.3]
    print('lowest shaft end', tip[:, 2].min(), 'lowest wheel point', P[np.abs(P[:, 1]) < 0.5][:, 2].min())
    # The yoke is still lashed to the shafts, lying on the ground
    tp = [R3(math.degrees(th), 0, 0) @ (np.array([s * 0.425, -2.66, 0.96]) - ax) + ax for s in (1, -1)]
    u = np.linspace(-1, 1, 9)
    Y = np.stack(
        [
            u * 0.445,
            np.full(9, tp[0][1]) + 0.02 - 0.18 * np.clip(1 - np.abs(u) ** 2.3, 0, 1),
            np.full(9, tp[0][2] + 0.055) + 0.13 * np.clip(1 - np.abs(u) ** 2.3, 0, 1),
        ],
        -1,
    )
    K.tube(
        m,
        K.spline(Y, 0.02),
        [0.026, 0.034, 0.040, 0.046, 0.050, 0.046, 0.040, 0.034, 0.026],
        'pole',
        (0.62, 0.55, 0.47),
        sides=16,
    )
    for p in tp:
        CT.lash(m, p + [0, 0.02, 0.03], (0, 1, -0.3), 0.056, 4, 0.0065, seed=2)
    # Stones / wooden chocks wedged in front of and behind the wheels
    for s, y in ((1, 0.40), (1, -0.40), (-1, 0.42)):
        K.blob(
            m,
            (0.17, 0.13, 0.12),
            'mud',
            int(y * 100) + s + 60,
            0.22,
            1.8,
            14,
            (0.62, 0.62, 0.62),
            (s * CT.TW + 0.01, y, 0.045),
            R3(0, 0, 20 * s),
        )
    P = m.allv()
    cy = (P[:, 1].min() + P[:, 1].max()) / 2
    o = m.build('cart_empty', c)
    o.location = (0, -cy, 0)
    print('CART_EMPTY tris', m.tris(), P.min(0).round(2), P.max(0).round(2), flush=True)


# ---------------- Donkey ----------------
DK = dict(
    seed=9, base=(0.150, 0.122, 0.096), dark=(0.030, 0.023, 0.019), lite=(0.46, 0.42, 0.36), skin=(0.075, 0.062, 0.052)
)


def donkey_fields(V, F, R, W, NR, X, lk):
    import kit_animals_quad as Q

    N = normals(V, F)
    w = lambda *k: W[:, [Q.DKN.index(i) for i in k]].sum(1)
    x, y, z = R.T
    sd = lk['seed']
    vn = lambda sc, k, o=3: FU.vnoise(R, sc, sd + k, o)
    head, jaw, ear, neck, spine, tail = [w(k) for k in ('head', 'jaw', 'ear', 'neck', 'spine', 'tail')]
    hj = head + jaw
    leg = w('fleg', 'hleg')
    low = w('flow', 'hlow')
    hoofw = w('fhoof', 'hhoof')
    J = X['J']
    xc = 0.05
    de = np.min([np.linalg.norm(V - e, axis=1) for e in X['eyes']], axis=0)
    mz = hj * smooth(1.13 - z, 0, 0.09)
    nose = hj * smooth(-y - 0.45 * (z - 0.95), 1.625, 1.665) * smooth(1.04 - z, 0, 0.05)
    hoof = hoofw * smooth(
        np.where(y < 0, 0.085, 0.0) + 0.03 * 0 - (z - np.where(y < -0.75, 0.0, np.where(y < 0, 0.0, -0.03))), 0, 0.02
    )
    zl = V[:, 2]
    hoof = hoofw * smooth(0.075 - zl, 0, 0.012)
    lift = np.abs(V[:, 2])
    fl = np.zeros_like(V)
    # The raised front hoof: identified from the bone positions
    for k in ('L_Hoof_019', 'R_Hoof_024', 'L_Back_Hoof_029', 'R_Back_Hoof_038'):
        kk = [q for q in J if q == k]
        if kk and J[k][2] > 0.10:
            hoof = np.maximum(
                hoof,
                hoofw
                * (
                    1
                    - smooth(
                        np.linalg.norm(
                            V
                            - (
                                J[k]
                                + (J[k] - J[k.replace('Hoof', 'Ankle').replace('019', '018').replace('024', '023')])
                                * 0.9
                            ),
                            axis=1,
                        ),
                        0.045,
                        0.070,
                    )
                ),
            )
    crest = (
        np.exp(-(((x - 0.07) / 0.026) ** 2))
        * smooth(NR[:, 2] - 0.3 * NR[:, 1] * 0, 0.45, 0.8)
        * smooth(-y, 0.70, 0.82)
        * (1 - smooth(-y, 1.40, 1.50))
        * np.clip(neck + spine + head, 0, 1)
    )
    fore = (
        np.exp(-(((x - 0.07) / 0.04) ** 2))
        * smooth(-y, 1.40, 1.46)
        * (1 - smooth(-y, 1.52, 1.57))
        * smooth(z, 1.55, 1.66)
        * head
    )
    dors = np.exp(-(((x - xc) / 0.020) ** 2)) * smooth(NR[:, 2], 0.6, 0.9) * spine
    cross = np.exp(-(((y + 0.60 + 0.15 * (1.35 - z)) / 0.026) ** 2)) * smooth(z, 0.92, 1.02) * spine
    belly = spine * smooth(-NR[:, 2], 0.05, 0.7) * smooth(1.0 - z, 0, 0.2)
    inner = (leg + 0.4 * low) * smooth(-np.sign(x - xc) * NR[:, 0], 0.1, 0.7)
    sw = tail * smooth(1.02 - z, 0, 0.10)
    Lm = (
        0.028 * spine
        + 0.027 * neck
        + 0.010 * head
        + 0.013 * jaw
        + 0.015 * ear
        + 0.020 * leg
        + 0.010 * low
        + 0.009 * hoofw
        + 0.018 * tail
        + 0.010 * belly
    )
    Lm = Lm * (1 + 0.35 * vn(2.4, 1))
    Lm = np.maximum(Lm * (1 - crest), 0.072 * crest)
    Lm = np.maximum(Lm, 0.055 * fore)
    Lm = np.maximum(Lm, 0.20 * sw)
    Lm += 0.010 * hoofw * smooth(zl, 0.08, 0.12) * (1 - hoof)
    H = FU.nrm(np.mean(X['eyes'], 0) - J['Head_07'])
    nosev = FU.nrm(np.array([0, -0.35, -0.9]))
    fl = (
        spine[:, None] * np.array([0, 1, -0.5])
        + neck[:, None] * np.array([0, 0.8, -0.6])
        + hj[:, None] * np.array([0, 0.25, -1.0]) * 1.0
        + (leg + low + hoofw)[:, None] * np.array([0, 0.12, -1])
        + tail[:, None] * np.array([0, 0.1, -1])
    )
    for s_, k in ((1, 'L_Ear_011'), (-1, 'R_Ear_012')):
        m = ear * ((x - 0.07) * s_ > 0)
        fl += m[:, None] * np.array([0.35 * s_, -0.1, 1.0])
    fl = fl * (1 - np.maximum(crest, fore))[:, None] + np.maximum(crest, fore)[:, None] * np.array([0, 0.12, 1.0])
    base, dark, lite = [np.array(lk[k]) for k in ('base', 'dark', 'lite')]
    dk = np.clip(
        0.95 * dors
        + 0.85 * cross * (0.7 + 0.4 * vn(9, 3))
        + 1 * crest
        + 0.9 * fore
        + 0.95 * sw
        + 0.30 * smooth(vn(1.3, 4), 0.0, 0.4) * spine
        + 0.75 * ear * smooth(z, 1.84, 1.95)
        + 0.20 * neck * smooth(NR[:, 2], 0, 0.8)
        + 0.4 * low * smooth(np.sin(z * 95 + 3 * vn(3, 5)), 0.2, 0.9) * 0.5,
        0,
        1,
    )[:, None]
    pale = np.clip(
        0.92 * belly
        + 0.85 * inner
        + 0.95 * mz
        + 0.85 * np.exp(-((de / 0.040) ** 2)) * hj
        + 0.35 * (low + hoofw)
        + 0.25 * jaw,
        0,
        1,
    )[:, None]
    sk = (
        FU.vnoise(R * np.array([11, 3, 16]), 1, sd + 21, 3)[:, None] * (1 - np.clip(leg + low + hoofw, 0, 1))[:, None]
        + FU.vnoise(R * np.array([15, 15, 3]), 1, sd + 22, 3)[:, None] * np.clip(leg + low + hoofw, 0, 1)[:, None]
    )
    col = base * (1 - dk) + dark * dk
    col = col * (1 - pale) + lite * pale
    col = col * (1 + 0.42 * sk) * (1 + 0.34 * vn(0.9, 2)[:, None] + 0.22 * vn(3.1, 12)[:, None])
    br = (smooth(vn(1.7, 8), 0.0, 0.35) * spine)[:, None]
    col = col * (1 - 0.35 * br) + np.array([0.175, 0.118, 0.075]) * 0.35 * br
    ns = (0.80 * nose)[:, None]
    col = col * (1 - ns) + np.array([0.07, 0.058, 0.05]) * ns
    col, du = dustmix(col, V, 0.34, 0.40, sd)
    fld = dict(
        len=Lm,
        lift=np.clip(0.22 + 0.75 * np.maximum(crest, fore) + 0.15 * ear + 0.1 * sw, 0, 1),
        droop=np.clip(0.12 + 0.9 * sw + 0.15 * belly, 0, 1),
        flow=fl,
        wav=np.full(len(V), 0.22) + 0.15 * sw,
        cl=np.clip(0.40 - 0.14 * hj + 0.35 * crest, 0, 0.85),
        rad=np.interp(Lm, [0.004, 0.012, 0.03, 0.06, 0.2], [0.00030, 0.00038, 0.00048, 0.0008, 0.0007]),
        col=col,
        tip=col * 1.25,
    )
    skin = np.array(lk['skin'])
    mx = np.clip(0.78 - 0.2 * nose, 0, 0.8)[:, None]
    sc = skin * (1 - mx) + col * 0.9 * mx
    q = (np.exp(-((de / 0.022) ** 2)) * hj)[:, None]
    sc = sc * (1 - 0.9 * q) + np.array([0.018, 0.014, 0.012]) * 0.9 * q
    h = np.clip(hoof, 0, 1)[:, None]
    sc = sc * (1 - h) + np.array([0.085, 0.070, 0.056]) * (0.8 + 0.6 * vn(8, 13, 2)[:, None]) * h
    cav = np.clip(-X['cav'], 0, 1)[:, None] * np.clip(mz + nose, 0, 1)[:, None]
    sc = sc * (1 - 0.85 * cav) + np.array([0.012, 0.009, 0.008]) * 0.85 * cav
    return (
        N,
        fld,
        sc,
        0.82 - 0.25 * nose - 0.15 * hoof,
        dict(
            bare=(1 - 0.75 * nose) * (1 - np.clip(hoof * 1.2, 0, 1)) * smooth(de, 0.016, 0.024),
            hj=hj,
            long=np.maximum(np.maximum(crest, fore), sw),
        ),
    )


def donkey():
    """Pack donkey: felt pad, two wicker panniers (melons / covered with cloth), girth, breeching, halter"""
    import kit_animals_quad as Q
    import kit_wares as K
    import kit_animals_cart as CT
    from kit_wares import R3

    c = coll('A_donkey')
    V, F, R, W, NR, X = Q.donkey_pose('walk', 8)
    X = dict(X, cav=cavity(V, F))
    lk = DK
    N, fld, sc, rgh, ex = donkey_fields(V, F, R, W, NR, X, lk)
    rng = np.random.default_rng(lk['seed'])
    body_obj('donkey', V, F, sc, rgh, c, skin_mat('M_hide_short', 210, 0.5))
    m = K.M()
    bv = BVHTree.FromPolygons(V.tolist(), F.tolist())
    if not bpy.data.materials.get('M_eye'):
        eyemat()
    for p in X['eyes']:
        i = np.argsort(np.linalg.norm(V - p, axis=1))[:40]
        n = FU.nrm(N[i].mean(0))
        p = V[i].mean(0) - n * 0.010
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.0175, location=p)
        o = bpy.context.object
        o.name = 'donkey_eye'
        o.data.materials.append(bpy.data.materials['M_eye'])
        bpy.ops.object.shade_smooth()
        [q.objects.unlink(o) for q in o.users_collection]
        c.objects.link(o)
        CT.lids(m, p, n, 0.0175, sc[i].mean(0) * 0.62, fw=(0, -0.45, -0.9), o1=25, o2=-27, mat='horn')
    cx = float(V[(np.abs(V[:, 1] - 0.05) < 0.02)][:, 0].mean()) * 0.5
    zt = float(V[np.abs(V[:, 1] - 0.05) < 0.03][:, 2].max())
    CT.backcloth(m, bv, -0.33, 0.43, 1.30, 0.020, 'felt', (0.42, 0.33, 0.25), 0.92, cx, 3, hang=0.02)
    CT.backcloth(m, bv, -0.25, 0.35, 1.02, 0.040, 'goathair', (0.9, 0.85, 0.8), 0.92, cx, 5, sag=0.008)
    # Pack saddle: two crossbars + V-shaped wooden bows front and back
    for y in (-0.13, 0.23):
        for s in (1, -1):
            K.box(
                m,
                (0.038, 0.045, 0.36),
                'wood',
                R3(0, -s * 40, 0),
                (cx + s * 0.075, y + s * 0.022, zt + 0.065),
                (0.75, 0.66, 0.56),
                seed=int(y * 90) + s,
                bev=0.006,
            )
        CT.lash(m, (cx, y, zt + 0.150), (0, 1, 0), 0.036, 4, 0.005, seed=2)
    for s in (1, -1):
        K.tube(
            m,
            [(cx + s * 0.165, -0.28, zt + 0.03), (cx + s * 0.17, 0.05, zt + 0.028), (cx + s * 0.165, 0.38, zt + 0.032)],
            0.017,
            'pole',
            (0.8, 0.7, 0.6),
            sides=10,
        )
    # Panniers
    ang = 9
    BK = []
    for s, sd in ((1, 51), (-1, 52)):
        b = K.M()
        at = K.basket(
            b,
            [(0.115, 0), (0.150, 0.03), (0.185, 0.18), (0.205, 0.34), (0.215, 0.44)],
            ns=30,
            pitch=0.0125,
            wr=0.0052,
            tint=(0.88, 0.80, 0.72) if s > 0 else (0.66, 0.58, 0.50),
            oval=(0.82, 1.22),
            seed=sd,
            sag=0.03,
            rimr=0.012,
        )
        rg = np.random.default_rng(sd)
        if s > 0:
            for k in range(26):
                q = rg.uniform(-1, 1, 2)
                while np.hypot(*q) > 0.80:
                    q = rg.uniform(-1, 1, 2)
                L = k < 14
                r = rg.uniform(0.034, 0.046)
                cl = [(0.42, 0.36, 0.10), (0.50, 0.43, 0.17), (0.30, 0.33, 0.10), (0.52, 0.42, 0.12)][rg.integers(4)]
                K.blob(
                    b,
                    (r * 2, r * 2, r * rg.uniform(2.3, 2.8)),
                    'fruit',
                    sd + k,
                    0.03,
                    2,
                    14,
                    cl,
                    (q[0] * 0.165, q[1] * 0.25, (0.385 if L else 0.425 + 0.03 * (1 - np.hypot(*q)))),
                    R3(rg.uniform(50, 130), rg.uniform(0, 360), rg.uniform(0, 360)),
                    shape=lambda U: 1 + 0.025 * np.cos(np.arctan2(U[:, 1], U[:, 0]) * 9),
                )
            for k in range(90):
                a = rg.uniform(0, 6.28)
                q = np.array(
                    [
                        0.17 * np.cos(a) * rg.uniform(0.5, 1.05),
                        0.255 * np.sin(a) * rg.uniform(0.5, 1.05),
                        0.405 + rg.uniform(0, 0.04),
                    ]
                )
                d = nrm3(rg.normal(size=3) * [1, 1, 0.35]) * rg.uniform(0.04, 0.09)
                K.tube(b, [q - d, q + [0, 0, 0.008], q + d], 0.0014, 'straw', sides=4, caps=False)
        else:
            hz = lambda X_, Y_: np.where(
                np.hypot(X_ / 0.178, Y_ / 0.265) < 1.0,
                0.455 + 0.075 * np.sqrt(np.maximum(1 - (np.hypot(X_ / 0.178, Y_ / 0.265)) ** 2, 0)),
                0.455 - 1.15 * (np.hypot(X_ / 0.178, Y_ / 0.265) - 1.0) * 0.19 * 2.1,
            )
            K.drape(
                b,
                None,
                -0.30,
                0.30,
                -0.42,
                0.42,
                'burlap',
                (0.55, 0.47, 0.37),
                84,
                sd,
                0.008,
                ell=(0.178, 0.265, 0.452, 0.075),
            )
            t = np.linspace(0, 2 * np.pi, 60)
            K.rope(b, np.stack([0.198 * np.cos(t), 0.290 * np.sin(t), 0.405 + 0.006 * np.sin(t * 5)], -1), 0.0055)
        m.join(b, R3(0, s * ang, 0) @ R3(0, 0, rg.uniform(-3, 3)), (cx + s * 0.425, 0.05, zt - 0.505))
        for y in (-0.13, 0.23):
            p0 = np.array([cx + s * 0.168, y, zt + 0.03])
            p1 = np.array([cx + s * (0.425 + 0.045), 0.05 + (y - 0.05) * 1.0, zt - 0.075])
            CT.lash(m, p0, (0, 1, 0), 0.024, 3, 0.0055, seed=3)
            K.rope(
                m,
                K.spline(
                    [
                        p0 + [0, 0, 0.022],
                        (p0 + p1) / 2 + [0, 0, 0.035],
                        p1 + [s * 0.02, 0, 0.012],
                        p1 + [s * 0.035, 0, -0.10],
                        p1 + [s * 0.01, 0, -0.24],
                    ],
                    0.012,
                ),
                0.0062,
            )
            K.rope(
                m,
                K.spline(
                    [p0 + [0, 0.012, 0.022], (p0 + p1) / 2 + [0, 0.012, 0.030], p1 + [-s * 0.06, 0.01, 0.02]], 0.012
                ),
                0.0062,
            )

    # Girth, breeching, breast strap
    def ray(o, d, off):
        h = bv.ray_cast(Vector(o), Vector(d))
        return (np.array(h[0]) + FU.nrm(np.array(d)) * off) if h[0] else None

    for yy in (-0.10, 0.12):
        o = np.array([cx, yy, 0.85])
        a = np.linspace(math.radians(70), math.radians(290), 50)
        d = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
        P = np.array([ray(o, k, 0.010) for k in d])
        CT.strap(m, P, d, 0.036, 0.005, 'goathair', (1, 0.9, 0.8))
    o = np.array([cx, 0.45, 0.92])
    a = np.linspace(-1.45, 1.45, 60)
    d = np.stack([np.sin(a), np.cos(a), -0.16 * np.cos(a)], 1)
    P = [ray(o, k, 0.012) for k in d]
    ok = [i for i, p in enumerate(P) if p is not None]
    P = np.array([P[i] for i in ok])
    d = d[ok]
    CT.strap(
        m,
        np.vstack([[cx - 0.17, 0.37, zt + 0.02], P[3:-3], [cx + 0.17, 0.37, zt + 0.02]]),
        np.vstack([[-1, 0, 0], d[3:-3], [1, 0, 0]]),
        0.030,
        0.006,
        'leather',
        (0.6, 0.5, 0.42),
    )
    o = np.array([cx, -0.45, 0.86])
    d = np.stack([np.sin(a), -np.cos(a), 0 * a], 1)
    P = [ray(o, k, 0.012) for k in d]
    ok = [i for i, p in enumerate(P) if p is not None]
    P = np.array([P[i] for i in ok])
    d = d[ok]
    CT.strap(
        m,
        np.vstack([[cx - 0.17, -0.27, zt + 0.02], P[4:-4], [cx + 0.17, -0.27, zt + 0.02]]),
        np.vstack([[-1, 0, 0], d[4:-4], [1, 0, 0]]),
        0.030,
        0.006,
        'leather',
        (0.6, 0.5, 0.42),
    )
    # Halter
    hd = X['J']['Head_07']
    ey = np.mean(X['eyes'], 0)
    ns_ = V[(R[:, 1] < -1.62) & (R[:, 2] < 1.0)].mean(0)
    ax = FU.nrm(ns_ - ey)
    sd_ = np.array([1.0, 0, 0])
    up = np.cross(sd_, ax)
    up = up if up[1] < 0 else -up

    def ring(t, tilt=0, off=0.006, a0=0, a1=2 * np.pi, n=44):
        ce = ey + ax * t - up * 0.035
        a = np.linspace(a0, a1, n)
        d = np.outer(np.cos(a), up + ax * tilt) + np.outer(np.sin(a), sd_)
        P = [ray(ce, k, off) for k in d]
        return np.array([p for p in P if p is not None])

    nb = ring(0.155)
    hb = ring(-0.055, -0.55)
    K.rope(m, np.vstack([nb, nb[:1]]), 0.0058)
    K.rope(m, np.vstack([hb, hb[:1]]), 0.0058)
    cc = ey + ax * 0.05 - up * 0.05
    for s in (1, -1):
        a_ = nb[np.argmin(np.where((nb[:, 0] - ey[0]) * s > 0, np.abs((nb - ey) @ up + 0.035), 9))]
        b_ = hb[np.argmin(np.where((hb[:, 0] - ey[0]) * s > 0, np.abs((hb - ey) @ up + 0.06), 9))]
        q = []
        for t in np.linspace(0, 1, 12):
            p = a_ + (b_ - a_) * t
            o_ = np.array([ey[0], p[1], p[2]])
            h = ray(o_, (s, 0, 0), 0.006)
            q.append(h if h is not None else p)
        K.rope(m, np.array(q), 0.0055)
    chin = nb[np.argmin((nb - ey) @ up)]
    e = np.array([cx + 0.20, -0.26, zt + 0.03])
    k = np.linspace(0, 1, 40)
    q = chin + (e - chin) * k[:, None]
    q[:, 2] -= 0.62 * 4 * k * (1 - k) * (1.1 - 0.4 * k) * 0.75
    q[:, 0] += 0.20 * np.sin(k * np.pi)
    K.rope(m, q, 0.0065)
    K.blob(m, (0.028, 0.028, 0.028), 'rope', 6, 0.15, 3, 8, (0.9, 0.9, 0.9), chin)
    CT.lash(m, e, (0, 1, 0), 0.024, 4, 0.0062, seed=4)
    m.build('donkey_gear', c)
    Vt, Ft = m.tri_soup()
    cover = BVHTree.FromPolygons(Vt.tolist(), Ft.tolist())
    mat = FU.fur_mat('M_fur_short2', 0.42)
    lg = np.clip(ex['long'] * 1.6, 0, 1)
    obs = []
    for nm, dn, K_, cl in (
        ('s', 52000 * (1 - lg) * ex['bare'] * (1 + 0.9 * ex['hj']), 5, 0.030),
        ('l', 150000 * lg * ex['bare'], 6, 0.012),
    ):
        o, n = FU.make(
            'dk_' + nm,
            V,
            F,
            N,
            dict(fld, dens=dn),
            rng,
            mat,
            K=K_,
            cover=cover,
            cover_d=0.05,
            clump=cl,
            seed=9,
            above=0.0055,
        )
        obs.append(o)
    o, n = FU.merge('donkey_fur', obs)
    c.objects.link(o)
    for ob in c.objects:
        ob.location = (ob.location[0] - cx, ob.location[1], ob.location[2])
    print('DONKEY body', len(F), 'gear', m.tris(), 'hair', n, flush=True)


nrm3 = FU.nrm
ALL = ['camel_walk', 'camel_stand', 'camel_kneel', 'ox_cart', 'cart_empty', 'donkey']


def build(names=None):
    for n in names or ALL:
        if n.startswith('camel_'):
            camel(n[6:])
        else:
            globals()[n]()


def save(path):
    """Write to a temp file and rename, so nobody reads half a file"""
    for i in list(bpy.data.images):
        if not i.users:
            bpy.data.images.remove(i)
    tmp = os.path.join(os.path.dirname(path), '.tmp_' + os.path.basename(path))
    bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True, relative_remap=False)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(filepath=tmp, compress=True)
    os.replace(tmp, path)
    b = tmp + '1'
    if os.path.exists(b):
        os.remove(b)
    print('SAVED', path, round(os.path.getsize(path) / 1e6, 1), 'MB', flush=True)


if __name__ == '__main__':
    import look

    look.reset()
    build()
    save(ROOT + '/kit/animals.blend')

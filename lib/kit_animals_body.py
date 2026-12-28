"""Animal bodies: start from CC-BY models, reshape and pose them. Camel = 2d7070 (walking dromedary) turned into a two-humped Bactrian.
Interface: camel_pose(name) -> (V vertices in meters, F triangles, R original coordinates of each vertex (for fur zoning), J joints); cached in assets/animals/work/
"""

import bpy
import bmesh
import numpy as np
import os
import math
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WK = ROOT + '/assets/animals/work/'
SRC = ROOT + '/assets/animals/src/'
os.makedirs(WK, exist_ok=True)
S = 0.352  # Source units -> meters


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def load_glb(path):
    """glb -> welded triangle mesh (V,F), no materials"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    V = []
    F = []
    n = 0
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    for o in new:
        if o.type != 'MESH':
            continue
        me = o.data
        v = np.empty(len(me.vertices) * 3, 'f')
        me.vertices.foreach_get('co', v)
        v = v.reshape(-1, 3)
        M = np.array(o.matrix_world)
        v = v @ M[:3, :3].T + M[:3, 3]
        me.calc_loop_triangles()
        t = np.empty(len(me.loop_triangles) * 3, 'i')
        me.loop_triangles.foreach_get('vertices', t)
        V.append(v)
        F.append(t.reshape(-1, 3) + n)
        n += len(v)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    V = np.concatenate(V)
    F = np.concatenate(F)
    me = new_mesh('t', V, F)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4 * np.ptp(V[:, 2]))
    bm.to_mesh(me)
    V, F = arrays(me)
    bpy.data.meshes.remove(me)
    return V, F


def new_mesh(name, V, F):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V).tolist(), [], np.asarray(F).tolist())
    return me


def arrays(me):
    v = np.empty(len(me.vertices) * 3, 'f')
    me.vertices.foreach_get('co', v)
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, 'i')
    me.loop_triangles.foreach_get('vertices', t)
    return v.reshape(-1, 3).astype(float), t.reshape(-1, 3)


def remesh(V, F, vox, smooth_it=2):
    me = new_mesh('r', V, F)
    o = bpy.data.objects.new('r', me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new('r', 'REMESH')
    m.mode = 'VOXEL'
    m.voxel_size = vox
    m.adaptivity = 0
    if smooth_it:
        s = o.modifiers.new('s', 'CORRECTIVE_SMOOTH') if 0 else o.modifiers.new('s', 'SMOOTH')
        s.factor = 0.5
        s.iterations = smooth_it
    dg = bpy.context.evaluated_depsgraph_get()
    V2, F2 = arrays(o.evaluated_get(dg).data)
    bpy.data.objects.remove(o, do_unlink=True)
    return V2, F2


def decimate(V, F, keep, target):
    me = new_mesh('d', V, F)
    o = bpy.data.objects.new('d', me)
    bpy.context.scene.collection.objects.link(o)
    g = o.vertex_groups.new(name='k')
    q = np.round(keep * 20).astype(int)
    for k in range(1, 21):
        i = np.where(q == k)[0]
        if len(i):
            g.add(i.tolist(), k / 20, 'REPLACE')
    m = o.modifiers.new('d', 'DECIMATE')
    m.ratio = min(1, target / len(F))
    m.vertex_group = 'k'
    m.invert_vertex_group = True
    m.vertex_group_factor = 3
    V2, F2 = arrays(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    bpy.data.objects.remove(o, do_unlink=True)
    return V2, F2


def edges(F):
    return np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)


def lap(V, F, w, it=10, f=0.5):
    """Local smoothing weighted by w"""
    E = edges(F)
    deg = np.bincount(E.ravel(), minlength=len(V))[:, None]
    V = V.copy()
    for _ in range(it):
        a = np.zeros_like(V)
        np.add.at(a, E[:, 0], V[E[:, 1]])
        np.add.at(a, E[:, 1], V[E[:, 0]])
        V += (a / deg - V) * w[:, None] * f
    return V


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for i in range(3):
        np.add.at(N, F[:, i], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


# ---------- Camel ----------
CX = 0.5
LEG = 0.87
ZK = 3.05
ZTOP = np.array(
    [
        (-1.5, 4.46),
        (-1.1, 4.83),
        (-0.7, 5.11),
        (-0.3, 5.23),
        (-0.1, 5.52),
        (0.1, 5.71),
        (0.3, 5.83),
        (0.5, 5.90),
        (0.7, 5.94),
        (0.9, 5.93),
        (1.1, 5.87),
        (1.3, 5.77),
        (1.5, 5.57),
        (1.7, 5.39),
        (1.9, 5.14),
        (2.1, 5.02),
        (2.5, 4.82),
    ]
)
HUMPS = [
    (-0.12, 1.08, 0.62, 0.50),
    (1.62, 0.98, 0.66, 0.52),
]  # y center, height, half length, half width (source units)


def leg_z(z):
    return np.where(
        z < ZK - 0.5,
        z * LEG,
        np.where(z > ZK + 0.5, z - ZK * (1 - LEG), 0)
        + np.where(
            (z >= ZK - 0.5) & (z <= ZK + 0.5),
            (1 - smooth(z, ZK - 0.5, ZK + 0.5)) * z * LEG + smooth(z, ZK - 0.5, ZK + 0.5) * (z - ZK * (1 - LEG)),
            0,
        ),
    )


def camel_warp(P, hump=0, lean=(0.10, -0.14)):
    """Source coordinates -> remove the single hump, (optionally) add two humps, shorten the legs"""
    P = np.array(P, float)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    zt = np.interp(y, ZTOP[:, 0], ZTOP[:, 1])
    zb = np.minimum(zt, np.interp(y, [-0.5, 0.6, 1.9], [5.17, 4.98, 5.05]))
    zc = 4.72
    k = (zb - zc) / np.maximum(zt - zc, 0.05)
    inr = (y > -0.6) & (y < 2.1) & (z > zc)
    z = np.where(inr, zc + (z - zc) * k, z)
    if hump:
        sx = np.interp(y, [-0.5, 0.7, 1.9], [0.45, 0.52, 0.62])
        for i, (yc, H, a, b) in enumerate(HUMPS):
            u = np.sqrt(((y - yc) / a) ** 2 + ((x - sx) / b) ** 2)
            up = smooth(z, 4.25, 4.7)
            h = H * (np.maximum(1 - u**2, 0)) ** 0.85 + 0.16 * np.exp(-((u / 1.25) ** 2))
            z = z + h * up
            x = x + lean[i] * np.maximum(h / H, 0) ** 2 * up
            y = y + (0.06 if i else -0.03) * (h / H) ** 2 * up
    return np.stack([x - CX, y, leg_z(z)], 1)


J0 = {  # Joints (source coordinates)
    'scapL': (0.95, -0.72, 4.65),
    'shoL': (0.95, -1.12, 3.95),
    'elbL': (0.84, -0.62, 3.12),
    'carL': (0.93, -0.98, 1.78),
    'fetL': (1.27, -1.45, 0.45),
    'toeL': (1.45, -1.95, 0.12),
    'scapR': (0.0, -0.72, 4.65),
    'shoR': (-0.05, -0.98, 3.95),
    'elbR': (-0.02, 0.08, 3.06),
    'carR': (-0.14, 0.22, 1.86),
    'fetR': (-0.47, 0.42, 0.47),
    'toeR': (-0.56, -0.05, 0.12),
    'hipL': (0.95, 2.4, 4.25),
    'stiL': (1.02, 1.98, 3.02),
    'hocL': (1.14, 2.64, 1.84),
    'hfeL': (1.39, 2.2, 0.45),
    'htoL': (1.53, 1.75, 0.12),
    'hipR': (0.15, 2.55, 4.25),
    'stiR': (0.06, 2.92, 2.98),
    'hocR': (-0.02, 3.96, 2.02),
    'hfeR': (-0.38, 3.92, 0.45),
    'htoR': (-0.48, 3.55, 0.12),
    'pel': (0.55, 2.8, 4.4),
    'mid': (0.5, 1.1, 4.35),
    'chs': (0.42, -0.7, 4.25),
    'nk1': (0.3, -1.35, 3.95),
    'nk2': (0.27, -2.05, 3.88),
    'nk3': (0.29, -2.65, 4.3),
    'pol': (0.38, -2.85, 5.12),
    'nos': (0.49, -4.15, 5.1),
    'tl0': (0.55, 3.0, 4.3),
    'tl1': (0.3, 3.55, 3.85),
    'tl2': (0.13, 3.8, 3.1),
}
BONES = [
    ('spB', 'pel', 'mid', None),
    ('spF', 'mid', 'chs', 'spB'),
    ('nk1', 'chs', 'nk1', 'spF'),
    ('nk2', 'nk1', 'nk2', 'nk1'),
    ('nk3', 'nk2', 'nk3', 'nk2'),
    ('nk4', 'nk3', 'pol', 'nk3'),
    ('head', 'pol', 'nos', 'nk4'),
    ('tl1', 'tl0', 'tl1', 'spB'),
    ('tl2', 'tl1', 'tl2', 'tl1'),
]
for s in 'LR':
    BONES += [
        ('scap' + s, 'scap' + s, 'sho' + s, 'spF'),
        ('hum' + s, 'sho' + s, 'elb' + s, 'scap' + s),
        ('rad' + s, 'elb' + s, 'car' + s, 'hum' + s),
        ('mc' + s, 'car' + s, 'fet' + s, 'rad' + s),
        ('ft' + s, 'fet' + s, 'toe' + s, 'mc' + s),
        ('fem' + s, 'hip' + s, 'sti' + s, 'spB'),
        ('tib' + s, 'sti' + s, 'hoc' + s, 'fem' + s),
        ('mt' + s, 'hoc' + s, 'hfe' + s, 'tib' + s),
        ('hft' + s, 'hfe' + s, 'hto' + s, 'mt' + s),
    ]


def heat(V2, F2, J, BONES):
    """Bone heat weights"""
    me = new_mesh('c', V2, F2)
    o = bpy.data.objects.new('c', me)
    bpy.context.scene.collection.objects.link(o)
    ar = bpy.data.armatures.new('a')
    ao = bpy.data.objects.new('a', ar)
    bpy.context.scene.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode='EDIT')
    for n, a, b, p in BONES:
        e = ar.edit_bones.new(n)
        e.head = J[a]
        e.tail = J[b]
    bpy.ops.object.mode_set(mode='OBJECT')
    o.select_set(True)
    ao.select_set(True)
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    W = np.zeros((len(V2), len(BONES)))
    gi = {g.index: [b[0] for b in BONES].index(g.name) for g in o.vertex_groups}
    for v in me.vertices:
        for g in v.groups:
            W[v.index, gi[g.group]] = g.weight
    print('vertices without weights', (W.sum(1) < 1e-6).sum())
    bad = W.sum(1) < 1e-6
    if bad.any():
        ok = np.where(~bad)[0]
        k = kdtree.KDTree(len(ok))
        [k.insert(V2[i], i) for i in ok]
        k.balance()
        for i in np.where(bad)[0]:
            W[i] = W[k.find(V2[i])[1]]
    W /= W.sum(1)[:, None]
    bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.objects.remove(ao, do_unlink=True)
    return W


def camel_rest():
    f = WK + 'camel_rest.npz'
    if os.path.exists(f):
        d = np.load(f)
        return d['V'], d['F'], d['R'], d['W']
    V0, F0 = load_glb(SRC + '2d7070/m.glb')
    V = camel_warp(V0, hump=1)
    N = normals(V, F0)
    # Shrink the foot pads (the source model's look like slippers) and split the toes
    Jw = joints()
    for a, b in (('fetL', 'toeL'), ('fetR', 'toeR'), ('hfeL', 'htoL'), ('hfeR', 'htoR')):
        c = Jw[a] * 0.45 + Jw[b] * 0.55
        d = Jw[b] - Jw[a]
        d = np.array([d[0], d[1]])
        d /= np.linalg.norm(d)
        sd = np.array([-d[1], d[0]])
        q = V[:, :2] - c[:2]
        near = (np.linalg.norm(q, axis=1) < 0.75) & (V[:, 2] < 0.62)
        w = near * (1 - smooth(V[:, 2], 0.26, 0.60))
        al, la = q @ d, q @ sd
        V[:, :2] -= (np.outer(al, d) * 0.10 + np.outer(la, sd) * 0.20) * w[:, None]
        V[:, 2] -= w * 0.07 * np.exp(-((la / 0.045) ** 2)) * smooth(al, 0.0, 0.25)
        V[:, 2] *= 1 - 0.10 * w
    zz = V0[:, 2]
    leg = 1 - smooth(zz, 2.6, 3.3)
    V += N * (leg * 0.030 * smooth(V[:, 2], 0.2, 0.7))[:, None]
    V2, F2 = remesh(V, F0, 0.045, 1)
    kd = kdtree.KDTree(len(V))
    [kd.insert(v, i) for i, v in enumerate(V)]
    kd.balance()
    idx = np.array([kd.find(v)[1] for v in V2])
    R = V[idx]
    # Smooth the hump bases
    w = np.zeros(len(V2))
    for yc, H, a, b in HUMPS:
        w = np.maximum(w, np.exp(-((((V2[:, 1] - yc) / (a * 1.5)) ** 2) ** 2)) * smooth(V2[:, 2], 4.2, 4.5))
    V2 = lap(V2, F2, w, 14)
    J = joints()
    W = heat(V2, F2, J, BONES)
    # Fine mesh + sculpted facial features; weights transferred from the coarse mesh
    V3, F3 = remesh(V, F0, 0.0235, 1)
    w = np.zeros(len(V3))
    for yc, H, a, b in HUMPS:
        w = np.maximum(w, np.exp(-((((V3[:, 1] - yc) / (a * 1.5)) ** 2) ** 2)) * smooth(V3[:, 2], 4.2, 4.5))
    V3 = lap(V3, F3, w, 40)
    V3 = sculpt_head(V3, F3)
    kd = kdtree.KDTree(len(V2))
    [kd.insert(v, i) for i, v in enumerate(V2)]
    kd.balance()
    W3 = np.zeros((len(V3), W.shape[1]))
    for i, v in enumerate(V3):
        k = kd.find_n(v, 4)
        d = np.array([1 / (q[2] + 1e-4) for q in k])
        W3[i] = (W[[q[1] for q in k]] * d[:, None]).sum(0) / d.sum()
    np.savez(f, V=V3, F=F3, R=V3, W=W3)
    return V3, F3, V3.copy(), W3


def head_cx(y):
    return np.interp(-y, [2.6, 2.8, 3.2, 3.6, 4.0, 4.3], [0.33, 0.345, 0.385, 0.42, 0.485, 0.50]) - CX


def polyd(P, L):
    """Distance from points to a polyline and position along it"""
    L = np.asarray(L, float)
    best = np.full(len(P), 9.0)
    pos = np.zeros(len(P))
    n = len(L) - 1
    for i in range(n):
        a, b = L[i], L[i + 1]
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        m = d < best
        best[m] = d[m]
        pos[m] = (i + t[m]) / n
    return best, pos


MOUTH = [(-4.30, 5.045), (-4.16, 4.985), (-3.95, 4.955), (-3.74, 4.985), (-3.60, 5.045)]
NOST = [(-4.125, 5.205), (-4.06, 5.27), (-3.975, 5.30), (-3.93, 5.27)]
EYE = (-3.255, 5.275)


def head_feats(V, NR=None):
    """Distance fields of the facial features (V in rest coordinates)"""
    y, z = V[:, 1], V[:, 2] + ZK * (1 - LEG)
    q = np.stack([y, z], 1)
    s = V[:, 0] - head_cx(y)
    hd = smooth(-y, 2.55, 2.75) * smooth(z, 4.55, 4.75)
    dm, pm = polyd(q, MOUTH)
    dn, pn = polyd(q, NOST)
    ey = (q - np.array(EYE)) @ np.array([[0.966, -0.259], [0.259, 0.966]])
    de = np.sqrt((ey[:, 0] / 1.35) ** 2 + (ey[:, 1] / 0.8) ** 2)
    return dict(hd=hd, s=s, dm=dm, pm=pm, dn=dn, pn=pn, de=de, eu=ey[:, 1], y=y, z=z)


def sculpt_head(V, F):
    N = normals(V, F)
    f = head_feats(V)
    side = smooth(np.abs(N[:, 0]), 0.18, 0.45)
    hd = f['hd']
    G = lambda d, w: np.exp(-((d / w) ** 2))
    h = -0.050 * G(f['dm'], 0.017) + 0.018 * G(f['dm'] - 0.05, 0.03) * (
        f['z'] > np.interp(f['y'], [m[0] for m in MOUTH], [m[1] for m in MOUTH])
    )
    h = h * np.where(f['y'] < -4.2, 1, side)
    h += side * (-0.060 * G(f['dn'], 0.020) + 0.026 * G(f['dn'] - 0.052, 0.026))
    h += (
        -0.030
        * G(np.abs(f['s']), 0.013)
        * smooth(-f['y'], 4.05, 4.15)
        * smooth(f['z'], 5.02, 5.06)
        * (1 - smooth(f['z'], 5.22, 5.32))
    )
    h += side * (
        -0.045 * G(f['de'], 0.052)
        + 0.040 * G(f['de'] - 0.092, 0.026) * smooth(f['eu'], -0.02, 0.03)
        + 0.020 * G(f['de'] - 0.09, 0.024) * smooth(-f['eu'], -0.02, 0.03)
        + 0.018 * G(f['de'] - 0.17, 0.04) * smooth(f['eu'], 0, 0.06)
    )
    # Grooves along the sides of the nose bridge, muzzle wrinkles
    w = np.sin(f['z'] * 95 + np.sin(f['y'] * 23) * 1.6) * 0.0045 * smooth(-f['y'], 3.75, 3.95) * side
    V = V + N * ((h + w) * hd)[:, None]
    return lap(V, F, hd * 0.35, 2)


def joints():
    k = list(J0)
    return dict(zip(k, camel_warp([J0[i] for i in k])))


def rot(a, b):
    """Minimal rotation taking direction a to b"""
    return np.array(Vector(a).rotation_difference(Vector(b)).to_matrix())


def pose(V, W, J, dirs, root=None, Rroot=None, bones=None):
    """dirs: bone name->target direction (absolute). Bones not given follow their parent. Returns deformed vertices and joints"""
    BONES = bones or globals()['BONES']
    names = [b[0] for b in BONES]
    T = {}
    for n, a, b, p in BONES:
        Rp, tp = T[p] if p else ((np.eye(3) if Rroot is None else Rroot), None)
        h = np.array(J[a])
        hn = (Rp @ h + tp) if p else h + (np.zeros(3) if root is None else np.array(root))
        d = Rp @ (np.array(J[b]) - h)
        R = (np.asarray(dirs[n]) if np.ndim(dirs[n]) == 2 else rot(d, dirs[n]) @ Rp) if n in dirs else Rp
        T[n] = (R, hn - R @ h)
    # Dual quaternion blending so joints don't collapse
    from mathutils import Matrix

    Q = np.array([Matrix(T[n][0].tolist()).to_quaternion()[:] for n in names])
    ref = Q[0]
    t = np.array([T[n][1] for n in names])
    D = np.zeros_like(Q)
    w, x, y, z = Q.T
    D[:, 0] = -0.5 * (t[:, 0] * x + t[:, 1] * y + t[:, 2] * z)
    D[:, 1] = 0.5 * (t[:, 0] * w + t[:, 1] * z - t[:, 2] * y)
    D[:, 2] = 0.5 * (-t[:, 0] * z + t[:, 1] * w + t[:, 2] * x)
    D[:, 3] = 0.5 * (t[:, 0] * y - t[:, 1] * x + t[:, 2] * w)
    main = W.argmax(1)
    sg = np.sign(np.einsum('ij,kj->ik', Q, Q))
    sg[sg == 0] = 1
    Ws = W * sg[main]
    q = Ws @ Q
    d = Ws @ D
    nn = np.linalg.norm(q, axis=1)[:, None]
    q /= nn
    d /= nn
    qw, qv = q[:, :1], q[:, 1:]
    dw, dv = d[:, :1], d[:, 1:]
    out = V + 2 * np.cross(qv, np.cross(qv, V) + qw * V) + 2 * (qw * dv - dw * qv + np.cross(qv, dv))
    J2 = {}
    for n, a, b, p in BONES:
        J2[a] = T[n][0] @ np.array(J[a]) + T[n][1] if not p or a not in J2 else J2[a]
        J2[b] = T[n][0] @ np.array(J[b]) + T[n][1]
    return out, J2


def ground_feet(V, W, J, bones=None):
    """Put all four hooves on the ground: take the mean height as ground, then absorb each leg's difference, blended from the knee down"""
    names = [b[0] for b in (bones or BONES)]
    V = V.copy()
    legs = {
        k: W[:, [names.index(a), names.index(b)]].sum(1)
        for k, a, b in (('fL', 'ftL', 'mcL'), ('fR', 'ftR', 'mcR'), ('hL', 'hftL', 'mtL'), ('hR', 'hftR', 'mtR'))
    }
    top = {'fL': J['elbL'][2], 'fR': J['elbR'][2], 'hL': J['stiL'][2], 'hR': J['stiR'][2]}
    full = {
        'fL': ('radL', 'mcL', 'ftL'),
        'fR': ('radR', 'mcR', 'ftR'),
        'hL': ('tibL', 'mtL', 'hftL'),
        'hR': ('tibR', 'mtR', 'hftR'),
    }
    zs = {k: np.percentile(V[w > min(0.8, w.max() * 0.9), 2], 1) for k, w in legs.items()}
    g = np.mean(list(zs.values()))
    for k in legs:
        a = W[:, [names.index(n) for n in full[k]]].sum(1)
        t = np.clip((top[k] - V[:, 2]) / (top[k] - g), 0, 1)
        V[:, 2] += (g - zs[k]) * t * a
    return V


def D(ax, el, side=0):
    """Direction: angles seen from the side. el=0 forward (-Y), 90 up, -90 down, 180 back; side splays outward (+X positive)"""
    e = math.radians(el)
    v = np.array([math.tan(math.radians(side)), -math.cos(e), math.sin(e)])
    return v / np.linalg.norm(v)


def poses():
    P = {}
    P['walk'] = dict(
        d={
            'nk1': D(0, -28, 4),
            'nk2': D(0, 5, 6),
            'nk3': D(0, 50, 6),
            'nk4': D(0, 78, 5),
            'head': D(0, -6, 10),
            'tl1': D(0, -125, 0),
            'tl2': D(0, -95, 3),
        },
        root=None,
    )
    st = {
        'nk1': D(0, -22, -3),
        'nk2': D(0, 20, -6),
        'nk3': D(0, 62, -8),
        'nk4': D(0, 85, -8),
        'head': D(0, -10, -26),
        'tl1': D(0, -98, 0),
        'tl2': D(0, -88, -3),
    }
    for s, k in (('L', 1), ('R', -1)):
        a = 0 if s == 'L' else 1
        st.update(
            {
                'scap' + s: D(0, -62, 2 * k),
                'hum' + s: D(0, -122, -3 * k),
                'rad' + s: D(0, -88 - 3 * a, 2 * k),
                'mc' + s: D(0, -91 - 3 * a, 3 * k),
                'ft' + s: D(0, -36, 3 * k),
                'fem' + s: D(0, -66 - 5 * a, 3 * k),
                'tib' + s: D(0, -126 - 3 * a, 1 * k),
                'mt' + s: D(0, -84 - 5 * a, 2 * k),
                'hft' + s: D(0, -36, 3 * k),
            }
        )
    P['stand'] = dict(d=st, root=None)
    kn = {
        'nk1': D(0, -12, 3),
        'nk2': D(0, 30, 5),
        'nk3': D(0, 66, 6),
        'nk4': D(0, 86, 8),
        'head': D(0, -4, 34),
        'tl1': D(0, -118, 10),
        'tl2': D(0, -150, 40),
    }
    for s, k in (('L', 1), ('R', -1)):
        kn.update(
            {
                'scap' + s: D(0, -70, 3 * k),
                'hum' + s: D(0, -160, 10 * k),
                'rad' + s: D(0, -12, 9 * k),
                'mc' + s: D(0, 176, 4 * k),
                'ft' + s: D(0, 178, 4 * k),
                'fem' + s: D(0, -28, 16 * k),
                'tib' + s: D(0, -166, 6 * k),
                'mt' + s: D(0, -3, 2 * k),
                'hft' + s: D(0, 0, 2 * k),
            }
        )
    P['kneel'] = dict(d=kn, root=None)
    return P


def camel_pose(name, force=False):
    f = WK + f'camel_{name}.npz'
    if os.path.exists(f) and not force:
        d = np.load(f, allow_pickle=True)
        return d['V'], d['F'], d['R'], d['J'].item(), d['W'], d['NR']
    V, F, R, W = camel_rest()
    p = poses()[name]
    V2, J2 = pose(V, W, joints(), p['d'], p.get('root'))
    if name != 'kneel':
        V2 = ground_feet(V2, W, J2)
    if name == 'kneel':
        V3, F3 = remesh(V2, F, 0.026, 1)
    else:
        V3, F3 = V2, F
    kd = kdtree.KDTree(len(V2))
    [kd.insert(v, i) for i, v in enumerate(V2)]
    kd.balance()
    idx = np.array([kd.find(v)[1] for v in V3])
    keep = np.clip(
        W[:, [b[0] for b in BONES].index('head')] * 1.5
        + W[:, [i for i, b in enumerate(BONES) if b[0][:2] in ('ft', 'hf', 'mc', 'mt')]].sum(1) * 0.75,
        0,
        1,
    )[idx]
    V3, F3 = decimate(V3, F3, keep, 90000)
    idx = np.array([kd.find(v)[1] for v in V3])
    R3 = R[idx]
    zmin = np.percentile(V3[:, 2], 0.02)
    V3[:, 2] -= zmin
    V3[:, 2] = np.maximum(V3[:, 2], 0)
    c = np.array([0, (V3[:, 1].min() + V3[:, 1].max()) / 2, 0])
    V3 = (V3 - c) * S
    J3 = {k: (v - c - [0, 0, zmin]) * S for k, v in J2.items()}
    W3 = W[idx]
    NR = normals(V, F)[idx]
    np.savez(f, V=V3, F=F3, R=R3, J=np.array(J3, dtype=object), W=W3, NR=NR)
    return V3, F3, R3, J3, W3, NR

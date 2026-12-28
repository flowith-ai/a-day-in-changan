"""Bodies of the ox (base c5782e, a dairy cow with the udder removed and reshaped) and the donkey (base d839c0)."""

import bpy
import bmesh
import numpy as np
import os
import math
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree
import kit_animals_body as B
from kit_animals_body import smooth, new_mesh, arrays, remesh, decimate, normals, lap, D, SRC, WK


def load_anim(k, act, fr, skip=()):
    """Mesh of one frame of one action in a glb (welded); skip=object name prefixes to leave out"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=SRC + k + '/m.glb')
    new = [o for o in bpy.data.objects if o not in before]
    sc = bpy.context.scene
    arm = [o for o in new if o.type == 'ARMATURE'][0]
    A = [a for a in bpy.data.actions if a.name.lower().startswith(act.lower())][0]
    arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    arm.animation_data.action = A
    arm.animation_data.action_slot = A.slots[0]
    sc.frame_set(fr)
    dg = bpy.context.evaluated_depsgraph_get()
    V = []
    F = []
    n = 0
    for o in new:
        if o.type != 'MESH' or 'Icosphere' in o.name or o.name.startswith(tuple(skip) or ('~',)):
            continue
        v, f = arrays(o.evaluated_get(dg).data)
        M = np.array(o.matrix_world)
        V.append(v @ M[:3, :3].T + M[:3, 3])
        F.append(f + n)
        n += len(v)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    V = np.concatenate(V)
    F = np.concatenate(F)
    me = new_mesh('t', V, F)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.to_mesh(me)
    V, F = arrays(me)
    bpy.data.meshes.remove(me)
    sc.frame_set(1)
    return V, F


def close(V, F):
    """Fill holes; voxel remeshing needs a closed mesh"""
    me = new_mesh('t', V, F)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if len(e.link_faces) == 1], sides=0)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    print('open edges', sum(len(e.link_faces) != 2 for e in bm.edges))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    V, F = arrays(me)
    bpy.data.meshes.remove(me)
    return V, F


def islands(n, F):
    p = np.arange(n)

    def r(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    for a, b, c in F:
        a, b, c = r(a), r(b), r(c)
        p[b] = a
        p[c] = a
    return np.array([r(i) for i in range(n)])


def xfer(V2, W, V3, k=4):
    kd = kdtree.KDTree(len(V2))
    [kd.insert(v, i) for i, v in enumerate(V2)]
    kd.balance()
    out = np.zeros((len(V3), W.shape[1]))
    for i, v in enumerate(V3):
        q = kd.find_n(v, k)
        d = np.array([1 / (a[2] + 1e-4) for a in q])
        out[i] = (W[[a[1] for a in q]] * d[:, None]).sum(0) / d.sum()
    return out


def surfmap(P, F, V, *A):
    """For each point of V, find the nearest point on the source mesh (P,F) and fetch attributes by barycentric coordinates"""
    bv = BVHTree.FromPolygons(P.tolist(), F.tolist())
    I = np.zeros((len(V), 3), int)
    C = np.zeros((len(V), 3))
    for i, v in enumerate(V):
        h = bv.find_nearest(Vector(v))
        f = F[h[2]]
        a, b, c = P[f]
        v0, v1, v2 = b - a, c - a, np.array(h[0]) - a
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        q = max(d00 * d11 - d01 * d01, 1e-16)
        y = (d11 * d20 - d01 * d21) / q
        z = (d00 * d21 - d01 * d20) / q
        I[i] = f
        C[i] = np.clip([1 - y - z, y, z], 0, 1)
    C /= C.sum(1, keepdims=True)
    return [(a[I] * C[:, :, None]).sum(1) for a in A]


def frame(s, f):
    """Orthonormal basis from side s and forward f (columns: side, forward, up)"""
    f = f / np.linalg.norm(f)
    s = s - f * (s @ f)
    s /= np.linalg.norm(s)
    return np.stack([s, f, np.cross(f, s) * -1], 1)


# ---------------- Ox ----------------
SOX = 0.505
JO = {
    'pel': (0.02, 1.75, 2.1),
    'mid': (0.04, 0.6, 1.95),
    'chs': (0.05, -0.55, 1.85),
    'nk1': (0.05, -0.98, 1.80),
    'nk2': (0.05, -1.27, 1.74),
    'pol': (-0.03, -1.55, 1.82),
    'nos': (-0.46, -2.03, 0.98),
    'scapL': (0.27, -0.55, 2.2),
    'shoL': (0.36, -0.90, 1.55),
    'elbL': (0.34, -0.52, 1.22),
    'carL': (0.28, -0.64, 0.70),
    'fetL': (0.265, -0.62, 0.20),
    'toeL': (0.27, -0.74, 0.05),
    'scapR': (-0.24, -0.50, 2.2),
    'shoR': (-0.30, -0.78, 1.55),
    'elbR': (-0.30, -0.22, 1.20),
    'carR': (-0.23, -0.30, 0.70),
    'fetR': (-0.29, -0.16, 0.20),
    'toeR': (-0.31, -0.28, 0.05),
    'hipL': (0.30, 1.55, 1.95),
    'stiL': (0.38, 1.25, 1.28),
    'hocL': (0.36, 1.88, 0.78),
    'hfeL': (0.36, 1.75, 0.20),
    'htoL': (0.36, 1.62, 0.05),
    'hipR': (-0.30, 1.55, 1.95),
    'stiR': (-0.36, 1.25, 1.28),
    'hocR': (-0.38, 1.86, 0.78),
    'hfeR': (-0.385, 1.72, 0.20),
    'htoR': (-0.39, 1.60, 0.05),
    'tl0': (0.02, 1.92, 2.38),
    'tl1': (0.04, 2.13, 1.85),
    'tl2': (0.08, 2.27, 1.2),
    'tl3': (0.14, 2.41, 0.52),
}
JO = {k: np.array(v, float) for k, v in JO.items()}
BO = [
    ('spB', 'pel', 'mid', None),
    ('spF', 'mid', 'chs', 'spB'),
    ('nk1', 'nk1', 'nk2', 'spF'),
    ('nk2', 'nk2', 'pol', 'nk1'),
    ('head', 'pol', 'nos', 'nk2'),
    ('tl1', 'tl0', 'tl1', 'spB'),
    ('tl2', 'tl1', 'tl2', 'tl1'),
    ('tl3', 'tl2', 'tl3', 'tl2'),
]
for s in 'LR':
    BO += [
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
BON = [b[0] for b in BO]


def ox_src():
    """Split the source mesh into parts: body (with ears), horns, eyes"""
    V, F = load_anim('c5782e', 'metarig', 0)
    L = islands(len(V), F)
    ids, cnt = np.unique(L, return_counts=True)
    cen = {i: V[L == i].mean(0) for i in ids}
    sel = lambda f: [i for i in ids if f(i, cnt[list(ids).index(i)])]
    body = ids[cnt.argmax()]
    ears = sel(lambda i, n: n == 360)
    horns = sel(lambda i, n: n == 201 and cen[i][2] > 1.8)
    eyes = sel(lambda i, n: n == 101)

    def sub(k):
        m = np.isin(L, k)
        q = np.cumsum(m) - 1
        return V[m], q[F[m[F[:, 0]]]]

    return close(*sub([body] + ears + eyes)), [sub([h]) for h in horns], [cen[i] for i in eyes], [cen[i] for i in ears]


def ox_rest():
    f = WK + 'ox_rest.npz'
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return [d[k] for k in 'VFRW'] + [d['X'].item()]
    (V, F), horns, eyes, ears = ox_src()
    eL, eR = sorted(ears, key=lambda e: -e[0])
    V, F = remesh(V, F, 0.0125, 1)
    x, y, z = V.T
    # Remove the udder: lift everything below the belly line between the legs up to it, then smooth and remesh
    leg = smooth(np.abs(x - 0.01), 0.20, 0.30) * smooth(y, 1.15, 1.35)
    zb = np.interp(y, [0.7, 1.0, 1.3, 1.55, 1.8], [0.90, 1.0, 1.17, 1.33, 1.5])
    m = (y > 0.75) & (y < 1.85) & (z < zb + 0.02) & (np.abs(x) < 0.34)
    w = m * (1 - leg)
    z2 = np.where(z < zb, zb + (z - zb) * 0.05, z)
    V[:, 2] = z + (z2 - z) * w
    w = (
        (V[:, 1] > 0.7)
        & (V[:, 1] < 1.9)
        & (V[:, 2] < np.interp(V[:, 1], [0.7, 1.0, 1.3, 1.55, 1.8], [1.05, 1.2, 1.36, 1.5, 1.6]))
        & (np.abs(V[:, 0]) < 0.33)
    ) * (1 - smooth(np.abs(V[:, 0]), 0.20, 0.30) * (V[:, 1] > 1.1))
    V = lap(V, F, w.astype(float), 60, 0.6)
    V, F = remesh(V, F, 0.0125, 1)
    x, y, z = V.T
    w = (
        smooth(
            np.interp(y, [-1.5, -1.2, -0.9, -0.5, 0, 0.8, 1.3, 1.7], [1.28, 1.25, 1.2, 1.12, 1.1, 1.12, 1.28, 1.45])
            - z,
            -0.06,
            0.10,
        )
        * (y > -1.5)
        * (1 - smooth(y, 1.7, 1.9))
        * (1 - smooth(np.abs(x - 0.03), 0.17, 0.27) * smooth(y, -1.0, -0.85) * (1 - smooth(y, -0.1, 0.1)))
        * (1 - smooth(np.abs(x - 0.01), 0.20, 0.28) * smooth(y, 1.1, 1.3))
    )
    V = lap(V, F, w, 90, 0.6)
    x, y, z = V.T
    N = normals(V, F)
    mid = 0.045
    # Gaps along the belly midline and under the chest: inflate, remesh, shrink back
    for _ in range(2):
        x, y, z = V.T
        w = (
            smooth(
                np.interp(y, [-1.2, -0.9, -0.5, 0, 0.8, 1.3, 1.7, 2.1], [1.3, 1.2, 1.15, 1.1, 1.15, 1.35, 1.6, 1.9])
                - z,
                -0.05,
                0.1,
            )
            * (y > -1.2)
            * (y < 2.08)
            * (1 - smooth(np.abs(x - 0.03), 0.16, 0.24))
        )
        N = normals(V, F)
        V = lap(V + N * (0.045 * w)[:, None], F, w, 8)
        V, F = remesh(V, F, 0.0125, 1)
        x, y, z = V.T
        w = (
            smooth(
                np.interp(y, [-1.2, -0.9, -0.5, 0, 0.8, 1.3, 1.7, 2.1], [1.3, 1.2, 1.15, 1.1, 1.15, 1.35, 1.6, 1.9])
                - z,
                -0.05,
                0.1,
            )
            * (y > -1.2)
            * (y < 2.08)
            * (1 - smooth(np.abs(x - 0.03), 0.16, 0.24))
        )
        N = normals(V, F)
        V = lap(V - N * (0.03 * w)[:, None], F, w, 25)
    x, y, z = V.T
    V = lap(
        V,
        F,
        ((y > 1.2) & (y < np.interp(z, [0.12, 0.3, 0.55], [1.60, 1.70, 1.73])) & (z > 0.14) & (z < 0.55)).astype(float),
        80,
        0.6,
    )
    V, F = remesh(V, F, 0.0125, 1)
    V = lap(V, F, np.where((V[:, 1] < -1.5) | (V[:, 2] < 0.2), 0, 0.6), 4)
    x, y, z = V.T
    N = normals(V, F)
    # Draft-ox build: tuck the belly a little, shoulder hump, dewlap, ribs and hips slightly showing
    tr = smooth(y, -0.35, 0.25) * (1 - smooth(y, 1.25, 1.6)) * smooth(z, 0.85, 1.1)
    V[:, 0] = mid + (x - mid) * (1 - 0.13 * tr)
    V[:, 2] += 0.055 * tr * smooth(1.25 - z, 0, 0.3)
    G = lambda d, w: np.exp(-((d / w) ** 2))
    V[:, 2] += 0.085 * G(y + 0.78, 0.26) * G(x - mid, 0.20) * smooth(z, 2.1, 2.4)
    cx = np.interp(y, [-1.5, -1.2, -0.9], [-0.02, 0.05, 0.05])
    dl = (
        G(x - cx, 0.055)
        * smooth(1.50 - z, 0, 0.25)
        * smooth(y, -1.55, -1.30)
        * (1 - smooth(y, -0.80, -0.55))
        * smooth(1.55 - z, 0, 0.3)
    )
    V[:, 2] -= 0.15 * dl * (1 + 0.10 * np.sin(y * 17 + x * 5))
    V[:, 1] -= 0.04 * dl
    w = smooth(-y, 0.55, 0.8) * smooth(1.50 - z, 0, 0.15) * (1 - smooth(-y, 1.62, 1.74)) * (np.abs(x - cx) < 0.22)
    V = lap(V, F, w.astype(float), 30)
    N = normals(V, F)
    rib = (
        np.sin((y + 0.35 * (z - 1.7)) * 2 * np.pi / 0.155)
        * smooth(y, -0.15, 0.15)
        * (1 - smooth(y, 0.75, 1.0))
        * G(z - 1.75, 0.42)
        * smooth(np.abs(N[:, 0]), 0.4, 0.8)
    )
    V += (
        N
        * (
            0.0080 * rib * (1 + 0.6 * np.sin(y * 3.1 + z * 2.3 + (x > 0) * 2))
            - 0.050 * G(y - 1.10, 0.15) * G(z - 2.02, 0.2)
            + 0.026 * G(y - 1.42, 0.13) * G(z - 2.20, 0.12) * smooth(np.abs(N[:, 0]), 0.3, 0.7)
        )[:, None]
    )
    from kit_animals_fur import vnoise

    N = normals(V, F)
    y, z = V[:, 1], V[:, 2]
    sd = smooth(np.abs(N[:, 0]), 0.3, 0.7)
    nk = G(y + 1.18, 0.24) * sd * smooth(z, 1.15, 1.4)
    wr = np.sin((y + 0.30 * (z - 1.7) + 0.03 * vnoise(V, 2.5, 3, 2)) * 2 * np.pi / 0.085)
    V += (
        N
        * (
            -0.013 * np.maximum(wr, 0) ** 2 * nk * (0.6 + 0.6 * vnoise(V, 2, 5, 2))
            - 0.034 * G(y + 0.99 - 0.10 * (z - 1.8), 0.045) * sd * smooth(z, 1.3, 1.6) * (1 - smooth(z, 2.05, 2.25))
            - 0.026 * G(y + 0.40 + 0.12 * (z - 1.6), 0.07) * sd * smooth(z, 1.35, 1.6) * (1 - smooth(z, 2.1, 2.3))
            - 0.020 * G(y - 1.33 - 0.5 * (1.9 - z), 0.06) * sd * smooth(z, 1.25, 1.5) * (1 - smooth(z, 1.95, 2.15))
            + 0.016 * vnoise(V, 1.3, 7, 2)
            + 0.007 * vnoise(V, 3.4, 8, 2) * smooth(z, 0.9, 1.1) * (y > -1.4)
        )[:, None]
    )
    V = lap(V, F, np.full(len(V), 0.4), 3)
    Vc, Fc = remesh(V, F, 0.036, 1)
    W = B.heat(Vc, Fc, JO, BO)
    W = xfer(Vc, W, V)
    X = dict(horns=horns, eyes=eyes, earL=eL, earR=eR)
    np.savez(f, V=V, F=F, R=V, W=W, X=np.array(X, dtype=object))
    return V, F, V.copy(), W, X


def headrot(X, el, yaw=0, roll=0):
    s = X['earL'] - X['earR']
    mid = (X['earL'] + X['earR']) / 2
    f = JO['nos'] - mid
    A = frame(s, f)
    e, a = math.radians(el), math.radians(yaw)
    f2 = np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])
    s2 = np.array([math.cos(a), math.sin(a), math.tan(math.radians(roll))])
    return frame(s2, f2) @ A.T


def ox_poses(X):
    w = {
        'nk1': D(0, -6, -1),
        'nk2': D(0, 4, -2),
        'head': headrot(X, -52, -5, 1),
        'tl1': D(0, -112, 3),
        'tl2': D(0, -97, 8),
        'tl3': D(0, -84, 6),
    }
    w.update(
        {
            'scapL': D(0, -58, 3),
            'humL': D(0, -128, -3),
            'radL': D(0, -74, 2),
            'mcL': D(0, -72, 1),
            'ftL': D(0, -38, 2),
            'scapR': D(0, -68, -3),
            'humR': D(0, -116, 3),
            'radR': D(0, -101, -1),
            'mcR': D(0, -107, 0),
            'ftR': D(0, -62, -2),
            'femL': D(0, -78, 4),
            'tibL': D(0, -126, -1),
            'mtL': D(0, -101, 0),
            'hftL': D(0, -58, 2),
            'femR': D(0, -52, -4),
            'tibR': D(0, -116, 2),
            'mtR': D(0, -68, 0),
            'hftR': D(0, -36, -2),
        }
    )
    return dict(walk=dict(d=w))


def ox_pose(name='walk'):
    """-> V(m),F,R,J,W,NR,X  X: horn mesh and eye centers (already turned with the head)"""
    f = WK + f'ox_{name}.npz'
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return d['V'], d['F'], d['R'], d['J'].item(), d['W'], d['NR'], d['X'].item()
    V, F, R, W, X = ox_rest()
    n = len(V)
    hw = np.zeros(len(BO))
    hw[BON.index('head')] = 1
    Hv = np.vstack([h[0] for h in X['horns']] + [np.array(X['eyes'])])
    p = ox_poses(X)[name]
    V2, J2 = B.pose(np.vstack([V, Hv]), np.vstack([W, np.tile(hw, (len(Hv), 1))]), JO, p['d'], bones=BO)
    Hv = V2[n:]
    V2 = B.ground_feet(V2[:n], W, J2, bones=BO)
    keep = np.clip(
        W[:, BON.index('head')] * 0.8
        + W[:, [i for i, b in enumerate(BON) if b[:2] in ('ft', 'hf', 'mc', 'mt')]].sum(1) * 0.4,
        0,
        1,
    )
    NR0 = normals(V, F)
    V3, F3 = decimate(V2, F, keep, 130000)
    kd = kdtree.KDTree(n)
    [kd.insert(v, i) for i, v in enumerate(V2)]
    kd.balance()
    idx = np.array([kd.find(v)[1] for v in V3])
    zm = np.percentile(V3[:, 2], 0.03)
    c = np.array([0.03, 0, zm])
    T = lambda a: (np.asarray(a) - c) * SOX
    V3 = T(V3)
    V3[:, 2] = np.maximum(V3[:, 2], 0)
    J3 = {k: T(v) for k, v in J2.items()}
    k = 0
    hs = []
    for hv, hf in X['horns']:
        hs.append((T(Hv[k : k + len(hv)]), hf))
        k += len(hv)
    X3 = dict(horns=hs, eyes=[T(e) for e in Hv[k:]])
    np.savez(f, V=V3, F=F3, R=R[idx], J=np.array(J3, dtype=object), W=W[idx], NR=NR0[idx], X=np.array(X3, dtype=object))
    return V3, F3, R[idx], J3, W[idx], NR0[idx], X3


# ---------------- Donkey ----------------
SDK = 0.80
DKN = ['spine', 'neck', 'head', 'jaw', 'ear', 'fleg', 'flow', 'fhoof', 'hleg', 'hlow', 'hhoof', 'tail']


def dk_group(n):
    n = n.lower()
    if 'ear_' in n:
        return 'ear'
    if any(k in n for k in ('jaw', 'lip')):
        return 'jaw'
    if any(k in n for k in ('head', 'brow')):
        return 'head'
    if n.startswith('neck_'):
        return 'neck'
    if 'tail' in n:
        return 'tail'
    if 'back' in n:
        return 'hhoof' if 'hoof' in n or 'ankle' in n else 'hlow' if 'lowerleg' in n else 'hleg'
    if 'hoof' in n or 'ankle' in n:
        return 'fhoof'
    if 'lowerleg' in n:
        return 'flow'
    if 'upperleg' in n or 'shoulder' in n:
        return 'fleg'
    return 'spine'


def donkey_pose(act='walk', fr=8):
    """-> V(m),F,R,W(DKN),NR,X"""
    f = WK + f'donkey_{act}{fr}.npz'
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return d['V'], d['F'], d['R'], d['W'], d['NR'], d['X'].item()
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=SRC + 'd839c0/m.glb')
    new = [o for o in bpy.data.objects if o not in before]
    sc = bpy.context.scene
    arm = [o for o in new if o.type == 'ARMATURE'][0]
    A = [a for a in bpy.data.actions if a.name.lower().startswith(act)][0]
    arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    arm.animation_data.action = A
    arm.animation_data.action_slot = A.slots[0]
    sc.frame_set(fr)
    o = [o for o in new if o.type == 'MESH' and len(o.data.vertices) > 2000][0]
    dg = bpy.context.evaluated_depsgraph_get()
    M = np.array(o.matrix_world)
    T = lambda v: v @ M[:3, :3].T + M[:3, 3]
    P, F = arrays(o.evaluated_get(dg).data)
    P = T(P)
    R = T(arrays(o.data)[0])
    W = np.zeros((len(P), len(DKN)))
    gi = {g.index: DKN.index(dk_group(g.name)) for g in o.vertex_groups}
    for v in o.data.vertices:
        for g in v.groups:
            W[v.index, gi[g.group]] += g.weight
    tail = [
        np.array(arm.matrix_world @ arm.pose.bones[b.name].head) for b in arm.data.bones if b.name.startswith('Tail')
    ]
    jn = {b.name: np.array(arm.matrix_world @ arm.pose.bones[b.name].head) for b in arm.data.bones}
    for q in new:
        bpy.data.objects.remove(q, do_unlink=True)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    sc.frame_set(1)
    me = new_mesh('t', P, F)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.to_mesh(me)
    V, F2 = arrays(me)
    L = islands(len(V), F2)
    ids, cnt = np.unique(L, return_counts=True)
    eyes = [V[L == i].mean(0) for i, c in zip(ids, cnt) if 30 < c < 40]
    keep = [i for i, c in zip(ids, cnt) if c > 1000 or 30 < c < 40]
    m = np.isin(L, keep)
    q = np.cumsum(m) - 1
    V, F2 = close(V[m], q[F2[m[F2[:, 0]]]])
    me = new_mesh('t', V, F2)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.join_triangles(bm, faces=bm.faces, angle_face_threshold=0.7, angle_shape_threshold=0.9)
    bm.to_mesh(me)
    ob = bpy.data.objects.new('t', me)
    sc.collection.objects.link(ob)
    md = ob.modifiers.new('s', 'SUBSURF')
    md.levels = 2
    V, F2 = arrays(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    bpy.data.objects.remove(ob, do_unlink=True)
    V, F2 = remesh(V, F2, 0.0085, 2)
    W3, R3_ = surfmap(P, F, V, W, R)
    Ec = lambda A, k: lap(np.asarray(A), F2, np.ones(len(V)), k)
    R3_ = Ec(R3_, 12)
    W3 = np.concatenate([Ec(W3[:, i : i + 3], 12) for i in range(0, len(DKN), 3)], 1)
    from kit_animals_fur import vnoise

    N = normals(V, F2)
    sp = W3[:, 0]
    V = (
        V
        + N
        * (
            0.010 * vnoise(R3_, 2.2, 7, 2) * sp
            + 0.0022
            * np.sin((R3_[:, 1] + 0.3 * R3_[:, 2]) * 2 * np.pi / 0.10)
            * sp
            * smooth(R3_[:, 1], -0.35, -0.2)
            * (1 - smooth(R3_[:, 1], 0.2, 0.35))
            * smooth(np.abs(N[:, 0]), 0.4, 0.8)
        )[:, None]
    )
    NR0 = normals(R3_, F2)
    keep = np.clip(W3[:, 2] + W3[:, 3] + W3[:, 4] + 0.5 * (W3[:, 7] + W3[:, 10]), 0, 1)
    V3, F3 = decimate(V, F2, keep, 90000)
    kd = kdtree.KDTree(len(V))
    [kd.insert(v, i) for i, v in enumerate(V)]
    kd.balance()
    idx = np.array([kd.find(v)[1] for v in V3])
    zm = np.percentile(V3[:, 2], 0.03)
    c = np.array([0.05, -0.30, zm])
    Tm = lambda a: (np.asarray(a) - c) * SDK
    V3 = Tm(V3)
    V3[:, 2] = np.maximum(V3[:, 2], 0)
    X = dict(eyes=[Tm(e) for e in eyes], tail=[Tm(t) for t in tail], J={k: Tm(v) for k, v in jn.items()})
    np.savez(f, V=V3, F=F3, R=R3_[idx], W=W3[idx], NR=NR0[idx], X=np.array(X, dtype=object))
    return V3, F3, R3_[idx], W3[idx], NR0[idx], X

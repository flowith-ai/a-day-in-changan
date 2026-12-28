"""Animate the people: bake one full cycle of motion (walking, or small standing/sitting gestures) into N meshes with identical topology.
Usage tools/bl.sh lib/ppl_anim.py -- P_01 P_08 …  (no names = all, at most 3 processes at once)
Outputs per person: kit/anim/P_xx.blend (base mesh joined into one object + hair and beard joined into one) and P_xx.npz (V[N,verts,3] vertices, H[N,4,4] head transform, N, speed in m/frame, hold = frames each pose is held).
Walking: the clothes are fully simulated for a bit over two cycles, taking the last one with its ends blended; the belt follows the pelvis, patches and collar trim stick to the robe surface, trousers are tucked back inside the robe every frame.
Gestures: the lower body stays still while head, torso and forearms move slowly; clothes follow the nearest skin."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import math
import time
import subprocess
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import look
import ppl_build as B
import ppl_core as C
import ppl_cloth as K
import ppl_wear as W
import ppl_pose as A
import ppl_prop as O
import kit_people as KP
import ppl_fix as X_

ROOT = KP.ROOT
OUT = os.environ.get('ANIM_OUT') or ROOT + '/kit/anim'
WALK = {
    'P_01': (26, 0.60),
    'P_02': (26, 0.56),
    'P_05': (23, 0.54),
    'P_06': (27, 0.52),
    'P_07': (26, 0.50),
    'P_13': (25, 0.47),
    'P_14': (25, 0.53),
    'P_15': (23, 0.56),
    'P_16': (19, 0.62),
    'P_17': (30, 0.36),
}  # Frames per cycle (24 fps), stride length
IDLE = ['P_03', 'P_04', 'P_08', 'P_09', 'P_10', 'P_11', 'P_12', 'P_18', 'P_19']
NI, HOLD = 56, 2
KEEP = {
    '袍': 0.62,
    '裙': 0.62,
    '裤': 0.45,
    '幞头': 1.0,
    '靴': 0.5,
    '履': 0.7,
    '筐里': 0.35,
    '筐': 0.7,
    '盖布': 0.4,
    '翻领': 0.6,
    '柴': 1.0,
    '麻袋': 1.0,
    '披帛': 1.0,
    '身体': 0.8,
    '发': 0.7,
    '布匹': 0.6,
    '毡帽': 1.0,
    '胡帽': 1.0,
    '头巾': 1.0,
    '衬裤': 0.4,
}
CAP = []
_sim = K.simulate


def sim(c, frames, *a, **k):
    k['record'] = 1
    X, rec = _sim(c, frames, *a, **k)
    CAP.append((c, rec, frames))
    return X, rec


def patch(name):
    K.simulate = sim
    if name == 'P_05':
        hw = B.Person.headwrap
        B.Person.headwrap = lambda s, m, **k: hw(
            s, m, **{**k, 'theta': 112}
        )  # The head cloth was knotted over the forehead with two corners hanging in the face: move it to the back of the head
    if name in WALK:
        N, st = WALK[name]
        w0 = B.Person.walk
        aw = A.walk

        def walk(s, phase, cyc=66, cycles=1.15, rest=14, **k):
            k['step'] = st
            s.cyc = N * 2.5
            n = int(round(s.cyc * 2.4))
            s.step = st * s.k
            s.phase = phase
            s.wk = k
            return s.act(
                lambda f: C.solve(s.b, A.walk(s.b, (phase - (n - f) / s.cyc) % 1, sole=s.sole, **k)),
                settle=n,
                rest=rest,
            )

        B.Person.walk = walk
        if name == 'P_16':  # Children: was a frozen running pose, now a skipping fast walk
            act = B.Person.act

            def act2(s, *a, **k):
                B.Person.act = act
                return s.walk(0.2, arms=(1.7, 1.7), stoop=6, spread=0.06, yaw=4, speed_lift=1.7)

            B.Person.act = act2
        if (
            name == 'P_17'
        ):  # Walking stick: stays planted as it travels back, then lifts and swings forward; the hand follows

            def aw2(b, ph, extra=None, **k):
                def ex(spec, p):
                    extra(spec, p)
                    y = cane(p)[0]
                    h = spec['hand_r']
                    a = h['at']
                    h['at'] = (a[0], a[1] + 0.38 * y, a[2] + 0.10 * cane(p)[1])

                return aw(b, ph, extra=ex, **k)

            A.walk = aw2


def cane(p):
    """Stick tip's fore-aft position relative to the standing pose (scaled by stride length outside) and height above ground"""
    p = (p + 0.42) % 1
    if p < 0.66:
        return (-0.5 + p / 0.66) * 0.34, 0.0
    q = (p - 0.66) / 0.34
    return (0.5 - A.sm(q)) * 0.34, 0.055 * math.sin(math.pi * q)


class Wrap:
    """Stick a set of points to a cloth surface: remember in a reference frame which triangle each lands on and how far off it is, then recover them from the surface in any other frame."""

    def __init__(s, X, V, T, uv=None, su=None):
        """uv = the points' pattern coordinates, su = pattern coordinates of the surface verts: if given, locate by pattern (front and back panels lying on each other aren't confused), falling back to closest point for misses"""
        bv = BVHTree.FromPolygons(V.tolist(), T.tolist())
        N = K.vnormals(V, T)
        n = len(X)
        s.T = T
        s.bad = np.zeros(n, bool)
        s.I = np.zeros((n, 3), int)
        s.u = np.zeros((n, 3))
        s.c = np.zeros((n, 3))
        bu = BVHTree.FromPolygons(np.c_[su, su[:, 0] * 0].tolist(), T.tolist()) if uv is not None else None
        s.miss = 0
        for i, x in enumerate(X):
            if bu is not None:
                q, _, t, d = bu.find_nearest(Vector((*uv[i], 0.0)))
                f = T[t]
                A2 = np.c_[su[f], np.zeros(3)]
                u = np.clip(np.array(K._cp(np.array(q), *A2)), 0, 1)
                u /= max(u.sum(), 1e-9)
                if d < 0.02 and np.linalg.norm(u @ V[f] - x) < 0.035:
                    s.I[i] = f
                    s.u[i] = u
                    continue
                s.miss += 1
                s.bad[i] = True
            co, _, t, d = bv.find_nearest(Vector(x))
            f = T[t]
            a, b, c = V[f]
            u = np.clip(np.array(K._cp(np.array(co), a, b, c)), 0, 1)
            u /= u.sum()
            s.I[i] = f
            s.u[i] = u
        P, F = s.fr(V, N)
        s.c = np.einsum('nij,nj->ni', np.linalg.inv(F), np.asarray(X) - P)

    def fr(s, V, N):
        q = V[s.I]
        P = np.einsum('ni,nij->nj', s.u, q)
        n = np.einsum('ni,nij->nj', s.u, N[s.I])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        e = q[:, 1] - q[:, 0]
        e2 = q[:, 2] - q[:, 0]
        sw = np.linalg.norm(e2, axis=1) > np.linalg.norm(e, axis=1)
        e = np.where(sw[:, None], e2, e)
        e -= n * (e * n).sum(1)[:, None]
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        return P, np.stack([e, np.cross(n, e), n], 2)

    def at(s, V):
        P, F = s.fr(V, K.vnormals(V, s.T))
        return P + np.einsum('nij,nj->ni', F, s.c)


def co(o, dg=None):
    if dg is None:
        me = o.data
        M = np.array(o.matrix_world)
    else:
        e = o.evaluated_get(dg)
        me = e.data
        M = np.array(e.matrix_world)
    X = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', X)
    return X.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def pat(o):
    me = o.data
    l = np.empty(len(me.loops), int)
    me.loops.foreach_get('vertex_index', l)
    q = np.empty(len(l) * 2)
    me.uv_layers['pat'].data.foreach_get('uv', q)
    u = np.zeros((len(me.vertices), 2))
    u[l] = q.reshape(-1, 2)
    return u


def suv(c, off):
    return c.P2 + (np.stack([(c.S > 0.5) * off, np.zeros(len(c.P2))], 1) if off else 0)


def thin(o):
    k = next(
        (v for q, v in sorted(KEEP.items(), key=lambda a: -len(a[0])) if o.name.split('_', 2)[-1].startswith(q)), 1.0
    )
    t = sum(len(p.vertices) - 2 for p in o.data.polygons)
    if k >= 1 or t < 1500:
        return
    m = o.modifiers.new('减', 'DECIMATE')
    m.ratio = k
    m.use_collapse_triangulate = False
    while o.modifiers[0] != m:
        with bpy.context.temp_override(object=o, active_object=o):
            bpy.ops.object.modifier_move_up(modifier=m.name)
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        bpy.ops.object.modifier_apply(modifier=m.name)


def curves(p):
    """Join hair and beard into one object, with points moved into head-bone coordinates"""
    L = [o for o in p.col.objects if o.type == 'CURVES']
    if not L:
        return None
    P_ = []
    R_ = []
    Z = []
    M0 = np.linalg.inv(head(p))
    for o in L:
        d = o.data
        M = M0 @ np.array(o.matrix_world)
        x = np.empty(len(d.points) * 3)
        d.attributes['position'].data.foreach_get('vector', x)
        P_.append(x.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        r = np.empty(len(d.points))
        d.attributes['radius'].data.foreach_get('value', r)
        R_.append(r)
        q = np.empty(len(d.curves), int)
        d.curves.foreach_get('points_length', q)
        Z.append(q)
    Z = np.concatenate(Z)
    keep = np.ones(len(Z), bool)
    h = bpy.data.hair_curves.new('发_' + p.name)
    h.add_curves(Z.tolist())
    h.attributes['position'].data.foreach_set('vector', np.concatenate(P_).astype('f').ravel())
    (h.attributes.get('radius') or h.attributes.new('radius', 'FLOAT', 'POINT')).data.foreach_set(
        'value', np.concatenate(R_).astype('f')
    )
    h.materials.append(L[0].data.materials[0])
    o = bpy.data.objects.new('发_' + p.name, h)
    return o


def head(p):
    r = p.b.rig
    return np.array(r.matrix_world @ r.pose.bones['head'].matrix @ r.data.bones['head'].matrix_local.inverted())


def idle(p, name):
    """Add slow motion on top of a held pose. Each entry: (bone, axis, amplitude, [(cycles, phase, weight)]). Axes are x (left-right), y (front-back), z (up-down) with the parent bone upright."""
    g = lambda t, L: sum(w * math.sin(2 * math.pi * (c * t + q)) for c, q, w in L)
    a = [(1, 0.0, 0.75), (2, 0.31, 0.35), (3, 0.62, 0.12)]
    b = [(1, 0.4, 0.7), (2, 0.1, 0.4)]
    f = [(3, 0.1, 0.6), (5, 0.4, 0.45), (2, 0.7, 0.3)]
    M = [
        ('spine_03', 'x', 0.7, [(1, 0, 1.0)]),
        ('spine_01', 'z', 1.2, b),
        ('spine_02', 'y', 0.7, a),
        ('neck_01', 'z', 3.0, a),
        ('head', 'z', 7.0, a),
        ('head', 'x', 2.6, b),
        ('head', 'y', 1.6, [(1, 0.2, 0.8), (2, 0.6, 0.3)]),
    ]
    E = {
        'P_03': [('head', 'x', 3.0, [(2, 0.2, 0.8)]), ('head', 'z', 4.0, b)],
        'P_04': [('lowerarm_r', 'x', 7, f), ('hand_r', 'x', 9, f), ('head', 'x', 2.0, f)],
        'P_08': [
            ('upperarm_r', 'x', 4, f),
            ('lowerarm_r', 'x', 9, f),
            ('hand_r', 'z', 7, f),
            ('lowerarm_l', 'x', 7, [(3, 0.5, 0.6), (4, 0.1, 0.4)]),
            ('head', 'x', 2.2, f),
            ('spine_02', 'z', 1.5, f),
        ],
        'P_09': [('upperarm_r', 'x', 2.5, f), ('lowerarm_r', 'z', 7, f), ('hand_r', 'x', 8, f)],
        'P_10': [('head', 'x', 3, [(2, 0.5, 0.7)])],
        'P_11': [('head', 'z', 9, [(1, 0.1, 0.9)]), ('hand_l', 'x', 4, f)],
        'P_12': [('spine_02', 'x', 1.0, f)],
        'P_18': [('lowerarm_r', 'z', 5, f), ('hand_r', 'x', 9, f), ('lowerarm_l', 'x', 2.0, f)],
        'P_19': [('hand_l', 'x', 6, f), ('hand_r', 'x', 5, b), ('head', 'x', 3, f)],
    }[name]
    P0 = p.R.frames[-1]
    out = []
    for k in range(NI):
        q = P0.copy()
        for bn, ax, am, L in M + E:
            i = p.b.bi[bn]
            q.L[i] = C.rot(ax, am * g(k / NI, L)) @ q.L[i]
        out.append(q)
    return out


def bake(name):
    look.reset()
    patch(name)
    t0 = time.time()
    p = KP.PEOPLE[name]()
    b = p.b
    D = p.col
    os.makedirs(OUT, exist_ok=True)
    w = name in WALK
    lift = getattr(p, 'lift', 0.0)
    bpy.context.view_layer.update()
    if name in ('P_04', 'P_10', 'P_19'):
        X_.lining(p, p.R.V[-1], p.R.F, lift)
    for o in [o for o in D.objects if o.type == 'MESH']:
        thin(o)
    bpy.context.view_layer.update()
    H0 = head(p)
    hc_ = (H0 @ np.array([0, p.fc['cy'], p.fc['eye_z'] + 0.045, 1.0]))[:3]
    X_.band_over(D, hc_, co, H0)
    bpy.context.view_layer.update()
    X_.hair_in_hat(D, hc_, co)
    bpy.context.view_layer.update()
    hair = curves(p)
    e = p.n - 1
    if w:
        N = WALK[name][0]
        fr = [e - p.cyc + k * 2.5 for k in range(N)]
        poses = [
            (
                p.R.frames[int(f)]
                if abs(f - round(f)) < 1e-6
                else C.mix(p.R.frames[int(f)], p.R.frames[int(f) + 1], f - int(f))
            )
            for f in fr
        ]
    else:
        N = NI
        poses = idle(p, name)
    cl = [(c, rec) for c, rec, F in CAP if len(F) == p.n and (len(c.X) > 3000) and rec and len(rec) == p.n]
    print(name, 'solved cloth', [len(c.X) for c, _ in cl], '%.0fs' % (time.time() - t0), flush=True)
    M = [o for o in D.objects if o.type == 'MESH']
    rig = [o for o in M if o.parent is not None]
    free = [o for o in M if o.parent is None]
    Vr = p.R.V[-1]
    Fb = p.R.F

    def cyc(rec, c):  # Last cycle, blend the ends, remove jitter
        L = int(round(p.cyc))
        G = []
        for i in range(L):
            u = i * p.cyc / L
            g = lambda f: (lambda j, r: rec[j] * (1 - r) + rec[min(j + 1, e)] * r)(int(f), f - int(f))
            s = A.sm((i / L - 0.55) / 0.45)
            G.append((1 - s) * g(e - p.cyc + u) + s * g(e - 2 * p.cyc + u) if s > 0 else g(e - p.cyc + u))
        G = np.array(G)
        G = 0.25 * np.roll(G, 1, 0) + 0.5 * G + 0.25 * np.roll(G, -1, 0)
        out = []
        for k in range(N):
            f = k * 2.5 / p.cyc * L
            j = int(f)
            r = f - j
            out.append(K.smooth(G[j % L] * (1 - r) + G[(j + 1) % L] * r, c.Q, 2))
        return out

    X0 = {o.name: co(o) - [0, 0, lift] for o in free}
    surf = {}
    R = {o.name: [] for o in M}
    H = []
    if w:
        tr = getattr(p, 'tr', None)
        T_ = [(c, cyc(rec, c), W.tri(c.Q), K.smooth(rec[-1], c.Q, 2)) for c, rec in cl]
        outer = [q for q in T_ if q[0] is not tr]
        inner = [q for q in T_ if q[0] is tr]

        def stack(L, k):
            return np.concatenate([(q[3] if k is None else q[1][k]) for q in L])

        def tris(L):
            n = 0
            r = []
            for q in L:
                r.append(q[2] + n)
                n += len(q[3])
            return np.concatenate(r).astype(np.int32)

        To = tris(outer)
        Vo = stack(outer, None)
    up = 'upperarm_r'
    sh = lambda q, x: C.fk(b, q)[1][b.bi[x]]
    kind = {}
    for o in free:
        n = o.name.split('_', 2)[-1]
        if not w:
            kind[o.name] = 'skin'
        elif n.startswith(('扁担', '筐', '盖布', '柴')):
            kind[o.name] = 'pole'
        elif n.startswith(('麻袋', '扎口绳')):
            kind[o.name] = 'sack'
        elif n.startswith('拐杖'):
            kind[o.name] = 'cane'
        elif n.startswith(('革带', '带銙', '腰带', '裙头')):
            kind[o.name] = 'belt'
        elif n.startswith('裤'):
            kind[o.name] = 'trouser'
        elif n.startswith('披帛'):
            kind[o.name] = 'drape'
        else:
            kind[o.name] = 'wrap'
    print('  classes', {k: [n for n, v in kind.items() if v == k] for k in set(kind.values())}, flush=True)
    if w:
        ob = {o.name: o for o in free}
        wr = {}
        own = {}
        for n, k in kind.items():
            c0 = n.split('_', 2)[-1][:1]
            if k == 'trouser':
                wr[n] = Wrap(X0[n], inner[0][3], inner[0][2], pat(ob[n]), suv(tr, 2.1))
            elif k == 'wrap' and c0 in '袍裙':
                q = outer[0 if c0 == '袍' else 1]
                own[n] = q
                wr[n] = Wrap(X0[n], q[3], q[2], pat(ob[n]), suv(q[0], 2.7 if c0 == '袍' else 0))
                print('  by pattern piece', n, 'unmatched', wr[n].miss, '/', len(X0[n]), flush=True)
            elif k == 'wrap':
                wr[n] = Wrap(X0[n], Vo, To)
            elif k == 'drape':
                wr[n] = X_.Drape(ob[n], X0[n], Vo, To)
        px = X0[[n for n, k in kind.items() if k == 'pole'][0]][:, 0].mean() if 'pole' in kind.values() else 0
        up = 'upperarm_l' if px > 0 else 'upperarm_r'
    else:
        import scipy.sparse as S

        bv = BVHTree.FromPolygons(Vr.tolist(), Fb.tolist())
        fkr = C.fk(b, p.R.frames[-1])
        wt = {}
        for o in free:
            X = X0[o.name]
            Q = np.zeros((len(X), len(b.bones)))
            for i, x in enumerate(X):
                c_, _, t, d = bv.find_nearest(Vector(x))
                f = Fb[t]
                u = np.clip(np.array(K._cp(np.array(c_), *Vr[f])), 0, 1)
                Q[i] = (u / u.sum()) @ b.W[f]
            ed = np.array([v for x in o.data.edges for v in x.vertices]).reshape(-1, 2)
            if len(ed):
                G = S.csr_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), (len(X),) * 2)
                G = G + G.T
                G = S.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G
            for _ in range(24 if o.name.split('_', 2)[-1][:1] in '袍裤裙襦披' else 6 if len(ed) else 0):
                Q = 0.5 * Q + 0.5 * (G @ Q)
            if o.name.split('_', 2)[-1].startswith(('布匹', '扎布绳', '陶罐', '革带', '带銙')):
                Q = np.repeat(Q.mean(0)[None], len(Q), 0)  # Rigid items move as a whole
            wt[o.name] = Q / Q.sum(1, keepdims=True)
    for k, q in enumerate(poses):
        C.to_rig(b, q)
        dg = bpy.context.evaluated_depsgraph_get()
        H.append(head(p))
        [R[o.name].append(co(o, dg)) for o in rig]
        Vb = C.skin(b, q)
        if w:
            Vk = stack(outer, k)
            f = fr[k]
            f0 = int(f)
            fkq = C.fk(b, q)
            fkr = C.fk(b, p.R.frames[-1])
            for n, kd in kind.items():
                X = X0[n]
                if kd == 'drape':
                    continue
                if kd == 'wrap':
                    Y = wr[n].at(own[n][1][k] if n in own else Vk)
                elif kd == 'trouser':
                    Y = wr[n].at(inner[0][1][k])
                    Y = B.under(Y, Vb, p.legF, Vk, To, gap=0.010)
                    Y = B.slim(Y, Vb, p.legF, p.trcap) if getattr(p, 'trcap', None) else Y
                elif kd == 'belt':
                    m = p.belt[1]
                    a, z = m(e), 0.5 * (m(f0) + m(min(f0 + 1, e)))
                    u, _, v = np.linalg.svd(z[:3])
                    Y = (X - a[3]) @ a[:3].T @ (u @ v) + z[3]
                elif kd == 'sack':
                    i = b.bi['spine_03']
                    h = b.R[i][:3, 3]
                    Y = ((X - fkr[1][i]) @ fkr[0][i]) @ fkq[0][i].T + fkq[1][i]
                elif (
                    kd == 'pole'
                ):  # The pole rests on the shoulder and rises and falls with it; the ends lag half a beat and bounce a bit more
                    lag = lambda d: C.fk(b, p.R.frames[int(e - p.cyc + (k * 2.5 - d) % p.cyc)])[1][b.bi[up]]
                    m0 = np.mean([C.fk(b, x)[1][b.bi[up]] for x in poses[::3]], 0)
                    d0 = fkq[1][b.bi[up]] - fkr[1][b.bi[up]]
                    dl = (lag(9.0) - m0) * [0.6, 0.5, 1.45] + m0 - fkr[1][b.bi[up]]
                    u = np.clip((np.abs(X[:, 1] - fkr[1][b.bi[up]][1]) - 0.12) / 0.62, 0, 1)[:, None] ** 1.5
                    Y = X + d0 * (1 - u) + dl * u
                elif kd == 'cane':
                    ph = (p.phase - (e - f) / p.cyc) % 1
                    pr = p.phase
                    hq = lambda F: (F[1][b.bi['hand_r']])
                    a = hq(fkr)
                    a2 = hq(fkq)
                    st = 2 * p.step
                    y0, z0 = cane(pr)
                    y1, z1 = cane(ph)
                    tp = X[X[:, 2].argmin()].copy()
                    t2 = tp + [0, (y1 - y0) / 0.34 * st * 0.66, z1]
                    Y = X.copy()
                    u = np.clip((X[:, 2] - tp[2]) / (a[2] - tp[2]), 0, 1.25)[:, None]
                    Y = X + (t2 - tp) * (1 - u) + (a2 - a) * u
                if n.split('_', 2)[-1][:1] in '袍裙':
                    Y[:, 2] = np.maximum(Y[:, 2], 0.004 - lift)
                R[n].append(Y + [0, 0, lift])
        else:
            D1, P1 = C.fk(b, q)
            A_ = np.einsum('nij,nkj->nik', D1, fkr[0])
            T1 = P1 - np.einsum('nij,nj->ni', A_, fkr[1])
            for n in X0:
                Q = wt[n]
                R[n].append(np.einsum('vn,nij,vj->vi', Q, A_, X0[n], optimize=True) + Q @ T1 + [0, 0, lift])
    # Lift patches off the cloth, push the shawl outside the skirt, pull exposed skin into the sleeves
    ro = [o for o in free if o.name.split('_', 2)[-1][:1] in '袍裙']
    ro and print('  outer layer', [o.name for o in ro], flush=True)
    Tr = [X_.tri(o) for o in ro]

    def outerk(k):
        V_ = []
        T_2 = []
        n = 0
        for o, t in zip(ro, Tr):
            V_.append(R[o.name][k])
            T_2.append(t + n)
            n += len(V_[-1])
        return np.concatenate(V_), np.concatenate(T_2)

    if w:
        for o in ro:
            if o.name in own:
                R[o.name] = X_.despike(o, X0[o.name] + [0, 0, lift], R[o.name], wr[o.name].bad)
    if w and len(ro) > 1 and getattr(p, 'belt', None):
        sk = [i for i, o in enumerate(ro) if o.name.endswith('_裙')]
        for o in ro:
            if o.name.endswith('_袍') and sk:
                R[o.name] = X_.tuck_hem(
                    o,
                    p,
                    R[o.name],
                    [(R[ro[sk[0]].name][k], Tr[sk[0]]) for k in range(len(poses))],
                    X0[o.name],
                    p.belt[1](e)[3][2] + lift,
                )
    if ro:
        S_ = [outerk(k) for k in range(len(poses))]
        one = w or name in ('P_08', 'P_18')
        for o in free:
            if o.name.split('_', 2)[-1].startswith(('补丁', '领缘', '翻领', '襟边')):
                G = X_.graph(o)
                R[o.name] = (
                    [X_.over(y, G, *S_[k]) for k, y in enumerate(R[o.name])]
                    if one
                    else (lambda d: [y + d for y in R[o.name]])(X_.over(R[o.name][0], G, *S_[0]) - R[o.name][0])
                )
                z = X_.sunk(R[o.name], S_, o)
                print('  patches buried', o.name, '%.1f%%' % (z * 100), flush=True)
        for o in free:
            if kind[o.name] == 'drape':
                Tn = X_.no_sleeve(p, [X0[x.name] for x in ro], S_[0][1])
                R[o.name] = wr[o.name].all(
                    [stack(outer, k) + [0, 0, lift] for k in range(len(poses))],
                    [(v, Tn) for v, _ in S_],
                    p.belt[1](e)[3][2] + 0.05 if getattr(p, 'belt', None) else 1.1,
                )
        for o in free:  # Tuck the trousers once more against the robe surface as actually rendered
            if w and kind[o.name] == 'trouser':
                y0 = R[o.name]
                R[o.name] = [
                    B.under(y - [0, 0, lift], C.skin(b, poses[k]), p.legF, S_[k][0] - [0, 0, lift], S_[k][1], gap=0.008)
                    + [0, 0, lift]
                    for k, y in enumerate(y0)
                ]
                print(
                    '  trousers tightened',
                    o.name,
                    'at most %.0f mm'
                    % (max(np.linalg.norm(a - c, axis=1).max() for a, c in zip(y0, R[o.name])) * 1000),
                    flush=True,
                )
        for o in rig:
            if o.name.endswith('_身体'):
                R[o.name] = [B.tuckin(y, *S_[k], gap=0.003, far=0.010) for k, y in enumerate(R[o.name])]
    if w:
        dom = b.W.argmax(1)
        grp_ = dict(
            头=[b.bi['head'], b.bi['neck_01']],
            腿=[i for i, x in enumerate(b.bones) if any(q in x for q in ('thigh', 'calf', 'foot', 'pelvis'))],
            躯干=[i for i, x in enumerate(b.bones) if 'spine' in x],
            空手=[i for i, x in enumerate(b.bones) if ('lowerarm' in x or 'hand' in x) and x[-2:] != up[-2:]],
        )
        for n, kd in kind.items():
            if kd in ('pole', 'sack', 'cane'):
                for g_, ids in grp_.items():
                    if g_ == '空手' and kd != 'pole':
                        continue
                    z = [
                        X_.stab(
                            n,
                            R[n][k][::2] - [0, 0, lift],
                            C.skin(b, poses[k]),
                            np.asarray(p.R.F),
                            np.isin(dom, ids),
                            g_,
                        )
                        for k in range(0, N, 4)
                    ]
                    m_ = max(z, key=lambda q: q[0])
                    m_[0] > 1 and print('  tucked in', n, g_, 'mm', m_, flush=True)
    if w:  # Soles on the ground: ground each pose separately so walking neither floats nor sinks
        ft = [o.name for o in rig if any(q in o.name for q in ('靴', '鞋', '履'))] or [
            o.name for o in rig if '身体' in o.name
        ]
        lo = np.array([min(R[n][k][:, 2].min() for n in ft) for k in range(N)])
        print('  sole height, mm', np.round(lo * 1000, 1).tolist(), flush=True)
    # Join into one object
    n0 = 0
    new = []
    for o in M:
        me = o.data.copy()
        a = me.attributes.new('src', 'INT', 'POINT')
        a.data.foreach_set('value', np.arange(n0, n0 + len(me.vertices), dtype=np.int32))
        n0 += len(me.vertices)
        q = bpy.data.objects.new(o.name + '_并', me)
        L = me.uv_layers
        act = next((l.name for l in L if l.active_render), None)
        if act and act != 'UVMap':
            if 'UVMap' in L:
                L['UVMap'].name = 'UV旧'
            me.uv_layers[act].name = 'UVMap'
        me.vertex_colors and None
        bpy.context.scene.collection.objects.link(q)
        new.append(q)
    with bpy.context.temp_override(
        active_object=new[0], object=new[0], selected_objects=new, selected_editable_objects=new
    ):
        bpy.ops.object.join()
    q = new[0]
    q.name = '动_' + name
    q.data.name = '动_' + name
    src = np.empty(len(q.data.vertices), np.int32)
    q.data.attributes['src'].data.foreach_get('value', src)
    q.data.attributes.remove(q.data.attributes['src'])
    q.data.uv_layers['UVMap'].active_render = True
    q.vertex_groups.clear()
    V = np.stack([np.concatenate([R[o.name][k] for o in M])[src] for k in range(N)]).astype('f')
    assert np.isfinite(V).all()
    q.data.vertices.foreach_set('co', V[0].ravel())
    q.data.update()
    q.matrix_world = Matrix()
    H = np.array(H).astype('f')
    sp = np.linalg.norm(np.diff(np.concatenate([V, V[:1]]), axis=0), axis=2)
    print(
        f'  {name} {N} poses {len(src)} points {sum(len(x.vertices)-2 for x in q.data.polygons)} triangles, largest step per frame {sp.max():.3f} at the seam {sp[-1].max():.3f} otherwise {np.median(sp[:-1].max(1)):.3f}',
        flush=True,
    )
    np.savez_compressed(f'{OUT}/{name}.npz', V=V, H=H, N=N, v=(2 * p.step / N if w else 0.0), hold=1 if w else HOLD)
    keep = {q} | ({hair} if hair else set())
    bpy.data.libraries.write(f'{OUT}/{name}.blend', keep, path_remap='ABSOLUTE', fake_user=True)
    print(f'{name} done {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    a = [x for x in sys.argv[sys.argv.index('--') + 1 :] if x != '--'] if '--' in sys.argv else []
    if a and a[0] == '_one':
        bake(a[1])
        sys.exit()
    todo = a or list(WALK) + IDLE
    run = []
    me = os.path.abspath(__file__)
    os.makedirs(ROOT + '/out/anim', exist_ok=True)
    while todo or run:
        while todo and len(run) < 3:
            k = todo.pop(0)
            run.append(
                (
                    k,
                    subprocess.Popen(
                        [ROOT + '/tools/bl.sh', me, '_one', k],
                        stdout=open(f'{ROOT}/out/anim/{k}.log', 'w'),
                        stderr=subprocess.STDOUT,
                    ),
                )
            )
        for k, r in list(run):
            if r.poll() is not None:
                run.remove((k, r))
                print(k, 'done' if r.returncode == 0 and os.path.exists(f'{OUT}/{k}.npz') else '!! failed', flush=True)
        time.sleep(0.5)

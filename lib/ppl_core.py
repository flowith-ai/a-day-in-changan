"""Body, skeleton and posing for the people (used by kit_people.py).
The body is the MPFB (MakeHuman, CC0) base mesh with its bundled game_engine rig (same naming as the Unreal mannequin skeleton, so motions can be attached later).
Poses are computed in numpy (forward kinematics + two-bone IK); the same result feeds the cloth sim and is written back to the Blender armature, so both agree.
"""

import bpy
import sys
import os
import math
import json
import addon_utils
import numpy as np
from mathutils import Matrix, Vector, Quaternion, Euler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MH = os.path.join(ROOT, 'assets/mh')
DATA = os.path.join(MH, 'data')
_mp = None


def mpfb():
    """Enable the add-on read-only: point its user directory into the project and don't save preferences."""
    global _mp
    if _mp:
        return _mp
    home = os.path.join(MH, 'mpfb_user')
    os.makedirs(home, exist_ok=True)
    org = bpy.utils.extension_path_user
    bpy.utils.extension_path_user = lambda pkg, *a, **k: home if 'mpfb' in str(pkg) else org(pkg, *a, **k)
    addon_utils.enable('bl_ext.user_default.mpfb', default_set=True)
    import importlib

    class S:
        pass

    s = S()
    P = 'bl_ext.user_default.mpfb.services.'
    s.H = importlib.import_module(P + 'humanservice').HumanService
    s.T = importlib.import_module(P + 'targetservice').TargetService
    s.dir = os.path.dirname(sys.modules['bl_ext.user_default.mpfb'].__file__)
    _mp = s
    return s


def quiet(fn, *a, **k):
    import io
    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ---------- Body ----------
def find_target(name):
    m = mpfb()
    base = os.path.join(m.dir, 'data/targets')
    for d, _, fs in os.walk(base):
        for f in fs:
            if f == name + '.target.gz' or f == name + '.target':
                return os.path.join(d, f)
    raise KeyError(name)


class Body:
    """V: rest pose vertices (m), F: triangles, W: skin weights (n,bones), rest matrices R, parent bones par"""


def make_body(
    name,
    macro,
    targets={},
    race=dict(asian=1.0, caucasian=0.0, african=0.0),
    brow=None,
    eye='brown',
    expr_race='asian',
    expr={},
):
    m = mpfb()
    d = m.T.get_default_macro_info_dict()
    d.update(macro)
    d['race'] = race
    h = m.H.create_human(
        mask_helpers=False,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=False,
        scale=0.1,
        macro_detail_dict=d,
    )
    h.name = name
    for t, w in targets.items():
        m.T.load_target(h, find_target(t), weight=w, name=t[:55])
    for t, w in expr.items():
        m.T.load_target(
            h,
            os.path.join(m.dir, 'data/targets/expression/units', expr_race, t + '.target.gz'),
            weight=w,
            name='x-' + t[:50],
        )
    rig = m.H.add_builtin_rig(h, 'game_engine')
    parts = {}

    def add(kind, path, sub=0):
        o = m.H.add_mhclo_asset(
            os.path.join(DATA, path), h, asset_type=kind, subdiv_levels=sub, material_type='MAKESKIN'
        )
        parts[kind] = o
        return o

    add('Eyes', 'eyes/low-poly/low-poly.mhclo')
    if brow:
        add('Eyebrows', f'eyebrows/eyebrow{brow:03d}/eyebrow{brow:03d}.mhclo')
    add('Eyelashes', 'eyelashes/eyelashes02/eyelashes02.mhclo')
    b = Body()
    b.name = name
    b.obj = h
    b.rig = rig
    b.parts = parts
    # Bake out shape keys
    dg = bpy.context.evaluated_depsgraph_get()
    for o in [h] + list(parts.values()):
        if o.data.shape_keys:
            sk = o.data.shape_keys.key_blocks
            n = len(o.data.vertices)
            base = np.zeros(n * 3)
            sk[0].points.foreach_get('co', base)
            out = base.copy()
            t = np.zeros(n * 3)
            for k in sk[1:]:
                k.points.foreach_get('co', t)
                out += (t - base) * k.value
            o.shape_key_clear()
            o.data.vertices.foreach_set('co', out)
            o.data.update()
    gi = {g.name: g.index for g in h.vertex_groups}
    me = h.data
    n = len(me.vertices)
    co = np.zeros(n * 3)
    me.vertices.foreach_get('co', co)
    b.V = co.reshape(-1, 3)
    bones = [x.name for x in rig.data.bones]
    b.bones = bones
    b.bi = {x: i for i, x in enumerate(bones)}
    b.par = np.array([bones.index(x.parent.name) if x.parent else -1 for x in rig.data.bones])
    b.R = np.array([np.array(x.matrix_local) for x in rig.data.bones])
    b.tail = np.array([np.array(x.tail_local) for x in rig.data.bones])
    b.grp = {}
    W = np.zeros((n, len(bones)))
    idx = {gi[x]: i for i, x in enumerate(bones) if x in gi}
    inv = {v: k for k, v in gi.items()}
    G = {}
    for v in me.vertices:
        for g in v.groups:
            if g.group in idx:
                W[v.index, idx[g.group]] = g.weight
            elif g.weight > 0.5:
                G.setdefault(inv[g.group], []).append(v.index)
    b.grp = {k: np.array(v) for k, v in G.items()}
    s = W.sum(1, keepdims=True)
    W = np.where(s > 1e-6, W / np.maximum(s, 1e-6), 0)
    b.W = W
    bodym = np.zeros(n, bool)
    bodym[b.grp['body']] = True
    b.isbody = bodym
    b.F = np.array(
        [
            t
            for p in me.polygons
            if all(bodym[i] for i in p.vertices)
            for t in ([p.vertices[0], p.vertices[1], p.vertices[2]], [p.vertices[0], p.vertices[2], p.vertices[3]])
        ],
        np.int32,
    )
    # Ground it: lowest point of the soles goes to zero
    b.ground = b.V[bodym, 2].min()
    for a in (h,):
        pass
    shift = np.array([0, 0, -b.ground])
    b.V = b.V + shift
    b.R[:, :3, 3] += shift
    b.tail = b.tail + shift
    me.vertices.foreach_set('co', b.V.ravel())
    me.update()
    for o in parts.values():
        c = np.zeros(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get('co', c)
        c = c.reshape(-1, 3) + shift
        o.data.vertices.foreach_set('co', c.ravel())
        o.data.update()
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for e in rig.data.edit_bones:
        e.use_connect = False
    for e in rig.data.edit_bones:
        e.head = e.head + Vector(shift)
        e.tail = e.tail + Vector(shift)
    bpy.ops.object.mode_set(mode='OBJECT')
    b.H = b.V[bodym, 2].max()
    return b


def joints(b):
    return {n: b.R[i][:3, 3].copy() for n, i in b.bi.items()}


# ---------- Pose ----------
def rot(ax, deg):
    a = math.radians(deg)
    v = dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1))[ax] if isinstance(ax, str) else ax
    return np.array(Matrix.Rotation(a, 3, Vector(v)))


def euler(x=0, y=0, z=0):
    """Rotate about x (positive = lean forward), then y (positive = tilt to the left), then z (positive = turn left). The person faces -Y, left hand at +X."""
    return rot('z', z) @ rot('y', y) @ rot('x', x)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def frame(d, n):
    d = unit(d)
    n = np.asarray(n, float)
    n = unit(n - d * (n @ d))
    return np.stack([d, n, np.cross(d, n)], 1)


def lerpq(A, B, t):
    q = Matrix(A.tolist()).to_quaternion().slerp(Matrix(B.tolist()).to_quaternion(), t)
    return np.array(q.to_matrix())


class Pose:
    """Each bone stores a local rotation L relative to the rest pose (expressed in world axes at rest), plus the pelvis offset off."""

    def __init__(s, n):
        s.L = np.repeat(np.eye(3)[None], n, 0)
        s.off = np.zeros(3)

    def copy(s):
        p = Pose(len(s.L))
        p.L = s.L.copy()
        p.off = s.off.copy()
        return p


def mix(a, b, t):
    p = a.copy()
    p.off = a.off * (1 - t) + b.off * t
    for i in range(len(a.L)):
        if not np.allclose(a.L[i], b.L[i]):
            p.L[i] = lerpq(a.L[i], b.L[i], t)
        else:
            p.L[i] = b.L[i]
    return p


def fk(b, p):
    """Return each bone's world rotation D (3x3) and head position P."""
    n = len(b.bones)
    D = np.zeros((n, 3, 3))
    P = np.zeros((n, 3))
    h = b.R[:, :3, 3]
    for i in b.order:
        q = b.par[i]
        if q < 0:
            D[i] = p.L[i]
            P[i] = h[i]
        else:
            D[i] = D[q] @ p.L[i]
            P[i] = P[q] + D[q] @ (h[i] - h[q])
            if b.bones[i] == 'pelvis':
                P[i] = P[i] + p.off
    return D, P


def order(b):
    o = []
    todo = list(range(len(b.bones)))
    while todo:
        for i in list(todo):
            if b.par[i] < 0 or b.par[i] in o:
                o.append(i)
                todo.remove(i)
    b.order = o


def skin(b, p, V=None, W=None):
    V = b.V if V is None else V
    W = b.W if W is None else W
    D, P = fk(b, p)
    h = b.R[:, :3, 3]
    T = P - np.einsum('nij,nj->ni', D, h)
    return np.einsum('vn,nij,vj->vi', W, D, V, optimize=True) + W @ T + (1 - W.sum(1, keepdims=True)) * V


def to_rig(b, p):
    """Write back to the Blender armature."""
    D, P = fk(b, p)
    rig = b.rig
    for i in b.order:
        pb = rig.pose.bones[b.bones[i]]
        pb.rotation_mode = 'QUATERNION'
        M = np.eye(4)
        M[:3, :3] = D[i] @ b.R[i][:3, :3]
        M[:3, 3] = P[i]
        q = b.par[i]
        R = Matrix(b.R[i].tolist())
        if q < 0:
            B = R.inverted() @ Matrix(M.tolist())
        else:
            Mp = np.eye(4)
            Mp[:3, :3] = D[q] @ b.R[q][:3, :3]
            Mp[:3, 3] = P[q]
            B = (Matrix(b.R[q].tolist()).inverted() @ R).inverted() @ (
                Matrix(Mp.tolist()).inverted() @ Matrix(M.tolist())
            )
        l, r, s = B.decompose()
        pb.location = l
        pb.rotation_quaternion = r
    bpy.context.view_layer.update()


def two_bone(S, T, l1, l2, pole):
    d = T - S
    L = np.linalg.norm(d)
    L2 = min(L, (l1 + l2) * 0.9985)
    u = unit(d)
    a = (l1 * l1 - l2 * l2 + L2 * L2) / (2 * L2)
    hh = math.sqrt(max(l1 * l1 - a * a, 0))
    pl = np.asarray(pole, float)
    pl = unit(pl - u * (pl @ u))
    E = S + u * a + pl * hh
    return E, S + u * L2


FING = ['thumb', 'index', 'middle', 'ring', 'pinky']
# Bend in degrees for the three joints of each finger (four fingers in order), plus three thumb joints; positive curls toward the palm
HANDS = dict(
    rest=dict(f=[(12, 24, 12), (19, 30, 14), (25, 34, 16), (30, 38, 18)], t=(5, 10, 10), spread=1.5),
    flat=dict(f=[(4, 6, 3), (4, 6, 3), (5, 7, 4), (6, 8, 4)], t=(2, 4, 4), spread=2),
    fist=dict(f=[(72, 92, 55), (76, 95, 55), (78, 95, 55), (80, 92, 55)], t=(30, 30, 35), spread=-1),
    grip=dict(f=[(52, 72, 40), (56, 74, 42), (60, 76, 42), (62, 74, 42)], t=(26, 24, 22), spread=0),
    hook=dict(f=[(40, 66, 40), (42, 68, 42), (44, 70, 42), (46, 70, 40)], t=(20, 16, 12), spread=0),
    point=dict(f=[(6, 8, 4), (62, 80, 45), (68, 85, 48), (72, 84, 48)], t=(30, 28, 24), spread=0),
    hold=dict(f=[(26, 34, 20), (30, 36, 22), (32, 38, 22), (34, 38, 22)], t=(20, 14, 10), spread=2),
    pinch=dict(f=[(48, 42, 18), (50, 44, 22), (40, 44, 26), (36, 42, 26)], t=(24, 18, 10), spread=1),
)


def hand_axes(b, s):
    """At rest: finger direction, palm facing"""
    j = joints(b)
    d = unit(j['middle_01_' + s] - j['hand_' + s])
    side = j['index_01_' + s] - j['pinky_01_' + s]
    n = np.cross(d, unit(side))
    n = unit(n) * (1 if s == 'l' else -1)
    # Left hand: fingers point out and down, palm faces in and down; use the thumb's side of the palm to fix the sign
    th = j['thumb_03_' + s] - j['hand_' + s]
    if n @ (th - d * (th @ d)) < 0:
        n = -n
    return d, n


def solve(b, spec):
    """spec: see the pose table in kit_people.py. Returns a Pose.
    pelvis: (x,y,z offset, pitch, roll, yaw); spine/neck/head: (pitch,roll,yaw)
    foot_l/r: dict(ball=(x,y) where the ball of the foot lands, z lift, yaw toe-out, heel heel-raise angle, toe toe-up angle, knee knee direction)
    hand_l/r: dict(at=(x,y,z), space='world'|'chest'|'head', fing finger direction, palm palm facing, elbow elbow direction, grip hand shape)
    """
    n = len(b.bones)
    p = Pose(n)
    I = b.bi
    j = joints(b)
    pv = spec.get('pelvis', (0, 0, 0, 0, 0, 0))
    p.off = np.array(pv[:3], float)
    p.L[I['pelvis']] = euler(*pv[3:])
    sp = spec.get('spine', (0, 0, 0))
    wt = spec.get('spine_w', (0.3, 0.35, 0.35))
    for k, w in zip(('spine_01', 'spine_02', 'spine_03'), wt):
        p.L[I[k]] = euler(*(np.array(sp) * w))
    p.L[I['neck_01']] = euler(*spec.get('neck', (0, 0, 0)))
    p.L[I['head']] = euler(*spec.get('head', (0, 0, 0)))
    for s in 'lr':
        c = spec.get('clav_' + s)
        if c:
            p.L[I['clavicle_' + s]] = euler(*c)
    for s, sg in (('l', 1), ('r', -1)):
        f = spec.get('foot_' + s)
        if f is None:
            continue
        D, P = fk(b, p)
        hip, kn, an, ba = [I[x + s] for x in ('thigh_', 'calf_', 'foot_', 'ball_')]
        F = euler(0, 0, f.get('yaw', 8) * sg)
        heel = f.get('heel', 0)
        toe = f.get('toe', 0)
        ball = np.array([f['ball'][0], f['ball'][1], j['ball_' + s][2] + f.get('z', 0)])
        v = j['foot_' + s] - j['ball_' + s]
        if f.get('free') is not None:
            Ff = euler(*f['free'])
            ank = np.array(f['at'], float)
        elif toe > 0:  # Heel on the ground, toes up
            Ff = F @ rot('x', -toe)
            hl = np.array([j['foot_' + s][0], j['foot_' + s][1] + 0.045 * b.H / 1.7, 0])
            vb = hl - j['ball_' + s]
            hw = ball + F @ vb
            hw[2] = f.get('z', 0)
            ank = hw + Ff @ (j['foot_' + s] - hl)
        else:
            Ff = F @ rot('x', heel)
            ank = ball + Ff @ v
        l1 = np.linalg.norm(j['calf_' + s] - j['thigh_' + s])
        l2 = np.linalg.norm(j['foot_' + s] - j['calf_' + s])
        pole = F @ np.array(f.get('knee', (0, -1, 0)), float)
        K, A = two_bone(P[hip], ank, l1, l2, pole)
        if np.linalg.norm(A - ank) > 0.004:
            print(f'  !! {b.name} leg {s} out of reach by {np.linalg.norm(A-ank)*100:.1f} cm')
        n0 = np.array([1.0, 0, 0])
        hinge = np.cross(K - P[hip], A - K)
        nn = unit(np.cross(unit(A - P[hip]), pole))
        nn = -nn if nn @ (F @ n0) < 0 else nn
        Dt = frame(K - P[hip], nn) @ frame(j['calf_' + s] - j['thigh_' + s], n0).T
        Dc = frame(A - K, nn) @ frame(j['foot_' + s] - j['calf_' + s], n0).T
        p.L[hip] = D[b.par[hip]].T @ Dt
        p.L[kn] = Dt.T @ Dc
        p.L[an] = Dc.T @ Ff
        p.L[ba] = rot('x', -heel) if heel > 0 else rot('x', f.get('curl', 0))
    D, P = fk(b, p)
    Dc3, Pc3 = D[I['spine_03']], P[I['spine_03']]
    for s, sg in (('l', 1), ('r', -1)):
        a = spec.get('hand_' + s)
        if a is None:
            continue
        D, P = fk(b, p)
        up, lo, ha = [I[x + s] for x in ('upperarm_', 'lowerarm_', 'hand_')]
        sp_ = a.get('space', 'world')
        at = np.array(a['at'], float)
        if sp_ == 'chest':
            Q = Dc3
            T = Pc3 + Q @ (at)
        elif sp_ == 'shoulder':
            Q = Dc3
            T = P[up] + Q @ at
        elif sp_ == 'pelvis':
            Q = D[I['pelvis']]
            T = P[I['pelvis']] + Q @ at
        elif sp_ == 'head':
            Q = D[I['head']]
            T = P[I['head']] + Q @ at
        else:
            Q = np.eye(3)
            T = at
        l1 = np.linalg.norm(j['lowerarm_' + s] - j['upperarm_' + s])
        l2 = np.linalg.norm(j['hand_' + s] - j['lowerarm_' + s])
        pole = Q @ np.array(a.get('elbow', (sg * 0.5, 0.6, -1)), float)
        E, Wp = two_bone(P[up], T, l1, l2, pole)
        if np.linalg.norm(Wp - T) > 0.01:
            print(f'  !! {b.name} hand {s} out of reach by {np.linalg.norm(Wp-T)*100:.1f} cm')
        # Elbow hinge axis: at rest the upper arm is abducted horizontally with the palm down; the flexion axis is taken near 'palm normal × forearm'
        d0, n0 = hand_axes(b, s)
        u0 = j['lowerarm_' + s] - j['upperarm_' + s]
        f0 = j['hand_' + s] - j['lowerarm_' + s]
        bend0 = np.array([0, -1.0, 0])
        h0 = np.cross(unit(u0), bend0)  # At rest the forearm bends forward (-Y)
        nn = np.cross(unit(E - P[up]), unit(Wp - E))
        if np.linalg.norm(nn) < 0.03:
            nn = np.cross(unit(E - P[up]), -pole)
        Du = frame(E - P[up], nn) @ frame(u0, h0).T
        Df = frame(Wp - E, nn) @ frame(f0, h0).T
        fg = a.get('fing')
        pm = a.get('palm')
        if fg is None:
            Dh = Df @ rot(unit(f0), a.get('twist', 0))
        else:
            Dh = frame(Q @ np.array(fg, float), Q @ np.array(pm, float)) @ frame(d0, n0).T
        # The forearm takes more than half the twist, so the wrist doesn't wring like a towel
        q = Matrix((Df.T @ Dh).tolist()).to_quaternion()
        ax = unit(f0)
        tw = 2 * math.atan2(np.array(q.axis * math.sin(q.angle / 2)) @ ax, math.cos(q.angle / 2))
        tw = (tw + math.pi) % (2 * math.pi) - math.pi
        Df = Df @ rot(ax, math.degrees(tw) * 0.62)
        Du = Du @ rot(unit(u0), math.degrees(tw) * 0.18)
        if abs(math.degrees(tw)) > 115:
            print(f'  !! {b.name} hand {s} twisted {math.degrees(tw):.0f} degrees')
        p.L[up] = D[b.par[up]].T @ Du
        p.L[lo] = Du.T @ Df
        p.L[ha] = Df.T @ Dh
    for s in 'lr':
        a = spec.get('hand_' + s) or {}
        fingers(b, p, s, a.get('grip', 'rest'), a.get('amount', 1.0), a.get('seed', 0))
    return p


def fingers(b, p, s, preset, amount=1.0, seed=0):
    g = HANDS[preset] if isinstance(preset, str) else preset
    j = joints(b)
    d, n = hand_axes(b, s)
    I = b.bi
    rng = np.random.default_rng(seed + (7 if s == 'l' else 3))
    for k, name in enumerate(FING[1:]):
        for q in range(3):
            i = I[f'{name}_0{q+1}_{s}']
            a = (
                j.get(f'{name}_0{q+2}_{s}', b.tail[i]) - j[f'{name}_0{q+1}_{s}']
                if q < 2
                else b.tail[i] - j[f'{name}_03_{s}']
            )
            ax = np.cross(unit(a), n)
            ang = g['f'][k][q] * amount * (1 + rng.uniform(-0.12, 0.12))
            p.L[i] = rot(ax, ang)
        i = I[f'{name}_01_{s}']
        p.L[i] = rot(n, (1.5 - k) * g['spread'] * (1 if s == 'l' else -1)) @ p.L[i]
    # Thumb: rotate about its own bend axis, closing toward the base of the index finger
    a1 = unit(j['thumb_02_' + s] - j['thumb_01_' + s])
    to = unit(j['index_01_' + s] + n * 0.03 - j['thumb_02_' + s])
    ax = unit(np.cross(a1, to))
    for q in range(3):
        p.L[I[f'thumb_0{q+1}_{s}']] = rot(ax, g['t'][q] * amount)


SLOPE = 0.22  # Lower the arms by the same slope as the pattern's shoulder line so the sleeves fit over them


def tpose(b):
    """Arms held out level, the starting pose for dressing."""
    p = Pose(len(b.bones))
    j = joints(b)
    I = b.bi
    for s, sg in (('l', 1), ('r', -1)):
        u = j['lowerarm_' + s] - j['upperarm_' + s]
        f = j['hand_' + s] - j['lowerarm_' + s]
        d, _ = hand_axes(b, s)
        X = unit(np.array([sg * 1.0, 0, -SLOPE]))

        def al(v, t):
            return np.array(Vector(v).rotation_difference(Vector(t)).to_matrix())

        Du = al(u, X)
        Df = al(f, X)
        Dh = al(d, X)
        p.L[I['upperarm_' + s]] = Du
        p.L[I['lowerarm_' + s]] = Du.T @ Df
        p.L[I['hand_' + s]] = Df.T @ Dh
        # Legs slightly apart so the trousers go on easily
        p.L[I['thigh_' + s]] = rot('y', -3.5 * sg)
        for nme in FING[1:]:
            pass
    return p

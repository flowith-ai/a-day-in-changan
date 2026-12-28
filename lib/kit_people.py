"""Townspeople: P_01… one person per collection, with clothes, skin, hair and whatever is in their hands.

Rebuild everything:        tools/bl.sh lib/kit_people.py            (one process per person, at most 3 at once, then merged into kit/people.blend)
Redo a few and merge:      tools/bl.sh lib/kit_people.py -- P_03 P_05
Merge only:                tools/bl.sh lib/kit_people.py -- merge

How it works (read this if you're adding animation)
1. ppl_core.make_body   MPFB (MakeHuman, CC0) base body + age/weight/face shape + game_engine rig (bone names match the Unreal mannequin).
2. ppl_core.solve       pose table → rig pose. Feet solved from footfalls, hands from grip points; ppl_pose.walk(phase 0..1) gives any frame of the walk cycle.
3. ppl_wear             garments are flat pattern pieces after Tang straight cuts (T shape, one-piece shoulder and sleeve, side slits, full-width skirts), sewn and put on the body with arms held out.
4. ppl_cloth            custom XPBD cloth: arms out → cinch the belt → lower the arms → step into the target pose → settle. The folds are solved, not sculpted.
5. ppl_parts / ppl_prop boots and shoes, futou and head wraps (also solved soft cloth), beards and hair, shoulder poles, baskets and bags.
In the saved file: body, eyes and shoes carry an Armature, the rig P_xx_骨架 keeps the pose; hats and hair are parented to the head bone; robes, trousers and skirts are solved static meshes.
For a walk animation: pass f->Pose to Person.act() (walk() does exactly that); tunic(record=True) keeps every frame's vertices in p.rec, to be written as shape keys or Alembic,
            and the rig is driven frame by frame with ppl_core.to_rig(b, p.R.frames[f]).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import math
import time
import subprocess
import numpy as np
import look
import ppl_build as B
import ppl_mat as M
import ppl_core as C
import ppl_parts as P
import ppl_prop as O
import ppl_pose as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, 'out/ppl')
OUT = os.path.join(ROOT, 'kit/people.blend')
pal = M.pal


# ---------- Common fabrics ----------
def robe(n, cols, s, **k):
    return M.cloth(n, pal(*cols), k.pop('kind', 'linen'), seed=s, **k)


def pants(s, *c):
    return M.cloth(f'裤{s}', pal(*(c or ('麻', '生麻', '白麻', '灰'))), seed=s * 1.7 + 0.3, dirt=0.9)


def boot(s=0):
    return M.leather(
        f'乌皮靴{s}', (0.022, 0.018, 0.015) if s % 2 == 0 else (0.035, 0.024, 0.017), dust=0.5 + 0.12 * (s % 3)
    )


def belt(p, s=0, **k):
    p.leather_belt(
        M.leather(f'革带{s}', (0.03, 0.02, 0.013), dust=0.2),
        M.plain('旧铜', (0.20, 0.145, 0.075), 0.52, 0.85, var=0.5, bump=0.25, dust=0.35),
        **k,
    )


def black(s, c=(0.020, 0.019, 0.019), **k):
    return M.cloth(
        f'幞头{s}',
        c,
        'silk',
        **{**dict(dirt=0.35, fade=0.6, crumple=1.3, trans=0.0, rough=0.72, seed=s * 2.3 + 1), **k},
    )


def stand(**k):
    d = dict(
        foot_l=dict(ball=(0.11, -0.10), yaw=12),
        foot_r=dict(ball=(-0.12, -0.05), yaw=16),
        pelvis=(0.0, 0, -0.012, 0, 0, 0),
        spine=(1, 0, 0),
        head=(3, 0, 0),
    )
    d.update(k)
    return d


def shoulder_top(p, spec, x, y):
    """Height of the unclothed shoulder at (x,y), used to place the shoulder pole or sack before placing the hands"""
    q = C.solve(p.b, spec)
    V = C.skin(p.b, q)
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    T = BVHTree.FromPolygons(V.tolist(), p.b.F.tolist())
    fk = C.fk(p.b, q)
    y = fk[1][p.b.bi['upperarm_r' if x < 0 else 'upperarm_l']][1] + y
    r = T.ray_cast(Vector((x, y, 3)), Vector((0, 0, -1)), 4)
    return r[0][2], fk


# ---------- People ----------
OLD = {'+eye-bag-incr': 0.6, '+cheek-inner-decr': 0.5, 'mouth-laugh-lines-in': 0.5, 'head-age-incr': 0.4}
SQ = {'+eye-slit': 0.45, '+eye-closure': 0.30, '+eyebrows-down': 0.25}  # Squinting in the sun


def P_01():
    """Middle-aged Han man, round-collar robe, walking"""
    p = B.Person(
        'P_01',
        dict(age=0.72, muscle=0.55, weight=0.52, height=0.55),
        {'+cheek-bones-incr': 0.5, 'nose-width2-incr': 0.3, **{k: v * 0.6 for k, v in OLD.items()}},
        SQ,
        seed=1,
        wr=0.5,
    )
    p.walk(0.06, arms=(0.8, 0.9), pelvis_z=-0.058)
    p.trousers(pants(1), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(boot(0))
    p.tunic(
        robe('袍1', ('土黄', '赭', '驼', '褐', '茶褐'), 2),
        gather='keep',
        hem=0.24,
        slit=0.80,
        ease=0.38,
        wind=(0, 1.0, 0),
        drag=0.35,
    )
    belt(p)
    p.futou(black(1), tail_wind=(0, 1.2, 0))
    p.beard('mg', dens=0.9, length=1.15)
    p.nape()
    return p.finish()


def P_02():
    """Han man in his fifties, turning his head to talk as he walks, left hand open in a gesture; slow steps"""
    p = B.Person(
        'P_02',
        dict(age=0.80, muscle=0.45, weight=0.62, height=0.50),
        {'head-square': 0.4, 'nose-volume-incr': 0.3, 'chin-width-incr': 0.4, **OLD},
        {**SQ, 'mouth-open': 0.25},
        seed=2,
        skin='oa',
        grey=0.35,
        brow=2,
    )

    def ex(spec, ph):
        spec.update(
            hand_l=dict(
                at=(0.10, -0.30, -0.13),
                space='chest',
                fing=(-0.25, -0.95, 0.15),
                palm=(-0.35, 0.1, 0.95),
                elbow=(0.45, 0.35, -1),
                grip='hold',
                amount=0.6,
            ),
            head=(1, 2, 34),
            neck=(2, 0, 16),
        )

    p.walk(0.58, step=0.50, arms=(None, 0.55), stoop=5, spread=0.10, yaw=13, extra=ex, pelvis_z=-0.042)
    p.trousers(pants(2, '灰', '麻', '褐'), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(boot(1))
    p.tunic(
        robe('袍2', ('灰', '麻', '灰褐', '黑褐', '生麻'), 21, fade=0.9),
        gather='keep',
        hem=0.27,
        slit=0.78,
        ease=0.40,
        wind=(0, 0.8, 0),
        drag=0.35,
    )
    belt(p, 2, plaques=5, tail=0.12)
    p.futou(
        black(2, (0.028, 0.026, 0.024), fade=1.0),
        h=0.038,
        band=(0.026, -0.010),
        wraps=2,
        slant=0.013,
        fit=0.55,
        tails=0.20,
        tail_wind=(0, 0.9, 0),
    )
    p.beard('mgj', dens=0.65, length=1.2)
    p.nape()
    return p.finish()


def P_03():
    """Elderly Han man, round-collar robe, hands behind his back, looking over the goods"""
    p = B.Person(
        'P_03',
        dict(age=0.88, muscle=0.42, weight=0.58, height=0.50),
        {'head-rectangular': 0.4, 'chin-prominent-incr': 0.3, **OLD},
        SQ,
        seed=3,
        skin='oa',
        grey=0.62,
        brow=3,
    )
    p.act(
        p.solve(
            stand(
                foot_l=dict(ball=(0.12, -0.13), yaw=14),
                foot_r=dict(ball=(-0.11, -0.02), yaw=20),
                pelvis=(-0.018, 0.015, -0.016, 3, 1.5, -3),
                spine=(10, -1, -4),
                neck=(4, 0, -4),
                head=(2, 2, -6),
                hand_l=dict(
                    at=(-0.025, 0.165, 0.045),
                    space='pelvis',
                    fing=(-0.75, 0.10, -0.55),
                    palm=(0.05, 1, 0.05),
                    elbow=(0.9, 0.75, -0.1),
                    grip='rest',
                ),
                hand_r=dict(
                    at=(0.035, 0.185, 0.015),
                    space='pelvis',
                    fing=(0.65, 0.12, -0.70),
                    palm=(0, 1, 0.05),
                    elbow=(-0.9, 0.75, -0.1),
                    grip='hold',
                ),
            )
        ),
        settle=50,
        move=80,
        via='behind',
    )
    p.trousers(pants(3, '生麻', '灰', '麻'), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(boot(1))
    p.tunic(
        robe('袍3', ('灰褐', '生麻', '驼', '褐', '青灰', '旧靛'), 5, fade=1.05, dirt=0.95, crumple=1.5),
        gather='keep',
        hem=0.20,
        slit=0.72,
        ease=0.46,
        hem_w=0.36,
        sweat=1.05,
        dirt=1.35,
    )
    belt(p, 1, plaques=5)
    p.futou(
        black(3, (0.030, 0.028, 0.027), fade=1.0),
        h=0.036,
        band=(0.028, -0.008),
        wraps=2,
        slant=0.010,
        fit=0.6,
        tails=0.19,
    )
    p.beard('mg', length=1.7, dens=0.8)
    p.nape()
    return p.finish()


SIT = dict(
    foot_l=dict(ball=(0, 0), free=(25, -62, -62), at=(-0.075, -0.235, 0.075), knee=(1, -0.45, 0.25)),
    foot_r=dict(ball=(0, 0), free=(25, 62, 62), at=(0.095, -0.330, 0.075), knee=(-1, -0.45, 0.25)),
)


def P_04():
    """Plump shopkeeper, sitting cross-legged in his shop, one hand on his knee, the other holding counting tallies and waving people over"""
    p = B.Person(
        'P_04',
        dict(age=0.74, muscle=0.42, weight=0.98, height=0.47),
        {
            'head-round': 0.6,
            'neck-double-incr': 0.8,
            '+cheek-volume-incr': 0.7,
            'head-fat-incr': 0.7,
            'nose-width3-incr': 0.4,
            'stomach-tone-decr': 0.6,
        },
        SQ,
        seed=4,
        skin='ma',
        tint=(0.80, 0.68, 0.59),
        brow=4,
        flush=0.8,
        skindirt=0.15,
    )
    sp = p.seat(
        dict(
            SIT,
            pelvis=(0, 0, -0.78, -4, 0, 0),
            spine=(9, 1, 6),
            neck=(1, 0, 6),
            head=(-2, 3, 8),
            hand_l=dict(
                at=O.wrist((0.325, -0.275, 0.235), (-0.10, -0.90, -0.25), (0.0, 0.25, -1), 0.94),
                fing=(-0.10, -0.90, -0.25),
                palm=(0.0, 0.25, -1),
                elbow=(1, 0.25, -0.1),
                grip='rest',
                amount=0.8,
            ),
            hand_r=dict(
                at=(-0.20, -0.36, 0.42),
                fing=(0.35, -0.80, 0.12),
                palm=(0.75, 0.25, 0.35),
                elbow=(-0.7, 0.2, -0.8),
                grip='hold',
            ),
        )
    )
    p.nolift = True
    p.act(p.solve(sp), settle=60, move=60)
    p.trousers(pants(4, '褐', '灰褐', '深褐'), ease=0.50, thigh=0.33, ankle=0.20)
    p.tunic(
        robe('袍4', ('赭', '旧茜', '灰绿', '驼', '茶褐'), 41, kind='silk', dirt=0.5, rough=0.8),
        hem=0.42,
        slit=0.86,
        ease=0.42,
        belt_z=-0.01,
        dirt=0.5,
        lap=((0.24, 0.42, -0.17, 0.34, 0.06), (16, 66, 76), 0.05),
    )
    belt(p, 3, plaques=9)
    p.futou(
        black(4, (0.016, 0.015, 0.016), fade=0.3),
        h=0.050,
        band=(0.034, -0.004),
        wraps=3,
        slant=0.006,
        fit=0.75,
        lean=13,
    )
    p.beard('mg', length=0.8, dens=0.8)
    p.nape()
    q, f, n = O.palm_pt(p, 'r')
    O.add(
        p,
        '竹筹',
        [
            P.tube(
                np.array(
                    [
                        q - n * 0.012 + f * 0.0 + d * 0.09 + np.array([a * 0.012, 0, a * 0.004]),
                        q - n * 0.012 - d * 0.05 + np.array([a * 0.002, 0, 0]),
                    ]
                ),
                0.0032,
                6,
            )
            for a in (-1, 0, 1)
            for d in (np.array([0.15, -0.35, 0.90]) + np.array([a * 0.10, 0, 0]),)
        ],
        O.wood(),
    )
    return p.finish()


def mend(p, n, L):
    """Patches: L=[(pattern-piece x, pattern-piece z, width, height, angle, front 0 back 1)...]"""
    for i, (cx, cz, w, h, r, sd) in enumerate(L):
        a, b = np.meshgrid(
            np.linspace(-0.5, 0.5, max(4, int(h / 0.009))),
            np.linspace(-0.5, 0.5, max(4, int(w / 0.009))),
            indexing='ij',
        )
        c, s = math.cos(math.radians(r)), math.sin(math.radians(r))
        G = np.stack([cx + (b * w) * c - (a * h) * s, cz + (b * w) * s + (a * h) * c], -1)
        p.patch(
            f'补丁{i}',
            [(G, sd)],
            robe(f'补丁{n}{i}', ('深褐', '灰', '旧靛', '生麻', '青灰'), n * 10 + i, kind='hemp', dirt=1.0),
            off=0.0024,
            rimd=0.004,
        )


def porter(name, phase, x, seed, person, look_, load, step=0.56, swing=True, stoop=9):
    """Shared by the porters: set the shoulder pole from the bare body's shoulder height first, then make the hands grab it. x<0 right shoulder, >0 left"""
    p = person
    sd = 'r' if x < 0 else 'l'
    o = 'l' if sd == 'r' else 'r'
    sg = -1 if x < 0 else 1
    hand = {}
    x *= p.k
    arms = (0.7, None) if sd == 'r' else (None, 0.7)
    zt, (D, q) = shoulder_top(
        p, A.walk(p.b, phase, step=step, arms=arms, stoop=stoop, pelvis_z=-0.055, sole=p.sole), x, 0.02
    )
    sh = q[p.b.bi['upperarm_' + sd]]
    g = np.array([x, sh[1] - 0.30 * p.k, zt + 0.030])
    f = np.array([-sg * 0.42, -0.12, 0.86])
    pm = np.array([-sg * 0.9, 0, -0.42])
    T = D[p.b.bi['spine_03']].T
    hand['hand_' + sd] = dict(
        at=T @ (O.wrist(g, f, pm, p.k) - sh),
        space='shoulder',
        fing=T @ f,
        palm=T @ pm,
        elbow=(sg * 0.35, -0.5, -1),
        grip='grip',
    )
    p.walk(phase, step=step, arms=arms, stoop=stoop, extra=lambda spec, ph: spec.update(hand), pelvis_z=-0.055)
    look_(p)
    O.pole(p, x, y0=sh[1] + 0.02, seed=seed, rest=zt + 0.030, **load)
    return p.finish()


def P_05():
    """Porter A: short coarse jacket, head cloth, bare calves and straw sandals, two baskets on the right shoulder: one of apricots, one covered with cloth"""
    p = B.Person(
        'P_05',
        dict(age=0.62, muscle=0.72, weight=0.36, height=0.46),
        {'head-oval': 0.4, '+cheek-bones-incr': 0.6, '+cheek-inner-decr': 0.6},
        SQ,
        seed=5,
        skin='ma',
        tint=(0.62, 0.52, 0.44),
        skindirt=0.6,
        flush=0.8,
        wr=0.5,
    )

    def lk(p):
        p.trousers(pants(5, '生麻', '麻', '褐', '灰'), hem=0.40, thigh=0.31, ankle=0.25, ease=0.45, tuck=False)
        p.sandals(M.straw('草鞋', (0.40, 0.29, 0.14), 0.007, dust=0.6))
        p.show['shin'] = 0.62
        p.tunic(
            robe('短褐5', ('褐', '生麻', '灰', '深褐', '驼'), 7, kind='hemp', dirt=1.2),
            opening='cross',
            neck_open=0.24,
            hem=0.70,
            slit=0.92,
            sleeve_len=0.80,
            sleeve=-0.02,
            cuff=0.15,
            hem_w=0.31,
            belt_half=0.022,
            sweat=1.0,
            wind=(0, 0.7, 0),
            neck=(0.075, 0.03, 0.018),
        )
        p.show.update(chest=0.16, arm=0.34)
        mend(p, 5, [(0.10, -0.36, 0.10, 0.12, 6, 1)])
        p.crosscollar(robe('领缘5', ('深褐', '褐', '青灰'), 8))
        p.sash(robe('腰带5', ('生麻', '灰', '深褐'), 9))
        p.headwrap(robe('头巾5', ('灰', '生麻', '赭', '深褐'), 10, crumple=1.3, trans=0.0), theta=-55)
        p.beard('mg', dens=0.45, length=0.7)
        p.stub = 1.0
        p.nape()

    return porter('P_05', 0.55, -0.105, 5, p, lk, dict(contents=('杏', '布')))


def straw_hat(p, seed=0, band=(0.048, 0.026), R=0.235, H=0.140):
    prof = [
        (0.0, 0.0, H, 1),
        (0.25, 0.0, H * 0.86, 1),
        (0.62, 0.004, H * 0.50, 0.8),
        (1.0, 0.012, H * 0.10, 0.3),
        (1.0, 0.010, -0.004, 0.1),
        (1.0, 0.045, -0.022, 0.5),
        (1.0, R * 0.55, -0.044, 0.9),
        (1.0, R * 0.62, -0.049, 1),
        (1.0, R * 0.62, -0.054, 1),
        (1.0, 0.045, -0.028, 0.5),
        (0.97, 0.004, -0.012, 0.1),
        (0.9, 0.0, 0.03, 0.2),
        (0.4, 0.0, H * 0.7, 1),
    ]
    p.hat(
        M.straw(f'斗笠{seed}', (0.40, 0.30, 0.155), 0.0085, dust=0.5),
        prof,
        band=band,
        name='斗笠',
        grow=0.012,
        wob=0.004,
        bend=(0, 0.01),
    )


def P_15():
    """Porter B: bamboo hat, half-sleeve short jacket, two bundles of firewood on the left shoulder"""
    p = B.Person(
        'P_15',
        dict(age=0.78, muscle=0.66, weight=0.30, height=0.50),
        {'head-diamond': 0.4, 'nose-width2-incr': 0.4, **OLD},
        SQ,
        seed=15,
        skin='oa',
        tint=(0.60, 0.50, 0.43),
        skindirt=0.7,
        flush=0.7,
        grey=0.3,
        brow=2,
    )

    def lk(p):
        p.trousers(pants(15, '灰', '褐', '灰褐', '生麻'), hem=0.36, thigh=0.30, ankle=0.23, ease=0.42, tuck=False)
        p.sandals(M.straw('草鞋', (0.40, 0.29, 0.14), 0.007, dust=0.6))
        p.show['shin'] = 0.60
        p.tunic(
            robe('短衫15', ('灰褐', '生麻', '赭', '旧靛', '灰', '深褐'), 151, kind='hemp', dirt=1.2, fade=1.0),
            opening='cross',
            neck_open=0.20,
            hem=0.62,
            slit=0.88,
            sleeve_len=0.52,
            sleeve=0.0,
            cuff=0.17,
            hem_w=0.32,
            belt_half=0.022,
            sweat=1.0,
            wind=(0, 0.7, 0),
            neck=(0.078, 0.03, 0.018),
        )
        p.show.update(chest=0.14, arm=0.60)
        mend(p, 15, [(0.12, -0.10, 0.13, 0.12, 4, 1)])
        p.crosscollar(robe('领缘15', ('深褐', '皂', '褐'), 152))
        p.sash(robe('腰带15', ('褐', '生麻', '深褐'), 153), theta=-40)
        P_ = p.hm
        p.hairdo('椎髻', pin=False, strays=700, lay=4000, thick=0.006, side=0.004, size=0.42, knot=(0, 0.012, -0.004))
        straw_hat(p, 15)
        p.beard('mgj', dens=0.5, length=0.9)
        p.stub = 1.0

    return porter('P_15', 0.03, 0.108, 15, p, lk, dict(load='柴', L=1.80, sag=0.075), step=0.60, stoop=11)


def hu_robe(p, n, cols, trim, hem=0.34, ext={}, **k):
    """Lapelled foreign robe: front closure off-center to the right, lapels turned out to show the lining, a band trimming the front edge and hem"""
    p.tunic(
        robe(f'胡袍{n}', cols, n * 10 + 1, **ext),
        opening='lapel',
        neck_open=0.17,
        neck=(0.078, 0.03, 0.018),
        hem=hem,
        slit=0.72,
        ease=0.42,
        hem_w=0.35,
        **k,
    )
    p.show['chest'] = 0.12
    m = robe(f'胡袍镶边{n}', trim, n * 10 + 2, kind='silk', dirt=0.5, stripe=(0.035, (0.30, 0.22, 0.10)))
    t = p.last
    no = t.info['no']
    a = 0.078 * p.k
    v = np.linspace(0, 1, 12)
    Gs = []
    for sg in (1, -1):  # Two lapels: narrow at the top, wide at the bottom, outer corners tucked up slightly
        u = np.linspace(0.03, 1, 26)
        G = np.zeros((26, 12, 2))
        for i, q in enumerate(u):
            w = 0.050 + 0.034 * q
            G[i, :, 0] = sg * (a * (1 - q) + 0.002 + v * w)
            G[i, :, 1] = -no * q + v * 0.045 * q**4 - 0.004 * np.sin(v * np.pi) * q**6
        Gs.append(G)
    p.patch('翻领', Gs, m, off=0.0068)
    zz = np.linspace(-no * 0.97, -t.info['L'] + 0.050, 60)
    p.patch('襟边', [p.band2(np.stack([p.xfront(zz) + 0.016, zz], 1), 0.034)], m, off=0.0030)
    p.layer('摆边', lambda P2, S, t: np.maximum(P2[:, 1] + t.info['L'] - 0.055, np.abs(P2[:, 0]) - 0.6), m, off=0.0028)
    c = lambda P2, S, t: np.abs(P2[:, 0]).max() - 0.060 - np.abs(P2[:, 0])
    p.layer('袖边', c, m, off=0.0028)


def felt(n, c, **k):
    return M.cloth(
        n,
        c,
        'hemp',
        **{**dict(dirt=0.7, fade=0.6, crumple=0.45, trans=0.0, rough=0.97, sheen=0.5, seed=len(n) * 1.3), **k},
    )


def P_06():
    """Foreigner leading an animal: lapelled robe, pointed felt hat, full beard; right hand forward, fist closed on the lead (rope attached separately), walking"""
    p = B.Person(
        'P_06',
        dict(age=0.70, muscle=0.62, weight=0.45, height=0.60),
        {
            'nose-hump-incr': 0.7,
            'nose-scale-depth-incr': 0.6,
            'nose-point-down': 0.4,
            '+eye-push1-in': 0.4,
            'head-rectangular': 0.4,
            '+cheek-inner-decr': 0.5,
            'eyebrows-trans-forward': 0.5,
        },
        SQ,
        race=dict(asian=0.15, caucasian=0.85, african=0.0),
        seed=6,
        skin='mc',
        tint=(0.58, 0.46, 0.37),
        brow=7,
        hairc=(0.028, 0.016, 0.009),
        flush=0.9,
        wr=0.6,
    )

    def ex(spec, ph):
        spec.update(
            hand_r=dict(
                at=(-0.235, -0.40, 1.02),
                fing=(0.35, -0.80, 0.30),
                palm=(0.80, 0.45, -0.25),
                elbow=(-0.45, 0.45, -1),
                grip='fist',
                amount=0.92,
            ),
            head=(0, -2, -10),
        )

    p.walk(0.46, step=0.62, arms=(0.9, None), stoop=6, extra=ex, pelvis_z=-0.050)
    p.trousers(pants(6, '深褐', '灰', '灰褐'), ease=0.42, thigh=0.29, ankle=0.18)
    p.boots(M.leather('胡靴6', (0.075, 0.042, 0.022), dust=0.55), upturn=0.030)
    hu_robe(
        p,
        6,
        ('驼', '赭', '灰绿', '生麻', '旧靛'),
        ('旧茜', '靛', '深褐'),
        hem=0.36,
        wind=(0, 1.0, 0),
        drag=0.35,
        ext=dict(dirt=0.95, fade=0.9, crumple=1.3),
        dirt=1.2,
        sweat=0.8,
    )
    belt(p, 4, plaques=11, tail=0.20)
    H = 0.165
    p.hat(
        felt('尖顶毡帽6', pal('生麻', '驼', '褐')),
        [
            (0, 0, H, 1),
            (0.16, 0.0, H * 0.95, 1),
            (0.34, 0.0, H * 0.72, 1),
            (0.62, 0.0, H * 0.42, 0.8),
            (0.92, 0.003, H * 0.14, 0.3),
            (1.0, 0.004, 0.0, 0.05),
            (1.0, 0.010, -0.012, 0.05),
            (1.0, 0.022, 0.004, 0.1),
            (1.0, 0.026, 0.030, 0.15),
            (1.0, 0.022, 0.034, 0.15),
            (1.0, 0.014, 0.012, 0.1),
            (0.96, 0.0, -0.004, 0),
            (0.7, 0, 0.05, 0.5),
        ],
        band=(0.046, 0.008),
        name='毡帽',
        bend=(0.006, 0.030),
        wob=0.004,
    )
    p.beard('mgjc', dens=1.0, length=1.3)
    p.nape()
    return p.finish()


def P_08():
    """Foreign merchant, standing and haggling, right hand pointing at the goods, left hand spread; felt hat with rolled brim, thick beard"""
    p = B.Person(
        'P_08',
        dict(age=0.76, muscle=0.50, weight=0.74, height=0.56),
        {
            'nose-hump-incr': 0.9,
            'nose-scale-depth-incr': 0.8,
            'nose-point-width-incr': 0.4,
            '+eye-push1-in': 0.5,
            'head-square': 0.4,
            '+eye-bag-incr': 0.6,
            'eyebrows-trans-forward': 0.6,
            'stomach-tone-decr': 0.5,
        },
        {'mouth-open': 0.30, '+eyebrows-up': 0.4},
        race=dict(asian=0.05, caucasian=0.95, african=0.0),
        seed=8,
        skin='oc',
        tint=(0.62, 0.50, 0.41),
        brow=9,
        hairc=(0.022, 0.013, 0.008),
        grey=0.22,
        flush=0.9,
    )
    p.act(
        p.solve(
            stand(
                foot_l=dict(ball=(0.13, -0.16), yaw=10),
                foot_r=dict(ball=(-0.13, 0.03), yaw=28),
                pelvis=(0.022, 0, -0.022, 2, -2, 6),
                spine=(6, 2, 8),
                neck=(0, 0, 12),
                head=(-1, 3, 16),
                hand_r=dict(
                    at=(-0.26, -0.41, 1.05),
                    fing=(-0.10, -0.94, -0.32),
                    palm=(0.55, 0.20, -0.80),
                    elbow=(-0.6, 0.3, -1),
                    grip='point',
                ),
                hand_l=dict(
                    at=(0.17, -0.27, -0.16),
                    space='chest',
                    fing=(0.35, -0.92, 0.12),
                    palm=(-0.25, 0.15, 0.95),
                    elbow=(0.6, 0.2, -1),
                    grip='hold',
                    amount=0.7,
                ),
            )
        ),
        settle=55,
    )
    p.trousers(pants(8, '褐', '灰', '灰褐'), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(M.leather('胡靴8', (0.05, 0.03, 0.02), dust=0.4), upturn=0.030)
    hu_robe(p, 8, ('茶褐', '灰绿', '赭', '旧茜', '褐'), ('赭', '旧茜', '土黄'), hem=0.30, ext=dict(dirt=0.5))
    belt(p, 5, plaques=13, tail=0.22)
    p.hat(
        felt('卷檐毡帽8', pal('褐', '深褐', '生麻')),
        [
            (0, 0, 0.105, 1),
            (0.30, 0, 0.102, 1),
            (0.62, 0.0, 0.088, 0.8),
            (0.88, 0.002, 0.056, 0.4),
            (0.98, 0.003, 0.020, 0.1),
            (1.0, 0.004, -0.006, 0.05),
            (1.0, 0.030, -0.012, 0.2),
            (1.0, 0.048, 0.004, 0.4),
            (1.0, 0.050, 0.026, 0.5),
            (1.0, 0.045, 0.028, 0.5),
            (1.0, 0.040, 0.008, 0.4),
            (1.0, 0.020, -0.004, 0.2),
            (0.95, 0, 0.0, 0.05),
            (0.7, 0, 0.05, 0.4),
        ],
        band=(0.044, 0.004),
        name='毡帽',
        wob=0.005,
    )
    p.beard('mgjc', dens=1.15, length=1.9)
    p.nape()
    return p.finish()


def P_07():
    """Laborer carrying a sack, walking bent, a sack of grain on the right shoulder"""
    p = B.Person(
        'P_07',
        dict(age=0.68, muscle=0.80, weight=0.44, height=0.50),
        {'head-square': 0.5, 'nose-width3-incr': 0.4, '+cheek-bones-incr': 0.4},
        {'+eye-slit': 0.5, '+eyebrows-down': 0.5, 'mouth-compression': 0.5},
        seed=7,
        skin='ma',
        tint=(0.58, 0.47, 0.39),
        skindirt=0.8,
        flush=1.0,
        wr=0.6,
    )
    x = -0.155 * p.k
    hd = {}
    base = dict(step=0.50, arms=(0.5, None), stoop=17, spread=0.10, pelvis_z=-0.070)
    zt, (D, q) = shoulder_top(p, A.walk(p.b, 0.30, sole=p.sole, **base), x, 0.03)
    sh = q[p.b.bi['upperarm_r']]
    T = D[p.b.bi['spine_03']].T
    c = np.array([x - 0.015, sh[1] + 0.06, zt + 0.128])
    f = np.array([0.45, -0.15, 0.85])
    pm = np.array([0.55, 0.80, -0.1])
    g = np.array([x - 0.118, sh[1] - 0.302, zt + 0.102])
    hd['hand_r'] = dict(
        at=T @ (O.wrist(g, f, pm, p.k) - sh),
        space='shoulder',
        fing=T @ f,
        palm=T @ pm,
        elbow=(-0.5, -0.6, -0.6),
        grip='hold',
    )

    def ex(spec, ph):
        spec.update(hd, head=(-10, 10, 6), neck=(-4, 8, 2))
        spec['spine'] = (17, 7, spec['spine'][2] * 0.6)

    p.walk(0.30, extra=ex, **base)
    p.trousers(pants(7, '褐', '灰', '生麻', '深褐'), hem=0.33, thigh=0.31, ankle=0.24, ease=0.45, tuck=False)
    p.sandals(M.straw('草鞋', (0.40, 0.29, 0.14), 0.007, dust=0.6))
    p.show['shin'] = 0.56
    p.tunic(
        robe('短褐7', ('生麻', '灰', '褐', '灰褐', '旧靛'), 71, kind='hemp', dirt=1.3, fade=1.0),
        opening='cross',
        neck_open=0.26,
        hem=0.66,
        slit=0.90,
        sleeve_len=0.62,
        sleeve=0.0,
        cuff=0.16,
        hem_w=0.32,
        belt_half=0.022,
        sweat=1.2,
        wind=(0, 0.5, 0),
        neck=(0.078, 0.03, 0.018),
    )
    p.show.update(chest=0.17, arm=0.50)
    mend(p, 7, [(0.11, -0.33, 0.09, 0.11, 8, 0), (-0.08, -0.22, 0.13, 0.14, -6, 1)])
    p.crosscollar(robe('领缘7', ('褐', '深褐', '青灰'), 72))
    p.sash(robe('腰带7', ('深褐', '褐', '灰'), 73), theta=-100)
    p.headwrap(robe('头巾7', ('生麻', '麻', '灰', '褐'), 74, crumple=1.3, trans=0.0), theta=100, tails=0.13, bun=0.020)
    p.beard('mj', dens=0.5, length=0.6)
    p.stub = 1.0
    p.nape()
    X, Q, uv = O.sack([0, 0, 0], np.eye(3), (0.175, 0.36, 0.125), seed=7)
    y = X[:, 1]
    X[:, 2] -= 0.42 * np.maximum(np.abs(y) - 0.06, 0) ** 2
    X = X @ O.axes([0.05, 1, -0.10], [0, 0.05, 1]).T + c
    O.add(
        p,
        '麻袋',
        (X, Q, uv),
        M.cloth('麻袋', M.pal('生麻', '褐', '驼'), 'hemp', dirt=1.0, trans=0.0, crumple=1.3, seed=7),
        d=0.35,
    )
    m = np.abs(y + 0.36) < 0.004
    q_ = X[m].mean(0)
    r_ = np.linalg.norm(X[m] - q_, axis=1).max()
    th = np.linspace(0, 4 * np.pi, 50)
    E1, E3 = O.axes([0.05, 1, -0.10], [0, 0.05, 1])[:, 0], O.axes([0.05, 1, -0.10], [0, 0.05, 1])[:, 2]
    O.add(
        p,
        '扎口绳',
        P.tube(
            q_
            + np.outer(np.cos(th), E1) * (r_ + 0.002)
            + np.outer(np.sin(th), E3) * (r_ * 0.85 + 0.002)
            + np.outer(np.linspace(-0.006, 0.006, 50), [0, 1, 0]),
            0.0032,
            6,
        ),
        O.rope(),
    )
    return p.finish()


def P_09():
    """Han man stooping to pick through goods, left hand on his knee, right hand reaching into the stall"""
    p = B.Person(
        'P_09',
        dict(age=0.58, muscle=0.50, weight=0.50, height=0.54),
        {'head-oval': 0.6, 'nose-point-width-decr': 0.3, 'chin-triangle': 0.4},
        SQ,
        seed=9,
        skin='ma',
        tint=(0.72, 0.61, 0.53),
    )
    p.act(
        p.solve(
            dict(
                foot_l=dict(ball=(0.13, -0.24), yaw=8),
                foot_r=dict(ball=(-0.13, 0.02), yaw=18),
                pelvis=(0.0, 0.13, -0.070, 24, 0, -4),
                spine=(35, -2, -8),
                neck=(-6, 0, -2),
                head=(-4, 0, -4),
                hand_l=dict(
                    at=O.wrist((0.125, -0.180, 0.515), (-0.45, -0.30, -0.80), (0, 0.85, -0.5)),
                    fing=(-0.45, -0.30, -0.80),
                    palm=(0, 0.85, -0.5),
                    elbow=(1, -0.2, 0.2),
                    grip='rest',
                    amount=0.7,
                ),
                hand_r=dict(
                    at=(-0.13, -0.52, 0.69),
                    fing=(0.10, -0.55, -0.83),
                    palm=(0.35, 0.70, -0.50),
                    elbow=(-0.7, 0.2, 0.3),
                    grip='pinch',
                ),
            )
        ),
        settle=60,
        move=56,
    )
    p.trousers(pants(9, '灰', '麻', '褐'), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(boot(0))
    p.tunic(robe('袍9', ('生麻', '驼', '灰褐', '赭', '浅靛'), 91), hem=0.28, slit=0.80, sweat=0.9)
    belt(p, 6, plaques=7)
    p.futou(black(9), h=0.042, band=(0.030, -0.006), wraps=3, slant=0.009, tails=0.22)
    p.beard('m', dens=0.8, length=0.9)
    p.nape()
    return p.finish()


SQUAT = dict(
    foot_l=dict(ball=(0.17, -0.20), yaw=20, knee=(0.75, -0.3, 1)),
    foot_r=dict(ball=(-0.17, -0.17), yaw=24, knee=(-0.75, -0.3, 1)),
)


def P_10():
    """Young shop assistant, squatting, looking at a pottery jar held in both hands"""
    p = B.Person(
        'P_10',
        dict(age=0.44, muscle=0.55, weight=0.42, height=0.48),
        {'head-round': 0.4, 'nose-scale-vert-decr': 0.3},
        {},
        seed=10,
        skin='ya',
        tint=(0.68, 0.57, 0.49),
        skindirt=0.6,
        brow=6,
    )
    sp = p.seat(
        dict(
            SQUAT,
            pelvis=(0, 0.10, -0.62, 6, 0, 0),
            spine=(24, 2, 3),
            neck=(4, 0, 0),
            head=(8, 0, 0),
            hand_l=dict(
                at=(0.115, -0.42, 0.38),
                fing=(-0.35, -0.85, 0.12),
                palm=(-0.90, 0.05, 0.12),
                elbow=(0.35, 0.1, -1),
                grip='hold',
                amount=0.7,
            ),
            hand_r=dict(
                at=(-0.115, -0.42, 0.36),
                fing=(0.35, -0.85, 0.12),
                palm=(0.90, 0.05, 0.12),
                elbow=(-0.35, 0.1, -1),
                grip='hold',
                amount=0.7,
            ),
        ),
        z=0.085,
    )
    p.act(p.solve(sp), settle=60, move=60)
    p.trousers(pants(10, '灰', '生麻', '褐', '灰褐'), hem=0.115, thigh=0.32, ankle=0.19, ease=0.55)
    p.boots(M.cloth('麻鞋10', pal('生麻', '麻', '褐'), 'hemp', seed=10, trans=0.0, dirt=1.2), top=0.085, kind='麻鞋')
    p.show['shin'] = 0.36
    p.tunic(
        robe('短褐10', ('褐', '灰', '赭', '生麻', '灰褐'), 101, kind='hemp', dirt=1.1),
        opening='cross',
        neck_open=0.20,
        hem=0.62,
        slit=0.90,
        sleeve_len=0.86,
        sleeve=0.0,
        cuff=0.125,
        hem_w=0.32,
        belt_half=0.02,
        neck=(0.076, 0.03, 0.018),
        sweat=0.9,
    )
    p.show.update(chest=0.10, arm=0.30)
    p.crosscollar(robe('领缘10', ('深褐', '生麻', '皂'), 102))
    p.sash(robe('腰带10', ('灰', '褐', '生麻'), 103), theta=-95)
    p.headwrap(robe('头巾10', ('皂', '深褐', '生麻'), 104, crumple=1.2, trans=0.0), theta=90, tails=0.12, bun=0.024)
    p.nape()
    a, _, _ = O.palm_pt(p, 'l')
    b_, _, _ = O.palm_pt(p, 'r')
    c = (a + b_) / 2
    X, Q, uv = O.jar(0.20, np.linalg.norm(a - b_) / 2 + 0.004, seed=10, mouth=0.042)
    X = X @ C.euler(-14, 0, 0).T + c - np.array([0, 0, 0.095])
    O.add(p, '陶罐', (X, Q, uv), O.pottery())
    return p.finish()


def P_11():
    """Idler leaning on a post: back against it, left foot crossed over the right, right hand hooked in his belt"""
    p = B.Person(
        'P_11',
        dict(age=0.66, muscle=0.50, weight=0.55, height=0.58),
        {'head-rectangular': 0.5, 'nose-hump-incr': 0.3, '+cheek-volume-incr': 0.3},
        {'+eye-slit': 0.5, 'mouth-corner-puller': 0.3},
        seed=11,
        skin='ma',
        tint=(0.70, 0.59, 0.50),
        grey=0.12,
        brow=8,
        wr=0.4,
    )
    p.act(
        p.solve(
            dict(
                foot_r=dict(ball=(-0.03, -0.22), yaw=10),
                foot_l=dict(ball=(-0.135, -0.33), yaw=-22, heel=38, knee=(0.6, -1, 0)),
                pelvis=(0.015, 0.045, -0.040, -7, -2, -4),
                spine=(-3, 3, 3),
                neck=(5, 0, 12),
                head=(5, 4, 16),
                hand_r=dict(
                    at=(-0.135, -0.155, 0.075),
                    space='pelvis',
                    fing=(0.62, -0.45, -0.62),
                    palm=(0.25, 0.85, -0.2),
                    elbow=(-1, 0.3, -0.1),
                    grip='hook',
                    amount=0.7,
                ),
                hand_l=dict(
                    at=(0.150, -0.03, -0.475),
                    space='shoulder',
                    fing=(0.02, -0.22, -1),
                    palm=(-1, -0.1, 0),
                    elbow=(0.3, 1, -0.2),
                    grip='rest',
                ),
            )
        ),
        settle=60,
    )
    p.trousers(pants(11, '灰', '麻', '褐'), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(boot(1))
    p.tunic(robe('袍11', ('赭', '灰褐', '灰', '黑褐', '褐'), 111), gather='keep', hem=0.25, slit=0.78, ease=0.38)
    belt(p, 7, plaques=5, tail=0.2)
    p.futou(black(11, (0.024, 0.022, 0.021)), h=0.040, band=(0.027, -0.012), wraps=2, slant=0.014, fit=0.5, tails=0.23)
    p.beard('mg', length=1.1, dens=0.6)
    p.nape()
    X = p.tX
    print(
        '  leaning: rearmost point of the back y=%.3f (shoulder height 1.2–1.4 m)'
        % X[(X[:, 2] > 1.15) & (X[:, 2] < 1.4)][:, 1].max()
    )
    return p.finish()


def P_12():
    """Cloth-shop assistant, standing with three bolts across both arms"""
    p = B.Person(
        'P_12',
        dict(age=0.50, muscle=0.50, weight=0.40, height=0.52),
        {'head-invertedtriangular': 0.4, '+eye-scale-incr': 0.2, 'nose-greek-incr': 0.3},
        {},
        seed=12,
        skin='ya',
        tint=(0.76, 0.65, 0.57),
        brow=6,
        skindirt=0.2,
    )
    p.act(
        p.solve(
            stand(
                foot_l=dict(ball=(0.11, -0.06), yaw=14),
                foot_r=dict(ball=(-0.13, -0.14), yaw=14),
                pelvis=(-0.015, 0.0, -0.016, -3, 1, 3),
                spine=(-5, 0, 3),
                neck=(3, 0, 6),
                head=(3, -3, 10),
                hand_l=dict(
                    at=(0.155, -0.33, -0.215),
                    space='chest',
                    fing=(-0.55, -0.80, 0.22),
                    palm=(-0.10, 0.20, 0.95),
                    elbow=(0.55, 0.5, -1),
                    grip='hold',
                    amount=0.8,
                ),
                hand_r=dict(
                    at=(-0.155, -0.33, -0.215),
                    space='chest',
                    fing=(0.55, -0.80, 0.22),
                    palm=(0.10, 0.20, 0.95),
                    elbow=(-0.55, 0.5, -1),
                    grip='hold',
                    amount=0.8,
                ),
            )
        ),
        settle=55,
    )
    p.trousers(pants(12, '麻', '灰', '生麻'), ease=0.45, thigh=0.30, ankle=0.19)
    p.boots(boot(2))
    p.tunic(
        robe('袍12', ('土黄', '灰', '浅靛', '灰绿', '褐'), 121, dirt=0.8),
        gather='keep',
        hem=0.30,
        slit=0.82,
        ease=0.36,
        dirt=0.9,
    )
    p.sash(robe('腰带12', ('深褐', '旧茜', '靛'), 122), theta=-120, half=0.016)
    p.futou(black(12), h=0.044, band=(0.032, -0.004), wraps=3, slant=0.006, tails=0.24)
    p.nape(n=2200)
    D, q = p.R.fk[-1]
    I = p.b.bi
    w = (q[I['hand_l']] + q[I['hand_r']]) / 2
    e = (q[I['lowerarm_l']] + q[I['lowerarm_r']]) / 2
    u = C.unit(w - e)
    up = np.array([0, 0, 1.0])
    y0 = O.np.array(w) - u * 0.045
    m = [('旧靛', '赭', '灰绿', '土黄'), ('旧茜', '浅黄', '青灰', '驼'), ('麻', '灰绿', '浅靛', '旧茜')]
    R = O.axes([1, 0.05, 0], up)
    for i, (o, r, L) in enumerate(
        (((0.0, 0, 0.072), 0.052, 0.56), ((0.01, 0.098, 0.090), 0.048, 0.53), ((-0.015, 0.045, 0.140), 0.050, 0.58))
    ):
        X, Q, uv = O.bolt(
            y0 + np.array([o[0], o[1], o[2]]) - up * 0.0,
            O.axes([1, 0.06 * (i - 1), 0.02 * (1 - i)], up),
            L,
            r,
            0.66,
            seed=i + 12,
        )
        O.add(
            p,
            f'布匹{i}',
            (X, Q, uv),
            M.cloth(f'布匹{i}', pal(*m[i]), 'silk', dirt=0.25, trans=0.0, crumple=0.8, seed=i + 0.4),
            d=0.05,
        )
        B_ = O.axes([1, 0.06 * (i - 1), 0.02 * (1 - i)], up)
        c_ = y0 + np.array([o[0], o[1], o[2]])
        th = np.linspace(0, 2 * np.pi, 30)
        O.add(
            p,
            f'扎布绳{i}',
            [
                P.tube(
                    c_
                    + np.outer(np.cos(th) * (r * 1.045 + 0.001), B_[:, 0])
                    + np.outer(np.sin(th) * (r * 0.66 * 1.045 + 0.001), B_[:, 2])
                    + B_[:, 1] * (e * L * 0.5 + 0.004 * np.sin(th * 2 + i)[:, None]),
                    0.0022,
                    6,
                    cap=False,
                )
                for e in (-0.52, 0.50)
            ],
            O.rope(),
        )
    return p.finish()


def woman_top(p, n, cols, trim, **k):
    p.tunic(
        robe(f'襦{n}', cols, n * 10 + 3, dirt=0.6, fade=0.8, crumple=1.2),
        sweat=0.4,
        belt=False,
        neck_open=0.20,
        opening='cross',
        hem=0.80,
        slit=None,
        ease=0.26,
        under=0.20,
        neck=(0.075, 0.03, 0.02),
        record=True,
        puff=0.0,
        **k,
    )
    p.crosscollar(robe(f'领缘{n}', trim, n * 10 + 4, kind='silk'), down=False, w=0.032)
    p.show['chest'] = 0.12


def P_13():
    """Young woman, narrow-sleeved short top, high-waisted long skirt, shawl scarf, walking"""
    p = B.Person(
        'P_13',
        dict(gender=0.0, age=0.50, muscle=0.42, weight=0.60, height=0.50, cupsize=0.45),
        {'head-round': 0.45, '+cheek-volume-incr': 0.4, 'mouth-angles-up': 0.5},
        {'+eyebrows-up': 0.3},
        seed=13,
        skin='yf',
        tint=(0.68, 0.575, 0.485),
        brow=5,
        skindirt=0.1,
        flush=0.6,
    )

    def ex(spec, ph):
        spec['hand_r'] = dict(
            at=(-0.11, -0.215, -0.13),
            space='chest',
            fing=(0.78, -0.40, 0.12),
            palm=(0.15, 0.9, -0.25),
            elbow=(-0.7, -0.1, -1),
            grip='hold',
        )

    p.walk(0.10, step=0.40, arms=(0.45, None), stoop=1, extra=ex, spread=0.06, pelvis_z=-0.030, rest=44)
    p.boots(
        M.cloth('履13', pal('旧茜', '靛', '深褐'), 'silk', seed=3, trans=0, dirt=0.8),
        top=0.055,
        upturn=0.022,
        kind='履',
    )
    woman_top(p, 13, ('浅黄', '白麻', '麻', '浅靛', '生麻'), ('旧茜', '靛', '绿'))
    p.skirt(
        robe('裙13', ('旧茜', '灰绿', '赭', '茶褐', '旧靛'), 15, dirt=1.05, fade=0.9, crumple=1.2),
        top=1.215,
        hem=0.03,
        band=robe('裙头13', ('麻', '浅黄', '白麻'), 16, kind='silk'),
        wind=(0, 0.6, 0),
        drag=0.35,
    )
    p.shawl(
        robe('披帛13', ('土黄', '灰绿', '麻', '浅黄'), 17, kind='silk', trans=0.3, dirt=0.3, crumple=0.6),
        w=0.32,
        gather=0.075,
        spread=0.135,
        neckz=0.05,
        ends=(0.33, 0.20),
        wind=(0, 0.4, 0),
    )
    p.hairdo('倭堕', size=1.25)
    return p.finish()


def P_14():
    """Woman in men's dress: round-collar robe, leather belt, black leather boots, foreign hat with rolled brim, walking"""
    p = B.Person(
        'P_14',
        dict(gender=0.0, age=0.46, muscle=0.48, weight=0.46, height=0.56, cupsize=0.35),
        {'head-oval': 0.5, '+cheek-volume-incr': 0.2, 'mouth-angles-up': 0.4},
        {'+eyebrows-up': 0.2},
        seed=14,
        skin='yf',
        tint=(0.78, 0.68, 0.59),
        brow=5,
        skindirt=0.1,
        flush=0.6,
    )
    p.walk(0.56, step=0.54, arms=(0.7, 0.75), stoop=1, spread=0.065, pelvis_z=-0.046)
    p.trousers(pants(14, '麻', '旧茜', '灰'), ease=0.40, thigh=0.28, ankle=0.17)
    p.boots(boot(0), upturn=0.02)
    p.tunic(
        robe('袍14', ('洗茜', '土黄', '洗茜', '麻', '驼'), 141, dirt=0.95, fade=1.0, crumple=1.3),
        gather='keep',
        hem=0.26,
        slit=0.78,
        ease=0.42,
        hem_w=0.34,
        wind=(0, 1.0, 0),
        drag=0.35,
        dirt=1.1,
        sweat=0.5,
    )
    belt(p, 8, plaques=9, tail=0.18)
    p.hat(
        felt('胡帽14', pal('赭', '深褐', '驼', '生麻'), dirt=0.35),
        [
            (0, 0, 0.150, 1),
            (0.26, 0, 0.146, 1),
            (0.52, 0.0, 0.122, 0.9),
            (0.80, 0.002, 0.080, 0.5),
            (0.96, 0.004, 0.034, 0.15),
            (1.0, 0.005, 0.0, 0.05),
            (1.0, 0.012, -0.012, 0.05),
            (1.0, 0.024, 0.006, 0.1),
            (1.0, 0.030, 0.044, 0.2),
            (1.0, 0.026, 0.050, 0.2),
            (1.0, 0.016, 0.016, 0.1),
            (0.96, 0, -0.002, 0),
            (0.7, 0, 0.06, 0.4),
        ],
        band=(0.044, 0.000),
        name='胡帽',
        bend=(0, 0.012),
        wob=0.003,
    )
    p.hairdo('垂髻', thick=0.009, side=0.012, pin=False, strays=300, lay=4000, knot=(0, 0.05, -0.05), low=0.0)
    p.show['neck'] = 0.05
    return p.finish()


def P_16():
    """A child of seven or eight, running, hair tied in two small buns"""
    p = B.Person(
        'P_16',
        dict(gender=1.0, age=0.150, muscle=0.45, weight=0.50, height=0.5),
        {'head-round': 0.5, '+cheek-volume-incr': 0.6},
        {'mouth-open': 0.10, 'mouth-corner-puller': 0.6},
        seed=16,
        skin='ya',
        tint=(0.76, 0.64, 0.55),
        brow=1,
        flush=1.0,
        skindirt=0.5,
        sole=0.009,
    )
    k = p.k
    p.act(
        p.solve(
            dict(
                pelvis=(0, -0.02 * k, -0.045 * k, 12, 3, 8),
                spine=(8, -3, -16),
                neck=(-6, 0, 4),
                head=(-6, 2, 5),
                foot_r=dict(ball=(-0.05 * k, 0.36 * k), heel=62, yaw=4),
                foot_l=dict(ball=(0, 0), free=(18, 0, 4), at=(0.075 * k, -0.23 * k, 0.40 * k), knee=(0.1, -1, 0)),
                hand_r=dict(
                    at=(-0.10 * k, -0.30 * k, -0.10 * k),
                    space='shoulder',
                    fing=(0.35, -0.65, 0.65),
                    palm=(0.9, 0.2, -0.1),
                    elbow=(-0.5, 0.7, -1),
                    grip='grip',
                ),
                hand_l=dict(
                    at=(0.19 * k, 0.23 * k, -0.22 * k),
                    space='shoulder',
                    fing=(0.05, -0.55, -0.80),
                    palm=(-1, 0, 0.1),
                    elbow=(0.5, 1, -0.2),
                    grip='grip',
                ),
            )
        ),
        settle=36,
        move=40,
    )
    p.trousers(pants(16, '麻', '灰', '褐'), hem=0.27, thigh=0.34, ankle=0.27, ease=0.55, tuck=False, h=0.0095)
    p.boots(
        M.cloth('麻鞋16', pal('褐', '赭', '深褐'), 'hemp', seed=16, trans=0.0, dirt=1.2),
        top=0.10,
        kind='麻鞋',
        size=0.005,
        grow=0.005,
    )
    p.show['shin'] = 0.62
    p.trcap = 0.03
    p.tunic(
        robe('短襦16', ('旧茜', '土黄', '灰绿', '赭', '浅靛'), 161, dirt=1.0),
        opening='cross',
        neck_open=0.15,
        hem=0.66,
        slit=0.88,
        cuff=0.115,
        cuff_at=0.90,
        hem_w=0.36,
        ease=0.42 * 1.0,
        h=0.0085,
        neck=(0.085, 0.03, 0.02),
        wind=(0, 2.5, 0),
        drag=0.8,
        belt_half=0.016,
        thick=0.006,
        self_d=0.007,
    )
    p.show.update(chest=0.06, arm=0.24)
    p.crosscollar(robe('领缘16', ('靛', '深褐', '麻'), 162), w=0.030)
    p.sash(robe('腰带16', ('深褐', '旧靛', '生麻'), 163), half=0.013, th=0.009, L=0.18, w=0.036)
    p.hairdo('双鬟', thick=0.005, side=0.003, top=0.004, pin=False, strays=500, knot=(0, 0.0, -0.02))
    return p.finish()


def P_17():
    """Old man with a white beard, walking slowly with a stick, stooped"""
    p = B.Person(
        'P_17',
        dict(age=0.99, muscle=0.32, weight=0.42, height=0.46),
        {
            'head-oval': 0.4,
            'nose-point-down': 0.4,
            'head-age-incr': 0.8,
            **{k: v * 1.3 for k, v in OLD.items() if k != 'head-age-incr'},
        },
        {'+eye-slit': 0.5, '+eyebrows-inner-up': 0.4},
        seed=17,
        skin='oa',
        tint=(0.76, 0.66, 0.58),
        grey=0.97,
        brow=3,
        wr=1.2,
        hairc=(0.30, 0.28, 0.25),
    )
    s = (-0.25, -0.43)

    def ex(spec, ph):
        spec.update(
            hand_r=dict(
                at=(-0.235, -0.375, 0.93),
                fing=(0.42, -0.80, -0.10),
                palm=(0.55, 0.35, -0.72),
                elbow=(-0.6, 0.4, -1),
                grip='grip',
            ),
            head=(-10, 0, -4),
            neck=(8, 0, -2),
        )
        spec['spine'] = (22, -1, spec['spine'][2] * 0.5)

    p.walk(0.60, step=0.34, arms=(0.5, None), stoop=20, extra=ex, spread=0.10, yaw=14, speed_lift=0.75, pelvis_z=-0.050)
    p.trousers(pants(17, '麻', '生麻', '白麻'), hem=0.105, ease=0.45, thigh=0.30, ankle=0.18)
    p.boots(
        M.cloth('布履17', pal('皂', '深褐', '旧靛'), 'linen', seed=17, trans=0.0, dirt=1.0),
        top=0.075,
        upturn=0.018,
        kind='履',
    )
    p.tunic(robe('袍17', ('麻', '浅黄', '灰', '生麻', '灰褐'), 171, fade=1.0), hem=0.17, slit=0.70, ease=0.38)
    p.sash(robe('腰带17', ('褐', '灰', '深褐'), 172), theta=-60, half=0.016)
    p.futou(
        black(17, (0.032, 0.030, 0.028), fade=1.2),
        h=0.034,
        band=(0.030, -0.006),
        wraps=2,
        slant=0.008,
        fit=0.55,
        tails=0.17,
    )
    p.beard('mgj', length=3.3, dens=2.0)
    p.nape()
    q, f, n = O.palm_pt(p, 'r')
    O.stick(p, q - n * 0.004 + np.array([0.004, 0.02, 0.13]), np.array([q[0] - 0.02, q[1] - 0.10, 0.0]), 0.0135, 17)
    return p.finish()


def P_18():
    """Middle-aged woman, kneeling to tend a stall, sorting something in her hands"""
    p = B.Person(
        'P_18',
        dict(gender=0.0, age=0.72, muscle=0.42, weight=0.72, height=0.46, cupsize=0.55),
        {'head-round': 0.3, 'head-square': 0.3, '+eye-bag-incr': 0.5, 'mouth-laugh-lines-in': 0.4},
        SQ,
        seed=18,
        skin='mf',
        tint=(0.74, 0.63, 0.55),
        brow=2,
        flush=0.7,
        skindirt=0.3,
        grey=0.10,
        wr=0.6,
    )
    sp = p.seat(
        dict(
            foot_l=dict(ball=(0, 0), free=(158, 0, -6), at=(0.075, 0.20, 0.052), knee=(0.25, -1, -0.2)),
            foot_r=dict(ball=(0, 0), free=(158, 0, 6), at=(-0.075, 0.20, 0.052), knee=(-0.25, -1, -0.2)),
            pelvis=(0, 0.12, -0.62, 4, 0, 0),
            spine=(12, -1, -6),
            neck=(6, 0, -2),
            head=(6, 0, -6),
            hand_l=dict(
                at=(0.10, -0.36, 0.44),
                fing=(-0.60, -0.70, -0.25),
                palm=(-0.45, 0.30, -0.75),
                elbow=(0.7, 0.2, -0.7),
                grip='pinch',
            ),
            hand_r=dict(
                at=(-0.10, -0.37, 0.42),
                fing=(0.60, -0.70, -0.15),
                palm=(0.10, 0.35, 0.90),
                elbow=(-0.7, 0.2, -0.7),
                grip='hold',
            ),
        ),
        z=0.120,
        names=('pelvis', 'spine'),
    )
    p.act(p.solve(sp), rest=44, settle=70, move=64)
    p.boots(
        M.cloth('履18', pal('深褐', '皂', '旧靛'), 'linen', seed=18, trans=0, dirt=1.0),
        top=0.055,
        upturn=0.012,
        kind='履',
    )
    woman_top(p, 18, ('生麻', '灰', '浅靛', '土黄', '灰绿'), ('深褐', '靛', '旧茜'))
    p.skirt(
        robe('裙18', ('灰褐', '褐', '赭', '灰绿', '青灰'), 185, kind='linen', dirt=1.0),
        top=1.18,
        hem=0.05,
        W0=1.8,
        W1=2.7,
        band=robe('裙头18', ('生麻', '灰', '麻'), 186),
    )
    p.hairdo('椎髻', size=1.15, strays=900)
    a, _, _ = O.palm_pt(p, 'l', d=0.10, n=0.030)
    b_, _, _ = O.palm_pt(p, 'r', d=0.10, n=0.026)
    d_ = np.linalg.norm(a - b_)
    c = (a + b_) / 2
    p.handcloth(
        '缝补的布',
        robe('缝补的布', ('旧茜', '白麻', '赭', '茶褐'), 187, kind='linen', dirt=0.4),
        (0.40, 0.50),
        [((-d_ / 2 - 0.01, 0.06), b_), ((d_ / 2 + 0.01, 0.06), a)],
        (c[0], c[1] - 0.02, c[2]),
        up=0.03,
    )
    return p.finish()


def P_19():
    """Laborer squatting to rest, arms over his knees, face tilted up, listening to someone"""
    p = B.Person(
        'P_19',
        dict(age=0.84, muscle=0.58, weight=0.32, height=0.48),
        {'head-diamond': 0.5, 'nose-volume-incr': 0.3, **OLD},
        {'+eye-slit': 0.55, 'mouth-open': 0.15},
        seed=19,
        skin='oa',
        tint=(0.60, 0.50, 0.42),
        grey=0.45,
        skindirt=0.8,
        brow=3,
    )
    sp = p.seat(
        dict(
            foot_l=dict(ball=(0.16, -0.20), yaw=20, knee=(0.55, -0.2, 1)),
            foot_r=dict(ball=(-0.17, -0.13), yaw=26, knee=(-0.6, -0.2, 1)),
            pelvis=(0, 0.08, -0.62, 4, 0, 4),
            spine=(20, 3, 6),
            neck=(-6, 0, 10),
            head=(-10, 3, 14),
            hand_l=dict(
                at=(0.12, -0.44, 0.46),
                fing=(-0.30, -0.60, -0.70),
                palm=(-0.45, 0.70, -0.45),
                elbow=(1, 0, 0.2),
                grip='rest',
            ),
            hand_r=dict(
                at=(-0.10, -0.42, 0.43),
                fing=(0.35, -0.55, -0.75),
                palm=(0.45, 0.70, -0.40),
                elbow=(-1, 0, 0.2),
                grip='rest',
            ),
        ),
        z=0.080,
    )
    p.act(p.solve(sp), settle=60, move=60)
    p.trousers(pants(19, '褐', '生麻', '灰', '深褐'), hem=0.34, thigh=0.32, ankle=0.25, ease=0.50, tuck=False)
    p.show['foot'] = True
    p.show['shin'] = 0.47
    p.sole = 0.0
    p.tunic(
        robe('短褐19', ('灰', '褐', '生麻', '灰褐', '驼'), 191, kind='hemp', dirt=1.3, fade=1.0),
        opening='cross',
        neck_open=0.26,
        hem=0.64,
        slit=0.90,
        sleeve_len=0.70,
        sleeve=0.0,
        cuff=0.15,
        hem_w=0.32,
        belt_half=0.02,
        neck=(0.078, 0.03, 0.018),
        sweat=1.1,
    )
    p.show.update(chest=0.17, arm=0.42)
    mend(p, 19, [(0.13, -0.24, 0.10, 0.10, -7, 0), (0.05, -0.30, 0.14, 0.12, 5, 1)])
    p.crosscollar(robe('领缘19', ('褐', '青灰', '深褐'), 192))
    p.sash(robe('腰带19', ('生麻', '褐', '灰'), 193), theta=-75)
    p.hairdo('椎髻', pin=False, strays=1100, lay=4000, thick=0.006, side=0.004, size=0.75)
    p.beard('mgj', dens=0.6, length=1.1)
    p.stub = 1.0
    return p.finish()


PEOPLE = dict((k, v) for k, v in sorted(globals().items()) if k.startswith('P_') and callable(v))


# ---------- Run ----------
def one(k):
    look.reset()
    p = PEOPLE[k]()
    os.makedirs(W, exist_ok=True)
    f = f'{W}/{k}.blend'
    bpy.data.libraries.write(f + '.tmp', {p.col}, path_remap='ABSOLUTE', fake_user=True)
    os.replace(f + '.tmp', f)


def merge():
    look.reset()
    tot = {}
    for k in PEOPLE:
        f = f'{W}/{k}.blend'
        if not os.path.exists(f):
            continue
        with bpy.data.libraries.load(f, link=False) as (a, b):
            b.collections = [k]
        bpy.context.scene.collection.children.link(b.collections[0])
    for D in (bpy.data.images, bpy.data.materials):  # Merge same-named ones into one to save GPU memory
        for x in list(D):
            n = x.name
            if len(n) > 4 and n[-4] == '.' and n[-3:].isdigit() and D.get(n[:-4]):
                x.user_remap(D[n[:-4]])
                D.remove(x)
    for m in bpy.data.materials:
        m.use_fake_user = False
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT[:-6] + '.tmp.blend'
    bpy.ops.wm.save_as_mainfile(filepath=tmp, relative_remap=True, compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=tmp, relative_remap=True, compress=True)
    os.replace(tmp, OUT)
    os.path.exists(tmp + '1') and os.remove(tmp + '1')
    for c in sorted(bpy.data.collections, key=lambda c: c.name):
        print(
            c.name,
            sum(sum(len(q.vertices) - 2 for q in o.data.polygons) for o in c.objects if o.type == 'MESH'),
            'triangles',
        )
    bad = [i.filepath for i in bpy.data.images if i.filepath and not i.filepath.startswith('//')]
    print('images with absolute paths', bad, 'saved', OUT, os.path.getsize(OUT) // 1024 // 1024, 'MB')


def main():
    a = [x for x in sys.argv[sys.argv.index('--') + 1 :] if x != '--'] if '--' in sys.argv else []
    if a and a[0] == '_one':
        return one(a[1])
    if a != ['merge']:
        todo = a or list(PEOPLE)
        run = []
        me = os.path.abspath(__file__)
        while todo or run:
            while todo and len(run) < 3:
                k = todo.pop(0)
                run.append((k, subprocess.Popen([os.path.join(ROOT, 'tools/bl.sh'), me, '_one', k])))
            for k, r in list(run):
                if r.poll() is not None:
                    run.remove((k, r))
                    if r.returncode:
                        print('!! failed', k)
            time.sleep(0.3)
    merge()


if __name__ == '__main__':
    main()

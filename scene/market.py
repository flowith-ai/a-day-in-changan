"""Northeast crossroads of the West Market: layout and assembly. The origin is the centre of the northeast crossroads, North Street along Y, East Street along X, streets 16 m wide.
The north market wall is about 344 m from the crossroads and the east wall about 301 m (derived from the 927×1031 m market and the 309/327 m spacing of the grid streets).
"""

import bpy
import numpy as np
import math
import time
import os
import sys
import json
import look
import mats
import arch
import ground as G
import mb as B
import dress
from mb import MB

ROOT = look.ROOT
FRONT = 9.75
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:5.1f}s]', *a, flush=True)


class Lib:
    """Build each house type mesh once and share it, so distant copies cost no extra memory."""

    def __init__(s, M):
        s.M = M
        s.me = {}
        s.info = {}

    def get(s, key, fn):
        if key not in s.me:
            m, i = fn()
            o = m.build(key, s.M)
            s.me[key] = o.data
            s.info[key] = i
            bpy.data.objects.remove(o)
        return s.me[key], s.info[key]

    def put(s, key, fn, x, y, rz=0, z=0, name=None, sc=None):
        me, i = s.get(key, fn)
        o = bpy.data.objects.new(name or key, me)
        o.location = (x, y, z)
        o.rotation_euler[2] = rz
        if sc:
            o.scale = sc
        bpy.context.scene.collection.objects.link(o)
        return o, i


def variants(n=26, seed=100):
    r = np.random.default_rng(seed)
    V = []
    for i in range(n):
        W = float(r.uniform(4.4, 9.2))
        V.append(
            dict(
                sd=seed + i,
                W=W,
                D=float(r.uniform(3.3, 4.2)),
                H=float(r.uniform(2.6, 3.15)),
                bays=2 if W < 5.8 else 3 if W < 8.2 else 4,
                roof=['tube', 'pan', 'pan', 'tube', 'thatch'][int(r.choice(5, p=[0.40, 0.22, 0.20, 0.10, 0.08]))],
                wallm='lime' if r.uniform() < 0.82 else 'earth',
                red=bool(r.uniform() < 0.18),
                plat=float(r.uniform(0.17, 0.28)),
                shelf=True,
            )
        )
    return V


def world(p):  # local -> world
    return p


def build(hero=(-26, 14), far=True, fine=0.02):
    r = np.random.default_rng(42)
    M = G.small_mats(mats.make())
    L = Lib(M)
    V = variants()
    placed = []
    TN = G.tracks(r, 11, G.ROAD, 0)
    TE = G.tracks(r, 7, G.ROAD, 0)
    S = G.soil()
    y0, y1 = hero
    G.patch('街面_近', -13, 13, y0, y1, fine, TN, TE, S, np_=int((y1 - y0) * 620), skirt='WE')
    G.patch('街面_北', -10.4, 10.4, y1 - 0.05, 360, 0.14, TN, TE, S, skirt='WE')
    G.patch('街面_南', -10.4, 10.4, -90, y0 + 0.05, 0.14, TN, TE, S, skirt='WE')
    for a, b, n in ((-620, -12.95, '西'), (12.95, 310, '东')):
        G.patch('街面_' + n, a, b, -10.4, 10.4, 0.2, TN, TE, S, skirt='SN')

    # block paving
    def plate(n, x0, x1, ya, yb, st):
        f = lambda a, b: np.r_[a, np.linspace(a + 0.35, b - 0.35, max(2, round((b - a) / st) + 1)), b]
        X = f(x0, x1)
        Y = f(ya, yb)
        x, y = np.meshgrid(X, Y, indexing='ij')
        h = 0.02 + 0.05 * G.fbm(x * 0.2, y * 0.2, 3, 5)
        h[[0, -1], :] -= 0.3
        h[:, [0, -1]] -= 0.3
        me = bpy.data.meshes.new(n)
        i, j = np.meshgrid(np.arange(len(X) - 1), np.arange(len(Y) - 1), indexing='ij')
        i = i.ravel()
        j = j.ravel()
        k = len(Y)
        me.from_pydata(
            np.stack([x, y, h], -1).reshape(-1, 3).tolist(),
            [],
            np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], 1).tolist(),
        )
        me.materials.append(S)
        o = bpy.data.objects.new(n, me)
        bpy.context.scene.collection.objects.link(o)
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))

    for n, a in dict(
        NW=(-625, -9.55, 9.55, 345), NE=(9.55, 302, 9.55, 345), SW=(-625, -9.55, -95, -9.55), SE=(9.55, 302, -95, -9.55)
    ).items():
        plate('地坪_' + n, *a, 2.5)
    plate('市外', -2600, 2600, 346, 3800, 60)
    log('ground')
    # near-field debris. Ditches, plank bridges and ditch water are in scene/trench.py (earth ditches in the Tianbao era; the seven-slab stone bridge belongs to the late Tang ditch and is left out)
    import moat

    G.CUT = moat.cut
    m = G.litter(TN, TE, -9.2, 9.2, y0, min(y1, 9), 1.0)
    G.CUT = None
    B.seed(9)
    m.build('近景碎屑', M)
    log('litter', m.tris())
    # a row of shops. pos(t) gives the position along the street; fx,fy is the facing
    used = [0]

    def row(t0, t1, place, near=False, alley=0.10):
        t = t0
        while t < t1 - 4.2:
            if near:
                k = used[0] % len(V)
                used[0] += 1
            else:
                k = int(r.integers(len(V)))
            v = V[k]
            W = v['W'] + 0.95
            if t + W > t1 + 0.3:
                c = [i for i, q in enumerate(V) if q['W'] + 0.95 <= t1 - t + 0.3]
                if not c:
                    break
                k = int(r.choice(c))
                v = V[k]
                W = v['W'] + 0.95
            key = f'铺{k:02d}'
            x, y, rz = place(t + W / 2)
            o, i = L.put(key, lambda v=v: arch.shop(**v), x, y, rz)
            placed.append(dict(o=o, info=i, x=x, y=y, rz=rz, near=near))
            t += W - 0.12
            if r.uniform() < alley:
                t += float(r.uniform(1.5, 2.4))

    F = FRONT
    H = math.pi / 2
    row(-52, -9.55, lambda t: (-F, t, H), True, 0)
    row(-52, -9.55, lambda t: (F, t, -H), True, 0.0)
    row(21.6, 120, lambda t: (-F, t, H), True)
    row(9.55, 120, lambda t: (F, t, -H), True)
    row(120, 336, lambda t: (-F, t, H))
    row(120, 336, lambda t: (F, t, -H))
    row(-92, -52, lambda t: (-F, t, H))
    row(-92, -52, lambda t: (F, t, -H))
    row(15, 292, lambda t: (t, F, 0))
    row(15, 292, lambda t: (t, -F, 2 * H))
    row(-600, -21.5, lambda t: (t, F, 0))
    row(-600, -15, lambda t: (t, -F, 2 * H))
    log('street shops', len(placed))
    o, i = L.put('酒楼', arch.tavern, -F - 0.45 - 5.1 - 0.75, F + 0.75, 0)
    placed.append(dict(o=o, info=i, x=o.location[0], y=o.location[1], rz=0, near=True, tavern=True))
    # ordinary small multi-storey buildings in a row behind the shops, to break the skyline
    lou = [
        dict(
            sd=21,
            W=7.2,
            D=5.6,
            nx=2,
            w='wood',
            h1=2.8,
            h2=2.3,
            wallm='earth',
            F={(0, -1, 0): 'open', (0, -1, 1): 'door', (1, 1, 0): 'window'},
            F2={(0, -1, 0): 'window', (0, -1, 1): 'open', (1, 1, 0): 'window', (1, -1, 1): 'window'},
        ),
        dict(
            sd=22,
            W=8.4,
            D=6.2,
            nx=3,
            w='wood',
            h1=2.9,
            h2=2.4,
            F={(0, -1, 1): 'door', (0, -1, 0): 'window', (0, -1, 2): 'window'},
            F2={(0, -1, 0): 'window', (0, -1, 1): 'door', (0, -1, 2): 'window', (1, 1, 0): 'window'},
        ),
    ]
    for k, x, y, rz in (
        (0, -F - 9.2, -31, H),
        (1, F + 8.4, -14.5, -H),
        (1, -F - 9, 52, H),
        (0, F + 8.6, 38, -H),
        (1, F + 8.8, 96, -H),
        (0, -F - 9, 118, H),
        (1, -F - 9, 190, H),
        (0, F + 9, 170, -H),
        (1, 60, F + 9, 0),
        (0, -64, F + 9, 0),
        (1, -150, F + 9, 0),
        (0, 140, F + 9, 0),
    ):
        L.put(f'小楼{k}', lambda k=k: arch.tavern(**lou[k]), x, y, rz)
    # back yards: party walls, thatched sheds; further in, rows of back-to-back shops and narrow lanes
    for sx in (-1, 1):
        for a, b in ((-92, -16), (26 if sx < 0 else 16, 330)):
            y = a + r.uniform(0, 4)
            while y < b:
                k = int(r.integers(5))
                L.put(
                    f'隔墙{k}',
                    lambda k=k: arch.coped_wall(60 + k, 8.5, h=2.1 + k * 0.09, th=0.5, mat=['earth', 'rammed'][k % 2]),
                    sx * (F + 4.4) if sx > 0 else -F - 4.4 - 8.5,
                    y,
                    0,
                )
                if r.uniform() < 0.6:
                    k = int(r.integers(4))
                    L.put(
                        f'草棚{k}',
                        lambda k=k: arch.shed(80 + k, W=3.6 + k * 0.6, D=2.6 + 0.2 * k),
                        sx * (F + 4.4 + r.uniform(3, 6)),
                        y + r.uniform(3, 5),
                        float(r.choice([0, H, 2 * H, -H])),
                    )
                y += r.uniform(8, 15)
    if far:
        for sx in (-1, 1):
            for x in np.arange(F + 17, 606 if sx < 0 else 286, 24.0):
                for a, b in ((-92, -17), (17, 334)):
                    row(a, b, lambda t, x=x: (sx * x, t, -sx * H if False else (H if sx > 0 else -H)), alley=0.16)
                    row(a, b, lambda t, x=x: (sx * (x + 7.2), t, (-H if sx > 0 else H)), alley=0.16)
        # market walls, North Gate, East Gate
        for s, e, yy in ((-626, -14, 346), (14, 303, 346)):
            for x in np.arange(s, e, 12):
                L.put('市墙', lambda: arch.coped_wall(70, 12.05, h=4.4, th=3.2), x, yy)
        L.put('市门', arch.gate, 0, 342)
        for y in np.arange(-95, 346, 12):
            if y not in (-11, 1):
                L.put('市墙', lambda: arch.coped_wall(70, 12.05, h=4.4, th=3.2), 303, y, H)
        L.put('市门', arch.gate, 307.5, 0, H)  # East Gate: the camera enters the market here
        # wards north of the market: patches of roofs, only for the skyline
        for j in range(16):
            for i in range(34):
                k = int(r.integers(len(V)))
                L.put(
                    f'铺{k:02d}',
                    None,
                    -330 + i * 20 + r.uniform(-3, 3),
                    392 + j * 24 + j * j * 1.5 + r.uniform(-3, 3),
                    float(r.choice([0, 2 * H, 0, 2 * H, H])),
                    sc=(1.5, 1.6, 1.25),
                )
    log('all buildings', len(bpy.data.objects))
    return M, L, placed, (TN, TE)


CAMS = dict(
    A=dict(loc=(-1.3, -24.0, 1.70), to=(-4.4, 0, 2.30), lens=30),
    B=dict(loc=(-17, -27, 10.5), to=(1, 3, 1.2), lens=28),
    B2=dict(loc=(-0.5, -13, 10.5), to=(-3.2, 9, 0.8), lens=24),
    Z=dict(loc=(4.3, -23.8, 1.60), to=(11.5, -21.9, 1.62), lens=150),
    C=dict(
        loc=(4.3, -23.8, 1.60), to=(10.5, -19.0, 1.62), lens=30
    ),  # west-facing shopfronts on the east side, lit directly by the afternoon sun
    F=dict(loc=(4.2, 10.6, 1.62), to=(10.4, 14.6, 1.35), lens=30),
    F2=dict(loc=(-20.5, -4.6, 1.62), to=(-24.6, -10.6, 1.4), lens=30),
    F3=dict(loc=(-9.2, 3.6, 1.65), to=(-16.6, 11.0, 1.7), lens=30),
    E=dict(loc=(6.0, 8.0, 1.65), to=(-5, -4.6, 2.4), lens=30),
    E2=dict(loc=(8.9, 6.2, 1.65), to=(-4, -1.5, 2.2), lens=32),
)  # looking southwest from the crossroads, against the light

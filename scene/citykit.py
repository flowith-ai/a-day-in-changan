"""Building types for the whole city: the same real tile and timber components as the sample, several sizes and wear variants per type, saved to city/kit.blend + kit.json.
Each piece's origin is at the center of its footprint, front facing -Y; the json records standard width, depth and eave height, and placement scales to the layout size.
Usage tools/bl.sh scene/citykit.py"""

import bpy
import sys
import os
import json
import math
import time
import numpy as np

sys.path.insert(0, 'scene')
import look
import mats
import arch
import mb as B
from mb import MB, wall, beam, grid

R = look.ROOT
T0 = time.time()
OUT = {}
J = {}


def shift(m, dx, dy, dz=0.0):
    for P in m.P:
        P[0][:] += (dx, dy, dz)
    return m


def reg(kind, n, m, L, D, H):
    k = f'{kind}_{n:02d}'
    OUT[k] = m
    J.setdefault(kind, []).append(dict(n=k, L=L, D=D, H=H, tris=int(m.tris())))


def homes():
    r = np.random.default_rng(77)
    win, dr, wl = 'window', 'door', 'boards'

    def one(kind, i, W, D, H, bays, roof, wm, front, red=False, plat=0.3, yf=0.95):
        m, q = arch.shop(300 + i * 7 + len(OUT) * 3, W, D, H, bays, roof, front, wm, plat, None, red, False, yf)
        reg(kind, i, shift(m, 0, -D / 2), W, D, H + plat)

    F = {3: [win, dr, win], 4: [win, dr, win, win], 5: [win, win, dr, win, win], 2: [win, dr], 1: [dr]}
    for i, (W, b, rf, wm, red) in enumerate(
        [
            (8, 3, 'pan', 'lime', 0),
            (9, 3, 'pan', 'earth', 0),
            (9.6, 3, 'tube', 'lime', 0),
            (10.6, 3, 'pan', 'lime', 0),
            (11.5, 4, 'tube', 'lime', 0),
            (12.5, 5, 'pan', 'lime', 0),
            (14.5, 5, 'tube', 'lime', 1),
            (17, 5, 'tube', 'lime', 1),
        ]
    ):
        one('正房', i, W, 5.8, 2.9, b, rf, wm, F[b], bool(red))
    for i, (W, b, rf, wm) in enumerate(
        [
            (5.2, 2, 'pan', 'lime'),
            (6.2, 2, 'pan', 'earth'),
            (6.8, 2, 'tube', 'lime'),
            (7.7, 3, 'pan', 'lime'),
            (8.6, 3, 'pan', 'lime'),
            (9.6, 3, 'tube', 'lime'),
            (11, 4, 'pan', 'lime'),
        ]
    ):
        one('厢房', i, W, 4.1, 2.6, b, rf, wm, F[b], plat=0.2, yf=0.8)
    for i, (W, b, rf, wm) in enumerate([(5.4, 3, 'pan', 'lime'), (6.8, 3, 'pan', 'lime'), (8, 3, 'tube', 'lime')]):
        one('门屋', i, W, 3.4, 2.65, b, rf, wm, [wl, dr, wl], plat=0.15, yf=0.8)
    for i, (W, b) in enumerate([(6.4, 2), (8.6, 3), (10.4, 3)]):
        one('草屋', i, W, 4.5, 2.7, b, 'thatch', 'earth', F[b], plat=0.15, yf=0.7)


def gallery():
    """Palace gallery: open toward the courtyard with red columns, white wall behind, bay after bay."""
    for i in range(2):
        m, q = arch.shop(700 + i * 5, 10.8, 4.8, 3.1, 3, 'tube', ['open'] * 3, 'lime', 0.35, None, True, False, 0.8)
        reg('廊', i, shift(m, 0, -2.4), 10.8, 4.8, 3.45)


def terrace():
    """Brick platform under a hall: brick facing, red balustrade, two flights of steps in front."""
    for i, (L, D, h) in enumerate(((26, 15, 1.6), (48, 25, 2.8), (74, 40, 3.4))):
        B.seed(130 + i)
        m = MB()
        wall(m, -L / 2, L / 2, -D / 2, D / 2, -0.2, h, 'brick', step=0.7, amp=0.012, edge=0.05)
        st = max(4, int(h / 0.24))
        a = L * 0.16
        e = 0.5
        for sx in (-1, 1):
            for k in range(st):
                wall(
                    m,
                    sx * a - 2.2,
                    sx * a + 2.2,
                    -D / 2 - (st - k) * 0.34,
                    -D / 2 + 0.1,
                    -0.2,
                    h * (k + 1) / st - 0.02,
                    'brick',
                    step=0.9,
                    amp=0.006,
                )
        for x0, x1 in ((-L / 2 + e, -a - 2.3), (-a + 2.3, a - 2.3), (a + 2.3, L / 2 - e)):
            arch.rail(m, (x0, -D / 2 + e, h), (x1, -D / 2 + e, h), 0.85)
        for p, q in (
            ((-L / 2 + e, -D / 2 + e, h), (-L / 2 + e, D / 2 - e, h)),
            ((L / 2 - e, -D / 2 + e, h), (L / 2 - e, D / 2 - e, h)),
            ((-L / 2 + e, D / 2 - e, h), (L / 2 - e, D / 2 - e, h)),
        ):
            arch.rail(m, p, q, 0.85)
        reg('台基', i, m, L, D, h)


def halls():
    def one(kind, i, W, D, h, nx, ny, eave, rise, base=0.0):
        B.seed(500 + i + len(OUT))
        m = MB()
        f = {(0, -1, k): ('door' if abs(k - (nx - 1) / 2) < 1.1 else 'window') for k in range(nx)}
        zt = arch.hall(m, 0, 0, W, D, base, h, nx, ny, fronts=f, eave=eave, rise=rise, gxin=1.6)
        if base:
            wall(m, -W / 2 - 1.6, W / 2 + 1.6, -D / 2 - 1.6, D / 2 + 1.6, -0.2, base, 'brick', step=0.6, amp=0.01)
        reg(kind, i, m, W, D, (h + base) / 0.8 * 0.95)

    one('大殿', 0, 15.5, 7.4, 3.7, 5, 3, 1.9, 0.62, 0.5)
    one('大殿', 1, 21, 9.5, 4.1, 7, 4, 2.1, 0.64, 0.6)
    one('大殿', 2, 27, 11.5, 4.6, 9, 4, 2.3, 0.66, 0.6)
    one('大殿', 3, 40, 16.5, 5.2, 9, 4, 2.5, 0.68, 0.6)
    B.seed(640)
    m = MB()
    f = {(0, -1, k): ('door' if abs(k - 5) < 2.1 else 'window') for k in range(11)}
    z = arch.hall(m, 0, 0, 60, 26, 0.6, 5.6, 11, 5, fronts=f, skirt=True, eave=2.6, rise=0.6)
    arch.hall(m, 0, 0, 51, 17.5, z, 1.9, 9, 4, eave=2.8, rise=0.70, gxin=2.4)
    wall(m, -31.6, 31.6, -14.6, 14.6, -0.2, 0.6, 'brick', step=0.6, amp=0.01)
    reg('大殿', 4, m, 60, 26, 8.4)  # Double eaves
    one('城楼', 0, 13, 6.5, 3.1, 5, 2, 1.5, 0.6)
    one('城楼', 1, 17, 7.4, 3.3, 5, 3, 1.7, 0.62)
    one('城楼', 2, 25, 9.6, 4.0, 7, 3, 2.0, 0.64)
    m, i = arch.tavern(5)
    reg('楼', 0, shift(m, 0, -3.6), 10.2, 7.2, 3.75)
    m, i = arch.tavern(
        8,
        W=8.6,
        D=6.0,
        nx=3,
        w='wood',
        F2={(0, -1, 0): 'window', (0, -1, 1): 'open', (0, -1, 2): 'window', (1, 1, 0): 'window', (1, -1, 0): 'window'},
    )
    reg('楼', 1, shift(m, 0, -3.0), 8.6, 6.0, 3.75)


def tower():
    """Square multi-story brick pagoda: each tier steps in, corbelled eaves, one arched door at the center of each face."""
    B.seed(41)
    m = MB()
    n = 7
    W0 = 25.0
    z = 0.0
    zt = 60.0
    hs = np.array([11, 9.6, 8.8, 8.2, 7.6, 7.1, 6.7])
    hs = hs / hs.sum() * zt
    for i in range(n):
        w = W0 / 2 * (1 - 0.6 * i / (n - 1))
        w1 = w - 0.35
        h = hs[i]
        wall(m, -w, w, -w, w, z, z + h * 0.90, 'brick', step=0.9, amp=0.03, edge=0.08)
        for k in range(5):
            e = w + 0.10 + 0.17 * k
            wall(m, -e, e, -e, e, z + h * 0.88 + k * 0.24, z + h * 0.88 + k * 0.24 + 0.23, 'brick', step=1.6, amp=0.01)
        e = w + 0.95
        q = w * 0.95
        zz = z + h * 0.88 + 1.2
        grid(
            m,
            lambda u, v: np.stack([(u - 0.5) * 2 * (e + (q - e) * v), -(e + (q - e) * v), zz + 0.9 * v], -1),
            30,
            3,
            'tile',
            2 * e,
            1.2,
        )
        for a in (1, 2, 3):
            t = MB()
            grid(
                t,
                lambda u, v: np.stack([(u - 0.5) * 2 * (e + (q - e) * v), -(e + (q - e) * v), zz + 0.9 * v], -1),
                30,
                3,
                'tile',
                2 * e,
                1.2,
            )
            m.merge(t, B.rotz(a * math.pi / 2))
        for a in range(4):  # Engaged columns, architrave, arched door
            t = MB()
            nb = max(3, 9 - i)
            for x in np.linspace(-w + 0.5, w - 0.5, nb + 1):
                wall(t, x - 0.22, x + 0.22, -w - 0.12, -w + 0.1, z, z + h * 0.86, 'brick', step=1.5, amp=0.004)
            dh = min(3.6, h * 0.42)
            dw = 1.05
            ph = np.linspace(0, math.pi, 9)
            V = [(-dw, -w - 0.03, z + 0.6), (dw, -w - 0.03, z + 0.6)] + [
                (dw * math.cos(p), -w - 0.03, z + 0.6 + dh * 0.7 + dw * math.sin(p)) for p in ph
            ]
            t.add(V, [tuple(range(len(V)))], [[(0, 0)] * len(V)], 'dark')
            m.merge(t, B.rotz(a * math.pi / 2))
        z += h
    wall(m, -0.9, 0.9, -0.9, 0.9, z - 0.2, z + 1.6, 'brick', step=0.6, amp=0.02)
    for k, (rr, hh) in enumerate(
        ((1.1, 0.5), (0.8, 0.5), (0.62, 0.4), (0.5, 0.4), (0.4, 0.4), (0.3, 0.4), (0.18, 0.9))
    ):
        B.log(
            m,
            (
                0,
                0,
                z
                + 1.6
                + sum(
                    q[1]
                    for q in ((1.1, 0.5), (0.8, 0.5), (0.62, 0.4), (0.5, 0.4), (0.4, 0.4), (0.3, 0.4), (0.18, 0.9))[:k]
                ),
            ),
            (
                0,
                0,
                z
                + 1.6
                + hh
                + sum(
                    q[1]
                    for q in ((1.1, 0.5), (0.8, 0.5), (0.62, 0.4), (0.5, 0.4), (0.4, 0.4), (0.3, 0.4), (0.18, 0.9))[:k]
                ),
            ),
            rr,
            rr * 0.86,
            'iron',
            16,
            0.3,
        )
    reg('塔', 0, m, 25, 25, 64)


def walls():
    def cop(k, i, sd, L, h, th, mat):
        m, _ = arch.coped_wall(sd, L, h=h, th=th, mat=mat)
        reg(k, i, shift(m, -L / 2, 0), L, th, h)

    cop('墙0', 0, 61, 9, 2.2, 0.45, 'lime')
    cop('墙0', 1, 62, 9, 2.1, 0.45, 'earth')
    cop('墙0', 2, 63, 9, 2.3, 0.45, 'lime')
    cop('墙1', 0, 64, 14, 3.3, 2.0, 'rammed')
    cop('墙1', 1, 65, 14, 3.3, 2.0, 'rammed')
    for i in range(2):
        B.seed(90 + i)
        m = MB()
        L = 24.0
        h = 10.0
        t = 11.0
        wall(m, -L / 2, L / 2, -t / 2, t / 2, -0.3, h, 'rammed', step=0.7, amp=0.10, edge=0.25, topslump=0.12)
        for s in (-1, 1):  # Crenels and parapet
            for x in np.arange(-L / 2 + 0.1, L / 2 - 1.0, 2.4):
                wall(
                    m,
                    x,
                    x + 1.65,
                    s * (t / 2 - 0.35) - 0.28,
                    s * (t / 2 - 0.35) + 0.28,
                    h - 0.15,
                    h + 1.35,
                    'brick',
                    step=0.5,
                    amp=0.012,
                )
            wall(
                m,
                -L / 2,
                L / 2,
                s * (t / 2 - 0.35) - 0.26,
                s * (t / 2 - 0.35) + 0.26,
                h - 0.2,
                h + 0.62,
                'brick',
                step=0.6,
                amp=0.01,
            )
        reg('墙2', i, m, L, t, h)
    for i, (L, D, h, mat) in enumerate(((34, 19, 10.5, 'rammed'), (60, 24, 11, 'brick'), (9.2, 9.4, 6.4, 'rammed'))):
        B.seed(95 + i)
        m = MB()
        wall(m, -L / 2, L / 2, -D / 2, D / 2, -0.3, h, mat, step=0.7, amp=0.06, edge=0.2)
        reg('方台', i, m, L, D, h)


if __name__ == '__main__':
    look.reset()
    M = mats.make()
    homes()
    gallery()
    terrace()
    print('houses %.0fs' % (time.time() - T0))
    halls()
    print('halls %.0fs' % (time.time() - T0))
    tower()
    walls()
    obs = [OUT[q['n']].build(q['n'], M) for v in J.values() for q in v]
    print('built %.0fs' % (time.time() - T0))
    for v in J.values():
        print(v[0]['n'][:-3], [(q['L'], q['tris'] // 1000) for q in v])
    os.makedirs(R + '/city', exist_ok=True)
    json.dump(J, open(R + '/city/kit.json', 'w'), ensure_ascii=False, indent=0)
    bpy.ops.wm.save_as_mainfile(filepath=R + '/city/kit.blend', compress=False)
    print('saved %.0fs' % (time.time() - T0))

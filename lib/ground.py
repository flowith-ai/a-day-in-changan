"""Loess street surface: wheel ruts, hoof and foot prints, grit and straw litter, earth ditches along the sides (shape in moat.py). Evidence: the main streets of the two markets were 16 m wide, ditched on both sides, with hard rutted road soil."""

import numpy as np
import bpy
import mb as B
import mats
from mb import MB

ROAD = 7.0
DITCH = 0.62
WALK = 9.0
CUT = None  # Road half width, old brick ditch width (only used for scattering debris), outer edge of the footway; CUT=ditch carving function, so debris drops into the ditch with it


def perlin(x, y, seed=0):
    g = np.random.default_rng(seed).uniform(0, 2 * np.pi, (256, 256))
    xi = np.floor(x).astype(int)
    yi = np.floor(y).astype(int)
    xf = x - xi
    yf = y - yi
    f = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
    u, v = f(xf), f(yf)

    def d(a, b):
        h = g[(xi + a) % 256, (yi + b) % 256]
        return np.cos(h) * (xf - a) + np.sin(h) * (yf - b)

    return (d(0, 0) * (1 - u) + d(1, 0) * u) * (1 - v) + (d(0, 1) * (1 - u) + d(1, 1) * u) * v


def fbm(x, y, oct=5, seed=0, g=0.5):
    return sum(perlin(x * 2**i, y * 2**i, seed + i) * g**i for i in range(oct))


def tracks(rng, n, half, span):
    """Per rut: centerline start, drift, track width, depth. Tang cart track width is about 1.35 m."""
    return [
        dict(
            c=rng.normal(0, half * 0.42),
            a=rng.uniform(0.4, 1.9),
            k=rng.uniform(0.02, 0.075),
            p=rng.uniform(0, 6.3),
            g=rng.uniform(1.28, 1.42) / 2,
            d=rng.uniform(0.004, 0.017) * (1 if rng.uniform() < 0.75 else 1.9),
            w=rng.uniform(0.030, 0.065),
            s=rng.uniform(-0.04, 0.04),
            q=int(rng.integers(0, 999)),
        )
        for _ in range(n)
    ]


def rut(x, y, T, half):
    h = np.zeros_like(x)
    for t in T:
        c = t['c'] + t['a'] * np.sin(y * t['k'] * 2 + t['p']) + t['s'] * y
        m = np.clip(perlin(y * 0.11, np.full_like(y, t['q'] * 0.37), t['q']) * 2.8 + 0.12, 0, 1)
        for sg in (-1, 1):
            e = x - (c + sg * t['g'] + 0.02 * np.sin(y * 2.3 + t['p']))
            h += (
                t['d']
                * m
                * (-np.exp(-((e / t['w']) ** 2)) + 0.14 * np.exp(-(((np.abs(e) - t['w'] * 2.0) / (t['w'] * 0.8)) ** 2)))
            )
    return h


def height(x, y, TN, TE):
    """Road surface height (without ditches). North-south streets run along y, east-west along x."""
    ax, ay = np.abs(x), np.abs(y)
    ns = np.clip((ROAD + 0.4 - ax) / 0.8, 0, 1)
    ew = np.clip((ROAD + 0.4 - ay) / 0.8, 0, 1)
    road = np.maximum(ns, ew)
    cr = np.where(ax < ay, ax, ay) if False else np.minimum(ax, ay)
    h = 0.10 * (1 - (np.minimum(cr, ROAD) / ROAD) ** 2) * road
    edge = np.clip((cr / ROAD - 0.55) / 0.6, 0, 1)
    loose = np.clip(0.25 + 1.8 * fbm(x * 0.33, y * 0.33, 3, 41) + 0.55 * edge, 0, 1)
    h = (
        h
        + 0.055 * fbm(x * 0.16, y * 0.16, 3, 1)
        + 0.022 * fbm(x * 0.9, y * 0.9, 2, 11)
        + (0.0025 + 0.0085 * loose) * fbm(x * 4, y * 4, 4, 21, 0.66)
    )
    c2 = fbm(x * 9, y * 9, 2, 31)
    h = (
        h + 0.013 * np.clip(c2 - 0.15, 0, 1) * loose**2
    )  # The middle is trodden flat; loose soil only at the edges and in a few patches
    h += rut(x, y, TN, ROAD) * ns + rut(y, x, TE, ROAD) * ew * np.where(ns > 0, 0.45, 1)
    return h


def prints(H, x0, y0, st, rng, n, wfun):
    nx, ny = H.shape
    for _ in range(n):
        cx = rng.uniform(0, nx * st)
        cy = rng.uniform(0, ny * st)
        if rng.uniform() > wfun(x0 + cx, y0 + cy):
            continue
        hoof = rng.uniform() < 0.4
        a = rng.uniform(0, 6.28)
        l, w = (0.055, 0.05) if hoof else (0.12, 0.042)
        r = int(0.17 / st) + 1
        i0, j0 = int(cx / st), int(cy / st)
        i = np.arange(max(0, i0 - r), min(nx, i0 + r))
        j = np.arange(max(0, j0 - r), min(ny, j0 + r))
        I, J = np.meshgrid(i * st - cx, j * st - cy, indexing='ij')
        u = I * np.cos(a) + J * np.sin(a)
        v = -I * np.sin(a) + J * np.cos(a)
        d = np.sqrt((u / l) ** 2 + (v / w) ** 2)
        D = rng.uniform(0.002, 0.011)
        H[np.ix_(i, j)] += D * (
            -np.clip(1.25 - d, 0, 1) ** 0.7 * (d < 1.25) + 0.35 * np.exp(-(((d - 1.4) / 0.22) ** 2))
        )


def patch(name, x0, x1, y0, y1, st, TN, TE, mat, np_=0, seed=0, skirt=None):
    X = np.arange(x0, x1 + st / 2, st)
    Y = np.arange(y0, y1 + st / 2, st)
    x, y = np.meshgrid(X, Y, indexing='ij')
    H = height(x, y, TN, TE)
    ax, ay = np.abs(x), np.abs(y)
    if np_:
        prints(
            H,
            x0,
            y0,
            st,
            np.random.default_rng(seed),
            np_,
            lambda a, b: (1 if min(abs(a), abs(b)) < ROAD + 2 else 0.25)
            * min(1, max(0, (min(a - x0, x1 - a, b - y0, y1 - b) - 0.3) / 3.5)),
        )
    import moat

    H = H - moat.cut(x, y)  # Earth ditches on both sides, turning at the crossroads
    for e in skirt or '':  # Turn the outer edge down so it bites into the block ground with no gap
        k = {'W': np.s_[0, :], 'E': np.s_[-1, :], 'S': np.s_[:, 0], 'N': np.s_[:, -1]}[e]
        w = np.ones(H[k].shape)
        if name == '街面_近':
            w = (np.abs(Y) > 10.2) * 1.0
        H[k] -= 0.22 * w
    me = bpy.data.meshes.new(name)
    nx, ny = x.shape
    V = np.stack([x, y, H], -1).reshape(-1, 3).astype('f')
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    F = np.stack([i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1], 1)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.astype('i').ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', (np.arange(len(F)) * 4).astype('i'))
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.materials.append(mat)
    me.update(calc_edges=True)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o, H


def soil():
    """Trodden loess road: grayish yellow, fairly hard, lanes polished shiny, dust banked at the edges, splashed-water marks in front of shops."""
    t = mats.NT('街面黄土')
    pos = t.obj
    m = t.n('ShaderNodeMapping')
    m.inputs['Rotation'].default_value = (0, 0, 0.6)
    t.l(pos, m.inputs[0])
    r = m.outputs[0]

    def st(sc, det=5, ro=0.6):
        q = t.n('ShaderNodeMapping')
        q.inputs['Scale'].default_value = sc
        t.l(pos, q.inputs[0])
        return t.noise(1.0, det, ro, q.outputs[0])

    x = t.n('ShaderNodeSeparateXYZ')
    t.l(pos, x.inputs[0])
    ax, ay = [t.math('ABSOLUTE', x.outputs[i]) for i in (0, 1)]
    cr = t.math('MINIMUM', ax, ay)
    ns = t.math('LESS_THAN', ax, ay)
    a = t.img('dirt_floor', 'diff', pos, 1 / 2.07)
    b = t.img('gravelly_sand', 'diff', r, 1 / 2.48)
    d = t.img('brown_mud_dry', 'diff', r, 1 / 2.9)
    n1 = t.noise(0.35, 6, 0.62, pos)
    n2 = t.noise(1.7, 8, 0.7, pos)
    n3 = t.noise(0.09, 3, 0.5, pos)
    c = t.mix(t.ramp(n2, 0.38, 0.60), t.hsv(a, 0.530, 0.50, 0.60), t.hsv(b, 0.524, 0.52, 0.86))
    lo = t.math('MULTIPLY', t.ramp(t.math('ADD', n1, t.math('MULTIPLY', t.ramp(cr, 4.5, 7.5), 0.14)), 0.52, 0.70), 0.75)
    c = t.mix(lo, c, t.hsv(d, 0.512, 0.62, 1.45))
    lane = t.mix(
        ns, t.mix(1.0, (1, 1, 1), st((0.10, 1.1, 1.0), 7, 0.68)), t.mix(1.0, (1, 1, 1), st((1.1, 0.10, 1.0), 7, 0.68))
    )
    lane = t.ramp(lane, 0.36, 0.64)
    c = t.mix(1.0, c, t.mix(lane, (0.86, 0.855, 0.85), (1.08, 1.075, 1.065)), 'MULTIPLY')
    c = t.mix(1.0, c, t.mix(t.ramp(n3, 0.3, 0.7), (0.86, 0.855, 0.85), (1.10, 1.10, 1.08)), 'MULTIPLY')
    f = t.noise(14, 6, 0.75, pos)
    w0 = t.math('ADD', t.noise(0.42, 4, 0.55, r), t.math('MULTIPLY', f, 0.10))
    wet = t.ramp(t.math('ADD', w0, t.math('MULTIPLY', t.ramp(cr, 5.5, 8.6), 0.055)), 0.665, 0.70)
    c = t.mix(t.math('MULTIPLY', wet, 0.62), c, (0.098, 0.074, 0.050))  # Splashed water, animal urine
    sp = t.ramp(t.noise(5.5, 3, 0.6, pos), 0.70, 0.735)
    c = t.mix(t.math('MULTIPLY', sp, 0.45), c, (0.11, 0.083, 0.055))  # Scattered water spots and dung stains
    P = t.n('ShaderNodeNewGeometry')
    pt = P.outputs['Pointiness']
    c = t.mix(t.math('MULTIPLY', t.math('SUBTRACT', 1.0, t.ramp(pt, 0.42, 0.5)), 0.6), c, (0.13, 0.098, 0.066))
    c = t.mix(t.math('MULTIPLY', t.ramp(pt, 0.505, 0.57), 0.4), c, (0.40, 0.335, 0.245))
    c = t.mix(1.0, c, (0.86, 0.845, 0.82), 'MULTIPLY')  # Trodden loess is a shade darker than beach sand
    deep = t.math('SUBTRACT', 1.0, t.ramp(x.outputs[2], -0.5, -0.1))
    c = t.mix(t.math('MULTIPLY', deep, 0.8), c, (0.06, 0.05, 0.035))
    h = t.math(
        'ADD',
        t.math('MULTIPLY', t.img('dirt_floor', 'disp', pos, 1 / 2.07), 0.35),
        t.math(
            'ADD',
            t.math('MULTIPLY', t.img('gravelly_sand', 'disp', r, 1 / 2.48), 0.35),
            t.math(
                'ADD',
                t.math('MULTIPLY', t.math('MULTIPLY', t.img('brown_mud_dry', 'disp', r, 1 / 2.9), lo), 1.1),
                t.math('MULTIPLY', t.noise(60, 6, 0.75, pos), 0.16),
            ),
        ),
    )
    ro = t.math('SUBTRACT', 0.95, t.math('ADD', t.math('MULTIPLY', wet, 0.07), t.math('MULTIPLY', lane, 0.10)))
    return t.fin(c, ro, t.bump(h, 0.85, 0.022))


def rock(sd):
    r = np.random.default_rng(sd)
    bm = MB()
    t = (1 + 5**0.5) / 2
    V = np.array(
        [
            (-1, t, 0),
            (1, t, 0),
            (-1, -t, 0),
            (1, -t, 0),
            (0, -1, t),
            (0, 1, t),
            (0, -1, -t),
            (0, 1, -t),
            (t, 0, -1),
            (t, 0, 1),
            (-t, 0, -1),
            (-t, 0, 1),
        ],
        float,
    )
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V *= r.uniform(0.72, 1.15, (12, 1)) * np.array([1, 0.8, 0.55])
    F = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    bm.add(V, F, [[(V[q][0], V[q][1]) for q in f] for f in F], 'pebble', 0.5, True)
    return bm


def litter(TN, TE, x0, x1, y0, y1, dens=1.0, seed=3):
    """Grit, clods, straw bits. Plenty along walls and ditches, little in the middle of the road."""
    r = np.random.default_rng(seed)
    A = (x1 - x0) * (y1 - y0)
    m = MB()
    B.seed(seed)

    def pts(n, edge):
        x = r.uniform(x0, x1, n)
        y = r.uniform(y0, y1, n)
        c = np.minimum(np.abs(x), np.abs(y))
        p = np.clip(0.25 + edge * (c / ROAD) ** 3 + 1.6 * np.clip(fbm(x * 0.5, y * 0.5, 3, 77), 0, 1), 0, 1.4) / 1.4
        k = (
            (r.uniform(size=n) < p)
            & ((np.abs(c - (ROAD + DITCH / 2)) > DITCH / 2 + 0.12) | (CUT is not None))
            & (c < WALK + 0.2)
        )
        x = x[k]
        y = y[k]
        return x, y, height(x, y, TN, TE) - (CUT(x, y) if CUT else 0)

    def M(x, y, z, sx, sy, sz, tilt):
        n = len(x)
        a = r.uniform(0, 6.28, n)
        t = r.normal(0, tilt, n)
        X = np.stack([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), np.sin(t)], 1)
        Y = np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
        return B.mat4(X * sx[:, None], Y * sy[:, None], np.cross(X, Y) * sz[:, None], np.stack([x, y, z], 1))

    for k in range(4):
        x, y, z = pts(int(A * 60 * dens), 0.5)
        s = 0.0035 + 0.012 * r.uniform(size=len(x)) ** 4 + (r.uniform(size=len(x)) < 0.006) * 0.022
        m.inst(rock(k), M(x, y, z + s * 0.15, s, s, s, 0.3), var=r.uniform(0, 1, len(x)))
    bl = MB()
    bl.add(
        [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0.12), (-0.5, 0.5, 0.12), (-0.5, 1.2, 0), (0.5, 1.2, 0)],
        [(0, 1, 2, 3), (3, 2, 5, 4)],
        [[(0, 0)] * 4] * 2,
        'straw',
    )
    x, y, z = pts(int(A * 330 * dens), 1.0)
    n = len(x)
    m.inst(
        bl,
        M(x, y, z + 0.004, r.uniform(0.0014, 0.0034, n), r.uniform(0.012, 0.075, n), np.full(n, 0.03), 0.12),
        var=r.uniform(0, 1, n),
    )
    return m


def small_mats(M):
    t = mats.NT('碎石')
    M['pebble'] = t.fin(
        t.mix(t.var, (0.17, 0.135, 0.10), (0.44, 0.38, 0.30)), 0.95, t.bump(t.noise(200, 3, 0.6, t.obj), 0.4, 0.002)
    )
    t = mats.NT('草屑')
    M['straw'] = t.fin(t.mix(t.var, (0.20, 0.145, 0.08), (0.56, 0.45, 0.27)), 0.8)
    return M


def ditch(m, x, y0, y1, axis='y'):
    """Brick-lined street drain: both walls laid in stretchers, one course along the lip."""
    from arch import brickrow, R

    for s, o in ((x, 1), (x + DITCH, -1)):
        a, b = ((s, y0), (s, y1)) if axis == 'y' else ((y0, s), (y1, s))
        out = (o, 0, 0) if axis == 'y' else (0, o, 0)
        brickrow(m, (*a, 0), (*b, 0), -0.60, 9, out)


def slab_bridge(m, x, y, w, axis='y', wood=True):
    """Plank or stone slab across the ditch."""
    from arch import R

    n = max(2, int(w / 0.26))
    for i in range(n):
        c = y - w / 2 + (i + 0.5) * w / n
        a, b = (
            ((x - 0.32 + R(-0.05, 0.05), c), (x + DITCH + 0.32 + R(-0.05, 0.05), c))
            if axis == 'y'
            else ((c, x - 0.32 + R(-0.05, 0.05)), (c, x + DITCH + 0.32 + R(-0.05, 0.05)))
        )
        B.beam(
            m,
            (*a, 0.055 + R(0, 0.012)),
            (*b, 0.055 + R(0, 0.012)),
            w / n - 0.012,
            0.065 if wood else 0.12,
            'plank' if wood else 'stone',
            ch=0.01,
            seg=0.5,
            warp=0.006,
            endmat='woodend' if wood else 'stone',
        )

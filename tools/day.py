"""A day in Chang'an: the grade for the whole film. Three source segments (dawn, day, dusk), each with its own sky photo; both sides are rendered at the joins and cross-dissolved linearly; other parameters vary continuously with time.
Usage: .venv/bin/python tools/day.py outdir dawn_tag day_tag dusk_tag [key=value overrides for the whole film]    see KEY and SEG for the timetable
"""

import sys
import os
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade as G
import camera as C
from multiprocessing import Pool

R = G.R
FPS = 30
SEG = [
    dict(sky='qwantani_sunrise_puresky', skyaz=94.0),
    dict(sky='kloofendal_38d_partly_cloudy_puresky', skyaz=246.0),
    dict(sky='kloppenheim_06_puresky', skyaz=266.0),
]
OPEN, CLOSE, LAST = (
    112,
    4030,
    4158,
)  # frame numbers where the opening lights up from rubbing into city and the ending darkens back to rubbing
CUT = [(19.0, 21.5), (117.5, 120.0)]  # start and end seconds of the dissolves
DAWN = dict(
    knee=0.38,
    shadow=0.25,
    local=0.15,
    leaf=0.6,
    hill=1.0,
    noise=0.007,
    far=38000.0,
    haze=0.45,
    skyk=0.85,
    sunk=2.1,
    toe=1.5,
    ev=0.42,
    mist=0.005,
    misth=13.0,
    mistk=0.85,
    mistfar=17000.0,
    mistn=0.75,
    wb=(0.91, 1.0, 1.16),
    hi=1.55,
)
HIGH = dict(
    DAWN,
    knee=3.0,
    local=0.20,
    leaf=1.0,
    noise=0.010,
    far=60000.0,
    haze=0.48,
    skyk=0.95,
    sunk=1.45,
    toe=1.38,
    ev=-0.58,
    mist=0.0,
    wb=(0.96, 1.0, 1.05),
    hi=1.5,
)
STREET = dict(
    HIGH, local=0.30, leaf=1.0, noise=0.012, haze=1.0, skyk=1.3, sunk=1.1, toe=1.22, ev=0.08, wb=(0.97, 1.0, 1.03)
)
DUSK = dict(
    DAWN,
    far=46000.0,
    haze=0.5,
    skyk=0.6,
    sunk=2.6,
    toe=1.38,
    ev=0.72,
    mist=0.0006,
    misth=50.0,
    mistk=1.0,
    mistfar=34000.0,
    mistn=0.7,
    wb=C.P['wb'],
)
KEY = [
    (0, DAWN),
    (14, DAWN),
    (20, dict(DAWN, knee=0.5, sunk=1.75, skyk=0.98, ev=0.18, mist=0.0032, toe=1.43, leaf=0.85, wb=(0.925, 1.0, 1.12))),
    (29, dict(HIGH, mist=0.0004)),
    (33, HIGH),
    (50, HIGH),
    (57, STREET),
    (109.5, STREET),
    (
        117.5,
        dict(
            HIGH, knee=0.7, ev=0.3, sunk=1.6, skyk=0.95, mist=0.0002, misth=50.0, mistfar=34000.0, wb=(0.957, 1.0, 1.06)
        ),
    ),
    (126.5, DUSK),
    (200, DUSK),
]


def par(t):
    k = max(i for i, (a, _) in enumerate(KEY) if a <= t)
    (a, p), (b, n) = KEY[k], KEY[min(k + 1, len(KEY) - 1)]
    w = 0 if b <= a else (t - a) / (b - a)
    w = w * w * (3 - 2 * w)
    f = lambda x, y: tuple(f(i, j) for i, j in zip(x, y)) if isinstance(x, tuple) else x * (1 - w) + y * w
    return {q: f(p[q], n[q]) for q in p}


def parts(f, tags):
    """Which segments are blended into this frame: [(segment, weight)]"""
    t = f / FPS
    w = [1.0, 0.0, 0.0]
    for i, (a, b) in enumerate(CUT):
        x = float(np.clip((t - a) / (b - a), 0, 1))
        x = x * x * (3 - 2 * x)
        w[i + 1] = w[i] * x if i == 0 else (w[1] if True else 0) * x
        w[i] = w[i] * (1 - x)
    h = [(i, x, f'{R}/out/{tags[i]}/{f:05d}.npz') for i, x in enumerate(w) if x > 0]
    h = [q for q in h if os.path.exists(q[2])]
    s = sum(q[1] for q in h)
    return [(i, x / s, p) for i, x, p in h] if h else []


def make(f, tags, over):
    o = 0
    p = {**par(f / FPS), **over}
    for i, w, n in parts(f, tags):
        d = G.load(n)
        q = {
            **G.LOOK,
            **{k: v for k, v in p.items() if k in G.LOOK},
            **SEG[i],
            'az': float(d['az']) if 'az' in d else SEG[i]['skyaz'],
            'el': float(d['el']) if 'el' in d else 34.0,
        }
        o = o + w * G.merge(d, q)
    return o, {k: v for k, v in p.items() if k not in G.LOOK}


_C = {}


def lin(f, tags, over):
    """This frame's linear image with its camera and depth; neighbouring frames stay in memory, so borrowing between them needs no recompute"""
    k = (f, tags if isinstance(tags, str) else tuple(tags))
    if k not in _C:
        h = parts(f, tags)
        if not h:
            _C[k] = None
        else:
            x, cam = make(f, tags, over)
            _C[k] = (x, cam, G.load(max(h, key=lambda q: q[1])[2]))
        for q in [q for q in _C if abs(q[0] - f) > 2]:
            del _C[q]
    return _C[k]


def steady(f, tags, over):
    """Sub-pixel things such as fine tiles, treetops and railings are sampled differently each frame and flicker. Reproject the previous and next frames onto this one using camera and depth and average where they match; where they do not (moving people, newly revealed areas), clamp to the range of the surrounding nine pixels."""
    import cv2

    cv2.setNumThreads(1)
    x, cam, d = lin(f, tags, over)
    h, w, _ = x.shape
    p, u = d['p'].astype(float), d['u'] / np.linalg.norm(d['u'])
    L = float(d['lens'])
    D = G.rays(p, u, L, h, w)
    al = d['alpha'].astype('f4')
    z = np.minimum(d['depth'], 9e4)
    s = z / np.maximum(D @ u.astype('f4'), 1e-3)
    X = D * s[..., None]
    lo, hi = cv2.erode(x, np.ones((3, 3), 'u1')), cv2.dilate(x, np.ones((3, 3), 'u1'))
    a = x.copy()
    W = np.ones((h, w, 1), 'f4')
    for g in (f - 1, f + 1):
        n = lin(g, tags, over)
        if n is None:
            continue
        y, _, e = n
        q = X + (p - e['p']).astype('f4')
        v = e['u'] / np.linalg.norm(e['u'])
        r = np.cross(v, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        t = np.cross(r, v)
        zz = q @ v.astype('f4')
        k = float(e['lens']) / 36 * w
        px = (q @ r.astype('f4')) / zz * k + w / 2 - 0.5
        py = h / 2 - 0.5 - (q @ t.astype('f4')) / zz * k
        b = cv2.remap(y, px.astype('f4'), py.astype('f4'), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        ze = cv2.remap(np.minimum(e['depth'], 9e4), px.astype('f4'), py.astype('f4'), cv2.INTER_NEAREST)
        ok = (
            (px > 1) & (py > 1) & (px < w - 2) & (py < h - 2) & (np.abs(ze / np.maximum(zz, 1e-2) - 1) < 0.06)
        ).astype('f4')[..., None] * 0.6
        a += ok * np.clip(b, lo, hi)
        W += ok
    return a / W, cam, d


def m(a):
    return G.meter(make(*a)[0])


def g(a):
    from PIL import Image

    f, tags, over, e, out = a
    x, cam, d = steady(f, tags, over)
    e_ = float(np.exp(e))
    if f < OPEN or f >= CLOSE:
        import importlib

        H = importlib.import_module('ends')
        x = (
            H.mix(x, d, e_, {**cam}, (f + 6) / (OPEN + 6), 1)
            if f < OPEN
            else H.mix(x, d, e_, {**cam}, (f - CLOSE) / (LAST - CLOSE), -1)
        )
    Image.fromarray(C.develop(x, **{**cam, 'g': float(np.exp(e)), 'seed': f})).save(out, quality=92, subsampling=2)


if __name__ == '__main__':
    out, tags = sys.argv[1], sys.argv[2:5]
    o, cam = G.opts(sys.argv[5:])
    over = {**{k: v for k, v in o.items() if any(a.startswith(k + '=') for a in sys.argv[5:])}, **cam}
    F = sorted(
        {int(os.path.basename(x)[:5]) for t in tags for x in glob.glob(f'{R}/out/{t}/[0-9]*.npz') if 'part' not in x}
    )
    F = [f for f in F if parts(f, tags)]
    os.makedirs(out, exist_ok=True)
    lg = f'{out}/exposure.npz'
    old = dict(zip(*np.load(lg).values())) if os.path.exists(lg) and not over else {}
    with Pool(int(os.environ.get('NP', 10))) as P:
        N = [f for f in F if f not in old]
        old.update(zip(N, P.map(m, [(f, tags, over) for f in N], chunksize=4)))
        L = np.array([old[f] for f in F])
        np.savez(lg, np.array(F), L)
        st = np.median(np.diff(F)) if len(F) > 1 else 1
        E = G.adapt(L, {**G.LOOK, 'fps': float(FPS), 'step': float(st)}) if len(F) > 8 and st <= 8 else L
        P.map(g, [(f, tags, over, e, f'{out}/{f:05d}.jpg') for f, e in zip(F, E)], chunksize=24)
    print(len(F), 'images', {f: round(float(np.exp(x)), 3) for f, x in list(zip(F, L))[:: max(1, len(F) // 12)]})

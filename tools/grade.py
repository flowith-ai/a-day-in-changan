"""Composite the three passes from scene/film.py (sun, skylight, air) into a photo. Change light, haze or exposure here without re-rendering.
Usage: python tools/grade.py tag outdir [key=value ...]      see LOOK for keys; el/az = sun elevation and azimuth, sky = sky photo name
"""

import sys
import os
import glob
import json
import numpy as np

np.seterr(all='ignore')
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as g1, map_coordinates as mc, gaussian_filter as gf

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + '/tools')
import camera as C

W = C.W
LOOK = dict(
    el=34.0,
    az=246.0,
    sky='kloofendal_38d_partly_cloudy_puresky',
    sunk=1.0,
    skyk=1.0,
    dust=1.0,
    blue=1.0,
    smoke=1.0,
    skyview=0.80,
    warm=(1.0, 0.94, 0.86),
    fast=(0.22, 0.45),
    slow=(1.5, 1.7),
    lag=1,
    fps=24.0,
    step=1,
    leaf=0.0,
    hill=0.0,
    haze=1.0,
    far=0.0,
    mist=0.0,
    misth=28.0,
    mistk=1.0,
    mistfar=17000.0,
    mistn=0.75,
    skyaz=None,
    knee=0.0,
)
TAU = (
    np.array([0.046 + 0.010, 0.108 + 0.028, 0.265 + 0.001]) + 0.12
)  # zenith optical depth: air molecules + ozone + Guanzhong dust


def mass(e):
    return 1 / (np.sin(np.radians(e)) + 0.50572 * (e + 6.07995) ** -1.6364)


def suncol(e, warm):
    return np.array(warm) * np.exp(-TAU * (mass(e) - mass(34.0)))


def skylev(e):
    return float(np.interp(e, [0, 4, 8, 15, 34, 60], [0.13, 0.22, 0.35, 0.60, 1.0, 1.35]))


_S = {}


def sky(name):
    if name not in _S:
        d = np.load(f'{R}/data/sky/{name}.npz')
        a = d['sky'].astype('f4')
        h, w, _ = a.shape
        e = 90 - (np.arange(h) + 0.5) / h * 180
        b = a[(e > 0.6) & (e < 5.0)].mean(0)
        ring = np.stack([g1(b[:, k], w * 28 / 360, mode='wrap') for k in range(3)], -1)
        up = a[(e > 22) & (e < 60)].mean((0, 1))
        _S[name] = (a, ring, up, float(d['az']), d['E'])
    return _S[name]


def look_sky(D, name, az, cam):
    """D: unit direction. Returns the colour of the sky and horizon dust seen in that direction."""
    a, ring, up, az0, E = sky(name)
    h, w, _ = a.shape
    r = np.arctan2(D[..., 0], D[..., 1]) - np.radians(az - az0)
    x, y = np.sin(r), np.cos(r)
    u = (np.arctan2(y, -x) / (2 * np.pi) + 0.5) * w - 0.5
    el = np.degrees(np.arcsin(np.clip(D[..., 2], -1, 1)))
    v = (90 - np.maximum(el, 0.3)) / 180 * h - 0.5
    q = np.stack([mc(a[..., k], [v, u], order=1, mode='grid-wrap') for k in range(3)], -1)
    ha = np.stack([mc(ring[:, k], [u], order=1, mode='grid-wrap') for k in range(3)], -1)
    f = np.interp(np.sin(np.radians(np.maximum(el, 0))), [0, 0.14, 0.32, 0.62], [0.93, 0.42, 0.16, 0.05])[..., None]
    return q * (1 - f) * cam + ha * f, ha, up


def load(f):
    d = dict(np.load(f))
    if 'sun' not in d:
        import OpenEXR

        c = OpenEXR.File(f[:-4] + '.exr', separate_channels=True).channels()
        for k in ('sun', 'sky', 'air'):
            d[k] = np.stack([c[f'{k}.{x}'].pixels for x in 'RGB'], -1)
        d['alpha'], d['depth'] = c['alpha.A'].pixels, c['depth.V'].pixels
    d['depth'] = fill(d['depth'].astype('f4'), d['alpha'])
    return d


def fill(z, al):
    """Depth uses a single ray per pixel: on blurred foliage edges half the pixels happen to see sky, get treated as fog at the horizon and turn into white dots. Compute these pixels with the depth of the surrounding leaves."""
    ok = np.isfinite(z) & (z < 5.99e4)
    bad = ~ok & (np.asarray(al) > 0.015)
    if not bad.any():
        return z
    l = np.where(ok, np.log(np.maximum(np.where(ok, z, 1.0), 0.1)), 0).astype('f4')
    o = z.copy()
    for r in (1.5, 4, 12):
        w = gf(ok.astype('f4'), r)
        m = bad & (w > 0.02)
        o[m] = np.exp(gf(l, r)[m] / w[m])
        bad &= ~m
    return o


def rays(p, u, lens, h, w):
    u = u / np.linalg.norm(u)
    r = np.cross(u, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    t = np.cross(r, u)
    f = lens / 36 * w
    x = (np.arange(w) + 0.5 - w / 2) / f
    y = (h / 2 - np.arange(h) - 0.5) / f
    D = u + x[None, :, None] * r + y[:, None, None] * t
    return (D / np.linalg.norm(D, axis=-1, keepdims=True)).astype('f4')


_N = {}


def patch(x, y, foot):
    """Fog density: blobs at four scales, slightly stretched east–west, mean 1."""
    if not _N:
        r = np.random.default_rng(7)
        n = 2048
        f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n) * 0.62, indexing='ij')) * n
        f[0, 0] = 1
        t = np.fft.irfft2(np.fft.rfft2(r.normal(size=(n, n))) * np.where(f < 4, 0, f**-1.55))
        t /= t.std()
        _N['t'] = (np.clip(t + 0.15, 0, None) ** 1.6).astype('f4')
        _N['t'] /= _N['t'].mean()  # fractal noise, no fog below the threshold, which gives clumps and gaps
        _N['m'] = [_N['t']] + [gf(_N['t'], s, mode='wrap') for s in (2, 6, 18, 54)]
    l = np.clip(np.interp(np.log2(np.maximum(foot, 1e-3) / 12.0), [0, 1, 2.6, 4.2, 5.8], [0, 1, 2, 3, 4]), 0, 3.999)
    o = np.zeros(x.shape, 'f4')
    c = [
        (y / 12.0) % 2048,
        (x / 12.0) % 2048,
    ]  # the farther away, the more ground a pixel covers: use a blurrier level so fog edges do not alias
    for i, m in enumerate(_N['m']):
        o += mc(m, c, order=1, mode='grid-wrap') * np.clip(1 - np.abs(l - i), 0, 1)
    return o


def mist(o, d, D, q, sc, am):
    """Ground-hugging morning mist and evening smoke: density falls off exponentially with height, brighter looking into the sun. Computed from depth only, no re-render."""
    u = d['u'] / np.linalg.norm(d['u'])
    s = d['depth'].astype('f4') / np.maximum(D @ u.astype('f4'), 1e-3)
    z0 = float(d['p'][2])
    z = np.maximum(z0 + D[..., 2] * s, 0)
    h = q['misth']
    dz = np.where(np.abs(D[..., 2]) < 1e-3, -1e-3, D[..., 2])
    I = h * np.abs(np.exp(-z / h) - np.exp(-z0 / h)) / np.abs(dz)
    n = patch(
        d['p'][0] + D[..., 0] * s,
        d['p'][1] + D[..., 1] * s,
        s * 36 / float(d['lens']) / s.shape[1] / np.maximum(np.abs(D[..., 2]), 0.02) * 0.7,
    )
    t = q['mist'] * np.minimum(I, 2500.0) * ((1 - q['mistn']) + q['mistn'] * n)
    a, e = np.radians(q['az']), np.radians(q['el'])
    c = D @ np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], 'f4')
    g = 0.55
    ph = (1 - g * g) / (1 + g * g - 2 * g * c) ** 1.5
    f = (1 - np.exp(-t))[..., None]
    k = np.exp(-((s / q['mistfar']) ** 2))[..., None]
    return o * (1 - f) + f * (
        (sc * np.sin(e) ** 0.5 * 0.42 * ph[..., None] + am * 0.75) * q['mistk'] * k + am * (1 - k)
    )  # distant fog matches the horizon colour, never brighter than the sky


def merge(d, q):
    """Three passes → one linear image."""
    S, K, A, al = [d[k].astype('f4') for k in ('sun', 'sky', 'air', 'alpha')]
    h, w, _ = S.shape
    D = rays(d['p'], d['u'], float(d['lens']), h, w)
    a, ring, up, az0, E = sky(q['sky'])
    lev = skylev(q['el']) * q['skyk']
    V, ha, _ = look_sky(D, q['sky'], q['az'] if q['skyaz'] is None else q['skyaz'], q['skyview'])
    tint = (
        E
        * np.array([0.91, 1.0, 1.11])
        / sky(LOOK['sky'])[4]
        / (d['baked'] if 'baked' in d else np.array([0.91, 1.0, 1.11]))
    )
    if q['hill']:  # the Zhongnan Mountains are forested, not bare: turn distant ground above the plain blue-green
        s = d['depth'].astype('f4') / np.maximum(D @ (d['u'] / np.linalg.norm(d['u'])).astype('f4'), 1e-3)
        z = d['p'][2] + D[..., 2] * s
        w = (np.clip((s - 13000) / 4000, 0, 1) * np.clip((z - 60) / 260, 0, 1) * q['hill'])[..., None]
        k = 1 - w * np.array([0.60, 0.42, 0.52], 'f4')
        S = S * k
        K = K * k
    if q['far']:  # ground 30 km away dissolves into the horizon, no hard edge
        s = d['depth'].astype('f4') / np.maximum(D @ (d['u'] / np.linalg.norm(d['u'])).astype('f4'), 1e-3)
        k = np.exp(-((s / q['far']) ** 3))
        f0 = np.clip(A[..., 0] + A[..., 1], 0, 0.9999)
        S = S * k[..., None]
        K = K * k[..., None]
        add = np.maximum(al - f0, 0) * (1 - k)
        A = A.copy()
        A[..., 0] += add
    if (
        q['haze'] != 1.0
    ):  # thin or thicken the air as a whole: scale optical depth and give back the surface light it was blocking
        m = q['haze']
        f0 = np.clip((A[..., 0] + A[..., 1]) / np.maximum(al, 1e-3), 0, 0.995)
        f1 = 1 - (1 - f0) ** m
        k = np.minimum((1 - f0) ** (m - 1), 40.0)[..., None]
        S = S * k
        K = K * k
        A = A.copy()
        A[..., :2] *= (f1 / np.maximum(f0, 1e-5))[
            ..., None
        ]  # unpremultiply semi-transparent edge pixels first, otherwise ridgelines get an outline
    f = np.clip(A[..., 0] + A[..., 1], 0, 0.9999)
    t = -np.log(1 - f)
    tb = t * A[..., 1] / np.maximum(f, 1e-5)
    ext = np.exp(
        -tb[..., None] * (np.array([0.43, 1.0, 2.44], 'f4') - 1)
    )  # clear air scatters more blue, less red: distant things turn warmer and darker, the air bluer
    if q[
        'knee'
    ]:  # white walls facing a low sun are six or seven times brighter than the ground and look like rows of white capsules from afar: compress the excess above this level by more than half
        y = (S @ W)[..., None]
        S = S * np.where(y > q['knee'], (q['knee'] + (y - q['knee']) * 0.15) / np.maximum(y, 1e-6), 1.0)
    if q['leaf']:  # September locust and elm: leaves darker than the source, toward olive
        c = S + K
        w = (
            np.clip((c[..., 1] - np.maximum(c[..., 0], c[..., 2])) / np.maximum(c[..., 1], 1e-4) * 5, 0, 1)[..., None]
            * q['leaf']
        )
        k = 1 - w * np.array([0.10, 0.24, 0.34], 'f4')
        S = S * k
        K = K * k
    surf = S * suncol(q['el'], q['warm']) * q['sunk'] + K * tint * lev
    dustc = ha * lev * q['dust']
    bl = (up * np.array([0.80, 1.0, 1.30])) * lev * q['blue']
    o = (
        surf * ext
        + A[..., :1] * dustc
        + A[..., 1:2] * ((0.55 * bl + 0.45 * dustc) * (1 - f[..., None] ** 1.5) + dustc * f[..., None] ** 1.5)
        + A[..., 2:3] * (0.55 * dustc + 0.45 * (suncol(q['el'], q['warm']) * q['sunk'] * 1.2 + lev)) * q['smoke']
        + np.clip(1 - al, 0, 1)[..., None] * V * lev
    )
    if q['mist']:
        o = mist(o, d, D, q, suncol(q['el'], q['warm']) * q['sunk'], ha * lev)
    return np.nan_to_num(o).astype('f4')


def meter(a):
    h, w, _ = a.shape
    a = a[::4, ::4]
    h, w, _ = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (w / 2)) ** 2
    Y = a @ W
    wt = np.exp(-r2 * 1.6) * np.where(yy < h * 0.35, 0.35, 1.0)
    lo, hi = np.percentile(Y, (1, 99))
    return float((np.log(np.clip(Y, lo, hi) + 1e-5) * wt).sum() / wt.sum())


def adapt(L, q):
    """Eyes and cameras need time to adapt: two rates, fast and slow; quick to close down when it brightens, slow to open up when it darkens; small changes are followed only 30%."""
    dt = q['step'] / q['fps']
    o = []
    f = s = np.mean(L[: max(1, int(0.5 / dt))])
    for x in L:
        for _ in range(1):
            f += (x - f) * (1 - np.exp(-dt / (q['fast'][0] if x > f else q['fast'][1])))
            s += (x - s) * (1 - np.exp(-dt / (q['slow'][0] if x > s else q['slow'][1])))
        o.append(0.45 * f + 0.55 * s)
    return np.array(o)


def par(f, q):
    """Light for every frame of the film: interpolated per frame when plan is given."""
    return q


def _m(a):
    f, q = a
    return meter(merge(load(f), q))


def _g(a):
    from PIL import Image

    f, q, g, o, cam = a
    x = merge(load(f), q)
    Image.fromarray(C.develop(x, **{**cam, 'g': float(np.exp(g)), 'seed': int(os.path.basename(f)[:5])})).save(
        o, quality=95, subsampling=0
    )
    return o


def opts(A):
    q = dict(LOOK)
    cam = {}
    for s in A:
        k, v = s.split('=')
        v = tuple(map(float, v.split(','))) if ',' in v else v
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                pass
        (q if k in LOOK else cam)[k] = v
    return q, cam


if __name__ == '__main__':
    tag, out = sys.argv[1:3]
    q, cam = opts(sys.argv[3:])
    F = sorted(glob.glob(f'{R}/out/{tag}/[0-9]*.npz'))
    F = [f for f in F if 'part' not in f]
    os.makedirs(out, exist_ok=True)
    with Pool(min(int(os.environ.get("NP", 10)), len(F))) as P:
        L = np.array(P.map(_m, [(f, q) for f in F]))
        G = adapt(L, q) if q['lag'] and len(F) > 3 else L
        P.map(_g, [(f, q, g, f'{out}/{os.path.basename(f)[:5]}.jpg', cam) for f, g in zip(F, G)])
        print(len(F), 'images', 'mean luminance', np.exp(L[:5]).round(3))

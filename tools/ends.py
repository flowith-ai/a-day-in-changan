"""Opening: the rubbing of the Chang'an map → dawn light sweeps in from the east, carved lines become a rubbed city, then the real city; the ending runs backwards, back to the rubbing as night falls, and a vermilion seal is stamped.
paper() = the sheet seen from a given camera; mix() = join paper and film by where each pixel lands on the ground (in linear light, through the same lens and curve as the main film).
"""

import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade as G
import camera as C
import importlib

T = importlib.import_module('rubbing')
cv2.setNumThreads(1)
O = T.O
_M = {}
SEAL = (-6700.0, 7150.0, 820.0)  # seal below the title: centre x,y (m), side length


def mips():
    if not _M:
        _M['L'] = [np.load(f'{O}map{i}.npy', mmap_mode='r') for i in range(7)]
        _M['S'] = [np.load(f'{O}seal{i}.npy', mmap_mode='r') for i in range(6)]
    return _M


def look(L, u, v, foot, fill):
    """Mipmapped sampling: foot = how many texels one pixel covers"""
    l = np.clip(np.log2(np.maximum(foot, 1e-3)), 0, len(L) - 1.001)
    o = np.zeros(u.shape, 'f4')
    for i, m in enumerate(L):
        w = np.clip(1 - np.abs(l - i), 0, 1)
        if w.any():
            k = 0.5**i
            o += (
                w
                * (
                    cv2.remap(
                        np.asarray(m),
                        ((u + 0.5) * k - 0.5).astype('f4'),
                        ((v + 0.5) * k - 0.5).astype('f4'),
                        cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=int(fill**0.5 * 255),
                    ).astype('f4')
                    / 255
                )
                ** 2
            )
    return o


def paper(p, u, lens, h, w, seal=0.0, ss=2, press=0.0):
    """The paper seen from this camera: returns display linear luminance (h,w,3). ss = supersampling per axis"""
    M = mips()
    H, Wd = h * ss, w * ss
    D = G.rays(p, u, lens, H, Wd)
    dn = D[..., 2] < -1e-3
    s = np.where(dn, -p[2] / np.where(dn, D[..., 2], -1), 1e6).astype('f4')
    X = p[0] + D[..., 0] * s
    Y = p[1] + D[..., 1] * s
    f = lens / 36 * Wd
    fx = s / f / T.S
    fy = fx / np.maximum(-D[..., 2], 0.02)
    foot = np.sqrt(fx * np.minimum(fy, fx * 6)).astype('f4')
    uu, vv = (X - T.X0) / T.S - 0.5, (T.Y1 - Y) / T.S - 0.5
    v = look(M['L'], uu, vv, foot * 0.8, 0.045)
    k = np.exp(-((np.maximum(s - 3000, 0) / 11000) ** 2)) * np.where(dn, 1, 0)
    v = 0.010 + (np.maximum(v, 0) - 0.010) * k
    o = np.repeat(v[..., None], 3, -1) * np.array([1.0, 0.965, 0.90], 'f4')
    if seal > 0:
        cx, cy, a = SEAL
        n = M['S'][0].shape[0]
        su, sv = (X - cx + a / 2) / a * n - 0.5, (cy + a / 2 - Y) / a * n - 0.5
        al = np.clip(look(M['S'], su, sv, foot * T.S / a * n * 0.8, 0.0), 0, 1)
        r = np.clip(foot * T.S * 1.2, 3, 60)
        q = np.maximum(np.abs(X - cx), np.abs(Y - cy))
        bed = np.clip((a * 0.44 - q) / r + 0.5, 0, 1) * k * seal
        o = o * (1 - bed[..., None]) + bed[..., None] * np.array([0.66, 0.63, 0.575], 'f4')
        al = al * seal
        red = np.array([0.43, 0.034, 0.022], 'f4')
        o = (
            o * (1 - al[..., None]) + red * (al * k)[..., None]
        )  # no ink under the seal, so its characters are paper white
    return cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else o


def expo(g, cam):
    q = {**C.P, **cam}
    return q['gain'] * (q['mean'] / g) ** q['adapt'] * 2 ** q['ev'] * np.array(q['wb'], 'f4')


def inked(x, g, cam, p, u, lens, depth):
    """Make a rubbing of the real city: lit edges and tile rows stay white, the rest is ink"""
    y = np.maximum((x * expo(g, cam)) @ C.W, 1e-4)
    L = np.log2(y).astype('f4')
    b = cv2.GaussianBlur(L, (0, 0), 9)
    d = cv2.GaussianBlur(L, (0, 0), 0.7) - b
    hp = np.clip((d - 0.10) / 1.0, 0, 1) ** 0.8
    mid = np.clip((b + 4.2) / 4.5, 0, 1) ** 1.6
    v = 0.020 + 0.62 * hp * (0.35 + 0.65 * mid) + 0.085 * mid
    s = depth
    k = np.exp(-((np.maximum(s - 3000, 0) / 11000) ** 2))
    v = 0.010 + (v - 0.010) * k
    return np.repeat(v[..., None], 3, -1).astype('f4') * np.array([1.0, 0.965, 0.90], 'f4')


sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def fronts(way, t):
    """t from 0 to 1; returns (front of the rubbed city, front of the real city) in metres, sweeping east → west"""
    e = lambda q: float(np.clip(q, 0, 1))
    q = lambda t, a, b: (lambda z: z * z * (3 - 2 * z))(e((t - a) / (b - a)))
    return 11400 - 22800 * q(t, 0.0, 0.74), 11400 - 22800 * q(t, 0.2, 1.0)


def mix(x, d, g, cam, t, way, seal=0.0):
    """way=+1 paper→city, −1 city→paper; t 0–1"""
    h, w, _ = x.shape
    p, u, lens = d['p'].astype(float), d['u'], float(d['lens'])
    un = (u / np.linalg.norm(u)).astype('f4')
    D = G.rays(p, u, lens, h, w)
    al = np.asarray(d['alpha'], 'f4')
    s = np.minimum(d['depth'].astype('f4'), 9e4) / np.maximum(D @ un, 1e-3)
    s = np.where(al > 0.02, s, 9e4)
    X = p[0] + D[..., 0] * s
    Y = p[1] + D[..., 1] * s
    n = G.patch(X * 0.35, Y * 0.35, np.full(X.shape, 40.0, 'f4')) - 1
    c = np.clip(X, -9e3, 9e3) + np.clip(n, -1, 1.5) * 420
    a, b = fronts(way, t if way > 0 else 1 - t)
    wd = 1500.0
    if way > 0:
        A = sm(a - wd, a + wd, c)
        B = sm(b - wd, b + wd, c)  # the east lights up first
    if way < 0:  # darkness comes from the east: first turns into the rubbed city, then only lines remain
        q = lambda t, i, j: (lambda z: z * z * (3 - 2 * z))(float(np.clip((t - i) / (j - i), 0, 1)))
        b = 11400 - 22800 * q(t, 0.0, 0.75)
        a = 11400 - 22800 * q(t, 0.25, 1.0)
        A = 1 - sm(a - wd, a + wd, c)
        B = 1 - sm(b - wd, b + wd, c)
    sky = 1 - np.clip(al, 0, 1)
    el = np.degrees(np.arcsin(np.clip(D[..., 2], -1, 1)))
    k = t if way > 0 else 1 - t
    S = sm(0, 1, np.clip((k * 1.5 - 0.05) - np.maximum(el, 0) / 45 * 0.45, 0, 1))
    A = A * (1 - sky) + S * sky
    B = B * (1 - sky) + S * sky  # sky: horizon lights first
    P = paper(p, u, lens, h, w, seal)
    I = inked(x, g, cam, p, u, lens, s)
    E = expo(g, cam)
    I = I * (1 - sky[..., None]) + 0.010 * sky[..., None]
    o = (P * (1 - A[..., None]) + I * A[..., None]) / E
    return (o * (1 - B[..., None]) + x * B[..., None]).astype('f4')


# ---------- Camera positions that see only paper ----------
def uv(hd, pt):
    a, b = np.radians(hd), np.radians(pt)
    return np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])


def ang(u):
    u = np.asarray(u, float) / np.linalg.norm(u)
    return np.array([np.degrees(np.arctan2(u[0], u[1])), np.degrees(np.arcsin(u[2]))])


S5 = lambda x: x * x * x * (x * (6 * x - 15) + 10)
N0 = 135  # intro: number of frames before frame 0 of the main film


def before(k, R):
    """Intro frame k (0…N0-1): glide from high up into frame 0 of the main film, with matching velocity"""
    P, U = R['p'], R['u']
    h0 = ang(U[0])
    v = P[1] - P[0]
    dh = ang(U[1]) - h0
    t = k - N0
    x = S5(-t / N0 * 0.93 + 0.0) if t < 0 else 0
    A = np.array([-9500.0, 14500.0, 4300.0])
    hA = np.array([145.0, -21.0])
    o = np.exp(-((t / 40.0) ** 2)) if 0 else 1
    p = P[0] + v * N0 * np.tanh(t / N0) + (A - P[0] + v * N0 * np.tanh(1)) * x
    h = h0 + dh * N0 * 0.5 * np.tanh(t / N0 * 2) + (hA - h0) * x
    return p, uv(*h), 24.0


def opening(k, R, cam, g, seal=1.0):
    p, u, l = before(k, R)
    x = paper(p, u, l, 1080, 1920, seal) * min(1, (k + 10) / 24) ** 1.2
    return C.develop(x / expo(g, cam), **{**cam, 'g': g, 'seed': 90000 + k})

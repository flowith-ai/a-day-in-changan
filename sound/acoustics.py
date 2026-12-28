"""How sound travels through this city: computed entirely from the geometry and air in the film, no reverb presets.
1. Street: cast thousands of rays from the camera in all directions; in the West Market obstacle map (city/ground.npz, 10 cm cells) they hit walls, stalls and ground, and those going skyward are lost; at every hit compute how much is left from there to the source, giving the echoes of the actual streets.
2. Sky: drum beats hit over 300,000 segments of ward and courtyard walls across the city and bounce back; arrival delay and remaining level are computed per segment, giving the echo of Chang'an.
Saved to out/sound/ir.npz. Usage: .venv/bin/python sound/acoustics.py"""

import numpy as np
import os
import sys
import time

np.seterr(all='ignore')
from scipy.ndimage import distance_transform_edt, label

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(R)
C = 343.0
FB = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000.0])
HX, HY = -3024.3, 4794.6
FPS = 24


def absorb(f, T=18.0, rh=55.0, p=1.0):
    """Air absorption in dB per metre, ISO 9613-1"""
    f = np.asarray(f, float)
    K = T + 273.15
    K0 = 293.15
    h = rh * 10 ** (-6.8346 * (273.16 / K) ** 1.261 + 4.6151) / p
    o = p * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    n = p * (K / K0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((K / K0) ** (-1 / 3) - 1)))
    return (
        8.686
        * f
        * f
        * (
            1.84e-11 / p * (K / K0) ** 0.5
            + (K / K0) ** -2.5
            * (0.01275 * np.exp(-2239.1 / K) / (o + f * f / o) + 0.1068 * np.exp(-3352.0 / K) / (n + f * f / n))
        )
    )


def ortf(d, u):
    """Two cardioid mics, each angled 55 degrees outward, 17 cm apart, turning with the camera. d is the arrival direction (toward the source); returns left/right gains and left/right early-arrival seconds"""
    d = np.atleast_2d(d)
    r = np.array([u[1], -u[0], 0.0])
    r /= np.linalg.norm(r)
    g = []
    tau = []
    for s in (-1, 1):
        a = np.cos(np.radians(55)) * np.array([u[0], u[1], 0]) / np.hypot(u[0], u[1]) + s * np.sin(np.radians(55)) * r
        g.append(0.5 + 0.5 * d @ a)
        tau.append(-s * 0.085 * (d @ r) / C)
    return np.stack(g, -1), np.stack(tau, -1)


class Street:
    def __init__(s):
        B = np.load('city/ground.npz', allow_pickle=True)
        sh = B['shape']
        O = np.unpackbits(B['occ'])[: sh[0] * sh[1]].reshape(sh).astype(bool)[::2, ::2]
        s.S = 0.2
        s.x0, s.y0 = B['box'][0] + HX, B['box'][2] + HY
        L, n = label(O)
        a = np.bincount(L.ravel()) * s.S**2
        a[0] = 0
        big = (a > 9.0)[L]
        s.D = [distance_transform_edt(~M).astype('f') * s.S for M in (big, O)]
        s.big = big
        s.H = 4.6
        s.h = 1.4
        s.sh = O.shape

    def at(s, p, k):
        i = ((p[:, 0] - s.x0) / s.S).astype(int)
        j = ((p[:, 1] - s.y0) / s.S).astype(int)
        ok = (i > 0) & (j > 0) & (i < s.sh[0] - 1) & (j < s.sh[1] - 1)
        i = np.clip(i, 1, s.sh[0] - 2)
        j = np.clip(j, 1, s.sh[1] - 2)
        d = np.where(k, s.D[0][i, j], s.D[1][i, j])
        return np.where(ok, d, 50.0), i, j

    def march(s, p, u, far, steps=60):
        """March along the ray until it hits something; returns distance travelled and what was hit (0 nothing, 1 wall, 2 ground)"""
        n = len(p)
        t = np.zeros(n)
        hit = np.zeros(n, int)
        live = np.ones(n, bool)
        c = np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-3)
        tg = np.where(u[:, 2] < -1e-4, (p[:, 2] - 0.02) / np.maximum(-u[:, 2], 1e-4), 1e9)
        for _ in range(steps):
            q = np.flatnonzero(live)
            if not len(q):
                break
            x = p[q] + u[q] * t[q, None]
            d, _i, _j = s.at(x, x[:, 2] > s.h)
            up = x[:, 2] > s.H
            d = np.where(up & (u[q, 2] < 0), np.maximum(0.2, (x[:, 2] - s.H) / np.maximum(-u[q, 2], 1e-3) * c[q]), d)
            w = (d < 0.15) & (t[q] > 0.25) & ~up
            t[q] = t[q] + np.maximum(d, 0.12) / c[q]
            g = t[q] >= tg[q]
            f = t[q] >= far[q]
            hit[q[w]] = 1
            gg = g & ~w
            t[q[gg]] = tg[q[gg]]
            hit[q[gg]] = 2
            live[q[w | g | f | (up & (u[q, 2] >= 0))]] = False
        t = np.minimum(t, far)
        hit[(hit == 2) & (tg > far)] = 0
        return t, hit

    def ir(s, c, u, src, nr=7000, nb=14, seed=0, sec=1.1):
        """Camera c facing u, sources src(m,3): returns energy of shape (m, 8 bands, millisecond bins, 2 channels), direct sound at 1 m = 1"""
        r = np.random.default_rng(seed)
        z = r.uniform(-1, 1, nr)
        a = r.uniform(0, 2 * np.pi, nr)
        d = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)
        g0, _ = ortf(d, u)
        g0 = g0**2
        p = np.repeat(np.asarray(c, float)[None], nr, 0)
        E = np.ones((nr, 8)) / nr
        L = np.zeros(nr)
        nt = int(sec * 1000)
        H = np.zeros((len(src), 8, nt, 2))
        al = absorb(FB) / 10 * np.log(10)
        wall = np.array([0.04, 0.05, 0.07, 0.10, 0.14, 0.19, 0.26, 0.36])
        soil = np.array([0.08, 0.12, 0.18, 0.25, 0.32, 0.38, 0.45, 0.5])
        air = al
        for b in range(nb):
            t, h = s.march(p, d, np.full(len(p), 120.0))
            k = h > 0
            p, d, E, L, t, h, g0 = p[k], d[k], E[k], L[k], t[k], h[k], g0[k]
            if not len(p):
                break
            p = p + d * t[:, None]
            L = L + t
            _, i, j = s.at(p, p[:, 2] > s.h)
            D = s.D[1]
            n = np.stack([D[i + 1, j] - D[i - 1, j], D[i, j + 1] - D[i, j - 1], np.zeros(len(p))], 1)
            bad = np.linalg.norm(n, axis=1) < 1e-4
            n[bad] = -d[bad] * [1, 1, 0]
            n[h == 2] = [0, 0, 1]
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None]
            n *= np.where((n * d).sum(1) > 0, -1, 1)[:, None]
            p = p + n * 0.3
            E = E * np.where((h == 2)[:, None], 1 - soil, 1 - wall)
            for m, x in enumerate(src):
                v = x - p
                q = np.linalg.norm(v, axis=1)
                v = v / np.maximum(q, 0.3)[:, None]
                co = (v * n).sum(1)
                k = np.flatnonzero((co > 0) & (L + q < sec * C))
                if b == 0:
                    k = k[h[k] != 2]  # the first ground reflection is computed separately with an image source
                if not len(k):
                    continue
                tt, hh = s.march(p[k], v[k], q[k] - 0.3, 30)
                k = k[hh == 0]
                e = E[k] * (co[k] / np.maximum(q[k], 1.0) ** 2 * 4)[:, None] * np.exp(-air * (L[k] + q[k])[:, None])
                ti = ((L[k] + q[k]) / C * 1000).astype(int)
                ti = np.minimum(ti, nt - 1)
                for ch in (0, 1):
                    for f in range(8):
                        H[m, f, :, ch] += np.bincount(ti, e[:, f] * g0[k, ch], nt)
            sp = r.random(len(p)) < 0.55
            dn = (d * n).sum(1)[:, None]
            w = r.normal(size=(len(p), 3))
            w /= np.linalg.norm(w, axis=1)[:, None]
            w = w + n
            w /= np.maximum(np.linalg.norm(w, axis=1), 1e-6)[:, None]
            d = np.where(sp[:, None], d - 2 * dn * n, w)
        return H

    def clear(s, c, x):
        """Whether anything blocks the path from source to camera: returns the detour in metres for each source, 0 if unobstructed"""
        x = np.atleast_2d(x).astype(float)
        c = np.broadcast_to(np.asarray(c, float), x.shape)
        v = c - x
        q = np.linalg.norm(v, axis=1)
        t, h = s.march(x + [0, 0, 0], v / np.maximum(q, 0.01)[:, None], np.maximum(q - 0.4, 0.01), 50)
        o = np.zeros(len(x))
        k = h == 1
        if k.any():
            e = x[k] + (v / np.maximum(q, 0.01)[:, None])[k] * t[k, None]
            e[:, 2] = np.maximum(s.H, e[:, 2])
            o[k] = np.maximum(np.linalg.norm(e - x[k], axis=1) + np.linalg.norm(c[k] - e, axis=1) - q[k], 0.01)
        return o


class City:
    def __init__(s):
        W = np.load('city/layout.npz')['w'].astype(float)
        s.m = (W[:, :2] + W[:, 2:4]) / 2
        v = W[:, 2:4] - W[:, :2]
        l = np.hypot(*v.T)
        s.n = np.stack([v[:, 1], -v[:, 0]], 1) / np.maximum(l, 0.01)[:, None]
        s.A = l * W[:, 4]
        s.z = W[:, 4] / 2

    def ir(s, c, u, x, sec=7.0):
        """One drum x, camera c: every wall segment bounces the sound once; returns energy of shape (8 bands, 5 ms bins, 2 channels), timed from the direct arrival, 1 m = 1"""
        a = np.concatenate([s.m, s.z[:, None]], 1)
        v1 = a - x
        r1 = np.linalg.norm(v1, axis=1)
        v2 = c - a
        r2 = np.linalg.norm(v2, axis=1)
        r0 = np.linalg.norm(c - x)
        dt = (r1 + r2 - r0) / C
        k = (dt < sec) & (r1 > 8) & (r2 > 8)
        a, v1, v2, r1, r2, dt = a[k], v1[k], v2[k], r1[k], r2[k], dt[k]
        n = s.n[k]
        c1 = np.abs((v1[:, :2] * n).sum(1)) / r1
        c2 = np.abs((v2[:, :2] * n).sum(1)) / r2
        same = np.sign((v1[:, :2] * n).sum(1)) != np.sign((v2[:, :2] * n).sum(1))
        e = s.A[k] * c1 * c2 / np.pi / (r1 * r2) ** 2 * same * 0.9
        g, _ = ortf(-v2 / r2[:, None], u)
        ti = (dt * 200).astype(int)
        nt = int(sec * 200)
        ex = np.exp(-absorb(FB) / 10 * np.log(10) * (r1 + r2)[:, None])
        sc = np.minimum(1, (FB * s.z[k][:, None] * 2 / C)) ** 2  # walls lower than the wavelength reflect little
        ob = np.exp(-r1 / 200.0)[
            :, None
        ]  # walls are lower than houses: the farther from the drum, the more is shadowed by houses and trees
        return np.stack(
            [
                np.stack([np.bincount(ti, e * g[:, ch] ** 2 * ex[:, f] * sc[:, f] * ob[:, 0], nt) for ch in (0, 1)], 1)
                for f in range(8)
            ]
        )


def drums():
    """Where the drums are: one on the Chengtian Gate tower, one at each of four avenue junctions, one at the West Market office"""
    return np.array(
        [[0, 6560, 22.0], [0, 4061, 10], [-1475, 5256, 10], [1475, 5256, 10], [HX, HY, 8.0], [-3747, 7097, 10]]
    )


if __name__ == '__main__':
    t0 = time.time()
    rt = np.load('city/route24.npz')
    P, U = rt['p'].astype(float), rt['u'].astype(float)
    A = np.load('data/crowd24.npz', allow_pickle=True)
    X = A['X']
    o = A['o']
    f0 = A['f0']
    f1 = A['f1']
    E = np.append(o[1:], len(X))
    S = Street()
    print('street %.0fs' % (time.time() - t0), flush=True)
    KT = np.arange(54, 124.1, 3.5)
    N = []
    F = []
    for q, t in enumerate(KT):
        f = int(t * FPS)
        i = np.flatnonzero((f0 <= f) & (f < f1))
        x = X[o[i] + np.minimum(f - f0[i], E[i] - o[i] - 1)][:, :3].astype(float) + [0, 0, 1.5]
        d = np.linalg.norm(x - P[f], axis=1)
        H = []
        r = np.random.default_rng(q)
        for a, b in ((1, 9), (9, 26), (26, 70)):
            k = np.flatnonzero((d > a) & (d <= b))
            k = r.choice(k, min(3, len(k)), False) if len(k) else [int(np.abs(d - (a + b) / 2).argmin())]
            H.append(S.ir(P[f], U[f], x[k], seed=q).mean(0))
        N.append(H)
        e = np.array(H).sum(-1)[:, 4]
        e_ = np.cumsum(e[:, ::-1], 1)[:, ::-1]
        rt60 = [(np.argmax(y < y[0] * 1e-3) / 1000 if (y < y[0] * 1e-3).any() else 9) for y in e_]
        print(
            '%.1fs height %.1f reverb (1k) %s s  reverb/direct at one metre %s dB  %.0fs'
            % (t, P[f, 2], np.round(rt60, 2), np.round(10 * np.log10(e.sum(1) + 1e-12), 1), time.time() - t0),
            flush=True,
        )
    np.savez_compressed('out/sound/ir_street.npz', t=KT, H=np.array(N, 'f'))
    print('all finite', np.isfinite(np.array(N)).all())
    Q = City()
    KA = np.r_[np.arange(0, 58, 2.0), np.arange(116, 145, 2.0)]
    DR = drums()
    O = []
    for t in KA:
        f = min(int(t * FPS), len(P) - 1)
        h = np.array([Q.ir(P[f], U[f], x) for x in DR])
        O.append(h.astype('f'))
        if t % 8 == 0:
            e = h[:, 1:4].sum((1, 3))
            d = np.linalg.norm(DR - P[f], axis=1)
            print(
                '%.0fs' % t,
                'distance to the drum',
                d.round(-1).astype(int).tolist(),
                'echo relative to direct, dB',
                (10 * np.log10(e.sum(1) / 3 * d**2)).round(1).tolist(),
                '%.0fs' % (time.time() - t0),
                flush=True,
            )
    np.savez_compressed('out/sound/ir_city.npz', t=KA, H=np.array(O), x=DR)

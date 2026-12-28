"""Turn the 24 fps schedule table into the 30 fps data/crowd.npz. The source table is left unchanged.
1. Turning people used to jump sideways frame by frame: smooth the path, re-walk it at constant speed, and turn people walking abreast together. 2. Nobody may appear or vanish on screen: extend entries and exits into unseen time.
3. Upsample positions to 30 fps with cubic splines. 4. Anyone too close to the camera steps aside half a pace. Motion is resampled at 30 fps in live.py, one pose per frame, with no pauses or foot sliding.
Usage .venv/bin/python scene/crowd.py"""

import numpy as np
import os
import collections
from scipy.ndimage import gaussian_filter1d as g1
from scipy.interpolate import CubicSpline as CS

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = dict(np.load(R + '/data/crowd24.npz'))
Z = np.load(R + '/city/route24.npz')
P, U, L = Z['p'], Z['u'], Z['lens']
N = len(P)
O = np.array([-3024.3, 4794.6])
K = A['kind'].astype(str)
n = len(K)
V = {k: float(np.load(f'{R}/kit/anim/{k}.npz')['v']) for k in np.unique(K)}
X = [A['X'][int(o) : int(o) + int(b - a)].astype('f8') for o, a, b in zip(A['o'], A['f0'], A['f1'])]
f0 = A['f0'].astype(int).copy()
alive = np.array([len(x) > 2 for x in X])


def see(Y, f, m):
    p, u = P[f], U[f]
    t = 36.0 / L[f] / 2
    d = Y[:, :3] + [0, 0, 0.9] - p
    fw = (d * u).sum(1)
    rt = np.stack([u[:, 1], -u[:, 0], 0 * u[:, 0]], 1)
    rt /= np.linalg.norm(rt, axis=1, keepdims=True)
    up = np.cross(rt, u)
    r = np.linalg.norm(d, axis=1)
    return ((fw > 0.3) & (np.abs((d * rt).sum(1)) < fw * t + m) & (np.abs((d * up).sum(1)) < fw * t * 9 / 16 + m)) | (
        r < m + 3
    ), r


def acc(x):
    a = np.zeros(len(x))
    a[1:-1] = np.linalg.norm(np.diff(x[:, :2], 2, axis=0), axis=1) * 576
    return a


def head(p, s):
    d = np.gradient(p, axis=0)
    d = np.stack([g1(d[:, 0], s, mode='nearest'), g1(d[:, 1], s, mode='nearest')], 1)
    return np.unwrap(np.arctan2(d[:, 0], -d[:, 1])), d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


rot = lambda a, q: np.stack([np.cos(a) * q[0] - np.sin(a) * q[1], np.sin(a) * q[0] + np.cos(a) * q[1]], -1)
# ---------- 1. Turning ----------
J = [i for i in range(n) if alive[i] and K[i][0] == 'P' and V[K[i]] > 0 and (acc(X[i]) > 8).sum() >= 6]
small = [i for i in range(n) if alive[i] and i not in J and acc(X[i]).max() > 3.5]
G = []
left = set(J)
for i in J:
    if i not in left:
        continue
    g = [i]
    left.discard(i)
    for j in range(i + 1, min(i + 4, n)):
        if (
            alive[j]
            and f0[j] == f0[i]
            and len(X[j]) == len(X[i])
            and V[K[j]] > 0
            and np.median(np.linalg.norm(X[i][:, :2] - X[j][:, :2], axis=1)) < 1.5
        ):
            g.append(j)
            left.discard(j)
    G.append(g)
others = [i for i in range(n) if alive[i]]
RAD = {'A': 1.0}


def turn(g, dt):
    """A group walking abreast follows the smoothed centerline at constant speed; dt = how many frames early or late the whole group goes"""
    m = np.mean([np.stack([g1(X[i][:, k], 7, mode='nearest') for k in (0, 1)], 1) for i in g], 0)
    T = len(m)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(m, axis=0).T))]
    f = np.arange(T) + f0[g[0]]
    Y = np.c_[m, X[g[0]][:, 2]]
    v = np.mean([V[K[i]] * A['sc'][i] for i in g])
    ok = f < N
    vis, r = see(Y[ok], f[ok], 0)
    r = np.where(vis, r, 1e3 + r)
    pin = int(r.argmin())
    q = s[pin] + v * (np.arange(T) - pin - dt)

    def at(q):
        i = np.interp(np.clip(q, 0, s[-1]), s, np.arange(T))
        a = np.stack([np.interp(i, np.arange(T), m[:, k]) for k in (0, 1)], 1)
        d0 = m[12] - m[0]
        d1 = m[-1] - m[-13]
        return (
            a
            + np.minimum(q, 0)[:, None] * d0 / np.linalg.norm(d0)
            + np.maximum(q - s[-1], 0)[:, None] * d1 / np.linalg.norm(d1)
        )

    c = at(q)
    c = np.stack([g1(c[:, k], 4, mode='nearest') for k in (0, 1)], 1)
    h, _ = head(c, 6)
    hm, _ = head(m, 6)
    out = {}
    for i in g:
        d = X[i][:, :2] - np.mean([X[j][:, :2] for j in g], 0)
        l = np.median(d[:, 0] * np.cos(hm) + d[:, 1] * np.sin(hm))
        a = np.median(-d[:, 0] * np.sin(hm) + d[:, 1] * np.cos(hm))
        p = c + rot(h, (l, a))
        out[i] = np.c_[p, X[i][:, 2], head(p, 6)[0]]
    return out, pin + f0[g[0]]


def clash(o, g):
    """Closest clearance to other people, animals and the camera (negative = collision), only within 40 m where the camera can see"""
    w = 9.0
    for i, Y in o.items():
        f = np.arange(len(Y)) + f0[i]
        ok = np.flatnonzero(f < N)
        vis, r = see(Y[ok], f[ok], 1.0)
        q = ok[vis & (r < 40)][::3]
        if not len(q):
            continue
        cz = P[f[q], 2]
        dc = np.linalg.norm(Y[q, :2] - P[f[q], :2], axis=1) - 1.35
        w = min(w, np.where(cz < 2.9, dc, 9).min())
        for j in others:
            if j in g or not alive[j] or K[j][0] == 'R':
                continue
            t = f[q] - f0[j]
            e = (t >= 0) & (t < len(X[j]))
            if not e.any():
                continue
            a = np.linalg.norm(Y[q[e], :2] - X[j][t[e], :2], axis=1)
            if a.min() < 4:
                b = X[j][t[e]]
                rad = 0.62 if K[j][0] == 'P' else 0
                if K[j][0] == 'A':
                    d = Y[q[e], :2] - b[:, :2]
                    c, s = np.cos(b[:, 3]), np.sin(b[:, 3])
                    lx = d[:, 0] * c + d[:, 1] * s
                    ly = -d[:, 0] * s + d[:, 1] * c
                    back = {'A_camel': 1.6, 'A_ox': 3.4, 'A_donkey': 1.0}[K[j]]
                    a = np.hypot(lx, ly - np.clip(ly, -1.6 if K[j] != 'A_donkey' else -0.9, back))
                    rad = 1.15 if K[j] != 'A_donkey' else 0.8
                w = min(w, (a - rad).min())
    return w


B = np.load(R + '/city/ground.npz', allow_pickle=True)
X0, X1, Y0, Y1 = B['box']
S = float(B['S'])
nx, ny = B['shape']
print('turns', len(J), 'people', len(G), 'groups; small jitters', len(small))
for i in small:
    Y = X[i]
    a = acc(Y)
    w = np.clip(g1((a > 2).astype(float), 6) * 12, 0, 1)
    [Y.__setitem__((slice(None), k), Y[:, k] * (1 - w) + g1(Y[:, k], 5, mode='nearest') * w) for k in (0, 1)]
gone = []
for g in sorted(G, key=lambda g: -len(g)):
    best = None
    for dt in (0, 6, -6, 12, -12, 20, -20, 30, -30, 42, -42, 56, -56, 72, -72, 96, -96, 120, -120):
        o, pin = turn(g, dt)
        c = clash(o, g)
        if best is None or c > best[0]:
            best = (c, dt, o, pin)
        if c >= 0:
            break
    c, dt, o, pin = best
    if c < -0.12:
        gone += g
        [alive.__setitem__(i, False) for i in g]
        continue
    for i, Y in o.items():
        X[i] = Y
    if dt or c < 0:
        print('  group', g, 'closest at', round(pin / 24, 1), 's, moved', dt, 'frames, clearance', round(c, 2))
print('could not give way, removed', gone)
# ---------- 4. Near the camera ----------
for i in range(n):
    if not alive[i] or K[i][0] != 'P':
        continue
    Y = X[i]
    f = np.arange(len(Y)) + f0[i]
    ok = f < N
    d = Y[ok, :2] - P[f[ok], :2]
    r = np.hypot(*d.T)
    lo = (P[f[ok], 2] < 2.9) & (r < 1.15)
    if lo.any():
        k = int(np.where(lo, r, 9).argmin())
        need = 1.18 - r[k]
        dn = d[k] / r[k]
        w = np.exp(-0.5 * ((np.arange(len(Y)) - k) / 30.0) ** 2) if V[K[i]] > 0 else np.ones(len(Y))
        Y[:, :2] += dn * need * w[:, None]
        print('  gives way to the camera', i, K[i], '%.1f s %.2f m' % (f[k] / 24, need))
# ---------- 2. Extend entries and exits into unseen time ----------
F = np.arange(N)
ext = []
drop = []
far = 1800.0
for i in range(n):
    if not alive[i]:
        continue
    x = X[i]
    T = len(x)
    m = min(12, T - 1)
    d0 = (x[m, :3] - x[0, :3]) / m
    d1 = (x[-1, :3] - x[-1 - m, :3]) / m
    mv = V[K[i]] > 0
    if mv:
        d0[2] = d1[2] = 0
    else:
        d0 = d1 = np.zeros(3)
    a = f0[i]
    b = a + T
    k = F - a
    Y = x[np.clip(k, 0, T - 1), :3] + np.minimum(k, 0)[:, None] * d0 + np.maximum(k - T + 1, 0)[:, None] * d1
    vis, r = see(Y, F, 3.0)
    vis &= r < far
    e = a
    while e > 0 and vis[min(e - 1, N - 1)]:
        e -= 1
    g = min(b, N)
    while g < N and vis[g - 1] and vis[min(g, N - 1)]:
        g += 1
    if (a - e) > 9.5 * 24 or g - b > 20 * 24:
        drop.append(i)
        alive[i] = False
        continue  # Reject ones that would have to walk backward a long way through walls
    if e < a or g > b:
        q = np.arange(e, max(g, b))
        k = q - a
        Y = np.c_[
            x[np.clip(k, 0, T - 1), :3] + np.minimum(k, 0)[:, None] * d0 + np.maximum(k - T + 1, 0)[:, None] * d1,
            x[np.clip(k, 0, T - 1), 3],
        ]
        X[i] = Y
        f0[i] = e
        ext.append(i)
print('entrances and exits extended', len(ext), 'removed', len(drop), collections.Counter(A['f0'][drop].tolist()))
# ---------- 3. Upsample to 30 fps ----------
o = []
XX = []
a30 = []
b30 = []
ph = []
c = 0
idx = [i for i in range(n) if alive[i]]
rng = np.random.default_rng(30)
for i in idx:
    x = X[i]
    T = len(x)
    t = np.arange(T) / 24 + f0[i] / 24
    a = int(np.ceil(t[0] * 30 - 1e-6))
    b = int(np.floor(t[-1] * 30 + 1e-6)) + 1
    q = np.arange(a, b) / 30
    h = np.unwrap(x[:, 3])
    Y = CS(t, np.c_[x[:, :3], h])(q) if T > 3 else np.stack([np.interp(q, t, v) for v in np.c_[x[:, :3], h].T], 1)
    XX.append(Y.astype('f4'))
    o.append(c)
    c += len(Y)
    a30.append(a)
    b30.append(b)
    ph.append(int(A['ph'][i]))
for w, fm, dy, sg in (
    (1276, 1840, 0.55, 55),
    (1182, 2402, 0.22, 45),
):  # Step half a pace aside: pole carriers were brushing passers-by
    j = idx.index(w) if w in idx else None
    if j is None:
        continue
    Y = XX[j]
    q = np.arange(a30[j], b30[j])
    g = dy * np.exp(-0.5 * ((q - fm) / sg) ** 2)
    V0 = np.gradient(Y[:, :2].astype(float), axis=0)
    a0 = np.arctan2(V0[:, 0], -V0[:, 1])
    Y[:, 1] += g.astype('f4')
    V1 = np.gradient(Y[:, :2].astype(float), axis=0)
    da = np.angle(np.exp(1j * (np.arctan2(V1[:, 0], -V1[:, 1]) - a0)))
    mv = np.hypot(*V0.T) > 0.01
    Y[:, 3] += np.where(mv, da, 0).astype('f4')
np.savez(
    R + '/data/crowd.npz',
    kind=A['kind'][idx],
    f0=np.array(a30),
    f1=np.array(b30),
    o=np.array(o),
    X=np.concatenate(XX),
    ph=np.array(ph),
    sc=A['sc'][idx],
    col=A['col'][idx],
    id=np.array(idx),
)
print('kept', len(idx), 'people and animals,', c, 'frames')

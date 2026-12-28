"""Schedule all pedestrians and animals in the city. Each walks at a fixed pace (no foot sliding) along the street, with the lateral avoidance solved in one go by dynamic programming: around shops, goods, standing people, carts and animals, other pedestrians and the camera.
Animals are scheduled first, keeping right; people after. Usage .venv/bin/python scene/flow.py   reads city/ground.npz and city/route24.npz, writes data/crowd24.npz (format in live.py)
"""

import numpy as np
import math
import os
import json
import time
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter1d as g1

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
H = math.pi / 2
r = np.random.default_rng(11)
FPS = 24
RT = np.load(R + '/city/route24.npz')
PC = RT['p']
NF = len(PC)
HX, HY = -3024.3, 4794.6
CAM = PC - [HX, HY, 0]
PL = json.load(open(R + '/city/plan.json'))
IDLE = ('P_03', 'P_04', 'P_08', 'P_09', 'P_10', 'P_11', 'P_12', 'P_18', 'P_19')
SPD = {}


def spd(k):
    if k not in SPD:
        SPD[k] = float(np.load(f'{R}/kit/anim/{k}.npz')['v'])  # distance per frame
    return SPD[k]


OUT = dict(kind=[], f0=[], f1=[], X=[], ph=[], sc=[], col=[])


def emit(k, f0, X, sc=1.0, ph=None):
    OUT['kind'].append(k)
    OUT['f0'].append(f0)
    OUT['f1'].append(f0 + len(X))
    OUT['X'].append(np.asarray(X, 'f4'))
    OUT['ph'].append(int(r.integers(0, 9999)) if ph is None else ph)
    OUT['sc'].append(sc)
    OUT['col'].append(r.uniform(size=4))


# ---------- West Market ----------
B = np.load(R + '/city/ground.npz')
X0, X1, Y0, Y1 = B['box']
S = float(B['S'])
nx, ny = B['shape']
occ = np.unpackbits(B['occ'])[: nx * ny].reshape(nx, ny).astype(bool)
gz = B['gz'].astype('f4')
_d, (_i, _j) = edt(~np.isfinite(gz), return_indices=True)
gz = np.where(_d * S < 1.6, np.clip(gz[_i, _j], -0.05, 0.2), 0.0)
from scipy.ndimage import gaussian_filter as _gf

gz = _gf(gz, 2.5)


def cell(p):
    i = ((p[..., 0] - X0) / S).astype(int)
    j = ((p[..., 1] - Y0) / S).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    return np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1), ok


F0, F1 = int(46 * FPS), min(NF, int(130 * FPS))
DT = 6
TF = np.arange(F0, F1, DT)
T = len(TF)
cam = CAM[TF]
low = np.where(cam[:, 2] < 2.8, 1.0, 0.0)


class Path:
    """Polyline with rounded corners: position and heading at a given distance along it"""

    def __init__(s, pts, rad=4.0):
        o = [np.array(pts[0], float)]
        for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
            a, b, c = map(lambda q: np.array(q, float), (a, b, c))
            u = (a - b) / np.linalg.norm(a - b)
            v = (c - b) / np.linalg.norm(c - b)
            p, q = b + u * rad, b + v * rad
            t = np.linspace(0, 1, 24)[:, None]
            o += list((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q)
        o.append(np.array(pts[-1], float))
        P = np.array(o)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        s.len = L[-1]
        g = np.arange(0, L[-1], 0.25)
        s.p = np.stack([np.interp(g, L, P[:, k]) for k in (0, 1)], 1)
        d = np.gradient(s.p, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        s.t = np.stack([g1(d[:, k], 3) for k in (0, 1)], 1)
        s.t /= np.linalg.norm(s.t, axis=1, keepdims=True)

    def at(s, q):
        i = np.clip(q / 0.25, 0, len(s.p) - 1.001)
        a = i.astype(int)
        f = (i - a)[..., None]
        p = s.p[a] * (1 - f) + s.p[a + 1] * f
        t = s.t[a]
        ex = np.where(q < 0, q, np.where(q > s.len, q - s.len, 0))[..., None]
        return p + t * ex, t  # past either end, carry straight on

    def near(s, x, y):
        return float(np.argmin(((s.p - [x, y]) ** 2).sum(1))) * 0.25


DP, DR = [], []  # discs already placed: position and radius at each step


def dist_map():
    return np.minimum(edt(~occ) * S, 9.0).astype('f4')


DM = dist_map()


def plan(
    path,
    s0,
    v,
    u0,
    um,
    rad,
    offs=((0.0, 0.0),),
    dyn=True,
    sm=4,
    camr=1.30,
    wmove=0.30,
    wdev=0.035,
    st=0.15,
    hard=True,
    wob=0.0,
):
    """-> lateral offset at each step (left positive), None if no layout fits"""
    q = s0 + v * DT * np.arange(T)
    b, t = path.at(q)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    J = int(round(um / st))
    u = np.arange(-J, J + 1) * st
    tgt = u0 + wob * np.sin(np.arange(T) * DT / FPS * 0.22 + r.uniform(0, 6.3))
    C = wdev * (u[None] - tgt[:, None]) ** 2
    for al, ra in offs:
        c = b + t * al
        p = c[:, None] + n[:, None] * u[None, :, None]
        i, j, ok = cell(p)
        d = np.where(ok, DM[i, j], 9.0)
        C += np.where(d < ra, 60.0, np.clip(ra + 0.45 - d, 0, 0.45) * 1.2)
        e = cam[:, :2] - c
        a = (e * t).sum(1)
        l = (e * n).sum(1)
        h = np.where(low > 0, camr + ra - 0.30, 0.0)
        w = np.abs(a) < h + 0.6
        z = np.sqrt(np.maximum((h + 0.6) ** 2 - a**2, 0))
        dd = np.hypot(a[:, None], l[:, None] - u)
        C += np.where(
            (h[:, None] > 0) & (dd < h[:, None]),
            80.0,
            np.where(h[:, None] > 0, np.clip(h[:, None] + 0.6 - dd, 0, 0.6) * 2.0, 0.0),
        )
        if dyn and DP:
            D = np.stack(DP, 1)
            Rr = np.array(DR)
            e = D - c[:, None]
            a = np.einsum('tmk,tk->tm', e, t)
            l = np.einsum('tmk,tk->tm', e, n)
            I, M = np.nonzero(np.abs(a) < Rr + ra + 0.4)
            ds = np.hypot(a[I, M][:, None], l[I, M][:, None] - u)
            g = (Rr[M] + ra)[:, None]
            np.add.at(C, I, np.where(ds < g, 60.0, np.clip(g + 0.4 - ds, 0, 0.4) * 1.6))
    A = np.empty_like(C)
    K = np.zeros(C.shape, 'i1')
    A[0] = C[0]
    for k in range(1, T):
        p = A[k - 1]
        m = np.stack([p, np.r_[1e9, p[:-1]] + wmove, np.r_[p[1:], 1e9] + wmove])
        w = m.argmin(0)
        K[k] = w
        A[k] = C[k] + m[w, np.arange(len(p))]
    j = int(A[-1].argmin())
    o = np.empty(T, int)
    for k in range(T - 1, -1, -1):
        o[k] = j
        w = K[k, j]
        j = j - 1 if w == 1 else j + 1 if w == 2 else j
    if hard and C[np.arange(T), o].max() >= 50:
        return None
    return g1(u[o], sm, mode='nearest')


def frames(path, s0, v, us):
    f = np.arange(F0, F1)
    q = s0 + v * (f - F0)
    b, t = path.at(q)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    k = (f - F0) / DT
    from_ = np.interp(k, np.arange(T), us)
    u = g1(from_, DT, mode='nearest')
    p = b + n * u[:, None]
    d = np.gradient(p, axis=0)
    d = np.stack([g1(d[:, 0], 8), g1(d[:, 1], 8)], 1)
    h = np.arctan2(d[:, 0], -d[:, 1])
    return p, np.unwrap(h)


def ground(p):
    i, j, ok = cell(p)
    return np.where(ok, gz[i, j], 0.0)


def X4(p, h):
    z = g1(ground(p), 2) - 0.004
    return np.c_[p + [HX, HY], z, h]


def shift(p, h, lx, ly):
    c, s = np.cos(h), np.sin(h)
    return p + np.stack([c * lx - s * ly, s * lx + c * ly], 1)  # a point in local coordinates (head toward -Y)


def disc(p, h, ly, rad):
    DP.append(shift(p, h, 0.0, ly)[::DT][:T])
    DR.append(rad)


camx = lambda x: F0 + int(
    np.argmin(np.where((np.arange(F0, F1) < F0 + int(44 * FPS)), np.abs(CAM[F0:F1, 0] - x), 1e9))
)  # frame at which the camera reaches x on the East Street
MAN = {k: np.load(f'{R}/kit/anim/R_{k}.npz')['man'] for k in ('camel', 'donkey')}
BODY = dict(
    A_camel=((-1.5, 0.55), (-0.5, 0.8), (0.5, 0.8), (1.4, 0.7)),
    A_ox=((-1.5, 0.55), (-0.4, 0.75), (0.9, 0.85), (2.1, 1.0), (3.2, 0.9)),
    A_donkey=((-0.85, 0.45), (0, 0.6), (0.8, 0.5)),
)
VB = spd('A_camel')
BE = []


def beasts(path, kind, x, y, f, n=1, lane=0.0, lead=True, um=1.2):
    """At frame f the leader is at (x,y). lane = lane offset from the street centre (left of travel is positive)."""
    s0 = path.near(x, y) - VB * (f - F0)
    u = plan(
        path,
        s0,
        VB,
        lane,
        abs(lane) + um,
        0.95,
        [(-a, b + 0.12) for a, b in BODY[kind]] + ([(-3.0 - 4.4 * (n - 1), 0.9)] if n > 1 else []),
        dyn=False,
        sm=6,
        camr=1.7,
        wmove=0.45,
        wdev=0.06,
        hard=False,
    )
    q = s0 + VB * DT * np.arange(T)
    for i in range(n):
        s_ = s0 - 4.4 * i
        ui = np.interp(q - 4.4 * i, q, u) if i else u
        p, h = frames(path, s_, VB, ui)
        BE.append((kind, p, h))
        emit(kind, F0, X4(p, h))
        [disc(p, h, e, ra) for e, ra in BODY[kind]]
        if i == 0 and lead and kind != 'A_ox':
            k = kind[2:]
            m = MAN[k]
            pm = shift(p, h, m[0], m[1])
            emit('P_06', F0, X4(pm, h))
            emit('R_' + k, F0, X4(p, h))
            disc(pm, h, 0.0, 0.32)
        elif i == 0 and lead:
            pm = shift(p, h, 1.15, -0.7)
            emit('P_06', F0, X4(pm, h))
            disc(pm, h, 0.0, 0.32)
        elif i:
            emit('R_link', F0, X4(p, h))


EW = Path([(400, 0), (-640, 0)])
WE = Path([(-640, 0), (330, 0)])
NS = Path([(0, 360), (0, -680)])
SN = Path([(0, -680), (0, 360)])
f8 = int(80.2 * FPS)
f9 = int(90 * FPS)
WIN = Path([(352, 220), (352, 0), (-640, 0)], 12.0)
EX = Path([(-640, 0), (372, 0), (372, -240)], 12.0)
# keep right: facing forward, the right-hand side is negative
beasts(WIN, 'A_camel', 252, 4.2, camx(252), 5, -4.2)
beasts(EW, 'A_ox', 186, 4.3, camx(186), 1, -4.3)
beasts(EW, 'A_donkey', 118, 4, camx(118), 1, -3.9)
beasts(EW, 'A_ox', 96, 4.2, camx(96), 1, -4.2)
beasts(EW, 'A_ox', -8, 4.2, f8, 1, -4.2)
beasts(EW, 'A_donkey', 10, 3.6, f8, 1, -3.7)
beasts(EW, 'A_camel', 44, 4.1, f8, 3, -4.2)
beasts(EX, 'A_camel', 150, -4.1, camx(150), 4, -4.1)
beasts(WE, 'A_ox', 212, -4, camx(212), 1, -4.0)
beasts(EX, 'A_donkey', 232, -3.7, camx(232), 1, -3.8)
beasts(WE, 'A_donkey', 74, -3.9, camx(74), 1, -3.9)
beasts(WE, 'A_ox', -24.3, -3.6, f8, 1, -3.9)
beasts(WE, 'A_camel', -62, -4, f8, 3, -4.0)
beasts(NS, 'A_donkey', -3.8, 14.2, f8, 1, -3.7)
beasts(NS, 'A_camel', -3.7, 25, f8, 3, -3.7)
beasts(NS, 'A_ox', -3.7, 54, f8, 1, -3.8)
beasts(NS, 'A_camel', -3.7, -60, f9, 4, -3.7)
beasts(NS, 'A_ox', -3.7, -104, f9, 1, -3.8)
beasts(SN, 'A_ox', 3.8, -47, f9, 1, -3.9)
beasts(SN, 'A_donkey', 3.8, -62, f9, 1, -3.6)
beasts(SN, 'A_camel', 3.8, -112, f9, 5, -3.8)
beasts(SN, 'A_ox', 3.8, -168, f9, 1, -3.8)
beasts(Path([(388, 260), (388, -300)]), 'A_camel', 388, 60, int(52 * FPS), 5, 0.0)
beasts(Path([(338, -300), (338, 300)]), 'A_ox', 338, -60, int(52 * FPS), 1, 0.0)
beasts(Path([(400, -300), (400, 300)]), 'A_donkey', 400, -40, int(52 * FPS), 1, 0.0)
D = np.stack(DP, 1)
Rr = np.array(DR)
own = []  # between animals, and between animals, shop goods and camera
for i, (k, _, _) in enumerate(BE):
    pass


def lap():
    A = []
    for a in range(len(BE)):
        for b in range(a):
            (ka, pa, ha), (kb, pb, hb) = BE[a], BE[b]
            if np.abs(pa - pb).max(1).min() > 9:
                continue
            m = min(
                (np.linalg.norm(shift(pa, ha, 0, ea) - shift(pb, hb, 0, eb), axis=1) - ra - rb).min()
                for ea, ra in BODY[ka]
                for eb, rb in BODY[kb]
            )
            if m < -0.05:
                k = int(np.argmin(np.linalg.norm(pa - pb, axis=1)))
                A.append((a, b, ka, kb, round(float(m), 2), round((k + F0) / FPS, 1), pa[k].round(1).tolist()))
    return A


for q in lap():
    print('  animals touching', q)
for i, (k, p, h) in enumerate(BE):
    for e, ra in BODY[k]:
        q = shift(p, h, 0, e)
        a, b, ok = cell(q)
        d = np.where(ok, DM[a, b], 9) - ra + 0.12
        c = np.linalg.norm(q - CAM[F0:F1, :2], axis=1) - ra
        c = np.where(CAM[F0:F1, 2] < 3.2, c, 9)
        if d.min() < 0:
            j = int(d.argmin())
            print(
                '  animals touching objects',
                i,
                k,
                e,
                round(float(d.min()), 2),
                'at',
                round((j + F0) / FPS, 1),
                q[j].round(1),
            )
        if c.min() < 0.75:
            j = int(c.argmin())
            print(
                '  animals touching the camera',
                i,
                k,
                round(float(c.min()), 2),
                'at',
                round((j + F0) / FPS, 1),
                q[j].round(1),
            )
print('animals', len(BE), '%.0fs' % (time.time() - T0), flush=True)
# standing, sitting, squatting: stay put; remove those blocking a lane or the camera
D = np.stack(DP, 1)
Rr = np.array(DR)
dr = 0
sit = 0
for k, M in zip(B['kind'], B['M']):
    if k not in IDLE:
        continue
    x, y, z = M[:3, 3] - [HX, HY, 0]
    if not (-700 < x < 420 and -700 < y < 400):
        continue
    if (
        (np.linalg.norm(D - [x, y], axis=2) - Rr).min() < 0.42
        and z < 0.22
        or np.where(CAM[F0:F1, 2] < 3.0, np.linalg.norm(CAM[F0:F1, :2] - [x, y], axis=1), 9).min() < 1.15
    ):
        dr += 1
        continue
    sit += 1
    emit(
        str(k),
        F0,
        np.array([[x + HX, y + HY, z, math.atan2(M[1, 0], M[0, 0])]], 'f4').repeat(F1 - F0, 0),
        float(np.linalg.norm(M[:3, 2])),
    )
    if z < 0.22 and X0 < x < X1 and Y0 < y < Y1:
        a, b = int((x - X0) / S), int((y - Y0) / S)
        gx, gy = np.ogrid[-3:4, -3:4]
        occ[max(0, a - 3) : a + 4, max(0, b - 3) : b + 4] |= (
            (gx**2 + gy**2 <= 9)[: nx - a + 3, : ny - b + 3] if a > 3 and b > 3 and a < nx - 4 and b < ny - 4 else False
        )
DM = dist_map()
print('standing and seated people', sit, 'removed', dr, flush=True)
# people walking
WK = ['P_01', 'P_02', 'P_13', 'P_14', 'P_07', 'P_16', 'P_01', 'P_02', 'P_13', 'P_14', 'P_16', 'P_05', 'P_15', 'P_17']
PAIR = [('P_01', 'P_16'), ('P_14', 'P_07'), ('P_02', 'P_01'), ('P_13', 'P_13')]
stat = dict(placed=0, skipped=0)


def walker(path, x, y, f, u0, um, pair=None, k=None):
    if pair is None and k is None:
        pair = r.uniform() < 0.17
    if pair:
        A, Bk = PAIR[int(r.integers(len(PAIR)))]
        sc = float(r.uniform(0.98, 1.02))
        v = (spd(A) + spd(Bk)) / 2 * sc
        rad = 0.64
        offs = ((0.0, rad),)
    else:
        A = k or WK[int(r.integers(len(WK)))]
        sc = float(r.uniform(0.965, 1.035))
        v = spd(A) * sc
        offs = ((0.0, 0.33), (1.1, 0.30), (-1.15, 0.30)) if A in ('P_05', 'P_15') else ((0.0, 0.33),)
    s0 = path.near(x, y) - v * (f - F0)
    u = plan(path, s0, v, float(np.clip(u0, -um, um)), um, 0.33, offs, wob=0.5)
    if u is None:
        stat['skipped'] += 1
        return False
    p, h = frames(path, s0, v, u)
    D = np.stack(DP, 1)
    Rr = np.array(DR)
    CK = [(q, 0.31) for q in ((shift(p, h, 0.35, 0), shift(p, h, -0.35, 0.22)) if pair else (p,))] + (
        [(shift(p, h, 0, -1.1), 0.22), (shift(p, h, 0, 1.15), 0.22)] if len(offs) > 1 else []
    )
    for q, ra in CK:  # measure again after smoothing: reject any that touch people, objects or the camera
        e = np.linalg.norm(D - q[::DT][:T, None], axis=2) - Rr
        i, j, k_ = cell(q)
        c = np.where(CAM[F0:F1, 2] < 2.8, np.linalg.norm(q - CAM[F0:F1, :2], axis=1), 9)
        if e.min() < ra - 0.10 or np.where(k_, DM[i, j], 9).min() < ra - 0.13 or c.min() < 1.08:
            stat['skipped'] += 1
            return False
    if pair:
        for K, l, b in ((A, 0.35, 0.0), (Bk, -0.35, 0.22)):
            q = shift(p, h, l, b)
            emit(K, F0, X4(q, h + r.normal(0, 0.03)), sc)
            disc(q, h, 0.0, 0.31)
    else:
        emit(A, F0, X4(p, h), sc)
        disc(p, h, 0.0, 0.31)
        if len(offs) > 1:
            disc(p, h, -1.1, 0.28)
            disc(p, h, 1.15, 0.28)
    stat['placed'] += 1
    return True


def many(n, fn, tries=3):
    for _ in range(n):
        for _ in range(tries):
            if fn():
                break


lat = lambda: float(np.clip(r.normal(-1.5, 2.7), -6.2, 6.2))


def ew():
    x = float(r.uniform(-60, 300)) if r.uniform() < 0.78 else float(r.uniform(-360, -60))
    f = camx(max(x, -1)) if x > 5 else int(r.uniform(78, 88) * FPS)
    w = r.uniform() < 0.52
    return walker(EW if w else WE, x, 0, f, lat(), 6.3)


TS = [
    Path(q, 5.0)
    for q in (
        [(400, 1.5), (1.5, 1.5), (1.5, 360)],
        [(400, -1.0), (-1.0, -1.0), (-1.0, -680)],
        [(1.5, -680), (1.5, -1), (400, -1)],
        [(-640, -1.5), (-1.5, -1.5), (-1.5, -680)],
        [(-1.5, 360), (-1.5, 1.5), (-640, 1.5)],
        [(1.5, -680), (1.5, 1.5), (-640, 1.5)],
    )
]


def ns():
    y = (
        float(r.uniform(-190, 60))
        if r.uniform() < 0.72
        else float(r.choice([r.uniform(60, 340), r.uniform(-330, -190)]))
    )
    f = int(r.uniform(82, 97) * FPS)
    return walker(NS if r.uniform() < 0.5 else SN, 0, y, f, lat(), 6.3)


def turn():
    p = TS[int(r.integers(len(TS)))]
    t = r.uniform(-45, 45)
    q = p.at(np.array([p.near(0, 0) + t]))[0][0]
    return walker(p, q[0], q[1], int(r.uniform(80, 95) * FPS), float(r.normal(-0.5, 1.5)), 4.2)


GI = [
    Path(q, 9.0)
    for q in (
        [(345, 260), (345, 0), (-640, 0)],
        [(362, -260), (362, 0), (-640, 0)],
        [(-640, 0), (350, 0), (350, 260)],
        [(-640, 0), (368, 0), (368, -260)],
    )
]


def gate():
    p = GI[int(r.integers(4))]
    t = r.uniform(-120, 60) * (1 if p in GI[:2] else -1)
    q = p.at(np.array([p.near(330, 0) + t]))[0][0]
    return walker(p, q[0], q[1], int(r.uniform(50, 56) * FPS), float(r.normal(-0.6, 1.9)), 4.6)


def plaza():
    x = float(r.uniform(318, 416))
    y = float(r.uniform(-240, 240))
    d = r.uniform() < 0.5
    return walker(Path([(x, 300), (x, -330)] if d else [(x, -330), (x, 300)]), x, y, int(52 * FPS), 0.0, 2.5)


LN = []


def lane():
    """The back lane is only about fifty metres long and ends at a house: walk a straight stretch only around the time the camera passes."""
    f = np.arange(2380, min(2945, F1))
    k = str(r.choice(['P_01', 'P_02', 'P_13', 'P_14', 'P_16', 'P_07', 'P_05', 'P_17', 'P_13', 'P_14']))
    sc = float(r.uniform(0.96, 1.03))
    v = spd(k) * sc
    d = 1 if r.uniform() < 0.5 else -1
    x = float(r.uniform(-32.9, -27.6))
    y = float(r.uniform(-90, -44)) + d * v * (f - 2700)
    p = np.stack([x + 0.10 * np.sin(y * 0.35 + x * 9), y], 1)
    q = [p] if k != 'P_05' else [p, p + [0, 1.1], p - [0, 1.15]]
    for w in q:
        i, j, ok = cell(w)
        if (
            DM[i, j].min() < 0.36
            or np.where(CAM[f, 2] < 3.6, np.linalg.norm(w - CAM[f, :2], axis=1), 9).min() < 1.3
            or any(np.linalg.norm(w - o, axis=1).min() < 0.78 for o in LN)
        ):
            return False
    LN.extend(q)
    h = np.arctan2(np.gradient(p[:, 0]), -np.gradient(p[:, 1]))
    emit(k, 2380, X4(p, h), sc)
    return True


many(34, turn)
many(60, gate)
print('turning in at a door', stat, '%.0fs' % (time.time() - T0), flush=True)
many(370, ew)
print('east–west street', stat, '%.0fs' % (time.time() - T0), flush=True)
many(290, ns)
print('north–south street', stat, '%.0fs' % (time.time() - T0), flush=True)
many(70, plaza)
many(12, lane, 60)
print('back lanes', len(LN))
print('outside the market, back lanes', stat, '%.0fs' % (time.time() - T0), flush=True)
nm = len(OUT['kind'])


# ---------- Rest of the city: seen only from above, straight paths, just no collisions ----------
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


fbm = lambda x, y, o, s, g=0.5: sum(perlin(x * 2**i, y * 2**i, s + i) * g**i for i in range(o))


def zav(x, y):
    a = np.abs(x)
    return np.where(
        (a < 62) & (y < 5290), 0.45 * np.clip(1 - (x / 62) ** 2, 0, 1) + 0.10 * fbm(x * 0.12, y * 0.05, 4, 3), 0.0
    )


Q = []  # straight walkers: x y vx vy radius


def line(k, x, y, a, t, w, sc=1.0, rad=0.34, own=()):
    """At second t at (x,y), heading a; w = time window in which it appears"""
    v = spd(k) * sc * FPS if k in SPD or k[:2] != 'R_' else VB * FPS
    vx, vy = v * math.sin(a), -v * math.cos(a)
    m = np.array([x, y, vx, vy, rad])
    if Q and k[:2] == 'P_' and not own:
        A = np.array(Q)
        d = A[:, :2] - m[:2]
        e = A[:, 2:4] - m[2:4]
        tt = np.clip(-(d * e).sum(1) / np.maximum((e * e).sum(1), 1e-6), w[0] - t, w[1] - t)
        if (np.linalg.norm(d + e * tt[:, None], axis=1) - A[:, 4] - rad).min() < 0.02:
            return False
    f = np.arange(int(w[0] * FPS), int(w[1] * FPS))
    s = f / FPS - t
    px, py = x + vx * s, y + vy * s
    emit(k, int(f[0]), np.c_[px, py, zav(px, py) - 0.004, np.full(len(f), a)], sc)
    Q.append(m - np.array([vx * 0, vy * 0, 0, 0, 0]))
    return True


def party(kind, x, y, a, t, w, n):
    c, s = math.cos(a), math.sin(a)
    for i in range(n):
        u, v = x - 4.4 * i * s, y + 4.4 * i * c
        f = np.arange(int(w[0] * FPS), int(w[1] * FPS))
        V = VB * FPS
        q = f / FPS - t
        px, py = u + V * s * q, v - V * c * q
        Xb = np.c_[px, py, zav(px, py), np.full(len(f), a)]
        emit(kind, int(f[0]), Xb)
        [
            Q.append(np.array([u + e * -s * -1 * 0 - s * e * 1.0, v + c * e, V * s, -V * c, ra + 0.1]))
            for e, ra in BODY[kind]
        ]
        if i == 0:
            k = kind[2:]
            m = MAN[k] if k in MAN else (1.15, -0.7)
            mx, my = u + c * m[0] - s * m[1], v + s * m[0] + c * m[1]
            line('P_06', mx, my, a, t, w, 1.0, 0.34, own=(1,))
            emit('R_' + k, int(f[0]), Xb) if k in MAN else None
        else:
            emit('R_link', int(f[0]), Xb)


def folk(n, pos, ang, t, w, grp=(1, 1, 2, 2, 3)):
    c = 0
    for _ in range(n):
        x, y = pos()
        a = ang()
        g = int(r.choice(grp))
        k0 = str(
            r.choice(
                ['P_01', 'P_02', 'P_13', 'P_14', 'P_16', 'P_07', 'P_17', 'P_05', 'P_15'],
                p=[0.17, 0.17, 0.16, 0.15, 0.12, 0.1, 0.04, 0.05, 0.04],
            )
        )
        same = dict(P_01='P_16', P_16='P_01', P_14='P_07', P_07='P_14').get(k0, k0)
        for i in range(g):
            c += line(
                k0 if i % 2 == 0 else same,
                x + i * 0.74 * math.cos(a) + r.normal(0, 0.05),
                y + i * 0.74 * math.sin(a) + r.normal(0, 0.2),
                a,
                t,
                w,
            )
    return c


side = lambda s, lo, hi: float(r.choice([-1, 1]) * np.clip(abs(r.normal(s, s * 0.65)), lo, hi))
up = lambda sd=0.12: float(r.choice([0.0, math.pi]) + r.normal(0, sd))
w = (19, 39)  # Zhuque Avenue: the camera skims past around 28 s
for _ in range(15):
    x, y = float(r.uniform(-30, 30)), float(5230 - r.gamma(1.7, 420))
    a = 0.0 if x < 0 else math.pi
    k = str(r.choice(['A_camel', 'A_ox', 'A_donkey'], p=[0.45, 0.37, 0.18]))
    party(k, x, y, a, 28.0, w, int(r.integers(3, 8)) if k == 'A_camel' else int(r.integers(1, 3)) if k == 'A_ox' else 1)
n1 = folk(330, lambda: (side(24, 1, 48), float(5275 - r.gamma(1.7, 420))), up, 28.0, w)
n1 += folk(
    26,
    lambda: (float(r.uniform(-45, 45)), float(5250 - r.gamma(1.6, 330))),
    lambda: float(r.choice([-1, 1]) * H + r.normal(0, 0.35)),
    28.0,
    w,
)
w = (13, 29)  # Chengtian Gate Street and the cross avenue
for _ in range(7):
    x = float(r.uniform(-26, 26))
    party(
        str(r.choice(['A_ox', 'A_donkey', 'A_ox'])),
        x,
        float(r.uniform(5400, 6900)),
        0.0 if x < 0 else math.pi,
        21.0,
        w,
        1,
    )
n2 = folk(150, lambda: (side(17, 1, 38), float(r.uniform(5330, 7090))), up, 21.0, w, (1, 2, 2, 3, 4))
n2 += folk(
    60,
    lambda: (float(r.normal(0, 260)), float(r.uniform(6945, 7125))),
    lambda: float(r.choice([-1, 1]) * H + r.normal(0, 0.4)),
    19.0,
    w,
    (1, 2, 3, 4),
)
w = (29, 57)
n3 = 0  # cross streets inside wards, avenues between wards
for q in PL['wards']:
    if q['x1'] > 300 or q['x0'] < -2700 or not 3950 < q['y0'] < 5000:
        continue
    c = (q['y0'] + q['y1']) / 2
    tt = float(np.clip(36 + (-300 - (q['x0'] + q['x1']) / 2) / 150, 34, 52))
    n3 += folk(
        30,
        lambda: (float(r.uniform(q['x0'] + 20, q['x1'] - 20)), float(c + r.normal(0, 2.4))),
        lambda: float(r.choice([-1, 1]) * H + r.normal(0, 0.05)),
        tt,
        w,
        (1, 1, 2),
    )
    n3 += folk(
        16,
        lambda: (float((q['x0'] + q['x1']) / 2 + r.normal(0, 2.4)), float(r.uniform(q['y0'] + 20, q['y1'] - 20))),
        up,
        tt,
        w,
        (1, 1, 2),
    )
for x in (-677, -1475, -2629):
    n3 += folk(34, lambda: (x + float(r.normal(0, 9)), float(r.uniform(4300, 5250))), lambda: up(0.06), 45.0, w)
for y in (4640, 5256):
    n3 += folk(
        150,
        lambda: (float(r.uniform(-2650, -80)), y + float(r.normal(0, 8))),
        lambda: float(r.choice([-1, 1]) * H + r.normal(0, 0.06)),
        42.0,
        w,
    )
    [
        party(
            str(r.choice(['A_camel', 'A_ox', 'A_donkey'])),
            float(r.uniform(-2600, -150)),
            y + sg * 7,
            sg * H,
            42.0,
            w,
            int(r.integers(1, 5)),
        )
        for sg in (-1, 1, -1, 1, 1)
    ]
w = (118, 130)
n4 = folk(120, lambda: (HX - 327 + float(r.normal(0, 3.5)), float(r.uniform(4150, 5130))), up, 124.0, w) + folk(
    120,
    lambda: (float(r.uniform(-3630, -2745)), HY - 309 + float(r.normal(0, 3.5))),
    lambda: float(r.choice([-1, 1]) * H + r.normal(0, 0.05)),
    124.0,
    w,
)  # two more West Market streets, only visible during the climb
print(
    'main street',
    n1,
    'Imperial City',
    n2,
    'wards',
    n3,
    'the other two market streets',
    n4,
    '%.0fs' % (time.time() - T0),
)
# ---------- Check: closest pair among West Market walkers, and closest to the camera ----------
I = [i for i in range(nm) if OUT['kind'][i][:2] == 'P_' and len(OUT['X'][i]) == F1 - F0]
P = np.stack([OUT['X'][i][::DT, :2] for i in I], 1)
mv = np.array([OUT['kind'][i] not in IDLE for i in I])
bad = set()
mn = []
for k in range(P.shape[0]):
    from scipy.spatial import cKDTree

    for a, b in cKDTree(P[k]).query_pairs(0.5):
        if mv[a] or mv[b]:
            bad.add(a if mv[a] and OUT['kind'][I[a]] != 'P_06' else b)
cm = np.array(
    [
        np.where(CAM[F0:F1:DT, 2] < 2.6, np.linalg.norm(P[:, j] - CAM[F0:F1:DT, :2] - [HX, HY], axis=1), 9).min()
        for j in range(len(I))
    ]
)
bad |= set(np.flatnonzero(mv & (cm < 0.95)).tolist())
drop = {I[a] for a in bad if mv[a] and OUT['kind'][I[a]] != 'P_06'}
print('too close, removed', len(drop), 'closest to the camera', np.sort(cm)[:6].round(2))
keep = [i for i in range(len(OUT['kind'])) if i not in drop]
X = [OUT['X'][i] for i in keep]
o = np.r_[0, np.cumsum([len(x) for x in X])[:-1]]
np.savez(
    R + '/data/crowd24.npz',
    kind=np.array([OUT['kind'][i] for i in keep]),
    f0=np.array([OUT['f0'][i] for i in keep]),
    f1=np.array([OUT['f1'][i] for i in keep]),
    o=o,
    X=np.concatenate(X),
    ph=np.array([OUT['ph'][i] for i in keep]),
    sc=np.array([OUT['sc'][i] for i in keep], 'f'),
    col=np.array([OUT['col'][i] for i in keep], 'f'),
)
print('total', len(keep), 'walks', '%.0f MB' % (sum(x.nbytes for x in X) / 1e6), '%.0fs' % (time.time() - T0))

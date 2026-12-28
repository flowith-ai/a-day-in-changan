"""Place viewpoints: in the sky along the camera route, spaced about the height above ground; on the ground along streets and the crossroads, avoiding pedestrians and animals. Writes walk/points.json (for rendering) and walk/graph.json (for the web page).
Usage: .venv/bin/python walk/points.py"""

import numpy as np
import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(R)
Z = np.load('city/route.npz')
p = Z['p']
U = Z['u']
P = dict(np.load('data/crowd.npz'))
EYE = 1.72
STEP = float(os.environ.get('STEP', 1.25))
N = {}
E = set()


def tag(T):
    return 'm' if T < 600 else 'd' if T < 3560 else 'n'


def link(a, b):
    a != b and E.add((min(a, b), max(a, b)))


# —— In the sky ——
ds = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] / np.maximum(p[:, 2], 4.0)
S = np.cumsum(ds)


def air(a, b, must):
    K = sorted({a, b, *must})
    F = []
    for x, y in zip(K[:-1], K[1:]):
        n = max(1, int(np.ceil((S[y] - S[x]) / STEP - 1e-6)))
        F += [int(np.searchsorted(S, S[x] + (S[y] - S[x]) * i / n)) if i else x for i in range(n)]
    F.append(b)
    F = sorted(set(F))
    ids = []
    for f in F:
        i = f'f{f:04d}'
        N[i] = dict(p=[*map(float, p[f])], T=f, r=tag(f))
        ids.append(i)
    for x, y in zip(ids[:-1], ids[1:]):
        link(x, y)
    return ids


A = air(0, 1672, (130, 390, 540, 650, 780, 1040, 1300, 1560))
B = air(3075, 4158, (3250, 3510, 3900))
# at each sky stop, leave one step to each side for sideways flight
for f in (130, 390, 540, 650, 780, 1040, 1300, 3250, 3510, 3900):
    u = U[f] * [1, 1, 0]
    u /= np.linalg.norm(u)
    r = np.array([u[1], -u[0], 0])
    h = p[f, 2]
    for s, n in ((-1, 'l'), (1, 'r')):
        i = f'f{f:04d}{n}'
        N[i] = dict(p=[*map(float, p[f] + r * s * h * 0.85)], T=f, r=tag(f))
        link(f'f{f:04d}', i)
        L = A if f < 2000 else B
        k = L.index(f'f{f:04d}')
        [link(i, L[j]) for j in (k - 1, k + 1) if 0 <= j < len(L)]
# —— On the street ——
RAD = lambda n: 1.75 if n.startswith(('A_', 'R_')) else 0.62


def crowd(T):
    on = np.flatnonzero((P['f0'] <= T) & (P['f1'] > T))
    X = P['X'][P['o'][on] + T - P['f0'][on]]
    return X[:, :2], np.array([RAD(k) for k in P['kind'][on]])


C = {}


def clear(q, T):
    if T not in C:
        C[T] = crowd(T)
    X, r = C[T]
    return float((np.linalg.norm(X - np.asarray(q)[None, :2], axis=1) - r).min())


def spot(q, T, side, keep=0.95, lim=1.7):
    """Pick a nearby spot clear of people: the original first, then sideways and forward/back"""
    best = None
    side = np.array(side, float)
    fw = np.array([-side[1], side[0]])
    for a in np.arange(0, lim + 0.01, 0.2):
        for s in ((0,) if a == 0 else (-1, 1)):
            for b in (0, -0.5, 0.5, -1.0, 1.0):
                c = np.array(q[:2]) + side * a * s + fw * b
                d = clear(c, T)
                cost = a + abs(b) * 0.8 + max(0, keep - d) * 2.2 + max(0, 0.45 - d) * 9
                if best is None or cost < best[0]:
                    best = (cost, c, d)
    return best[1], best[2]


SEG = [
    ('a', 1772, -2690, -2792),
    ('b', 1900, -2792, -2862),
    ('c', 2050, -2862, -2940),
    ('d', 2220, -2940, -3002),
]  # area name, moment at which people freeze, from where to where
gap = 4.4
prev = A[-1]
low = []


def add(i, q, T, r):
    N[i] = dict(p=[float(q[0]), float(q[1]), EYE], T=T, r=r)
    return i


for nm, T, x0, x1 in SEG:
    n = int(round((x0 - x1) / gap))
    X = [x0 - (x0 - x1) * (i + 0.5) / n for i in range(n)]
    X[int(np.argmin(abs(np.array(X) - p[T, 0])))] = p[T, 0]
    for j, x in enumerate(X):
        y = np.interp(-x, -p[1650:2400, 0], p[1650:2400, 1])
        q, d = spot((x, y), T, (0, 1))
        i = add(f'{nm}{j:02d}', q, T, nm)
        link(prev, i)
        prev = i
        low.append((i, d))
T = 2440
G = (
    {}
)  # crossroads: a grid of points, each of the four streets can be walked for a stretch; in the last side street people freeze at 2860


def cell(k, q, T, side=(1, 0), lim=1.5, r='x'):
    q, d = spot(q, T, side, lim=lim)
    if d < 0.3:
        print('dropped', k, np.round(q, 1), round(d, 2))
        return
    i = f'{r}{k}'
    add(i, q, T, r)
    low.append((i, d))
    return i


XS = np.linspace(-3006.2, -3031.4, 7)
YS = [4801.2, 4797.4, 4793.6, 4789.8]
XS[int(np.argmin(abs(XS - p[T, 0])))] = p[T, 0]
for a, x in enumerate(XS):
    for b, y in enumerate(YS):
        i = cell(f'{a}{b}', (x, y), T)
        i and G.__setitem__((a, b), i)
for (a, b), i in G.items():
    [link(i, G[k]) for k in ((a + 1, b), (a, b + 1), (a + 1, b + 1), (a + 1, b - 1)) if k in G]
near = lambda q, I: min(I, key=lambda i: np.hypot(N[i]['p'][0] - q[0], N[i]['p'][1] - q[1]))
link(prev, near(N[prev]['p'], G.values()))
link(
    prev, sorted(G.values(), key=lambda i: np.hypot(N[i]['p'][0] - N[prev]['p'][0], N[i]['p'][1] - N[prev]['p'][1]))[1]
)


def arm(r, T, Q, side):
    last = None
    for n, q in enumerate(Q):
        i = cell(f'{n:02d}', q, T, side, 1.7, r)
        if not i:
            continue
        if last:
            link(last, i)
        else:
            [
                link(i, j)
                for j in sorted(
                    G.values(), key=lambda j: np.hypot(N[i]['p'][0] - N[j]['p'][0], N[i]['p'][1] - N[j]['p'][1])
                )[:2]
            ]
        last = i
    return last


arm('w', T, [(-3036 - 4.3 * n, 4794.6) for n in range(7)], (0, 1))
arm('n', T, [(-3024.3, 4805.6 + 4.3 * n) for n in range(7)], (1, 0))
yy = [4785.6 - 4.2 * n for n in range(8)]
yy[int(np.argmin(abs(np.array(yy) - p[2860, 1])))] = p[2860, 1]
end = arm('s', 2860, [(np.interp(-y, -p[2650:3075, 1], p[2650:3075, 0]), y) for y in yy], (1, 0))
link(end, B[0])
for i, q in dict(a10=(1.15, 1.05), s01=(-1.0, 0.9), x03=(0, 0.6), x21=(0.4, 0.4), x11=(-0.5, 0)).items():
    N[i]['p'] = (
        np.asarray(N[i]['p'], float) + [*q, 0]
    ).tolist()  # these sat against a load, a tree trunk or a person; moved a step or two away
add('k0', (-3031.2, 4784.6), 2640, 's')
link('k0', 'x63')  # facing the blank banner, with nobody in the way
# the film passes exactly here at frame 2640: same place, same moment, so stopping there shows that very picture; four steps then lead around the people to the banner
N['s00'].update(p=[*map(float, p[2640])], T=2640)
[add(i, q, 2640, 's') for i, q in dict(y1=(-3026.4, 4786.8), y2=(-3028.2, 4787.0), y3=(-3029.9, 4786.6)).items()]
W_ = ['s00', 'y1', 'y2', 'y3', 'k0']
[link(x, y) for x, y in zip(W_[:-1], W_[1:])]
[link(x, y) for x, y in (('y2', 'x53'), ('y3', 'x63'), ('y1', 'x43'))]
print('aerial', len(A) + len(B) + 20, 'street', len(low), 'tightest', sorted((round(d, 2), i) for i, d in low)[:8])
Q = {}
for i, n in N.items():
    Q.setdefault(n['r'], {'far': 0 if n['r'] in 'mdn' else 1500, 'points': {}})['points'][i] = [
        *np.round(n['p'], 3).tolist(),
        n['T'],
    ]
json.dump({'areas': Q}, open('walk/points.json', 'w'), ensure_ascii=False, indent=0)
json.dump(dict(E=sorted(E), N=N), open('walk/graph.json', 'w'), ensure_ascii=False)

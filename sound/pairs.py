import numpy as np
from scipy.spatial import cKDTree

rt = np.load('city/route.npz')
P = rt['p'].astype(float)
U = rt['u'].astype(float)
FM = {'P_13', 'P_14', 'P_18'}
KID = {'P_16'}
HU = {'P_06', 'P_08'}
Z = np.load('data/crowd.npz', allow_pickle=True)
KD = Z['kind']
F0 = Z['f0']
F1 = Z['f1']
O = Z['o']
X = Z['X']
E = np.append(O[1:], len(X))
isP = np.array([k[:2] == 'P_' for k in KD])
F = np.arange(54 * 30, 110 * 30, 5)
C = P[F]


def tr(i):
    j = np.clip(F - F0[i], 0, E[i] - O[i] - 1)
    p = X[O[i] + j][:, :3].astype(float)
    ok = (F >= F0[i]) & (F < F1[i])
    return p, ok


ID = np.flatnonzero(isP)
T = np.full((len(ID), len(F), 3), np.nan)
for q, i in enumerate(ID):
    p, ok = tr(i)
    T[q, ok] = p[ok]
D = np.sqrt(((T + [0, 0, 1.5] - C[None]) ** 2).sum(2))
dm = np.nanmin(np.where(np.isnan(D), 1e9, D), 1)
near = np.flatnonzero(dm < 30)


def groups():
    G = []
    m = len(F) // 2
    par = {q: q for q in near}

    def f(a):
        while par[a] != a:
            a = par[a]
        return a

    for k in (0, m, len(F) - 1, len(F) // 4, 3 * len(F) // 4):
        ok = near[~np.isnan(T[near, k, 0])]
        t = cKDTree(T[ok, k, :2])
        for a, b in t.query_pairs(1.7):
            a, b = ok[a], ok[b]
            d = np.linalg.norm(T[a, :, :2] - T[b, :, :2], axis=1)
            d = d[~np.isnan(d)]
            if len(d) > 10 and d.max() < 2.6 and np.ptp(d) < 1.2:
                par[f(a)] = f(b)
    g = {}
    for q in near:
        g.setdefault(f(q), []).append(q)
    return [v for v in g.values() if len(v) > 1]


G = groups()
if __name__ == '__main__':
    print(
        'people walking within 30 m', len(near), 'groups walking together', len(G), 'total', sum(map(len, G)), 'people'
    )
    R = []
    for v in G:
        d = np.where(np.isnan(D[v]), 1e9, D[v]).min(0)
        k = d.argmin()
        t = F[k] / 30
        ah = ((T[v[0]] - C) * np.c_[U[F][:, :2], 0 * F]).sum(1)
        vis = (ah > 1) & (d < 14)
        R.append(
            (
                t,
                d.min(),
                [f'{KD[ID[q]]}#{ID[q]}' for q in v],
                [round(float(z), 1) for z in (F[vis][[0, -1]] / 30 if vis.any() else (0, 0))],
            )
        )
    print('groups between 54 and 78 s', sum(r[0] < 78 for r in R), 'within 6 m', sum(r[0] < 78 and r[1] < 6 for r in R))
    for r in sorted(R):
        if r[0] >= 76 and r[1] < 12:
            print('%.1f s nearest %.1f m' % r[:2], r[2], 'within 14 m ahead', r[3])

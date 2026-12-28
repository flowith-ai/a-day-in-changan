"""Grade as frames are rendered: measure brightness → frames with 8 s measured on both sides are graded along the whole-film exposure curve and saved. Run repeatedly; finished ones are not redone.
Usage: NP=5 .venv/bin/python tools/develop.py [watch]"""

import os
import sys
import time
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day as D
import grade as G
from multiprocessing import Pool

R = G.R
T = ['ga', 'gb', 'gc']
OUT = f'{R}/out/film'
LG = f'{OUT}/exposure.npz'
NF = 4159
os.makedirs(OUT, exist_ok=True)


def need(f):
    t = f / D.FPS
    w = [1.0, 0.0, 0.0]
    for i, (a, b) in enumerate(D.CUT):
        x = float(np.clip((t - a) / (b - a), 0, 1))
        w[i + 1] = w[i] * x if i == 0 else w[1] * x
        w[i] = w[i] * (1 - x)
    return [T[i] for i, x in enumerate(w) if x > 0]


def have():
    S = {t: {int(os.path.basename(x)[:5]) for x in glob.glob(f'{R}/out/{t}/[0-9]*.npz') if 'part' not in x} for t in T}
    now = time.time()
    return np.array([all(f in S[t] for t in need(f)) for f in range(NF)])


def once(P):
    H = have()
    old = dict(zip(*np.load(LG).values())) if os.path.exists(LG) else {}
    N = [f for f in range(NF) if H[f] and f not in old]
    if N:
        for i in range(0, len(N), 120):
            q = N[i : i + 120]
            old.update(zip(q, P.map(D.m, [(f, T, {}) for f in q], chunksize=4)))
            F = sorted(old)
            np.savez(LG + '.tmp.npz', np.array(F), np.array([old[f] for f in F]))
            os.replace(LG + '.tmp.npz', LG)
    F = sorted(old)
    L = np.array([old[f] for f in F])
    br = np.flatnonzero(np.diff(F) > 1) + 1 if F else []
    J = []
    for seg in np.split(np.arange(len(F)), br):
        if len(seg) < 9:
            continue
        a, b = F[seg[0]], F[seg[-1]]
        E = G.adapt(L[seg], {**G.LOOK, 'fps': float(D.FPS), 'step': 1.0})
        for f, e in zip(range(a, b + 1), E):
            if (a == 0 or f - a >= 240) and (b == NF - 1 or b - f >= 240) and not os.path.exists(f'{OUT}/{f:05d}.jpg'):
                J.append((f, T, {}, e, f'{OUT}/{f:05d}.jpg'))
    if J:
        P.map(D.g, J, chunksize=24)
    print(
        time.strftime('%T'),
        'rendered',
        int(H.sum()),
        'newly metered',
        len(N),
        'newly graded',
        len(J),
        'graded in total',
        len(glob.glob(f'{OUT}/[0-9]*.jpg')),
        flush=True,
    )
    return H.all() and not J and not N


if __name__ == '__main__':
    with Pool(int(os.environ.get('NP', 5))) as P:
        while not once(P) and len(sys.argv) > 1:
            time.sleep(240)

"""Leaves and distant crowds have depth that is broken into single grains, and walking smears them into streaks. This finds the broken-up parts and gives each clump one smooth depth, so a whole tree crown moves together.
Usage: .venv/bin/python walk/leaves.py viewpoint_folder [name ...]   rewrites z.webp in place and records leaf:1 in _.json so it never runs twice
"""

import sys
import os
import json
import numpy as np
from PIL import Image
from multiprocessing import Pool
import cv2

N = 512
PAD = 48


def dirs(f, s, t):  # same as cube() in walk.js
    o = np.ones_like(s)
    return [(o, -t, -s), (-o, -t, s), (s, o, t), (s, -o, -t), (s, -t, o), (-s, -t, -o)][f]


def look(x, y, z):  # direction to face and pixel
    a = np.stack([abs(x), abs(y), abs(z)])
    m = a.argmax(0)
    M = a.max(0)
    f = np.where(m == 0, np.where(x > 0, 0, 1), np.where(m == 1, np.where(y > 0, 2, 3), np.where(z > 0, 4, 5)))
    s = np.choose(f, [-z, z, x, x, x, -x]) / M
    t = np.choose(f, [-y, -y, z, -z, -y, -y]) / M
    g = lambda q: np.clip(((q + 1) / 2 * N).astype(int), 0, N - 1)
    return f, g(t), g(s)


_g = (np.arange(-PAD, N + PAD) + 0.5) / N * 2 - 1
_s, _t = np.meshgrid(_g, _g)
IDX = [look(*dirs(f, _s, _t)) for f in range(6)]


def soft(v, dbg=None):
    v = v.astype('f4')
    out = v.copy()
    M = []
    K = lambda a, b: np.ones((a, b), 'u1')
    for f in range(6):
        p = v[IDX[f]]
        E = []
        for ax in (0, 1):
            a, b = np.roll(p, 1, ax), np.roll(p, -1, ax)
            top = np.maximum(np.maximum(a, b), p)
            E.append((abs(a + b - 2 * p) > 0.07 * top + 3).astype('u1'))
        ok = [1 - q for q in E]
        op = lambda q, k: cv2.morphologyEx(q, cv2.MORPH_OPEN, k)
        # solid things stay as they are: walls, banners and people are blocks; poles, trunks and eaves are long strips; so is a large patch of sky
        solid = ((op(ok[0], K(17, 1)) | op(ok[1], K(1, 17))) & (p > 0)) | op(ok[0] & ok[1], K(9, 9))
        d = cv2.boxFilter(np.maximum(E[0], E[1]).astype('f4'), -1, (13, 13))
        m = ((d > 0.36) & (solid == 0)).astype('u1')
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K(5, 5)) & (1 - solid)
        m = op(m, K(5, 5))
        big = cv2.boxFilter(m.astype('f4'), -1, (31, 31)) > 0.3
        m = m & big.astype('u1')
        w = ((p > 0) & (m > 0)).astype('f4')
        s = 6.0
        q = cv2.GaussianBlur(p * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-4)
        r = np.where(m > 0, q, p)[PAD:-PAD, PAD:-PAD]
        out[f] = r
        M.append(m[PAD:-PAD, PAD:-PAD])
    return np.clip(np.round(out), 0, 8191).astype('u2'), np.array(M)


def one(a):
    root, n = a
    d = f'{root}/{n}'
    j = json.load(open(f'{d}/_.json'))
    if j.get('leaf'):
        return n, 'done already'
    z = np.asarray(Image.open(f'{d}/z.webp')).astype('u2').reshape(6, N, N, 3)
    v, m = soft(z[..., 0] * 256 + z[..., 1])
    o = np.zeros((6 * N, N, 3), 'u1')
    q = v.reshape(-1, N)
    o[..., 0] = q >> 8
    o[..., 1] = q & 255
    Image.fromarray(o).save(f'{d}/z.tmp.webp', lossless=True, quality=80, method=5, exact=True)
    os.replace(f'{d}/z.tmp.webp', f'{d}/z.webp')
    j['leaf'] = 1
    json.dump(j, open(f'{d}/_.json', 'w'))
    return n, round(float(m.mean()), 3), os.path.getsize(f'{d}/z.webp') // 1024


if __name__ == '__main__':
    root = sys.argv[1]
    A = sys.argv[2:] or sorted(os.listdir(root))
    with Pool(int(os.environ.get('NP', 3))) as P:
        for r in P.imap_unordered(one, [(root, a) for a in A if os.path.exists(f'{root}/{a}/_.json')]):
            print(*r, flush=True)

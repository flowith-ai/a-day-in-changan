"""Graded faces + depth → web images. Per viewpoint: l.avif (six faces stacked vertically, 768) s.avif (512, phones) h0–5.avif (2048) m0–5.avif (1024, phones) z.webp (depth, lossless)
Usage: NP=3 .venv/bin/python walk/encode.py gradeddir web_viewpoint_dir [point ...]"""

import sys
import os
import json
import numpy as np
from PIL import Image
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leaves import soft

Image.MAX_IMAGE_PIXELS = None


def one(a):
    src, out, n = a
    d = f'{out}/{n}'
    os.makedirs(d, exist_ok=True)
    F = [Image.open(f'{src}/{n}/{i}.png').convert('RGB') for i in range(6)]
    N = F[0].width
    sv = lambda im, f, q: im.save(f'{d}/{f}', quality=q, speed=5, subsampling='4:2:0', max_threads=3)

    def strip(k):
        o = Image.new('RGB', (k, k * 6))
        [o.paste(f.resize((k, k), Image.LANCZOS) if k != N else f, (0, i * k)) for i, f in enumerate(F)]
        return o

    sv(strip(768), 'l.avif', 56)
    sv(strip(512), 's.avif', 52)
    for i, f in enumerate(F):
        sv(f if N == 2048 else f.resize((2048, 2048), Image.LANCZOS), f'h{i}.avif', 58)
        sv(f.resize((1024, 1024), Image.LANCZOS), f'm{i}.avif', 56)
    m = np.load(f'{src}/{n}/depth.npz')
    z = m['z']
    k = float(np.percentile(z, 0.02))
    v = np.clip(np.round(8191 * k / np.maximum(z, k)), 0, 8191).astype('u2')
    v[z >= 5.9e4] = 0
    p = m['p']
    leaf = float(p[2]) < 14
    if leaf:
        v = soft(v)[0]  # leaves in the street move as one clump, see leaves.py
    # distant parallax is invisible even after a step: drop the useless low bits to shrink the image
    o = np.zeros((6 * 512, 512, 3), 'u1')
    q = v.reshape(-1, 512)
    o[..., 0] = q >> 8
    o[..., 1] = q & 255
    Image.fromarray(o).save(f'{d}/z.webp', lossless=True, quality=80, method=5, exact=True)
    json.dump(
        dict(
            **({'leaf': 1} if leaf else {}),
            p=[round(float(p[0]), 3), round(float(p[2]), 3), round(-float(p[1]), 3)],
            T=int(m['T']),
            k=round(k, 4),
        ),
        open(f'{d}/_.json', 'w'),
    )
    return (
        n,
        {f: os.path.getsize(f'{d}/{f}') // 1024 for f in ('l.avif', 's.avif', 'z.webp')},
        sum(os.path.getsize(f'{d}/h{i}.avif') for i in range(6)) // 1024,
        sum(os.path.getsize(f'{d}/m{i}.avif') for i in range(6)) // 1024,
    )


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    A = sys.argv[3:] or sorted(x for x in os.listdir(src) if os.path.exists(f'{src}/{x}/depth.npz'))
    A = [a for a in A if sys.argv[3:] or not os.path.exists(f'{out}/{a}/_.json')]
    with Pool(int(os.environ.get('NP', 3))) as P:
        for r in P.imap_unordered(one, [(src, out, a) for a in A]):
            print(*r, flush=True)

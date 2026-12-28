"""Panorama passes → the same grade as the film at the same moment → six cube faces (right left up down front back, WebGL order and orientation) + depth.
Usage: NP=2 .venv/bin/python walk/develop.py srcdir outdir [area_point ...] [preview]      preview = also write a small equirectangular preview
"""

import sys
import os
import glob
import json
import inspect
import subprocess
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + '/tools')
os.chdir(R)
import day as D
import grade as G
import camera as C
import cv2
from PIL import Image
from multiprocessing import Pool

cv2.setNumThreads(4)


# the grading code computed per-pixel direction and distance for a forward-facing camera; here it covers all directions, and depth is already straight-line distance
def patch():
    s = inspect.getsource(G)
    s = s.replace("/np.maximum(D@(d['u']/np.linalg.norm(d['u'])).astype('f4'),1e-3)", "").replace(
        "/np.maximum(D@u.astype('f4'),1e-3)", ""
    )
    s = s.replace("s*36/float(d['lens'])/s.shape[1]", "s*2*np.pi/s.shape[1]")
    assert "D@(d['u']" not in s and 'D@u' not in s
    ns = {'__name__': 'grade_panorama', '__file__': G.__file__}
    exec(compile(s, 'grade_panorama', 'exec'), ns)

    def rays(p, u, lens, h, w):
        a = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
        e = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
        return np.stack(
            [
                np.sin(a)[None] * np.cos(e)[:, None],
                np.cos(a)[None] * np.cos(e)[:, None],
                np.repeat(np.sin(e)[:, None], w, 1),
            ],
            -1,
        ).astype('f4')

    ns['rays'] = rays
    t = inspect.getsource(C.develop).replace('u=w/1920', "u=p['u']")
    assert "p['u']" in t
    nc = dict(C.__dict__)
    exec(t, nc)
    return ns, nc['develop']


NS, DEV = patch()
F_, Y_ = np.load(R + '/city/exposure.npz').values()
E_ = G.adapt(Y_, {**G.LOOK, 'fps': 30.0, 'step': 1.0})


# in the street you see people up close: faces in full sun and white walls must keep their detail, so hold the highlights down and open the shade a little
def NEAR(c):
    return dict(local=0.5, hi=2.0, hsat=0.2, shadow=0.42, ev=c.get('ev', 0.08) + 0.22)


def faces(img, n, interp):
    """Equirectangular → cube faces. Directions: GL (x,y,z) = world (east, up, south)"""
    h, w = img.shape[:2]
    t = (np.arange(n) + 0.5) / n * 2 - 1
    s, t = np.meshgrid(t.astype('f4'), t.astype('f4'))
    o = np.ones_like(s)
    q = []
    for g in ((o, -t, -s), (-o, -t, s), (s, o, t), (s, -o, -t), (s, -t, o), (-s, -t, -o)):
        X, Y, Z = g
        r = np.sqrt(X * X + Y * Y + Z * Z)
        a = np.arctan2(X, -Z)
        e = np.arcsin(Y / r)
        u = (a / (2 * np.pi) + 0.5) * w - 0.5
        v = (0.5 - e / np.pi) * h - 0.5
        q.append(cv2.remap(img, u.astype('f4'), v.astype('f4'), interp, borderMode=cv2.BORDER_WRAP))
    return q


def one(a):
    src, out, n, look = a
    f = f'{src}/{n}'
    m = dict(np.load(f + '.npz'))
    T = int(m['T'])
    c = cv2
    os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
    import OpenEXR

    ch = OpenEXR.File(f + '.exr', separate_channels=True).channels()
    d = {k: np.stack([ch[f'{k}.{x}'].pixels for x in 'RGB'], -1) for k in ('sun', 'sky', 'air')}
    d['alpha'] = ch['alpha.A'].pixels
    z = np.load(f + '.depth.npy')
    d['depth'] = G.fill(z.astype('f4'), d['alpha'])
    d.update(p=m['p'], u=np.array([0, 1.0, 0]), lens=np.float32(18.0), baked=m['baked'], az=m['az'], el=m['el'])
    i = 0 if T < 600 else 1 if T < 3560 else 2
    par = D.par(T / 30)
    q = {
        **G.LOOK,
        **{k: v for k, v in par.items() if k in G.LOOK},
        **D.SEG[i],
        'az': float(m['az']),
        'el': float(m['el']),
    }
    x = NS['merge'](d, q)
    h, w, _ = x.shape
    pad = w // 16
    x = np.concatenate([x[:, -pad:], x, x[:, :pad]], 1)
    cam = {k: v for k, v in par.items() if k not in G.LOOK}
    im = DEV(
        x,
        **{
            **cam,
            'g': float(np.exp(E_[T])),
            'seed': T,
            'vig': 0.0,
            'ca': 0.0,
            'noise': cam.get('noise', 0.012) * 0.45,
            'u': w / 360 / (1920 / 65.5),
            **(NEAR(cam) if m['p'][2] < 14 else {}),
        },
    )[:, pad:-pad]
    os.makedirs(f'{out}/{n}', exist_ok=True)
    N = w // 4
    for k, g in enumerate(faces(im, N, cv2.INTER_CUBIC)):
        Image.fromarray(g).save(f'{out}/{n}/{k}.png', compress_level=1)
    zz = np.minimum(d['depth'], 6e4).astype('f4')
    np.savez_compressed(
        f'{out}/{n}/depth.npz', z=np.stack(faces(zz, 512, cv2.INTER_NEAREST)).astype('f4'), p=m['p'], T=T
    )
    if look:
        Image.fromarray(im).resize((2400, 1200), 3).save(f'{out}/{n}/preview.jpg', quality=90)
    return n


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    A = sys.argv[3:]
    look = 'preview' in A
    A = [a for a in A if a != 'preview'] or sorted(
        os.path.basename(f)[:-4] for f in glob.glob(src + '/*.npz') if 'part' not in f
    )
    A = [a for a in A if look or not os.path.exists(f'{out}/{a}/depth.npz')]
    with Pool(int(os.environ.get('NP', 2))) as P:
        for n in P.imap_unordered(one, [(src, out, a, look) for a in A]):
            print('graded', n, flush=True)

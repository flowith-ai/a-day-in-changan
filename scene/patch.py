"""The ground on the West Market south street only reached 90 m from the crossroads while the city ground starts at 94.5 m, leaving a 4.5 m gap that showed sky at grazing angles. Patch it here. hook=patch in film.py."""

import bpy
import os
import pickle
import sys
import numpy as np

sys.path.insert(0, 'scene')
import look
import ground as G
import moat
import trench


def grid(me):
    n = len(me.vertices)
    co = np.empty(n * 3, 'f')
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    y0 = co[:, 1].min()
    e = co[co[:, 1] < y0 + 1e-3]
    e = e[np.argsort(e[:, 0])]
    _, (TN, TE) = pickle.load(open(look.ROOT + '/data/block.pkl', 'rb'))
    X = e[:, 0].astype(float)
    Y = np.linspace(-95.2, float(y0), 53)
    x, y = np.meshgrid(X, Y, indexing='ij')
    H = G.height(x, y, TN, TE) - moat.cut(x, y)
    H += (e[:, 2] - H[:, -1])[:, None] * np.clip(1 - (y0 - y) / 1.2, 0, 1)  # exact match at the seam
    s = np.clip((-91.2 - y) / 3.0, 0, 1)
    s = s * s * (3 - 2 * s)
    return x, y, H * (1 - s) + 0.004 * s, e  # ease southward down to the city ground (height 0)


def apply(F=None):
    o = bpy.data.objects['街面_南']
    x, y, H, e = grid(o.data)
    me = trench.mesh('街面_南_补', x, y, H, o.data.materials[0])
    q = bpy.data.objects.new('街面_南_补', me)
    q.matrix_world = o.matrix_world.copy()
    bpy.context.scene.collection.objects.link(q)
    print('patch', len(me.vertices), o.data.materials[0].name, flush=True)


def frame(f):
    pass


if __name__ == '__main__':
    with bpy.data.libraries.load(trench.OUT, link=False) as (a, b):
        b.objects = [n for n in a.objects if n.startswith('新_街面_南')]
    for q in b.objects:
        if '裙边' in q.name:
            continue
        x, y, H, e = grid(q.data)
        print(
            q.name,
            'edge points',
            len(e),
            'x',
            x.min(),
            x.max(),
            'y0',
            y.max(),
            'largest seam offset',
            np.abs(H[:, -1] - e[:, 2]).max(),
            'height',
            H.min(),
            H.max(),
            'height north of the seam',
            e[:, 2].min(),
            e[:, 2].max(),
            'row-to-row offset',
            np.abs(np.diff(H, axis=1)).max(0).round(3)[-14:],
            'south end',
            H[:, 0].min(),
            H[:, 0].max(),
        )

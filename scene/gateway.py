"""Market gate passage: rows of posts on ground sills along both sides, carrying bearer beams and crossbeams, boards on top, rammed earth filled up to the platform top (Tang post-and-lintel gate construction).
Model: tools/bl.sh scene/gateway.py  → data/gateways.blend; load: apply() places it on the eight market gates following each gate tower.
"""

import bpy
import os
import sys
import math
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MP = {
    '料_brick': '灰砖.001',
    '料_wood_red': '木_土朱.001',
    '料_woodend': '木_端头.001',
    '料_plank_br': '木_褐板.001',
    '料_rammed': '墙_夯土.001',
    '料_lime': '墙_白灰.001',
}


def make():
    sys.path.insert(0, R + '/lib')
    import mb as B
    from mb import MB, beam, wall

    class A(dict):
        def __missing__(s, k):
            s[k] = bpy.data.materials.new('料_' + k)
            return s[k]

    M = A()
    B.seed(77)
    m = MB()
    Y = np.linspace(-4.50, 4.50, 9)
    w = 'wood_red'
    for s in (-1, 1):
        beam(m, (s * 3.90, -4.62, 0.09), (s * 3.90, 4.62, 0.09), 0.34, 0.22, w)  # ground sill
        for y in Y:
            beam(
                m, (s * 3.875, y, 0.18), (s * 3.875, y, 5.16), 0.27, 0.27, w, up=(0, 1, 0), ch=0.012, warp=0.002
            )  # passage posts
        beam(m, (s * 3.86, -4.60, 5.30), (s * 3.86, 4.60, 5.30), 0.36, 0.30, w)  # bearer beam
    for s in (-1, 1):
        wall(
            m,
            min(s * 3.985, s * 4.7),
            max(s * 3.985, s * 4.7),
            -4.63,
            4.63,
            -0.1,
            5.98,
            'rammed',
            step=0.45,
            amp=0.012,
            edge=0.02,
        )  # earth fill behind the posts, overlapping the platforms
    for y in Y:
        beam(m, (-4.35, y, 5.68), (4.35, y, 5.68), 0.32, 0.46, w, ch=0.014, warp=0.002)  # crossbeams
    for i, x in enumerate(np.arange(-4.2, 4.21, 0.30)):
        beam(m, (x, -4.56, 5.945), (x, 4.56, 5.945), 0.292, 0.06, 'plank_br', seg=1.5)  # roof boarding
    wall(
        m, -4.5, 4.5, -4.57, 4.57, 5.97, 6.385, 'rammed', step=0.45, amp=0.012, edge=0.03
    )  # fill earth to the platform top
    o = m.build('市门道', M)
    # gate tower: a ground sill around the base; a thin core inside the wall panels to close gaps (local dimensions follow the 17×7.4×3.3 library tower, scaled the same as it when placed)
    q = MB()
    W, D, h = 17, 7.4, 3.3
    wall(
        q,
        -W / 2 - 0.42,
        W / 2 + 0.42,
        -D / 2 - 0.36,
        D / 2 + 0.36,
        -0.42,
        0.03,
        'brick',
        step=0.5,
        amp=0.008,
        edge=0.02,
    )  # brick plinth, set into the platform top
    for a, b in (
        ((-W / 2 - 0.2, D / 2), (W / 2 + 0.2, D / 2)),
        ((-W / 2 - 0.2, -D / 2), (W / 2 + 0.2, -D / 2)),
        ((-W / 2, -D / 2), (-W / 2, D / 2)),
        ((W / 2, -D / 2), (W / 2, D / 2)),
    ):
        beam(q, (*a, 0.06), (*b, 0.06), 0.30, 0.20, w)
    wall(q, -W / 2, W / 2, D / 2 - 0.02, D / 2 + 0.02, 0.02, h - 0.06, 'lime', step=0.8, amp=0, edge=0, var=0.5)
    for s in (-1, 1):
        wall(
            q,
            s * W / 2 - 0.02,
            s * W / 2 + 0.02,
            -D / 2,
            D / 2,
            0.02,
            h - 0.06,
            'lime',
            step=0.8,
            amp=0,
            edge=0,
            var=0.5,
        )
    p = q.build('市门楼芯', M)
    bpy.data.libraries.write(R + '/data/gateways.blend', {o.data, p.data}, fake_user=True)
    print('gateway', len(o.data.vertices), len(p.data.vertices))


def apply():
    with bpy.data.libraries.load(R + '/data/gateways.blend') as (a, b):
        b.meshes = ['市门道', '市门楼芯']
    for me in b.meshes:
        for i, m in enumerate(me.materials):
            if m:
                me.materials[i] = bpy.data.materials[MP[m.name.split('.')[0]]]
    P = bpy.data.objects['城楼_01_阵'].data
    n = 0
    col = bpy.context.scene.collection.objects
    for i, v in enumerate(P.vertices):
        if abs(v.co.z - 6.4) > 0.01:
            continue
        rz = P.attributes['rot'].data[i].vector[2]
        s = P.attributes['scl'].data[i].vector
        n += 1
        o = bpy.data.objects.new('市门道', b.meshes[0])
        o.location = (v.co.x, v.co.y, 0)
        o.rotation_euler[2] = rz
        col.link(o)
        o = bpy.data.objects.new('市门楼芯', b.meshes[1])
        o.location = v.co
        o.rotation_euler[2] = rz
        o.scale = (s[0], s[1], s[2])
        col.link(o)
    print('market gateways', n, flush=True)


if __name__ == '__main__':
    make()

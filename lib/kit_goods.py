"""Hard shop goods -> kit/goods.blend. Without arguments, rebuilds from scratch and writes docs/goods.md. Goods are split by trade into kit_goods_{pot,food,spice,wood}.py"""

import bpy
import numpy as np
import os
import sys
import time
import importlib
import kit_wares as K
import kit_goods_lib as L

for n in ('pot', 'food', 'spice', 'wood'):
    if os.path.exists(f'{K.ROOT}/lib/kit_goods_{n}.py'):
        importlib.import_module('kit_goods_' + n)


def build(names=None):
    """names: list of collection name prefixes; None=all. Returns [(name, trade, place, note, face count, low, high)]"""
    out = []
    for i, (nm, tr, pl, nt, f, k) in enumerate(L.REG):
        if names and not any(nm.startswith(x) for x in names):
            continue
        t = time.time()
        m = K.M()
        f(m, k, np.random.default_rng(sum(ord(c) * (j + 3) for j, c in enumerate(nm))))
        c = bpy.data.collections.new(nm)
        bpy.context.scene.collection.children.link(c)
        m.build(nm[2:], c)
        V = m.allv()
        out.append((nm, tr, pl, nt, m.tris(), V.min(0), V.max(0)))
        print(nm, m.tris(), np.round(V.min(0), 2), np.round(V.max(0), 2), '%.1fs' % (time.time() - t), flush=True)
    return out


def table(out):
    s = [
        '# 货物清单',
        '',
        '`kit/goods.blend` 里的集合。尺寸是宽×深×高（米），原点在落地中心、正面朝 -Y；“挂着”的原点就是挂点，货往下垂。架上：深≤0.32、高≤0.45；柜台：深≤0.55。',
        '',
        '| 集合名 | 哪一行 | 适合放在哪 | 是什么 | 宽×深×高 | 三角面 |',
        '|---|---|---|---|---|---|',
    ]
    for nm, tr, pl, nt, n, a, b in out:
        d = b - a
        s.append(
            f'| {nm} | {tr} | {pl}{"，挂点到底 %.2f m"%-a[2] if "挂" in pl else ""} | {nt} | {d[0]:.2f}×{d[1]:.2f}×{d[2]:.2f} | {n/1e4:.1f} 万 |'
        )
    open(K.ROOT + '/docs/goods.md', 'w').write('\n'.join(s) + '\n')


if __name__ == '__main__':
    import look
    import kit_animals as A

    look.reset()
    out = build()
    table(out)
    A.save(K.ROOT + '/kit/goods.blend')
    print('TOTAL', len(out), sum(o[4] for o in out))

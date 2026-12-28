"""Download Poly Haven models: python3 -I tools/ph_model.py name1 name2 ... -> assets/goods/ph/<name>/{m.gltf,…} (1k textures), and record the source"""

import sys
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {'User-Agent': 'asset-fetch/1.0'}


def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=90).read()


def one(n):
    d = f'{r}/assets/goods/ph/{n}'
    if not n.replace('_', '').isalnum():
        return n, 0
    os.makedirs(d, exist_ok=True)
    g = json.loads(get('https://api.polyhaven.com/files/' + n))['gltf']['1k']['gltf']
    L = [('m.gltf', g['url'])] + [(k, v['url']) for k, v in g['include'].items()]
    tot = 0
    for k, u in L:
        p = os.path.normpath(os.path.join(d, k))
        if not p.startswith(d + os.sep) or not u.startswith('https://dl.polyhaven.org/'):
            raise SystemExit('bad path ' + k + ' ' + u)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            open(p, 'wb').write(get(u))
        tot += os.path.getsize(p)
    return n, round(tot / 1e6, 1)


with ThreadPoolExecutor(6) as ex:
    R = list(ex.map(one, sys.argv[1:]))
I = json.load(open(r + '/assets/ph/models.json'))
md = r + '/CREDITS.md'
s = open(md).read()
with open(md, 'a') as f:
    for n, t in R:
        print(n, t, 'MB')
        if f'/a/{n})' not in s:
            f.write(
                f"| 货物模型 | {n} | {', '.join(I[n].get('authors',{}))} | CC0 | [polyhaven](https://polyhaven.com/a/{n}) |\n"
            )

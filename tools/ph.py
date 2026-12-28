"""Download Poly Haven textures: python3 -I tools/ph.py resolution name1 name2 ... -> assets/ph/tex/<name>/<diff|nor|rough|disp>.jpg, and record the source"""

import sys
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = {'User-Agent': 'asset-fetch/1.0'}


def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=60).read()


res = sys.argv[1]
MAP = dict(diff=['Diffuse', 'diff', 'diffuse'], nor=['nor_gl'], rough=['Rough', 'rough'], disp=['Displacement', 'disp'])


def one(n):
    d = f'{r}/assets/ph/tex/{n}'
    os.makedirs(d, exist_ok=True)
    J = json.loads(get('https://api.polyhaven.com/files/' + n))
    got = []
    for k, ks in MAP.items():
        for q in ks:
            if q in J:
                f = J[q].get(res) or J[q]['1k']
                e = 'jpg' if 'jpg' in f else 'png'
                if not os.path.exists(f'{d}/{k}.{e}'):
                    open(f'{d}/{k}.{e}', 'wb').write(get(f[e]['url']))
                got.append(k)
                break
    return n, got


with ThreadPoolExecutor(8) as ex:
    R = list(ex.map(one, sys.argv[2:]))
I = json.load(open(r + '/assets/ph/textures.json'))
md = r + '/CREDITS.md'
s = open(md).read()
with open(md, 'a') as f:
    for n, g in R:
        print(n, g, I[n].get('dimensions'))
        if f'/a/{n})' not in s:
            f.write(
                f"| 贴图 | {n} | {', '.join(I[n].get('authors',{}))} | CC0 | [polyhaven](https://polyhaven.com/a/{n}) |\n"
            )

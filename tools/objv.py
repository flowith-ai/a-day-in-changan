"""Look up licences and thumbnails of some model classes in Objaverse: python3 -I tools/objv.py class1 class2 ...
Keeps only CC0 / CC-BY (commercial use, attribution required); thumbnails go to out/ov/, the list to assets/objaverse/pick.json
"""

import gzip
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

r = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = r + '/assets/objaverse/'
t = r + '/out/ov/'
os.makedirs(t, exist_ok=True)
os.makedirs(a + 'meta', exist_ok=True)
L = json.load(gzip.open(a + 'lvis.json.gz'))
P = json.load(gzip.open(a + 'paths.json.gz'))
want = {u: c for c in sys.argv[1:] for u in L[c] if u in P}


def get(u, f):
    if not os.path.exists(f):
        b = urllib.request.urlopen(
            urllib.request.Request(u, headers={'User-Agent': 'asset-fetch/1.0'}), timeout=30
        ).read()
        open(f, 'wb').write(b)


sh = sorted({P[u].split('/')[1] for u in want})


def meta(s):
    f = a + 'meta/' + s + '.json.gz'
    try:
        get(f'https://huggingface.co/datasets/allenai/objaverse/resolve/main/metadata/{s}.json.gz', f)
        d = json.load(gzip.open(f))
    except Exception as e:
        print('meta', s, repr(e)[:60])
        return {}
    return {u: d[u] for u in want if u in d}


with ThreadPoolExecutor(8) as ex:
    M = {u: m for d in ex.map(meta, sh) for u, m in d.items()}
f = a + 'pick.json'
pick = json.load(open(f)) if os.path.exists(f) else {}
ok = []
for u, m in M.items():
    if m['license'] not in ('by', 'cc0'):
        continue
    th = [x for x in m['thumbnails']['images'] if 200 <= x['width'] <= 700] or m['thumbnails']['images']
    pick[u] = dict(
        cat=want[u],
        name=m['name'],
        lic=m['license'],
        author=m['user']['displayName'],
        url=m['viewerUrl'],
        faces=m['faceCount'],
        anim=m.get('animationCount'),
        path=P[u],
        like=m.get('likeCount'),
    )
    ok.append((u, th[0]['url']))


def th(x):
    try:
        get(x[1], t + want[x[0]].split('_(')[0] + '_' + x[0][:6] + '.jpg')
    except Exception as e:
        print('thumb', x[0][:6], repr(e)[:50])


with ThreadPoolExecutor(8) as ex:
    list(ex.map(th, ok))
json.dump(pick, open(f, 'w'), ensure_ascii=False, indent=1)
print(len(want), 'candidates with a usable licence', len(ok))

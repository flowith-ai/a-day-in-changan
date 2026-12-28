import re
import os
import json
import time
import html
import urllib.request
from concurrent.futures import ThreadPoolExecutor as T

D = 'out/sound/raw/'
UA = {'User-Agent': 'Mozilla/5.0'}
ids = [m for m in re.findall(r'freesound\.org/people/[^/]+/sounds/(\d+)/', open('CREDITS.md').read())]
ids += [
    x
    for x in re.findall(
        r"'(\d{5,6})'",
        open('sound/mix.py').read()
        + open('sound/sources.py').read()
        + open('sound/voices.json').read().replace('"', "'"),
    )
]
miss = [i for i in dict.fromkeys(ids) if not os.path.exists(D + i + '.mp3')]
print(len(set(ids)), 'missing', len(miss), miss, flush=True)


def g(i):
    for k in range(4):
        try:
            h = (
                urllib.request.urlopen(urllib.request.Request(f'https://freesound.org/s/{i}/', headers=UA), timeout=25)
                .read()
                .decode('utf8', 'ignore')
            )
            m = re.search(r'data-mp3="([^"]+)"', h)
            if not m or 'publicdomain/zero' not in h:
                return f'{i} licence or preview not as expected'
            b = urllib.request.urlopen(
                urllib.request.Request(m.group(1).replace('-lq', '-hq'), headers=UA), timeout=120
            ).read()
            open(D + i + '.part', 'wb').write(b)
            os.rename(D + i + '.part', D + i + '.mp3')
            return f'{i} {len(b)//1000} KB'
        except Exception as e:
            x = e
            time.sleep(8 * (k + 1))
    return f'{i} failed {str(x)[:60]}'


with T(3) as p:
    for r in p.map(g, miss):
        print(r, flush=True)

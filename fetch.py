#!/usr/bin/env python3
"""Fetch the large files that do not live in the repository.

  python3 fetch.py city        the finished city, its people and textures, needed to render (about 3.4 GB)
  python3 fetch.py kit         the building, tree, cloth, goods, people and animal kits, to rebuild the city (about 1.9 GB)
  python3 fetch.py film        the finished film
  python3 fetch.py fonts       the two brush typefaces, to redraw the signs and the rubbed map (OFL 1.1)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = 'https://github.com/flowith-ai/a-day-in-changan/releases/download/v1.0.0/'
FONTS = 'https://raw.githubusercontent.com/google/fonts/main/ofl/'
SUMS = json.loads((ROOT / 'checksums.json').read_text())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def get(url: str, to: Path) -> Path:
    want = SUMS.get(url.rsplit('/', 1)[-1])
    if to.is_file() and to.stat().st_size and (not want or digest(to) == want):
        return to
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(to.name + '.part')
    for tries in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            break
        except OSError as e:
            if tries == 2:
                raise SystemExit(f'Could not download {url}: {e}')
    if want and digest(part) != want:
        part.unlink()
        raise SystemExit(f'{to.name} does not match its checksum. Nothing was kept.')
    part.replace(to)
    print(to.relative_to(ROOT), f'{to.stat().st_size / 1e6:.0f} MB', flush=True)
    return to


def unpack(name: str):
    """Archives hold paths relative to the repository."""
    done = ROOT / 'out' / (name + '.done')
    if done.is_file() and done.read_text() == SUMS.get(name, ''):
        return
    pack = get(RELEASE + name, ROOT / 'out' / name)
    with tarfile.open(pack) as t:
        for m in t.getmembers():
            if not (m.isfile() or m.isdir()) or not (ROOT / m.name).resolve().is_relative_to(ROOT):
                raise SystemExit('Unexpected path in the archive.')
        t.extractall(ROOT)
    pack.unlink()
    done.write_text(SUMS.get(name, ''))


def city():
    get(RELEASE + 'city.blend', ROOT / 'data/city.blend')
    for name in ('scene.tar', 'textures.tar'):
        unpack(name)


def kit():
    for name in ('kit.tar', 'textures.tar'):
        unpack(name)


def film():
    get(RELEASE + 'a-day-in-changan.mp4', ROOT / 'film.mp4')


def fonts():
    get(FONTS + 'lxgwwenkaitc/LXGWWenKaiTC-Bold.ttf', ROOT / 'assets/fonts/LXGWWenKaiTC-Bold.ttf')
    get(FONTS + 'yujiboku/YujiBoku-Regular.ttf', ROOT / 'assets/fonts/YujiBoku-Regular.ttf')


if __name__ == '__main__':
    todo = {f.__name__: f for f in (city, kit, film, fonts)}
    if len(sys.argv) < 2 or any(a not in todo for a in sys.argv[1:]):
        raise SystemExit(__doc__.strip())
    for a in sys.argv[1:]:
        todo[a]()

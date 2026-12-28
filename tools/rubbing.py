"""Ink rubbing of a stone-carved map of Chang'an: cut the surveyed plan as lines, rub it onto a sheet of paper and lay it in the city ground coordinates (1 pixel = 2.5 m).
Outputs data/map/map.npy (ink on paper 0–1, lettering reads correctly seen from the north) and data/map/seal.npy (vermilion seal α).
"""

import json
import os
import sys
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = R + '/data/map/'
FONT = R + '/assets/fonts/YujiBoku-Regular.ttf'
S = 2.5
X0, X1, Y0, Y1 = -15000, 10000, -6000, 17000  # metres
W, H = int((X1 - X0) / S), int((Y1 - Y0) / S)
TR = dict(
    zip(
        '宁义怀丰贤待阳长寿会轨归辅颁寿崇贞乐禄业开兰宣务兴晋济宁胜安升龙庆靖昌大宫门图东西凤阙国亲来严启远达',
        '寧義懷豐賢待陽長壽會軌歸輔頒壽崇貞樂祿業開蘭宣務興晉濟寧勝安昇龍慶靖昌大宮門圖東西鳳闕國親來嚴啓遠達',
    )
)
tr = lambda s: ''.join(TR.get(c, c) for c in s)


def px(x, y):
    return ((np.asarray(x) - X0) / S, (Y1 - np.asarray(y)) / S)  # north up


def noise(h, w, cell, rng):
    return cv2.resize(
        rng.normal(size=(max(2, int(h / cell) + 2), max(2, int(w / cell) + 2))).astype('f4'),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )


def carve():
    """Carved line: width wavers freehand, corners overshoot slightly"""
    A = np.zeros((H, W), 'u1')
    rng = np.random.default_rng(7)
    P = json.load(open(R + '/city/plan.json'))
    Q = 16

    def seg(x0, y0, x1, y1, w):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(L / 40))
        t = np.linspace(0, 1, n)
        nx, ny = -(y1 - y0) / L, (x1 - x0) / L
        j = np.cumsum(rng.normal(0, 0.5, n))
        j -= np.linspace(j[0], j[-1], n)
        j = np.clip(j, -5, 5)
        a, b = px(x0 + (x1 - x0) * t + nx * j, y0 + (y1 - y0) * t + ny * j)
        for i in range(n - 1):
            cv2.line(
                A,
                (int(a[i] * Q), int(b[i] * Q)),
                (int(a[i + 1] * Q), int(b[i + 1] * Q)),
                255,
                max(1, int(round((w + rng.normal(0, w * 0.12)) / S))),
                cv2.LINE_AA,
                4,
            )

    def box(x0, x1, y0, y1, w, gap=(), e=3):  # gap: openings per side (side, centre, half width)
        for s, (a, b, c, d) in enumerate(((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0))):
            g = sorted((q, h) for (k, q, h) in gap if k == s)
            L = math.hypot(c - a, d - b)
            u = ((c - a) / L, (d - b) / L)
            at = -e
            cuts = []
            for q, h in g:
                t = (q - a) * u[0] if u[0] else (q - b) * u[1]
                cuts.append((t - h, t + h))
            for lo, hi in sorted(cuts) + [(L + e, None)]:
                if lo > at:
                    seg(a + u[0] * at, b + u[1] * at, a + u[0] * lo, b + u[1] * lo, w)
                at = hi if hi else at

    def text(
        s, x, y, h, vertical=True, sp=1.06
    ):  # h: character height (m); reads correctly from the north, vertical text top to bottom = south to north, so rotate the whole block 180°
        p = int(h / S * 3)
        f = ImageFont.truetype(FONT, p)
        n = len(s)
        c = int(p * sp)
        I = Image.new('L', ((c, c * n) if vertical else (c * n, c)), 0)
        d = ImageDraw.Draw(I)
        for i, ch in enumerate(s):
            d.text(
                (c / 2, c * (i + 0.5)) if vertical else (c * (n - i - 0.5), c / 2), ch, font=f, fill=255, anchor='mm'
            )
        I = np.array(I.rotate(180).resize((I.width // 3, I.height // 3), Image.LANCZOS))
        u, v = px(x, y)
        u, v = int(u - I.shape[1] / 2), int(v - I.shape[0] / 2)
        A[v : v + I.shape[0], u : u + I.shape[1]] = np.maximum(A[v : v + I.shape[0], u : u + I.shape[1]], I)

    G = P['gates']
    o = P['outer']
    gs = []
    for n, x, y in G:
        if y == 0:
            gs.append((0, x, 55 if n != '明德门' else 90))
        elif abs(x) > 4800:
            gs.append((1 if x > 0 else 3, y, 55))
    for d, w in ((0, 20), (42, 9)):
        box(o['x0'] - d, o['x1'] + d, o['y0'] - d, o['y1'] + d, w, gs)
    for n, x, y in G:  # city gate: a pier on each side
        if y == 0 or abs(x) > 4800:
            for s in (-1, 1):
                a = 80 if n != '明德门' else 115
                (
                    seg(x + s * a, y - 70, x + s * a, y + 45, 12)
                    if y == 0
                    else seg(x - (70 if x < 0 else 45), y + s * a, x + (45 if x < 0 else 70), y + s * a, 12)
                )
            text(tr(n), x if y == 0 else x * 1.045 + (-60 if x < 0 else 60), y - 250 if y == 0 else y, 150)
    for w in P['wards']:
        if w['name'] in ('兴庆',):
            continue
        if w['name'] == '永嘉':
            w = {**w, 'y0': 6612}
        x0, x1, y0, y1 = w['x0'], w['x1'], w['y0'], w['y1']
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ew = '东西横街' in w['cross'] or '二门' in w['cross'] or '两门' in w['cross']
        g = [(1, cy, 16), (3, cy, 16)] + ([] if ew else [(0, cx, 16), (2, cx, 16)])
        box(x0 + 8, x1 - 8, y0 + 8, y1 - 8, 10, g)
        nm = tr(w['name'].split('·')[0])
        h = min(150, (y1 - y0) * 0.23, (x1 - x0) * 0.23)
        r = h * (len(nm) * 0.53 + 0.12)
        for q in (-1, 1):
            seg(cx + q * h * 0.62, cy, x1 - 60 if q > 0 else x0 + 60, cy, 5.5)
            if not ew:
                seg(cx, cy + q * r, cx, y1 - 60 if q > 0 else y0 + 60, 5.5)
        text(nm, cx, cy, h)
    for m in P['markets']:
        x0, x1, y0, y1 = m['x0'], m['x1'], m['y0'], m['y1']
        tx = [x0 + (x1 - x0) * t for t in (1 / 3, 2 / 3)]
        ty = [y0 + (y1 - y0) * t for t in (1 / 3, 2 / 3)]
        box(
            x0,
            x1,
            y0,
            y1,
            14,
            [(0, t, 14) for t in tx] + [(2, t, 14) for t in tx] + [(1, t, 14) for t in ty] + [(3, t, 14) for t in ty],
        )
        for t in tx:
            [seg(t + s, y0 + 20, t + s, y1 - 20, 5) for s in (-9, 9)]
        for t in ty:
            [seg(x0 + 20, t + s, x1 - 20, t + s, 5) for s in (-9, 9)]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        u, v = px(cx, cy)
        A[int(v - 150 / S) : int(v + 150 / S), int(u - 95 / S) : int(u + 95 / S)] = 0
        text(tr(m['name']), cx, cy, 170)
    for m in P['palaces']:
        if 'poly' in m:
            p = m['poly']
            [seg(*p[i], *p[(i + 1) % len(p)], 14) for i in range(len(p))]
            cx, cy = np.mean(p, 0)
            text(tr(m['name']), cx, cy, 300)
        else:
            x0, x1, y0, y1 = (m[k] for k in ('x0', 'x1', 'y0', 'y1'))
            box(
                x0,
                x1,
                y0,
                y1,
                14,
                [(0, (x0 + x1) / 2, 50), (2, (x0 + x1) / 2, 50)] if m['name'] in ('皇城', '宫城') else [],
            )
            text(tr(m['name']), (x0 + x1) / 2, (y0 + y1) / 2, 300)
            if m['name'] == '皇城':  # street grid inside the Imperial City
                for i in range(1, 7):
                    y = y0 + (y1 - y0) * i / 7
                    [seg(x0 + 90, y, -330, y, 4.5), seg(330, y, x1 - 90, y, 4.5)]
                for q in (-900, -520, 520, 900):
                    seg(q, y0 + 60, q, y1 - 60, 4.5)
            if m['name'] == '宫城':
                [seg(q, y0 + 20, q, y1 - 20, 9) for q in (-560, 560)]
    for q in (-75, 75):
        seg(q, 30, q, 5290, 7)  # Zhuque Avenue
    text(tr('朱雀街'), 0, 2640, 120)
    a = np.linspace(0, 2 * np.pi, 60)
    r = 1 + 0.13 * np.sin(3 * a + 1) + 0.08 * np.sin(5 * a)
    cx, cy = 4300, 330  # Qujiang
    p = np.c_[cx + 360 * r * np.cos(a), cy + 300 * r * np.sin(a)]
    [seg(*p[i], *p[i + 1], 7) for i in range(59)]
    text(tr('長安圖'), -6700, 4300, 1150)  # title carved in the blank area west of the city
    return A


def rub():
    A = carve().astype('f4') / 255
    rng = np.random.default_rng(3)
    h, w = A.shape
    b = cv2.GaussianBlur(A, (0, 0), 1.1)
    e = noise(h, w, 3, rng) * 0.10 + noise(h, w, 9, rng) * 0.10 + noise(h, w, 40, rng) * 0.05
    L = np.clip((b + e * np.minimum(1, b * 5) - 0.34) / 0.22, 0, 1)  # uneven cuts, ink seeps in a little
    pad = noise(h, w, 55, rng) * 0.5 + noise(h, w, 130, rng) * 0.6 + noise(h, w, 700, rng) * 0.7
    grain = noise(h, w, 1.6, rng)
    ink = 0.045 + 0.020 * pad + 0.018 * np.clip(grain, -1, 3)  # ink dabbed on by the rubbing pad
    pit = noise(h, w, 4.5, rng) + 0.9 * noise(h, w, 28, rng) + 0.8 * noise(h, w, 260, rng)
    st = np.clip((pit - 4.0) / 0.8, 0, 1) * 0.62  # stone pitting
    cr = np.zeros((h, w), 'f4')  # stone cracks
    for _ in range(9):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        th = rng.uniform(0, 6.28)
        P = [(x, y)]
        for _ in range(rng.integers(120, 360)):
            th += rng.normal(0, 0.16)
            x += 9 * math.cos(th)
            y += 9 * math.sin(th)
            P.append((x, y))
        cv2.polylines(cr, [np.int32(np.array(P) * 16)], False, 1.0, 1, cv2.LINE_AA, 4)
    cr = np.clip(cv2.GaussianBlur(cr, (0, 0), 1.0) * 1.5 * (1 + 0.8 * noise(h, w, 30, rng)) - 0.25, 0, 0.7)
    fold = np.zeros((h, w), 'f4')  # several sheets joined and once folded: seams and creases
    for x in (-9000, -2050, 4900):
        fold[:, int((x - X0) / S) - 1 : int((x - X0) / S) + 2] += 1
    for y in (-1200, 3450, 8100, 12700):
        fold[int((Y1 - y) / S) - 1 : int((Y1 - y) / S) + 2, :] += 1
    fold = cv2.GaussianBlur(fold, (0, 0), 1.6) * np.clip(0.6 + 0.5 * noise(h, w, 60, rng), 0, 1.4)
    paper = 0.80 + 0.03 * noise(h, w, 220, rng) + 0.03 * grain
    T = np.maximum(np.maximum(L, st), cr)
    wet = np.clip(0.5 + 0.5 * noise(h, w, 420, rng), 0, 1)
    v = (np.clip(ink, 0.012, 0.2) + 0.06 * fold) * (1 - T) + paper * T * (0.86 + 0.14 * wet)
    return np.clip(v, 0, 1).astype('f4')


def seal(n=1024):
    """Vermilion seal: a square intaglio seal with the flowith.io logo and lettering; uneven seal paste, chipped edges"""
    B = cv2.imread(
        os.path.expanduser('~/Documents/longfu-caisson/celestial-caisson/renderer/page/brand.png'), cv2.IMREAD_UNCHANGED
    )
    r, g = B[:, :, 2].astype('f4') / 255, B[:, :, 1].astype('f4') / 255
    m = np.clip((np.maximum(r, g) - 0.5) * 12 * 3 + 0.5, 0, 1)
    u = B.shape[1] / 247.852
    k = int(52.8 * u + 6 * u + 1.5 * u)
    mark, word = m[:, :k], m[:, k:]

    def crop(a):
        y, x = np.where(a > 0.5)
        return a[y.min() : y.max() + 1, x.min() : x.max() + 1]

    mark, word = crop(mark), crop(word)
    I = np.zeros((n, n), 'f4')

    def put(a, wd, cx, cy):
        h = int(a.shape[0] * wd / a.shape[1])
        a = cv2.resize(a, (int(wd), h), interpolation=cv2.INTER_AREA)
        y, x = int(cy - h / 2), int(cx - wd / 2)
        I[y : y + h, x : x + int(wd)] = np.maximum(I[y : y + h, x : x + int(wd)], a)

    put(mark, n * 0.44, n * 0.5, n * 0.36)
    put(word, n * 0.76, n * 0.5, n * 0.735)
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:n, 0:n].astype('f4')
    q = np.maximum(abs(xx - n / 2), abs(yy - n / 2))
    d = n * 0.455 - (
        (np.clip(abs(xx - n / 2) - n * 0.40, 0, None) ** 2 + np.clip(abs(yy - n / 2) - n * 0.40, 0, None) ** 2) ** 0.5
        + n * 0.40 * 0
        + np.where(q < n * 0.40, q, n * 0.40)
    )
    body = np.clip(
        (
            d
            + 5 * noise(n, n, 120, rng)
            + 1.6 * noise(n, n, 22, rng)
            + 0.8 * noise(n, n, 6, rng)
            - 16 * np.clip(noise(n, n, 60, rng) - 1.5, 0, 1.5)
        )
        / 3
        + 0.5,
        0,
        1,
    )
    I = np.clip((cv2.GaussianBlur(I, (0, 0), 1.5) + 0.06 * noise(n, n, 5, rng) - 0.42) / 0.2, 0, 1)
    tone = np.clip(
        0.955
        + 0.05 * noise(n, n, 60, rng)
        + 0.045 * noise(n, n, 4, rng)
        - 0.5 * np.clip(noise(n, n, 3, rng) + 0.6 * noise(n, n, 90, rng) - 2.2, 0, 1),
        0,
        1,
    )
    return (body * (1 - I) * tone).astype('f4')


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True)
    v = rub()
    s = seal()
    enc = lambda a: (np.sqrt(np.clip(a, 0, 1)) * 255 + 0.5).astype(
        'u1'
    )  # store as square root: keeps the gradations in the ink
    for n, a, k in (('map', v, 7), ('seal', s[::-1, ::-1].copy(), 6)):
        for i in range(k):
            np.save(f'{O}{n}{i}.npy', enc(a))
            a = cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    cv2.imwrite(
        O + 'map_preview.png',
        (cv2.resize(v[::-1, ::-1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) ** (1 / 1.0) * 255).astype(
            'u1'
        ),
    )
    cv2.imwrite(
        O + 'seal_preview.png', np.dstack([(0.8 * (1 - s) + c * s) * 255 for c in (0.12, 0.15, 0.70)]).astype('u1')
    )
    print(v.shape, v.mean())

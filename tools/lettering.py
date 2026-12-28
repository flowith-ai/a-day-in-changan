"""Lettering for the flags, banners and signboards along the streets. The text follows the goods in each shop; brush lettering on cloth: heavy start, dry finish, sun-faded, each one written separately.
Evidence: Wei Yingwu's poem on a tavern describes Chang'an taverns in the Tianbao era: "coloured banners with silver lettering invite honoured guests", so coloured banners get silver-white characters and plain cloth gets ink; the scale guild, clothing shops, the Persian warehouse and the Dou family inn are all recorded by Tang writers as being in the West Market (Taiping Guangji, juan 243, 452, 16). The rest are inferred from the goods sold.
Usage: .venv/bin/python tools/lettering.py   reads out/t/inst.json (position of every flag and goods item), writes assets/zi/<flag>.png, signboard .png files and cells.json
"""

import json
import math
import collections
import numpy as np
import pickle
import os
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = R + '/assets/zi/'
HX, HY = -3024.3, 4794.6
FT = R + '/assets/fonts/'
Y = FT + 'YujiBoku-Regular.ttf'
W = FT + 'LXGWWenKaiTC-Bold.ttf'
from fontTools.ttLib import TTFont

YC = set(TTFont(Y, lazy=True).getBestCmap())


def glyph(c, px, r):
    """One character: slightly tilted and uneven in size, edges feathered where ink bleeds into the weave, dry at the end of strokes"""
    n = int(px * 1.36)
    im = Image.new('L', (n, n), 0)
    f = ImageFont.truetype(Y if ord(c) in YC else W, int(px * r.uniform(0.97, 1.05)))
    b = f.getbbox(c)
    ImageDraw.Draw(im).text(((n - b[2] - b[0]) / 2, (n - b[3] - b[1]) / 2), c, font=f, fill=255)
    im = im.rotate(r.normal(0, 1.6), Image.BICUBIC)
    a = np.asarray(im, 'f') / 255
    k = px / 160
    dx, dy = [gf(r.normal(size=a.shape), 9 * k) * 52 * k for _ in (0, 1)]
    g = np.mgrid[0:n, 0:n].astype('f')
    a = mc(a, [g[0] + dy, g[1] + dx], order=1)
    a = gf(a, 1.5 * k)
    nz = gf(r.normal(size=a.shape), 1.1 * k)
    nz /= nz.std()
    a = np.clip((a + nz * 0.09 - 0.47) * 5 + 0.5, 0, 1)
    dry = gf(r.normal(size=a.shape), (1.2 * k, 9 * k))
    dry /= dry.std()
    lo = gf(r.normal(size=a.shape), 30 * k)
    lo /= lo.std()
    g2 = np.linspace(-0.6, 0.7, n)[:, None] + lo * 0.55
    return a * (1 - 0.55 * np.clip((dry - 0.75) * 1.5, 0, 1) * np.clip(g2, 0, 1))


def cell(t, w, h, r, spec, ppm, horiz=False):
    """A column of characters on a w×h metre flag. spec=(top margin, character size, spacing)"""
    A = np.zeros((int(h * ppm), int(w * ppm)), 'f')
    top, sz, gap = spec
    for i, c in enumerate(t):
        g = glyph(c, int(sz * ppm), r)
        n = len(g)
        cx = w / 2 if not horiz else w / 2 + ((len(t) - 1) / 2 - i) * (sz + gap)
        cy = top + sz / 2 + i * (sz + gap) if not horiz else h / 2
        x0 = int((cx + r.normal(0, 0.006)) * ppm - n / 2)
        y0 = int((cy + r.normal(0, 0.004)) * ppm - n / 2)
        a0, b0 = max(0, y0), max(0, x0)
        a1, b1 = min(A.shape[0], y0 + n), min(A.shape[1], x0 + n)
        A[a0:a1, b0:b1] = np.maximum(A[a0:a1, b0:b1], g[a0 - y0 : a1 - y0, b0 - x0 : b1 - x0])
    f = gf(r.normal(size=A.shape), 0.10 * ppm)
    f /= f.std() + 1e-6
    st = gf(r.normal(size=A.shape), (0.25 * ppm, 0.012 * ppm))
    st /= st.std() + 1e-6
    return np.clip(A * np.clip(r.uniform(0.80, 0.97) + 0.07 * f - 0.10 * np.clip(st - 0.8, 0, 1), 0, 1), 0, 1)


TX = dict(
    绢=['絹行', '帛肆', '彩帛', '衣肆', '繒綵', '素絹'],
    毯=['氈毯', '氈帳', '毛褐'],
    粮=['米麥', '粟米', '白米', '麥麨'],
    陶=['瓷器', '陶器', '瓦器'],
    酒=['沽酒', '清酒', '酒', '美酒'],
    食=['胡餅', '食店', '果子', '湯餅'],
    香=['香藥', '藥', '沉香', '生藥'],
    铁=['鐵器', '銅器', '秤行', '銅鏡'],
    木=['竹木', '木器', '鞍轡', '車具'],
)
TX['-'] = [
    '酒',
    '絹行',
    '藥',
    '米麥',
    '衣肆',
    '秤行',
    '帛肆',
    '香藥',
    '胡餅',
    '靴行',
    '油',
    '漆器',
    '鞍轡',
    '果子',
    '銀器',
    '紙筆',
    '瓷器',
    '鐵器',
    '食店',
    '彩帛',
    '氈毯',
    '木器',
    '針線',
    '燈油',
]
FAM = ['張家', '王家', '李家', '趙家', '劉家', '裴家', '杜家', '韋家', '何家', '康家', '安家', '石家']
TAIL = dict(绢='絹', 毯='氈', 粮='米', 陶='瓷', 酒='酒', 食='餅', 香='藥', 铁='鐵', 木='鞍')
SZ = dict(
    C_banner_01=(0.50, 1.45),
    C_banner_02=(0.40, 2.1),
    C_banner_03=(0.54, 1.7),
    C_banner_04=(0.52, 1.24),
    C_banner_05=(0.62, 1.15),
)
COL = 6


def spec(k, n):
    if k == 'C_banner_01':
        return {1: (0.42, 0.40, 0), 2: (0.25, 0.39, 0.06), 3: (0.17, 0.32, 0.045)}[n]
    if k == 'C_banner_02':
        return {2: (0.42, 0.31, 0.12), 3: (0.30, 0.31, 0.10), 4: (0.20, 0.31, 0.07)}[n]
    if k == 'C_banner_03':
        return {1: (0.14, 0.42, 0), 2: (0.055, 0.305, 0.015)}[n]
    if k == 'C_banner_04':
        return {1: (0.10, 0.42, 0), 2: (0.10, 0.42, 0.20)}[n]
    return {1: (0.33, 0.46, 0), 2: (0.12, 0.41, 0.06)}[n]


if __name__ == '__main__':
    P = json.load(open(R + '/out/t/inst.json'))
    G = []
    CL = dict(pot='陶', wine='酒', food='食', bean='粮', spice='香', iron='铁', copper='铁', wood='木')
    for n, x, y, *_ in P:
        t = (
            '绢'
            if n.startswith(('C_bolts', 'C_hang'))
            else (
                '毯'
                if n.startswith('C_rug')
                else (
                    '粮'
                    if n.startswith('C_sack')
                    else next((v for k, v in CL.items() if n[:2] == 'G_' and n[2:].startswith(k)), None)
                )
            )
        )
        if t:
            G.append((x, y, t))
    xy = np.array([g[:2] for g in G])
    tt = np.array([g[2] for g in G])

    def trade(x, y, rad=6.0):
        d = np.hypot(*(xy - [x, y]).T)
        c = collections.Counter()
        for i in np.flatnonzero(d < rad):
            c[tt[i]] += 1 / (1 + d[i])
        return c.most_common(1)[0][0] if c else '-'

    out = {}
    near = []
    r = np.random.default_rng(1080)
    for k, (w, h) in SZ.items():
        B = [p for p in P if p[0] == k]
        ppm = 420 if w > 0.45 else 500
        ppm = ppm if h < 1.6 else 380
        cw, ch = int(w * ppm), int(h * ppm)
        rows = math.ceil(len(B) / COL)
        At = np.zeros((rows * ch, COL * cw), 'u1')
        for i, p in enumerate(B):
            x, y = p[1], p[2]
            t = trade(x, y)
            used = {q[2] for q in near if math.hypot(q[0] - x, q[1] - y) < 45}
            rx, ry = x - HX, y - HY
            if k == 'C_banner_02':
                c = [
                    a + (TAIL[t] if t != '-' else str(r.choice(list(TAIL.values())))) for a in r.permutation(FAM)
                ] + TX[t]
                c = c if r.uniform() < 0.6 else TX[t] + c
                c = [q for q in c if len(q) > 1]
            else:
                c = list(r.permutation(TX[t]))
                c = [q for q in c if len(q) <= 2]
            if k == 'C_banner_04':
                c = [q for q in c if len(q) == 2]
            if abs(rx + 21.8) < 1.5 and abs(ry - 8.75) < 1.5:
                c = ['新豐美酒']
            z = next((q for q in c if q not in used), c[0])
            near.append((x, y, z))
            a = cell(z, w, h, r, spec(k, len(z)), ppm)
            a = a[:ch, :cw]
            q, s = divmod(i, COL)
            At[q * ch : q * ch + a.shape[0], s * cw : s * cw + a.shape[1]] = (a * 255).astype('u1')
            out.setdefault(k, []).append((round(x, 2), round(y, 2), z, i))
        Image.fromarray(At).save(D + k + '.png')
        print(k, len(B), At.shape, [q[2] for q in out[k]])

    # signboards: wooden boards under the eaves. East Street, crossroads and South Street, where the camera passes
    class O:
        def __init__(s, *a, **k):
            pass

    pl = pickle.load(open(R + '/data/block.pkl', 'rb'))[0]
    Z = np.load(R + '/city/route24.npz')['p'] - [HX, HY, 0]
    Z = Z[Z[:, 2] < 6]
    S = []
    BN = np.array([(q[0] - HX, q[1] - HY) for q in near])
    for q in pl:
        x, y = q['x'], q['y']
        d = np.hypot(Z[:, 0] - x, Z[:, 1] - y).min()
        if d > 16 or q.get('tavern') or not (abs(abs(y) - 9.75) < 0.6 or abs(abs(x) - 9.75) < 0.6):
            continue
        if r.uniform() > (0.8 if abs(x) < 30 and abs(y) < 45 else 0.5):
            continue
        t = trade(x + HX, y + HY, 5.0)
        I = q['info']
        side = r.uniform() < 0.5
        used = {a[2] for a in near if math.hypot(a[0] - HX - x, a[1] - HY - y) < 40}
        base = [a for a in TX[t] if len(a) == 2]
        if side:
            c = [b + (TAIL[t] if t != '-' else str(r.choice(list(TAIL.values())))) for b in r.permutation(FAM)] + list(
                r.permutation(base)
            )
        else:
            c = (
                [
                    b + a + '鋪'
                    for b in r.permutation(FAM)
                    for a in [TAIL[t] if t != '-' else str(r.choice(list(TAIL.values())))]
                ]
                if r.uniform() < 0.55
                else list(r.permutation(base))
            )
        z = next((a for a in c if a not in used), c[0])
        if 100 < x < 112 and y > 0:
            z = '波斯邸'
        if 60 < x < 70 and y < 0:
            z = '竇家店'
        W_ = I['W']
        u = float(r.choice([-1, 1]) * (W_ / 2 - 0.55)) if side else float(r.uniform(-0.25, 0.25) * W_)
        near.append((x + HX, y + HY, z))
        S.append(dict(x=x, y=y, rz=q['rz'], u=u, eave=I['eave'], side=bool(side), t=z, trade=t))
    S.append(dict(x=-16.05, y=10.5, rz=0, u=0.0, eave=3.75, side=False, t='新豐美酒', trade='酒', big=True))
    ppm = 420
    At = np.zeros((0, 2048), 'u1')
    row = []
    cx = cy = 0
    H = 0
    im = np.zeros((4096, 2048), 'u1')
    for s in S:
        n = len(s['t'])
        if s['side']:
            w, h = 0.34, 0.14 + n * 0.31
            a = cell(s['t'], w, h, r, (0.075, 0.27, 0.04), ppm)
        else:
            k = 1.45 if s.get('big') else 1.0
            w, h = (0.30 + n * 0.36) * k, 0.44 * k
            a = cell(s['t'], w, h, r, (0, 0.31 * k, 0.05 * k), ppm, True)
        if cx + a.shape[1] > 2048:
            cx = 0
            cy += H + 4
            H = 0
        im[cy : cy + a.shape[0], cx : cx + a.shape[1]] = (a * 255).astype('u1')
        s.update(w=w, h=h, uv=[cx / 2048, cy, (cx + a.shape[1]) / 2048, cy + a.shape[0]])
        cx += a.shape[1] + 4
        H = max(H, a.shape[0])
    top = cy + H
    im = im[:top]
    [s.update(uv=[s['uv'][0], 1 - s['uv'][1] / top, s['uv'][2], 1 - s['uv'][3] / top]) for s in S]
    Image.fromarray(im).save(D + 'boards.png')
    json.dump(dict(旗=out, 招牌=S), open(D + 'cells.json', 'w'), ensure_ascii=False)
    print('signboards', len(S), im.shape, [s['t'] for s in S])

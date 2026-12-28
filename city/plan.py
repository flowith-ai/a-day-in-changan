"""Vector base map of the outer city of Chang'an in the early Tianbao era. Origin = intersection of the Zhuque Avenue centreline with the inner face of the south wall inside Mingde Gate, +X east, +Y north, metres.
Source: Su Bai, "Chang'an and Luoyang of the Sui and Tang", Kaogu 1978 no. 6, pp. 409–412 (dimensions in the text + ward names and contour lines in Fig. 3).
Overall size, Palace City, Imperial City, the two markets, ward wall bases and street width ranges are surveyed figures; the exact edges of each ward are our estimate from these totals, with errors of tens of metres.
Usage: .venv/bin/python city/plan.py  → city/plan.json, docs/plan.png"""

import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EW, NS = 9721.0, 8651.7
PAL = (2820.3, 1492.1)
IMP = (2820.3, 1843.6)
ZQ = 150.0  # outer city, Palace City, Imperial City, Zhuque Avenue
W, E = -EW / 2, EW / 2
# columns: the middle four derived from the Imperial City width, three on each side share the remainder equally
C2 = 60.0
b = (PAL[0] - ZQ - 2 * C2) / 2
wa = 572.0
wb = b - wa  # first column either side of Zhuque 572, second 700 (source: 550–700)
side = EW / 2 - PAL[0] / 2
S = [130.0, 60.0, 60.0, 25.0]
ws = (
    side - sum(S)
) / 3  # avenue beside the Imperial City, two secondary streets, wall-side street; ward width about 1058 (source: 1020–1125)
col = {}
x = ZQ / 2
col['C3'] = (x, x + wa)
x += wa + C2
col['C4'] = (x, x + wb)
x += wb
for i, k in enumerate(('E3', 'E2', 'E1')):
    x += S[i]
    col[k] = (x, x + ws)
    x += ws
for a, c in (('C3', 'C2'), ('C4', 'C1'), ('E3', 'W3'), ('E2', 'W2'), ('E1', 'W1')):
    col[c] = (-col[a][1], -col[a][0])
# rows: 9 from south to north, then 4 more (flanking the Palace and Imperial Cities)
southH = NS - PAL[1] - IMP[1]
gap = [25.0] + [45.0] * 4 + [55.0] + [45.0] * 3
h = (
    southH - sum(gap) - 120.0
) / 9  # between rows 5 and 6 is the Yanping–Yanxing Gate street, 55 m; in front of the Imperial City the Jinguang–Chunming Gate street, 120 m
rows = []
y = 0.0
for g in gap:
    y += g
    rows.append((y, y + h))
    y += h
y += 120.0
big = (PAL[1] + IMP[1] - 25 - 110 - 50 - 50) / 4
hh = [big + 63, big + 63, big - 63, big - 63]
g2 = [0, 50, 110, 50]  # Kaiyuan–Tonghua Gate street 110
for g, k in zip(g2, hh):
    y += g
    rows.append((y, y + k))
    y += k
N = '''W1 修真 普宁 义宁 居德 群贤 怀德 崇化 丰邑 待贤 永和 常安 和平 永阳
W2 安定 休祥 金城 醴泉 西市 西市 怀远 长寿 嘉会 永平 通轨 归义 昭行
W3 修德 辅兴 颁政 布政 延寿 光德 延康 崇贤 延福 永安 敦义 大通 大安
C1 - - - - 太平 通义 兴化 崇德 怀贞 宣义 丰安 昌明 安乐
C2 - - - - 光禄 殖业 丰乐 安业 崇业 永达 道德 光行 延祚
C3 - - - - 兴道 开化 安仁 光福 靖善 兰陵 开明 保宁 安义
C4 - - - - 务本 崇义 长兴 永乐 靖安 安善 大业 昌乐 安德
E3 光宅·翊善 永昌·来庭 永兴 崇仁 平康 宣阳 亲仁 永宁 永崇 昭国 晋昌 通善 通济
E2 长乐 大宁 安兴 胜业 东市 东市 安邑 宣平 升平 修行 修政 青龙 曲池
E1 入苑 兴宁 永嘉 兴庆 道政 常乐 靖恭 新昌 升道 立政 敦化 - -'''
wards = []
for l in N.split('\n'):
    k, *n = l.split()
    for i, name in enumerate(n):
        if name in ('-', '西市', '东市'):
            continue
        r = rows[12 - i]
        j = 12 - i
        use = '农田菜圃为主，少量宅院' if j < 4 else '密集民居' if k[0] in 'W' or j < 9 else '官宅大院'
        wards.append(
            dict(
                name=name,
                x0=round(col[k][0], 1),
                x1=round(col[k][1], 1),
                y0=round(r[0], 1),
                y1=round(r[1], 1),
                cross='东西横街一条、两门' if k[0] == 'C' else '十字街、四门',
                use=use,
            )
        )


def mk(k, n, ew, ns, street, why):
    cx = sum(col[k]) / 2
    cy = (rows[7][0] + rows[8][1]) / 2
    return dict(
        name=n,
        x0=round(cx - ew / 2, 1),
        x1=round(cx + ew / 2, 1),
        y0=round(cy - ns / 2, 1),
        y1=round(cy + ns / 2, 1),
        street=street,
        why=why,
    )


yP = southH
marks = [mk('W2', '西市', 927, 1031, 16, '勘测'), mk('E2', '东市', 924, 1000, 30, '勘测')]
xb = PAL[0] / 2
pal = [
    dict(name='皇城', x0=-xb, x1=xb, y0=yP, y1=yP + IMP[1]),
    dict(name='宫城', x0=-xb, x1=xb, y0=yP + IMP[1], y1=NS),
    dict(name='兴庆宫', x0=col['E1'][0], x1=col['E1'][0] + 1080, y0=rows[9][0], y1=rows[9][0] + 1250),
    dict(
        name='大明宫',
        poly=[
            (xb + 30, NS),
            (xb + 30 + 1674, NS),
            (xb + 1500, NS + 1300),
            (xb + 30 + 1135, NS + 2256),
            (xb + 30, NS + 2256),
        ],
    ),
]
gates = [
    ('明德门', 0, 0),
    ('安化门', -(xb + 65), 0),
    ('启夏门', xb + 65, 0),
    ('金光门', W, rows[9][0] - 60),
    ('春明门', E, rows[9][0] - 60),
    ('开远门', W, rows[11][0] - 55),
    ('通化门', E, rows[11][0] - 55),
    ('延平门', W, rows[5][0] - 27),
    ('延兴门', E, rows[5][0] - 27),
    ('朱雀门', 0, yP),
    ('承天门', 0, yP + IMP[1]),
]
hero = dict(
    name='样板街角：西市东北十字街口',
    x=round(sum(col['W2']) / 2 + 327 / 2, 1),
    y=round((marks[0]['y0'] + marks[0]['y1']) / 2 + 309 / 2, 1),
)
P = dict(
    units='m',
    origin='明德门内朱雀大街中线',
    outer=dict(x0=W, x1=E, y0=0, y1=NS, wall_base='9–12', moat='宽 9 深 4，距墙基 3'),
    ward_wall_base='2.5–3',
    ward_street=15,
    ditch=2.5,
    zhuque=ZQ,
    rows=rows,
    cols=col,
    wards=wards,
    markets=marks,
    palaces=pal,
    gates=gates,
    hero=hero,
)
json.dump(P, open(R + '/city/plan.json', 'w'), ensure_ascii=False, indent=0)
print(
    'wards',
    len(wards),
    'outer ward width %.0f centre %.0f/%.0f southern nine rows %.0f northern four rows %.0f/%.0f'
    % (ws, wa, wb, h, hh[0], hh[2]),
    'closing error %.1f' % (rows[-1][1] + 25 - NS),
    hero,
)
from PIL import Image, ImageDraw, ImageFont

K = 0.17
M = 70
im = Image.new('RGB', (int(EW * K) + 2 * M, int((NS + 2350) * K) + 2 * M), '#efe6d3')
d = ImageDraw.Draw(im)
H = im.height - M
X = lambda x: M + (x - W) * K
Y = lambda y: H - y * K
F = lambda s: ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', s)
box = lambda o, f, l=None, w=1: d.rectangle(
    (X(o['x0']), Y(o['y1']), X(o['x1']), Y(o['y0'])), fill=f, outline=l, width=w
)
box(P['outer'], '#dccba6', '#5b4630', 4)
for q in wards:
    f = {'农': '#b9c08a', '密': '#c9a98a', '官': '#c39a86'}[q['use'][0]]
    box(q, f, '#7a5a3e')
    cx, cy = (q['x0'] + q['x1']) / 2, (q['y0'] + q['y1']) / 2
    d.line((X(q['x0']), Y(cy), X(q['x1']), Y(cy)), fill='#e6d7b4', width=3)
    if '十字' in q['cross']:
        d.line((X(cx), Y(q['y0']), X(cx), Y(q['y1'])), fill='#e6d7b4', width=3)
    d.text((X(cx), Y(cy) - 13), q['name'], font=F(17), fill='#3a2a1c', anchor='mm')
for q in pal[:3]:
    box(q, '#b5654a' if q['name'] != '皇城' else '#cf9374', '#5b2a1a', 3)
    d.text((X((q['x0'] + q['x1']) / 2), Y((q['y0'] + q['y1']) / 2)), {'皇城': 'Imperial City', '宫城': 'Palace City', '兴庆宫': 'Xingqing\nPalace'}[q['name']], font=F(28), fill='#fff3dd', anchor='mm')
q = pal[3]
d.polygon([(X(a), Y(c)) for a, c in q['poly']], fill='#b5654a', outline='#5b2a1a')
d.text((X(xb + 700), Y(NS + 1000)), 'Daming\nPalace', font=F(28), fill='#fff3dd', anchor='mm')
for q in marks:
    box(q, '#e0a53a', '#5b4630', 3)
    cx, cy = (q['x0'] + q['x1']) / 2, (q['y0'] + q['y1']) / 2
    for s in (-1, 1):
        d.line((X(cx + s * 163), Y(q['y0']), X(cx + s * 163), Y(q['y1'])), fill='#fff3dd', width=3)
        d.line((X(q['x0']), Y(cy + s * 155), X(q['x1']), Y(cy + s * 155)), fill='#fff3dd', width=3)
    d.text((X(cx), Y(cy)), {'西市': 'West\nMarket', '东市': 'East\nMarket'}[q['name']], font=F(24), fill='#3a2a1c', anchor='mm')
GATES = {'明德门': 'Mingde Gate', '安化门': 'Anhua Gate', '启夏门': 'Qixia Gate', '金光门': 'Jinguang Gate', '春明门': 'Chunming Gate', '开远门': 'Kaiyuan Gate', '通化门': 'Tonghua Gate', '延平门': 'Yanping Gate', '延兴门': 'Yanxing Gate', '朱雀门': 'Zhuque Gate', '承天门': 'Chengtian Gate'}
for n, x, y in gates:
    d.ellipse((X(x) - 6, Y(y) - 6, X(x) + 6, Y(y) + 6), fill='#7c1f12')
    d.text((X(x) + (14 if x < -4000 else -14 if x > 4000 else 0), Y(y) + (20 if y < 1 else -16)), GATES[n], font=F(16), fill='#7c1f12', anchor='lm' if x < -4000 else 'rm' if x > 4000 else 'mm')
d.ellipse((X(hero['x']) - 9, Y(hero['y']) - 9, X(hero['x']) + 9, Y(hero['y']) + 9), outline='#c00000', width=4)
for i, t in enumerate(
    [
        "Chang'an, outer city, early Tianbao era (about AD 750)",
        'Overall size, palaces, markets and street widths are surveyed. Ward outlines are inferred, to within tens of metres.',
        'Green: southern wards, still mostly farmland.  Yellow: the two markets.  Red circle: the crossroads.',
        "After Su Bai, Sui-Tang Chang'an and Luoyang, Kaogu 1978, no. 6",
    ]
):
    d.text((M, M * 0.6 + i * 34), t, font=F(28 if i == 0 else 19), fill='#3a2a1c')
d.line((M, H + 38, M + 1000 * K, H + 38), fill='#3a2a1c', width=4)
d.text((M + 1000 * K + 12, H + 38), '1000 m', font=F(17), fill='#3a2a1c', anchor='lm')
im.save(R + '/docs/plan.png')
print(im.size)

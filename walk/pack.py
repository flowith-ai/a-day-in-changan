"""Viewpoints, routes, stops and city map → walk/page/data.json. Unrendered viewpoints are skipped, so whatever is ready can already be walked.
Usage: .venv/bin/python walk/pack.py"""

import numpy as np
import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(R)
Z = np.load('city/route.npz')
p, U, Le = Z['p'], Z['u'], Z['lens']
J = json.load(open('walk/graph.json'))
PL = json.load(open('city/plan.json'))
gl = lambda q: [round(float(q[0]), 3), round(float(q[2]), 3), round(-float(q[1]), 3)]
E0 = J['E']
NN = J['N']
yaw = np.unwrap(np.arctan2(U[:, 0], U[:, 1]))
N = {}
for i, n in NN.items():
    f = f'walk/page/n/{i}/_.json'
    if not os.path.exists(f):
        continue
    m = json.load(open(f))
    h = n['p'][2]
    T = n['T']
    s = 'street' if h < 14 else 'dawn' if T < 600 else 'dusk' if T >= 3400 else 'high'
    N[i] = dict(p=m['p'], k=m['k'], t=T, h=round(h, 2), s=s)
    if i[-1] in 'lr' and i[0] == 'f':
        N[i]['side'] = 1
E = [e for e in E0 if e[0] in N and e[1] in N]


# gaps: while a middle point is not rendered yet, link its two ends so the path stays connected
def heal():
    A = {}
    [A.setdefault(a, set()).add(b) or A.setdefault(b, set()).add(a) for a, b in E0]
    out = {tuple(sorted(e)) for e in E}
    for i in N:
        seen = {i}
        Q = [(j, 1) for j in A.get(i, ())]
        while Q:
            j, d = Q.pop(0)
            if j in seen or d > 12:
                continue
            seen.add(j)
            if j in N:
                d > 1 and out.add(tuple(sorted((i, j))))
                continue
            Q += [(k, d + 1) for k in A.get(j, ())]
    # skip a direct link when a route already exists and is less than 30% longer: long strides cut through people
    import heapq

    P = lambda i: np.array(N[i]['p'])
    G = {i: {} for i in N}

    def put(a, b):
        G[a][b] = G[b][a] = float(np.linalg.norm(P(a) - P(b)))

    def far(a, b, lim):
        D = {a: 0.0}
        Q = [(0.0, a)]
        while Q:
            d, i = heapq.heappop(Q)
            if i == b:
                return d
            for j, w in G[i].items():
                if d + w < min(lim, D.get(j, 1e18)):
                    D[j] = d + w
                    heapq.heappush(Q, (d + w, j))
        return 1e18

    keep = {tuple(sorted(e)) for e in E}
    [put(*e) for e in keep]
    for l, a, b in sorted((float(np.linalg.norm(P(a) - P(b))), a, b) for a, b in out - keep):
        if far(a, b, l * 1.3 + 1e-6) > l * 1.3:
            put(a, b)
            keep.add((a, b))
    return sorted(keep)


E = heal()
ST = [
    (
        130,
        '天刚亮，全城',
        'Dawn over the city',
        '外城东西 9,721 米，南北 8,652 米。这是考古勘测的数。',
        'The outer wall ran 9,721 m by 8,652 m, as surveyed by archaeologists.',
    ),
    (
        390,
        '宫城',
        'The palace city',
        '太极宫居中，东宫在东，掖庭宫在西。',
        'Taiji Palace in the middle, the crown prince to the east, the palace women’s quarters to the west.',
    ),
    (
        540,
        '承天门',
        'Chengtian Gate',
        '五更二点，鼓从宫里先响，各街的鼓跟着响，城门坊门打开。',
        'Before dawn the drums began here, then spread street by street, and the gates opened.',
    ),
    (
        650,
        '皇城',
        'The imperial city',
        '官署都在这道墙里，出了朱雀门才是百姓的长安。',
        'Government offices filled this walled quarter. Ordinary Chang’an began outside its south gate.',
    ),
    (
        780,
        '朱雀大街',
        'Vermilion Bird Avenue',
        '宽约 150 米，两边有水沟。',
        'About 150 m wide, with a ditch along each side.',
    ),
    (
        1040,
        '里坊',
        'The walled wards',
        '每个坊都有自己的墙和门，天黑关门。',
        'Each ward had its own wall and gates, shut at nightfall.',
    ),
    (
        1300,
        '坊墙之间',
        'Between the wards',
        '坊里先分十字街，再分小巷。每一户院子怎么分，是推断。',
        'A cross street, then lanes. How each household divided its yard is our reconstruction.',
    ),
    (
        1560,
        '西市东门外',
        'Outside the West Market',
        '西市东西 927 米，南北 1,031 米，一共八座门。',
        'The market measured 927 m by 1,031 m and had eight gates.',
    ),
    (
        1772,
        '进西市',
        'Inside the market',
        '街宽 16 米，路土压得很硬，上面留着车辙。',
        'The street is 16 m wide, packed hard and rutted by carts.',
    ),
    (
        2050,
        '店铺',
        'The shops',
        '一家店面阔 4 到 10 米，进深三米多，前面隔着水沟。',
        'A shop was 4 to 10 m wide and a little over 3 m deep, set back behind a ditch.',
    ),
    (
        2440,
        '十字街口',
        'The crossroads',
        '市里的街排成井字。这是东北角的路口，四个方向都能走。',
        'The market streets formed a grid. This is the northeast crossing. Every direction is open to you.',
    ),
    (
        2860,
        '小街',
        'The side street',
        '街边有一面空幌子，留给你写店名。',
        'One shop banner here was left blank for your name.',
    ),
    (3250, '屋顶上', 'Above the roofs', '日头偏西，影子一点点拉长。', 'The sun moves west and the shadows stretch.'),
    (
        3510,
        '收市',
        'The market closes',
        '日入前七刻，敲钲三百下散市。',
        'Before sunset a gong sounded three hundred times and the market closed.',
    ),
    (
        3900,
        '天黑前',
        'Before dark',
        '日暮，鼓响八百声，城门坊门都关上。',
        'At dusk the drums beat eight hundred times and every gate was shut.',
    ),
]


def pick(f):
    c = [
        (abs(n['t'] - f) * 2000 / max(1, 1) + np.linalg.norm(np.array(n['p']) - gl(p[f])) / max(3.0, p[f, 2]), i)
        for i, n in N.items()
        if 'side' not in n
    ]
    return min(c)


stops = []
for f, zh, en, z, e in ST:
    s, i = pick(f) if N else (9e9, None)
    if i is None or abs(N[i]['t'] - f) > 25:
        continue
    N[i]['y'] = round(float(yaw[f]), 3)
    stops.append(dict(f=f, i=i, zh=zh, en=en, z=z, e=e))
# viewpoint for reading the signboard
AT = np.array([-3032.3, 4779.4])
S = {i: n for i, n in N.items() if n['h'] < 6}


def signnode():
    c = []
    for i, n in S.items():
        q = np.array([n['p'][0], -n['p'][2]])
        d = np.hypot(*(q - AT))
        c.append((abs(d - 5.2) + (0 if q[1] > AT[1] - 1 else 2.0), i, q))
    return min(c) if c else None


s = signnode()
sign = dict(i=s[1], y=round(float(np.arctan2(*(AT - s[2]))), 3), p=0.17) if s else None
st = 3
F = np.arange(0, len(p), st)
r = dict(
    step=st,
    p=[v for f in F for v in (round(float(p[f, 0]), 2), round(float(p[f, 2]), 2), round(-float(p[f, 1]), 2))],
    a=[
        v
        for f in F
        for v in (
            round(float(yaw[f]), 4),
            round(float(np.arcsin(U[f, 2])), 4),
            round(float(2 * np.arctan(18 / Le[f])), 4),
        )
    ],
)
o = PL['outer']
B = lambda x0, y0, x1, y1: f'M{x0:.0f} {-y1:.0f}H{x1:.0f}V{-y0:.0f}H{x0:.0f}Z'
dm = [q for q in PL['palaces'] if 'poly' in q][0]['poly']
m = dict(
    box=[-5200, -11150, 10400, 11500],
    outer=B(o['x0'], o['y0'], o['x1'], o['y1']) + 'M' + 'L'.join(f'{x:.0f} {-y:.0f}' for x, y in dm) + 'Z',
    wards=''.join(B(w['x0'], w['y0'], w['x1'], w['y1']) for w in PL['wards'])
    + ''.join(B(w['x0'], w['y0'], w['x1'], w['y1']) for w in PL['palaces'] if 'x0' in w),
    market=''.join(B(w['x0'], w['y0'], w['x1'], w['y1']) for w in PL['markets']),
    route='M' + 'L'.join(f'{q[0]:.0f} {-q[1]:.0f}' for q in p[::24]),
)
# once in the street the map zooms to this block: every house drawn, every place to stand marked
SB = [-3086, -5031, 420, 475]
b = np.load('city/layout.npz')['b']
b = b[(b[:, 1] > SB[0] - 9) & (b[:, 1] < SB[0] + SB[2] + 9) & (-b[:, 2] > SB[1] - 9) & (-b[:, 2] < SB[1] + SB[3] + 9)]


def plot(v):
    c, s = np.cos(v[4]), np.sin(v[4])
    a = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [v[5] / 2, v[6] / 2] @ np.array([[c, s], [-s, c]]) + v[1:3]
    a = np.round(a * [1, -1]).astype(int)
    return f'M{a[0][0]} {a[0][1]}l' + ' '.join(f'{x} {y}' for x, y in np.diff(a, axis=0)) + 'z'


m['near'] = dict(box=SB, house=''.join(map(plot, b)), sign=[round(AT[0]), -round(AT[1])])
L = json.load(open('walk/links.json')) if os.path.exists('walk/links.json') else {}
into = next((s['i'] for s in stops if s['f'] == 2440), stops[len(stops) // 2]['i'] if stops else None)
D = dict(
    nodes=N,
    edges=E,
    route=r,
    stops=stops,
    sign=sign,
    map=m,
    links=L,
    f0=135,
    last=4158,
    dur=254.933,
    into=into,
    **({'film': os.environ['FILM']} if 'FILM' in os.environ else {}),
)
json.dump(D, open('walk/page/data.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(
    'viewpoints',
    len(N),
    '/',
    len(NN),
    'edges',
    len(E),
    'stops',
    len(stops),
    'sign viewpoint',
    sign,
    'size',
    os.path.getsize('walk/page/data.json') // 1024,
    'KB',
)

"""Set dressing for the assembly: trees, grass, goods, cloth, animals, people. Parts come from kit/*.blend, instanced by collection name; missing parts are skipped and reported."""

import bpy
import json
import os
import math
import glob
import numpy as np
import look

H = math.pi / 2


def tone():
    """Tone down leaf color: pagoda trees are grey-green and dusty, not spring green."""
    for (
        o
    ) in (
        bpy.data.objects
    ):  # Eyelashes are small translucent cards, under a pixel beyond 4 m, and only produce bright specks
        if o.name.endswith('Eyelashes'):
            o.hide_render = True
    for m in bpy.data.materials:  # Translucent eyebrow edges fight with the mist pass; make them hard-edged
        if m.name.split('.')[0].endswith('_眉') and not m.get('tone'):
            m['tone'] = 1
            nt = m.node_tree
            b = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
            l = b.inputs['Alpha'].links[0]
            g = nt.nodes.new('ShaderNodeMath')
            g.operation = 'GREATER_THAN'
            g.inputs[1].default_value = 0.42
            nt.links.new(l.from_socket, g.inputs[0])
            nt.links.new(g.outputs[0], b.inputs['Alpha'])
            b.inputs['Specular IOR Level'].default_value = 0.05
    for m in bpy.data.materials:
        if '皮肤' in m.name and m.node_tree and not m.get('tone'):  # Keep skin from going orange in the sun
            m['tone'] = 1
            nt = m.node_tree
            for l in list(nt.links):
                if l.to_socket.name == 'Base Color':
                    h = nt.nodes.new('ShaderNodeHueSaturation')
                    h.inputs['Hue'].default_value = 0.497
                    h.inputs['Saturation'].default_value = 0.74
                    h.inputs['Value'].default_value = 0.96
                    a, b = l.from_socket, l.to_socket
                    nt.links.new(a, h.inputs['Color'])
                    nt.links.new(h.outputs[0], b)
            continue
        if (
            any(k in m.name for k in DIRTY) and m.node_tree and not m.get('tone')
        ):  # Hemp awnings and cloth sacks are worn and greyed
            m['tone'] = 1
            nt = m.node_tree
            for l in list(nt.links):
                if l.to_socket.name in ('Base Color', 'Color') and l.to_node.bl_idname in (
                    'ShaderNodeBsdfPrincipled',
                    'ShaderNodeBsdfTranslucent',
                ):
                    h = nt.nodes.new('ShaderNodeHueSaturation')
                    h.inputs['Saturation'].default_value = 0.78
                    h.inputs['Value'].default_value = 0.60
                    a, b = l.from_socket, l.to_socket
                    nt.links.new(a, h.inputs['Color'])
                    nt.links.new(h.outputs[0], b)
            continue
        if not any(k in m.name for k in LEAF) or not m.node_tree or m.get('tone'):
            continue
        m['tone'] = 1
        nt = m.node_tree
        for b in [
            n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'
        ]:  # Too much specular on leaves turns them whitish mint
            q = b.inputs['Specular IOR Level']
            [nt.links.remove(l) for l in list(q.links)]
            q.default_value = 0.17
        for l in list(nt.links):
            if l.to_socket.name in ('Base Color', 'Color') and l.to_node.bl_idname in (
                'ShaderNodeBsdfPrincipled',
                'ShaderNodeBsdfTranslucent',
                'ShaderNodeBsdfDiffuse',
            ):
                h = nt.nodes.new('ShaderNodeHueSaturation')
                thru = l.to_node.bl_idname == 'ShaderNodeBsdfTranslucent'
                h.inputs['Saturation'].default_value = 0.94 if thru else 0.92
                g = nt.nodes.new(
                    'ShaderNodeNewGeometry'
                )  # Every leaf differs in shade and yellow-green; autumn is starting, so a few are yellow
                for sock, pts in (
                    ('Hue', ((0, 0.474), (0.9, 0.455), (0.965, 0.440), (0.975, 0.40), (1, 0.385))),
                    ('Value', ((0, 0.66), (0.5, 0.94), (1, 1.28)) if thru else ((0, 0.42), (0.5, 0.68), (1, 1.0))),
                ):
                    c = nt.nodes.new('ShaderNodeFloatCurve')
                    cu = c.mapping.curves[0]
                    c.mapping.clip_max_y = 2
                    c.mapping.use_clip = False
                    for i, (x, y) in enumerate(pts):
                        if i < 2 and len(cu.points) > i:
                            cu.points[i].location = (x, y)
                        else:
                            cu.points.new(x, y)
                    c.mapping.update()
                    nt.links.new(g.outputs['Random Per Island'], c.inputs['Value'])
                    nt.links.new(c.outputs[0], h.inputs[sock])
                h.inputs['Fac'].default_value = 1.0
                a, b = l.from_socket, l.to_socket
                nt.links.new(a, h.inputs['Color'])
                nt.links.new(h.outputs[0], b)


DIRTY = ('M_sack_', 'M_awn_', 'M_patch_raw')
LEAF = ('M_leaf', 'M_weed_leaf', 'M_grass', 'dandelion')


class Kit:
    def __init__(s, skip=()):
        s.I = {}
        s.src = {}
        s.C = {}
        s.miss = set()
        s.n = {}
        s.root = bpy.data.collections.new('软装')
        bpy.context.scene.collection.children.link(s.root)
        for f in sorted(glob.glob(os.path.join(look.ROOT, 'kit/*.json'))):
            b = f[:-5] + '.blend'
            if os.path.basename(f)[:-5] in skip or not os.path.exists(b):
                continue
            for k, v in json.load(open(f)).items():
                s.I[k] = v
                s.src[k] = b

    def names(s, *pre, far=False):
        return sorted(k for k in s.I if k.startswith(pre) and k.endswith('_far') == far)

    def col(s, n):
        if n in s.C:
            return s.C[n]
        if n not in s.src:
            s.miss.add(n)
            return None
        import time

        t = time.time()
        with bpy.data.libraries.load(s.src[n], link=False) as (a, b):
            want = [k for k in a.collections if s.src.get(k) == s.src[n]]
            b.collections = list(want)  # Open each file only once, so materials aren't duplicated
        s.C.update(zip(want, b.collections))
        print('loaded', os.path.basename(s.src[n]), len(want), '%.1fs' % (time.time() - t), flush=True)
        return s.C.get(n)

    def put(s, n, x, y, z=0, rz=0, sc=1.0, tilt=(0, 0)):
        c = s.col(n)
        if c is None:
            return None
        o = bpy.data.objects.new(n, None)
        o.instance_type = 'COLLECTION'
        o.instance_collection = c
        o.empty_display_size = 0.1
        o.location = (x, y, z)
        o.rotation_euler = (tilt[0], tilt[1], rz)
        o.scale = (sc,) * 3 if np.isscalar(sc) else sc
        s.root.objects.link(o)
        s.n[n] = s.n.get(n, 0) + 1
        return o

    def dim(s, n):
        i = s.I[n]
        return [b - a for a, b in zip(i['lo'], i['hi'])]


def trees(K, G, TN, TE, seed=5):
    """Street trees along the ditch: 8–10 m spacing, with gaps and other species. Detailed models nearby, light versions beyond 60 m."""
    r = np.random.default_rng(seed)
    near = [n for n in K.names('T_huai', 'T_yu')]
    w = np.array([3.0 if 'huai' in n else 1.0 for n in near])
    if not near:
        return
    z = lambda x, y: float(G.height(np.array([[float(x)]]), np.array([[float(y)]]), TN, TE)[0, 0])
    hand = [
        (-6.55, -27.4, 'T_huai_02', 0.6),
        (-6.5, -18.8, 'T_huai_03', 5.2),
        (-6.5, -37, 'T_yu_01', 2),
        (6.5, -18.0, 'T_huai_03', 4.0),
        (6.6, -9.9, 'T_huai_01', 2.2),
        (6.6, -29.5, 'T_huai_01', 1.0),
        (-6.6, 17.2, 'T_huai_03', 2.6),
        (6.5, 13.6, 'T_huai_02', 3.3),
        (-6.4, 27, 'T_huai_01', 5.1),
        (6.6, 24.0, 'T_yu_02', 0.4),
    ]
    for x, y, n, a in hand:
        K.put(n if n in K.I else near[0], x, y, z(x, y), a)
        lit(K, x, y, z(x, y), r)

    def far(n):
        return n + '_far' if n + '_far' in K.I else n

    for sx in (-1, 1):
        y = 34.0
        while y < 338:
            if r.uniform() < 0.62:
                n = str(r.choice(near, p=w / w.sum()))
                x = sx * (6.5 + r.uniform(-0.15, 0.2))
                K.put(far(n) if y > 62 else n, x, y, z(x, y), r.uniform(0, 6.28), r.uniform(0.6, 1.08))
            y += r.uniform(8, 10.5)
        y = -42.0
        while y > -90:
            n = str(r.choice(near, p=w / w.sum()))
            K.put(far(n), sx * 6.5, y, 0, r.uniform(0, 6.28), r.uniform(0.8, 1.1))
            y -= r.uniform(8, 10.5)
        for d in (-1, 1):
            x = 17.0 + r.uniform(0, 3)
            while x < (600 if d < 0 else 290):
                if r.uniform() < 0.6 and not (d < 0 and sx > 0 and x < 24):
                    n = str(r.choice(near, p=w / w.sum()))
                    yy = sx * (6.5 + r.uniform(-0.15, 0.2))
                    K.put(far(n) if x > 45 else n, d * x, yy, z(d * x, yy), r.uniform(0, 6.28), r.uniform(0.6, 1.08))
                x += r.uniform(8, 10.5)
        # Trees in courtyards and back streets to break up the checkerboard of roofs
        for _ in range(420):
            x = sx * r.uniform(16, 600 if sx < 0 else 295)
            y = r.uniform(-90, 335)
            if abs(y) > 15:
                K.put(far(str(r.choice(near, p=w / w.sum()))), x, y, 0, r.uniform(0, 6.28), r.uniform(0.5, 1.05))
    for _ in range(900):
        x = r.uniform(-900, 900)
        y = 360 + 2400 * r.uniform() ** 1.6
        K.put(far(str(r.choice(near))), x, y, 0, r.uniform(0, 6.28), r.uniform(0.7, 1.25))


def lit(K, x, y, z, r):
    TREE.append((x, y))
    L = K.names('T_litter')
    if L:
        K.put(str(r.choice(L)), x, y, z + 0.01, r.uniform(0, 6.28))


def weeds(K, G, TN, TE, placed, y0=-30, y1=16, seed=8):
    r = np.random.default_rng(seed)
    W = K.names('W_weed')
    D = K.names('W_grass_dry')
    RF = K.names('W_roof')
    z = lambda x, y: float(G.height(np.array([[float(x)]]), np.array([[float(y)]]), TN, TE)[0, 0])
    if not W:
        return
    for sx in (-1, 1):
        for _ in range(150):  # Ditch lips and wall bases
            y = r.uniform(y0, 48)
            x = sx * (r.choice([6.93, 7.72, 9.05]) + r.normal(0, 0.05))
            if abs(y) < 8:
                continue
            n = str(r.choice(W if r.uniform() < 0.62 or not D else D))
            K.put(n, x, y, z(x, y) - 0.01, r.uniform(0, 6.28), r.uniform(0.45, 1.05))
        for _ in range(60):
            x = sx * r.uniform(8, 30)
            y = r.choice([-1, 1]) * (r.choice([6.93, 7.72, 9.05]) + r.normal(0, 0.05))
            n = str(r.choice(W))
            K.put(n, x, y, z(x, y) - 0.01, r.uniform(0, 6.28), r.uniform(0.45, 1.05))


def reach_(q, dy=0.0):
    """Distance from the sample center. The continuous shot enters from the east gate, so shops along both sides of the East Street need goods and people, and count as near."""
    d = math.hypot(q['x'], q['y'] + dy)
    on = (
        (q['x'] > 0 and abs(q['y']) < 22)
        or (abs(q['x']) < 22 and q['y'] < 0)
        or (-46 < q['x'] < -16 and -125 < q['y'] < -35)
    )
    return min(d, 38 + d * 0.13) if os.environ.get('FLIGHT') and on else d


def animals(K, G, TN, TE):
    z = lambda x, y: float(G.height(np.array([[float(x)]]), np.array([[float(y)]]), TN, TE)[0, 0])
    # Heads face -Y. The camel train crosses the crossroads north to south, cutting diagonally across the center; one camel rests in front of the west-side shops
    P = [
        ('A_camel_walk', 0.75, -14.3, -0.20, 1.0),
        ('A_camel_stand', 2.0, -9.8, -0.22, 1.03),
        ('A_camel_walk', 1.75, -5.7, 0.05, 0.97),
        ('A_camel_kneel', -5.1, -13.2, -1.25, 1.0),
        ('A_camel_stand', -5.6, 20.5, 2.7, 1.0),
        ('A_camel_walk', 3.6, 31, 3.2, 1.0),
        ('A_camel_walk', 3.3, 35.6, 3.1, 1.02),
        ('A_camel_kneel', 5.0, 28, 1.2, 1.0),
        ('A_ox_cart', -2.9, 5.6, 2.95, 1.0),
        ('A_ox_cart', 3.9, 52, 0.1, 1.0),
        ('A_ox_cart', -15.0, -3.2, 1.5, 1.0),
        ('A_cart_empty', 5.3, -19.4, 0.5, 1.0),
        ('A_cart_empty', -5.2, 33, 2.0, 1.0),
        ('A_donkey', 4.6, -3.4, 1.9, 1.0),
        ('A_donkey', -4.0, 14.2, 0.3, 1.0),
        ('A_donkey', 14, 2.6, -1.4, 1.0),
    ]
    if os.environ.get(
        'FLIGHT'
    ):  # East Street: camel trains, ox carts and donkeys going in and out of the market gate, keeping clear of the street center
        P = [
            ('A_camel_stand', *q[1:]) if q[1] == 0.75 else q for q in P if not (q[0] == 'A_camel_walk' and q[1] == 1.75)
        ]  # Walking ones are scheduled by flow.py; these are only for stills; parked ones pull to the side to leave the lane free
        P += (
            [('A_camel_walk', 252 + k * 4.6, 4.2 + 0.12 * (k % 2), -H, 1.0) for k in range(5)]
            + [('A_camel_walk', 150 - k * 4.7, -4.1, H, 1.0) for k in range(4)]
            + [
                ('A_ox_cart', 212, -4.0, H, 1.0),
                ('A_ox_cart', 186, 4.3, -H, 1.0),
                ('A_ox_cart', 96, 4.2, -H, 1.0),
                ('A_cart_empty', 172, -6.1, H + 0.2, 1.0),
                ('A_donkey', 230, -3.7, H, 1.0),
                ('A_donkey', 118, 3.9, -H, 1.0),
                ('A_donkey', 74, -3.9, H + 0.1, 1.0),
                ('A_cart_empty', 58, 6.1, -H, 1.0),
                ('A_camel_kneel', 136, 6.1, -H - 0.4, 1.0),
                ('A_camel_stand', 201, -6.0, 0.4, 1.0),
            ]
        )
    for n, x, y, a, s in P:
        if n in K.I:
            K.put(n, x, y, z(x, y) - 0.015, a, s)
        else:
            K.miss.add(n)


class Local:
    """Shop local coordinates → street coordinates."""

    def __init__(s, q):
        s.x, s.y, s.a = q['x'], q['y'], q['rz']
        s.c, s.s = math.cos(s.a), math.sin(s.a)
        s.i = q['info']

    def __call__(s, u, v):
        return s.x + u * s.c - v * s.s, s.y + u * s.s + v * s.c


# What each trade sells: on shelves, counter, ground and steps. Names are keywords matched against collection names in kit
TRADE = {}  # Filled in by trades() once the goods list is available


def pick(K, keys, r, h=9, d=9, w=9):
    c = [n for n in K.I if n[0] in 'GC' and any(k in n for k in keys)]
    c = [n for n in c if K.dim(n)[2] <= h and K.dim(n)[1] <= d and K.dim(n)[0] <= w]
    return str(r.choice(c)) if c else None


def fill(K, L, keys, p, w, d, h, r, gap=(0.02, 0.12), turn=0.12, skip=0.08, smax=1.0):
    """Fill a surface of width w with goods, one next to another."""
    t = -w / 2
    miss = 0
    while t < w / 2 - 0.12 and miss < 6:
        n = pick(K, keys, r, h, d * 1.12, w)
        if n is None:
            return
        if r.uniform() < skip:
            t += r.uniform(0.15, 0.4)
            continue
        I = K.I[n]
        W, D, Hh = K.dim(n)
        if t + W > w / 2 + 0.03:
            miss += 1
            continue
        cx, cy = (I['lo'][0] + I['hi'][0]) / 2, (I['lo'][1] + I['hi'][1]) / 2
        a = L.a + r.normal(0, turn)
        x, y = L(p[0] + t + W / 2, p[1] + r.uniform(-0.5, 0.5) * max(0, d - D))
        K.put(
            n,
            x - (cx * math.cos(a) - cy * math.sin(a)),
            y - (cx * math.sin(a) + cy * math.cos(a)),
            p[2] - min(I['lo'][2], 0) if I['lo'][2] < -0.02 else p[2],
            a,
            1.0,
        )
        t += W + r.uniform(*gap)
        miss = 0


# The cloth, felt and grain trades are first stocked with cloth parts: (name, scale, rotation)
CL = dict(
    绢=dict(
        shelf=[('C_bolts_01', 0.80, H), ('C_bolts_01', 0.74, -H), ('C_bolts_03', 0.60, 0), ('C_bolts_01', 0.70, H)],
        top=[('C_bolts_02', 0.80, 0), ('C_bolts_01', 0.80, H)],
        counter=[('C_bolts_01', 0.9, H), ('C_bolts_03', 0.92, 0), ('C_bolts_02', 0.86, 0)],
        floor=[('C_bolts_04', 1.0, 0), ('C_bolts_02', 1.0, 0), ('C_sack_04', 1.0, 0.3)],
        porch=[('C_hang_02', 1.0, 0), ('C_bolts_05', 1.0, 0), ('C_hang_01', 1.0, 0)],
    ),
    毯=dict(
        shelf=[('C_rug_03', 0.60, 0), ('C_rug_03', 0.55, H)],
        top=[('C_rug_03', 0.7, 0)],
        counter=[('C_rug_03', 0.8, 0), ('C_rug_02', 0.6, H)],
        floor=[('C_rug_02', 1.0, 0.2), ('C_rug_03', 1.0, 0), ('C_rug_02', 1.0, 2.0)],
        porch=[('C_rug_04', 1.0, 0), ('C_rug_01', 1.0, 0), ('C_rug_03', 1.0, 0)],
    ),
    粮=dict(
        shelf=[],
        top=[],
        counter=[('C_sack_02', 0.62, 0)],
        floor=[
            ('C_sack_01', 1.0, 0),
            ('C_sack_02', 1.0, 0.5),
            ('C_sack_03', 1.0, 0),
            ('C_sack_01', 0.95, 1.5),
            ('C_sack_04', 1.0, 0),
        ],
        porch=[('C_sack_05', 1.0, 0), ('C_sack_03', 1.0, 0), ('C_sack_02', 1.0, 1.0)],
    ),
)


def gn(pre, ns, sc=1.0, rz=0):
    return [(f'G_{pre}_{i:02d}', sc, rz) for i in ns]


CL['陶'] = dict(
    shelf=gn('potbowl', range(1, 6))
    + gn('potceladon', range(1, 4), 0.92)
    + gn('potjar', range(1, 5), 0.95)
    + gn('potwhite', range(1, 5), 0.92),
    top=gn('potjar', (1, 3)) + gn('potsancai', (1, 2)),
    counter=gn('potbasin', (1, 2, 3), 0.9) + gn('potceladon', (1, 3)) + gn('potbowlbundle', (1, 3)),
    floor=gn('potvatgroup', (1, 2, 3), 0.9) + gn('potcrate', (1, 2, 3)) + gn('potvat', (2, 4)),
    porch=gn('potvatgroup', (1, 2, 3), 0.9) + gn('potcrate', (1, 2, 3)) + gn('potbowlbundle', (2,)),
)
CL['酒'] = dict(
    shelf=gn('winebottle', range(1, 5), 0.92) + gn('winecup', range(1, 5), 0.9),
    top=gn('winejar', (1,), 0.9),
    counter=gn('winecup', (1, 2, 3, 4)) + gn('winejar', (1,)),
    floor=gn('winejar', (2, 3, 4, 5)) + gn('winelu', (2,)),
    porch=gn('winejar', (3, 4, 5)) + gn('winelu', (1,)),
)
CL['食'] = dict(
    shelf=gn('foodfruitrow', (1, 2, 3), 0.95) + gn('foodbing', (3,), 0.9) + gn('potbowl', (1, 3, 5)),
    top=gn('potbowl', (2, 4)) + gn('potjar', (1, 3)),
    counter=gn('foodbing', (1, 2, 4))
    + gn('foodsteam', (2, 3))
    + gn('foodpear', (1, 3))
    + gn('foodpomegranate', (1, 2, 3))
    + gn('foodapple', (1, 2))
    + gn('foodgrape', (1, 2, 3))
    + gn('foodjujube', (1, 2)),
    floor=gn('beansack', (1, 2, 3, 4)) + gn('foodmelon', (1, 2, 3)) + gn('foodjujube', (3, 4)) + gn('foodpear', (2,)),
    porch=gn('foodoven', (1, 2)) + gn('foodsteam', (1,)) + gn('foodmelon', (1, 3)),
    hang=gn('foodmeat', (1, 2, 3, 4)) + gn('foodgarlic', (1, 2, 3)),
)
CL['香'] = dict(
    shelf=gn('spicebowl', (1, 2, 3)) + gn('spicepacket', (1, 2, 3, 4)) + gn('spicejar', (1, 2, 3, 4)),
    top=gn('spicejar', (1, 2, 3, 4)) + gn('spicepacket', (1, 3)),
    counter=gn('spicetray', range(1, 6)) + gn('spicebasket', range(1, 5)),
    floor=gn('spicesack', range(1, 7)) + gn('spicebasket', (1, 3)),
    porch=gn('spicesack', range(1, 7)),
    hang=gn('spiceherb', (1, 2, 3)) + gn('foodgarlic', (2,)),
)
CL['铁'] = dict(
    shelf=gn('copperware', (1, 2, 3, 4)) + gn('coppermirror', (1, 2, 3)) + gn('ironlamp', (1, 2, 3)),
    top=gn('copperware', (1, 3)),
    counter=gn('ironboard', (1, 2, 3)) + gn('ironpot', (4,)) + gn('coppermirror', (2,)),
    floor=gn('ironpot', (1, 2, 3)) + gn('irontool', (3, 4)) + gn('ironlamp', (4,)),
    porch=gn('ironrack', (1, 2, 3)) + gn('ironpot', (1, 2, 3)),
    hang=gn('irontoolrow', range(1, 6)) + gn('ironleather', (1, 2, 3)),
    lean=gn('irontool', (1, 2)),
)
CL['木'] = dict(
    shelf=gn('woodsmall', range(1, 6)) + gn('woodchest', (4,)),
    top=gn('woodchest', (4,)),
    counter=gn('woodrope', (1, 2, 4)) + gn('woodtable', (1, 3)) + gn('woodwinnow', (3,)),
    floor=gn('woodbucket', (1, 2, 3))
    + gn('woodtub', (1, 2, 3))
    + gn('woodbasket', (1, 2, 3, 4))
    + gn('woodpack', (1, 2, 3))
    + gn('woodchest', (1, 2, 3)),
    porch=gn('woodbasket', (1, 2, 4))
    + gn('woodbucket', (1, 2, 4))
    + gn('woodstool', (1, 2))
    + gn('woodmat', (1, 3))
    + gn('woodfirewood', (1, 3, 4))
    + gn('woodtub', (1, 2)),
    hang=gn('woodrope', (3,)),
    lean=gn('woodbroom', (1, 2)) + gn('woodpole', (1, 2)) + gn('woodwinnow', (1, 2)) + gn('woodladder', (3,)),
)
CL['酒']['hang'] = gn('wineskin', (1, 2, 3))
WY = dict(irontool=0.35, woodwinnow=0.2, woodladder=0.6, woodpole=0.45, woodwheel=0.4, woodmat=0.2, woodbroom=0.35)


def front(K, L, C, r, near):
    """Things hung from the rail under the eaves or leaning against the door boards."""
    I = L.i
    xs, kd = I['xs'], I['kinds']
    for x0, x1, k in zip(xs[:-1], xs[1:], kd):
        if C.get('hang') and k in ('open', 'half') and r.uniform() < 0.72:
            c = [q for q in C['hang'] if q[0] in K.I and K.dim(q[0])[0] < x1 - x0 - 0.35]
            if c:
                n, sc, _ = c[int(r.integers(len(c)))]
                x, y = L((x0 + x1) / 2 + r.uniform(-0.5, 0.5) * max(0, x1 - x0 - 0.4 - K.dim(n)[0]), -0.02)
                K.put(n, x, y, I['H'] - 0.25, L.a + r.normal(0, 0.03), sc)
        ln = C.get('lean') or CL['木']['lean']
        if k in ('boards', 'window') and r.uniform() < (0.8 if C.get('lean') else 0.28):
            n, sc, _ = ln[int(r.integers(len(ln)))]
            if n in K.I:
                u = x0 + 0.62 if k == 'boards' else (x0 + 0.55 if r.uniform() < 0.5 else x1 - 0.55)
                x, y = L(u, -0.08 - WY[n.split('_')[1]])
                K.put(n, x, y, I['sockets'][-1]['p'][2], L.a, sc)


def lay(K, L, items, p, w, r, gap=(0.02, 0.08), turn=0.05, skip=0.06, back=0.0):
    items = [q for q in items if q[0] in K.I]
    t = -w / 2
    miss = 0
    while items and t < w / 2 - 0.15 and miss < 8:
        n, sc, rz = items[int(r.integers(len(items)))]
        I = K.I[n]
        W, D, _ = [q * sc for q in K.dim(n)]
        q = abs(math.cos(rz)) > 0.7
        w1, d1 = (W, D) if q else (D, W)
        if r.uniform() < skip:
            t += r.uniform(0.1, 0.3)
            continue
        if t + w1 > w / 2 + 0.05:
            miss += 1
            continue
        cx, cy = [(a + b) / 2 * sc for a, b in zip(I['lo'][:2], I['hi'][:2])]
        a = L.a + rz + r.normal(0, turn)
        x, y = L(p[0] + t + w1 / 2, p[1] + back)
        K.put(
            n,
            x - (cx * math.cos(a) - cy * math.sin(a)),
            y - (cx * math.sin(a) + cy * math.cos(a)),
            p[2] - max(-0.012, min(I['lo'][2], 0)) * 0,
            a,
            sc,
        )
        t += w1 + r.uniform(*gap)


def cloths(K, placed, reach=62, seed=23):
    if 'C_bolts_01' not in K.I:
        return
    r = np.random.default_rng(seed)
    T = list(CL)
    last = None
    for q in placed:
        if reach_(q, 8) > reach or q.get('tavern') or q.get('trade'):
            continue
        key = (round(q['x']), round(q['y']))
        t = CT.get(key) or (str(r.choice([k for k in T if k != last])) if r.uniform() < 0.92 else None)
        if not t:
            continue
        last = t
        q['trade'] = t
        L = Local(q)
        C = CL[t]
        front(K, L, C, r, True)
        for s in L.i['sockets']:
            k = s['t']
            p = s['p']
            if k == 'shelf':
                lay(K, L, C['top'] if p[2] > 1.7 and r.uniform() < 0.6 else C['shelf'], p, s['w'], r)
            elif k == 'counter':
                lay(K, L, C['counter'], p, s['w'], r, gap=(0.1, 0.55), turn=0.12, skip=0.25)
            elif k == 'floor':
                lay(K, L, C['floor'], (p[0], p[1] - 0.1, p[2]), s['w'], r, gap=(0.05, 0.3), turn=0.2)
            elif k == 'porch':
                for x0, x1, kd in zip(s['xs'][:-1], s['xs'][1:], s['kinds']):
                    if kd != 'door' and x1 - x0 > 1.7 and r.uniform() < (0.55 if t != '绢' or key not in CT else 0):
                        lay(
                            K,
                            L,
                            C['porch'],
                            ((x0 + x1) / 2, p[1] - 0.32, p[2] if False else 0.02),
                            x1 - x0 - 0.3,
                            r,
                            skip=0,
                            turn=0.12,
                        )


def hands(K, z):
    """Items placed by hand near the camera positions."""
    for n, x, y, h, a, sc in HAND2:
        K.put(n, x, y, z(x, y) if h is None else h, a, sc)


HAND2 = [
    ('C_hang_02', 8.35, -17.1, None, -H + 0.10, 1.0),
    ('C_banner_05', 7.95, -13.0, None, -H + 0.1, 1.0),
    ('C_bolts_05', 8.75, -14.5, None, -H, 1.0),
    ('C_sack_02', 8.95, -18.9, None, 0.4, 1.0),
    ('C_sack_01', 8.62, -18.45, None, 1.3, 1.0),
    ('C_rug_04', -8.55, -13.25, None, H - 0.06, 1.0),
    ('C_rug_02', -8.75, -10.9, None, H + 0.15, 1.0),
    ('C_banner_03', -8.0, -15.2, None, H, 1.0),
]


def goods(K, placed, reach=70, seed=21):
    """Stock every shop within 70 m of the camera; one trade per shop, neighbors differ."""
    if not TRADE:
        K.miss.add('G_货物')
        return
    r = np.random.default_rng(seed)
    T = list(TRADE)
    last = None
    for q in placed:
        if reach_(q, 8) > reach or q.get('tavern'):
            continue
        L = Local(q)
        t = str(r.choice([k for k in T if k != last]))
        t = HAND.get((round(q['x']), round(q['y'])), t)
        last = t
        tr = TRADE[t]
        q['trade'] = t
        for s in L.i['sockets']:
            k = s['t']
            p = s['p']
            near = math.hypot(q['x'] + 3, q['y'] + 15) < 34
            if k == 'shelf' and near:
                fill(K, L, tr['shelf'], p, s['w'], s['d'], 0.44, r)
            elif k == 'counter':
                fill(K, L, tr['counter'], p, s['w'], s['d'], 0.6, r)
            elif k in ('floor', 'floor2'):
                fill(K, L, tr['floor'], p, s['w'], s['d'], 1.6, r, gap=(0.05, 0.3), turn=0.35)
            elif k == 'lean' and tr.get('lean'):
                fill(K, L, tr['lean'], p, 0.7, 0.5, 2.4, r)
            elif k == 'porch' and tr.get('porch'):
                for x0, x1, kd in zip(s['xs'][:-1], s['xs'][1:], s['kinds']):
                    if kd != 'door' and r.uniform() < 0.75:
                        fill(
                            K,
                            L,
                            tr['porch'],
                            ((x0 + x1) / 2, p[1] - 0.05, p[2]),
                            x1 - x0 - 0.5,
                            0.75,
                            1.1,
                            r,
                            gap=(0.04, 0.25),
                            turn=0.3,
                            skip=0.2,
                        )


HAND = {}


def awnings(K, G, TN, TE, placed, seed=31):
    """Awnings put out in front of shops, on about 35% of them."""
    A = K.names('C_awning', 'C_matshade')
    r = np.random.default_rng(seed)
    Bn = K.names('C_banner')
    if not A:
        K.miss.add('C_awning')
        return
    for q in placed:
        if reach_(q) > 110 or q.get('tavern'):
            continue
        L = Local(q)
        W = L.i['W']
        f = AWN.get((round(q['x']), round(q['y'])))
        if f != 0 and (f or r.uniform() < 0.35):
            c = [n for n in A if K.dim(n)[0] < W + 0.6] or A
            n = f if isinstance(f, str) else str(r.choice(c))
            I = K.I[n]
            x, y = L(r.uniform(-0.5, 0.5) * max(0, W - K.dim(n)[0]), -L.i['yf'] + 0.25 - I['hi'][1])
            K.put(n, x, y, 0.0, L.a)
        if Bn and r.uniform() < 0.4 and f is None:
            x, y = L((W / 2 - 0.15) * r.choice([-1, 1]), -L.i['yf'] - 0.15)
            K.put(str(r.choice(Bn)), x, y, 0, L.a + r.normal(0, 0.2))


AWN = {(10, -23): 0, (10, -16): 0, (-10, -12): 0, (-10, -20): 0}
CT = {
    (10, -23): '绢',
    (10, -16): '绢',
    (-10, -12): '毯',
    (-10, -20): '陶',
    (-20, -10): '酒',
    (10, 14): '食',
    (10, 21): '香',
    (18, 10): '木',
    (18, -10): '食',
    (-24, -10): '铁',
    (-10, -29): '香',
    (-16, 10): '酒',
}


def ztop(P, dn=9.5):
    """Cast a ray straight down onto a roof or the street. Only use before placing trees."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for x, y in P:
        ok, p, n, _, o, _ = sc.ray_cast(dg, (x, y, dn), (0, 0, -1))
        if ok and n.z > 0.25:
            out.append((*p, *n, o.name.startswith('街面')))
    return np.array(out)


LF = [(-6.55, -27.4), (-6.5, -18.8), (6.5, -18.0), (6.6, -9.9), (6.6, -29.5), (-6.6, 17.2), (6.5, 13.6), (-6.4, 27)]


def fallen(K, n=26000, seed=17):
    """Fallen leaves on roofs and street under trees; grass in the tile rows. Late August, leaves just starting to drop, not many."""
    import mb as B
    import mats
    import ground as G

    r = np.random.default_rng(seed)
    C = np.array(LF)[r.integers(len(LF), size=n)]
    P = C + r.normal(0, 3.1, (n, 2))
    w = np.clip(0.25 + 2.2 * G.fbm(P[:, 0] * 0.8, P[:, 1] * 0.8, 3, 55), 0.04, 1)
    P = P[(r.uniform(size=n) < w) & (np.abs(P[:, 0]) < 16.5)]
    f = look.ROOT + '/data/fallen.npy'
    b = look.ROOT + '/data/block.blend'
    if os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(b):
        H = np.load(f)
    else:
        H = ztop(P)
        np.save(f, H)
    if not len(H):
        return
    H = H[(H[:, 6] < 0.5) | (r.uniform(size=len(H)) < 0.30)]
    k = len(H)
    N = H[:, 3:6] + r.normal(0, 0.16, (k, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    a = r.uniform(0, 6.28, k)
    X = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    X -= N * (X * N).sum(1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = np.cross(N, X)
    s = r.uniform(0.011, 0.021, k)
    u = np.linspace(0, 2 * np.pi, 9)[:-1]
    V = [(0, 0, -0.12)] + [
        (
            1.0 * math.cos(q) * (1 if math.cos(q) < 0 else 1.15),
            0.46 * math.sin(q),
            0.16 * math.sin(q) ** 2 + 0.10 * math.cos(q) ** 2,
        )
        for q in u
    ]
    F = [(0, i + 1, (i + 1) % 8 + 1) for i in range(8)]
    L = B.MB()
    L.add(V, F, [[(0, 0)] * 3] * 8, 'fall')
    m = B.MB()
    m.inst(L, B.mat4(X * s[:, None], Y * s[:, None], N * s[:, None], H[:, :3] + N * 0.004), var=r.uniform(0, 1, k))
    t = mats.NT('落叶')
    c = t.mix(t.ramp(t.var, 0.12, 0.5), (0.105, 0.125, 0.030), (0.40, 0.29, 0.060))
    c = t.mix(t.ramp(t.var, 0.55, 0.95), c, (0.17, 0.095, 0.040))
    m.build('落叶', {'fall': t.fin(c, 0.7)})
    W = K.names('W_roof')
    Q = H[H[:, 2] > 2.4]
    for x, y, z in (Q[r.choice(len(Q), min(46, len(Q)), replace=False), :3] if W and len(Q) else []):
        K.put(str(r.choice(W)), x, y, z - 0.012, r.uniform(0, 6.28), r.uniform(0.6, 1.15))


def wineshop(K, placed, seed=3):
    """Tavern: wine counter at the door, jars against the wall, low tables and folding stools, a few seats by the upstairs railing."""
    r = np.random.default_rng(seed)
    for q in placed:
        if not q.get('tavern'):
            continue
        L = Local(q)
        z0 = 0.345
        z2 = L.i['sockets'][0]['p'][2]

        def at(n, u, v, z, a=0, s=1.0):
            if n in K.I:
                x, y = L(u, v)
                K.put(n, x, y, z, L.a + a, s)

        at('G_winelu_01', -3.25, 0.95, z0, 0.03)
        at('G_winejar_03', 3.5, -0.62, z0, 0.4, 0.92)
        at('G_winejar_02', 1.35, -0.55, z0, 1.1)
        at('G_winejar_05', -4.75, 2.6, z0, 1.4)
        at('C_banner_02' if 'C_banner_02' in K.I else 'C_banner_03', -5.75, -1.75, 0, 0.1)
        for u in np.arange(-4.4, 4.5, 1.35):
            at(f'G_winejar_{int(r.integers(2,6)):02d}', u + r.normal(0, 0.08), 6.35, z0, r.uniform(0, 6.28))
        for z, T in (
            (z0, ((0.1, 1.7, 0.1), (0.2, 4.1, -0.15), (3.3, 2.1, 1.5), (3.2, 4.7, 0.1), (-2.6, 4.2, 0.2))),
            (z2, ((-3.3, 1.25, 0.05), (-0.2, 1.15, -0.1), (3.1, 1.3, 0.1), (-1.6, 3.7, 1.4), (3.0, 4.0, 0.2))),
        ):
            for i, (u, v, a) in enumerate(T):
                at('G_woodtable_01', u, v, z, a)
                at(f'G_winecup_{i%4+1:02d}', u, v, z + 0.30, a, 0.86)
                for g in (-1, 1):
                    at(
                        'G_woodstool_01',
                        u + g * 0.95 + r.normal(0, 0.05),
                        v + r.normal(0, 0.12),
                        z,
                        a + g * 1.3 + r.normal(0, 0.2),
                        0.95,
                    )
        for u in (-3.4, 0.0):
            at(f'G_wineskin_{1+(u<0):02d}', u + 0.6, 0.05, z0 + 2.62)


# See the character list in kit/people.json. Women, old people, children and porters are mixed into the pedestrians
POSE = dict(
    walk=['P_01', 'P_02', 'P_13', 'P_05', 'P_14', 'P_01', 'P_17', 'P_15', 'P_07', 'P_13', 'P_14', 'P_02', 'P_16'],
    stand=['P_03', 'P_12', 'P_08', 'P_03'],
    sit=['P_04', 'P_18'],
    squat=['P_10', 'P_19'],
    keep=['P_08', 'P_12', 'P_03'],
    far=['P_01', 'P_02', 'P_13', 'P_14', 'P_05', 'P_17', 'P_15'],
)
LONG = {'P_05': (1.1, -1.1), 'P_15': (1.25, -1.35)}  # Pole carriers take up room front and back
CLEAR = [
    ((-1.3, -24.0), 4.2),
    ((4.3, -23.8), 2.6),
    ((6.4, -22.2), 1.6),
    ((8.2, -20.8), 1.9),
    ((8.9, -22.4), 1.6),
    ((1.0, -18.0), 2.2),
    ((6.0, 8.0), 3.0),
    ((3.9, 5.7), 1.9),
]  # Nobody stands right beside the camera, to avoid blocking the lens
# Placed by hand near the camera: (who, x, y, heading, standing height, None=street)
HERO = [
    ('P_19', -6.35, -15.6, 0.75, None),
    ('P_10', -3.55, -11.6, -1.9, None),
    ('P_07', -6.9, -11.1, -1.45, None),
    ('P_01', -2.15, -9.2, 0.10, None),
    ('P_02', -2.82, -9.0, 0.12, None),
    ('P_16', -0.75, -12.4, 0.35, None),
    ('P_13', -0.55, -6.6, 0.2, None),
    ('P_14', 0.12, -6.35, 0.16, None),
    ('P_17', 5.2, -13.4, 0.2, None),
    ('P_05', -3.6, -3.2, 1.75, None),
    ('P_15', 4.2, -7.6, 3.0, None),
    ('P_08', -1.3, 1.2, 2.6, None),
    ('P_03', -1.9, 2.3, -0.35, None),
    ('P_13', 8.35, -20.75, math.pi / 2 - 0.55, None),
    ('P_03', 8.72, -21.45, math.pi / 2 + 0.05, None),
    ('P_02', 7.75, -15.9, math.pi / 2 + 0.2, None),
    ('P_12', 11.25, -24.4, -H + 0.1, 0.24),
    ('P_08', 11.55, -21.9, -H - 0.2, 0.24),
    ('P_18', 10.6, -15.2, -H, 0.24),
]
LEAD = [
    ('A_camel_walk', 0.75, -14.3, (0.147, -1.32, 1.62)),
    ('A_camel_walk', 3.6, 31, (0.147, -1.32, 1.62)),
    ('A_donkey', -4.0, 14.2, (-0.03, -1.0, 0.92)),
    ('A_donkey', 14, 2.6, (-0.03, -1.0, 0.92)),
]


def leaders(K, z, add):
    """Animal handler: stands front-left of the animal, lead rope gripped in the right fist."""
    if 'P_06' not in K.I:
        return
    for n, x, y, mz in LEAD:
        o = [
            o
            for o in K.root.objects
            if o.name.split('.')[0] == n and abs(o.location.x - x) + abs(o.location.y - y) < 0.1
        ]
        if not o:
            continue
        o = o[0]
        a = o.rotation_euler[2]
        c, q = math.cos(a), math.sin(a)
        W = lambda p, ox=x, oy=y, oz=o.location.z, sc=o.scale[0], c=c, q=q: (
            ox + sc * (p[0] * c - p[1] * q),
            oy + sc * (p[0] * q + p[1] * c),
            oz + sc * p[2],
        )
        d = 1.25 if 'camel' in n else 0.95
        h = W((mz[0] + 0.36, mz[1] - d, 0))
        hz = z(h[0], h[1])
        add('P_06', h[0], h[1], a, None, True)
        g = lambda p: (h[0] + p[0] * c - p[1] * q, h[1] + p[0] * q + p[1] * c, hz + p[2])
        pts = [
            g((-0.15, -0.52, 0.96)),
            g((-0.16, -0.48, 1.05)),
            g((-0.33, -0.16, 1.02)),
            g((-0.42, 0.42, 0.97 if 'camel' in n else 0.84)),
            W(mz),
        ]
        cu = bpy.data.curves.new('缰绳', 'CURVE')
        cu.dimensions = '3D'
        cu.bevel_depth = 0.0062
        cu.resolution_u = 10
        sp = cu.splines.new('BEZIER')
        sp.bezier_points.add(len(pts) - 1)
        for b, pt in zip(sp.bezier_points, pts):
            b.co = pt
            b.handle_left_type = b.handle_right_type = 'AUTO'
        import mats

        m = bpy.data.materials.get('缰绳')
        if not m:
            t = mats.NT('缰绳')
            m = t.fin(t.mix(t.noise(240, 3, 0.6, t.obj), (0.10, 0.075, 0.045), (0.30, 0.235, 0.155)), 0.9)
        cu.materials.append(m)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new('缰绳', cu))


def people(K, G, TN, TE, placed, seed=77, near=88, far=260):
    r = np.random.default_rng(seed)
    z = lambda x, y: float(G.height(np.array([[float(x)]]), np.array([[float(y)]]), TN, TE)[0, 0])
    P = {k: [n for n in v if n in K.I] for k, v in POSE.items()}
    used = []
    who = []
    if not P['walk']:
        K.miss.add('P_行人')
        return
    for o in K.root.objects:
        if o.name[:2] == 'A_':
            f = 1.75 if 'camel' in o.name or 'cart' in o.name else 1.0
            for e in (-1, 0, 1):
                used.append(
                    (
                        o.location.x + e * f * 0.8 * math.sin(o.rotation_euler[2]),
                        o.location.y - e * f * 0.8 * math.cos(o.rotation_euler[2]),
                        1.6 if 'cart' in o.name else 1.05 if f > 1 else 0.7,
                    )
                )
        if o.name.startswith(('C_hang', 'C_rug_01', 'C_rug_04', 'C_bolts_04', 'C_bolts_05')):
            used += [
                (
                    o.location.x + q * math.cos(o.rotation_euler[2]),
                    o.location.y + q * math.sin(o.rotation_euler[2]),
                    0.75,
                )
                for q in (-0.6, 0, 0.6)
            ]
        if o.name.startswith(('G_', 'C_sack', 'C_rug_0', 'C_banner')) and o.location.z < 0.5:
            used.append((o.location.x, o.location.y, 0.66))
    clear = [(x, y, d) for (x, y), d in CLEAR]
    for c in TREE:
        used.append((*c, 0.7))

    def ok(x, y, d=0.62, lst=None):
        return all((x - a) ** 2 + (y - b) ** 2 > (max(d, e)) ** 2 for a, b, e in (used + clear if lst is None else lst))

    def pick(k, x, y, gap):  # Pick someone who hasn't appeared nearby
        c = [P[k][i] for i in r.permutation(len(P[k]))]
        near_ = [n for a, b, n in who if (a - x) ** 2 + (b - y) ** 2 < gap * gap]
        free = [n for n in c if n not in near_]
        return (free or c)[0]

    fl = None
    if os.environ.get(
        'FLIGHT'
    ):  # Continuous shot: nobody stands where the camera passes (radius 1.35 m, up to 3.4 m above ground)
        q = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'city/route24.npz'))[
            'p'
        ] - [-3024.3, 4794.6, 0]
        fl = q[(q[:, 2] < 3.4) & (np.abs(q[:, 0]) < 330) & (np.abs(q[:, 1]) < 130)][:, :2]

    def add(n, x, y, a, h=None, force=False, gap=5.5):
        if fl is not None and np.hypot(fl[:, 0] - x, fl[:, 1] - y).min() < 1.35:
            return False
        if n in P:
            n = pick(n, x, y, gap) if P[n] else None
        if n is None or n not in K.I:
            return False
        ex = [(x + e * math.sin(a), y - e * math.cos(a)) for e in LONG.get(n, ())]
        if not force and not (ok(x, y) and all(ok(u, v, 0.4) for u, v in ex)):
            return False
        sc = r.uniform(0.965, 1.035)
        K.put(
            n,
            x,
            y,
            (z(x, y) if h is None else h) - 0.004,
            a,
            (sc * r.uniform(0.98, 1.03), sc * r.uniform(0.98, 1.03), sc) if n != 'P_06' else 1.0,
        )
        used.append((x, y, 0.62))
        used.extend((u, v, 0.45) for u, v in ex)
        who.append((x, y, n))
        return n

    for n, x, y, a, h in HERO + ([('P_12', 1.05, -16.05, 2.9, None)] if os.environ.get('FLIGHT') else []):
        add(n, x, y, a, h, True)
    leaders(K, z, add)
    m = 0
    for _ in range(6000):
        if m >= near:
            break
        ns = r.uniform() < 0.72
        t = r.uniform(-21, 62) if ns else r.uniform(-30, 40)
        u = np.clip(r.normal(0, 3.4), -6.2, 6.2)
        x, y = (u, t) if ns else (t, u)
        f = r.uniform() < 0.5
        if y < -15.5 and abs(x) < 5:
            continue
        a = (0 if f else math.pi) + r.normal(0, 0.22) + (r.normal(0, 0.6) if r.uniform() < 0.15 else 0)
        a += 0 if ns else math.pi / 2
        w = r.uniform()
        if w < 0.24:  # Talking side by side: A on the left, B on the right half a step behind
            A, B = [('P_01', 'P_02'), ('P_13', 'P_14'), ('P_01', 'P_14'), ('P_13', 'P_16'), ('P_17', 'P_13')][
                int(r.integers(5))
            ]
            c, q = math.cos(a), math.sin(a)
            x2, y2 = x - 0.68 * c - 0.16 * q, y - 0.68 * q + 0.16 * c
            if ok(x, y) and ok(x2, y2) and not any((p - x) ** 2 + (o - y) ** 2 < 30 and n in (A, B) for p, o, n in who):
                m += bool(add(A, x, y, a, None, True)) + bool(add(B, x2, y2, a + r.normal(0, 0.06), None, True))
        else:
            m += bool(add('walk', x, y, a))
    # Stooping to pick through goods: standing in front of low sacks and melon piles
    for o in list(K.root.objects):
        if (
            o.name.startswith(('G_spicesack', 'G_beansack', 'C_sack_05', 'C_sack_03'))
            and o.location.z < 0.06
            and math.hypot(o.location.x, o.location.y + 8) < 60
            and r.uniform() < 0.5
        ):
            a = o.rotation_euler[2]
            d = 0.78
            x, y = o.location.x + d * math.sin(a), o.location.y - d * math.cos(a)
            if ok(x, y, 0.5, [(p, q, 0.5) for p, q, _ in who]):
                add('P_09', x, y, a + math.pi + r.normal(0, 0.12), None, True)
    for q in placed:  # Browsing in front of shops, sitting inside, leaning on columns
        d = reach_(q, 8)
        if d > 90 or q.get('tavern'):
            continue
        L = Local(q)
        W = L.i['W']
        H0 = L.i['sockets'][-1]['p'][2]
        xs = L.i['xs']
        if d > 9 and r.uniform() < 0.30:
            x, y = L(xs[int(r.integers(1, len(xs)))], -0.34)
            add('P_11', x, y, L.a + r.normal(0, 0.05), H0, ok(x, y, 0.3, [(a, b, 0.55) for a, b, _ in who]) and True)
        for _ in range(int(r.integers(0, 4 if d < 45 else 3))):
            k = 'squat' if r.uniform() < 0.24 else 'stand'
            x, y = L(r.uniform(-W / 2 + 0.4, W / 2 - 0.4), -r.uniform(0.95, 1.6))
            add(k, x, y, L.a + math.pi + r.normal(0, 0.5) if k == 'stand' else L.a + r.normal(0, 0.9))
        for so in L.i['sockets']:
            if so['t'] in ('counter', 'floor') and so['p'][1] < 1.2 and r.uniform() < 0.55:
                x, y = L(so['p'][0] + r.uniform(-0.3, 0.3), 1.5)
                if ok(x, y, 0.62, [(a, b, 0.62) for a, b, _ in who]):
                    add('sit' if so['t'] == 'floor' else 'keep', x, y, L.a + r.normal(0, 0.35), H0, True)
    for q in placed:  # Drinkers in the tavern
        if not q.get('tavern'):
            continue
        L = Local(q)
        z2 = L.i['sockets'][0]['p'][2]
        for n, u, v, a, h in (
            ('P_08', -3.2, 2.0, 0.1, 0.345),
            ('P_04', 1.05, 1.8, -1.4, 0.345),
            ('P_19', -0.85, 1.6, 1.3, 0.345),
            ('P_18', 3.3, 3.1, 0.1, 0.345),
            ('P_04', -2.3, 1.35, -1.3, z2),
            ('P_19', 0.8, 1.2, -1.2, z2),
            ('P_08', 4.0, 0.75, 0.5, z2),
            ('P_03', 1.9, 0.55, 0.2, z2),
            ('P_04', 3.1, 2.1, 0.1, z2),
        ):
            x, y = L(u, v)
            add(n, x, y, L.a + a, h, True)
    m = 0
    for _ in range(6000):
        if m >= far:
            break
        ns = r.uniform() < 0.6
        t = r.uniform(62, 338) if ns else r.choice([-1, 1]) * r.uniform(40, 250)
        u = np.clip(r.normal(0, 3.6), -7, 7)
        x, y = (u, t) if ns else (t, u)
        if x > 296:
            continue
        a = (0 if r.uniform() < 0.5 else math.pi) + r.normal(0, 0.2) + (0 if ns else math.pi / 2)
        m += bool(add('far' if r.uniform() < 0.8 else 'stand', x, y, a, None, False, 3.0))
    if os.environ.get('FLIGHT'):  # East Street foot traffic, denser near the market gate
        m = 0
        for _ in range(5000):
            if m >= 230:
                break
            x, y = float(r.uniform(38, 296)), float(np.clip(r.normal(0, 3.6), -6.4, 6.4))
            a = (H if r.uniform() < 0.42 else -H) + r.normal(0, 0.2) + (r.normal(0, 0.7) if r.uniform() < 0.15 else 0)
            m += bool(add('walk' if r.uniform() < 0.85 else 'stand', x, y, a, None, False, 4.0))
        for want, fx, fy, al in (
            (150, lambda: r.normal(0, 3.6), lambda: -24 - r.gamma(1.3, 75), 0.0),
            (16, lambda: -30.4 + r.normal(0, 1.1), lambda: r.uniform(-112, -46), 0.0),
        ):  # South Street, back lanes
            m = 0
            for _ in range(4000):
                if m >= want:
                    break
                x, y = float(fx()), float(fy())
                if abs(x) < 9 and abs(x) > 6.4 or y < -296:
                    continue
                a = (
                    (al if r.uniform() < 0.5 else math.pi)
                    + r.normal(0, 0.2)
                    + (r.normal(0, 0.8) if r.uniform() < 0.15 else 0)
                )
                m += bool(add('walk' if r.uniform() < 0.8 else 'stand', x, y, a, None, False, 4.0))


TREE = []


def report(K):
    print(
        'dressing',
        {k[:1] + '…' + str(sum(v for q, v in K.n.items() if q[:1] == k[:1])) for k in K.n},
        'missing',
        sorted(K.miss),
        flush=True,
    )


T0 = [0]


def tick(w):
    import time

    t = time.time()
    print(w, '%.1fs' % (t - T0[0] if T0[0] else 0), flush=True)
    T0[0] = t


def every(K, G, TN, TE, placed, L=None):
    tick('始')
    fallen(K)
    wineshop(K, placed)
    tick('落叶酒楼')
    trees(K, G, TN, TE)
    weeds(K, G, TN, TE, placed)
    tick('草木')
    animals(K, G, TN, TE)
    goods(K, placed)
    cloths(K, placed)
    tick('货')
    hands(K, lambda x, y: float(G.height(np.array([[float(x)]]), np.array([[float(y)]]), TN, TE)[0, 0]))
    awnings(K, G, TN, TE, placed)
    people(K, G, TN, TE, placed)
    tick('人')
    tone()
    report(K)

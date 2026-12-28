"""Letter the flags and banners and hang wooden signboards under the eaves. Called by film.py at render time, without re-saving the large base file. Text images and the wording for each come from tools/lettering.py.
The lettering is dyed into the cloth: it is a colour change within the same cloth material, so it follows the folds and shows in transmitted light; written on both sides so it is not mirrored from behind.
"""

import bpy
import os
import json
import math
import numpy as np
import look

R = look.ROOT
D = R + '/assets/zi/'
HX, HY = -3024.3, 4794.6
SZ = dict(
    C_banner_01=(0.50, 1.45),
    C_banner_02=(0.40, 2.1),
    C_banner_03=(0.54, 1.7),
    C_banner_04=(0.52, 1.24),
    C_banner_05=(0.62, 1.15),
)
COL = 6
INK = (0.020, 0.018, 0.016)
PALE = (0.66, 0.655, 0.60)
LIGHT = ('C_banner_02', 'C_banner_04')


def new(nt, t, **k):
    n = nt.nodes.new(t)
    for a, v in k.items():
        setattr(n, a, v)
    return n


def dye(name, rows, cells):
    """Insert a stage after the cloth base colour: pick the cell of the text image by this flag's index"""
    c = bpy.data.collections[name]
    o = [o for o in c.objects if o.type == 'MESH'][0]
    me = o.data
    m = me.materials[0]
    nt = m.node_tree
    L = nt.links
    w, h = SZ[name]
    mi = np.empty(len(me.polygons), 'i')
    me.polygons.foreach_get('material_index', mi)
    nr = np.empty(len(mi) * 3, 'f')
    me.polygons.foreach_get('normal', nr)
    front = nr.reshape(-1, 3)[mi == 0, 0].mean() > 0
    if name == 'C_banner_01':  # every flag used to carry the same "酒": remove it
        import bmesh

        b = bmesh.new()
        b.from_mesh(me)
        bmesh.ops.delete(b, geom=[f for f in b.faces if f.material_index == 5], context='FACES')
        b.to_mesh(me)
        b.free()
    bs = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    src = bs.inputs['Base Color'].links[0].from_socket
    to = [l.to_socket for l in list(src.links)]
    M = lambda op, a, b=None: (
        lambda n: (
            [
                L.new(v, n.inputs[i]) if hasattr(v, 'links') else setattr(n.inputs[i], 'default_value', v)
                for i, v in enumerate((a, b))
                if v is not None
            ],
            n.outputs[0],
        )[1]
    )(new(nt, 'ShaderNodeMath', operation=op))
    uv = new(nt, 'ShaderNodeUVMap', uv_map='UVMap')
    sp = new(nt, 'ShaderNodeSeparateXYZ')
    L.new(uv.outputs[0], sp.inputs[0])
    u = M('DIVIDE', sp.outputs[0], w)
    v = sp.outputs[1]
    if name == 'C_banner_04':
        tc = new(nt, 'ShaderNodeTexCoord')
        s2 = new(nt, 'ShaderNodeSeparateXYZ')
        L.new(tc.outputs['Object'], s2.inputs[0])
        v = M('ADD', v, M('MULTIPLY', M('LESS_THAN', s2.outputs[2], 2.475), 0.62))
    v = M('DIVIDE', v, h)
    g = new(nt, 'ShaderNodeNewGeometry').outputs['Backfacing']
    bk = g if front else M('SUBTRACT', 1.0, g)
    u = M(
        'ADD', M('MULTIPLY', u, M('SUBTRACT', 1.0, M('MULTIPLY', bk, 2.0))), bk
    )  # mirror the lettering on the back face
    u = M('MINIMUM', M('MAXIMUM', u, 0.004), 0.996)
    v = M('MINIMUM', M('MAXIMUM', v, 0.004), 0.996)
    at = new(nt, 'ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name='zi')
    i = M('ROUND', at.outputs['Factor'])
    q = M('FLOOR', M('DIVIDE', M('ADD', i, 0.01), COL))
    s = M('SUBTRACT', i, M('MULTIPLY', q, COL))
    xy = new(nt, 'ShaderNodeCombineXYZ')
    L.new(M('DIVIDE', M('ADD', u, s), COL), xy.inputs[0])
    L.new(M('SUBTRACT', 1.0, M('DIVIDE', M('ADD', v, q), rows)), xy.inputs[1])
    im = new(nt, 'ShaderNodeTexImage')
    im.image = bpy.data.images.load(D + name + '.png')
    im.image.colorspace_settings.name = 'Non-Color'
    im.extension = 'CLIP'
    L.new(xy.outputs[0], im.inputs[0])
    mx = new(nt, 'ShaderNodeMix', data_type='RGBA')
    L.new(src, mx.inputs[6])
    mx.inputs[7].default_value = (*(PALE if name in LIGHT else INK), 1)
    L.new(M('MULTIPLY', im.outputs[0], 0.80 if name in LIGHT else 0.93), mx.inputs[0])
    [L.new(mx.outputs[2], t) for t in to]
    CELL[name] = np.array([(x, y, k) for x, y, z, k in cells])


CELL = {}


def wood():
    m = bpy.data.materials.new('招牌木')
    nt = m.node_tree
    L = nt.links
    bs = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    out = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'][0]
    at = new(nt, 'ShaderNodeAttribute', attribute_name='纹')
    n1 = new(nt, 'ShaderNodeTexNoise')
    n1.inputs['Scale'].default_value = 1.0
    n1.inputs['Detail'].default_value = 6
    L.new(at.outputs['Vector'], n1.inputs['Vector'])
    rp = new(nt, 'ShaderNodeValToRGB')
    rp.color_ramp.elements[0].position = 0.36
    rp.color_ramp.elements[1].position = 0.68
    rp.color_ramp.elements[0].color = (0.085, 0.058, 0.038, 1)
    rp.color_ramp.elements[1].color = (0.235, 0.170, 0.112, 1)
    L.new(n1.outputs[0], rp.inputs[0])
    b = new(nt, 'ShaderNodeAttribute', attribute_name='底')
    hs = new(nt, 'ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY')
    hs.inputs[0].default_value = 1
    L.new(rp.outputs[0], hs.inputs[6])
    L.new(b.outputs['Color'], hs.inputs[7])
    uv = new(nt, 'ShaderNodeUVMap', uv_map='字')
    im = new(nt, 'ShaderNodeTexImage')
    im.image = bpy.data.images.load(D + 'boards.png')
    im.image.colorspace_settings.name = 'Non-Color'
    im.extension = 'CLIP'
    L.new(uv.outputs[0], im.inputs[0])
    c = new(nt, 'ShaderNodeAttribute', attribute_name='墨')
    mx = new(nt, 'ShaderNodeMix', data_type='RGBA')
    L.new(hs.outputs[2], mx.inputs[6])
    L.new(c.outputs['Color'], mx.inputs[7])
    L.new(im.outputs[0], mx.inputs[0])
    L.new(mx.outputs[2], bs.inputs['Base Color'])
    bs.inputs['Roughness'].default_value = 0.72
    bp = new(nt, 'ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.35
    bp.inputs['Distance'].default_value = 0.004
    L.new(n1.outputs[0], bp.inputs['Height'])
    L.new(bp.outputs[0], bs.inputs['Normal'])
    g = bpy.data.node_groups.get('尘霾')
    if g:
        q = new(nt, 'ShaderNodeGroup')
        q.node_tree = g
        L.new(bs.outputs[0], q.inputs[0])
        L.new(q.outputs[0], out.inputs['Surface'])
    return m


def boards(S):
    V = []
    F = []
    UV = []
    GR = []
    BA = []
    IN = []
    rr = np.random.default_rng(7)

    def quad(p, uv, gr, ba, ink):
        i = len(V)
        V.extend(p)
        F.append((i, i + 1, i + 2, i + 3))
        UV.extend(uv)
        GR.extend(gr)
        BA.extend([ba] * 4)
        IN.extend([ink] * 4)

    def box(T, lo, hi, ba, ink, face=None, gx=True):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        o = rr.uniform(0, 40, 3)
        P = lambda x, y, z: T((x, y, z))
        g = lambda x, y, z: tuple(np.array((x * 2.2, y * 30, z * 30) if gx else (x * 30, y * 30, z * 2.2)) + o)
        N = [(-1.0, -1.0)] * 4  # grain runs along the board
        for k, c in enumerate(
            (
                ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
                ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)),
                ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)),
                ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)),
                ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
                ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)),
            )
        ):
            uv = N
            if face and k in (0, 1):
                a, b, c_, d = face
                uv = [(a, d), (c_, d), (c_, b), (a, b)]
            quad([P(*q) for q in c], uv, [g(*q) for q in c], ba, ink)

    for s in S:
        ca, sa = math.cos(s['rz']), math.sin(s['rz'])
        w, h = s['w'], s['h']
        big = s.get('big')
        dark = rr.uniform() < 0.45 or big
        ink = (0.60, 0.585, 0.53) if dark else (0.018, 0.016, 0.014)
        k = rr.uniform(0.8, 1.15)
        ba = (0.36 * k, 0.30 * k, 0.27 * k) if dark else (1.35 * k, 1.25 * k, 1.12 * k)
        tl = rr.normal(0, 0.02)
        v0 = -1.22 if big else -0.60
        zt = s['eave'] - (0.02 if big else 0.0)

        def T(
            p, s=s, ca=ca, sa=sa, v0=v0, zt=zt, tl=tl
        ):  # signboard local coordinates (front -Y, hang point on the top edge) → street
            x, y, z = p
            x, z = x + z * tl, z - x * tl
            if s['side']:
                a = 1.5708 * (1 if s['u'] < 0 else -1)
                x, y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
            X, Y = s['u'] + x, v0 + y
            return (HX + s['x'] + X * ca - Y * sa, HY + s['y'] + X * sa + Y * ca, zt + z)

        t = 0.018 if not big else 0.03
        box(T, (-w / 2, -t, -0.10 - h), (w / 2, t, -0.10), ba, ink, s['uv'], not s['side'])
        e = 0.028
        bb = tuple(q * 0.72 for q in ba)
        for lo, hi in (
            ((-w / 2 - e, -t - 0.012, -0.10), (w / 2 + e, t + 0.012, -0.10 + e)),
            ((-w / 2 - e, -t - 0.012, -0.10 - h - e), (w / 2 + e, t + 0.012, -0.10 - h)),
        ):
            box(T, lo, hi, bb, ink, None, True)
        for q in (-1, 1):
            box(
                T,
                (q * (w * 0.36) - 0.006, -0.006, -0.08),
                (q * (w * 0.36) + 0.006, 0.006, 0.32),
                (0.9, 0.75, 0.5),
                ink,
                None,
                False,
            )  # hemp cord, hung from the eave rafters
    me = bpy.data.meshes.new('招牌')
    me.from_pydata(V, [], F)
    u = me.uv_layers.new(name='字')
    u.data.foreach_set('uv', np.array(UV, 'f').ravel())
    me.attributes.new('纹', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.array(GR, 'f').ravel())
    for n, a in (('底', BA), ('墨', IN)):
        me.attributes.new(n, 'FLOAT_COLOR', 'POINT').data.foreach_set(
            'color', np.c_[np.array(a, 'f'), np.ones(len(a), 'f')].ravel()
        )
    me.materials.append(wood())
    me.update()
    o = bpy.data.objects.new('招牌', me)
    bpy.context.scene.collection.objects.link(o)
    print('signboards', len(S), 'boards', len(F), 'faces')


def apply():
    J = json.load(open(D + 'cells.json'))
    for k, c in J['旗'].items():
        dye(k, math.ceil(len(c) / COL), c)
    n = 0
    for o in bpy.data.objects:
        if o.instance_type == 'COLLECTION' and o.instance_collection and o.instance_collection.name.split('.')[0] in SZ:
            c = CELL[o.instance_collection.name.split('.')[0]]
            d = np.hypot(c[:, 0] - o.location.x, c[:, 1] - o.location.y)
            k = c[d.argmin(), 2] if d.min() < 0.05 else None
            if k is not None:
                o['zi'] = float(k)
                n += 1
    print('banners lettered', n)
    boards(J['招牌'])

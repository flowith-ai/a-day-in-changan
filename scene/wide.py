"""Full city assembly with real materials: layout from city.py, house types from citykit, trees from the lightweight version of kit/plants. Haze is written into the materials, layered by height, not composited.
Usage: tools/bl.sh scene/wide.py tag sec,sec,sec [width] [samples]   saves out/tag_sec.jpg; the first build saves data/city.blend, add rebuild to rebuild
"""

import bpy
import sys
import os
import json
import math
import time
import numpy as np

sys.path.insert(0, 'scene')
import look
import light
import mats
import city
import ground as G
from mats import NT

R = look.ROOT
T0 = time.time()
BL = R + '/data/city.blend'


def log(*a):
    print(f'[{time.time()-T0:5.1f}s]', *a, flush=True)


DUST = (1.32, 1.42, 1.51)
BLUE = (0.78, 1.04, 1.36)
K0, HS, KB = 0.00021, 170.0, 0.000017  # low dust: extinction per metre, layer thickness; clear air above


def haze_group():
    if '尘霾' in bpy.data.node_groups:
        return bpy.data.node_groups['尘霾']
    g = bpy.data.node_groups.new('尘霾', 'ShaderNodeTree')
    g.interface.new_socket('S', in_out='INPUT', socket_type='NodeSocketShader')
    g.interface.new_socket('S', in_out='OUTPUT', socket_type='NodeSocketShader')
    N = g.nodes.new
    l = g.links.new

    def m(op, a, b=0.0, c=None):
        x = N('ShaderNodeMath')
        x.operation = op
        for i, v in enumerate((a, b) + ((c,) if c is not None else ())):
            l(v, x.inputs[i]) if hasattr(v, 'is_output') else setattr(x.inputs[i], 'default_value', v)
        return x.outputs[0]

    gi = N('NodeGroupInput')
    go = N('NodeGroupOutput')
    d = N('ShaderNodeCameraData').outputs['View Distance']
    ge = N('ShaderNodeNewGeometry')
    s1 = N('ShaderNodeSeparateXYZ')
    s2 = N('ShaderNodeSeparateXYZ')
    l(ge.outputs['Position'], s1.inputs[0])
    l(ge.outputs['Incoming'], s2.inputs[0])
    pz = s1.outputs[2]
    zc = m('ADD', pz, m('MULTIPLY', s2.outputs[2], d))
    dz = m('SUBTRACT', pz, zc)
    dz = m(
        'MULTIPLY',
        m('MAXIMUM', m('ABSOLUTE', dz), 0.5),
        m('SUBTRACT', m('MULTIPLY', m('GREATER_THAN', dz, 0.0), 2.0), 1.0),
    )
    ex = lambda z: m('EXPONENT', m('MULTIPLY', m('MAXIMUM', z, -20.0), -1 / HS))
    lay = m('MULTIPLY', m('DIVIDE', m('SUBTRACT', ex(zc), ex(m('ADD', zc, dz))), dz), HS)
    dn = m('DIVIDE', m('MULTIPLY', d, d), m('ADD', d, 60.0))
    td = m('MULTIPLY', m('MULTIPLY', dn, K0), lay)
    tb = m('MULTIPLY', dn, KB)
    t = m('ADD', td, tb)
    f = m('SUBTRACT', 1.0, m('EXPONENT', m('MULTIPLY', t, -1.0)))
    lp = N('ShaderNodeLightPath')
    f = m('MULTIPLY', f, lp.outputs['Is Camera Ray'])
    mx = N('ShaderNodeMix')
    mx.data_type = 'RGBA'
    l(m('DIVIDE', tb, m('MAXIMUM', t, 1e-6)), mx.inputs[0])
    mx.inputs[6].default_value = (*DUST, 1)
    mx.inputs[7].default_value = (*BLUE, 1)
    e = N('ShaderNodeEmission')
    l(mx.outputs[2], e.inputs[0])
    ms = N('ShaderNodeMixShader')
    l(f, ms.inputs[0])
    l(gi.outputs[0], ms.inputs[1])
    l(e.outputs[0], ms.inputs[2])
    l(ms.outputs[0], go.inputs[0])
    return g


def finish_mats():
    """Every material: add haze; roof tiles and walls get random per-house variation in value and warmth."""
    g = haze_group()
    for m in bpy.data.materials:
        if not m.node_tree or m.get('霾'):
            continue
        m['霾'] = 1
        nt = m.node_tree
        o = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL']
        if not o or not o[0].inputs[0].links:
            continue
        if m.name.split('.')[0] in VARY:
            b = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
            s = b.inputs['Base Color']
            lk = s.links[0].from_socket
            oi = nt.nodes.new('ShaderNodeObjectInfo')
            r = nt.nodes.new('ShaderNodeValToRGB')
            e = r.color_ramp.elements
            lo, mi, hi = VARY[m.name.split('.')[0]]
            e[0].color = (*lo, 1)
            e[1].color = (*hi, 1)
            q = e.new(0.5)
            q.color = (*mi, 1)
            nt.links.new(oi.outputs['Random'], r.inputs[0])
            x = nt.nodes.new('ShaderNodeMix')
            x.data_type = 'RGBA'
            x.blend_type = 'MULTIPLY'
            x.clamp_result = False
            x.inputs[0].default_value = 1.0
            nt.links.new(lk, x.inputs[6])
            nt.links.new(r.outputs[0], x.inputs[7])
            nt.links.new(x.outputs[2], s)
        m.cycles.emission_sampling = 'NONE'
        b_ = (
            [q for q in nt.nodes if q.type == 'BSDF_PRINCIPLED']
            if m.name.startswith(('街面', '城内土', '朱雀大街土', '农田', '园圃'))
            else []
        )
        [
            setattr(q.inputs['Specular IOR Level'], 'default_value', 0.12) for q in b_
        ]  # soil does not emit; otherwise every face in the city would be treated as a light

        def put(s):
            if not s.links:
                return
            q = nt.nodes.new('ShaderNodeGroup')
            q.node_tree = g
            nt.links.new(s.links[0].from_socket, q.inputs[0])
            nt.links.new(q.outputs[0], s)

        def go(s):
            if not s.links:
                return
            n = s.links[0].from_node
            if n.type == 'MIX_SHADER':
                k = [q.links[0].from_node.type if q.links else '' for q in n.inputs[1:3]]
                if 'BSDF_TRANSPARENT' in k:
                    go(n.inputs[2 if k[0] == 'BSDF_TRANSPARENT' else 1])
                    return
            if n.type == 'BSDF_PRINCIPLED' and n.inputs['Alpha'].links:
                a = n.inputs['Alpha'].links[0].from_socket
                nt.links.remove(n.inputs['Alpha'].links[0])
                n.inputs['Alpha'].default_value = 1.0
                q = nt.nodes.new('ShaderNodeGroup')
                q.node_tree = g
                x = nt.nodes.new('ShaderNodeMixShader')
                tr = nt.nodes.new('ShaderNodeBsdfTransparent')
                nt.links.new(n.outputs[0], q.inputs[0])
                nt.links.new(a, x.inputs[0])
                nt.links.new(tr.outputs[0], x.inputs[1])
                nt.links.new(q.outputs[0], x.inputs[2])
                nt.links.new(x.outputs[0], s)
                return
            put(s)

        go(o[0].inputs[0])


VARY = {
    '灰瓦': ((0.62, 0.62, 0.64), (1.0, 0.98, 0.95), (1.55, 1.45, 1.28)),
    '灰砖': ((0.85, 0.85, 0.85), (1, 1, 1), (1.15, 1.12, 1.08)),
    '茅草': ((0.6, 0.58, 0.55), (1, 1, 1), (1.45, 1.35, 1.15)),
}


def inst(name, ob, pos, rz, sc):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pos))
    me.vertices.foreach_set('co', np.asarray(pos, np.float32).ravel())
    rot = np.zeros((len(pos), 3), np.float32)
    rot[:, 2] = rz
    for a, v in (('rot', rot), ('scl', np.asarray(sc, np.float32))):
        me.attributes.new(a, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', v.ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    g = bpy.data.node_groups.new('G_' + name, 'GeometryNodeTree')
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = g.nodes.new
    l = g.links.new
    i = N('NodeGroupInput')
    u = N('NodeGroupOutput')
    p = N('GeometryNodeInstanceOnPoints')
    oi = N('GeometryNodeObjectInfo')
    oi.inputs['Object'].default_value = ob
    oi.inputs['As Instance'].default_value = True
    at = []
    for a in ('rot', 'scl'):
        q = N('GeometryNodeInputNamedAttribute')
        q.data_type = 'FLOAT_VECTOR'
        q.inputs[0].default_value = a
        at.append(q)
    e = N('FunctionNodeEulerToRotation')
    l(i.outputs[0], p.inputs['Points'])
    l(oi.outputs['Geometry'], p.inputs['Instance'])
    l(at[0].outputs[0], e.inputs[0])
    l(e.outputs[0], p.inputs['Rotation'])
    l(at[1].outputs[0], p.inputs['Scale'])
    l(p.outputs[0], u.inputs[0])
    o.modifiers.new('g', 'NODES').node_group = g
    return o


def grid_mesh(n, X, Y, Z, mat, smooth=True):
    nx, ny = X.shape
    me = bpy.data.meshes.new(n)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3).astype('f')
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')
    i = i.ravel()
    j = j.ravel()
    F = np.stack([i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1], 1)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.astype('i').ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', (np.arange(len(F)) * 4).astype('i'))
    me.polygons.foreach_set('use_smooth', np.full(len(F), smooth))
    me.materials.append(mat)
    me.update(calc_edges=True)
    o = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(o)
    return o


# ---------- Ground ----------
def st(t, pos, sc, det=5, ro=0.6):
    q = t.n('ShaderNodeMapping')
    q.inputs['Scale'].default_value = sc
    t.l(pos, q.inputs[0])
    return t.noise(1.0, det, ro, q.outputs[0])


def earth(name='城内土', avenue=False):
    """Loess ground in the city: shiny and pale where trodden, loose dust and grass at wall bases and roadsides. avenue = Zhuque Avenue, ruts run along the street."""
    t = NT(name)
    pos = t.obj
    m = t.n('ShaderNodeMapping')
    m.inputs['Rotation'].default_value = (0, 0, 0.6)
    t.l(pos, m.inputs[0])
    r = m.outputs[0]
    a = t.img('dirt_floor', 'diff', pos, 1 / 2.07)
    b = t.img('gravelly_sand', 'diff', r, 1 / 2.48)
    n1 = t.noise(0.0045, 5, 0.6, pos)
    n2 = t.noise(0.05, 7, 0.68, pos)
    n3 = t.noise(1.3, 7, 0.7, pos)
    c = t.mix(t.ramp(n3, 0.38, 0.62), t.hsv(a, 0.525, 0.50, 0.62), t.hsv(b, 0.522, 0.50, 0.82))
    c = t.mix(1.0, c, t.mix(t.ramp(n1, 0.3, 0.7), (0.80, 0.80, 0.80), (1.12, 1.11, 1.08)), 'MULTIPLY')
    c = t.mix(1.0, c, t.mix(t.ramp(n2, 0.32, 0.68), (0.76, 0.75, 0.73), (1.16, 1.15, 1.12)), 'MULTIPLY')
    x = t.n('ShaderNodeSeparateXYZ')
    t.l(pos, x.inputs[0])
    ax = t.math('ABSOLUTE', x.outputs[0])
    h = t.math('MULTIPLY', t.img('gravelly_sand', 'disp', r, 1 / 2.48), 0.4)
    if avenue:
        wv = t.n('ShaderNodeCombineXYZ')
        t.v(wv.inputs[0], t.math('MULTIPLY', t.math('SUBTRACT', st(t, pos, (0.004, 0.011, 1.0), 4, 0.5), 0.5), 34.0))
        vv = t.n('ShaderNodeVectorMath', operation='ADD')
        t.l(pos, vv.inputs[0])
        t.l(wv.outputs[0], vv.inputs[1])
        q = vv.outputs[0]  # cart tracks are curved
        lane = st(t, q, (0.16, 0.010, 1.0), 4, 0.55)
        l2 = st(t, q, (1.5, 0.035, 1.0), 5, 0.6)
        on = t.ramp(st(t, pos, (0.03, 0.012, 1.0), 4, 0.6), 0.40, 0.62)
        worn = t.math('SUBTRACT', 1.0, t.ramp(t.math('ADD', ax, t.math('MULTIPLY', n2, 30.0)), 30.0, 62.0))
        c = t.mix(1.0, c, t.mix(t.ramp(lane, 0.36, 0.64), (0.86, 0.85, 0.835), (1.09, 1.085, 1.075)), 'MULTIPLY')
        c = t.mix(t.math('MULTIPLY', t.ramp(l2, 0.53, 0.62), t.math('MULTIPLY', on, 0.62)), c, (0.120, 0.092, 0.062))
        c = t.mix(t.math('MULTIPLY', worn, 0.30), c, (0.315, 0.262, 0.192))
        h = t.math(
            'ADD', h, t.math('ADD', t.math('MULTIPLY', t.math('MULTIPLY', l2, on), -1.6), t.math('MULTIPLY', n3, 0.8))
        )
        g = t.math(
            'MULTIPLY',
            t.ramp(t.math('ADD', ax, t.math('MULTIPLY', n3, 14.0)), 48.0, 64.0),
            t.ramp(t.math('ADD', n2, t.math('MULTIPLY', n3, 0.35)), 0.56, 0.72),
        )
        wet = t.math('MULTIPLY', t.ramp(x.outputs[2], -0.7, -1.4, True), 0.0)
        deep = t.math('SUBTRACT', 1.0, t.ramp(x.outputs[2], -1.7, -0.5))
        c = t.mix(t.math('MULTIPLY', deep, 0.7), c, (0.085, 0.072, 0.045))
    else:
        on = t.ramp(st(t, pos, (0.021, 0.017, 1.0), 4, 0.6), 0.46, 0.62)
        wv = t.n('ShaderNodeVectorMath', operation='ADD')
        q0 = t.n('ShaderNodeTexNoise')
        q0.inputs['Scale'].default_value = 0.010
        t.l(pos, q0.inputs['Vector'])
        sc_ = t.n('ShaderNodeVectorMath', operation='SCALE')
        t.l(q0.outputs[1], sc_.inputs[0])
        sc_.inputs[3].default_value = 40.0
        t.l(pos, wv.inputs[0])
        t.l(sc_.outputs[0], wv.inputs[1])
        a1 = t.ramp(st(t, wv.outputs[0], (1.4, 0.035, 1.0), 5, 0.6), 0.53, 0.62)
        a2 = t.ramp(st(t, wv.outputs[0], (0.035, 1.4, 1.0), 5, 0.6), 0.55, 0.63)
        ru = t.math('MULTIPLY', t.math('MAXIMUM', a1, t.math('MULTIPLY', a2, 0.7)), on)
        c = t.mix(t.math('MULTIPLY', ru, 0.55), c, (0.118, 0.092, 0.063))
        h = t.math('SUBTRACT', h, t.math('MULTIPLY', ru, 0.8))
        g = t.math(
            'MULTIPLY', t.ramp(t.math('ADD', t.math('MULTIPLY', n2, 0.6), t.math('MULTIPLY', n3, 0.5)), 0.56, 0.70), 0.7
        )
    c = t.mix(
        t.math('MULTIPLY', g, 0.8), c, t.mix(t.noise(3.0, 4, 0.7, pos), (0.060, 0.072, 0.026), (0.165, 0.160, 0.070))
    )
    return t.fin(c, 0.96, t.bump(h, 0.8, 0.03))


def farm(name='农田', big=(310.0, 270.0), lng=120.0, wid=36.0):
    """Guanzhong farmland: large blocks set the direction, small plots the crop; in the eighth month millet is yellow, beans green, fallow brown. Furrows follow the long side."""
    t = NT(name)
    pos = t.obj
    w = t.n('ShaderNodeTexNoise')
    w.inputs['Scale'].default_value = 0.006
    w.inputs['Detail'].default_value = 3
    t.l(pos, w.inputs['Vector'])
    sb = t.n('ShaderNodeVectorMath', operation='SUBTRACT')
    t.l(w.outputs[1], sb.inputs[0])
    sb.inputs[1].default_value = (0.5, 0.5, 0.5)
    sc = t.n('ShaderNodeVectorMath', operation='SCALE')
    t.l(sb.outputs[0], sc.inputs[0])
    sc.inputs[3].default_value = 70.0
    ad = t.n('ShaderNodeVectorMath', operation='ADD')
    t.l(pos, ad.inputs[0])
    t.l(sc.outputs[0], ad.inputs[1])
    s = t.n('ShaderNodeSeparateXYZ')
    t.l(ad.outputs[0], s.inputs[0])
    x, y = s.outputs[0], s.outputs[1]
    M = t.math
    fl = lambda q: M('FLOOR', q)

    def wn(a, b, z=0.0):
        c = t.n('ShaderNodeCombineXYZ')
        t.v(c.inputs[0], a)
        t.v(c.inputs[1], b)
        t.v(c.inputs[2], z)
        q = t.n('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
        t.l(c.outputs[0], q.inputs[0])
        return q.outputs[0]

    bx, by = fl(M('DIVIDE', x, big[0])), fl(M('DIVIDE', y, big[1]))
    B = wn(bx, by, 3.0)
    turn = M('GREATER_THAN', B, 0.45)
    sel = lambda a, b: M('ADD', M('MULTIPLY', a, turn), M('MULTIPLY', b, M('SUBTRACT', 1.0, turn)))
    u, v = sel(x, y), sel(y, x)
    ww = M('MULTIPLY', wid, M('ADD', 0.6, wn(bx, by, 9.0)))
    U = M('DIVIDE', u, ww)
    V = M('ADD', M('DIVIDE', v, lng), M('MULTIPLY', wn(fl(U), B, 5.0), 1.0))
    I = wn(fl(U), fl(V), B)
    r = t.n('ShaderNodeValToRGB')
    r.color_ramp.interpolation = 'CONSTANT'
    e = r.color_ramp.elements
    C = [
        (0.0, (0.165, 0.142, 0.070)),
        (0.16, (0.098, 0.100, 0.045)),
        (0.30, (0.190, 0.156, 0.083)),
        (0.42, (0.120, 0.117, 0.052)),
        (0.56, (0.190, 0.150, 0.098)),
        (0.68, (0.108, 0.110, 0.047)),
        (0.80, (0.212, 0.175, 0.103)),
        (0.90, (0.080, 0.088, 0.038)),
    ]
    e[0].position, e[0].color = C[0][0], (*C[0][1], 1)
    e[1].position, e[1].color = C[1][0], (*C[1][1], 1)
    for p, c in C[2:]:
        q = e.new(p)
        q.color = (*c, 1)
    t.l(I, r.inputs[0])
    c = r.outputs[0]
    big_ = t.noise(0.0011, 6, 0.62, pos)
    c = t.mix(t.math('MULTIPLY', t.ramp(big_, 0.42, 0.62), 0.55), c, (0.150, 0.128, 0.066))
    c = t.mix(t.math('MULTIPLY', t.math('SUBTRACT', 1.0, t.ramp(big_, 0.36, 0.50)), 0.45), c, (0.078, 0.086, 0.037))
    n = t.noise(0.05, 7, 0.7, pos)
    n2 = t.noise(1.1, 6, 0.75, pos)
    c = t.mix(1.0, c, t.mix(t.ramp(n, 0.3, 0.7), (0.72, 0.74, 0.72), (1.25, 1.22, 1.18)), 'MULTIPLY')
    c = t.mix(1.0, c, t.mix(t.ramp(n2, 0.3, 0.7), (0.70, 0.70, 0.68), (1.25, 1.25, 1.25)), 'MULTIPLY')
    row = M('SINE', M('MULTIPLY', u, 6.2832 / 1.3))
    c = t.mix(1.0, c, t.mix(t.ramp(row, -0.6, 0.6), (0.72, 0.71, 0.68), (1.12, 1.12, 1.10)), 'MULTIPLY')
    ed = lambda q, k: M('MULTIPLY', M('SUBTRACT', 0.5, M('ABSOLUTE', M('SUBTRACT', M('FRACT', q), 0.5))), k)
    e1 = M(
        'MINIMUM',
        M('MINIMUM', ed(U, ww), ed(V, lng)),
        M('MINIMUM', ed(M('DIVIDE', x, big[0]), big[0] * 0.5), ed(M('DIVIDE', y, big[1]), big[1] * 0.5)),
    )
    c = t.mix(
        M('MULTIPLY', M('SUBTRACT', 1.0, t.ramp(M('ADD', e1, M('MULTIPLY', n2, 0.8)), 0.5, 1.4)), 0.75),
        c,
        (0.205, 0.165, 0.105),
    )
    return t.fin(c, 0.97, t.bump(M('ADD', M('MULTIPLY', row, 0.5), n2), 0.7, 0.12))


def turf(name='苑草'):
    """Lawn in palace gardens: bare soil where trodden, thick under trees."""
    t = bpy.data.materials.get(name)
    if t:
        return t
    t = NT(name)
    pos = t.obj
    a, b, c_ = t.noise(0.02, 6, 0.65, pos), t.noise(0.25, 6, 0.7, pos), t.noise(3.0, 4, 0.7, pos)
    g = t.mix(c_, (0.050, 0.060, 0.022), (0.120, 0.122, 0.052))
    return t.fin(
        t.mix(
            t.ramp(t.math('ADD', t.math('MULTIPLY', a, 0.65), t.math('MULTIPLY', b, 0.4)), 0.50, 0.66),
            g,
            t.mix(b, (0.225, 0.182, 0.120), (0.300, 0.248, 0.170)),
        ),
        0.97,
        t.bump(c_, 0.7, 0.05),
    )


def pave(name, c0, c1, brick=False):
    t = NT(name)
    pos = t.obj
    a, b, c_ = t.noise(0.05, 6, 0.65, pos), t.noise(0.6, 6, 0.7, pos), t.noise(5.0, 3, 0.6, pos)
    c = t.mix(t.ramp(t.math('ADD', t.math('MULTIPLY', a, 0.5), t.math('MULTIPLY', b, 0.5)), 0.35, 0.65), c0, c1)
    return t.fin(
        t.mix(1.0, c, t.mix(c_, (0.82, 0.82, 0.80), (1.15, 1.15, 1.15)), 'MULTIPLY'),
        0.93 if not brick else 0.86,
        t.bump(c_, 0.4, 0.01),
    )


def water():
    t = NT('水')
    c = t.mix(t.noise(0.012, 5, 0.6, t.obj), (0.030, 0.036, 0.024), (0.062, 0.064, 0.040))
    t.b.inputs['Specular IOR Level'].default_value = 0.5
    return t.fin(c, 0.10, t.bump(t.noise(0.9, 6, 0.7, t.obj), 0.25, 0.05))


def hill():
    t = NT('终南')
    n = t.noise(0.0012, 9, 0.68, t.obj)
    f = t.noise(0.02, 7, 0.7, t.obj)
    c = t.mix(t.ramp(n, 0.35, 0.65), (0.022, 0.034, 0.014), (0.075, 0.080, 0.036))
    c = t.mix(t.math('MULTIPLY', t.math('SUBTRACT', 1.0, t.ramp(t.up, 0.45, 0.75)), 0.55), c, (0.17, 0.155, 0.13))
    x = t.n('ShaderNodeSeparateXYZ')
    t.l(t.obj, x.inputs[0])
    c = t.mix(1.0, c, t.mix(f, (0.6, 0.6, 0.6), (1.4, 1.4, 1.4)), 'MULTIPLY')
    return t.fin(
        t.mix(t.ramp(t.math('ADD', x.outputs[2], t.math('MULTIPLY', n, 120.0)), 70.0, 330.0), (0.142, 0.126, 0.064), c),
        0.97,
    )  # crops on the lower slopes first, forest only higher up


def blob(n, x0, y0, x1, y1, z, mat, seed=0, k=0.10):
    a = np.linspace(0, 2 * np.pi, 161)[:-1]
    r = np.random.default_rng(seed)
    w = 1 + sum(r.uniform(-k, k) / (i**0.6) * np.cos(i * a + r.uniform(0, 6.3)) for i in range(2, 9))
    c, s = np.cos(a), np.sin(a)
    q = (np.abs(c) ** 3.2 + np.abs(s) ** 3.2) ** (-1 / 3.2) * w
    V = np.c_[
        (x0 + x1) / 2 + q * c * (x1 - x0) / 2 * 0.94, (y0 + y1) / 2 + q * s * (y1 - y0) / 2 * 0.94, np.full(160, z)
    ]
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(range(160))])
    me.materials.append(mat)
    o = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(o)


def rects(n, F, z, mat):
    if not len(F):
        return
    V = np.concatenate([[(a, b, z), (c, b, z), (c, d, z), (a, d, z)] for a, b, c, d in F])
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(F))])
    me.materials.append(mat)
    o = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(o)


def lands(D):
    o = D['plan']['outer']
    W, E, N = o['x0'], o['x1'], o['y1']
    soil = earth()
    av = earth('朱雀大街土', True)
    fm = farm()
    gd = farm('园圃', (60.0, 55.0), 18.0, 3.2)
    wa = water()
    S = 75000.0
    rects(
        '城外地',
        [(-S, -S, W - 14, S), (E + 14, -S, S, S), (W - 14, -S, E + 14, -14), (W - 14, N + 14, E + 14, S)],
        -0.02,
        fm,
    )
    a, b, c, d = (
        (HX - 624.5, HY - 94.5, HX + 301.5, HY + 345.5) if '地坪_NW' in bpy.data.objects else (-3000, 4000, -3000, 4000)
    )
    rects(
        '城内地',
        [
            (W - 14, -14, a, N + 14),
            (c, -14, -76, N + 14),
            (a, -14, c, b),
            (a, d, c, N + 14),
            (76, -14, E + 14, N + 14),
            (-76, -14, 76, 20),
            (-76, 5290, 76, N + 14),
        ],
        0.0,
        soil,
    )
    x = np.r_[
        -76,
        -72,
        -69.6,
        -69,
        -67.6,
        -66.4,
        -65,
        -64.4,
        -62,
        np.linspace(-58, 58, 59),
        62,
        64.4,
        65,
        66.4,
        67.6,
        69,
        69.6,
        72,
        76,
    ]
    y = np.arange(20, 5290.1, 2.55)
    y[-1] = 5290
    X, Y = np.meshgrid(x, y, indexing='ij')
    ax = np.abs(X)
    Z = 0.45 * np.clip(1 - (ax / 62) ** 2, 0, 1) + 0.10 * G.fbm(X * 0.12, Y * 0.05, 4, 3) * (ax < 63)
    d = np.clip((2.6 - np.abs(ax - 67)) / 1.6, 0, 1)
    Z -= 2.1 * d * d * (3 - 2 * d)
    Z += 0.35 * np.exp(-(((ax - 62.5) / 1.2) ** 2))
    for q in D['plan']['wards']:  # level the cross streets between wards where they cross the ditches
        pass
    grid_mesh('朱雀大街', X, Y, Z, av)
    f = D['f']
    rects('田', f[f[:, 4] == 2][:, :4], 0.03, fm)
    rects('园', f[f[:, 4] == 1][:, :4], 0.03, gd)
    rects('苑', f[f[:, 4] == 7][:, :4], 0.030, turf())
    rects('沙地', f[f[:, 4] == 5][:, :4], 0.036, pave('沙地', (0.300, 0.250, 0.178), (0.375, 0.322, 0.238)))
    rects('砖地', f[f[:, 4] == 4][:, :4], 0.042, pave('砖地', (0.135, 0.128, 0.112), (0.225, 0.212, 0.182), True))
    for i, q in enumerate(f[f[:, 4] == 6]):
        blob(f'岛{i}', *q[:4], 0.5, turf(), i + 40)
    for i, q in enumerate(f[(f[:, 4] == 3) & (f[:, 1] < 14000)]):
        blob(f'池{i}', *q[:4], 0.06, wa, i)
    x = np.linspace(-60000, 60000, 1600)
    c = 15800 + 900 * np.sin(x / 5200) + 500 * np.sin(x / 2100 + 1)
    w = 330 + 130 * G.fbm(x / 1900, x * 0 + 2.0, 4, 8)
    u = np.linspace(-1, 1, 5)
    X = np.repeat(x[:, None], 5, 1)
    grid_mesh(
        '渭河滩',
        X,
        c[:, None] + u * (w * 1.75 + 190 * G.fbm(x / 800, x * 0 + 7.0, 4, 9))[:, None],
        np.full_like(X, 0.02),
        earth('河滩'),
    )
    grid_mesh('渭河', X, c[:, None] + u * w[:, None], np.full_like(X, 0.08), wa)
    # Zhongnan Mountains: low front range, high main ridge, a valley mouth between. Coordinates 20 to 50 km south of the city
    nx, ny = 2300, 300
    x = np.linspace(-130000, 130000, nx)
    y = np.linspace(-20500, -54000, ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    q = (-20500 - yy) / 33500
    wx = xx + 2600 * G.fbm(xx / 9000, yy / 9000, 3, 71)
    s0 = np.clip((q + 0.05 * G.fbm(xx / 6000, xx * 0 + 3.0, 3, 72)) / 0.16, 0, 1)
    s0 = s0 * s0 * (3 - 2 * s0)
    ri = lambda sc, sd, o=6: 1 - np.sqrt(
        np.clip(np.abs(G.fbm(wx / sc + sd, yy / (sc * 1.7) + sd, o, sd, 0.40)) * 1.7, 0, 1) ** 2 + 0.004
    )
    main = np.exp(-(((q - 0.62 - 0.10 * G.fbm(xx / 15000, xx * 0 + 1.0, 3, 73)) / 0.30) ** 2))
    h = s0 * (
        260
        + (420 + 1250 * main) * (0.35 + 0.65 * ri(8200, 11))
        + (150 + 330 * main) * ri(3000, 15, 4)
        + 1000 * main * np.clip(0.4 + G.fbm(xx / 21000, xx * 0 + 5.0, 3, 74), 0, 1)
    )
    grid_mesh('终南山', xx, yy, h - 3, hill())


def crowd(D, seed=21):
    """Pedestrians, carts and animals on avenues and ward cross streets. Figures are refined last; here they only need to read as life from afar."""
    import dress

    r = np.random.default_rng(seed)
    K = dress.Kit(skip=('cloth', 'goods', 'plants'))
    W = [n for n in dress.POSE['walk'] if n in K.I] + ['P_13', 'P_14', 'P_17']
    rt = np.load(R + '/city/route24.npz')['p']
    low = rt[rt[:, 2] < 3.6][::4]
    z = lambda x, y: 0.45 * max(0, 1 - (x / 62) ** 2) if abs(x) < 62 and y < 5290 else 0.0
    free = lambda x, y: ((low[:, 0] - x) ** 2 + (low[:, 1] - y) ** 2).min() > 1.9
    occ = {}

    def go(n, x, y, a, s=1.0):  # no overlaps: a person takes one point, an animal three along its body, a cart five
        big = 'camel' in n or 'ox' in n or 'donkey' in n
        cart = 'cart' in n
        E = (
            [(e, 0.95 if cart else 0.8) for e in ((-2.4, -1.2, 0, 1.2, 2.4) if cart else (-1.2, 0, 1.2))]
            if big
            else [(0, 0.33)]
        )
        T = [(x + e * math.sin(a), y - e * math.cos(a), q) for e, q in E]
        for u, v, q in T:
            i, j = int(u // 3), int(v // 3)
            if any(
                (u - b) ** 2 + (v - c) ** 2 < (q + d) ** 2
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                for b, c, d in occ.get((i + di, j + dj), ())
            ):
                return
            if not free(u, v):
                return
        K.put(n, x, y, z(x, y), a, s * r.uniform(0.97, 1.03))
        [occ.setdefault((int(u // 3), int(v // 3)), []).append((u, v, q)) for u, v, q in T]

    for _ in range(13):  # camel trains, ox carts, donkeys
        x, y = float(r.uniform(-36, 36)), float(5200 - r.gamma(1.8, 750))
        s = r.uniform() < 0.5
        a = (0.0 if s else math.pi) + r.normal(0, 0.05)
        kind = r.choice(['A_camel_walk', 'A_ox_cart', 'A_donkey'], p=[0.42, 0.38, 0.2])
        for k in range(int(r.integers(4, 9)) if 'camel' in kind else int(r.integers(1, 3))):
            d = k * (4.3 if 'camel' in kind else 7.0)
            go(str(kind), x - d * math.sin(a), y + d * math.cos(a), a + r.normal(0, 0.04))
            go('P_06' if k == 0 else str(r.choice(W)), x - d * math.sin(a) + 1.1, y + d * math.cos(a) - 1.2, a)
    for _ in range(420):  # in twos and threes, mostly near the sides
        x = float(r.choice([-1, 1]) * np.clip(abs(r.normal(26, 17)), 1, 57))
        y = float(5270 - r.gamma(1.6, 900))
        a = (0.0 if r.uniform() < 0.5 else math.pi) + r.normal(0, 0.35)
        m = int(r.choice([1, 1, 2, 3, 4]))
        for k in range(m):
            go(
                str(r.choice(W)),
                x + k * 0.75 * math.cos(a) + r.normal(0, 0.15),
                y + k * 0.75 * math.sin(a) + r.normal(0, 0.35),
                a + r.normal(0, 0.1),
            )
    gx, gy = -3024.3 + 303, 4794.6
    for _ in range(12):
        x, y = gx + float(r.uniform(16, 100)), gy + float(r.normal(0, 60))
        a = float(r.choice([0, math.pi, -math.pi / 2])) + r.normal(0, 0.1)
        [
            go(n_, x - k * 4.4 * math.sin(a), y + k * 4.4 * math.cos(a), a)
            for k, n_ in enumerate([['A_ox_cart'], ['A_donkey'], ['A_camel_walk'] * 4][int(r.integers(3))])
        ]
    for _ in range(210):
        if r.uniform() < 0.5:
            x, y = gx + float(r.gamma(1.5, 26)) + 6, gy + float(r.normal(0, 16))
            a = -math.pi / 2 + r.normal(0, 0.5) + (math.pi if r.uniform() < 0.4 else 0)
        else:
            x, y = gx + float(r.uniform(14, 118)), gy + float(r.normal(0, 150))
            a = (0 if r.uniform() < 0.5 else math.pi) + r.normal(0, 0.2)
        for k in range(int(r.choice([1, 2, 3]))):
            go(
                str(r.choice(W)),
                x + k * 0.75 * math.cos(a) + r.normal(0, 0.1),
                y + k * 0.75 * math.sin(a) + r.normal(0, 0.3),
                a + r.normal(0, 0.1),
            )
    for q in D['plan']['wards']:
        if abs(q['x0'] + 1200) > 2900 or q['y0'] < 3300 or q['y1'] > 7000:
            continue
        for _ in range(26):
            x, y = float(r.uniform(q['x0'] + 20, q['x1'] - 20)), float((q['y0'] + q['y1']) / 2 + r.normal(0, 2.6))
            go(str(r.choice(W)), x, y, r.choice([-1, 1]) * math.pi / 2 + r.normal(0, 0.3))


def clouds():
    """Clouds in the sky need cloud shadows on the ground. An invisible cloud card that only blocks the sun; the West Market area stays in sunlight."""
    t = NT('云影')
    pos = t.obj
    n = t.noise(0.00042, 7, 0.58, pos, 0.4)
    x = t.n('ShaderNodeSeparateXYZ')
    t.l(pos, x.inputs[0])
    L = 2600 / math.tan(math.radians(34))
    az = math.radians(246)
    hx, hy = -3000 + L * math.sin(az), 4800 + L * math.cos(az)
    dx = t.math('SUBTRACT', x.outputs[0], hx)
    dy = t.math('SUBTRACT', x.outputs[1], hy)
    d = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', dx, dx), t.math('MULTIPLY', dy, dy)))
    f = t.math('MULTIPLY', t.ramp(n, 0.50, 0.66), t.ramp(d, 500.0, 1300.0))
    tr = t.n('ShaderNodeBsdfTransparent')
    c = t.mix(f, (1, 1, 1), (0.22, 0.235, 0.26))
    t.l(c, tr.inputs[0])
    t.l(tr.outputs[0], t.out.inputs[0])
    rects('云影', [(-70000, -70000, 70000, 70000)], 2600.0, t.m)
    o = bpy.data.objects['云影']
    t.m['霾'] = 1
    for k in ('camera', 'diffuse', 'glossy', 'transmission', 'volume_scatter'):
        setattr(o, 'visible_' + k, False)


def smoke(D, seed=31):
    """Cooking smoke: thin columns leaning northeast downwind, spreading as they rise. Denser facing the camera and thin at the edges, so it reads as a puff of gas, not a tube."""
    t = NT('炊烟')
    r = np.random.default_rng(seed)
    b = np.array([q[1:7] for q in D['b'] if city.KIND[int(q[0])] in ('正房', '厢房', '草屋')])
    x, y = b[:, 0], b[:, 1]
    near = (np.abs(x + 1500) < 3400) & (y > 2300) & (y < 8200) & (np.hypot(x + 3024, y - 4794) > 75)
    I = r.choice(np.flatnonzero(near), 420, replace=False)
    V = []
    H = []
    Fc = []
    n0 = 0
    nr, ns = 30, 12
    ang = np.arange(ns) / ns * 2 * np.pi
    h = np.linspace(0, 1, nr)
    for i in I:
        T = r.uniform(15, 34)
        w = r.uniform(0.5, 1.5)
        az = math.radians(52) + r.normal(0, 0.16)
        s1, s2 = r.uniform(0, 9, 2)
        z = 2.6 + h * T
        dr = T * w * h**1.45 + 0.8 * np.sin(h * 7 + s1) * h
        sd = 1.3 * np.sin(h * 5 + s2) * h
        R_ = r.uniform(0.5, 0.8) + h**0.75 * T * r.uniform(0.15, 0.26) * (1 + 0.22 * np.sin(h * 11 + s1 * 2))
        cx = x[i] + dr * math.sin(az) + sd * math.cos(az)
        cy = y[i] + dr * math.cos(az) - sd * math.sin(az)
        V.append(
            np.stack(
                [
                    cx[:, None] + R_[:, None] * np.cos(ang),
                    cy[:, None] + R_[:, None] * np.sin(ang),
                    np.repeat(z[:, None], ns, 1),
                ],
                -1,
            ).reshape(-1, 3)
        )
        H.append(np.repeat(h, ns))
        a, c = np.meshgrid(np.arange(nr - 1), np.arange(ns), indexing='ij')
        a = a.ravel()
        c = c.ravel()
        d = (c + 1) % ns
        Fc.append(n0 + np.stack([a * ns + c, a * ns + d, (a + 1) * ns + d, (a + 1) * ns + c], 1))
        n0 += nr * ns
    V = np.concatenate(V).astype('f')
    F = np.concatenate(Fc).astype('i')
    me = bpy.data.meshes.new('炊烟')
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', (np.arange(len(F)) * 4).astype('i'))
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.materials.append(t.m)
    me.attributes.new('h', 'FLOAT', 'POINT').data.foreach_set('value', np.concatenate(H).astype('f'))
    me.update(calc_edges=True)
    o = bpy.data.objects.new('炊烟', me)
    bpy.context.scene.collection.objects.link(o)
    o.visible_shadow = False
    a = t.n('ShaderNodeAttribute', attribute_name='h').outputs['Fac']
    lw = t.n('ShaderNodeLayerWeight')
    lw.inputs[0].default_value = 0.5
    face = t.math('POWER', t.math('SUBTRACT', 1.0, lw.outputs['Facing']), 2.6)
    g = t.n('ShaderNodeNewGeometry')
    tm = t.n('ShaderNodeValue')
    tm.name = '时'
    up = t.n('ShaderNodeCombineXYZ')
    t.l(t.math('MULTIPLY', tm.outputs[0], -1.1), up.inputs[2])
    mv = t.n('ShaderNodeVectorMath', operation='ADD')
    t.l(g.outputs['Position'], mv.inputs[0])
    t.l(up.outputs[0], mv.inputs[1])
    no = t.ramp(st(t, mv.outputs[0], (0.30, 0.30, 0.17), 5, 0.62), 0.30, 0.74)
    fade = t.math('MULTIPLY', t.ramp(a, 0.0, 0.05), t.math('POWER', t.math('SUBTRACT', 1.0, a), 1.5))
    al = t.math('MULTIPLY', t.math('MULTIPLY', face, no), t.math('MULTIPLY', fade, 0.42), clamp=True)
    m1 = t.n('ShaderNodeEmission')
    m1.inputs[0].default_value = (1.24, 1.30, 1.36, 1)
    tr = t.n('ShaderNodeBsdfTransparent')
    mx = t.n('ShaderNodeMixShader')
    t.l(al, mx.inputs[0])
    t.l(tr.outputs[0], mx.inputs[1])
    t.l(m1.outputs[0], mx.inputs[2])
    t.l(mx.outputs[0], t.out.inputs[0])
    log('cooking smoke', len(I))


def sample():
    """Open the West Market sample base file, place goods, people, animals and trees, and move it all to city coordinates."""
    import pickle
    import dress

    os.environ['FLIGHT'] = '1'
    bpy.ops.wm.open_mainfile(filepath=R + '/data/block.blend')
    pl, (TN, TE) = pickle.load(open(R + '/data/block.pkl', 'rb'))
    light.day()
    K = dress.Kit()
    dress.every(K, G, TN, TE, pl)
    sc = bpy.context.scene
    sc.compositing_node_group = None
    sc.render.use_compositing = False
    sc.render.film_transparent = False
    vl = bpy.context.view_layer
    vl.use_pass_mist = False
    vl.use_pass_environment = False
    n = cut = 0
    for o in list(bpy.data.objects):
        b = o.name.split('.')[0]
        if b in ('市外', '市墙', '市门') or (b[:1] == '铺' and o.location.y > 347):
            bpy.data.objects.remove(o)
            continue
        if (
            b[:1] == '铺'
            and abs(o.location.y) > 15
            and abs(o.location.x) > 20
            and not (abs(o.location.x) < 86 and o.location.y < 130)
        ):
            bpy.data.objects.remove(o)
            cut += 1
            continue  # distant inner rows are laid by city.fill instead, to avoid one ruler-straight line
        if o.parent is None and o.users_scene and not o.name.startswith('太阳') and o.type != 'CAMERA':
            o.location.x += HX
            o.location.y += HY
            n += 1
    log('hero block merged', n, 'inner rows removed', cut)
    bpy.context.view_layer.update()
    skirt()


HX, HY = -3024.3, 4794.6


def skirt():
    """The five street surfaces differ by two or three centimetres at the seams and leak sky at grazing angles: drop a 30 cm skirt from each edge."""
    for o in [o for o in bpy.data.objects if o.name.startswith('街面') and o.type == 'MESH' and '裙边' not in o.name]:
        me = o.data
        n = len(me.loops)
        e = np.empty(n, 'i')
        me.loops.foreach_get('edge_index', e)
        b = np.flatnonzero(np.bincount(e, minlength=len(me.edges)) == 1)
        E = np.empty(len(me.edges) * 2, 'i')
        me.edges.foreach_get('vertices', E)
        E = E.reshape(-1, 2)[b]
        V = np.empty(len(me.vertices) * 3, 'f')
        me.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        a, c = V[E[:, 0]], V[E[:, 1]]
        dn = np.array([0, 0, -0.3], 'f')
        q = np.stack([a, c, c + dn, a + dn], 1).reshape(-1, 3)
        m = bpy.data.meshes.new(o.name + '_裙边')
        m.from_pydata(q.tolist(), [], np.arange(len(q)).reshape(-1, 4).tolist())
        m.materials.append(me.materials[0])
        k = bpy.data.objects.new(o.name + '_裙边', m)
        k.matrix_world = o.matrix_world.copy()
        bpy.context.scene.collection.objects.link(k)
        log('skirts', o.name, len(b))


def build(hole=True):
    if hole:
        sample()
    else:
        look.reset()
        light.day()
    D = city.build(keep=hole)
    log('layout')
    J = json.load(open(R + '/city/kit.json'))
    hid = bpy.data.collections.new('原件')
    bpy.context.scene.collection.children.link(hid)
    with bpy.data.libraries.load(R + '/city/kit.blend', link=False) as (a, b):
        b.objects = [q['n'] for v in J.values() for q in v]
    P = {o.name.split('.')[0]: o for o in b.objects}
    with bpy.data.libraries.load(R + '/kit/plants.blend', link=False) as (a, b2):
        b2.collections = [c for c in a.collections if c.startswith('T_') and c.endswith('_far')]
    trees = {c.name.split('.')[0]: c.objects[0] for c in b2.collections}
    huai = [k for k in trees if 'huai' in k]
    oth = [k for k in trees if 'huai' not in k]
    log('parts', len(P), list(trees))
    for o in list(P.values()) + list(trees.values()):
        hid.objects.link(o) if o.name not in hid.objects else None
        o.location = (0, 0, -900.0)
    import dress

    dress.tone()
    r = np.random.default_rng(12)
    acc = {}

    def put(kind, x, y, z, rz, L, Dp, H):
        c = J[kind]
        d = np.abs(np.log(np.array([q['L'] for q in c]) / L)) + r.uniform(0, 0.16, len(c))
        q = c[int(d.argmin())]
        acc.setdefault(q['n'], []).append((x, y, z, rz, L / q['L'], Dp / q['D'], H / q['H']))

    for k, x, y, z, rz, L, Dp, H in D['b']:
        kd = city.KIND[int(k)]
        n = max(1, round(L / 11.0)) if kd in ('正房', '厢房', '廊') and L > 16 else 1
        for i in range(n):
            e = (i + 0.5) / n * L - L / 2
            put(kd, x + e * math.cos(rz), y + e * math.sin(rz), z, rz, L / n * 1.003, Dp, H)
    log('houses')
    w = D['w']
    Lw = np.hypot(w[:, 2] - w[:, 0], w[:, 3] - w[:, 1])
    uL = np.array([9.0, 14.0, 24.0])[w[:, 6].astype(int)]
    n = np.maximum(1, np.round(Lw / uL)).astype(int)
    I = np.repeat(np.arange(len(w)), n)
    k = np.concatenate([np.arange(a) for a in n])
    u = (k + 0.5) / n[I]
    q = w[I]
    X = q[:, 0] + (q[:, 2] - q[:, 0]) * u
    Y = q[:, 1] + (q[:, 3] - q[:, 1]) * u
    A = np.arctan2(q[:, 3] - q[:, 1], q[:, 2] - q[:, 0]) + np.pi * (r.uniform(size=len(I)) < 0.5)
    le = Lw[I] / n[I]
    for m in range(3):
        c = J[f'墙{m}']
        v = r.integers(len(c), size=len(I))
        for j, p in enumerate(c):
            s = (q[:, 6] == m) & (v == j)
            acc[p['n']] = np.c_[X, Y, 0 * X, A, (le + 0.02) / p['L'], q[:, 5] / p['D'], q[:, 4] / p['H']][s]
    for n_, v in acc.items():
        v = np.array(v)
        inst(n_ + '_阵', P[n_], v[:, :3], v[:, 3], v[:, 4:])
    log('walls', len(I))
    t = D['t']  # more trees outside the city: clumps along field and village edges
    m = 90000
    g = np.c_[r.uniform(-14000, 14000, m), r.uniform(-9000, 20000, m)]
    o = D['plan']['outer']
    out = ~((g[:, 0] > o['x0'] - 60) & (g[:, 0] < o['x1'] + 60) & (g[:, 1] > -60) & (g[:, 1] < o['y1'] + 60))
    den = G.fbm(g[:, 0] / 700 + 50, g[:, 1] / 700 + 50, 4, 33)
    g = g[out & (den > 0.10) & (np.abs(g[:, 1] - 15800) > 1900)]
    t = np.r_[t, np.c_[g, r.uniform(0.6, 1.2, len(g)), r.integers(0, 6, len(g))]]
    ch = np.where(r.uniform(size=len(t)) < 0.7, r.integers(0, len(huai), len(t)), 100 + r.integers(0, len(oth), len(t)))
    rz = r.uniform(0, 6.28, len(t))
    for i, k in list(enumerate(huai)) + [(100 + i, k) for i, k in enumerate(oth)]:
        s = ch == i
        inst(
            k + '_阵',
            trees[k],
            np.c_[t[s, :2], 0 * t[s, 0]],
            rz[s],
            np.repeat(t[s, 2:3], 3, 1) * r.uniform(0.86, 1.14, (s.sum(), 3)),
        )
    log('trees', len(t))
    lands(D)
    crowd(D)
    clouds()
    smoke(D)
    log('people')
    fuse() if hole else None
    sink()
    finish_mats()
    log('ground')
    hid.hide_render = False
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=BL, compress=False)
    log('saved')


def sink(dz=0.035):
    """The reed matting and roof boarding under the tiles follow the slope in only four segments, so the chords sit above the concave tile surface and poke through the flat tiles as a row of white dots: lower the whole layer slightly."""
    n = 0
    for me in bpy.data.meshes:
        ix = [i for i, m in enumerate(me.materials) if m and m.name.split('.')[0] in ('苇箔', '木_灰板')]
        if not ix or not len(me.polygons):
            continue
        F = len(me.polygons)
        mi = np.empty(F, np.int32)
        me.polygons.foreach_get('material_index', mi)
        ls = np.empty(F, np.int32)
        me.polygons.foreach_get('loop_start', ls)
        lt = np.empty(F, np.int32)
        me.polygons.foreach_get('loop_total', lt)
        N = np.empty(F * 3, 'f')
        me.polygons.foreach_get('normal', N)
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', vi)
        co = np.empty(len(me.vertices) * 3, 'f')
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        f = np.flatnonzero(np.isin(mi, ix) & (lt == 4) & (np.abs(N[2::3]) > 0.4) & (np.abs(N[2::3]) < 0.995))
        v = vi[ls[f][:, None] + np.arange(4)] if len(f) else None
        if v is None:
            continue
        p = co[v]
        e = np.linalg.norm(p - np.roll(p, -1, 1), axis=2).min(1)
        reed = [i for i in ix if me.materials[i].name[:2] == '苇箔']
        v = np.unique(v[(e > 0.28) | np.isin(mi[f], reed)])
        if len(v):
            co[v, 2] -= dz
            me.vertices.foreach_set('co', co.ravel())
            me.update()
            n += 1
    log('lowered the bed under the tiles', n)


def fuse():
    """Merge each person, animal and goods item into a single mesh, cutting over a hundred thousand objects from the scene."""
    sc = bpy.context.scene
    C = {o.instance_collection for o in bpy.data.objects if o.instance_type == 'COLLECTION' and o.instance_collection}
    n = [0, 0]
    kinds = {}
    tmp = bpy.data.collections.new('并')
    sc.collection.children.link(tmp)
    for c in C:
        O = [o for o in c.all_objects if not o.hide_render]
        [kinds.__setitem__(o.type, kinds.get(o.type, 0) + 1) for o in O]
        bad = [o for o in O if o.type != 'MESH' or o.instance_type != 'NONE']
        M = [o for o in O if o not in bad and len(o.data.polygons)]
        if len(M) < 2:
            continue
        new = []
        for o in M:
            q = bpy.data.objects.new(o.name + '_并', o.data.copy())
            q.matrix_world = o.matrix_world.copy()
            tmp.objects.link(q)
            new.append(q)
        if any(len(o.modifiers) for o in M):
            dg = bpy.context.evaluated_depsgraph_get()
            for o, q in zip(M, new):
                if len(o.modifiers):
                    old = q.data
                    q.data = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
                    bpy.data.meshes.remove(old)
        for (
            q
        ) in (
            new
        ):  # materials that name no UV use the render UV layer: rename it UVMap everywhere so textures survive the merge; named ones (pat, UV2) keep their names
            L = q.data.uv_layers
            act = next((l.name for l in L if l.active_render), None)
            if act and act != 'UVMap':
                if 'UVMap' in L:
                    L['UVMap'].name = 'UV旧'
                q.data.uv_layers[act].name = 'UVMap'
        bpy.context.view_layer.update()
        with bpy.context.temp_override(
            active_object=new[0], object=new[0], selected_objects=new, selected_editable_objects=new
        ):
            bpy.ops.object.join()
        q = new[0]
        tmp.objects.unlink(q)
        U_ = q.data.uv_layers
        if 'UVMap' in U_:
            U_['UVMap'].active_render = True
        for o in M:
            for cc in [c] + list(c.children_recursive):
                if o.name in cc.objects:
                    cc.objects.unlink(o)
        c.objects.link(q)
        n[0] += len(M)
        n[1] += 1
    bpy.data.collections.remove(tmp)
    log('merged parts', n, kinds)


def cull(p, u, F):
    """Keep only the fan swept by the camera in this segment plus 300 m around it: same picture, much lighter scene."""
    P = p[F]
    U = u[F][:, :2]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-6)
    down = np.abs(u[F][:, 2]) > 0.80
    ca = math.cos(math.radians(52))
    tot = [0, 0]

    def keep(q):
        k = np.zeros(len(q), bool)
        for a, b, dn in zip(P, U, down):
            d = q - a[:2]
            r = np.hypot(d[:, 0], d[:, 1])
            k |= (r < max(320, a[2] * 1.2)) | ((d @ b) > r * ca) | dn
        return k

    for o in list(bpy.data.objects):
        if o.name.split('.')[0].endswith('_阵'):
            me = o.data
            n = len(me.vertices)
            q = np.empty(n * 3, 'f')
            me.vertices.foreach_get('co', q)
            q = q.reshape(-1, 3)
            at = {k: np.empty(n * 3, 'f') for k in ('rot', 'scl')}
            [me.attributes[k].data.foreach_get('vector', v) for k, v in at.items()]
            k = keep(q[:, :2])
            tot[0] += n
            tot[1] += int(k.sum())
            me.clear_geometry()
            me.vertices.add(int(k.sum()))
            me.vertices.foreach_set('co', q[k].ravel())
            me.attributes.new('id', 'INT', 'POINT').data.foreach_set('value', np.flatnonzero(k).astype(np.int32))
            [
                me.attributes.new(a, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', v.reshape(-1, 3)[k].ravel())
                for a, v in at.items()
            ]
            me.update()
    E = [o for o in bpy.data.objects if o.instance_type == 'COLLECTION' and o.instance_collection]
    if E:
        k = keep(np.array([o.location[:2] for o in E]))
        [bpy.data.objects.remove(o) for o, a in zip(E, k) if not a]
    log('culled', tot, 'people and animals', len(E), '->', int(k.sum()) if E else 0)


def pose(cam, Z, f):
    from mathutils import Vector

    # smoke is not animated per frame: changing material values re-uploads the whole city's geometry, over ten extra seconds per frame; moving smoke in close shots gets its own layer in the final film
    cam.location = Z['p'][f]
    cam.rotation_euler = Vector(Z['u'][f]).to_track_quat('-Z', 'Y').to_euler()
    cam.data.clip_start = max(0.05, Z['p'][f][2] * 0.02)


if __name__ == '__main__':
    A = [a for a in sys.argv[sys.argv.index('--') + 1 :] if a != '--']
    tag = A[0]
    W = int(A[2]) if len(A) > 2 and A[2].isdigit() else 960
    S = int(A[3]) if len(A) > 3 and A[3].isdigit() else 48
    if not os.path.exists(BL) or 'rebuild' in A:
        build()
    else:
        bpy.ops.wm.open_mainfile(filepath=BL)
        log('opened')
    Z = np.load(R + '/city/route24.npz')
    cam = look.camera((0, 0, 10), (0, 10, 10), 24)
    cam.data.clip_end = 160000
    bpy.context.scene.render.use_persistent_data = True
    if '-' in A[1]:  # continuous segment: start-end-step
        import subprocess
        import OpenImageIO as oiio

        f0, f1, sp = (list(map(int, A[1].split('-'))) + [1])[:3]
        F = np.arange(f0, min(f1, len(Z['p'])), sp)
        cull(Z['p'], Z['u'], F[:: max(1, 12 // sp)])
        os.makedirs(f'{R}/out/{tag}', exist_ok=True)
        Q = []
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        for f in F:
            e = f'{R}/out/{tag}/{f:05d}'
            if os.path.exists(e + '.jpg'):
                continue
            pose(cam, Z, f)
            look.render(e + '.exr', W, W * 9 // 16, S)
            im = oiio.ImageBuf(e + '.exr').get_pixels(oiio.FLOAT)
            np.save(e + '.npy', im[..., :3].astype(np.float16))
            os.remove(
                e + '.exr'
            )  # do not load images through bpy: adding or removing datablocks re-uploads the whole city
            Q = [q for q in Q if q.poll() is None]
            Q[0].wait() if len(Q) > 5 else None
            Q.append(
                subprocess.Popen(
                    f'"{R}/.venv/bin/python" "{R}/tools/camera.py" "{e}.npy" "{e}.jpg" seed={f} && rm "{e}.npy"',
                    shell=True,
                    env=env,
                    stdout=subprocess.DEVNULL,
                )
            )
        [q.wait() for q in Q]
    else:
        for s in map(float, A[1].split(',')):
            pose(cam, Z, min(int(s * 24), len(Z['p']) - 1))
            look.photo(f'out/{tag}_{s:g}.jpg', W, W * 9 // 16, S)
            log('out', s)

"""Building materials. Scanned textures as the base, then aged by height above ground, upward-facing amount and per-piece variation: damp wall bases, clean under eaves, dust on sky-facing surfaces."""

import bpy
import os

T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets/ph/tex/')


class NT:
    def __init__(s, name):
        s.m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.out = s.n('ShaderNodeOutputMaterial')
        s.b = s.n('ShaderNodeBsdfPrincipled')
        s.l(s.b.outputs[0], s.out.inputs[0])
        s.b.inputs['Specular IOR Level'].default_value = 0.3

    def n(s, k, **p):
        x = s.t.nodes.new(k)
        for a, v in p.items():
            setattr(x, a, v)
        return x

    def l(s, a, b):
        s.t.links.new(a, b)

    def v(s, sock, x):
        if hasattr(x, 'is_output'):
            s.l(x, sock)
        else:
            sock.default_value = (*x, 1) if isinstance(x, (tuple, list)) and len(x) == 3 and sock.type == 'RGBA' else x

    def math(s, op, a, b=0.0, c=None, clamp=False):
        x = s.n('ShaderNodeMath', operation=op, use_clamp=clamp)
        s.v(x.inputs[0], a)
        s.v(x.inputs[1], b)
        if c is not None:
            s.v(x.inputs[2], c)
        return x.outputs[0]

    def mix(s, f, a, b, mode='MIX'):
        x = s.n('ShaderNodeMix', data_type='RGBA', blend_type=mode, clamp_factor=True)
        s.v(x.inputs[0], f)
        s.v(x.inputs[6], a)
        s.v(x.inputs[7], b)
        return x.outputs[2]

    def ramp(s, x, a, b, smooth=True):
        r = s.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR')
        s.v(r.inputs[0], x)
        r.inputs[1].default_value = a
        r.inputs[2].default_value = b
        return r.outputs[0]

    def noise(s, scale, det=5, rough=0.6, vec=None, dist=0.0):
        x = s.n('ShaderNodeTexNoise')
        x.inputs['Scale'].default_value = scale
        x.inputs['Detail'].default_value = det
        x.inputs['Roughness'].default_value = rough
        x.inputs['Distortion'].default_value = dist
        if vec is not None:
            s.l(vec, x.inputs['Vector'])
        return x.outputs[0]

    def img(s, name, kind, vec=None, scale=1.0):
        p = T + name + '/' + kind + '.jpg'
        x = s.n('ShaderNodeTexImage')
        x.image = bpy.data.images.load(p, check_existing=True)
        x.interpolation = 'Linear'
        if kind != 'diff':
            x.image.colorspace_settings.name = 'Non-Color'
        if vec is not None or scale != 1:
            if vec is None:
                vec = s.uv
            if scale != 1:
                q = s.n('ShaderNodeVectorMath', operation='SCALE')
                s.l(vec, q.inputs[0])
                q.inputs[3].default_value = scale
                vec = q.outputs[0]
            s.l(vec, x.inputs[0])
        return x.outputs[0]

    @property
    def uv(s):
        if not hasattr(s, '_uv'):
            s._uv = s.n('ShaderNodeUVMap').outputs[0]
        return s._uv

    @property
    def obj(s):
        if not hasattr(s, '_o'):
            s._o = s.n('ShaderNodeTexCoord').outputs['Object']
        return s._o

    @property
    def z(s):
        if not hasattr(s, '_z'):
            x = s.n('ShaderNodeSeparateXYZ')
            s.l(s.obj, x.inputs[0])
            s._z = x.outputs[2]
        return s._z

    @property
    def var(s):
        if not hasattr(s, '_v'):
            s._v = s.n('ShaderNodeAttribute', attribute_name='var').outputs['Fac']
        return s._v

    @property
    def up(s):
        if not hasattr(s, '_u'):
            g = s.n('ShaderNodeNewGeometry')
            x = s.n('ShaderNodeSeparateXYZ')
            s.l(g.outputs['Normal'], x.inputs[0])
            s._u = x.outputs[2]
        return s._u

    def hsv(s, c, h=0.5, sat=1.0, val=1.0):
        x = s.n('ShaderNodeHueSaturation')
        s.v(x.inputs['Hue'], h)
        s.v(x.inputs['Saturation'], sat)
        s.v(x.inputs['Value'], val)
        s.l(c, x.inputs['Color'])
        return x.outputs[0]

    def gain(s, c, a, b):
        return s.mix(1.0, c, s.mix(s.var, (a,) * 3, (b,) * 3), 'MULTIPLY')

    def bump(s, h, strength=0.4, dist=0.01, normal=None):
        x = s.n('ShaderNodeBump')
        x.inputs['Strength'].default_value = strength
        x.inputs['Distance'].default_value = dist
        s.l(h, x.inputs['Height'])
        if normal is not None:
            s.l(normal, x.inputs['Normal'])
        return x.outputs[0]

    def nmap(s, name, strength=1.0, scale=1.0):
        x = s.n('ShaderNodeNormalMap')
        x.inputs['Strength'].default_value = strength
        s.l(s.img(name, 'nor', scale=scale), x.inputs['Color'])
        return x.outputs[0]

    def fin(s, col, rough=0.85, normal=None):
        s.v(s.b.inputs['Base Color'], col)
        s.v(s.b.inputs['Roughness'], rough)
        if normal is not None:
            s.l(normal, s.b.inputs['Normal'])
        return s.m


DUST = (0.36, 0.285, 0.20)


def dusty(t, col, ground=0.7, top=0.5, gh=0.5):
    """Soil within gh meters of the ground, dust on upward faces."""
    n = t.noise(3.5, vec=t.obj)
    g = t.math('MULTIPLY', t.math('SUBTRACT', 1.0, t.ramp(t.z, 0.12, gh)), ground)
    u = t.math('MULTIPLY', t.ramp(t.up, 0.35, 0.95), top)
    f = t.math('MULTIPLY', t.math('MAXIMUM', g, u), t.ramp(n, 0.28, 0.62))
    return t.mix(f, col, DUST)


def wood(name, tex, tint, sat=0.6, val=1.0, lo=0.62, hi=1.25, dust=(0.7, 0.45), paint=None, nstr=1.0):
    t = NT(name)
    c = t.hsv(t.img(tex, 'diff', t.uv), 0.5, sat, val)
    c = t.mix(1.0, c, tint, 'MULTIPLY')
    c = t.gain(c, lo, hi)
    if paint:  # Faded red-ochre paint: worn off at edges and near the ground
        n = t.noise(5, 8, 0.7, t.obj)
        w = t.math('MULTIPLY', t.ramp(n, 0.40, 0.60), t.ramp(t.z, 0.1, 1.1))
        d = t.img(tex, 'disp', t.uv)
        w = t.math('MULTIPLY', w, t.ramp(d, 0.25, 0.5))
        c = t.mix(t.math('MULTIPLY', w, 0.8), c, t.gain(t.mix(0.0, paint, paint), 0.75, 1.15))
    c = dusty(t, c, *dust)
    return t.fin(c, t.math('ADD', t.math('MULTIPLY', t.img(tex, 'rough', t.uv), 0.5), 0.42), t.nmap(tex, nstr))


def make():
    M = {}
    M['wood'] = wood('木_梁柱', 'rough_wood', (1.5, 1.12, 0.84), 0.55, 0.62)
    M['wood_red'] = wood('木_土朱', 'rough_wood', (1.5, 1.12, 0.84), 0.55, 0.62, paint=(0.150, 0.052, 0.032))
    M['plank'] = wood('木_灰板', 'wood_planks_grey', (1.55, 1.28, 1.02), 0.55, 1.02, 0.62, 1.3)
    M['plank_br'] = wood('木_褐板', 'weathered_planks', (1.4, 1.12, 0.9), 0.8, 1.1, 0.65, 1.3)
    t = NT('木_端头')
    w = t.n('ShaderNodeTexWave', wave_type='RINGS', rings_direction='SPHERICAL')
    w.inputs['Scale'].default_value = 26
    w.inputs['Distortion'].default_value = 2.2
    w.inputs['Detail'].default_value = 3
    t.l(t.uv, w.inputs['Vector'])
    c = t.mix(w.outputs[1], (0.20, 0.145, 0.095), (0.33, 0.255, 0.175))
    M['woodend'] = t.fin(t.gain(c, 0.6, 1.2), 0.9, t.bump(w.outputs[1], 0.3, 0.003))
    # Loess straw plaster
    t = NT('墙_黄泥')
    c = t.hsv(t.img('clay_plaster', 'diff', t.uv), 0.497, 0.60, 1.50)
    n = t.noise(1.3, 6, 0.65, t.obj)
    c = t.mix(
        t.ramp(n, 0.3, 0.7), t.mix(1.0, c, (0.86, 0.82, 0.78), 'MULTIPLY'), t.mix(1.0, c, (1.16, 1.1, 1.02), 'MULTIPLY')
    )
    c = t.gain(c, 0.85, 1.12)
    st = t.noise(55, 4, 0.7, t.obj)
    c = t.mix(t.math('MULTIPLY', t.ramp(st, 0.58, 0.72), 0.35), c, (0.50, 0.41, 0.27))
    wet = t.math(
        'MULTIPLY', t.math('SUBTRACT', 1.0, t.ramp(t.math('ADD', t.z, t.math('MULTIPLY', n, 0.7)), 0.45, 1.05)), 0.45
    )
    c = t.mix(wet, c, (0.15, 0.115, 0.08))
    M['earth'] = t.fin(c, 0.95, t.bump(t.noise(22, 8, 0.72, t.obj), 0.45, 0.012, t.nmap('clay_plaster', 1.4)))
    # Lime plaster skin: peeled at the wall base and rain splash zone, exposing the straw plaster
    t = NT('墙_白灰')
    n = t.noise(1.7, 12, 0.72, t.obj)
    f = t.noise(16, 8, 0.7, t.obj)
    h = t.math('SUBTRACT', 1.0, t.ramp(t.z, 0.25, 1.35))
    m = t.math(
        'ADD', t.math('ADD', t.math('MULTIPLY', n, 1.0), t.math('MULTIPLY', f, 0.22)), t.math('MULTIPLY', h, 0.26)
    )
    peel = t.ramp(m, 0.745, 0.775)
    lime = t.hsv(t.mix(1.0, t.img('grey_plaster_03', 'diff', t.uv), (0.245, 0.215, 0.165), 'LIGHTEN'), 0.5, 0.26, 2.15)
    lime = t.gain(lime, 0.90, 1.05)
    lime = t.mix(t.math('MULTIPLY', t.ramp(t.noise(1.1, 7, 0.72, t.obj), 0.44, 0.72), 0.42), lime, (0.44, 0.395, 0.32))
    mp = t.n('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (5.5, 5.5, 0.32)
    t.l(t.obj, mp.inputs[0])
    sk = t.ramp(t.noise(1.0, 6, 0.7, mp.outputs[0]), 0.54, 0.74)
    lime = t.mix(t.math('MULTIPLY', sk, 0.38), lime, (0.30, 0.265, 0.215))
    lime = t.mix(
        t.math('MULTIPLY', t.math('MULTIPLY', h, t.ramp(t.noise(3.2, 8, 0.75, t.obj), 0.32, 0.62)), 0.72),
        lime,
        (0.30, 0.245, 0.17),
    )
    ea = t.hsv(t.img('clay_plaster', 'diff', t.uv), 0.497, 0.58, 1.42)
    lime = t.mix(t.math('MULTIPLY', t.ramp(m, 0.60, 0.75), 0.6), lime, (0.40, 0.33, 0.24))
    # Grey-black mildew from the rainy season, moss on damp wall bases, hairline cracks in the plaster
    mil = t.math(
        'MULTIPLY', t.ramp(t.noise(2.6, 11, 0.76, t.obj), 0.50, 0.64), t.ramp(t.noise(0.55, 4, 0.6, t.obj), 0.44, 0.60)
    )
    lime = t.mix(t.math('MULTIPLY', mil, 0.62), lime, (0.155, 0.148, 0.128))
    moss = t.math(
        'MULTIPLY',
        t.math('SUBTRACT', 1.0, t.ramp(t.math('ADD', t.z, t.math('MULTIPLY', f, 0.5)), 0.35, 0.95)),
        t.ramp(t.noise(4.5, 8, 0.74, t.obj), 0.44, 0.60),
    )
    lime = t.mix(t.math('MULTIPLY', moss, 0.6), lime, (0.105, 0.100, 0.062))
    wv = t.n('ShaderNodeVectorMath', operation='ADD')
    nn = t.n('ShaderNodeTexNoise')
    nn.inputs['Scale'].default_value = 2.2
    nn.inputs['Detail'].default_value = 5
    t.l(t.obj, nn.inputs['Vector'])
    sc = t.n('ShaderNodeVectorMath', operation='SCALE')
    sc.inputs[3].default_value = 0.55
    t.l(nn.outputs[1], sc.inputs[0])
    t.l(t.obj, wv.inputs[0])
    t.l(sc.outputs[0], wv.inputs[1])
    vo = t.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE')
    vo.inputs['Scale'].default_value = 1.15
    t.l(wv.outputs[0], vo.inputs['Vector'])
    crk = t.math(
        'MULTIPLY',
        t.math('SUBTRACT', 1.0, t.ramp(vo.outputs[0], 0.0006, 0.0052)),
        t.ramp(t.noise(0.9, 4, 0.6, t.obj), 0.54, 0.62),
    )
    lime = t.mix(t.math('MULTIPLY', crk, 0.55), lime, (0.10, 0.082, 0.058))
    M['lime'] = t.fin(
        t.mix(peel, lime, ea),
        0.92,
        t.bump(
            t.math('SUBTRACT', 1.0, peel),
            0.7,
            0.008,
            t.bump(t.noise(30, 6, 0.7, t.obj), 0.25, 0.006, t.nmap('grey_plaster_03', 0.8)),
        ),
    )
    # Rammed earth: lifts of 8–9 cm, gaps between layers, weathered pits
    t = NT('墙_夯土')
    x = t.n('ShaderNodeSeparateXYZ')
    t.l(t.obj, x.inputs[0])
    wob = t.math('MULTIPLY', t.math('SUBTRACT', t.noise(0.7, 4, 0.6, t.obj), 0.5), 0.10)
    ly = t.math('FRACT', t.math('DIVIDE', t.math('ADD', x.outputs[2], wob), 0.092))
    seam = t.math(
        'MULTIPLY', t.math('SUBTRACT', 1.0, t.ramp(ly, 0.0, 0.14)), t.ramp(t.noise(2.6, 6, 0.7, t.obj), 0.38, 0.6)
    )
    c = t.hsv(t.img('excavated_soil_wall', 'diff', t.uv), 0.505, 0.50, 1.75)
    c = t.gain(c, 0.88, 1.08)
    lay = t.n('ShaderNodeTexWhiteNoise', noise_dimensions='1D')
    t.l(t.math('FLOOR', t.math('DIVIDE', t.math('ADD', x.outputs[2], wob), 0.092)), lay.inputs['W'])
    c = t.mix(1.0, c, t.mix(lay.outputs[0], (0.86, 0.85, 0.84), (1.10, 1.09, 1.07)), 'MULTIPLY')
    c = t.mix(t.math('MULTIPLY', seam, 0.55), c, (0.15, 0.11, 0.075))
    n = t.noise(0.8, 8, 0.68, t.obj)
    c = t.mix(t.math('MULTIPLY', t.ramp(n, 0.45, 0.68), 0.5), c, (0.43, 0.35, 0.245))
    base = t.math('SUBTRACT', 1.0, t.ramp(t.math('ADD', t.z, t.math('MULTIPLY', n, 0.9)), 0.5, 1.2))
    c = t.mix(t.math('MULTIPLY', base, 0.5), c, (0.20, 0.155, 0.105))
    hh = t.math('ADD', t.math('MULTIPLY', seam, -0.35), t.noise(9, 10, 0.72, t.obj))
    M['rammed'] = t.fin(c, 0.96, t.bump(hh, 0.6, 0.03, t.nmap('excavated_soil_wall', 0.9)))
    # Grey pottery tiles
    t = NT('灰瓦')
    n = t.noise(2.2, 6, 0.7, t.obj)
    f = t.noise(38, 5, 0.7, t.obj)
    c = t.mix(t.var, (0.040, 0.041, 0.042), (0.125, 0.124, 0.120))
    c = t.mix(t.math('MULTIPLY', t.ramp(f, 0.42, 0.75), 0.42), c, (0.185, 0.178, 0.162))
    c = t.mix(t.math('MULTIPLY', t.ramp(n, 0.40, 0.66), 0.62), c, (0.185, 0.158, 0.118))
    c = t.mix(
        t.math(
            'MULTIPLY', t.math('MULTIPLY', t.ramp(t.noise(19, 6, 0.8, t.obj), 0.60, 0.66), t.ramp(t.up, 0.2, 0.7)), 0.7
        ),
        c,
        (0.27, 0.262, 0.225),
    )
    c = t.mix(
        t.math(
            'MULTIPLY', t.math('MULTIPLY', t.ramp(t.noise(6, 7, 0.75, t.obj), 0.60, 0.7), t.ramp(t.up, 0.3, 0.8)), 0.65
        ),
        c,
        (0.080, 0.088, 0.045),
    )
    M['tile'] = t.fin(c, 0.86, t.bump(f, 0.3, 0.004))
    t = NT('灰砖')
    f = t.noise(45, 5, 0.7, t.obj)
    c = t.mix(t.var, (0.115, 0.110, 0.102), (0.27, 0.255, 0.228))
    c = t.mix(t.math('MULTIPLY', t.ramp(f, 0.4, 0.7), 0.4), c, (0.31, 0.275, 0.225))
    M['brick'] = t.fin(dusty(t, c, 0.75, 0.6, 0.6), 0.9, t.bump(f, 0.45, 0.005))
    t = NT('石')
    f = t.noise(14, 8, 0.7, t.obj)
    c = t.mix(f, (0.15, 0.142, 0.128), (0.30, 0.285, 0.255))
    M['stone'] = t.fin(dusty(t, t.gain(c, 0.8, 1.1), 0.6, 0.5, 0.5), 0.85, t.bump(f, 0.4, 0.01))
    t = NT('苇箔')
    c = t.hsv(t.img('reed_roof_04', 'diff', t.uv), 0.5, 0.75, 0.9)
    M['reed'] = t.fin(t.gain(c, 0.7, 1.1), 0.9, t.nmap('reed_roof_04', 1.2))
    t = NT('茅草')
    c = t.hsv(t.img('reed_roof_04', 'diff', t.uv), 0.5, 0.8, 1.0)
    c = t.mix(t.math('MULTIPLY', t.ramp(t.noise(1.4, 5, 0.7, t.obj), 0.45, 0.7), 0.5), c, (0.11, 0.09, 0.06))
    M['thatch'] = t.fin(t.gain(c, 0.55, 1.3), 0.95, t.nmap('reed_roof_04', 1.3))
    t = NT('室内地')
    c = t.hsv(t.img('dirt_floor', 'diff', t.uv), 0.505, 0.6, 0.62)
    M['floor'] = t.fin(c, 0.95, t.nmap('dirt_floor', 0.8))
    t = NT('铁')
    f = t.noise(60, 4, 0.7, t.obj)
    M['iron'] = t.fin(t.mix(f, (0.03, 0.026, 0.024), (0.12, 0.06, 0.035)), 0.6, t.bump(f, 0.3, 0.002))
    t = NT('暗处')
    M['dark'] = t.fin((0.03, 0.024, 0.018), 0.95)
    return M

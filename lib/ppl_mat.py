"""Materials for people: hemp/silk fabric, skin, hair, leather, wood, plaited straw. Colors are linear albedo."""

import bpy
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'assets')


class N:
    """Tiny node builder"""

    def __init__(s, name):
        s.m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        s.m.use_fake_user = True  # MPFB clears unused materials when creating a human
        if s.m.node_tree is None:
            s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.out = s.t.nodes.new('ShaderNodeOutputMaterial')

    def n(s, typ, _in={}, **k):
        x = s.t.nodes.new('ShaderNode' + typ)
        for a, b in k.items():
            setattr(x, a, b)
        for a, b in _in.items():
            s.put(x.inputs[a], b)
        return x

    def put(s, i, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, i)
        elif isinstance(v, bpy.types.Node):
            s.t.links.new(v.outputs[0], i)
        else:
            if hasattr(i.default_value, '__len__') and len(i.default_value) == 4 and len(v) == 3:
                v = (*v, 1)
            i.default_value = v

    def math(s, op, a, b=0.0, c=None, clamp=False):
        x = s.t.nodes.new('ShaderNodeMath')
        x.operation = op
        x.use_clamp = clamp
        s.put(x.inputs[0], a)
        s.put(x.inputs[1], b)
        if c is not None:
            s.put(x.inputs[2], c)
        return x.outputs[0]

    def mix(s, f, a, b, mode='MIX'):
        x = s.t.nodes.new('ShaderNodeMix')
        x.data_type = 'RGBA'
        x.blend_type = mode
        x.clamp_factor = True
        s.put(x.inputs[0], f)
        s.put(x.inputs[6], a)
        s.put(x.inputs[7], b)
        return x.outputs[2]

    def attr(s, name):
        return s.n('Attribute', attribute_name=name).outputs['Fac']

    def ramp(s, f, a, b):
        return s.n('MapRange', {'Value': f, 'From Min': a, 'From Max': b}).outputs[0]

    def img(s, path, vec=None, data=False, scale=None):
        p = os.path.join(A, path)
        im = bpy.data.images.load(p, check_existing=True)
        if data:
            im.colorspace_settings.name = 'Non-Color'
        if scale is not None:
            vec = s.n(
                'Mapping', {'Vector': vec, 'Scale': (scale,) * 3 if not hasattr(scale, '__len__') else scale}
            ).outputs[0]
        x = s.n('TexImage')
        x.image = im
        if vec is not None:
            s.put(x.inputs[0], vec)
        return x.outputs[0]

    def noise(s, vec, scale, detail=3, rough=0.55, dist=0.0):
        return s.n(
            'TexNoise', {'Vector': vec, 'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist}
        ).outputs[0]

    def done(s, sh):
        s.t.links.new(sh.outputs[0] if isinstance(sh, bpy.types.Node) else sh, s.out.inputs[0])
        return s.m


DUST = (0.36, 0.27, 0.18)
# Old cloth colors (linear albedo). Rule: mostly unbleached hemp, earth yellow, grey, ochre and indigo, a little madder red and green
DYE = dict(
    麻=(0.355, 0.31, 0.24),
    生麻=(0.33, 0.275, 0.195),
    白麻=(0.42, 0.38, 0.31),
    土黄=(0.305, 0.236, 0.146),
    浅黄=(0.40, 0.32, 0.195),
    灰=(0.20, 0.195, 0.185),
    青灰=(0.155, 0.17, 0.178),
    赭=(0.185, 0.115, 0.074),
    褐=(0.175, 0.122, 0.080),
    深褐=(0.092, 0.063, 0.043),
    靛=(0.050, 0.075, 0.120),
    浅靛=(0.150, 0.175, 0.196),
    旧靛=(0.086, 0.104, 0.124),
    茜=(0.205, 0.070, 0.052),
    旧茜=(0.215, 0.112, 0.088),
    绿=(0.10, 0.135, 0.080),
    灰绿=(0.176, 0.184, 0.136),
    皂=(0.030, 0.029, 0.031),
    灰褐=(0.205, 0.178, 0.146),
    茶褐=(0.140, 0.096, 0.062),
    黑褐=(0.060, 0.046, 0.037),
    驼=(0.255, 0.188, 0.130),
    洗茜=(0.212, 0.150, 0.132),
)


def pal(*n):
    return [DYE[x] if isinstance(x, str) else x for x in n]


def pick(g, cols, salt=0.0):
    """The same character is placed many times on the street: pick one of a few old cloth colors by the Object Info random value, then vary the shade slightly."""
    r = g.n('ObjectInfo').outputs['Random']
    r = g.math('FRACT', g.math('ADD', g.math('MULTIPLY', r, 1.0 + salt), salt * 0.37))
    x = g.t.nodes.new('ShaderNodeValToRGB')
    x.color_ramp.interpolation = 'CONSTANT'
    e = x.color_ramp.elements
    while len(e) < len(cols):
        e.new(0.5)
    for i, c in enumerate(cols):
        e[i].position = i / len(cols)
        e[i].color = (*c, 1)
    g.put(x.inputs[0], r)
    v = g.math('ADD', 0.86, g.math('MULTIPLY', g.math('FRACT', g.math('MULTIPLY', r, 17.3)), 0.28))
    return g.mix(1.0, x.outputs[0], g.n('CombineColor', {0: v, 1: v, 2: v}).outputs[0], 'MULTIPLY')


def cloth(
    name,
    color,
    kind='linen',
    dirt=0.6,
    fade=0.5,
    crumple=1.0,
    stripe=None,
    seed=0.0,
    rough=0.92,
    trans=0.12,
    sheen=0.12,
):
    """Fabric. UVs are pattern coordinates (m), so warp/weft, hem and armpits line up.
    Vertex attributes: dirt hem dust  sweat sweat stains  fade sun bleaching  seam stitching/front edge"""
    g = N(name)
    uv = g.n('UVMap', uv_map='pat').outputs[0]
    ob = g.n('Mapping', {'Vector': uv, 'Location': (seed * 3.7, seed * 1.9, 0)}).outputs[0]
    # Uneven natural dye + slubby yarn
    big = g.noise(ob, 2.2, 3, 0.6, 0.4)
    weft = g.n('Mapping', {'Vector': ob, 'Scale': (6.0, 420.0, 1.0)}).outputs[0]
    warp = g.n('Mapping', {'Vector': ob, 'Scale': (380.0, 5.0, 1.0)}).outputs[0]
    slub = g.math('ADD', g.noise(weft, 1.0, 2, 0.6), g.noise(warp, 1.0, 2, 0.6))
    tex = {'linen': 'rough_linen', 'hemp': 'hessian_230', 'silk': 'rough_linen'}[kind]
    cols = [tuple(x) for x in color] if hasattr(color[0], '__len__') else [tuple(color)]
    c0 = pick(g, cols, seed % 3 * 0.31) if len(cols) > 1 else g.n('RGB').outputs[0]
    if len(cols) == 1:
        c0.default_value = (*cols[0], 1)
    mul = lambda k: g.mix(1.0, c0, (k, k, k), 'MULTIPLY')
    base = g.mix(g.ramp(big, 0.3, 0.72), mul(0.80), mul(1.20))
    if stripe:
        w, c2 = stripe
        x = g.n('SeparateXYZ', {'Vector': uv}).outputs[0]
        f = g.math(
            'GREATER_THAN',
            g.math('FRACT', g.math('DIVIDE', g.math('ADD', x, g.math('MULTIPLY', g.noise(ob, 14.0), 0.006)), w)),
            0.5,
        )
        c2 = np.array(c2)
        base = g.mix(f, base, g.mix(g.ramp(big, 0.3, 0.72), tuple(c2 * 0.8), tuple(np.minimum(c2 * 1.15, 1))))
    k = 0.09 if kind != 'silk' else 0.05
    base = (
        g.mix(
            1.0,
            base,
            g.n(
                'CombineColor', {0: g.ramp(slub, 0.6, 1.4), 1: g.ramp(slub, 0.6, 1.4), 2: g.ramp(slub, 0.6, 1.4)}
            ).outputs[0],
            'MULTIPLY',
        )
        if False
        else base
    )
    slb = g.n(
        'MapRange', {'Value': slub, 'From Min': 0.55, 'From Max': 1.45, 'To Min': 1 - k * 1.4, 'To Max': 1 + k * 1.4}
    ).outputs[0]
    base = g.mix(1.0, base, g.n('CombineColor', {0: slb, 1: slb, 2: slb}).outputs[0], 'MULTIPLY')
    # Weft and warp streaks of handwoven cloth, visible even at a distance: each pick differs in thickness and dye uptake
    bar = g.math(
        'ADD',
        g.noise(g.n('Mapping', {'Vector': ob, 'Scale': (1.6, 70.0, 1.0)}).outputs[0], 1.0, 3, 0.65),
        g.math(
            'MULTIPLY',
            g.noise(g.n('Mapping', {'Vector': ob, 'Scale': (110.0, 1.2, 1.0)}).outputs[0], 1.0, 3, 0.65),
            0.8,
        ),
    )
    br = g.n(
        'MapRange',
        {
            'Value': bar,
            'From Min': 0.62,
            'From Max': 1.18,
            'To Min': 0.95 if kind != 'silk' else 0.97,
            'To Max': 1.045 if kind != 'silk' else 1.03,
        },
    ).outputs[0]
    base = g.mix(1.0, base, g.n('CombineColor', {0: br, 1: br, 2: br}).outputs[0], 'MULTIPLY')
    # Sun bleaching (shoulders, back, knees, elbows)
    nz = g.noise(ob, 9.0, 4, 0.65)
    fa = g.math('MULTIPLY', g.math('MULTIPLY', g.attr('fade'), fade), g.ramp(nz, 0.25, 0.75))
    pale = g.mix(
        1.0,
        g.n('HueSaturation', {'Color': c0, 'Saturation': 0.6, 'Value': 1.3}).outputs[0],
        (0.045, 0.04, 0.034),
        'ADD',
    )
    base = g.mix(fa, base, pale)
    # Sweat stains: dark where wet, ringed with white salt
    sw = g.math('ADD', g.attr('sweat'), g.math('MULTIPLY', g.math('SUBTRACT', nz, 0.5), 0.55))
    wet = g.ramp(sw, 0.42, 0.72)
    rim = g.math('MULTIPLY', g.ramp(sw, 0.33, 0.43), g.math('SUBTRACT', 1.0, g.ramp(sw, 0.44, 0.5)))
    base = g.mix(g.math('MULTIPLY', wet, 0.55), base, mul(0.42))
    base = g.mix(g.math('MULTIPLY', rim, 0.07), base, (0.62, 0.58, 0.5))
    # Dust: wicking up from the hem, plus scattered smudges
    d = g.math(
        'ADD',
        g.math('ADD', g.attr('dirt'), g.math('MULTIPLY', g.math('SUBTRACT', g.noise(ob, 16.0, 5, 0.7, 0.6), 0.5), 1.3)),
        g.math('MULTIPLY', g.math('SUBTRACT', g.noise(ob, 4.3, 3, 0.6, 0.8), 0.5), 1.1),
    )
    df = g.math(
        'MULTIPLY',
        g.math('MULTIPLY', g.ramp(d, 0.30, 1.25), g.ramp(g.noise(ob, 38.0, 4, 0.7), 0.12, 0.62)),
        min(0.80, 0.68 * dirt),
    )
    base = g.mix(df, base, (0.315, 0.238, 0.160))
    sp = g.math('MULTIPLY', g.ramp(g.noise(ob, 5.5, 4, 0.7, 1.2), 0.60, 0.74), 0.35 * dirt)
    base = g.mix(sp, base, tuple(np.array(DUST) * 0.75))
    base = g.mix(g.math('MULTIPLY', g.attr('seam'), 0.45), base, mul(0.45))
    cv = g.attr('cav')
    q = g.math(
        'ADD', 1.0, g.math('MULTIPLY', cv, g.math('ADD', 0.34, g.math('MULTIPLY', g.math('SUBTRACT', nz, 0.5), 0.5)))
    )
    base = g.mix(1.0, base, g.n('CombineColor', {0: q, 1: q, 2: q}).outputs[0], 'MULTIPLY')
    sb = g.n(
        'MapRange',
        {'Value': g.noise(ob, 3.6, 5, 0.72, 0.9), 'From Min': 0.32, 'From Max': 0.70, 'To Min': 0.74, 'To Max': 1.16},
    ).outputs[0]
    base = g.mix(1.0, base, g.n('CombineColor', {0: sb, 1: sb, 2: g.math('MULTIPLY', sb, 0.99)}).outputs[0], 'MULTIPLY')
    # Vertical folds at the cinched waist, horizontal folds at the elbow, radiating folds at the armpit
    wv = g.n(
        'VectorMath',
        {
            0: ob,
            1: g.n(
                'VectorMath',
                {0: g.n('TexNoise', {'Vector': ob, 'Scale': 3.0, 'Detail': 2.0}).outputs[1], 1: (0.05, 0.05, 0.05)},
                operation='MULTIPLY',
            ).outputs[0],
        },
        operation='ADD',
    ).outputs[0]
    st = lambda sx, sy, vec=wv: g.ramp(
        g.noise(g.n('Mapping', {'Vector': vec, 'Scale': (sx, sy, 1.0)}).outputs[0], 1.0, 2, 0.45), 0.30, 0.70
    )
    th = g.n('CombineXYZ', {0: g.math('MULTIPLY', g.attr('armth'), 5.0), 1: g.noise(ob, 6.0), 2: seed}).outputs[0]
    ga, el, ar = (
        g.attr('gath'),
        g.math('MULTIPLY', g.attr('elb'), g.ramp(g.noise(ob, 8.0, 2), 0.38, 0.66)),
        g.attr('arm'),
    )
    p1, p2, p3 = st(34.0, 2.2), st(24.0, 6.5), g.ramp(g.noise(th, 1.0, 2, 0.45), 0.30, 0.70)
    pl = g.math(
        'ADD', g.math('ADD', g.math('MULTIPLY', p1, ga), g.math('MULTIPLY', p2, el)), g.math('MULTIPLY', p3, ar)
    )
    vl = g.math(
        'ADD',
        g.math(
            'ADD',
            g.math('MULTIPLY', g.math('SUBTRACT', p1, 0.6), ga),
            g.math('MULTIPLY', g.math('SUBTRACT', p2, 0.6), g.math('MULTIPLY', el, 0.6)),
        ),
        g.math('MULTIPLY', g.math('SUBTRACT', p3, 0.6), ar),
    )
    vq = g.math('ADD', 1.0, g.math('MULTIPLY', vl, 0.32))
    base = g.mix(1.0, base, g.n('CombineColor', {0: vq, 1: vq, 2: vq}).outputs[0], 'MULTIPLY')
    # Relief: weave normal + fine wrinkles the mesh can't resolve
    nm = g.n(
        'NormalMap',
        {
            'Color': g.img(f'ppl/{tex}_nor_gl_1k.jpg', ob, True, (3.4 if kind != 'hemp' else 5.0,) * 3),
            'Strength': 0.55 if kind != 'silk' else 0.2,
        },
    )
    ns = g.n('TexNoise', {'Vector': ob, 'Scale': 5.0, 'Detail': 3.0}).outputs[1]
    dv = g.n(
        'VectorMath',
        {0: ob, 1: g.n('VectorMath', {0: ns, 1: (0.16, 0.16, 0.16)}, operation='MULTIPLY').outputs[0]},
        operation='ADD',
    ).outputs[0]

    def crease(ang, sx, sy, w):  # Long creases from long wear: stretched Voronoi edges
        v = g.n('Mapping', {'Vector': dv, 'Rotation': (0, 0, ang), 'Scale': (sx, sy, 1.0)}).outputs[0]
        e = g.n('TexVoronoi', {'Vector': v, 'Scale': 1.0}, feature='DISTANCE_TO_EDGE').outputs[0]
        return g.math('SUBTRACT', 1.0, g.ramp(e, 0.0, w))

    m1 = g.ramp(g.noise(ob, 3.1, 2, 0.5), 0.42, 0.62)
    fold = g.noise(g.n('Mapping', {'Vector': dv, 'Scale': (26.0, 11.0, 1.0)}).outputs[0], 1.0, 4, 0.62)
    h = g.math(
        'ADD',
        g.math(
            'ADD',
            g.math('MULTIPLY', crease(0.5, 16.0, 6.0, 0.22), g.math('MULTIPLY', m1, 0.22)),
            g.math('MULTIPLY', crease(-0.9, 22.0, 9.0, 0.3), g.math('MULTIPLY', g.math('SUBTRACT', 1.0, m1), 0.2)),
        ),
        g.math('ADD', g.math('MULTIPLY', crease(1.6, 60.0, 34.0, 0.4), 0.16), g.math('MULTIPLY', fold, 0.75)),
    )
    bp = g.n(
        'Bump',
        {
            'Height': h,
            'Strength': 0.62 * crumple,
            'Distance': 0.0085 if kind != 'silk' else 0.004,
            'Normal': nm.outputs[0],
        },
    )
    bp = g.n(
        'Bump',
        {
            'Height': pl,
            'Strength': min(1.0, 0.80 * crumple),
            'Distance': 0.013 if kind != 'silk' else 0.009,
            'Normal': bp.outputs[0],
        },
    )
    bp = g.n('Bump', {'Height': g.attr('seam'), 'Strength': 0.6, 'Distance': 0.0025, 'Normal': bp.outputs[0]})
    p = g.n(
        'BsdfPrincipled',
        {
            'Base Color': base,
            'Roughness': rough,
            'Specular IOR Level': 0.25,
            'Sheen Weight': sheen,
            'Sheen Roughness': 0.5,
            'Normal': bp.outputs[0],
        },
    )
    if trans <= 0:
        return g.done(p)
    tr = g.n('BsdfTranslucent', {'Color': base, 'Normal': bp.outputs[0]})
    return g.done(g.n('MixShader', {0: trans, 1: p.outputs[0], 2: tr.outputs[0]}))


def skin(
    name, tex, tint=(0.74, 0.64, 0.56), hair=(0.018, 0.015, 0.013), rough=0.52, red=0.5, dirt=0.35, wr=0.0, val=0.80
):
    """MakeHuman's CC0 skin texture pushed to a year-round suntan; scalp and temples dyed as stubble via the hair attribute; soil on hands and feet."""
    g = N(name)
    uv = g.n('UVMap', uv_map='UVMap').outputs[0]
    oc = g.n('TexCoord').outputs['Object']
    t = g.img(tex, uv)
    rv = g.math('ADD', 0.80, g.math('MULTIPLY', g.n('ObjectInfo').outputs['Random'], 0.36))
    c = g.mix(
        1.0,
        g.mix(1.0, t, tint, 'MULTIPLY'),
        g.n('CombineColor', {0: rv, 1: g.math('POWER', rv, 1.15), 2: g.math('POWER', rv, 1.25)}).outputs[0],
        'MULTIPLY',
    )
    n1 = g.noise(oc, 28.0, 4, 0.6)
    n2 = g.noise(oc, 220.0, 3, 0.6)
    c = g.mix(g.math('MULTIPLY', g.ramp(n1, 0.45, 0.75), 0.16 * red), c, (0.42, 0.13, 0.075))
    c = g.mix(g.math('MULTIPLY', g.attr('flush'), 0.22 * red), c, (0.45, 0.14, 0.08))
    c = g.mix(g.ramp(n2, 0.55, 0.9), c, g.mix(0.35, c, (0.12, 0.06, 0.035)))
    c = g.mix(g.math('MULTIPLY', g.attr('stub'), 0.42), c, (0.09, 0.07, 0.06))
    st = g.noise(g.n('Mapping', {'Vector': oc, 'Scale': (900.0, 900.0, 120.0)}).outputs[0], 1.0, 2, 0.5)
    hh = g.ramp(g.math('ADD', g.attr('hair'), g.math('MULTIPLY', g.math('SUBTRACT', st, 0.5), 0.8)), 0.3, 0.7)
    c = g.mix(hh, c, hair)
    dd = g.math(
        'MULTIPLY',
        g.ramp(g.math('ADD', g.attr('dirt'), g.math('MULTIPLY', g.math('SUBTRACT', n1, 0.5), 0.8)), 0.3, 1.0),
        dirt,
    )
    c = g.mix(dd, c, (0.25, 0.18, 0.12))
    c = g.n('HueSaturation', {'Color': c, 'Saturation': 0.84, 'Value': 1.03 * val, 'Hue': 0.503}).outputs[0]
    bp = g.n('Bump', {'Height': g.noise(oc, 420.0, 2, 0.6), 'Strength': 0.25, 'Distance': 0.0008})
    bp = g.n(
        'Bump',
        {'Height': t, 'Strength': min(1.0, 0.35 + wr * 0.6), 'Distance': 0.0015 + wr * 0.003, 'Normal': bp.outputs[0]},
    )
    r = g.math('ADD', g.math('ADD', rough - 0.08, g.math('MULTIPLY', n1, 0.16)), g.math('MULTIPLY', dd, 0.3))
    p = g.n(
        'BsdfPrincipled',
        {
            'Base Color': c,
            'Roughness': r,
            'Specular IOR Level': 0.42,
            'Subsurface Weight': 0.18,
            'Subsurface Radius': (1.0, 0.35, 0.18),
            'Subsurface Scale': 0.008,
            'Normal': bp.outputs[0],
        },
    )
    return g.done(p)


def card(name, tex, color=None):
    """Eyebrows, eyelashes: small transparent cards"""
    g = N(name)
    uv = g.n('UVMap', uv_map='UVMap').outputs[0]
    x = g.n('TexImage', {'Vector': uv})
    x.image = bpy.data.images.load(os.path.join(A, tex), check_existing=True)
    p = g.n('BsdfPrincipled', {'Base Color': color or (0.02, 0.016, 0.013), 'Roughness': 0.6, 'Alpha': x.outputs[1]})
    return g.done(p)


def eye(name, tex='mh/data/eyes/materials/brown_eye.png'):
    g = N(name)
    uv = g.n('UVMap', uv_map='UVMap').outputs[0]
    c = g.mix(1.0, g.img(tex, uv), (0.30, 0.26, 0.21), 'MULTIPLY')
    return g.done(
        g.n(
            'BsdfPrincipled',
            {
                'Base Color': c,
                'Roughness': 0.42,
                'Specular IOR Level': 0.12,
                'Subsurface Weight': 0.1,
                'Subsurface Scale': 0.004,
            },
        )
    )


def hair(name, color=(0.014, 0.011, 0.009), grey=0.0, rough=0.52):
    g = N(name)
    r = g.n('HairInfo').outputs['Random']
    c = g.mix(g.math('MULTIPLY', r, 0.7), tuple(np.array(color) * 0.7), tuple(np.array(color) * 2.2 + 0.004))
    if grey > 0:
        c = g.mix(g.math('LESS_THAN', g.math('FRACT', g.math('MULTIPLY', r, 37.7)), grey), c, (0.42, 0.39, 0.35))
    return g.done(g.n('BsdfPrincipled', {'Base Color': c, 'Roughness': rough, 'Specular IOR Level': 0.28}))


def hairmass(name, color=(0.013, 0.011, 0.010), grey=0.0):
    """Solid buns and hair pieces: UV.x runs along the strands; stretched noise makes the streaks"""
    g = N(name)
    uv = g.n('UVMap', uv_map='pat').outputs[0]
    f = g.noise(g.n('Mapping', {'Vector': uv, 'Scale': (6.0, 900.0, 1.0)}).outputs[0], 1.0, 3, 0.7)
    f2 = g.noise(g.n('Mapping', {'Vector': uv, 'Scale': (3.0, 160.0, 1.0)}).outputs[0], 1.0, 2, 0.6)
    c = np.array(color)
    col = g.mix(g.ramp(f, 0.35, 0.7), tuple(c * 0.45), tuple(c * 2.6 + 0.003))
    if grey:
        col = g.mix(g.math('MULTIPLY', g.ramp(f, 0.56, 0.66), min(1, grey * 1.4)), col, (0.36, 0.34, 0.31))
    bp = g.n('Bump', {'Height': f, 'Strength': 0.7, 'Distance': 0.0012})
    bp = g.n('Bump', {'Height': f2, 'Strength': 0.8, 'Distance': 0.004, 'Normal': bp.outputs[0]})
    return g.done(
        g.n(
            'BsdfPrincipled',
            {'Base Color': col, 'Roughness': 0.72, 'Specular IOR Level': 0.16, 'Normal': bp.outputs[0]},
        )
    )


def leather(name, color=(0.022, 0.018, 0.015), dust=0.5, rough=0.55):
    g = N(name)
    oc = g.n('TexCoord').outputs['Object']
    n1 = g.noise(oc, 14.0, 5, 0.65)
    c = g.mix(g.ramp(n1, 0.35, 0.7), tuple(np.array(color) * 0.7), tuple(np.array(color) * 1.9 + 0.006))
    d = g.math(
        'MULTIPLY',
        g.ramp(
            g.math('ADD', g.attr('dirt'), g.math('MULTIPLY', g.math('SUBTRACT', g.noise(oc, 30.0, 5, 0.7), 0.5), 1.1)),
            0.15,
            0.95,
        ),
        dust,
    )
    c = g.mix(d, c, DUST)
    bp = g.n('Bump', {'Height': g.noise(oc, 60.0, 4, 0.7, 0.5), 'Strength': 0.35, 'Distance': 0.002})
    bp = g.n('Bump', {'Height': g.attr('crease'), 'Strength': 0.8, 'Distance': 0.006, 'Normal': bp.outputs[0]})
    return g.done(
        g.n(
            'BsdfPrincipled',
            {
                'Base Color': c,
                'Roughness': g.math('ADD', g.math('MULTIPLY', d, 0.4), rough),
                'Specular IOR Level': 0.4,
                'Normal': bp.outputs[0],
            },
        )
    )


def plain(name, color, rough=0.8, metal=0.0, var=0.35, scale=30.0, bump=0.3, stretch=(1, 1, 1), dust=0.0):
    g = N(name)
    oc = g.n('Mapping', {'Vector': g.n('TexCoord').outputs['Object'], 'Scale': stretch}).outputs[0]
    n1 = g.noise(oc, scale, 5, 0.65)
    c = np.array(color)
    col = g.mix(g.ramp(n1, 0.3, 0.7), tuple(c * (1 - var)), tuple(np.minimum(c * (1 + var), 1)))
    if dust:
        col = g.mix(g.math('MULTIPLY', g.ramp(g.noise(oc, scale * 0.4, 4, 0.6), 0.4, 0.7), dust), col, DUST)
    return g.done(
        g.n(
            'BsdfPrincipled',
            {
                'Base Color': col,
                'Roughness': rough,
                'Metallic': metal,
                'Normal': g.n(
                    'Bump', {'Height': g.noise(oc, scale * 3, 4, 0.7), 'Strength': bump, 'Distance': 0.002}
                ).outputs[0],
            },
        )
    )


def straw(name, color=(0.46, 0.34, 0.17), pitch=0.006, dust=0.4):
    """Plaited straw/bamboo: UVs in meters, warp and weft interlaced"""
    g = N(name)
    uv = g.n('UVMap', uv_map='pat').outputs[0]
    s = g.n('SeparateXYZ', {'Vector': uv})
    x = g.math('DIVIDE', s.outputs[0], pitch)
    y = g.math('DIVIDE', s.outputs[1], pitch)
    a = g.math('SINE', g.math('MULTIPLY', x, np.pi))
    b = g.math('SINE', g.math('MULTIPLY', y, np.pi))
    ch = g.math('MODULO', g.math('ABSOLUTE', g.math('ADD', g.math('FLOOR', x), g.math('FLOOR', y))), 2.0)
    h = g.math(
        'ADD',
        g.math('MULTIPLY', g.math('ABSOLUTE', a), ch),
        g.math('MULTIPLY', g.math('ABSOLUTE', b), g.math('SUBTRACT', 1.0, ch)),
    )
    n1 = g.noise(uv, 18.0, 5, 0.7)
    id_ = g.n(
        'TexWhiteNoise',
        {'Vector': g.n('CombineXYZ', {0: g.math('FLOOR', x), 1: g.math('FLOOR', y)}).outputs[0]},
        noise_dimensions='2D',
    ).outputs[0]
    c = np.array(color)
    col = g.mix(g.math('MULTIPLY', id_, 0.8), tuple(c * 0.6), tuple(np.minimum(c * 1.3, 1)))
    col = g.mix(g.math('SUBTRACT', 1.0, g.ramp(h, 0.0, 0.45)), col, tuple(c * 0.16))
    col = g.mix(g.math('MULTIPLY', g.ramp(n1, 0.42, 0.7), dust), col, tuple(np.array(DUST) * 0.8))
    return g.done(
        g.n(
            'BsdfPrincipled',
            {
                'Base Color': col,
                'Roughness': 0.8,
                'Normal': g.n('Bump', {'Height': h, 'Strength': 0.8, 'Distance': pitch * 0.4}).outputs[0],
            },
        )
    )

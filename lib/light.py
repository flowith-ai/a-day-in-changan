"""Production daylight for the assembly: a real sky photo (Poly Haven, CC0) for sky and ambient light, with its sun disc clipped out and replaced by a sun lamp with a 0.545 degree angle so shadows stay crisp.
sun_ratio = horizontal irradiance from direct sun / from skylight, about 4–6 on a clear day."""

import bpy
import math
import os
import numpy as np
import look


def clear():
    for o in [o for o in bpy.data.objects if o.name.startswith('太阳')]:
        bpy.data.objects.remove(o)


def day(
    hdr='kloofendal_38d_partly_cloudy_puresky',
    azim=246,
    elev=34,
    ratio=3.9,
    exposure=0.0,
    look_='AgX - Medium High Contrast',
    sky=1.0,
    warm=(1.0, 0.94, 0.86),
    cam=0.80,
):
    """Around 3:15 on an August afternoon: the market opens at midday and this is its busiest time. Sun west-southwest, 34 degrees up, raking the walls."""
    clear()
    im = bpy.data.images.load(os.path.join(look.ROOT, 'assets/ph/hdri', hdr + '.hdr'))
    im.colorspace_settings.name = 'Linear Rec.709'
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[..., :3]
    Y = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    j, i = np.unravel_index(Y.argmax(), Y.shape)
    # Azimuth here is atan2(y,-x), 180 degrees off Blender's equirectangular map; add it back when rotating the sky below
    v = (np.arange(h) + 0.5) / h
    el = (v - 0.5) * np.pi
    u = (i + 0.5) / w
    phi = (u - 0.5) * 2 * math.pi  # u=atan2(y,-x)/2pi+.5
    d = (-math.cos(phi), math.sin(phi))
    az = math.degrees(math.atan2(d[0], d[1])) % 360
    cap = float(np.percentile(Y[h // 2 :], 99.3))
    f = np.minimum(1, cap / np.maximum(Y, 1e-6))[..., None]
    c = a * f
    dom = (np.cos(el) * (np.pi / h) * (2 * np.pi / w))[:, None]
    up = np.maximum(np.sin(el), 0)[:, None]
    E = float(((c @ np.array([0.2126, 0.7152, 0.0722])) * dom * up).sum())
    k = math.pi / E * sky
    ec = (
        (c * dom[..., None] * up[..., None]).sum((0, 1))
        if False
        else np.array([(c[..., q] * dom * up).sum() for q in range(3)])
    )
    tint = np.array(SKYC) * (E / ec)
    tint /= float((ec * tint) @ np.array([0.2126, 0.7152, 0.0722])) / E
    print('sky colour', (ec / ec[1]).round(2))  # Normalize: horizontal skylight irradiance = π·sky
    print(f'sky {hdr} sun azimuth {az:.0f} elevation {math.degrees(el[j]):.0f} cap {cap:.2f} sky E={E:.2f}')
    sc = bpy.context.scene
    wd = bpy.data.worlds.new('day')
    sc.world = wd
    g = wd.mist_settings
    g.start = 0
    g.depth = 5000.0
    g.falloff = 'LINEAR'
    try:
        wd.use_nodes = True
    except Exception:
        pass
    nt = wd.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    l = nt.links.new
    tc = N('ShaderNodeTexCoord')
    mp = N('ShaderNodeMapping')
    mp.inputs['Rotation'].default_value = (0, 0, math.radians(azim - az + 180))
    en = N('ShaderNodeTexEnvironment')
    en.image = im
    l(tc.outputs['Generated'], mp.inputs[0])
    l(mp.outputs[0], en.inputs[0])
    mn = N('ShaderNodeVectorMath')
    mn.operation = 'MINIMUM'
    mn.inputs[1].default_value = (cap * 1.05,) * 3
    l(en.outputs[0], mn.inputs[0])
    bg = N('ShaderNodeBackground')
    bg.inputs[1].default_value = k
    tn = N('ShaderNodeVectorMath')
    tn.operation = 'MULTIPLY'
    tn.inputs[1].default_value = [float(q) for q in tint]
    l(mn.outputs[0], tn.inputs[0])
    l(tn.outputs[0], bg.inputs[0])
    # Guanzhong dust: whiter toward the horizon; the sky seen by the camera is slightly paler than the one used for lighting
    sp = N('ShaderNodeSeparateXYZ')
    l(tc.outputs['Generated'], sp.inputs[0])
    rp = N('ShaderNodeValToRGB')
    r = rp.color_ramp
    r.elements[0].position = 0.0
    r.elements[0].color = (0.93,) * 3 + (1,)
    r.elements[1].position = 0.62
    r.elements[1].color = (0.05,) * 3 + (1,)
    e = r.elements.new(0.14)
    e.color = (0.42,) * 3 + (1,)
    e = r.elements.new(0.32)
    e.color = (0.16,) * 3 + (1,)
    l(sp.outputs[2], rp.inputs[0])
    mx = N('ShaderNodeMix')
    mx.data_type = 'RGBA'
    l(rp.outputs[0], mx.inputs[0])
    l(mn.outputs[0], mx.inputs[6])
    hz = np.array(HZ) / k / cam
    mx.inputs[7].default_value = (*[float(x) for x in hz], 1)
    b2 = N('ShaderNodeBackground')
    b2.inputs[1].default_value = k * cam
    l(mx.outputs[2], b2.inputs[0])
    lp = N('ShaderNodeLightPath')
    ms = N('ShaderNodeMixShader')
    l(lp.outputs['Is Camera Ray'], ms.inputs[0])
    l(bg.outputs[0], ms.inputs[1])
    l(b2.outputs[0], ms.inputs[2])
    o = N('ShaderNodeOutputWorld')
    l(ms.outputs[0], o.inputs[0])
    s = bpy.data.lights.new('太阳', 'SUN')
    s.angle = math.radians(0.545)
    s.color = warm
    s.energy = ratio * math.pi * sky / math.sin(math.radians(elev))
    so = bpy.data.objects.new('太阳', s)
    sc.collection.objects.link(so)
    from mathutils import Vector

    A = math.radians(azim)
    L = math.radians(elev)
    so.rotation_euler = (
        Vector((math.cos(L) * math.sin(A), math.cos(L) * math.cos(A), math.sin(L))).to_track_quat('Z', 'Y').to_euler()
    )
    vs = sc.view_settings
    vs.view_transform = 'AgX'
    vs.look = look_
    vs.exposure = exposure
    return so


SKYC = (
    0.91,
    1.0,
    1.11,
)  # Skylight color used for lighting. Matched to reference phone photos: shade is close to neutral grey, only slightly cool
HZ = (1.55, 1.72, 1.90)  # Brightness of the horizon dust; haze and sky share one color so the distance joins up


def haze(k=0.0011, far=5000.0):
    """Add haze by distance. Uses the Mist+Alpha+Environment passes, so edges stay antialiased and treetops against the sky don't get noisy."""
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    vl.use_pass_mist = True
    vl.use_pass_environment = True
    sc.render.film_transparent = True
    ms = sc.world.mist_settings
    ms.start = 0
    ms.depth = far
    ms.falloff = 'LINEAR'
    ng = bpy.data.node_groups.new('霾', 'CompositorNodeTree')
    sc.compositing_node_group = ng
    sc.render.use_compositing = True
    ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    N = ng.nodes
    l = ng.links.new
    rl = N.new('CompositorNodeRLayers')
    out = N.new('NodeGroupOutput')

    def put(v, s):
        if hasattr(v, 'is_output'):
            l(v, s)
        else:
            s.default_value = v

    def m(op, a, b):
        x = N.new('ShaderNodeMath')
        x.operation = op
        put(a, x.inputs[0])
        put(b, x.inputs[1])
        return x.outputs[0]

    def mix(f, a, b, mode='MIX'):
        x = N.new('ShaderNodeMix')
        x.data_type = 'RGBA'
        x.blend_type = mode
        x.clamp_result = False
        put(f, x.inputs[0])
        put(a, x.inputs[6])
        put(b, x.inputs[7])
        return x.outputs[2]

    o = {q.name: q for q in rl.outputs}
    al = o['Alpha']
    d = m('MULTIPLY', m('SUBTRACT', 1.0, m('DIVIDE', m('SUBTRACT', 1.0, o['Mist']), m('MAXIMUM', al, 0.002))), far)
    d = m('MAXIMUM', d, 0.0)
    d = m(
        'DIVIDE', m('MULTIPLY', d, d), m('ADD', d, 70.0)
    )  # Nearby air is clear: almost no haze within ten meters, otherwise dark areas get a grey veil
    f = m('SUBTRACT', 1.0, m('EXPONENT', m('MULTIPLY', d, -k), 0.0))
    hz = mix(al, (0, 0, 0, 1), (*HZ, 1))
    c = mix(f, o['Image'], hz)
    c = mix(1.0, c, o['Environment'], 'ADD')
    sa = N.new('CompositorNodeSetAlpha')
    l(c, sa.inputs['Image'])
    sa.inputs['Alpha'].default_value = 1.0
    [setattr(q, 'default_value', 'Replace Alpha') for q in sa.inputs if q.name == 'Type']
    l(sa.outputs[0], out.inputs[0])  # Alpha must be set back to 1, or edges get divided out too bright when saving PNG

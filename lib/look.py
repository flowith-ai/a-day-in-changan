"""Shared daylight, lens and render settings for the whole film. All parts are approved under this light; don't tune them individually.
Conventions: units in meters, Z up, +Y north, +X east; a part's origin is at the center of its footprint, front facing -Y.
Usage:  import look; look.reset(); look.day(); cam=look.camera(position,target,focal length mm); look.render('out.png',1280,720,64)
"""

import bpy
import math
import os
import sys
import time
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def day(elev=46, azim=128, strength=0.1, exposure=-1.7):
    """Early summer morning: sun in the southeast (azim clockwise from true north), 46 degrees up; Guanzhong has airborne dust, so the sky isn't pure blue."""
    sc = bpy.context.scene
    w = bpy.data.worlds.new('day')
    sc.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new('ShaderNodeTexSky')
    bg = nt.nodes.new('ShaderNodeBackground')
    out = nt.nodes.new('ShaderNodeOutputWorld')
    types = [e.identifier for e in sky.bl_rna.properties['sky_type'].enum_items]
    sky.sky_type = 'MULTIPLE_SCATTERING' if 'MULTIPLE_SCATTERING' in types else types[-1]
    sky.sun_elevation = math.radians(elev)
    sky.sun_rotation = math.radians(azim)
    sky.sun_size = math.radians(0.545)
    for k, v in dict(altitude=400, air_density=1.0, aerosol_density=3.2, ozone_density=1.0).items():
        if hasattr(sky, k):
            setattr(sky, k, v)
    bg.inputs[1].default_value = strength
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    vs = sc.view_settings
    vs.view_transform = 'AgX'
    vs.look = 'AgX - Medium High Contrast'
    vs.exposure = exposure
    return sky


def camera(loc, target, lens=35, fstop=None, focus=None):
    c = bpy.data.cameras.new('cam')
    o = bpy.data.objects.new('cam', c)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    c.lens = lens
    c.sensor_width = 36
    c.clip_end = 20000
    c.clip_start = 0.05
    if fstop:
        c.dof.use_dof = True
        c.dof.aperture_fstop = fstop
        c.dof.focus_distance = focus or (Vector(target) - Vector(loc)).length
    bpy.context.scene.camera = o
    return o


def ground(size=60, color=(0.30, 0.235, 0.165)):
    """Plain loess ground for checking parts. The real ground is in ground.py."""
    me = bpy.data.meshes.new('g')
    s = size / 2
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new('g', me)
    bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new('g')
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = 0.95
    me.materials.append(m)
    return o


def haze(k=0.00115, color=(0.50, 0.55, 0.60), bloom=True):
    """Add haze by distance: composite first, then apply the tone curve. k is extinction per meter; the sky is left alone."""
    sc = bpy.context.scene
    bpy.context.view_layer.use_pass_z = True
    ng = bpy.data.node_groups.new('霾', 'CompositorNodeTree')
    sc.compositing_node_group = ng
    sc.render.use_compositing = True
    ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    N = ng.nodes
    l = ng.links.new
    rl = N.new('CompositorNodeRLayers')
    out = N.new('NodeGroupOutput')

    def m(op, a, b):
        x = N.new('ShaderNodeMath')
        x.operation = op
        for i, v in enumerate((a, b)):
            if hasattr(v, 'is_output'):
                l(v, x.inputs[i])
            else:
                x.inputs[i].default_value = v
        return x.outputs[0]

    d = rl.outputs['Depth']
    f = m('SUBTRACT', 1.0, m('EXPONENT', m('MULTIPLY', d, -k), 0.0))
    f = m('MULTIPLY', f, m('LESS_THAN', d, 1e5))
    g = 10 ** (0)
    mx = N.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    l(f, mx.inputs[0])
    l(rl.outputs['Image'], mx.inputs[6])
    mx.inputs[7].default_value = (*[c * HAZE for c in color], 1)
    l(mx.outputs[2], out.inputs[0])


HAZE = 2.6


def _gpu():
    """Hold the GPU lock only while rendering; clear it if the owning process is gone. Used directly when an outer script already holds the lock for us."""
    L = os.path.join(ROOT, 'out/gpu.lock')
    f = L + '/pid'
    import subprocess

    def anc():
        p = os.getpid()
        r = []
        while p > 1:
            r.append(p)
            p = int(
                subprocess.run(['ps', '-o', 'ppid=', '-p', str(p)], capture_output=True, text=True).stdout.strip() or 0
            )
        return r

    A = anc()
    while True:
        try:
            os.mkdir(L)
            open(f, 'w').write(str(os.getpid()))
            return L
        except FileExistsError:
            pass
        try:
            q = int(open(f).read().strip() or 0)
        except Exception:
            q = 0
        if q in A:
            return None
        if q:
            try:
                os.kill(q, 0)
            except ProcessLookupError:
                try:
                    os.remove(f)
                    os.rmdir(L)
                except OSError:
                    pass
                continue
            except PermissionError:
                pass
        time.sleep(0.3)


_dev = []


def render(path, w=1280, h=720, samples=64, denoise=True, bounces=8):
    sc = bpy.context.scene
    if sc.render.engine != 'CYCLES':
        sc.render.engine = 'CYCLES'  # Resetting the engine every frame drops persistent data, so the whole city's geometry gets re-uploaded
    cy = sc.cycles
    if not _dev:
        p = bpy.context.preferences.addons['cycles'].preferences
        p.compute_device_type = 'METAL'
        p.get_devices()
        for d in p.devices:
            d.use = d.type == 'METAL'
        _dev.append(1)
    if cy.device != 'GPU':
        cy.device = 'GPU'
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = denoise
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.max_bounces = bounces
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 3
    cy.transmission_bounces = 6
    cy.transparent_max_bounces = 24
    cy.sample_clamp_indirect = 8
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    r = sc.render
    r.resolution_x = w
    r.resolution_y = h
    r.resolution_percentage = 100
    r.image_settings.file_format = 'OPEN_EXR' if path.endswith('.exr') else 'PNG'
    r.filepath = os.path.join(ROOT, path) if not path.startswith('/') else path
    lk = _gpu()
    t = time.time()
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        if lk:
            os.remove(lk + '/pid')
            os.rmdir(lk)
    print(f'RENDER {path} {w}x{h} {samples}spp {time.time()-t:.1f}s', flush=True)


def photo(path, w, h, samples, **q):
    """Render a linear image, then develop it with tools/camera.py as a camera would. path is the final .jpg; the .npy of the same name is kept for redeveloping."""
    import numpy as np
    import subprocess

    e = os.path.join(ROOT, path[:-4] + '.exr')
    render(e, w, h, samples)
    im = bpy.data.images.load(e)
    im.colorspace_settings.name = 'Non-Color'
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    np.save(e[:-4] + '.npy', a.reshape(h, w, 4)[::-1, :, :3].astype(np.float16))
    bpy.data.images.remove(im)
    os.remove(e)
    subprocess.run(
        [ROOT + '/.venv/bin/python', ROOT + '/tools/camera.py', e[:-4] + '.npy', os.path.join(ROOT, path)]
        + [f'{k}={v}' for k, v in q.items()],
        check=True,
        env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'},
    )

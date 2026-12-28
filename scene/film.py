"""Final render. Each frame renders only three layers: sunlit, skylit, and air (amount of haze and smoke). Color, intensity and warmth are left to tools/grade.py, so relighting needs no re-render.
Usage tools/bl.sh scene/film.py tag start-end-step width samples [blur=0.5] [sun=azimuth,elevation|route] [skyaz=azimuth] [live=data/crowd.npz] [air=density multiplier,layer thickness] [cam=file.npz, default the 30 fps route] [ditch=0 use the old brick ditch] [height=portrait height] [hook=module] [hold=frame number, people freeze at that frame] [denoise=0]   saves out/TAG/frame.npz; rerun to resume after an interruption
"""

import bpy
import sys
import os
import math
import time
import glob
import subprocess
import numpy as np

sys.path.insert(0, 'scene')
import look
import wide
import live
from mathutils import Vector

R = look.ROOT
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:5.1f}s]', *a, flush=True)


def air(mul=1.0, hs=None):
    """How much haze only: red=dust, green=clear air, blue=cooking smoke. Color is computed in post from the angle away from the sun."""
    g = bpy.data.node_groups['尘霾']
    mx = [n for n in g.nodes if n.type == 'MIX' and n.data_type == 'RGBA'][0]
    mx.inputs[6].default_value = (1, 0, 0, 1)
    mx.inputs[7].default_value = (0, 1, 0, 1)
    if mul != 1.0 or hs:
        for n in g.nodes:
            if n.type != 'MATH':
                continue
            for i in n.inputs[:2]:
                if i.links:
                    continue
                v = i.default_value
                if abs(v - wide.K0) < 1e-7:
                    i.default_value = v * mul
                elif hs and abs(v + 1 / wide.HS) < 1e-7:
                    i.default_value = -1 / hs
                elif hs and abs(v - wide.HS) < 1e-4:
                    i.default_value = hs
    for m in bpy.data.materials:
        if m.name.startswith('炊烟'):
            for n in m.node_tree.nodes:
                if n.type == 'EMISSION':
                    n.inputs[0].default_value = (0, 0, 1, 1)


def groups():
    vl = bpy.context.view_layer
    sc = bpy.context.scene
    for n in ('sun', 'sky', 'air'):
        if n not in [g.name for g in vl.lightgroups]:
            vl.lightgroups.add(name=n)
    for o in bpy.data.objects:
        o.lightgroup = 'sun' if o.type == 'LIGHT' else 'air'
    sc.world.lightgroup = 'sky'
    sc.render.film_transparent = True
    vl.use_pass_z = True
    vl.cycles.denoising_store_passes = True
    sc.cycles.use_denoising = False


def sun(az, el):
    o = [o for o in bpy.data.objects if o.type == 'LIGHT'][0]
    A, L = math.radians(az), math.radians(el)
    o.rotation_euler = (
        Vector((math.cos(L) * math.sin(A), math.cos(L) * math.cos(A), math.sin(L))).to_track_quat('Z', 'Y').to_euler()
    )
    o.data.energy = 3.9 * math.pi / math.sin(math.radians(34))
    o.data.color = (1, 1, 1)


def cloud(az, el):
    """The sun moves, but ground cloud shadows shouldn't race across the city: shift the cloud layer into the new light path so the shadows stay where they were at 3:15."""
    o = bpy.data.objects.get('云影')
    if not o:
        return
    g = lambda a, e: 2600 / math.tan(math.radians(e)) * np.array([math.sin(math.radians(a)), math.cos(math.radians(a))])
    d = g(az, el) - g(246, 34)
    d = (float(d[0]), float(d[1]), 0.0)
    o.location = d if max(abs(a - b) for a, b in zip(d, o.location)) > 0.01 else o.location


SKYC = np.array([0.91, 1.0, 1.11])
SK0 = 'kloofendal_38d_partly_cloudy_puresky'


def world(name, az):
    """Which photo to use for the lighting sky and what azimuth to rotate it to. Returns the skylight color baked into the layers."""
    d = np.load(f'{R}/data/sky/{name}.npz')
    e0 = np.load(f'{R}/data/sky/{SK0}.npz')['E']
    t = SKYC / e0
    N = bpy.context.scene.world.node_tree.nodes
    en = [n for n in N if n.type == 'TEX_ENVIRONMENT'][0]
    mp = [n for n in N if n.type == 'MAPPING'][0]
    bg = [
        n
        for n in N
        if n.type == 'BACKGROUND' and n.inputs[0].links and n.inputs[0].links[0].from_node.type == 'VECT_MATH'
    ][0]
    tn = bg.inputs[0].links[0].from_node
    mn = [n for n in N if n.type == 'VECT_MATH' and n.operation == 'MINIMUM'][0]
    p = [q for q in (f'{R}/assets/ph/hdri/{name}.hdr', f'{R}/assets/ph/hdri_new/{name}.hdr') if os.path.exists(q)][0]
    im = bpy.data.images.load(p)
    im.colorspace_settings.name = 'Linear Rec.709'
    en.image = im
    mp.inputs['Rotation'].default_value = (0, 0, math.radians(az - float(d['az']) + 180))
    mn.inputs[1].default_value = (float(d['cap']) * 1.05,) * 3
    bg.inputs[1].default_value = float(d['k'])
    tn.inputs[1].default_value = [float(x) for x in t]
    return d['E'] * t


def comp(tmp, dn=True):
    sc = bpy.context.scene
    ng = bpy.data.node_groups.new('出', 'CompositorNodeTree')
    sc.compositing_node_group = ng
    sc.render.use_compositing = True
    sc.render.compositor_device = 'GPU'
    sc.render.compositor_denoise_device = 'GPU'
    sc.render.compositor_denoise_final_quality = 'HIGH'
    N = ng.nodes
    rl = N.new('CompositorNodeRLayers')
    S = {o.name: o for o in rl.outputs}
    log('passes', [k for k, o in S.items() if o.enabled])
    f = N.new('CompositorNodeOutputFile')
    f.directory = tmp
    f.file_name = 'f'
    f.format.media_type = 'MULTI_LAYER_IMAGE'
    f.format.file_format = 'OPEN_EXR_MULTILAYER'
    f.format.color_depth = '32'
    f.format.exr_codec = 'NONE'

    def out(n, s, ty='RGBA'):
        f.file_output_items.new(ty, n)
        ng.links.new(s, f.inputs[n])

    for k in ('sun', 'sky'):
        d = N.new('CompositorNodeDenoise')
        ng.links.new(S['Combined_' + k], d.inputs['Image'])
        ng.links.new(S['Denoising Albedo'], d.inputs['Albedo'])
        ng.links.new(S['Denoising Normal'], d.inputs['Normal'])
        out(k, d.outputs[0] if dn else S['Combined_' + k])
    out('air', S['Combined_air'])
    out('alpha', S['Alpha'], 'FLOAT')
    out('depth', S['Depth'], 'FLOAT')


def setup(W, H, S, blur):
    sc = bpy.context.scene
    r = sc.render
    r.engine = 'CYCLES'
    cy = sc.cycles
    p = bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type = 'METAL'
    p.get_devices()
    for d in p.devices:
        d.use = d.type == 'METAL'
    cy.device = 'GPU'
    cy.samples = S
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.max_bounces = 8
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 3
    cy.transmission_bounces = 6
    cy.transparent_max_bounces = 24
    cy.sample_clamp_indirect = 8
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.use_animated_seed = True
    r.resolution_x, r.resolution_y = W, H
    r.resolution_percentage = 100
    r.use_persistent_data = True
    r.fps = 30
    r.use_motion_blur = blur > 0
    r.motion_blur_shutter = blur or 0.5
    r.motion_blur_position = 'CENTER'


def keys(cam, P, U, F, lens=None):
    q0 = None
    cam.rotation_mode = 'QUATERNION'
    for f in range(max(0, min(F) - 2), min(len(P), max(F) + 3)):
        q = Vector(U[f]).to_track_quat('-Z', 'Y').to_matrix().to_quaternion()
        q = -q if q0 and q.dot(q0) < 0 else q
        q0 = q
        cam.location = P[f]
        cam.rotation_quaternion = q
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_quaternion', frame=f)
        if lens is not None:
            cam.data.lens = float(lens[f])
            cam.data.keyframe_insert('lens', frame=f)


if __name__ == '__main__':
    A = sys.argv[sys.argv.index('--') + 1 :]
    A = [a for a in A if a != '--']
    tag, rng, W, S = A[0], A[1], int(A[2]), int(A[3])
    K = dict(a.split('=') for a in A[4:])
    f0, f1, sp = (list(map(int, rng.split('-'))) + [1])[:3] if '-' in rng else (0, 0, 1)
    H = int(K.get('height', W * 9 // 16))
    hk = __import__(K['hook']) if 'hook' in K else None
    bpy.ops.wm.open_mainfile(filepath=wide.BL)
    log('opened')
    Z = np.load(R + '/' + K.get('cam', 'city/route.npz'))
    P, U = Z['p'], Z['u']
    L = Z['lens'] if 'lens' in Z else None
    F = [int(x) for x in rng.split(',') if x] if '-' not in rng else list(range(f0, min(f1, len(P)), sp))
    D = f'{R}/out/{tag}'
    os.makedirs(D, exist_ok=True)
    F = [f for f in F if not os.path.exists(f'{D}/{f:05d}.npz')]
    if not F:
        log('nothing left to do')
        sys.exit()
    m, h = (list(map(float, K['air'].split(','))) + [None])[:2] if 'air' in K else (1.0, None)
    air(m, h)
    day = (
        K.get('sun') == 'route'
    )  # The sun follows the schedule in the route; the sky photo keeps one orientation, skyaz, for the whole shot
    if day:
        sun(float(Z['az'][F[0]]), float(Z['el'][F[0]]))
    elif 'sun' in K:
        sun(*map(float, K['sun'].split(',')))
    else:
        sun(246, 34)
    az = float(K['skyaz']) if 'skyaz' in K else float(K['sun'].split(',')[0]) if 'sun' in K else 246.0
    baked = world(K.get('sky', SK0), az)
    if K.get('ditch', '1') == '1':
        import trench

        trench.apply()
    if K.get('core', '1') == '1':
        import sealwall

        sealwall.apply()
    if K.get('gates', '1') == '1':
        import gateway

        gateway.apply()
    if K.get('lettering', '1') == '1':
        import signs

        signs.apply()
    if hk:
        hk.apply(F)
    if K.get('cloud') == '0':
        '云影' in bpy.data.objects and bpy.data.objects.remove(bpy.data.objects['云影'])
    elif '云影' in bpy.data.objects:
        q = bpy.data.objects.new('云影_陪', bpy.data.objects['云影'].data)
        q.location = (0, 0, -90000.0)
        q.hide_render = False
        bpy.context.scene.collection.objects.link(q)
        [
            setattr(q, k, False)
            for k in ('visible_camera', 'visible_shadow', 'visible_diffuse', 'visible_glossy', 'visible_transmission')
        ]  # A mesh used by only one object gets baked into verts when the object moves, re-uploading the whole city at ten extra seconds per frame; with two users it doesn't
    crowd = live.static_people() if 'live' in K else None
    if K.get('cull', '1') == '1':
        wide.cull(P, U, np.array(F)[:: max(1, 12 // sp) if '-' in rng else 1])
    if crowd is not None:
        pl = dict(np.load(R + '/' + K['live'])) if K['live'].endswith('.npz') else live.straight(crowd, P, F)
        live.Live.STILL = 'hold' in K
        live.Live.LOD = () if K.get('fine') == '0' else live.Live.LOD
        lv = live.Live(
            pl,
            [int(K['hold'])] * 2 if 'hold' in K else F,
            *(((Q := np.load(R + '/city/route.npz'))['p'], Q['u'], Q['lens']) if 'hold' in K else (P, U, L)),
            W,
        )
        log('people in the base file', len(crowd))
    else:
        lv = None
    groups()
    cam = look.camera((0, 0, 10), (0, 10, 10), 24)
    cam.data.clip_end = 160000
    keys(cam, P, U, F, L)
    cam.data.clip_start = max(0.05, min(P[f][2] for f in F) * 0.02)
    setup(W, H, S, float(K.get('blur', 0.5)))
    tmp = f'{D}/tmp'
    os.makedirs(tmp, exist_ok=True)
    comp(tmp, K.get('denoise', '1') == '1')
    import OpenImageIO as oiio

    sc = bpy.context.scene
    for f in F:
        [os.remove(x) for x in glob.glob(tmp + '/*')]
        sc.frame_set(f)
        [g(float(Z['az'][f]), float(Z['el'][f])) for g in (sun, cloud)] if day else 0
        nl = (lv.place(int(K.get('hold', f))) if 'hold' not in K or f == F[0] else 0) if lv else 0
        hk and hk.frame(f)
        lk = look._gpu()
        t = time.time()
        try:
            bpy.ops.render.render(write_still=False)
        finally:
            if lk:
                os.remove(lk + '/pid')
                os.rmdir(lk)
        t1 = time.time()
        e = glob.glob(tmp + '/*.exr')[0]
        b = oiio.ImageInput.open(e)
        ch = []
        i = 0
        o = {}
        while b.seek_subimage(i, 0):
            s = b.spec()
            a = b.read_image(i, 0, 0, s.nchannels, oiio.FLOAT)
            [o.__setitem__(n, a[..., j]) for j, n in enumerate(s.channelnames)]
            i += 1
        b.close()
        g = lambda k: np.stack([o[f'{k}.{c}'] for c in 'RGB'], -1)
        one = lambda k: next(v for n, v in o.items() if n.startswith(k))
        ch = [g('sun'), g('sky'), g('air'), one('alpha')[..., None], np.minimum(one('depth'), 6e4)[..., None]]
        x = np.concatenate(ch, -1).astype('f4')
        if 1550 <= f < 3285:
            x[..., 10] = ((x[..., 10].astype('f2').view('u2') + 4) & 0xFFF8).view(
                'f2'
            )  # For daytime sections without fog, store depth with three fewer bits (0.4% error), saving 1 MB per frame; average difference after grading 0.1 levels. Not for the morning fog section (0.5 levels)
        sp_ = oiio.ImageSpec(x.shape[1], x.shape[0], 11, oiio.HALF)
        sp_.channelnames = tuple(f'{k}.{c}' for k in ('sun', 'sky', 'air') for c in 'RGB') + ('alpha.A', 'depth.V')
        sp_.attribute('compression', 'dwaa:90')
        w = oiio.ImageOutput.create('x.exr')
        w.open(f'{D}/{f:05d}.exr', sp_)
        w.write_image(x)
        w.close()  # Lossy compression, just over 3 MB per frame; compared with level 45, the average difference after grading is within 0.3 grey levels, an order of magnitude below the added grain
        np.savez(
            f'{D}/{f:05d}.part.npz',
            p=P[f],
            u=U[f],
            baked=baked,
            lens=np.float32(L[f] if L is not None else 24.0),
            **(dict(az=Z['az'][f], el=Z['el'][f]) if day else {}),
        )
        os.rename(f'{D}/{f:05d}.part.npz', f'{D}/{f:05d}.npz')
        log(f'frame{f} render {t1-t:.1f}s save {time.time()-t1:.1f}s people {nl}', list(o) if f == F[0] else '')

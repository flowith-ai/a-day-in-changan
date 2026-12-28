"""Walk into Chang'an: stand at one spot and shoot a panorama in every direction (equirectangular), saved with depth. People are frozen at the moment for that area, and so is the light.
Each point has its own time (when people freeze, where the sun is); points with the same sky and similar distances are rendered together, opening the base file only once.
Usage: tools/bl.sh scene/panorama.py walk/points.json area[,area]|all width samples [only=point,point] [first=point,…]    saves out/walk/point.exr＋npz; rerun to resume after an interruption
"""

import bpy
import sys
import os
import re
import json
import math
import time
import glob
import numpy as np

sys.path.insert(0, 'scene')
import look
import wide
import live
import film
from mathutils import Vector, Matrix

R = look.ROOT
T0 = time.time()
log = lambda *a: print(f'[{time.time()-T0:5.1f}s]', *a, flush=True)
A = sys.argv[sys.argv.index('--') + 1 :]
A = [a for a in A if a != '--']
J = json.load(open(A[0]))
Q = A[1].split(',')
W, S = int(A[2]), int(A[3])
K = dict(a.split('=') for a in A[4:])
OUT = R + '/' + K.get('out', 'out/walk')
os.makedirs(OUT, exist_ok=True)
TMP = OUT + f'/tmp{os.getpid()}'
os.makedirs(TMP, exist_ok=True)
SEG = lambda f: (
    ('ga', 94.0, 'qwantani_sunrise_puresky')
    if f < 600
    else ('gb', 246.0, film.SK0) if f < 3560 else ('gc', 266.0, 'kloppenheim_06_puresky')
)
Z = np.load(R + '/city/route.npz')
PL = dict(np.load(R + '/data/crowd.npz'))


class Round(live.Live):
    """Visible in all directions: the level of detail for people is chosen by distance to the nearest viewpoint, not filtered by facing."""

    STILL = True
    N = {}
    O = np.zeros(2)

    def at(s, f):
        A = s.p
        on = np.flatnonzero((A['f0'] <= f) & (A['f1'] > f))
        X = A['X'][A['o'][on] + f - A['f0'][on]]
        d = np.min([np.linalg.norm(X[:, :3] + [0, 0, 0.9] - p, axis=1) for p in s.N[f]], 0)
        k = d < s.far
        v = np.zeros(3)
        for i, x, q in zip(on[k], X[k], d[k]):
            n = str(A['kind'][i])
            D = s.kind(n)
            ph = int((f + A['ph'][i]) % D['N'])
            ph -= ph % s.step(D['N'], q)
            c, z = math.cos(x[3]), math.sin(x[3])
            g = A['sc'][i]
            M = np.array(
                [
                    [c * g, -z * g, 0, float(x[0]) - s.O[0]],
                    [z * g, c * g, 0, float(x[1]) - s.O[1]],
                    [0, 0, g, x[2]],
                    [0, 0, 0, 1.0],
                ]
            )
            yield n, ph, M, q < (s.FUR if D['FV'] is not None else s.HAIR), A['col'][i], q, v, (
                sum(q >= y for y in s.LOD) if n[0] in 'PA' else 0
            )


class Origin:
    """Shift the whole city so that the streets with viewpoints sit near the origin. Five kilometres out, coordinates are only good to half a millimetre, shadow rays have to step more than a centimetre away from triangle edges, and thin white lines show up on the clothes of anyone standing close.
    Only x and y move, not height (haze depends on height alone). The chimney smoke is the one material that uses world position, so it gets the offset added back. People are shifted in Round.at. Do this once per batch: every move costs the renderer about 20 GB.
    """

    def __init__(s, skip, P):
        P = np.array([p for p in P if p[2] < 14]).reshape(-1, 3)
        s.o = np.round((P.min(0) + P.max(0))[:2] / 2) if len(P) else np.zeros(2)
        Round.O = s.o
        d = Vector((*s.o, 0))
        s.c = bpy.data.objects.get('云影')
        s.b = s.c and s.c.location.copy()
        n = 0
        ins = {
            o.name
            for q in bpy.data.objects
            if q.instance_type == 'COLLECTION' and q.instance_collection
            for o in q.instance_collection.all_objects
        }
        T = [
            o
            for o in bpy.context.scene.collection.all_objects
            if o.parent is None and o.name not in skip and o.type not in ('CAMERA', 'LIGHT')
        ]
        bad = [o.name for o in T if o.name in ins]
        assert not bad, bad[:9]
        for o in T:
            o.location = o.location - d
        for m in bpy.data.materials:
            for l in list(m.node_tree.links if m.node_tree else ()):
                if l.from_node.bl_idname == 'ShaderNodeNewGeometry' and l.from_socket.name == 'Position':
                    a = m.node_tree.nodes.new('ShaderNodeVectorMath')
                    a.operation = 'ADD'
                    t = l.to_socket
                    m.node_tree.links.new(l.from_socket, a.inputs[0])
                    m.node_tree.links.new(a.outputs[0], t)
                    a.inputs[1].default_value = d
                    n += 1
        log('origin', s.o, 'moved', len(T), 'materials offset', n)

    def cloud(s, T):
        s.c.location = s.b
        film.cloud(float(Z['az'][T]), float(Z['el'][T]))
        s.b = s.c.location.copy()
        s.c.location = s.b - Vector((*s.o, 0))


def cull(N, far):
    """Drop houses and trees far from every viewpoint; keep all directions."""
    if not far:
        return
    wide.cull.__globals__  # borrow its approach
    P = np.array(N)[:, :2]
    U = np.zeros((1, 3))
    U[0, 2] = -1.0
    keep = lambda q: np.min([np.hypot(q[:, 0] - a[0], q[:, 1] - a[1]) for a in P], 0) < far
    src = __import__('inspect').getsource(wide.cull)
    i = src.index('    def keep(q):')
    j = src.index('    for o in list(bpy.data.objects):')
    ns = dict(wide.__dict__, keep=keep, tot=[0, 0])
    exec('def cull_():\n' + src[j:], ns)
    ns['cull_']()


def furrow(per=1.3, px=2 / 2048, lo=0.17, hi=0.40):
    """Furrows repeat every 1.3 m. From high above, one furrow is only a pixel or two wide and beats against the pixel grid, turning whole fields into zebra stripes. So measure how fine the furrows are at each point of the image, and fade them to their average colour where they can no longer be told apart."""
    for k in ('农田', '园圃'):
        m = bpy.data.materials.get(k)
        if not m:
            continue
        t = m.node_tree
        N = t.nodes
        si = next(n for n in N if n.bl_idname == 'ShaderNodeMath' and n.operation == 'SINE')
        turn = (
            si.inputs[0]
            .links[0]
            .from_node.inputs[0]
            .links[0]
            .from_node.inputs[0]
            .links[0]
            .from_node.inputs[1]
            .links[0]
            .from_socket
        )

        def M(op, a, b=None):
            q = N.new('ShaderNodeMath')
            q.operation = op
            for i, v in enumerate((a, b)):
                v is not None and (
                    t.links.new(v, q.inputs[i]) if hasattr(v, 'node') else setattr(q.inputs[i], 'default_value', v)
                )
            return q.outputs[0]

        g = N.new('ShaderNodeNewGeometry')
        x = N.new('ShaderNodeSeparateXYZ')
        t.links.new(g.outputs['Incoming'], x.inputs[0])
        d = N.new('ShaderNodeCameraData').outputs['View Distance']
        X, Y, Z_ = x.outputs
        h = M('MAXIMUM', M('ADD', M('MULTIPLY', X, X), M('MULTIPLY', Y, Y)), 1e-6)
        up = M('MAXIMUM', M('ABSOLUTE', Z_), 1e-3)
        a = M(
            'ADD',
            M('MULTIPLY', M('MULTIPLY', X, X), turn),
            M('MULTIPLY', M('MULTIPLY', Y, Y), M('SUBTRACT', 1.0, turn)),
        )
        a = M('DIVIDE', a, h)
        w = M('SQRT', M('ADD', M('SUBTRACT', 1.0, a), M('DIVIDE', a, M('MULTIPLY', up, up))))
        f = M('MULTIPLY', M('MULTIPLY', d, px / per), w)  # squashed along the line of sight, not across it
        r = N.new('ShaderNodeMapRange')
        r.interpolation_type = 'SMOOTHSTEP'
        t.links.new(f, r.inputs[0])
        r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = (
            lo,
            hi,
            1.0,
            0.0,
        )
        L = [l.to_socket for l in si.outputs[0].links]
        o = M('MULTIPLY', si.outputs[0], r.outputs[0])
        [t.links.new(o, q) for q in L]


def FULL(
    top=36,
):  # the renderer keeps ten-odd GB more after every picture: past this line, quit and let the caller start again where it stopped
    q = (
        __import__("subprocess").run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True).stdout
        if sys.platform == 'darwin'
        else ''
    )
    m = re.search(r'phys_footprint: ([\d.]+) GB', q)
    return bool(m) and float(m[1]) >= top


def main():
    G = {}
    done = lambda i: os.path.exists(f'{OUT}/{i}.npz')
    pri = {k: n for n, k in enumerate(('s00,y1,y2,y3,' + K.get('first', '')).split(','))}
    pri.update(s00=0, y3=0.5)
    for q in (J['areas'] if Q == ['all'] else Q):
        r = J['areas'][q]
        for i, p in r['points'].items():
            if 'only' in K and i not in K['only'].split(','):
                continue
            T = int(p[3] if len(p) > 3 else r['moment'])
            g = G.setdefault((SEG(T), r.get('far', 0)), dict(all=[], todo=[]))
            g['all'].append((i, p[:3], T))
            done(i) or g['todo'].append((i, p[:3], T))
    G = {k: g for k, g in G.items() if g['todo']}
    if not G:
        log('nothing left to do')
        return
    for ((tag, az, sk), far), g in sorted(G.items(), key=lambda x: min(pri.get(i, 999) for i, _, _ in x[1]['todo'])):
        todo = sorted(g['todo'], key=lambda x: (pri.get(x[0], 999), x[2], x[0]))
        Ts = sorted({t for _, _, t in g['all']})
        T0_ = todo[0][2]
        log(tag, far, len(todo), 'viewpoints', len(Ts), 'moments')
        bpy.ops.wm.open_mainfile(filepath=wide.BL)
        film.air(1.0, None)
        film.sun(float(Z['az'][T0_]), float(Z['el'][T0_]))
        baked = film.world(sk, az)
        for m in ('trench', 'sealwall', 'gateway', 'signs', 'patch', 'eaves'):
            __import__(m).apply(*([[T0_]] if m == 'patch' else []))
        furrow()
        for o in bpy.data.objects:
            if o.name.startswith('C_banner_03') and math.dist(o.location[:2], (-3032.3, 4779.4)) < 0.2:
                o['zi'] = 35.0
                __import__('banner').sew(o)
                log(
                    'blank banner', o.name
                )  # this cloth gets no lettering; the web page draws it: default "氈帳", visitors can put in their own shop name
        if tag != 'gb':
            '云影' in bpy.data.objects and bpy.data.objects.remove(bpy.data.objects['云影'])
        elif '云影' in bpy.data.objects:
            c = bpy.data.objects.new('云影_陪', bpy.data.objects['云影'].data)
            c.location = (0, 0, -90000.0)
            bpy.context.scene.collection.objects.link(c)
            [
                setattr(c, k, False)
                for k in (
                    'visible_camera',
                    'visible_shadow',
                    'visible_diffuse',
                    'visible_glossy',
                    'visible_transmission',
                )
            ]
        if tag == 'gb' and not os.path.exists(R + '/walk/page/cloth.json'):
            sys.path.insert(0, 'walk')
            __import__('cloth').dump()
        crowd = live.static_people()
        cull([p for _, p, _ in g['all']], far)
        Round.N = {t: [np.array(p, float) for _, p, u in g['all'] if u == t] for t in Ts}
        lv = Round(PL, Ts, Z['p'], Z['u'], Z['lens'], 1920)
        film.groups()
        cam = look.camera((0, 0, 10), (0, 10, 10), 24)
        c = cam.data
        c.type = 'PANO'
        c.panorama_type = 'EQUIRECTANGULAR'
        c.clip_end = 160000
        cam.rotation_mode = 'XYZ'
        cam.rotation_euler = (math.pi / 2, 0, 0)
        bpy.context.scene.frame_set(1)
        film.setup(W, W // 2, S, 0.0)
        bpy.context.scene.render.use_persistent_data = False
        bpy.context.scene.cycles.use_animated_seed = False
        bpy.data.node_groups.get('出') and bpy.data.node_groups.remove(bpy.data.node_groups['出'])
        film.comp(TMP)
        now = None
        import OpenImageIO as oiio

        og = Origin({o.name for v in [*lv.pool.values(), *lv.hair.values()] for o in v}, [p for _, p, _ in g['all']])
        for i, p, T in todo:
            if done(i):
                continue
            if T != now:
                film.sun(float(Z['az'][T]), float(Z['el'][T]))
                tag == 'gb' and og.cloud(T)
                n = lv.place(T)
                now = T
                log('moment', T, 'people and animals', n)
            [os.remove(x) for x in glob.glob(TMP + '/*')]
            cam.location = (p[0] - og.o[0], p[1] - og.o[1], p[2])
            c.clip_start = max(0.05, min(1.0, p[2] * 0.01))
            t = time.time()
            lk = look._gpu()
            try:
                bpy.ops.render.render(write_still=False)
            finally:
                if lk:
                    os.remove(lk + '/pid')
                    os.rmdir(lk)
            t1 = time.time()
            b = oiio.ImageInput.open(glob.glob(TMP + '/*.exr')[0])
            o = {}
            k = 0
            while b.seek_subimage(k, 0):
                s = b.spec()
                a = b.read_image(k, 0, 0, s.nchannels, oiio.FLOAT)
                [o.__setitem__(m, a[..., j]) for j, m in enumerate(s.channelnames)]
                k += 1
            b.close()
            ch = lambda k: np.stack([o[f'{k}.{x}'] for x in 'RGB'], -1)
            one = lambda k: next(v for m, v in o.items() if m.startswith(k))
            x = np.concatenate([ch('sun'), ch('sky'), ch('air'), one('alpha')[..., None]], -1).astype('f4')
            sp = oiio.ImageSpec(x.shape[1], x.shape[0], 10, oiio.HALF)
            sp.channelnames = tuple(f'{k}.{c}' for k in ('sun', 'sky', 'air') for c in 'RGB') + ('alpha.A',)
            sp.attribute('compression', 'dwaa:60')
            e = f'{OUT}/{i}'
            w = oiio.ImageOutput.create('x.exr')
            w.open(e + '.exr', sp)
            w.write_image(x)
            w.close()
            np.save(e + '.depth.npy', np.minimum(one('depth'), 6e4).astype('f4'))
            np.savez(e + '.part.npz', p=np.array(p, float), baked=baked, az=Z['az'][T], el=Z['el'][T], T=T)
            os.rename(e + '.part.npz', e + '.npz')
            o = x = a = None
            log(
                i, f'render {t1-t:.0f}s save {time.time()-t1:.0f}s'
            )  # drop the last image, or two or three of them fill the memory
            if FULL():
                log('memory line reached, quit and restart')
                return


main()
__import__('shutil').rmtree(TMP, ignore_errors=True)

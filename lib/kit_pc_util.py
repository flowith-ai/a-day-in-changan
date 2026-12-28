"""Small utilities shared by the plant and cloth kits: building meshes directly in numpy, reading textures, wiring node trees. Used only by kit_plants.py / kit_cloth.py."""

import bpy
import math
import os
import numpy as np

np.seterr(all='ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, 'assets/ph/tex')
MOD = os.path.join(ROOT, 'assets/ph/models')


# ---------- Math ----------
def nrm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def axis_rot(k, a):
    k = nrm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def euler(M):
    """Rotation matrices (N,3,3) -> XYZ Euler angles, matching Blender"""
    M = np.asarray(M)
    sy = np.hypot(M[..., 0, 0], M[..., 1, 0])
    return np.stack(
        [np.arctan2(M[..., 2, 1], M[..., 2, 2]), np.arctan2(-M[..., 2, 0], sy), np.arctan2(M[..., 1, 0], M[..., 0, 0])],
        -1,
    )


class Noise:
    """Smooth random field (random Fourier features), input of any dimension, output about -1..1"""

    def __init__(s, rng, dim, freq, n=24):
        s.k = rng.normal(size=(n, dim)) * freq * 2.2
        s.p = rng.uniform(0, 2 * math.pi, n)
        s.n = n

    def __call__(s, x):
        return np.cos(np.asarray(x, float) @ s.k.T + s.p).sum(-1) * math.sqrt(2 / s.n) * 0.7


# ---------- Mesh ----------
class Geo:
    """Geometry accumulator: vertices, faces (mixed tris and quads), UVs, per-point attributes, material indices; builds the mesh once at the end"""

    def __init__(s):
        s.V = []
        s.F3 = []
        s.F4 = []
        s.m3 = []
        s.m4 = []
        s.uv = []
        s.uv2 = []
        s.at = {}
        s.n = 0
        s.tag = []

    def add(s, V, F, uv=None, uv2=None, mat=0, **at):
        V = np.asarray(V, float).reshape(-1, 3)
        k = len(V)
        s.V.append(V)
        for f in (F if isinstance(F, (list, tuple)) else [F]):
            f = np.asarray(f, int)
            if not len(f):
                continue
            m = np.full(len(f), mat, int) if np.isscalar(mat) else np.asarray(mat)
            if f.shape[1] == 3:
                s.F3.append(f + s.n)
                s.m3.append(m)
            else:
                s.F4.append(f + s.n)
                s.m4.append(m)
        s.uv.append(np.zeros((k, 2)) if uv is None else np.asarray(uv, float))
        s.uv2.append(s.uv[-1] if uv2 is None else np.asarray(uv2, float))
        for a in set(list(at) + list(s.at)):
            L = s.at.setdefault(a, [np.zeros(s.n)] if s.n else [])
            v = at.get(a, 0.0)
            L.append(np.broadcast_to(np.asarray(v, float), (k,)).copy())
        s.n += k

    def merge(s, g, M=None, t=(0, 0, 0), scale=1.0, **over):
        """Transform another Geo and merge it in"""
        V = np.concatenate(g.V) * scale
        V = V @ (np.eye(3) if M is None else M).T + np.asarray(t)
        at = {a: np.concatenate(L) for a, L in g.at.items()}
        at.update(over)
        k = s.n
        s.V.append(V)
        s.uv.append(np.concatenate(g.uv))
        s.uv2.append(np.concatenate(g.uv2))
        for f, m in zip(g.F3, g.m3):
            s.F3.append(f + k)
            s.m3.append(m)
        for f, m in zip(g.F4, g.m4):
            s.F4.append(f + k)
            s.m4.append(m)
        for a in set(list(at) + list(s.at)):
            L = s.at.setdefault(a, [np.zeros(k)] if k else [])
            L.append(np.broadcast_to(np.asarray(at.get(a, 0.0), float), (len(V),)).copy())
        s.n += len(V)

    def tris(s):
        return sum(map(len, s.F3)) + 2 * sum(map(len, s.F4))

    def mesh(s, name, mats=(), smooth=True, uv2=False):
        me = bpy.data.meshes.new(name)
        V = np.concatenate(s.V)
        f3 = np.concatenate(s.F3) if s.F3 else np.zeros((0, 3), int)
        f4 = np.concatenate(s.F4) if s.F4 else np.zeros((0, 4), int)
        lo = np.concatenate([f3.ravel(), f4.ravel()]).astype(np.int32)
        st = np.concatenate([np.arange(len(f3)) * 3, len(f3) * 3 + np.arange(len(f4)) * 4]).astype(np.int32)
        me.vertices.add(len(V))
        me.vertices.foreach_set('co', V.astype(np.float32).ravel())
        me.loops.add(len(lo))
        me.loops.foreach_set('vertex_index', lo)
        me.polygons.add(len(st))
        me.polygons.foreach_set('loop_start', st)
        mi = np.concatenate((s.m3 if s.F3 else []) + (s.m4 if s.F4 else [])).astype(np.int32)
        me.polygons.foreach_set('material_index', mi)
        me.polygons.foreach_set('use_smooth', np.full(len(st), smooth))
        for nm, U in (('UVMap', s.uv),) + ((('UV2', s.uv2),) if uv2 else ()):
            l = me.uv_layers.new(name=nm)
            l.data.foreach_set('uv', np.concatenate(U)[lo].astype(np.float32).ravel())
        for a, L in s.at.items():
            d = me.attributes.new(a, 'FLOAT', 'POINT')
            d.data.foreach_set('value', np.concatenate(L).astype(np.float32))
        me.update(calc_edges=True)
        for m in mats:
            me.materials.append(m)
        return me


def obj(name, me, col, loc=(0, 0, 0)):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    col.objects.link(o)
    return o


def coll(name, scene=True):
    c = bpy.data.collections.new(name)
    if scene:
        bpy.context.scene.collection.children.link(c)
    return c


def grid_faces(nu, nv, wrap=False):
    """nu rows by nv columns of points -> quads; with wrap the columns close up"""
    i = np.arange(nu - 1)[:, None]
    j = np.arange(nv if wrap else nv - 1)[None]
    k = (j + 1) % nv if wrap else j + 1
    return np.stack([i * nv + j, i * nv + k, (i + 1) * nv + k, (i + 1) * nv + j], -1).reshape(-1, 4)


def frames(P):
    """Parallel transport frames along a polyline: returns tangent T, normal A, binormal B"""
    T = np.gradient(P, axis=0)
    T = nrm(T)
    a = np.array([1.0, 0, 0]) if abs(T[0, 0]) < 0.8 else np.array([0, 1.0, 0])
    a = nrm(a - T[0] * (a @ T[0]))
    A = [a]
    for i in range(1, len(P)):
        a = A[-1] - T[i] * (A[-1] @ T[i])
        A.append(nrm(a))
    A = np.array(A)
    return T, A, np.cross(T, A)


def tube(g, P, R, K=6, uvs=(1, 1), mat=0, cap=False, **at):
    """Plain thin tube (stems, ropes, pole blanks)"""
    P = np.asarray(P, float)
    R = np.broadcast_to(np.asarray(R, float), (len(P),))
    T, A, B = frames(P)
    th = np.linspace(0, 2 * math.pi, K + 1)
    c, s = np.cos(th), np.sin(th)
    V = P[:, None] + R[:, None, None] * (A[:, None] * c[None, :, None] + B[:, None] * s[None, :, None])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    uv = np.stack(np.broadcast_arrays(np.linspace(0, uvs[0], K + 1)[None], (L * uvs[1])[:, None]), -1).reshape(-1, 2)
    at = {k: (np.repeat(np.asarray(v, float), K + 1) if np.ndim(v) else v) for k, v in at.items()}
    g.add(V.reshape(-1, 3), grid_faces(len(P), K + 1), uv=uv, mat=mat, **at)
    if cap:
        for e, f in ((0, 1), (-1, -1)):
            g.add(
                np.concatenate([V[e, :-1], P[e][None]]),
                np.array([[K, (i + 1) % K if f > 0 else i, i if f > 0 else (i + 1) % K] for i in range(K)]),
                uv=np.concatenate([np.stack([c[:-1], s[:-1]], -1) * 0.5 + 0.5, [[0.5, 0.5]]]),
                mat=mat,
                **{k: (float(np.asarray(v).ravel()[e])) for k, v in at.items()},
            )


def smooth_path(P, n):
    """Refine a polyline with Catmull-Rom to n equally spaced points"""
    P = np.asarray(P, float)
    Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    t = np.linspace(0, len(P) - 1 - 1e-9, max(n * 4, len(P) * 6))
    i = t.astype(int)
    f = (t - i)[:, None]
    a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    X = 0.5 * ((2 * b) + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    s = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, X[:, k]) for k in range(3)], -1)


# ---------- Textures ----------
def img(path, data=False):
    p = path if path.startswith('/') else os.path.join(ROOT, path)
    i = bpy.data.images.load(p, check_existing=True)
    if data:
        i.colorspace_settings.name = 'Non-Color'
    return i


def ph(id, k):
    for e in ('jpg', 'png'):
        p = f'{TEX}/{id}/{id}_{k}_2k.{e}'
        if os.path.exists(p):
            return p
    raise FileNotFoundError(id + ' ' + k)


def pixels(path):
    i = img(path, True)
    w, h = i.size
    a = np.empty(w * h * 4, np.float32)
    i.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[..., 0].astype(float)


def blur_wrap(a, r):
    """Gaussian blur with periodic boundaries (frequency domain)"""
    h, w = a.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (math.pi * r) ** 2 * (fx**2 + fy**2)), a.shape)


def sample(a, u, v):
    h, w = a.shape
    x = np.mod(u, 1) * w - 0.5
    y = np.mod(v, 1) * h - 0.5
    i = np.floor(x).astype(int)
    j = np.floor(y).astype(int)
    f, g = x - i, y - j
    return (a[j % h, i % w] * (1 - f) + a[j % h, (i + 1) % w] * f) * (1 - g) + (
        a[(j + 1) % h, i % w] * (1 - f) + a[(j + 1) % h, (i + 1) % w] * f
    ) * g


def save_img(name, arr, path, data=False):
    """Save numpy (h,w,3|4, sRGB or data 0..1, row 0 at the bottom) as an image and load it"""
    h, w = arr.shape[:2]
    p = os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    im = bpy.data.images.new(name, w, h, alpha=arr.shape[2] == 4)
    im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'
    a = np.ones((h, w, 4), np.float32)
    a[..., : arr.shape[2]] = np.clip(arr, 0, 1)
    im.pixels.foreach_set(a.ravel())
    im.filepath_raw = p
    im.file_format = 'PNG' if p.endswith('png') else 'JPEG'
    im.save()
    bpy.data.images.remove(im)
    return img(p, data)


# ---------- Nodes ----------
class NT:
    """Shorthand for writing node graphs: n('type', attr=value, i={socket:value or output socket}) returns the node; takes the first output by default"""

    def __init__(s, tree):
        s.t = tree

    def __call__(s, typ, i=None, **kw):
        n = s.t.nodes.new(typ)
        for k, v in kw.items():
            setattr(n, k, v)
        for k, v in (i or {}).items():
            s.put(n.inputs[k], v)
        return n

    def put(s, sock, v):
        if isinstance(v, bpy.types.Node):
            v = next(o for o in v.outputs if o.enabled)
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        elif v is not None:
            if hasattr(sock.default_value, '__len__') and not isinstance(v, str):
                v = tuple(v)
                v = v + (1.0,) if len(v) == 3 and len(sock.default_value) == 4 else v
            sock.default_value = v

    def m(s, op, a, b=None, c=None, clamp=False):
        n = s('ShaderNodeMath', operation=op, use_clamp=clamp)
        s.put(n.inputs[0], a)
        if b is not None:
            s.put(n.inputs[1], b)
        if c is not None:
            s.put(n.inputs[2], c)
        return n.outputs[0]

    def mix(s, f, a, b, mode='MIX'):
        n = s('ShaderNodeMix', data_type='RGBA', blend_type=mode)
        s.put(n.inputs['Factor'], f)
        s.put([k for k in n.inputs if k.name == 'A' and k.type == 'RGBA'][0], a)
        s.put([k for k in n.inputs if k.name == 'B' and k.type == 'RGBA'][0], b)
        return [o for o in n.outputs if o.type == 'RGBA'][0]

    def ramp(s, f, lo, hi, a=0.0, b=1.0, smooth=True):
        n = s(
            'ShaderNodeMapRange',
            interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR',
            i={0: f, 1: lo, 2: hi, 3: a, 4: b},
        )
        return n.outputs[0]

    def attr(s, name, typ='GEOMETRY', out='Fac'):
        n = s('ShaderNodeAttribute', attribute_name=name, attribute_type=typ)
        return n.outputs[out]

    def noise(s, scale, detail=4, rough=0.55, vec=None, out=0, dist=0.0):
        n = s('ShaderNodeTexNoise', i={'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist})
        if vec is not None:
            s.put(n.inputs['Vector'], vec)
        return n.outputs[out]

    def tex(s, path, vec=None, data=False):
        n = s('ShaderNodeTexImage')
        n.image = img(path, data)
        if vec is not None:
            s.put(n.inputs['Vector'], vec)
        return n.outputs[0]

    def hsv(s, col, h=0.5, sat=1.0, v=1.0):
        return s('ShaderNodeHueSaturation', i={'Hue': h, 'Saturation': sat, 'Value': v, 'Color': col}).outputs[0]


def material(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    m.node_tree.nodes.clear()
    n = NT(m.node_tree)
    return m, n


def finish(n, shader, disp=None):
    o = n('ShaderNodeOutputMaterial')
    n.put(o.inputs['Surface'], shader)
    if disp is not None:
        n.put(o.inputs['Displacement'], disp)


def save_kit(name):
    """Save as kit/name.blend with relative texture paths"""
    p = os.path.join(ROOT, 'kit', name + '.blend')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    bpy.ops.outliner.orphans_purge(do_recursive=True) if False else None
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(compress=True)
    print('saved', p, round(os.path.getsize(p) / 1e6, 1), 'MB', flush=True)

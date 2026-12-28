"""Parts library of trees, grass and fallen leaves -> kit/plants.blend. Without arguments, rebuilds everything; with collection name prefixes, builds only those (for debugging, not saved).
Trees: space colonization grows the skeleton -> pipe model sets the thickness -> true displacement from scanned bark -> instanced leafy twigs with real-geometry leaflets.
"""

import bpy
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit_pc_util import *

pi = math.pi

# ==================== Skeleton ====================
SPEC = dict(
    huai=dict(
        bark='bark_brown_02', tile=1.35, amp=0.017, tone=(0.355, 0.332, 0.298), sat=0.27, young=(0.10, 0.115, 0.045)
    ),
    yu=dict(bark='bark_willow_02', tile=1.9, amp=0.020, tone=(0.285, 0.265, 0.24), sat=0.2, young=(0.17, 0.135, 0.095)),
    liu=dict(bark='tree_bark_03', tile=1.1, amp=0.020, tone=(0.30, 0.265, 0.21), sat=0.35, young=(0.23, 0.20, 0.07)),
)


def grow(
    seed,
    H=9.5,
    crown=8.2,
    fork=2.9,
    dbh=0.46,
    lean=0.10,
    nscaf=4,
    nlobe=20,
    step=0.125,
    di=1.4,
    dk=0.25,
    natt=9000,
    up=0.10,
    flat=0.0,
    low=1.12,
    elev=(48, 68),
    gap=0.55,
):
    """Returns points P, parents Par, radii R. lobes are the clumps of the crown; gaps between clumps let the light through."""
    rng = np.random.default_rng(seed)
    P = [np.array([0, 0, -0.12])]
    Par = [-1]
    la = rng.uniform(0, 2 * pi)
    ld = np.array([math.cos(la), math.sin(la), 0.0])
    wob = Noise(rng, 1, 0.55, 8)
    wob2 = Noise(rng, 1, 0.55, 8)

    def add(p, par):
        P.append(np.asarray(p, float))
        Par.append(par)
        return len(P) - 1

    cur = 0
    z = -0.12
    while z < fork:
        z += 0.12
        k = max(z, 0) / fork
        cur = add(
            ld * lean * fork * k**1.4
            + np.array([wob([[z]])[0], wob2([[z]])[0], 0]) * 0.10 * sstep(0, 0.8, z)
            + np.array([0, 0, z]),
            cur,
        )
    top = P[cur]
    cz = fork + (H - fork) * 0.50
    az0 = rng.uniform(0, 2 * pi)
    ends = []
    # Main limbs: staggered angles, varied thickness, starting points offset
    for i in range(nscaf):
        az = az0 + 2 * pi * i / nscaf + rng.normal(0, 0.28)
        el = math.radians(rng.uniform(*elev))
        L = (H - fork) * rng.uniform(0.42, 0.66)
        if i == nscaf - 1:
            el = math.radians(rng.uniform(74, 84))
            L = (H - fork) * 0.70
        st = max(0, cur - int(rng.integers(0, 6)))
        d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        q = st
        p = P[st].copy()
        n = int(L / step)
        bend = nrm(rng.normal(size=3))
        for j in range(n):
            d = nrm(d + rng.normal(0, 0.085, 3) + bend * 0.05 * math.sin(j * 0.55 + i) + np.array([0, 0, 0.012]))
            p = p + d * step
            q = add(p, q)
        ends.append(p)
    # Leaf clumps: distributed over the crown surface, varied in size
    lob = []
    R = crown / 2
    c0 = np.array([top[0], top[1], cz])
    for i in range(nlobe):
        for _ in range(60):
            a = rng.uniform(0, 2 * pi)
            s = rng.uniform(-0.92, 1.0)
            rr = math.sqrt(max(1 - s * s, 0.03))
            r0 = R * rng.uniform(0.52, 0.80)
            c = c0 + np.array([math.cos(a) * rr * r0, math.sin(a) * rr * r0, s * (H - cz) * (0.80 if s > 0 else 0.92)])
            rad = R * rng.uniform(0.23, 0.40)
            if all(np.linalg.norm((c - q[0]) * [1, 1, 1.2]) > gap * (rad + q[1]) for q in lob):
                lob.append((c, rad))
                break
    lob += [(e + np.array([0, 0, 0.35]), R * rng.uniform(0.26, 0.36)) for e in ends]
    w = np.array([l[1] ** 2.4 for l in lob])
    w /= w.sum()
    A = []
    for c, rad in lob:
        n = int(natt * rad**2.4 / sum(l[1] ** 2.4 for l in lob))
        d = nrm(rng.normal(size=(n, 3)))
        A.append(c + d * (rad * rng.uniform(0.25, 1, n) ** 0.45)[:, None] * np.array([1, 1, 0.72 - flat]))
    A = np.concatenate(A)
    lowest = fork * low
    A = A[(A[:, 2] > lowest) & (A[:, 2] < H * 1.03)]
    X = np.array(P)
    active = np.arange(len(X)) >= cur - 3
    D = np.full(len(A), 1e9)
    N = np.zeros(len(A), int)
    ii = np.where(active)[0]
    dd = np.linalg.norm(A[:, None] - X[ii][None], axis=2)
    N = ii[dd.argmin(1)]
    D = dd.min(1)
    alive = D > dk
    kids = {}
    for it in range(340):
        m = alive & (D < (di if it < 80 else di * 1.6))
        if not m.any():
            if alive.any() and it < 320:
                m = alive & (D <= D[alive].min() + 0.3)
            else:
                break
        g = np.unique(N[m])
        new = []
        for j in g:
            v = nrm(A[m & (N == j)] - P[j]).sum(0)
            pd = nrm(P[j] - P[Par[j]])
            d = nrm(nrm(v) + 0.55 * pd + np.array([0, 0, up]) + rng.normal(0, 0.16, 3))
            q = P[j] + d * step
            if any(np.linalg.norm(q - P[k]) < step * 0.45 for k in kids.get(j, [])):
                continue
            k = add(q, j)
            kids.setdefault(j, []).append(k)
            new.append(k)
        if not new:
            alive &= ~m
            continue
        Q = np.array([P[k] for k in new])
        dd = np.linalg.norm(A[:, None] - Q[None], axis=2)
        b = dd.argmin(1)
        bd = dd[np.arange(len(A)), b]
        u = bd < D
        D[u] = bd[u]
        N[u] = np.array(new)[b[u]]
        alive &= D > dk
    P = np.array(P)
    Par = np.array(Par)
    return P, Par, rng


def radii(P, Par, dbh, rtip=0.0034):
    """Pipe model: parent cross-section = sum of child cross-sections; the exponent is tuned automatically to match the trunk diameter"""
    n = len(P)
    ch = [[] for _ in range(n)]
    for i in range(1, n):
        ch[Par[i]].append(i)
    b = int(np.argmin(np.abs(P[:, 2] - 1.3) + 1e3 * (np.arange(n) > 60)))
    L = np.linalg.norm(P - P[np.maximum(Par, 0)], axis=1)

    def run(e):
        S = np.zeros(n)
        for i in range(n - 1, -1, -1):
            if not ch[i]:
                S[i] = rtip**e
            S[i] = max(S[i], rtip**e) + L[i] * 0.02 * rtip**e * 8
            if i:
                S[Par[i]] += S[i]
        return S ** (1 / e)

    lo, hi = 1.3, 3.4
    for _ in range(22):
        e = (lo + hi) / 2
        R = run(e)
        if R[b] > dbh / 2:
            lo = e
        else:
            hi = e
    return R, ch


def chains(P, Par, R, ch):
    """Split into continuous branches: each node follows its thickest child, the rest start new branches"""
    out = []
    st = [(0, -1)]
    while st:
        i, p = st.pop()
        c = [p] if p >= 0 else []
        c.append(i)
        while ch[i]:
            k = sorted(ch[i], key=lambda x: -R[x])
            st += [(x, i) for x in k[1:]]
            i = k[0]
            c.append(i)
        out.append(c)
    return out


# ==================== Bark of trunk and branches ====================
_bk = {}


def bark_height(id):
    if id not in _bk:
        a = pixels(ph(id, 'disp'))
        h = a - blur_wrap(a, 130)
        lo, hi = np.percentile(h, [1.5, 98.5])
        h = np.clip((h - lo) / (hi - lo), 0, 1)
        f = a - blur_wrap(a, 16)
        f = f / np.percentile(abs(f), 97)
        _bk[id] = (h * 2 - 1) * 0.75 + np.clip(f, -1, 1) * 0.45
    return _bk[id]


LV = [352, 176, 88, 44, 22, 12, 6]


def bark_branch(g, P, R, sp, rng, trunk=False, parent_r=0.0, burls=(), stub=False, dead=False, res=1.0):
    """One branch: ring resolution drops with thickness; thick parts get true displacement from scanned bark."""
    P = np.asarray(P, float)
    R = np.asarray(R, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    tot = L[-1]
    if tot < 0.02:
        return
    hr = lambda z: np.interp(
        z, [2.6, 3.6], [1.0, 0.52]
    )  # The camera gets no closer than 2 m to anything above 3 m, so coarsen the mesh there to save memory
    s = 0.0
    S = [0.0]
    while s < tot:
        r = float(np.interp(s, L, R))
        s += (0.0068 + max(0.055 - r, 0) * 0.42) / (res * hr(float(np.interp(s, L, P[:, 2]))))
        S.append(min(s, tot))
    S = np.array(S)
    Q = smooth_path(P, max(len(P) * 4, 8))
    LQ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    LQ *= tot / LQ[-1]
    C = np.stack([np.interp(S, LQ, Q[:, k]) for k in range(3)], -1)
    r = np.interp(S, L, R)
    if len(C) > 8:
        ker = np.hanning(9)
        ker /= ker.sum()
        for k in range(3):
            C[:, k] = np.convolve(np.pad(C[:, k], 4, mode='edge'), ker, 'valid')
    T, A, B = frames(C)
    r_ = r.copy()
    if parent_r > 0:
        so = S - parent_r * 0.75
        r_ = r * (1 + 0.75 * np.exp(-np.maximum(so, 0) / (1.1 * r[0] + 0.004)))
    need = 2 * pi * r / (np.where(r > 0.09, 0.0055, 0.0042) / (res * hr(C[:, 2])))
    lv = np.array([next((k for k in LV[::-1] if k >= x), LV[0]) for x in need])
    lv = np.minimum.accumulate(lv)
    H = bark_height(sp['bark'])
    tile = sp['tile']
    u0, v0 = rng.uniform(0, 1, 2)
    prev = None
    tint = rng.uniform(0, 1)
    nz = Noise(rng, 3, 1.6, 14)
    n2 = Noise(rng, 3, 6.0, 14)
    fl = Noise(rng, 3, 0.9, 12)
    sc = np.clip((r / 0.20) ** 0.55, 0.22, 1.0)
    dv = np.concatenate([[0], np.cumsum(np.diff(S) / (tile * (sc[1:] + sc[:-1]) / 2))])
    # Compute runs with the same ring count together
    i = 0
    while i < len(S):
        j = i
        while j < len(S) and lv[j] == lv[i]:
            j += 1
        K = int(lv[i])
        a = i
        th = np.linspace(0, 2 * pi, K + 1)
        c, s_ = np.cos(th), np.sin(th)
        rr = r_[a:j, None] * np.ones((1, K + 1))
        z = S[a:j, None]
        dirv = A[a:j, None] * c[None, :, None] + B[a:j, None] * s_[None, :, None]
        X0 = C[a:j, None] + dirv * rr[..., None]
        # Cross-section isn't round: slow undulation; old trunks are ridged
        big = np.clip(r[a:j, None] / 0.12, 0, 1)
        rr = rr * (1 + big * (0.055 * nz(X0 * [1, 1, 0.45]) + 0.02 * n2(X0 * [1, 1, 0.35])))
        bare = np.zeros_like(rr)
        hole = np.zeros_like(rr)
        if trunk:
            zz = C[a:j, 2][:, None]
            for ta, wa, ha, za in burls['root']:
                d = np.angle(np.exp(1j * (th - ta)))[None]
                rr = rr + ha * np.exp(-((d / wa) ** 2)) * np.exp(-np.maximum(zz + 0.02, 0) / za)
            rr = rr + r_[a:j, None] * 0.16 * np.exp(-np.maximum(zz, 0) / 0.35)
            for kd, zb, tb, w, h in burls['knot']:
                d = np.angle(np.exp(1j * (th - tb)))[None] * r_[a:j, None]
                q = np.hypot(d, (zz - zb) * (0.8 if kd != 'hole' else 0.5)) / w
                ang = np.arctan2(zz - zb, d)
                if kd == 'burl':
                    rr = rr + h * np.exp(-(q**2) * 1.1) * (1 + 0.28 * n2(X0 * 2.2))
                else:  # Scar left by a broken branch: a healed lip around exposed wood or a hole
                    ring = np.exp(-(((q - 1) / 0.33) ** 2)) * (1 + 0.25 * np.sin(ang * 3 + tb))
                    inn = sstep(1.0, 0.62, q)
                    rr = rr + h * ring - inn * (h * 0.5 if kd == 'scar' else h * 3.2)
                    bare = np.maximum(bare, inn)
                    hole = np.maximum(hole, inn * (kd == 'hole') * sstep(0.8, 0.3, q))
        U = (th / (2 * pi))[None] * (2 * pi * np.maximum(r[a:j, None], 0.004) / (tile * sc[a:j, None]))
        per = 2 * pi * np.maximum(r[a:j, None], 0.004) / (tile * sc[a:j, None])
        u1 = U + u0
        u2 = U - per + u0
        vv = np.broadcast_to(dv[a:j, None] + v0, u1.shape)
        seam = sstep(0.86, 1.0, th / (2 * pi))[None] * np.ones_like(u1)
        h = sample(H, u1, vv) * (1 - seam) + sample(H, u2, vv) * seam if K >= 22 else np.zeros_like(u1)
        amp = np.minimum(sp['amp'] * np.clip(r[a:j, None] / 0.22, 0, 1.15) ** 0.62, r[a:j, None] * 0.13) * (
            1 - bare * 0.85
        )
        rr = rr + h * amp
        V = C[a:j, None] + dirv * rr[..., None]
        at = dict(
            cav=h.ravel(),
            rad=np.broadcast_to(np.maximum(r[a:j, None], 0.0085 if dead else 0), rr.shape).ravel(),
            seam=seam.ravel(),
            bare=bare.ravel(),
            hole=hole.ravel(),
            tint=tint,
        )
        g.add(
            V.reshape(-1, 3),
            grid_faces(j - a, K + 1)[:, ::1],
            uv=np.stack([u1, vv], -1).reshape(-1, 2),
            uv2=np.stack([u2, vv], -1).reshape(-1, 2),
            **at,
        )
        base = g.n - (j - a) * (K + 1)
        if (
            prev is not None
        ):  # Join a coarse ring to a fine one: 2:1 stitching (when it doesn't divide, match nearest points by angle)
            pb, pK = prev
            m = np.arange(K)
            q = pK / K
            f0 = np.round(m * q).astype(int)
            f1 = np.round((m + 1) * q).astype(int)
            fm = np.round((m + 0.5) * q).astype(int)
            o = -g.n
            if q > 1.01:
                F = np.concatenate(
                    [
                        np.stack([pb + f0, pb + fm, base + m], -1),
                        np.stack([pb + fm, base + m + 1, base + m], -1),
                        np.stack([pb + fm, pb + f1, base + m + 1], -1),
                    ]
                )
                g.F3.append(F)
                g.m3.append(np.zeros(len(F), int))
        prev = (base + (j - a - 1) * (K + 1), K)
        i = j
    # Caps: broken branches end in split jagged stubs, normal ones taper to a point
    pb, K = prev
    e = C[-1]
    t = T[-1]
    if stub:
        n = 3
        ring = np.array(range(K))
        V0 = np.concatenate(g.V)[pb : pb + K] if False else g.V[-1][-(K + 1) : -1]
        jag = np.abs(rng.normal(0, 1, K)) * r[-1] * 0.9
        jag = (jag + np.roll(jag, 1)) / 2
        V1 = e + (V0 - e) * 0.93 + t * jag[:, None]
        V2 = e + (V0 - e) * 0.55 + t * (jag * rng.uniform(0.0, 0.9, K))[:, None]
        V3 = e - t * r[-1] * 0.3
        k = K
        m = np.arange(k)
        F = np.concatenate(
            [
                np.stack([m, (m + 1) % k, k + (m + 1) % k, k + m], -1),
                np.stack([k + m, k + (m + 1) % k, 2 * k + (m + 1) % k, 2 * k + m], -1),
            ]
        )
        F3 = np.stack([2 * k + m, 2 * k + (m + 1) % k, np.full(k, 3 * k)], -1)
        uu = np.concatenate(
            [np.stack([np.cos(m / k * 2 * pi), np.sin(m / k * 2 * pi)], -1) * q for q in (0.2, 0.2, 0.1)] + [[[0, 0]]]
        )
        g.add(
            np.concatenate([V0, V1, V2, [V3]]),
            [F, F3],
            uv=uu,
            rad=r[-1],
            bare=np.concatenate([np.full(k, 0.4), np.ones(2 * k + 1)]),
            tint=tint,
        )
    else:
        m = np.arange(K)
        g.add(
            np.concatenate([g.V[-1][-(K + 1) : -1], [e + t * r[-1] * 1.5]]),
            np.stack([m, (m + 1) % K, np.full(K, K)], -1),
            rad=r[-1],
            tint=tint,
        )


def mat_bark(sp, name):
    m, n = material(name)
    id = sp['bark']
    uv1 = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    uv2 = n('ShaderNodeUVMap', uv_map='UV2').outputs[0]
    seam = n.attr('seam')
    cav = n.attr('cav')
    rad = n.attr('rad')
    bare = n.attr('bare')
    hole = n.attr('hole')
    tint = n.attr('tint')
    col = n.mix(seam, n.tex(ph(id, 'diff'), uv1), n.tex(ph(id, 'diff'), uv2))
    nor = n.mix(seam, n.tex(ph(id, 'nor'), uv1, True), n.tex(ph(id, 'nor'), uv2, True))
    bw = n('ShaderNodeRGBToBW', i={0: col}).outputs[0]
    g = n.m('MULTIPLY', n.m('POWER', bw, 0.72), 1.75)
    grey = n.mix(1.0, sp['tone'], n('ShaderNodeCombineColor', i={0: g, 1: g, 2: g}).outputs[0], 'MULTIPLY')
    col = n.mix(sp['sat'], grey, n.mix(1.0, col, (1.35, 1.25, 1.2), 'MULTIPLY'))
    geo = n('ShaderNodeNewGeometry')
    pos = n('ShaderNodeTexCoord').outputs['Object']
    sepz = n('ShaderNodeSeparateXYZ', i={0: pos}).outputs[2]
    # Dark in the furrows, sun-bleached on the ridges; large-scale tone variation; a little moss tint on the north side; mud splash near the ground
    col = n.mix(n.ramp(cav, 0.05, -0.95), col, n.mix(1.0, col, (0.34, 0.30, 0.27), 'MULTIPLY'))
    col = n.mix(n.m('MULTIPLY', n.ramp(cav, 0.25, 1.05), 0.38), col, (0.40, 0.365, 0.315))
    big = n.noise(1.7, 5, 0.6, pos)
    col = n.mix(n.ramp(big, 0.36, 0.66, 0, 0.55), col, n.mix(1.0, col, (0.62, 0.60, 0.58), 'MULTIPLY'))
    ny = n('ShaderNodeSeparateXYZ', i={0: geo.outputs['Normal']}).outputs[1]
    col = n.mix(
        n.m('MULTIPLY', n.ramp(ny, 0.1, 0.9), n.ramp(n.noise(5, 6, 0.65, pos), 0.45, 0.7, 0, 0.34)),
        col,
        (0.135, 0.15, 0.075),
    )
    zz = n.m('ADD', sepz, n.m('MULTIPLY', n.noise(7, 4, 0.6, pos), -0.35))
    col = n.mix(n.ramp(zz, 0.22, -0.18, 0, 0.62), col, (0.30, 0.24, 0.165))
    # Twigs: gray brown -> greenish
    lum = n('ShaderNodeCombineColor', i={0: g, 1: g, 2: g}).outputs[0]
    col = n.mix(
        n.ramp(rad, 0.034, 0.010, 0, 0.9),
        col,
        n.mix(0.75, n.mix(tint, (0.335, 0.305, 0.255), (0.255, 0.24, 0.19)), lum, 'MULTIPLY'),
    )
    col = n.mix(n.ramp(rad, 0.0062, 0.0036), col, sp['young'])
    wood = n.mix(
        n.noise(
            60, 3, 0.6, n('ShaderNodeVectorMath', operation='MULTIPLY', i={0: uv1, 1: (1.0, 0.06, 1.0)}).outputs[0]
        ),
        (0.23, 0.19, 0.145),
        (0.36, 0.31, 0.245),
    )
    col = n.mix(bare, col, wood)
    col = n.mix(hole, col, (0.02, 0.016, 0.012))
    nm = n('ShaderNodeNormalMap', uv_map='UVMap', i={'Strength': n.ramp(rad, 0.004, 0.03, 0.25, 0.95), 'Color': nor})
    b = n(
        'ShaderNodeBsdfPrincipled', i={'Base Color': col, 'Roughness': 0.88, 'Specular IOR Level': 0.22, 'Normal': nm}
    )
    finish(n, b)
    return m


# ==================== Leaves ====================
def leaflet(rng, L, W, fold=0.35, curl=0.25, shape='ovate', seg=7, twist=0.0, wave=0.03):
    """One leaflet: folded along the midrib, tip bent down. Local frame: +X from stalk to tip, Z the leaf face. UV: x across 0..1, y along 0..1"""
    t = np.linspace(0, 1, seg)
    if shape == 'ovate':
        w = np.sin(pi * t**0.80) ** 0.80 * (1 - 0.10 * t)
        w[-1] = 0
    elif shape == 'lance':
        w = np.sin(pi * t**0.62) ** 0.85 * (1 - 0.45 * t) ** 1.0
        w[-1] = 0
    else:
        w = np.sin(pi * t**0.9) ** 0.72
        w[-1] = 0
    w[0] = 0.05
    w = w / w.max() * W / 2
    ang = -curl * t**1.6
    dx = np.gradient(t) * L
    x = np.concatenate([[0], np.cumsum((np.cos(ang)[1:] + np.cos(ang)[:-1]) / 2 * np.diff(t) * L)])
    z = np.concatenate([[0], np.cumsum((np.sin(ang)[1:] + np.sin(ang)[:-1]) / 2 * np.diff(t) * L)])
    f = fold * (1 - 0.25 * t)
    ph = rng.uniform(0, 6)
    wl = wave * W * np.sin(t * 9 + ph)
    wr = wave * W * np.sin(t * 8 + ph + 2)
    tw = twist * t
    l = np.stack([x - w * 0.10, w * np.cos(f + tw), z + w * np.sin(f + tw) + wl], -1)
    m = np.stack([x, 0 * x, z], -1)
    r = np.stack([x - w * 0.10, -w * np.cos(f - tw), z + w * np.sin(f - tw) + wr], -1)
    V = np.stack([l, m, r], 1).reshape(-1, 3)
    uv = np.stack([np.tile([0, 0.5, 1], seg), np.repeat(t, 3)], -1)
    return V, grid_faces(seg, 3), uv


def leaf_attrs(rng):
    return dict(lv=rng.uniform(0, 1))


def compound(rng, L=0.20, n=6, lw=(0.042, 0.021), young=0.0, dry=0.0):
    """Pinnate compound leaf of the pagoda tree: rachis + opposite leaflets + terminal leaflet. Extends along local +X, leaf face toward +Z."""
    g = Geo()
    arch = rng.uniform(0.25, 0.75)
    t = np.linspace(0, 1, 8)
    side = rng.normal(0, 0.12)
    a = -arch * t**1.3
    ax = np.stack([np.cumsum(np.cos(a)) / 8 * L, side * t**2 * L * 0.6, np.cumsum(np.sin(a)) / 8 * L], -1)
    ax -= ax[0]
    tube(g, ax, np.linspace(0.0011, 0.0005, 8), 4, mat=1, lv=0.5, yg=young, dry=dry)
    T, _, _ = frames(ax)
    lv = rng.uniform(0, 1)

    def put(s, sd, k):
        p = np.array([np.interp(s, t, ax[:, i]) for i in range(3)])
        tt = nrm(np.array([np.interp(s, t, T[:, i]) for i in range(3)]))
        f = (1 - 0.38 * abs(s - 0.55) / 0.55) * rng.uniform(0.86, 1.12)
        LL, WW = lw[0] * f, lw[1] * f * rng.uniform(0.9, 1.1)
        V, F, uv = leaflet(
            rng, LL, WW, fold=rng.uniform(0.08, 0.42), curl=rng.uniform(0.05, 0.6), twist=rng.normal(0, 0.12)
        )
        az = sd * rng.normal(1.12, 0.10) if sd else rng.normal(0, 0.1)
        droop = rng.normal(0.16, 0.16)
        M = rotz(az) @ roty(droop) @ rotx(rng.normal(0, 0.16) + sd * -0.10)
        up = nrm(np.cross(tt, np.cross([0, 0, 1.0], tt)))
        Y = np.cross(up, tt)
        B = np.stack([tt, Y, up], -1)
        d = rng.uniform(0, 1) < dry * 0.6 + 0.006
        g.add(
            (V + [0.0025, 0, 0]) @ M.T @ B.T + p,
            F,
            uv=uv,
            lv=np.clip(lv * 0.6 + rng.uniform(0, 0.4), 0, 1),
            yg=young,
            dry=rng.uniform(0.5, 1) if d else dry * rng.uniform(0, 1),
        )

    for i in range(n):
        s = 0.20 + 0.76 * i / (n - 0.3)
        for sd in (-1, 1):
            if rng.uniform() < 0.965:
                put(s + rng.normal(0, 0.012), sd, i)
    put(1.0, 0, n)
    return g


def twig_huai(rng, el, big=1.0):
    """This year's shoot with 5–9 compound leaves. el=elevation. Leaf faces turn toward the sky as far as possible."""
    g = Geo()
    L = rng.uniform(0.26, 0.50) * big
    n = 12
    t = np.linspace(0, 1, n)
    a = el + rng.normal(0, 0.1) - rng.uniform(0.0, 0.5) * t
    ax = np.stack(
        [np.cumsum(np.cos(a)) / n * L, np.cumsum(rng.normal(0, 0.05, n)) / n * L * 2, np.cumsum(np.sin(a)) / n * L], -1
    )
    ax -= ax[0]
    tube(g, ax, np.linspace(0.0026, 0.0011, n), 5, mat=1, lv=0.5, yg=0.4)
    T, _, _ = frames(ax)
    k = int(L / 0.052)
    az = rng.uniform(0, 6.28)
    for i in range(k):
        s = 0.16 + 0.84 * i / max(k - 1, 1)
        p = np.array([np.interp(s, t, ax[:, j]) for j in range(3)])
        tt = nrm(np.array([np.interp(s, t, T[:, j]) for j in range(3)]))
        sd = 1 if i % 2 else -1
        h = math.atan2(tt[1], tt[0]) + sd * rng.uniform(0.55, 1.15) * (1 - 0.6 * (s > 0.97))
        e = rng.normal(0.18, 0.25) + 0.25 * math.sin(el)
        yg = float(np.clip(sstep(0.62, 1.05, s) * rng.uniform(0.3, 1), 0, 1))
        f = (1 - 0.42 * sstep(0.7, 1, s)) * rng.uniform(0.8, 1.15)
        c = compound(
            rng,
            L=0.195 * f,
            n=int(rng.integers(4, 8)),
            lw=(0.049 * (0.7 + 0.3 * f), 0.0240 * (0.7 + 0.3 * f)),
            young=yg,
            dry=0.0 if rng.uniform() > 0.035 else rng.uniform(0.3, 1),
        )
        M = rotz(h) @ roty(-e) @ rotx(rng.normal(0, 0.28))
        g.tag.append((g.n, g.n + c.n, M[:, 0]))
        g.merge(c, M, p)
    return g


def twig_yu(rng, el, big=1.0):
    """Elm: zigzag twig, two ranks of alternate simple leaves, 3–6 cm"""
    g = Geo()

    def shoot(p0, az, el, L, d):
        n = max(int(L / 0.024), 4)
        t = np.linspace(0, 1, n)
        a = el - rng.uniform(0.1, 0.7) * t
        z = np.where(np.arange(n) % 2, 0.10, -0.10)
        ax = p0 + np.stack(
            [
                np.cumsum(np.cos(a) * np.cos(az + z)) / n * L,
                np.cumsum(np.cos(a) * np.sin(az + z)) / n * L,
                np.cumsum(np.sin(a)) / n * L,
            ],
            -1,
        )
        tube(g, ax, np.linspace(0.0024 if d == 0 else 0.0014, 0.0007, n), 4, mat=1, lv=0.5, yg=0.2)
        g.tag.append((g.n, g.n + 10**6, nrm(ax[-1] - ax[0])))
        for i in range(1, n):
            sd = 1 if i % 2 else -1
            f = (0.62 + 0.5 * math.sin(pi * (i / n) ** 0.8)) * rng.uniform(0.85, 1.12)
            V, F, uv = leaflet(
                rng,
                0.050 * f,
                0.0245 * f,
                fold=rng.uniform(0.1, 0.4),
                curl=rng.uniform(0.1, 0.55),
                shape='ovate',
                seg=7,
                twist=rng.normal(0, 0.1),
            )
            M = rotz(az + sd * rng.uniform(0.75, 1.15)) @ roty(rng.normal(0.1, 0.22)) @ rotx(rng.normal(0, 0.22))
            g.add(
                (V + [0.004, 0, 0]) @ M.T + ax[i],
                F,
                uv=uv,
                lv=rng.uniform(0, 1),
                yg=float(sstep(0.75, 1.1, i / n) * rng.uniform(0.2, 0.9)),
                dry=rng.uniform(0.4, 1) if rng.uniform() < 0.02 else 0.0,
            )
            if d == 0 and 2 <= i < n - 2 and rng.uniform() < 0.42:
                shoot(
                    ax[i],
                    az + sd * rng.uniform(0.6, 1.0),
                    a[i] * 0.6 + rng.normal(0, 0.2),
                    L * rng.uniform(0.3, 0.55),
                    1,
                )

    shoot(np.zeros(3), 0.0, el, rng.uniform(0.30, 0.48) * big, 0)
    return g


def twig_liu(rng, el, big=1.0):
    """Weeping willow: one hanging whip with alternate lanceolate leaves 7–12 cm, all tips pointing down"""
    g = Geo()
    L = rng.uniform(0.9, 2.9) * big
    n = 32
    t = np.linspace(0, 1, n)
    a = el * np.exp(-t * L / 0.16) - 1.50 * (1 - np.exp(-t * L / 0.16))
    aw = np.cumsum(rng.normal(0, 0.10, n))
    ax = (
        np.stack([np.cumsum(np.cos(a) * np.cos(aw)), np.cumsum(np.cos(a) * np.sin(aw)), np.cumsum(np.sin(a))], -1)
        / n
        * L
    )
    ax -= ax[0]
    tube(g, ax, np.linspace(0.0022, 0.0007, n), 4, mat=1, lv=0.4, yg=0.7)
    s = 0.05 / L
    i = 0
    az = 0
    while s < 1:
        p = np.array([np.interp(s, t, ax[:, j]) for j in range(3)])
        az += 2.3 + rng.normal(0, 0.35)
        f = rng.uniform(0.7, 1.1) * (1 - 0.45 * s**3)
        V, F, uv = leaflet(
            rng,
            0.098 * f,
            0.0135 * f,
            fold=rng.uniform(0.15, 0.5),
            curl=rng.uniform(0.1, 0.9),
            shape='lance',
            seg=7,
            twist=rng.normal(0, 0.35),
        )
        M = rotz(az) @ roty(rng.uniform(0.55, 1.25)) @ rotx(rng.normal(0, 0.5))
        g.add(
            (V + [0.004, 0, 0]) @ M.T + p,
            F,
            uv=uv,
            lv=rng.uniform(0, 1),
            yg=float(sstep(0.8, 1.1, s) * 0.8),
            dry=rng.uniform(0.4, 1) if rng.uniform() < 0.025 else 0.0,
        )
        s += rng.uniform(0.019, 0.034) / L
    return g


TW = dict(huai=twig_huai, yu=twig_yu, liu=twig_liu)
LEAF = dict(
    huai=dict(
        top=(0.084, 0.141, 0.067), yng=(0.128, 0.195, 0.081), back=(0.176, 0.220, 0.156), thru=(0.156, 0.262, 0.088)
    ),
    yu=dict(
        top=(0.070, 0.115, 0.056), yng=(0.116, 0.168, 0.068), back=(0.121, 0.160, 0.097), thru=(0.144, 0.234, 0.076)
    ),
    liu=dict(
        top=(0.081, 0.125, 0.051), yng=(0.146, 0.193, 0.063), back=(0.182, 0.215, 0.152), thru=(0.183, 0.254, 0.066)
    ),
)


def mat_leaf(c, name, vein=9.0, dust=0.16, card=None):
    """Leaf: dark above, grayish white below, yellow-green translucency; dust on upward faces; raised veins. card=(data map, normal map) gives the leaf-cluster cards for distant views."""
    m, n = material(name)
    uv = n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    s = n('ShaderNodeSeparateXYZ', i={0: uv})
    u, v = s.outputs[0], s.outputs[1]
    lv = n.attr('lv')
    yg = n.attr('yg')
    dry = n.attr('dry')
    rnd = n('ShaderNodeObjectInfo').outputs['Random']
    geo = n('ShaderNodeNewGeometry')
    back = geo.outputs['Backfacing']
    pos = n('ShaderNodeTexCoord').outputs['Object']
    au = n.m('ABSOLUTE', n.m('SUBTRACT', u, 0.5))
    mid = n.ramp(au, 0.035, 0.006)
    w = n.m('FRACT', n.m('SUBTRACT', n.m('MULTIPLY', v, vein), n.m('MULTIPLY', au, vein * 0.62)))
    lat = n.m('MULTIPLY', n.ramp(n.m('ABSOLUTE', n.m('SUBTRACT', w, 0.5)), 0.13, 0.02), n.ramp(au, 0.5, 0.36))
    vn = n.m('MAXIMUM', mid, n.m('MULTIPLY', lat, 0.45))
    if card:
        ti = n('ShaderNodeTexImage')
        ti.image = img(card[0], True)
        ti.image.alpha_mode = 'CHANNEL_PACKED'
        n.put(ti.inputs[0], uv)
        q = n('ShaderNodeSeparateColor', i={0: ti.outputs[0]})
        lv, yg, dry = q.outputs[0], q.outputs[1], q.outputs[2]
        rnd = n.attr('rnd')
        vn = 0.14
    var = n.m('ADD', n.m('MULTIPLY', lv, 0.55), n.m('MULTIPLY', rnd, 0.45))
    top = n.mix(yg, c['top'], c['yng'])
    top = n.hsv(
        top,
        n.ramp(var, 0, 1, 0.485, 0.522, False),
        n.ramp(rnd, 0, 1, 0.80, 1.12, False),
        n.ramp(lv, 0, 1, 0.72, 1.42, False),
    )
    top = n.mix(n.m('MULTIPLY', vn, 0.42), top, (0.17, 0.22, 0.075))
    bk = n.mix(n.m('MULTIPLY', vn, 0.3), c['back'], (0.20, 0.23, 0.12))
    dcol = n.mix(
        n.ramp(lv, 0.25, 0.6),
        n.mix(n.ramp(lv, 0, 0.3), (0.33, 0.25, 0.075), (0.33, 0.265, 0.15)),
        n.mix(n.ramp(lv, 0.6, 1.0), (0.25, 0.17, 0.085), (0.135, 0.085, 0.05)),
    )
    spot = n.ramp(n.noise(38, 3, 0.6, uv), 0.40, 0.62)
    dd = n.m('MULTIPLY', n.ramp(dry, 0.05, 0.6), n.m('ADD', 0.45, n.m('MULTIPLY', spot, 0.55)), clamp=True)
    up = n('ShaderNodeSeparateXYZ', i={0: geo.outputs['Normal']}).outputs[2]
    du = n.m('MULTIPLY', n.ramp(up, 0.2, 0.95), n.ramp(n.noise(55, 4, 0.6, uv), 0.3, 0.75, dust * 0.35, dust * 1.7))
    top = n.mix(du, top, (0.34, 0.29, 0.215))
    col = n.mix(back, n.mix(dd, top, dcol), n.mix(dd, bk, dcol))
    thr = n.mix(
        dd,
        n.mix(
            yg,
            n.hsv(c['thru'], n.ramp(var, 0, 1, 0.495, 0.525, False), 1.0, n.ramp(lv, 0, 1, 0.8, 1.2, False)),
            (0.155, 0.220, 0.052),
        ),
        (0.24, 0.15, 0.05),
    )
    thr = n.mix(n.m('MULTIPLY', vn, 0.45), thr, (0.085, 0.115, 0.035))
    bump = n(
        'ShaderNodeBump',
        i={
            'Strength': 0.35,
            'Distance': 0.0006,
            'Height': n.m('ADD', n.m('MULTIPLY', vn, -0.8), n.m('MULTIPLY', n.noise(26, 3, 0.5, uv), 0.5)),
        },
    )
    if card:
        bump = n('ShaderNodeNormalMap', uv_map='UVMap', i={'Strength': 1.0, 'Color': n.tex(card[1], uv, True)}).outputs[
            0
        ]
    p = n(
        'ShaderNodeBsdfPrincipled',
        i={
            'Base Color': n.mix(1.0, col, (1.9, 1.9, 1.9), 'MULTIPLY'),
            'Roughness': n.mix(back, (0.50,) * 3, (0.8,) * 3),
            'Specular IOR Level': n.m('SUBTRACT', 0.42, n.m('MULTIPLY', back, 0.25)),
            'Normal': bump,
        },
    )
    t = n('ShaderNodeBsdfTranslucent', i={'Color': n.mix(1.0, thr, (2.1, 2.1, 2.1), 'MULTIPLY'), 'Normal': bump})
    x = n('ShaderNodeMixShader', i={0: 0.47, 1: p, 2: t})
    if card:
        x = n(
            'ShaderNodeMixShader',
            i={0: n.m('GREATER_THAN', ti.outputs[1], 0.42), 1: n('ShaderNodeBsdfTransparent'), 2: x},
        )
    finish(n, x)
    return m


def mat_stalk(name, a=(0.12, 0.145, 0.045), b=(0.20, 0.24, 0.06)):
    m, n = material(name)
    finish(
        n,
        n(
            'ShaderNodeBsdfPrincipled',
            i={'Base Color': n.mix(n.attr('yg'), a, b), 'Roughness': 0.6, 'Specular IOR Level': 0.3},
        ),
    )
    return m


def instancer(name):
    """Node group: place twigs on points; orientation, size and which one come from point attributes"""
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes
    l = ng.links.new
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    ci = N.new('GeometryNodeCollectionInfo')
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    ip = N.new('GeometryNodeInstanceOnPoints')
    ip.inputs['Pick Instance'].default_value = True

    def at(nm, ty):
        a = N.new('GeometryNodeInputNamedAttribute')
        a.data_type = ty
        a.inputs[0].default_value = nm
        return a.outputs[0]

    er = N.new('FunctionNodeEulerToRotation')
    l(at('rot', 'FLOAT_VECTOR'), er.inputs[0])
    l(gi.outputs[0], ip.inputs['Points'])
    l(ci.outputs[0], ip.inputs['Instance'])
    l(at('idx', 'INT'), ip.inputs['Instance Index'])
    l(er.outputs[0], ip.inputs['Rotation'])
    l(at('scl', 'FLOAT'), ip.inputs['Scale'])
    l(ip.outputs[0], go.inputs[0])
    return ng, ci


def scatter(name, P, rot, scl, idx, src, col, loc=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P))
    me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel())
    for a, t, v, k in (
        ('rot', 'FLOAT_VECTOR', rot, 'vector'),
        ('scl', 'FLOAT', scl, 'value'),
        ('idx', 'INT', idx, 'value'),
    ):
        d = me.attributes.new(a, t, 'POINT')
        d.data.foreach_set(k, np.asarray(v, np.int32 if t == 'INT' else np.float32).ravel())
    o = obj(name, me, col, loc)
    ng, ci = instancer(name + '_gn')
    ci.inputs['Collection'].default_value = src
    md = o.modifiers.new('leaves', 'NODES')
    md.node_group = ng
    return o


ELS = [-0.55, -0.05, 0.45, 1.0]
_src = {}


def twig_source(kind, seed=11, var=7):
    """Leafy twig prototypes: 4 elevation steps × several variants"""
    if kind in _src:
        return _src[kind]
    rng = np.random.default_rng(seed)
    c = coll('_src_twig_' + kind, False)
    ml = mat_leaf(LEAF[kind], 'M_leaf_' + kind)
    ms = mat_stalk('M_stalk_' + kind)
    n = 0
    geos = []
    for e in ELS:
        for k in range(var):
            g = TW[kind](rng, e)
            geos.append(g)
            me = g.mesh(f'_twig_{kind}_{n:02d}', (ml, ms))
            obj(f'_twig_{kind}_{n:02d}', me, c)
            n += 1
    print(kind, 'twigs', n, 'kinds, each about', int(np.mean([g.tris() for g in geos])), 'triangles', flush=True)
    _src[kind] = (c, geos, var)
    return _src[kind]


def place_twigs(kind, P, Par, R, ch, rng, dens=1.0, var=7, every=0.13, rmax=0.0095, keep=None):
    """Where twigs grow: all branch tips and both sides along the fine branches; sparser in the shaded interior"""
    X = []
    Y = []
    E = []
    Sc = []
    cen = P[R < 0.02].mean(0)
    ext = np.percentile(np.linalg.norm(P[R < 0.02] - cen, axis=1), 95)
    clump = Noise(rng, 3, 0.62, 16)
    for i in range(1, len(P)):
        if R[i] > rmax or P[i, 2] < 1.8:
            continue
        d = nrm(P[i] - P[Par[i]])
        q = np.linalg.norm(P[i] - cen) / ext
        pr = dens * (0.34 + 0.86 * q) * np.clip(1.0 + 1.05 * clump(P[i][None])[0], 0.08, 2.4)

        def one(p, az, el, s):
            X.append(p)
            Y.append(az)
            E.append(el)
            Sc.append(s)

        az = math.atan2(d[1], d[0])
        el = math.asin(np.clip(d[2], -1, 1))
        if not ch[i] and rng.uniform() < pr * 1.5:
            one(P[i], az + rng.normal(0, 0.2), el * 0.8 + rng.normal(0.05, 0.2), rng.uniform(0.85, 1.15))
        L = np.linalg.norm(P[i] - P[Par[i]])
        k = rng.poisson(L / every * np.clip(pr, 0, 1.6))
        for _ in range(k):
            f = rng.uniform()
            one(
                P[Par[i]] * (1 - f) + P[i] * f,
                az + rng.choice([-1, 1]) * rng.uniform(0.5, 1.35),
                el * 0.45 + rng.normal(0.12, 0.32),
                rng.uniform(0.65, 1.08),
            )
    X, Y, E, Sc = map(np.array, (X, Y, E, Sc))
    k = np.abs(E[:, None] - np.array(ELS)[None]).argmin(1)
    idx = k * var + rng.integers(0, var, len(X))
    rot = np.stack([rng.normal(0, 0.10, len(X)), rng.normal(0, 0.12, len(X)), Y], -1)
    if keep is not None:
        m = keep(X)
        X, rot, Sc, idx = X[m], rot[m], Sc[m], idx[m]
    return X, rot, Sc, idx


def tree(
    name,
    kind,
    seed,
    dbh=0.46,
    var=7,
    dens=1.0,
    every=0.105,
    rmax=0.0095,
    knots=None,
    nroot=6,
    stubs=5,
    far=True,
    sag=0.0,
    **gr,
):
    t0 = time.time()
    sp = SPEC[kind]
    P, Par, rng = grow(seed, **gr, dbh=dbh)
    R, ch = radii(P, Par, dbh)
    if sag:  # Branch tips droop
        k = sstep(0.05, 0.004, R) * sag
        P = P.copy()
        acc = np.zeros(len(P))
        for i in range(1, len(P)):
            acc[i] = acc[Par[i]] + k[i] * np.linalg.norm(P[i] - P[Par[i]])
        P[:, 2] -= np.minimum(acc, 0.9)
    c = coll(name)
    g = Geo()
    rk = np.random.default_rng(seed + 99)
    r0 = dbh / 2
    root = [
        (a, rk.uniform(0.20, 0.40), r0 * rk.uniform(0.45, 1.0), rk.uniform(0.10, 0.24))
        for a in np.arange(nroot) * 2 * pi / nroot + rk.normal(0, 0.22, nroot)
    ]
    kn = (
        knots
        if knots is not None
        else [
            (
                'burl',
                rk.uniform(0.7, 1.6),
                rk.uniform(0, 6.28),
                r0 * rk.uniform(0.45, 0.7),
                r0 * rk.uniform(0.25, 0.42),
            ),
            ('scar', rk.uniform(1.5, 2.3), rk.uniform(0, 6.28), r0 * rk.uniform(0.24, 0.36), r0 * 0.13),
            ('scar', rk.uniform(1.9, 2.7), rk.uniform(0, 6.28), r0 * rk.uniform(0.16, 0.28), r0 * 0.12),
        ]
    )
    CH = chains(P, Par, R, ch)
    nb = 0
    for ci, cc in enumerate(CH):
        Q = P[cc].copy()
        rr = R[cc].copy()
        for _ in range(
            14 if rr.max() > 0.05 else 3
        ):  # Thick branches must bend smoothly, and thickness must not drop abruptly at a fork
            w = np.clip(rr[1:-1, None] / 0.05, 0.25, 1)
            Q[1:-1] += w * 0.5 * ((Q[:-2] + Q[2:]) / 2 - Q[1:-1])
        rr[0] = max(rr[0], 1e-4) if ci == 0 else rr[1]
        for k in range(1, len(rr)):
            rr[k] = max(rr[k], rr[k - 1] * (0.915 if rr[k - 1] > 0.02 else 0.8)) if rr[k] > 0.02 else rr[k]
        if ci == 0:
            rr = np.maximum(rr, 1e-3)
            z = Q[:, 2]
            rr = np.where(z < 1.3, np.interp(1.3, z[:12], rr[:12]) * (1 + 0.03 * (1.3 - z)), rr)
            bark_branch(g, Q, rr, sp, rng, trunk=True, burls=dict(root=root, knot=kn))
            continue
        rr[0] = rr[1]
        pr = R[cc[0]]
        if len(cc) == 2 and rr[1] < 0.004 and rng.uniform() < 0.5:
            continue
        bark_branch(g, Q, rr, sp, rng, parent_r=pr if rr[1] > 0.006 else 0.0)
        nb += 1
    # Broken stubs: on the upper trunk and main limbs
    cand = [i for i in range(len(P)) if 0.045 < R[i] < 0.20 and P[i, 2] > 2.0]
    for i in rk.choice(cand, min(stubs, len(cand)), replace=False):
        d = nrm(P[i] - P[Par[i]])
        s = nrm(np.cross(d, rk.normal(size=3)))
        v = nrm(s + d * 0.7)
        r = float(np.clip(R[i] * rk.uniform(0.22, 0.45), 0.012, 0.04))
        L = R[i] + rk.uniform(0.08, 0.34)
        q = [P[i] + v * L * k + rk.normal(0, 0.008, 3) * k for k in np.linspace(0, 1, 5)]
        bark_branch(g, q, np.linspace(r * 1.15, r * 0.85, 5), sp, rk, parent_r=R[i], stub=True)
    # Dead tips: leafless gray branches
    cand = [i for i in range(len(P)) if 0.012 < R[i] < 0.05 and P[i, 2] > 2.4]
    for i in rk.choice(cand, min(9, len(cand)), replace=False):
        v = nrm(rk.normal(size=3) * [1, 1, 0.5])
        q = [P[i]]
        for k in range(int(rk.integers(4, 9))):
            v = nrm(v + rk.normal(0, 0.22, 3))
            q.append(q[-1] + v * 0.11)
        bark_branch(g, q, np.linspace(0.007, 0.0022, len(q)), sp, rk, dead=True)
    # Exposed lateral roots
    for a, w, h, z in root:
        if rk.uniform() < 0.2:
            continue
        L = rk.uniform(0.45, 1.25)
        n = 12
        t = np.linspace(0, 1, n)
        aa = a + np.cumsum(rk.normal(0, 0.10, n))
        st = r0 * 1.0
        q = np.stack(
            [
                np.cumsum(np.cos(aa)) / n * L + math.cos(a) * st,
                np.cumsum(np.sin(aa)) / n * L + math.sin(a) * st,
                0.035 + 0.02 * np.sin(t * rk.uniform(4, 9) + rk.uniform(0, 6)) - 0.13 * t**1.4,
            ],
            -1,
        )
        q[0, 2] += 0.05
        q[:, :2] += P[1][:2]
        rr = r0 * rk.uniform(0.20, 0.34) * (1 - t * 0.72)
        bark_branch(g, q, rr, dict(sp, amp=sp['amp'] * 0.8), rk)
    me = g.mesh(name + '_wood', (_mat('bark_' + kind, lambda: mat_bark(sp, 'M_bark_' + kind)),), uv2=True)
    obj(name + '_wood', me, c)
    src, geos, var = twig_source(kind, var=var)
    X, rot, Sc, idx = place_twigs(kind, P, Par, R, ch, rng, dens, var, every, rmax)
    scatter(name + '_leaf', X, rot, Sc, idx, src, c)
    print(
        f'{name}: branches {nb}, wood {g.tris()/1e3:.0f}k triangles, twigs {len(X)}, leaves {sum(geos[i].tris() for i in idx)/1e6:.1f}M triangles (instanced), crown {np.ptp(X[:,0]):.1f}x{np.ptp(X[:,1]):.1f} height {X[:,2].max():.1f}，{time.time()-t0:.0f}s',
        flush=True,
    )
    return dict(P=P, Par=Par, R=R, ch=ch, X=X, rot=rot, Sc=Sc, idx=idx, CH=CH)


_m = {}


def _mat(k, f):
    if k not in _m:
        _m[k] = f()
    return _m[k]


_cards = {}


def twig_cards(kind, SS=3):
    """Flatten each twig variant onto two perpendicular planes as cards: data map R=leaf shade G=young leaf B=dead A=leaf present; the other map is the leaf orientation"""
    if kind in _cards:
        return _cards[kind]
    src, geos, var = _src[kind]
    N = 2048
    cols, rows = (28, 2) if kind == 'liu' else (8, 7)
    tw, th = N // cols, N // rows
    D = np.zeros((N, N, 4))
    D[..., 0] = 0.5
    Nm = np.zeros((N, N, 3)) + [0.5, 0.5, 1.0]
    T = []
    for gi, G in enumerate(geos):
        V = np.concatenate(G.V)
        f = np.concatenate(G.F4)
        mt = np.concatenate(G.m4)
        x = np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, 3]] - V[f[:, 1]])
        ar = np.linalg.norm(x, axis=1)
        fn = nrm(x)
        lf = mt == 0
        at = np.stack([np.concatenate(G.at[k])[f[:, 0]] for k in ('lv', 'yg', 'dry')], -1)
        at[~lf] = [0.55, 0.2, 0.35]
        C = V[f].mean(1)
        w = (ar * lf)[:, None]
        cen = (C * w).sum(0) / w.sum()
        _, _, vt = np.linalg.svd((C - cen) * np.sqrt(w), full_matrices=False)
        e1 = vt[0] * (1 if vt[0] @ cen > 0 else -1)
        mn = (fn * w * np.sign(fn[:, 2:3] + 1e-9)).sum(0)
        na = nrm(mn - e1 * (mn @ e1))
        nb = np.cross(na, e1)
        for pi_, (nn, e2) in enumerate(((na, np.cross(na, e1)), (nb, np.cross(nb, e1)))):
            q = np.stack([(V - cen) @ e2, (V - cen) @ e1], -1)
            lo, hi = q.min(0) - 0.004, q.max(0) + 0.004
            k = gi * 2 + pi_
            cx, cy = k % cols, k // cols
            W, H = (tw - 4) * SS, (th - 4) * SS
            Q = (q - lo) / (hi - lo) * [W, H]
            hit = np.zeros((H, W), int) - 1
            order = np.argsort(C @ nn)
            for a in order:  # Paint back to front
                P_ = Q[f[a]]
                x0, y0 = np.maximum(np.floor(P_.min(0)).astype(int), 0)
                x1, y1 = np.minimum(np.ceil(P_.max(0)).astype(int) + 1, [W, H])
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
                E_ = np.roll(P_, -1, 0) - P_
                s_ = np.stack([E_[z, 0] * (yy - P_[z, 1]) - E_[z, 1] * (xx - P_[z, 0]) for z in range(4)])
                inn = (s_ >= -1e-9).all(0) | (s_ <= 1e-9).all(0)
                hit[y0:y1, x0:x1][inn] = a
            m = hit >= 0
            nv = np.stack([fn @ e2, fn @ e1, fn @ nn], -1)
            nv *= np.where(nv[:, 2:] < 0, -1, 1)
            dat = np.concatenate([at, nv * 0.5 + 0.5], -1)[np.maximum(hit, 0)] * m[..., None]
            b = lambda A: A.reshape(H // SS, SS, W // SS, SS, -1).mean((1, 3))
            a_ = b(m[..., None].astype(float))
            d_ = b(dat)
            al = a_.copy()
            for _ in range(
                5
            ):  # Bleed color a few texels outside the leaves so interpolation doesn't leave a black fringe
                sm = lambda A: A + 0.25 * (np.roll(A, 1, 0) + np.roll(A, -1, 0) + np.roll(A, 1, 1) + np.roll(A, -1, 1))
                hole = al[..., 0] < 1e-3
                d2, a2 = sm(d_), sm(al)
                d_[hole] = d2[hole]
                al[hole] = a2[hole]
            v_ = np.where(al > 1e-6, d_ / np.maximum(al, 1e-6), [0.5, 0.3, 0.1, 0.5, 0.5, 1.0])
            y0, x0 = cy * th + 2, cx * tw + 2
            h_, w_ = v_.shape[:2]
            D[y0 : y0 + h_, x0 : x0 + w_, :3] = v_[..., :3]
            D[y0 : y0 + h_, x0 : x0 + w_, 3] = a_[..., 0]
            Nm[y0 : y0 + h_, x0 : x0 + w_] = v_[..., 3:]
            ns = 2 if kind == 'liu' else 1
            hm = m.reshape(H // SS, SS, W // SS, SS).any((1, 3))
            ro = np.arange(h_)
            any_ = hm.any(1)
            xl = np.where(any_, hm.argmax(1), w_) - 1.0
            xr = np.where(any_, w_ - hm[:, ::-1].argmax(1), 0) + 1.0
            qs = []
            for z in range(ns):  # Cut a trapezoid close to the leaves, to save a few layers of wasted transparency
                y_a, y_b = h_ * z // ns, h_ * (z + 1) // ns
                k_ = (ro >= y_a) & (ro <= y_b) & any_
                if not k_.any():
                    continue
                y_a = ro[k_].min()
                y_b = ro[k_].max() + 1
                ym = (y_a + y_b) / 2
                sl = np.linspace(-1.2, 1.2, 49) * w_ / max(y_b - y_a, 1)
                l_ = [(xl[k_] - b_ * (ro[k_] + 0.5 - ym)).min() for b_ in sl]
                r_ = [(xr[k_] - b_ * (ro[k_] + 0.5 - ym)).max() for b_ in sl]
                a = int(np.argmax(l_))
                c = int(np.argmin(r_))
                hf = (y_b - y_a) / 2
                X_ = np.clip([l_[a] - sl[a] * hf, r_[c] - sl[c] * hf, r_[c] + sl[c] * hf, l_[a] + sl[a] * hf], 0, w_)
                Y_ = np.array([y_a, y_a, y_b, y_b], float)
                qx = lo[0] + X_ / w_ * (hi[0] - lo[0])
                qy = lo[1] + Y_ / h_ * (hi[1] - lo[1])
                qs.append((cen + e2 * qx[:, None] + e1 * qy[:, None], np.stack([x0 + X_, y0 + Y_], -1) / N))
            T.append((np.concatenate([q_[0] for q_ in qs]), np.concatenate([q_[1] for q_ in qs])))
    pd, pn = f'assets/plants/twig_{kind}_data.png', f'assets/plants/twig_{kind}_nor.png'
    save_img('td_' + kind, D, pd, True)
    save_img('tn_' + kind, Nm, pn, True)
    _cards[kind] = (T, pd, pn)
    return _cards[kind]


FARC = dict(huai=1.13, yu=1.24, liu=1.11)  # Measured difference in mean brightness between the near and far versions


def far(name, kind, d, loc=(0, 0, 0)):
    """Distant version: under thirty thousand triangles. Keep only branches of 1.2 cm and up; leaves are crossed cards flattened from each twig of the near version, placed at the same position and orientation."""
    P, R, CH = d['P'], d['R'], d['CH']
    rng = np.random.default_rng(5)
    g = Geo()
    for ci, cc in enumerate(CH):
        rr = R[cc].copy()
        if ci:
            rr[0] = rr[1]
        k = rr > 0.011
        if k.sum() < 2:
            continue
        Q = P[cc][k]
        rr = rr[k]
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = int(np.clip(L / (0.35 if rr[0] > 0.06 else 0.55), 2, 14))
        q = smooth_path(Q, n) if len(Q) > 2 else Q
        n = len(q)
        r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(rr)), rr)
        if ci == 0:
            z = q[:, 2]
            r = r + R[0] * 0.0 + d['r0'] * 0.35 * np.exp(-np.maximum(z, 0) / 0.25)
            r = np.where(z < 1.2, np.maximum(r, d['r0']), r)
        K = 10 if rr[0] > 0.12 else 5 if rr[0] > 0.03 else 3
        tube(
            g,
            q,
            r,
            K,
            uvs=(max(1, round(2 * pi * rr[0] / 0.8)), 0.9),
            mat=1,
            cav=-0.42,
            rad=np.maximum(r, 0.03),
            tint=0.5,
        )
    wood = g.tris()
    T, pd, pn = twig_cards(kind)
    X, rot, Sc, idx = d['X'], d['rot'], d['Sc'], d['idx']
    N = len(X)
    ns = 2 if kind == 'liu' else 1
    m = min((29700 - wood) // (2 * ns), 2 * N)
    pick = np.sort(rng.permutation(2 * N)[:m])
    up = min(math.sqrt(2 * N / m), 1.4)
    V = []
    U = []
    for k in pick:
        j, s_ = divmod(int(k), 2)
        c, uv = T[idx[j] * 2 + s_]
        M = rotz(rot[j, 2]) @ roty(rot[j, 1]) @ rotx(rot[j, 0])
        V.append(c * Sc[j] * up @ M.T + X[j])
        U.append(uv)
    rn = rng.uniform(0, 1, 2 * N)
    g.add(
        np.concatenate(V),
        np.arange(sum(map(len, V))).reshape(-1, 4),
        uv=np.concatenate(U),
        mat=0,
        rnd=np.concatenate([np.full(len(v), rn[k // 2]) for k, v in zip(pick, V)]),
    )
    c = coll(name + '_far')
    f = FARC[kind]
    me = g.mesh(
        name + '_far',
        (
            _mat(
                'lf_' + kind,
                lambda: mat_leaf(
                    {k: tuple(q * f for q in v) for k, v in LEAF[kind].items()}, 'M_leaf_%s_far' % kind, card=(pd, pn)
                ),
            ),
            _m['bark_' + kind],
        ),
        uv2=True,
    )
    obj(name + '_far', me, c)
    print(
        name + '_far',
        g.tris(),
        'triangles, of which wood',
        wood,
        '; cards',
        m,
        '/',
        2 * N,
        'scale',
        round(up, 2),
        flush=True,
    )


# ==================== Grass ====================
def blade(g, p, az, L, W, el=1.3, curl=0.9, seg=8, fold=0.5, mat=0, rng=None, kink=0.0, **at):
    """One grass blade: upright at the base, drooping at the tip, folded along the midrib. el=starting elevation, curl=total bend"""
    t = np.linspace(0, 1, seg)
    a = el - curl * t**1.5
    a = np.where(t > 0.55, a - kink, a)
    aw = rng.normal(0, 0.25) * t if rng is not None else 0 * t
    d = np.stack([np.cos(a) * np.cos(az + aw), np.cos(a) * np.sin(az + aw), np.sin(a)], -1)
    x = np.concatenate([[np.zeros(3)], np.cumsum((d[1:] + d[:-1]) / 2 * L / (seg - 1), axis=0)]) + p
    side = nrm(
        np.cross(
            d,
            np.stack([np.cos(az + aw), np.sin(az + aw), 0 * t], -1) * np.sin(a)[:, None] * -1
            + np.array([0, 0, 1.0]) * np.cos(a)[:, None]
            + 1e-6,
        )
    )
    up = np.cross(side, d)
    w = W / 2 * np.minimum(1, (0.55 + 1.6 * t)) * np.clip((1 - t) * 2.2, 0, 1) ** 0.7
    w[-1] = W * 0.02
    f = fold * (1 - t * 0.6)
    tw = (rng.normal(0, 0.5) if rng is not None else 0) * t
    ca, sa = np.cos(tw)[:, None], np.sin(tw)[:, None]
    side, up = side * ca + up * sa, up * ca - side * sa
    l = x + side * (w * np.cos(f))[:, None] + up * (w * np.sin(f))[:, None]
    r = x - side * (w * np.cos(f))[:, None] + up * (w * np.sin(f))[:, None]
    V = np.stack([l, x, r], 1).reshape(-1, 3)
    uv = np.stack([np.tile([0, 0.5, 1], seg), np.repeat(t, 3)], -1)
    g.add(V, grid_faces(seg, 3), uv=uv, mat=mat, **at)


def tuft(
    g,
    rng,
    c=(0, 0),
    n=40,
    L=(0.10, 0.28),
    W=(0.002, 0.0045),
    spread=0.05,
    el=(0.75, 1.5),
    curl=(0.3, 1.5),
    dry=0.12,
    mat=0,
    lean=(0, 0),
    **at,
):
    for _ in range(n):
        a = rng.uniform(0, 2 * pi)
        q = spread * math.sqrt(rng.uniform())
        p = np.array([c[0] + q * math.cos(a), c[1] + q * math.sin(a), -0.006])
        az = a + rng.normal(0, 0.7)
        l = rng.uniform(*L) * (1 - 0.35 * q / max(spread, 1e-6))
        d = rng.uniform() < dry
        blade(
            g,
            p,
            az + lean[1],
            l,
            rng.uniform(*W),
            el=np.clip(rng.uniform(*el) - 0.35 * q / spread, 0.15, 1.55),
            curl=rng.uniform(*curl),
            rng=rng,
            kink=rng.uniform(0.3, 1.2) if rng.uniform() < 0.14 else 0,
            mat=mat,
            lv=rng.uniform(),
            yg=rng.uniform(0, 0.5),
            dry=rng.uniform(0.6, 1) if d else rng.uniform(0, 0.10),
            **at,
        )


def setaria(g, rng, p=(0, 0, 0), H=0.45, az=0.0, ripe=0.2):
    """One foxtail grass plant: stem, leaves at the nodes, fuzzy head"""
    n = 14
    t = np.linspace(0, 1, n)
    lean = rng.uniform(0.05, 0.30)
    a = 1.5 - lean - rng.uniform(0.1, 0.5) * t**2
    ax = np.stack(
        [np.cumsum(np.cos(a)) * math.cos(az), np.cumsum(np.cos(a)) * math.sin(az), np.cumsum(np.sin(a))], -1
    ) / n * H + np.asarray(p)
    ax[0, 2] -= 0.01
    lv = rng.uniform()
    tube(g, ax, np.linspace(0.0014, 0.0007, n), 5, mat=1, lv=lv, yg=0.35, dry=ripe * 0.6)
    for s in np.linspace(0.12, 0.72, rng.integers(3, 6)):
        i = int(s * (n - 1))
        blade(
            g,
            ax[i],
            az + rng.uniform(0, 6.28),
            H * rng.uniform(0.28, 0.48),
            rng.uniform(0.006, 0.010),
            el=rng.uniform(0.9, 1.3),
            curl=rng.uniform(0.6, 1.7),
            rng=rng,
            lv=lv,
            yg=0.3,
            dry=rng.uniform(0.5, 1) if s < 0.25 else rng.uniform(0, 0.3),
        )
    L = rng.uniform(0.040, 0.075)
    m = 12
    u = np.linspace(0, 1, m)
    b = a[-1] - rng.uniform(0.2, 1.5) * u
    sp = (
        ax[-1]
        + np.stack([np.cumsum(np.cos(b)) * math.cos(az), np.cumsum(np.cos(b)) * math.sin(az), np.cumsum(np.sin(b))], -1)
        / m
        * L
    )
    T, A, B = frames(sp)
    k = 150
    q = rng.uniform(0, 1, k)
    th = rng.uniform(0, 2 * pi, k)
    f = lambda X, q: np.stack([np.interp(q, u, X[:, j]) for j in range(3)], -1)
    prof = np.sin(pi * np.clip(q * 0.9 + 0.07, 0, 1)) ** 0.45
    o = np.cos(th)[:, None] * f(A, q) + np.sin(th)[:, None] * f(B, q)
    tt = f(T, q)
    c = f(sp, q) + o * (0.0026 * prof)[:, None]
    ax_ = nrm(o * 0.7 + tt)
    s1 = nrm(np.cross(ax_, tt))
    s2 = np.cross(ax_, s1)
    r = 0.0010 * rng.uniform(0.8, 1.2, k)[:, None]
    V = np.stack([c - ax_ * r, c + s1 * r, c + s2 * r, c - s1 * r, c - s2 * r, c + ax_ * r * 2.1], 1).reshape(-1, 3)
    F = np.array([[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4], [5, 1, 2], [5, 2, 3], [5, 3, 4], [5, 4, 1]])
    g.add(V, (np.arange(k)[:, None, None] * 6 + F).reshape(-1, 3), mat=1, lv=lv, yg=1.0, dry=ripe)
    k = 620
    q = rng.uniform(0, 1, k)
    th = rng.uniform(0, 2 * pi, k)
    prof = np.sin(pi * np.clip(q * 0.9 + 0.07, 0, 1)) ** 0.45
    o = np.cos(th)[:, None] * f(A, q) + np.sin(th)[:, None] * f(B, q)
    tt = f(T, q)
    d = nrm(o + tt * rng.uniform(0.3, 1.1, k)[:, None] + rng.normal(0, 0.15, (k, 3)))
    c = f(sp, q) + o * (0.0024 * prof)[:, None]
    l = rng.uniform(0.006, 0.0105, k)[:, None]
    s = nrm(np.cross(d, o)) * 0.00011
    g.add(
        np.stack([c - s, c + s, c + d * l], 1).reshape(-1, 3),
        np.arange(3 * k).reshape(-1, 3),
        mat=2,
        lv=np.repeat(rng.uniform(0, 1, k), 3),
        dry=ripe,
        yg=0,
    )


def plantain(g, rng, c=(0, 0), S=1.0):
    """Plantain: ground-hugging rosette + thin spikes"""
    n = int(rng.integers(7, 12))
    a0 = rng.uniform(0, 6.28)
    for i in range(n):
        az = a0 + i * 2.4 + rng.normal(0, 0.2)
        f = rng.uniform(0.6, 1.1) * S
        lp = 0.045 * f
        L = 0.095 * f
        W = 0.055 * f * rng.uniform(0.85, 1.1)
        el = rng.uniform(0.15, 0.75) * (1 - 0.5 * i / n) + 0.1
        V, F, uv = leaflet(
            rng, L, W, fold=rng.uniform(0.10, 0.4), curl=rng.uniform(0.4, 1.1), shape='oval', seg=10, wave=0.035
        )
        M = rotz(az) @ roty(-el * 0.75) @ rotx(rng.normal(0, 0.15))
        b = np.array([c[0], c[1], 0.002])
        d = rotz(az) @ roty(-el) @ np.array([lp, 0, 0])
        tube(g, np.array([b, b + d * 0.5 + [0, 0, 0.002], b + d]), [0.0018, 0.0015, 0.0016], 5, mat=1, lv=0.5, yg=0.3)
        g.add(
            V @ M.T + b + d * 0.97,
            F,
            uv=uv,
            mat=3,
            lv=rng.uniform(),
            yg=rng.uniform(0, 0.35),
            dry=rng.uniform(0.5, 1) if rng.uniform() < 0.10 else rng.uniform(0, 0.2),
        )
    for _ in range(int(rng.integers(1, 5))):
        az = rng.uniform(0, 6.28)
        H = rng.uniform(0.10, 0.20) * S
        t = np.linspace(0, 1, 9)
        a = rng.uniform(0.9, 1.3) + t * 0.35
        ax = np.stack([np.cos(a) * math.cos(az), np.cos(a) * math.sin(az), np.sin(a)], -1).cumsum(0) / 9 * H + [
            c[0],
            c[1],
            0,
        ]
        tube(g, ax, 0.0009, 5, mat=1, lv=0.5, yg=0.4)
        k = 110
        q = rng.uniform(0.45, 1, k)
        th = rng.uniform(0, 6.28, k)
        T, A, B = frames(ax)
        f = lambda X: np.stack([np.interp(q, t, X[:, j]) for j in range(3)], -1)
        o = np.cos(th)[:, None] * f(A) + np.sin(th)[:, None] * f(B)
        p = f(ax) + o * 0.0016
        r = 0.0011
        s1 = nrm(np.cross(o, f(T)))
        V = np.stack([p - s1 * r - f(T) * r, p + s1 * r - f(T) * r, p + f(T) * r * 1.6, p + o * r * 1.5], 1).reshape(
            -1, 3
        )
        g.add(
            V,
            (np.arange(k)[:, None, None] * 4 + np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])).reshape(-1, 3),
            mat=1,
            lv=0.3,
            yg=0.1,
            dry=rng.uniform(0.1, 0.7),
        )


def goosefoot(g, rng, c=(0, 0), H=0.35):
    """Upright weed like goosefoot: alternate rhombic leaves, small dense ones at the top, white bloom on undersides and young tips"""

    def shoot(p, az, el, H, d):
        n = 12
        t = np.linspace(0, 1, n)
        a = el + (1.45 - el) * t**0.8 + rng.normal(0, 0.04, n)
        ax = np.stack([np.cos(a) * math.cos(az), np.cos(a) * math.sin(az), np.sin(a)], -1).cumsum(0) / n * H + p
        tube(g, ax, np.linspace(0.0024, 0.0009, n) * (1 if d == 0 else 0.6), 5, mat=1, lv=rng.uniform(), yg=0.2)
        k = int(H / 0.017)
        for i in range(k):
            s = 0.12 + 0.88 * i / (k - 1)
            q = np.array([np.interp(s, t, ax[:, j]) for j in range(3)])
            z = i * 2.4 + rng.normal(0, 0.3)
            f = (1.05 - 0.78 * s**1.6) * rng.uniform(0.75, 1.15) * (1 if d == 0 else 0.7)
            lp = 0.022 * f
            e = rng.uniform(0.1, 0.7) + 0.5 * s
            V, F, uv = leaflet(
                rng, 0.050 * f, 0.034 * f, fold=rng.uniform(0.1, 0.5), curl=rng.uniform(0.2, 0.9), seg=7, wave=0.06
            )
            M = rotz(z) @ roty(-e * 0.4) @ rotx(rng.normal(0, 0.2))
            dv = rotz(z) @ roty(-e) @ np.array([lp, 0, 0])
            tube(g, np.array([q, q + dv * 0.5, q + dv]), 0.0006, 4, mat=1, lv=0.5, yg=0.3)
            g.add(
                V @ M.T + q + dv,
                F,
                uv=uv,
                mat=3,
                lv=rng.uniform(),
                yg=float(sstep(0.7, 1, s)),
                dry=rng.uniform(0.4, 1) if rng.uniform() < 0.05 + 0.15 * (s < 0.25) else rng.uniform(0, 0.15),
            )
            if d == 0 and 0.15 < s < 0.6 and rng.uniform() < 0.3:
                shoot(q, z, 0.7, H * rng.uniform(0.2, 0.42), 1)

    shoot(np.array([c[0], c[1], -0.006]), rng.uniform(0, 6.28), 1.3, H, 0)


def orostachys(g, rng, c=(0, 0), S=1.0, spike=0.0, dry=0.0):
    """Orostachys: fleshy pointed leaves in a rosette, sending up a tapering spike before flowering"""
    n = int(46 + 60 * spike)
    for i in range(n):
        az = i * 2.39996
        q = 1 - i / n
        H = 0.012 + spike * S * 0.13 * (i / n) ** 1.25
        L = (0.007 + 0.021 * q**0.8) * S * rng.uniform(0.85, 1.12) * (1 - 0.35 * spike * (i / n))
        el = (0.12 + 1.15 * (1 - q)) if not spike else 0.15 + 0.75 * (1 - q) ** 2
        r = 0.0021 * S * (0.55 + 0.6 * q)
        K = 5
        t = np.array([0, 0.35, 0.75, 1.0])
        rr = r * np.array([0.7, 1.0, 0.72, 0.06])
        a = el + 0.5 * t
        x = np.stack([np.cos(a) * math.cos(az), np.cos(a) * math.sin(az), np.sin(a)], -1) * (t * L)[:, None] + np.array(
            [c[0], c[1], H * S if not spike else H]
        )
        tube(
            g,
            x,
            rr,
            K,
            mat=4,
            lv=rng.uniform(),
            yg=np.array([0, 0.1, 0.5, 1.0]),
            dry=np.clip(dry + rng.uniform(-0.1, 0.2) + 0.5 * (q > 0.85), 0, 1),
        )
    if spike:
        tube(g, np.array([[c[0], c[1], -0.004], [c[0], c[1], 0.13 * S * spike]]), 0.0025 * S, 6, mat=4, lv=0.5, dry=dry)


def straw(g, rng, n, area, L=(0.04, 0.22), h=0.02, cen=(0, 0), flat=True, dens=None, chaff=0):
    """Broken straw: flattened hollow tubes, some split, some kinked, lying across each other"""
    for _ in range(n):
        while True:
            p = np.array([rng.uniform(-1, 1) * area[0], rng.uniform(-1, 1) * area[1]])
            if dens is None or rng.uniform() < dens(p):
                break
        l = rng.uniform(*L) * rng.uniform(0.4, 1)
        az = rng.uniform(0, 6.28)
        z = h * rng.uniform(0, 1) ** 1.6 + 0.0018
        tl = rng.normal(0, 0.06) + (h > 0.05) * rng.normal(0, 0.16)
        t = np.linspace(-0.5, 0.5, 5)
        b = rng.normal(0, 0.12)
        k = rng.uniform(-0.35, 0.35) if rng.uniform() < 0.3 else 0
        x = np.stack(
            [
                t * l,
                b * l * t**2 + np.maximum(t, 0) * k * l,
                np.maximum(z + tl * t * l + rng.normal(0, 0.001, 5), 0.0014),
            ],
            -1,
        )
        x[:, :2] = x[:, :2] @ rotz(az)[:2, :2].T + p + np.asarray(cen)
        r = rng.uniform(0.0007, 0.0018)
        tube(g, x, r, 5, mat=5, uvs=(1, 8), lv=rng.uniform(), dry=rng.uniform(0.3, 1), yg=float(rng.uniform() < 0.08))
    if chaff:
        k = chaff
        p = []
        while len(p) < k:
            q = rng.uniform(-1, 1, 2) * area
            if dens is None or rng.uniform() < dens(q):
                p.append(q)
        p = np.array(p) + np.asarray(cen)
        a = rng.uniform(0, 6.28, k)
        l = rng.uniform(0.003, 0.014, k)
        w = rng.uniform(0.0008, 0.0024, k)
        d = np.stack([np.cos(a), np.sin(a), rng.normal(0, 0.15, k)], -1)
        s = np.stack([-np.sin(a), np.cos(a), rng.normal(0, 0.3, k)], -1)
        c = np.concatenate([p, rng.uniform(0.0012, 0.004, k)[:, None]], 1)
        V = np.stack(
            [
                c - d * l[:, None] / 2 - s * w[:, None] / 2,
                c + d * l[:, None] / 2 - s * w[:, None] / 2,
                c + d * l[:, None] / 2 + s * w[:, None] / 2,
                c - d * l[:, None] / 2 + s * w[:, None] / 2,
            ],
            1,
        ).reshape(-1, 3)
        g.add(
            V,
            np.arange(4 * k).reshape(-1, 4),
            mat=5,
            lv=np.repeat(rng.uniform(0, 1, k), 4),
            dry=np.repeat(rng.uniform(0.3, 1, k), 4),
            yg=0,
        )


GR = dict(top=(0.058, 0.108, 0.034), yng=(0.098, 0.160, 0.050), back=(0.100, 0.135, 0.060), thru=(0.115, 0.215, 0.045))
BR = dict(top=(0.060, 0.098, 0.042), yng=(0.105, 0.140, 0.070), back=(0.120, 0.150, 0.095), thru=(0.110, 0.190, 0.045))


def mat_grass(name):
    m, n = material(name)
    uv = n('ShaderNodeSeparateXYZ', i={0: n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]})
    u, v = uv.outputs[0], uv.outputs[1]
    lv, yg, dry = n.attr('lv'), n.attr('yg'), n.attr('dry')
    st = n.m('MULTIPLY', n.m('ADD', n.m('SINE', n.m('MULTIPLY', u, 60)), 1), 0.5)
    rib = n.ramp(n.m('ABSOLUTE', n.m('SUBTRACT', u, 0.5)), 0.07, 0.01)
    gr = n.mix(n.m('MAXIMUM', yg, 0), GR['top'], GR['yng'])
    gr = n.hsv(gr, n.ramp(lv, 0, 1, 0.48, 0.515, False), 0.9, n.ramp(lv, 0, 1, 0.75, 1.3, False))
    gr = n.mix(n.m('MULTIPLY', rib, 0.5), gr, (0.20, 0.24, 0.10))
    gr = n.mix(n.ramp(st, 0.3, 1, 0, 0.22), gr, (0.15, 0.19, 0.09))
    sc = n.mix(lv, (0.42, 0.335, 0.185), (0.30, 0.225, 0.125))
    d2 = n.m('ADD', dry, n.m('MULTIPLY', n.ramp(v, 0.68, 1.0), n.ramp(lv, 0.35, 1.0, 0.0, 0.6)), clamp=True)
    col = n.mix(d2, gr, sc)
    th = n.mix(d2, GR['thru'], (0.36, 0.25, 0.10))
    p = n(
        'ShaderNodeBsdfPrincipled',
        i={'Base Color': n.mix(1.0, col, (1.5, 1.5, 1.5), 'MULTIPLY'), 'Roughness': 0.55, 'Specular IOR Level': 0.35},
    )
    t = n('ShaderNodeBsdfTranslucent', i={'Color': n.mix(1.0, th, (1.6, 1.6, 1.6), 'MULTIPLY')})
    finish(n, n('ShaderNodeMixShader', i={0: 0.36, 1: p, 2: t}))
    return m


def mat_simple(name, fn, rough=0.7, spec=0.3, sss=0, trans=0.0):
    m, n = material(name)
    col = fn(n)
    p = n('ShaderNodeBsdfPrincipled', i={'Base Color': col, 'Roughness': rough, 'Specular IOR Level': spec})
    if sss:
        p.inputs['Subsurface Weight'].default_value = sss
        p.inputs['Subsurface Radius'].default_value = (0.002, 0.003, 0.001)
        p.inputs['Subsurface Scale'].default_value = 1.0
    if trans:
        p = n('ShaderNodeMixShader', i={0: trans, 1: p, 2: n('ShaderNodeBsdfTranslucent', i={'Color': col})})
    finish(n, p)
    return m


def weed_mats():
    return [
        _mat('grass', lambda: mat_grass('M_grass')),
        _mat(
            'wstalk',
            lambda: mat_simple(
                'M_weed_stalk',
                lambda n: n.mix(
                    n.attr('dry'), n.mix(n.attr('yg'), (0.13, 0.155, 0.07), (0.20, 0.255, 0.10)), (0.36, 0.28, 0.15)
                ),
            ),
        ),
        _mat(
            'awn',
            lambda: mat_simple(
                'M_awn',
                lambda n: n.mix(
                    n.attr('dry'), n.mix(n.attr('lv'), (0.34, 0.40, 0.19), (0.42, 0.42, 0.26)), (0.50, 0.40, 0.24)
                ),
                0.5,
                0.4,
                trans=0.4,
            ),
        ),
        _mat('broad', lambda: mat_leaf(BR, 'M_weed_leaf', vein=5.0, dust=0.24)),
        _mat(
            'succ',
            lambda: mat_simple(
                'M_wasong',
                lambda n: n.mix(
                    n.attr('dry'),
                    n.mix(
                        n.attr('yg'), n.mix(n.attr('lv'), (0.20, 0.26, 0.17), (0.26, 0.30, 0.21)), (0.36, 0.20, 0.15)
                    ),
                    n.mix(n.attr('lv'), (0.24, 0.16, 0.10), (0.34, 0.25, 0.16)),
                ),
                0.55,
                0.35,
                sss=0.25,
            ),
        ),
        _mat(
            'straw',
            lambda: mat_simple(
                'M_straw',
                lambda n: n.mix(
                    n.attr('yg'),
                    n.mix(
                        n.ramp(n.attr('dry'), 0.2, 1),
                        n.mix(n.attr('lv'), (0.50, 0.40, 0.21), (0.60, 0.49, 0.28)),
                        n.mix(n.attr('lv'), (0.32, 0.255, 0.155), (0.42, 0.34, 0.22)),
                    ),
                    (0.22, 0.27, 0.10),
                ),
                0.5,
                0.45,
                trans=0.12,
            ),
        ),
    ]


def ph_model(id):
    """Poly Haven scanned plants: each small plant becomes its own object on import"""
    a = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{MOD}/{id}/{id}.gltf')
    new = [o for o in bpy.data.objects if o not in a]
    out = sorted([o for o in new if o.type == 'MESH'], key=lambda o: o.name)
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
    return out


def lift(L):
    """The scanned plants' albedo is too dark: brighten, desaturate, add a little translucency"""
    for m in {m for o in L for m in o.data.materials}:
        nt = m.node_tree
        n = NT(nt)
        b = next(x for x in nt.nodes if x.type == 'BSDF_PRINCIPLED')
        k = b.inputs['Base Color']
        src = k.links[0].from_socket
        sp = n('ShaderNodeSeparateColor', i={0: src})
        fl = n.ramp(n.m('SUBTRACT', sp.outputs[0], sp.outputs[1]), 0.03, 0.12)
        c = n.mix(fl, n.hsv(src, 0.5, 0.88, 1.75), src)
        nt.links.new(c, k)
        b.inputs['Specular IOR Level'].default_value = 0.3
        o = next(x for x in nt.nodes if x.type == 'OUTPUT_MATERIAL')
        s0 = o.inputs[0].links[0].from_socket
        t = n('ShaderNodeBsdfTranslucent', i={'Color': n.mix(fl, n.hsv(src, 0.49, 1.05, 2.6), src)})
        a = b.inputs['Alpha']
        mx = n('ShaderNodeMixShader', i={0: 0.3, 1: s0, 2: t})
        if a.links:
            tr = n('ShaderNodeBsdfTransparent')
            al = a.links[0].from_socket
            mx = n('ShaderNodeMixShader', i={0: al, 1: tr, 2: mx})
        nt.links.new(mx.outputs[0], o.inputs[0])


def put(src, col, name, loc, rz=0.0, s=1.0):
    o = bpy.data.objects.new(name, src.data)
    o.matrix_world = __import__('mathutils').Matrix.LocRotScale(
        loc, __import__('mathutils').Euler((0, 0, rz)), (s,) * 3
    )
    col.objects.link(o)
    return o


def weeds():
    R = lambda k: np.random.default_rng(k)
    ms = weed_mats()

    def done(name, g, extra=None):
        c = coll(name)
        obj(name, g.mesh(name, ms), c)
        print(name, g.tris(), 'triangles', flush=True)
        return c

    # 01 Foxtail grass clump
    r = R(1)
    g = Geo()
    for i in range(11):
        setaria(
            g,
            r,
            (r.normal(0, 0.05), r.normal(0, 0.05), 0),
            H=r.uniform(0.28, 0.55),
            az=r.uniform(0, 6.28),
            ripe=r.uniform(0, 0.45),
        )
    tuft(g, r, n=95, L=(0.10, 0.30), W=(0.003, 0.007), spread=0.07, dry=0.2)
    done('W_weed_01', g)
    # 02 Two or three plantains
    r = R(2)
    g = Geo()
    plantain(g, r, (0, 0), 1.15)
    plantain(g, r, (0.17, 0.06), 0.8)
    plantain(g, r, (-0.10, 0.14), 0.6)
    tuft(g, r, (0.06, 0.12), 18, (0.05, 0.12), (0.0015, 0.003), 0.04)
    done('W_weed_02', g)
    # 03 Dandelion: built separately from the scan below; 04 goosefoot
    r = R(4)
    g = Geo()
    goosefoot(g, r, (0, 0), 0.42)
    goosefoot(g, r, (0.09, 0.05), 0.27)
    goosefoot(g, r, (-0.08, 0.07), 0.20)
    tuft(g, r, (0, 0.02), 24, (0.06, 0.16), (0.002, 0.004), 0.09, dry=0.35)
    done('W_weed_04', g)
    # 05 Strip along the wall foot: 1.2 m along X, backing +Y
    r = R(5)
    g = Geo()
    for i in range(24):
        x = r.uniform(-0.6, 0.6)
        tuft(
            g,
            r,
            (x, -abs(r.normal(0, 0.03))),
            int(r.integers(14, 60)),
            (0.05, 0.10 + 0.16 * r.uniform()),
            (0.0018, 0.0045),
            r.uniform(0.02, 0.05),
            dry=r.uniform(0.1, 0.5),
            el=(0.7, 1.45),
        )
    for x in (-0.47, 0.12, 0.5):
        goosefoot(g, r, (x, -0.03), r.uniform(0.14, 0.34))
    for x in (-0.2, 0.33):
        plantain(g, r, (x, -0.08), r.uniform(0.5, 0.85))
    for i in range(5):
        setaria(
            g,
            r,
            (r.uniform(-0.55, 0.55), -0.02, 0),
            H=r.uniform(0.2, 0.42),
            az=r.uniform(3.4, 6.0),
            ripe=r.uniform(0, 0.6),
        )
    straw(g, r, 26, (0.6, 0.07), L=(0.03, 0.12), h=0.01, cen=(0, -0.05))
    done('W_weed_05', g)
    # 06 Low trampled turf
    r = R(6)
    g = Geo()
    for i in range(46):
        a = r.uniform(0, 6.28)
        q = 0.28 * math.sqrt(r.uniform())
        tuft(
            g,
            r,
            (q * math.cos(a), q * math.sin(a)),
            int(r.integers(12, 40)),
            (0.03, 0.09),
            (0.0014, 0.003),
            0.03,
            el=(0.1, 1.1),
            curl=(0.0, 0.8),
            dry=0.25,
        )
    plantain(g, r, (0.1, -0.08), 0.55)
    done('W_weed_06', g)
    # Dry grass
    r = R(11)
    g = Geo()
    tuft(g, r, n=120, L=(0.12, 0.38), W=(0.0016, 0.0038), spread=0.08, dry=1.0, curl=(0.3, 2.0), el=(0.5, 1.5))
    tuft(g, r, n=16, L=(0.08, 0.18), W=(0.002, 0.004), spread=0.06, dry=0.0)
    for i in range(9):
        a = r.uniform(0, 6.28)
        t = np.linspace(0, 1, 7)[:, None]
        e = np.array([math.cos(a) * 0.35, math.sin(a) * 0.35, 1.0]) * r.uniform(0.3, 0.5)
        tube(
            g, e * t + r.normal(0, 0.004, (7, 3)) * t, np.linspace(0.0013, 0.0006, 7), 5, mat=5, lv=r.uniform(), dry=0.6
        )
    done('W_grass_dry_01', g)
    r = R(12)
    g = Geo()
    d = lambda p: math.exp(-((p[0] / 0.42) ** 2 + (p[1] / 0.3) ** 2) * 1.6)
    straw(g, r, 820, (0.7, 0.55), L=(0.05, 0.30), h=0.07, dens=d, chaff=1100)
    for _ in range(420):
        q = r.normal(0, 1, 2) * [0.27, 0.19]
        blade(
            g,
            np.array([q[0], q[1], 0.012 + 0.06 * r.uniform() * d(q)]),
            r.uniform(0, 6.28),
            r.uniform(0.05, 0.22),
            r.uniform(0.002, 0.005),
            el=r.uniform(-0.1, 0.35),
            curl=r.uniform(-0.1, 0.7),
            rng=r,
            lv=r.uniform(),
            dry=1.0,
            yg=0,
            kink=r.uniform(-0.4, 0.4),
        )
    done('W_grass_dry_02', g)
    r = R(13)
    g = Geo()
    nz = Noise(r, 2, 1.6, 14)
    d = lambda p: float(
        np.clip(0.35 + 0.9 * nz([p])[0], 0, 1) * math.exp(-((p[0] / 0.95) ** 2 + (p[1] / 0.8) ** 2) * 1.3)
    )
    straw(g, r, 330, (1.3, 1.1), L=(0.03, 0.16), h=0.006, dens=d, chaff=1500)
    done('W_grass_dry_03', g)
    # Tile joints: 01 a patch of orostachys, 02 orostachys in spike plus dry grass, 03 grass tuft
    r = R(21)
    g = Geo()
    for i in range(9):
        orostachys(g, r, (r.normal(0, 0.055), r.normal(0, 0.045)), r.uniform(0.6, 1.25))
    tuft(g, r, n=10, L=(0.04, 0.10), W=(0.001, 0.0022), spread=0.06, dry=0.7)
    done('W_roof_01', g)
    r = R(22)
    g = Geo()
    for i in range(5):
        orostachys(
            g,
            r,
            (r.normal(0, 0.06), r.normal(0, 0.03)),
            r.uniform(0.8, 1.2),
            spike=r.uniform(0.5, 1.1),
            dry=r.choice([0.0, 0.0, 0.85]),
        )
    for i in range(4):
        orostachys(g, r, (r.normal(0, 0.07), r.normal(0, 0.04)), r.uniform(0.5, 0.8))
    tuft(g, r, n=22, L=(0.07, 0.20), W=(0.001, 0.0025), spread=0.05, dry=0.8)
    done('W_roof_02', g)
    r = R(23)
    g = Geo()
    tuft(g, r, n=70, L=(0.08, 0.26), W=(0.0014, 0.0032), spread=0.05, dry=0.45, curl=(0.4, 1.8))
    tuft(g, r, (0.09, 0.01), 26, (0.05, 0.15), (0.001, 0.0025), 0.03, dry=0.6)
    setaria(g, r, (0, 0, 0), 0.30, 1.0, 0.7)
    done('W_roof_03', g)
    # 03 Dandelion
    L = ph_model('dandelion_01')
    lift(L)
    r = R(3)
    c = coll('W_weed_03')
    print('dandelion', [(o.name, len(o.data.polygons), tuple(round(x, 2) for x in o.dimensions)) for o in L])
    xs = [(0, 0), (0.17, 0.05), (-0.12, 0.13), (0.05, -0.17), (-0.2, -0.06)]
    for i, o in enumerate(L):
        x, y = xs[i % len(xs)]
        q = put(o, c, 'W_weed_03_%d' % i, (x, y, 0), r.uniform(0, 6.28), r.uniform(0.8, 1.05))
    g = Geo()
    tuft(g, r, (0.02, 0.02), 40, (0.05, 0.14), (0.0015, 0.0035), 0.16, dry=0.25)
    obj('W_weed_03_g', g.mesh('W_weed_03_g', ms), c)


def litter():
    """Tree pit: a rim of earth trodden and loosened again, exposed broken clods, fallen leaves, twigs, last year's pods. The center is left for the trunk."""

    def mat():
        m, n = material('M_pit_soil')
        p = n('ShaderNodeTexCoord').outputs['Object']
        mp = n('ShaderNodeMapping', i={0: p, 3: (0.7, 0.7, 0.7)}).outputs[0]
        a = n.tex(ph('dirt_floor', 'diff'), mp)
        bw = n('ShaderNodeRGBToBW', i={0: a}).outputs[0]
        g = n.m('MULTIPLY', n.m('POWER', bw, 0.8), 2.6)
        c = n.mix(n.ramp(n.noise(2.2, 5, 0.6, p), 0.35, 0.65), (0.30, 0.232, 0.160), (0.235, 0.178, 0.122))
        c = n.mix(0.75, c, n('ShaderNodeCombineColor', i={0: g, 1: g, 2: g}).outputs[0], 'MULTIPLY')
        c = n.mix(n.ramp(n.attr('h'), 0.022, 0.0), c, n.mix(0.5, c, (0.30, 0.235, 0.165)))
        b = n('ShaderNodeBump', i={'Strength': 0.7, 'Distance': 0.006, 'Height': n.noise(120, 6, 0.65, p)})
        finish(
            n,
            n(
                'ShaderNodeBsdfPrincipled',
                i={'Base Color': c, 'Roughness': 0.95, 'Specular IOR Level': 0.15, 'Normal': b},
            ),
        )
        return m

    ms = [
        _mat('leaf_huai', lambda: None)
        or bpy.data.materials.get('M_leaf_huai')
        or mat_leaf(LEAF['huai'], 'M_leaf_huai'),
        bpy.data.materials.get('M_stalk_huai') or mat_stalk('M_stalk_huai'),
        _mat('soil', mat),
        _mat('straw', lambda: weed_mats()[5]),
        _mat(
            'pod',
            lambda: mat_simple(
                'M_pod', lambda n: n.mix(n.attr('lv'), (0.17, 0.105, 0.05), (0.27, 0.19, 0.09)), 0.6, 0.35
            ),
        ),
        _mat(
            'tw',
            lambda: mat_simple(
                'M_twig_dead', lambda n: n.mix(n.attr('lv'), (0.20, 0.165, 0.125), (0.31, 0.27, 0.22)), 0.9, 0.1
            ),
        ),
    ]
    for name, seed, rad, nl in (('T_litter_01', 31, 1.0, 1500), ('T_litter_02', 47, 1.25, 800)):
        r = np.random.default_rng(seed)
        g = Geo()
        n1 = Noise(r, 2, 1.1, 16)
        n2 = Noise(r, 2, 7, 22)
        n3 = Noise(r, 2, 26, 30)
        nr, na = 150, 420
        q = np.linspace(0.12, 1.42, nr) * rad
        a = np.linspace(0, 2 * pi, na, endpoint=False)
        Q, A = np.meshgrid(q, a, indexing='ij')
        X = np.stack([Q * np.cos(A), Q * np.sin(A)], -1).reshape(-1, 2)

        def hgt(X):
            d = np.linalg.norm(X, axis=1) / rad * (1 + 0.13 * n1(X / rad) + 0.05 * n2(X * 0.6) + 0.022 * n3(X * 0.7))
            an = 0.55 + 0.45 * n1(X / rad * 0.8 + 3)
            return (
                0.016
                + 0.060 * np.exp(-(((d - 0.88) / 0.13) ** 2)) * np.clip(an + 0.25, 0.15, 1.2)
                + 0.007 * n2(X) * np.exp(-(((d - 0.8) / 0.5) ** 2))
                + 0.0028 * n3(X)
                - 0.055 * sstep(1.02, 1.32, d)
            )

        z = hgt(X)
        g.add(np.concatenate([X, z[:, None]], 1), grid_faces(nr, na, True), mat=2, h=z)
        # Clods
        for _ in range(620):
            a_ = r.uniform(0, 6.28)
            d = rad * np.clip(r.normal(0.9, 0.16), 0.3, 1.25)
            s = float(np.clip(r.lognormal(-5.35, 0.62), 0.002, 0.026))
            u = nrm(r.normal(size=(26, 3)))
            p = np.array([d * math.cos(a_), d * math.sin(a_)])
            zz = hgt(p[None])[0]
            if zz < 0:
                continue
            K = 11
            lat = np.linspace(0, pi, 8)
            lo = np.arange(K) * 2 * pi / K
            V = np.stack(
                [
                    np.outer(np.sin(lat), np.cos(lo)),
                    np.outer(np.sin(lat), np.sin(lo)),
                    np.outer(np.cos(lat), np.ones(K)),
                ],
                -1,
            ).reshape(-1, 3)
            nn = Noise(r, 3, 1.5, 10)
            V = V * (1 + 0.55 * nn(V))[:, None] * [1, r.uniform(0.6, 1), r.uniform(0.45, 0.8)] * s
            V = V @ rotz(r.uniform(0, 6.28)).T
            g.add(V + [p[0], p[1], zz + s * 0.25], grid_faces(8, K, True), mat=2, h=0.05)
        # Fallen leaves: gathered inside the rim and in the lee
        k = 0
        while k < nl:
            a_ = r.uniform(0, 6.28)
            d = rad * r.uniform(0.25, 1.38)
            p = np.array([d * math.cos(a_), d * math.sin(a_)])
            w = (
                0.25
                + math.exp(-(((d / rad - 0.68) / 0.16) ** 2))
                + 0.5 * (d > rad) * math.exp(-(((d / rad - 1.12) / 0.1) ** 2))
            ) * np.clip(0.55 + 0.8 * n1(p[None] / rad * 1.7 + 7)[0], 0.04, 1)
            if r.uniform() > w:
                continue
            k += 1
            zz = max(hgt(p[None])[0], 0)
            dry = r.uniform(0.55, 1) if r.uniform() < 0.86 else r.uniform(0, 0.45)
            if r.uniform() < 0.03:
                c = compound(r, L=r.uniform(0.12, 0.2), n=int(r.integers(3, 7)), young=r.uniform(0, 0.8), dry=dry)
                g.merge(
                    c, rotz(r.uniform(0, 6.28)) @ rotx(r.choice([0, pi]) + r.normal(0, 0.12)), (p[0], p[1], zz + 0.012)
                )
                continue
            f = r.uniform(0.55, 1.08)
            V, F, uv = leaflet(
                r,
                0.045 * f,
                0.021 * f * r.uniform(0.6, 1.1),
                fold=float(np.clip(r.normal(0.10, 0.28), -0.5, 1.1)),
                curl=float(np.clip(r.normal(0.15, 0.55 if dry > 0.5 else 0.25), -1.2, 1.9)),
                seg=9,
                wave=0.10 if dry > 0.5 else 0.04,
                twist=r.normal(0, 0.35),
            )
            M = (
                rotz(r.uniform(0, 6.28))
                @ roty(r.normal(0, 0.18))
                @ rotx((pi if r.uniform() < 0.5 else 0) + r.normal(0, 0.2))
            )
            V = V @ M.T
            V[:, 2] -= V[:, 2].min()
            g.add(
                V + [p[0], p[1], zz + 0.001 + 0.003 * r.uniform()],
                F,
                uv=uv,
                lv=r.uniform(),
                yg=r.uniform(0, 0.9),
                dry=dry,
            )
        for _ in range(46):  # Twigs
            a_ = r.uniform(0, 6.28)
            d = rad * r.uniform(0.3, 1.3)
            L = r.uniform(0.04, 0.24)
            m = 7
            t = np.linspace(0, 1, m)
            h = r.uniform(0, 6.28) + np.cumsum(r.normal(0, 0.22, m))
            x = np.stack(
                [d * math.cos(a_) + np.cumsum(np.cos(h)) * L / m, d * math.sin(a_) + np.cumsum(np.sin(h)) * L / m], -1
            )
            zz = np.maximum(hgt(x), 0)
            x = np.concatenate([x, (zz.max() * 0.5 + zz * 0.5 + 0.003)[:, None]], 1)
            tube(g, x, np.linspace(1, 0.55, m) * r.uniform(0.0011, 0.0034), 5, mat=5, lv=r.uniform(), cap=True)
        for _ in range(16):  # Old beaded pods
            a_ = r.uniform(0, 6.28)
            d = rad * r.uniform(0.35, 1.2)
            b = int(r.integers(1, 5))
            m = b * 8 + 3
            t = np.arange(m) / 8
            L = 0.014
            h = r.uniform(0, 6.28) + t * r.normal(0, 0.35)
            x = np.stack(
                [d * math.cos(a_) + np.cumsum(np.cos(h)) * L / 8, d * math.sin(a_) + np.cumsum(np.sin(h)) * L / 8], -1
            )
            zz = max(hgt(x[:1])[0], 0)
            rr = 0.0012 + 0.0032 * np.abs(np.sin(pi * t)) ** 1.3
            tube(g, np.concatenate([x, np.full((m, 1), zz + 0.004)], 1), rr, 8, mat=4, lv=r.uniform())
        k = len(g.m4)
        straw(g, r, 30, (rad, rad), L=(0.03, 0.12), h=0.012)
        g.m4[k:] = [np.full(len(m), 3) for m in g.m4[k:]]
        c = coll(name)
        obj(name, g.mesh(name, ms), c)
        print(name, g.tris(), 'triangles', flush=True)


TREES = dict(
    T_huai_01=dict(kind='huai', seed=3, H=9.6, crown=8.4, fork=2.8, dbh=0.47, lean=0.10),
    T_huai_02=dict(kind='huai', seed=17, H=10.8, crown=8.8, fork=3.3, dbh=0.58, lean=0.06, nscaf=5, nlobe=24),
    T_huai_03=dict(kind='huai', seed=29, H=8.3, crown=7.2, fork=2.5, dbh=0.37, lean=0.16, nscaf=3, nlobe=16),
    T_yu_01=dict(
        kind='yu',
        seed=41,
        H=11.0,
        crown=8.2,
        fork=3.0,
        dbh=0.50,
        lean=0.05,
        nscaf=4,
        nlobe=22,
        elev=(55, 74),
        every=0.085,
    ),
    T_yu_02=dict(
        kind='yu',
        seed=58,
        H=8.8,
        crown=7.4,
        fork=2.3,
        dbh=0.36,
        lean=0.14,
        nscaf=3,
        nlobe=16,
        elev=(46, 66),
        every=0.085,
    ),
    T_liu_01=dict(
        kind='liu',
        seed=66,
        H=9.8,
        crown=7.6,
        fork=2.4,
        dbh=0.52,
        lean=0.12,
        nscaf=4,
        nlobe=18,
        elev=(50, 72),
        every=0.16,
        dens=0.95,
        low=1.7,
        up=0.16,
    ),
)


def main(only=None):
    ok = lambda k: not only or any(k.startswith(o) for o in only)
    for k, v in TREES.items():
        if not ok(k):
            continue
        d = tree(k, **v)
        d['r0'] = v['dbh'] / 2
        far(k, v['kind'], d)
    if ok('T_litter'):
        litter()
    if ok('W_'):
        weeds()


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    a = sys.argv[sys.argv.index('--') + 1 :] if '--' in sys.argv else []
    main(a or None)
    if not a:
        save_kit('plants')

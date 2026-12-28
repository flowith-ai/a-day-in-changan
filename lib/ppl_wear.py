"""Garment pattern pieces. All follow real cutting methods of around the Tianbao era: flat straight cut, T shape, sleeves continuous with the shoulders, folds draping naturally once worn."""

import numpy as np
import math
import ppl_core as C
import ppl_cloth as K
from mathutils.bvhtree import BVHTree
from mathutils import Vector


class Rig:
    """One person's animation: per-frame Pose → body vertices; also supplies colliders, waist girth and attachment for the clothes."""

    def __init__(s, b, frames):
        s.b = b
        s.frames = frames
        s.T0 = frames[0]
        s.nofing = None
        s.puff = 0.0
        s.idx = np.where(b.isbody)[0]
        s.V = [C.skin(b, p) for p in frames]
        s.fk = [C.fk(b, p) for p in frames]
        s.F = b.F
        dom = b.W.argmax(1)
        s.dom = dom
        nm = np.array(b.bones)
        pt = np.zeros(len(b.bones), int)
        for i, x in enumerate(b.bones):
            q = x.endswith('_r')
            if any(k in x for k in ('upperarm', 'lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky')):
                pt[i] = 2 if q else 1
            elif any(k in x for k in ('thigh', 'calf', 'foot', 'ball')):
                pt[i] = 4 if q else 3
            elif x in ('neck_01', 'head'):
                pt[i] = 5
        s.vpart = pt[dom]
        s.part = s.vpart[s.F[:, 0]].astype(np.int32)
        fg = np.array([any(q in x for q in ('thumb', 'index', 'middle', 'ring', 'pinky')) for x in b.bones])
        s.nofing = fg[dom[s.F]].any(
            1
        )  # Fingers are too thin and would pierce the cuffs: the collider for upper garments has no fingers
        s.bvhT = BVHTree.FromPolygons(s.V[0].tolist(), s.F.tolist())

    def M(s, W, f):
        D, P = s.fk[f]
        h = s.b.R[:, :3, 3]
        T = P - np.einsum('nij,nj->ni', D, h)
        A = np.einsum('vn,nij->vij', W, D, optimize=True)
        return A, W @ T

    def attach(s, X):
        """Attach points from the T pose to the nearest skin; returns f->position at that frame."""
        W = s.weights(X)
        A, t = s.M(W, 0)
        L = np.einsum('vij,vj->vi', np.linalg.inv(A), X - t)

        def at(f):
            A, t = s.M(W, f)
            return np.einsum('vij,vj->vi', A, L) + t

        return at

    def weights(s, X, bones=None):
        W = np.zeros((len(X), len(s.b.bones)))
        for i, p in enumerate(X):
            co, n, t, d = s.bvhT.find_nearest(Vector(p))
            f = s.F[t]
            tri = s.V[0][f]
            u = np.array(K._cp(np.array(co), tri[0], tri[1], tri[2]))
            W[i] = u @ s.b.W[f]
        return W / np.maximum(W.sum(1, keepdims=True), 1e-9)

    def bone(s, name, f):
        D, P = s.fk[f]
        i = s.b.bi[name]
        return D[i], P[i], s.b.R[i][:3, 3]

    def collider(s, extra=None, drop=None):
        """extra: [(verts per frame, triangles, part id)] inner garments; drop: mask of body triangles covered by inner layers that no longer need collision"""
        F = s.F if drop is None else s.F[~drop]
        part = s.part if drop is None else s.part[~drop]
        V = s.V
        if (
            s.puff > 0
        ):  # Wearing trousers: inflate the whole lower body to stand for them. Using the creased trousers directly as a collider lets the front panel creep up the folds
            I = s.b.bi
            w = (
                s.b.W[:, [I[x] for x in ('pelvis', 'thigh_l', 'thigh_r', 'calf_l', 'calf_r')]].sum(1)
                + 0.5 * s.b.W[:, I['spine_01']]
            )
            V = [v + K.vnormals(v, s.F) * (s.puff * np.minimum(w, 1))[:, None] for v in V]
        if extra:
            n = len(V[0])
            Fs = [F]
            Ps = [part]
            for X, T, p in extra:
                Fs.append(T + n)
                Ps.append(p)
                n += len(X[0])
            V = [np.concatenate([V[f]] + [e[0][f] for e in extra]) for f in range(len(s.V))]
            F = np.concatenate(Fs)
            part = np.concatenate(Ps)
        return V, F.astype(np.int32), part.astype(np.int32)

    def hull(s, z, bone, half=0.02, nb=72, parts=(0, 3, 4), grow=0.0, tilt=0.0):
        """Convex-hull radius table of the body at height z (for belts and skirt waists), and a frame that follows the bone."""
        V = s.V[0]
        m = np.isin(s.vpart, parts) & s.b.isbody
        c0 = np.array([0, 0, z])
        p = V[m]
        q = p[np.abs(p[:, 2] - z) < half]
        cy = (q[:, 1].min() + q[:, 1].max()) / 2
        c = np.array([0, cy, z])
        d = q[:, :2] - c[:2]
        th = np.arange(nb) / nb * 2 * np.pi
        U = np.stack([np.cos(th), np.sin(th)], 1)
        sup = (d @ U.T).max(0)  # Support function
        r = (
            np.min(np.stack([np.roll(sup, -k) / np.cos(np.abs(k) * 2 * np.pi / nb) for k in range(-14, 15)]), 0) + grow
        )  # Polar radius of the convex hull
        T = C.rot('x', tilt)

        def mat(f):
            D, P, h = s.bone(bone, f)
            D0, P0, _ = s.bone(bone, 0)
            R = D @ D0.T @ T
            o = P + D @ D0.T @ (c - P0)
            return np.concatenate([R.T, o[None]])

        return r, mat, c


def chest(s, z):
    r, _, _ = s.hull(z, 'spine_03', parts=(0,))
    n = len(r)
    th = np.arange(n) / n * 2 * np.pi
    p = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    return np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum(), r[0]


def shoulder_top(s, x=0.085):
    V = s.V[0]
    m = s.b.isbody & (s.vpart != 5) & (np.abs(np.abs(V[:, 0]) - x) < 0.012)
    return V[m, 2].max()


def tunic(
    s,
    h=0.011,
    length=None,
    hem=0.30,
    ease=0.30,
    under=0.25,
    cuff=0.095,
    sleeve=0.012,
    hem_w=None,
    slit=None,
    neck=(0.068, 0.075, 0.018),
    neck_open=0.0,
    slope=C.SLOPE,
    sleeve_len=None,
    flare_from=None,
    top=0.012,
    lift=0.0,
    puff=0.055,
):
    """T-shaped jacket/robe. hem: hem height above ground (for a 1.7 m person); ease: chest ease; under: armhole depth; cuff: cuff width laid flat; sleeve: how far the sleeve extends past the wrist;
    neck=(half-width, front depth, back depth); neck_open: how deep the crossed/open collar goes; slit: height above ground where the side slit starts
    """
    b = s.b
    k = b.H / 1.7
    j = C.joints(b)
    D, P = s.fk[0]
    Z0 = shoulder_top(s) + top
    I = b.bi
    circ, _ = chest(s, P[I['spine_03']][2] + 0.10 * k)
    wc = (circ + ease) / 4
    hem *= k
    L = Z0 - hem
    hw = hem_w or wc * 1.35
    slitz = slit * k if slit else hem - 1
    ffrom = flare_from * k if flare_from else P[I['pelvis']][2] + 0.12 * k
    N = int(round(2 * wc / h))
    N += N % 2
    M = int(round(L / h))
    Ms = int(round(under * k / h))
    zr = np.linspace(0, -L, M + 1)
    w = np.array(
        [wc if Z0 + z > ffrom else wc + (hw - wc) * ((ffrom - (Z0 + z)) / max(ffrom - hem, 1e-3)) ** 1.0 for z in zr]
    )
    u = np.linspace(-1, 1, N + 1)
    X = u[None] * w[:, None]
    Z = np.repeat(zr[:, None], N + 1, 1)
    # Slightly curved hem: the sides lift a little
    if hem < Z0 - 0.7 * k:
        Z = Z + np.where(
            zr[:, None] < -(Z0 - ffrom),
            (X / w[:, None]) ** 2 * 0.012 * ((-(zr[:, None]) - (Z0 - ffrom)) / max(L - (Z0 - ffrom), 1e-3)),
            0,
        )
    dn = lambda x: -slope * np.maximum(np.abs(x) - 0.07, 0)
    Z = Z + dn(X) * np.clip(1 - np.arange(M + 1) / (Ms * 1.6), 0, 1)[:, None]
    g = K.Grid()
    A = np.stack([X, Z], -1)
    f = g.sheet(A, 0)
    bk = g.sheet(A, 1)
    g.sew(f[0], bk[0])
    js = np.arange(M + 1)
    sd = js[(js >= Ms) & (Z0 + Z[:, 0] > slitz)]
    g.sew(f[sd, 0], bk[sd, 0])
    g.sew(f[sd, -1], bk[sd, -1])
    wrist = abs(P[I['hand_l']][0])
    SL = (sleeve_len * wrist if sleeve_len else wrist) + sleeve * k - wc
    Kc = max(3, int(round(SL / h)))
    sl = {}
    for sg, col in ((1, N), (-1, 0)):
        t = np.linspace(0, 1, Kc + 1)[1:]
        x = sg * (wc + t * SL)
        ha = under * k * (1 - np.clip(t * 2.6, 0, 1) * 0.22)
        hh = np.minimum(ha, 0 * ha + under * k * 0.78 + (cuff - under * k * 0.78) * np.clip((t - 0.12) / 0.88, 0, 1))
        hh = np.maximum(hh, cuff)
        q = np.arange(Ms + 1) / Ms
        Zs = dn(x)[None] - q[:, None] * hh[None]
        Pp = np.stack([np.repeat(x[None], Ms + 1, 0), Zs], -1)
        for side, T in ((0, f), (1, bk)):
            base = A[: Ms + 1, col][:, None]
            full = np.concatenate([base, Pp], 1)
            if sg < 0:
                full = full[:, ::-1]
            I2 = g.sheet(full, side)
            I2 = I2 if sg > 0 else I2[:, ::-1]
            g.sew(I2[:, 0], T[: Ms + 1, col])
            sl[(sg, side)] = I2
        g.sew(sl[(sg, 0)][0], sl[(sg, 1)][0])
        g.sew(sl[(sg, 0)][-1], sl[(sg, 1)][-1])
    a, df, db = neck
    a *= k
    df *= k
    db *= k

    def ins(P, S):
        x, z = P[:, 0], P[:, 1]
        dep = np.where(S < 0.5, df, db)
        r = (x / a) ** 2 + (z / dep) ** 2 < 1
        if neck_open > 0:
            r |= (S < 0.5) & (np.abs(x) < a * (1 + z / (neck_open * k))) & (z <= 0)
        return r

    P2, S, Q = g.done(drop=ins)
    # Snap points on the neckline to the curve
    loops = K.boundary_loops(Q)
    lp = [l for l in loops if np.abs(P2[l]).max() < 0.35 and P2[l][:, 1].min() > -0.35 * k - neck_open]
    nl = np.array(lp[0])
    if not neck_open:
        for i in nl:
            x, z = P2[i]
            dep = df if S[i] < 0.5 or (S[i] == 0.5) else db
            r = math.hypot(x / a, z / dep) or 1
            if S[i] != 0.5:
                P2[i] = (x / r, z / r)
            else:
                P2[i] = (math.copysign(a, x), 0)
    else:  # V opening: snap the jagged edge to a straight line
        for i in nl:
            x, z = P2[i]
            if S[i] > 0.5:
                r = math.hypot(x / a, z / db) or 1
                P2[i] = (x / r, z / r)
                continue
            if S[i] == 0.5:
                P2[i] = (math.copysign(a, x), 0)
                continue
            d = np.array([-a, -neck_open * k])
            n_ = np.linalg.norm(d)
            d /= n_
            q = np.array([abs(x) - a, z])
            t = np.clip(q @ d, 0, n_)
            P2[i] = (math.copysign(a + d[0] * t, x if abs(x) > 1e-4 else 1) * (abs(x) > 1e-4), d[1] * t)
    lo, cell, fm, bm, mid, _ = K.depthmaps(s.V[0], s.F, np.isin(s.part, (0, 1, 2, 3, 4)))
    from scipy import ndimage as nd

    fm = nd.gaussian_filter(nd.grey_erosion(fm, size=(5, 5)), 1.5)
    bm = nd.gaussian_filter(nd.grey_dilation(bm, size=(5, 5)), 1.5)
    x, z = P2[:, 0], P2[:, 1] + Z0
    pf = puff * np.clip((P[I['spine_01']][2] - z) / 0.08, 0, 1)
    yf = K.sample(fm, lo, cell, x, z) - 0.016 - pf
    yb = K.sample(bm, lo, cell, x, z) + 0.016 + pf
    ym = K.sample(mid, lo, cell, x, z)
    y = np.where(S < 0.25, yf, np.where(S > 0.75, yb, ym))
    X3 = np.stack([x, y, z], 1)
    c = K.Cloth()
    c.X = X3
    c.S = S
    c.neck = nl
    c.Z0 = Z0
    c.lift = lift
    K.finish(c, P2, Q, h)
    c.info = dict(wc=wc, L=L, Ms=Ms, hem=hem, Z0=Z0, no=neck_open * k)
    c.kind = 'tunic'
    return c


def neckline(s, c, front=0.045, back=0.03, grow=0.008, axis_y=None, open_=False):
    """Round collar at the base of the neck: project each neckline point outward from the neck axis onto the skin. front/back are heights relative to the neck joint."""
    b = s.b
    D, P = s.fk[0]
    n = P[b.bi['neck_01']]
    k = b.H / 1.7
    P2 = c.P2[c.neck]
    S = c.S[c.neck]
    out = []
    a = np.abs(P2[:, 0]).max()
    df = -P2[S < 0.5][:, 1].min() if (S < 0.5).any() else 0.07
    db = max(1e-3, -P2[S > 0.5][:, 1].min()) if (S > 0.5).any() else 0.02
    cy = n[1] - 0.004
    for (x, z), sd in zip(P2, S):
        if sd == 0.5:
            th = 0.0 if x > 0 else math.pi
        elif sd < 0.5:
            th = -math.atan2(max(-z, 0) / df, x / a)
        else:
            th = math.atan2(max(-z, 0) / db, x / a)
        d = np.array([math.cos(th), math.sin(th), 0])
        t = (d[1] + 1) / 2
        zz = n[2] - front * k + (front + back) * k * t**0.8 + 0.006 * abs(d[0])
        o = np.array([0, cy, zz])
        h = s.bvhT.ray_cast(Vector(o + d * 0.3), Vector(-d), 0.3)
        r = (np.array(h[0]) - o) @ d if h[0] is not None else 0.06
        out.append(o + d * (min(r, 0.105 * k) + grow))
    X = np.array(out)
    if open_:
        return X
    for _ in range(4):
        X = (np.roll(X, 1, 0) + X * 2 + np.roll(X, -1, 0)) / 4
    return X


def trousers(s, h=0.014, waist=None, hem=0.09, crotch=0.05, thigh=0.235, ankle=0.125, ease=0.22, slack=1.05):
    b = s.b
    k = b.H / 1.7
    D, P = s.fk[0]
    I = b.bi
    zw = waist or P[I['spine_02']][2]
    V = s.V[0]
    m = s.b.isbody & (np.abs(V[:, 0]) < 0.012) & (s.vpart != 5)
    q = V[m]
    zc = q[(q[:, 2] < P[I['pelvis']][2])][:, 2].min() - crotch * k
    hem *= k
    r, _, _ = s.hull(P[I['thigh_l']][2] - 0.02, 'pelvis')
    n = len(r)
    th = np.arange(n) / n * 2 * np.pi
    p = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    circ = np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum()
    wh = (circ + ease) / 4
    N = int(round(2 * wh / h / 2)) * 2
    M = int(round((zw - hem) / h))
    jc = int(round((zw - zc) / h))
    zr = np.linspace(zw, hem, M + 1)
    g = K.Grid()
    legx = lambda z: (lambda t: (1 - t) * abs(P[I['thigh_l']][0]) + t * abs(P[I['foot_l']][0]))(
        np.clip((P[I['thigh_l']][2] - z) / (P[I['thigh_l']][2] - P[I['foot_l']][2]), 0, 1)
    )
    A = np.zeros((M + 1, N + 2, 2))
    h2 = N // 2
    for jn, z in enumerate(zr):
        if jn <= jc:
            x = np.linspace(-wh, wh, N + 1)
            L_ = x[: h2 + 1]
            R_ = x[h2:]
        else:
            t = (zc - z) / (zc - hem)
            wd = (1 - t**0.8) * min(thigh * k, wh) + t**0.8 * ankle * k
            cx = legx(z)
            cx = (1 - min(1, t * 4)) * (wh / 2) + min(1, t * 4) * max(cx, wd / 2 + 0.004)
            lo_, hi_ = cx - wd / 2 * (1 if t > 0.0 else 1), cx + wd / 2
            tt = min(1, t * 6)
            lo_ = (1 - tt) * 0 + tt * lo_
            hi_ = (1 - tt) * wh + tt * hi_
            R_ = np.linspace(lo_, hi_, h2 + 1)
            L_ = -R_[::-1]
        A[jn, : h2 + 1, 0] = L_
        A[jn, h2 + 1 :, 0] = R_
        A[jn, :, 1] = z
    fs = []
    for side in (0, 1):
        l = g.sheet(A[:, : h2 + 1], side)
        r_ = g.sheet(A[:, h2 + 1 :], side)
        fs.append((l, r_))
        g.sew(l[: jc + 1, -1], r_[: jc + 1, 0])
    (fl, fr), (bl, br) = fs
    g.sew(fl[:, 0], bl[:, 0])
    g.sew(fr[:, -1], br[:, -1])
    g.sew(fl[jc:, -1], bl[jc:, -1])
    g.sew(fr[jc:, 0], br[jc:, 0])
    P2, S, Q = g.done()
    lo, cell, fm, bm, mid, _ = K.depthmaps(V, s.F, np.isin(s.part, (0, 3, 4)))
    from scipy import ndimage as nd

    fm = nd.gaussian_filter(nd.grey_erosion(fm, size=(3, 3)), 1.0)
    bm = nd.gaussian_filter(nd.grey_dilation(bm, size=(3, 3)), 1.0)
    x, z = P2.T
    y = np.where(
        S < 0.25,
        K.sample(fm, lo, cell, x, z) - 0.01,
        np.where(S > 0.75, K.sample(bm, lo, cell, x, z) + 0.01, K.sample(mid, lo, cell, x, z)),
    )
    c = K.Cloth()
    c.X = np.stack([x, y, z], 1)
    c.S = S
    c.kind = 'trousers'
    P2 = P2 * np.array([1, slack])
    K.finish(c, P2, Q, h)
    c.top = np.where(z > zw - h * 0.5)[0]
    c.bot = np.where(z < hem + h * 0.5)[0]
    c.info = dict(zw=zw, zc=zc * slack, hem=hem * slack)
    return c


def skirt(s, h=0.011, top=1.22, hem=0.03, W0=2.0, W1=2.9, waves=34, seed=0, back_drop=0.0):
    """High-waisted long skirt: full widths joined in a ring, top edge gathered to W0 (m) at the waistband, pleats formed by squeezing. top/hem are heights above ground (for 1.7 m)"""
    k = s.b.H / 1.7
    top *= k
    hem *= k
    L = top - hem
    N = int(round((W0 + W1) / 2 * k / h))
    M = int(round(L / h))
    g = K.Grid()
    u = np.linspace(0, 1, N + 1)
    t = np.linspace(0, 1, M + 1)
    w = (W0 + (W1 - W0) * t) * k
    P = np.stack([(u[None] - 0.5) * w[:, None], -np.repeat(t[:, None] * L, N + 1, 1)], -1)
    I = g.sheet(P, 0)
    g.sew(I[:, 0], I[:, -1])
    P2, S, Q = g.done()
    # Initial shape: a large tube around the body with a little undulation
    rng = np.random.default_rng(seed)
    w_ = (W0 + (W1 - W0) * np.clip(-P2[:, 1] / L, 0, 1)) * k
    a = (P2[:, 0] / w_ + 0.5) * 2 * np.pi - np.pi / 2
    cy = s.V[0][s.b.isbody & (np.abs(s.V[0][:, 2] - top) < 0.03) & (np.abs(s.V[0][:, 0]) < 0.12)][:, 1]
    cy = (cy.min() + cy.max()) / 2
    r = w_ / (2 * np.pi) * 0.97 * (1 + 0.035 * np.sin(a * waves + 1.3 * np.sin(a * 3 + rng.uniform(0, 6))))
    X = np.stack([-r * np.cos(a), cy + r * np.sin(a), top + P2[:, 1]], 1)
    c = K.Cloth()
    c.X = X
    c.S = np.where(np.sin(a) < 0, 0.0, 1.0)
    c.kind = 'skirt'
    c.a = a
    # Pattern coordinates wrap around at the seam, so edge lengths use the real spacing
    R3 = np.stack([w_ / (2 * np.pi) * np.cos(a), w_ / (2 * np.pi) * np.sin(a), P2[:, 1]], 1)
    K.finish(c, P2, Q, h, rest3=R3)
    c.el = np.linalg.norm(R3[c.e[:, 0]] - R3[c.e[:, 1]], axis=1)
    c.info = dict(top=top, hem=hem, L=L, cy=cy)
    return c


def tri(Q):
    return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]).astype(np.int32)


def trouser_part(c):
    return np.where(c.P2[tri(c.Q)[:, 0], 1] > c.info['zc'], 0, np.where(c.P2[tri(c.Q)].mean(1)[:, 0] > 0, 3, 4))

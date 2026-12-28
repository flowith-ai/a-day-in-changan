"""Build a person from head to toe: body → motion → trousers → boots → robe → belt → head → hair and beard → materials."""

import bpy
import numpy as np
import math
import time
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import ppl_core as C
import ppl_cloth as K
import ppl_wear as W
import ppl_pose as A
import ppl_parts as P
import ppl_mat as M

SKIN = 'mh/data/skins/%s/%s'
SK = dict(
    ma=('middleage_asian_male', 'middleage_lightskinned_male_diffuse2.png'),
    ya=('young_asian_male', 'young_lightskinned_male_diffuse3.png'),
    oa=('old_asian_male', 'old_lightskinned_male_diffuse2.png'),
    mc=('middleage_caucasian_male', 'middleage_lightskinned_male_diffuse.png'),
    oc=('old_caucasian_male', 'old_lightskinned_male_diffuse.png'),
    yc=('young_caucasian_male', 'young_lightskinned_male_diffuse.png'),
    yf=('young_asian_female', 'young_lightskinned_female_diffuse3.png'),
    mf=('middleage_asian_female', 'middleage_lightskinned_female_diffuse2.png'),
    of=('old_asian_female', 'old_lightskinned_female_diffuse2.png'),
)


def gauss(P2, c, r):
    return np.exp(-(((P2 - np.array(c)) ** 2).sum(1)) / r**2)


def smoothrec(rec, T, it=22):
    """Smooth inner garments before using them as colliders for outer ones: creased faces have messy normals and the outer front panel would creep up the folds"""
    import scipy.sparse as S

    n = len(rec[0])
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    A = S.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
    A = ((A + A.T) > 0).astype(float)
    A = S.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    out = []
    for X in rec:
        for _ in range(it):
            X = 0.4 * X + 0.6 * (A @ X)
        out.append(X)
    return out


def tuckin(X, Y, T, gap=0.005, far=0.045):
    """Pull back inner-layer points that poke outside the outer layer"""
    X = X.copy()
    N = K.vnormals(Y, T)
    bv = BVHTree.FromPolygons(Y.tolist(), T.tolist())
    for i, x in enumerate(X):
        co, n_, t, d = bv.find_nearest(Vector(x), far)
        if co is None:
            continue
        a, b, c = T[t]
        u = K._cp(np.array(co), Y[a], Y[b], Y[c])
        n = C.unit(u[0] * N[a] + u[1] * N[b] + u[2] * N[c])
        q = x - np.array(co)
        h = q @ n
        if h > -gap and np.linalg.norm(q - h * n) < 0.004 + 0.35 * abs(h):
            X[i] = np.array(co) - n * gap
    return X


def under(X, V, Fb, Y, T, gap=0.006, cap=0.014, soft=0.18):
    """Keep the trousers inside the robe: looking outward from the skin, if the robe is hit first the trousers shrink inside it; also press down the bulges at the slits"""
    B = BVHTree.FromPolygons(V.tolist(), Fb.tolist())
    R = BVHTree.FromPolygons(Y.tolist(), T.tolist())
    X = X.copy()
    w = np.zeros(len(X))
    for i, x in enumerate(X):
        co, n, t, d = B.find_nearest(Vector(x), 0.25)
        if co is None:
            continue
        co = np.array(co)
        dr = x - co if (x - co) @ np.array(n) > 0 else np.array(n) * max(d, 0.003)
        L = np.linalg.norm(dr)
        if L < 1e-5:
            continue
        dr /= L
        near = R.find_nearest(Vector(x), 0.07)[0]
        L1 = L
        if near is not None and L1 > cap:
            L1 = cap + (L1 - cap) * soft
        h = R.ray_cast(Vector(co), Vector(dr), L + 0.05)
        if h[0] is not None:
            L1 = min(L1, max(h[3] - gap, 0.0025))
        X[i] = co + dr * L1
    return X


def slim(X, V, Fb, cap, soft=0.25):
    """Pull in trouser folds that stick out too far from the legs"""
    B = BVHTree.FromPolygons(V.tolist(), Fb.tolist())
    X = X.copy()
    for i, x in enumerate(X):
        co, n, t, d = B.find_nearest(Vector(x), 0.4)
        if co is not None and d > cap:
            X[i] = np.array(co) + (x - np.array(co)) / d * (cap + (d - cap) * soft)
    return X


def lift(Y, N, bv, off):
    """After smoothing a narrow strip on the garment, lift the points the cloth underneath pokes through"""
    Y = Y.copy()
    for i, (y, n) in enumerate(zip(Y, N)):
        h = bv.ray_cast(Vector(y + n * 0.012), Vector(-n), 0.024)
        if h[0] is not None:
            d = 0.012 - h[3]
            Y[i] = y + n * max(0, off * 0.8 - d) if d < off * 0.8 else y
    return Y


def softgrid(Y, it=3):
    for _ in range(it):
        Z = Y.copy()
        Z[1:-1] = 0.5 * Y[1:-1] + 0.25 * (Y[:-2] + Y[2:])
        Y = Z
        Z = Y.copy()
        Z[:, 1:-1] = 0.6 * Y[:, 1:-1] + 0.2 * (Y[:, :-2] + Y[:, 2:])
        Y = Z
    return Y


def edgesmooth(X, Q, sel=None, it=8):
    """The cut edge follows grid squares and is jagged; smooth along the edge"""
    Q = np.asarray(Q)
    e = np.sort(np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1)
    e = e[e[:, 0] != e[:, 1]]
    u, c = np.unique(e, axis=0, return_counts=True)
    u = u[c == 1]
    n = len(X)
    cn = np.bincount(u.ravel(), minlength=n)
    ok = cn == 2
    if sel is not None:
        ok &= sel
    X = np.array(X, float)
    for _ in range(it):
        S = np.zeros_like(X)
        np.add.at(S, u[:, 0], X[u[:, 1]])
        np.add.at(S, u[:, 1], X[u[:, 0]])
        X[ok] = 0.4 * X[ok] + 0.3 * S[ok]
    return X


def outof(X, V, Fb, gap=0.004, far=0.03):
    """Push cloth points that sank into the body during smoothing back outside the skin"""
    B = BVHTree.FromPolygons(V.tolist(), Fb.tolist())
    X = X.copy()
    for i, x in enumerate(X):
        co, n, t, d = B.find_nearest(Vector(x), far)
        if co is None:
            continue
        n = np.array(n)
        h = (x - np.array(co)) @ n
        if h < gap:
            X[i] = x + n * (gap - h)
    return X


def flatchest(b, it=30):
    """Clothes are simulated on the bare body, so flatten women's chests a little (a breast band is worn underneath) to avoid peaks in the fabric"""
    import scipy.sparse as S

    V = b.V
    F = b.F
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = S.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
    A = ((A + A.T) > 0).astype(float)
    A = S.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    J = C.joints(b)
    z0, z1 = J['spine_02'][2], J['neck_01'][2] - 0.06
    dom = b.W.argmax(1)
    sp = np.isin(dom, [b.bi[x] for x in ('spine_01', 'spine_02', 'spine_03', 'clavicle_l', 'clavicle_r') if x in b.bi])
    N = K.vnormals(V, F)
    w = (
        sp
        * b.isbody
        * np.clip((V[:, 2] - z0) / 0.05, 0, 1)
        * np.clip((z1 - V[:, 2]) / 0.05, 0, 1)
        * np.clip((-N[:, 1] + 0.1) / 0.3, 0, 1)
        * np.clip((0.17 - np.abs(V[:, 0])) / 0.03, 0, 1)
    )
    X = V.copy()
    for _ in range(it):
        X = X + (A @ X - X) * w[:, None] * 0.8
    b.V = X
    b.obj.data.vertices.foreach_set('co', X.ravel())
    b.obj.data.update()


class Person:
    def __init__(
        s,
        name,
        macro,
        targets={},
        expr={},
        race=None,
        skin='ma',
        tint=(0.74, 0.64, 0.56),
        brow=1,
        seed=0,
        eyetex='brown',
        hairc=(0.014, 0.011, 0.009),
        grey=0.0,
        sole=0.012,
        flush=0.5,
        skindirt=0.35,
        wr=None,
    ):
        s.name = name
        s.rng = np.random.default_rng(seed + 11)
        s.seed = seed
        s.col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(s.col)
        s.sole = sole
        s.hairc = hairc
        s.grey = grey
        s.t0 = time.time()
        mac = dict(
            gender=1.0, age=0.6, muscle=0.55, weight=0.5, proportions=0.55, height=0.5, cupsize=0.45, firmness=0.5
        )
        mac.update(macro)
        T = {}
        for a, v in targets.items():  # '+x' means both left and right together
            if a[0] == '+':
                T['l-' + a[1:]] = v
                T['r-' + a[1:]] = v
            else:
                T[a] = v
        E = {}
        for a, v in expr.items():
            if a[0] == '+':
                h_, t_ = a[1:].split('-', 1)
                E[f'{h_}-left-{t_}'] = v
                E[f'{h_}-right-{t_}'] = v
            else:
                E[a] = v
        for h_ in ('left', 'right'):
            E.setdefault(f'eye-{h_}-slit', 0.40)
            E.setdefault(f'eye-{h_}-closure', 0.30)
        targets, expr = T, E
        wr = wr if wr is not None else max(0, (mac['age'] - 0.6) * 2.4)
        tint = tuple(
            np.array(tint)
            * {'oa': (0.95, 1.22, 1.62), 'oc': (0.90, 1.0, 1.05), 'of': (0.95, 1.06, 1.2)}.get(skin, (1, 1, 1))
        )
        s.b = C.quiet(
            C.make_body,
            name,
            mac,
            targets,
            race=race or dict(asian=1.0, caucasian=0.0, african=0.0),
            brow=brow,
            expr=expr,
        )
        C.order(s.b)
        mac['gender'] < 0.5 and flatchest(s.b)
        s.fc = P.face(s.b)
        s.k = s.b.H / 1.7
        s.mskin = M.skin(
            name + '_皮肤',
            SKIN % SK[skin],
            tint=tint,
            hair=hairc,
            red=flush,
            dirt=skindirt,
            wr=wr,
            val=0.80 if mac['gender'] > 0.5 else 0.88,
        )
        s.mhair = M.hair(name + '_须发', hairc, grey)
        s.mbrow = M.card(
            name + '_眉',
            f'mh/data/eyebrows/eyebrow{brow:03d}/eyebrow{brow:03d}.png',
            tuple(np.array(hairc) * 1.6 + grey * 0.2),
        )
        s.mlash = M.card(name + '_睫', 'mh/data/eyelashes/eyelashes02/eyelashes02.png')
        s.meye = M.eye('眼_' + eyetex, f'mh/data/eyes/materials/{eyetex}_eye.png')
        for o in [s.b.obj, s.b.rig] + list(s.b.parts.values()):
            for c in list(o.users_collection):
                c.objects.unlink(o)
            s.col.objects.link(o)
        s.b.rig.name = name + '_骨架'
        s.b.obj.name = name + '_身体'
        s.layers = []
        s.solids = []
        s.beltz = 1.0 * s.k
        s.show = dict(neck=0.05, arm=0.17, shin=0.0, foot=False, chest=0.0, upper=False, leg=0.0)
        s.hide_scalp = True
        s.hm = None

    # Motion
    def act(s, target, rest=14, move=46, settle=40, via=None):
        if via == 'behind':
            via = A.behind(s.b, target)
        s.R = W.Rig(s.b, A.timeline(s.b, target, rest, move, settle, via))
        s.n = len(s.R.frames)
        C.to_rig(s.b, s.R.frames[-1])
        return s

    def solve(s, spec):
        return C.solve(s.b, spec)

    def walk(s, phase, cyc=66, cycles=1.15, rest=14, **k):
        n = int(cyc * cycles)
        return s.act(
            lambda f: C.solve(s.b, A.walk(s.b, (phase - (n - f) / cyc) % 1, sole=s.sole, **k)), settle=n, rest=rest
        )

    def snug(s, X, g):
        out = []
        for p in X:
            co, n, _, _ = s.R.bvhT.find_nearest(Vector(p))
            out.append(np.array(co) + np.array(n) * g)
        return np.array(out)

    # Clothes
    def trousers(
        s,
        mat,
        hem=0.24,
        ankle=0.17,
        thigh=0.27,
        ease=0.34,
        h=0.0125,
        tuck=True,
        grow=0.008,
        bend=2e-4,
        thick=0.005,
        length=None,
        cuff_dirt=0.5,
        waist=None,
        slack=1.05,
    ):
        R = s.R
        t = W.trousers(R, h=h, hem=hem, ankle=ankle, thigh=thigh, ease=ease, waist=waist, slack=slack)
        pi = t.top
        px = s.snug(t.X[t.top], 0.012)
        if tuck:
            pi = np.r_[pi, t.bot]
            px = np.r_[px, s.snug(t.X[t.bot], grow)]
        t.ci, t.rl, t.al, t.e = K.constraints(t.P2, t.Q, bend=bend)
        leg = np.isin(R.part, (0, 3, 4))
        s.legF = R.F[leg]
        V, F, p = R.collider(drop=~leg)
        X, rec = K.simulate(t, V, F, p, thick=thick, pins=(pi, R.attach(px)), record=1, self_d=0.0095)
        T = W.tri(t.Q)
        R.puff = 0.013 * s.k
        X = outof(K.smooth(X, t.Q, 2), R.V[-1], s.legF)
        z = t.P2[:, 1]
        hem_ = t.info['hem']
        at = dict(
            dirt=np.exp(-(z - hem_) / 0.16) * cuff_dirt * 1.6 + 0.25 * np.exp(-X[:, 2] / 0.12),
            sweat=np.zeros(len(X)),
            fade=0.5 * np.exp(-(((z - s.b.H * 0.27) / 0.08) ** 2)),
            seam=np.zeros(len(X)),
        )
        uv = t.P2 + np.stack([(t.S > 0.5) * 2.1, np.zeros(len(X))], 1)
        X, Q, uv, at = P.rim(X, t.Q, uv, at)
        s.tr = t
        s.tr_mesh = (X, np.asarray(Q), uv, at, mat)
        return s

    def boots(s, mat, top=0.27, grow=0.0075, upturn=0.014, kind='靴', size=0.0065, **k):
        for sd in 'lr':
            X, Q, Wt = P.footwear(s.b, sd, top=top, sole=s.sole, grow=grow, upturn=upturn, seed=s.seed, size=size, **k)
            at = dict(dirt=np.clip(1 - X[:, 2] / 0.10, 0, 1) * 0.9 + 0.12, crease=np.zeros(len(X)))
            o = P.mesh(f'{s.name}_{kind}{sd}', X, Q, s.col, mat, X[:, [0, 2]] * 1.0, at)
            P.bind(o, s.b.rig, Wt, s.b.bones)
        s.show['shin'] = 0
        s.show['foot'] = False
        return s

    def lapguide(s, xw0, xw1, ybelt, Yl, bulge):
        """Height map of the thighs in a seated pose (smoothed, with the dip between the legs partly filled); returns (u,q)->position laid on the thighs"""
        from scipy import ndimage as nd

        V = s.R.V[-1]
        m = np.isin(s.R.part, (3, 4))
        T = V[s.R.F[m]]
        c = 0.012
        lo = np.array([-0.75, -1.1])
        H = np.zeros((126, 126))
        for a in np.linspace(0, 1, 5):
            for b in np.linspace(0, 1 - a, 5):
                p = T[:, 0] * (1 - a - b) + T[:, 1] * a + T[:, 2] * b
                i = np.clip(((p[:, :2] - lo) / c).astype(int), 0, 125)
                np.maximum.at(H, (i[:, 0], i[:, 1]), p[:, 2])
        H = nd.grey_closing(H, size=(23, 9))
        H = nd.gaussian_filter(nd.grey_dilation(H, size=(5, 5)), 2.2)

        def fn(u, q):
            x = u * (xw0 + (xw1 - xw0) * q)
            y = ybelt - (Yl + bulge * (1 - u * u)) * q
            return np.array(
                [x, y, 0.022 + s.R.puff + nd.map_coordinates(H, [[(x - lo[0]) / c], [(y - lo[1]) / c]], order=1)[0]]
            )

        return fn

    def tunic(
        s,
        mat,
        name='袍',
        belt=True,
        neck_pin=True,
        thick=0.0075,
        bend=1.6e-4,
        h=0.0095,
        sweat=0.6,
        dirt=1.0,
        wind=(0, 0, 0),
        drag=0.7,
        belt_z=0.02,
        belt_gap=0.017,
        belt_fr=0.93,
        self_d=0.0078,
        front=0.045,
        back=0.03,
        grow=0.010,
        tuckup=None,
        sub=14,
        opening='round',
        record=False,
        mu=0.32,
        extra_pin=None,
        damp=0.9995,
        shear=2e-5,
        belt_bone='spine_01',
        belt_half=0.018,
        belt_tilt=4,
        nofing=True,
        cuff_pin=True,
        cuff_at=0.975,
        lap=None,
        gather=True,
        **kw,
    ):
        R = s.R
        t = W.tunic(R, h=h, **kw)
        t.ci, t.rl, t.al, t.e = K.constraints(t.P2, t.Q, bend=bend, shear=shear)
        wc = t.info['wc']
        P2 = t.P2
        pi = np.zeros(0, int)
        px = np.zeros((0, 3))
        if neck_pin:
            if opening == 'round':
                pi = t.neck
                px = W.neckline(R, t, front=front, back=back, grow=grow)
            else:  # Crossed or turned-down collar: pin only from the nape to the shoulders; the front panels lie on their own
                nl = t.neck
                t.neck = nl[(t.S[nl] >= 0.5) | (P2[nl][:, 1] > -0.022 * s.k)]
                pi = t.neck
                px = W.neckline(R, t, front=front, back=back, grow=grow, open_=True)
                t.neck = nl
        if cuff_pin and not kw.get(
            'sleeve_len'
        ):  # Narrow sleeve cuffs are tied at the wrist, the excess sleeve length bunches on the forearm
            wx = np.abs(P2[:, 0]).max()
            ci = np.where(np.abs(P2[:, 0]) > wx - h * 1.2)[0]
            ci = np.setdiff1d(ci, pi)
            cx = s.snug(t.X[ci], 0.0085 * s.k)
            cx[:, 0] -= np.sign(cx[:, 0]) * (
                np.abs(cx[:, 0]) - np.abs(C.fk(s.b, R.frames[0])[1][s.b.bi['hand_l']][0]) * cuff_at
            )
            cx = s.snug(cx, 0.0085 * s.k)
            pi = np.r_[pi, ci].astype(int)
            px = np.r_[px, cx]
            ncol = len(pi) - len(ci)
        else:
            ncol = len(pi)
        belts = []
        s.belt = None
        if belt:
            zb = C.fk(s.b, R.frames[0])[1][s.b.bi[belt_bone]][2] + belt_z * s.k
            rad, mt, _ = R.hull(zb, belt_bone, tilt=belt_tilt)
            mk = (np.abs(P2[:, 0]) < 0.50 * s.k) & (
                P2[:, 1] < -t.info['Ms'] * h - 0.02
            )  # The whole body panel (including the flared sides of the hem), sleeves excluded
            belts = [
                dict(
                    rad=rad,
                    mat=mt,
                    half=belt_half,
                    gap=lambda f: belt_gap + 0.11 * max(0, 1 - f / 16),
                    fr=belt_fr,
                    mask=mk,
                    cap=17,
                )
            ]
            s.belt = (rad, mt, mk)
            s.beltz = zb
        V, F, p = R.collider(s.layers, drop=R.nofing if nofing else None)
        at0 = R.attach(px) if len(pi) else None
        pins = (pi, at0) if len(pi) else None
        if extra_pin is not None:
            pins = extra_pin(s, t, pins)
        hold = None
        if (
            belt and gather and lap is None
        ):  # Before belting, gather the slack into an even ring of vertical folds, then cinch; otherwise the extra cloth all squeezes to the sides and the back is flat
            zb_ = zb - t.info['Z0']
            hb = np.where(mk & (np.abs(P2[:, 1] - zb_) < h * 1.7))[0]
            wl = np.abs(P2[hb][:, 0]).max()
            u_ = P2[hb][:, 0] / wl
            ph = s.seed * 1.7 + 0.4
            e_ = 1 - u_**2
            q_ = u_ + e_ * (0.045 * np.sin(4.3 * u_ + ph) + 0.022 * np.sin(11 * u_ + 2.1 * ph))
            bk_ = t.S[hb] > 0.5
            th_ = np.where(bk_, np.pi / 2 - q_ * np.pi / 2, -np.pi / 2 + q_ * np.pi / 2)
            rq = np.interp((th_ / (2 * np.pi) % 1) * len(rad), np.arange(len(rad) + 1), np.r_[rad, rad[0]])
            arc = np.where(bk_, -1, 1) * u_ * wl / 0.056 * 2 * np.pi * (1 + 0.0 * u_)
            am_ = 0.0085 * (1 + 0.35 * np.sin(3.1 * u_ * np.pi + ph))
            r_ = rq + 0.006 + am_ * (1 + np.sin(arc + 0.9 * np.sin(6 * u_ + ph)))
            X0_ = t.X.copy()
            mp_ = np.full(len(P2), -1)
            mp_[hb] = np.arange(len(hb))
            z_ = (t.X[hb] - mt(0)[3]) @ mt(0)[:3].T

            def hat_g(f, ix):
                j = mp_[ix]
                q = A.sm(min(1.0, f / 15.0))
                B = mt(f)
                Y = np.stack([r_[j] * np.cos(th_[j]), r_[j] * np.sin(th_[j]), z_[j, 2]], 1) @ B[:3] + B[3]
                return X0_[ix] * (1 - q) + Y * q

            hold = (
                hb,
                hat_g,
                np.where((t.S[hb] >= 0.5) & (gather == 'keep'), 10**6, 18),
            )  # keep: on people standing upright, the folds at the lower back stay tucked into the belt
        if (
            lap is not None
        ):  # When sitting down, lift the front panel, spread it over the thighs as a person would, then let go: lap(u∈[-1,1],q∈[0,1])->position; (start, end, release) frames. The extra length is first folded into a few horizontal creases
            (xw0, xw1, ybelt, Yl, bulge), (f0, f1, f2), keepq = lap
            fn = s.lapguide(xw0, xw1, ybelt, Yl, bulge)
            L_ = t.info['L']
            zt = s.beltz - t.info['Z0'] - 0.045
            hi = np.where((t.S < 0.5) & (P2[:, 1] < zt))[0]
            X0 = t.X.copy()
            qq = (zt - P2[:, 1]) / (zt + L_)
            uu = P2[:, 0] / np.interp(
                P2[:, 1],
                *(lambda e: (e[0], e[1]))(
                    np.array(
                        [
                            [z_, np.abs(P2[(t.S < 0.5) & (np.abs(P2[:, 1] - z_) < 0.02), 0]).max()]
                            for z_ in np.linspace(-L_, zt, 12)
                        ]
                    ).T
                ),
            )
            G = np.zeros_like(X0)
            g1 = np.array([fn(0.0, q_) for q_ in np.linspace(0, 1, 40)])
            ex = 0.94 * (zt + L_) / np.linalg.norm(np.diff(g1, axis=0), axis=1).sum()
            lam_ = np.linalg.norm(np.diff(g1, axis=0), axis=1).sum() / 4.2
            am = lam_ / (2 * np.pi) * 2 * math.sqrt(max(ex - 1, 0))
            print(f'  collar flap extra {ex:.2f} fold height {am:.3f}')
            for i in hi:
                G[i] = fn(uu[i], qq[i])
                G[i, 2] += (
                    am
                    * (
                        1
                        + math.sin(
                            2 * np.pi * 4.2 * qq[i] + 1.3 * math.sin(uu[i] * 3 + s.seed) + 0.8 * math.sin(uu[i] * 7)
                        )
                    )
                    * min(1, (1 - qq[i]) * 6 + 0.25)
                )

            def hat_(f, ix):
                q = A.sm((f - f0) / (f1 - f0))
                Z = X0[ix] * (1 - q) + G[ix] * q
                Z[:, 1] -= 0.12 * s.k * np.sin(np.pi * q) * qq[ix]
                return Z

            hold = (hi, hat_, np.where(qq[hi] < keepq, 10**6, f2))
        X, rec = K.simulate(
            t,
            V,
            F,
            p,
            hold=hold,
            thick=thick,
            pins=pins,
            belts=belts,
            self_d=self_d,
            wind=wind,
            drag=drag,
            record=1 if record else None,
            sub=sub,
            mu=mu,
            damp=damp,
        )
        t.raw = X
        s.last = t
        if record:
            s.rec = rec
        X = K.smooth(X, t.Q, 2)
        X = outof(X, R.V[-1], s.legF, gap=0.011) if hasattr(s, 'legF') else X
        X = edgesmooth(
            X,
            t.Q,
            ((np.abs(P2[:, 0]) < 0.15 * s.k) & (P2[:, 1] > -t.info['no'] - 0.05))
            | (np.abs(P2[:, 0]) > np.abs(P2[:, 0]).max() - 0.02),
        )
        x, z = P2.T
        L = t.info['L']
        fr = t.S < 0.5
        bk = t.S > 0.5
        un = -t.info['Ms'] * h
        sw = (
            1.0 * np.maximum(gauss(P2, (wc, un + 0.03), 0.10), gauss(P2, (-wc, un + 0.03), 0.10))
            + bk * np.exp(-((x / 0.10) ** 2) - ((z + 0.24) / 0.16) ** 2) * 0.95
            + fr * np.exp(-((x / 0.07) ** 2) - ((z + 0.16) / 0.09) ** 2) * 0.55
        )
        cuffx = np.abs(x).max()
        hemd = z + L
        at = dict(
            dirt=dirt
            * (
                np.exp(-np.maximum(hemd, 0) / 0.10)
                * 1.15
                * np.clip(1.5 - t.info['hem'] / s.k / 0.6, 0.35, 1)
                * (np.abs(x) < wc * 1.6)
                + 0.55 * np.exp(-(cuffx - np.abs(x)) / 0.05) * (np.abs(x) > wc * 1.3)
            ),
            sweat=sw * sweat,
            fade=np.clip(
                np.exp(np.minimum(z, 0) / 0.10) * (np.abs(x) < wc * 1.9) + 0.5 * bk * np.exp(-(((z + 0.2) / 0.2) ** 2)),
                0,
                1,
            ),
            seam=np.zeros(len(P2)),
        )
        seam = np.zeros(len(P2))
        if opening == 'round':
            xo = -(0.068 * s.k + 0.13 * np.clip(-z / 0.55, 0, 1) ** 0.8)
            seam = np.maximum(seam, fr * np.exp(-(((x - xo) / 0.006) ** 2)) * (z < -0.03))
        if opening != 'round':
            xo = s.xfront(z)
            seam = np.maximum(seam, fr * np.exp(-(((x - xo) / 0.005) ** 2)) * (z < -t.info['no'] * 0.9))
        seam = np.maximum(seam, 0.55 * np.exp(-(((np.abs(x) - wc * 1.22) / 0.005) ** 2)))
        seam = np.maximum(seam, 0.5 * np.exp(-(((hemd - 0.018) / 0.005) ** 2)))
        at['seam'] = seam
        # Where the fine folds the grid (9 mm) can't resolve grow: gath = vertical folds gathered above and below the belt; elb = horizontal folds at elbow and cuff; arm/armth = diagonal folds radiating from the armpit (armth is the angle around the armpit)
        ax_ = np.abs(x)
        body = np.clip((wc * 1.75 - ax_) / 0.05, 0, 1) * np.clip(
            1 - np.maximum(ax_ - wc, 0) * np.clip((z - un + 0.03) / 0.03, 0, 1) / 0.02, 0, 1
        )
        zb_ = s.beltz - t.info['Z0'] if s.belt else -9.0
        J0 = C.fk(s.b, R.frames[0])[1]
        xe = abs(J0[s.b.bi['lowerarm_l']][0])
        rA = np.hypot(ax_ - wc, z - un)
        at['gath'] = (
            body
            * np.where(
                z > zb_,
                np.exp(-np.abs(z - zb_) / 0.10),
                0.30 * np.exp(-np.abs(z - zb_) / 0.60) + 0.70 * np.exp(-np.abs(z - zb_) / 0.13),
            )
            if s.belt
            else 0 * z
        )
        slv = np.clip((ax_ - wc * 1.15) / 0.04, 0, 1)
        at['elb'] = slv * np.clip(
            np.exp(-(((ax_ - xe) / 0.075) ** 2)) + 0.85 * np.exp(-(cuffx - ax_) / 0.10) + 0.25, 0, 1
        )
        at['arm'] = np.exp(-((rA / 0.17) ** 2)) * np.clip(rA / 0.03, 0, 1)
        at['armth'] = np.arctan2(z - un, wc - ax_)
        at['fade'] = np.clip(
            at['fade']
            + 0.55 * slv * np.exp(-(((ax_ - xe) / 0.05) ** 2)) * bk
            + 0.5 * bk * np.exp(-((x / 0.15) ** 2) - ((z - zb_ + 0.20) / 0.11) ** 2),
            0,
            1,
        )
        at['dirt'] = at['dirt'] + 0.35 * dirt * bk * np.exp(-((x / 0.17) ** 2) - ((z - zb_ + 0.22) / 0.12) ** 2)
        Xf = X
        atf = dict(at)
        skip = np.zeros(len(P2), bool)
        skip[t.neck] = neck_pin and opening == 'round'
        uv = P2 + np.stack([(t.S > 0.5) * 2.7, np.zeros(len(P2))], 1)
        tq = t.Q
        s.robe_ix = np.arange(len(X))
        if opening != 'round':
            no = t.info['no']
            nb = t.neck[t.S[t.neck] >= 0.5]
            aa = np.abs(P2[nb][:, 0]).max()
            fc_ = np.abs(x) / aa - z / no
            md = 1 + (0.016 if opening == 'lapel' else 0.007) * math.hypot(1 / aa, 1 / no)
            inn = (fc_ < md) & (t.S < 0.5)
            tq = t.Q[~inn[t.Q].any(1)]
            u_ = np.unique(tq)
            mp_ = np.full(len(X), -1)
            mp_[u_] = np.arange(len(u_))
            tq = mp_[tq]
            s.robe_ix = u_
            X = edgesmooth(X[u_], tq, (np.abs(P2[u_][:, 0]) < 0.15 * s.k) & (P2[u_][:, 1] > -no - 0.05))
            uv = uv[u_]
            at = {k_: v_[u_] for k_, v_ in at.items()}
            skip = skip[u_]
        Xr, Q, uv, at = P.rim(X, tq, uv, at, skip=skip)
        if neck_pin and opening == 'round':
            Xc, Qc, uc, ac = s.collar(px[:ncol])
            n0 = len(Xr)
            Xr = np.r_[Xr, Xc]
            Q = list(map(tuple, Q)) + [tuple(int(i) + n0 for i in q) for q in Qc]
            uv = np.r_[uv, uc]
            at = {k: np.r_[at[k], ac.get(k, np.zeros(len(Xc)))] for k in at}
        s.robe = P.mesh(f'{s.name}_{name}', Xr, Q, s.col, mat, uv, at)
        s.tX = Xf
        s.solids.append((Xf, W.tri(t.Q), 0))
        s.tat = atf
        if record:
            s.layers.append((smoothrec(rec, W.tri(t.Q), 10), W.tri(t.Q), np.zeros(2 * len(t.Q), np.int32)))
        return s

    def xfront(s, z):
        return (
            -(0.13 * np.clip((-z - s.last.info['no']) / 0.25, 0, 1) ** 0.8) * s.k
            if getattr(s, 'last', None) is not None
            else 0 * z
        )

    def layer(s, name, sel, mat, off=0.0026, X=None, t=None, rimd=0.006, attrs={}):
        """Layer a narrow band of cloth on the garment (collar trim, cuffs, hem binding, patches): take a piece of the pattern and bulge it out slightly"""
        t = t or s.last
        X = (s.tX if X is None else X).copy()
        f = np.asarray(sel(t.P2, t.S, t), float)
        f = f - 0.5 if set(np.unique(f)) <= {0.0, 1.0} else f  # f<0 is the part we want
        ins = f <= 0
        Q = t.Q[ins[t.Q].any(1)]
        P2_ = t.P2.copy()
        e = np.unique(np.sort(np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1), axis=0)
        e = np.r_[e, e[:, ::-1]]
        e = e[
            ~ins[e[:, 0]] & ins[e[:, 1]]
        ]  # Snap the outer ring of points back to the boundary line so the edge isn't jagged
        if len(e):
            tt = (-f[e[:, 1]] / np.maximum(f[e[:, 0]] - f[e[:, 1]], 1e-9))[:, None]
            ac = np.zeros_like(X)
            a2 = np.zeros_like(P2_)
            c_ = np.zeros(len(X))
            np.add.at(ac, e[:, 0], X[e[:, 1]] * (1 - tt) + X[e[:, 0]] * tt)
            np.add.at(a2, e[:, 0], P2_[e[:, 1]] * (1 - tt) + P2_[e[:, 0]] * tt)
            np.add.at(c_, e[:, 0], 1)
            g = c_ > 0
            X[g] = ac[g] / c_[g][:, None]
            P2_[g] = a2[g] / c_[g][:, None]
            Q = Q[(ins | g)[Q].all(1)]
        if len(Q) == 0:
            return s
        N = K.vnormals(X, W.tri(t.Q))
        u = np.unique(Q)
        mp = np.full(len(X), -1)
        mp[u] = np.arange(len(u))
        at = {k: v[u] for k, v in s.tat.items()}
        at['seam'] = np.zeros(len(u))
        at.update({k: np.full(len(u), v) for k, v in attrs.items()})
        Y, Q2, uv, at = P.rim(
            X[u] + N[u] * off, mp[Q], (P2_ + np.stack([t.S * 1.3 + 0.7, 0 * t.S], 1))[u], at, depth=rimd, th=off * 0.6
        )
        P.mesh(f'{s.name}_{name}', Y, Q2, s.col, mat, uv, at)
        return s

    def patch(s, name, Gs, mat, off=0.0032, rimd=0.006, side=0, join=True):
        """Narrow cloth strip on the garment: Gs is a grid in pattern coordinates (a,b,2), 3D positions come from the simulated surface, giving clean straight edges"""
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        t = s.last
        X = s.tX
        NN = K.vnormals(X, W.tri(t.Q))
        bvh = BVHTree.FromPolygons(X.tolist(), W.tri(t.Q).tolist())
        Xs = []
        Qs = []
        us = []
        n = 0
        at = {k: [] for k in s.tat}
        for g in Gs:
            G, sd = g if isinstance(g, tuple) else (g, side)
            ii = np.where((t.S <= 0.5) if sd == 0 else (t.S >= 0.5))[0]
            _, uq = np.unique(np.round(t.P2[ii], 6), axis=0, return_index=True)
            ii = ii[uq]
            D = np.column_stack([X[ii], NN[ii]] + [s.tat[k][ii] for k in s.tat])
            g2 = G.reshape(-1, 2)
            key = (id(t), sd)
            C_ = s.__dict__.setdefault('_itp', {})
            if key not in C_:
                C_[key] = (LinearNDInterpolator(t.P2[ii], D), NearestNDInterpolator(t.P2[ii], D))
            f, fn = C_[key]
            v = f(g2)
            bad = ~np.isfinite(v).all(1)
            v[bad] = fn(g2[bad])
            I = np.arange(len(g2)).reshape(G.shape[:2])
            q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
            Y = v[:, :3]
            Y = softgrid(Y.reshape(*G.shape[:2], 3)).reshape(-1, 3)
            nr = K.vnormals(Y, W.tri(q))
            if (nr * v[:, 3:6]).sum() < 0:
                q = q[:, ::-1]
                nr = -nr
            nn = nr + v[:, 3:6] * 0.6
            nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
            Y = lift(Y + nn * off, nn, bvh, off)
            Xs.append(Y)
            Qs.append(q + n)
            us.append(g2 + sd * 1.3 + 0.7)
            n += len(g2)
            for j, k in enumerate(s.tat):
                at[k].append(v[:, 6 + j] if k != 'seam' else np.zeros(len(g2)))
        Xa, Qa, ua, ata = P.rim(
            np.concatenate(Xs),
            np.concatenate(Qs),
            np.concatenate(us),
            {k: np.concatenate(v) for k, v in at.items()},
            depth=0.002,
            th=0.0045,
        )
        P.mesh(f'{s.name}_{name}', Xa, Qa, s.col, mat, ua, ata)
        return s

    def band2(s, path, w, h=0.0075, side=0, align=0.0):
        """Lay a band of width w along a polyline on the pattern (align 0 centered, ±.5 to one side)"""
        p = np.array(path, float)
        e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = max(3, int(e[-1] / h) + 1)
        q = np.linspace(0, e[-1], n)
        p = np.stack([np.interp(q, e, p[:, i]) for i in (0, 1)], 1)
        for _ in range(3):
            p[1:-1] = (p[:-2] + p[1:-1] * 2 + p[2:]) / 4
        T = np.gradient(p, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        m = max(3, int(w / h) + 1)
        v = np.linspace(-0.5, 0.5, m) + align
        return p[:, None] + N[:, None] * (v * w)[None, :, None]

    def crosscollar(s, mat, w=0.042, name='领缘', down=True, full=False):
        """Crossed-collar trim: one band down each side of the neckline, the left panel's running diagonally down the overlap and covering the right; one across the nape"""
        t = s.last
        k = s.k
        no = t.info['no']
        nl = t.neck
        P2 = t.P2[nl]
        S = t.S[nl]
        a = np.abs(P2[S >= 0.5][:, 0]).max()
        db = max(-P2[S >= 0.5][:, 1].min(), 0.004)
        zend = -t.info['L'] + 0.004 if full else s.beltz - t.info['Z0'] + 0.01
        zz = np.linspace(-no, zend, 30) if down else np.array([-no - 0.012])
        L_ = np.r_[[(a, 0.0)], [(a * 0.5, -no * 0.5)], [(0.004, -no)], np.stack([s.xfront(zz), zz], 1)[1:]]
        R_ = np.array([(-a, 0.0), (-a * 0.5, -no * 0.5), (-0.0, -no - 0.008)])
        th = np.linspace(0, np.pi, 26)
        B_ = np.stack([a * np.cos(th), -db * np.sin(th)], 1)
        Wd = 0.9 * w + 0.021
        al = (0.9 * w - Wd / 2) / Wd  # Overlap outward by 2 cm to cover the cut edge of the body panel
        return s.patch(
            name,
            [(s.band2(R_, Wd, align=al), 0), (s.band2(L_, Wd, align=-al), 0), (s.band2(B_, w * 0.9, align=0.40), 1)],
            mat,
        )

    def collar(s, px, height=0.020, th=0.0045):
        """Round-collar band: a double-layer strip standing snug against the neck"""
        n = len(px)
        R = s.R
        ctr = px.mean(0)
        V = R.V[0]
        prof = [
            (0.0035, -0.006),
            (0.0065, 0.0),
            (0.0062, height * 0.55),
            (0.0035, height),
            (0.0, height * 1.02),
            (-0.0015, height * 0.7),
            (-0.001, 0),
        ]
        Xs = []
        uv = []
        e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(px, axis=0), axis=1))]
        d = px - ctr
        d[:, 2] = 0
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        for a, z in prof:
            Xs.append(px + d * (a - z * 0.30) + np.array([0, 0, 1]) * z)
            uv.append(np.stack([e, np.full(n, z)], 1))
        X = np.concatenate(Xs)
        m = len(prof)
        Q = [
            (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
            for i in range(m - 1)
            for j in range(n)
        ]
        # Button loop on the right side of the neck
        i = np.argmin(np.abs(np.arctan2(px[:, 1] - ctr[1], px[:, 0] - ctr[0]) - math.radians(-155)))
        c = px[i] + d[i] * 0.008 + np.array([0, 0, height * 0.4])
        E, Qe = P.ellipsoid(c, np.array([0.0065, 0.0065, 0.0065]), n=(10, 7))
        X, Q, uv = P.join([(X, Q, np.concatenate(uv)), (E, Qe, E[:, :2])])
        X = R.attach(X)(s.n - 1)
        m = len(X)
        return X, Q, uv, dict(dirt=np.full(m, 0.18), sweat=np.full(m, 0.28), fade=np.zeros(m), seam=np.zeros(m))

    def leather_belt(s, mat, mmetal=None, half=0.0115, plaques=7, tail=0.16, seed=None):
        rad, mt, mk = s.belt
        X, Q, uv, at = P.belt_ring(s.R, s.last.raw, mk, rad, mt, half=half, seed=s.seed)
        parts = [(X, Q, uv)]
        metal = []
        if mmetal:
            for i in range(plaques):
                th = math.radians(20 + 320 * (i + 0.5) / plaques - 90 + (s.rng.uniform(-3, 3)))
                c, n, u = at(th + math.radians(180))
                metal.append(P.plate(c - n * 0.001, n, u, 0.019, half * 1.6, 0.0024))
            c, n, u = at(math.radians(-82))
            metal.append(P.plate(c - n * 0.001, n, u, 0.028, half * 2.5, 0.004))
        if tail:  # Belt tail passes through the buckle and hangs
            th = math.radians(-60)
            c, n, u = at(th)
            pts = []
            sd = np.cross(u, n)
            for q in np.linspace(0, 1, 12):
                pts.append(
                    c
                    + n * (0.004 + 0.016 * math.sin(q * 2.2))
                    + sd * (0.02 * q)
                    + np.array([0, 0, -1]) * tail * q**1.0
                    - u * 0
                )
            T = P.tube(np.array(pts), half * 0.9, 8, flat=0.16, up=n)
            parts.append(T)
        X, Q, uv = P.join(parts)
        s.beltat = at
        P.mesh(s.name + '_革带', X, Q, s.col, mat, uv, dict(dirt=np.full(len(X), 0.15), crease=np.zeros(len(X))))
        if metal:
            X, Q, _ = P.join(metal)
            P.mesh(s.name + '_带銙', X, Q, s.col, mmetal, smooth=False)
        return s

    def sash(s, mat, half=0.02, th=0.012, tails=2, L=0.26, theta=-70, seed=0, w=0.05):
        """Cloth sash: wrapped once with a twist, knotted, two ends hanging"""
        rad, mt, mk = s.belt
        r = np.random.default_rng(seed + s.seed)
        X, Q, uv, at = P.belt_ring(s.R, s.last.raw, mk, rad, mt, half=half, th=th, seed=seed, q=70)
        n = 120
        ang = np.arange(n) / n * 2 * np.pi
        B = mt(s.n - 1)
        l = (X - B[3]) @ B[:3].T
        a = np.arctan2(l[:, 1], l[:, 0])
        rr = np.hypot(l[:, 0], l[:, 1])
        w_ = 0.0035 * np.sin(a * 9 + l[:, 2] * 230) + 0.002 * np.sin(a * 23 - l[:, 2] * 300)
        l[:, 0] *= (rr + w_) / rr
        l[:, 1] *= (rr + w_) / rr
        l[:, 2] += 0.003 * np.sin(a * 4 + 1)
        X = l @ B[:3] + B[3]
        at0 = dict(
            dirt=np.full(len(X), 0.45),
            sweat=np.zeros(len(X)),
            fade=np.full(len(X), 0.4),
            seam=0.6 * (np.sin(a * 9 + l[:, 2] * 230) < -0.6),
        )
        P.mesh(s.name + '_腰带', X, Q, s.col, mat, uv, at0)
        s.beltat = at
        c, nn, u = at(math.radians(theta))
        E, Qe = P.ellipsoid(c + nn * 0.006, np.array([0.017, 0.013, 0.019]), n=(16, 12))
        E = E + 0.0025 * np.sin(E * 300 + seed)
        P.mesh(
            s.name + '_腰结',
            E,
            Qe,
            s.col,
            mat,
            E[:, [0, 2]],
            dict(dirt=np.full(len(E), 0.4), sweat=np.zeros(len(E)), fade=np.zeros(len(E)), seam=np.zeros(len(E))),
        )
        for i in range(tails):
            s.ribbon(
                mat,
                c + nn * 0.012 + np.cross(u, nn) * (0.008 * (i * 2 - 1)),
                -np.array([0, 0, 1.0]) + nn * 0.25 + np.cross(u, nn) * (0.25 * (i * 2 - 1)),
                L * (1 - 0.2 * i),
                w * 0.55,
                w,
                nn,
                name=f'腰带头{i}',
            )
        return s

    def ribbon(
        s,
        mat,
        top,
        d,
        L,
        w0,
        w1,
        nrm,
        name='带子',
        h=0.007,
        frames=70,
        bone=None,
        attrs=None,
        wind=(0, 0, 0),
        bend=6e-5,
        coll=True,
        pin_rows=2,
        thick=0.006,
    ):
        """Cloth strip fixed at one end, settled in the final pose."""
        P2, Q, I = P.strip_grid(L, w0, w1, h)
        d = C.unit(d)
        sd = C.unit(np.cross(d, nrm))
        tq = -P2[:, 1] / L
        tw = (s.rng.uniform(-1, 1) * 1.1) * tq + 0.25 * np.sin(tq * 7 + s.rng.uniform(0, 6))
        nn_ = C.unit(np.cross(sd, d))
        X = np.asarray(top) + P2[:, :1] * (np.cos(tw)[:, None] * sd + np.sin(tw)[:, None] * nn_) - P2[:, 1:2] * d
        c = K.Cloth()
        c.X = X
        K.finish(c, P2, Q, h, bend=bend)
        V = s.R.V[-1]
        F = s.R.F
        pt = s.R.part
        Vs = [V]
        Fs = [F]
        Ps = [pt]
        n = len(V)
        if coll:
            for Y, T, q in s.solid():
                Vs.append(Y)
                Fs.append(T + n)
                Ps.append(np.full(len(T), q))
                n += len(Y)
        V = np.concatenate(Vs)
        F = np.concatenate(Fs).astype(np.int32)
        pt = np.concatenate(Ps).astype(np.int32)
        pin = np.where(P2[:, 1] > -h * pin_rows)[0]
        p0 = X[pin]
        X, _ = K.simulate(
            c,
            [V] * frames,
            F,
            pt,
            thick=thick,
            pins=(pin, lambda f: p0),
            self_d=0.006,
            fit=3,
            wind=wind,
            drag=1.5,
            damp=0.998,
            verbose=False,
        )
        X = K.smooth(X, Q, 1)
        z = P2[:, 1]
        at = dict(
            dirt=0.2 + 0.5 * np.exp(-(z + L) / 0.05),
            sweat=np.zeros(len(X)),
            fade=np.full(len(X), 0.3),
            seam=np.zeros(len(X)),
        )
        at.update(attrs or {})
        X, Q, uv, at = P.rim(X, Q, P2, at, depth=0.004, th=0.0012)
        if bone:
            X = s.unpose(X, bone)
        o = P.mesh(f'{s.name}_{name}', X, Q, s.col, mat, uv, at)
        if bone:
            P.bone_parent(o, s.b.rig, bone)
        return o

    def solid(s):
        return s.solids

    def unpose(s, X, bone):
        D, p = s.R.fk[-1]
        i = s.b.bi[bone]
        h = s.b.R[i][:3, 3]
        return (np.asarray(X) - p[i]) @ D[i] + h

    def pose_pt(s, X, bone):
        D, p = s.R.fk[-1]
        i = s.b.bi[bone]
        h = s.b.R[i][:3, 3]
        return (np.asarray(X) - h) @ D[i].T + p[i]

    # Head
    def futou(
        s,
        mat,
        h=0.046,
        band=(0.031, -0.006),
        tails=0.24,
        tail_w=0.030,
        tail_wind=(0, 0, 0),
        pad=0.004,
        tie=None,
        wraps=3,
        slant=0.008,
        wrapw=(0.012, 0.005),
        lean=10,
        fit=0.72,
        lobes=None,
        tail_dir=0.42,
        crease=1.0,
        **k,
    ):
        """Futou: soft cloth over the inner frame, tied with two or three slanting wraps across the forehead, knotted at the back with two hanging tails. h = height of the frame; band = front and back rim height above the eyes; slant = angle of the wraps"""
        fc = s.fc
        att = lambda n, d=0.12, f=0.15: dict(
            dirt=np.full(n, d), sweat=np.zeros(n), fade=np.full(n, f), seam=np.zeros(n)
        )
        X, Q, P2, info = P.drape_head(
            s.b,
            fc,
            P.lobes_tang(fc, h=h, lean=lean) if lobes is None else lobes,
            band=band,
            pad=pad,
            seed=s.seed,
            tie=tie or (h * 0.05, 0.052, 0.034, 0.020, 8),
            fit=fit,
            **k,
        )
        s.hm = info
        X = edgesmooth(K.smooth(X, Q, 1), Q, it=10)
        X, Q, uv, at = P.rim(X, Q, P2, att(len(X)), depth=0.006, th=0.0012)
        s.rigid('幞头', X, Q, mat, uv, at)
        if wraps:
            X, Q, uv = P.wraps(info, n=wraps, seed=s.seed, slant=slant, w=wrapw)
            s.rigid('幞头勒', X, Q, mat, uv, att(len(X)))
        X, Q = P.undercap(s.b, info)
        s.rigid('衬帽', X, Q, mat, X[:, [0, 2]], att(len(X), 0.1))
        s.knot(mat, info, tails, tail_w, tail_wind, tail_dir)
        return s

    def knot(
        s,
        mat,
        info,
        tails=0.24,
        tail_w=0.03,
        tail_wind=(0, 0, 0),
        tail_dir=0.42,
        theta=90,
        name='幞头脚',
        size=1.0,
        z=0.002,
    ):
        th = math.radians(theta)
        rr = (
            np.interp(
                (th / (2 * np.pi) % 1) * len(info['r']), np.arange(len(info['r']) + 1), np.r_[info['r'], info['r'][0]]
            )
            + 0.013
        )
        o = np.array([math.cos(th), math.sin(th), 0])
        sd = np.array([-o[1], o[0], 0])
        c = info['R'] @ (o * rr + np.array([0, 0, z])) + info['o']
        E, Qe = P.ellipsoid(c, np.array([0.016, 0.011, 0.012]) * size, np.stack([sd, o, [0, 0, 1]], 1), n=(14, 10))
        E = E + 0.0018 * np.sin(E * 230 + s.seed)
        s.rigid(
            name + '结',
            E,
            Qe,
            mat,
            E[:, [0, 2]],
            dict(dirt=np.full(len(E), 0.1), sweat=np.zeros(len(E)), fade=np.zeros(len(E)), seam=np.zeros(len(E))),
        )
        D, _ = s.R.fk[-1]
        Dh = D[s.b.bi['head']]
        if tails:
            for sg in (1, -1):
                s.ribbon(
                    mat,
                    s.pose_pt(c + sd * sg * 0.010 + o * 0.005 - np.array([0, 0, 0.002]), 'head'),
                    Dh @ (sd * sg * tail_dir + o * 0.40 + np.array([0, 0, -0.80])),
                    tails * (1 + 0.11 * sg * (s.seed % 3 - 1)),
                    tail_w * 0.55,
                    tail_w,
                    Dh @ (o + np.array([0, 0, 0.3])),
                    name=f'{name}{"l" if sg>0 else "r"}',
                    bone='head',
                    wind=tail_wind,
                    bend=3e-5,
                    thick=0.004,
                )

    def rigid(s, name, X, Q, mat, uv=None, attrs={}, bone='head', smooth=True):
        o = P.mesh(f'{s.name}_{name}', X, Q, s.col, mat, uv, attrs, smooth)
        P.bone_parent(o, s.b.rig, bone)
        return o

    def seat(s, spec, z=0.004, parts=(0, 3, 4), it=3, names=('pelvis', 'spine', 'thigh')):
        """Sitting, squatting: place the pelvis so buttocks and legs just touch the ground"""
        spec = dict(spec)
        m = np.isin(np.array([1]), [1])
        dom = s.b.W.argmax(1)
        nm = np.array(s.b.bones)
        ok = s.b.isbody & np.array([any(q in x for q in names) for x in nm])[dom]
        for _ in range(it):
            V = C.skin(s.b, C.solve(s.b, spec))
            dz = V[ok, 2].min() - z
            q = list(spec['pelvis'])
            q[2] -= dz
            spec['pelvis'] = tuple(q)
        print(f'  {s.name} seated pelvis {spec["pelvis"][2]:.3f}')
        return spec

    def fur(s, name, strands, rad, mat=None, tip=0.25):
        o = P.curves(f'{s.name}_{name}', strands, rad, s.col, mat or s.mhair, tip)
        P.bone_parent(o, s.b.rig, 'head')
        return o

    def beard(s, style, length=1.0, dens=1.0, rad=0.00011):
        for i, S in enumerate(P.beard(s.b, s.fc, style, s.rng, length, dens)):
            s.fur(f'须{i}', S, rad)
        s.stub = 1.0
        return s

    def nape(s, n=2600, rad=0.00013, **k):
        s.fur('鬓发', P.hairline(s.b, s.fc, s.rng, n=n, **k), rad)
        return s

    def put_trousers(s, cut=None):
        X, Q, uv, at, mat = s.tr_mesh
        if cut is not None:
            k = uv[:, 1] < cut
            Q = Q[k[Q].all(1)]
            u = np.unique(Q)
            mp = np.full(len(X), -1)
            mp[u] = np.arange(len(u))
            X = X[u]
            uv = uv[u]
            at = {a: v[u] for a, v in at.items()}
            Q = mp[Q]
        P.mesh(s.name + '_裤', X, Q, s.col, mat, uv, at)

    # Finishing: keep only the visible parts of the body
    def finish(s, keep=None, trouser_cut='auto'):
        if hasattr(s, 'tr_mesh') and s.solids:
            X_, *r_ = s.tr_mesh
            X_ = under(
                np.asarray(X_, float),
                s.R.V[-1],
                s.legF,
                *s.solids[0][:2],
                **(dict(gap=0.012, cap=0.006, soft=0.05) if getattr(s, 'nolift', False) else {}),
            )
            X_ = tuckin(X_, *s.solids[0][:2], gap=0.008, far=0.06) if getattr(s, 'nolift', False) else X_
            X_ = slim(X_, s.R.V[-1], s.legF, s.trcap) if getattr(s, 'trcap', None) else X_
            s.tr_mesh = (X_, *r_)
        if (
            hasattr(s, 'tr_mesh') and s.belt and not s.show['upper']
        ):  # Raising a leg makes the trouser waist poke out of the robe: drop all of the waist above the belt plane
            X_, Q_, uv_, at_, m_ = s.tr_mesh
            B_ = s.belt[1](s.n - 1)
            lz_ = ((X_ - B_[3]) @ B_[:3].T)[:, 2]
            bad = (lz_ > -0.02 * s.k) & (uv_[:, 1] > s.tr.info['zc'] - 0.02)
            Q_ = np.asarray(Q_)
            s.tr_mesh = (X_, Q_[~bad[Q_].any(1)], uv_, at_, m_)
        if hasattr(s, 'tr_mesh'):
            s.put_trousers(
                (s.beltz - 0.03 * s.k) * 1.05
                if trouser_cut == 'auto' and s.belt
                else (None if trouser_cut == 'auto' else trouser_cut)
            )
        b = s.b
        o = b.obj
        V = b.V
        j = C.joints(b)
        I = b.bi
        sh = s.show
        dom = b.W.argmax(1)
        nm = b.bones
        k = np.zeros(len(V), bool)
        hd = np.isin(dom, [I['head'], I['neck_01']])
        k |= hd
        nk = j['neck_01']
        near = np.linalg.norm(V - (nk + np.array([0, 0, -0.01])), axis=1)
        k |= near < (0.095 + sh['chest']) * s.k
        for sd in 'lr':
            hb = [
                I[x]
                for x in nm
                if x.endswith('_' + sd) and any(q in x for q in ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
            ]
            k |= np.isin(dom, hb)
            w = j['hand_' + sd]
            e = j['lowerarm_' + sd]
            u = (e - w) / np.linalg.norm(e - w)
            t = (V - w) @ u
            k |= (np.isin(dom, [I['lowerarm_' + sd], I['upperarm_' + sd]])) & (t < sh['arm'])
            if sh['foot'] or sh['shin'] > 0:
                k |= np.isin(dom, [I[x + sd] for x in ('foot_', 'ball_')])
                k |= np.isin(dom, [I['calf_' + sd], I['thigh_' + sd]]) & (V[:, 2] < sh['shin'] * s.k)
        k &= b.isbody
        if s.hm is not None:  # Remove the scalp covered by the hat
            l = (V - s.hm['o']) @ s.hm['R']
            k &= ~((l[:, 2] > 0.004) & hd)
        if keep is not None:
            k = keep(s, k)
        fc = s.fc
        hair = P.scalp_attr(b, fc)
        X = V
        ax = np.abs(X[:, 0])
        fl = np.maximum(
            np.exp(-(((ax - 0.040) / 0.02) ** 2 + ((X[:, 2] - (fc['mouth'][2] + 0.030)) / 0.02) ** 2))
            * (X[:, 1] < fc['ear_y'] - 0.02),
            np.exp(-((ax / 0.014) ** 2 + ((X[:, 2] - (fc['mouth'][2] + 0.030)) / 0.014) ** 2))
            * (X[:, 1] < fc['mouth'][1] + 0.02),
        )
        fl[b.grp['ears']] = 0.8
        P.set_attr(o, 'hair', hair)
        P.set_attr(o, 'flush', fl)
        mz = fc['mouth'][2]
        P.set_attr(
            o,
            'stub',
            getattr(s, 'stub', 0)
            * np.clip((fc['lip_top'] + 0.012 - X[:, 2]) / 0.01, 0, 1)
            * np.clip((X[:, 2] - fc['chin'] + 0.03) / 0.02, 0, 1)
            * (X[:, 1] < fc['ear_y'] - 0.01)
            * hd,
        )
        d = np.zeros(len(V))
        for sd in 'lr':
            d = np.maximum(
                d,
                np.isin(
                    dom,
                    [
                        I[x]
                        for x in nm
                        if x.endswith('_' + sd)
                        and any(q in x for q in ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky'))
                    ],
                )
                * 0.45,
            )
            d = np.maximum(d, np.isin(dom, [I[x + sd] for x in ('foot_', 'ball_')]) * 0.9)
        d = np.maximum(d, np.clip(1 - V[:, 2] / 0.35, 0, 1) * 0.7 * b.isbody)
        P.set_attr(o, 'dirt', d)
        # Delete faces
        import bmesh

        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not k[v.index]], context='VERTS')
        bm.to_mesh(o.data)
        bm.free()
        for m in list(o.modifiers):
            if m.type != 'ARMATURE':
                o.modifiers.remove(m)

        def setm(ob, m):
            ob.data.materials.clear()
            ob.data.materials.append(m)
            ob.data.polygons.foreach_set('use_smooth', np.ones(len(ob.data.polygons), bool))
            ob.data.polygons.foreach_set('material_index', np.zeros(len(ob.data.polygons), np.int32))

        setm(o, s.mskin)
        for kd, m in (('Eyes', s.meye), ('Eyebrows', s.mbrow), ('Eyelashes', s.mlash)):
            if kd in b.parts:
                setm(b.parts[kd], m)
                b.parts[kd].name = f'{s.name}_{kd}'
                for x in list(b.parts[kd].modifiers):
                    if x.type not in ('ARMATURE',):
                        b.parts[kd].modifiers.remove(x)
        # Pieces of the same fabric (futou + band + knot + tails, sash + knot + ends) are joined into one object: Object Info random is per object, so otherwise one head gets two colors
        grp = {}
        for x in list(s.col.objects):
            if x.type == 'MESH' and len(x.modifiers) == 0 and x.data.materials:
                grp.setdefault((x.data.materials[0].name, x.parent_bone if x.parent else ''), []).append(x)
        for l in grp.values():
            if len(l) > 1:
                with bpy.context.temp_override(
                    active_object=l[0], object=l[0], selected_objects=l, selected_editable_objects=l
                ):
                    bpy.ops.object.join()
        for x in s.col.objects:  # Bleach the fold crests and dust the troughs: a -1..1 value from mesh convexity
            if x.type == 'MESH' and x.data.attributes.get('fade'):
                m_ = x.data
                n_ = len(m_.vertices)
                Y = np.empty(n_ * 3)
                m_.vertices.foreach_get('co', Y)
                Y = Y.reshape(-1, 3)
                Nn = np.empty(n_ * 3)
                m_.vertices.foreach_get('normal', Nn)
                Nn = Nn.reshape(-1, 3)
                E_ = np.empty(len(m_.edges) * 2, int)
                m_.edges.foreach_get('vertices', E_)
                E_ = E_.reshape(-1, 2)
                c_ = np.bincount(E_.ravel(), minlength=n_) + 1e-9
                le = np.linalg.norm(Y[E_[:, 0]] - Y[E_[:, 1]], axis=1).mean()
                av = lambda Z: (
                    lambda S: (
                        np.add.at(S, E_[:, 0], Z[E_[:, 1]]),
                        np.add.at(S, E_[:, 1], Z[E_[:, 0]]),
                        S / c_.reshape(-1, *[1] * (Z.ndim - 1)),
                    )[2]
                )(np.zeros_like(Z))
                Z = Y
                for _ in range(3):
                    Z = 0.3 * Z + 0.7 * av(Z)
                cv = ((Y - Z) * Nn).sum(1) / le
                for _ in range(2):
                    cv = 0.4 * cv + 0.6 * av(cv)
                P.set_attr(x, 'cav', np.clip(cv * 2.2, -1, 1))
        b.rig.hide_render = True
        b.rig.display_type = 'WIRE'
        # Soles to z=0: lift the whole person together
        dg = bpy.context.evaluated_depsgraph_get()
        lo = 9.0
        for x in s.col.objects:
            if (
                x.type == 'MESH'
                and any(q in x.name for q in ('靴', '鞋', '履'))
                or (x is o and s.show['foot'] and s.sole == 0)
            ):
                lo = min(lo, min((x.matrix_world @ v.co).z for v in x.evaluated_get(dg).data.vertices))
        s.lift = -lo if -0.05 < lo < 0 and not getattr(s, 'nolift', False) else 0.0
        for x in s.col.objects:
            if x.parent is None:
                x.location.z += s.lift
        bpy.context.view_layer.update()
        for x in s.col.objects:  # Cloth dragging on the floor must not go below ground
            if x.type == 'MESH' and len(x.modifiers) == 0 and x.parent is None:
                m_ = x.data
                Y = np.empty(len(m_.vertices) * 3)
                m_.vertices.foreach_get('co', Y)
                Y[2::3] = np.maximum(Y[2::3], 0.0015 + 0.0015 * np.sin(Y[0::3] * 90) * np.sin(Y[1::3] * 80) - s.lift)
                m_.vertices.foreach_set('co', Y)
                m_.update()
        tri = sum(sum(len(p.vertices) - 2 for p in x.data.polygons) for x in s.col.objects if x.type == 'MESH')
        print(f'{s.name} triangles {tri}  objects {len(s.col.objects)}  time {time.time()-s.t0:.0f}s', flush=True)
        s.tris = tri
        return s

    # ---------- Women's dress ----------
    def skirt(
        s,
        mat,
        top=1.20,
        hem=0.02,
        W0=1.9,
        W1=2.9,
        h=0.0115,
        thick=0.008,
        bend=1.2e-4,
        wind=(0, 0, 0),
        drag=0.5,
        sub=14,
        band=None,
        half=0.022,
        seed=0,
        mu=0.30,
        self_d=0.0085,
        tilt=0.0,
        gap=0.010,
        dirt=1.0,
        bandz=0.0,
        low=0.0,
        pleats=40,
    ):
        prev = getattr(s, 'last', None)
        R = s.R
        t = W.skirt(R, h=h, top=top, hem=hem, W0=W0, W1=W1, seed=seed + s.seed)
        t.ci, t.rl, t.al, _ = K.constraints(
            t.P2,
            t.Q,
            bend=bend,
            rest3=np.stack(
                [
                    (W0 + (W1 - W0) * np.clip(-t.P2[:, 1] / t.info['L'], 0, 1)) * s.k / (2 * np.pi) * np.cos(t.a),
                    (W0 + (W1 - W0) * np.clip(-t.P2[:, 1] / t.info['L'], 0, 1)) * s.k / (2 * np.pi) * np.sin(t.a),
                    t.P2[:, 1],
                ],
                1,
            ),
        )
        zb = t.info['top'] - half * 1.2
        rad, mt, _ = R.hull(
            zb,
            'spine_03' if zb > C.fk(s.b, R.frames[0])[1][s.b.bi['spine_03']][2] - 0.02 else 'spine_02',
            half=0.03,
            parts=(0,),
            tilt=tilt,
        )
        mk = np.ones(len(t.X), bool) * (t.P2[:, 1] > -0.10)
        z = t.P2[:, 1]
        pi = np.where(z > -half * 1.9)[0]
        B0 = mt(0)
        l0 = (t.X[pi] - B0[3]) @ B0[:3].T
        th = np.arctan2(l0[:, 1], l0[:, 0])
        r0 = np.hypot(l0[:, 0], l0[:, 1])
        npl = pleats
        q = t.a[pi] * npl + 0.6 * np.sin(t.a[pi] * 5 + s.seed)
        r1 = (
            np.interp((th / (2 * np.pi) % 1) * len(rad), np.arange(len(rad) + 1), np.r_[rad, rad[0]])
            + gap
            + 0.0065
            + 0.0065 * np.sin(q) * (1 + 0.25 * np.sin(t.a[pi] * 7))
        )
        th1 = th + 0.010 * np.cos(q)

        def at(f):
            u = A.sm(f / 22.0)
            r = r0 * (1 - u) + r1 * u
            a_ = th * (1 - u) + th1 * u
            B = mt(f)
            return np.stack([r * np.cos(a_), r * np.sin(a_), l0[:, 2]], 1) @ B[:3] + B[3]

        V, F, p = R.collider(s.layers)
        X, rec = K.simulate(
            t,
            V,
            F,
            p,
            thick=thick,
            pins=(pi, at),
            self_d=self_d,
            wind=wind,
            drag=drag,
            sub=sub,
            mu=mu,
            fit=22,
            record=1,
        )
        t.raw = X
        s.last = t
        X = K.smooth(X, t.Q, 2)
        z = t.P2[:, 1]
        hd = z + t.info['L']
        at = dict(
            dirt=dirt * np.exp(-np.maximum(hd, 0) / 0.09) * 1.2,
            sweat=np.zeros(len(X)),
            fade=0.35 * np.exp(-(((z + 0.45) / 0.25) ** 2)),
            seam=np.maximum(0.4 * np.exp(-(((hd - 0.02) / 0.005) ** 2)), 0),
            gath=0.10 + 0.80 * np.exp(z / 0.22),
        )
        uv = t.P2.copy()
        Q = t.Q
        # UVs would span the whole panel at the seam: give that column of faces its own UVs
        w_ = (W0 + (W1 - W0) * np.clip(-z / t.info['L'], 0, 1)) * s.k
        Xr, Q2, uvr, at = P.rim(X, Q, uv, at)
        fu = uvr[np.asarray(Q2)].copy()
        wide = (fu[:, :, 0].max(1) - fu[:, :, 0].min(1)) > 0.6
        fu[:, :, 0] = np.where(wide[:, None] & (fu[:, :, 0] < 0), fu[:, :, 0] + W1 * s.k, fu[:, :, 0])
        o = P.mesh(s.name + '_裙', Xr, Q2, s.col, mat, fu.reshape(-1, 2), at)
        s.tX = X
        s.solids.append((X, W.tri(Q), 0))
        s.belt = (rad, mt, mk)
        s.tat = at
        if (
            getattr(s, 'robe', None) is not None and prev is not None
        ):  # Short jacket tucked into the skirt waist: pulled in below the band, bulging out above it
            me = s.robe.data
            Y = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get('co', Y)
            Y = Y.reshape(-1, 3)
            ix = np.where(np.abs(prev.P2[s.robe_ix][:, 0]) < prev.info['wc'] * 1.06)[0]
            B = mt(s.n - 1)
            l = (Y[ix] - B[3]) @ B[:3].T
            r = np.hypot(l[:, 0], l[:, 1])
            a_ = (np.arctan2(l[:, 1], l[:, 0]) / (2 * np.pi) % 1) * len(rad)
            rm = np.interp(a_, np.arange(len(rad) + 1), np.r_[rad, rad[0]]) + gap
            lz = l[:, 2]
            cp = rm - 0.006 + np.maximum(lz - half * 0.9, 0) * 1.1
            q = np.where((lz > -0.30) & (lz < 0.07) & (r > cp), cp / np.maximum(r, 1e-6), 1.0)
            l[:, :2] *= q[:, None]
            Y[ix] = l @ B[:3] + B[3]
            me.vertices.foreach_set('co', Y.ravel())
            me.update()
            import bmesh

            dl = set(ix[lz < -0.11].tolist())
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index in dl], context='VERTS')
            bm.to_mesh(me)
            bm.free()  # Cut off the tucked-in, hidden jacket hem so it doesn't show through the skirt pleats
        if band:  # Skirt waistband: a wide band cinched over the pleats
            X2, Q3, uv2, atf = P.belt_ring(
                R, t.raw, mk, rad, mt, half=half * 1.05, th=0.004, q=60, seed=s.seed, sag=0.0
            )
            s.beltat = atf
            P.mesh(
                s.name + '_裙头',
                X2,
                Q3,
                s.col,
                band,
                uv2,
                dict(
                    dirt=np.full(len(X2), 0.12), sweat=np.zeros(len(X2)), fade=np.zeros(len(X2)), seam=np.zeros(len(X2))
                ),
            )
        return s

    def shawl(
        s,
        mat,
        path=None,
        w=0.42,
        L=None,
        name='披帛',
        ends=(0.55, 0.40),
        spread=0.085,
        h=0.012,
        frames=90,
        neckz=0.0,
        gather=0.16,
        wind=(0, 0, 0),
    ):
        """Shawl scarf: a long thin strip over the upper back, ends hanging in front of the shoulders (waypoints can be given). Posed along the path and pleated first, then settled."""
        D, p = s.R.fk[-1]
        I = s.b.bi
        Dc = D[I['spine_03']]
        sh = lambda q: p[I['upperarm_' + q]]
        nk = p[I['neck_01']]
        k = s.k
        Vp, Fp = s._allsolid(True)
        T = BVHTree.FromPolygons(Vp.tolist(), Fp.tolist())

        def surf(q, d, g=0.012):
            r = T.ray_cast(Vector(np.asarray(q) + np.asarray(d) * 0.5), Vector(-np.asarray(d)), 0.5)
            return np.array(r[0]) + np.asarray(d) * g if r[0] is not None else np.asarray(q)

        up = Dc @ np.array([0, 0, 1.0])
        bk = Dc @ np.array([0, 1.0, 0])
        lf = Dc @ np.array([1.0, 0, 0])
        if path is None:
            a = nk + lf * spread * k
            b_ = nk - lf * spread * k
            pts = []
            fr = lambda c, dz: surf(c - up * dz * k, -bk)
            pts = (
                [fr(a + lf * 0.02, 0.10 + ends[0] * q) for q in (1.0, 0.75, 0.5, 0.25)]
                + [
                    fr(a + lf * 0.012, 0.10),
                    fr(a + lf * 0.01, 0.04),
                    surf(a, up),
                    surf(a + bk * 0.05 - up * 0.05, bk),
                    surf(nk - up * (0.105 + neckz) * k + lf * 0.04, bk),
                    surf(nk - up * (0.115 + neckz) * k, bk),
                    surf(nk - up * (0.105 + neckz) * k - lf * 0.04, bk),
                    surf(b_ + bk * 0.05 - up * 0.05, bk),
                    surf(b_, up),
                    fr(b_ - lf * 0.01, 0.04),
                    fr(b_ - lf * 0.012, 0.10),
                ]
                + [fr(b_ - lf * 0.02, 0.10 + ends[1] * q) for q in (0.25, 0.5, 0.75, 1.0)]
            )
        else:
            pts = path(dict(nk=nk, up=up, bk=bk, lf=lf, surf=surf, D=D, p=p, I=I, k=k))
        pts = P.resample(np.array(pts), 200, False)
        for _ in range(6):
            pts[1:-1] = (pts[:-2] + pts[1:-1] * 2 + pts[2:]) / 4
        e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        Lt = e[-1]
        P2, Q, I2 = P.strip_grid(Lt, w, w, h)
        t = -P2[:, 1]
        C0 = np.stack([np.interp(t, e, pts[:, i]) for i in range(3)], 1)
        Tg = np.gradient(pts, axis=0)
        Tg /= np.linalg.norm(Tg, axis=1, keepdims=True)
        Tg = np.stack([np.interp(t, e, Tg[:, i]) for i in range(3)], 1)
        cen = nk - up * 0.12
        Nn = C0 - cen
        Nn -= up * (Nn @ up)[:, None] * 0.6
        Nn -= Tg * (Nn * Tg).sum(1)[:, None]
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
        Sd = np.cross(Tg, Nn)
        u = P2[:, 0] / w
        g = gather / w
        pl = 8
        X = (
            C0
            + Sd * (u * w * g)[:, None]
            + Nn * ((0.010 + 0.0075 * np.cos(u * 2 * np.pi * pl + 0.8 * np.sin(t * 5))) * 1.0 + 0.004)[:, None]
        )
        c = K.Cloth()
        c.X = X
        K.finish(c, P2, Q, h, bend=2e-5)
        V = s.R.V[-1]
        Vs, Fs = Vp, Fp
        part = np.zeros(len(Fs), np.int32)
        X, _ = K.simulate(
            c,
            [Vs] * frames,
            Fs.astype(np.int32),
            part,
            thick=0.006,
            self_d=0.0075,
            fit=20,
            mu=0.75,
            smu=0.5,
            wind=wind,
            drag=2.0,
            damp=0.99,
        )
        X = K.smooth(X, Q, 2)
        Yk, Tk = s._prox[-1]
        bk_ = BVHTree.FromPolygons(Yk.tolist(), Tk.tolist())
        ax = np.array([Yk[:, 0].mean(), Yk[:, 1].mean()])
        zt_ = (
            Yk[:, 2].max() - 0.02
        )  # If the hanging ends get into the skirt: pull them out horizontally past the skirt surface

        def pull(X):
            for i, x in enumerate(X):
                if x[2] > zt_:
                    continue
                d = np.r_[x[:2] - ax, 0]
                r = np.linalg.norm(d)
                d /= r
                h = bk_.ray_cast(Vector(x + d * 0.12), Vector(-d), 0.125)
                if h[0] is not None:
                    X[i] = np.array(h[0]) + d * 0.007
            return X

        for _ in range(3):
            X = pull(X)
            X = outof(X, *s.solids[0][:2], 0.006, 0.05)
            X = K.smooth(X, Q, 1)
        X = K.smooth(X, Q, 1)
        at = dict(
            dirt=0.12 + 0.35 * np.exp(-np.minimum(t, Lt - t) / 0.05),
            sweat=np.zeros(len(X)),
            fade=np.full(len(X), 0.3),
            seam=np.zeros(len(X)),
        )
        X, Q, uv, at = P.rim(X, Q, P2, at, depth=0.006, th=0.0012)
        P.mesh(f'{s.name}_{name}', X, Q, s.col, mat, uv, at)
        return s

    def handcloth(s, name, mat, size, pins, c, h=0.009, frames=90, up=0.05, yaw=0.0):
        """A piece of cloth held in the hands: pins=[(cloth coordinate (u,v), world position)], the rest rests on the legs"""
        m, n = int(size[0] / 2 / h), int(size[1] / 2 / h)
        A = np.stack(np.meshgrid(np.arange(-m, m + 1) * h, np.arange(-n, n + 1) * h, indexing='ij'), -1)
        g = K.Grid()
        g.sheet(A[:, ::-1], 0)
        P2, S, Q = g.done()
        c_ = K.Cloth()
        a = math.radians(yaw)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        q = P2 @ R.T
        c_.X = np.c_[
            q + np.asarray(c)[:2], np.full(len(q), c[2] + up) + 0.012 * np.sin(P2[:, 0] * 40) * np.cos(P2[:, 1] * 31)
        ]
        K.finish(c_, P2, Q, h, bend=3e-5)
        pi = []
        tg = []
        for uv, w in pins:
            k = np.argsort(((P2 - np.array(uv)) ** 2).sum(1))[:9]
            pi += list(k)
            tg += [np.asarray(w) + np.r_[(P2[j] - np.array(uv)) @ R.T * 0.5, 0] for j in k]
        pi = np.array(pi)
        tg = np.array(tg)
        X0 = c_.X[pi].copy()
        at = lambda f: X0 * (1 - A_(f)) + tg * A_(f)
        A_ = lambda f: float(A2(min(1.0, f / 30.0)))
        A2 = lambda q: q * q * (3 - 2 * q)
        Vs, Fs = s._allsolid()
        X, _ = K.simulate(
            c_,
            [Vs] * frames,
            Fs.astype(np.int32),
            np.zeros(len(Fs), np.int32),
            thick=0.005,
            pins=(pi, at),
            self_d=0.007,
            fit=4,
            mu=0.5,
            damp=0.995,
        )
        X = K.smooth(X, Q, 1)
        ed = np.minimum(size[0] / 2 - np.abs(P2[:, 0]), size[1] / 2 - np.abs(P2[:, 1]))
        X, Q, uv, at_ = P.rim(
            X,
            Q,
            P2,
            dict(
                dirt=np.full(len(X), 0.2),
                sweat=np.zeros(len(X)),
                fade=np.full(len(X), 0.3),
                seam=0.7 * np.exp(-(((ed - 0.012) / 0.004) ** 2)),
            ),
            depth=0.005,
            th=0.0012,
        )
        P.mesh(f'{s.name}_{name}', X, Q, s.col, mat, uv, at_)
        return s

    def _allsolid(s, fat=False):
        """fat: smooth the folds and push the garment out slightly first, so a shawl laid over it rides on the fold crests instead of sinking into the creases"""
        Vs = [s.R.V[-1]]
        Fs = [s.R.F]
        n = len(Vs[0])
        L = s.solids
        if fat:
            L = [
                (
                    lambda Z: (
                        Z
                        + K.vnormals(Z, T)
                        * np.clip(np.percentile(((Y - Z) * K.vnormals(Z, T)).sum(1), 92), 0.003, 0.016),
                        T,
                        q,
                    )
                )(smoothrec([Y], T, 25)[0])
                for Y, T, q in s.solids
            ]
            s._prox = [(Y, T) for Y, T, _ in L]
        for Y, T, _ in L:
            Vs.append(Y)
            Fs.append(T + n)
            n += len(Y)
        return np.concatenate(Vs), np.concatenate(Fs)

    # ---------- Head cloths, hats, buns, shoes ----------
    def headwrap(
        s,
        mat,
        band=(0.030, -0.004),
        bun=0.026,
        theta=70,
        tails=0.10,
        wraps=2,
        wrapw=(0.016, 0.010),
        fit=0.62,
        back=0.040,
        **k,
    ):
        fc = s.fc
        c = np.array([0, fc['cy'] + back, fc['top'] - 0.004])
        s.futou(
            mat,
            lobes=[(c, np.array([bun * 1.2, bun * 1.15, bun * 0.95]), np.eye(3))],
            h=bun,
            band=band,
            tie=(-0.004, bun * 1.75, bun * 1.7, back, -16),
            wraps=wraps,
            wrapw=wrapw,
            tails=0,
            fit=fit,
            **k,
        )
        s.knot(mat, s.hm, tails, 0.036, theta=theta, name='头巾角', size=1.25, z=0.004, tail_dir=0.8)
        return s

    def hat(s, mat, prof, band=(0.040, 0.004), name='帽', seed=None, **k):
        info = P.headband(s.b, s.fc, band)
        s.hm = s.hm or info
        X, Q, uv = P.hat(info, prof, seed=s.seed if seed is None else seed, **k)
        n = len(X)
        s.rigid(
            name, X, Q, mat, uv, dict(dirt=np.full(n, 0.22), sweat=np.zeros(n), fade=np.full(n, 0.4), seam=np.zeros(n))
        )
        s.hinfo = info
        return s

    def sandals(s, mat):
        for sd in 'lr':
            X, Q, uv, Wt = P.sandals(s.b, sd, s.sole, s.seed)
            o = P.mesh(f'{s.name}_草鞋{sd}', X, Q, s.col, mat, uv, {})
            P.bind(o, s.b.rig, Wt, s.b.bones)
        s.show['foot'] = True
        return s

    def hairdo(
        s,
        style='椎髻',
        mat=None,
        thick=0.012,
        side=0.010,
        knot=(0, 0.03, 0.018),
        low=0.0,
        pin=True,
        size=1.0,
        strays=500,
        part=0.0,
        top=0.006,
        lay=13000,
    ):
        mat = mat or M.hairmass(s.name + '_髻', s.hairc, s.grey)
        X, Q, uv = P.hairshell(s.b, s.fc, thick, side, top=top, knot=knot, low=low, seed=s.seed, part=part)
        s.rigid('发', X, Q, mat, uv)
        s.fur('铺发', P.layhair(X, Q, uv, lay, s.rng), 0.00013) if lay else None
        fc = s.fc
        c = np.array([knot[0], fc['cy'] + knot[1], fc['top'] + knot[2]])
        parts = []
        if style == '椎髻':
            parts = [
                P.coil(
                    c - np.array([0, 0, 0.006]),
                    (0, 0.25, 1),
                    R=0.024 * size,
                    r=0.019 * size,
                    turns=1.8,
                    rise=0.012,
                    seed=s.seed,
                )
            ]
        elif style == '倭堕':  # Common in Tianbao: bun set forward and up, a loose mass leaning to one side
            parts = [
                P.coil(
                    c + np.array([0, 0.004, -0.004]),
                    (0.15, -0.1, 1),
                    R=0.030 * size,
                    r=0.023 * size,
                    turns=1.5,
                    rise=0.016,
                    seed=s.seed,
                ),
                (
                    lambda E: (
                        E[0],
                        E[1],
                        np.stack([E[0][:, 2], np.arctan2(E[0][:, 0] - c[0], E[0][:, 1] - c[1]) * 0.04], 1),
                    )
                )(
                    P.ellipsoid(
                        c + np.array([0.016, -0.022, 0.026]) * size,
                        np.array([0.026, 0.036, 0.021]) * size,
                        C.rot('x', 18) @ C.rot('z', 20),
                    )
                ),
            ]
        elif style == '垂髻':  # A small low bun at the back of the head under the hat
            parts = [
                P.coil(
                    np.array([0, fc['back_y'] + 0.004, fc['ear_bot'] + 0.004]),
                    (0, 1, -0.25),
                    R=0.021 * size,
                    r=0.018 * size,
                    turns=1.6,
                    rise=0.012,
                    seed=s.seed,
                )
            ]
        elif style == '双鬟':
            for sg in (1, -1):
                parts.append(
                    P.coil(
                        np.array([sg * 0.052, fc['cy'] + 0.012, fc['top'] - 0.012]),
                        (sg * 0.75, 0.1, 0.65),
                        R=0.019 * size,
                        r=0.014 * size,
                        turns=1.6,
                        rise=0.008,
                        seed=s.seed + sg,
                    )
                )
        if parts:
            X, Q, uv = P.join(parts)
            s.rigid('发髻', X, Q, mat, uv)
            (
                s.fur('髻丝', P.layhair(X, Q, uv, lay // 2, s.rng, (0.02, 0.06), lift=0.0009, fly=0.07), 0.00013)
                if lay
                else None
            )
        if pin:
            a = c + np.array([-0.046, 0.012, 0.002])
            b_ = c + np.array([0.043, -0.004, 0.016])
            X, Q, uv = P.tube(
                np.linspace(a, b_, 8), np.array([0.0052, 0.0046, 0.0036, 0.0034, 0.0032, 0.0030, 0.0028, 0.0024]), 8
            )
            s.rigid('簪', X, Q, M.plain('骨簪', (0.55, 0.47, 0.34), 0.5, scale=60), uv)
        F = P.head_rig(s.b)
        V = s.b.V
        S0, N0, _ = (
            P.scatter(
                V,
                F,
                lambda q: np.exp(
                    -(((q[:, 2] - (fc['eye_z'] + 0.052 - 0.25 * np.maximum(np.abs(q[:, 0]) - 0.045, 0))) / 0.008) ** 2)
                )
                * (q[:, 1] < fc['ear_y'])
                + (q[:, 1] > fc['ear_y'] + 0.01) * (np.abs(q[:, 2] - fc['ear_bot'] + 0.01) < 0.012),
                strays,
                s.rng,
            )
            if strays
            else (np.zeros((0, 3)),) * 3
        )
        if strays and len(S0):
            d = c - S0
            d[:, 2] += 0.05
            s.fur(
                '碎发',
                P.grow(
                    S0,
                    N0,
                    s.rng.uniform(0.02, 0.055, len(S0)),
                    d + s.rng.normal(0, 0.05, d.shape),
                    k=7,
                    lift=0.22,
                    grav=0.25,
                    curl=0.35,
                    rng=s.rng,
                ),
                0.00010,
            )
        s.nohair = True
        return s

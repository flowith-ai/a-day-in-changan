"""Cloth: a custom XPBD (small-step position based dynamics), compiled with numba.
One to two orders of magnitude faster than Blender's built-in cloth, with direct control over belt cinching, pinned collars and layer ordering.
Pipeline: flat pattern (the real straight-cut T shape) → put on a body with arms held out → cinch the waist → move the body to the target pose → settle. All folds come from the solve.
"""

import sys
import os

_L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.pylib313')
if not os.path.isdir(
    _L
):  # First run: install numba into .pylib313 inside the project (the system and Blender are left alone)
    import subprocess

    subprocess.check_call(
        [
            sys.executable,
            '-m',
            'pip',
            'install',
            '--target',
            _L,
            '--only-binary=:all:',
            '--no-deps',
            'numba',
            'llvmlite',
            'scipy',
        ]
    )
sys.path.insert(0, _L)
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(_L, '_nbcache'))
os.environ.setdefault('NUMBA_NUM_THREADS', '4')
import numpy as np
import numba as nb
from numba import njit, prange

NP = 6  # Split the body into parts (torso, arms, legs, head) and find a closest point on each, so armpits and crotch don't leak


@njit(cache=True, fastmath=True)
def _cp(p, a, b, c):
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0 and d2 <= 0:
        return 1.0, 0.0, 0.0
    bpx, bpy_, bpz = p[0] - b[0], p[1] - b[1], p[2] - b[2]
    d3 = abx * bpx + aby * bpy_ + abz * bpz
    d4 = acx * bpx + acy * bpy_ + acz * bpz
    if d3 >= 0 and d4 <= d3:
        return 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3) if d1 != d3 else 0.0
        return 1 - v, v, 0.0
    cpx, cpy, cpz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0 and d5 <= d6:
        return 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6) if d2 != d6 else 0.0
        return 1 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-20)
        return 0.0, 1 - w, w
    s = va + vb + vc
    if s == 0:
        return 1.0, 0.0, 0.0
    return 1 - vb / s - vc / s, vb / s, vc / s


@njit(cache=True)
def _grid(V, F, rad, cell, lo, dim):
    n = dim[0] * dim[1] * dim[2]
    cnt = np.zeros(n + 1, np.int32)
    for ps in range(2):
        if ps == 1:
            for i in range(n):
                cnt[i + 1] += cnt[i]
            items = np.zeros(cnt[n], np.int32)
            pos = cnt[:-1].copy()
        for t in range(len(F)):
            i0 = np.zeros(3, np.int64)
            i1 = np.zeros(3, np.int64)
            for k in range(3):
                a, b, c = V[F[t, 0], k], V[F[t, 1], k], V[F[t, 2], k]
                i0[k] = max(0, int((min(a, b, c) - rad - lo[k]) / cell))
                i1[k] = min(dim[k] - 1, int((max(a, b, c) + rad - lo[k]) / cell))
            for x in range(i0[0], i1[0] + 1):
                for y in range(i0[1], i1[1] + 1):
                    for z in range(i0[2], i1[2] + 1):
                        c = (x * dim[1] + y) * dim[2] + z
                        if ps == 0:
                            cnt[c + 1] += 1
                        else:
                            items[pos[c]] = t
                            pos[c] += 1
    return cnt, items


@njit(cache=True, parallel=True, fastmath=True)
def _query(X, V, F, part, rad, cell, lo, dim, cnt, items, ct, cb):
    for i in prange(len(X)):
        best = np.full(NP, rad * rad)
        for q in range(NP):
            ct[i, q] = -1
        ok = True
        c = 0
        idx = np.zeros(3, np.int64)
        for k in range(3):
            idx[k] = int((X[i, k] - lo[k]) / cell) if X[i, k] >= lo[k] else -1
            if idx[k] < 0 or idx[k] >= dim[k]:
                ok = False
        if not ok:
            continue
        c = (idx[0] * dim[1] + idx[1]) * dim[2] + idx[2]
        for s in range(cnt[c], cnt[c + 1]):
            t = items[s]
            q = part[t]
            a, b, d = V[F[t, 0]], V[F[t, 1]], V[F[t, 2]]
            u, v, w = _cp(X[i], a, b, d)
            r = 0.0
            for k in range(3):
                e = X[i, k] - (u * a[k] + v * b[k] + w * d[k])
                r += e * e
            if r < best[q]:
                best[q] = r
                ct[i, q] = t
                cb[i, q, 0] = u
                cb[i, q, 1] = v
                cb[i, q, 2] = w


def contacts(X, V, F, part, rad=0.05, cell=0.04):
    lo = V.min(0) - rad - 0.02
    hi = V.max(0) + rad + 0.02
    dim = np.ceil((hi - lo) / cell).astype(np.int64) + 1
    cnt, items = _grid(V, F, rad, cell, lo, dim)
    ct = np.full((len(X), NP), -1, np.int32)
    cb = np.zeros((len(X), NP, 3))
    _query(X, V, F, part, rad, cell, lo, dim, cnt, items, ct, cb)
    return ct, cb


@njit(cache=True, fastmath=True)
def vnormals(V, F):
    N = np.zeros_like(V)
    for t in range(len(F)):
        a, b, c = F[t]
        e = V[b] - V[a]
        f = V[c] - V[a]
        nx = e[1] * f[2] - e[2] * f[1]
        ny = e[2] * f[0] - e[0] * f[2]
        nz = e[0] * f[1] - e[1] * f[0]
        for i in (a, b, c):
            N[i, 0] += nx
            N[i, 1] += ny
            N[i, 2] += nz
    for i in range(len(V)):
        l = np.sqrt(N[i, 0] ** 2 + N[i, 1] ** 2 + N[i, 2] ** 2) + 1e-20
        N[i] /= l
    return N


@njit(cache=True)
def _pairs(X, d, nbr, nst, maxp):
    n = len(X)
    cell = d
    lo = np.array([X[:, 0].min(), X[:, 1].min(), X[:, 2].min()]) - cell
    hs = 1 << 17
    key = np.zeros(n, np.int64)
    cnt = np.zeros(hs + 1, np.int32)
    ic = np.zeros((n, 3), np.int64)
    for i in range(n):
        for k in range(3):
            ic[i, k] = int((X[i, k] - lo[k]) / cell)
        h = ((ic[i, 0] * 73856093) ^ (ic[i, 1] * 19349663) ^ (ic[i, 2] * 83492791)) & (hs - 1)
        key[i] = h
        cnt[h + 1] += 1
    for i in range(hs):
        cnt[i + 1] += cnt[i]
    pos = cnt[:-1].copy()
    it = np.zeros(n, np.int32)
    for i in range(n):
        it[pos[key[i]]] = i
        pos[key[i]] += 1
    out = np.zeros((maxp, 2), np.int32)
    m = 0
    d2 = d * d
    for i in range(n):
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    x, y, z = ic[i, 0] + a, ic[i, 1] + b, ic[i, 2] + c
                    h = ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & (hs - 1)
                    for s in range(cnt[h], cnt[h + 1]):
                        j = it[s]
                        if j <= i or ic[j, 0] != x or ic[j, 1] != y or ic[j, 2] != z:
                            continue
                        r = (X[i, 0] - X[j, 0]) ** 2 + (X[i, 1] - X[j, 1]) ** 2 + (X[i, 2] - X[j, 2]) ** 2
                        if r > d2:
                            continue
                        sk = False
                        for q in range(nst[i], nst[i + 1]):
                            if nbr[q] == j:
                                sk = True
                                break
                        if sk:
                            continue
                        if m < maxp:
                            out[m, 0] = i
                            out[m, 1] = j
                            m += 1
    return out[:m]


@njit(cache=True, fastmath=True)
def _step(
    x,
    v,
    w,
    ci,
    rl,
    al,
    V0,
    V1,
    N0,
    N1,
    F,
    ct,
    cb,
    thick,
    mu,
    sp,
    sd,
    smu,
    pin,
    p0,
    p1,
    belt,
    bz0,
    bz1,
    brad,
    bhalf,
    bgap,
    bfr,
    bmask,
    bcap,
    g,
    wind,
    sub,
    dt,
    drag,
    iters,
    damp,
):
    n = len(x)
    h = dt / sub
    px = x.copy()
    nbn = brad.shape[1] if brad.size else 1
    for s in range(sub):
        t0 = s / sub
        t1 = (s + 1) / sub
        for i in range(n):
            for k in range(3):
                px[i, k] = x[i, k]
            if w[i] > 0:
                for k in range(3):
                    v[i, k] = (v[i, k] + h * (g[k])) * (1 - drag * h) + wind[k] * drag * h
                    x[i, k] += h * v[i, k]
        for q in range(len(pin)):
            i = pin[q]
            for k in range(3):
                x[i, k] = p0[q, k] * (1 - t1) + p1[q, k] * t1
        for _ in range(iters):
            for c in range(len(ci)):
                i, j = ci[c, 0], ci[c, 1]
                wi, wj = w[i], w[j]
                ws = wi + wj
                if ws == 0:
                    continue
                dx = x[i, 0] - x[j, 0]
                dy = x[i, 1] - x[j, 1]
                dz = x[i, 2] - x[j, 2]
                L = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
                C = L - rl[c]
                a = al[c]
                if a < 0:  # Negative means compression only, no tension (used for bending)
                    if C > 0:
                        continue
                    a = -a
                lam = -C / (ws + a / (h * h))
                lam /= L
                x[i, 0] += wi * lam * dx
                x[i, 1] += wi * lam * dy
                x[i, 2] += wi * lam * dz
                x[j, 0] -= wj * lam * dx
                x[j, 1] -= wj * lam * dy
                x[j, 2] -= wj * lam * dz
        for q in range(len(sp)):
            i, j = sp[q, 0], sp[q, 1]
            wi, wj = w[i], w[j]
            ws = wi + wj
            if ws == 0:
                continue
            dx = x[i, 0] - x[j, 0]
            dy = x[i, 1] - x[j, 1]
            dz = x[i, 2] - x[j, 2]
            L2 = dx * dx + dy * dy + dz * dz
            if L2 >= sd * sd:
                continue
            L = np.sqrt(L2) + 1e-12
            lam = (sd - L) / ws / L
            x[i, 0] += wi * lam * dx
            x[i, 1] += wi * lam * dy
            x[i, 2] += wi * lam * dz
            x[j, 0] -= wj * lam * dx
            x[j, 1] -= wj * lam * dy
            x[j, 2] -= wj * lam * dz
            # Friction between layers: Coulomb style, based on how hard they press (proportional damping acts like glue and sticks sleeves to the hem)
            r0 = (x[i, 0] - px[i, 0]) - (x[j, 0] - px[j, 0])
            r1 = (x[i, 1] - px[i, 1]) - (x[j, 1] - px[j, 1])
            r2 = (x[i, 2] - px[i, 2]) - (x[j, 2] - px[j, 2])
            dn = (r0 * dx + r1 * dy + r2 * dz) / L2 if L2 > 1e-14 else 0.0
            r0 -= dn * dx
            r1 -= dn * dy
            r2 -= dn * dz
            tl = np.sqrt(r0 * r0 + r1 * r1 + r2 * r2) + 1e-12
            f = min(1.0, smu * (sd - L) / tl) / ws
            x[i, 0] -= f * wi * r0
            x[i, 1] -= f * wi * r1
            x[i, 2] -= f * wi * r2
            x[j, 0] += f * wj * r0
            x[j, 1] += f * wj * r1
            x[j, 2] += f * wj * r2
        for i in range(n):
            if w[i] == 0:
                continue
            hx = hy = hz = 0.0
            pinched = False
            bx = by = bz = 0.0
            for q in range(ct.shape[1]):
                t = ct[i, q]
                if t < 0:
                    continue
                a, b, c = F[t, 0], F[t, 1], F[t, 2]
                u0, u1, u2 = cb[i, q, 0], cb[i, q, 1], cb[i, q, 2]
                pn = 0.0
                nx = ny = nz = 0.0
                P0 = (
                    u0 * (V0[a, 0] * (1 - t1) + V1[a, 0] * t1)
                    + u1 * (V0[b, 0] * (1 - t1) + V1[b, 0] * t1)
                    + u2 * (V0[c, 0] * (1 - t1) + V1[c, 0] * t1)
                )
                P1 = (
                    u0 * (V0[a, 1] * (1 - t1) + V1[a, 1] * t1)
                    + u1 * (V0[b, 1] * (1 - t1) + V1[b, 1] * t1)
                    + u2 * (V0[c, 1] * (1 - t1) + V1[c, 1] * t1)
                )
                P2 = (
                    u0 * (V0[a, 2] * (1 - t1) + V1[a, 2] * t1)
                    + u1 * (V0[b, 2] * (1 - t1) + V1[b, 2] * t1)
                    + u2 * (V0[c, 2] * (1 - t1) + V1[c, 2] * t1)
                )
                nx = (
                    u0 * (N0[a, 0] * (1 - t1) + N1[a, 0] * t1)
                    + u1 * (N0[b, 0] * (1 - t1) + N1[b, 0] * t1)
                    + u2 * (N0[c, 0] * (1 - t1) + N1[c, 0] * t1)
                )
                ny = (
                    u0 * (N0[a, 1] * (1 - t1) + N1[a, 1] * t1)
                    + u1 * (N0[b, 1] * (1 - t1) + N1[b, 1] * t1)
                    + u2 * (N0[c, 1] * (1 - t1) + N1[c, 1] * t1)
                )
                nz = (
                    u0 * (N0[a, 2] * (1 - t1) + N1[a, 2] * t1)
                    + u1 * (N0[b, 2] * (1 - t1) + N1[b, 2] * t1)
                    + u2 * (N0[c, 2] * (1 - t1) + N1[c, 2] * t1)
                )
                L = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
                nx /= L
                ny /= L
                nz /= L
                pn = (x[i, 0] - P0) * nx + (x[i, 1] - P1) * ny + (x[i, 2] - P2) * nz
                if pn < thick:
                    if hx * nx + hy * ny + hz * nz < -0.15:
                        pinched = True
                    hx = nx
                    hy = ny
                    hz = nz
                    pen = min(thick - pn, 0.02)
                    x[i, 0] += pen * nx
                    x[i, 1] += pen * ny
                    x[i, 2] += pen * nz
                    bx = 0.0
                    by = 0.0
                    bz = 0.0
                    dtt = t1 - t0
                    for e, u in ((a, u0), (b, u1), (c, u2)):
                        bx += u * (V1[e, 0] - V0[e, 0]) * dtt
                        by += u * (V1[e, 1] - V0[e, 1]) * dtt
                        bz += u * (V1[e, 2] - V0[e, 2]) * dtt
                    tx, ty, tz = x[i, 0] - px[i, 0] - bx, x[i, 1] - px[i, 1] - by, x[i, 2] - px[i, 2] - bz
                    dn = tx * nx + ty * ny + tz * nz
                    tx -= dn * nx
                    ty -= dn * ny
                    tz -= dn * nz
                    tl = np.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
                    f = min(1.0, mu * pen / tl)
                    x[i, 0] -= f * tx
                    x[i, 1] -= f * ty
                    x[i, 2] -= f * tz
            if (
                pinched
            ):  # Cloth caught in the belly/thigh crease: both sides grip it so it can't slide; otherwise the two normals take turns pushing and suck the whole front panel into the crease
                x[i, 0] = px[i, 0] + bx
                x[i, 1] = px[i, 1] + by
                x[i, 2] = px[i, 2] + bz
        # Belt: points within the band are pressed to within waist+gap and follow the waist
        for b in range(len(belt)):
            locked = bcap[b].min() < 1e8
            B = bz0[b] * (1 - t1) + bz1[b] * t1
            Bp = bz0[b] * (1 - t0) + bz1[b] * t0
            for i in range(n):
                if w[i] == 0 or not bmask[b, i]:
                    continue
                rx, ry, rz = x[i, 0] - B[3, 0], x[i, 1] - B[3, 1], x[i, 2] - B[3, 2]
                lz = rx * B[2, 0] + ry * B[2, 1] + rz * B[2, 2]
                cap = (
                    bcap[b, i] < 1e8
                )  # Cloth already under the belt at the moment of cinching: lock its height so walking doesn't ratchet it upward
                if not cap and abs(lz) > bhalf[b]:
                    continue
                lx = rx * B[0, 0] + ry * B[0, 1] + rz * B[0, 2]
                ly = rx * B[1, 0] + ry * B[1, 1] + rz * B[1, 2]
                r = np.sqrt(lx * lx + ly * ly) + 1e-9
                if r > 0.4:
                    continue
                th = (np.arctan2(ly, lx) / (2 * np.pi) + 1.0) * nbn
                a = int(th)
                f = th - a
                rm = brad[b, a % nbn] * (1 - f) + brad[b, (a + 1) % nbn] * f + bgap[b]
                if locked and not cap and r > rm + 0.03:
                    continue  # Once cinched, the belt only handles what's under it; when sitting or bending, don't pull in the panel spread over the legs
                if (
                    r > rm - 0.004
                ):  # Anything the belt touches gets clamped: resolve body collision before the belt, or the sloping hips squeeze cloth up over the belt bit by bit
                    q_ = min(1.0, rm / r)
                    lx *= q_
                    ly *= q_
                    # Previous step's position in belt coordinates; tangential motion sticks according to bfr
                    ox, oy, oz = px[i, 0] - Bp[3, 0], px[i, 1] - Bp[3, 1], px[i, 2] - Bp[3, 2]
                    l2 = ox * Bp[2, 0] + oy * Bp[2, 1] + oz * Bp[2, 2]
                    lz += (l2 - lz) * bfr[b]
                    if cap:
                        lz += (bcap[b, i] - lz) * 0.6
                    for k in range(3):
                        x[i, k] = B[3, k] + lx * B[0, k] + ly * B[1, k] + lz * B[2, k]
        if x[:, 2].min() < 0.004:
            for i in range(n):
                if x[i, 2] < 0.004 and w[i] > 0:
                    x[i, 2] = 0.004
                    x[i, 0] += (px[i, 0] - x[i, 0]) * 0.7
                    x[i, 1] += (px[i, 1] - x[i, 1]) * 0.7
        vm = 6.0
        for i in range(n):
            for k in range(3):
                q_ = (x[i, k] - px[i, k]) / h * damp
                v[i, k] = vm if q_ > vm else (-vm if q_ < -vm else q_)
    return


# ---------- Mesh utilities ----------
class Cloth:
    pass


def weld(nv, pairs):
    p = np.arange(nv)

    def f(a):
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    for a, b in pairs:
        ra, rb = f(a), f(b)
        if ra != rb:
            p[max(ra, rb)] = min(ra, rb)
    r = np.array([f(i) for i in range(nv)])
    u, inv = np.unique(r, return_inverse=True)
    return u, inv


def constraints(P2, Q, stretch=0.0, shear=2e-5, bend=1.5e-4, shearw=1.0, rest3=None):
    """P2: per-vertex pattern coordinates (m); Q: quads. Nearly inextensible along warp and weft, slightly loose on the bias, bending across every other vertex."""
    P = P2 if rest3 is None else rest3
    E = {}
    ed = []
    for q in Q:
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            key = (min(a, b), max(a, b))
            E.setdefault(key, []).append((q, k))
    e = np.array(list(E.keys()))
    le = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    d = np.concatenate([Q[:, [0, 2]], Q[:, [1, 3]]])
    ld = np.linalg.norm(P[d[:, 0]] - P[d[:, 1]], axis=1) * shearw
    bd = []
    lb = []
    for (a, b), fs in E.items():
        if len(fs) != 2:
            continue
        r = []
        for q, k in fs:
            qa, qb = q[k], q[(k + 1) % 4]
            nb_, na = q[(k + 2) % 4], q[(k + 3) % 4]  # nb_ is next to qb, na is next to qa
            r.append((na, nb_) if qa == a else (nb_, na))
        (c0, d0), (c1, d1) = r
        if c0 != c1:
            bd.append((c0, c1))
            lb.append(np.linalg.norm(P[c0] - P[a]) + np.linalg.norm(P[c1] - P[a]))
        if d0 != d1:
            bd.append((d0, d1))
            lb.append(np.linalg.norm(P[d0] - P[b]) + np.linalg.norm(P[d1] - P[b]))
    bd = np.array(bd)
    lb = np.array(lb)
    u, ix = np.unique(np.sort(bd, 1), axis=0, return_index=True)
    bd = bd[ix]
    lb = lb[ix]
    rng = np.random.default_rng(1)

    def sh(i, l, a):
        o = rng.permutation(len(i))
        return i[o], l[o], np.full(len(i), a)

    parts = [sh(bd, lb, bend), sh(d, ld, shear), sh(e, le, stretch)]
    return (
        np.concatenate([p[0] for p in parts]).astype(np.int32),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
        e,
    )


def adjacency(n, e, hops=2):
    import scipy.sparse as S

    A = S.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)) + S.identity(n)
    B = A
    for _ in range(hops - 1):
        B = B @ A
    B = B.tocsr()
    return B.indices.astype(np.int32), B.indptr.astype(np.int64)


def simulate(
    c,
    frames,
    F,
    part,
    belts=[],
    gravity=(0, 0, -9.81),
    thick=0.006,
    mu=0.5,
    sub=14,
    fps=60,
    drag=0.6,
    iters=1,
    self_d=None,
    smu=0.25,
    settle_damp=1.0,
    pins=None,
    fit=12,
    record=None,
    wind=(0, 0, 0),
    verbose=True,
    damp=0.9995,
    hold=None,
):
    """hold=(indices, f->positions, release frame): first hold the corners in place (like draping the robe front over the knees when sitting), release at that frame. c: Cloth(X,ci,rl,al,e); frames: list of collider verts per frame; pins: (indices, function giving target positions per frame); belts: per-frame matrices etc."""
    import time

    t0 = time.time()
    X = c.X.copy()
    n = len(X)
    v = np.zeros_like(X)
    w = np.ones(n) * (1 / 0.0002 * 0 + 1.0)
    if getattr(c, 'mass', None) is not None:
        w = 1 / c.mass
    sd = self_d if self_d is not None else 0.0075
    pin = np.zeros(0, np.int32)
    if pins:
        pin = np.asarray(pins[0], np.int32)
        w[pin] = 0
    nbr, nst = adjacency(n, c.e, 3 if sd < c.h * 1.3 else 4)
    out = []
    g0 = np.array(gravity, float)
    nbz = len(belts)
    R = np.array([b['rad'] for b in belts]) if nbz else np.zeros((0, 1))
    half = np.array([b['half'] for b in belts], float)
    fr = np.array([b.get('fr', 0.5) for b in belts], float)
    bm = (
        np.array([b['mask'] for b in belts], bool) if nbz else np.zeros((0, n), bool)
    )  # The belt only governs the torso, so sleeves don't get sucked in
    bc = np.full((nbz, n), 1e9)
    V0 = frames[0]
    N0 = vnormals(V0, F)
    for f in range(len(frames)):
        V1 = frames[f]
        N1 = vnormals(V1, F)
        ct, cb = contacts(X, V0, F, part)
        sp = _pairs(X, sd * 1.6, nbr, nst, n * 12) if sd > 0 else np.zeros((0, 2), np.int32)
        p0 = pins[1](max(f - 1, 0)) if pins else np.zeros((0, 3))
        p1 = pins[1](f) if pins else np.zeros((0, 3))
        b0 = np.array([b['mat'](max(f - 1, 0)) for b in belts]) if nbz else np.zeros((0, 4, 3))
        b1 = np.array([b['mat'](f) for b in belts]) if nbz else np.zeros((0, 4, 3))
        gap = np.array([b['gap'](f) for b in belts], float)
        pn = pin
        if hold is not None:
            hr = np.broadcast_to(np.asarray(hold[2]), (len(hold[0]),))
            hx = np.asarray(hold[0], np.int32)
            ok_ = (hr > f) & ~np.isin(hx, pin)
            rel = hx[(hr == f) & ~np.isin(hx, pin)]
            w[rel] = 1.0
            v[rel] = 0
            if ok_.any():
                hi = hx[ok_].astype(np.int32)
                w[hi] = 0
                pn = np.r_[pin, hi].astype(np.int32)
                p0 = np.concatenate([p0, hold[1](max(f - 1, 0), hi)])
                p1 = np.concatenate([p1, hold[1](f, hi)])
        g = g0 * min(1.0, max(0.0, (f - fit * 0.5) / max(fit * 0.5, 1)))
        dm = damp
        if f < fit:
            dm = 0.97
        elif f > len(frames) - 14 and settle_damp < 1:
            dm = settle_damp
        _step(
            X,
            v,
            w,
            c.ci,
            c.rl,
            c.al,
            V0,
            V1,
            N0,
            N1,
            F,
            ct,
            cb,
            thick,
            mu,
            sp,
            sd,
            smu,
            pn,
            p0,
            p1,
            np.arange(nbz),
            b0,
            b1,
            R,
            half,
            gap,
            fr,
            bm,
            bc,
            g,
            np.array(wind, float),
            sub,
            1 / fps,
            drag,
            iters,
            dm,
        )
        for b in range(nbz):
            if belts[b].get('cap') == f:
                l = (X - b1[b][3]) @ b1[b][:3].T
                m = bm[b] & (np.abs(l[:, 2]) < half[b])
                bc[b, m] = l[m, 2]
        V0, N0 = V1, N1
        if not np.isfinite(X).all():
            raise RuntimeError(f'cloth blew up at frame {f}')
        if record is not None:
            out.append(X.copy())
    if verbose:
        e = c.e
        L = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)
        r = np.where(c.el > 1e-5, c.el, np.nan)
        print(
            f'  cloth {n} points {len(c.ci)} constraints {len(frames)} frames {time.time()-t0:.1f}s residual speed {np.abs(v).mean():.3f} stretch p50 {np.nanmedian(L/r):.3f} p99 {np.nanpercentile(L/r,99):.3f}',
            flush=True,
        )
    return X, out


def finish(c, P2, Q, h, **k):
    c.P2 = P2
    c.Q = Q
    c.h = h
    c.ci, c.rl, c.al, c.e = constraints(P2, Q, **k)
    c.el = np.linalg.norm(P2[c.e[:, 0]] - P2[c.e[:, 1]], axis=1)
    return c


# ---------- Pattern pieces ----------
def depthmaps(V, F, keep, cell=0.01, pad=0.35):
    """Front and back depth maps of the body in the XZ plane, used to spread the front and back panels and put them on."""
    from scipy import ndimage as nd

    lo = np.array([V[:, 0].min() - pad, -0.05])
    hi = np.array([V[:, 0].max() + pad, V[:, 2].max() + 0.1])
    nx, nz = ((hi - lo) / cell).astype(int) + 1
    f = np.full((nx, nz), np.inf)
    b = np.full((nx, nz), -np.inf)
    T = V[F[keep]]
    for u in np.linspace(0, 1, 5):
        for w in np.linspace(0, 1 - u, 5) if u < 1 else [0.0]:
            p = T[:, 0] * (1 - u - w) + T[:, 1] * u + T[:, 2] * w
            i = ((p[:, 0] - lo[0]) / cell).astype(int)
            j = ((p[:, 2] - lo[1]) / cell).astype(int)
            np.minimum.at(f, (i, j), p[:, 1])
            np.maximum.at(b, (i, j), p[:, 1])
    m = np.isfinite(f)
    mid = np.where(m, np.where(m, f, 0) + np.where(m, b, 0), 0) / 2
    idx = nd.distance_transform_edt(~m, return_distances=False, return_indices=True)
    mid = nd.gaussian_filter(np.where(m, mid, mid[tuple(idx)]), 3)
    return lo, cell, np.where(m, f, mid), np.where(m, b, mid), mid, m


def sample(g, lo, cell, x, z):
    from scipy import ndimage as nd

    return nd.map_coordinates(
        g, [(np.asarray(x) - lo[0]) / cell, (np.asarray(z) - lo[1]) / cell], order=1, mode='nearest'
    )


class Grid:
    """Collect vertices, quads and stitches, then weld."""

    def __init__(s):
        s.p = []
        s.y = []
        s.side = []
        s.q = []
        s.w = []
        s.n = 0
        s.tag = {}

    def sheet(s, P, side):
        """P:(a,b,2) pattern coordinates; side 0 front, 1 back. Returns the index table."""
        a, b = P.shape[:2]
        I = np.arange(a * b).reshape(a, b) + s.n
        s.p.append(P.reshape(-1, 2))
        s.side.append(np.full(a * b, side))
        s.n += a * b
        q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
        s.q.append(q if side == 0 else q[:, ::-1])
        return I

    def sew(s, A, B):
        s.w += list(zip(np.ravel(A), np.ravel(B)))

    def done(s, drop=None):
        P = np.concatenate(s.p)
        S = np.concatenate(s.side)
        Q = np.concatenate(s.q)
        if drop is not None:
            Q = Q[~drop(P[Q].mean(1), S[Q[:, 0]])]
        u, inv = weld(s.n, s.w)
        Q = inv[Q]
        Sf = None
        P = P[u]
        cnt = np.zeros(len(u))
        acc = np.zeros(len(u))
        np.add.at(cnt, inv, 1)
        np.add.at(acc, inv, S)
        S = acc / cnt  # .5 = stitched between the two panels
        used = np.unique(Q)
        mp = np.full(len(u), -1)
        mp[used] = np.arange(len(used))
        s.map = lambda I: mp[inv[np.ravel(I)]]
        return P[used], S[used], mp[Q]


def boundary_loops(Q):
    from collections import defaultdict

    c = defaultdict(int)
    for q in Q:
        for k in range(4):
            c[(q[k], q[(k + 1) % 4])] += 1
    nx = {a: b for (a, b) in c if (b, a) not in c}
    loops = []
    while nx:
        s = next(iter(nx))
        l = [s]
        a = nx.pop(s)
        while a != s and a in nx:
            l.append(a)
            a = nx.pop(a)
        loops.append(l)
    return sorted(loops, key=len, reverse=True)


def smooth(X, Q, it=2, lam=0.5, mu=-0.53, fix=None):
    """Remove grid-scale spikes, keep the folds."""
    import scipy.sparse as S

    e = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    n = len(X)
    A = S.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
    A = ((A + A.T) > 0).astype(float)
    d = np.asarray(A.sum(1)).ravel()
    A = S.diags(1 / np.maximum(d, 1)) @ A
    m = np.ones((n, 1))
    if fix is not None:
        m[fix] = 0
    for _ in range(it):
        for l in (lam, mu):
            X = X + m * l * (A @ X - X)
    return X

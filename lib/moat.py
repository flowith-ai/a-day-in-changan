"""Earth ditch beside the West Market streets. Source: Su Bai (1978) pp. 410, 417, 418: the ditches along both sides of the market streets have a semicircular section, the early ones (in use during Tianbao) are about 0.9 m wide with no brick lining, and shops mostly stand 2 m back from the inner side.
No depth is given; 0.45 m from the semicircle. Slumped lips and muddy water at the bottom are inference. All in crossroads coordinates (m).
"""

import numpy as np

C = 7.31
W = 0.45
D = 0.45
END = 300.5  # Ditch centerline offset from street center, half-width, depth; the east end stops at the inner face of the market wall


def fb(x, y, o, s, g=0.5):
    from ground import fbm

    return fbm(x, y, o, s, g)


def dist(x, y):
    """Distance to the ditch centerline. Each of the four street corners turns a right angle, so the ditch goes around the block instead of crossing the street center."""
    a, b = np.abs(x), np.abs(y)
    h = np.hypot(a - C, b - C)
    return np.minimum(np.where(b >= C, np.abs(a - C), h), np.where(a >= C, np.abs(b - C), h))


def side(x, y):
    """Positive on the shop side, negative on the road side."""
    return np.minimum(np.abs(x), np.abs(y)) - C


def cut(x, y, trees=None):
    """How far to dig down (m, positive in the ditch; negative for loose soil heaped on the lip). trees=[(x,y)]: the ditch narrows where tree roots are."""
    d = dist(x, y)
    r = np.zeros_like(d)
    m = d < 1.05
    if not m.any():
        return r
    X, Y = x[m], y[m]
    e = d[m]
    s = np.sign(side(X, Y))
    e = (
        np.abs(e * s - 0.045 * fb(X * 0.23, Y * 0.23, 3, 501) * 2)
        + 0.055 * fb(X * 1.7, Y * 1.7, 3, 502)
        + 0.022 * fb(X * 6.5, Y * 6.5, 2, 503)
    )
    w = W * (1 + 0.22 * fb(X * 0.31, Y * 0.31, 2, 504))
    if trees is not None and len(trees):
        k = np.zeros_like(e)
        for tx, ty in trees:
            q = (X - tx) ** 2 + (Y - ty) ** 2
            k = np.maximum(k, np.exp(-q / 0.62**2))
        e = e + 0.40 * k * (s < 0)
    u = np.clip(e / w, 0, None)
    dep = D * (1 + 0.16 * fb(X * 0.4, Y * 0.4, 2, 505))
    h = dep * np.clip(1 - u * u, 0, 1) ** 0.62
    rag = np.clip(fb(X * 3.1, Y * 3.1, 3, 506), -1, 1)
    h = (
        h
        + 0.030 * rag * np.clip(1 - u, 0, 1) ** 0.5
        - (0.022 + 0.03 * rag.clip(0)) * np.exp(-(((u - 1.16) / 0.17) ** 2))
    )
    f = np.clip((END - X) / 1.5, 0, 1)
    r[m] = h * f * f * (3 - 2 * f)
    return r


def axis(a, b, st, fine, ext=1.0):
    """A non-uniform set of ticks: denser over the two ditch strips, st elsewhere."""
    lo, hi = C - ext, C + ext
    P = [(a, b, st)]
    B = [(-hi, -lo), (lo, hi)]
    out = []
    x = a
    for p, q in B:
        if q <= a or p >= b:
            continue
        p, q = max(p, a), min(q, b)
        if p > x:
            out.append(np.linspace(x, p, max(2, int(np.ceil((p - x) / st)) + 1))[:-1])
        out.append(np.linspace(p, q, int(np.ceil((q - p) / fine)) + 1)[:-1])
        x = q
    out.append(np.linspace(x, b, max(2, int(np.ceil((b - x) / st)) + 1)))
    return np.concatenate(out)

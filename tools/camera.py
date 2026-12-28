"""Turn a linear render (.npy, linear Rec.709) into a photo "taken by a camera".
Same order as a real camera: lens (glare, vignetting, chromatic aberration) → auto exposure → white balance → sensor noise → local tone (shadow lift) → response curve (highlights may clip) → sharpening.
Usage: python tools/camera.py in.npy out.jpg [key=value ...]"""

import sys
import numpy as np

np.seterr(all="ignore")  # numpy matmul on this machine reports spurious divide-by-zero
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
from PIL import Image

W = np.array([0.2126, 0.7152, 0.0722], np.float32)
P = dict(
    gain=0.50,
    adapt=0.35,
    mean=0.30,
    hi=1.55,
    local=0.30,
    shadow=0.0,
    sat=0.95,
    hsat=0.45,
    wb=(0.955, 1.0, 1.07),
    bloom=0.06,
    vig=0.22,
    ca=0.6,
    soft=0.45,
    noise=0.012,
    sharp=0.30,
    ev=0.0,
    toe=1.22,
    seed=1,
)


# gain: fixed exposure (same sun, same exposure); adapt: lift dark frames partway, like a phone; mean is the average brightness of a normal street scene
def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)


def blur(a, s):
    return np.stack([gf(a[..., i], s, mode='nearest') for i in range(3)], -1)


def guided(I, r, eps):
    """Edge-preserving smoothing: separate large light and shade from fine texture, so lifting shadows neither blurs texture nor halos the eaves."""
    m = gf(I, r)
    v = gf(I * I, r) - m * m
    a = v / (v + eps)
    b = m * (1 - a)
    return gf(a, r) * I + gf(b, r)


def curve(x, hi, toe):
    """Response curve: middle grey at .18 → about sRGB 118; clips to white about log2(hi/.18) stops above middle grey, with a small rounded shoulder."""
    a = toe
    mid = 0.18
    y = mid * (x / mid) ** a  # midtone contrast
    w = mid * (hi / mid) ** a
    k = 0.55  # pass through below k, roll off to 1 above
    t = np.clip((y - k) / (w - k), 0, 1)
    s = 1 - (1 - t) ** ((w - k) / (1 - k))
    return np.where(y < k, y, k + (1 - k) * s)


def develop(a, **q):
    p = {**P, **q}
    a = np.maximum(a.astype(np.float32), 0)
    h, w, _ = a.shape
    u = w / 1920
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - w / 2) / (w / 2)
    dy = (yy - h / 2) / (w / 2)
    r2 = dx * dx + dy * dy
    # auto exposure: centre-weighted log average, sky counted less
    Y = a @ W
    wt = np.exp(-r2 * 1.6) * np.where(yy < h * 0.35, 0.35, 1.0)
    lo, hi = np.percentile(Y, (1, 99))
    g = p['g'] if p.get('g') else np.exp((np.log(np.clip(Y, lo, hi) + 1e-5) * wt).sum() / wt.sum())
    a = a * p['gain'] * (p['mean'] / g) ** p['adapt'] * 2 ** p['ev'] * np.array(p['wb'], np.float32)
    if p['soft']:
        a = 0.35 * a + 0.65 * blur(a, p['soft'] * u)  # a real lens is not as sharp as a CG image
    # lens glare: only very bright areas spread
    b = np.minimum(a, p['hi'] * 3)
    hl = np.maximum(b - p['hi'] * 0.55, 0)
    a = (
        a
        + p['bloom'] * (0.5 * blur(hl, 6 * u) + 0.3 * blur(hl, 24 * u) + 0.2 * blur(hl, 90 * u))
        + 0.006 * blur(b, 120 * u)
    )
    a = a * (1 - p['vig'] * np.clip(r2 / 1.32, 0, 1) ** 1.2)[..., None]
    # local tone
    Y = np.maximum(a @ W, 1e-5)
    L = np.log2(Y / 0.18)
    base = guided(L, 16 * u, 0.35)
    base = guided(base, 48 * u, 0.9)
    nb = np.where(
        base < 0, base * (1 - p['shadow'] * np.clip(-base / 4, 0, 1)), base * (1 - p['local'] * np.clip(base / 3, 0, 1))
    )
    a = a * (2 ** (nb - base))[..., None]
    # noise: shot + read, more visible in shadows; with some grain size
    r = np.random.default_rng(p['seed'])
    n = r.normal(size=(h, w, 4)).astype(np.float32)
    n = np.stack([gf(n[..., i], 0.55 * u) for i in range(4)], -1)
    n /= n.std()
    amp = p['noise'] * np.sqrt(np.maximum(a, 0) * 0.6 + 0.004)
    a = a + amp * (n[..., 3:] * 0.85 + n[..., :3] * 0.45)
    a = np.maximum(a, 0)
    Y = (a @ W)[..., None]
    a = np.maximum(
        Y + (a - Y) * p['sat'] * (1 - p['hsat'] * np.clip((Y - 0.45) / (p['hi'] - 0.45), 0, 1)), 0
    )  # whiter as it gets brighter, so sunlit areas do not turn yellow
    o = curve(a, p['hi'], p['toe'])
    o = srgb(o).astype(np.float32)
    # lateral chromatic aberration, sharpening
    if p['ca']:
        s = p['ca'] * u / (w / 2)
        for c, k in ((0, 1 + s), (2, 1 - s)):
            o[..., c] = mc(o[..., c], [(yy - h / 2) * k + h / 2, (xx - w / 2) * k + w / 2], order=1, mode='nearest')
    y = o @ W
    d = y - gf(y, 1.1 * u)
    o = o + p['sharp'] * np.clip(d, -0.09, 0.09)[..., None]
    return (np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8)


if __name__ == '__main__':
    q = {}
    for s in sys.argv[3:]:
        k, v = s.split('=')
        q[k] = tuple(map(float, v.split(','))) if ',' in v else float(v)
    q['seed'] = int(q.get('seed', 1))
    Image.fromarray(develop(np.load(sys.argv[1]), **q)).save(sys.argv[2], quality=94, subsampling=0)

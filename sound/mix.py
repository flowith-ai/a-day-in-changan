"""Chang'an ambience, version 5 (30 fps, new camera route, new blocking): all from field recordings, using true positions in the film, true sound pressure and propagation through air; no synthesis, no reverb presets, no loudness flattening.
Listener = camera: two cardioid mics (ORTF: 17 cm apart, each angled 55 degrees outward) follow it. For each source: 6 dB down per doubling of distance, air absorption (ISO 9613-1), rammed earth ground reflection, detour around blocking houses, interaural level and time differences;
street echoes come from the reflections sound/acoustics.py computes in the actual West Market streets, drum echoes from over 300,000 wall segments across the city. Units are pascals throughout; only at the end is the range between loud and quiet compressed, as the ear adapts.
Street voices are one long real walking recording (with its own distance, occlusion and echo), levelled by the number and distance of people around at that moment in the picture; visible camel bells, ox carts, hooves, awnings, stoves and the ironmonger are layered on top, each in place.
Drums arriving from miles away pass through turbulence: the attack smears and the level wavers.
Usage: .venv/bin/python sound/mix.py out.wav (STEM=1 also saves stems)"""

import numpy as np
import os
import sys
import time
import json
import subprocess
from scipy.special import wofz
from scipy.signal import fftconvolve, sosfilt
from scipy.ndimage import gaussian_filter1d

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(R)
sys.path.insert(0, R + '/sound')
np.seterr(all='ignore')
import sources as Y
import acoustics as A

SR = 48000
FPS = 30
C = 343.0
rt = np.load('city/route.npz')
P, U = rt['p'].astype(float), rt['u'].astype(float)
NF = len(P)
T = NF / FPS
N = int(T * SR)
NN = N + 9 * SR
HX, HY = A.HX, A.HY
t0 = time.time()
tt = np.arange(N) / SR
RATIO = float(os.environ.get('RATIO', '.42'))
BUS = {}
KL = ('near', 'mid', 'far')
SEND = {}
_o = np.load('sound/timing.npz')


def tw(t):
    """For the place passed at second t on the old route, the second the new route reaches it"""
    t = np.asarray(t, float)
    v = np.where(t >= 144.0, T, np.interp(t, _o['old'], _o['new']))
    return float(v) if v.ndim == 0 else v


tk = lambda K: [(tw(a), b) for a, b in K]


def say(*a):
    print(*a, '%.0fs' % (time.time() - t0), flush=True)


def bus(n):
    return BUS.setdefault(n, np.zeros((NN, 2), np.float32))


def send(n, k):
    return SEND.setdefault((n, k), np.zeros(NN, np.float32))


def cam(t):
    f = np.clip(np.asarray(t, float) * FPS, 0, NF - 1.001)
    i = f.astype(int)
    r = (f - i)[..., None]
    return P[i] * (1 - r) + P[i + 1] * r, U[i] * (1 - r) + U[i + 1] * r


def ks(K, x):
    k = np.array(K, float)
    i = np.clip(np.searchsorted(k[:, 0], x) - 1, 0, len(k) - 2)
    u = np.clip((x - k[i, 0]) / (k[i + 1, 0] - k[i, 0]), 0, 1)
    u = u * u * (3 - 2 * u)
    return k[i, 1] * (1 - u) + k[i + 1, 1] * u


def pa(spl):
    return 2e-5 * 10 ** (np.asarray(spl, float) / 20)


WX = tw([0, 30, 60, 95, 130, 143.9])


def weather(t):
    return float(np.interp(t, WX, [12, 15, 24, 27, 22, 19])), float(
        np.interp(t, WX, [78, 70, 45, 38, 50, 60])
    )  # cool and humid at dawn, hot and dry at noon


def ground(f, x, c):
    """Rammed earth ground: reflection coefficient (Delany-Bazley impedance + spherical wave correction) and extra path; potholes and passers-by scatter the highs"""
    zs, zc = max(x[2], 0.05), max(c[2], 0.3)
    h = np.hypot(*(x[:2] - c[:2]))
    r1 = np.sqrt(h * h + (zs - zc) ** 2)
    r2 = np.sqrt(h * h + (zs + zc) ** 2)
    X = 1.2 * np.maximum(f, 20) / 2.5e5
    b = 1 / (1 + 0.0571 * X**-0.754 - 1j * 0.087 * X**-0.732)
    s = (zs + zc) / r2
    Rp = (s - b) / (s + b)
    w = (1 - 1j) / 2 * np.sqrt(2 * np.pi * f / C * r2) * (s + b)
    F = 1 - 1j * np.sqrt(np.pi) * w * wofz(-w)
    Q = Rp + (1 - Rp) * np.where(np.abs(w) < 25, F, 0)
    return r1, r2, Q * np.exp(-((f / 1800.0) ** 2))


def Hf(f, x, c, u, t, block=0.0, dly=True, near=0.8, gnd=True):
    """Frequency response from source to the two mics"""
    r1, r2, Q = ground(f, x, c)
    al = A.absorb(np.maximum(f, 20), *weather(t)) / 8.686
    d = (x - c) / max(r1, 0.01)
    g, tau = A.ortf(d, u)
    w = 2j * np.pi * f
    e = np.exp(-al * r1) / max(r1, near)
    h = e * (1 + Q * (r1 / max(r2, near)) * np.exp(-w * (r2 - r1) / C))
    if not gnd:
        h = e * 1.25 + 0j
    if block > 0:
        h = h / np.sqrt(np.clip(3 + 20 * (2 * block * np.maximum(f, 20) / C), 3, 160) / 3 * 1.6)
    off = np.stack(
        [1 / np.sqrt(1 + (f / 9000) ** 2 * (1 - g[0, k]) * 4) for k in (0, 1)]
    )  # slightly less high end to the sides and rear of the mics
    return h * np.stack([g[0, k] * off[k] * np.exp(-w * (tau[0, k] + 0.0004 + (r1 / C if dly else 0))) for k in (0, 1)])


def hit(n, s, x, t, spl, k=None, block=None, arrive=False, rev=1.0, near=1.0):
    """A short sound: drum, footstep, bell. With arrive=True, t is the time it is heard"""
    x = np.asarray(x, float)
    c, u = cam(t)
    c, u = c.copy(), u.copy()
    b = float(ST.clear(c, x)[0]) if block is None else block
    s = np.asarray(s) * pa(spl)
    m = len(s) + int((0 if arrive else np.linalg.norm(x - c) / C) * SR) + 2400
    q = 1 << int(np.ceil(np.log2(m)))
    f = np.fft.rfftfreq(q, 1 / SR)
    y = np.fft.irfft(np.fft.rfft(s, q) * Hf(f, x, c, u, t, b, not arrive, near), q, axis=1).T[:m]
    j = int(t * SR)
    a = max(0, -j)
    e = min(m, NN - j)
    bus(n)[j + a : j + e] += y[a:e]
    if k is not None:
        e = min(len(s), NN - j)
        send(n, k)[max(j, 0) : j + e] += (s[a:e] * rev).astype(np.float32)


def mouth(f, co):
    """Which way the mouth points: co is the cosine between face and direction to camera. Brightest head on; facing away, the highs drop over ten dB"""
    return 10 ** (
        -(1 - co)
        / 2
        * np.interp(
            np.log2(np.maximum(f, 60)), np.log2([125, 250, 500, 1000, 2000, 4000, 8000]), [1, 3, 5, 7, 11, 15, 18]
        )
        / 20
    )


W_ = 2048
HP = 512
WIN = np.hanning(W_ + 1)[:-1]


def flow(n, s, pos, t1, t2, spl, k=None, clr=True, rev=1.0, gnd=False, near=0.8, step=None, face=None, edge=1.2):
    """Continuous sources: crowds, carts, birds, trees. Recompute position and propagation every 0.1 s; pos(time array)->(m,3), spl may be a function"""
    t1 = max(t1, 0)
    t2 = min(t2, T)
    m = int((t2 - t1) * SR)
    if m < SR // 4:
        return
    s = s[:m] if len(s) >= m else np.resize(s, m)
    st_ = step or (0.1 if t2 - t1 < 20 else 0.25)
    kt = np.arange(t1, t2 + 2 * st_, st_)
    x = pos(kt)
    c, u = cam(kt)
    if near < 30 and clr:
        dd = np.interp(np.arange(m // 480 + 2) / 100, kt - t1, np.linalg.norm(x - c, axis=1))
        dd = gaussian_filter1d(dd, 12)
        s = np.interp(
            np.maximum(np.arange(m) - np.interp(np.arange(m), np.arange(len(dd)) * 480, dd - dd.min()) / C * SR, 0),
            np.arange(m),
            s,
        )  # when the sound left: pitch slightly higher when approaching, lower when receding
    s = np.r_[np.zeros(W_), s, np.zeros(W_)]
    nf = (len(s) - W_) // HP
    I = np.arange(nf) * HP
    S = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(s, W_)[I] * WIN, axis=1)
    tf = t1 + (I + W_ / 2 - W_) / SR
    f = np.fft.rfftfreq(W_, 1 / SR)
    g = pa(spl(kt) if callable(spl) else np.full(len(kt), float(spl)))
    b = ST.clear(c, x) if clr else np.zeros(len(kt))
    b = gaussian_filter1d(b, 1.5 * 0.1 / st_ if st_ < 0.1 else 1.5)
    H = np.stack([Hf(f, x[i], c[i], u[i], kt[i], b[i], False, near, gnd) * g[i] for i in range(len(kt))])
    if face is not None:
        v = c - x
        H = (
            H
            * np.stack(
                [mouth(f, z) for z in (v[:, :2] * face(kt)).sum(1) / np.maximum(np.linalg.norm(v[:, :2], axis=1), 0.1)]
            )[:, None]
        )
    q = np.clip((tf - kt[0]) / (kt[1] - kt[0]), 0, len(kt) - 1.001)
    i = q.astype(int)
    w = (q - i)[:, None]
    y = np.zeros((len(s), 2))
    for ch in (0, 1):
        h = H[i, ch] * (1 - w) + H[i + 1, ch] * w
        o = np.fft.irfft(S * h, W_, axis=1)
        for z in range(4):
            v = o[z::4]
            y[z * HP : z * HP + v.size, ch] += v.reshape(-1)
    y *= 0.5
    i = np.arange(len(y))
    q = np.clip(
        np.minimum(
            (i - W_) / (edge * SR) if t1 > 0 else np.ones(len(y)),
            (m + W_ - i) / (edge * SR) if t2 < T else np.ones(len(y)),
        ),
        0,
        1,
    )
    y *= (q * q * (3 - 2 * q))[:, None]
    j = int(t1 * SR) - W_
    a = max(0, -j)
    e = min(len(y), NN - j)
    bus(n)[j + a : j + e] += y[a:e].astype(np.float32)
    if k is not None:
        gs = np.interp(np.arange(m) / SR, kt - t1, g)
        d = np.linalg.norm(x - c, axis=1)
        kd = np.interp(np.arange(m) / SR, kt - t1, d)
        j = int(t1 * SR)
        src = s[W_ : W_ + m] * gs * rev
        for q, (lo, hi) in enumerate(
            ((0, 9), (9, 26), (26, 1e9))
        ):  # crossfade between three echo levels when approaching or receding
            w = np.clip((kd - lo * 0.75) / (max(lo * 0.5, 0.01)), 0, 1) * np.clip((hi * 1.25 - kd) / (hi * 0.5), 0, 1)
            w = w * np.where(kd > 70, (70 / np.maximum(kd, 1)) ** 1.5, 1)
            if w.max() > 0.01:
                send(n, q)[j : j + m] += (src * w).astype(np.float32)


ST = A.Street()
# ---------- Which part of which recording ----------
CANE = ('828466', 0, 97, 90, None, 0.012, 0.4, 0.16, 9.0, 14.0)
HOOF = ('479790', 9, 34, 80, None, 0.012, 0.4, 0.16, 8.0, 12.0)
PUT = [
    ('cloth', 'C_awning', ('330639', 1, 33, 90, 6000), 53, 10.0, 2.4, 9),
    ('cloth', 'C_matshade', ('330639', 1, 33, 90, 5000), 50, 9.0, 2.4, 5),
    ('cloth', 'C_banner', ('245839', 0, 17, 260, 7000), 50, 8.6, 2.6, 9),
    ('cloth', 'C_hang', ('330639', 1, 33, 90, 6000), 52, 8.1, 1.4, 5),
    ('stove', 'G_foodoven', ('792006', 40, 58, 600, 9000), 60, 11.0, 0.7),
    ('stove', 'G_foodsteam', ('792006', 11, 26, 250, 9000), 52, 11.0, 1.0),
]
SMITH = ((71.6, 60.0, 80.0, 80, ('503019', 8, 33)), (117.8, 106.0, 121.0, 74, ('503019', 58, 82)))
TAV = ('452399', 1, 51, 160, 8000)
VILL = [
    (
        'village',
        '413847',
        0,
        130,
        220,
        5000,
        [(0, 0.75), (8, 1), (24, 1), (36, 0.8), (48, 0.35), (56, 0)],
        43,
        (15, 150, 265),
        0,
        56,
    ),
    ('village', '640556', 14, 70, 220, 4500, [(3, 0), (9, 0.8), (26, 1), (38, 0.6), (50, 0)], 40, (80, 215), 3, 50),
]
BWL = [Y.unit(x) for x in Y.cut('264760', hp=200, mx=0.6, gap=0.2, up=8, snr=14)]


# ---------- Echoes ----------
def noise_ir(H, dt, seed, coh=True):
    """Energy over time and frequency -> an audible echo. H (8, bins, 2)"""
    r = np.random.default_rng(seed)
    nt = H.shape[1]
    n = int(nt * dt * SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    lf = np.log2(np.maximum(f, 1) / A.FB[0])
    y = np.zeros((n, 2))
    ts = (np.arange(nt) + 0.5) * dt
    tn = np.arange(n) / SR
    Z = np.fft.rfft(r.normal(size=(3, n)) * (r.random((3, n)) < 0.25) * 2, axis=1)
    co = np.sinc(2 * f * 0.17 / C) ** 2 if coh else np.zeros(len(f))
    X = [np.sqrt(co) * Z[2] + np.sqrt(1 - co) * Z[k] for k in (0, 1)]
    for b in range(8):
        w = np.clip(1 - np.abs(lf - b), 0, 1)
        w = np.where((b == 0) & (lf < 0) | (b == 7) & (lf > 7), 1, w)
        w = np.sqrt(w)
        if b == 0:
            w = w * np.clip(f / 40, 0, 1)
        for ch in (0, 1):
            z = np.fft.irfft(X[ch] * w, n)
            a = np.sqrt(np.maximum(H[b, :, ch], 0))
            y[:, ch] += z * np.repeat(a, int(round(n / nt)))[:n] / np.sqrt(dt * SR)
    return y


Sk = np.load('out/sound/ir_street.npz')
KT = tw(Sk['t'])
SH = Sk['H']
Ck = np.load('out/sound/ir_city.npz')
KA = tw(Ck['t'])
CH = Ck['H']
DR = Ck['x']


def reverb():
    IR = [[noise_ir(SH[i, k], 0.001, 100 * i + k) for k in range(3)] for i in range(len(KT) - 1)]
    E_ = tw(128.0)
    for (n, k), s in SEND.items():
        b = bus(n)
        for i in range(len(IR)):
            a = KT[i - 1] if i else 40.0
            e = KT[i + 1] if i < len(IR) - 1 else E_
            j, l = int(a * SR), int(e * SR)
            q = np.arange(j, l) / SR
            w = (
                np.interp(q, [KT[i - 1], KT[i], KT[i + 1]], [0, 1, 0])
                if 0 < i < len(IR) - 1
                else (
                    np.where(q < KT[0], np.clip((q - 40) / 14, 0, 1) ** 2, np.clip((KT[1] - q) / (KT[1] - KT[0]), 0, 1))
                    if i == 0
                    else np.where(
                        q > KT[i],
                        np.clip((E_ - q) / 6, 0, 1) ** 2,
                        np.clip((q - KT[i - 1]) / (KT[i] - KT[i - 1]), 0, 1),
                    )
                )
            )
            v = s[j:l] * w
            if np.abs(v).max() < 1e-9:
                continue
            for ch in (0, 1):
                y = fftconvolve(v, IR[i][k][:, ch])
                m = min(len(y), NN - j)
                b[j : j + m, ch] += y[:m].astype(np.float32)


_ci = {}


def city(t, d):
    """Nearest time bin: how the city's walls bounce this drum back"""
    i = int(np.abs(KA - t).argmin())
    if (i, d) not in _ci:
        _ci[i, d] = noise_ir(CH[i, d], 0.005, 7 * i + d)
    return _ci[i, d]


# ---------- Drums ----------
rng = np.random.default_rng(3)
DG, LN = Y.drums()
RD = (
    []
)  # Chengtian Gate: a Burmese royal drum recorded alone outdoors, six beats; the decay is the open air as is, no processing
_r = Y.bp(Y.rd('858466').mean(1), 30, 3500)
for q_ in (0.97, 3.91, 8.5, 11.76, 15.04, 18.55):
    z_ = _r[int((q_ - 0.06) * SR) : int((q_ + 2.3) * SR)]
    e_ = Y.env(z_)
    o_ = max(int(np.argmax(e_ > e_.max() - 22)) * 240 - 480, 0)
    z_ = z_[o_:]
    n_ = np.arange(len(z_)) / SR
    RD.append(Y.fade(z_ * 10 ** (-14 * np.maximum(n_ - 1.0, 0) / 20), 0.002, 0.5))
KIT = [
    (RD, 0.90, 121),
    (LN, 0.86, 116),
    (DG, 0.90, 116),
    (LN, 0.95, 115),
    (RD, 1.08, 114),
    (DG, 0.95, 117),
]  # real drums scaled up proportionally: Chengtian Gate gets the largest. Sound pressure is dB at 1 m
SET = {}


def dry(x):
    """The drums were recorded indoors and carry room reverb: a big drum in the open dies in about a second, so trim the extra tail"""
    t = np.arange(len(x)) / SR
    return x * 10 ** (-16 * np.maximum(t - 0.1, 0) / 20)


SKIN = float(os.environ.get('SKIN', '7'))


def skin(x, k):
    """Big and small drums differ in the body's low end; the slap of the stick on the skin depends only on the stick and should not be slowed with it"""
    a = Y.bp(dry(Y.speed(x, k)), None, 230)
    b = Y.bp(dry(Y.speed(x, min(k * 1.45, 1.04))), 230)
    m = max(len(a), len(b))
    a = np.pad(a, (0, m - len(a)))
    b = np.pad(b, (0, m - len(b)))
    return Y.unit(a + b * 10 ** (SKIN / 20))


def stroke(d, v):
    """One hit on drum d, v is force 0..1: soft hits use the soft recording and sound duller"""
    S, k, db = KIT[d]
    if S is RD:
        i = int(rng.integers(len(RD)))
        if (d, i) not in SET:
            SET[d, i] = Y.unit(Y.speed(RD[i], k))
        return SET[d, i], db - 9 * (1 - v) + rng.normal(0, 0.7)
    i = int(np.clip(round((1 - v) * 2 + rng.normal(0, 0.35)), 0, 2))
    i = 3 if rng.random() < 0.12 else i
    if (d, i) not in SET:
        SET[d, i] = [skin(S[i], k * q) for q in (0.992, 1.0, 1.009)]
    return SET[d, i][rng.integers(3)], db - 9 * (1 - v) + rng.normal(0, 0.7)


def beat(a, b, g0, g1, jit=0.018):
    """Played by a person: tempo drifts slowly, plus a little jitter on each beat"""
    t = a
    o = []
    w = 0.0
    while t < b:
        q = (t - a) / (b - a)
        w = 0.8 * w + rng.normal(0, 0.012)
        o.append(t + rng.normal(0, jit))
        t += (g0 + (g1 - g0) * q) * (1 + w)
    return o


def turb(s, r):
    """Air turbulence: the farther and higher the frequency, the less arrives directly and the rest arrives smeared over tens of milliseconds; the whole hit also fluctuates in level"""
    if r < 150:
        return s
    f = np.fft.rfftfreq(len(s) + SR // 2, 1 / SR)
    g = 2.6e-9 * f**2 * r
    co = np.exp(-np.minimum(g, 30))
    w = 0.0012 * min(r / 1000.0, 4.0)
    n = int(6 * w * SR)
    h = rng.normal(size=n) * np.exp(-np.arange(n) / SR / w)
    h /= np.sqrt((h**2).sum())
    S = np.fft.rfft(s, len(s) + SR // 2)
    H = np.fft.rfft(h, len(s) + SR // 2)
    y = np.fft.irfft(S * (co + np.sqrt(1 - co**2) * H))
    return y * 10 ** (np.clip(rng.normal(0, min(1.2 + r / 2500.0, 3.0)), -6, 4) / 20)


HITS = []


def drum(d, t, v):
    HITS.append((d, t, v))
    s, db = stroke(d, v)
    c, u = cam(t)
    x = DR[d]
    s = turb(s, np.linalg.norm(x - c))
    hit('drums', s, x, t, db, None, 0.0, True)
    I = city(t, d)
    q = s * pa(db)
    j = int(t * SR)
    for ch in (0, 1):
        y = fftconvolve(q, I[:, ch])
        m = min(len(y), NN - j)
        bus('drums')[j : j + m, ch] += y[:m].astype(np.float32)


def force(t, a, b, r=4.0):
    return float(np.clip(min((t - a) / r + 0.62, (b - t) / 3 + 0.62), 0, 1))


for d, a, b, g0, g1 in (
    (0, 0.22, 30, 2.2, 1.6),
    (5, 4.6, 28, 2.7, 2.1),
    (1, 12.5, 33, 2.9, 2.4),
    (2, 15.0, 34.5, 3.3, 2.7),
    (4, 43.4, 51.2, 1.0, 0.66),
):  # morning drums: the Palace City starts, the streets take it up; market drum at noon
    for t in beat(a, b, g0, g1):
        drum(d, t, force(t, a, b))
for d, a, b, g0, g1 in (
    (0, 111.4, 132.6, 2.1, 1.7),
    (1, 112.6, 132.0, 2.9, 2.4),
    (2, 113.8, 131.5, 3.3, 2.7),
    (5, 115.2, 131.0, 3.0, 2.6),
):
    for t in beat(a, b, g0, g1):
        drum(d, t, force(t, a, b))
for t, v in ((134.2, 0.9), (136.1, 0.95), (137.95, 1.0)):
    drum(0, t, v)
np.savez(
    'city/drums.npz', hit=np.array(HITS), x=DR
)  # needed to draw the sound wave rings in the behind-the-scenes segment
say('drums')
# ---------- Where people are ----------
Z = np.load('data/crowd.npz', allow_pickle=True)
KD = Z['kind']
F0 = Z['f0']
F1 = Z['f1']
O = Z['o']
X = Z['X']
PH = Z['ph']
E = np.append(O[1:], len(X))
B = np.load('city/ground.npz', allow_pickle=True)
BK = B['kind']
BM_ = B['M'].astype(float)
BM = BM_[:, :3, 3]
isP = np.array([k[:2] == 'P_' for k in KD])


def at(i, f):
    return X[O[i] + np.clip(np.asarray(f, int) - F0[i], 0, E[i] - O[i] - 1)][..., :3].astype(float)


def folk(t):
    f = int(t * FPS)
    i = np.flatnonzero(isP & (F0 <= f) & (f < F1))
    return X[O[i] + np.minimum(f - F0[i], E[i] - O[i] - 1)][:, :3]


# ---------- Street voices ----------
# when the camera is fast (6–27 m/s) a walking recording does not fit: nearby people should flash past group by group. In this stretch the people visibly walking together talk, each in place, near to far, pitch following speed, muffled when turned away.
# once the camera slows to walking pace, the bed becomes a whole take recorded while walking through a real market; the few nearest groups actually walking together still talk individually.
# loudness all comes from the picture: one in six people is talking, 68 dB at 1 m; companions chat all the time.
sm = np.array([k[:2] == 'P_' for k in BK]) & (np.abs(BM[:, 0] - HX) < 700)
SM = BM[sm]
SK = BK[sm]
LV = 68.0
TQ = np.arange(38, 130, 0.5)
LN_ = []
LF_ = []
RF = []
for t in TQ:
    c, _ = cam(t)
    x = np.concatenate([folk(t).astype(float), SM]) + [0, 0, 1.5]
    d = np.linalg.norm(x - c, axis=1)
    k = d < 700
    x, d = x[k], d[k]
    q = np.random.default_rng(int(t * 2)).permutation(len(x))[:900]
    w = len(x) / max(len(q), 1)
    x, d = x[q], d[q]
    b = ST.clear(c, x) if c[2] < 14 else np.where(np.abs(x[:, 1] - HY) < 14, 0, 3.0)
    e = (
        0.17
        * w
        * 10 ** (LV / 10)
        / np.maximum(d, 1.2) ** 2
        * np.where(b > 0, 0.08, 1.0)
        * 10 ** (-A.absorb(1000.0, *weather(t)) * d / 10)
    )
    n = d < 25
    LN_.append(e[n].sum())
    LF_.append(e[~n].sum())
    RF.append((e[~n] * d[~n]).sum() / max(e[~n].sum(), 1e-9))
import pairs as J

spd = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=1) * FPS
spd = gaussian_filter1d(spd, 22)
slow = lambda z: 1 - ks(
    [(3.6, 0), (8.5, 1)], np.interp(z, np.arange(NF) / FPS, spd)
)  # 1 = walking pace, use the walking recording; 0 = flying past
VO = {}


def prep(i):
    """One voice recording: take the near channel, duck the noise floor a little in pauses, halve level swings longer than a few seconds"""
    if i not in VO:
        x = Y.rd(i)
        x = x[:, int((x[:, 1] ** 2).sum() > (x[:, 0] ** 2).sum())]
        x = Y.bp(x, 120, 11000)
        L = Y.env(Y.bp(x, 250, 5000))
        L = np.convolve(L, np.ones(10) / 10, 'same')
        n = len(L)
        q = np.array([np.percentile(L[max(0, k - 800) : k + 800], [15, 70]) for k in range(0, n, 100)])
        lo, hi = [np.interp(np.arange(n), np.arange(len(q)) * 100, q[:, z]) for z in (0, 1)]
        g = -10 * (1 - np.clip((L - lo) / np.maximum((hi - lo) * 0.7, 3), 0, 1)) - 0.5 * (hi - np.median(hi))
        g = gaussian_filter1d(g, 6)
        x = x * 10 ** (np.interp(np.arange(len(x)), np.arange(n) * 240 + 120, g) / 20)
        VO[i] = x / Y.lvl(x)
    return VO[i]


POOL = json.load(open('sound/voices.json'))
USED = []


def clip(pool, sec, tc, r, near):
    """Pick a stretch from this class of recordings: speaking exactly when nearest the camera; no reuse for close ones"""
    best = None
    for _ in range(60):
        w = POOL[pool]
        w = w[int(r.choice(len(w), p=np.array([b - a for _, a, b in w]) / sum(b - a for _, a, b in w)))]
        i, a, b = w
        if b - a < min(sec, 3.0):
            continue
        L = min(sec, b - a)
        o = a + r.uniform(0, max(b - a - L, 0))
        x = prep(i)
        m = o + min(tc, L - 0.4)
        e = x[int((m - 0.35) * SR) : int((m + 0.35) * SR)]
        e = 10 * np.log10((e**2).mean() + 1e-9)
        near_ = sum(max(0, 1 - abs(o + tc - q) / 2.5) * (4 if abs(T_ - NOW) < 12 else 1) for j, q, T_ in USED if j == i)
        v = min(e, 0) - 6 * near_ + r.uniform(0, 1.5)
        if best is None or v > best[0]:
            best = (v, i, o, L)
    _, i, o, L = best
    USED.append((i, o + tc, NOW))
    y = prep(i)[int(o * SR) : int((o + L) * SR)]
    if L < sec - 0.05:
        y = np.resize(Y.fade(y, 0.1, 0.2), int(sec * SR))
    return y, i, o


def yaw(i, z):
    f = np.clip(np.asarray(z * FPS, int) - F0[i], 0, E[i] - O[i] - 1)
    a = X[O[i] + f][:, 3]
    return np.stack([np.sin(a), -np.cos(a)], 1)


FMK = {'P_13', 'P_14', 'P_18'}
HUK = {'P_06', 'P_08'}
EX = np.zeros(len(TQ))
LOG = []
rv = np.random.default_rng(11)
TK = []


def kindof(ks_):
    f = [k in FMK for k in ks_]
    h = [k in HUK for k in ks_]
    return 'foreign' if any(h) else 'F' if all(f) else 'mixed' if any(f) else 'M'


for v in J.G:
    ids = [int(J.ID[q]) for q in v]
    TK.append((ids, None, kindof([k for k in (str(KD[i]) for i in ids) if k != 'P_16'] or ['P_13']), 1.0))
SZ = np.linalg.norm(SM[:, None] + [0, 0, 1.5] - P[J.F][None], axis=2)
SMf = -BM_[sm][:, :2, 1]
SMf = SMf / np.maximum(np.linalg.norm(SMf, axis=1), 1e-6)[:, None]
for j in np.flatnonzero(SZ.min(1) < 28):
    if J.F[SZ[j].argmin()] / FPS < tw(82) and rv.random() < 0.24:
        TK.append(([], int(j), {'F': 'F', 'M': 'market', 'foreign': 'foreign'}[kindof([str(SK[j])])], 1.0))
solo = [int(J.ID[q]) for q in J.near if not any(q in v for v in J.G)]
for i in solo:
    q = int(np.flatnonzero(J.ID == i)[0])
    if (
        J.F[np.nanargmin(np.where(np.isnan(J.D[q]), 1e9, J.D[q]))] / FPS < tw(80)
        and str(KD[i]) != 'P_16'
        and rv.random() < 0.05
    ):
        TK.append(([i], None, kindof([str(KD[i])]).replace('M', 'market'), 1.0))
nt = 0
for ids, j, pool, _ in TK:
    if ids:
        pos = lambda z, ids=ids: np.mean([at(i, z * FPS) for i in ids], 0) + [0, 0, 1.5]
        fc = lambda z, ids=ids: (lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 0.2)[:, None])(
            np.mean([yaw(i, z) for i in ids], 0)
        )
        lo, hi = max(F0[i] for i in ids) / FPS, min(F1[i] for i in ids) / FPS - 0.05
    else:
        pos = lambda z, j=j: np.repeat((SM[j] + [0, 0, 1.5])[None], len(z), 0)
        fc = lambda z, j=j: np.repeat(SMf[j][None], len(z), 0)
        lo, hi = 50.0, tw(122.0)
    z = np.arange(max(lo, 52.0), min(hi, tw(121.0)), 0.1)
    d = np.linalg.norm(pos(z) - cam(z)[0], axis=1)
    m = d.min()
    tc = z[d.argmin()]
    R = 45.0 if slow(tc) < 0.5 else 16.0
    near = m < (26 if slow(tc) < 0.5 else 5.6)
    if not near:
        continue
    k = np.flatnonzero(d < max(R, m * 1.6))
    w = np.flatnonzero(np.diff(k) > 1)
    a = (
        k[0]
        if not len(w)
        else k[w[w < np.searchsorted(k, d.argmin())][-1] + 1] if (w < np.searchsorted(k, d.argmin())).any() else k[0]
    )
    b = k[-1]
    a, b = z[a], z[b]
    r = np.random.default_rng(7 * len(TK) + nt)
    NOW = tc
    if b - a > 11 and ids:
        a = max(a, tc - 9.0)
        b = min(b, tc + 3.0)
    y, i, o = clip(pool, b - a + 0.2, tc - a, r, m < 6)
    y = Y.speed(y, round(float(r.uniform(0.96, 1.05)), 2)) if m > 4 else y
    lv = float(r.normal(LV + (5.5 if ids else 4.0), 2.0))
    flow(
        'passers-by',
        y,
        pos,
        a,
        b,
        lv,
        1,
        True,
        0.8 if pool != 'market' else 0.5,
        True,
        0.8,
        0.03 if slow(tc) < 0.6 else 0.06,
        fc,
        0.5,
    )
    nt += 1
    dq = np.linalg.norm(pos(TQ) - cam(TQ)[0], axis=1)
    EX += np.where((TQ > a) & (TQ < b), 10 ** (lv / 10) / np.maximum(dq, 1.2) ** 2, 0) * 0.6
    if m < 6:
        LOG.append((round(float(tc), 1), round(float(m), 1), pool, i, round(float(o), 1), round(float(b - a), 1)))
print('  speakers (groups)', nt, 'within 6 m', len(LOG))
[print('   ', *v) for v in sorted(LOG)]
op = ks(tk([(30, 0.0), (43, 0.35), (50, 0.7), (56, 1.0), (112, 1.0), (122, 0.5), (130, 0.15)]), TQ)
LN_ = np.array(LN_) * op
AL_ = LN_ + np.array(LF_) * op
LN_ = 10 * np.log10(gaussian_filter1d(np.maximum(AL_ - EX, AL_ * 0.3) * slow(TQ), 1.0) + 1e-3)
LF_ = 10 * np.log10(
    gaussian_filter1d(np.array(LF_) * op * (1 - 0.9 * slow(TQ) * (TQ > 70) * (TQ < tw(118))), 2.0) + 1e-3
)
RF = gaussian_filter1d(np.array(RF), 2.0)
print(
    '  surrounding voices: second/near/far/mean distance of the far ones',
    [(int(t), round(float(a)), round(float(b)), round(float(r))) for t, a, b, r in zip(TQ, LN_, LF_, RF)][::8],
)
WALK = [
    ('790958', 188, 204),
    ('790958', 126, 142),
    ('733379', 112, 128),
    ('790958', 248, 264),
    ('790958', 42, 58),
    ('790958', 218, 234),
]  # the first four lie under the walking part of the camera route (tavern door, silk shop, back lane, rise); all six stack into a distant murmur. All from the same pedestrian street in Liuzhou on the same recorder, no music, horns or vehicles


def stereo(i, a, b, hp=90, lp=14000):
    x = Y.bp(Y.rd(i)[int(a * SR) : int(b * SR)], hp, lp)
    e = np.sqrt(gaussian_filter1d((x[::48] ** 2).mean(1), 4000) + 1e-14)
    return (
        x / np.interp(np.arange(len(x)), np.arange(len(e)) * 48, e)[:, None] ** 0.6 / np.sqrt((x**2).mean()) ** 0.4
    )  # only flatten swings longer than ten seconds a little, leave small ones untouched


def laid(n, parts, t0_, t1_, lev, x_=3.0):
    """Lay segments end to end with 3 s crossfades; lev(seconds)->dB"""
    p = t0_
    for q in parts:
        s = stereo(*q)
        s = s[: int((t1_ + x_ - p) * SR)]
        if len(s) < x_ * 2 * SR:
            break
        f = int(x_ * SR)
        w = np.sin(np.linspace(0, np.pi / 2, f))
        s = s.copy()
        s /= np.sqrt((s**2).mean())
        s[:f] *= w[:, None]
        s[-f:] *= w[::-1][:, None]
        j = int(p * SR)
        m = min(len(s), NN - j)
        g = pa(lev(np.arange(0, m, 480) / SR + p))
        bus(n)[j : j + m] += (s[:m] * np.interp(np.arange(m), np.arange(len(g)) * 480, g)[:, None]).astype(np.float32)
        p += len(s) / SR - x_
        if p >= t1_:
            break
    return p


end = laid('walk', WALK[:4], 72.5, tw(122.0), lambda z: np.interp(z, TQ, LN_))
say('walking recording laid to %.0f s' % end)


def hum(i, sh):
    """Far away: several segments stacked so no individual is audible"""
    o = np.zeros((int(92 * SR), 2))
    r = np.random.default_rng(i)
    for q in range(5):
        a = WALK[(i + q) % len(WALK)]
        s = stereo(*a[:3], a[3] if len(a) > 3 else 120, 5000)
        s = np.roll(s, int(r.integers(len(s))), 0)[:, :: (1 if q % 2 else -1)]
        f = int(2 * SR)
        L = len(s)
        p = -int(r.integers(L))
        w = np.ones(L)
        w[:f] = np.sin(np.linspace(0, np.pi / 2, f))
        w[-f:] = w[:f][::-1]
        while p < len(o):
            a_ = max(0, -p)
            e = min(L, len(o) - p)
            o[p + a_ : p + e] += (s * w[:, None])[a_:e]
            p += L - f
    return o / np.sqrt((o**2).mean())


hm = hum(0, 0)
f_ = np.fft.rfftfreq(W_, 1 / SR)
I = np.arange((len(hm) - W_) // HP) * HP
tf = 38 + (I + W_ / 2) / SR
al = np.array([A.absorb(np.maximum(f_, 20), *weather(t)) for t in (45, 60, 90, 120)]).mean(0)
G_ = np.stack([10 ** (-(al * (r - 60) / 20)) for r in np.interp(tf, TQ, np.maximum(RF, 60))])
G_ *= pa(np.interp(tf, TQ, LF_))[:, None]
y = np.zeros_like(hm)
for ch in (0, 1):
    o = np.fft.irfft(
        np.fft.rfft(np.lib.stride_tricks.sliding_window_view(hm[:, ch], W_)[I] * WIN, axis=1) * G_, W_, axis=1
    )
    for z in range(4):
        v = o[z::4]
        y[z * HP : z * HP + v.size, ch] += v.reshape(-1)
j = int(38 * SR)
bus('distant voices')[j : j + len(y)] += (y * 0.5).astype(np.float32)
say('distant voices')
# ---------- Footsteps, camel bells, ox carts, animals: follow the one in the picture ----------
g_ = {}


def gait(k):
    if k in g_:
        return g_[k]
    V = np.load(f'kit/anim/{k}.npz')['V']
    n = len(V)
    hold = int(np.load(f'kit/anim/{k}.npz')['hold'])
    s = np.array([np.ptp(v[v[:, 2] < 0.07][:, 1]) if (v[:, 2] < 0.07).any() else 0 for v in V])
    s = np.convolve(np.r_[s, s, s], np.ones(3) / 3, 'same')[n : 2 * n]
    a = int(s.argmax())
    w = [(a + n // 2 + d) % n for d in range(-n // 5, n // 5 + 1)]
    b = max(w, key=lambda i: s[i])
    n3 = max(1, round(n * hold * 1.25))
    g_[k] = (n3, {int(round(a * n3 / n)) % n3, int(round(b * n3 / n)) % n3})
    return g_[k]


FT = {
    'cloth shoes': [Y.unit(x) for x in Y.cut('637558', hp=60) + Y.cut('353799', hp=60)],
    'dirt': [Y.unit(x) for x in Y.cut('529692', hp=70)[:120] + Y.cut('264469', hp=60)],
}
BL = [x for x in Y.cut('517468', 0, 158, hp=200, mx=1.4, gap=0.14, up=6.0, snr=7.0)]
pk = np.array([np.abs(x).max() for x in BL])
BL = [x for x, p in zip(BL, pk) if p > np.percentile(pk, 35)]
ce = np.array(
    [(lambda F: (np.arange(len(F)) * F).sum() / F.sum() / len(F))(np.abs(np.fft.rfft(x, 48000)) ** 2) for x in BL]
)
BL = [Y.unit(x) for x, c in zip(BL, ce) if c < np.percentile(ce, 55)]
ns = nb = 0
EF = int(tw(123.3) * FPS)
SKIP = {'P_03', 'P_04', 'P_08', 'P_09', 'P_10', 'P_11', 'P_12', 'P_18', 'P_19'}
for i in range(len(KD)):
    k = str(KD[i])
    a, b = int(max(F0[i], 1612)), int(min(F1[i], EF))
    if b <= a or E[i] - O[i] < 10 or not (k == 'A_camel' or (k[:2] == 'P_' and k not in SKIP)):
        continue
    F = np.arange(a, b)
    p = at(i, F)
    d = np.linalg.norm(p - P[F], axis=1)
    far = 60.0 if k == 'A_camel' else 8.0
    if d.min() > far:
        continue
    n, h = gait(k)
    r = np.random.default_rng(i)
    st = FT['cloth shoes' if r.random() < 0.55 else 'dirt']
    o = int(r.integers(len(st)))
    lead = r.random() < 0.22
    sz = float(r.uniform(0.66, 0.86))
    bl = int(r.integers(len(BL)))
    for f in F[d < far]:
        if int((f + PH[i]) % n) not in h:
            continue
        x = at(i, f)
        t = f / FPS + r.normal(0, 0.01)
        if k == 'A_camel':
            if not lead:
                continue
            for z in range(1 + (r.random() < 0.45)):
                hit(
                    'camel bells',
                    Y.speed(BL[(bl + int(r.integers(-9, 10))) % len(BL)], round(sz, 2)),
                    x + [0, 0, 1.75],
                    t + r.uniform(-0.09, 0.14) + z * r.uniform(0.12, 0.3),
                    float(r.normal(74, 3.0)),
                    0 if np.linalg.norm(x - P[f]) < 9 else 1,
                    near=2.0,
                )
                nb += 1
        else:
            hit(
                'footsteps',
                st[(o + int(r.integers(12))) % len(st)],
                x + [0, 0, 0.03],
                t,
                float(r.normal(52 if k not in ('P_05', 'P_07', 'P_15') else 55, 2.0)),
                0,
                0.0,
            )
            ns += 1
say('footsteps', ns, 'bells', nb)
# ---------- Visible things make their own sound ----------
CK = [
    Y.unit(x)
    for x in Y.cut('557378', hp=130, mx=0.6, gap=0.2, up=4, snr=8)
    + Y.cut('254735', hp=130, mx=0.6, gap=0.2, up=4, snr=8)
]
WD = [Y.unit(x) for x in Y.cut('757204', hp=140, mx=0.4, gap=0.15, up=6, snr=10)]
CN = [Y.unit(x) for x in Y.cut(*CANE)]
HF = [Y.unit(x) for x in Y.cut(*HOOF)]
nc = dict(pole=0, firewood=0, cane=0, hooves=0, pack_frame=0)
for i in range(len(KD)):
    k = str(KD[i])
    far = dict(P_15=11.0, P_05=11.0, P_17=15.0, A_donkey=14.0, A_camel=9.0, A_ox=0.0).get(k, 0)
    a, b = int(max(F0[i], 1612)), int(min(F1[i], EF))
    if not far or b <= a or E[i] - O[i] < 10:
        continue
    F = np.arange(a, b)
    p = at(i, F)
    d = np.linalg.norm(p - P[F], axis=1)
    if d.min() > far:
        continue
    r = np.random.default_rng(i + 5)
    n, h = gait(k)
    o = int(r.integers(1000))
    sz = float(r.uniform(0.8, 1.1))
    for f in F[d < far]:
        q = int((f + PH[i]) % n)
        x = at(i, f)
        t = f / FPS
        if k in ('P_15', 'P_05'):
            if q == 5 or (q == 19 and r.random() < 0.45):
                hit(
                    'objects',
                    Y.speed(CK[(o + int(r.integers(4))) % len(CK)], round(sz, 2)),
                    x + [0, 0, 1.36],
                    t + r.normal(0, 0.012),
                    float(r.normal(58 if q == 5 else 53, 1.5)),
                    0,
                    0.0,
                    near=0.8,
                )
                nc['pole'] += 1
            if k == 'P_15' and q in h and r.random() < 0.7:
                hit(
                    'objects',
                    WD[(o + int(r.integers(9))) % len(WD)],
                    x + [0, 0, 0.7],
                    t + 0.05 + r.normal(0, 0.02),
                    float(r.normal(51, 2.5)),
                    0,
                    0.0,
                    near=0.8,
                )
                nc['firewood'] += 1
        elif k == 'P_17' and q == 0:
            hit(
                'objects',
                CN[(o + int(r.integers(7))) % len(CN)],
                x + [0, 0, 0.03],
                t,
                float(r.normal(64, 1.5)),
                0,
                0.0 if d[f - a] < 8 else None,
            )
            nc['cane'] += 1
        elif k == 'A_donkey' and any((f + PH[i] + z) % n in h for z in (0, n // 4)):
            hit(
                'animals',
                Y.speed(HF[int(r.integers(len(HF)))], round(float(r.uniform(1.05, 1.25)), 2)),
                x + [0, 0, 0.03],
                t + r.normal(0, 0.03),
                float(r.normal(57 if q in h else 54, 2.5)),
                0,
            )
            nc['hooves'] += 1
        elif k == 'A_camel' and q in h:
            hit(
                'objects',
                Y.speed(CK[(o + int(r.integers(5))) % len(CK)], 0.72),
                x + [0, 0, 1.7],
                t + r.normal(0, 0.03),
                float(r.normal(56, 2.0)),
                0,
                0.0,
                near=1.5,
            )
            nc['pack_frame'] += 1
say('visible sources', nc)
OB = np.load('sound/objects.npz')
OK_ = OB['kind']
OP = OB['p'].astype(float)


def still(n, pre, s, spl, far, h=1.0, most=99, block=True, k=0, sep=3.0, win=(56, None)):
    """Fixed sources that sound continuously: each position plays from when the camera comes within far metres until it leaves. Close ones count as one"""
    q = np.flatnonzero([x.startswith(pre) for x in OK_])
    z = np.arange(win[0], win[1] or tw(120), 0.25)
    c, _ = cam(z)
    D = np.linalg.norm(OP[q][:, None] - c[None], axis=2)
    got = []
    m = 0
    for j in np.argsort(D.min(1)):
        x = OP[q[j]]
        if D[j].min() > far or m >= most:
            break
        if any(np.linalg.norm(x - g) < sep for g in got):
            continue
        got.append(x)
        m += 1
        tn = z[D[j] < far * 1.5]
        r = np.random.default_rng(int(j))
        y = np.roll(s, int(r.integers(len(s))))
        L = int((tn.max() - tn.min() + 1) * SR) + 10
        flow(
            n,
            y if len(y) >= L else np.resize(y, L),
            lambda k_, x=x: np.repeat((x + [0, 0, h])[None], len(k_), 0),
            tn.min(),
            tn.max() + 1,
            spl + float(r.normal(0, 1.5)),
            k,
            block,
        )
    print('  ', n, pre, m, 'places, nearest %.1f m' % (D.min() if len(q) else -1))


def lp_(i, a, b, hp, lp=None):
    x = Y.bp(Y.rd(i)[int(a * SR) : int(b * SR)].mean(1), hp, lp)
    f = int(0.4 * SR)
    w = np.linspace(0, 1, f)
    y = x[f:].copy()
    y[-f:] = y[-f:] * (1 - w) + x[:f] * w
    return y / np.sqrt((y**2).mean())


for w in PUT:
    still(w[0], w[1], lp_(*w[2]), *w[3:])
# small pieces being hammered at the ironmonger: a whole take of a real street blacksmith, human rhythm
for x0, t1, t2, spl, (i, u, v) in SMITH:
    x0, t1, t2 = tw(x0), tw(t1), tw(t2)
    q = np.flatnonzero([x.startswith('G_iron') for x in OK_])
    x = OP[q[np.linalg.norm(OP[q] - cam(x0)[0], axis=1).argmin()]] + [0, 0, 0.7]
    flow('smith', lp_(i, u, v, 200, 9000), lambda k, x=x: np.repeat(x[None], len(k), 0), t1, t2, spl, 1)
# pottery shop: a customer picking bowls up and putting them down
for t, db in ((107.6, 66), (108.4, 63), (108.75, 60), (109.9, 64)):
    t = tw(107.6) + (t - 107.6)
    q = np.flatnonzero([x.startswith('G_potbowl') for x in OK_])
    c, _ = cam(t)
    x = OP[q[np.linalg.norm(OP[q] - c, axis=1).argmin()]]
    hit('objects', BWL[int(t * 10) % len(BWL)], x, t, db, 0) if len(BWL) else None
# upstairs at the crossroads tavern: cups, plates and laughter from the open windows
tv = lp_(*TAV)
flow('tavern', tv, lambda k: np.repeat([[HX - 13.0, HY + 10.0, 5.2]], len(k), 0), tw(72), tw(104), 76, 1, False)
dv = lp_('474564', 17.5, 28.5, 200, 9000)
flow('tavern', dv, lambda k: np.repeat([[HX - 13.0, HY + 8.0, 1.3]], len(k), 0), tw(68), tw(100), 73, 1, False)
say('cloth, stoves, iron, pottery, tavern')
OX = []
for i in np.flatnonzero(KD == 'A_ox'):
    a, b = int(max(F0[i], 1612)), int(min(F1[i], EF))
    if b - a > 60:
        F = np.arange(a, b, 6)
        d = np.linalg.norm(at(i, F) - P[F], axis=1)
        OX.append((d.min(), i, a, b))
cr = Y.bp(Y.rd('173121').mean(1), 90, 9000)
CR = np.concatenate(
    [
        Y.fade(cr[int(a * SR) : int(b * SR)], 0.3, 0.3)
        for a, b in ((8, 17.5), (23.5, 30), (44.5, 54), (57, 63), (71, 76))
    ]
)
CR /= np.sqrt(
    (CR**2).mean()
)  # recording of a Malian ox cart on a dirt road, with the rattle of the boards, the steps of the ox and the driver talking
for q, (d, i, a, b) in enumerate(sorted(OX)[:9]):
    if d > 45:
        continue
    r = np.random.default_rng(int(i))
    m = int((b - a) / FPS * SR) + 10
    s = np.resize(np.roll(CR, int(r.integers(len(CR)))), m)
    flow('ox cart', s, lambda k, i=i: at(i, k * FPS) + [0, 0, 0.6], a / FPS, b / FPS, 71, 0)
gr = Y.bp(Y.rd('385912').mean(1), 80)
dk = Y.bp(Y.rd('705300').mean(1), 120)


def beast(kind, t, s, spl, z):
    t = tw(t)
    f = int(t * FPS)
    c = [
        (np.linalg.norm(at(i, f) - P[f]), i)
        for i in np.flatnonzero([k.endswith(kind) for k in KD])
        if F0[i] <= f < F1[i]
    ]
    x = np.concatenate([[at(i, f) for _, i in c] or np.zeros((0, 3)), BM[[kind in k for k in BK]]])
    d = np.linalg.norm(x - P[f], axis=1)
    j = int(np.argmin(np.abs(d - 9)))
    hit('animals', Y.unit(Y.fade(s, 0.05, 0.25)), x[j] + [0, 0, z], t, spl, 1)
    print('  ', kind, t, '%.0f m from the camera' % d[j])


beast('camel', 73.5, gr[5 * SR : int(8.4 * SR)], 79, 2.0)
beast('camel', 95.4, gr[int(10 * SR) : int(13.4 * SR)], 78, 2.0)
beast('donkey', 66.6, dk[: int(8.5 * SR)], 88, 1.2)
say('cart, animals')


# ---------- Birds, trees, wind, dogs, crows ----------
def field(z, R_=500.0, z0=8.0):
    """Sources present all over the ground (birds, leaves): level in dB remaining after climbing"""
    return 10 * np.log10(np.log1p((R_ / np.maximum(z, z0)) ** 2) / np.log1p((R_ / z0) ** 2))


def around(n, s, t1, t2, lev, az, el=20.0, D=40.0):
    a = np.radians(az)
    flow(
        n,
        s,
        lambda k: cam(k)[0] * [1, 1, 0]
        + [D * np.cos(a), D * np.sin(a), D * np.sin(np.radians(el))]
        + np.array([0, 0, 1.0]) * np.maximum(cam(k)[0][:, 2:] - 6, 0) * 0,
        t1,
        t2,
        lambda k: lev(k) + 20 * np.log10(D),
        None,
        False,
    )


def seg(i, a, b, ch, hp, lp):
    x = Y.bp(Y.rd(i)[int(a * SR) : int(b * SR)], hp, lp)
    x = x[:, ch]
    return x / np.sqrt((x**2).mean())


def loop(s, m, sh):
    f = 2 * SR
    w = np.sin(np.linspace(0, np.pi / 2, f))
    v = s.copy()
    v[:f] *= w
    v[-f:] *= w[::-1]
    o = np.zeros(m)
    p = -int(sh * SR)
    while p < m:
        a = max(0, -p)
        e = min(len(v), m - p)
        o[p + a : p + e] += v[a:e]
        p += len(v) - f
    return o


class Flat:  # distant, ubiquitous sounds: the propagation keeps only direction
    pass


hcam = lambda k: cam(k)[0][:, 2]


def amb(n, i, a, b, hp, lp, K, db, azs, t1, t2, al=True):
    K = tk(K)
    t1, t2 = tw(t1), (T if t2 >= T else tw(t2))
    """A ring of sound pinned to a few bearings on the ground. db is the level heard on the ground"""
    for q, az in enumerate(azs):
        s = loop(seg(i, a, b, q % 2, hp, lp), int((t2 - t1) * SR) + 10, (q * 7.3) % ((b - a) * 0.6))
        an = np.radians(az)
        rr = lambda k: np.hypot(np.maximum(hcam(k), 0) * 1.3, 40.0) if al else np.full(len(k), 40.0)
        pos = lambda k, an=an: cam(k)[0] + np.stack(
            [
                40 * np.cos(an) + 0 * k,
                40 * np.sin(an) + 0 * k,
                (6.0 - np.sqrt(np.maximum(rr(k) ** 2 - 1600, 0))) if al else 6.0 + 0 * k,
            ],
            1,
        )
        lev = (
            lambda k: db
            - 10 * np.log10(len(azs))
            + 20 * np.log10(np.maximum(ks(K, k), 1e-4))
            + 20 * np.log10(rr(k))
            + (field(hcam(k)) if al else 0)
        )
        flow(n, s, pos, t1, t2, lev, None, False)


dawn = [(9, 0), (17, 0.5), (25, 0.9), (33, 1), (43, 0.75), (51, 0.35), (57, 0.18), (100, 0.15), (118, 0.3), (126, 0)]
amb('birds', '413849', 12, 130, 350, 11000, dawn, 47, (20, 110, 200, 290), 9, 126)
amb('birds', '363823', 88, 117, 250, 10000, [(20, 0), (27, 0.6), (33, 1), (45, 0.7), (53, 0)], 45, (65, 245), 20, 54)
tree = ks
amb(
    'leaves',
    '523389',
    4,
    130,
    200,
    8000,
    [(20, 0), (26, 0.7), (32, 1), (38, 0.7), (46, 0.5), (56, 0.35), (100, 0.35), (112, 0.6), (120, 0.7), (126, 0)],
    41,
    (0, 90, 180, 270),
    20,
    126,
)
amb(
    'high wind',
    '457159',
    54,
    98,
    55,
    6000,
    [
        (0, 1),
        (10, 0.9),
        (18, 0.55),
        (26, 0.25),
        (34, 0.2),
        (42, 0.3),
        (50, 0.15),
        (56, 0),
        (119, 0),
        (124, 0.35),
        (130, 0.8),
        (138, 1),
        (145, 1),
    ],
    40,
    (40, 130, 220, 310),
    0,
    T,
    False,
)
for w in VILL:
    amb(*w)
dg = Y.bp(Y.rd('705299')[int(98.5 * SR) : int(102.5 * SR)].mean(1), 250)
for t, dx, db in ((29.8, (260, 140), 98), (36.9, (-190, 230), 98), (39.4, (-200, 215), 96), (110.9, (70, -90), 94)):
    t = tw(t)
    c, _ = cam(t)
    hit('dogs', Y.unit(Y.fade(dg, 0.05, 0.3)), [c[0] + dx[0], c[1] + dx[1], 0.6], t, db, None, 1.5)
amb(
    'crows',
    '214869',
    5,
    95,
    400,
    8000,
    [(116, 0), (120, 0.7), (125, 1), (130, 0.7), (137, 0.4), (143, 0.2), (145, 0.1)],
    40,
    (250, 310, 190),
    116,
    T,
)
say('birds, wind, dogs, crows')
reverb()
say('street echoes')
# ---------- Combine: true sound pressure first, then compress dynamics ----------
TR = dict(json.load(open('sound/levels.json'))) if os.path.exists('sound/levels.json') else {}
N0_ = N
N = N + 6 * SR
tt = np.arange(N) / SR
st = {n: b[:N] * 10 ** (TR.get(n, 0) / 20) for n, b in BUS.items()}
mix = sum(st.values()).astype(float)
KW = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
)


def short(x, w):
    k = sosfilt(KW, x, axis=0)
    e = (k**2).sum(1)[: len(k) // 480 * 480].reshape(-1, 480).mean(1)
    return 10 * np.log10(gaussian_filter1d(e, w * 100) + 1e-16)


L = short(mix, 1.6)
SPL = L - 20 * np.log10(2e-5) - 3
ref = np.percentile(L, 85)
g = -RATIO * (L - ref)
g = np.minimum(g, 20)
g = np.interp(np.arange(N), np.arange(len(g)) * 480, gaussian_filter1d(g, 60))
out = mix * 10 ** (g / 20)[:, None]
fd = np.clip(tt / 1.2, 0, 1) * np.clip((N / SR - tt) / 1.6, 0, 1)
out *= (fd * fd * (3 - 2 * fd))[:, None]
x = np.fft.rfft(out, axis=0)
f = np.fft.rfftfreq(N, 1 / SR)
out = np.fft.irfft(x * (1 / np.sqrt(1 + (28 / np.maximum(f, 0.1)) ** 8))[:, None], N, axis=0)


def lufs(x):
    k = sosfilt(KW, x, axis=0)
    B = int(0.4 * SR)
    H = B // 4
    q = np.array([(k[i : i + B] ** 2).mean(0).sum() for i in range(0, len(k) - B, H)])
    l = -0.691 + 10 * np.log10(q + 1e-12)
    a = l > -70
    a &= l > -0.691 + 10 * np.log10(q[a].mean()) - 10
    return -0.691 + 10 * np.log10(q[a].mean()), l


I0, _ = lufs(out)
out *= 10 ** ((-19 - I0) / 20)
pk = np.abs(out).max()
env = np.abs(out).max(1)
th = 0.82
gr = np.minimum(1, th / np.maximum(env, 1e-9))
from_ = np.minimum.reduceat(gr, np.arange(0, N, 48))
from scipy.ndimage import minimum_filter1d

q = gaussian_filter1d(minimum_filter1d(from_, 31), 8)
out *= np.interp(np.arange(N), np.arange(len(q)) * 48 + 24, q)[:, None]
out = np.clip(out, -0.89, 0.89)
I1, LL = lufs(out)
o = sys.argv[1] if len(sys.argv) > 1 else 'out/sound/mix.wav'
subprocess.run(
    ['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-c:a', 'pcm_s24le', o],
    input=out.astype('<f4').tobytes(),
)
if os.environ.get('STEM'):
    for n, y in st.items():
        v = y * (10 ** (g / 20) * 10 ** ((-19 - I0) / 20))[:, None]
        subprocess.run(
            [
                'ffmpeg',
                '-y',
                '-v',
                'error',
                '-f',
                'f32le',
                '-ar',
                str(SR),
                '-ac',
                '2',
                '-i',
                '-',
                '-c:a',
                'pcm_s16le',
                f'out/sound/stem_{n}.wav',
            ],
            input=np.clip(v, -1, 1).astype('<f4').tobytes(),
        )
np.savez(
    'out/sound/stems.npz',
    SPL=SPL,
    LL=LL,
    **{n: short(y.astype(float), 0.3) - 20 * np.log10(2e-5) - 3 for n, y in st.items()},
)
say('overall %.1f LUFS peak before %.2f reduction %.1f dB' % (I1, pk, 20 * np.log10(gr.min())))

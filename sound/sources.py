"""Cut real recordings into individual sounds: a drum beat, a footstep, a bell ring, a sentence. All field recordings, nothing synthesised."""

import numpy as np
import subprocess
import os
from scipy.signal import butter, sosfilt, find_peaks, resample_poly
from fractions import Fraction

SR = 48000
D = ('out/sound/raw/', 'out/sound/raw/', 'out/sound/raw/', 'out/sound/raw/')
_c = {}


def rd(i):
    if i not in _c:
        q = subprocess.run(
            [
                'ffmpeg',
                '-v',
                'error',
                '-i',
                next(f'{d}{i}.mp3' for d in D if os.path.exists(f'{d}{i}.mp3')),
                '-ac',
                '2',
                '-ar',
                str(SR),
                '-f',
                'f32le',
                '-',
            ],
            capture_output=True,
        ).stdout
        _c[i] = np.frombuffer(q, np.float32).reshape(-1, 2).astype(float)
    return _c[i]


def bp(x, a=None, b=None, o=2):
    if a:
        x = sosfilt(butter(o, a, 'highpass', fs=SR, output='sos'), x, axis=0)
    if b:
        x = sosfilt(butter(o, b, 'lowpass', fs=SR, output='sos'), x, axis=0)
    return x


def speed(x, k):
    """Slow down or speed up: equivalent to scaling the same object up or down (twice the drumhead, an octave lower, twice the decay)"""
    f = Fraction(float(k)).limit_denominator(200)
    return resample_poly(x, f.denominator, f.numerator)


def fade(x, a=0.004, b=0.05):
    x = x.copy()
    n = int(a * SR)
    m = int(b * SR)
    x[:n] *= np.linspace(0, 1, n)
    x[-m:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, m))
    return x


def lvl(x):
    """RMS of the loud part"""
    h = 480
    e = np.add.reduceat(x**2, np.arange(0, len(x), h)) / h
    return np.sqrt(e[e > e.max() * 0.05].mean() + 1e-20)


def unit(x):
    return x / lvl(x)


def env(x, h=240):
    return 20 * np.log10(np.sqrt(np.add.reduceat(x**2, np.arange(0, len(x), h)) / h) + 1e-7)


def drums():
    """Each drum has its own set of hits: a real large Chinese drum (centre and rim, hard and soft), the other a real southern lion dance drum"""

    def one(i):
        x = rd(i).mean(1)
        L = env(x)
        a = max(int(np.argmax(L > L.max() - 25)) * 240 - 300, 0)
        x = x[a:]
        L = env(x)
        q = np.flatnonzero(L > L.max() - 55)
        return fade(x[: (q[-1] + 1) * 240], 0.0008, 0.12)

    dg = [one(i) for i in ('856549', '856550', '856549', '856551')]
    ln = [one(i) for i in ('878073', '878072', '878071', '878073')]
    return dg, ln


def cut(i, a=0, b=1e9, hp=None, lp=None, pre=0.012, mx=0.6, gap=0.18, up=9.0, snr=12.0):
    """Slice into single hits by onset"""
    x = rd(i)[int(a * SR) : int(min(b, 1e6) * SR)]
    x = x[:, int((x[:, 1] ** 2).sum() > (x[:, 0] ** 2).sum())]
    x = bp(x, hp, lp)
    L = env(x)
    fl = np.percentile(L, 20)
    d = np.r_[0, np.maximum(L[2:] - L[:-2], 0), 0]
    p, _ = find_peaks(d, height=up, distance=max(int(gap * 200), 1))
    o = []
    for k, q in enumerate(p):
        e = min(p[k + 1] if k + 1 < len(p) else len(L), q + int(mx * 200))
        s = x[max(q * 240 - int(pre * SR), 0) : e * 240]
        if len(s) > SR * 0.08 and L[q : q + 10].max() - fl > snr:
            o.append(fade(s, 0.003, 0.04))
    return o


BAD = (
    'music',
    'singing',
    'instrument',
    'horn',
    'siren',
    'vehicle',
    'car_',
    'engine',
    'motor',
    'truck',
    'bus',
    'radio',
    'train',
    'traffic',
    'telephone',
    'beep',
    'alarm',
    'aircraft',
    'guitar',
    'accordion',
    'trombone',
    'trumpet',
    'synth',
    'keyboard',
    'piano',
    'plucked',
    'television',
)


def modern(i, a, b, th=0.2):
    """Whether this stretch has music, horns or vehicles: check the labels the system sound classifier in sound/labels assigned to every 3 s"""
    for l in open(f'sound/labels/{i}.txt'):
        w = l.split()
        t = float(w[0])
        if t < b and t + 3 > a and any(float(q.rsplit(':', 1)[1]) > th and any(z in q for z in BAD) for q in w[1:]):
            return True
    return False


def talk(i, a, b, lo=0.6, hi=3.6, snr=9.0):
    """Split a voice recording into sentences at pauses; drop those too short or too muddy"""
    x = rd(i)[int(a * SR) : int(b * SR)]
    x = x[:, int((x[:, 1] ** 2).sum() > (x[:, 0] ** 2).sum())]
    x = bp(x, 140)
    L = env(bp(x, 250, 4000))
    L = np.convolve(L, np.ones(8) / 8, 'same')
    fl = np.percentile(L, 25)
    on = L > fl + 6
    o = []
    k = 0
    n = len(on)
    while k < n:
        if not on[k]:
            k += 1
            continue
        e = k
        while e < n and on[e : e + 50].any():
            e += 1
        if (
            lo < (e - k) * 240 / SR
            and L[k:e].max() - fl > snr
            and not modern(i, a + k * 240 / SR, a + min(e * 240 / SR, k * 240 / SR + hi))
        ):
            s = x[max(k * 240 - 1500, 0) : min(e * 240 + 3000, k * 240 + int(hi * SR))]
            o.append(fade(s, 0.04, 0.12))
        k = e + 1
    return o


def pitch(x):
    """Speaker's voice pitch (median, Hz): men are mostly 90–160, women and children above 180"""
    y = resample_poly(bp(x, 70, 900), 1, 6)
    fs = 8000
    o = []
    for k in range(0, len(y) - 640, 240):
        w = y[k : k + 640] * np.hanning(640)
        a = np.fft.irfft(np.abs(np.fft.rfft(w, 2048)) ** 2)[:200]
        if a[0] <= 0:
            continue
        r = a / np.maximum(1 - np.arange(200) / 640, 0.3)
        j = int(np.argmax(r[fs // 380 : fs // 75])) + fs // 380
        c = [k for k in range(2 * j - 3, min(2 * j + 4, fs // 75)) if r[k] > 0.97 * r[j]]
        j = max(c, key=lambda k: r[k]) if c else j
        if a[j] > 0.45 * a[0]:
            o.append((fs / j, a[0]))
    if len(o) < 8:
        return 0.0
    o = np.array(o)
    return float(np.median(o[o[:, 1] > np.percentile(o[:, 1], 40), 0]))


def chat(i, a=0, b=1e6, lo=5.0, hi=22.0, gap=1.3, snr=8.0, hp=110, lp=None, free=False):
    """A continuous stretch of speech (pauses no longer than gap seconds), not split into sentences; duck the recording noise floor a little in the pauses. Returns [(sound, pitch, start second)]"""
    x = rd(i)[int(a * SR) : int(min(b, 1e5) * SR)]
    x = x[:, int((x[:, 1] ** 2).sum() > (x[:, 0] ** 2).sum())]
    x = bp(x, hp, lp)
    L = env(bp(x, 250, 4000))
    L = np.convolve(L, np.ones(12) / 12, 'same')
    n = len(L)
    q = np.array([np.percentile(L[max(0, k - 1600) : k + 1600], 12) for k in range(0, n, 200)])
    fl = np.interp(np.arange(n), np.arange(len(q)) * 200, q)
    on = L > fl + snr
    o = []
    k = 0
    G = int(gap * 200)
    while k < n:
        if not on[k]:
            k += 1
            continue
        e = k
        while (
            e < n
            and e - k < hi * 200
            and on[e : e + G].any()
            and not (not free and e % 100 == 0 and modern(i, a + e / 200, a + e / 200 + 0.5))
        ):
            e += 1
        if (e - k) / 200 >= lo and (free or not modern(i, a + k / 200, a + k / 200 + 1)):
            u, v = max(k * 240 - 12000, 0), min(e * 240 + 9600, len(x))
            s = x[u:v]
            ex = np.clip((L[u // 240 : v // 240 + 1] - fl[u // 240 : v // 240 + 1] - 2) / 8, 0, 1)
            ex = np.convolve(np.r_[np.repeat(ex[0], 10), ex, np.repeat(ex[-1], 10)], np.ones(21) / 21, 'valid')
            s = s * 10 ** (-9 * (1 - np.interp(np.arange(len(s)) / 240, np.arange(len(ex)), ex)) / 20)
            o.append((fade(s, 0.25, 0.35), pitch(s), a + k / 200))
        k = e + 1
    return o


if __name__ == '__main__':
    a, b = drums()
    print('drum', [round(len(x) / SR, 2) for x in a + b])
    print(
        'footsteps',
        {
            i: len(cut(i, hp=60))
            for i in ('637558', '352870', '353799', '529692', '264469')
            if any(os.path.exists(d + i + '.mp3') for d in D)
        },
    )
    print('bells', len(cut('480013', hp=250, mx=1.0, gap=0.12)), len(cut('517468', 0, 40, hp=250, mx=1.0, gap=0.12)))
    for i, p, q in (
        ('553170', 0, 60),
        ('553167', 15, 60),
        ('580639', 0, 165),
        ('819223', 0, 120),
        ('173121', 0, 90),
        ('779851', 0, 48),
        ('173153', 15, 150),
    ):
        o = talk(i, p, q)
        print(
            'speech',
            i,
            len(o),
            'phrases, %.0f s in total' % (sum(map(len, o)) / SR),
            [round(len(x) / SR, 1) for x in o][:14],
        )
    for i in ('434339', '321889'):
        print('hammer', i, len(cut(i, hp=200, mx=1.2, gap=0.25)))

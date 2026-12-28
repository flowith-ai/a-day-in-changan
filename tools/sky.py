"""Real sky photo → sky for post. Removes the sun disc and records its azimuth and elevation. Usage: python tools/sky.py in.hdr out.npz"""

import sys
import subprocess
import numpy as np

np.seterr(all='ignore')
W = np.array([0.2126, 0.7152, 0.0722], 'f4')


def load(p):
    q = (
        subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', p],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .split(',')
    )
    w, h = int(q[0]), int(q[1])
    b = subprocess.run(
        ['ffmpeg', '-v', 'error', '-i', p, '-f', 'rawvideo', '-pix_fmt', 'gbrpf32le', '-'], capture_output=True
    ).stdout
    a = np.frombuffer(b, '<f4').reshape(3, h, w)
    return np.stack([a[2], a[0], a[1]], -1)  # top = zenith


def prep(p):
    a = load(p)
    while a.shape[0] > 1100:
        a = 0.25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])
    h, w, _ = a.shape
    Y = a @ W
    up = Y[: h // 2]
    j, i = np.unravel_index(up.argmax(), up.shape)
    el = 90 - (j + 0.5) / h * 180
    phi = ((i + 0.5) / w - 0.5) * 2 * np.pi
    d = (-np.cos(phi), np.sin(phi))
    az = np.degrees(np.arctan2(d[0], d[1])) % 360
    e = np.radians(90 - (np.arange(h) + 0.5) / h * 180)[:, None]
    dom = np.cos(e) * (np.pi / h) * (2 * np.pi / w)
    m = np.maximum(np.sin(e), 0) * dom
    cap = float(np.percentile(up, 99.3))
    c = a * np.minimum(1, cap / np.maximum(Y, 1e-6))[..., None]
    E = np.array([(c[..., k] * m).sum() for k in range(3)])
    T = np.array([(a[..., k] * m).sum() for k in range(3)])
    return dict(
        sky=(c / (E @ W) * np.pi).astype('f4'),
        az=az,
        el=el,
        E=E / (E @ W),
        sunE=(T - E) / (E @ W),
        k=np.pi / (E @ W),
        cap=cap,
    )  # normalise: horizontal illuminance from the sky = π


if __name__ == '__main__':
    d = prep(sys.argv[1])
    np.savez(sys.argv[2], **d)
    print(
        sys.argv[1].split('/')[-1],
        'sun azimuth %.0f elevation %.1f' % (d['az'], d['el']),
        'sky colour',
        d['E'].round(2),
        'sun to sky ratio in the photograph',
        d['sunE'].round(2),
    )

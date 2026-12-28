"""One-take camera route, version 2: only one right turn and one left turn, no more than ten degrees per second, no swinging side to side, no bobbing up and down.
Camera positions for seconds 0–21 and 46–78 are kept from version 1 (city/route_v1.npz; the crowd was laid out against it). City coordinates, metres and seconds.
Usage: .venv/bin/python scene/route.py   writes city/route24.npz (24 fps, for the crowd) and city/route.npz (30 fps, for the film)
"""

import numpy as np
import os
from scipy.interpolate import CubicSpline as CS, PchipInterpolator as PC
from scipy.ndimage import gaussian_filter1d as g1

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HX, HY = -3024.3, 4794.6
T = 138.6
O = np.load(R + '/city/route_v1.npz')
OP, OU = O['p'], O['u']
oy = np.degrees(np.unwrap(np.arctan2(OU[:, 0], OU[:, 1])))
oe = np.degrees(np.arcsin(OU[:, 2]))
old = lambda a, b, s=1.0: [(t, *OP[int(t * 24)]) for t in np.arange(a, b + 0.01, s)]
M = lambda t, x, y, z: (t, HX + x, HY + y, z)
# positions: the right turn is an arc of about 600 m radius with the heading following it; the left turn in the street is walked around the corner; finally climb in place, then pull back
POS = (
    old(0, 21)
    + [
        (23.5, 4, 5660, 84),
        (26, -12, 5395, 74),
        (28.5, -75, 5170, 72),
        (31, -215, 4985, 76),
        (33.5, -420, 4868, 86),
        (36, -672, 4812, 99),
        (38, -893, 4797, 109),
        (40, -1141, 4793, 113),
        (42, -1420, 4794, 111),
        (44, -1711, 4796, 98),
    ]
    + old(46, 76)
    + [
        M(78, 17.6, 0.35, 1.86),
        M(80, 11.6, 0.15, 1.82),
        M(82, 7.0, -0.75, 1.78),
        M(84, 3.6, -2.5, 1.75),
        M(86, 1.15, -4.9, 1.73),
        M(88, -0.45, -7.7, 1.72),
        M(90, -1.4, -10.7, 1.71),
        M(92, -1.78, -13.8, 1.71),
        M(94, -1.85, -17.0, 1.74),
        M(96, -1.75, -20.4, 1.9),
        M(98, -1.6, -24.2, 2.5),
        M(100, -1.4, -28.6, 4.1),
        M(102, -1.6, -33.6, 7.6),
        M(104, -2.2, -38.5, 14),
        M(106, -3.0, -42, 25),
        M(108, -3.6, -42, 44),
        M(110, -3, -37, 74),
        M(112, -1, -20, 116),
    ]
)
q = lambda t, o: (t, *OP[int(o * 24)])
POS += [(t, *OP[int((t + 9.5) * 24)]) for t in np.arange(114.5, 133.1, 1.0)] + [
    (135, *(OP[-1] + [60, 58, 6])),
    (138.6, *(OP[-1] + [105, 100, 10])),
]
# orientation: one curve each for azimuth and pitch
YAW = [(t, oy[int(t * 24)]) for t in range(0, 22)] + [
    (23, 180.0),
    (24.6, 180.4),
    (27, 187),
    (30, 208),
    (33, 233),
    (36, 254),
    (38.6, 265.5),
    (41, 268.6),
    (44, 269.4),
    (48, 269.8),
    (60, 269.9),
    (72, 269.9),
    (77, 269.5),
    (79.2, 266.5),
    (82, 250),
    (85, 226),
    (88, 203),
    (91, 183.5),
    (93.6, 172.5),
    (96, 169),
    (99, 169.5),
    (103, 172),
    (107, 174.5),
    (112, 177.5),
    (116, 184),
    (120, 193.2),
    (124, 201),
    (128, 205.6),
    (133, 207.7),
    (138.6, 208.3),
]
PIT = [(t, oe[int(t * 24)]) for t in range(0, 22)] + [
    (24, -3.4),
    (28, -4.2),
    (34, -4.6),
    (40, -4.6),
    (46, -4.3),
    (49, -3.4),
    (53, -1.4),
    (56, -0.2),
    (60, 0),
    (68, 0.3),
    (74, 1.2),
    (78, 2.6),
    (83, 3.0),
    (88, 1.8),
    (93, 0.6),
    (98, 1.2),
    (102, 2.2),
    (106, 1.0),
    (110, -2.6),
    (114, -7.0),
    (118, -10.3),
    (122, -11.9),
    (127, -11.0),
    (132, -9.6),
    (138.6, -9.0),
]
SUN = [
    (0, 94, 10),
    (9, 95.5, 11.5),
    (18.7, 102, 17),
    (27.2, 122, 30),
    (33.2, 150, 43),
    (39.2, 186, 50),
    (45.2, 222, 44),
    (51.2, 242, 36),
    (55.2, 246, 34),
    (104.5, 246, 34),
    (114.6, 252, 26),
    (121.8, 261, 14.5),
    (127.5, 265, 10),
    (138.6, 266, 9),
]
FOCAL = [(0, 24), (53.2, 24), (59.2, 28), (100, 28), (109, 24), (138.6, 24)]


def path(fps):
    n = int(T * fps) + 1
    t = np.arange(n) / fps
    k = 240
    tt = np.arange(int(T * k) + 1) / k
    sm = lambda y, s: g1(np.pad(y, int(6 * k), mode='reflect', reflect_type='odd'), s * k)[int(6 * k) : -int(6 * k)]
    A = np.array(POS, float)
    A[:, 3] = np.log(A[:, 3])
    f = PC(A[:, 0], A[:, 1:])
    X = np.stack([sm(c, 0.75) for c in f(tt).T], 1)
    X[:, 2] = np.exp(X[:, 2])
    c = lambda K, s, j=1: sm(PC([a[0] for a in K], [a[j] for a in K])(tt), s)
    y, e = np.radians(c(YAW, 1.25)), np.radians(c(PIT, 1.4))
    U = np.stack([np.sin(y) * np.cos(e), np.cos(y) * np.cos(e), np.sin(e)], 1)
    at = lambda v: np.stack([np.interp(t, tt, q) for q in v.T], 1) if v.ndim == 2 else np.interp(t, tt, v)
    u = at(U)
    return dict(
        p=at(X),
        u=u / np.linalg.norm(u, axis=1, keepdims=True),
        az=at(c(SUN, 0.9)),
        el=at(c(SUN, 0.9, 2)),
        lens=at(c(FOCAL, 0.9)),
        nm=np.array([''] * n),
    )


if __name__ == '__main__':
    a, b = path(24), path(30)
    np.savez(R + '/city/route24.npz', **a)
    np.savez(R + '/city/route.npz', **b)
    print(len(a['p']), len(b['p']))

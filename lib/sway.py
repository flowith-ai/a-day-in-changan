"""Shop banners swaying in the wind: how far a point on the cloth (u m from the left edge, v m from the top rod) moves at second t. Rendering and the web lettering overlay share this, so the text follows the cloth.
A 1.7 m cloth fixed at the top swings once in about 2.1 s (T=2π√(2L/3g)), the wind gusts and lulls, and the three tails in the lower half swing separately.
"""

import numpy as np

L = 1.7
CUT = 0.71
T0 = 2 * np.pi * np.sqrt(2 * L / 3 / 9.8)
TAU = 2 * np.pi


def gust(t):
    return np.clip(0.55 + 0.28 * np.sin(TAU * t / 6.3 + 0.4) + 0.17 * np.sin(TAU * t / 3.7 + 2.1), 0, 1)


def off(u, v, t):
    """Returns displacement (…,3) in local coordinates: x is front-back of the cloth, y left-right, z up-down"""
    s = np.clip(v / L, 0, 1)
    g = gust(t)
    k = np.clip(v - CUT, 0, None)
    i = (u > 0.184).astype(float) + (u > 0.378)
    q = 0.85 * g**0.6
    x = (
        s**1.25 * (0.055 * q * np.sin(TAU * t / T0) + 0.045 * (g - 0.55))
        + s * 0.016 * q * np.sin(TAU * (t / 0.95 - v / 0.9) + u * 4)
        + k * (0.040 * q * np.sin(TAU * t / 1.35 + i * 2.0) + 0.012 * np.sin(TAU * t / 0.62 + i * 1.3 - k * 4))
    )
    y = s**1.6 * 0.014 * q * np.sin(TAU * t / 2.9 + 0.8) + k * 0.010 * q * np.sin(TAU * t / 1.7 + i * 1.7)
    return np.stack([x, y, np.where(v > 0, 0.5 * x * x / np.maximum(v, 0.2), 0)], -1)

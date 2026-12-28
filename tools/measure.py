"""Measure light with real photos as the ruler: .venv/bin/python tools/measure.py images...
Prints brightness percentiles (sRGB 0-255), linear light/dark ratio (stops), median saturation and warmth (R/B) for each. Measure renders with the same ruler.
"""

import sys
import os
import numpy as np

np.seterr(all="ignore")  # numpy matmul on this machine reports spurious divide-by-zero; the results are correct
from PIL import Image

print(f"{'image':42}  p1  p5 p25 p50 p75 p95 p99 | p95/p5 stops | median saturation p90 | R/B")
for f in sys.argv[1:]:
    a = np.asarray(Image.open(f).convert('RGB').resize((480, 320)), float) / 255
    Y = a @ [0.2126, 0.7152, 0.0722]
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    L = lin @ [0.2126, 0.7152, 0.0722]
    q = np.percentile(Y, [1, 5, 25, 50, 75, 95, 99]) * 255
    s = (a.max(2) - a.min(2)) / np.maximum(a.max(2), 1e-3)
    print(
        f"{os.path.basename(f)[:42]:42} "
        + ' '.join(f'{x:3.0f}' for x in q)
        + f" |  {np.log2(np.percentile(L,95)/max(np.percentile(L,5),1e-4)):4.1f}    | {np.median(s):.2f} {np.percentile(s,90):.2f}    | {np.median(lin[...,0])/np.median(lin[...,2]):.2f}"
    )

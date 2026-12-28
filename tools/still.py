"""Develop single frames from scene/film.py, with the light and exposure the film has at that moment.
Usage: .venv/bin/python tools/still.py tag frame[,frame] [key=value ...]   saves out/tag_frame.jpg; see KEY in day.py for the keys"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day as D
import grade as G

if __name__ == '__main__':
    tag, frames = sys.argv[1:3]
    o, cam = G.opts(sys.argv[3:])
    over = {**{k: v for k, v in o.items() if any(a.startswith(k + '=') for a in sys.argv[3:])}, **cam}
    exposure = G.adapt(np.load(G.R + '/city/exposure.npz')['arr_1'], {**G.LOOK, 'fps': 30.0, 'step': 1.0})
    for f in map(int, frames.split(',')):
        out = f'{G.R}/out/{tag}_{f:05d}.jpg'
        D.g((f, [tag] * 3, over, exposure[f], out))
        print(out)

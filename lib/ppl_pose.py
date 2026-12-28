"""Motion: walk cycle, and the transition from arms-out to the target pose."""

import numpy as np
import math
import ppl_core as C


def sm(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def walk(
    b, ph, step=0.64, sole=0.0, arms=(1.0, 1.0), stoop=4, spread=0.085, yaw=7, speed_lift=1.0, extra=None, pelvis_z=None
):
    """ph: 0..1 is one full gait cycle (0 = left heel strike). Walks in place; forward motion is expressed by wind and the ground moving back."""
    k = b.H / 1.7
    j = C.joints(b)
    SL = step * k
    spec = {}

    def pit(p):  # Foot pitch (positive = heel up, negative = toes up)
        if p < 0.09:
            return -20 * (1 - p / 0.09)
        if p < 0.36:
            return 0.0
        if p < 0.62:
            return 46 * ((p - 0.36) / 0.26) ** 1.6
        q = (p - 0.62) / 0.38
        return (
            46 + 14 * sm(q / 0.2)
            if q < 0.2
            else (60 * (1 - sm((q - 0.2) / 0.55)) if q < 0.75 else -20 * sm((q - 0.75) / 0.25))
        )

    def ankle(s, p):
        v = j['foot_' + s] - j['ball_' + s]
        sg = 1 if s == 'l' else -1
        by = -0.115 * k + 2 * SL * (p - 0.31)
        ball = np.array([sg * spread * k, by, j['ball_' + s][2] + sole])
        F = C.euler(0, 0, yaw * sg)
        a = pit(p)
        if a >= 0:
            return ball + F @ C.rot('x', a) @ v
        hl = np.array([j['foot_' + s][0], j['foot_' + s][1] + 0.045 * k, 0])
        hw = ball + F @ (hl - j['ball_' + s])
        hw[2] = sole
        return hw + F @ C.rot('x', a) @ (j['foot_' + s] - hl)

    for s, o in (('l', 0.0), ('r', 0.5)):
        p = (ph + o) % 1
        sg = 1 if s == 'l' else -1
        if p <= 0.62:
            A = ankle(s, p)
        else:
            q = (p - 0.62) / 0.38
            A0 = ankle(s, 0.62)
            A1 = ankle(s, 0.0) + 0
            A1 = A1.copy()
            e = sm(q) * 0.6 + q * 0.4
            A = A0 * (1 - e) + A1 * e
            A[2] += 0.055 * k * math.sin(math.pi * min(1, q * 1.15)) ** 1.2 * speed_lift if q < 0.87 else 0
        spec['foot_' + s] = dict(
            ball=(0, 0),
            free=(pit(p), 0, yaw * sg),
            at=A,
            yaw=yaw,
            knee=(sg * 0.12, -1, 0),
            heel=max(0, pit(p)) if p < 0.68 else max(0, pit(p) * (1 - (p - 0.68) / 0.1)),
        )
    c = 2 * math.pi * ph
    drop = -0.028 - 0.018 * math.cos(2 * c - 0.3)
    spec['pelvis'] = (
        (-0.020 * math.sin(c)) * -1 * k * 1.0,
        0.0,
        (pelvis_z if pelvis_z is not None else drop * k) + sole,
        stoop * 0.4,
        2.5 * math.sin(c),
        -6 * math.cos(c) * -1,
    )
    spec['spine'] = (stoop, -2.0 * math.sin(c), -11 * math.cos(c))
    spec['neck'] = (-stoop * 0.3, 0, 2 * math.cos(c))
    spec['head'] = (2 - stoop * 0.3, 0, 2 * math.cos(c))
    for s, sg, a in (('l', 1, -math.cos(c)), ('r', -1, math.cos(c))):
        amp = arms[0 if s == 'l' else 1]
        if amp is None:
            continue
        ang = math.radians(4 + 21 * amp * a)
        R = (0.484 - 0.03 * max(0, a) * amp) * k
        spec['hand_' + s] = dict(
            at=(sg * (0.125 + 0.012 * a) * k, -math.sin(ang) * R, -math.cos(ang) * R),
            space='shoulder',
            elbow=(sg * 0.2, 1, -0.2),
            fing=(sg * 0.05, -math.sin(ang + 0.35), -math.cos(ang + 0.35)),
            palm=(-sg, -0.15, 0.1),
            grip='rest',
            seed=int(sg + 2),
        )
    if extra:
        extra(spec, ph)
    return spec


def apose(b, T, x=0.30, y=-0.02):
    """Transition: bring the arms down outside the body first so the hands don't sweep into the hem slits."""
    k = b.H / 1.7
    Z = C.solve(
        b,
        {
            f'hand_{s}': dict(
                at=(sg * x * k, y * k, -0.38 * k),
                space='shoulder',
                elbow=(sg * 0.3, 1, -0.2),
                fing=(sg * 0.5, -0.1, -0.8),
                palm=(-sg * 0.8, -0.1, -0.5),
                grip='rest',
            )
            for s, sg in (('l', 1), ('r', -1))
        },
    )
    q = T.copy()
    for i, n in enumerate(b.bones):
        if any(t in n for t in ('clav', 'arm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky')):
            q.L[i] = Z.L[i]
    return q


def timeline(b, target, rest=14, move=46, settle=40, via=None):
    """Arms out → (intermediate pose) → target, then settle. target can be a Pose or a function f->Pose (keeps moving)."""
    T = C.tpose(b)
    fr = [T] * rest
    key = [T] + (list(via) if via is not None else [apose(b, T)])
    fn = target if callable(target) else (lambda f: target)
    last = fn(0)
    key.append(last)
    n = len(key) - 1
    for f in range(move):
        t = sm((f + 1) / move) * n
        i = min(int(t), n - 1)
        fr.append(C.mix(key[i], key[i + 1], t - i))
    for f in range(settle):
        fr.append(fn(f + 1))
    return fr


def behind(b, T, back=0.42, x=0.24, z=0.12):
    """Hands going behind the back: first swing them out wide behind, then bring them together, so they don't slip into the robe through the slit."""
    k = b.H / 1.7
    Z = C.solve(
        b,
        {
            f'hand_{s}': dict(
                at=(sg * x * k, back * k, z * k),
                space='pelvis',
                elbow=(sg * 1, 0.4, 0.2),
                fing=(-sg * 0.3, 0.6, -0.6),
                palm=(-sg * 0.5, 0.8, 0.2),
                grip='flat',
            )
            for s, sg in (('l', 1), ('r', -1))
        },
    )
    q = T.copy()
    for i, n in enumerate(b.bones):
        if any(t in n for t in ('clav', 'arm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky')):
            q.L[i] = Z.L[i]
    return [apose(b, T, x=0.42, y=0.10), q]

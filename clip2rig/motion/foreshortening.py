"""How much of each bone the picture shows.

A limb that turns towards the camera looks shorter, so one on-screen length per
bone cannot follow it. Here the true length of a bone is constant (rest length
times the body scale of the frame) and each frame shows a factor of it. The true
length comes from the frames where the bone lies in the picture plane: a high
percentile of confident readings, left and right pooled.
"""

import numpy as np

from clip2rig.motion.motion_harden import harden_run

MIN_FACTOR = .08
# A bone may show this much more than its true length (perspective, scale lag).
TOLERANCE = .15
# Share of confident readings shorter than the true length.
LONG_PERCENTILE = 95
MIN_SAMPLES = 8
# How far (in torso lengths) a smoothed joint may sit from the cleaned reading.
STRAY = .05


def mirrored(name):
    for side, other in (("left_", "right_"), ("right_", "left_")):
        if name.startswith(side):
            return other + name.removeprefix(side)
    return None


def true_lengths(sizes, weights, scale, fallback):
    """{bone end: length at scale 1}. sizes, weights: {bone end: (T,)};
    weights are 1 where both joints were read with confidence, lower where one
    was recovered or disputed. fallback: {bone end: length} without readings."""
    lengths = {}
    for end in sizes:
        sides = [end, *([mirrored(end)] if mirrored(end) in sizes else [])]
        values = np.concatenate([sizes[s] / scale for s in sides])
        trust = np.concatenate([weights[s] for s in sides])
        for level in (1., trust[trust > 0].min() if (trust > 0).any() else 1.):
            picked = values[trust >= level]
            if len(picked) >= MIN_SAMPLES:
                break
        lengths[end] = float(np.percentile(picked, LONG_PERCENTILE)) if len(picked) >= MIN_SAMPLES \
            else float(fallback[end])
    return lengths


def smooth_factors(factors, trust, spans, rate, level):
    """factors, trust: (T, K). Each span (a visible run of one shot) is smoothed
    on its own; a bone without trusted readings in it takes its usual factor."""
    out = np.clip(np.nan_to_num(factors, nan=1.), MIN_FACTOR, 1 + TOLERANCE)
    usual = np.array([np.median(out[trust[:, k] > 0, k]) if (trust[:, k] > 0).any() else 1.
                      for k in range(out.shape[1])])
    for begin, end in spans:
        part = out[begin:end].copy()
        weight = trust[begin:end]
        part[:, ~(weight > 0).any(axis=0)] = usual[~(weight > 0).any(axis=0)]
        smoothed, _doubtful = harden_run(part, weight, rate, level)
        out[begin:end] = np.clip(smoothed, MIN_FACTOR, 1 + TOLERANCE)
    return out


def stay_near(parent, joint, target, known, slack, true):
    """Smoothing must not carry a joint away from where the picture shows it.
    Returns (joint, factor): the joint at most `slack` from its trusted target
    and the bone no longer than the true length plus tolerance. All per frame."""
    offset = joint - target
    away = np.linalg.norm(offset, axis=1)
    share = np.where(known & (away > slack), 1 - slack / np.maximum(away, 1e-9), 0.)
    bone = joint - offset * share[:, None] - parent
    length = np.linalg.norm(bone, axis=1)
    factor = np.clip(length / true, MIN_FACTOR, 1 + TOLERANCE)
    return parent + bone * (factor * true / np.maximum(length, 1e-9))[:, None], factor


def bend_of(middle, above, below, torso):
    """How a drawing bends a limb, in torso lengths: the middle joint from the
    middle of its ends, on the screen and along and across the line between them."""
    off = (middle - (above + below) / 2) / torso
    axis = (below - above) / max(float(np.linalg.norm(below - above)), 1e-9)
    return off, np.array([off @ axis, off @ np.array([-axis[1], axis[0]])])


def turned_bend(screen, local, above, below, reach):
    """That bend (torso lengths) on a limb between above and below. It turns with
    the limb; the more the limb is folded (its ends nearer than its bones'
    reach), the less the line between them says, and the more the bend keeps its
    direction on the screen."""
    chord = float(np.linalg.norm(below - above))
    axis = (below - above) / max(chord, 1e-9)
    turns = min(1., chord / max(reach, 1e-9))
    return turns * (axis * local[0] + np.array([-axis[1], axis[0]]) * local[1]) + (1 - turns) * screen

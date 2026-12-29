"""Keep left and right limb labels consistent over time.

Single-frame pose models guess left and right from appearance. A character seen
from behind, upside down or in silhouette makes them swap labels between
neighbouring frames, which turns into a limb snapping across the body. Limbs
move continuously, so a Viterbi pass picks, per limb, the labelling that keeps
every joint closest to where it was a frame earlier.
"""

import numpy as np

ARM, LEG = ("shoulder", "elbow", "front_paw"), ("hip", "knee", "hind_paw")
# The whole limb first (body turned around), then the distal pair alone
# (one arm crossing in front of the other).
GROUPS = (ARM, LEG, ARM[1:], LEG[1:])
# A fitted body template (FAB) keeps each limb whole; re-pairing its forearms
# or shins with the other shoulder or hip only ever draws an X.
WHOLE_LIMBS = (ARM, LEG)
# Swapping costs a tie-breaker per frame: with no evidence the labels follow
# the detector's majority, while one real swap (a cost near 1) always wins
# even when it persists for thousands of frames.
SWAP_PRIOR = 2e-4
INVALID_WEIGHT = .25


def _segments(breaks, count):
    starts = [0, *[i for i in range(1, count) if breaks[i]], count]
    return [(a, b) for a, b in zip(starts, starts[1:]) if b > a]


def _scale(points, valid, names):
    neck, pelvis = names.index("neck"), names.index("pelvis")
    torso = np.linalg.norm(points[:, neck] - points[:, pelvis], axis=1)
    good = valid[:, neck] & valid[:, pelvis] & np.isfinite(torso) & (torso > 4)
    return float(np.median(torso[good])) if good.any() else 60.


def _forward_fill(points, finite):
    """Index of each joint's last finite frame, so a missed detection still
    links the frames on either side of it."""
    count = len(points)
    index = np.where(finite, np.arange(count)[:, None], -1)
    index = np.maximum.accumulate(index, axis=0)
    first = np.argmax(finite, axis=0)
    return np.where(index < 0, first[None, :], index)


def _transitions(points, weight, left, right, scale):
    """cost[t, state, previous] of moving from frame t-1 to frame t, where
    state 1 means the left and right labels are swapped on that frame."""
    order = (left + right, right + left)
    positions = [points[:, columns] for columns in order]
    weights = [weight[:, columns] for columns in order]
    cost = np.zeros((len(points), 2, 2))
    for state in (0, 1):
        for previous in (0, 1):
            distance = np.linalg.norm(positions[state][1:] - positions[previous][:-1], axis=2)
            cost[1:, state, previous] = (distance * weights[state][1:] * weights[previous][:-1]).sum(axis=1)
    return cost / scale


def _agreement(points, valid, second, left, right, scale):
    """Per frame, how far the current labels sit closer to the second reader's
    than the swapped labels would, in torso lengths, from 0 to 1. It is 0 where
    the two readers name the sides differently and where the limbs are too close
    together to tell, so only a clear agreement counts."""
    ours, theirs = points[:, left + right], second[:, left + right]
    crossed = second[:, right + left]
    known = valid[:, left + right] & np.isfinite(theirs).all(axis=2)
    pair = known[:, :len(left)] & known[:, len(left):]
    pair = np.concatenate((pair, pair), axis=1)
    with np.errstate(invalid="ignore"):
        gain = np.linalg.norm(ours - crossed, axis=2) - np.linalg.norm(ours - theirs, axis=2)
    return np.clip(np.where(pair, gain, 0.).sum(axis=1) / scale, 0., 1.)


def _labels(points, valid, left, right, scale, agreed):
    """Return a boolean per frame: True means swap left and right. agreed is
    the extra cost of swapping a frame whose labels both readers support."""
    count = len(points)
    transitions = _transitions(points, np.where(valid, 1., INVALID_WEIGHT), left, right, scale)
    prior = np.column_stack((np.zeros(count), SWAP_PRIOR + agreed))
    cost = prior[0].copy()
    back = np.zeros((count, 2), dtype=np.int8)
    for t in range(1, count):
        options = cost[None, :] + transitions[t]
        back[t] = np.argmin(options, axis=1)
        cost = options[(0, 1), back[t]] + prior[t]
    states = np.zeros(count, dtype=bool)
    state = int(np.argmin(cost))
    for t in range(count - 1, -1, -1):
        states[t] = bool(state)
        state = back[t, state]
    return states


def consistent_sides(points, valid, names, breaks=None, template=None, second=None):
    """points (T, J, 2), valid (T, J). breaks[t] marks frames that start a new
    track, where continuity must not be assumed. template[t] marks readings from
    a fitted body template: those swap whole limbs only. second (T, J, 2) is
    the other pose reader's reading of the same body, NaN where there is none:
    where it names the sides as the kept reading does, relabelling that frame
    costs as much as the movement it would save, so one near-tie at a limb
    crossing cannot relabel a long stretch both readers saw alike. Returns
    relabelled copies and the number of frames changed per group."""
    points, valid = np.array(points, dtype=float), np.array(valid, dtype=bool)
    count = len(points)
    breaks = np.zeros(count, dtype=bool) if breaks is None else np.asarray(breaks, dtype=bool)
    template = np.zeros(count, dtype=bool) if template is None else np.asarray(template, dtype=bool)
    finite = np.isfinite(points).all(axis=2)
    source = _forward_fill(points, finite)
    joints = np.arange(points.shape[1])[None, :]
    filled = np.where(finite[..., None], points, 0.)[source, joints]
    # A carried position is a real earlier observation and keeps its weight.
    carried = (valid & finite)[source, joints]
    scale = _scale(filled, carried, names)
    second = np.full(points.shape, np.nan) if second is None else np.asarray(second, dtype=float)
    changed = {}
    for group in GROUPS:
        left = [names.index(f"left_{part}") for part in group]
        right = [names.index(f"right_{part}") for part in group]
        total = 0
        agreed = _agreement(points, valid, second, left, right, scale)
        for begin, end in _segments(breaks, count):
            if end - begin < 2:
                continue
            swap = _labels(filled[begin:end], carried[begin:end], left, right, scale, agreed[begin:end])
            if group not in WHOLE_LIMBS:
                swap = swap & ~template[begin:end]
            rows = np.flatnonzero(swap) + begin
            if not len(rows):
                continue
            for array in (points, valid, filled, carried):
                array[np.ix_(rows, left + right)] = array[np.ix_(rows, right + left)]
            total += len(rows)
        changed["-".join(group)] = total
    return points, valid, changed

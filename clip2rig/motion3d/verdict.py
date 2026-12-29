"""Where the stage version of a person is not to be taken: there it is likely worse than the film version."""

import numpy as np

from clip2rig.motion3d import check, marks, maths, stage

FAR = stage.RAISED / 2      # cm: a correction this large is another body, not a tidier one
TOUCH = 30.                 # cm between joints of two persons that have to do with each other


def shot(a, b, why, reasons, posed):
    """The verdict of one person's shot [a, b). why: what is wrong with the shot as a whole. reasons:
    [(text, (T,) flags)] what is wrong with single frames. posed (T,)."""
    bad, frames = [], np.zeros(b - a, bool)
    for text, flags in reasons:
        frames |= flags[a:b] & posed[a:b]
        bad += [{"range": run, "why": text} for run in maths.ranges(flags[a:b] & posed[a:b], a)]
    why = list(why)
    if not posed[a:b].any():
        why = ["no pose in this shot"]
    elif frames.sum() > marks.MOST * posed[a:b].sum():
        why.append(f"bad frames are {int(frames.sum())} of {int(posed[a:b].sum())} posed: patching them would be "
                   "making the shot up")
    return {"range": [a, b - 1], "usable": not why, "why": "; ".join(why),
            "badFrames": maths.ranges(frames, a), "bad": sorted(bad, key=lambda entry: entry["range"])}


def _alone(lift, drift, stands, a, b, fps):
    """What is wrong with one person's shot [a, b) by itself."""
    if not np.isfinite(drift[a:b]).any():
        return ["no pose in this shot"]
    here = [s for s in stands if a <= s["range"][0] < b]
    why = []
    if any(s["done"] == stage.UNKNOWN for s in here):
        why.append("a stand on something of unknown height")
    used = sum(s["range"][1] - s["range"][0] + 1 for s in here if s["done"] != stage.UNKNOWN)
    most = float(np.abs(lift[a:b]).max())
    if most > FAR and used < stage.ENOUGH * fps:
        why.append(f"moved up to {most:.0f} cm on {used} standing frames")
    seen = drift[a:b][np.isfinite(drift[a:b])]
    off = float(np.percentile(seen, 95)) if seen.size else 0.
    if off > check.APART:       # as far off as a reading that is taken for somebody else's
        why.append(f"{off:.2f} torso lengths off the film (95th percentile)")
    return why


def _touching(one, two):
    """(T,) frames on which two bodies (T, J, 3) have joints near each other; a frame without a pose has none."""
    return np.array([bool((np.linalg.norm(p[:, None] - q[None], axis=2) < TOUCH).any()) for p, q in zip(one, two)])


def film(reasons, posed, cuts):
    """[{range, usable, why, badFrames, bad}] per shot of one person's film version."""
    return [shot(a, b, [], reasons, posed) for a, b in maths.shots(cuts, len(posed))]


def judge(positions, lifts, drifts, reasons, stands, cuts, fps):
    """{person: [verdict of shot()]} per shot. positions: {person: (T, J, 3) cm of the film version, NaN
    without a pose}. lifts: {person: (T,) cm}. drifts: {person: (T, J) torso lengths the picture moved, NaN
    without a pose}. reasons: {person: [(text, (T,) flags)] of single frames}. stands: {person: stage's record
    of every stand}."""
    count = len(next(iter(lifts.values())))
    found = {who: [] for who in lifts}
    for a, b in maths.shots(cuts, count):
        why = {who: _alone(lifts[who], drifts[who], stands[who], a, b, fps) for who in lifts}
        near = {(x, y): _touching(positions[x][a:b], positions[y][a:b]) for x in lifts for y in lifts if x != y}
        changed = True
        while changed:          # who is told to stay with the film does not move, which may part another
            changed = False
            for (x, y), frames in near.items():
                if x > y or not frames.any():
                    continue
                one, two = (np.zeros(b - a) if why[w] else lifts[w][a:b] for w in (x, y))
                parted = float(np.abs(one - two)[frames].max())
                if parted > FAR:        # the one the correction moved more stays with the film
                    moved, other = (x, y) if np.abs(one[frames]).max() >= np.abs(two[frames]).max() else (y, x)
                    why[moved].append(f"parted {parted:.0f} cm in height from {other}, whom they touch")
                    changed = True
        for who in lifts:
            found[who].append(shot(a, b, why[who], reasons[who], np.isfinite(drifts[who]).any(1)))
    return found

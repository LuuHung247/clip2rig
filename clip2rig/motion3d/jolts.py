"""Jumps of one frame that no body makes.

Under gravity alone the hips leave the line between the frame before and the
frame after by half a centimetre at 30 frames a second, and a hard landing by a
few. More than that is the reading or the fit: a guessed frame is brought back
onto its neighbours, a reading is never moved, and what is left is marked.
"""

import numpy as np

from clip2rig.motion3d import maths

# both as measured between frames a thirtieth of a second apart; other rates are brought to the same
JOLT = 8.       # cm the hips may leave the line between their neighbours (an acceleration)
STEP = 8.       # cm a joint may move more than it did in the film version (a speed)
RATE = 30.
NOBODY = ("needsPose", "absent")


def _span(fps):
    """(frames between those compared, their time over a thirtieth of a second)."""
    k = max(1, int(round(fps / RATE)))
    return k, k * RATE / fps


def _off(root, posed, cuts, k, edges=True):
    """(T, 3) from each posed frame to the middle of the posed frames k before and after it in the shot.
    Beside frames without a pose the two on the one side say where the frame should be, if `edges`: good enough
    to mark a jump by, too weak to move a frame by. Else zero."""
    found = np.zeros_like(root, dtype=float)
    for a, b in maths.shots(cuts, len(root)):
        for t in range(a, b):
            if not posed[t]:
                continue
            has = lambda u: a <= u < b and posed[u]
            if has(t - k) and has(t + k):
                found[t] = (root[t - k] + root[t + k]) / 2 - root[t]
                continue
            for way in (k, -k) if edges else ():
                if has(t + way) and has(t + 2 * way):
                    found[t] = (2 * root[t + way] - root[t + 2 * way] - root[t]) / 2
    return found


def found(root, posed, cuts, fps, edges=True):
    """(T,) frames where the hips jump: further off than JOLT allows, and no less than the frames beside them."""
    k, time = _span(fps)
    size = np.linalg.norm(_off(root, posed, cuts, k, edges), axis=1)
    beside = np.maximum(np.r_[0, size[:-1]], np.r_[size[1:], 0])
    return (size > JOLT * time ** 2) & (size >= beside - 1e-9)


def reconcile(root, kind, cuts, fps):
    """The root with the jumps taken out of the guessed frames. A reading that leaps stays where it was read
    and is not what a guess beside it is brought to: it is left out of their line.

    Above 30 frames a second only what is gross from one frame to the next is moved: bringing guesses to the
    stricter line that marks a jump drags them off the picture. What is left is marked by found()."""
    k, time = _span(fps)
    if fps > RATE:
        k, time = 1, 1.
    root = np.array(root, float)
    posed = ~np.isin(kind, NOBODY)
    posed &= ~((kind == "read") & found(root, posed, cuts, min(fps, RATE), edges=False))
    guessed = posed & (kind != "read")
    for _ in range(20 * int(guessed.sum())):
        off = _off(root, posed, cuts, k, edges=False)
        size = np.where(guessed, np.linalg.norm(off, axis=1), 0.)
        t = int(np.argmax(size))
        if size[t] <= JOLT * time ** 2:
            break
        root[t] += off[t]
    return root


def steps(film, other, posed, fps):
    """(T,) frames on which some joint of `other` (T, J, 3) went faster than in `film` by more than STEP."""
    k, time = _span(fps)
    moved = lambda at: np.linalg.norm(at[k:] - at[:-k], axis=2)
    jumps = (moved(other) - moved(film)).max(1) > STEP * time     # stopping at the floor moves less: no jump
    found = np.zeros(len(posed), bool)
    for t in np.flatnonzero(jumps & posed[k:] & posed[:-k]):
        found[t + 1:t + k + 1] = True
    return found

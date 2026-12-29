"""Whether a 3D reading belongs to the person it was asked for (numpy only).

A reading is projected and held against the job's served joints and against the
masks of every person. Masks are small full-picture grids; lengths are in torso
lengths of the person, so nothing depends on the size in the picture.
"""

import numpy as np

# Share of the joints on the person's own mask under which the reading is not of
# them (mask_pose.OFF_SUBJECT: the right person scores .9 and up, a partner .4).
OWN = .4
# ... or when the other person's mask holds clearly more of it than their own.
OTHER, LEAD = .5, .2
# Median distance to the served joints (fab_reader.DISPUTE_GAP, torso lengths).
APART = .5
# Two persons' readings this close are one body read twice.
SAME_BODY = .25
SHARED = 5
REACH = 2       # grid cells a joint may lie off a mask


def distance(grid, limit=24):
    """Steps from each cell to the nearest set one (8-neighbours, at most `limit`)."""
    grid = np.asarray(grid, bool)
    found = np.where(grid, 0, limit)
    reached = grid.copy()
    for step in range(1, limit):
        wide = np.pad(reached, 1)
        grown = np.logical_or.reduce([wide[1 + a:wide.shape[0] - 1 + a, 1 + b:wide.shape[1] - 1 + b]
                                      for a in (-1, 0, 1) for b in (-1, 0, 1)])
        found[grown & ~reached] = step
        if (grown == reached).all():
            break
        reached = grown
    return found


def cells(points, scale, shape):
    """Grid cells (row, column) of picture points, and which lie in the picture."""
    at = np.floor(np.asarray(points, float) * scale).astype(int)
    inside = (at[:, 0] >= 0) & (at[:, 0] < shape[1]) & (at[:, 1] >= 0) & (at[:, 1] < shape[0])
    return np.clip(at[:, 1], 0, shape[0] - 1), np.clip(at[:, 0], 0, shape[1] - 1), inside


def on_mask(points, mask, scale, reach=REACH):
    """Which points lie on a mask, and which are in the picture at all."""
    rows, columns, inside = cells(points, scale, mask.shape)
    return (distance(mask, reach + 1)[rows, columns] <= reach) & inside, inside


def measure(points, own, others, scale, served, served_ok, torso):
    """{own, other: shares of the joints on the masks, apart: median distance to the served joints}."""
    row = {"own": None, "other": 0., "apart": None}
    if own is not None and own.any():
        mine, inside = on_mask(points, own, scale)
        if inside.sum() >= SHARED:
            row["own"] = float(mine[inside].mean())
            for mask in others:
                if mask is not None and mask.any():
                    row["other"] = max(row["other"], float(on_mask(points, mask, scale)[0][inside].mean()))
    if served_ok.sum() >= SHARED:
        row["apart"] = float(np.median(np.linalg.norm(points[served_ok] - served[served_ok], axis=1)) / torso)
    return row


def doubts(row):
    """Why a measured reading is not to be taken as this person's ([] when it is)."""
    found = []
    if row["own"] is not None:
        if row["own"] < OWN:
            found.append("off its own mask")
        elif row["other"] > OTHER and row["other"] > row["own"] + LEAD:
            found.append("on the other person's mask")
    if row["apart"] is not None and row["apart"] > APART:
        found.append("away from the served joints")
    return found


def same_body(first, second, torso):
    return float(np.median(np.linalg.norm(first - second, axis=1))) / torso < SAME_BODY


def loser(first, second):
    """Of two measured readings of one body, the index of the one that is not
    that person's (by own mask share, then by the served joints), or None."""
    scores = [(row["own"] if row["own"] is not None else 0.) - (row["apart"] or 0.) for row in (first, second)]
    if abs(scores[0] - scores[1]) < 1e-6:
        return None
    return int(scores[1] < scores[0])

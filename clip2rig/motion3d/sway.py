"""How far off a whole body is, moving no harder than a body can.

The picture hardly shows a step along the camera's ray, so its errors look like the body swimming to and fro.
"""

import numpy as np

# cm/s2, one standard deviation: feet push a body sideways by friction, which ends near 1 g (three of these)
PUSH, PUSH_FOR = 330., .1       # seconds one push lasts
WRONG_FOR = .2                  # seconds one error of a reading lasts (docs/motion3d/MEASURED.md)


def calm(told, sigma, known, fps):
    """(T,) the likeliest distances, looking both ways in time, so nothing lags.

    told (T,) cm; sigma (T,) cm it may be wrong, errors lasting WRONG_FOR seconds; known (T,) frames kept as told."""
    told, free = np.asarray(told, float), np.flatnonzero(~np.asarray(known, bool))
    if not len(free) or len(told) < 3:
        return told
    weight = np.broadcast_to(np.asarray(sigma, float), told.shape) ** -2. / max(WRONG_FOR * fps, 1.)
    bend = np.diff(np.eye(len(told)), 2, axis=0) * fps ** 2 / (PUSH * np.sqrt(max(PUSH_FOR * fps, 1.)))
    matrix = (bend.T @ bend)[np.ix_(free, free)] + np.diag(weight[free])
    out = told.copy()
    out[free] -= np.linalg.solve(matrix, (bend.T @ (bend @ told))[free])
    return out

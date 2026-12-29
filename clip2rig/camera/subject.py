"""Which region of a picture's foreground the camera solve measures its distance from (numpy only).

solve3d._reference_depth takes it; the 3D export has to know whom it took."""

import numpy as np

SPAN = .98              # a region spanning this much of the width or height is a border or banner
SMALL, BIG = .01, .6    # of the picture: smaller is not taken, and a larger one is the scene itself


def label(mask):
    """Connected regions (4-neighbours, as scipy.ndimage.label) numbered from 1."""
    mask = np.asarray(mask, bool)
    height, width = mask.shape
    labels = np.zeros(mask.shape, int)
    count = 0
    for start in np.flatnonzero(mask):
        if labels.flat[start]:
            continue
        count += 1
        labels.flat[start], stack = count, [int(start)]
        while stack:
            row, column = divmod(stack.pop(), width)
            for r, c in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)):
                if 0 <= r < height and 0 <= c < width and mask[r, c] and not labels[r, c]:
                    labels[r, c] = count
                    stack.append(r * width + c)
    return labels


def region(labels):
    """Bool mask of the region the solve takes: the largest that is neither a banner nor too small,
    if it is not most of the picture. None when it takes none."""
    best = None
    for index in range(1, int(labels.max()) + 1):
        rows, columns = np.nonzero(labels == index)
        if not len(rows) or np.ptp(rows) + 1 >= SPAN * labels.shape[0] or \
                np.ptp(columns) + 1 >= SPAN * labels.shape[1]:
            continue
        if len(rows) >= SMALL * labels.size and (best is None or len(rows) > best[0]):
            best = len(rows), index
    return labels == best[1] if best and best[0] <= BIG * labels.size else None

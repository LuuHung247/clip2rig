"""Picture preparation, corners and checked Lucas-Kanade flow for tracks.py."""

import cv2
import numpy as np

GRID = (8, 5)              # corners are taken per cell so one object cannot hold them all
PER_CELL = 14
MIN_DISTANCE = 9           # work pixels between corners
CORNER_QUALITY = .01       # relative to the best corner of the cell, keeps dim cells alive
MIN_CONTRAST = 14          # grey range around a corner before CLAHE; less is codec noise that
                           # CLAHE would turn into corners that never move
LK = dict(winSize=(21, 21), criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
LEVELS = 4                 # reaches about 150 work pixels of motion per frame
FB_LIMIT = 1.               # forward-backward disagreement, work pixels
PATCH, MIN_CORRELATION = 15, .7   # flow that keeps a point on different content is rejected


def normalise(image):
    """Grey with local contrast, so dim and hazy footage still has corners."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(grey)


def textured(grey, image):
    """grey where the untouched image has real contrast, for corner detection."""
    plain = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    kernel = np.ones((7, 7), np.uint8)
    return ((cv2.dilate(plain, kernel) - cv2.erode(plain, kernel)) >= MIN_CONTRAST).astype(np.uint8) * 255


def detect_corners(grey, mask, taken):
    """New corners, evenly spread, away from the points already tracked."""
    height, width = grey.shape
    free = mask.copy()
    for x, y in taken:
        cv2.circle(free, (int(x), int(y)), MIN_DISTANCE, 0, -1)
    held = np.zeros(GRID[::-1])
    if len(taken):
        cells = np.minimum((np.asarray(taken) * GRID / (width, height)).astype(int), np.subtract(GRID, 1))
        np.add.at(held, (cells[:, 1], cells[:, 0]), 1)
    found = []
    for row in range(GRID[1]):
        for col in range(GRID[0]):
            x0, x1 = col * width // GRID[0], (col + 1) * width // GRID[0]
            y0, y1 = row * height // GRID[1], (row + 1) * height // GRID[1]
            cell = free[y0:y1, x0:x1]
            if held[row, col] >= PER_CELL or not cell.any():
                continue
            points = cv2.goodFeaturesToTrack(grey[y0:y1, x0:x1], int(PER_CELL - held[row, col]), CORNER_QUALITY,
                                             MIN_DISTANCE, mask=cell, blockSize=5)
            found.extend([] if points is None else points[:, 0] + (x0, y0))
    points = np.array(found, np.float32).reshape(-1, 2)
    if len(points):
        cv2.cornerSubPix(grey, points, (3, 3), (-1, -1), LK["criteria"])
    return points


def correlation(first, second, points, moved):
    """Normalised correlation of the patches around each pair of positions."""
    offsets = np.stack(np.meshgrid(np.arange(PATCH), np.arange(PATCH)), -1).reshape(-1, 2) - PATCH // 2
    patches = []
    for image, centres in ((first, points), (second, moved)):
        where = (centres[:, None] + offsets).astype(np.float32)
        values = cv2.remap(image, where[..., 0], where[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        patches.append(values - values.mean(1, keepdims=True))
    norm = np.sqrt((patches[0] ** 2).sum(1) * (patches[1] ** 2).sum(1))
    return (patches[0] * patches[1]).sum(1) / np.maximum(norm, 1e-6)


def flow(first, second, points, guess, levels=LEVELS):
    """Forward-backward and appearance checked LK. Returns (positions, ok)."""
    if not len(points):
        return points.copy(), np.zeros(0, bool)
    forward, status, _ = cv2.calcOpticalFlowPyrLK(
        first, second, points, guess.copy(), maxLevel=levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    back, status_back, _ = cv2.calcOpticalFlowPyrLK(
        second, first, forward, points.copy(), maxLevel=levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    height, width = second.shape
    inside = np.all((forward >= 1) & (forward <= (width - 2, height - 2)), 1)
    ok = (status[:, 0] == 1) & (status_back[:, 0] == 1) & inside
    ok &= np.linalg.norm(back - points, axis=1) < FB_LIMIT
    ok &= correlation(first, second, points, forward) > MIN_CORRELATION
    return forward, ok

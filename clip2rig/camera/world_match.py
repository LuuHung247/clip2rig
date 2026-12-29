"""Do two pictures show the same place? Local features and a geometric model.

"flat": one 2D pan/zoom/roll maps picture A onto picture B (a drawn background,
a punch-in, the same viewpoint). "view": the same scene from somewhere else (an
epipolar geometry holds, no similarity does). Anything weaker is no relation: a
wrong link is worse than none.
"""

from dataclasses import dataclass

import cv2
import numpy as np

FEATURES = 2000          # per key frame
STRONG = 400             # strongest features used to shortlist frame pairs
CONTRAST = .004          # flat drawn colours and soft footage have faint corners (OpenCV default .04)
RATIO = .8               # Lowe's ratio test
MIN_SHORTLIST = 8        # ratio matches among the strongest to look closer
FLAT_PIXELS, EPIPOLAR_PIXELS = 3., 1.5     # at a 540 px high work picture
FLAT_INLIERS, FLAT_SHARE = 25, .35
# When the aligned pictures agree over much of the frame, the pixels carry the
# proof and a few matches are enough (deep punch-in, repeated shapes).
PROVEN_INLIERS, PROVEN_SHARE, PROVEN_AGREE, PROVEN_CELLS = 12, .15, .8, 18
VIEW_INLIERS, VIEW_SHARE = 30, .3
SPREAD = .06             # inliers' standard deviation along both axes, in image heights
HULL = .04               # ... and their convex hull, as a share of the picture
# Aligned pictures must agree cell by cell; repeated shapes (windows, tiles,
# lettering) give matches but the rest of the picture disagrees.
CELL = 45                # px of the work picture
TEXTURE = 3.             # mean gradient of a cell worth comparing
CELL_AGREES, CELLS_AGREE, MIN_CELLS = .4, .5, 6


@dataclass(frozen=True)
class Features:
    xy: np.ndarray       # (N, 2) work pixels, strongest first
    desc: np.ndarray     # (N, 128) float32


@dataclass(frozen=True)
class Relation:
    kind: str            # "flat" or "view"
    inliers: int
    share: float         # of the ratio-test matches
    a: np.ndarray        # (M, 2) inlier pixels of picture A
    b: np.ndarray
    matrix: np.ndarray | None = None     # flat: 2x3, pixel of A -> pixel of B
    agreement: float = 1.                # flat: share of textured cells that match


def features(grey, mask):
    """SIFT on the usable background (mask 255) of a grey picture."""
    sift = cv2.SIFT_create(FEATURES, contrastThreshold=CONTRAST)
    points, desc = sift.detectAndCompute(grey, mask)
    if desc is None:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
    order = np.argsort([-p.response for p in points])
    return Features(np.float32([points[i].pt for i in order]), desc[order])


def ratio_matches(first, second, most=None):
    """Indices (i, j) of the pairs that pass the ratio test both ways round."""
    da, db = first.desc[:most], second.desc[:most]
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def one_way(x, y):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(x, y, 2) if m.distance < RATIO * n.distance}

    forward, back = one_way(da, db), one_way(db, da)
    return np.array([(i, j) for i, j in forward.items() if back.get(j) == i], int).reshape(-1, 2)


def shortlist_score(first, second):
    """How promising a frame pair is, cheaply."""
    count = len(ratio_matches(first, second, STRONG))
    return count if count >= MIN_SHORTLIST else 0


def spread_out(points, shape):
    height, width = shape
    if len(points) < 3 or (points.std(0) < SPREAD * height).any():
        return False
    return cv2.contourArea(cv2.convexHull(points.astype(np.float32))) >= HULL * height * width


def _gradient(grey):
    soft = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.5)
    return cv2.magnitude(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 4


def agreement(grey_a, grey_b, matrix, mask_a, mask_b):
    """(share of textured cells of B that correlate with warped A, cells compared)."""
    size = (grey_b.shape[1], grey_b.shape[0])
    warped = cv2.warpAffine(grey_a, matrix, size)
    seen = cv2.warpAffine(mask_a, matrix, size, flags=cv2.INTER_NEAREST) & mask_b
    first, second = _gradient(warped), _gradient(grey_b)
    good = total = 0
    for y in range(0, size[1] - CELL + 1, CELL):
        for x in range(0, size[0] - CELL + 1, CELL):
            window = (slice(y, y + CELL), slice(x, x + CELL))
            usable = seen[window] > 0
            if usable.mean() < .7:
                continue
            u, v = first[window][usable], second[window][usable]
            if max(u.mean(), v.mean()) < TEXTURE:
                continue
            total += 1
            u, v = u - u.mean(), v - v.mean()
            good += float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-9)) >= CELL_AGREES
    return (good / total if total else 0.), total


def _flat(a, b, grey_a, grey_b, mask_a, mask_b):
    matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=FLAT_PIXELS,
                                                  maxIters=4000)
    if matrix is None:
        return None
    keep = inliers.ravel() > 0
    count, share = int(keep.sum()), float(keep.mean())
    if count < PROVEN_INLIERS or share < PROVEN_SHARE:
        return None
    agreed, cells = agreement(grey_a, grey_b, matrix, mask_a, mask_b)
    proven = agreed >= PROVEN_AGREE and cells >= PROVEN_CELLS
    usual = (count >= FLAT_INLIERS and share >= FLAT_SHARE and spread_out(a[keep], grey_a.shape)
             and cells >= MIN_CELLS and agreed >= CELLS_AGREE)
    if not (proven or usual):
        return None
    return Relation("flat", count, share, a[keep], b[keep], matrix, agreed)


def _view(a, b, shape):
    try:
        matrix, inliers = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, EPIPOLAR_PIXELS, .999, 5000)
    except cv2.error:        # OpenCV raises instead of failing on degenerate sets
        return None
    if matrix is None or inliers is None:
        return None
    keep = inliers.ravel() > 0
    count, share = int(keep.sum()), float(keep.mean())
    if (count < VIEW_INLIERS or share < VIEW_SHARE or not spread_out(a[keep], shape)
            or not spread_out(b[keep], shape)):
        return None
    return Relation("view", count, share, a[keep], b[keep])


def relate_points(a, b, grey_a, grey_b, mask_a, mask_b):
    """The best-supported Relation of matched pixels a <-> b, or None."""
    if len(a) < PROVEN_INLIERS:
        return None
    return _flat(a, b, grey_a, grey_b, mask_a, mask_b) or _view(a, b, grey_a.shape)


def relate(first, second, grey_a, grey_b, mask_a, mask_b):
    """relate_points on the SIFT features of two pictures of one size."""
    pairs = ratio_matches(first, second)
    return relate_points(first.xy[pairs[:, 0]], second.xy[pairs[:, 1]], grey_a, grey_b, mask_a, mask_b)

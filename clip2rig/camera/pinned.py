"""Graphics that stay on screen for only part of a shot: captions, lower thirds.

overlay.inside_shot() wants a pixel to hold still through most of a shot, so a
caption that leaves after two seconds gets through, and over flat walls its
corners outvote the scenery: the camera then "stands still" while it pans. Here
short stretches are judged by themselves. Between two frames a few apart, points
that did not move at all, huddled in a small part of the picture, while many
others moved on one pan, turn and zoom, are painted on the screen. A locked
camera does not qualify: its still points are spread all over the background.
"""

from pathlib import Path

import cv2
import numpy as np

from .lk import flow
from .tracks import read_frames, work_size

GAP = 8                     # frames between the two pictures of a pair
STEP, MOST_PAIRS = 6, 120   # frames between pairs; long shots are sampled
STILL, MOVED = .2, 2.       # work pixels: not moved at all, plainly moved
CELLS = (16, 9)
STILL_CELLS = .3            # share of the picture graphics can reach; scenery reaches further
PATCH = 7                   # side of the patch a still point has to repeat
SAME_GREY, CONTRAST = 10., 30.  # change of all but a quarter of that patch, and its deviation
SAME_SHARE = 75             # percentile: a thin edge that slid away must not hide in flat wall
MOVED_CELLS = 6             # a single actor is smaller than this
MIN_STILL, MIN_MOVED = 8, 12
AGREE = .6                  # share of the moved points on one motion
CORNERS = 800
RADIUS = 12                 # work pixels masked around a pinned corner
BLOCK = (61, 9)             # work pixels, across and down: gaps closed inside a caption
PAIRS_NEEDED = 3            # chance does not come back at the same place
AROUND_SECONDS = 1.         # a caption slides or wipes in and out before and after it is seen to stand


def _cells(points, size):
    cells = np.minimum((points / size * CELLS).astype(int), np.subtract(CELLS, 1))
    return len(set(map(tuple, cells.tolist())))


def _repeats(first, second, points):
    """Points whose patch has contrast and reads the same in both pictures. On a
    flat wall or along an edge a matcher finds "no movement" in a scrolling
    background; paint on the screen is the same pixels again."""
    offsets = np.arange(PATCH) - PATCH // 2
    columns = np.clip(points[:, 0].round().astype(int)[:, None] + offsets, 0, first.shape[1] - 1)
    rows = np.clip(points[:, 1].round().astype(int)[:, None] + offsets, 0, first.shape[0] - 1)
    a = first[rows[:, :, None], columns[:, None, :]].astype(np.float32)
    b = second[rows[:, :, None], columns[:, None, :]].astype(np.float32)
    return (np.percentile(np.abs(a - b), SAME_SHARE, axis=(1, 2)) <= SAME_GREY) & (a.std(axis=(1, 2)) >= CONTRAST)


def _corners(grey):
    """The strong corners, then those of the rest of the picture: lettering is
    far sharper than a wall, and one threshold would leave the wall no points."""
    found = cv2.goodFeaturesToTrack(grey, CORNERS, .01, 7)
    if found is None:
        return None
    rest = np.full(grey.shape, 255, np.uint8)
    for x, y in found[:, 0]:
        cv2.circle(rest, (int(x), int(y)), RADIUS, 0, -1)
    more = cv2.goodFeaturesToTrack(grey, CORNERS, .01, 7, mask=rest)
    return found if more is None else np.concatenate([found, more])


def _held(first, second):
    """(points that did not move at all, those of them proven to be pinned to the
    screen). The second is empty when the pair cannot tell paint from scenery."""
    found = _corners(first)
    none = np.zeros((0, 2), np.float32)
    if found is None:
        return none, none
    points = found[:, 0]
    # Stillness is asked at full resolution only: on a coarse level the moving
    # scenery around a letter would drag the answer with it.
    held, held_ok = flow(first, second, points, points.copy(), 0)
    pinned = held_ok & (np.linalg.norm(held - points, axis=1) < STILL) & _repeats(first, second, points)
    moved, ok = flow(first, second, points, points.copy())
    still, away = points[pinned], ok & ~pinned & (np.linalg.norm(moved - points, axis=1) > MOVED)
    size = first.shape[1], first.shape[0]
    if len(still) < MIN_STILL or away.sum() < MIN_MOVED or _cells(still, size) > STILL_CELLS * np.prod(CELLS):
        return still, none
    _model, inliers = cv2.estimateAffinePartial2D(points[away], moved[away], ransacReprojThreshold=2.)
    if inliers is None:
        return still, none
    agreeing = points[away][inliers.ravel() > 0]
    if len(agreeing) < max(MIN_MOVED, AGREE * away.sum()) or _cells(agreeing, size) < MOVED_CELLS:
        return still, none
    return still, still


def pinned_points(first, second):
    """Points of `first` that are pinned to the screen, or none."""
    return _held(first, second)[1]


def _blocks(proven, likely):
    """[(x, y, width, height)]: letters and words joined into the boxes they are
    printed in. A box needs a proven part; the likely ones only complete it."""
    joined = cv2.morphologyEx((proven | likely).astype(np.uint8), cv2.MORPH_CLOSE, np.ones(BLOCK[::-1], np.uint8))
    count, labels, stats, _centres = cv2.connectedComponentsWithStats(joined)
    return [tuple(int(v) for v in stats[name][:4]) for name in sorted(set(np.unique(labels[proven]).tolist()) - {0})]


def _disks(points, shape):
    disks = np.zeros(shape, np.uint8)
    for x, y in points:
        cv2.circle(disks, (int(x), int(y)), RADIUS, 1, -1)
    return disks


def pinned_boxes(pairs, shape):
    """[(x, y, width, height, pairs that show it)] of what is pinned in at least
    PAIRS_NEEDED of the (first, second) grey pictures. A neighbour of such a place
    is part of the same caption when it was pinned once and held still PAIRS_NEEDED
    times: over plain walls few pairs can prove anything, and half a caption would
    be left."""
    proofs, stills, held = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16), []
    for first, second in pairs:
        still, pinned = _held(first, second)
        held.append(still)
        stills += _disks(still, shape)
        proofs += _disks(pinned, shape)
    proven = proofs >= PAIRS_NEEDED
    if not proven.any():
        return []
    found = []
    for x, y, width, height in _blocks(proven, (proofs > 0) & (stills >= PAIRS_NEEDED)):
        inside = [((p >= (x, y)) & (p < (x + width, y + height))).all(axis=1).sum() for p in held]
        found.append((x, y, width, height, [k for k, n in enumerate(inside) if n >= MIN_STILL]))
    return found


def pinned_mask(pairs, shape):
    """bool mask of all pinned_boxes(), or None."""
    mask = np.zeros(shape, bool)
    for x, y, width, height, _pairs in pinned_boxes(pairs, shape):
        mask[y:y + height, x:x + width] = True
    return mask if mask.any() else None


def _showings(pairs, starts, margin):
    """[(first frame, frame after the last)] of each time a caption shows, given
    the pairs that show it. Two captions often take turns at one place."""
    spans = []
    for first, stop in ((starts[k] - margin, starts[k] + GAP + margin) for k in pairs):
        if spans and first <= spans[-1][1]:
            spans[-1] = spans[-1][0], stop
        else:
            spans.append((first, stop))
    return spans


def find_pinned(video, info, start, end):
    """[(first frame, frame after the last, (x, y, width, height))] at work size:
    what is pinned in the frames [start, end), and when it can be there. A
    caption hides the scenery under it only while it shows."""
    size = work_size(info)
    starts = range(start, end - GAP, STEP)
    if len(starts) > MOST_PAIRS:
        starts = [int(k) for k in np.linspace(start, end - GAP - 1, MOST_PAIRS).round()]
    wanted = sorted({k for s in starts for k in (s, s + GAP)})
    if not wanted:
        return []
    greys = {index: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for index, image
             in read_frames(Path(video), info, [(n, n + 1) for n in wanted], size)}
    starts = [s for s in starts if s + GAP in greys]
    gap = max(b - a for a, b in zip(starts, starts[1:])) if len(starts) > 1 else STEP
    margin = int(round(AROUND_SECONDS * info["fps"])) + gap
    return [(max(start, first), min(end, stop), (x, y, width, height))
            for x, y, width, height, pairs in pinned_boxes([(greys[s], greys[s + GAP]) for s in starts], size[::-1])
            for first, stop in _showings(pairs, starts, margin) or [(start, end)]]

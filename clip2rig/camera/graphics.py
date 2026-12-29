"""Which pixels of every frame are painted on: logos, captions, health bars.

overlay.py and pinned.py say where graphics can be, for a shot, at work size.
Here that region is narrowed, at full size and frame by frame, to the strokes
that show on that frame, so that a clean-video export can fill exactly them.
The camera solve does not fill anything, it only leaves the region out.

A stroke is a sharp edge inside the region that reads the same a few frames
later. Each piece found that way is kept as a template and drawn on the frames
where the picture matches it. Graphics the camera was never seen to move under
have no region, and so no mask.
"""

from pathlib import Path

import cv2
import numpy as np

from . import overlay
from .shots import split_shots
from .tracks import read_frames

GAP, STEP = 8, 6        # frames between the two pictures of a template, and between templates
EDGE = 60.              # gradient (Sobel, grey levels) of a painted edge
SAME = 14               # change a painted pixel may show: compression noise
JOIN, GROW = 3, 3       # pixels at 540 rows: letters of a word joined, the mask's safety rim
FILL = 9                # pixels at 540 rows: how far inside a stroke from its edge
REACH = 33              # pixels at 540 rows: the region widened before looking for strokes
SMALL = 40              # pixels at 540 rows: smaller pieces are chance
PRESENT = .75           # share of a piece's pixels a frame must repeat
LOCKED = .6             # share of the edges outside the region that repeat: camera at rest
PARTIAL = .15           # ... and that a piece half wiped away still repeats
STEADY = 3              # frames a piece has to be whole somewhere in its run
KNOWN = .6              # overlap of pixels, all matching, that makes a piece already known


def _kernel(size, rows):
    side = max(3, int(round(size * rows / 540)) | 1)
    return np.ones((side, side), np.uint8)


def _edges(image):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    steep = np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    return steep >= EDGE * 2


def _same(a, b):
    return cv2.absdiff(a, b).max(axis=2) <= SAME


def _pieces(first, second, region):
    """(rows, columns, colours, on_edge) of each painted piece two pictures agree on."""
    rows, same = first.shape[0], _same(first, second)
    edges = _edges(first)
    elsewhere = edges & ~region
    if elsewhere.any() and same[elsewhere].mean() > LOCKED:
        return              # the scenery repeats as well: nothing tells paint from wall
    same &= region
    edges &= same & _edges(second)      # the background side of a scenery edge repeats on a flat wall
    # the flat inside of a letter has no edge but repeats as well
    painted = (same & (cv2.dilate(edges.astype(np.uint8), _kernel(FILL, rows)) > 0)).astype(np.uint8)
    joined = cv2.dilate(painted, _kernel(JOIN, rows))
    _count, labels = cv2.connectedComponents(joined)
    ys, xs = np.nonzero(painted)
    names = labels[ys, xs]
    for name in np.unique(names):
        of = names == name
        if of.sum() >= SMALL * (rows / 540) ** 2:
            yield ys[of], xs[of], first[ys[of], xs[of]].astype(np.int16), edges[ys[of], xs[of]]


def _score(image, piece, edges):
    """Share of a piece's edge pixels that are there again. Judged on the edges:
    a flat colour is found on any wall."""
    ys, xs, colours, on_edge = piece
    ys, xs = ys[on_edge], xs[on_edge]
    seen = np.abs(image[ys, xs].astype(np.int16) - colours[on_edge]).max(axis=1) <= SAME * 2
    return float((seen & edges[ys, xs]).mean())


def _shows(image, piece, edges):
    return _score(image, piece, edges) >= PRESENT


def present(scores):
    """(frames, pieces) scores -> where each piece is drawn: every run that stays
    above PARTIAL and somewhere is whole for STEADY frames, so that a caption
    wiping in or out is taken from its first visible frame to its last."""
    shown = np.zeros(scores.shape, bool)
    for column in range(scores.shape[1]):
        partial = np.concatenate(([False], scores[:, column] >= PARTIAL, [False]))
        edges = np.flatnonzero(partial[1:] != partial[:-1])
        for start, end in zip(edges[::2], edges[1::2]):
            if (scores[start:end, column] >= PRESENT).sum() >= min(STEADY, len(scores)):
                shown[start:end, column] = True
    return shown


def _templates(video, info, start, end, region):
    wanted = [(s, s + GAP) for s in range(start, end - GAP, STEP)]
    numbers = sorted({n for pair in wanted for n in pair})
    size = (info["width"], info["height"])
    held, found, drawn = {}, [], np.zeros(region.shape, bool)
    for index, image in read_frames(video, info, [(n, n + 1) for n in numbers], size):
        held[index] = image
        first = held.get(index - GAP)
        if first is None:
            continue
        edges, later = _edges(first), _edges(image)
        for piece in _pieces(first, image, region):
            ys, xs = piece[:2]
            if piece[3].sum() < SMALL // 2 or not _shows(image, piece, later):
                continue            # chance: too few edge points, or their edges moved on
            if drawn[ys, xs].mean() >= KNOWN and any(_shows(first, known, edges) for known in found):
                continue
            found.append(piece)
            drawn[ys, xs] = True
        held = {n: f for n, f in held.items() if n > index - GAP}
    return found


def shot_masks(video, info, start, end, region):
    """(frame, mask) of the frames [start, end): uint8 at the video's size, 255 on
    graphics. region: where this shot can have them (any size), or None."""
    size = (info["width"], info["height"])
    empty = np.zeros(size[::-1], np.uint8)
    if region is None or not region.any():
        for index in range(start, end):
            yield index, empty.copy()
        return
    region = cv2.resize(region.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    region = cv2.dilate(region, _kernel(REACH, size[1])) > 0      # letters between the points
    pieces = _templates(video, info, start, end, region)
    if not pieces:
        for index in range(start, end):
            yield index, empty.copy()
        return
    scores = np.zeros((end - start, len(pieces)), np.float32)
    for index, image in read_frames(video, info, [(start, end)], size):
        edges = _edges(image)
        scores[index - start] = [_score(image, piece, edges) for piece in pieces]
    shown = present(scores)
    grow = _kernel(GROW, size[1])
    for index in range(start, end):
        mask = empty.copy()
        for piece, there in zip(pieces, shown[index - start]):
            if there:
                mask[piece[0], piece[1]] = 255
        yield index, cv2.dilate(mask, grow) if mask.any() else mask


def overlay_masks(video, info):
    """(frame, mask) for every frame of a video, shot by shot: uint8 at full
    size, 255 on logos, captions and health bars."""
    video = Path(video)
    spans = split_shots(video, info)
    across = overlay.video_overlays(video, info, spans)
    for index, span in enumerate(spans):
        region = None
        if not span.get("blank"):
            region = overlay.combined(overlay.find_overlay(video, info, span["start"], span["end"]),
                                      across.get(index))
        yield from shot_masks(video, info, span["start"], span["end"], region)

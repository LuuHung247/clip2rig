"""What the cast looks up and compares, for many anchors and many people of one scan."""

from itertools import chain

import numpy as np

from clip2rig.tracking.sam_tracking import SAME_BOX, overlap


def inside(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def frame_row(tracklets):
    """(the frames of all tracklets in one row, where each begins and the last one ends): built
    once by whoever looks many anchors up in the same tracklets."""
    starts = np.cumsum([0, *(len(track["frames"]) for track in tracklets)], dtype=int)
    return np.fromiter(chain.from_iterable(track["frames"] for track in tracklets), int, starts[-1]), starts


def anchor_tracklet(anchor, tracklets, tracked, stride, row=None):
    """Index of the tracklet an anchor points at, or None. The box the job
    really followed there settles which of two overlapping people was meant.
    row: frame_row(tracklets)."""
    frame, point = anchor["frame"], anchor["points"][0]
    frames, starts = row or frame_row(tracklets)
    gaps = np.abs(frames - frame)
    closest = np.minimum.reduceat(gaps, starts[:-1]) if tracklets else gaps
    near = []
    for i in np.flatnonzero(closest <= stride).tolist():
        k = int(np.argmin(gaps[starts[i]:starts[i + 1]]))
        near.append((int(closest[i]), i, tracklets[i]["boxes"][k]))
    for body in (anchor.get("box"), tracked.get(frame)):
        if body is not None:
            found = [(gap, -overlap(np.asarray(body, float), np.asarray(box, float)), i) for gap, i, box in near]
            found = [item for item in found if -item[1] >= SAME_BOX]
            if found:
                return min(found)[2]
    holding = [(gap, (box[2] - box[0]) * (box[3] - box[1]), i) for gap, i, box in near if inside(box, point)]
    return min(holding)[2] if holding else None


def colours(scan):
    """What distances() compares of every crop's colour histogram: worked out once for a scan."""
    return np.sqrt(scan["hist"] / np.maximum(scan["hist"].sum(1, keepdims=True), 1e-9))


def distances(scan, mine, crops, p=None):
    """(len(crops),) distance of each crop to the nearest of the crops mine:
    colour histogram, and with a re-identification model the plain mean of both.
    p: colours(scan)."""
    p = colours(scan) if p is None else p
    out = np.sqrt(np.clip(1 - p[crops] @ p[mine].T, 0, 1))
    if scan["reid"] is not None:
        out = (out + (1 - scan["reid"][crops] @ scan["reid"][mine].T)) / 2
    return out.min(1)

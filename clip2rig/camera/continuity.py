"""Is a claimed gradual transition just the camera moving fast?

A swinging game camera changes the whole picture within half a second, which the
small pictures cannot tell from a dissolve or a wipe. The video itself can: every
frame of the span at FEATURE_SIZE, one step at a time. A moving camera explains
each step by optical flow and keeps its points until they leave the picture; a
transition changes pixels in place and loses points in the middle of it.
"""

from __future__ import annotations

import cv2
import numpy as np

STILL = 1.                  # grey levels: a step this small is a repeated frame
# Change a step's optical flow leaves unexplained, of the change before it, at
# the 80th percentile of the steps. Dissolves and fades leave .66 and more.
UNEXPLAINED = .64
# Share of the points of one end still followed at the other, or gone out over
# the border. Camera moves keep .7 and more, wipes mostly below .6.
FOLLOWED = .68
STEPS = 5                   # real steps; fewer cannot show a camera move
# A cut inside a move: one step whose unexplained change is this many times that
# of the others and stands alone (flow that loses a very fast move fails on
# several steps), grey levels at least, and most of the change of that step.
JOLT, ALONE, JOLT_LEVELS, JOLT_SHARE = 5., 2., 10., .6
BORDER = 12                 # pixels: a point this close to the edge is leaving
POINTS, FEW = 300, 20
RETURNS = 1.                # pixels a point followed there and back may miss itself by
# A slide is one push of the whole picture: most of it moves alike, along an
# axis, and by about the width or height of the picture over the span.
ALIKE, OFF_AXIS, PUSHED = .65, .1, .5
LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03))


def _flows(frames):
    """(frame before, frame after, flow from the second back to the first) per real step."""
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for k, (before, after) in enumerate(zip(frames, frames[1:]), 1):
        if cv2.absdiff(after, before).mean() >= STILL:
            yield k, before, after, finder.calc(after, before, None)


def residuals(frames):
    """Per real step: (frame it arrives at, change motion does not explain in grey
    levels, the same as a share of the change)."""
    height, width = frames[0].shape
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    found = []
    for k, before, after, flow in _flows(frames):
        moved = cv2.remap(before, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        left = float(cv2.absdiff(after, moved).mean())
        found.append((k, left, left / float(cv2.absdiff(after, before).mean())))
    return found


def jolt(steps):
    """The frame of a cut hidden among the steps of a move, or None."""
    if len(steps) < STEPS:
        return None
    k, left, share = max(steps, key=lambda step: step[1])
    others = [step[1] for step in steps if step[0] != k]
    needed = max(JOLT * np.median(others), ALONE * max(others), JOLT_LEVELS)
    return k if left >= needed and share >= JOLT_SHARE else None


def followed(frames):
    """Share of the first frame's points that reach the last one or leave by the border."""
    points = cv2.goodFeaturesToTrack(frames[0], POINTS, .01, 8)
    if points is None or len(points) < FEW:
        return 0.
    height, width = frames[0].shape
    at, speed = points.reshape(-1, 2), np.zeros((len(points), 2), np.float32)
    alive, left = np.ones(len(at), bool), np.zeros(len(at), bool)
    for before, after in zip(frames, frames[1:]):
        index = np.flatnonzero(alive)
        if not index.size:
            break
        there, seen, _ = cv2.calcOpticalFlowPyrLK(before, after, at[index], at[index] + speed[index],
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
        back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, there - speed[index],
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
        good = (seen.ravel() == 1) & (again.ravel() == 1) & (np.linalg.norm(back - at[index], axis=1) < RETURNS)
        step = there - at[index]
        ahead = there + step
        leaving = ((ahead <= BORDER) | (ahead >= (width - BORDER, height - BORDER))).any(1)
        left[index[leaving]] = True
        alive[index[leaving | ~good]] = False
        kept = index[~leaving & good]
        speed[kept], at[kept] = step[~leaving & good], there[~leaving & good]
    return float((alive | left).mean())


def pushed(frames):
    """A slide: the pictures travel rigidly across the whole frame."""
    height, width = frames[0].shape
    alike, off, total = [], [], np.zeros(2)
    for _k, _before, _after, flow in _flows(frames):
        flow = -flow[::4, ::4].reshape(-1, 2)
        middle = np.median(flow, axis=0)
        low, high = sorted(np.abs(middle))
        alike.append((np.linalg.norm(flow - middle, axis=1) < max(1.5, .2 * np.linalg.norm(middle))).mean())
        off.append(low / max(high, 1e-3))
        total += middle
    return bool(alike) and np.median(alike) >= ALIKE and np.median(off) <= OFF_AXIS \
        and float(np.abs(total / (width, height)).max()) >= PUSHED


def camera_moved(frames):
    """None when the claimed transition between the first and the last frame
    stands. Otherwise the frames are one camera moving: [] or, with a cut hidden
    in the move, [its frame]."""
    frames = [np.ascontiguousarray(frame) for frame in frames]
    steps = residuals(frames)
    if len(steps) < STEPS or pushed(frames):
        return None
    cut = jolt(steps)
    shares = [share for k, _left, share in steps if k != cut]
    if np.percentile(shares, 80) >= UNEXPLAINED or max(followed(frames), followed(frames[::-1])) < FOLLOWED:
        return None
    return [] if cut is None else [cut]

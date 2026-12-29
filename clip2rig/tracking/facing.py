"""Which way the subject faces, so a character with front, back and profile
art can switch views with the motion.

FAB fits a 3D body on every frame; its chest direction gives a yaw: 0 when the
chest faces the camera, +-180 when it faces away, +90 when it points to the
image's right. The yaw is smoothed inside each shot and turned into views
(front, right, back, left) with hysteresis, so a body hovering near 45 degrees
does not flicker between two drawings.

Two failure modes of a per-frame reading are handled before that:
- Front/back flips. A body cannot turn FLIP_DEGREES between two readings a
  frame apart (at 60 fps that is thousands of degrees a second), so such a jump
  is the 3D fit reading the body from the wrong side. A short stretch that
  begins and ends with such a jump is turned back 180 degrees.
- Flicker. A short run that returns to the view it left (A-B-A) is merged.
  A short run between two different views (A-B-C) is a fast turn and kept, so
  a spin still shows its profile drawings.
"""

from __future__ import annotations

import numpy as np

VIEWS = {"front": 0., "right": 90., "back": 180., "left": -90.}
# A view is kept until the yaw is this far from its centre (45 + hysteresis).
KEEP_DEGREES = 62.
SMOOTH_SECONDS = .12
MIN_RUN_SECONDS = .15
FLIP_DEGREES = 120.
# Readings further apart than this may hide a real turn, so no flip is assumed.
FLIP_MAX_GAP = 3
# Longest misread stretch that is repaired; longer ones are taken as read.
FLIP_MAX_SECONDS = .75


def body_yaw(left_shoulder, right_shoulder, left_hip, right_hip):
    """Yaw in degrees from 3D joints in camera space (x right, y down, z away)."""
    side = (np.subtract(left_shoulder, right_shoulder) + np.subtract(left_hip, right_hip))
    up = (np.add(left_shoulder, right_shoulder) - np.add(left_hip, right_hip)) / 2
    forward = np.cross(side, up)
    if not np.isfinite(forward).all() or np.linalg.norm(forward[[0, 2]]) < 1e-9:
        return None
    return float(np.degrees(np.arctan2(forward[0], -forward[2])))


def _distance(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def _shots(count, cuts):
    edges = [0, *sorted(int(c) for c in cuts if 0 < c < count), count]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def unflip(yaws, cuts=(), fps=30.):
    """Undo 180-degree misreadings: a stretch no longer than FLIP_MAX_SECONDS
    that starts and ends with such a jump is turned back. Longer stretches
    are left alone, so one bad jump cannot flip the rest of a long shot."""
    raw = np.array([np.nan if y is None else y for y in yaws], float)
    longest = fps * FLIP_MAX_SECONDS
    for start, end in _shots(len(raw), cuts):
        known = start + np.flatnonzero(np.isfinite(raw[start:end]))
        jumps = [k for k in range(1, len(known)) if known[k] - known[k - 1] <= FLIP_MAX_GAP
                 and _distance(raw[known[k]], raw[known[k - 1]]) > FLIP_DEGREES]
        for first, second in zip(jumps, jumps[1:]):
            if known[second] - known[first] <= longest:
                span = known[first:second]
                raw[span] = (raw[span] + 360.) % 360. - 180.
    return [None if not np.isfinite(y) else float(y) for y in raw]


def smooth_yaw(yaws, fps, cuts=()):
    """Unwrapped, gap-filled and smoothed yaw per frame; NaN for shots with no reading."""
    raw = np.array([np.nan if y is None else y for y in yaws], float)
    result = np.full(len(raw), np.nan)
    width = max(1, int(round(fps * SMOOTH_SECONDS)))
    for start, end in _shots(len(raw), cuts):
        part = raw[start:end]
        known = np.flatnonzero(np.isfinite(part))
        if not len(known):
            continue
        unwrapped = np.degrees(np.unwrap(np.radians(part[known])))
        filled = np.interp(np.arange(len(part)), known, unwrapped)
        kernel = np.ones(width) / width
        padded = np.pad(filled, (width // 2, width - 1 - width // 2), mode="edge")
        result[start:end] = np.convolve(padded, kernel, mode="valid")
    return result


def classify(yaws, cuts=()):
    """View name per frame (None where the yaw is unknown), with hysteresis."""
    cuts = set(int(c) for c in cuts)
    views, current = [], None
    for index, yaw in enumerate(yaws):
        if index in cuts:
            current = None
        if not np.isfinite(yaw):
            views.append(None)
            continue
        if current is None or _distance(yaw, VIEWS[current]) > KEEP_DEGREES:
            current = min(VIEWS, key=lambda view: _distance(yaw, VIEWS[view]))
        views.append(current)
    return views


def view_runs(yaws, fps, cuts=()):
    """[{start, end, view}] covering the frames with a known view; end is exclusive."""
    views = classify(smooth_yaw(unflip(yaws, cuts, fps), fps, cuts), cuts)
    runs = []
    for index, view in enumerate(views):
        if runs and runs[-1]["view"] == view and runs[-1]["end"] == index:
            runs[-1]["end"] = index + 1
        else:
            runs.append({"start": index, "end": index + 1, "view": view})
    shortest = max(1, int(round(fps * MIN_RUN_SECONDS)))
    cut_set = set(int(c) for c in cuts)
    merged = []
    for index, run in enumerate(runs):
        following = runs[index + 1] if index + 1 < len(runs) else None
        flicker = (run["end"] - run["start"] < shortest and run["start"] not in cut_set and merged
                   and following is not None and following["view"] == merged[-1]["view"])
        joinable = merged and merged[-1]["end"] == run["start"] and merged[-1]["view"] is not None \
            and run["view"] is not None
        if joinable and (flicker or merged[-1]["view"] == run["view"]):
            merged[-1]["end"] = run["end"]
        else:
            merged.append(dict(run))
    return [run for run in merged if run["view"] is not None]


def facing_document(frames, fps, cuts=()):
    """The facing.json a Moho tool applies: per-frame yaw runs as views."""
    yaws = [frame.get("facing") for frame in frames]
    return {"fps": fps, "frames": len(frames), "views": list(VIEWS),
            "convention": "yaw 0 = chest to camera, +90 = chest to image right; frames are video frames (Moho frame = frame + 1)",
            "runs": view_runs(yaws, fps, cuts)}

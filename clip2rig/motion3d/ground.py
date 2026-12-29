"""The film camera's turn taken out, and where bodies lean on the floor."""

import numpy as np

from clip2rig.camera import geometry
from clip2rig.motion3d import maths, skeleton

SOLVED = ("full3d", "rotation")
# A contact: the lowest joint a body can lean on stays slower than this many
# torso lengths a second, for at least HOLD seconds. A jump never holds still.
SLOW, HOLD = 1., .2
SUPPORT = [skeleton.NAMES.index(side + joint) for side in ("Left", "Right")
           for joint in ("Foot", "ToeBase", "Leg", "Hand")]


def shots(document, first, count):
    """[(shot index, frames of [first, first + count) it solved, as offsets)]."""
    found = []
    for index, shot in enumerate((document or {}).get("shots", [])):
        if shot.get("kind") not in SOLVED:
            continue
        here = [f["frame"] - first for f in shot["frames"] if f.get("valid", True) and 0 <= f["frame"] - first < count]
        if here:
            found.append((index, here))
    return found


def camera_turns(document, first, count, use=()):
    """(rotations (T, 3, 3), fovY (T,) with NaN where unknown, measured (T,)) of
    a camera.json over frames [first, first + count), for the shots in `use`,
    relative to the first measured frame of each. Frames of such a shot that the
    solve did not measure are blended between the measured ones and held before
    the first and after the last; a shot not used is a still camera."""
    turns, fov, used = np.tile(np.eye(3), (count, 1, 1)), np.full(count, np.nan), np.zeros(count, bool)
    for index, here in shots(document, first, count):
        if index not in use:
            continue
        frames = {f["frame"] - first: f for f in document["shots"][index]["frames"]}
        every = [t for t in frames if 0 <= t < count]
        span = np.arange(min(every), max(every) + 1)
        known = np.isin(span, here)
        seen = np.zeros((len(span), 3, 3))
        seen[known] = [geometry.matrix_from_quat(frames[t]["rotation"]) for t in span[known]]
        angle = np.zeros(len(span))
        angle[known] = [frames[t]["fovY"] for t in span[known]]
        base = seen[known][0]
        turns[span] = base.T @ maths.fill_rotations(seen, known)
        fov[span], used[span] = maths.fill(angle, known), known
    return turns, fov, used


def camera_path(document, first, count, use=()):
    """(T, 3) where the camera of the shots in `use` is, from where it was on the first measured frame of
    the shot and in that frame's axes, in the solve's units. Filled like camera_turns; a shot not used stays."""
    path = np.zeros((count, 3))
    for index, here in shots(document, first, count):
        if index not in use:
            continue
        frames = {f["frame"] - first: f for f in document["shots"][index]["frames"]}
        every = [t for t in frames if 0 <= t < count]
        span = np.arange(min(every), max(every) + 1)
        known = np.isin(span, here)
        place = np.zeros((len(span), 3))
        place[known] = [frames[t].get("position", (0, 0, 0)) for t in span[known]]
        base = frames[here[0]]
        path[span] = (maths.fill(place, known) - base.get("position", (0, 0, 0))) @ geometry.matrix_from_quat(
            base["rotation"])
    return path


def contacts(at, known, eye, torso, fps, cuts=None):
    """(T,) the lowest support joint of the frames where the body rests on it, else -1.

    Rest is judged across the camera's ray over HOLD seconds: the depth of single
    frames shakes far more than a small or distant body moves."""
    found = np.full(len(at), -1)
    eye = np.broadcast_to(eye, (len(at), 3))
    for a, b in maths.shots(cuts, len(at)):
        found[a:b] = _contacts(at[a:b], known[a:b], eye[a:b], torso, fps)
    return found


def _contacts(at, known, eye, torso, fps):
    lowest = np.array(SUPPORT)[np.argmin(at[:, SUPPORT, 1], 1)]
    speed, reach = np.zeros(len(at)), max(int(round(HOLD * fps / 2)), 2)
    for t in range(len(at)):
        a, b = max(t - reach, 0), min(t + reach, len(at) - 1)
        moved = at[b, lowest[t]] - at[a, lowest[t]]
        ray = maths.unit(at[t, lowest[t]] - eye[t])
        speed[t] = np.linalg.norm(moved - (moved @ ray) * ray) * fps / max(b - a, 1)
    still = (speed < SLOW * torso) & known
    found = np.full(len(at), -1)
    for a, b in maths.ranges(still):
        if b - a + 1 >= HOLD * fps:
            found[a:b + 1] = lowest[a:b + 1]
    return found


def sliding(at, touching, fps, cuts=None):
    """cm/s the contact joints move across the floor, median over contact frames."""
    pairs = [(t, j) for a, b in maths.shots(cuts, len(at)) for t, j in enumerate(touching[a:b - 1], a)
             if j >= 0 and touching[t + 1] == j]
    if not pairs:
        return float("nan")
    return float(np.median([np.linalg.norm((at[t + 1, j] - at[t, j])[[0, 2]]) * fps for t, j in pairs]))

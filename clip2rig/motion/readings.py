"""The pose model's readings of a clip: joints in and outside the picture, visible runs and the frames made of them."""

from itertools import groupby

import numpy as np

from clip2rig.motion import guess
from clip2rig.motion.guess import in_picture


# A joint back inside the picture for no longer than this, between two readings
# outside it, is not measured.
BLIP_SECONDS = .1
# a gap in a joint's reading this short is bridged between the readings beside it
BRIDGE_SECONDS = .13
# Torso length as a multiple of shoulder width and of the neck-to-nose
# distance, used when the hips are out of frame and the clip never shows them.
TORSO_PER_SHOULDER = 1.6
TORSO_PER_HEAD = 2.8
# The pose model also places joints that are just outside the picture. Up to
# this far out (in picture heights) its reading beats any guess of ours, unless
# the torso it gives is longer than this multiple of the expected one.
BEYOND_MARGIN = .6
BEYOND_TORSO = 1.6


def beyond_picture(points, seen, data):
    """Joints the model read outside the picture, but close to it."""
    margin = BEYOND_MARGIN * data["height"]
    x0, y0, x1, y1 = data.get("picture") or (0, 0, data["width"], data["height"])
    near = ((points - (x0, y0) >= -margin) & (points - (x1, y1) < margin)).all(axis=2)
    return seen & ~in_picture(points, data) & near


def mark_outside(served, pose):
    """served with frame["outsidePicture"]: the joints read outside the picture.
    Their position stays the reading's, but it is not a measurement: views draw
    the limb as a guess and documents call it missing, "outside"."""
    gone = (pose["status"] == "tracked") & pose["finite"] & ~pose["in_view"]
    if not gone.any():
        return served
    return {**served, "frames": [
        {**frame, "outsidePicture": [pose["names"][j] for j in np.flatnonzero(row)]} if row.any() else frame
        for frame, row in zip(served["frames"], gone)]}


def infer_pelvis(points, measured, names, beyond=None):
    """Half-body shots (talking, close-ups) never show the hips. Take the
    model's reading of them when it lies just outside the picture (beyond), else
    place the pelvis below the neck, perpendicular to the shoulder line and away
    from the face, at the torso length this clip shows on full-body frames.
    A rejected reading of the hips is cleared from beyond, so later steps do
    not trust it. Returns a copy of points and a mask of frames where the
    pelvis is inferred."""
    index = {name: i for i, name in enumerate(names)}
    if not {"neck", "pelvis", "nose", "left_shoulder", "right_shoulder"} <= set(index):
        return points.copy(), np.zeros(len(points), dtype=bool)
    if beyond is None:
        beyond = np.zeros_like(measured)
    neck, hip, nose = index["neck"], index["pelvis"], index["nose"]
    left, right = index["left_shoulder"], index["right_shoulder"]
    shoulders = measured[:, left] & measured[:, right]
    width = np.linalg.norm(points[:, left] - points[:, right], axis=1)
    head = np.linalg.norm(points[:, nose] - points[:, neck], axis=1)
    torso = np.linalg.norm(points[:, hip] - points[:, neck], axis=1)
    full = measured[:, neck] & measured[:, hip]
    per_width = full & shoulders & (width > 2)
    per_head = full & measured[:, nose] & (head > 2)
    ratio_width = float(np.median(torso[per_width] / width[per_width])) if per_width.sum() >= 5 else TORSO_PER_SHOULDER
    ratio_head = float(np.median(torso[per_head] / head[per_head])) if per_head.sum() >= 5 else TORSO_PER_HEAD

    missing = measured[:, neck] & ~measured[:, hip] & (shoulders | measured[:, nose])
    result = points.copy()
    for t in np.flatnonzero(missing):
        if shoulders[t] and width[t] > 2:
            across = (points[t, right] - points[t, left]) / width[t]
            down = np.array([-across[1], across[0]])
        else:
            down = np.array([0., 1.])
        if measured[t, nose] and head[t] > 2 and np.dot(down, points[t, neck] - points[t, nose]) < 0:
            down = -down
        elif not measured[t, nose] and down[1] < 0:
            down = -down
        length = max(ratio_width * width[t] if shoulders[t] else 0., ratio_head * head[t] if measured[t, nose] else 0.)
        if length <= 2:
            missing[t] = False
            continue
        if beyond[t, hip] and torso[t] <= BEYOND_TORSO * length:
            continue
        beyond[t, hip] = False
        result[t, hip] = points[t, neck] + down * length
    return result, missing


def runs(mask, sections=None):
    indices = range(len(mask))
    for (selected, _), group in groupby(indices, key=lambda index: (
        bool(mask[index]), sections[index] if sections is not None else None,
    )):
        if selected:
            group = list(group)
            yield group[0], group[-1] + 1


def unbroken(data, same_section, leap):
    """(T,) a label per frame that changes at a cut and where a new section begins
    somewhere else. same_section, leap: (T - 1,) between t and t + 1."""
    broken = np.r_[False, ~same_section & leap].astype(int)
    broken[[cut for cut in data.get("cuts", ()) if 0 < cut < len(broken)]] = 1
    return np.cumsum(broken)


def joint_arrays(data):
    names = list(data["frames"][0]["joints"])
    points = np.array([[(f["joints"][n]["x"], f["joints"][n]["y"]) for n in names]
                       for f in data["frames"]], dtype=float)
    status = np.array([[f["joints"][n]["status"] for n in names] for f in data["frames"]], dtype=object)
    return names, points, status


def read_pose(data):
    """What the pose model saw of data: joints measured in the picture, joints
    read close outside it that are believable (beyond), and the pelvis put in
    place where it was not measured. bone_trust reads the same answer."""
    names, points, status = joint_arrays(data)
    sources = np.array([[frame["joints"][name].get("source") for name in names] for frame in data["frames"]])
    finite = np.isfinite(points).all(axis=2)
    in_view = in_picture(points, data)
    recovered = np.isin(sources, ("optical_flow", "tracked_box", "hint_flow", "review_path", guess.OLD))
    seen = ((status == "tracked") | recovered) & finite
    measured = seen & in_view
    beyond = beyond_picture(points, seen, data)
    # A lone jump outside the picture is a misread: drop it before it can
    # stand in for the guessed pelvis.
    spikes = np.zeros_like(beyond)
    if {"pelvis", "neck"} <= set(names):
        torso = np.linalg.norm(points[:, names.index("pelvis")] - points[:, names.index("neck")], axis=1)
        steady = measured | beyond
        discard_isolated(points, steady, np.maximum(np.nan_to_num(torso), 8))
        spikes = beyond & ~steady
        beyond &= steady
    points, pelvis_inferred = infer_pelvis(points, measured, names, beyond)
    return {"names": names, "points": points, "status": status, "sources": sources, "finite": finite,
            "in_view": in_view, "recovered": recovered, "measured": measured, "beyond": beyond,
            "spikes": spikes, "pelvis_inferred": pelvis_inferred}


def label_edge_blips(served, raw):
    """served with "tracked" turned "inferred" where the raw reading came into
    the picture for only an instant between two readings outside it: the limb is
    out of the picture and nothing in it supports the blip. Positions stay."""
    names, points, _ = joint_arrays(raw)
    finite = np.isfinite(points).all(axis=2)
    in_view = finite & in_picture(points, raw)
    outside = finite & ~in_view
    longest = max(1, round(float(raw["fps"]) * BLIP_SECONDS))
    blips = {(t, name) for j, name in enumerate(names) for begin, end in runs(in_view[:, j])
             if end - begin <= longest and begin and end < len(in_view)
             and outside[begin - 1, j] and outside[end, j] for t in range(begin, end)}
    frames = [{**frame, "joints": {
        name: {**joint, "status": "inferred"} if (t, name) in blips and joint["status"] == "tracked" else joint
        for name, joint in frame["joints"].items()}} for t, frame in enumerate(served["frames"])]
    return {**served, "frames": frames}


def unseen(served, data):
    """served with what a reviewer could not see: the joints named in
    guess.HIDDEN, always drawn as a guess, and in guess.GUESSED_AT where to draw
    those with a guessed position. Nothing moves here: guess.place does that,
    after everything that learns from positions has run."""
    found = [([name for name, joint in frame["joints"].items() if joint.get("source") in guess.UNSEEN],
              {name: joint[guess.GUESS] for name, joint in frame["joints"].items() if guess.GUESS in joint},
              [name for name in frame.get("reviewed") or () if frame["joints"][name].get("source") == guess.OLD])
             for frame in data["frames"]]
    if not any(any(row) for row in found):
        return served
    frames = [{**frame, **({guess.HIDDEN: named} if named else {}), **({guess.GUESSED_AT: at} if at else {}),
               **({guess.WORKED_OUT: old} if old else {})}
              for frame, (named, at, old) in zip(served["frames"], found)]
    return {**served, "frames": frames}


def make_frames(data, names, points, statuses, available):
    return [
        {**frame, "available": bool(available[i]), "joints": {
            name: {"x": float(points[i, j, 0]), "y": float(points[i, j, 1]),
                   "status": str(statuses[i, j])}
            for j, name in enumerate(names)
        }}
        for i, frame in enumerate(data["frames"])
    ]


def motion_breaks(data, available):
    cuts = set(data.get("cuts", ()))
    for start, end in runs(~available):
        if start and end < len(available) and any(
            frame.get("subjectPresence") == "out_of_view" for frame in data["frames"][start:end]
        ):
            cuts.add(end)
    return sorted(cuts)


def sample_path(values, known, limit, fallback):
    """Interpolate short gaps and hold the last measured value in long ones."""
    indices = np.flatnonzero(known)
    if not len(indices):
        return np.broadcast_to(fallback, values.shape).copy(), known.copy()
    times = np.arange(len(values))
    lower = np.searchsorted(indices, times, side="right") - 1
    upper = np.minimum(lower + 1, len(indices) - 1)
    low_time = indices[np.maximum(lower, 0)]
    high_time = indices[upper]
    short = ((lower >= 0) & (high_time - low_time <= limit + 1) & (times <= high_time))
    ratio = np.clip((times - low_time) / np.maximum(high_time - low_time, 1), 0, 1)
    ratio = np.where(short, ratio, 0)[:, None]
    path = values[low_time] * (1 - ratio) + values[high_time] * ratio
    return path, known | short


def discard_isolated(points, measured, body_scale):
    if len(points) < 3:
        return
    offset = np.linalg.norm(points[1:-1] - (points[:-2] + points[2:]) * .5, axis=2)
    neighbour_change = np.linalg.norm(points[2:] - points[:-2], axis=2)
    threshold = np.maximum(14, body_scale[1:-1] * .4)[:, None]
    spikes = measured[:-2] & measured[2:] & (offset > threshold) & (neighbour_change < offset * .65)
    measured[1:-1] &= ~spikes


def with_reason(data, torso_outside):
    """data whose frames with the torso outside the picture show no rig and say
    why, for a clip with nothing else to clean."""
    if not torso_outside.any():
        return data
    return {**data, "frames": [{**frame, "available": False, "torsoOutside": True} if outside else frame
                               for frame, outside in zip(data["frames"], torso_outside)]}


def unread_midpoints(names, status, sources):
    """(T, J): a neck or pelvis whose two sides were not both read. It is computed
    from them, so it is never surer than they are: a guess, even when the reader
    accepted the midpoint. A reviewer's own point stands.

    Two limits are at work on purpose: the reader's MIDPOINT_SCORE lets a midpoint
    exist (it says the person is there), while a side needs JOINT_SCORE to count as
    read. A midpoint between the two exists and is a guess."""
    found = np.zeros(status.shape, dtype=bool)
    for midpoint, part in (("neck", "shoulder"), ("pelvis", "hip")):
        sides = [f"left_{part}", f"right_{part}"]
        if midpoint in names and all(side in names for side in sides):
            seen = np.all([status[:, names.index(side)] == "tracked" for side in sides], axis=0)
            found[:, names.index(midpoint)] = (status[:, names.index(midpoint)] == "tracked") & ~seen
    return found & ~np.isin(sources, ("review_hint", "review_path", guess.OLD))

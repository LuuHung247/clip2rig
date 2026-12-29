"""Readings that can be used: of one length, and numbers."""

import numpy as np

from clip2rig.motion3d import maths

PER_FRAME = ("status", "fab", "doubt", "why", "first_why", "masks", "served", "ok", "points", "turns", "cam_t",
             "shape", "scale", "kp2d")
OF_FAB = ("points", "turns", "cam_t", "shape", "scale", "kp2d")      # what one forward of FAB gives a frame
AGAIN = "run  python -m tools.motion3d read  again"


def finite(reading):
    return all(np.isfinite(np.asarray(value)).all() for value in reading.values())


def usable(path, data):
    """One person's file made fit for use: a frame whose reading is not numbers counts as not read, a joint of
    the job that is not a number as not seen. What cannot be left out this way stops with one line."""
    lengths = {key: len(data[key]) for key in PER_FRAME if key in data}
    if len(set(lengths.values())) > 1:
        told = ", ".join(f"{key} {count}" for key, count in lengths.items())
        raise SystemExit(f"{path}: the arrays are not of the same frames ({told}): {AGAIN}")
    for key in ("rest_points", "rest_turns"):
        if not np.isfinite(data[key]).all():
            raise SystemExit(f"{path}: {key}, the person's rest body, is not all numbers: {AGAIN}")
    seen = np.isfinite(data["served"]).all(-1)
    data["ok"] = data["ok"] & seen
    data["served"] = np.where(seen[..., None], data["served"], 0)
    bad = np.zeros(lengths["status"], bool)
    for key in OF_FAB:
        if key in data:
            bad |= ~np.isfinite(data[key]).reshape(len(bad), -1).all(1)
    if bad.any():
        print(f"WARNING: {path.stem}: {int(bad.sum())} frame(s) of the reading are not numbers, taken as not read:",
              maths.ranges(bad))
        data["fab"] = data["fab"] & ~bad
        for key in OF_FAB:       # as read leaves a frame it has no reading of
            if key in data:
                data[key] = data[key].copy()
                data[key][bad] = 0
    return data


def one_length(raws):
    counts = {who: len(raw["status"]) for who, raw in raws.items()}
    if len(set(counts.values())) > 1:
        told = ", ".join(f"{who} {count}" for who, count in counts.items())
        raise SystemExit(f"the readings are not of the same frames ({told}): {AGAIN} for all persons together")

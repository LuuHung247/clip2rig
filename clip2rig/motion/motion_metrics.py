"""Quality numbers for a served rig, to compare cleanup methods on one video.

All distances are in torso lengths (pelvis to neck) so close-ups and wide shots
weigh the same. Only visible frames count, and differences never cross a shot
cut or a gap.

- jitter: joint acceleration |p[t+1] - 2 p[t] + p[t-1]|, median and p95.
- snaps: bone directions turning more than SNAP_DEGREES between two frames.
- flips: elbows or knees whose bend changes side and comes back within
  FLIP_SECONDS (a limb read backwards for a moment).
- fidelity: distance from the served joint to the joint the pose model read,
  on measured joints; smoothing that drifts off the video shows up here.
"""

import numpy as np

from clip2rig.motion.readings import joint_arrays, runs
from clip2rig.motion.motion_harden import UNCERTAIN_FRAME_BONES

SNAP_DEGREES = 45.
FLIP_SECONDS = .25
FLIP_DEGREES = 20.
LIMBS = (("shoulder", "elbow", "front_paw"), ("hip", "knee", "hind_paw"))


def _angle(points, a, b):
    delta = points[:, b] - points[:, a]
    return np.arctan2(delta[:, 1], delta[:, 0])


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def flip_events(bend, fps):
    """Count stretches where a bend angle sits on the other side for at most
    FLIP_SECONDS between two stretches on the same side."""
    limit = np.radians(FLIP_DEGREES)
    side = np.where(bend > limit, 1, np.where(bend < -limit, -1, 0))
    stretches = []  # [side, first frame, last frame] of consecutive marked frames
    for t, value in enumerate(side):
        if not value:
            continue
        if stretches and stretches[-1][0] == value:
            stretches[-1][2] = t
        else:
            stretches.append([value, t, t])
    window = max(1, round(fps * FLIP_SECONDS))
    return sum(1 for before, middle, after in zip(stretches, stretches[1:], stretches[2:])
               if before[0] == after[0] != middle[0] and middle[2] - middle[1] < window)


def rig_metrics(served, raw):
    names, points, statuses = joint_arrays(served)
    _names, measured, raw_status = joint_arrays(raw)
    index = {name: i for i, name in enumerate(names)}
    fps = float(served["fps"])
    active = np.array([frame.get("available", True) for frame in served["frames"]], dtype=bool)
    sections = [frame.get("section") for frame in served["frames"]]
    torso = np.maximum(np.linalg.norm(points[:, index["neck"]] - points[:, index["pelvis"]], axis=1), 4.)
    accelerations, snaps, flips, bones_checked = [], 0, 0, 0
    for begin, end in runs(active, sections):
        if end - begin < 3:
            continue
        run = points[begin:end] / torso[begin:end, None, None]
        accelerations.append(np.linalg.norm(run[2:] - 2 * run[1:-1] + run[:-2], axis=2).ravel())
        for start, finish in served["bones"]:
            turn = np.abs(_wrap(np.diff(_angle(points[begin:end], index[start], index[finish]))))
            snaps += int((turn > np.radians(SNAP_DEGREES)).sum())
            bones_checked += len(turn)
        for side in ("left", "right"):
            for root, middle, tip in LIMBS:
                a, b, c = (index[f"{side}_{name}"] for name in (root, middle, tip))
                bend = _wrap(_angle(points[begin:end], b, c) - _angle(points[begin:end], a, b))
                flips += flip_events(bend, fps)
    acceleration = np.concatenate(accelerations) if accelerations else np.zeros(1)
    trusted = active[:, None] & (raw_status == "tracked") & np.isfinite(measured).all(axis=2)
    offset = (np.linalg.norm(points - measured, axis=2) / torso[:, None])[trusted]
    minutes = max(active.sum() / fps / 60, 1e-9)
    return {
        "visible_frames": int(active.sum()),
        "jitter_p50": round(float(np.median(acceleration)), 4),
        "jitter_p95": round(float(np.percentile(acceleration, 95)), 4),
        "snaps_per_min": round(snaps / minutes, 1),
        "flips_per_min": round(flips / minutes, 1),
        "fidelity_p50": round(float(np.median(offset)), 3) if offset.size else None,
        "fidelity_p95": round(float(np.percentile(offset, 95)), 3) if offset.size else None,
        "uncertain_frames": sum(1 for frame in served["frames"]
                                if len(frame.get("uncertain", ())) >= UNCERTAIN_FRAME_BONES),
    }

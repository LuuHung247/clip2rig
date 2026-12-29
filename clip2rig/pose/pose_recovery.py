"""Recover short joint losses from image motion between reliable poses."""

import cv2
import numpy as np

from clip2rig.motion.readings import runs


def follow_points(images, seed):
    points = seed.astype(np.float32).reshape(-1, 1, 2)
    reliable = np.ones(len(points), dtype=bool)
    path, valid = [seed], [reliable.copy()]
    for before, after in zip(images, images[1:]):
        moved, forward, error = cv2.calcOpticalFlowPyrLK(before, after, points, None, maxLevel=2)
        back, backward, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, maxLevel=2)
        reliable &= (forward[:, 0] != 0) & (backward[:, 0] != 0) & (error[:, 0] < 24)
        reliable &= np.linalg.norm((back - points)[:, 0], axis=1) <= 1.5
        points = moved
        path.append(points[:, 0].copy())
        valid.append(reliable.copy())
    return np.asarray(path), np.asarray(valid)


def recover_poses(decode, points, measured, names, sections, info):
    recovered = np.zeros_like(measured)
    hip, neck = names.index("pelvis"), names.index("neck")
    torso = measured[:, hip] & measured[:, neck]
    fps = info["fps"]
    limit = min(24, max(2, round(fps * .4)))
    # Bound the extra decoding and flow on clips with very frequent gaps.
    budget = max(limit + 2, round(len(points) * .12))
    windows, occupied = {}, set()
    weaker = torso & ((~measured).sum(axis=1) >= 3)
    candidates = [*runs(~torso, sections), *runs(weaker, sections)]
    for first, end in candidates:
        if not (first and end < len(points) and 2 <= end - first <= limit and torso[first - 1] and torso[end]):
            continue
        section = sections[first]
        if section is None or sections[first - 1] != section or sections[end] != section:
            continue
        start = first - 1
        frame_range = range(start, end + 1)
        if any(index in occupied for index in frame_range):
            continue
        count = end - start + 1
        shared = np.flatnonzero(measured[start] & measured[end] & ~measured[first:end].all(axis=0))
        if not len(shared) or budget < count:
            continue
        boundary = np.vstack([points[index, measured[index]] for index in (start, end)])
        minimum, maximum = boundary.min(axis=0), boundary.max(axis=0)
        pad = np.clip((maximum - minimum) * .38, 18, 96)
        lo = np.maximum(0, np.floor(minimum - pad)).astype(int)
        hi = np.minimum([info["width"], info["height"]], np.ceil(maximum + pad)).astype(int)
        if np.min(hi - lo) < 24 or np.max(hi - lo) > 520:
            continue
        windows[start] = (end, lo, hi, shared)
        occupied.update(frame_range)
        budget -= count

    needed = sorted({index for start, (end, *_rest) in windows.items() for index in range(start, end + 1)})
    if not needed:
        return recovered
    images = {}
    for index, frame in decode(needed):
        if index not in windows and not images:
            continue
        if index in windows:
            start = index
            end, lo, hi, shared = windows[start]
        x, y = lo
        x2, y2 = hi
        images[index] = cv2.cvtColor(frame[y:y2, x:x2], cv2.COLOR_BGR2GRAY)
        if index != end:
            continue
        sequence = list(images.values())
        images.clear()
        forward, seen = follow_points(sequence, points[start, shared] - lo)
        backward, back_seen = follow_points(sequence[::-1], points[end, shared] - lo)
        backward, back_seen = backward[::-1], back_seen[::-1]
        torso_size = np.linalg.norm(points[[start, end], hip] - points[[start, end], neck], axis=1).min()
        agreement = np.linalg.norm(forward - backward, axis=2) <= np.clip(torso_size * .13, 2.5, 10.)
        inside = ((forward >= 0) & (forward < hi - lo) & (backward >= 0) & (backward < hi - lo)).all(axis=2)
        confirmed = (seen & back_seen & agreement & inside).all(axis=0)
        if not confirmed.any():
            continue
        weight = np.linspace(0, 1, len(sequence))[:, None, None]
        blended = forward * (1 - weight) + backward * weight + lo
        frames = np.arange(start + 1, end)[:, None]
        replacement = confirmed & ~measured[frames, shared]
        points[frames, shared] = np.where(replacement[..., None], blended[1:-1], points[frames, shared])
        recovered[frames, shared] = replacement
    return recovered


def fill_torso(points, measured, optical, names, sections, boxes, fps):
    """Constrain a short in-between pose to the continuous subject track."""
    filled = np.zeros_like(measured)
    hip, neck = names.index("pelvis"), names.index("neck")
    torso = [hip, neck]
    known = (measured | optical)[:, torso].all(axis=1)
    for first, end in runs(~known, sections):
        if not (first and end < len(points) and end - first <= fps * .4
                and known[first - 1] and known[end] and sections[first] is not None
                and sections[first - 1] == sections[first] == sections[end]):
            continue
        start = first - 1
        if not all(index in boxes for index in range(start, end + 1)):
            continue
        area = np.asarray([boxes[index] for index in range(start, end + 1)])
        center = (area[:, :2] + area[:, 2:]) / 2
        scale = np.sqrt(np.prod(area[:, 2:] - area[:, :2], axis=1))
        if scale.min() < 12 or scale.max() > scale.min() * 2:
            continue
        endpoints = points[np.ix_([start, end], torso)]
        root = (endpoints[:, 0] - center[[0, -1]]) / scale[[0, -1], None]
        direction = endpoints[:, 1] - endpoints[:, 0]
        angles = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
        lengths = np.linalg.norm(direction, axis=1) / scale[[0, -1]]
        if np.linalg.norm(root, axis=1).max() > .65 or lengths.min() < .10 or lengths.max() > .85:
            continue
        weight = np.linspace(0, 1, len(area))[1:-1]
        interp = weight * weight * (3 - 2 * weight)
        local = root[0] + (root[1] - root[0]) * interp[:, None]
        root_path = center[1:-1] + local * scale[1:-1, None]
        length = (lengths[0] + (lengths[1] - lengths[0]) * interp) * scale[1:-1]
        angle = angles[0] + (angles[1] - angles[0]) * interp
        delta = np.column_stack([np.cos(angle), np.sin(angle)]) * length[:, None]
        has_hip, has_neck = (measured | optical)[first:end, torso].T
        path = np.stack([np.where(has_neck[:, None], points[first:end, neck] - delta, root_path),
                         np.where(has_hip[:, None], points[first:end, hip], root_path) + delta], axis=1)
        plausible = ((path >= area[1:-1, None, :2] - scale[1:-1, None, None] * .14)
                     & (path <= area[1:-1, None, 2:] + scale[1:-1, None, None] * .14)).all(axis=(1, 2))
        if not plausible.all():
            continue
        index = np.ix_(np.arange(first, end), torso)
        missing = ~(measured | optical)[index]
        points[index] = np.where(missing[..., None], path, points[index])
        filled[index] = missing
    return filled

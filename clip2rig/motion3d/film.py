"""Evidence from the film itself (tracks written by tools/motion3d_film.py):
whether a camera explains the background, and how a foot moves against it."""

import hashlib
from pathlib import Path

import numpy as np

GAP = .5            # seconds between the two pictures a camera is asked to explain
EVERY = 2           # pairs are taken every so many frames
ENOUGH = 12         # background points a pair needs
NEAR = 25           # background points that say how the ground around a foot moves
MOVING, FIXED = 90., 9.      # pixels a second of a 1080-line picture: the picture moves, and yet a point does not
OFTEN = .8          # of the moving frames a point stays fixed in, to be lettering on the film


def stamp(raws):
    """What a film.npz was made from: the frames, the job's video and the readings themselves."""
    meta = next(iter(raws.values()))["meta"]
    digest = hashlib.sha256()
    for who in sorted(raws):
        digest.update(f"{who} {raws[who]['meta']['job']}".encode())
        for key in ("fab", "doubt", "kp2d", "masks"):
            digest.update(np.ascontiguousarray(raws[who][key]).tobytes())
    return {"first": meta["first"], "count": len(next(iter(raws.values()))["status"]),
            "video": f"{meta['job']}/{Path(meta['video']).name}", "readings": digest.hexdigest()}


def without_lettering(background, fps=30, short=1080):
    """The tracks without captions and logos: points that stay where they are
    while the picture moves would otherwise say the camera stands still."""
    step = np.linalg.norm(np.diff(background, axis=0), axis=2) * fps * 1080 / short
    moving = np.array([np.isfinite(s).any() and np.percentile(s[np.isfinite(s)], 75) > MOVING for s in step])
    if not moving.any():
        return background
    seen = np.isfinite(step[moving])
    fixed = (step[moving] < FIXED) & seen
    lettering = fixed.sum(0) > OFTEN * np.maximum(seen.sum(0), 1)
    return background[:, ~lettering]


def rays(points, fov, width, height):
    """Camera-space directions of pixels (+x right, +y up, looking along -z)."""
    focal = height / 2 / np.tan(np.radians(fov) / 2)
    return np.stack([(points[:, 0] - width / 2) / focal, -(points[:, 1] - height / 2) / focal,
                     -np.ones(len(points))], 1)


def pixels(directions, fov, width, height):
    focal = height / 2 / np.tan(np.radians(fov) / 2)
    depth = -directions[:, 2]
    return np.stack([width / 2 + focal * directions[:, 0] / depth, height / 2 - focal * directions[:, 1] / depth], 1)


def long_enough(frames, fps):
    """Whether the frames span at least half of GAP: measured over less and scaled up, the noise of
    following points would read as a camera that moves."""
    return len(frames) >= round(GAP * fps)


def residual(background, turns, fov, width, height, fps, frames):
    """How far (pixels of a 1080-line picture, median over pairs GAP apart) the
    background lands from where a camera that only turns and zooms (turns (T, 3, 3),
    fov (T,)) puts it; None without enough points, or over too few frames (long_enough)."""
    if not long_enough(frames, fps):
        return None
    wanted, found = max(int(round(GAP * fps)), 1), []
    frames = sorted(frames)
    gap = min(wanted, max(len(frames) // 2, 1))       # a short shot: measured over less and scaled up
    for a in frames[::EVERY]:
        b = a + gap
        if b > frames[-1]:
            break
        seen = np.isfinite(background[a, :, 0]) & np.isfinite(background[b, :, 0])
        if seen.sum() < ENOUGH:
            continue
        world = rays(background[a, seen], fov[a], width, height) @ turns[a].T
        predicted = pixels(world @ turns[b], fov[b], width, height)
        found.append(np.median(np.linalg.norm(predicted - background[b, seen], axis=1)))
    return float(np.median(found) * 1080 / min(width, height) * wanted / gap) if found else None


def ground_motion(background, t, point):
    """(2,) pixels the background around `point` moved from frame t to t + 1."""
    seen = np.isfinite(background[t, :, 0]) & np.isfinite(background[t + 1, :, 0])
    if seen.sum() < ENOUGH:
        return None
    near = np.argsort(np.linalg.norm(background[t, seen] - point, axis=1))[:NEAR]
    return np.median(background[t + 1, seen][near] - background[t, seen][near], 0)

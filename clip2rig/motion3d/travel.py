"""A film camera that travels: whether the solve's path explains the background. The path has no unit of length, and
the background cannot say anything about it: onefit.py finds it."""

import numpy as np

from clip2rig.motion3d import film, maths

EVERY = 2               # tracks are placed on every other frame and judged on the ones between
SEEN = 3                # of those a track needs to be given a place


def background_off(background, turns, centres, fov, width, height, fps, frames):
    """film.residual() for a camera that also moves: centres (T, 3) in the
    solve's units. Each track gets the one place that fits its even frames; the
    odd ones are judged, so the place cannot bend to what is measured."""
    if not film.long_enough(frames, fps):
        return None
    frames = np.array(sorted(frames))
    wanted = max(int(round(film.GAP * fps)), 1)
    gap = max(min(wanted, len(frames) // 2) // 2 * 2, 2)
    seen = np.isfinite(background[frames, :, 0])
    directions = np.zeros((len(frames), background.shape[1], 3))
    for i, t in enumerate(frames):
        d = film.rays(background[t, seen[i]], fov[t], width, height) @ turns[t].T
        directions[i, seen[i]] = d / np.linalg.norm(d, axis=1)[:, None]
    d, weight, at = directions[::EVERY], seen[::EVERY], centres[frames[::EVERY]]
    across = (np.eye(3) - d[..., :, None] * d[..., None, :]) * weight[..., None, None]
    matrix = across.sum(0)
    target = np.einsum("tnij,tj->ni", across, at)
    placed = weight.sum(0) >= SEEN
    # a track that barely changes its direction has no depth: a small pull puts it far off along it
    mean = maths.unit((d * weight[..., None]).sum(0))
    far = at[0] + mean * 1e4 * max(float(np.ptp(centres[frames], 0).max()), 1e-3)
    pull = 1e-9
    points = np.full((background.shape[1], 3), np.nan)
    points[placed] = np.linalg.solve(matrix[placed] + pull * np.eye(3),
                                     (target[placed] + pull * far[placed])[..., None])[..., 0]
    found = []
    for i in range(1, len(frames) - gap, EVERY):
        first, second = frames[i], frames[i + gap]
        both = seen[i] & seen[i + gap] & placed
        if both.sum() < film.ENOUGH:
            continue
        predicted = []
        for t in (first, second):
            local = (points[both] - centres[t]) @ turns[t]
            local[:, 2] = np.minimum(local[:, 2], -1e-9)
            predicted.append(film.pixels(local, fov[t], width, height))
        error = predicted[1] - predicted[0] + background[first, both] - background[second, both]
        found.append(np.median(np.linalg.norm(error, axis=1)))
    return float(np.median(found) * 1080 / min(width, height) * wanted / gap) if found else None

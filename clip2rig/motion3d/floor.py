"""What saw the scene of a shot: the job's GeoCalib reading of which way is up, and the floor under the scene
points of a 3D camera solve."""

import numpy as np

from clip2rig.camera import geometry
from clip2rig.motion3d import maths

PLANE_TILT = 40.                # a floor's normal is within this of the camera's up
PLANE_POINTS, PLANE_SHARE = 50, .2
PLANE_NEAR = .02                # of the points' spread


def angle(a, b):
    return round(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))), 1)


def segments(document, first, count):
    """[(a, b, shot or None)] covering frames [0, count), b excluded."""
    found = []
    for shot in (document or {}).get("shots", []):
        a, b = max(shot["start"] - first, 0), min(shot["end"] - first, count)
        if a < b:
            found.append([a, b, shot])
    if not found:
        return [(0, count, None)]
    found[0][0], found[-1][1] = 0, count
    for one, two in zip(found, found[1:]):
        one[1] = two[0]
    return [tuple(f) for f in found]


def point_plane(points):
    """(normal, inliers, how far under the camera) of the widest level plane among points below and ahead of
    the camera, in its axes; None without enough of them."""
    points = points[(points[:, 1] < 0) & (points[:, 2] < 0)]
    if len(points) < PLANE_POINTS:
        return None
    random, level = np.random.default_rng(0), np.cos(np.radians(PLANE_TILT))
    near = PLANE_NEAR * np.percentile(np.linalg.norm(points - np.median(points, 0), axis=1), 60)
    best = None
    for _ in range(600):
        a, b, c = points[random.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12 or abs(normal[1]) < level * length:
            continue
        inside = np.abs((points - a) @ normal / length) < near
        if best is None or inside.sum() > best.sum():
            best = inside
    if best is None or best.sum() < max(PLANE_POINTS, PLANE_SHARE * len(points)):
        return None
    on = points[best]
    normal = np.linalg.svd(on - on.mean(0), full_matrices=False)[2][2]
    normal = normal * np.sign(normal[1])
    return normal, int(best.sum()), float(-np.median(on @ normal))


def scene_sources(shot, a, b, first, turns):
    """{name: (up in the world of the turned bodies, record)} of what the job's camera saw."""
    frames = {f["frame"] - first: f for f in (shot or {}).get("frames", []) if f.get("valid", True)}
    here = [t for t in range(a, b) if t in frames]
    if not here:
        return {}
    facing = {t: geometry.matrix_from_quat(frames[t]["rotation"]) for t in here}
    found = {}
    gravity = shot.get("gravity")
    if gravity and not (gravity["up"] == [0, 1, 0] and not gravity.get("confidence")):    # what is written for "unknown"
        up = maths.unit(np.array(gravity["up"], float))
        seen = maths.unit(np.sum([turns[t] @ facing[t].T @ up for t in here], 0))
        found["geocalib"] = (seen, {"confidence": gravity.get("confidence", 0),
                                    "rollConflict": bool(gravity.get("rollConflictSure"))})
    if shot.get("points"):
        start = here[0]
        points = (np.array(shot["points"], float) - frames[start]["position"]) @ facing[start]
        plane = point_plane(points)
        if plane:
            found["points"] = (turns[start] @ plane[0], {"inliers": plane[1], "under": round(plane[2], 4)})
    return found

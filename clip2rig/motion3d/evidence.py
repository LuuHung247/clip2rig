"""What is known about one shot before the fit (onefit.py): from the readings, the film and the job's camera solve.

Every piece comes with its uncertainty, most of them measured on films whose 3D is known (docs/motion3d/MEASURED.md);
none decides alone.
"""

import numpy as np

from clip2rig.camera.gravity import MIN_CONFIDENCE
from clip2rig.motion3d import floor as floors, ground, maths, onefit, picture, pin, scene, skeleton

index = skeleton.NAMES.index
SEEN_VIEW, SOLVED_VIEW = .17, .08       # log focal length: GeoCalib on single pictures; a 3D camera solve
TIED = .02              # least sigma of a solve's lens against its own turns: only together they fit the background
SEEN_UP, LEVEL_UP = 1., 15.     # degrees: GeoCalib and the floor under the scene points; a camera held level
# (Student t, chance to be of something else): of the first two, GeoCalib below MIN_CONFIDENCE, and of all others
DOUBTED, SOFT = (onefit.SELDOM, .2), (onefit.AT_TIMES, 0)
# the line from the feet to the middle of the body is upright: one moment by so much, the mean never surer than LEAN
BALANCE, LEAN = 8., 5.
MIDDLE = [index(name) for name in ("Hips", "Spine2", "Spine2", "Neck", "LeftLeg", "RightLeg")]
# MHR70 picture points and the joints they lie on
POINTS = {5: "LeftArm", 6: "RightArm", 7: "LeftForeArm", 8: "RightForeArm", 9: "LeftUpLeg", 10: "RightUpLeg",
          11: "LeftLeg", 12: "RightLeg", 13: "LeftFoot", 14: "RightFoot", 62: "LeftHand", 41: "RightHand"}


def balance(at, read):
    """(up, sigma in degrees) from bodies (T, J, 3) that do not fall over. Trunks bend; this line does not."""
    lines = maths.unit(at[read][:, MIDDLE].mean(1) - at[read][:, scene.FEET].mean(1))
    middle = maths.unit(np.median(lines, 0))
    return middle, float(np.median(np.degrees(np.arccos(np.clip(lines @ middle, -1, 1)))))


def depth_of_points(rel, pixels, focal, size):
    """(T,) how far off the root is for the joints rel (T, N, 3) to fall on their pixels (T, N, 2)."""
    count = rel.shape[1]
    seen = (pixels - np.array(size) / 2) / focal * [1, -1]
    matrix, wanted = np.zeros((len(rel), 2 * count, 3)), np.zeros((len(rel), 2 * count))
    for k in (0, 1):
        part = slice(k * count, (k + 1) * count)
        matrix[:, part, k], matrix[:, part, 2] = 1, seen[..., k]
        wanted[:, part] = -(rel[..., k] + seen[..., k] * rel[..., 2])
    turned = np.swapaxes(matrix, 1, 2)
    return -np.linalg.solve(turned @ matrix + 1e-9 * np.eye(3), (turned @ wanted[..., None]))[:, 2, 0]


def foot_speeds(raw, seen, person, fps, torso, read, size):
    """(T, 2 feet, ankle and toe) torso lengths a second against the ground, the faster of the film's own patch and
    the reading's point: a patch may hold on to the floor behind the foot."""
    told = pin.foot_speed(raw, seen, person, fps, torso, read, size)[0]
    unfollowed = {**seen, "followed": np.zeros_like(seen["followed"])}
    other = pin.foot_speed(raw, unfollowed, person, fps, torso, read, size)[0]
    told = np.maximum(told, np.where(np.isfinite(other), other, 0))
    return np.stack([told[:, :, [0, 2]].max(2), told[:, :, 1]], 2)


def person(who, raw, body, a, b, seen, meta):
    """One person's part of the evidence over frames [a, b)."""
    size, read = (meta["width"], meta["height"]), body["read"][a:b]
    cut = {**body, "root": body["root"][a:b], "turns": body["turns"][a:b]}
    rel, ray = scene.positions(cut) - cut["root"][:, None], cut["root"][:, :2] / -cut["root"][:, 2:]
    speed = np.full((b - a, 2, 2), np.inf)
    legs_raw = raw
    if seen is not None:
        number = seen["people"].tolist().index(who)
        legs_raw, legs_seen = picture.exchange_legs(raw, seen, number, body["swapped"])
        speed = foot_speeds(picture.cut_raw(legs_raw, a, b), picture.cut_seen(legs_seen, a, b), number, meta["fps"],
                            picture.torso_pixels(raw, body["read"]), read, size)
    points = legs_raw["kp2d"][a:b][:, list(POINTS)]
    depth2d = np.ones(b - a)
    if read.any():
        depth2d[read] = depth_of_points(rel[read][:, [index(name) for name in POINTS.values()]], points[read],
                                        meta["focal"], size)
    return {"rel": rel, "ray": ray, "depth": body["depth"][a:b], "depth2d": depth2d, "read": read, "speed": speed}


def view(shot, a, b, seen, zoom, plain, solved, used):
    """([(log focal ratio, sigma)], that of a lens of onefit.VIEW degrees) against the focal length of each frame.
    solved: {frame: the solve's}; used: the background bears its turns out, else it says no more than a picture."""
    log = lambda degrees: np.log(np.tan(np.radians(plain) / 2) / np.tan(np.radians(degrees) / 2))
    found = []
    if seen is not None and "view_frames" in seen:
        frames, fov = seen["view_frames"], seen["view_fov"]
        here = (frames >= a) & (frames < b) & np.isfinite(fov)
        if here.any():
            values = log(fov[here]) - np.log(zoom[frames[here]])     # pictures of one shot err together
            found.append((float(np.median(values)), float(np.hypot(SEEN_VIEW, values.std()))))
    if (shot or {}).get("kind") in ground.SOLVED and solved:
        values = [log(f["fovY"]) - np.log(zoom[t]) for t, f in solved.items()]
        found.append((float(np.median(values)), SOLVED_VIEW if used else SEEN_VIEW))
    return found, float(log(onefit.VIEW) - np.median(np.log(zoom[a:b])))


def ups(sources, shot, turns, a, b, seen, persons, fps):
    """onefit.fit's `ups`, in the axes the camera had when the shot began."""
    found = []
    if "geocalib" in sources:
        parted = (shot.get("gravity") or {}).get("rollConflictDeg") or 0
        trust = (onefit.HARDLY, 0) if sources["geocalib"][1]["confidence"] >= MIN_CONFIDENCE else DOUBTED
        found.append(("geocalib", sources["geocalib"][0], float(np.hypot(SEEN_UP, parted)), *trust))
    elif seen is not None and "view_up" in seen:
        here = [k for k, t in enumerate(seen["view_frames"]) if a <= t < b and np.isfinite(seen["view_up"][k]).all()]
        if here:
            each = np.stack([turns[seen["view_frames"][k]] @ seen["view_up"][k] for k in here])
            middle = maths.unit(np.median(each, 0))
            off = np.degrees(np.arccos(np.clip(each @ middle, -1, 1)))
            found.append(("geocalib", middle, float(np.hypot(SEEN_UP, np.median(off))), *DOUBTED))
    if "points" in sources:
        found.append(("points", sources["points"][0], SEEN_UP, *DOUBTED))
    for name, one in persons.items():
        at = np.einsum("tij,tkj->tki", turns[a:b], one["rel"])
        middle, spread = balance(at, one["read"])
        seconds = max(one["read"].sum() / fps, 1.)
        sigma = float(np.hypot(LEAN, (BALANCE + spread) / np.sqrt(seconds)))
        found.append((f"balance of {name}", middle, sigma, *SOFT))
    return [*found, ("a level camera", turns[a] @ np.array([0., 1, 0]), LEVEL_UP, *SOFT)]


def gather(raws, bodies, shot, a, b, meta, turns, zoom, plain, solve, seen):
    """(what onefit.fit takes for frames [a, b), names of its persons, floor.scene_sources())."""
    fps, first = meta["fps"], meta["first"]
    persons = {who: person(who, raws[who], body, a, b, seen, meta) for who, body in bodies.items()
               if body["read"][a:b].any()}
    solved = {f["frame"] - first: f for f in (shot or {}).get("frames") or [] if f.get("valid", True)}
    here = {t: solved[t] for t in range(a, b) if t in solved}
    sources = floors.scene_sources(shot, a, b, first, turns)
    seen_view, middle = view(shot, a, b, seen, zoom, plain, here, solve["left"] is not None or solve["path"] is not None)
    given = {"fps": fps, "turns": turns[a:b], "zoom": zoom[a:b], "path": None, "persons": list(persons.values()),
             "view": seen_view, "middle": middle, "ups": ups(sources, shot, turns, a, b, seen, persons, fps)}
    if solve["left"] is not None:
        given["tied"] = max(solve["left"], TIED)
    if solve["path"] is not None:
        under = sources["points"][1]["under"] if "points" in sources else 0.
        given = {**given, "path": solve["path"][a:b], "plane": under if under > 0 else None}
    return given, list(persons), sources

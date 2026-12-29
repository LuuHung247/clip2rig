"""The people and the camera of a clip in one world, shot by shot: gathers the evidence, fits it, places everybody."""

import numpy as np

from clip2rig.motion3d import evidence, fit, floor as floors, maths, onefit, pin, scene

# a path followed at a length wrong by less than this factor is nearer the truth than a camera held still
UNKNOWN_UNIT = np.log(2)
ENOUGH = 1.         # seconds with a resting foot to say so, or read, to know a shot by
FITTED = "its length fitted together with the floor, the people and their feet"
UNDETERMINED = "travelling: nothing says how long its path is, held"
UNSETTLED = "the fit of camera, floor and distances did not come to an end"
LOWEST = 15.        # percentile of the lowest feet that is the floor where nobody is read


def stand(raws, bodies, document, parts, camera, solves, seen):
    """Everybody and the camera in one world: y up, the floor at 0, cm.

    bodies: in the camera's axes (scene.person). parts: [(a, b, shot or None)]. camera: turns (T, 3, 3), fov (T,),
    measured (T,), filled (T,) and the view angle `plain` the readings were made with. solves: shot_camera.solves(), each with its
    path (T, 3) in the solve's units, or None.
    Returns ({person: body}, camera with rotation, origin and path (T, 3) cm as well, record)."""
    meta = next(iter(raws.values()))["meta"]
    camera = {key: np.array(value) for key, value in camera.items()}
    plain = float(camera.pop("plain"))
    zoom = np.tan(np.radians(plain) / 2) / np.tan(np.radians(camera["fov"]) / 2)
    index = {id(shot): i for i, shot in enumerate((document or {}).get("shots", []))}
    travel, jobs = {}, []
    for a, b, shot in parts:
        solve = solves.get(index.get(id(shot)), {"path": None, "left": None})
        ask = lambda **solve: evidence.gather(raws, bodies, shot, a, b, meta, camera["turns"], zoom, plain, solve, seen)
        given, names, sources = ask(**solve)
        found = onefit.fit(given)
        if solve["path"] is not None:
            follow = found["sure"]["unit"] < UNKNOWN_UNIT
            travel[index[id(shot)]] = _travelled(found, given, follow)
            if not follow:
                if not solve["turned"]:
                    camera["turns"][a:b], zoom[a:b] = np.eye(3), 1.
                    camera["measured"][a:b] = camera["filled"][a:b] = False
                given, names, sources = ask(path=None, left=solve["left"] if solve["turned"] else None)
                found = onefit.fit(given)
        jobs.append((a, b, given, names, sources, found))
    sizes = _one_size(jobs, bodies)
    if len(jobs) > 1:           # a person has one size in every shot
        jobs = [(a, b, given, names, sources, {**onefit.fit({**given, "sizes": [sizes[who] for who in names]}),
                                               "either": found["either"]})
                for a, b, given, names, sources, found in jobs]
    sizes, count = {who: float(np.exp(size)) for who, (size, _) in sizes.items()}, len(zoom)
    camera = {**camera, "rotation": np.zeros((count, 3, 3)), "origin": np.zeros((count, 3)), "path": np.zeros((count, 3))}
    placed = {who: {**body, "offsets": body["offsets"] * sizes[who], "root": body["root"].copy(),
                    "turns": body["turns"].copy()} for who, body in bodies.items()}
    shots = []
    for a, b, given, names, sources, found in jobs:
        ratio = zoom[a:b] * found["lens"]
        camera["fov"][a:b] = 2 * np.degrees(np.arctan(np.tan(np.radians(plain) / 2) / ratio))
        if given["path"] is not None:
            camera["path"][a:b] = given["path"] * found["unit"]
        for who, body in placed.items():
            depth = found["depth"][names.index(who)] if who in names else \
                -bodies[who]["root"][a:b, 2] * ratio * sizes[who]
            _place(body, a, b, depth, ratio, camera)
        camera["rotation"][a:b], camera["origin"][a:b] = _level(placed, bodies, a, b, found, names)
        shots.append(_told(a, b, given, names, sources, found, camera["fov"][a:b]))
    rest = {who: sum(int(_resting(given["persons"][names.index(who)]["speed"]).sum())
                     for _, _, given, names, _, _ in jobs if who in names) for who in bodies}
    people = {who: {"sizeFactor": round(sizes[who], 3), "restingFrames": rest[who]} for who in bodies}
    return placed, camera, {"shots": shots, "persons": people, "travel": travel}


def _one_size(jobs, bodies):
    """{person: (log size over the one they were read at, sigma)}: the shots' own, each as far as it is sure. All
    were read by one reader and given the usual size, so together they are no surer than the surest."""
    found = {who: [] for who in bodies}
    for *_, names, _, fitted in jobs:
        for who, size, sure in zip(names, fitted["sizes"], fitted["sure"]["sizes"]):
            found[who].append((float(np.log(size)), min(float(sure), 1.)))
    sizes = {}
    for who, told in found.items():
        size, sure = np.array(told or [(0., onefit.SIZE)]).T
        middle = np.average(size, weights=1 / sure ** 2)
        sizes[who] = float(middle), float(max(sure.min(), np.sqrt(np.average((size - middle) ** 2, weights=1 / sure ** 2))))
    return sizes


def _place(body, a, b, depth, ratio, camera):
    """The body of frames [a, b) put `depth` cm away along its line of sight and into the still world."""
    ray = body["root"][a:b, :2] / -body["root"][a:b, 2:]
    turns, aim = camera["turns"][a:b], onefit.aimed(ray, ratio)
    root = depth[:, None] * np.c_[ray / ratio[:, None], -np.ones(b - a)]
    body["root"][a:b] = np.einsum("tij,tj->ti", turns, root) + camera["path"][a:b]
    body["turns"][a:b, 0] = turns @ aim @ body["turns"][a:b, 0]


def _level(placed, bodies, a, b, found, names):
    """(rotation, origin) that bring the fitted floor to y = 0, under where the read people start."""
    up, under = found["up"], found["floor"]
    here = {who: {**body, "root": body["root"][a:b], "turns": body["turns"][a:b]} for who, body in placed.items()}
    read = [here[who]["root"][bodies[who]["read"][a:b]][0] for who in names]
    if not names:
        low = [(scene.positions(body)[:, scene.FEET] @ up).min(1) for body in here.values()]
        under = -np.percentile(np.concatenate(low), LOWEST)
    start = np.mean(read or [body["root"][0] for body in here.values()], 0)
    return maths.between(up, (0, 1, 0)), start - up * (start @ up + under)


def _resting(speed):
    return (speed[:, :, 0] < pin.STILL).any(1)


def _travelled(found, given, follow):
    """What the file says of the camera's path (cameraChoice[].travel)."""
    share, unit = found["sure"]["unit"], found["unit"]
    return {"standardError": _finite(unit * share, 1),
            "byFloor": round(found["floor"] / given["plane"], 1) if given.get("plane") else None,
            **({"cmPerUnit": round(unit, 1), "how": FITTED,
                "cm": round(float(np.linalg.norm(given["path"], axis=1).max() * unit))} if follow else {"how": UNDETERMINED})}


def _finite(value, digits):
    return round(float(value), digits) if np.isfinite(value) else None


def _told(a, b, given, names, sources, found, fov):
    """What the file says of the shot (floor.shots[])."""
    up, sure = found["up"], found["sure"]
    pull = {name: 1 / sigma ** 2 / (1 + (floors.angle(up, maths.unit(way)) / sigma) ** 2)
            for name, way, sigma, *_ in given["ups"]}
    still = [_resting(one["speed"]) for one in given["persons"]]
    rests = np.logical_or.reduce(still).sum() if still else 0
    sides = np.degrees(np.sin(np.radians(np.median(fov)))) * sure["lens"]
    counts = {who: int(one["read"].sum()) for who, one in zip(names, given["persons"])}
    doubts = [f"{who} was read in {n} of {b - a} frames: elsewhere the pose and the distance are a guess"
              for who, n in counts.items() if n < min(ENOUGH * given["fps"], (b - a) / 2)]
    if found["either"]:
        doubts.append("size and step cannot be told apart: another size than written, or a stand on something")
    wander = [np.where(one["read"], sigma, fit.UNSURE) for one, sigma in zip(given["persons"], sure["wander"])]
    return {"range": [a, b - 1], "upFrom": max(pull, key=pull.get),
            "levelFrom": "resting feet the film shows" if rests >= ENOUGH * given["fps"] else
            "the lowest points of the bodies (too few feet rest)",
            "sizes": "sized together with the floor" if len(names) > 1 else "nobody to compare",
            "lookDownDeg": round(float(np.degrees(np.arcsin(np.clip(up[2], -1, 1)))), 1),
            "sources": {name: value[1] for name, value in sources.items()},
            "degreesApart": {name: floors.angle(up, maths.unit(way)) for name, way, *_ in given["ups"]},
            "levelsCm": [round(float(level)) for level in found["levels"]],
            "settled": found["settled"], "doubts": doubts,
            "unsure": {"fovY": _finite(sides, 1), "upDeg": _finite(sure["up"], 1), "floorCm": _finite(sure["floor"], 1),
                       "size": {who: _finite(s, 3) for who, s in zip(names, sure["sizes"])},
                       "depthCm": {who: _finite(np.median(far * off), 1)
                                   for who, far, off in zip(names, found["depth"], wander)}}}

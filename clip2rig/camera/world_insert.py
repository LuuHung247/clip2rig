"""Cut-ins that interrupt one continuous view must not move the camera.

A super move in a fighting game, a portrait sliding over the stage: the picture
changes completely, but the viewer keeps looking at one screen. A run of shots
between A and B is such an insert when
  1. A and B show one place (a scene link, or a 2D match of A's end with B),
  2. the screen's own graphics (HUD) stay where they were from A, through every
     shot of the run, into B; without graphics A-X-A is shot and reverse shot
     and X is a real camera, and
  3. the run is short.
The inserted shots take the camera of A's end, moving on to B's start when that
differs. What was solved for them is kept in shot["insert"]["solved"].
"""

import math

import cv2
import numpy as np

from clip2rig.camera import geometry, overlay, schema
from clip2rig.camera.tracks import read_frames, work_size
from clip2rig.camera.world_place import FLAT_KINDS, Transform, turned

# Two measured cut-ins of one video lasted 0.5 s and 11.3 s.
INSERT_SECONDS = 15.
SAMPLES = 5              # frames looked at per shot
CELLS = (16, 9)
CELL_SHARE = .03         # of a cell's pixels that persist: the cell shows graphics
# Graphics must hold both the top and the bottom third: a subtitle or a channel
# logo alone is at one of them. Films measured 0 cells, game HUDs 3 and more.
BAND_CELLS = 3
BAR_EDGE = 11            # pixels: the hard edge of a black bar matches this far in
MOVED, TURNED, ZOOMED = .02, .5, .5     # shot units, degrees, degrees of view
WARNING = ("An insert inside one continuous camera take (shots {a} and {b}): the camera follows that take, "
           "movement measured inside the insert is not used.")
KEPT = ("kind", "confidence", "frames", "points", "gravity", "description", "world", "warnings")


def _span(shot):
    """Clean frames of a shot: (first, last)."""
    mixed = shot.get("transition") or {"in": 0, "out": 0}
    first, stop = shot["start"] + mixed["in"], shot["end"] - mixed["out"]
    return (first, stop - 1) if stop > first else (shot["start"], shot["end"] - 1)


def _samples(shot):
    return sorted({int(round(n)) for n in np.linspace(*_span(shot), SAMPLES)})


def candidates(shots, fps):
    """[(a, b)] positions in the shot list that could enclose an insert."""
    out = []
    for i, a in enumerate(shots):
        for j in range(i + 2, len(shots)):
            if shots[j]["start"] - a["end"] > INSERT_SECONDS * fps or any(s["kind"] == "blank" for s in shots[i + 1:j]):
                break
            if a["frames"] and shots[j]["frames"]:
                out.append((i, j))
    return out


def screens(video, info, shots):
    """{frame: overlay.Picture} of the sample frames of these shots."""
    width, height = work_size(info)
    small = (int(round(width * min(overlay.HEIGHT, height) / height / 2)) * 2, min(overlay.HEIGHT, height))
    wanted = sorted({n for shot in shots for n in _samples(shot)})
    return {n: overlay.Picture(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            for n, image in read_frames(video, info, [(n, n + 1) for n in wanted], small)}


def _black_bars(pictures):
    """Cinema bars and side bars of these frames with their edges. They stay put
    like a HUD but belong to the film's format; a frame that is dark for a moment
    or has a caption in a bar is outvoted by the others."""
    votes = np.mean([overlay.bars([p.grey]) for p in pictures], axis=0) >= .5
    return cv2.dilate(votes.astype(np.uint8), np.ones((2 * BAR_EDGE + 1,) * 2, np.uint8)) > 0


def _both_bands(mask):
    on = cv2.resize(mask.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA) > CELL_SHARE
    third = CELLS[1] // 3
    return int(on[:third].sum()) >= BAND_CELLS and int(on[-third:].sum()) >= BAND_CELLS


def one_screen(pictures, a, run, b):
    """Do graphics of A's end stay put through every shot of the run into B?"""
    last = [n for n in _samples(a) if n in pictures]
    if not last:
        return False
    before, after = pictures[last[-1]], False
    for n in _samples(b):
        if n in pictures:
            after = after | overlay.matching(before, pictures[n])
    if after is False:
        return False
    after &= ~_black_bars([pictures[n] for shot in (a, *run, b) for n in _samples(shot) if n in pictures])
    return all(
        any(_both_bands(overlay.matching(before, pictures[n]) & after) for n in _samples(x) if n in pictures)
        for x in run)


def find(shots, fps, pictures_of, same_place):
    """[(a, [run], b)] shots, nearest B first, never overlapping.

    pictures_of(shots) -> screens. same_place(a, b, run) -> bool."""
    pairs = candidates(shots, fps)
    if not pairs:
        return []
    needed = {k for i, j in pairs for k in range(i, j + 1)}
    pictures = pictures_of([shots[k] for k in sorted(needed)])
    found, taken = [], 0
    for i, j in pairs:                       # ordered by A, then by the nearest B
        if i < taken:
            continue
        a, run, b = shots[i], shots[i + 1:j], shots[j]
        if one_screen(pictures, a, run, b) and same_place(a, b, run):
            found.append((a, run, b))
            taken = j
    return found


def restored(shot):
    """A shot as solved, before it was held as an insert."""
    if "insert" not in shot:
        return shot
    solved = shot["insert"]["solved"]
    plain = {k: v for k, v in shot.items() if k not in ("insert", "world", *KEPT)}
    return {**plain, **{k: v for k, v in solved.items() if not (k == "world" and v is None)}}


def _pose(frame, space):
    """(position, quaternion, fovY) of a frame entry moved by (Transform, quat)."""
    transform, quat = space
    return transform.apply(frame["position"]), np.array(turned(quat, frame["rotation"])), frame["fovY"]


def _on_plane(pose, fov_y):
    """A pose that shows the plane z = 0 the same way through another lens: a
    flat view is judged by what it frames, not by zoom against distance."""
    position, rotation, fov = pose
    matrix = geometry.matrix_from_quat(rotation)
    ahead = -matrix[:, 2]
    if position[2] <= 0 or ahead[2] >= 0:
        return pose
    looked = position - ahead * position[2] / ahead[2]
    height = position[2] * geometry.distance_for(fov_y) / geometry.distance_for(fov)
    half = math.atan2(matrix[1, 0], matrix[0, 0]) / 2
    return np.array([looked[0], looked[1], height]), np.array([math.cos(half), 0., 0., math.sin(half)]), fov_y


def _path(start, stop, count, flat, template):
    """count frames from pose start towards pose stop; stop None holds start."""
    out = []
    for n in range(count):
        t = 0. if stop is None else (n + 1) / (count + 1)
        t = t * t * (3 - 2 * t)
        if t:
            position = start[0] * (1 - t) + stop[0] * t
            end = stop[1] if start[1] @ stop[1] >= 0 else -stop[1]
            rotation = start[1] * (1 - t) + end * t
            rotation = rotation / np.linalg.norm(rotation)
            fov = start[2] * (1 - t) + stop[2] * t
            planar = None
            if flat and template["planar"] and position[2] > 0:
                base = template["planar"]["scale"], template["fovY"], template["position"][2]
                zoom = base[0] * (geometry.distance_for(fov) * base[2]) / (geometry.distance_for(base[1]) * position[2])
                planar = position[0], position[1], zoom, 2 * math.atan2(rotation[3], rotation[0])
        else:
            position, rotation, fov = start
            stored = template["planar"]
            planar = None if stored is None else tuple(stored[k] for k in ("x", "y", "scale", "roll"))
        out.append((position, rotation, fov, planar))
    return out


def _space(shot):
    """(Transform, quaternion) from a shot's space to the world."""
    world = shot.get("world")
    if not world:
        return Transform(), [1., 0., 0., 0.]
    return (Transform(world["scale"], geometry.matrix_from_quat(world["rotation"]), world["position"]),
            world["rotation"])


def held(a, run, b):
    """The run's shots with the camera of A's end, towards B's start."""
    end = a["frames"][_span(a)[1] - a["start"]]
    begin = b["frames"][_span(b)[0] - b["start"]]
    (space_a, quat_a), (space_b, quat_b) = _space(a), _space(b)
    w, x, y, z = quat_a
    into_a = space_a.inverse().after(space_b), turned([w, -x, -y, -z], quat_b)
    start = (np.asarray(end["position"], float), np.asarray(end["rotation"], float), end["fovY"])
    stop = _pose(begin, into_a)
    flat = a["kind"] in FLAT_KINDS
    if flat:
        stop, seen = _on_plane(stop, start[2]), _on_plane(start, start[2])
    else:
        seen = start
    angle = math.degrees(2 * math.acos(min(1., abs(float(seen[1] @ stop[1])))))
    if (np.linalg.norm(stop[0] - seen[0]) <= MOVED and angle <= TURNED and abs(stop[2] - seen[2]) <= ZOOMED):
        stop = None
    total = sum(x["end"] - x["start"] for x in run)
    path = _path(start, stop, total, flat, end)
    note = WARNING.format(a=a["index"] + 1, b=b["index"] + 1)
    out, done = [], 0
    for shot in run:
        length = shot["end"] - shot["start"]
        frames = [schema.frame_entry(shot["start"] + n, position, rotation, fov, planar)
                  for n, (position, rotation, fov, planar) in enumerate(path[done:done + length])]
        done += length
        solved = {k: shot.get(k) for k in KEPT}
        quality, warnings = schema.without_roll(shot)     # said of the camera that is given up here
        if quality != (shot.get("quality") or {}):
            solved["quality"] = shot["quality"]
        new = {**shot, "kind": a["kind"], "confidence": "medium", "frames": frames, "points": [], "quality": quality,
               "gravity": a.get("gravity"), "description": None, "warnings": [*warnings, note],
               "insert": {"from": a["index"], "to": b["index"], "solved": solved}}
        if a.get("world"):
            new["world"] = a["world"]
        else:
            new.pop("world", None)
        out.append(new)
    return out


def hold(shots, inserts):
    """The shot list with every insert's shots replaced."""
    by_index = {s["index"]: s for s in shots}
    for a, run, b in inserts:
        changed = held(by_index[a["index"]], [by_index[x["index"]] for x in run], by_index[b["index"]])
        by_index.update({s["index"]: s for s in changed})
    return [by_index[s["index"]] for s in shots]

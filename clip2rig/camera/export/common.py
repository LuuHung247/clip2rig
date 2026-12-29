"""What every exporter needs: one finite camera per output frame, the shot
boundaries, and Euler angles that never spin the long way round.

Blank and failed shots hold the last solved camera (the first one, if the video
starts blank), so no format ever receives a gap or a NaN.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clip2rig.camera import geometry, schema
from clip2rig.camera.world_place import world_camera, world_points

# A video with no solved shot at all still exports: a still camera, 30 degrees.
# Timeline markers around the frames without a measured camera.
UNMEASURED_FROM, UNMEASURED_TO = "camera unmeasured", "end of unmeasured stretch"
FALLBACK_FOV = 30.
AXES = "xyz"
# Below this cosine the two outer axes are parallel and only their sum is known.
GIMBAL_LIMIT = 1 - 1e-9


@dataclass(frozen=True)
class Key:
    position: tuple
    rotation: tuple          # (w, x, y, z), camera-to-world
    fov_y: float             # degrees
    planar: dict | None = None


@dataclass(frozen=True)
class Clip:
    index: int
    start: int               # output frames, end exclusive
    end: int
    kind: str
    label: str
    points: tuple            # sparse scene points in this shot's space


def label_of(shot):
    """Marker text: the shot number and its one-sentence description."""
    summary = (shot.get("description") or {}).get("summary")
    return f"Shot {shot['index'] + 1} · {summary or shot['kind']}"


def camera_keys(doc):
    """One camera per frame, each in its shot's own space unless the document is in_world(): what
    every exporter writes, so the film and the quality check show the same. A frame that was not
    measured keeps the camera the solve has for it (states() says which these are); only a shot
    without a camera keeps the one before it, at the start of the video the first one."""
    solved = [f for shot in doc["shots"] for f in shot["frames"]]
    last = solved[0] if solved else {
        "position": [0, 0, geometry.distance_for(FALLBACK_FOV)], "rotation": [1, 0, 0, 0],
        "fovY": FALLBACK_FOV, "planar": None}
    keys = []
    for shot in doc["shots"]:
        for n in range(shot["end"] - shot["start"]):
            if shot["frames"]:
                last = shot["frames"][n]
            keys.append(Key(tuple(last["position"]), tuple(last["rotation"]), float(last["fovY"]),
                            last.get("planar")))
    return keys


def states(doc):
    """Per video frame: "measured"; "estimated", what the solve has for a frame it could not
    measure; "blended", no background was seen at all, so the camera is blended between frames that
    show some on both sides; "held", the camera of another frame is repeated (such a stretch with one
    side only, a shot without a camera, or the start of a reused move before its first measured
    frame). A shot in which no frame shows background is as solved."""
    found = []
    for shot in doc["shots"]:
        frames = shot["frames"]
        if not frames:
            found += ["held"] * (shot["end"] - shot["start"])
            continue
        mixed = shot.get("transition") or {"in": 0, "out": 0}
        # the ends a blend can have: clean frames only, mixed ones are carried on from them
        seen = [n for n in range(mixed["in"], len(frames) - mixed["out"]) if frames[n].get("observed", True)]
        found += ["measured" if frame.get("valid", True) else
                  "held" if frame.get("held") else
                  "estimated" if frame.get("observed", True) or not seen else
                  "blended" if seen[0] < n < seen[-1] else "held"
                  for n, frame in enumerate(frames)]
    return found


def unmeasured_spells(doc, shot=None):
    """[(start, end)), end exclusive, of the frames without a measured camera: of the whole video,
    or of one shot renumbered from 0."""
    found = states(doc)
    if shot is not None:
        found = found[doc["shots"][shot]["start"]:doc["shots"][shot]["end"]]
    flags = np.r_[False, [state != "measured" for state in found], False]
    edges = np.flatnonzero(np.diff(flags))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def marks(doc, shot=None):
    """[(frame, text)] for a timeline: where the unmeasured stretches begin and end."""
    count = doc["frameCount"] if shot is None else doc["shots"][shot]["end"] - doc["shots"][shot]["start"]
    return [mark for start, end in unmeasured_spells(doc, shot)
            for mark in ((start, UNMEASURED_FROM), (end, UNMEASURED_TO)) if mark[0] < count]


def unmeasured_note(doc, shot=None, room=600, first=1, counted="counted from 1"):
    """The sentence that goes along with a file, the first frame called `first` (1: as on screen);
    "" if every frame is measured."""
    spells = unmeasured_spells(doc, shot)
    listed, used = [], 0
    for start, end in spells:
        text = f"{start + first}" + (f"-{end - 1 + first}" if end > start + 1 else "")
        if used + len(text) > room:
            listed.append(f"and {len(spells) - len(listed)} more stretches")
            break
        listed.append(text)
        used += len(text) + 2
    if not spells:
        return ""
    return (f"The camera could not be measured at frames {', '.join(listed)} ({counted}): there it is estimated, interpolated "
        "or held, not measured.")


def in_world(doc):
    """The document with every linked shot's cameras and points moved into the
    shared world (world.py); shots without "world" are unchanged."""
    shots = []
    for shot in doc["shots"]:
        if shot.get("world"):
            frames = []
            for frame in shot["frames"]:
                position, rotation, _ = world_camera(shot, frame)
                frames.append({**frame, "position": position, "rotation": rotation})
            shot = {**shot, "frames": frames, "points": world_points(shot, shot["points"]).tolist()}
        shots.append(shot)
    return {**doc, "shots": shots}


def timeline(doc, shot=None, world=None):
    """(keys, clips). shot None is the whole video; an index is that shot alone,
    renumbered from output frame 0. world: cameras in the space all shots share;
    by default for the whole video, not for a single shot."""
    schema.validate(doc)
    if world if world is not None else shot is None:
        doc = in_world(doc)
    shots = doc["shots"]
    if shot is not None and not 0 <= shot < len(shots):
        raise schema.CameraError(f"The video has no shot {shot}.")
    keys = camera_keys(doc)
    chosen = shots if shot is None else [shots[shot]]
    offset = chosen[0]["start"]
    clips = [Clip(s["index"], s["start"] - offset, s["end"] - offset, s["kind"], label_of(s),
                  tuple(tuple(p) for p in s["points"])) for s in chosen]
    return keys[offset:chosen[-1]["end"]], clips


def spread(points, cap):
    """At most cap points, evenly spaced through the list."""
    if len(points) <= cap:
        return list(points)
    return [points[int(i)] for i in np.linspace(0, len(points) - 1, cap).round()]


def axis_matrix(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    i, j = (AXES.index(axis) + 1) % 3, (AXES.index(axis) + 2) % 3
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[j, i], m[i, j] = s, -s
    return m


def euler_matrix(angles, order):
    """R = R_order[0](angles[0]) @ R_order[1](angles[1]) @ R_order[2](angles[2])."""
    return (axis_matrix(order[0], angles[0]) @ axis_matrix(order[1], angles[1])
            @ axis_matrix(order[2], angles[2]))


def _decompose(matrix, order, previous):
    i, j, k = (AXES.index(a) for a in order)
    parity = 1. if (j - i) % 3 == 1 else -1.
    sine = float(np.clip(parity * matrix[i, k], -1, 1))
    b = math.asin(sine)
    if abs(sine) > GIMBAL_LIMIT:
        c = previous[2]
        rest = matrix @ axis_matrix(order[2], c).T @ axis_matrix(order[1], b).T
        p, q = (i + 1) % 3, (i + 2) % 3
        return math.atan2(rest[q, p], rest[p, p]), b, c
    return (math.atan2(-parity * matrix[j, k], matrix[k, k]), b,
            math.atan2(-parity * matrix[i, j], matrix[i, i]))


def _near(value, previous):
    return previous + (value - previous + math.pi) % math.tau - math.pi


def euler_track(rotations, order, starts=(0,)):
    """(T, 3) radians, continuous inside each shot: of the two solutions and all
    their full turns, the one closest to the previous frame."""
    out, previous = [], (0., 0., 0.)
    for n, quat in enumerate(rotations):
        if n in starts:
            previous = (0., 0., 0.)
        a, b, c = _decompose(geometry.matrix_from_quat(quat), order, previous)
        choices = [[_near(v, p) for v, p in zip(option, previous)]
                   for option in ((a, b, c), (a + math.pi, math.pi - b, c + math.pi))]
        previous = min(choices, key=lambda o: sum(abs(v - p) for v, p in zip(o, previous)))
        out.append(previous)
    return np.array(out)


def continuous_quats(quats):
    out = [np.asarray(quats[0], float)]
    for q in quats[1:]:
        q = np.asarray(q, float)
        out.append(q if np.dot(q, out[-1]) >= 0 else -q)
    return out


def write_atomic(output, data):
    """Readers never see a half-written export."""
    output = Path(output)
    staged = output.with_name(output.name + ".build")
    staged.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    staged.replace(output)
    return output

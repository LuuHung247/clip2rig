"""What a motion document promises to a file written from it.

A check looks at every video frame and, for formats that are read by time, at
the half frame before each cut, where the old picture must still hold.
"""

import re
from dataclasses import dataclass

import numpy as np

from clip2rig.interchange.readback import maths

# A shorter absence is a tracking gap: the character stays (FORMAT.md, "present").
HIDE_SECONDS = .5
# The still camera of a file whose video has no solved shot (FORMAT.md).
STILL_FOV = 30.


@dataclass(frozen=True)
class Person:
    id: str
    label: str
    names: tuple        # joint names of the document
    bones: tuple        # the name an adapter gives each joint: its bone, else its name
    parents: tuple      # joint index or None
    screen: np.ndarray  # (T, J, 2)
    shown: np.ndarray   # (T,)
    states: tuple       # one list per joint
    present: tuple
    fixed: bool         # bones keep their length, so size changes are lost without position keys
    head: np.ndarray | None     # (T, 2) middle of the head
    radius: np.ndarray | None   # (T,) its radius
    guessed: np.ndarray         # (T, J) bones, by their end joint, drawn as a guess
    reviewed: bool              # then a joint that is missing sets no bone's one length
    held: np.ndarray | None = None      # (T,) absent for a moment, the pose kept and said so


@dataclass(frozen=True)
class Promise:
    width: int
    height: int
    fps: float
    count: int
    people: tuple
    camera: tuple | None    # (position (T, 3), rotation (T, 3, 3), fovY (T,))
    edges: tuple            # [0, every cut and shot start, frameCount]
    at: np.ndarray          # the moments looked at, in frames
    of: np.ndarray          # the video frame each of them must show
    shot_ends: tuple | None     # where the camera's shots end
    glides: np.ndarray          # cuts the camera goes on over: the characters must still not glide
    solved: int | None = None       # a download of one shot: the frames measured in it

    @property
    def aspect(self):
        return self.width / self.height


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_-]", "_", name) or "joint"


def shown(present, fps, held=()):
    """held: frames hidden however short their absence is (docs/interchange/FORMAT.md)."""
    out = np.ones(len(present), bool)
    start = None
    for t, here in enumerate([*present, True]):
        if not here:
            start = t if start is None else start
        elif start is not None:
            out[start:t] = t - start < HIDE_SECONDS * fps
            start = None
    out[list(held)] = False
    return out


def _world(shot, frame):
    """(position, rotation matrix, fovY) of a frame entry in the world all shots share."""
    position, rotation = np.array(frame["position"], float), maths.quat_matrix(frame["rotation"])
    world = shot.get("world")
    if world:
        turn = maths.quat_matrix(world["rotation"])
        position, rotation = world["scale"] * turn @ position + world["position"], turn @ rotation
    return position, rotation, float(frame["fovY"])


def camera_track(camera):
    """One camera per video frame: the one the solve has for it, measured or not. A shot with
    none holds the camera before it (at the start of the video, the first)."""
    measured = [(shot, frame) for shot in camera["shots"] for frame in shot["frames"]]
    last = _world(*measured[0]) if measured else (
        np.array([0, 0, 1 / np.tan(np.radians(STILL_FOV) / 2)]), np.eye(3), STILL_FOV)
    out = []
    for shot in camera["shots"]:
        for n in range(shot["end"] - shot["start"]):
            if shot["frames"]:
                last = _world(shot, shot["frames"][n])
            out.append(last)
    return tuple(np.array([row[i] for row in out]) for i in range(3))


def _person(character, fps):
    joints = character["joints"]
    index = {j["name"]: i for i, j in enumerate(joints)}
    head, radius = character.get("headCenter"), character.get("headRadius")
    return Person(
        character["id"], character["label"], tuple(j["name"] for j in joints),
        tuple(j["bone"] or j["name"] for j in joints),
        tuple(None if j["parent"] is None else index[j["parent"]] for j in joints),
        np.stack([np.asarray(character["positions"][j["name"]], float) for j in joints], 1),
        shown(character["present"], fps, (*character.get("heldByOther", ()), *character.get("keptAbsent", ()))),
        tuple(character["states"][j["name"]] for j in joints),
        tuple(character["present"]), character["boneLengths"] != "foreshortened",
        None if head is None else np.asarray(head, float),
        None if head is None or radius is None else np.asarray(radius, float),
        _guessed(character), bool(character.get("reviewed")),
        shown(character["present"], fps, (*character.get("heldByOther", ()), *character.get("keptAbsent", ())))
        & ~np.asarray(character["present"], bool))


def _guessed(character):
    empty = [False] * len(character["present"])
    marked = character.get("drawAsGuess", {})
    return np.array([marked.get(j["name"], empty) for j in character["joints"]], bool).T


def promise(doc):
    count = doc["frameCount"]
    shot_starts = [s["start"] for s in doc["camera"]["shots"]] if doc["camera"] else []
    edges = tuple(sorted({0, count, *doc["cuts"], *shot_starts}))
    # A camera that does not cut there may still move, so only shared cuts are looked at between frames.
    held = [t for t in edges[1:-1] if not doc["camera"] or t in shot_starts]
    return Promise(
        doc["width"], doc["height"], float(doc["fps"]), count,
        tuple(_person(c, doc["fps"]) for c in doc["characters"]),
        camera_track(doc["camera"]) if doc["camera"] else None, edges,
        np.r_[np.arange(count), np.array(held, float) - .5],
        np.r_[np.arange(count), np.array(held, int) - 1].astype(int),
        tuple(s["end"] for s in doc["camera"]["shots"]) if doc["camera"] else None,
        np.array([t for t in edges[1:-1] if t not in held], int))


def camera_promise(camera, shot=None):
    """What a download from the camera tab holds: the whole video, or one shot
    renumbered from 0 and kept in its own space."""
    shots, solved = camera["shots"], None
    if shot is None:
        track, edges = camera_track(camera), [0, *(s["end"] for s in shots)]
    else:
        alone = {**camera, "shots": [{**s, "world": None} for s in shots]}
        start, end, solved = shots[shot]["start"], shots[shot]["end"], len(shots[shot]["frames"])
        track, edges = tuple(part[start:end] for part in camera_track(alone)), [0, end - start]
    count = edges[-1]
    return Promise(camera["width"], camera["height"], float(camera["fps"]), count, (), track, tuple(edges),
                   np.arange(count, dtype=float), np.arange(count), tuple(edges[1:]), np.array([], int), solved)

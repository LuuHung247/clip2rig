"""Use the camera move of one shot again, on other animation.

Works on camera.json, before any tool is involved, so every exporter gets the
same adjusted move: another length or frame rate, a weaker or stronger move,
or the mirror image. onto() starts the move from a camera that is already there.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from clip2rig.camera import geometry, schema
from clip2rig.camera.describe import describe_shot

MAX_STRENGTH = 5.
MAX_FRAMES = 100_000
FOV_LIMITS = (1., 170.)
FLAT = ("planar", "static")


def _rotations(quats):
    return Rotation.from_quat(np.asarray(quats, float)[:, [1, 2, 3, 0]])     # scipy: w last


def _quats(rotations):
    return rotations.as_quat()[:, [3, 0, 1, 2]]


def _resample(shot, times):
    """(positions, rotations, log tan(fov/2), valid, observed) at these times over the shot.
    The move is the one the solve has, measured or not; a new frame is valid only between two
    measured ones."""
    frames = shot["frames"]
    last = len(frames) - 1
    index = np.arange(len(frames))
    positions = np.array([f["position"] for f in frames])
    lens = np.log(np.tan(np.radians([f["fovY"] for f in frames]) / 2))
    rotations = _rotations([f["rotation"] for f in frames])
    turned = Slerp(index, rotations)(times) if last else rotations[np.zeros(len(times), int)]
    before, after = np.floor(times + 1e-9).astype(int), np.ceil(times - 1e-9).astype(int)
    valid, observed = (np.array([f.get(key, True) for f in frames]) for key in ("valid", "observed"))
    return (np.stack([np.interp(times, index, column) for column in positions.T], 1),
            turned, np.interp(times, index, lens), valid[before] & valid[after],
            observed[before] | observed[after])


def _scaled(positions, rotations, lens, strength):
    """Every step of the move times strength, taken in the camera's own axes: half
    of an orbit is a shorter orbit around the same subject, not a different path."""
    turns = (rotations[:-1].inv() * rotations[1:]).as_rotvec()
    middle = rotations[:-1] * Rotation.from_rotvec(turns / 2)      # an arc's chord is square to its middle
    steps = middle.inv().apply(np.diff(positions, axis=0)) * strength
    turns = turns * strength
    current, place = rotations[0], positions[0]
    out_r, out_p = [current], [place]
    for step, turn in zip(steps, turns):
        place = place + (current * Rotation.from_rotvec(turn / 2)).apply(step)
        current = current * Rotation.from_rotvec(turn)
        out_r.append(current)
        out_p.append(place)
    return np.array(out_p), Rotation.concatenate(out_r), lens[0] + (lens - lens[0]) * strength


def _anchored(positions, rotations, lens, strength, a):
    """_scaled() about frame a, which stays where it is."""
    moved, turned, seen = _scaled(positions, rotations, lens, strength)
    if not a:
        return moved, turned, seen
    back = rotations[a] * turned[a].inv()
    return positions[a] + back.apply(moved - moved[a]), back * turned, seen + lens[a] - seen[a]


def _bridged(frames):
    """The frames with every unmeasured one interpolated between the measured ones, held at the ends."""
    good = np.array([n for n, f in enumerate(frames) if f["valid"]])
    if len(good) in (0, len(frames)):
        return frames
    index = np.arange(len(frames))
    times = np.clip(index, good[0], good[-1])
    positions, fov = (np.array([frames[n][key] for n in good], float) for key in ("position", "fovY"))
    rotations = _rotations([frames[n]["rotation"] for n in good])
    turned = Slerp(good, rotations)(times) if len(good) > 1 else rotations[np.zeros(len(index), int)]
    lens = np.interp(times, good, np.log(np.tan(np.radians(fov) / 2)))
    places = np.stack([np.interp(times, good, column) for column in positions.T], 1)
    return [{**f, "position": places[n], "rotation": _quats(turned[n:n + 1])[0],
             "fovY": math.degrees(2 * math.atan(math.exp(lens[n])))} for n, f in enumerate(frames)]


def _strengthened(shot, every, strength, a):
    """(positions, rotations, lens) of the move times strength. It is built on the measured frames
    alone, so that no estimate between them decides where they land; an unmeasured frame then differs
    from that by what the solve says, times strength."""
    positions, rotations, lens = _resample(shot, every)[:3]
    base = _resample({**shot, "frames": _bridged(shot["frames"])}, every)[:3]
    moved, turned, seen = _anchored(*base, strength, a)
    off = Rotation.from_rotvec((base[1].inv() * rotations).as_rotvec() * strength)
    shift = (turned * base[1].inv()).apply(positions - base[0]) * strength
    return moved + shift, turned * off, seen + (lens - base[2]) * strength


def _planar(position, quat, fov_y, distance):
    return (position[0], position[1], 1 / (distance * math.tan(math.radians(fov_y) / 2)),
            2 * math.atan2(quat[3], quat[0]))


def adapt(doc, shot, frames=None, fps=None, strength=1., mirror=False):
    """A camera.json holding only this shot's move, starting at frame 0. frames:
    output length; without it the move keeps its duration in seconds."""
    schema.validate(doc)
    if not 0 <= shot < len(doc["shots"]):
        raise schema.CameraError(f"The shot must be from 0 to {len(doc['shots']) - 1}.")
    source = doc["shots"][shot]
    if not source["frames"]:
        raise schema.CameraError(f"The camera of shot {shot + 1} is not solved, so it cannot be reused.")
    if not (math.isfinite(strength) and 0 <= strength <= MAX_STRENGTH):
        raise schema.CameraError(f"Strength must be from 0 to {MAX_STRENGTH:g}.")
    fps = float(doc["fps"] if fps is None else fps)
    if not (math.isfinite(fps) and fps > 0):
        raise schema.CameraError("Invalid frames per second.")
    count = round(len(source["frames"]) / doc["fps"] * fps) if frames is None else frames
    count = max(1, count) if frames is None else count
    if not 1 <= count <= MAX_FRAMES:
        raise schema.CameraError(f"The number of frames must be from 1 to {MAX_FRAMES}.")

    # The move hangs on its first measured frame: what the solve says before it is an estimate, and
    # must not decide where the measured frames land.
    origin = next((n for n, f in enumerate(source["frames"]) if f["valid"]), 0)
    last = len(source["frames"]) - 1
    times = np.linspace(0, last, count) if count > 1 else np.zeros(1)
    every = np.union1d(times, [origin]) if origin else times
    kept, a = np.searchsorted(every, times), int(np.searchsorted(every, origin))
    positions, rotations, lens, valid, observed = _resample(source, every)
    if strength != 1:
        positions, rotations, lens = _strengthened(source, every, strength, a)
    quats, points, gravity = _quats(rotations), np.array(source["points"], float).reshape(-1, 3), source["gravity"]
    if mirror:
        positions, points = positions * [-1, 1, 1], points * [-1, 1, 1]
        quats = quats * [1, 1, -1, -1]
        gravity = gravity and {**gravity, "up": [-gravity["up"][0], *gravity["up"][1:]]}
    fov = np.clip(np.degrees(2 * np.arctan(np.exp(lens))), *FOV_LIMITS)
    flat = source["kind"] in FLAT
    # Before the first measured frame nothing says how the camera moved: it stays where the move starts,
    # so onto() leaves the given camera alone until the measured move begins.
    lead = int(np.sum(times < origin))
    kept[:lead] = a
    entries = [schema.frame_entry(n, positions[t], quats[t], fov[t], valid=valid[t] and n >= lead,
                                  observed=observed[t],
                                  planar=_planar(positions[t], quats[t], fov[t], positions[a][2]) if flat else None)
               for n, t in enumerate(kept)]
    entries[:lead] = [{**entry, "held": True} for entry in entries[:lead]]
    info = {"width": doc["width"], "height": doc["height"], "fps": fps, "frameCount": count}
    made = schema.shot_entry(0, 0, count, source["kind"], entries, source["solver"], source["confidence"],
                             source["quality"], source["warnings"], gravity, points=points)
    size = (source.get("description") or {}).get("size")
    if "depthWindow" in source:
        made["depthWindow"] = source["depthWindow"]
    made["description"] = {**describe_shot(made, info), "size": size}
    return schema.document(info, [made], source=doc["source"])


def onto(doc, position, rotation, fov_y):
    """(positions, quats, fovs) of a one-shot document replayed from an existing camera.

    The first frame shows the plane z = 0 as that camera does, and the move then
    crosses the picture as in the video. A 2D move keeps the lens it finds. A turning
    or travelling one brings its own, with the camera moved along its axis to hold the
    framing: with another lens an orbit would no longer circle the subject."""
    shot = doc["shots"][0]
    frames = shot["frames"]
    base, start = _rotations([rotation])[0], np.asarray(position, float)
    forward = base.apply([0, 0, -1])
    half = math.tan(math.radians(fov_y) / 2)
    distance = -start[2] / forward[2] if start[2] > 0 and forward[2] < -.1 else 1 / half
    turns = _rotations([f["rotation"] for f in frames])
    places = np.array([f["position"] for f in frames])
    lens = np.tan(np.radians([f["fovY"] for f in frames]) / 2)
    height = distance * half                 # half the picture's height at the plane, world units
    if shot["kind"] in FLAT:
        lens = lens * half / lens[0]
    else:
        start = start + forward * (distance - height / lens[0])
    first = turns[0].inv()
    positions = start + base.apply(first.apply(places - places[0]) * height)
    return positions, _quats(base * first * turns), np.clip(np.degrees(2 * np.arctan(lens)), *FOV_LIMITS)

"""camera.json: the camera of a whole video, one independent solution per shot."""

import json
import math
from pathlib import Path

VERSION = 1
# blank: nothing to solve (black, title card). static: locked-off camera.
# planar: 2D pan/zoom/roll (cartoons, sprite games, flat scenes).
# rotation: tripod-style pan/tilt/roll/zoom. full3d: the camera travels.
KINDS = ("blank", "static", "planar", "rotation", "full3d", "failed")
CONFIDENCE = ("high", "medium", "low", "none")
WORLD_METHODS = ("scene", "subject", "none")


# What a solve says about its roll (extract.py). Every one of these belongs to the
# camera it was measured on, see without_roll.
ROLL_CONFLICT = ("The solved camera roll is off by up to {:.0f}° from the horizon read from single frames: "
                 "the camera path may be drifting round, check this shot. Note: with a strong roll "
                 "(above about 45°) the horizon reading itself is not reliable either.")
ROLL_PARTED = ("The camera of this shot needs a look: within the shot, the solved roll drifts by up to {:.0f}° "
               "from the horizon read from single frames. The camera is exported as solved, not corrected.")
ROLL_PARTLY = ("Note: the camera roll could only be compared on {}/{} pictures, within frames {}–{}; "
               "the rest is not checked.")
ROLL_SPAN_UNCHECKED = ("Note: the camera roll was not compared over the whole shot, because not enough frames "
                       "had a horizon that could be read reliably.")
ROLL_WITNESS_FAILED = ("Note: comparing the camera roll over the whole shot failed, "
                       "so it was not compared.")
ROLL_UNCHECKED = "Note: the camera roll was not checked, because the picture has no horizon that can be read reliably."
ROLL_NO_READER = ("Note: the camera roll was not checked, because this machine has no GeoCalib model "
                  "(reads the horizon).")
ROLL_CHOSE_3D = ("Using the 3D solve: the horizon in the picture shows that the 2D solve rolls the camera wrongly "
                 "(camera tilted up or down while panning).")
ROLL_NOTES = (ROLL_CHOSE_3D, ROLL_CONFLICT, ROLL_PARTED, ROLL_PARTLY, ROLL_SPAN_UNCHECKED, ROLL_WITNESS_FAILED, ROLL_UNCHECKED,
              ROLL_NO_READER)


class CameraError(ValueError):
    pass


def without_roll(shot):
    """(quality, warnings) of a shot with everything about its camera's roll left out."""
    starts = tuple(note.split("{")[0] for note in ROLL_NOTES)
    solves = ("explained", "otherSolve")        # numbers of the solves of that camera
    return ({key: value for key, value in (shot.get("quality") or {}).items()
             if not key.startswith("roll") and key not in solves},
            [note for note in shot["warnings"] if not note.startswith(starts)])


def frame_entry(frame, position, rotation, fov_y, planar=None, valid=True, observed=True):
    """planar = (x, y, scale, roll) in screen units: exact for planar and static
    shots, the best 2D approximation at the reference plane for the others.
    valid False: the camera of this frame was not measured. "observed": false is
    written only where the solve saw no background at all in the frame."""
    return {**({} if observed else {"observed": False}), "frame": int(frame), "valid": bool(valid),
            "position": [round(float(v), 6) for v in position],
            "rotation": [round(float(v), 8) for v in rotation],
            "fovY": round(float(fov_y), 5),
            "planar": None if planar is None else
            dict(zip(("x", "y", "scale", "roll"), (round(float(v), 6) for v in planar)))}


def shot_entry(index, start, end, kind, frames=(), solver=None, confidence="none",
               quality=None, warnings=(), gravity=None, description=None, points=(), transition=None):
    """end is exclusive. gravity: {"up": [x, y, z] in shot space, "confidence"}.
    description: shot size, angle and movement labels. points: sparse static
    scene points [x, y, z] in shot space, for reference geometry in exports.
    transition: (in, out), frames at either end mixed with the neighbouring shot.
    A solve adds "depthWindow": {"frames": read at once by the depth network or
    null when it did not run, "halved": bool, "noRoom": a 3D solve was not tried
    for lack of room}; absent means unknown.
    Shots linked by world.py also carry "world", and cut-ins that keep the camera
    of the view they interrupt carry "insert", see docs/camera/WORLD.md."""
    extra = {"transition": {"in": int(transition[0]), "out": int(transition[1])}} if transition and any(transition) else {}
    return {**extra, "index": int(index), "start": int(start), "end": int(end), "kind": kind, "solver": solver,
            "confidence": confidence, "quality": quality or {}, "warnings": list(warnings),
            "gravity": gravity, "description": description,
            "points": [[round(float(v), 4) for v in p] for p in points], "frames": list(frames)}


def blend(previous, shot):
    """(first, end) of the mixed frames around the boundary of two shots, or None for a hard cut."""
    before = (previous.get("transition") or {}).get("out", 0)
    after = (shot.get("transition") or {}).get("in", 0)
    return (shot["start"] - before, shot["start"] + after) if before or after else None


def carries_on(previous, shot):
    """Whether the boundary only marks where the solver starts or stops having
    a camera: the pictures mix there and one side was not solved, so nothing
    says the take changed. Two solved cameras have their own spaces and stay apart."""
    kinds = (previous["kind"], shot["kind"])
    return blend(previous, shot) is not None and "failed" in kinds and "blank" not in kinds


def cut_starts(shots):
    """First frame of every shot that begins with a cut."""
    return [shot["start"] for previous, shot in zip(shots, shots[1:]) if not carries_on(previous, shot)]


def scene_numbers(shots):
    """The number people are shown for every shot: it does not move on where the
    take only carries on."""
    numbers = [1]
    for previous, shot in zip(shots, shots[1:]):
        numbers.append(numbers[-1] + (not carries_on(previous, shot)))
    return numbers[:len(shots)]


def document(info, shots, source=None):
    return validate({"version": VERSION, "source": source, "width": info["width"], "height": info["height"],
                     "fps": info["fps"], "frameCount": info["frameCount"], "shots": list(shots)})


def full_card(shot):
    """Whether a full card changed what the shot's solve could do. A shot without
    "depthWindow" is from an older solve: unknown, not reported."""
    window = shot.get("depthWindow") or {}
    return bool(window.get("halved") or window.get("noRoom"))


def halved_shots(doc):
    """Indices of the shots solved on a full card, worth solving again."""
    return [shot["index"] for shot in doc["shots"] if full_card(shot)]


def halved_note(doc):
    """What to tell along with a file made from this camera, else ""."""
    shots = halved_shots(doc)
    if not shots:
        return ""
    return (f"The camera of shot {', '.join(str(n + 1) for n in shots)} was solved while the GPU was full and may differ on a new run. "
        "Solve the camera again.")


def _check_extras(shot):
    mixed = shot.get("transition") or {"in": 0, "out": 0}
    if min(mixed["in"], mixed["out"]) < 0 or mixed["in"] + mixed["out"] > shot["end"] - shot["start"]:
        raise CameraError(f"Shot {shot['index']} has an invalid transition.")
    world = shot.get("world")
    if world is None:
        return
    values = [world["scale"], *world["rotation"], *world["position"]]
    if (not all(math.isfinite(v) for v in values) or world["scale"] <= 0
            or abs(sum(v * v for v in world["rotation"]) - 1) > 1e-4 or world["method"] not in WORLD_METHODS
            or world["confidence"] not in CONFIDENCE):
        raise CameraError(f"Shot {shot['index']} has an invalid position in the shared world.")


def validate(doc):
    """Raise CameraError unless the document is complete and finite."""
    if doc.get("version") != VERSION:
        raise CameraError("Unsupported camera.json version.")
    expected = 0
    for shot in doc["shots"]:
        if shot["start"] != expected or shot["end"] <= shot["start"]:
            raise CameraError(f"Shot {shot['index']} does not follow on from the previous shot.")
        expected = shot["end"]
        if shot["kind"] not in KINDS or shot["confidence"] not in CONFIDENCE:
            raise CameraError(f"Shot {shot['index']} has an unknown kind or confidence.")
        _check_extras(shot)
        solved = shot["kind"] not in ("blank", "failed")
        numbers = [f["frame"] for f in shot["frames"]]
        if solved and numbers != list(range(shot["start"], shot["end"])):
            raise CameraError(f"Shot {shot['index']} is missing frames.")
        if not solved and numbers:
            raise CameraError(f"Shot {shot['index']} must not have a camera.")
        for f in shot["frames"]:
            values = [*f["position"], *f["rotation"], f["fovY"], *(f["planar"] or {}).values()]
            if not all(math.isfinite(v) for v in values) or not 0 < f["fovY"] < 179:
                raise CameraError(f"Frame {f['frame']} has an invalid camera.")
            if abs(sum(v * v for v in f["rotation"]) - 1) > 1e-4:
                raise CameraError(f"Frame {f['frame']} has a quaternion that is not normalised.")
    if expected != doc["frameCount"]:
        raise CameraError("The shots do not cover the whole video.")
    return doc


def save(doc, path):
    path = Path(path)
    staged = path.with_suffix(".build")
    staged.write_text(json.dumps(validate(doc), separators=(",", ":"), allow_nan=False, ensure_ascii=False), encoding="utf-8")
    staged.replace(path)


def load(path):
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))

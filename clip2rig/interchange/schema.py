"""motion.json: every character and the camera of one video, for any tool.

Positions are screen units (camera/geometry.py): image centre (0, 0), y up,
half the image height is 1. Frames count from 0. docs/interchange/FORMAT.md
describes every field for people who write an importer without this package.
"""

import json
import math
import re
from pathlib import Path

from clip2rig.camera import schema as camera_schema

FORMAT, VERSION = "clip2rig.motion", 1
FORMER = "rig-studio.motion"    # what documents stored before the rename say
# measured: seen in the video. inferred: filled from neighbours or the body
# model. missing: nothing known, the position only keeps the pose continuous.
STATES = ("measured", "inferred", "missing")
# fixed: bones keep their rest length and `scale` carries the size on screen.
# measured: bones stretch as the 2D joints do and scale is 1.
# foreshortened: rest holds the true lengths, and each bone shows the share
# `lengthFactors` of rest x scale (a limb pointing at the camera is short).
BONE_LENGTHS = ("fixed", "measured", "foreshortened")
# What the bone ending at a joint is, in the words Moho rigs use.
# Joints of other creatures or props use None.
BONES = ("hip", "spine", "neck", "head", *(f"{name}_{side}" for name in (
    "shoulder", "upper_arm", "forearm", "hand", "hip", "thigh", "shin", "foot") for side in "LR"))
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,40}\Z")     # not $, which lets a line break end the id


class MotionError(ValueError):
    pass


def _finite(values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _check_joints(name, joints):
    seen = set()
    for joint in joints:
        if joint["name"] in seen:
            raise MotionError(f"{name}: joint {joint['name']} is repeated.")
        if joint["parent"] is None and seen:
            raise MotionError(f"{name}: only the first joint may be the root.")
        if joint["parent"] is not None and joint["parent"] not in seen:
            raise MotionError(f"{name}: the parent must come before {joint['name']}.")
        if joint["bone"] is not None and joint["bone"] not in BONES:
            raise MotionError(f"{name}: unknown bone name {joint['bone']}.")
        if len(joint["rest"]) != 2 or not _finite(joint["rest"]):
            raise MotionError(f"{name}: the rest pose of {joint['name']} is not valid.")
        seen.add(joint["name"])
    if not seen:
        raise MotionError(f"{name}: there are no joints.")
    return seen


def _check_factors(character, joints, count):
    """One positive factor per frame for every bone of a foreshortened character."""
    if character["boneLengths"] != "foreshortened":
        return
    ends = {j["name"] for j in character["joints"] if j["parent"] is not None}
    factors = character["lengthFactors"]
    if set(factors) != ends or any(len(v) != count or not _finite(v) or min(v) <= 0 for v in factors.values()):
        raise MotionError(f"{character['id']}: lengthFactors is not valid.")


def _check_character(character, count):
    name = character["id"]
    if not SAFE_ID.match(name):
        raise MotionError(f"Character ID is not valid: {name!r}.")
    joints = _check_joints(name, character["joints"])
    if character["boneLengths"] not in BONE_LENGTHS:
        raise MotionError(f"{name}: unknown boneLengths.")
    if set(character["positions"]) != joints or set(character["states"]) != joints:
        raise MotionError(f"{name}: data does not match the joint list.")
    columns = [*character["positions"].values(), *character["states"].values(),
               character["present"], character["scale"], character["facing"]]
    if any(len(column) != count for column in columns):
        raise MotionError(f"{name}: frames are missing.")
    for joint in joints:
        if any(len(p) != 2 or not _finite(p) for p in character["positions"][joint]):
            raise MotionError(f"{name}: position of {joint} is not valid.")
        if not set(character["states"][joint]) <= set(STATES):
            raise MotionError(f"{name}: state of {joint} is not valid.")
    _check_factors(character, joints, count)
    for field, allowed in (("missingReason", (None, "outside", "unread")), ("drawAsGuess", (True, False))):
        columns = character.get(field, {})
        if not set(columns) <= joints or any(len(v) != count or not all(x in allowed for x in v)
                                             for v in columns.values()):
            raise MotionError(f"{name}: {field} is not valid.")
    for field in ("heldByOther", "rebuilt", "keptAbsent"):
        if not all(type(t) is int and 0 <= t < count for t in character.get(field, ())):
            raise MotionError(f"{name}: {field} is not valid.")
    centre = character.get("headCenter")
    if centre is not None and (len(centre) != count or any(len(p) != 2 or not _finite(p) for p in centre)):
        raise MotionError(f"{name}: head centre is not valid.")
    states = character.get("headState")
    if states is not None and (centre is None or len(states) != count or not set(states) <= set(STATES)):
        raise MotionError(f"{name}: headState is not valid.")
    radius = character.get("headRadius")
    if radius is not None and (len(radius) != count or not _finite(radius) or min(radius) <= 0):
        raise MotionError(f"{name}: head size is not valid.")
    if not _finite(character["scale"]) or min(character["scale"]) <= 0:
        raise MotionError(f"{name}: scale must be positive.")
    if not _finite(v for v in character["facing"] if v is not None):
        raise MotionError(f"{name}: facing is not valid.")


def _check_ranges(doc, name, keys, count):
    """Optional lists of frame ranges: keys in rising order, the end excluded."""
    rows = doc.get(name, [])
    if not isinstance(rows, list):
        raise MotionError(f"{name} must be a list.")
    for row in rows:
        values = [row[key] for key in keys]
        if any(type(v) is not int for v in values) or values != sorted(values) \
                or not 0 <= values[0] < values[-1] <= count or ("frame" in keys and not 0 < row["frame"] < count):
            raise MotionError(f"{name} has a frame range that is not valid.")


def validate(doc):
    """Raise MotionError unless the document is complete and finite."""
    if not isinstance(doc, dict) or doc.get("format") not in (FORMAT, FORMER):
        raise MotionError("Not a clip2rig motion.json file.")
    if doc.get("version") != VERSION:
        raise MotionError("This motion.json version is not supported.")
    try:
        count, camera = doc["frameCount"], doc["camera"]
        if not _finite((doc["fps"], doc["width"], doc["height"], count)) or \
                min(doc["fps"], doc["width"], doc["height"], count) <= 0:
            raise MotionError("The video information is not valid.")
        if doc["cuts"] != sorted(set(doc["cuts"])) or any(not 0 < cut < count for cut in doc["cuts"]):
            raise MotionError("The list of cuts is not valid.")
        _check_ranges(doc, "transitions", ("start", "frame", "end"), count)
        _check_ranges(doc, "unsolved", ("start", "end"), count)
        ids = [character["id"] for character in doc["characters"]]
        if len(set(ids)) != len(ids):
            raise MotionError("A character ID is repeated.")
        for character in doc["characters"]:
            _check_character(character, count)
        if camera is not None:
            camera_schema.validate(camera)
            if camera["frameCount"] != count:
                raise MotionError("Camera and characters have different frame counts.")
        if camera is None and not ids:
            raise MotionError("The document has neither characters nor a camera.")
    except (KeyError, TypeError) as error:
        raise MotionError(f"motion.json lacks a field or has a wrong one: {error}.") from error
    return doc


def dumps(doc):
    """The exact text of a motion.json file."""
    return json.dumps(validate(doc), separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def save(doc, path):
    path = Path(path)
    staged = path.with_name(path.name + ".build")
    staged.write_text(dumps(doc), encoding="utf-8")
    staged.replace(path)
    return path


def load(path):
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))

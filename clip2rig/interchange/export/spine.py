"""Spine 4.2 skeleton JSON (2D, units are video pixels, origin at the centre).

All characters go into one skeleton, one bone under "root" each: they share the
video's timeline and framing, so one import keeps them together, and one file
of a character alone is still available with character=<id>.

A character's bone carries position and size on screen; the bones below rotate.
An absent character's bone is stepped to scale 0, which also hides any art
attached below it (the export itself has no slots or images).

Where a bone is not its rest length, its children move along it (extremities
are scaled), because scaling a parent bone would shear the rotated children.
"""

import json
import math

import numpy as np

from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import place
from clip2rig.interchange.export import figure
from clip2rig.motion import guess

FORMAT = {"key": "spine", "label": "Spine 4.2 (.json)", "extension": ".json",
          "description": "A 2D skeleton for Spine: bones, setup pose and one animation; one root branch per person.",
          "loses": "No separate camera (it is merged into the people's motion). A shortened bone only moves the joint, art attached to it does not shrink. No head circles. Guessed bones are only written as \"guessed\" events and look no different. A person who is briefly absent (held) is still drawn as usual (\"held\" event).",
          "carries": ("characters",)}

VERSION = "4.2.00"
DIGITS = 4


def _timeline(times, stepped, values, defaults):
    """Keys of one timeline, or nothing when it never leaves the default."""
    if all(np.abs(np.subtract(values[name], default)).max() < 10 ** -DIGITS for name, default in defaults.items()):
        return None
    keys = []
    for n, time in enumerate(times):
        key = {"time": time, **{name: round(float(values[name][n]), DIGITS + 1) for name in defaults}}
        if n in stepped:
            key["curve"] = "stepped"
        keys.append(key)
    return keys


def _character(doc, person, half, taken, times, stepped, bones, timelines):
    fig = figure.on_screen(doc, person)
    top = figure.unique(person["id"], taken)
    names = figure.bone_names(person, taken, f"{person['id']}_")
    size = np.array(person["scale"], float)
    root = fig.points[:, 0, :2] * half

    shown = place.visible(doc, person)
    flips = {t - 1 for t, _ in figure.switches(doc, person)[1:]}

    def add(name, **tracks):
        kept = {kind: keys for kind, keys in tracks.items() if keys}
        if kept:
            timelines[name] = kept

    bones.append({"name": top, "parent": "root", "x": round(float(root[0, 0]), DIGITS),
                  "y": round(float(root[0, 1]), DIGITS)})
    add(top, translate=_timeline(times, stepped, {"x": root[:, 0] - bones[-1]["x"],
                                                  "y": root[:, 1] - bones[-1]["y"]}, {"x": 0, "y": 0}),
        scale=_timeline(times, stepped | flips, {"x": size * shown, "y": size * shown}, {"x": 1, "y": 1}))
    rest = [0. if p is None else math.atan2(*(fig.rest[j] - fig.rest[p])[::-1]) for j, p in enumerate(fig.parents)]
    lengths = fig.rest_lengths * half
    seen = fig.lengths * half / size[:, None]
    for j, parent in enumerate(fig.parents):
        bone = {"name": names[j], "parent": top}
        tracks = {}
        if parent is not None:
            along = 0. if fig.parents[parent] is None else float(lengths[parent])
            turn = math.degrees(rest[j] - rest[parent])
            bone = {"name": names[j], "parent": names[parent], "x": round(along, DIGITS),
                    "rotation": round((turn + 180) % 360 - 180, DIGITS), "length": round(float(lengths[j]), DIGITS)}
            tracks["rotate"] = _timeline(times, stepped,
                                         {"value": np.degrees(fig.angles[:, j] - fig.angles[:, parent])}, {"value": 0})
            if fig.parents[parent] is not None:
                tracks["translate"] = _timeline(times, stepped, {"x": seen[:, parent] - along,
                                                                 "y": np.zeros(len(size))}, {"x": 0, "y": 0})
            if fig.primary[j] is None and lengths[j] > 1e-6:
                tracks["scale"] = _timeline(times, stepped, {"x": seen[:, j] / lengths[j],
                                                             "y": np.ones(len(size))}, {"x": 1, "y": 1})
        bones.append(bone)
        add(names[j], **tracks)


def export(doc, output, character=None, **options):
    figure.require_characters(doc)
    people = [p for p in doc["characters"] if character in (None, p["id"])]
    if not people:
        raise figure.schema.MotionError(f"No character {character}.")
    count, half = doc["frameCount"], doc["height"] / 2
    # Runtimes store float32 times: a key rounded past its frame would show the previous pose on a cut.
    times = [max(math.floor(t / doc["fps"] * 1e5 - 1), 0) / 1e5 for t in range(count)]
    stepped = {cut - 1 for cut in figure.boundaries(doc)[1:-1]}
    bones, timelines, taken = [{"name": "root"}], {}, {"root"}
    for person in people:
        _character(doc, person, half, taken, times, stepped, bones, timelines)
    skeleton = {"spine": VERSION, "x": -doc["width"] / 2, "y": -half, "width": doc["width"],
                "height": doc["height"], "fps": doc["fps"]}
    # One event per guessed spell, at its first frame: "character joint first-last".
    events = sorted(({"time": times[a], "name": "guessed", "string": f"{who} {joint} {a}-{b - 1}"}
                     for who, joint, a, b in guess.spells({"characters": people})), key=lambda e: e["time"])
    # The same for a figure held over a short gap: "character first-last".
    events = sorted(events + [{"time": times[a], "name": "held", "string": f"{p['id']} {a}-{b - 1}"}
                              for p in people for a, b in guess.ranges(place.held(doc, p))], key=lambda e: e["time"])
    data = {"skeleton": skeleton, "bones": bones, "animations": {"video": {"bones": timelines}}}
    if events:
        data["events"] = {event["name"]: {} for event in events}
        data["animations"]["video"]["events"] = events
    return camera_common.write_atomic(output, json.dumps(data, separators=(",", ":"), allow_nan=False))

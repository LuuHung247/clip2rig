"""Plain data: a CSV for spreadsheets and scripts, and the raw camera.json."""

import csv
import io
import json
import math

from clip2rig.camera import schema
from clip2rig.camera.export import common

COLUMNS = ("frame", "time", "shot", "kind", "tx", "ty", "tz", "qw", "qx", "qy", "qz",
           "pan_deg", "tilt_deg", "roll_deg", "fov_y_deg",
           "planar_x", "planar_y", "planar_scale", "planar_roll_deg",
           # measured, estimated, blended or held (common.states)
           "camera_state")


def _planar(planar):
    if not planar:
        return ["", "", "", ""]
    return [planar["x"], planar["y"], planar["scale"], round(math.degrees(planar["roll"]), 5)]


def export_csv(doc, output, shot=None, **options):
    keys, clips = common.timeline(doc, shot)
    angles = common.euler_track([k.rotation for k in keys], "yxz", {c.start for c in clips})
    states = common.states(doc)[0 if shot is None else doc["shots"][shot]["start"]:]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for clip in clips:
        for n in range(clip.start, clip.end):
            key = keys[n]
            writer.writerow([n, round(n / doc["fps"], 6), clip.index + 1, clip.kind, *key.position,
                             *key.rotation, *(round(math.degrees(a), 6) for a in angles[n]),
                             key.fov_y, *_planar(key.planar), states[n]])
    return common.write_atomic(output, buffer.getvalue())


def one_shot(doc, shot):
    """The document cut down to one shot, renumbered from frame 0."""
    common.timeline(doc, shot)      # validates the document and the index
    chosen = doc["shots"][shot]
    start = chosen["start"]
    frames = [dict(f, frame=f["frame"] - start) for f in chosen["frames"]]
    only = dict(chosen, index=0, start=0, end=chosen["end"] - start, frames=frames)
    return dict(doc, frameCount=only["end"], shots=[only])


def marked(doc):
    """camera.json as downloaded: every frame without a measured camera says in "state" what its
    camera is, and "unmeasuredFrames" lists the ranges [start, end)."""
    spells = common.unmeasured_spells(doc)
    if not spells:
        return doc
    states = common.states(doc)
    shots = [{**shot, "frames": [f if states[f["frame"]] == "measured" else {**f, "state": states[f["frame"]]}
                                 for f in shot["frames"]]} for shot in doc["shots"]]
    return {**doc, "unmeasuredFrames": spells, "shots": shots}


def export_json(doc, output, shot=None, **options):
    data = marked(schema.validate(doc if shot is None else one_shot(doc, shot)))
    return common.write_atomic(output, json.dumps(data, separators=(",", ":"), allow_nan=False,
                                                  ensure_ascii=False))

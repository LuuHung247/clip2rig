"""Moho project: the camera as keys on Moho's own camera channels, a timeline
marker per shot and a reference grid (see moho_reference.py).

Video frame k is Moho frame k + 1; frame 0 is the setup frame and keeps the
default camera. The channel conventions come from the Lua tools Moho ships;
docs/camera/MOHO.md quotes them.
"""

import json
import math
from copy import deepcopy
from datetime import datetime
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile
from io import BytesIO

import numpy as np

from demo.export_moho import PROJECT_ENTRY, TEMPLATE, read_project
from clip2rig.camera import geometry
from clip2rig.camera.export import common, moho_reference

# How Moho turns its channels into a camera-to-world rotation. "order" lists the
# rotations outermost first; a sign of -1 means Moho's positive value rotates
# clockwise about that axis (seen from the axis tip). If the calibration script
# disagrees, this table is the only thing to change.
CONVENTION = {"order": ("pan", "tilt", "roll"), "pan_sign": 1, "tilt_sign": 1, "roll_sign": -1}
AXIS_OF = {"pan": "y", "tilt": "x", "roll": "z"}
# zoom = BASE_FOV_DEGREES / vertical fov (MohoDoc fCameraZoom).
BASE_FOV_DEGREES = 60.
SETUP = {"track": (0., 0., geometry.distance_for(30.)), "zoom": 2., "roll": 0., "tilt": 0., "pan": 0.}
INTERP_LINEAR, INTERP_STEP = 0, 3
CHANNELS = ("track", "zoom", "roll", "tilt", "pan")
# Pixel tolerance at 1080p for keys="reduced".
TOLERANCE = 1.


def channel_values(keys, clips):
    """Per output frame: track (T, 3) and zoom, roll, tilt, pan (T,)."""
    order = "".join(AXIS_OF[name] for name in CONVENTION["order"])
    angles = common.euler_track([k.rotation for k in keys], order, {c.start for c in clips})
    values = {name: angles[:, i] * CONVENTION[f"{name}_sign"] for i, name in enumerate(CONVENTION["order"])}
    values["track"] = np.array([k.position for k in keys], float)
    values["zoom"] = np.array([BASE_FOV_DEGREES / k.fov_y for k in keys])
    return values


def camera_of(track, zoom, roll, tilt, pan):
    """The camera Moho shows for these channel values: (position, matrix, fovY)."""
    signed = {"pan": pan * CONVENTION["pan_sign"], "tilt": tilt * CONVENTION["tilt_sign"],
              "roll": roll * CONVENTION["roll_sign"]}
    order = "".join(AXIS_OF[name] for name in CONVENTION["order"])
    matrix = common.euler_matrix([signed[name] for name in CONVENTION["order"]], order)
    return np.asarray(track, float), matrix, BASE_FOV_DEGREES / zoom


def _screen(points, position, matrix, fov_y):
    local = (points - position) @ matrix
    return local[:, :2] / -local[:, 2:3] * geometry.distance_for(fov_y)


def _probes(position, matrix, fov_y, aspect):
    """World points under a 3 x 3 screen grid, at one and two reference depths."""
    distance = geometry.distance_for(fov_y)
    grid = np.array([(x * aspect, y, -distance) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    depths = np.linalg.norm(position) or 1.
    local = np.vstack([grid / distance * depths, grid / distance * depths * 2])
    return position + local @ matrix.T


def _error(values, cameras, i, j, aspect):
    """Worst pixel error at 1080p of replacing frames i..j by a linear segment."""
    worst = 0.
    for k in range(i + 1, j):
        t = (k - i) / (j - i)
        blend = camera_of(*(values[n][i] + (values[n][j] - values[n][i]) * t for n in CHANNELS))
        probes = _probes(*cameras[k], aspect)
        difference = _screen(probes, *blend) - _screen(probes, *cameras[k])
        worst = max(worst, float(np.linalg.norm(difference, axis=1).max()) * 540)
    return worst


def reduced_frames(values, clips, aspect, tolerance):
    """Greedy longest segments inside each shot; both ends of a shot stay keyed."""
    cameras = [camera_of(*(values[n][k] for n in CHANNELS)) for k in range(len(values["zoom"]))]
    kept = []
    for clip in clips:
        i, last = clip.start, clip.end - 1
        kept.append(i)
        while i < last:
            good, step = i + 1, 2
            while good < last and _error(values, cameras, i, min(i + step, last), aspect) <= tolerance:
                good, step = min(i + step, last), step * 2
            bad = min(i + step, last + 1)
            while bad - good > 1:
                middle = (good + bad) // 2
                if _error(values, cameras, i, middle, aspect) <= tolerance:
                    good = middle
                else:
                    bad = middle
            i = good
            kept.append(i)
    return kept


def channel(kind, frames, values, modes):
    interp = {"v1": .1, "v2": .5, "in": 1, "h": 0, "s": False, "t": 0}
    return {"type": kind, "ref": False, "mute": False, "when": list(frames), "val": list(values),
            "interp": [dict(interp, im=mode) for mode in modes]}


def camera_channels(values, clips, frames):
    """The four camera channels. The last key of a shot holds (step), so a cut
    is a jump with nothing in between, even at sub-frames."""
    ends = {clip.end - 1 for clip in clips}
    when = [0, *[k + 1 for k in frames]]
    modes = [INTERP_STEP, *[INTERP_STEP if k in ends else INTERP_LINEAR for k in frames]]
    track = [SETUP["track"], *[values["track"][k] for k in frames]]
    scalar = {n: [SETUP[n], *[float(values[n][k]) for k in frames]] for n in ("zoom", "roll", "tilt", "pan")}
    return {
        "camera_track": channel("Vec3", when, [dict(zip("xyz", map(float, v))) for v in track], modes),
        "camera_zoom": channel("Val", when, scalar["zoom"], modes),
        "camera_roll": channel("Val", when, scalar["roll"], modes),
        "camera_pan_tilt": channel("Vec2", when, [{"x": t, "y": p} for t, p in
                                                  zip(scalar["tilt"], scalar["pan"])], modes)}


def markers(clips, marks=()):
    """A marker per shot; marks [(video frame, text)] join the one on their frame."""
    found = {-1000000: "", **{clip.start + 1: clip.label for clip in clips}}
    for frame, text in marks:
        found[frame + 1] = " · ".join(filter(None, (found.get(frame + 1), text)))
    frames = sorted(found)
    return channel("String", frames, [found[k] for k in frames], [INTERP_STEP] * len(frames))


def make_project(doc, shot=None, keys="all", tolerance=TOLERANCE, points_cap=moho_reference.POINTS_CAP):
    if keys not in ("all", "reduced"):
        raise ValueError(f"keys must be 'all' or 'reduced', not {keys!r}.")
    cameras, clips = common.timeline(doc, shot)
    values = channel_values(cameras, clips)
    aspect = doc["width"] / doc["height"]
    frames = range(len(cameras)) if keys == "all" else reduced_frames(values, clips, aspect, tolerance)
    project = read_project(TEMPLATE)
    prototype = next(layer for layer in project["layers"] if layer["type"] == "BoneLayer")
    stamp = datetime.now().astimezone().strftime("%a %b %d %H:%M:%S %Y")
    project.update(comment="Camera exported by clip2rig", doc_uuid=str(uuid4()).upper(),
                   created_date=stamp, modified_date=stamp, thumbnail="", styles=[], layercomps=[],
                   action_refs=[], actions_list=[])
    project["layers"] = [moho_reference.reference_layer(deepcopy(prototype), cameras, clips, aspect, points_cap)]
    project["project_data"].update(width=doc["width"], height=doc["height"], fps=float(doc["fps"]),
                                   start_frame=1, end_frame=len(cameras), soundtrack="")
    project["documentviewstate"].update(DocState_zoom0=1.0, DocState_viewOffset0={"x": 0., "y": 0.})
    animated = project.setdefault("animated_values", {})
    animated.update(camera_channels(values, clips, list(frames)))
    animated["timeline_markers"] = markers(clips, common.marks(doc, shot))
    return project


def export(doc, output, shot=None, **options):
    project = make_project(doc, shot, **options)
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(PROJECT_ENTRY, json.dumps(project, separators=(",", ":"), allow_nan=False,
                                                   ensure_ascii=False))
    return common.write_atomic(output, buffer.getvalue())

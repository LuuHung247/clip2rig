"""Moho project: one Bone Layer per character and, if the document has one, the camera.

Video frame k is Moho frame k + 1; frame 0 is the setup pose. A bone layer's
pose is the screen position divided by the character's size on that frame, so
fixed bones stay constant. Where the size goes depends on the document:

- one character, no camera: camera zoom (the same as the older .moho export);
- several characters, no camera: each layer's scale, the camera stays still;
- with a camera: each layer is a flat figure parallel to the image plane, and
  layer translation, rotation and scale put it where the screen saw it.

Layer transform assumed: point -> translation + Ry(rotation_y) Rx(rotation_x)
Rz(rotation_z) @ (scale * point), origin (0, 0), positive angles
counter-clockwise. 2D shots only use rotation_z. No file has been opened in a
real Moho yet.
"""

import json
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from demo.export_moho import (MIN_LENGTH, PROJECT_ENTRY, hold_length, make_project, read_project,
                              rest_pose)
from clip2rig.camera import geometry
from clip2rig.camera.export import common, moho as camera_moho
from clip2rig.export.moho_vector import (fade, mark_guesses, show_layer, size_head, static, steady_head,
                                           step_at, stick_figure)
from clip2rig.interchange import build, place, schema
from clip2rig.motion import guess
from clip2rig.interchange.export import figure
from clip2rig.pose import head_point
from clip2rig.motion.motion_export import DEFAULT_ZOOM, zoom_for

FORMAT = {"key": "moho", "label": "Moho (.moho)", "extension": ".moho",
          "description": "A Bone Layer with vector stick figures per character, plus the camera if solved. Bones are foreshortened "
                         "with bone scale.",
          "loses": "Not opened in real Moho. Guessed bones are drawn faint and noted in timeline markers and layer comments.",
          "carries": ("characters", "camera")}

# The stick figure and the bone builder speak the tracker's joint names.
TRACKER = {ours: tracker for tracker, (ours, _bone) in build.HUMANOID.items()}
# Outer to inner; see the module docstring.
LAYER_ORDER = "yxz"
# A fixed rig's bones differ from rest x scale only by the document's rounding.
FIXED_TOLERANCE = 2e-3


def _tracker_names(joints):
    """The root must be called pelvis; other names translate when that stays unique."""
    names = [TRACKER.get(j["name"], j["name"]) for j in joints]
    names = ["pelvis", *[j["name"] if n == "pelvis" else n for j, n in zip(joints[1:], names[1:])]]
    return names if len(set(names)) == len(names) else ["pelvis", *[j["name"] for j in joints[1:]]]


def _bone_project(doc, character):
    """(project with one bone layer, setup pose, edges) through the existing bone builder."""
    character = head_point.with_joint(character)
    joints = character["joints"]
    names = _tracker_names(joints)
    of = {j["name"]: name for j, name in zip(joints, names)}
    edges = [(of[j["parent"]], of[j["name"]]) for j in joints[1:]]
    root = np.array(rest_pose()["pelvis"])
    setup = {name: tuple(root + j["rest"]) for name, j in zip(names, joints)}
    for start, end in edges:
        if np.hypot(*np.subtract(setup[end], setup[start])) < MIN_LENGTH:
            raise schema.MotionError(f"{character['id']}: the bone to joint {end} has zero length in the rest pose.")
    poses = place.screen_points(character) / np.asarray(character["scale"], float)[:, None, None]
    source = [{name: (float(p[0]), float(p[1])) for name, p in zip(names, pose)} for pose in poses]
    source, sizes = steady_head(setup, source)
    data = {"bones": edges, "width": doc["width"], "height": doc["height"], "fps": doc["fps"],
            "frames": source}
    project, _poses, all_edges = make_project(data, read_project(camera_moho.TEMPLATE), setup, source)
    return project, setup, all_edges, sizes


def _shot_starts(doc):
    return [s["start"] for s in doc["camera"]["shots"][1:]] if doc["camera"] else []


def _bone_layer(doc, character, vector):
    project, setup, edges, sizes = _bone_project(doc, character)
    character = head_point.with_joint(character)
    layer = project["layers"][0]
    if vector:
        layer["layers"] = stick_figure(layer, setup, edges)
        size_head(layer["layers"], sizes, {0, *doc["cuts"], *_shot_starts(doc)})
        fade(layer["layers"], guess.column(character) | place.held(doc, character)[:, None])
    layer["name"] = character["label"]
    bones = layer["skeleton"]["bones"]
    faced = any(joint["bone"] == "head" for joint in character["joints"])
    for bone, joint in zip(bones, character["joints"]):
        bone["name"] = "head" if joint["name"] == head_point.BONE and not faced else joint["bone"] or joint["name"]
        if character["boneLengths"] == "fixed":
            hold_length(bone, FIXED_TOLERANCE)
    return project, layer


def _keyed(kind, values):
    channel = static(kind, values[0])
    channel.update(when=list(range(len(values))), val=values,
                   interp=[dict(channel["interp"][0], im=camera_moho.INTERP_LINEAR) for _ in values])
    return channel


def _vectors(values):
    return [dict(zip("xyz", map(float, v))) for v in values]


def _set_layer(layer, translation, scale, angles):
    """Keys for frames 1..T after an identity setup key."""
    transforms = layer["transforms"]
    transforms["translation"] = _keyed("Vec3", _vectors([(0, 0, 0), *translation]))
    transforms["scale"] = _keyed("Vec3", _vectors([(1, 1, 1), *[(k, k, k) for k in scale]]))
    for i, axis in enumerate(LAYER_ORDER):
        transforms[f"rotation_{axis}"] = _keyed("Val", [0., *map(float, angles[:, i])])
    layer["origin"] = {"x": 0., "y": 0.}


def _in_camera_world(doc, character, keys, clips):
    """Layer (translation, scale, angles) per frame that shows the pose through `keys`."""
    positions = np.array([k.position for k in keys], float)
    fov = np.array([k.fov_y for k in keys])
    world = place.world_points(doc, character, positions, [k.rotation for k in keys], fov, linked=True)
    matrices = np.array([geometry.matrix_from_quat(k.rotation) for k in keys])
    # Every joint of a frame is at one depth along the view axis: the figure is
    # parallel to the image plane in 3D shots, and so is the plane z = 0 to a 2D camera.
    depth = -np.einsum("tjk,tk->tj", world - positions[:, None], matrices[:, :, 2]).mean(1)
    scale = np.asarray(character["scale"], float) * depth / [geometry.distance_for(f) for f in fov]
    translation = positions - depth[:, None] * matrices[:, :, 2]
    angles = common.euler_track([k.rotation for k in keys], LAYER_ORDER, {c.start for c in clips})
    return translation, scale, angles


def _place_layers(doc, layers):
    """Without a camera in the document: the size goes to the zoom or to the layers."""
    count, scales = doc["frameCount"], [np.asarray(c["scale"], float) for c in doc["characters"]]
    if len(layers) == 1:
        return [zoom_for(float(s)) for s in scales[0]]
    for layer, scale in zip(layers, scales):
        _set_layer(layer, np.zeros((count, 3)), scale, np.zeros((count, 3)))
    return [DEFAULT_ZOOM] * count


def project_of(doc, vector=True):
    schema.validate(doc)
    built = [_bone_layer(doc, character, vector) for character in doc["characters"]]
    layers = [layer for _project, layer in built]
    cuts = set(doc["cuts"])
    if doc["camera"] is None:
        project = built[0][0]
        zooms = _place_layers(doc, layers)
        animated = project.setdefault("animated_values", {})
        animated["camera_zoom"] = _keyed("Val", [DEFAULT_ZOOM, *zooms])
        step_at(animated["camera_zoom"], cuts)
        project["layers"] = layers
    else:
        keys, clips = common.timeline(doc["camera"])
        cuts |= {clip.start for clip in clips[1:]}
        for character, layer in zip(doc["characters"], layers):
            _set_layer(layer, *_in_camera_world(doc, character, keys, clips))
        project = camera_moho.make_project(doc["camera"])
        project["layers"] = project["layers"] + layers
    for character, layer in zip(doc["characters"], layers):
        show_layer(layer, place.visible(doc, character))
    # Key k holds video frame k - 1: the last key before a cut is `cut`. Key 0 is the setup pose.
    held = cuts | {0}
    for layer in layers:
        for bone in layer["skeleton"]["bones"]:
            for name in ("anim_pos", "anim_angle", "anim_scale"):
                step_at(bone[name], held)
        for name in ("translation", "scale", "rotation_x", "rotation_y", "rotation_z"):
            step_at(layer["transforms"][name], held)
    words = {(c["id"], j["name"]): j["bone"] or j["name"] for c in doc["characters"] for j in c["joints"]}
    found = guess.spells(doc)
    mark_guesses(project, [(layer, character["id"] if len(layers) > 1 else "",
                            [(words[who, joint], start, end) for who, joint, start, end in found
                             if who == character["id"]])
                           for character, layer in zip(doc["characters"], layers)], doc["frameCount"],
                 [(c["id"], a, b) for c in doc["characters"] for a, b in guess.ranges(place.held(doc, c))])
    warning = figure.head_warning(doc)
    if not vector:          # no artwork to fade: the file says it in words
        said = [(who, words[who, joint], start, end) for who, joint, start, end in found]
        warning = " ".join(filter(None, (warning, guess.summary(said, words=str))))
    project["comment"] = "Motion exported by clip2rig" + (f". {warning}" if warning else "")
    return project


def export(doc, output, vector=True):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(PROJECT_ENTRY, json.dumps(project_of(doc, vector), separators=(",", ":"),
                                                   allow_nan=False, ensure_ascii=False))
    return common.write_atomic(output, buffer.getvalue())

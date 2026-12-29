"""Read a .moho back: bone chain, layer transform, then Moho's camera.

Conventions (docs/camera/MOHO.md): a bone's
scale changes its own length only; a child's position is measured along its
parent, from the parent's base; a layer is translation + Ry Rx Rz (scale p);
the camera view is Rz(roll) Rx(-tilt) Ry(-pan) and fovY = 60 / zoom degrees.
Real Moho has not opened these files: these rules are what is checked against.
"""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from clip2rig.interchange.readback import maths, names
from clip2rig.interchange.readback.report import Found, Track, close, require

STEP = 3
# The default camera of a new Moho document, for channels a project leaves out.
DEFAULTS = {"camera_track": {"x": 0., "y": 0., "z": 1 / np.tan(np.radians(15.))}, "camera_zoom": 2.,
            "camera_roll": 0., "camera_pan_tilt": {"x": 0., "y": 0.}}


def project(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("Project.mohoproj"))


def channel(data, frames, fields=None):
    """(Q,) or (Q, len(fields)) of an animation channel at Moho frames."""
    when = np.array(data["when"], float)
    values = np.array([[v[f] for f in fields] if fields else v for v in data["val"]], float)
    require(len(when) == len(values) == len(data["interp"]) and (np.diff(when) > 0).all(),
            "Moho file: broken key channel")
    i = np.clip(np.searchsorted(when, frames + 1e-9, "right") - 1, 0, len(when) - 1)
    next_i = np.minimum(i + 1, len(when) - 1)
    stepped = np.array([k["im"] == STEP for k in data["interp"]])[i]
    mix = np.clip((frames - when[i]) / np.maximum(when[next_i] - when[i], 1e-9), 0, 1)
    mix = np.where(stepped, 0, mix)
    return values[i] + (values[next_i] - values[i]) * (mix[:, None] if values.ndim > 1 else mix)


def camera(data, frames):
    values = data.get("animated_values", {})

    def read(name, fields=None):
        if name in values:
            return channel(values[name], frames, fields)
        default = DEFAULTS[name]
        return np.tile([default[f] for f in fields], (len(frames), 1)) if fields else np.full(len(frames), default)

    pan_tilt = read("camera_pan_tilt", "xy")
    view = (maths.turn("z", read("camera_roll")) @ maths.turn("x", -pan_tilt[:, 0])
            @ maths.turn("y", -pan_tilt[:, 1]))
    return read("camera_track", "xyz"), view.transpose(0, 2, 1), 60. / read("camera_zoom")


def bone_chain(bones, frames):
    """[(base (Q, 2), heading (Q,), scale (Q,), tip (Q, 2))] of every bone in its layer."""
    chain = []
    for bone in bones:
        position = channel(bone["anim_pos"], frames, "xy")
        heading = channel(bone["anim_angle"], frames)
        scale = channel(bone["anim_scale"], frames)
        if bone["parent"] >= 0:
            base, turned, stretch, _tip = chain[bone["parent"]]
            c, s = np.cos(turned), np.sin(turned)
            along, across = position[:, 0] * stretch, position[:, 1]
            position = base + np.stack([c * along - s * across, s * along + c * across], 1)
            heading = heading + turned
        reach = (bone["length"] * scale)[:, None]
        chain.append((position, heading, scale, position + np.stack([np.cos(heading), np.sin(heading)], 1) * reach))
    return chain


def _placed(layer, frames, points):
    """(Q, N, 3): points (Q, N, 2) of a bone layer in the document's space."""
    transforms = layer["transforms"]
    scale = channel(transforms["scale"], frames, "xyz")
    turn = np.tile(np.eye(3), (len(frames), 1, 1))
    for axis in "yxz":
        turn = turn @ maths.turn(axis, channel(transforms[f"rotation_{axis}"], frames))
    points = np.concatenate([points, np.zeros((*points.shape[:2], 1))], 2) * scale[:, None]
    return points @ turn.transpose(0, 2, 1) + channel(transforms["translation"], frames, "xyz")[:, None]


def layer_points(layer, frames):
    """(Q, bones, 3) bone tips in the document's space, and whether the layer shows."""
    tips = np.stack([tip for *_rest, tip in bone_chain(layer["skeleton"]["bones"], frames)], 1)
    visibility = layer.get("layer_effects", {}).get("visibility")
    shown = channel(visibility, frames) > .5 if visibility else np.ones(len(frames), bool)
    return _placed(layer, frames, tips), shown


def circle_points(layer, frames):
    """(Q, points, 3) outline of the head circle: its layer's own keys, then the
    bone it is bound to (as moved since setup frame 0), then the bone layer."""
    head = next((child for child in layer.get("layers", ()) if child["name"] == "Vector - head"), None)
    if head is None:
        return None
    transforms = head["transforms"]
    require(head.get("origin", {"x": 0, "y": 0}) == {"x": 0, "y": 0}, "Moho file: the head layer's origin was moved")
    size = channel(transforms["scale"], frames, "xyz")[:, :2]
    offset = channel(transforms["translation"], frames, "xyz")[:, :2]
    angle = channel(transforms["rotation_z"], frames) if "rotation_z" in transforms else np.zeros(len(frames))
    points = np.stack([channel(p["position"], frames, "xy") for p in head["mesh"]["points"]], 1) * size[:, None]
    points = points @ maths.turn("z", angle)[:, :2, :2].transpose(0, 2, 1) + offset[:, None]
    bones = layer["skeleton"]["bones"]
    chain = bone_chain(bones, np.r_[0., frames])
    base, heading, scale, _tip = chain[head["parent_bone"]]
    # A scaled bone squashes what is bound to it, by a rule only Moho knows.
    require(np.allclose(scale, 1, atol=1e-3), "Moho file: the bone carrying the head is scaled, the head circle is distorted")
    turned = maths.turn("z", heading[1:] - heading[0])[:, :2, :2]
    points = (points - base[0]) @ turned.transpose(0, 2, 1) + base[1:][:, None]
    return _placed(layer, frames, points)


def _faded(layer, keys, count):
    """(T, J): whether the artwork bound to a joint's bone is drawn paler;
    NaN for a bone without artwork."""
    out = np.full((count, len(keys)), np.nan)
    frames = np.arange(count) + 1.
    for child in layer.get("layers", ()):
        if child["parent_bone"] not in keys:
            continue
        j, alpha = keys.index(child["parent_bone"]), child.get("layer_effects", {}).get("alpha")
        out[:, j] = channel(alpha, frames) < .9 if alpha else 0
    return out


def _kept(data, person, count):
    """(T,) from the timeline markers "held: P1, P2" ... "end held"."""
    keys = data.get("animated_values", {}).get("timeline_markers") or {"when": [], "val": []}
    marks, out, now = dict(zip(keys["when"], keys["val"])), np.zeros(count, bool), False
    for t in range(count):
        for part in marks.get(t + 1, "").split(" · "):
            if part.startswith("held: "):
                now = person.id in part.removeprefix("held: ").split(", ")
            elif part == "end held":
                now = False
        out[t] = now
    return out


def _head(person, layer, frames, view, promise, found):
    outline = circle_points(layer, frames)
    require(outline is not None, f"{person.id}: the Moho file lacks the head circle")
    flat = maths.project(outline, view)
    centre = maths.project(outline.mean(1, keepdims=True), view)[:, 0]
    found.head(person, promise, centre, np.linalg.norm(flat - centre[:, None], axis=2).mean(1))


def _glides(layer, keys, promise, view):
    """The joints half a frame before each glide and on the frame before, through that frame's camera."""
    camera_before = tuple(part[promise.glides - 1] for part in view)
    return tuple(maths.project(layer_points(layer, moments + 1)[0][:, keys], camera_before)
                 for moments in (promise.glides - .5, promise.glides - 1))


def read(path, promise):
    data, found = project(path), Found()
    close(data["project_data"]["fps"], promise.fps, "fps in the Moho file", 1e-4)
    close(data["project_data"]["end_frame"], promise.count, "frame count in the Moho file")
    frames = promise.at + 1          # video frame k is Moho frame k + 1
    view = camera(data, frames)
    if promise.camera is not None:
        found.cameras = {"Moho": view}
    layers = [layer for layer in data["layers"] if layer["type"] == "BoneLayer"]
    absent = ", ".join(f"{p.id} ({p.label})" for p in promise.people[len(layers):])
    require(len(layers) == len(promise.people),
            f"the Moho file has {len(layers)} character layers, {len(promise.people)} are needed {absent}")
    for person, layer in zip(promise.people, layers):
        require(layer["name"] == person.label, f"layer of character {person.id} ({person.label}) is missing or misplaced")
        bones = layer["skeleton"]["bones"]

        def children(key):
            return [(b["name"], i) for i, b in enumerate(bones) if b["parent"] == key]

        keys = names.joints(person, children, children(-1))
        points, shown = layer_points(layer, frames)
        screen = maths.project(points, view)
        faded = _faded(layer, keys, promise.count)
        # A held figure is drawn pale all over; the hold itself is read from the timeline.
        kept = _kept(data, person, promise.count)
        require(not (faded[kept] == 0).any(), f"{person.id}: a held person is drawn as usual")
        faded[kept] = np.where(np.isnan(faded[kept]), np.nan, person.guessed[kept])
        found.people[person.id] = Track(screen[:, keys], shown, guessed=faded, kept=kept)
        if promise.glides.size:
            found.held[person.id] = _glides(layer, keys, promise, view)
        if person.head is not None:
            _head(person, layer, frames, view, promise, found)
    return found

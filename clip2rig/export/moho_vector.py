"""Visible vector artwork for the exported bone rig: a stick figure in Moho
vector layers, one layer bound to each bone.

A Bone Layer alone animates but renders nothing. Each limb here is a closed,
round-ended outline drawn in the setup pose and layer-bound to its bone
(``parent_bone``), so Moho moves it rigidly with the bone. The layer layout
follows Moho's MeshLayer JSON (format version 1038 to 1040) as found in
real projects: one closed curve and one shape per layer, points left
unbound (``parent: -2``) so the layer binding drives them.
"""

from copy import deepcopy
from math import atan2, cos, hypot, pi, sin
import random
from uuid import uuid4

from clip2rig.interchange.names import bone_name
from clip2rig.motion.guess import PALE, changes, listed

# Key order of a Moho MeshLayer. Generic layer keys take their values from the
# project's own Bone Layer so they match its format version.
LAYER_KEYS = (
    "type", "noisy_shapes", "noisy_lines", "animated_noise", "extra_sketchy", "noise_amp", "noise_scale",
    "noise_interval", "extra_lines", "gap_filling", "exclude_lines_from_mask", "antialiasing",
    "fill_texture_fileref", "fill_texture_path", "line_texture_fileref", "line_texture_path", "3d_mode",
    "3d_options", "mesh", "name", "uuid", "label_col", "quality_flags", "animated_layer_effects", "origin",
    "parent_bone", "visible", "shown_in_timeline", "consolidated_channels", "render_only", "edit_only",
    "scale_compensation", "scale_normalization", "rotate_to_follow", "face_camera", "face_camera_mode",
    "masking", "mask_expansion", "blend_mode", "camera_immune", "dof_immune", "layer_ref_uuid",
    "layer_ref_fileref", "layer_ref_path", "layer_ref_same_doc", "layer_ref_mod_date", "flexi_bone_subset",
    "flexi_bone_elbow", "timing_offset", "follow_layer_uuid", "follow_curve", "follow_bending",
    "distortion_layer_uuid", "random_num", "transforms", "layer_effects", "layer_shadow", "layer_shading",
    "perspective_shadow", "motion_blur", "layer_outline", "layer_color", "timeline_markers", "physics",
    "actions", "layer_user_comments", "layer_user_tags",
)
MESH_DEFAULTS = {
    "noisy_shapes": False, "noisy_lines": False, "animated_noise": False, "extra_sketchy": False,
    "noise_amp": 0.013889, "noise_scale": 0.111111, "noise_interval": 1, "extra_lines": 0,
    "gap_filling": False, "exclude_lines_from_mask": False, "antialiasing": True,
    "fill_texture_fileref": {"relativeTo": "Absolute", "path": ""}, "fill_texture_path": "",
    "line_texture_fileref": {"relativeTo": "Absolute", "path": ""}, "line_texture_path": "", "3d_mode": 0,
    "3d_options": {
        "type": "Mesh3DOptions", "3d_shading_mode": 1, "3d_shading_density": 50,
        "3d_shading_color": {"r": 64, "g": 64, "b": 64, "a": 255}, "3d_silhouette_edges": True,
        "3d_material_edges": True, "3d_crease_edges": True, "3d_crease_angle": 1.047198,
        "3d_edge_extension": 0.0, "3d_backface_removal": False, "3d_reset_z": False,
    },
}
# Colours match the web preview: left teal, right lilac, centre light.
COLOURS = {
    "left": {"r": .490, "g": .784, "b": .749, "a": 1.},
    "right": {"r": .667, "g": .580, "b": .945, "a": 1.},
    "centre": {"r": .855, "g": .878, "b": .957, "a": 1.},
}
OUTLINE = {"r": .086, "g": .071, "b": .133, "a": 1.}
LINE_WIDTH = .004
# Half widths in Moho units for a 0.44 unit torso.
HALF_WIDTH = {"neck": .05, "nose": .028, "right_hip": .035, "left_hip": .035, "right_shoulder": .03, "left_shoulder": .03}
LIMB_HALF_WIDTH = .024
HEAD_RADIUS = .075
# Draw order is bottom to top: the right side sits behind the body.
ORDER = ("right_hind_paw", "right_knee", "right_hip", "right_front_paw", "right_elbow", "right_shoulder",
         "neck", "nose", "left_hip", "left_knee", "left_hind_paw", "left_shoulder", "left_elbow", "left_front_paw")
LINEAR, STEP = 0, 3     # Moho's interpolation codes
STATIC_INTERP = {"im": 1, "v1": 0.1, "v2": 0.5, "in": 1, "h": 0, "s": False, "t": 0}


def static(kind, value):
    return {"type": kind, "ref": False, "mute": False, "when": [0], "val": [value], "interp": [dict(STATIC_INTERP)]}


def side(joint):
    return "left" if joint.startswith("left_") else "right" if joint.startswith("right_") else "centre"


def capsule(base, tip, half):
    """Six-point outline: rounded caps beyond both ends, straight sides."""
    angle = atan2(tip[1] - base[1], tip[0] - base[0])
    ux, uy = cos(angle), sin(angle)
    nx, ny = -uy, ux
    return [
        ((base[0] - ux * half, base[1] - uy * half), .30),
        ((base[0] + nx * half, base[1] + ny * half), .12),
        ((tip[0] + nx * half * .8, tip[1] + ny * half * .8), .12),
        ((tip[0] + ux * half * .8, tip[1] + uy * half * .8), .30),
        ((tip[0] - nx * half * .8, tip[1] - ny * half * .8), .12),
        ((base[0] - nx * half, base[1] - ny * half), .12),
    ]


def circle(centre, radius, count=8):
    return [((centre[0] + radius * cos(2 * pi * k / count), centre[1] + radius * sin(2 * pi * k / count)), .30)
            for k in range(count)]


def mesh(outline, colour):
    points = [{
        "type": "Point", "position": static("Vec2", {"x": float(x), "y": float(y)}), "width": static("Val", 1.0),
        "parent": -2, "selected": False, "colored": False, "color": static("Color", {"r": 1., "g": 1., "b": 1., "a": 1.}),
        "color_strength": static("Val", 1.0), "curves": [{"curve": 0, "curve_points": k}],
    } for k, ((x, y), _) in enumerate(outline)]
    curve = {
        "type": "Curve", "num_points": len(outline), "closed": True, "profile_layer_uuid": "",
        "profile_curve_id": -1, "profile_repeat": 16,
        "points": [{
            "point": k, "segments_on": True, "smoothness": static("Val", float(smooth)),
            "weight_in": static("Val", 1.0), "weight_out": static("Val", 1.0),
            "offset_in": static("Val", 0.0), "offset_out": static("Val", 0.0),
        } for k, (_, smooth) in enumerate(outline)],
    }
    style = {
        "type": "Style", "name": "", "uuid": str(uuid4()), "define_fill_color": True, "fill_color": static("Color", colour),
        "define_line_width": True, "line_width": LINE_WIDTH, "define_line_col": True, "line_color": static("Color", OUTLINE),
        "line_caps": 1, "brush_name": "", "brush_align": False, "brush_jitter": 6.283185, "brush_spacing": 0.25,
        "brush_angle_drift": 0.0, "brush_randomize": True, "brush_merged_alpha": False, "brush_tint": True,
        "brush_rand_order": True,
    }
    shape = {
        "type": "Shape", "name": "", "id": 0, "selected": False, "has_fill": True, "has_outline": True,
        "fill_allowed": True, "effect_scale": static("Val", 1.0), "effect_rotation": static("Val", 0.0),
        "effect_offset": static("Vec2", {"x": 0.0, "y": 0.0}), "3d_thickness": static("Val", 0.125),
        "edges": {"curve": [0] * len(outline), "segment": list(range(len(outline))), "flag": [0] * len(outline)},
        "style": style, "inherited_style_name": "", "inherited_style2_name": "",
    }
    return {
        "type": "Mesh", "curve_interpretation": 1, "next_shape_id": 1, "anim_shape_order": False,
        "shape_order": static("String", "0"), "points": points, "curves": [curve], "shapes": [shape], "groups": [],
    }


def vector_layer(bone_layer, name, bone_index, outline, colour):
    layer = {}
    for key in LAYER_KEYS:
        if key in MESH_DEFAULTS:
            layer[key] = deepcopy(MESH_DEFAULTS[key])
        elif key == "mesh":
            layer[key] = mesh(outline, colour)
        elif key in bone_layer:
            layer[key] = deepcopy(bone_layer[key])
    layer.update(
        type="MeshLayer", name=name, uuid=str(uuid4()), parent_bone=bone_index, visible=True,
        shown_in_timeline=True, quality_flags=4092, actions=[], layer_user_comments="", layer_user_tags="",
        random_num=random.randint(1, 30000),
    )
    return layer


def _length(setup, centre, top):
    return hypot(setup[top][0] - centre[0], setup[top][1] - centre[1])


def step_at(channel, frames):
    """Hold these keys until the next one, so nothing is interpolated across a cut."""
    channel["interp"] = [dict(interp, im=STEP) if when in frames else dict(interp)
                         for when, interp in zip(channel["when"], channel["interp"])]


def show_layer(layer, shown):
    """Visibility keys where it changes; the setup frame stays visible for rigging."""
    states = [True, *map(bool, shown)]
    when = [0, *[k for k in range(1, len(states)) if states[k] != states[k - 1]]]
    keys = static("Bool", True)
    keys.update(when=when, val=[states[k] for k in when],
                interp=[dict(keys["interp"][0], im=STEP) for _ in when])
    layer["layer_effects"]["visibility"] = keys


def steady_head(setup, poses, centre="head_center", top="head_top"):
    """The head's radius travels as the length of the top head bone. A bone scale
    would squash the circle bound to it, so that bone is kept at its setup length
    and the size is returned apart, one factor per pose, for size_head."""
    if top not in setup:
        return poses, None
    usual = _length(setup, setup[centre], top)
    out, factors = [], []
    for pose in poses:
        (x, y), (u, v) = pose[centre], pose[top]
        length = hypot(u - x, v - y)
        along = ((u - x) / length, (v - y) / length) if length > 1e-9 else (0., 1.)
        factors.append(length / usual)
        out.append({**pose, top: (x + along[0] * usual, y + along[1] * usual)})
    return out, factors


def size_head(layers, factors, held=()):
    """Scale keys on the head circle's own layer, about the circle's middle.
    Keys 1..T follow setup key 0; `held` keys step, so nothing glides over a cut."""
    head = next((layer for layer in layers if layer["name"] == "Vector - head"), None)
    if head is None or factors is None:
        return
    points = [p["position"]["val"][0] for p in head["mesh"]["points"]]
    x, y = (sum(p[axis] for p in points) / len(points) for axis in "xy")
    sizes = [1., *map(float, factors)]
    for name, values in (("scale", [{"x": k, "y": k, "z": 1.} for k in sizes]),
                         ("translation", [{"x": x * (1 - k), "y": y * (1 - k), "z": 0.} for k in sizes])):
        keys = static("Vec3", values[0])
        keys.update(when=list(range(len(values))), val=values,
                    interp=[{**STATIC_INTERP, "im": LINEAR} for _value in values])
        step_at(keys, held)
        head["transforms"][name] = keys
    head["origin"] = {"x": 0., "y": 0.}


def fade(layers, marked, held=(), pale=PALE):
    """Layer opacity keys that draw a guessed bone paler. marked: (T, bones) of
    the video frames; key k holds frame k - 1 and the setup key 0 is solid."""
    for layer in layers:
        flags = [False, *map(bool, marked[:, layer["parent_bone"]])]
        if not any(flags):
            continue
        when = [0, *[k for k in range(1, len(flags)) if flags[k] != flags[k - 1]]]
        keys = static("Val", 1.)
        keys.update(when=when, val=[pale if flags[k] else 1. for k in when],
                    interp=[{**STATIC_INTERP, "im": STEP} for _key in when])
        layer["layer_effects"]["alpha"] = keys


def add_markers(project, markers):
    """Text on Moho's timeline at video frames: [(frame, text)]. What is already
    there (shot names, another kind of mark) keeps its place and its way of
    keying and is joined."""
    animated = project.setdefault("animated_values", {})
    old = animated.get("timeline_markers") or {**static("String", ""), "when": [-1000000], "interp": []}
    found = dict(zip(old["when"], old["val"]))
    theirs = dict(zip(old["when"], old.get("interp", ())))
    for frame, text in markers:
        found[frame + 1] = " · ".join(filter(None, (found.get(frame + 1), text)))
    if len(found) == 1:
        return
    when = sorted(found)
    animated["timeline_markers"] = {**old, "when": when, "val": [found[k] for k in when],
                                    "interp": [theirs.get(k) or {**STATIC_INTERP, "im": STEP} for k in when]}


def mark_guesses(project, people, count, held=()):
    """people: [(layer, who, spans)], spans [(bone name, start, end)) of what is
    drawn as a guess: said on the timeline and in each layer's comment.
    held: [(who, start, end)) of the figures kept over a short gap."""
    for n, (layer, who, spans) in enumerate(people):
        said = [f"Guessed bones (frames): {listed(spans)}"] if spans else []
        kept = [(label, start, end) for label, start, end in held if label == (who or label)]
        if kept:
            said.append(f"Held, person absent (frames): {listed(kept)}")
        if said:
            layer["layer_user_comments"] = ". ".join(said)
    add_markers(project, changes([(f"{who} {bone}".strip(), start, end)
                                  for _layer, who, spans in people for bone, start, end in spans], count))
    add_markers(project, changes(held, count, "held"))


def stick_figure(bone_layer, setup, edges):
    """edges[i] = (start_joint, end_joint) for bone i; setup maps joints to
    setup-pose positions. Returns MeshLayers, bottom to top. Widths follow the
    figure's torso, so the artwork keeps its proportions in any unit scale."""
    index = {end: i for i, (_, end) in enumerate(edges)}
    start_of = {end: start for start, end in edges if start is not None}
    torso = hypot(setup["neck"][0] - setup["pelvis"][0], setup["neck"][1] - setup["pelvis"][1]) if "neck" in setup else .44
    size = max(torso, 1e-3) / .44
    layers = []
    for joint in ORDER:
        if joint not in index or joint not in start_of:
            continue
        base, tip = setup[start_of[joint]], setup[joint]
        if joint == "nose" and "head_center" in index:
            # The head has its own bone; see below.
            continue
        if joint == "nose":
            # The neck-to-nose bone carries both the neck and the head circle
            # around the face, so they stay joined however it shortens or turns.
            outline = capsule(base, tip, HALF_WIDTH[joint] * size)
            layers.append(vector_layer(bone_layer, "Vector - neck", index[joint], outline, COLOURS["centre"]))
            length = max(hypot(tip[0] - base[0], tip[1] - base[1]), 1e-6)
            radius = HEAD_RADIUS * size
            centre = (tip[0] + (tip[0] - base[0]) / length * radius * .3,
                      tip[1] + (tip[1] - base[1]) / length * radius * .3)
            outline = circle(centre, radius)
            name = "Vector - head"
        else:
            outline = capsule(base, tip, HALF_WIDTH.get(joint, LIMB_HALF_WIDTH) * size)
            name = f"Vector - {bone_name(joint)}"
        layers.append(vector_layer(bone_layer, name, index[joint], outline, COLOURS[side(joint)]))
        if joint == "neck" and "head_center" in index:
            base, tip = setup["neck"], setup["head_center"]
            for name, bone, outline in (("neck", "head_center", capsule(base, tip, HALF_WIDTH["nose"] * size)),
                                        ("head", "head_top", circle(tip, _length(setup, tip, "head_top")))):
                layers.append(vector_layer(bone_layer, f"Vector - {name}", index[bone], outline, COLOURS["centre"]))
    return layers

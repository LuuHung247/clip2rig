"""A Blender script: the camera script of the camera exporter, plus one armature
per character with baked keys. Armature space is Blender's world (z up).

Bones do not inherit scale, so a bone's length is its own Y scale and no shear
appears. The script derives the pose channels from the rest matrices Blender
itself gives the bones, so bone roll does not matter.
"""

import json

import numpy as np

from clip2rig.camera.export import blender as camera_blender, common as camera_common
from clip2rig.interchange import place
from clip2rig.interchange.export import figure
from clip2rig.motion import guess

FORMAT = {"key": "blender", "label": "Blender (script .py)", "extension": ".py",
          "description": "Run it in Blender's Scripting tab: an armature per person, the camera, a marker per shot.",
          "loses": "Checked in Blender 5.2: the joints compared were within 0.01 pixels. No head circles. Guessed bones have a \"guessed\" property per frame and look no different. A person who is briefly absent (held) is still drawn as usual (\"held\" property).",
          "carries": ("characters", "camera")}

# The root joint has no incoming bone: it gets a short upright one.
ROOT_STUB = .08
MIN_BONE = 1e-3
DIGITS = 5

# shared with the 3D export (clip2rig/motion3d/blender.py); needs curves_of and set_interpolation of the camera script
ARMATURES = '''
from mathutils import Matrix, Quaternion, Vector


def build_armature(scene, person):
    armature = bpy.data.armatures.new(person["name"])
    obj = bpy.data.objects.new(person["name"], armature)
    obj["label"] = person["label"]
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit = []
    for spec in person["bones"]:
        bone = armature.edit_bones.new(spec["name"])
        bone.head, bone.tail = spec["head"], spec["tail"]
        if spec["parent"] is not None:
            bone.parent = edit[spec["parent"]]
        bone.inherit_scale = "NONE"
        edit.append(bone)
    names = [bone.name for bone in edit]
    bpy.ops.object.mode_set(mode="OBJECT")
    armature.display_type = "STICK"
    obj.show_in_front = True
    return obj, names


def bake(obj, tracks, cuts):
    """tracks: {bone name: {channel: a value per frame, from frame 1}}."""
    first = {}
    for name, channels in tracks.items():
        bone = obj.pose.bones[name]
        bone.rotation_mode = "QUATERNION"
        for path, values in channels.items():
            setattr(bone, path, values[0])
            bone.keyframe_insert(path, frame=1)
            first[bone.path_from_id(path)] = values
    for curve in curves_of(obj):
        values = first[curve.data_path]
        curve.keyframe_points.add(len(values) - 1)
        flat = []
        for n, value in enumerate(values):
            flat += (n + 1, value[curve.array_index])
        curve.keyframe_points.foreach_set("co", flat)
    set_interpolation(obj, cuts)
    for curve in curves_of(obj):
        curve.update()


def hold_keys(obj, *paths):
    """These channels switch, they do not blend."""
    for curve in curves_of(obj):
        if curve.data_path in paths:
            for key in curve.keyframe_points:
                key.interpolation = "CONSTANT"


def key_hidden(obj, switches):
    for frame, hidden in switches:
        obj.hide_viewport = obj.hide_render = hidden
        obj.keyframe_insert("hide_viewport", frame=frame)
        obj.keyframe_insert("hide_render", frame=frame)
    hold_keys(obj, "hide_viewport", "hide_render")


def key_property(obj, name, switches):
    """A keyed custom property that is 1 on some frames."""
    for frame, value in switches:
        obj[name] = value
        obj.keyframe_insert('["%s"]' % name, frame=frame)
    hold_keys(obj, '["%s"]' % name)
'''

SCRIPT = ARMATURES + '''
CHARACTERS = json.loads(__CHARACTERS__)


def channels(obj, person, names):
    """Per bone, per frame: location, quaternion, scale."""
    rest = [obj.data.bones[name].matrix_local.copy() for name in names]
    count, out = len(person["heads"]), [([], [], []) for _ in names]
    previous = [None] * len(names)
    for t in range(count):
        frames = []
        for i, spec in enumerate(person["bones"]):
            head, stretch = Vector(person["heads"][t][i]), person["stretch"][t][i]
            turn = Matrix(person["turns"][t][i]) @ rest[i].to_3x3()
            parent = spec["parent"]
            if parent is None:
                base = rest[i].to_3x3()
                location = base.transposed() @ (head - rest[i].translation)
            else:
                offset = rest[parent].inverted() @ rest[i]
                base = offset.to_3x3()
                at, parent_turn, parent_stretch = frames[parent]
                inside = parent_turn.transposed() @ (head - at)
                inside.y /= parent_stretch
                location = base.transposed() @ (inside - offset.translation)
                base = parent_turn @ base
            quat = (base.transposed() @ turn).to_quaternion()
            if previous[i] is not None:
                quat.make_compatible(previous[i])
            previous[i] = quat
            frames.append((head, turn, stretch))
            out[i][0].append(location)
            out[i][1].append(quat)
            out[i][2].append((1.0, stretch, 1.0))
    return out


def key_guessed(obj, names, guessed):
    """A keyed custom property "guessed" on each bone that is ever a guess."""
    for index, switches in guessed:
        bone = obj.pose.bones[names[index]]
        for frame, value in switches:
            bone["guessed"] = value
            bone.keyframe_insert('["guessed"]', frame=frame)
    for curve in curves_of(obj):
        if curve.data_path.endswith('["guessed"]'):
            for key in curve.keyframe_points:
                key.interpolation = "CONSTANT"


def add_characters():
    scene = bpy.context.scene
    cuts = set(CHARACTERS["cuts"])
    for person in CHARACTERS["characters"]:
        obj, names = build_armature(scene, person)
        moves = channels(obj, person, names)
        bake(obj, {name: dict(zip(("location", "rotation_quaternion", "scale"), values))
                   for name, values in zip(names, moves)}, cuts)
        key_guessed(obj, names, person["guessed"])
        key_hidden(obj, person["hidden"])
        key_property(obj, "held", person["held"])     # absent for a moment, the pose is only kept
    scene.frame_set(1)


add_characters()
'''


def _guessed(marked):
    """[(bone index, [[frame from 1, 0 or 1] at frame 1 and at changes])]."""
    out = []
    for j in np.flatnonzero(marked.any(0)):
        flags = marked[:, j]
        out.append([int(j), [[int(t) + 1, int(flags[t])] for t in (0, *np.flatnonzero(np.diff(flags.astype(int))) + 1)]])
    return out


def _character(person, fig, names, flips, held):
    to_blender = camera_blender.TO_BLENDER
    rest = np.c_[fig.rest, np.zeros(len(fig.rest))] @ to_blender.T
    points = fig.points @ to_blender.T
    stub = np.array([0., 0., ROOT_STUB])
    bones, heads, tails, turns, stretch = [], [], [], [], []
    for j, parent in enumerate(fig.parents):
        start = j if parent is None else parent
        head, tail = rest[start], rest[j]
        if parent is None or fig.rest_lengths[j] < MIN_BONE:
            tail = head + (stub if parent is None else [0, 0, MIN_BONE])
        bones.append({"name": names[j], "parent": None if parent is None else parent,
                      "head": head.tolist(), "tail": tail.tolist()})
        # The root bone turns with the body line; every other bone with its own.
        angles = fig.turn()[:, j] if parent is None else fig.angles[:, j]
        turn = to_blender @ figure.plane_rotations(fig.basis, angles) @ to_blender.T
        ratio = np.ones(len(points)) if parent is None or fig.rest_lengths[j] < MIN_BONE else \
            np.maximum(fig.lengths[:, j] / fig.rest_lengths[j], 1e-6)
        heads.append(points[:, start])
        tails.append(points[:, j] if parent is not None else points[:, j] + turn @ stub)
        turns.append(turn)
        stretch.append(ratio)

    def frames(columns):
        return np.round(np.stack(columns, 1), DIGITS).tolist()

    hidden = [[t + 1, not shown] for t, shown in flips]
    return {"name": person["id"], "label": person["label"], "hidden": hidden, "guessed": _guessed(guess.column(person)),
            "held": [[int(t) + 1, int(held[t])] for t in (0, *np.flatnonzero(np.diff(held.astype(int))) + 1)]
            if held.any() else [],
            "bones": bones, "heads": frames(heads),
            "tails": frames(tails), "turns": frames(turns), "stretch": frames(stretch)}


def export(doc, output, **options):
    doc, keys, clips = figure.stage(doc)
    camera = json.dumps(camera_blender.payload(doc["camera"]), separators=(",", ":"), allow_nan=False)
    data = {"cuts": figure.boundaries(doc)[1:-1], "characters": [
        _character(person, figure.in_world(doc, keys, clips, person), figure.bone_names(person),
                   figure.switches(doc, person), place.held(doc, person))
        for person in doc["characters"]]}
    text = camera_blender.SCRIPT.replace("__PAYLOAD__", repr(camera))
    if data["characters"]:
        text += SCRIPT.replace("__CHARACTERS__", repr(json.dumps(data, separators=(",", ":"), allow_nan=False)))
    return camera_common.write_atomic(output, text)

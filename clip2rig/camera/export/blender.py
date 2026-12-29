"""A self-contained Blender script: open the Scripting tab, open the file, Run.

Blender is z-up, so the world is turned +90 degrees about X: (x, y, z) becomes
(x, -z, y). The camera's local axes are the same as ours. Video frame k is
Blender frame k + 1.
"""

import json
import math

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import common

TO_BLENDER = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
# Vertical sensor fit, so the lens depends on the vertical field of view only.
SENSOR_HEIGHT = 24.
POINTS_CAP = 5000

SCRIPT = '''"""Camera exported by clip2rig. Blender 3.6 or newer: Scripting tab > Open > Run."""
import json

import bpy

DATA = json.loads(__PAYLOAD__)


def curves_of(owner):
    """F-curves of an ID block, with the old and the layered (4.4+) action API."""
    animation = owner.animation_data
    action = animation and animation.action
    if action is None:
        return []
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return [curve for layer in action.layers for strip in layer.strips
            for bag in strip.channelbags if bag.slot_handle == animation.action_slot_handle
            for curve in bag.fcurves]


def set_interpolation(owner, cuts):
    for curve in curves_of(owner):
        for key in curve.keyframe_points:
            key.interpolation = "CONSTANT" if round(key.co.x) in cuts else "LINEAR"


def build_camera(scene):
    camera = bpy.data.cameras.new("Clip2rigCamera")
    camera.sensor_fit, camera.sensor_height = "VERTICAL", DATA["sensorHeight"]
    obj = bpy.data.objects.new("Clip2rigCamera", camera)
    scene.collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    for n, (position, rotation, lens) in enumerate(zip(DATA["positions"], DATA["rotations"], DATA["lenses"])):
        obj.location, obj.rotation_quaternion, camera.lens = position, rotation, lens
        obj.keyframe_insert("location", frame=n + 1)
        obj.keyframe_insert("rotation_quaternion", frame=n + 1)
        camera.keyframe_insert("lens", frame=n + 1)
    cuts = {shot["end"] for shot in DATA["shots"]}
    set_interpolation(obj, cuts)
    set_interpolation(camera, cuts)
    scene.camera = obj


def build_points(scene, shot):
    if not shot["points"]:
        return
    mesh = bpy.data.meshes.new("points_%d" % shot["number"])
    mesh.from_pydata(shot["points"], [], [])
    obj = bpy.data.objects.new(mesh.name, mesh)
    scene.collection.objects.link(obj)
    # Visible only during its own shot: every shot has its own space.
    frames = {1: True, shot["start"] + 1: False}
    if shot["end"] < len(DATA["positions"]):
        frames[shot["end"] + 1] = True
    for frame, hidden in sorted(frames.items()):
        obj.hide_viewport = obj.hide_render = hidden
        obj.keyframe_insert("hide_viewport", frame=frame)
        obj.keyframe_insert("hide_render", frame=frame)


def main():
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = DATA["width"], DATA["height"]
    scene.render.fps = max(1, round(DATA["fps"]))
    scene.render.fps_base = scene.render.fps / DATA["fps"]
    scene.frame_start, scene.frame_end = 1, len(DATA["positions"])
    build_camera(scene)
    for shot in DATA["shots"]:
        build_points(scene, shot)
        scene.timeline_markers.new(shot["label"], frame=shot["start"] + 1)
    for frame, text in DATA.get("marks", []):
        scene.timeline_markers.new(text, frame=frame + 1)
    scene.frame_set(1)


main()
'''


def payload(doc, shot=None):
    keys, clips = common.timeline(doc, shot)
    rotations = common.continuous_quats(
        [geometry.quat_from_matrix(TO_BLENDER @ geometry.matrix_from_quat(k.rotation)) for k in keys])
    marks = common.marks(doc, shot)
    return {
        **({"marks": marks} if marks else {}),
        "width": doc["width"], "height": doc["height"], "fps": doc["fps"], "sensorHeight": SENSOR_HEIGHT,
        "positions": [(TO_BLENDER @ k.position).tolist() for k in keys],
        "rotations": [q.tolist() for q in rotations],
        "lenses": [SENSOR_HEIGHT / 2 / math.tan(math.radians(k.fov_y) / 2) for k in keys],
        "shots": [{"number": c.index + 1, "start": c.start, "end": c.end, "label": c.label,
                   "points": [(TO_BLENDER @ p).tolist() for p in common.spread(c.points, POINTS_CAP)]}
                  for c in clips]}


def export(doc, output, shot=None, **options):
    data = json.dumps(payload(doc, shot), separators=(",", ":"), allow_nan=False)
    return common.write_atomic(output, SCRIPT.replace("__PAYLOAD__", repr(data)))

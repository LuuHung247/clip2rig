"""glTF 2.0 binary: one animated camera per shot and its sparse points.

glTF shares our axes (y up, camera along -Z); quaternions are (x, y, z, w).
Core glTF cannot animate yfov, so the zoom is written twice: as a
KHR_animation_pointer channel for viewers that have it, and per frame in the
camera's extras. Shot spaces are independent and overlap at the origin.
"""

import json
import math
import struct

import numpy as np

from clip2rig.camera.export import common

FLOAT, ARRAY_BUFFER, POINTS_MODE = 5126, 34962, 0
ZNEAR = .01
POINTS_CAP = 20000
POINTER = "KHR_animation_pointer"


class Buffer:
    """The .glb binary chunk with its bufferViews and accessors."""

    def __init__(self):
        self.data, self.views, self.accessors = bytearray(), [], []

    def add(self, values, kind, bounds=False, target=None):
        array = np.asarray(values, "<f4")
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.data += array.tobytes()
        self.views.append(view)
        accessor = {"bufferView": len(self.views) - 1, "componentType": FLOAT,
                    "count": len(array), "type": kind}
        if bounds:
            flat = array.reshape(len(array), -1)
            accessor.update(min=flat.min(0).tolist(), max=flat.max(0).tolist())
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def _camera(document, buffer, keys, clip, aspect, fps):
    shown = keys[clip.start:clip.end]
    fovs = [math.radians(k.fov_y) for k in shown]
    number = len(document["cameras"])
    document["cameras"].append({
        "type": "perspective", "name": clip.label,
        "perspective": {"yfov": fovs[0], "aspectRatio": aspect, "znear": ZNEAR},
        "extras": {"startFrame": clip.start, "endFrame": clip.end, "fps": fps, "yfovRadians": fovs}})
    node = len(document["nodes"])
    quats = common.continuous_quats([k.rotation for k in shown])
    document["nodes"].append({"name": f"camera_shot_{clip.index + 1:02d}", "camera": number,
                              "translation": list(shown[0].position),
                              "rotation": [float(quats[0][i]) for i in (1, 2, 3, 0)]})
    times = buffer.add([n / fps for n in range(clip.start, clip.end)], "SCALAR", bounds=True)
    animation = document["animations"][0]
    pointer = {"path": "pointer", "extensions": {POINTER: {"pointer": f"/cameras/{number}/perspective/yfov"}}}
    for target, output in (
            ({"node": node, "path": "translation"}, buffer.add([k.position for k in shown], "VEC3")),
            ({"node": node, "path": "rotation"}, buffer.add([q[[1, 2, 3, 0]] for q in quats], "VEC4")),
            (pointer, buffer.add(fovs, "SCALAR"))):
        animation["channels"].append({"sampler": len(animation["samplers"]), "target": target})
        animation["samplers"].append({"input": times, "output": output, "interpolation": "LINEAR"})


def _points(document, buffer, clip):
    if not clip.points:
        return
    accessor = buffer.add(common.spread(clip.points, POINTS_CAP), "VEC3", bounds=True, target=ARRAY_BUFFER)
    document.setdefault("meshes", []).append(
        {"primitives": [{"attributes": {"POSITION": accessor}, "mode": POINTS_MODE}]})
    document["nodes"].append({"name": f"points_shot_{clip.index + 1:02d}",
                              "mesh": len(document["meshes"]) - 1,
                              "extras": {"startFrame": clip.start, "endFrame": clip.end}})


def build(doc, shot=None):
    keys, clips = common.timeline(doc, shot)
    buffer = Buffer()
    document = {"asset": {"version": "2.0", "generator": "clip2rig"}, "extensionsUsed": [POINTER],
                "cameras": [], "nodes": [], "animations": [{"name": "camera", "channels": [], "samplers": []}]}
    for clip in clips:
        _camera(document, buffer, keys, clip, doc["width"] / doc["height"], doc["fps"])
        _points(document, buffer, clip)
    unmeasured = common.unmeasured_spells(doc, shot)
    document.update(
        scene=0, scenes=[{"nodes": list(range(len(document["nodes"]))), "extras": {"shots": [
            {"label": c.label, "startFrame": c.start, "endFrame": c.end, "kind": c.kind} for c in clips],
            # frames without a measured camera, [start, end) like the shots
            **({"unmeasuredFrames": unmeasured} if unmeasured else {})}}],
        bufferViews=buffer.views, accessors=buffer.accessors, buffers=[{"byteLength": len(buffer.data)}])
    return document, bytes(buffer.data)


def export(doc, output, shot=None, **options):
    document, binary = build(doc, shot)
    text = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    chunks = (struct.pack("<I4s", len(text), b"JSON") + text
              + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return common.write_atomic(output, struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)

"""glTF 2.0 binary: per character a joint hierarchy with a skinned bone mesh,
plus the animated cameras written by the camera exporter.

A joint node turns with its primary bone; translations carry what is left, so
every joint is exact. Size changes are the scale of the character's root joint.
A second key just before each cut holds the old pose, so nothing blends across.
An absent character's own node is stepped to scale 0.
"""

import json
import struct

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import common as camera_common, gltf as camera_gltf
from clip2rig.interchange import place
from clip2rig.interchange.export import figure
from clip2rig.motion import guess

FORMAT = {"key": "gltf", "label": "glTF (.glb)", "extension": ".glb",
          "description": "Skeletons with a bone mesh and the camera, opens in Blender, Unity and Unreal.",
          "loses": "Other software may ignore the camera zoom, and the picture is then off where it zooms. Guessed bones are only written in each person's extras (guessedFrames) and look no different. A person who is briefly absent (held) is still drawn as usual (heldFrames in extras).",
          "carries": ("characters", "camera")}

ELEMENT_BUFFER, ARRAY_BUFFER = 34963, 34962
# Seconds before a cut where the outgoing pose is keyed again.
CUT_GAP = 1e-4
TOLERANCE = 1e-5
COLORS = ((.95, .45, .2), (.2, .6, .95), (.35, .8, .35), (.85, .35, .8), (.95, .8, .2))


class Buffer(camera_gltf.Buffer):
    """The camera exporter's buffer, continued, with integer and matrix data."""

    def __init__(self, document, binary):
        self.data = bytearray(binary)
        self.views, self.accessors = document["bufferViews"], document["accessors"]

    def raw(self, array, component, kind, target=None):
        self.data += b"\0" * (-len(self.data) % 4)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.data += array.tobytes()
        self.views.append(view)
        self.accessors.append({"bufferView": len(self.views) - 1, "componentType": component,
                               "count": array.size if kind == "SCALAR" else len(array), "type": kind})
        return len(self.accessors) - 1


def _octahedron(base, tip):
    along = tip - base
    side = np.array([-along[1], along[0], 0.]) * .1
    depth = np.array([0., 0., np.linalg.norm(along) * .1])
    middle = base + along * .15
    points = [base, middle + side, middle + depth, middle - side, middle - depth, tip]
    faces = [(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 1, 4), (5, 1, 2), (5, 2, 3), (5, 3, 4), (5, 4, 1)]
    return points, faces


def _mesh(document, buffer, fig, rest, color, name):
    positions, joints, faces = [], [], []
    for j, parent in enumerate(fig.parents):
        if parent is None or fig.rest_lengths[j] < 1e-6:
            continue
        points, triangles = _octahedron(rest[parent], rest[j])
        faces += [[i + len(positions) for i in t] for t in triangles]
        positions += points
        joints += [parent] * 5 + [j]
    if not positions:
        return None
    weights = np.zeros((len(positions), 4), "<f4")
    weights[:, 0] = 1
    indices = np.zeros((len(positions), 4), "<u1" if len(rest) < 256 else "<u2")
    indices[:, 0] = joints
    attributes = {
        "POSITION": buffer.add(positions, "VEC3", bounds=True, target=ARRAY_BUFFER),
        "JOINTS_0": buffer.raw(indices, 5121 if indices.dtype.itemsize == 1 else 5123, "VEC4", ARRAY_BUFFER),
        "WEIGHTS_0": buffer.add(weights, "VEC4", target=ARRAY_BUFFER)}
    document["materials"].append({"name": f"{name}_bones", "doubleSided": True, "pbrMetallicRoughness": {
        "baseColorFactor": [*color, 1], "metallicFactor": 0, "roughnessFactor": 1}})
    document["meshes"].append({"name": name, "primitives": [{
        "attributes": attributes, "material": len(document["materials"]) - 1,
        "indices": buffer.raw(np.array(faces, "<u2").ravel(), 5123, "SCALAR", ELEMENT_BUFFER)}]})
    return len(document["meshes"]) - 1


def _disc(document, buffer, color, name, segments=16):
    """A flat disc of radius 1 around the origin, facing +z."""
    turns = np.arange(segments) * 2 * np.pi / segments
    rim = np.c_[np.cos(turns), np.sin(turns), np.zeros(segments)]
    faces = [(0, k, k + 1) for k in range(1, segments - 1)]
    document["materials"].append({"name": f"{name}_head", "doubleSided": True, "pbrMetallicRoughness": {
        "baseColorFactor": [*color, 1], "metallicFactor": 0, "roughnessFactor": 1}})
    document["meshes"].append({"name": name, "primitives": [{
        "attributes": {"POSITION": buffer.add(rim, "VEC3", bounds=True, target=ARRAY_BUFFER)},
        "material": len(document["materials"]) - 1,
        "indices": buffer.raw(np.array(faces, "<u2").ravel(), 5123, "SCALAR", ELEMENT_BUFFER)}]})
    return len(document["meshes"]) - 1


def _locals(fig):
    """Per frame local translations (T, J, 3), quaternions (T, J, 4) wxyz and root scale (T,)."""
    bones = [j for j in range(len(fig.parents)) if fig.parents[j] is not None and fig.rest_lengths[j] > 1e-6]
    size = np.median(fig.lengths[:, bones] / fig.rest_lengths[bones], axis=1) if bones else np.ones(len(fig.points))
    size = np.where(size > 1e-9, size, 1.)
    turns = fig.turn()
    world = [figure.plane_rotations(fig.basis, turns[:, j]) for j in range(len(fig.parents))]
    moves, quats = np.zeros_like(fig.points), np.zeros((*fig.points.shape[:2], 4))
    for j, parent in enumerate(fig.parents):
        if parent is None:
            moves[:, j], rotations = fig.points[:, j], world[j]
        else:
            back = np.transpose(world[parent], (0, 2, 1))
            moves[:, j] = np.einsum("tij,tj->ti", back, fig.points[:, j] - fig.points[:, parent]) / size[:, None]
            rotations = back @ world[j]
        quats[:, j] = camera_common.continuous_quats([geometry.quat_from_matrix(r) for r in rotations])
    return moves, quats, size


def _key_frames(count, fps, edges):
    """Key times and the frame each shows: every frame, and before a cut the old one again."""
    keys = [(t / fps, t) for t in range(count)] + [(cut / fps - CUT_GAP, cut - 1) for cut in edges[1:-1]]
    keys.sort()
    return _stored([time for time, _ in keys]), [f for _, f in keys]


def _stored(seconds):
    exact = np.array(seconds, float)
    stored = exact.astype("<f4")
    # Stored times round down: a key stored late would leave its own frame still blending towards it.
    return np.where(stored > exact, np.nextafter(stored, -np.inf, dtype="<f4"), stored)


def _character(document, buffer, doc, person, fig, circle, number, taken, times, frames):
    names = figure.bone_names(person, taken, f"{person['id']}_")
    rest = np.c_[fig.rest, np.zeros(len(fig.rest))]
    first = len(document["nodes"])
    for j, parent in enumerate(fig.parents):
        document["nodes"].append({"name": names[j],
                                  "translation": (rest[j] - rest[parent] if parent is not None else rest[j]).tolist()})
        if parent is not None:
            document["nodes"][first + parent].setdefault("children", []).append(first + j)
    held = guess.ranges(place.held(doc, person))
    root = figure.unique(person["id"], taken)
    marked = guess.column(person)
    guessed = {person["joints"][j]["name"]: guess.ranges(marked[:, j]) for j in range(len(person["joints"]))
               if marked[:, j].any()}
    document["nodes"].append({"name": root, "children": [first], "extras": {
        "label": person["label"], **({"guessedFrames": guessed} if guessed else {}),
        **({"heldFrames": held} if held else {})}})
    holder = len(document["nodes"]) - 1
    document["scenes"][0]["nodes"].append(holder)

    inverse = np.tile(np.eye(4), (len(rest), 1, 1))
    inverse[:, :3, 3] = -rest
    mesh = _mesh(document, buffer, fig, rest, COLORS[number % len(COLORS)], figure.unique(f"{root}_mesh", taken))
    if mesh is not None:
        document["skins"].append({"name": root, "skeleton": first, "joints": list(range(first, first + len(rest))),
                                  "inverseBindMatrices": buffer.add(
                                      np.transpose(inverse, (0, 2, 1)).reshape(-1, 16), "MAT4")})
        document["nodes"].append({"name": f"{root}_mesh", "mesh": mesh, "skin": len(document["skins"]) - 1})
        document["scenes"][0]["nodes"].append(len(document["nodes"]) - 1)

    moves, quats, size = _locals(fig)
    animation = document["animations"][0]

    def channel(node, path, values, default, kind):
        if np.abs(values - default).max() <= TOLERANCE:
            return
        animation["channels"].append({"sampler": len(animation["samplers"]), "target": {"node": node, "path": path}})
        animation["samplers"].append({"input": times, "output": buffer.add(values[frames], kind),
                                      "interpolation": "LINEAR"})

    for j in range(len(rest)):
        node = first + j
        channel(node, "translation", moves[:, j], document["nodes"][node]["translation"], "VEC3")
        channel(node, "rotation", quats[:, j][:, [1, 2, 3, 0]], [0, 0, 0, 1], "VEC4")
    channel(first, "scale", np.repeat(size[:, None], 3, 1), 1, "VEC3")
    if circle is not None:
        centre, radius = circle
        quats = np.array(camera_common.continuous_quats([geometry.quat_from_matrix(r) for r in fig.basis]))
        pose = {"translation": (centre, "VEC3"), "rotation": (quats[:, [1, 2, 3, 0]], "VEC4"),
                "scale": (np.repeat(radius[:, None], 3, 1), "VEC3")}
        disc = figure.unique(f"{root}_head_disc", taken)
        node = len(document["nodes"])
        document["nodes"].append({"name": disc, "extras": {"headCircle": True},
                                  "mesh": _disc(document, buffer, COLORS[number % len(COLORS)], disc),
                                  **{path: values[0].tolist() for path, (values, _kind) in pose.items()}})
        document["nodes"][holder]["children"].append(node)
        for path, (values, kind) in pose.items():
            channel(node, path, values, values[0], kind)
    flips = figure.switches(doc, person)
    if flips:
        animation["channels"].append({"sampler": len(animation["samplers"]),
                                      "target": {"node": holder, "path": "scale"}})
        animation["samplers"].append({
            "input": buffer.add(_stored([t / doc["fps"] for t, _ in flips]), "SCALAR", bounds=True),
            "output": buffer.add([[float(shown)] * 3 for _, shown in flips], "VEC3"), "interpolation": "STEP"})


def export(doc, output, **options):
    doc, keys, clips = figure.stage(doc)
    document, binary = camera_gltf.build(doc["camera"])
    buffer = Buffer(document, binary)
    warning = figure.head_warning(doc)
    if warning:
        document["asset"]["extras"] = {"warning": warning}
    document.setdefault("meshes", [])
    document.update(skins=[], materials=[])
    document["animations"][0]["name"] = "video"
    seconds, frames = _key_frames(doc["frameCount"], doc["fps"], figure.boundaries(doc))
    times = buffer.add(seconds, "SCALAR", bounds=True)
    taken = {node["name"] for node in document["nodes"]}
    for number, person in enumerate(doc["characters"]):
        fig = figure.in_world(doc, keys, clips, person)
        circle = figure.head_in_world(doc, keys, clips, person)
        _character(document, buffer, doc, person, fig, circle, number, taken, times, frames)
    document["buffers"] = [{"byteLength": len(buffer.data)}]
    for key in ("meshes", "skins", "materials"):
        if not document[key]:
            del document[key]
    text = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary = bytes(buffer.data) + b"\0" * (-len(buffer.data) % 4)
    chunks = (struct.pack("<I4s", len(text), b"JSON") + text
              + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return camera_common.write_atomic(output, struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)

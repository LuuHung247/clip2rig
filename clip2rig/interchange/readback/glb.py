"""Read a .glb back: the node tree posed at any time, seen through its own cameras."""

import json
import struct
from pathlib import Path

import numpy as np

from clip2rig.interchange.readback import maths, names
from clip2rig.interchange.readback.report import marked, Found, Track, close, require

SIZES = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TYPES = {5121: "<u1", 5123: "<u2", 5126: "<f4"}


class Glb:
    def __init__(self, path):
        data = Path(path).read_bytes()
        require(data[:4] == b"glTF" and len(data) == struct.unpack_from("<I", data, 8)[0], "the .glb file is cut short")
        size = struct.unpack_from("<I", data, 12)[0]
        self.json = json.loads(data[20:20 + size])
        self.binary = data[28 + size:]
        self.parent = {c: i for i, n in enumerate(self.json["nodes"]) for c in n.get("children", ())}
        self.channels = {(c["target"].get("node"), c["target"]["path"]): c["sampler"]
                         for c in self.json["animations"][0]["channels"] if "node" in c["target"]}

    def array(self, index):
        accessor = self.json["accessors"][index]
        view = self.json["bufferViews"][accessor["bufferView"]]
        width = SIZES[accessor["type"]]
        return np.frombuffer(self.binary, TYPES[accessor["componentType"]], accessor["count"] * width,
                             view["byteOffset"]).reshape(accessor["count"], width).astype(float)

    def sample(self, sampler, times):
        """(Q, width) of one animation sampler."""
        sampler = self.json["animations"][0]["samplers"][sampler]
        keys, values = self.array(sampler["input"])[:, 0], self.array(sampler["output"])
        require(len(keys) == len(values), ".glb file: key and value counts differ")
        if sampler["interpolation"] == "STEP":
            return values[np.maximum(np.searchsorted(keys, times + 1e-6, "right") - 1, 0)]
        return np.stack([np.interp(times, keys, column) for column in values.T], 1)

    def value(self, node, path, times, default):
        if (node, path) in self.channels:
            return self.sample(self.channels[node, path], times)
        return np.tile(np.asarray(self.json["nodes"][node].get(path, default), float), (len(times), 1))

    def world(self, node, times, cache):
        """(Q, 4, 4) of a node."""
        if node not in cache:
            local = np.tile(np.eye(4), (len(times), 1, 1))
            rotation = self.value(node, "rotation", times, [0, 0, 0, 1])
            local[:, :3, :3] = maths.quat_matrix(rotation[:, [3, 0, 1, 2]]) \
                * self.value(node, "scale", times, [1, 1, 1])[:, None, :]
            local[:, :3, 3] = self.value(node, "translation", times, [0, 0, 0])
            parent = self.parent.get(node)
            cache[node] = local if parent is None else self.world(parent, times, cache) @ local
        return cache[node]

    def camera_nodes(self):
        """[(node, camera)] in shot order."""
        found = [(i, self.json["cameras"][n["camera"]]) for i, n in enumerate(self.json["nodes"]) if "camera" in n]
        return sorted(found, key=lambda item: item[1]["extras"]["startFrame"])


def _pointer_fov(glb, number, times):
    """The animated yfov a viewer with KHR_animation_pointer uses, in radians."""
    wanted = f"/cameras/{number}/perspective/yfov"
    for channel in glb.json["animations"][0]["channels"]:
        if channel["target"].get("extensions", {}).get("KHR_animation_pointer", {}).get("pointer") == wanted:
            return glb.sample(channel["sampler"], times)[:, 0]
    return np.full(len(times), glb.json["cameras"][number]["perspective"]["yfov"])


def _camera(glb, promise, times, cache):
    """The camera in force at every moment, with the zoom as each of the two places stores it."""
    count, shots = len(times), glb.camera_nodes()
    require(shots, "the .glb file has no camera")
    position, rotation = np.zeros((count, 3)), np.zeros((count, 3, 3))
    pointer, extras = np.full(count, np.nan), np.full(count, np.nan)
    frame = np.floor(promise.at + 1e-6).astype(int)
    for node, camera in shots:
        info = camera["extras"]
        close(info["fps"], promise.fps, "fps of the .glb camera")
        span = (frame >= info["startFrame"]) & (frame < info["endFrame"])
        matrix = glb.world(node, times, cache)
        position[span], rotation[span] = matrix[span, :3, 3], matrix[span, :3, :3]
        number = glb.json["nodes"][node]["camera"]
        pointer[span] = _pointer_fov(glb, number, times[span])
        fovs = info["yfovRadians"]
        extras[span] = np.interp(promise.at[span] - info["startFrame"], np.arange(len(fovs)), fovs)
    require(np.isfinite(extras).all(), ".glb file: a frame belongs to no camera shot")
    return position, rotation, np.degrees(pointer), np.degrees(extras)


def _circle(glb, holder, times, cache):
    """(Q, rim, 3) of the head disc under a character, or None."""
    for node in glb.json["nodes"][holder].get("children", ()):
        data = glb.json["nodes"][node]
        if data.get("extras", {}).get("headCircle"):
            rim = glb.array(glb.json["meshes"][data["mesh"]]["primitives"][0]["attributes"]["POSITION"])
            matrix = glb.world(node, times, cache)
            return matrix[:, None, :3, 3] + np.einsum("qij,nj->qni", matrix[:, :3, :3], rim)
    return None


def _glides(glb, keys, promise, camera):
    """The joints half a frame before each glide and on the frame before, through that frame's camera."""
    view = tuple(part[promise.glides - 1] for part in camera)
    out = []
    for moments in (promise.glides - .5, promise.glides - 1):
        cache = {}
        points = np.stack([glb.world(k, moments / promise.fps, cache)[:, :3, 3] for k in keys], 1)
        out.append(maths.project(points, view))
    return tuple(out)


def read(path, promise):
    glb, found, cache = Glb(path), Found(), {}
    times = promise.at / promise.fps
    position, rotation, pointer, extras = _camera(glb, promise, times, cache)
    found.cameras = {"zoom channel": (position, rotation, pointer), "zoom in extras": (position, rotation, extras)}
    nodes = glb.json["nodes"]

    def children(node):
        return [(nodes[c].get("name", ""), c) for c in nodes[node].get("children", ())]

    require(sum("label" in n.get("extras", {}) for n in nodes) <= len(promise.people), "the .glb file has an unknown character")
    for person in promise.people:
        holder = next((i for i, n in enumerate(nodes) if n.get("extras", {}).get("label") == person.label
                       and names.pick([(n.get("name", ""), i)], person.id, ()) is not None), None)
        if holder is None:
            continue
        keys = names.joints(person, children, children(holder), f"{person.id}_")
        points = np.stack([glb.world(k, times, cache)[:, :3, 3] for k in keys], 1)
        scale = glb.value(holder, "scale", times, [1, 1, 1])
        shown = scale.min(1) > .5
        # A hidden character has no size: there is nothing to place.
        screen = maths.project(np.where(shown[:, None, None], points, position[:, None] - rotation[:, None, :, 2]),
                               (position, rotation, pointer))
        spans = nodes[holder]["extras"].get("guessedFrames", {})
        found.people[person.id] = Track(screen, shown, guessed=marked(
            person, {person.names.index(joint): found_at for joint, found_at in spans.items()}))
        kept = np.zeros(promise.count, bool)
        for start, end in nodes[holder]["extras"].get("heldFrames", ()):
            kept[start:end] = True
        found.people[person.id].kept = kept
        if promise.glides.size:
            found.held[person.id] = _glides(glb, keys, promise, (position, rotation, pointer))
        if person.head is not None:
            rim = _circle(glb, holder, times, cache)
            require(rim is not None, f"{person.id}: the .glb file lacks the head circle")
            flat = maths.project(rim, (position, rotation, pointer))
            centre = maths.project(rim.mean(1, keepdims=True), (position, rotation, pointer))[:, 0]
            found.head(person, promise, centre, np.linalg.norm(flat - centre[:, None], axis=2).mean(1))
    return found

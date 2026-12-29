"""The written 3D files as one Blender script (5.0 or newer), and a page of text on what in them is a guess.

Per person and shot the stage version is taken where its verdict lets it, else the film version, else the person is
hidden. Scene: metres, z up, floor at 0; frame k of the files is Blender's frame k + 1.
"""

import json
import math
from pathlib import Path

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import blender as camera_blender, common
from clip2rig.interchange.export import blender as flat
from clip2rig.motion3d import bvh, maths, skeleton

CM = .01
END_BONE = 10.          # cm at most, for a bone nothing follows
AROUND = 2              # metres of floor around the people
FLOOR_LIMIT = 50        # metres; a floor larger than that is of no use
HIDDEN = "hidden"

SCRIPT = flat.ARMATURES + '''
from pathlib import Path

PEOPLE = json.loads(__PEOPLE__)


def moves(obj, person, names):
    """The file's joints rest along the world's axes, a bone in its own: the same turn, seen from there."""
    rest, tracks = [obj.data.bones[name].matrix_local for name in names], {}
    for name, matrix, turns in zip(names, rest, person["turns"]):
        base, quats = matrix.to_quaternion(), []
        for turn in turns:
            quat = base.inverted() @ Quaternion(turn) @ base
            if quats:
                quat.make_compatible(quats[-1])
            quats.append(quat)
        tracks[name] = {"rotation_quaternion": quats}
    into = rest[0].to_3x3().transposed()
    tracks[names[0]]["location"] = [into @ (Vector(at) - rest[0].translation) for at in person["root"]]
    return tracks


def add_floor(scene):
    (x1, y1), (x2, y2) = PEOPLE["floor"]
    across, corners, faces = x2 - x1 + 1, [], []
    for y in range(y1, y2 + 1):
        for x in range(x1, x2 + 1):
            corners.append((x, y, 0))
            if x < x2 and y < y2:
                k = len(corners) - 1
                faces.append((k, k + 1, k + across + 1, k + across))
    mesh = bpy.data.meshes.new("Floor")
    mesh.from_pydata(corners, [], faces)
    floor = bpy.data.objects.new("Floor", mesh)
    floor.display_type, floor.hide_render = "WIRE", True      # a guide; rendered it would cover the film
    scene.collection.objects.link(floor)


def film_behind(scene):
    """The film behind the camera's view, when it lies beside this script."""
    here = [globals().get("__file__")] + [bpy.path.abspath(text.filepath) for text in bpy.data.texts if text.filepath]
    paths = [Path(path).parent / PEOPLE["film"] for path in here if path]
    found = next((path for path in paths if path.is_file()), None)
    if found is None:
        return print("No film behind the camera: put %s beside this script and run it again." % PEOPLE["film"])
    camera = scene.camera.data
    behind = camera.background_images.new()
    behind.image = bpy.data.images.load(str(found))
    behind.frame_method = "STRETCH"
    user = behind.image_user
    user.frame_start, user.frame_duration, user.frame_offset = 1, scene.frame_end, PEOPLE["first"]
    user.use_auto_refresh = True
    camera.show_background_images = True


def add_people():
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.scale_length = "METRIC", 1
    if {obj.name for obj in scene.objects} == {"Camera", "Cube", "Light", "Clip2rigCamera"}:
        bpy.data.objects.remove(bpy.data.objects["Cube"])      # of a new file; it would stand among the people
    add_floor(scene)
    for person in PEOPLE["people"]:
        obj, names = build_armature(scene, person)
        bake(obj, moves(obj, person, names), set(PEOPLE["cuts"]))
        key_hidden(obj, person["hidden"])
        key_property(obj, "bad", person["bad"])
    film_behind(scene)
    scene.frame_set(1)


add_people()
'''


def switches(flags):
    """[[Blender frame, state]] at the first frame and wherever the state changes."""
    return [[int(t) + 1, bool(flags[t])] for t in (0, *np.flatnonzero(np.diff(flags.astype(int))) + 1)]


def marked(count, ranges):
    found = np.zeros(count, bool)
    for a, b in ranges:
        found[a:b + 1] = True
    return found


class Person:
    """One person of the written files with the version taken in every shot."""

    def __init__(self, folder, versions, who, label):
        """versions: {"stage" | "film": its document}, the first is preferred."""
        self.who, self.label = who, label
        self.entries = {name: next(p for p in document["persons"] if p["person"] == who)
                        for name, document in versions.items()}
        files = {name: bvh.read((folder / entry["file"]).read_text()) for name, entry in self.entries.items()}
        entry, file = self.entries["film"], files["film"]
        self.file, self.names, self.parents, self.offsets = entry["file"], file["names"], file["parents"], file["offsets"]
        self.root, self.turns = file["root"].copy(), file["rotations"].copy()
        count = len(self.root)
        self.absent = marked(count, entry["absent"])
        self.hidden = self.absent | marked(count, [gap["range"] for gap in entry["needsPose"]])
        self.bad, self.taken = np.zeros(count, bool), []      # (range, version or HIDDEN, its verdict)
        for n, shot in enumerate(entry["verdict"]):
            a, b = shot["range"]
            name = next((name for name, e in self.entries.items() if e["verdict"][n]["usable"]), HIDDEN)
            if self.hidden[a:b + 1].all():
                name = HIDDEN
            elif name == HIDDEN:
                self.hidden[a:b + 1] = True
            else:
                shot = self.entries[name]["verdict"][n]
                self.root[a:b + 1], self.turns[a:b + 1] = files[name]["root"][a:b + 1], files[name]["rotations"][a:b + 1]
                self.bad |= marked(count, shot["badFrames"]) & ~self.hidden
            self.taken.append(((a, b), name, shot))

    def tails(self, rest):
        """Where each bone ends: at the joint that follows it, else a little further on."""
        found = []
        for j, name in enumerate(self.names):
            child = "Spine" if name == "Hips" else skeleton.CHILD.get(name)
            step = self.offsets[j] * min(1, END_BONE / max(np.linalg.norm(self.offsets[j]), 1e-9))
            found.append(rest[self.names.index(child)] if child else rest[j] + step)
        return np.array(found)

    def payload(self):
        axes = camera_blender.TO_BLENDER
        rest = np.zeros_like(self.offsets)
        for j, parent in enumerate(self.parents):
            rest[j] = rest[parent] + self.offsets[j] if parent >= 0 else 0
        rest[:, 1] -= rest[:, 1].min()          # at rest the body stands on the floor
        place = lambda points: np.round(points @ axes.T * CM, 6).tolist()
        turned = axes @ self.turns @ axes.T
        quats = [np.round(common.continuous_quats([geometry.quat_from_matrix(m) for m in turned[:, j]]), 7).tolist()
                 for j in range(len(self.names))]
        bones = [{"name": name, "parent": None if parent < 0 else parent, "head": head, "tail": tail}
                 for name, parent, head, tail in zip(self.names, self.parents, place(rest), place(self.tails(rest)))]
        return {"name": self.label, "label": self.label, "bones": bones, "root": place(self.root), "turns": quats,
                "hidden": switches(self.hidden), "bad": switches(self.bad)}


def camera_payload(document):
    """The DATA of the camera script."""
    axes, positions, rotations, lenses = camera_blender.TO_BLENDER, [], [], []
    for view in document["frames"]:
        at = np.array(view["position"])
        ahead = maths.unit(np.array(view["target"]) - at)
        right = maths.unit(np.cross(ahead, view["up"]))
        positions.append(np.round(axes @ at * CM, 6).tolist())
        rotations.append(geometry.quat_from_matrix(axes @ np.stack([right, np.cross(right, ahead), -ahead], 1)))
        lenses.append(round(camera_blender.SENSOR_HEIGHT / 2 / math.tan(math.radians(view["fovY"]) / 2), 6))
    return {"width": document["width"], "height": document["height"], "fps": document["fps"],
            "sensorHeight": camera_blender.SENSOR_HEIGHT, "positions": positions, "lenses": lenses,
            "rotations": [np.round(q, 7).tolist() for q in common.continuous_quats(rotations)],
            "shots": [{"number": n, "start": shot["range"][0], "end": shot["range"][1] + 1, "label": f"Shot {n}", "points": []}
                      for n, shot in enumerate(document["floor"]["shots"], 1)]}


def floor_of(people):
    """Whole metres around everybody who is shown: [[x, y], [x, y]]."""
    shown = [person.root[~person.hidden] @ camera_blender.TO_BLENDER.T * CM for person in people]
    every = np.concatenate([*shown, np.zeros((1, 3))])[:, :2]
    every = every[(np.abs(every) < FLOOR_LIMIT).all(1)]
    return [np.floor(every.min(0) - AROUND).astype(int).tolist(), np.ceil(every.max(0) + AROUND).astype(int).tolist()]


def load(folder, name, labels):
    """({"stage" | "film": document}, [Person]) of what `motion3d write --stage` left in the folder."""
    versions = {key: json.loads((Path(folder) / f"{name}{part}-camera.json").read_text())
                for key, part in (("stage", "-stage"), ("film", ""))}
    return versions, [Person(Path(folder), versions, entry["person"], labels.get(entry["person"], entry["person"]))
                      for entry in versions["film"]["persons"]]


def export(folder, name, labels, first=0):
    """Write <name>-blender.py. first: the film's frame that is frame 0 of the files. Returns what load() found."""
    versions, people = load(folder, name, labels)
    document = versions["film"]
    camera = camera_payload(document)
    data = {"people": [person.payload() for person in people], "cuts": [shot["end"] for shot in camera["shots"][:-1]],
            "floor": floor_of(people), "film": f"{name}-film.mp4", "first": first}
    literal = lambda value: repr(json.dumps(value, separators=(",", ":"), allow_nan=False))
    text = camera_blender.SCRIPT.replace("__PAYLOAD__", literal(camera)) + SCRIPT.replace("__PEOPLE__", literal(data))
    common.write_atomic(Path(folder) / f"{name}-blender.py", text)
    return versions, people

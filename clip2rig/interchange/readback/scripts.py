"""Read the data inside the Blender and After Effects scripts. The scripts
themselves are not run here: what they do with the data is not checked."""

import ast
import json
import re
from pathlib import Path

import numpy as np

from clip2rig.interchange.readback import maths
from clip2rig.interchange.readback.expected import safe_name
from clip2rig.interchange.readback.report import marked, Found, Track, close, require

# Blender is z up: ours (x, y, z) is its (x, -z, y).
TO_BLENDER = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
# After Effects is y down with z into the screen.
FLIP = np.diag([1., -1., -1.])


def _literal(text, name):
    match = re.search(name + r" = json\.loads\((.*)\)\n", text)
    return None if match is None else json.loads(ast.literal_eval(match.group(1)))


def _value(text, name, required=True):
    match = re.search(rf"var {name} = ([\[{{].*[\]}}]);\n", text)
    require(match is not None or not required, f"the script file lacks the data block {name}")
    return json.loads(match.group(1)) if match else None


def blender_data(path):
    text = Path(path).read_text(encoding="utf-8")
    require(text.endswith(("main()\n", "add_characters()\n")), "the Blender script is cut short")
    compile(text, "blender", "exec")
    return _literal(text, "DATA"), _literal(text, "CHARACTERS")


def _blender_person(data, person, promise):
    require([b["name"] for b in data["bones"]] == [safe_name(n) for n in person.bones]
            and [b["parent"] for b in data["bones"]] == list(person.parents), f"{person.id}: bones were changed")
    heads, turns = np.array(data["heads"], float), np.array(data["turns"], float)
    close(len(heads), promise.count, f"frame count of {person.id}")
    rest = np.array([np.subtract(b["tail"], b["head"]) for b in data["bones"]])
    # What the script keys: the head's place, the bone's turn from rest and its own length.
    points = heads + np.einsum("tjik,jk->tji", turns, rest) * np.array(data["stretch"], float)[..., None]
    points[:, 0] = heads[:, 0]
    hidden = np.zeros(promise.count, bool)
    for frame, state in data["hidden"]:
        hidden[frame - 1:] = state
    guessed = np.zeros(person.guessed.shape)
    for index, switches in data["guessed"]:
        for frame, value in switches:
            guessed[frame - 1:, index] = value
    kept = np.zeros(promise.count, bool)
    for frame, state in data["held"]:
        kept[frame - 1:] = state
    return points @ TO_BLENDER, ~hidden, guessed, kept


def _check_shots(camera, promise, tool):
    """The script holds the last key of each shot listed here: a missing one glides across a cut."""
    if promise.shot_ends is not None:
        require([s["end"] for s in camera["shots"]] == list(promise.shot_ends),
                f"the camera in the {tool} script lacks or misplaces a cut")


def blender(path, promise):
    camera, characters = blender_data(path)
    found = Found()
    close(camera["fps"], promise.fps, "fps in the Blender script")
    close(len(camera["positions"]), promise.count, "camera frame count in the Blender script")
    _check_shots(camera, promise, "Blender")
    track = (np.array(camera["positions"], float) @ TO_BLENDER,
             TO_BLENDER.T @ maths.quat_matrix(camera["rotations"]),
             np.degrees(2 * np.arctan(camera["sensorHeight"] / 2 / np.array(camera["lenses"], float))))
    track = tuple(part[promise.of] for part in track)
    found.cameras = {"Blender": track}
    if not promise.people:
        return found
    require(characters is not None, "the Blender script has no characters")
    require(characters["cuts"] == list(promise.edges[1:-1]), "the Blender script lacks or misplaces a cut")
    for data in characters["characters"]:
        person = next((p for p in promise.people if p.id == data["name"]), None)
        require(person is not None, f"the Blender script has an unknown character {data['name']}")
        points, shown, guessed, kept = _blender_person(data, person, promise)
        found.people[person.id] = Track(maths.project(points[promise.of], track), shown[promise.of], guessed=guessed,
                                        kept=kept)
    return found


def ae_data(path):
    text = Path(path).read_text(encoding="ascii")
    require(text.endswith("}());\n"), "the After Effects script is cut short")
    people = _value(text, "PEOPLE", required=False) or []      # the camera's own script has none
    return _value(text, "DATA"), people, _value(text, "CUTS", required=False)


def ae_rotations(orientations):
    """(T, 3, 3) of After Effects orientations in degrees, applied as Rx Ry Rz."""
    x, y, z = np.radians(np.array(orientations, float)).T
    return maths.turn("x", x) @ maths.turn("y", y) @ maths.turn("z", z)


def aftereffects(path, promise):
    camera, people, cuts = ae_data(path)
    found = Found()
    frames = np.arange(promise.count) / promise.fps
    close(camera["fps"], promise.fps, "fps in the After Effects script")
    close(camera["times"], frames, "time of each frame in the After Effects script")
    _check_shots(camera, promise, "After Effects")
    half = promise.height / 2
    centre = np.array([promise.width / 2, half, 0.])
    track = ((np.array(camera["positions"], float) - centre) / half @ FLIP,
             FLIP @ ae_rotations(camera["orientations"]) @ FLIP,
             np.degrees(2 * np.arctan(half / np.array(camera["zooms"], float))))
    track = tuple(part[promise.of] for part in track)
    found.cameras = {"After Effects": track}
    require(not promise.people or cuts == list(promise.edges[1:]), "the After Effects script lacks a cut")
    for data in people:
        person = next((p for p in promise.people if p.id == data["id"]), None)
        require(person is not None, f"the After Effects script has an unknown character {data['id']}")
        require([j["name"] for j in data["joints"]] == [safe_name(f"{person.id}_{n}") for n in person.bones]
                and data["bones"] == [[p, j] for j, p in enumerate(person.parents) if p is not None],
                f"{person.id}: joints or bones were changed")
        points = np.stack([np.array(j["positions"], float) for j in data["joints"]], 1)
        close(len(points), promise.count, f"frame count of {person.id}")
        level = np.full(promise.count, 100.)
        for time, value in zip(data["opacity"]["times"], data["opacity"]["values"]):
            level[frames >= time - 1e-6] = value
        shown = level > 0
        points = (points - centre) / half @ FLIP
        spans = {j: [(round(at * promise.fps), round((at + length) * promise.fps))
                     for at, length in joint.get("guessed", ())] for j, joint in enumerate(data["joints"])}
        found.people[person.id] = Track(maths.project(points[promise.of], track), shown[promise.of],
                                        guessed=marked(person, spans), kept=shown & (level < 90))
        if person.head is not None:
            require(data.get("head"), f"{person.id}: the After Effects script lacks the head circle")
            middle, edge = (maths.project(((np.array(m["positions"], float) - centre) / half @ FLIP)[promise.of, None],
                                          track)[:, 0] for m in data["head"])
            found.head(person, promise, middle, np.linalg.norm(edge - middle, axis=1))
    return found

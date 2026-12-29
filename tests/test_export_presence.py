"""Presence read back from every export, frame by frame, against motion.json.

A frame is "shown" (present), "held" (absent for under half a second: the pose
is kept as a help, and the file says so) or "hidden"."""

import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from clip2rig import pipeline
from clip2rig.interchange import readback, schema
from clip2rig.interchange.export import registry
from clip2rig.interchange.readback import glb, moho, scripts, spine
from tests import export_samples
from tests.test_moho_download import with_head

SHORT, LONG = range(4, 9), range(20, 34)


def document():
    doc = export_samples.document()
    count = doc["frameCount"]
    first, second = doc["characters"]
    return schema.validate({**doc, "characters": [
        {**first, "present": [t not in SHORT for t in range(count)]},
        {**second, "present": [t not in LONG for t in range(count)]}]})


def wanted(doc):
    """Straight from motion.json and FORMAT.md, not from the exporters' code."""
    out = {}
    for person in doc["characters"]:
        states = ["shown" if here else "held" for here in person["present"]]
        t = 0
        while t < len(states):
            end = t
            while end < len(states) and states[end] == "held":
                end += 1
            if end - t >= .5 * doc["fps"]:
                states[t:end] = ["hidden"] * (end - t)
            t = max(end, t + 1)
        out[person["id"]] = states
    return out


def states(shown, held):
    return ["hidden" if not s else "held" if h else "shown" for s, h in zip(shown, held)]


def spread(count, spans):
    out = np.zeros(count, bool)
    for start, end in spans:
        out[start:end] = True
    return out


def from_moho(path, doc):
    project = moho.project(path)
    frames = np.arange(doc["frameCount"]) + 1.
    keys = project["animated_values"]["timeline_markers"]
    layers = [x for x in project["layers"] if x["type"] == "BoneLayer"]
    out, held = {}, set()
    marks = dict(zip(keys["when"], keys["val"]))
    now = set()
    for t in range(doc["frameCount"]):
        text = marks.get(t + 1, "")
        for part in text.split(" · "):
            if part.startswith("held: "):
                now = set(part.removeprefix("held: ").split(", "))
            elif part == "end held":
                now = set()
        held |= {(who, t) for who in now}
    for person, layer in zip(doc["characters"], layers):
        _points, shown = moho.layer_points(layer, frames)
        marked = [(person["id"], t) in held for t in range(doc["frameCount"])]
        for t in np.flatnonzero(marked):        # held is also drawn pale, never as a normal figure
            for art in layer["layers"]:
                alpha = art["layer_effects"].get("alpha")
                assert alpha and moho.channel(alpha, np.array([t + 1.]))[0] < .9, (art["name"], t)
        out[person["id"]] = states(shown, marked)
    return out


def from_gltf(path, doc):
    file = glb.Glb(path)
    times = np.arange(doc["frameCount"]) / doc["fps"]
    out = {}
    for i, node in enumerate(file.json["nodes"]):
        if "label" in node.get("extras", {}):
            shown = file.value(i, "scale", times, [1, 1, 1]).min(1) > .5
            out[node["name"]] = states(shown, spread(len(times), node["extras"].get("heldFrames", ())))
    return out


def from_blender(path, doc):
    count, out = doc["frameCount"], {}
    for person in scripts.blender_data(path)[1]["characters"]:
        series = {}
        for key in ("hidden", "held"):
            flags = np.zeros(count, bool)
            for frame, value in person[key]:
                flags[frame - 1:] = value
            series[key] = flags
        out[person["name"]] = states(~series["hidden"], series["held"])
    return out


def from_aftereffects(path, doc):
    frames = np.arange(doc["frameCount"]) / doc["fps"]
    out = {}
    for person in scripts.ae_data(path)[1]:
        level = np.full(len(frames), 100.)
        for time, value in zip(person["opacity"]["times"], person["opacity"]["values"]):
            level[frames >= time - 1e-6] = value
        out[person["id"]] = states(level > 0, (level > 0) & (level < 90))
    return out


def from_spine(path, doc):
    file = spine.Spine(path)
    world = file.world(np.arange(doc["frameCount"]) / doc["fps"])
    out = {}
    for person in doc["characters"]:
        spans = []
        for event in file.json["animations"]["video"].get("events", ()):
            who, rest = event["string"].split(" ", 1)
            if event["name"] == "held" and who == person["id"]:
                start, last = map(int, rest.split("-"))
                spans.append((start, last + 1))
        out[person["id"]] = states(world[person["id"]][2] > 1e-6, spread(doc["frameCount"], spans))
    return out


def from_csv(path, doc):
    lines = path.read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    out = {p["id"]: [None] * doc["frameCount"] for p in doc["characters"]}
    for line in lines[1:]:
        row = dict(zip(head, line.split(",")))
        out[row["character"]][int(row["frame"])] = states([row["visible"] == "1"], [row["held"] == "1"])[0]
    return out


def from_bvh(path, doc):
    with zipfile.ZipFile(path) as archive:
        text = archive.read("guesses.txt").decode()
    out = {}
    for person in doc["characters"]:
        series = {}
        for word in ("held", "absent"):
            found = re.findall(rf"^{person['id']} {word} (\d+)(?:-(\d+))?$", text, re.M)
            series[word] = spread(doc["frameCount"], [(int(a) - 1, int(b or a)) for a, b in found])
        out[person["id"]] = states(~series["absent"], series["held"])
    return out


def from_json(path, doc):
    return wanted(json.loads(path.read_text(encoding="utf-8")))


READ = {"json": from_json, "moho": from_moho, "gltf": from_gltf, "blender": from_blender, "bvh": from_bvh,
        "spine": from_spine, "aftereffects": from_aftereffects, "csv": from_csv}


class Presence(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_every_export_agrees_with_the_document_on_every_frame(self):
        doc = document()
        want = wanted(doc)
        self.assertEqual({s for row in want.values() for s in row}, {"shown", "held", "hidden"})
        self.assertEqual(set(READ), set(registry()))
        for key, adapter in registry().items():
            with self.subTest(key):
                path = adapter.export(doc, self.folder / f"a{adapter.FORMAT['extension']}")
                readback.verify(doc, key, path)
                self.assertEqual(READ[key](path, doc), want)

    def test_a_file_that_forgets_a_hold_is_refused(self):
        doc = document()
        plain = schema.validate({**doc, "characters": [{**c, "present": [True] * doc["frameCount"]}
                                                       if c["id"] == "P1" else c for c in doc["characters"]]})
        for key, adapter in registry().items():
            if key == "json":
                continue
            with self.subTest(key):
                path = adapter.export(plain, self.folder / f"a{adapter.FORMAT['extension']}")
                with self.assertRaises(readback.ReadbackError):
                    readback.verify(doc, key, path)

    def test_a_held_guessed_frame_without_a_measured_camera_says_all_three(self):
        doc = document()
        shot = doc["camera"]["shots"][0]
        lost = range(SHORT.start, SHORT.start + 3)      # begins on the same frame as the hold
        frames = [{**f, "valid": False} if f["frame"] in lost else f for f in shot["frames"]]
        person = doc["characters"][0]
        joint = person["joints"][-1]["name"]
        guessed = [t in SHORT for t in range(doc["frameCount"])]
        doc = schema.validate({**doc, "camera": {**doc["camera"],
                                                 "shots": [{**shot, "frames": frames}, *doc["camera"]["shots"][1:]]},
                               "characters": [{**person, "drawAsGuess": {**person.get("drawAsGuess", {}), joint: guessed}},
                                              *doc["characters"][1:]]})
        span, want, files = (lost.start, lost.stop), wanted(doc), {}
        for key, adapter in registry().items():
            with self.subTest(key):
                files[key] = adapter.export(doc, self.folder / f"{key}{adapter.FORMAT['extension']}")
                readback.verify(doc, key, files[key])
                self.assertEqual(READ[key](files[key], doc), want)

        keys = moho.project(files["moho"])["animated_values"]["timeline_markers"]
        first = dict(zip(keys["when"], keys["val"]))[lost.start + 1].split(" · ")
        for start in ("camera unmeasured", "held: ", "guessed: "):
            self.assertTrue(any(part.startswith(start) for part in first), (start, first))

        header, *rows = [line.split(",") for line in files["csv"].read_text(encoding="utf-8").splitlines()]
        self.assertEqual(header[-4:], ["guessed", "missing_reason", "held", "camera_state"])
        both = [dict(zip(header, row)) for row in rows]
        row = next(r for r in both if (r["character"], r["joint"], r["frame"])
                   == (person["id"], joint, str(lost.start)))
        self.assertEqual((row["guessed"], row["held"], row["camera_state"]), ("1", "1", "estimated"))

        saved = json.loads(files["json"].read_text(encoding="utf-8"))
        self.assertEqual([tuple(x) for x in saved["camera"]["unmeasuredFrames"]], [span])
        scene = glb.Glb(files["gltf"]).json["scenes"][0]["extras"]
        self.assertEqual([tuple(x) for x in scene["unmeasuredFrames"]], [span])
        for read, key in ((scripts.blender_data, "blender"), (scripts.ae_data, "aftereffects")):
            self.assertIn("camera unmeasured", str(read(files[key])[0]["marks"]), key)

    def test_the_job_download_marks_the_hold_too(self):
        data = with_head("fixed")
        for t in range(4, 9):
            data["frames"][t] = {**data["frames"][t], "available": False}
        path = pipeline.write_motion_project(data, self.folder / "b.moho", fixed=True)
        project = moho.project(path)
        marks = dict(zip(*(project["animated_values"]["timeline_markers"][k] for k in ("when", "val"))))
        self.assertIn("held: P1", marks[5])
        self.assertIn("end held", marks[10])


if __name__ == "__main__":
    unittest.main()

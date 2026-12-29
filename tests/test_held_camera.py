"""Frames without a measured camera, shot by shot: every output draws what the solve has for them, and
says which they are."""

import ast
import csv
import json
import re
import struct
import unittest
import zipfile

from clip2rig.camera import schema as camera_schema, service as camera_service
from clip2rig.camera.export import aftereffects as camera_aftereffects, common as camera_common
from clip2rig.interchange import readback, schema
from tests import export_samples
from tests.export_case import Case

FORMATS = ("json", "moho", "gltf", "blender", "bvh", "spine", "aftereffects", "csv")
STILL = [1, 0, 0, 0]


def link(scale, rotation, position):
    return {"scale": scale, "rotation": rotation, "position": position, "method": "scene", "confidence": "low"}


def after_a_cut(invalid=()):
    """A made-up video: a travelling 3D shot, then a 2D shot linked into the shared world, its plane behind
    the first shot's cameras. invalid: frames of the second shot, counted from its start, without a camera."""
    doc = export_samples.document()
    cut, count = export_samples.CUT, doc["frameCount"]
    second, first = doc["camera"]["shots"]
    first = {**first, "index": 0, "start": 0, "end": cut,
             "frames": [{**f, "frame": t} for t, f in enumerate(first["frames"][:cut])]}
    frames = [camera_schema.frame_entry(cut + n, (.01 * n, 0, 1), STILL, 90, valid=n not in invalid)
              for n in range(count - cut)]
    second = {**second, "index": 1, "start": cut, "end": count, "frames": frames,
              "world": link(2., STILL, [0, 0, 20.])}
    return schema.validate({**doc, "camera": {**doc["camera"], "shots": [first, second]}})


def second_shot():
    return export_samples.document()["frameCount"] - export_samples.CUT


def cases():
    length = second_shot()
    return {"start": range(8), "middle": range(10, 14), "end": range(length - 8, length), "all": range(length)}


def unmarked(path):
    """What a written file says, the mark itself taken out (a .moho is a zip)."""
    parts = [path.read_bytes()]
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as packed:
            parts = [name.encode() + packed.read(name) for name in packed.namelist()]
    drop = (rb'"rollParted": ?23\.0,? ?',       # and what Moho's writer makes new each time
            rb'"(created_date|modified_date|uuid)": ?"[^"]*"', rb'"random_num": ?[0-9]+',
            rb"[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}")
    return [re.sub(b"|".join(drop), b"", part) for part in parts]


class HeldCamera(Case):
    def keys(self, doc):
        return camera_common.timeline(doc["camera"])[0]

    def test_a_frame_without_a_measurement_keeps_the_camera_the_solve_has_for_it(self):
        plain = self.keys(after_a_cut())
        for name, invalid in cases().items():
            with self.subTest(name=name):
                self.assertEqual(self.keys(after_a_cut(invalid)), plain)

    def test_a_shot_without_a_camera_holds_the_one_before_it(self):
        doc = after_a_cut()
        second = doc["camera"]["shots"][1]
        doc["camera"]["shots"][1] = {**second, "kind": "failed", "frames": []}
        keys = self.keys(doc)
        cut = export_samples.CUT
        self.assertEqual(keys[cut:], [keys[cut - 1]] * second_shot())
        self.assertEqual(camera_common.states(doc["camera"])[cut - 1:cut + 2], ["measured", "held", "held"])

    def test_the_frames_are_named_by_what_their_camera_is(self):
        doc = after_a_cut(range(10, 14))
        cut = export_samples.CUT
        doc["camera"]["shots"][1]["frames"][11]["observed"] = False
        self.assertEqual(camera_common.states(doc["camera"])[cut + 9:cut + 15],
                         ["measured", "estimated", "blended", "estimated", "estimated", "measured"])
        self.assertEqual(camera_common.unmeasured_spells(doc["camera"]), [(cut + 10, cut + 14)])
        self.assertEqual(camera_common.unmeasured_spells(doc["camera"], 1), [(10, 14)])
        self.assertEqual(camera_common.unmeasured_spells(doc["camera"], 0), [])
        self.assertIn(f"{cut + 11}-{cut + 14}", camera_common.unmeasured_note(doc["camera"]))
        self.assertEqual(camera_common.unmeasured_note(doc["camera"], 0), "")

    def test_a_frame_without_background_is_called_what_was_really_done_with_it(self):
        cut, length = export_samples.CUT, second_shot()
        for blind, state, transition in ((range(10, 13), "blended", None), (range(0, 3), "held", None),
                                         (range(length - 3, length), "held", None),
                                         (range(length), "estimated", None),
                                         (range(3, 6), "held", {"in": 3, "out": 0})):
            with self.subTest(blind=blind, transition=transition):
                camera = after_a_cut(blind)["camera"]
                shot = camera["shots"][1]
                for n in blind:
                    shot["frames"][n]["observed"] = False
                if transition:                  # carried on from a clean frame: not an end of a blend
                    shot["transition"] = transition
                    for frame in shot["frames"][:3]:
                        frame["valid"] = False
                self.assertEqual({camera_common.states(camera)[cut + n] for n in blind}, {state})

    def test_every_camera_file_says_which_frames_were_not_measured(self):
        cut = export_samples.CUT
        camera = after_a_cut(range(10, 14))["camera"]
        plain = after_a_cut()["camera"]
        start, end = cut + 10, cut + 14
        for key in ("moho", "blender", "aftereffects", "gltf", "csv", "json", "nuke"):
            with self.subTest(format=key):
                path = self.camera_file(key, camera)
                readback.verify_camera(camera, key, path)
                said, clean = self.said(key, path), self.said(key, self.camera_file(key, plain, "plain"))
                if key == "nuke":
                    self.assertEqual(said, clean)       # numbers only: the warning goes with the download
                    continue
                if key == "moho":
                    markers = dict(zip(said["when"], said["val"]))
                    self.assertIn(camera_common.UNMEASURED_FROM, markers[start + 1])
                    self.assertIn(camera_common.UNMEASURED_TO, markers[end + 1])
                    self.assertNotIn(camera_common.UNMEASURED_FROM, json.dumps(clean, ensure_ascii=False))
                elif key in ("blender", "aftereffects"):
                    self.assertEqual([frame for frame, _ in said], [start, end])
                    self.assertEqual(clean, [])
                elif key == "gltf":
                    self.assertEqual((said, clean), ([[start, end]], []))
                elif key == "csv":
                    self.assertEqual(said[start - 1:start + 1], ["measured", "estimated"])
                    self.assertEqual(set(clean), {"measured"})
                else:
                    self.assertEqual(said["unmeasuredFrames"], [[start, end]])
                    self.assertEqual(said["shots"][1]["frames"][10]["state"], "estimated")
                    self.assertNotIn("state", said["shots"][1]["frames"][9])
                    self.assertIs(said["shots"][1]["frames"][10]["valid"], False)
                    self.assertEqual(clean, plain)

    def test_a_shot_starting_unmeasured_keeps_its_label_in_after_effects(self):
        camera = after_a_cut(range(8))["camera"]
        data = camera_aftereffects.payload(camera)
        self.assertIn(camera_common.UNMEASURED_FROM, data["shots"][1]["label"])
        self.assertEqual([frame for frame, _ in data["marks"]], [export_samples.CUT + 8])

    def camera_file(self, key, camera, name="camera"):
        item = camera_service.registry()[key]
        return item["export"](camera, self.root / f"{name}-{key}{item['extension']}")

    def said(self, key, path):
        """What the file says about unmeasured frames."""
        if key == "moho":
            with zipfile.ZipFile(path) as packed:
                project = json.loads(packed.read("Project.mohoproj"))
            return project["animated_values"]["timeline_markers"]
        if key in ("blender", "aftereffects"):
            text = path.read_text(encoding="utf-8")
            if key == "blender":
                data = json.loads(ast.literal_eval(re.search(r"DATA = json\.loads\((.*)\)\n", text)[1]))
            else:
                data = json.loads(re.search(r"var DATA = (.*);\n", text)[1])
            return data.get("marks", [])
        if key == "gltf":
            raw = path.read_bytes()
            document = json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])
            return document["scenes"][0]["extras"].get("unmeasuredFrames", [])
        if key == "csv":
            with open(path, encoding="utf-8") as table:
                return [row["camera_state"] for row in csv.DictReader(table)]
        if key == "json":
            return json.loads(path.read_text(encoding="utf-8"))
        return path.read_bytes()

    def test_a_mark_on_a_shot_moves_no_camera(self):
        plain = after_a_cut(range(8))           # frames the solver rejected stay rejected
        marked = after_a_cut(range(8))
        second = marked["camera"]["shots"][1]
        second["quality"] = {**second["quality"], "rollParted": 23.}
        self.assertEqual(self.keys(marked), self.keys(plain))
        for key in FORMATS:
            with self.subTest(format=key):
                said = unmarked(self.write(key, marked))
                self.assertEqual(said, unmarked(self.write(key, plain)))

    def test_every_format_reads_back(self):
        for name, invalid in cases().items():
            doc = after_a_cut(invalid)
            for key in FORMATS:
                with self.subTest(name=name, format=key):
                    readback.verify(self.expect(key, doc), key, self.write(key, doc))


if __name__ == "__main__":
    unittest.main()

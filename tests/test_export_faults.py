"""A deliberately wrong file is caught, naming the person and frame."""

import copy
import unittest
import zipfile

import numpy as np

from clip2rig.interchange import readback
from clip2rig.interchange.export import registry
from tests import export_samples as samples
from tests.export_case import HOLDS_CAMERA, Case


def changed(doc, edit, only=None):
    """A copy of the document with every (or one) character edited."""
    out = copy.deepcopy(doc)
    for person in out["characters"]:
        if only in (None, person["id"]):
            edit(person)
    return out


def y_flipped(person):
    person["positions"] = {n: [[x, -y] for x, y in v] for n, v in person["positions"].items()}


def late(person):
    person["positions"] = {n: [v[0], *v[:-1]] for n, v in person["positions"].items()}


def swapped(person):
    for field in ("positions", "states"):
        data = person[field]
        for name in [n for n in data if n.endswith("_L")]:
            other = name[:-1] + "R"
            data[name], data[other] = data[other], data[name]


def moved_again(doc):
    """The camera's pan and zoom applied to what already shows them."""
    frames = [f for shot in doc["camera"]["shots"] for f in shot["frames"]]

    def edit(person):
        person["positions"] = {n: [[(x - f["position"][0]) / (f["position"][2] * np.tan(np.radians(f["fovY"]) / 2)),
                                    (y - f["position"][1]) / (f["position"][2] * np.tan(np.radians(f["fovY"]) / 2))]
                                   for (x, y), f in zip(v, frames)] for n, v in person["positions"].items()}

    return changed(doc, edit)


def zoom_dropped(doc):
    out = copy.deepcopy(doc)
    first = out["camera"]["shots"][0]["frames"][0]["fovY"]
    for shot in out["camera"]["shots"]:
        for frame in shot["frames"]:
            frame["fovY"] = first
    return out


class FaultTest(Case):
    """The file is written from a wrong document and judged by the right one."""

    def assert_caught(self, key, doc, wrong, named):
        path = self.write(key, wrong)
        with self.assertRaisesRegex(readback.ReadbackError, named):
            readback.verify(self.expect(key, doc), key, path)

    def check(self, fault, named, keys=None):
        for mode in samples.MODES:
            doc = samples.document(mode=mode)
            for key in keys or registry():
                with self.subTest(key, mode=mode):
                    self.assert_caught(key, doc, fault(doc), named)

    def test_y_flipped(self):
        self.check(lambda doc: changed(doc, y_flipped), r"P1.*frame \d")

    def test_one_frame_late(self):
        self.check(lambda doc: changed(doc, late), r"P1.*frame \d")

    def test_one_character_missing(self):
        self.check(lambda doc: {**doc, "characters": doc["characters"][:1]}, "P2")

    def test_one_character_too_many(self):
        doc = samples.document()
        alone = {**doc, "characters": doc["characters"][:1]}
        for key in registry():
            with self.subTest(key):
                self.assert_caught(key, alone, doc, "unknown character|character layers|wrong joints of P2")

    def test_left_and_right_swapped(self):
        self.check(lambda doc: changed(doc, swapped, "P2"), r"P2.*frame \d")

    def test_camera_applied_twice(self):
        # BVH and Spine have no camera of their own: the positions alone show it.
        self.check(moved_again, r"P[12].*frame \d")

    def test_zoom_dropped(self):
        self.check(zoom_dropped, r"camera.*frame \d", HOLDS_CAMERA)

    def test_an_absent_character_that_stays_on_screen(self):
        doc = samples.document()
        wrong = changed(doc, lambda p: p.update(present=[True] * samples.COUNT), "P2")
        for key in registry():
            if key != "bvh":        # BVH cannot hide anyone, and says so before the download
                with self.subTest(key):
                    self.assert_caught(key, doc, wrong, r"P2.*frame \d")


DRAWS_HEADS = ("json", "moho", "gltf", "aftereffects")


class HeadAndCutFaultTest(Case):
    assert_caught = FaultTest.assert_caught

    def test_head_size_of_another_shot(self):
        doc = samples.document()
        other = changed(doc, lambda p: p.update(headRadius=[p["headRadius"][-1]] * samples.COUNT))
        for key in DRAWS_HEADS:
            with self.subTest(key):
                self.assert_caught(key, doc, other, "frame 0, head size of P1")

    def test_a_character_that_glides_over_a_cut_the_camera_goes_on_through(self):
        doc = samples.document()
        for key in ("moho", "gltf", "spine"):     # spine has no camera: an ordinary cut to it
            with self.subTest(key):
                self.assert_caught(key, doc, {**doc, "cuts": [samples.CUT]},
                                   f"P1 frame {samples.TRACK_CUT - .5:g}" + ("" if key == "spine" else ": slides"))


class DamagedFileTest(Case):
    """Faults made in the written file itself."""

    def assert_caught(self, key, edit, named, doc=None):
        doc = doc or samples.document()
        path = self.write(key, doc)
        edit(path)
        with self.assertRaisesRegex(readback.ReadbackError, named):
            readback.verify(self.expect(key, doc), key, path)

    @staticmethod
    def replace(old, new):
        def edit(path):
            text = path.read_text(encoding="utf-8")
            assert old in text, old
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return edit

    def test_cut_short(self):
        for key in registry():
            with self.subTest(key):
                self.assert_caught(key, lambda p: p.write_bytes(p.read_bytes()[:-200]), ".")

    def test_wrong_frame_rate(self):
        self.assert_caught("spine", self.replace('"fps":23.976', '"fps":24.0,"x":23.976'), "fps")
        self.assert_caught("aftereffects", self.replace('"fps":23.976', '"fps":24.0,"x":23.976'), "fps")

        def bvh(path):
            with zipfile.ZipFile(path) as archive:
                files = {n: archive.read(n).decode() for n in archive.namelist()}
            with zipfile.ZipFile(path, "w") as archive:
                for name, text in files.items():
                    archive.writestr(name, text.replace("Frame Time: 0.04170833", "Frame Time: 0.04166667"))

        self.assert_caught("bvh", bvh, "duration")

    def test_scripts_and_table_without_the_camera_cut(self):
        self.assert_caught("aftereffects", self.replace(f'"end":{samples.CUT},', f'"end":{samples.CUT - 1},'), "cut")
        self.assert_caught("blender", self.replace(f'"end":{samples.CUT},', f'"end":{samples.CUT - 1},'), "cut")
        self.assert_caught("csv", self.replace(f"\n{samples.CUT},0.75075,2,", f"\n{samples.CUT},0.75075,1,"), "shot")

    def test_scripts_without_the_tracking_cut(self):
        cuts = f"[{samples.CUT}, {samples.TRACK_CUT}, {samples.COUNT}]"
        self.assert_caught("aftereffects", self.replace(f"var CUTS = {cuts}", f"var CUTS = [{samples.CUT}]"), "cut")
        self.assert_caught("blender", self.replace(f'"cuts":[{samples.CUT},{samples.TRACK_CUT}]',
                                                   f'"cuts":[{samples.CUT}]'), "cut")


if __name__ == "__main__":
    unittest.main()

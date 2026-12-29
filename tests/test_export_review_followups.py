"""What a review of the exports found: the head bone moves the head, a second
camera replaces our marks only, a held person is owned up to, one word per bone."""

import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from clip2rig import pipeline
from clip2rig.camera.export import common, moho_apply
from clip2rig.interchange.export import registry
from clip2rig.interchange.readback import moho
from tests import export_samples
from tests.test_camera_reuse import pan_zoom, project
from tests.test_moho_download import with_head


def layer_of(path):
    made = json.loads(zipfile.ZipFile(path).read("Project.mohoproj"))
    return made, next(x for x in made["layers"] if x["type"] == "BoneLayer")


class HeadCarriesTheHead(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def turning_head_moves_the_drawing(self, layer):
        bones = layer["skeleton"]["bones"]
        head = [b["name"] for b in bones].index("head")
        for art in (x for x in layer["layers"] if x["name"] in ("Vector - neck", "Vector - head")):
            chain, i = [], art["parent_bone"]
            while i >= 0:
                chain.append(i)
                i = bones[i]["parent"]
            self.assertIn(head, chain, art["name"])
        frames = np.arange(1., 6.)
        before = moho.circle_points(layer, frames)
        turned = json.loads(json.dumps(layer))
        angle = turned["skeleton"]["bones"][head]["anim_angle"]
        angle["val"] = [v + .5 for v in angle["val"]]
        angle["val"][0] -= .5        # the setup pose stays: the drawing is bound in it
        self.assertGreater(np.abs(moho.circle_points(turned, frames) - before).max(), .02)

    def test_in_the_job_download(self):
        for fixed, mode in ((True, "fixed"), (False, "measured"), (True, "foreshortened")):
            with self.subTest(mode):
                path = pipeline.write_motion_project(with_head(mode), self.folder / "a.moho", fixed=fixed)
                self.turning_head_moves_the_drawing(layer_of(path)[1])

    def test_in_the_export_of_a_document(self):
        for mode in export_samples.MODES:
            with self.subTest(mode):
                path = registry()["moho"].export(export_samples.document(mode=mode), self.folder / "a.moho")
                self.turning_head_moves_the_drawing(layer_of(path)[1])

    def test_a_bones_only_file_calls_a_bone_one_thing(self):
        data = with_head("fixed")
        for t in range(3, 9):
            data["frames"][t] = {**data["frames"][t], "drawAsGuess": ["neck"]}
        path = pipeline.write_motion_project(data, self.folder / "b.moho", fixed=True, vector=False)
        made, layer = layer_of(path)
        self.assertIn("spine 4-9", layer["layer_user_comments"])
        self.assertIn("P1 spine 4-9", made["comment"])
        doc = export_samples.document()
        person = doc["characters"][0]
        joint = next(j for j in person["joints"] if j["bone"] == "spine")["name"]
        person["drawAsGuess"] = {joint: [3 <= t < 9 for t in range(doc["frameCount"])]}
        adapter = registry()["moho"]
        made, _layer = layer_of(adapter.export(doc, self.folder / "c.moho", vector=False))
        self.assertIn("P1 spine 4-9", made["comment"])

    def test_with_no_bone_to_the_face_the_comments_call_the_head_bone_head_too(self):
        data = with_head("fixed")
        frames = [{**f, "joints": {k: v for k, v in f["joints"].items() if k != "nose"}} for f in data["frames"]]
        for t in range(3, 9):
            frames[t] = {**frames[t], "drawAsGuess": ["head_center"]}
        data = {**data, "bones": [b for b in data["bones"] if b[1] != "nose"], "frames": frames}
        made, layer = layer_of(pipeline.write_motion_project(data, self.folder / "d.moho", fixed=True, vector=False))
        self.assertIn("head", [b["name"] for b in layer["skeleton"]["bones"]])
        self.assertIn("head 4-9", layer["layer_user_comments"])
        self.assertIn("P1 head 4-9", made["comment"])
        self.assertNotIn("head_center", made["comment"] + layer["layer_user_comments"])


class Loses(unittest.TestCase):
    def test_formats_that_draw_a_held_person_as_normal_say_so(self):
        for key in ("blender", "spine", "gltf", "bvh"):
            with self.subTest(key):
                self.assertRegex(registry()[key].FORMAT["loses"], "held.*as usual")


THEIRS = {"im": 0, "v1": .3, "v2": .7, "in": 1, "h": 0, "s": False, "t": 0}


def marks(made):
    keys = made["animated_values"]["timeline_markers"]
    return {w: (v, i) for w, v, i in zip(keys["when"], keys["val"], keys["interp"])}


def lost(*spans):
    doc = pan_zoom()
    for start, end in spans:
        for f in doc["shots"][1]["frames"][start:end]:
            f["valid"] = False
    return doc


class CameraAppliedTwice(unittest.TestCase):
    def users(self):
        base = project(fps=24)
        base.setdefault("animated_values", {})["timeline_markers"] = {
            "type": "String", "ref": False, "mute": False, "when": [15, 90], "val": ["mine", "shot · 2"],
            "interp": [dict(THEIRS), dict(THEIRS)]}
        return base

    def test_the_same_move_again_changes_no_mark_and_the_users_stay_as_they_were(self):
        doc = lost((5, 12))
        once = moho_apply.apply(doc, 1, self.users(), at=10)
        twice = moho_apply.apply(doc, 1, once, at=10)
        self.assertEqual(marks(twice), marks(once))
        self.assertEqual(marks(once)[15], (f"mine · {common.UNMEASURED_FROM}", THEIRS))
        self.assertEqual(marks(once)[90], ("shot · 2", THEIRS))
        self.assertEqual(marks(once)[22][0], common.UNMEASURED_TO)

    def test_another_move_replaces_the_marks_of_the_frames_it_writes(self):
        first = moho_apply.apply(lost((5, 12)), 1, self.users(), at=10)
        second = marks(moho_apply.apply(lost((20, 25)), 1, first, at=10))
        self.assertEqual(second[15], ("mine", THEIRS))
        self.assertNotIn(22, second)
        self.assertEqual((second[30][0], second[35][0]), (common.UNMEASURED_FROM, common.UNMEASURED_TO))
        clean = marks(moho_apply.apply(pan_zoom(), 1, first, at=10))
        self.assertEqual(sorted(clean), [15, 90])

    def test_frames_outside_the_new_move_keep_their_camera_and_their_mark(self):
        first = moho_apply.apply(lost((30, 40)), 1, project(fps=24), at=10)     # frames 40-49
        second = marks(moho_apply.apply(pan_zoom(), 1, first, at=10, frames=35))   # writes 10-44
        self.assertEqual({w: v for w, (v, _i) in second.items() if v},
                         {45: common.UNMEASURED_FROM, 50: common.UNMEASURED_TO})


if __name__ == "__main__":
    unittest.main()

"""Bones that turn towards the camera get shorter on screen; their true length
stays constant. Every export must carry that, or say that it cannot."""

import json
import math
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from demo.compare_rig import EDGES
from clip2rig.interchange import build, schema, service
from clip2rig.interchange.export import moho, registry
from clip2rig.motion import foreshortening
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.pipeline import write_motion_project
from tests.interchange_readers import Bvh, pixels
from tests.test_motion_quality import NAMES, rig, standing

FPS, COUNT, TORSO = 30, 150, 70.


def pointing(t):
    """Share of its length the right forearm shows: 1, down to .3, back to 1."""
    return 1. if not 50 <= t < 100 else 1 - .7 * math.sin(math.pi * (t - 50) / 50)


def poses(count=COUNT):
    out = []
    for t in range(count):
        pose = standing((600 + t, 540))
        elbow, wrist = pose["right_elbow"], pose["right_front_paw"]
        pose["right_front_paw"] = tuple(e + (w - e) * pointing(t) for e, w in zip(elbow, wrist))
        out.append(pose)
    return out


def served(bones="foreshortened", cuts=None):
    raw = rig(poses(), cuts=cuts)
    return fixed_rig(cleanup_human(raw), raw=raw, mode=bones), raw


def joint(data, name):
    return np.array([(f["joints"][name]["x"], f["joints"][name]["y"]) for f in data["frames"]])


def error(data, raw):
    """(T, J) distance to the measured joints in torso lengths."""
    return np.stack([np.linalg.norm(joint(data, n) - joint(raw, n), axis=1) for n in NAMES], 1) / TORSO


def forearm(data):
    return np.linalg.norm(joint(data, "right_front_paw") - joint(data, "right_elbow"), axis=1)


class RigTest(unittest.TestCase):
    def test_a_bone_pointing_at_the_camera_follows_the_picture(self):
        data, raw = served()
        constant, _ = served("fixed")
        self.assertGreater(error(constant, raw).max(), .2)
        self.assertLess(error(data, raw).max(), .08)

    def test_the_true_length_is_the_long_pose_not_the_median(self):
        short = [{**p, "right_front_paw": tuple((e + .4 * (w - e)) for e, w in
                                                zip(p["right_elbow"], p["right_front_paw"]))} if i % 5 else p
                 for i, p in enumerate(poses())]
        symmetric_pose = [{**p, "left_front_paw": tuple((e + .4 * (w - e)) for e, w in
                                                        zip(p["left_elbow"], p["left_front_paw"]))} if i % 5 else p
                          for i, p in enumerate(short)]
        raw = rig(symmetric_pose)
        data = fixed_rig(cleanup_human(raw), raw=raw, mode="foreshortened")
        full = math.dist(standing((0, 0))["right_elbow"], standing((0, 0))["right_front_paw"])
        self.assertAlmostEqual(data["referenceLengths"]["right_front_paw"], full, delta=.1 * full)

    def test_factors_stay_in_range_and_rebuild_the_bone(self):
        data, _raw = served()
        true = data["referenceLengths"]["right_front_paw"]
        factor = np.array([f["lengthFactors"]["right_front_paw"] for f in data["frames"]])
        self.assertGreaterEqual(factor.min(), foreshortening.MIN_FACTOR)
        self.assertLessEqual(factor.max(), 1 + foreshortening.TOLERANCE)
        self.assertLess(factor.min(), .45)
        scale = np.array([f["scale"] for f in data["frames"]])
        np.testing.assert_allclose(forearm(data), true * scale * factor, rtol=1e-6)

    def test_factors_are_not_smoothed_across_a_cut(self):
        sizes = np.r_[np.ones(20), np.full(20, .4)]
        out = foreshortening.smooth_factors(sizes[:, None], np.ones((40, 1)), [(0, 20), (20, 40)], FPS, 2)
        np.testing.assert_allclose(out[[19, 20], 0], [1., .4], atol=1e-6)

    def test_a_bone_without_trusted_readings_interpolates(self):
        sizes = np.r_[np.full(10, .5), np.full(10, 9.), np.full(10, .7)]
        trust = np.r_[np.ones(10), np.zeros(10), np.ones(10)]
        out = foreshortening.smooth_factors(sizes[:, None], trust[:, None], [(0, 30)], FPS, 2)
        self.assertTrue(((out[10:20] > .45) & (out[10:20] < .75)).all())

    def test_constant_lengths_remain_selectable(self):
        data, _raw = served("fixed")
        self.assertNotIn("lengthFactors", data["frames"][0])
        np.testing.assert_allclose(forearm(data) / [f["scale"] for f in data["frames"]],
                                   data["referenceLengths"]["right_front_paw"], rtol=1e-6)


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.data, self.raw = served()
        self.doc = build.document([("P1", None, self.data)])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_the_document_says_how_long_each_bone_shows(self):
        person = self.doc["characters"][0]
        self.assertEqual(person["boneLengths"], "foreshortened")
        rest = {j["name"]: np.array(j["rest"]) for j in person["joints"]}
        for item in person["joints"][1:]:
            name, parent = item["name"], item["parent"]
            shown = np.linalg.norm(np.subtract(person["positions"][name], person["positions"][parent]), axis=1)
            told = np.linalg.norm(rest[name] - rest[parent]) * np.multiply(
                person["scale"], person["lengthFactors"][name])
            np.testing.assert_allclose(shown, told, atol=2e-3)
        self.assertEqual(schema.load(schema.save(self.doc, self.folder / "a.json")), self.doc)

    def test_a_document_without_its_factors_is_refused(self):
        person = {k: v for k, v in self.doc["characters"][0].items() if k != "lengthFactors"}
        with self.assertRaises(schema.MotionError):
            schema.validate({**self.doc, "characters": [person]})

    def check_moho(self, path):
        """moho verifies its own poses; here the bone scale keys must carry the factor."""
        with ZipFile(path) as archive:
            project = json.loads(archive.read("Project.mohoproj"))
        bones = [b for layer in project["layers"] if layer["type"] == "BoneLayer"
                 for b in layer["skeleton"]["bones"]]
        scales = min(min(b["anim_scale"]["val"]) for b in bones)
        self.assertLess(scales, .45)

    def test_moho_adapter_keeps_the_bone_scale(self):
        self.check_moho(moho.export(self.doc, self.folder / "a.moho"))

    def test_the_older_moho_download_keeps_it_too(self):
        path = self.folder / "b.moho"
        write_motion_project(self.data, path, fixed=True)
        self.check_moho(path)

    def test_moho_takes_the_same_default_as_every_other_format(self):
        job = self.folder / "job"
        job.mkdir()
        (job / "rig.json").write_text(json.dumps(self.raw), encoding="utf-8")
        made = service.cached_export(self.folder / "cache", [("P1", "a", job)], job, "moho",
                                     lambda _path: nullcontext(), "v")
        self.check_moho(made)

    def test_bvh_moves_joints_instead_of_keeping_lengths(self):
        path = registry()["bvh"].export(self.doc, self.folder / "a.bvh")
        bvh = Bvh(Path(path).read_text(encoding="utf-8"))
        person = self.doc["characters"][0]
        for t in (0, 75, 149):
            np.testing.assert_allclose(pixels(bvh.named(t)["forearm_R"][:2] / 100),
                                       pixels(person["positions"]["wrist_R"][t]), atol=1.)

    def test_the_export_uses_foreshortening_unless_asked_otherwise(self):
        job = self.folder / "job"
        job.mkdir()
        (job / "rig.json").write_text(json.dumps(self.raw), encoding="utf-8")
        members = [("P1", "a", job)]
        kinds = [service.document(members, job, False, **options)["characters"][0]["boneLengths"]
                 for options in ({}, {"fixed": "fixed"}, {"fixed": False})]
        self.assertEqual(kinds, ["foreshortened", "fixed", "measured"])


if __name__ == "__main__":
    unittest.main()

"""Faults an independent review of the 3D export found: a forward that no hook saw, channel orders taken on
trust, a missing camera solve that nothing says, unusable readings, and GUESSED frames."""

import json
import unittest
from unittest import mock

import numpy as np

from clip2rig import shown
from clip2rig.motion3d import bvh, skeleton
from clip2rig.pose import fab_reader
from tests import motion3d_fake as fake
from tests.test_motion3d_files import saved, write
from tests.test_motion3d_review2 import Folder
from tools import motion3d, motion3d_read


class Model:
    """Runs its hooks as torch.nn.Module does, `runs` times a prediction."""

    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)


class Predictor:
    def __init__(self):
        self.model, self.runs, self.body_graph = Model(), [1], None

    def predict(self, picture, K, boxes):
        for _ in range(self.runs.pop(0)):
            for hook in self.model.hooks:
                hook(self.model, (), {"shape": float(boxes[0, 0])})
        return [{"box": boxes[0]}]


class TheForwardOfThisFrame(unittest.TestCase):
    def opened(self):
        self.fake = Predictor()
        with mock.patch.object(fab_reader, "unreplayed", lambda: self.fake), \
                mock.patch.object(fab_reader, "reader", side_effect=AssertionError("the replaying reader")):
            return motion3d_read.own_forward()[1]

    def test_the_outputs_are_those_of_the_forward_run_for_this_box(self):
        predict = self.opened()
        self.fake.runs = [1, 1]
        for left in (3., 8.):
            found, outputs = predict(5, None, None, np.array([[left, 0, 9, 9]]))
            self.assertEqual(outputs, {"shape": left})

    def test_a_reading_without_its_own_forward_stops_the_read(self):
        for runs in (0, 5):     # a graph replayed; a graph being recorded
            predict = self.opened()
            self.fake.runs = [1, runs]
            predict(4, None, None, np.zeros((1, 4)))
            with self.assertRaisesRegex(SystemExit, "frame 5.*nothing written"):
                predict(5, None, None, np.zeros((1, 4)))

    def test_the_unreplayed_reader_has_no_graph_compiled_path_or_engine(self):
        with mock.patch.object(fab_reader, "load", return_value=Predictor()) as load, \
                mock.patch.object(fab_reader, "engine_file", return_value="an engine"), \
                mock.patch("torch.cuda.empty_cache") as emptied:
            found = fab_reader.unreplayed()
        load.assert_called_once_with(False)
        emptied.assert_called_once_with()       # or the first forward finds the card taken by the load's cache
        self.assertIsNone(found.body_graph)


def written():
    offsets = np.zeros((len(skeleton.NAMES), 3))
    offsets[1:] = [0, 10, 0]
    turns = np.tile(np.eye(3), (2, len(skeleton.NAMES), 1, 1))
    return bvh.write(skeleton.NAMES, skeleton.PARENTS, offsets, np.zeros((2, 3)), turns, 30)


class Channels(unittest.TestCase):
    def test_the_header_says_the_order_the_numbers_are_in(self):
        lines = [line.strip() for line in written().splitlines() if "CHANNELS" in line]
        self.assertEqual(lines[0], "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        self.assertEqual(set(lines[1:]), {"CHANNELS 3 Zrotation Xrotation Yrotation"})
        self.assertEqual(len(lines), len(skeleton.NAMES))

    def test_another_order_is_refused_and_not_read_as_ours(self):
        text = written()
        for old, new in (("Zrotation Xrotation Yrotation", "Zrotation Yrotation Xrotation"),
                         ("Xposition Yposition Zposition", "Xposition Zposition Yposition"),
                         ("CHANNELS 3 Zrotation Xrotation Yrotation", "CHANNELS 3 Xrotation Yrotation Zrotation")):
            with self.assertRaisesRegex(ValueError, "CHANNELS"):
                bvh.read(text.replace(old, new, 1))


class NoCameraSolve(Folder):
    def test_the_file_and_the_command_line_say_so(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 12))
        document, said = write(self.folder, None)
        self.assertEqual((document["cameraSolve"], document["cameraChoice"]), ("noFile", []))
        self.assertIn("camera.json", " ".join(document["notes"]))
        self.assertRegex(said, "WARNING.*camera.json")

    def test_a_solve_without_a_frame_of_these_is_said_too(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 12))
        document, said = write(self.folder, fake.camera((40, 52)))
        self.assertEqual(document["cameraSolve"], "noSolvedFrame")
        self.assertRegex(said, "WARNING.*solve")

    def test_a_solved_clip_says_nothing_of_the_kind(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 12))
        document, said = write(self.folder, fake.camera((0, 12)))
        self.assertEqual(document["cameraSolve"], "solved")
        self.assertNotIn("camera.json", said + " ".join(document["notes"]))


class UnusableReadings(Folder):
    def test_a_frame_that_is_not_numbers_is_not_read(self):
        for key in ("points", "turns", "cam_t", "kp2d"):
            for value in (np.nan, np.inf):
                raw = fake.raw([(0, 4)] * 12)
                raw[key][5] = value
                saved(self.folder, P1=raw)
                document, said = write(self.folder, fake.camera((0, 12)))
                entry = document["persons"][0]
                self.assertNotIn(5, [t for a, b in entry["read"] for t in range(a, b + 1)], key)
                self.assertRegex(said, "P1.*1 frame.*not read", key)
                self.assertNotRegex((self.out() / "c-P1.bvh").read_text(), "nan|inf")

    def out(self):
        from pathlib import Path
        return Path(self.folder) / "out"

    def test_a_job_joint_that_is_not_a_number_is_not_seen(self):
        raw = fake.raw([(0, 4)] * 12)
        raw["served"][5, 2] = np.nan
        found = saved(self.folder, P1=raw)["P1"]
        self.assertFalse(found["ok"][5, 2])
        self.assertTrue(np.isfinite(found["served"]).all())
        self.assertTrue(found["fab"][5])

    def test_a_rest_body_that_is_not_numbers_is_one_error(self):
        raw = fake.raw([(0, 4)] * 12)
        raw["rest_points"][3] = np.nan
        with self.assertRaisesRegex(SystemExit, "P1.npz.*rest_points.*read"):
            saved(self.folder, P1=raw)

    def test_an_empty_folder_is_one_error(self):
        with self.assertRaisesRegex(SystemExit, "no readings"):
            write(self.folder)

    def test_lengths_that_differ_are_one_error(self):
        short = fake.raw([(0, 4)] * 12)
        short["status"] = short["status"][:10]
        with self.assertRaisesRegex(SystemExit, "P1.npz.*status 10"):
            saved(self.folder, P1=short)
        np.savez(f"{self.folder}/P1.npz", **{**(one := fake.raw([(0, 4)] * 12)), "meta": json.dumps(one["meta"])})
        two = fake.raw([(1, 4)] * 9, job="two")
        np.savez(f"{self.folder}/P2.npz", **{**two, "meta": json.dumps(two["meta"])})
        with self.assertRaisesRegex(SystemExit, "P1 12.*P2 9"):
            write(self.folder)

    def test_a_reading_from_fab_that_is_not_numbers_is_known(self):
        from clip2rig.motion3d import readings
        good = {"points": np.zeros((127, 3)), "cam_t": np.zeros(3)}
        self.assertTrue(readings.finite(good))
        self.assertFalse(readings.finite({**good, "cam_t": np.array([0, np.nan, 0])}))


class Guessed(unittest.TestCase):
    def test_a_frame_with_two_torso_joints_seen_is_guessed(self):
        joints = {name: {"x": 1., "y": 2.} for name in shown.ASKED}
        hidden = {**joints, **{name: {"x": 1., "y": 2., "status": "missing"} for name in motion3d_read.TORSO[:2]}}
        served = {"frames": [{"joints": joints}, {"joints": hidden}]}
        with mock.patch.object(shown, "served", return_value=served), \
                mock.patch.object(shown, "available", return_value=True):
            status, *_ = motion3d_read.states({"frames": [{}, {}]}, 0, 2)
        self.assertEqual(status.tolist(), [motion3d.READ, motion3d.GUESSED])


if __name__ == "__main__":
    unittest.main()

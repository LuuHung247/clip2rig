"""What onefit.py is told about a shot, and how sure each piece is said to be."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.camera import gravity
from clip2rig.motion3d import evidence, floor, maths, onefit, scene, shot_camera
from tests import motion3d_fake as fake
from tests.test_motion3d import body_points
from tools import motion3d_read

try:
    from tools import motion3d_film
except ImportError:         # OpenCV is only in the container
    motion3d_film = None


class Bodies(unittest.TestCase):
    def test_the_depth_is_the_one_that_puts_the_joints_on_their_points(self):
        rel = np.tile(body_points() - body_points()[0], (3, 1, 1))
        at = rel + [[30, 20, -300]] + np.arange(3)[:, None, None] * [0, 0, -100]
        pixels = np.stack([640 + 900 * at[..., 0] / -at[..., 2], 360 - 900 * at[..., 1] / -at[..., 2]], -1)
        np.testing.assert_allclose(evidence.depth_of_points(rel, pixels, 900., (1280, 720)), [300, 400, 500], rtol=1e-6)

    def test_a_leaning_body_is_upright_by_its_balance(self):
        bodies = np.tile(body_points() - body_points()[0], (9, 1, 1))
        tilt = maths.about("z", np.array([12.]))[0]
        up, spread = evidence.balance(bodies @ tilt.T, np.ones(9, bool))
        self.assertLess(np.degrees(np.arccos(up @ tilt[:, 1])), 6)
        self.assertLess(spread, 1e-3)


class Lens(unittest.TestCase):
    SEEN = {"view_frames": np.array([0, 5, 30]), "view_fov": np.array([40., 40., 90.])}

    def view(self, a, b, seen, shot=None, fov=40., used=True):
        solved = {t: {"fovY": fov} for t in range(a, b)} if shot else {}
        return evidence.view(shot, a, b, seen, np.ones(40), 40., solved, used)

    def test_pictures_of_the_shot_and_the_solve_both_speak(self):
        found, middle = self.view(0, 20, self.SEEN, {"kind": "full3d", "confidence": "high"})
        self.assertEqual([round(value, 6) for value, _ in found], [0, 0])
        self.assertGreater(found[0][1], found[1][1])
        self.assertAlmostEqual(middle, 0)

    def test_pictures_that_disagree_weigh_less(self):
        apart = {**self.SEEN, "view_fov": np.array([25., 60., 90.])}
        sigma = lambda seen: self.view(0, 20, seen)[0][0][1]
        self.assertGreater(sigma(apart), 2 * sigma(self.SEEN))

    def test_a_shot_nobody_looked_at_has_only_the_usual_lens(self):
        self.assertEqual(self.view(31, 40, self.SEEN)[0], [])
        self.assertEqual(self.view(0, 40, None)[0], [])

    def test_a_solve_the_camera_does_not_follow_still_says_its_own_lens(self):
        shot = {"kind": "full3d", "confidence": "high"}
        (value, sigma), = self.view(0, 20, None, shot, 20., used=False)[0]
        self.assertAlmostEqual(value, np.log(np.tan(np.radians(20)) / np.tan(np.radians(10))))
        self.assertGreater(sigma, self.view(0, 20, None, shot, 20.)[0][0][1])


class Up(unittest.TestCase):
    def shot(self, up, confidence, turn=0.):
        half = np.radians(turn) / 2
        return {"gravity": {"up": up, "confidence": confidence}, "frames": [
            {"frame": t, "fovY": 40., "rotation": [np.cos(half), 0, 0, np.sin(half)], "position": [0, 0, 0]} for t in range(4)]}

    def test_an_up_the_job_could_not_read_is_none(self):
        still = np.tile(np.eye(3), (4, 1, 1))
        self.assertEqual(floor.scene_sources(self.shot([0., 1., 0.], 0.), 0, 4, 0, still), {})
        for up, confidence in (([0., .8, .6], 0.), ([0., 1., 0.], .5)):
            self.assertIn("geocalib", floor.scene_sources(self.shot(up, confidence), 0, 4, 0, still))

    def test_the_up_of_a_picture_is_turned_as_the_camera_was(self):
        turns = maths.about("x", np.array([0., 30.]))
        level = np.array([0., 1, 0])
        seen = {"view_frames": np.array([0, 1]), "view_up": np.stack([turn.T @ level for turn in turns])}
        name, way, sigma, *trust = evidence.ups({}, None, turns, 0, 2, seen, {}, 30)[0]
        np.testing.assert_allclose(way, level, atol=1e-6)
        self.assertAlmostEqual(sigma, evidence.SEEN_UP, places=5)
        self.assertEqual(tuple(trust), evidence.DOUBTED)

    def test_a_vertical_is_trusted_as_far_as_its_confidence(self):
        still, chances = np.tile(np.eye(3), (4, 1, 1)), []
        for confidence in (0., gravity.MIN_CONFIDENCE):
            shot = self.shot([0., .8, .6], confidence)
            name, _, _, tail, chance = evidence.ups(floor.scene_sources(shot, 0, 4, 0, still), shot, still, 0, 4, None, {}, 30)[0]
            chances.append((name, tail, chance))
        self.assertEqual(chances, [("geocalib", *evidence.DOUBTED), ("geocalib", onefit.HARDLY, 0)])


class Solves(unittest.TestCase):
    def test_a_lens_is_tied_to_the_solve_it_turns_with(self):
        raw = fake.raw([(0, 4)] * 6)
        body = scene.person({**raw, "read": np.ones(6, bool), "fps": 30}, fake.NAMES, True, [(0, 6)])
        ask = lambda left: evidence.gather({"P1": raw}, {"P1": body}, None, 0, 6, raw["meta"], np.tile(np.eye(3), (6, 1, 1)),
                                           np.ones(6), 40., {"path": None, "left": left}, None)[0].get("tied")
        self.assertEqual([ask(None), ask(.4), ask(0.)], [None, .4, evidence.TIED])

    def test_what_the_solve_leaves_unexplained_comes_along(self):
        off = {"held": 50., "solved": 20., "travel": 1.}
        record = [{"shot": 0, "chosen": "held", "backgroundOffPx": off},
                  {"shot": 1, "chosen": "solved", "backgroundOffPx": off},
                  {"shot": 2, "chosen": "travelling", "turned": False, "backgroundOffPx": off}]
        self.assertEqual(shot_camera.solves(record), {1: {"travels": False, "turned": True, "left": .4},
                                                      2: {"travels": True, "turned": False, "left": .02}})


class ReadWith(unittest.TestCase):
    """The view angle the poses are read with."""

    def angle(self, kind, looks):
        with tempfile.TemporaryDirectory() as folder:
            shot = {"kind": kind, "frames": [{"frame": t, "fovY": 62.} for t in range(10)]}
            (Path(folder) / "camera.json").write_text(json.dumps({"shots": [shot]}))
            seen = {t: gravity.Reading(np.array([0., 1, 0]), .01, fov) for t, fov in enumerate(looks)}
            with mock.patch.object(gravity, "looks", lambda *_: seen):
                pixels, source = motion3d_read.focal([Path(folder)], 0, 10, 1600, 1200)
        return round(float(2 * np.degrees(np.arctan(600 / pixels))), 3), source

    def test_a_3d_solve_is_believed(self):
        self.assertEqual(self.angle("full3d", [36.]), (62., "the job's solved camera"))

    def test_an_angle_nobody_measured_is_not_and_the_pictures_say_it(self):
        for kind in ("planar", "static"):
            self.assertEqual(self.angle(kind, [30., 36., 40.])[0], 36.)

    def test_without_either_it_is_the_diagonal(self):
        self.assertIn("diagonal", self.angle("planar", [])[1])


class Looks(unittest.TestCase):
    def test_a_picture_without_an_up_is_left_out(self):
        reading = lambda unsure: gravity.Reading(np.array([0., 1, 0]), .01, 40., unsure)
        with mock.patch.object(gravity, "_readings", lambda _video, frames: {0: reading(1.), 2: reading(15.)}):
            self.assertEqual(list(gravity.looks("v.mp4", [7, 8, 9])), [7])

    @unittest.skipUnless(motion3d_film, "needs OpenCV")
    def test_every_shot_is_looked_at_and_a_clip_of_many_cuts_costs_no_more(self):
        self.assertEqual(motion3d_film.looked_at([(0, 9, None), (9, 11, None)]), [0, 2, 4, 6, 8, 9, 10])
        many = motion3d_film.looked_at([(a, a + 10, None) for a in range(0, 80, 10)])
        self.assertEqual(len(many), motion3d_film.LOOKS_IN_ALL)
        cuts = np.cumsum([0, *(3 + k % 20 for k in range(40))]).tolist()
        shots = [(a, b, None) for a, b in zip(cuts, cuts[1:])]
        looks = motion3d_film.looked_at(shots)
        self.assertEqual(len(looks), motion3d_film.LOOKS_IN_ALL)
        looked = [b - a for a, b, _ in shots if any(a <= t < b for t in looks)]
        self.assertGreaterEqual(min(looked), sorted(b - a for a, b, _ in shots)[-motion3d_film.LOOKS_IN_ALL])

    @unittest.skipUnless(motion3d_film, "needs OpenCV")
    def test_without_geocalib_the_file_has_no_views(self):
        with mock.patch.object(gravity, "_readings", lambda *_: {}):
            self.assertEqual(motion3d_film.views(Path("v.mp4"), 0, [(0, 9, None)]), {})


if __name__ == "__main__":
    unittest.main()

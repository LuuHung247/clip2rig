"""Cases from the second review of the 3D export."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.motion3d import film, maths, pin, scene, skeleton
from tests import motion3d_fake as fake
from tests.test_motion3d_files import film_file, saved, write
from tools import motion3d


def build(raws, document, **kwargs):
    motion3d._FILMS.clear()
    with mock.patch.object(motion3d, "solved_camera", lambda raws: document):
        return motion3d.build(raws, camera="still", **kwargs)


class Folder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        motion3d._FILMS.clear()


class Origin(unittest.TestCase):
    def test_a_person_who_is_not_in_a_shot_does_not_move_it(self):
        one = lambda: fake.raw([(0, 4)] * 40)
        two = fake.raw([(3, 8)] * 40, job="two")
        two["fab"][20:] = False
        document = fake.camera((0, 20), (20, 40))
        alone = build({"P1": one()}, document, pinned=False)[0]["P1"]["root"]
        together = build({"P1": one(), "P2": two}, document, pinned=False)[0]["P1"]["root"]
        np.testing.assert_allclose(together[20:][:, [0, 2]], alone[20:][:, [0, 2]], atol=.5)


class Short(Folder):
    def test_a_shot_too_short_to_judge_says_so_and_every_shot_is_listed(self):
        raws = saved(self.folder, P1=fake.raw([(0, 4)] * 30))
        film_file(self.folder, raws)
        seen = dict(np.load(Path(self.folder) / "film.npz"))
        noise = np.random.default_rng(0).normal(0, .5, (30, 40, 2))
        seen["background"] = np.random.default_rng(1).uniform(0, 700, (1, 40, 2)) + noise
        np.savez(Path(self.folder) / "film.npz", **seen)
        record = write(self.folder, fake.camera((0, 1), (1, 3), (3, 30)))[0]["cameraChoice"]
        self.assertEqual([e["range"] for e in record], [[0, 0], [1, 2], [3, 29]])
        self.assertEqual([e["verdict"] for e in record[:2]], [motion3d.TOO_SHORT] * 2)
        self.assertEqual(record[2]["verdict"], "the camera stands still")

    def test_half_the_gap_is_the_least_that_is_measured(self):
        picture = np.zeros((30, 20, 2))
        still, fov = np.tile(np.eye(3), (30, 1, 1)), np.full(30, 40.)
        for frames, judged in ((2, False), (14, False), (15, True)):
            found = film.residual(picture, still, fov, 1280, 720, 30, range(frames))
            self.assertEqual(found is not None, judged, frames)


class Replacing(Folder):
    def test_old_readings_stay_until_the_new_ones_are_complete(self):
        folder = Path(self.folder)
        saved(self.folder, P1=fake.raw([(0, 4)] * 12))
        before = (folder / "P1.npz").read_bytes()
        with self.assertRaises(RuntimeError), motion3d.replacing_readings(folder) as aside:
            saved(aside, P2=fake.raw([(0, 4)] * 12))
            raise RuntimeError("the model did not load")
        self.assertEqual([p.name for p in folder.iterdir()], ["P1.npz"])
        self.assertEqual((folder / "P1.npz").read_bytes(), before)
        with motion3d.replacing_readings(folder) as aside:
            saved(aside, P2=fake.raw([(0, 4)] * 12))
        self.assertEqual([p.name for p in folder.iterdir()], ["P2.npz"])


class SamePicture(unittest.TestCase):
    def setUp(self):
        self.set = np.random.default_rng(2).integers(0, 255, (90, 160, 3)).astype(np.uint8)

    def take(self, column):
        picture = self.set.copy()
        picture[30:60, column:column + 12] = 20
        return picture

    def test_another_take_on_the_same_set_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "P2"):
            motion3d.same_picture([{"P1": self.take(20), "P2": self.take(100)}])

    def test_black_frames_alone_say_nothing(self):
        black = np.zeros_like(self.set)
        with self.assertRaisesRegex(SystemExit, "tell"):
            motion3d.same_picture([{"P1": black, "P2": black}] * 3)
        noise = np.clip(self.take(20).astype(int) + 3, 0, 255).astype(np.uint8)
        motion3d.same_picture([{"P1": black, "P2": black}, {"P1": self.take(20), "P2": noise}])


class Placeholders(unittest.TestCase):
    def test_a_shot_nothing_was_read_in_takes_no_pose_from_another(self):
        raw = fake.raw([(-1, 4)] * 10 + [(0, 6)] * 10 + [(1, 8)] * 10)
        raw["fab"][10:20] = False
        raw["turns"][20:] = maths.about("y", 90.).astype(np.float32)
        body = scene.person({**raw, "read": raw["fab"], "fps": 30}, fake.NAMES, cuts=[(0, 10), (10, 20), (20, 30)])
        self.assertLess(np.ptp(body["root"][10:20], 0).max(), 1e-6)
        np.testing.assert_allclose(body["turns"][10:20], np.tile(np.eye(3), (10, len(skeleton.NAMES), 1, 1)))


class Rests(Folder):
    def test_motion_taken_from_the_reading_is_not_called_shown_by_the_film(self):
        raws = saved(self.folder, P1=fake.raw([(0, 4)] * 30))
        film_file(self.folder, raws)
        seen = dict(np.load(Path(self.folder) / "film.npz"))
        seen["background"] = np.broadcast_to(np.random.default_rng(0).uniform(0, 700, (1, 40, 2)), (30, 40, 2))
        seen["followed"][:, :, 0] = True        # the patches of the left foot only
        np.savez(Path(self.folder) / "film.npz", **seen)
        entry = write(self.folder, fake.camera((0, 30)))[0]["persons"][0]
        self.assertGreater(len(entry["resting"]["LeftFoot"]), 0)
        self.assertEqual(entry["resting"]["RightFoot"], [])
        self.assertGreater(len(entry["restingByReading"]["RightFoot"]), 0)

    def test_a_guess_without_a_shown_rest_after_it_is_dropped(self):
        at = np.zeros((60, len(skeleton.NAMES), 3))
        at[:, scene.FEET, 1] = 2
        speed = np.zeros((60, 2, 3))
        speed[10:20] = np.inf
        against = {(s, j): np.zeros((60, 2)) for s in pin.SIDES for j in pin.POINTS}
        for key in against:
            against[key][20:] = [1., 0]     # it is somewhere else afterwards
        found, guessed = pin.rests(at, speed, np.ones(60, bool), 30, 50, against)
        self.assertFalse(guessed["Left", "Foot"].any())
        self.assertFalse(found["Left", "Foot"][10:20].any())


class Sizes(unittest.TestCase):
    def test_a_portrait_picture_is_judged_like_a_landscape_one(self):
        def off(width, height):
            t = np.arange(30.)[:, None, None]
            picture = np.random.default_rng(0).uniform(0, 900, (1, 40, 2)) + t * [1, 0]
            return film.residual(picture, np.tile(np.eye(3), (30, 1, 1)), np.full(30, 40.), width, height, 30, range(30))
        self.assertAlmostEqual(off(1080, 1920), off(1920, 1080), places=6)


if __name__ == "__main__":
    unittest.main()

"""A foot rests only where the film shows it; holds over unread frames are told apart."""

import unittest

import numpy as np

from clip2rig.motion3d import pin, scene, skeleton
from tests import motion3d_fake as fake
from tools import motion3d

SIZE = (fake.WIDTH, fake.HEIGHT)


def film_of(raw):
    """A film whose background stands still and where no patch was followed."""
    count = len(raw["status"])
    background = np.broadcast_to(np.random.default_rng(0).uniform(0, 700, (1, 40, 2)), (count, 40, 2)).copy()
    return {"background": background, "moved": np.zeros((count, 1, 2, 3, 2)), "followed": np.zeros((count, 1, 2, 3), bool)}


class Evidence(unittest.TestCase):
    def test_a_frame_that_was_not_read_shows_no_still_foot(self):
        raw = fake.raw([(0, 4)] * 30)
        raw["kp2d"][10:20] = 0
        known = np.ones(30, bool)
        known[10:20] = False
        speed, _, _ = pin.foot_speed(raw, film_of(raw), 0, 30, 100., known, SIZE)
        self.assertTrue(np.isinf(speed[8:22]).all())
        self.assertTrue((speed[:6] == 0).all() and (speed[24:] == 0).all())

    def test_a_point_outside_the_picture_or_without_background_shows_nothing(self):
        raw = fake.raw([(9, 4)] * 30)
        speed, _, _ = pin.foot_speed(raw, film_of(raw), 0, 30, 100., np.ones(30, bool), SIZE)
        self.assertTrue(np.isinf(speed).all())
        raw = fake.raw([(0, 4)] * 30)
        seen = film_of(raw)
        seen["background"][:] = np.nan
        speed, _, _ = pin.foot_speed(raw, seen, 0, 30, 100., np.ones(30, bool), SIZE)
        self.assertTrue(np.isinf(speed).all())


class Holds(unittest.TestCase):
    def rests(self, unseen):
        fps, count = 30, 60
        at = np.zeros((count, len(skeleton.NAMES), 3))
        at[:, scene.FEET, 1] = 2
        speed = np.zeros((count, 2, 3))
        speed[unseen] = np.inf
        still = {(s, j): np.zeros((count, 2)) for s in pin.SIDES for j in pin.POINTS}
        found, guessed = pin.rests(at, speed, np.ones(count, bool), fps, 50, still)
        return found["Left", "Foot"], guessed["Left", "Foot"]

    def test_a_short_stretch_without_evidence_inside_a_rest_is_held_as_a_guess(self):
        found, guessed = self.rests(slice(20, 28))
        self.assertTrue(found.all())
        self.assertEqual(np.flatnonzero(guessed).tolist(), list(range(20, 28)))

    def test_a_long_one_or_one_at_the_end_is_not_held(self):
        found, guessed = self.rests(slice(15, 45))
        self.assertFalse(found[16:44].any())
        self.assertFalse(guessed.any())
        self.assertFalse(self.rests(slice(50, 60))[0][50:].any())

    def test_nothing_rests_where_the_film_shows_nothing(self):
        self.assertFalse(self.rests(slice(None))[0].any())

class SwappedLegs(unittest.TestCase):
    def test_each_foot_is_judged_by_its_own_picture(self):
        raw = fake.raw([(0, 4)] * 30)
        left, right = raw["kp2d"][0, 15].copy(), raw["kp2d"][0, 18].copy()
        raw["kp2d"][14:16, 15], raw["kp2d"][14:16, 18] = right, left      # the reading names them wrongly
        seen = film_of(raw)
        seen["moved"][14, 0, 0], seen["followed"][14, 0, 0] = 7., True
        swapped = np.zeros(30, bool)
        swapped[14:16] = True
        fixed, shown = motion3d.exchange_legs(raw, seen, 0, swapped)
        np.testing.assert_allclose(fixed["kp2d"][:, 15], np.tile(left, (30, 1)))
        self.assertTrue(shown["followed"][14, 0, 1].all() and not shown["followed"][14, 0, 0].any())
        np.testing.assert_allclose(shown["moved"][14, 0, 1], 7)
        np.testing.assert_allclose(raw["kp2d"][14, 15], right)      # the readings themselves are not changed


if __name__ == "__main__":
    unittest.main()

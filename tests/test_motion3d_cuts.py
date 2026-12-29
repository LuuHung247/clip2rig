"""3D export across shot cuts: nothing is blended, compared or held over a cut."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.motion3d import ground, scene, skeleton
from tests import motion3d_fake as fake
from tools import motion3d


def two_shots(gap=()):
    """Stands at x=-1 m, 4 m away, then after a cut at x=+1 m, 6 m away."""
    raw = fake.raw([(-1, 4)] * 20 + [(1, 6)] * 20)
    raw["fab"][list(gap)] = False
    return raw


def build(raw, document, **kwargs):
    with mock.patch.object(motion3d, "solved_camera", lambda raws: document):
        return motion3d.build({"P1": raw}, camera="still", pinned=False, **kwargs)


class Cuts(unittest.TestCase):
    def test_nothing_is_smoothed_over_a_cut(self):
        body = scene.person({**two_shots(), "read": np.ones(40, bool), "fps": 30}, fake.NAMES, cuts=[(0, 20), (20, 40)])
        for a, b in ((0, 20), (20, 40)):
            self.assertLess(np.ptp(body["root"][a:b], 0).max(), .5)
        self.assertGreater(abs(body["root"][20, 0] - body["root"][19, 0]), 150)

    def test_frames_without_a_reading_take_their_own_shot(self):
        read = np.ones(40, bool)
        read[17:20] = False
        body = scene.person({**two_shots(), "read": read, "fps": 30}, fake.NAMES, cuts=[(0, 20), (20, 40)])
        np.testing.assert_allclose(body["root"][17:20], body["root"][16:19], atol=.5)

    def test_a_gap_at_the_end_of_a_shot_is_not_a_short_dropout(self):
        document = fake.camera((0, 20), (20, 40))
        raw = two_shots(gap=(18, 19))
        raw["ok"][18:20] = False
        bodies = build(raw, document)[0]
        self.assertEqual(list(bodies["P1"]["kind"][18:20]), ["needsPose"] * 2)

    def test_contacts_are_judged_within_a_shot(self):
        bodies = build(two_shots(), fake.camera((0, 20), (20, 40)))[0]
        self.assertTrue((bodies["P1"]["contact"] >= 0).all())

    def test_legs_are_not_exchanged_across_a_cut(self):
        raw = two_shots()
        left = skeleton.pick(fake.NAMES, [skeleton.POSITION[j] for j in scene.LEFT])
        right = skeleton.pick(fake.NAMES, [skeleton.POSITION[j] for j in scene.RIGHT])
        for t in (19, 20):       # one odd jump on each side of the cut is no pair
            raw["points"][t:t + 1, left], raw["points"][t:t + 1, right] = \
                raw["points"][t:t + 1, right].copy(), raw["points"][t:t + 1, left].copy()
        body = scene.person({**raw, "read": np.ones(40, bool), "fps": 30}, fake.NAMES, cuts=[(0, 20), (20, 40)])
        self.assertFalse(body["swapped"].any())

    def test_sliding_leaves_out_the_cut(self):
        at = np.zeros((4, len(skeleton.NAMES), 3))
        at[2:, :, 0] = 500
        self.assertEqual(ground.sliding(at, np.zeros(4, int), 30, [(0, 2), (2, 4)]), 0)


if __name__ == "__main__":
    unittest.main()

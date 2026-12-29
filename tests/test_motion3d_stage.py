"""The stage version: true to the floor."""

import unittest

import numpy as np

from clip2rig.motion3d import bvh, skeleton, stage

FPS, T, TRUNK = 30, 180, 50.
FOOT, OTHER, HAND = 0, 1, 2


def clip(height, other=None):
    """(T, 3, 3) a foot at `height`, another foot and a hand above it."""
    at = np.zeros((T, 3, 3))
    at[:, FOOT, 1] = height
    at[:, OTHER, 1] = height + 20 if other is None else other
    at[:, HAND, 1] = height + 100
    return at


def body(rest_y):
    """(T,) frames of a standing skeleton, hips `rest_y` above where its straight legs reach the floor."""
    index = skeleton.NAMES.index
    offsets = np.zeros((len(skeleton.NAMES), 3))
    for side, x in (("Left", 10.), ("Right", -10.)):
        offsets[index(side + "UpLeg")] = [x, 0, 0]
        offsets[index(side + "Leg")] = [0, -45, 1]
        offsets[index(side + "Foot")] = [0, -45, -1]
        offsets[index(side + "ToeBase")] = [0, 0, 15]
    offsets[index("Spine")] = [0, 50, 0]
    root = np.tile([0., 90 + rest_y, 0], (T, 1))
    return {"offsets": offsets, "root": root, "turns": np.tile(np.eye(3), (T, len(skeleton.NAMES), 1, 1))}


def settle(at, standing, cuts=None, posed=None):
    anchors = np.where(standing, FOOT, -1)
    return stage.settle(at, anchors, np.ones(T, bool) if posed is None else posed, cuts, FPS, TRUNK)[:2]


class Stage(unittest.TestCase):
    def test_a_resting_foot_is_brought_to_the_floor(self):
        at = clip(np.full(T, 15.))
        lift, _ = settle(at, np.ones(T, bool))
        np.testing.assert_allclose(at[:, FOOT, 1] + lift, 0, atol=1e-6)

    def test_a_jump_keeps_its_height_over_the_ground_around_it(self):
        jump = np.zeros(T)
        jump[60:120] = 80 * np.sin(np.linspace(0, np.pi, 60))
        at = clip(jump - 10)        # all of it read 10 cm low
        lift, _ = settle(at, jump == 0)
        np.testing.assert_allclose(at[:, FOOT, 1] + lift, jump, atol=.5)

    def test_a_higher_floor_that_is_stood_on_long_enough_stays_high(self):
        height = np.where(np.arange(T) < 90, 170., 0.) + 4 * np.sin(np.arange(T) / 15)
        lift, levels = settle(clip(height), np.ones(T, bool))
        after = height + lift
        self.assertAlmostEqual(float(np.median(after[:80])), 170, delta=5)
        self.assertLess(np.abs(after[100:]).max(), 1)
        self.assertTrue(levels[0]["known"])

    def test_a_short_stand_high_up_is_left_as_read_and_said(self):
        height = np.where((np.arange(T) >= 80) & (np.arange(T) < 90), 120., 0.)
        lift, levels = settle(clip(height), np.ones(T, bool))
        np.testing.assert_allclose(height + lift, height, atol=1e-6)
        self.assertEqual([(entry["known"], entry["range"]) for entry in levels], [(False, [80, 89])])

    def test_nothing_crosses_a_cut(self):
        height = np.where(np.arange(T) < 90, 25., -5.)
        lift, _ = settle(clip(height), np.ones(T, bool), cuts=[(0, 90), (90, T)])
        np.testing.assert_allclose(height + lift, 0, atol=1e-6)

    def test_a_frame_without_a_pose_lifts_nobody(self):
        height = np.zeros(T)
        height[50:60] = -200
        posed = height == 0      # the stale pose of those frames still says a foot stands there
        lift, _ = settle(clip(height), np.ones(T, bool), posed=posed)
        np.testing.assert_allclose(lift, 0, atol=1e-6)

    def test_an_anchor_well_above_the_lowest_joint_is_not_a_stand(self):
        at = clip(np.full(T, 0.), other=np.full(T, -0.))
        at[:, FOOT, 1] = 30
        lift, _ = settle(at, np.ones(T, bool))
        np.testing.assert_allclose(lift, 0, atol=1e-6)

class Bent(unittest.TestCase):
    def test_a_foot_under_the_floor_is_bent_up_and_the_standing_one_stays(self):
        one, index = body(0.), skeleton.NAMES.index
        one["offsets"][index("RightFoot")] = [0, -55, -1]       # that leg reaches 10 cm under the floor
        anchors = np.full(T, index("LeftToeBase"))
        moved, lift = stage.apply(one, anchors, np.ones(T, bool), None, FPS)[:2]
        at, _ = bvh.forward(skeleton.PARENTS, moved["offsets"], moved["root"], moved["turns"])
        np.testing.assert_allclose(lift, 0, atol=1e-6)
        self.assertAlmostEqual(float(at[0, index("LeftToeBase"), 1]), 0, delta=.01)
        self.assertGreater(at[:, index("RightFoot"), 1].min(), -.01)
        for a, b in (("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot")):
            self.assertAlmostEqual(float(np.linalg.norm(at[0, index(a)] - at[0, index(b)])),
                                   float(np.linalg.norm(one["offsets"][index(b)])), places=3)

    def test_what_no_limb_can_bend_away_lifts_the_body(self):
        one = body(-120.)       # the hips themselves under the floor
        moved, lift = stage.apply(one, np.full(T, -1), np.ones(T, bool), None, FPS)[:2]
        at, _ = bvh.forward(skeleton.PARENTS, moved["offsets"], moved["root"], moved["turns"])
        self.assertGreater(at[..., 1].min(), -.01)


if __name__ == "__main__":
    unittest.main()

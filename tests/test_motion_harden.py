import unittest

import numpy as np

from clip2rig.motion import motion_harden as H
from clip2rig.motion.motion_metrics import flip_events


def dense(weights, targets, lam):
    count = len(targets)
    second = np.diff(np.eye(count), 2, axis=0)
    a = np.diag(weights + H.RIDGE) + second.T @ np.diag(lam) @ second
    return np.linalg.solve(a, (weights + H.RIDGE) * targets)


class BandedSolver(unittest.TestCase):
    def test_matches_a_dense_solve_with_varying_smoothness(self):
        rng = np.random.default_rng(0)
        weights, targets = rng.random((50, 3)), rng.normal(size=(50, 3))
        lam = rng.random((48, 3)) * 80
        result = H.solve_whittaker(weights, targets, lam)
        for k in range(3):
            np.testing.assert_allclose(result[:, k], dense(weights[:, k], targets[:, k], lam[:, k]), atol=1e-9)

    def test_short_runs_are_returned_unchanged(self):
        targets = np.array([[1.], [2.]])
        np.testing.assert_array_equal(H.solve_whittaker(np.ones((2, 1)), targets, 10.), targets)


def run(values, trust=None, rate=60.):
    values = np.asarray(values, float)[:, None]
    trust = np.ones_like(values) if trust is None else np.asarray(trust, float)[:, None]
    directions, uncertain = H.harden_run(H.wrap(values), trust, rate, 2)
    return directions[:, 0], uncertain[:, 0]


class Hardening(unittest.TestCase):
    def test_a_limb_read_backwards_for_a_few_frames_is_outvoted(self):
        angles = np.full(60, .5)
        angles[30:33] = .5 + np.pi
        directions, uncertain = run(angles)
        self.assertLess(np.abs(H.wrap(directions - .5)).max(), np.radians(10))
        self.assertTrue(uncertain[30:33].all())

    def test_a_turn_across_the_branch_cut_is_not_a_full_spin(self):
        angles = np.linspace(np.pi - .3, np.pi + .3, 40)
        directions, _ = run(angles)
        self.assertLess(np.abs(np.diff(directions)).max(), .05)

    def test_still_limb_loses_its_shake(self):
        rng = np.random.default_rng(1)
        angles = 1. + rng.normal(0, np.radians(3), 120)
        directions, _ = run(angles)
        self.assertLess(np.std(np.diff(directions, 2)), np.std(np.diff(angles, 2)) / 5)

    def test_fast_swing_keeps_its_reach(self):
        t = np.arange(60) / 60.
        angles = 1.2 * np.sin(2 * np.pi * 2.5 * t)     # a 2.5 Hz kick
        directions, _ = run(angles)
        self.assertGreater(np.ptp(directions), .8 * np.ptp(angles))

    def test_unmeasured_gap_is_bridged_and_long_gaps_marked_uncertain(self):
        angles = np.r_[np.full(30, .2), np.zeros(30), np.full(30, .6)]
        trust = np.r_[np.ones(30), np.zeros(30), np.ones(30)]
        directions, uncertain = run(angles, trust)
        self.assertTrue(np.all((directions[30:60] > .1) & (directions[30:60] < .7)))
        self.assertTrue(uncertain[30:60].all())
        self.assertFalse(uncertain[:25].any())


class FlipMetric(unittest.TestCase):
    def test_counts_a_bend_that_switches_side_and_comes_back(self):
        bend = np.r_[np.full(10, .8), np.full(4, -.8), np.full(10, .8)]
        self.assertEqual(flip_events(bend, 60), 1)
        self.assertEqual(flip_events(np.r_[np.full(10, .8), np.full(40, -.8)], 60), 0)


class DisputedJoints(unittest.TestCase):
    def test_joints_the_readers_disagree_on_count_little(self):
        from clip2rig.motion.fixed_bones import TRUST_DISPUTED, bone_trust

        names = ["pelvis", "neck", "nose"]
        statuses = np.array([["tracked"] * 3, ["tracked"] * 3])
        raw = {"frames": [{"joints": {n: {"source": None} for n in names}},
                          {"joints": {"pelvis": {}, "neck": {"source": "disputed"}, "nose": {}}}]}
        trust = bone_trust(statuses, raw, names, [("pelvis", "neck"), ("neck", "nose")])
        np.testing.assert_allclose(trust, [[1., 1.], [TRUST_DISPUTED, TRUST_DISPUTED]])


if __name__ == "__main__":
    unittest.main()

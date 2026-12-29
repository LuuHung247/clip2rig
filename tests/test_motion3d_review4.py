"""What a fourth reading of the 3D export found, and the film version's own jumps."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.camera import subject
from clip2rig.motion3d import bvh, fit, jolts, maths, scene, shared, skeleton, stage
from tests import motion3d_fake as fake
from tests.test_motion3d_review3 import staged, standing, turn
from tests.test_motion3d_shared import FLAG, build, on_one_body, person
from tests.test_motion3d_stage import FPS, T, body

index = skeleton.NAMES.index


def joints(one):
    return bvh.forward(skeleton.PARENTS, one["offsets"], one["root"], one["turns"])[0]


class UnknownDistance(unittest.TestCase):
    def test_frames_the_job_cannot_say_between_frames_on_one_body_are_on_it_too(self):
        one, two = person([(-1, 4)] * 30), person([(1, 4)] * 30, "two")
        on_one_body(one, two, range(10, 20))
        one["ok"][13:17] = False
        bodies, record = build({"P1": one, "P2": two})
        self.assertEqual([s["range"] for s in record], [[10, 19]])
        self.assertEqual(list(bodies["P1"]["kind"][10:20]), ["needsPose"] * 10)


class MoreThanTwo(unittest.TestCase):
    def three(self, places, beats):
        people = {f"P{i + 1}": person([(x, 4)] * 20, f"{i}") for i, x in enumerate(places)}
        for raw in people.values():
            raw["kp2d"][:], raw["why"][:] = people["P2"]["kp2d"], FLAG
            raw["doubt"][:] = False
        def owner(pair, *rest):
            names = [next(n for n, r in people.items() if r["meta"]["job"] == p["meta"]["job"]) for p in pair]
            return (0 if (names[0], names[1]) in beats else 1), shared.CONTINUITY
        with mock.patch.object(shared, "owner", owner):
            _, taken, record = shared.settle(people, [(0, 20)], 30)
        return {who: set(taken[who]) for who in people}, record

    def test_who_lost_to_one_that_lost_does_not_lose_the_body_to_the_first(self):
        taken, record = self.three((0, .1, .2), {("P1", "P2"), ("P2", "P3")})
        self.assertEqual(taken, {"P1": {""}, "P2": {"P1"}, "P3": {""}})
        self.assertEqual([(s["owner"], s["other"]) for s in record], [("P1", "P2")])

    def test_three_who_beat_each_other_in_a_circle_leave_one_with_the_body(self):
        taken, _ = self.three((0, 0, 0), {("P1", "P2"), ("P2", "P3"), ("P3", "P1")})
        self.assertEqual(taken, {"P1": {""}, "P2": {"P1"}, "P3": {"P1"}})


class Lying(unittest.TestCase):
    def lying(self, ramp=8, hip=-60):
        """1500 frames standing but for 30 face down, going down and up over `ramp`, the knees 36 cm under."""
        one = body(0.)
        one = {**one, "root": np.tile([0., 90, 0], (1500, 1)),
               "turns": np.tile(np.eye(3), (1500, len(skeleton.NAMES), 1, 1))}
        down = np.clip(np.minimum(np.arange(1500) - (700 - ramp), (729 + ramp) - np.arange(1500)) / ramp, 0, 1)
        for t in np.flatnonzero(down):
            one["turns"][t, 0] = turn("x", 90 * down[t])
            one["turns"][t, [index("LeftLeg"), index("RightLeg")]] = turn("x", hip * down[t])
        knee = joints(one)[710, index("LeftLeg"), 1] - 90
        one["root"][:, 1] = 90 + (-36 - knee - 90) * down
        return one

    def test_no_joint_moves_far_in_one_frame_that_did_not_in_the_film_version(self):
        one = self.lying()
        anchors = np.where(one["root"][:, 1] == 90, index("LeftToeBase"), -1)
        moved = stage.apply(one, anchors, np.ones(1500, bool), None, FPS)[0]
        self.assertGreater(joints(moved)[..., 1].min(), -.01)
        step = lambda at: np.linalg.norm(np.diff(at, axis=0), axis=2)
        self.assertLess((step(joints(moved)) - step(joints(one))).max(), jolts.STEP)

    def test_the_limbs_are_bent_for_the_floor_of_the_lifted_body(self):
        one = self.lying()
        anchors = np.where(one["root"][:, 1] == 90, index("LeftToeBase"), -1)
        moved, lift = stage.apply(one, anchors, np.ones(1500, bool), None, FPS)[:2]
        np.testing.assert_allclose(joints(moved), joints(stage.bend(one, lift)[0]), atol=.02)

    def test_a_verdict_looks_at_single_frames(self):
        steady, jumping = np.zeros((40, 2, 3)), np.zeros((40, 2, 3))
        jumping[20:, 1, 1] = 27
        self.assertEqual(jolts.steps(steady, jumping, np.ones(40, bool), 30).nonzero()[0].tolist(), [20])


def mask(*boxes):
    grid = np.zeros((90, 160), bool)
    for x0, y0, x1, y1 in boxes:
        grid[y0:y1, x0:x1] = True
    return grid[None]


class Subject(unittest.TestCase):
    def test_regions_as_the_solver_labels_them(self):
        labels = subject.label(mask((0, 0, 2, 2), (2, 2, 4, 4), (10, 0, 12, 2))[0])
        self.assertEqual(int(labels.max()), 3)


class Words(unittest.TestCase):
    def test_a_shot_without_a_pose_is_not_usable(self):
        one, anchors = standing(0.)
        record = staged({"P1": (one, anchors), "P2": standing(0.)}, unposed=("P2",))["P2"]
        self.assertEqual([(v["usable"], v["why"]) for v in record["verdict"]], [(False, "no pose in this shot")])

    def test_a_low_step_stood_on_briefly_does_not_claim_the_floor(self):
        one = body(0.)
        one["root"][80:90, 1] += 30
        anchors = np.full(T, index("LeftToeBase"))
        stands = stage.apply(one, anchors, np.ones(T, bool), None, FPS)[3]
        short = stands[1]
        self.assertEqual(short["done"], stage.TOWARDS)
        self.assertGreater(short["endsCm"], 10)
        self.assertEqual((stands[0]["done"], abs(stands[0]["endsCm"]) < 2), (stage.LOWERED, True))


def flight(fps=30, count=60):
    """A jump: up 1 m and down under gravity, moving 3 m/s along the floor."""
    t = np.arange(count) / fps
    return np.c_[300 * t, 90 + 440 * t - 490 * t * t, np.zeros(count)]


class Jumps(unittest.TestCase):
    def test_a_guessed_frame_that_leaps_and_returns_is_brought_back(self):
        root = flight()
        root[30, 1] += 30
        kind = np.full(60, "fitted", object)
        np.testing.assert_allclose(jolts.reconcile(root, kind, [(0, 60)], 30), flight(), atol=2)

    def test_a_lone_reading_that_leaps_is_left_marked_and_drags_no_guess_along(self):
        """Its neighbours are guesses, often worse than it: blending them in its place made a pose nobody had."""
        root, kind = flight(), np.full(60, "fitted", object)
        root[30, 1] += 30
        kind[30] = "read"
        np.testing.assert_array_equal(jolts.reconcile(root, kind, [(0, 60)], 30), root)
        self.assertEqual(jolts.found(root, np.ones(60, bool), [(0, 60)], 30).nonzero()[0].tolist(), [30])

    def test_a_jump_under_gravity_and_a_long_stretch_of_readings_stay_as_read(self):
        kind = np.full(60, "read", object)
        kind[20:40] = "fitted"
        np.testing.assert_array_equal(jolts.reconcile(flight(), kind, [(0, 60)], 30), flight())
        leaping = flight()
        leaping[30, 1] += 30        # in the middle of a long run of readings: not to be told from the body
        np.testing.assert_array_equal(jolts.reconcile(leaping, np.full(60, "read", object), [(0, 60)], 30), leaping)
        self.assertEqual(jolts.found(leaping, np.ones(60, bool), [(0, 60)], 30).nonzero()[0].tolist(), [30])

    def test_nothing_is_joined_over_a_cut(self):
        root = flight()
        root[30:] += [0, 0, 500]
        np.testing.assert_array_equal(jolts.reconcile(root, np.full(60, "fitted", object), [(0, 30), (30, 60)], 30), root)
        self.assertFalse(jolts.found(root, np.ones(60, bool), [(0, 30), (30, 60)], 30).any())

    def test_a_fit_takes_its_depth_from_the_readings_not_from_the_picture(self):
        one = body(0.)
        view = {"position": [0, 100, 300], "target": [0, 100, 0], "up": [0, 1, 0], "fovY": 40.}
        at = joints(one)[0]
        names = [index(n) for n in fit.EVIDENCE.values()]
        seen = scene.project(at, view, 1280, 720)[names]
        smaller = seen.mean(0) + .8 * (seen - seen.mean(0))       # as if much further off
        root = fit.fit_frame(one["offsets"], one["root"][0], one["turns"][0], view, (1280, 720), smaller, names,
                             100., None, 1.)[0]
        eye = np.array(view["position"], float)
        ray = maths.unit(one["root"][0] - eye)
        self.assertLess(abs((root - one["root"][0]) @ ray), 4)


if __name__ == "__main__":
    unittest.main()

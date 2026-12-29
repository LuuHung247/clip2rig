"""Frames a reader must not take as right: marked per frame, with the reason."""

import unittest

import numpy as np

from clip2rig.motion3d import jolts, marks, maths, scene, skeleton, verdict
from tests.test_motion3d_review3 import staged, standing
from tests.test_motion3d_review4 import flight
from tests.test_motion3d_stage import T, body

index = skeleton.NAMES.index


def run_of(reasons, why):
    return [r for text, flags in reasons if why in text for r in maths.ranges(flags)]


def walking(count=40):
    """Joints (T, J, 3) of a body whose feet swing to and fro, left in front of right."""
    one = body(0.)
    from clip2rig.motion3d import bvh
    at = bvh.forward(skeleton.PARENTS, one["offsets"], one["root"][:count], one["turns"][:count])[0]
    swing = 30 * np.sin(np.arange(count) / 6)[:, None]
    for side, sign in (("Left", 1), ("Right", -1)):
        for joint in ("Leg", "Foot", "ToeBase"):
            at[:, index(side + joint), 2] += sign * (swing[:, 0] + 25)
    return at


def exchange(at, a, b):
    out = at.copy()
    for joint in ("Leg", "Foot", "ToeBase"):
        out[a:b, index("Left" + joint)], out[a:b, index("Right" + joint)] = at[a:b, index("Right" + joint)], at[a:b, index("Left" + joint)]
    return out


class Signals(unittest.TestCase):
    def test_legs_that_change_sides_and_back_mark_the_frames_between(self):
        found = marks.exchanged(exchange(walking(), 20, 24), np.ones(40, bool), 30)
        self.assertEqual(maths.ranges(found), [[20, 23]])
        self.assertFalse(marks.exchanged(walking(), np.ones(40, bool), 30).any())

    def test_legs_the_job_has_the_other_way(self):
        pixels = walking()[..., [2, 1]] * [3, -3]
        job = {name: pixels[:, index(marks.JOB[name])] for name in marks.JOB}
        seen = {name: np.ones(40, bool) for name in job}
        swapped = exchange(walking(), 10, 15)[..., [2, 1]] * [3, -3]
        reasons = marks.picture(swapped, job, seen, np.ones(40, bool), 150.)
        self.assertEqual(run_of(reasons, "other way"), [[10, 14]])
        self.assertEqual(marks.picture(pixels, job, seen, np.ones(40, bool), 150.), [])

    def test_one_limb_off_the_job_while_the_body_fits(self):
        pixels = walking()[..., [2, 1]] * [3, -3]
        job = {name: pixels[:, index(marks.JOB[name])].copy() for name in marks.JOB}
        job["left_front_paw"][7:9] += [200, 0]
        seen = {name: np.ones(40, bool) for name in job}
        reasons = marks.picture(pixels, job, seen, np.ones(40, bool), 150.)
        self.assertEqual([(why, maths.ranges(f)) for why, f in reasons], [("leftArm off the job's joints", [[7, 8]])])

    def test_legs_the_job_does_not_see_are_named_as_guessed(self):
        seen = {name: np.ones(10, bool) for name in marks.JOB}
        for name in ("left_knee", "left_hind_paw"):
            seen[name][2:5] = False
        for name in ("left_knee", "left_hind_paw", "right_knee", "right_hind_paw"):
            seen[name][7:] = False
        self.assertEqual(marks.unseen(seen, np.ones(10, bool)),
                         [{"part": "leftLeg", "range": [2, 4]}, {"part": "legs", "range": [7, 9]}])


class Rates(unittest.TestCase):
    def test_the_same_motion_is_judged_alike_at_any_frame_rate(self):
        for fps in (24, 25, 30, 60):
            root = flight(fps, 2 * fps)
            self.assertFalse(jolts.found(root, np.ones(len(root), bool), [(0, len(root))], fps).any(), fps)
            leap = root.copy()
            leap[fps] += [0, 30, 0]
            self.assertTrue(jolts.found(leap, np.ones(len(root), bool), [(0, len(root))], fps)[fps], fps)
            small = root.copy()
            small[fps] += [0, 6, 0]
            self.assertFalse(jolts.found(small, np.ones(len(root), bool), [(0, len(root))], fps).any(), fps)

    def test_a_step_is_a_speed_and_not_a_distance_per_frame(self):
        for fps, far in ((24, 9.), (60, 5.)):
            film, other = np.zeros((20, 1, 3)), np.zeros((20, 1, 3))
            other[10:, 0, 1] = far          # 216 and, within two frames of 60, 150 cm a second
            self.assertFalse(jolts.steps(film, other, np.ones(20, bool), fps).any(), fps)
            other[10:, 0, 1] = 3 * far
            self.assertTrue(jolts.steps(film, other, np.ones(20, bool), fps)[10], fps)

    def test_a_leap_beside_frames_without_a_pose_is_found(self):
        root, posed = flight(), np.ones(60, bool)
        posed[:5] = False
        root[5] += [0, 40, 0]
        self.assertTrue(jolts.found(root, posed, [(0, 60)], 30)[5])


class Stretch(unittest.TestCase):
    def test_a_jump_marks_the_guessed_run_it_borders(self):
        jump = np.zeros(60, bool)
        jump[30] = True
        kind = np.full(60, "read", object)
        kind[25:30] = "fitted"
        self.assertEqual(maths.ranges(marks.stretch(jump, kind, 30)), [[25, 30]])

    def test_two_jumps_close_together_mark_what_lies_between(self):
        jump = np.zeros(60, bool)
        jump[[30, 35]] = True
        self.assertEqual(maths.ranges(marks.stretch(jump, np.full(60, "read", object), 30)), [[30, 35]])

    def test_a_lone_guessed_frame_beside_no_pose(self):
        kind = np.full(20, "needsPose", object)
        kind[5], kind[10:] = "fitted", "read"
        self.assertEqual(maths.ranges(marks.lone(kind, 30)), [[5, 5]])


class Verdicts(unittest.TestCase):
    def one(self, bad):
        return verdict.shot(0, 100, [], [("the hips jump", bad)], np.ones(100, bool))

    def test_bad_frames_are_listed_and_the_shot_stays_usable(self):
        bad = np.zeros(100, bool)
        bad[10:13] = True
        self.assertEqual(self.one(bad), {"range": [0, 99], "usable": True, "why": "", "badFrames": [[10, 12]],
                                         "bad": [{"range": [10, 12], "why": "the hips jump"}]})

    def test_a_shot_mostly_bad_is_not_usable(self):
        bad = np.zeros(100, bool)
        bad[:60] = True
        entry = self.one(bad)
        self.assertFalse(entry["usable"])
        self.assertIn("60 of 100", entry["why"])


class BesideAGap(unittest.TestCase):
    def test_a_guess_beside_a_frame_without_a_pose_is_marked_but_not_moved_to_an_extrapolation(self):
        root, kind = flight(), np.full(60, "fitted", object)
        kind[31] = "needsPose"
        root[30, 0] += 40
        posed = kind != "needsPose"
        self.assertTrue(jolts.found(root, posed, [(0, 60)], 30)[30])
        # the two beside it on its one side are all that reconcile may go by: it does not
        line = jolts.reconcile(root, kind, [(0, 60)], 30)
        np.testing.assert_allclose(line[31:], root[31:])


class OtherHips(unittest.TestCase):
    def test_a_reading_with_its_hips_elsewhere_than_the_jobs_is_told_from_the_picture_alone(self):
        asked = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
        served = np.tile([[90, 100], [110, 100], [90, 200], [110, 200.]], (6, 1, 1))
        kp2d = np.zeros((6, 17, 2))
        kp2d[:, [9, 10]] = [100, 200]
        kp2d[2, [9, 10]] = [100, 160]      # .4 of the trunk off
        kp2d[3, [9, 10]] = [100, 180]      # .2: the same body
        ok = np.ones((6, 4), bool)
        ok[4] = False
        kp2d[4, [9, 10]] = [300, 300]      # nothing to hold it against
        raw = {"asked": np.array(asked), "served": served, "ok": ok, "kp2d": kp2d}
        self.assertEqual(marks.strangers(raw, np.ones(6, bool)).nonzero()[0].tolist(), [2])
        self.assertFalse(marks.strangers(raw, np.zeros(6, bool)).any())


class HighRate(unittest.TestCase):
    def test_at_sixty_frames_a_second_a_jump_is_marked_at_the_rate_but_only_a_gross_one_is_moved(self):
        root, kind = flight(), np.full(60, "fitted", object)
        root[30:33, 0] += 20      # 20 cm off and back within a twentieth of a second: no body; 10 cm a frame at most
        root[29, 0] += 10
        root[33, 0] += 10
        self.assertTrue(jolts.found(root, np.ones(60, bool), [(0, 60)], 60).any())
        np.testing.assert_allclose(jolts.reconcile(root, kind, [(0, 60)], 60), root)


class OneSided(unittest.TestCase):
    def test_a_run_with_a_reading_on_one_side_only_may_find_its_own_depth(self):
        from clip2rig.motion3d import bvh, fit
        one = body(0.)
        one["root"] = one["root"] + [0, 10, 0]      # clear of the floor, which would hold the solver where it starts
        view = {"position": [0, 100, 300], "target": [0, 100, 0], "up": [0, 1, 0], "fovY": 40.}
        at = bvh.forward(skeleton.PARENTS, one["offsets"], one["root"], one["turns"])[0]
        names = {n: index(j) for n, j in fit.EVIDENCE.items()}
        nearer = scene.project(at[0], view, 1280, 720)
        nearer = nearer[list(names.values())].mean(0) + 1.2 * (nearer - nearer[list(names.values())].mean(0))
        evidence = [{n: nearer[j] for n, j in names.items()} for _ in range(T)]
        eye = np.array(view["position"], float)
        long = {**one, **{key: np.repeat(one[key][:1], 24, 0) for key in ("root", "turns")}}
        root = fit.gaps({**long, "read": np.arange(24) >= 21}, evidence[:1] * 24, [view] * 24, (1280, 720), 30, 100.,
                        np.zeros((24, 90, 160), bool), 160 / 1280)[0]
        far = np.linalg.norm(root - eye, axis=1)
        self.assertLess(far[0] - far[-1], -15)      # nearer: it looks a fifth larger
        self.assertLess(np.abs(np.diff(far, 2)).max() * 30 ** 2, 1500)      # but no body gets there in a frame
        read = np.ones(T, bool)
        read[1:3] = False       # readings on both sides
        root = fit.gaps({**one, "read": read}, evidence, [view] * T, (1280, 720), 30, 100.,
                        np.zeros((T, 90, 160), bool), 160 / 1280)[0]
        self.assertLess(abs(float((root[1] - one["root"][1]) @ maths.unit(one["root"][1] - eye))), 8)


if __name__ == "__main__":
    unittest.main()

"""Joints nobody can see: not measured, calm, and no body without a torso."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.interchange import build
from clip2rig.motion import guess, fixed_bones
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.fixed_bones import fixed_rig
from tests.test_cut_off import HEIGHT, rig

GONE = range(20, 40)


def sunk(shins_read=False):
    """A standing person whose ankles go below the bottom edge during GONE,
    where the reader refuses them and throws them about."""
    data = rig(cut=())
    for t, frame in enumerate(data["frames"]):
        frame["section"] = int(t in GONE) + 2 * int(t >= GONE.stop)
        if t not in GONE:
            continue
        for name in ("left_hind_paw", "right_hind_paw"):
            joint = frame["joints"][name]
            x = joint["x"] + (-150 if t % 3 == 0 else 130 if t % 3 == 1 else 0)
            y = HEIGHT + 60 if t < 30 else 220
            joint.update(x=float(x), y=float(y), status="missing")
    return data


def sunk_but_one():
    """sunk() with the left ankle outside the picture on frame 25 alone."""
    data = sunk()
    for t in GONE:
        if t != 25:
            data["frames"][t]["joints"]["left_hind_paw"]["y"] = 220.
    return data


def relative(served, joint, parent):
    return np.array([[f["joints"][joint]["x"] - f["joints"][parent]["x"],
                      f["joints"][joint]["y"] - f["joints"][parent]["y"]] for f in served["frames"]])


def solve(data, mode):
    return fixed_rig(cleanup_human(data), raw=data, mode=mode)


class UnreadLimb(unittest.TestCase):
    def test_a_limb_nobody_read_moves_calmly_with_the_body(self):
        data = sunk()
        for mode in ("fixed", "foreshortened"):
            steps = np.linalg.norm(np.diff(relative(solve(data, mode), "left_hind_paw", "left_knee")[GONE], axis=0),
                                   axis=1)
            self.assertLess(steps.max(), 1., mode)

    def test_it_points_as_the_person_usually_holds_it(self):
        shin = relative(solve(sunk(), "foreshortened"), "left_hind_paw", "left_knee")[GONE]
        self.assertTrue((shin[:, 1] > 0).all())

    def test_the_joints_that_were_read_stay_put(self):
        data, calm = sunk(), sunk()
        for t in GONE:
            for name in ("left_hind_paw", "right_hind_paw"):
                calm["frames"][t]["joints"][name].update(x=data["frames"][0]["joints"][name]["x"] + 2 * t,
                                                         y=HEIGHT + 60.)
        a, b = solve(data, "foreshortened"), solve(calm, "foreshortened")
        for name in ("left_knee", "right_knee", "pelvis", "neck"):
            np.testing.assert_allclose([[f["joints"][name]["x"], f["joints"][name]["y"]] for f in a["frames"]],
                                       [[f["joints"][name]["x"], f["joints"][name]["y"]] for f in b["frames"]])


def as_live(data, mode):
    """The rig with no limb turned: what was served before."""
    with mock.patch.object(fixed_bones, "unseen_limbs", lambda ours, *_: np.zeros(len(ours), bool)):
        return solve(data, mode)


def answered(data, t, name, point=None):
    """data with a reviewer's answer: a point, or hidden."""
    joint = data["frames"][t]["joints"][name]
    if point is None:
        joint.update(status="missing", source="review_hidden")
    else:
        joint.update(x=float(point[0]), y=float(point[1]), status="tracked", source="review_hint")
    data["frames"][t]["reviewed"] = [name]
    return data


def place_of(served, name):
    return np.array([[f["joints"][name]["x"], f["joints"][name]["y"]] for f in served["frames"]])


LIMB = ("left_knee", "left_hind_paw")


class Answered(unittest.TestCase):
    def test_a_hidden_joint_keeps_the_place_it_had(self):
        for mode in ("fixed", "foreshortened"):
            data = answered(sunk(), 25, "left_hind_paw")
            made, live = solve(data, mode), as_live(data, mode)
            for name in LIMB:
                np.testing.assert_allclose(place_of(made, name)[25], place_of(live, name)[25], err_msg=mode)

    def test_a_hidden_joint_changes_no_other_frame(self):
        for mode in ("fixed", "foreshortened"):
            made, plain = solve(answered(sunk(), 25, "left_hind_paw"), mode), solve(sunk(), mode)
            other = np.arange(60) != 25
            np.testing.assert_allclose(place_of(made, "left_hind_paw")[other],
                                       place_of(plain, "left_hind_paw")[other], atol=1e-6, err_msg=mode)

    def test_hiding_the_only_frame_outside_changes_no_other(self):
        for mode in ("fixed", "foreshortened"):
            made, plain = solve(answered(sunk_but_one(), 25, "left_hind_paw"), mode), solve(sunk_but_one(), mode)
            other = np.arange(60) != 25
            np.testing.assert_allclose(place_of(made, "left_hind_paw")[other],
                                       place_of(plain, "left_hind_paw")[other], atol=1e-6, err_msg=mode)

    def test_a_point_anchors_its_frame_and_does_not_decide_for_the_run(self):
        point = (320., HEIGHT - 20.)
        for mode in ("fixed", "foreshortened"):
            data = answered(sunk(), 22, "left_hind_paw", point)
            made, live, plain = solve(data, mode), as_live(data, mode), solve(sunk(), mode)
            np.testing.assert_allclose(place_of(made, "left_hind_paw")[22], place_of(live, "left_hind_paw")[22],
                                       err_msg=mode)
            made, live, plain = (place_of(rig_, "left_hind_paw") - place_of(rig_, "left_knee")
                                 for rig_ in (made, live, plain))
            moved, back = (np.linalg.norm(made - other, axis=1)[39] for other in (plain, live))
            self.assertLess(moved, .25 * back, mode)     # far from the answer the run is as without it


    def test_a_point_that_gives_no_direction_moves_no_other_frame(self):
        def legs_gone():
            data = sunk()
            for t in GONE:
                for name in ("left_knee", "right_knee"):
                    data["frames"][t]["joints"][name].update(y=HEIGHT + 20., status="missing")
            return data

        for mode in ("fixed", "foreshortened"):
            made = solve(answered(legs_gone(), 25, "left_hind_paw", (320., HEIGHT - 20.)), mode)
            other = np.arange(60) != 25
            for name in LIMB:        # the knee is unread: no bone has both ends
                np.testing.assert_allclose(place_of(made, name)[other], place_of(solve(legs_gone(), mode), name)[other],
                                           atol=1e-6, err_msg=mode)


class NoUsualAngle(unittest.TestCase):
    def test_readings_that_do_not_agree_turn_nothing(self):
        data = sunk()
        for t, frame in enumerate(data["frames"]):
            if t in GONE:
                continue
            for side in ("left", "right"):
                knee, paw = frame["joints"][f"{side}_knee"], frame["joints"][f"{side}_hind_paw"]
                turn = np.radians(137 * t)
                paw.update(x=knee["x"] + 50 * np.cos(turn), y=knee["y"] + 50 * np.sin(turn))
        for mode in ("fixed", "foreshortened"):
            np.testing.assert_allclose(place_of(solve(data, mode), "left_hind_paw"),
                                       place_of(as_live(data, mode), "left_hind_paw"), err_msg=mode)

    def test_how_many_readings_and_how_close_both_count(self):
        def usual(angles):
            points = np.zeros((len(angles), 2, 2))
            points[:, 0] = (0, -1)
            points[:, 1] = np.column_stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))])
            return fixed_bones.usual_angles(points, np.ones((len(angles), 2)), 0)[1]

        self.assertTrue(np.isnan(usual([90])))             # one reading says nothing about the next
        self.assertTrue(np.isfinite(usual([80, 90, 100])))
        self.assertTrue(np.isnan(usual([0, 90, 180, 250, 30, 140, 300])))
        self.assertTrue(np.isnan(usual([30, 150] * 20)))   # many readings, still two ways of holding it


class DrawnOutside(unittest.TestCase):
    def served(self):
        """Ten frames of one leg; the knee is drawn below the picture on frame 5."""
        frames = [{"joints": {"pelvis": {"x": 100., "y": 100., "status": "tracked"},
                              "left_knee": {"x": 100., "y": 370. if t == 5 else 300., "status": "tracked"},
                              "left_hind_paw": {"x": 100., "y": 340., "status": "tracked"}}} for t in range(48)]
        return {"fps": 24, "width": 640, "height": HEIGHT, "frames": frames,
                "bones": [["pelvis", "left_knee"], ["left_knee", "left_hind_paw"]]}

    def test_only_the_joint_outside_is_marked_and_only_on_its_frame(self):
        made = guess.mark(self.served())["frames"]
        self.assertEqual([(t, f[guess.FIELD]) for t, f in enumerate(made) if f.get(guess.FIELD)],
                         [(5, ["left_knee"])])

    def test_it_is_not_measured(self):
        made = guess.mark(self.served())["frames"]
        self.assertEqual(build._state(made[5], "left_knee"), "inferred")
        self.assertEqual(build._state(made[4], "left_knee"), "measured")

    def test_a_reviewed_joint_keeps_its_word(self):
        data = self.served()
        data["frames"][5]["reviewed"] = ["left_knee"]
        made = guess.mark(data)["frames"]
        self.assertEqual(build._state(made[5], "left_knee"), "measured")
        self.assertFalse(made[5].get(guess.FIELD))

    def test_the_mark_goes_when_the_joint_is_drawn_inside_again(self):
        first = guess.mark(self.served())
        first["frames"][5]["joints"]["left_knee"]["y"] = 300.
        made = guess.mark(first)["frames"]
        self.assertEqual(build._state(made[5], "left_knee"), "measured")


if __name__ == "__main__":
    unittest.main()

"""A neck or pelvis is never surer than the two sides it is computed from."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.motion import guess, readings
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.pipeline import served_motion
from tests.test_motion_quality import rig, standing

LOST = range(20, 23)


def figure(lost, sides=("left_shoulder", "right_shoulder"), midpoint="neck", source=None):
    """A figure walking slowly; on the lost frames these sides are unread and the
    midpoint, which the reader still accepted, lands on the chest."""
    data = rig([standing((500 + 2 * t, 500), 2.) for t in range(45)])
    for t in lost:
        joints = data["frames"][t]["joints"]
        for side in sides:
            joints[side] = {**joints[side], "status": "missing"}
        joints[midpoint] = {**joints[midpoint], "y": joints[midpoint]["y"] + 90, **({"source": source} if source else {})}
    return data


def neck(data, t):
    return data["frames"][t]["joints"]["neck"]


class UnreadMidpoint(unittest.TestCase):
    def test_it_is_inferred(self):
        clean = cleanup_human(figure(LOST))

        for t in LOST:
            self.assertEqual(neck(clean, t)["status"], "inferred")
            self.assertTrue(clean["frames"][t]["available"])

    def test_one_read_side_is_not_enough(self):
        clean = cleanup_human(figure(LOST, sides=("right_shoulder",)))

        self.assertEqual(neck(clean, 21)["status"], "inferred")
        self.assertEqual(list(clean["frames"][21]["unreadMidpoints"]), ["neck"])

    def test_the_figure_stays_when_only_the_midpoints_held_it(self):
        clean = cleanup_human(figure(range(45)))

        self.assertTrue(all(frame["available"] for frame in clean["frames"]))
        self.assertEqual({neck(clean, t)["status"] for t in range(45)}, {"inferred"})

    def test_the_pelvis_follows_the_same_rule(self):
        clean = cleanup_human(figure(LOST, sides=("left_hip", "right_hip"), midpoint="pelvis"))

        self.assertEqual(clean["frames"][21]["joints"]["pelvis"]["status"], "inferred")

    def test_a_point_a_reviewer_gave_stands(self):
        clean = cleanup_human(figure(LOST, source="review_hint"))

        self.assertEqual(neck(clean, 21)["status"], "tracked")

    def test_the_served_motion_marks_its_bones_as_a_guess(self):
        served = served_motion(figure(LOST))

        self.assertIn("neck", served["frames"][21][guess.FIELD])
        self.assertNotIn(guess.FIELD, served["frames"][5])


class NothingMoves(unittest.TestCase):
    """The rule states what a joint is; no joint of any rig moves, on any frame."""

    CASES = {"both hips": (("left_hip", "right_hip"), LOST), "one hip": (("left_hip",), LOST),
             "both shoulders": (("left_shoulder", "right_shoulder"), LOST),
             "the whole shot": (("left_hip", "right_hip"), range(45)),
             "next to frames without the person": (("left_hip", "right_hip"), (9, 10, 11, 18, 19, 20))}
    GONE = range(12, 18)

    def data(self, sides, lost):
        data = figure(())
        for t in lost:
            for side, midpoint in (("hip", "pelvis"), ("shoulder", "neck")):
                if any(name.endswith(side) for name in sides):
                    joints = data["frames"][t]["joints"]
                    joints[midpoint] = {**joints[midpoint], "y": joints[midpoint]["y"] + 90}
            for side in sides:
                data["frames"][t]["joints"][side] = {**data["frames"][t]["joints"][side], "status": "missing"}
        for t in self.GONE:
            joints = data["frames"][t]["joints"]
            data["frames"][t]["joints"] = {name: {**joint, "status": "missing"} for name, joint in joints.items()}
        return data

    def rigs(self, data):
        clean = cleanup_human(data)
        return {"stretch": clean, **{mode: fixed_rig(clean, raw=data, mode=mode)
                                     for mode in ("fixed", "foreshortened")}}

    def test_in_every_rig_and_case(self):
        nothing = mock.patch.object(readings, "unread_midpoints",
                                    lambda _n, status, _s: np.zeros(status.shape, bool))
        for name, (sides, lost) in self.CASES.items():
            data = self.data(sides, lost)
            with nothing:
                plain = self.rigs(data)
            made = self.rigs(data)
            for mode, rig_ in made.items():
                with self.subTest(f"{name}, {mode}"):
                    guessed = 0
                    self.assertTrue(any(not f["available"] for f in rig_["frames"]))
                    for t, (was, now) in enumerate(zip(plain[mode]["frames"], rig_["frames"])):
                        self.assertEqual(now.get("lengthFactors"), was.get("lengthFactors"), t)
                        self.assertEqual(now.get("scale"), was.get("scale"), t)
                        for joint, before in was["joints"].items():
                            after = now["joints"][joint]
                            self.assertEqual((after["x"], after["y"]), (before["x"], before["y"]), (t, joint))
                            if joint in now.get("unreadMidpoints", ()):
                                guessed += 1
                                self.assertEqual(after["status"], "inferred")
                            else:
                                self.assertEqual(after["status"], before["status"], (t, joint))
                    self.assertTrue(guessed)


if __name__ == "__main__":
    unittest.main()

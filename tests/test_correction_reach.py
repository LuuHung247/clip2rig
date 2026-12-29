"""An answer acts on its own frames and the unread gap it borders on: everywhere else the rig is the one the
reading alone gives."""

import copy
import unittest

import numpy as np

from clip2rig.motion import motion_cleanup, reach
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.pipeline import cleaned_motion, served_motion
from clip2rig.pose.joint_hints import apply_hints
from tests.test_corrections import at, still
from tests.test_hidden_guess import ANKLE, HIP, KNEE, data, said

COUNT = 96
ANSWERED = range(40, 48)
MODES = ("measured", "foreshortened", "fixed")


def walking(change=None):
    """A reading whose limbs shorten and lengthen, so that what a clip learns about them matters."""
    made = data(COUNT)
    for t, frame in enumerate(made["frames"]):
        for name in (KNEE, ANKLE, "left_elbow", "left_front_paw"):
            frame["joints"][name]["x"] += 8 * np.sin(t / 5)
            frame["joints"][name]["y"] -= 6 * (t % 9 > 5)
    if change:
        change(made)
    return made


def corrected(hints, change=None):
    made = walking(change)
    apply_hints(made, hints, still)
    return made


def motions(raw):
    served = served_motion(raw, 3)
    return {"measured": served, **{mode: fixed_rig(served, 3, raw=raw, mode=mode) for mode in MODES[1:]}}


def xy(motion, frame):
    return {name: (joint["x"], joint["y"]) for name, joint in motion["frames"][frame]["joints"].items()}


def answers(kind):
    if kind == "points":
        return [at(t, 190, 205, ANKLE) for t in ANSWERED] + [at(t, 176, 150, KNEE) for t in ANSWERED]
    if kind == "hidden":
        return [said(t, name, "hidden") for t in ANSWERED for name in (KNEE, "left_elbow")]
    return [said(t, KNEE, [190, 170]) for t in ANSWERED]


class ReachTests(unittest.TestCase):
    def test_the_reading_can_be_had_back(self):
        for kind in ("points", "hidden", "guess"):
            made = corrected(answers(kind))
            self.assertTrue(reach.answered(made), kind)
            self.assertEqual(reach.as_read(made)["frames"], walking()["frames"], kind)

    def only_the_answered_move(self, kind, hanging):
        """Outside the answered frames nothing moves; on them only the answered joints and what hangs from them."""
        base, made = motions(walking()), motions(corrected(answers(kind)))
        for mode in MODES:
            for t in range(COUNT):
                before, after = xy(base[mode], t), xy(made[mode], t)
                for name in before:
                    if t not in ANSWERED or name not in hanging:
                        self.assertLess(np.linalg.norm(np.subtract(after[name], before[name])), 1e-6,
                                        (kind, mode, t, name))

    def test_points_move_only_the_answered(self):
        self.only_the_answered_move("points", (KNEE, ANKLE))

    def test_hidden_answers_move_only_the_answered(self):
        self.only_the_answered_move("hidden", (KNEE, ANKLE, "left_elbow", "left_front_paw"))

    def test_guesses_move_only_the_answered(self):
        self.only_the_answered_move("guess", (KNEE, ANKLE))

    def test_an_answered_point_is_still_shown(self):
        made = motions(corrected(answers("points")))
        for mode in ("measured", "foreshortened"):
            for t in ANSWERED:
                self.assertLess(np.linalg.norm(np.subtract(xy(made[mode], t)[ANKLE], (190, 205))), 2., (mode, t))

    def test_fixed_bones_keep_one_length(self):
        motion = motions(corrected(answers("points")))["fixed"]
        for start, end in ((HIP, KNEE), (KNEE, ANKLE)):
            lengths = [np.linalg.norm(np.subtract(xy(motion, t)[end], xy(motion, t)[start]))
                       / motion["frames"][t]["scale"] for t in range(COUNT)]
            self.assertLess(np.ptp(lengths), 1e-3, end)

    def test_the_unread_gap_beside_an_answer_is_filled_from_it(self):
        def lost(made):
            for t in range(48, 52):
                made["frames"][t]["joints"][ANKLE].update(status="missing", x=0., y=0.)
        hints = [at(t, 190, 205, ANKLE) for t in ANSWERED]
        base, made = motions(walking(lost)), motions(corrected(hints, lost))
        for mode in MODES:
            self.assertGreater(np.linalg.norm(np.subtract(xy(made[mode], 48)[ANKLE], xy(base[mode], 48)[ANKLE])), 3.,
                               mode)

    def test_a_bone_nobody_read_takes_its_length_from_the_answers(self):
        def unseen(made):
            for frame in made["frames"]:
                frame["joints"][ANKLE].update(status="missing", x=0., y=0.)
        motion = motions(corrected([at(t, 146, 210, ANKLE) for t in ANSWERED], unseen))["fixed"]
        length = np.linalg.norm(np.subtract(xy(motion, 44)[ANKLE], xy(motion, 44)[KNEE]))
        self.assertGreater(length, 20.)

    def test_a_clip_without_answers_is_not_looked_at_twice(self):
        made = walking()
        self.assertFalse(reach.answered(made))
        self.assertIs(reach.as_read(made), made)
        self.assertEqual(cleaned_motion(made, 3), motion_cleanup.cleanup_human(copy.deepcopy(made), 3))


if __name__ == "__main__":
    unittest.main()

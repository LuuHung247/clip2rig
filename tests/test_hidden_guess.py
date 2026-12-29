"""What a reviewer could not see is never shown as seen, and a guess teaches nothing."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from zipfile import ZipFile

import numpy as np

from clip2rig.interchange import build, service
from clip2rig.interchange.export import bvh, registry
from demo.export_moho import PROJECT_ENTRY
from clip2rig.motion import foreshortening, guess, readings, fixed_bones
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.pipeline import EDGES, served_motion, write_motion_project
from clip2rig.pose import corrections
from clip2rig.pose.joint_hints import apply_hints
from tests.test_corrections import INFO, STAND, at, reading, still

KNEE, HIP, ANKLE = "right_knee", "right_hip", "right_hind_paw"


def data(count=24):
    made = {**reading(count), "method": "RTMPose-m", "bones": EDGES}
    for index, frame in enumerate(made["frames"]):
        frame.update(frame=index)
    return made


def said(frame, joint, answer):
    return {"frame": frame, "joint": joint, **({"hidden": True} if answer == "hidden" else {"guess": answer})}


def served(hints, mode="foreshortened", made=None):
    made = made or data()
    apply_hints(made, hints, still)
    return fixed_rig(served_motion(made, 3), 3, raw=made, mode=mode)


def places(motion, frame):
    return {name: (round(j["x"], 3), round(j["y"], 3)) for name, j in motion["frames"][frame]["joints"].items()}


def document(motion):
    return build.character(motion, "P1", "P1")


class HiddenTests(unittest.TestCase):
    def shown(self, hints, frame, joint, name):
        for mode in ("fixed", "foreshortened"):
            motion = served(hints, mode)
            self.assertIn(joint, motion["frames"][frame][guess.FIELD], mode)
            doc = document(motion)
            self.assertNotEqual(doc["states"][name][frame], "measured", mode)
            self.assertTrue(doc["drawAsGuess"][name][frame], mode)

    def test_a_hidden_knee_between_two_known_ends_is_dashed(self):
        hints = [at(8, 146, 136, HIP), at(8, 142, 208, ANKLE), said(8, KNEE, "hidden")]
        self.shown(hints, 8, KNEE, "knee_R")

    def test_a_short_hidden_gap_that_the_clean_up_fills_is_dashed(self):
        self.shown([said(f, "left_elbow", "hidden") for f in (8, 9)], 8, "left_elbow", "elbow_L")

    def test_a_guess_is_shown_where_it_was_said_and_dashed(self):
        for mode in ("foreshortened",):
            motion = served([said(8, KNEE, [110, 170])], mode)
            joint = motion["frames"][8]["joints"][KNEE]
            self.assertEqual((joint["x"], joint["y"], joint["status"]), (110., 170., "missing"))
        self.shown([said(8, KNEE, [110, 170])], 8, KNEE, "knee_R")
        fixed = places(served([said(8, KNEE, [110, 170])], "fixed"), 8)
        self.assertLess(fixed[KNEE][0], 130)      # the direction of the thigh is the guessed one

    def test_a_guess_of_both_hips_leaves_the_person_there(self):
        motion = served([said(f, name, list(STAND[name])) for f in range(4, 20)
                         for name in ("left_hip", "right_hip")])
        self.assertTrue(all(frame["available"] for frame in motion["frames"]))
        self.assertIn("pelvis", motion["frames"][8][guess.FIELD])

    def test_between_two_guesses_no_reading_is_replaced(self):
        made = data()
        made["frames"][4]["joints"][KNEE]["status"] = "missing"
        calls = []
        apply_hints(made, [said(2, KNEE, [100, 170]), said(5, KNEE, [112, 170])],
                    lambda wanted: calls.append(wanted) or still(wanted))
        self.assertEqual(calls, [])         # nothing is followed from a guess
        knee = [made["frames"][t]["joints"][KNEE] for t in range(2, 6)]
        self.assertEqual((knee[1]["status"], knee[1]["x"], knee[1].get("guess")), ("tracked", 144., None))
        self.assertEqual((knee[2]["status"], knee[2]["guess"]), ("missing", [108., 170.]))   # filled, as a guess
        self.assertNotIn("reviewed", made["frames"][4])
        motion = fixed_rig(served_motion(made, 3), 3, raw=made, mode="foreshortened")
        self.assertEqual((motion["frames"][4]["joints"][KNEE]["x"], motion["frames"][4]["joints"][KNEE]["y"]),
                         (108., 170.))
        self.assertTrue(document(motion)["drawAsGuess"]["knee_R"][4])

    def test_beside_a_seen_drawing_a_guess_replaces_nothing(self):
        made = data()
        apply_hints(made, [at(2, 150, 172, KNEE), said(5, KNEE, [110, 170])], still)
        for t in (3, 4):
            self.assertEqual(made["frames"][t]["joints"][KNEE]["x"], 144., t)
            self.assertNotIn("guess", made["frames"][t]["joints"][KNEE], t)

    def test_ok_on_another_copy_leaves_the_answer_as_it_is(self):
        frames = reading()["frames"]
        points = [{**said(2, KNEE, [10, 20]), "by": "agent"}]
        again = corrections.merge(points, [{"frame": 3, "joints": {KNEE: "ok"}}], INFO, frames,
                                  [(0, 2), (2, 4), (4, INFO["frameCount"])])
        self.assertEqual(again, [points[0], {"frame": 3, "joint": KNEE, "ok": True}])

    def test_the_answer_is_checked_and_ok_keeps_it_a_guess(self):
        frames = reading()["frames"]
        points = corrections.merge([], [{"frame": 2, "joints": {KNEE: {"guess": [10, 20]}}}], INFO, frames)
        self.assertEqual(points, [said(2, KNEE, [10, 20])])
        again = corrections.merge(points, [{"frame": 2, "joints": {KNEE: "ok"}}], INFO, frames)
        self.assertEqual(again, points)
        for bad in ({"guess": [-1, 2]}, {"guess": "x"}, {"guess": [1, 2], "other": 1}, {}):
            with self.assertRaises(ValueError):
                corrections.merge([], [{"frame": 2, "joints": {KNEE: bad}}], INFO, frames)


# A right leg with a knee 24 px off the middle of hip and ankle, to the left of the limb.
def bent(made, frames, hip=(146, 136), knee=(120, 172), ankle=(142, 208)):
    for t in frames:
        for name, (x, y) in zip((HIP, KNEE, ANKLE), (hip, knee, ankle)):
            made["frames"][t]["joints"][name].update(x=float(x), y=float(y))
    return made


def hidden_leg(frames, hip=(146, 136), ankle=(142, 208)):
    return [hint for f in frames for hint in
            (said(f, KNEE, "hidden"), at(f, *hip, joint=HIP), at(f, *ankle, joint=ANKLE))]


def knees(made, hints, frames, drawings=None):
    apply_hints(made, hints, still, drawings)
    found = [made["frames"][t]["joints"][KNEE] for t in frames]
    return np.array([joint.get("guess", [joint["x"], joint["y"]]) for joint in found])


class BendTests(unittest.TestCase):
    def test_a_hidden_knee_keeps_the_bend_the_drawings_around_it_show(self):
        knee = knees(bent(data(), range(24)), hidden_leg([8]), [8])[0]
        self.assertLess(np.abs(knee - [120, 172]).max(), 1.)

    def test_with_guessed_hips_the_pelvis_keeps_its_reading(self):
        made = bent(data(), range(24))
        apply_hints(made, [said(8, KNEE, "hidden"), said(8, HIP, [146, 136]), at(8, 142, 208, ANKLE),
                           said(8, "left_hip", [174, 136])], still)
        self.assertLess(abs(made["frames"][8]["joints"][KNEE]["guess"][0] - 120), 1.)
        pelvis = made["frames"][8]["joints"]["pelvis"]
        self.assertEqual((pelvis["guess"], pelvis["status"]), ([160., 136.], "tracked"))

    def test_over_a_long_stretch_the_bend_passes_from_one_end_to_the_other_without_a_jump(self):
        made = bent(data(120), range(0, 10))
        bent(made, range(110, 120), knee=(112, 172))
        found = knees(made, hidden_leg(range(10, 110)), range(10, 110))
        steps = np.hypot(*np.diff(np.r_[[[120, 172]], found, [[112, 172]]], axis=0).T)
        self.assertLess(steps.max(), 1.)
        self.assertLess(found[50][0], 122)         # bent all the way, in the middle too

    def test_a_held_drawing_gets_one_bend(self):
        made = bent(data(), range(0, 8))
        bent(made, range(16, 24), knee=(100, 172))
        found = knees(made, hidden_leg([8]), range(8, 16), [(0, 8), (8, 16), (16, 24)])
        self.assertEqual(len({tuple(point) for point in found}), 1)
        self.assertLess(abs(found[0][0] - 110), 3)

    def test_the_bend_turns_with_the_limb(self):
        knee = knees(bent(data(), range(24)), hidden_leg([8], ankle=(218, 136)), [8])[0]
        shown = np.hypot(26, 36)
        for end in ((146, 136), (218, 136)):
            self.assertLess(abs(np.linalg.norm(knee - end) - shown), .15 * shown, knee)

    def test_a_misread_drawing_gives_no_bend(self):
        made = bent(data(), range(24))
        made["frames"][7]["joints"][ANKLE].update(x=310., y=230.)
        knee = knees(made, hidden_leg([8]), [8])[0]
        self.assertLess(np.abs(knee - [120, 172]).max(), 1.)

    def test_without_a_drawing_to_take_the_bend_from_it_is_the_middle(self):
        for why in ("another shot", "never read"):
            made = bent(data(), range(24))
            for index, frame in enumerate(made["frames"]):
                if index == 8:
                    continue
                if why == "another shot":
                    frame["section"] = 1
                else:
                    frame["joints"][KNEE]["status"] = "missing"
            self.assertEqual(knees(made, hidden_leg([8]), [8])[0].tolist(), [144., 172.], why)


class NoInfluenceTests(unittest.TestCase):
    """A guess changes only the joint it was said for, on its frame."""

    def alike(self, frames, joint, point, mode, change=None):
        found = []
        for answer in ("hidden", point):
            made = data()
            if change:
                change(made)
            found.append(served([said(f, joint, answer) for f in frames], mode, made))
        hidden, guessed = found
        below = {joint}
        for start, end in hidden["bones"]:
            if mode == "fixed" and start in below:
                below.add(end)
        for t in range(24):
            if mode == "fixed" and t in frames:
                self.follows(places(hidden, t), places(guessed, t), hidden, below - {joint}, t)
            for name, where in places(hidden, t).items():
                if not (t in frames and name in below):
                    self.assertEqual(places(guessed, t)[name], where, (mode, t, name))
        self.assertEqual(hidden.get("referenceLengths"), guessed.get("referenceLengths"), mode)
        first, second = document(hidden), document(guessed)
        self.assertEqual([j["rest"] for j in first["joints"]], [j["rest"] for j in second["joints"]], mode)
        return guessed

    def follows(self, before, after, motion, names, t):
        """Each joint below a guess keeps its bone, and either went along with
        its parent or turned it towards where it was read."""
        parents = {end: start for start, end in motion["bones"]}
        for name in names:
            old = np.subtract(before[name], before[parents[name]])
            new = np.subtract(after[name], after[parents[name]])
            self.assertAlmostEqual(np.linalg.norm(new), np.linalg.norm(old), delta=2e-3, msg=(t, name))
            towards = np.subtract(STAND[name], after[parents[name]])
            cosine = towards @ new / np.linalg.norm(towards) / np.linalg.norm(new)
            self.assertTrue(np.allclose(new, old, atol=2e-3) or cosine > .999, (t, name, old, new))

    def test_on_other_joints_and_frames(self):
        for mode in ("fixed", "foreshortened"):
            self.alike(range(4, 20), KNEE, [60, 172], mode)
            self.alike(range(4, 14), "right_hip", [100, 100], mode)

    def test_of_a_joint_the_clip_never_read(self):
        def unread(made):
            for frame in made["frames"]:
                frame["joints"]["left_hind_paw"].update(status="missing", x=0., y=0.)
        for mode in ("fixed", "foreshortened"):
            motion = self.alike(range(4, 20), "left_hind_paw", [180, 208], mode, unread)
            if mode == "foreshortened":
                self.assertEqual(places(motion, 8)["left_hind_paw"], (180., 208.), mode)
            self.assertNotIn((180., 208.), [places(motion, 2)[n] for n in ("left_hind_paw", "right_hind_paw")])

    def test_on_the_moho_rig(self):
        for mode in ("fixed", "foreshortened", None):
            made = data()
            apply_hints(made, [said(f, KNEE, [60, 172]) for f in range(4, 20)], still)
            motion = served_motion(made, 3)
            if mode:
                motion = fixed_rig(motion, 3, raw=made, mode=mode)
            with tempfile.TemporaryDirectory() as folder:      # it verifies what it wrote
                write_motion_project(motion, Path(folder) / "a.moho", fixed=bool(mode))


def with_head(made):
    for frame in made["frames"]:
        frame["headMarks"] = {"ears": [160., 45.]}
    return made


MODES = ("fixed", "foreshortened", None)


def made_in(hints, mode, change=with_head):
    """As the server builds it for that mode."""
    made = change(data()) if change else data()
    apply_hints(made, hints, still)
    motion = served_motion(made, 3)
    return fixed_rig(motion, 3, raw=made, mode=mode) if mode else motion


def moho(motion, mode):
    with tempfile.TemporaryDirectory() as folder:          # it verifies what it wrote
        write_motion_project(motion, Path(folder) / "a.moho", fixed=bool(mode))
        with ZipFile(Path(folder) / "a.moho") as archive:
            return json.loads(archive.read(PROJECT_ENTRY))


def proportions(project):
    """{bone: (length, rest position)}: what the setup of a Moho rig holds."""
    bones = next(layer for layer in project["layers"] if "skeleton" in layer)["skeleton"]["bones"]
    return {bone["name"]: (round(bone["length"], 5), {k: round(v, 5) for k, v in bone["anim_pos"]["val"][0].items()})
            for bone in bones}


def bone_lengths(motion, frame):
    joints = places(motion, frame)
    return {end: float(np.hypot(*np.subtract(joints[end], joints[start]))) for start, end in motion["bones"]}


def guessed_legs(frames):
    """Guesses that, taken as readings, would change the size of the character."""
    return [said(f, joint, point) for f in frames for joint, point in
            (("left_hip", [250, 40]), ("right_hip", [230, 40]), (KNEE, [232, 41]), (ANKLE, [233, 42]))]


class MohoTests(unittest.TestCase):
    def test_with_a_head_point_every_answer_exports_in_every_mode(self):
        answers = {"guess": [said(8, KNEE, [110, 170])],
                   "hidden middle": [at(8, 146, 136, HIP), at(8, 142, 208, ANKLE), said(8, KNEE, "hidden")],
                   "hidden face": [said(8, "nose", "hidden")],
                   "guessed face": [said(8, "nose", [175, 52])]}
        for mode in MODES:
            for why, hints in answers.items():
                with self.subTest(mode=mode, answer=why):
                    motion = made_in(hints, mode)
                    self.assertIn("headOffset", motion["frames"][0])
                    moho(motion, mode)

    def test_guesses_set_no_proportion_and_no_unit(self):
        frames = range(2, 22)
        hidden = [said(f, joint, "hidden") for f in frames for joint in ("left_hip", "right_hip", KNEE, ANKLE)]
        for mode in MODES:
            for change in (None, with_head):
                with self.subTest(mode=mode, head=bool(change)):
                    first = proportions(moho(made_in(hidden, mode, change), mode))
                    second = proportions(moho(made_in(guessed_legs(frames), mode, change), mode))
                    self.assertEqual(first, second)

    def test_unplaced_touches_only_what_was_placed(self):
        motion = made_in([said(8, KNEE, [110, 170]), said(8, "nose", [175, 52])], "foreshortened")
        frames = [{**f, "joints": {**f["joints"], "extra": {"x": 1., "y": 2., "status": "tracked"}},
                   "lengthFactors": {**f["lengthFactors"], "extra": 2.}, "facing": None}
                  for f in motion["frames"]]
        back = guess.unplaced({**motion, "frames": frames})["frames"][8]
        self.assertIn("extra", back["joints"])
        self.assertEqual(back["lengthFactors"]["extra"], 2.)
        self.assertIn("facing", back)
        self.assertNotEqual(places({"frames": [back]}, 0)[KNEE], (110., 170.))


class FixedBoneTests(unittest.TestCase):
    def test_a_guess_turns_the_bone_and_stretches_nothing(self):
        for joint, point in ((KNEE, [60, 172]), ("right_hip", [100, 100]), ("nose", [200, 70]),
                             ("neck", [190, 80])):
            with self.subTest(joint=joint):
                hidden = made_in([said(8, joint, "hidden")], "fixed")
                guessed = made_in([said(8, joint, point)], "fixed")
                first, second = bone_lengths(hidden, 8), bone_lengths(guessed, 8)
                for name in first:
                    self.assertAlmostEqual(second[name], first[name], delta=2e-3, msg=name)     # places() rounds
                start = next(a for a, b in guessed["bones"] if b == joint)
                joints = places(guessed, 8)
                towards, made = np.subtract(point, joints[start]), np.subtract(joints[joint], joints[start])
                self.assertGreater(towards @ made / np.linalg.norm(towards) / np.linalg.norm(made), .999)
                self.assertEqual(guessed["frames"][8]["joints"][joint]["status"], "missing")

    def test_a_read_ankle_below_a_guessed_knee_is_aimed_at(self):
        motion = made_in([said(8, KNEE, [110, 170])], "fixed", None)
        joints = places(motion, 8)
        towards = np.subtract(STAND[ANKLE], joints[KNEE])
        made = np.subtract(joints[ANKLE], joints[KNEE])
        self.assertGreater(towards @ made / np.linalg.norm(towards) / np.linalg.norm(made), .999)


class OldJobTests(unittest.TestCase):
    """A job corrected by the version before holds "review_between" in rig.json."""

    def old(self, source="review_between"):
        made = data()
        for index, x in ((8, 120.), (9, 124.)):
            frame = made["frames"][index]
            frame["joints"][KNEE] = {"x": x, "y": 172., "status": "inferred", "source": source}
            frame["joints"]["neck"] = {"x": 168., "y": 70., "status": "inferred", "source": source}
            frame["reviewed"] = [KNEE]          # the neck is a path nobody answered
        return made

    def motion(self, made, mode):
        motion = served_motion(made, 3)
        return fixed_rig(motion, 3, raw=made, mode=mode) if mode else motion

    def test_it_moves_nothing_and_only_the_answered_joint_is_dashed(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                # today's path is treated as the version before treated its "review_between"
                first, second = (self.motion(self.old(source), mode) for source in ("review_between", "review_path"))
                for t in range(24):
                    self.assertEqual(places(first, t), places(second, t), t)
                    self.assertEqual(first["frames"][t].get("lengthFactors"), second["frames"][t].get("lengthFactors"))
                self.assertIn(KNEE, first["frames"][8][guess.FIELD])
                self.assertNotIn("neck", first["frames"][8].get(guess.FIELD, ()))
                self.assertNotEqual(document(first)["states"]["knee_R"][8], "measured")

    def test_ok_on_it_adds_no_evidence(self):
        found = corrections.merge([], [{"frame": 8, "joints": {"right_knee": "ok", "neck": "ok"}}], INFO,
                                  self.old()["frames"])
        found = {entry["joint"]: entry for entry in found}
        self.assertEqual(corrections.placed(list(found.values())), [])


LEG = range(8, 16)


def kicked(made):
    """The ankle swings out while the knee is not read."""
    for t in LEG:
        made["frames"][t]["joints"][ANKLE].update(x=120., y=204.)
        made["frames"][t]["joints"][KNEE].update(status="missing", x=0., y=0.)
    return made


class ReadEndTests(unittest.TestCase):
    """An elbow or knee a reviewer answered as unseen does not move the wrist or
    ankle they left standing."""

    def test_nobody_looked_so_the_lower_bone_stays_bridged(self):
        """On frames no reviewer answered, the wrist or ankle reading is itself
        often wrong: aiming at it measured better and did not look better."""
        made = kicked(data())
        clean = served_motion(made, 3)
        motion = fixed_rig(clean, 3, raw=made, mode="foreshortened")
        with mock.patch.object(fixed_bones, "LIMB_ENDS", ()):
            before = fixed_rig(clean, 3, raw=made, mode="foreshortened")
        for t in range(24):
            self.assertEqual(places(motion, t), places(before, t), t)
        self.assertNotAlmostEqual(places(motion, 11)[ANKLE][0], places(clean, 11)[ANKLE][0], delta=2)

    def both_ends_stand(self, motion, read, t, why):
        joints = places(motion, t)
        for name in (HIP, ANKLE):
            self.assertLess(np.linalg.norm(np.subtract(joints[name], places(read, t)[name])), 2., (why, t, name))
        factors = motion["frames"][t]["lengthFactors"]
        for start, end in ((HIP, KNEE), (KNEE, ANKLE)):
            length = motion["referenceLengths"][end] * motion["frames"][t]["scale"]
            self.assertAlmostEqual(bone_lengths(motion, t)[end] / length, factors[end], delta=.2, msg=(why, t, end))

    def made_and_read(self, hints, change=kicked):
        made = change(data())
        apply_hints(made, hints, still)
        clean = served_motion(made, 3)
        return fixed_rig(clean, 3, raw=made, mode="foreshortened"), clean

    def test_both_ends_are_fixed_first_then_the_middle(self):
        for why, hints in {"hidden": [said(t, KNEE, "hidden") for t in LEG],
                           "guess": [said(t, KNEE, [110, 164]) for t in LEG]}.items():
            motion, read = self.made_and_read(hints, swung)
            for t in LEG:
                self.both_ends_stand(motion, read, t, why)
                if why == "guess":
                    self.assertEqual(places(motion, t)[KNEE], (110., 164.))

    def test_no_answered_frame_is_left_bridged_between_two_answers(self):
        for every in (2, 3):
            motion, read = self.made_and_read([said(t, KNEE, "hidden") for t in range(LEG[0], LEG[-1] + 1, every)])
            for t in range(LEG[0], LEG[0] + (len(LEG) - 1) // every * every + 1):
                self.both_ends_stand(motion, read, t, every)

    def test_a_hidden_middle_takes_the_bend_between_the_two_fixed_ends(self):
        def bent(made):
            for frame in made["frames"]:
                frame["joints"][KNEE]["x"] = 126.
            return made
        motion, _read = self.made_and_read([said(t, KNEE, "hidden") for t in LEG], bent)
        for t in LEG:
            self.assertLess(np.linalg.norm(np.subtract(places(motion, t)[KNEE], (126., 172.))), 3., t)

    def test_the_end_gives_way_only_by_what_is_beyond_both_bones(self):
        def far(made):
            made = kicked(made)
            for t in LEG:
                made["frames"][t]["joints"][ANKLE].update(x=20., y=215.)
            return made
        motion, read = self.made_and_read([said(t, KNEE, "hidden") for t in LEG], far)
        for t in LEG:
            joints, factors = places(motion, t), motion["frames"][t]["lengthFactors"]
            reach = sum(motion["referenceLengths"][end] for end in (KNEE, ANKLE)) \
                * motion["frames"][t]["scale"] * (1 + foreshortening.TOLERANCE)
            towards = np.subtract(places(read, t)[ANKLE], joints[HIP])
            self.assertGreater(np.linalg.norm(towards), reach, "the reading must be out of reach")
            expected = joints[HIP] + towards * reach / np.linalg.norm(towards)
            self.assertLess(np.linalg.norm(np.subtract(joints[ANKLE], expected)), 1., t)
            for end in (KNEE, ANKLE):
                self.assertLessEqual(factors[end], 1 + foreshortening.TOLERANCE + 1e-6, (t, end))

    def test_an_end_a_reviewer_placed_is_shown_there_however_far(self):
        hints = [hint for t in LEG for hint in (said(t, KNEE, "hidden"), at(t, 20, 215, ANKLE))]
        motion, _read = self.made_and_read(hints)
        for t in LEG:
            self.assertLess(np.linalg.norm(np.subtract(places(motion, t)[ANKLE], (20., 215.))), 1., t)

    def walking(self, unread):
        def change(made):
            for t in LEG:
                made["frames"][t]["joints"][KNEE].update(status="missing", x=0., y=0.)
                made["frames"][t]["joints"][ANKLE].update(x=100. + 5 * (t - LEG[0]), y=196.)
            for t in unread:
                made["frames"][t]["joints"][ANKLE].update(status="missing", x=0., y=0.)
            return made
        return self.made_and_read([said(t, KNEE, "hidden") for t in LEG], change)[0]

    def test_an_end_unread_for_a_moment_is_carried_between_the_read_ones(self):
        motion = self.walking((11, 12))
        before, after = (np.array(places(motion, t)[ANKLE]) for t in (10, 13))
        for t, share in ((11, 1 / 3), (12, 2 / 3)):
            expected = before + (after - before) * share
            self.assertLess(np.linalg.norm(np.subtract(places(motion, t)[ANKLE], expected)), 1., t)

    def test_a_long_or_open_gap_in_the_end_stays_as_it_was(self):
        for unread in ((10, 11, 12, 13), (14, 15), (8, 9)):
            motion = self.walking(unread)
            with mock.patch.object(readings, "BRIDGE_SECONDS", 0.), \
                    mock.patch.object(fixed_bones, "carried_ends", lambda ends, stands, *rest: (ends, stands)):
                before = self.walking(unread)
            for t in unread:
                self.assertEqual(places(motion, t), places(before, t), (unread, t))


def swung(made):
    """The ankle is out of the bridged knee's reach, not of the hip's."""
    for t in LEG:
        made["frames"][t]["joints"][ANKLE].update(x=96., y=192.)
        made["frames"][t]["joints"][KNEE].update(status="missing", x=0., y=0.)
    return made


class BvhTests(unittest.TestCase):
    def test_a_guess_sets_no_bone_length(self):
        frames = range(2, 22)
        hints = [said(f, joint, point) for f in frames for joint, point in
                 ((KNEE, [232, 41]), (ANKLE, [233, 42]), ("right_hip", [230, 40]))]
        for mode in MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                doc = build.document([("P1", "P1", made_in(hints, mode))], None)
                person = doc["characters"][0]
                # convert reads the file back and compares it with the document
                made = Path(service.convert(doc, "bvh", Path(folder) / "a.bvh"))
                if made.suffix == ".zip":         # with the list of guesses beside the motion
                    with ZipFile(made) as archive:
                        text = archive.read("P1.bvh").decode()
                else:
                    text = made.read_text(encoding="utf-8")
                offsets = [np.array(line.split()[1:3], float) for line in text.splitlines()
                           if line.strip().startswith("OFFSET")]
                for start, end in (("hip_R", "knee_R"), ("knee_R", "ankle_R")):
                    seen = np.median([np.linalg.norm(np.subtract(person["positions"][end][t],
                                                                 person["positions"][start][t])) for t in (0, 1, 22, 23)])
                    self.assertTrue(any(abs(np.linalg.norm(o) - bvh.UNITS * seen) < .02 * bvh.UNITS * seen
                                        for o in offsets), (end, seen, offsets))
                self.assertLess(max(np.linalg.norm(o) for o in offsets), 1.5 * bvh.UNITS)


class ExportTests(unittest.TestCase):
    def test_every_format_takes_a_guess_in_every_mode(self):
        hints = [said(f, joint, point) for f in range(2, 22) for joint, point in
                 ((KNEE, [232, 41]), (ANKLE, [233, 42]), ("right_hip", [230, 40]), ("nose", [200, 60]))]
        for mode in MODES:
            doc = build.document([("P1", "P1", made_in(hints, mode))], None)
            for key, adapter in registry().items():
                with self.subTest(mode=mode, format=key), tempfile.TemporaryDirectory() as folder:
                    service.convert(doc, key, Path(folder) / f"a{adapter.FORMAT['extension']}", camera=False)


class HeadTests(unittest.TestCase):
    def test_a_hidden_face_has_no_measured_head(self):
        doc = document(served([said(8, "nose", "hidden")], made=with_head(data())))
        self.assertNotEqual(doc["states"]["head"][8], "measured")
        self.assertEqual((doc["headState"][8], doc["headState"][2]), ("inferred", "measured"))

    def test_the_head_circle_goes_towards_a_guessed_face(self):
        plain = served([], made=with_head(data()))["frames"][8]["headOffset"]
        offset = served([said(8, "nose", [200, 70])], made=with_head(data()))["frames"][8]["headOffset"]
        self.assertGreater(offset[0], 0)
        self.assertLess(abs(offset[1]), 1.)
        self.assertAlmostEqual(np.hypot(*offset), np.hypot(*plain), delta=.1)


if __name__ == "__main__":
    unittest.main()

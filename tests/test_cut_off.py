"""A person cut off by the picture edge gets a figure, marked as a guess."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from clip2rig.interchange import build, place
from clip2rig.pipeline import write_motion_project
from clip2rig.motion import cut_off, foreshortening, guess, readings
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.fixed_bones import fixed_rig, place_rebuilt

WIDTH, HEIGHT, FPS = 640, 360, 24
BODY = {"nose": (0, -130), "left_shoulder": (-30, -90), "right_shoulder": (30, -90), "left_elbow": (-45, -50),
        "right_elbow": (45, -50), "left_front_paw": (-50, -10), "right_front_paw": (50, -10),
        "left_hip": (-18, 0), "right_hip": (18, 0), "left_knee": (-22, 50), "right_knee": (22, 50),
        "left_hind_paw": (-24, 100), "right_hind_paw": (24, 100), "neck": (0, -90), "pelvis": (0, 0)}
BONES = [["pelvis", "neck"], ["neck", "nose"], ["neck", "right_shoulder"], ["neck", "left_shoulder"],
         ["right_shoulder", "right_elbow"], ["left_shoulder", "left_elbow"], ["right_elbow", "right_front_paw"],
         ["left_elbow", "left_front_paw"], ["pelvis", "right_hip"], ["pelvis", "left_hip"],
         ["right_hip", "right_knee"], ["left_hip", "left_knee"], ["right_knee", "right_hind_paw"],
         ["left_knee", "left_hind_paw"]]
CUT = range(20, 40)
LEGS = ("left_knee", "right_knee", "left_hind_paw", "right_hind_paw")


def rig(seen=LEGS, frames=60, refused=(), cut=CUT):
    """A standing person who walks up out of the picture during CUT: only the
    joints of seen stay in it. Frames of refused hold no reading at all."""
    made = []
    for t in range(frames):
        x, y = 200 + 2 * t, 200
        if t in cut:
            y = -20
        joints = {}
        for name, (dx, dy) in BODY.items():
            point = (x + dx, y + dy)
            inside = 0 <= point[1] < HEIGHT
            status = "tracked" if (name in seen or t not in cut) else "tracked" if not inside else "missing"
            if t in refused:
                status = "missing"
            joints[name] = {"x": float(point[0]), "y": float(point[1]), "status": status}
        made.append({"frame": t, "joints": joints})
    return {"method": "RTMPose test", "fps": FPS, "width": WIDTH, "height": HEIGHT, "bones": BONES,
            "cuts": [], "frames": made}


def unread_torso(data, frames):
    """data with neither neck nor pelvis read on frames."""
    for t in frames:
        for name in ("neck", "pelvis"):
            data["frames"][t]["joints"][name]["status"] = "missing"
    return data


def cut_at_the_bottom(seen):
    """A person who sinks below the bottom edge during CUT with the shoulders
    unread: the neck stays in view, seen are the other joints read there."""
    data = rig(cut=())
    for t in CUT:
        for name, joint in data["frames"][t]["joints"].items():
            joint["y"] += 165
            joint["status"] = "tracked" if name in (*seen, "neck", "pelvis") else "missing"
    return data


def cut_at_the_side(side, seen):
    """A person whose torso is past the left (-1) or right (1) edge during CUT;
    the legs and seen are read in the picture."""
    data = rig(cut=())
    for t in CUT:
        x = -20.0 if side < 0 else WIDTH + 20.0
        for name, joint in data["frames"][t]["joints"].items():
            joint["x"] = x + BODY[name][0]
            if name in (*LEGS, *seen):
                joint["x"] = (30.0 if side < 0 else WIDTH - 30.0) + BODY[name][0] / 4
            elif name in ("left_shoulder", "right_shoulder"):
                joint["status"] = "missing"
            elif 0 <= joint["x"] < WIDTH:
                joint["status"] = "missing"
    return data


def marked_frames(gap_tracked, frames=45):
    """One bone: guessed, then read for a moment, then no pose on 16..30, of
    which gap_tracked are rebuilt."""
    made = []
    for t in range(frames):
        status = "missing" if t < 10 or 16 <= t < 31 else "tracked"
        joints = {name: {"x": 0., "y": y, "status": status} for name, y in (("pelvis", 1.), ("neck", 0.))}
        frame = {"available": not 16 <= t < 31, "joints": joints}
        if t in gap_tracked:
            frame = {"available": True, cut_off.FIELD: gap_tracked[t],
                     "joints": {name: {**joint, "status": "tracked"} for name, joint in joints.items()}}
        made.append(frame)
    return {"fps": FPS, "bones": [["pelvis", "neck"]], "cuts": [], "frames": made}


def without_rebuild(data):
    with mock.patch.object(cut_off, "rebuild", lambda served, *_: served):
        return cleanup_human(data)


def rebuilt(served):
    return [t for t, frame in enumerate(served["frames"]) if frame.get(cut_off.FIELD)]


def drawn(data):
    """The frames a figure is shown on, as the web and the exports ask."""
    served = cleanup_human(data)
    present = [f["available"] for f in served["frames"]]
    hidden = [t for t, f in enumerate(served["frames"]) if f.get(place.ABSENT)]
    return set(np.flatnonzero(place.visible(served, {"present": present, place.ABSENT: hidden})).tolist())


def moved(data, t, dx):
    for joint in data["frames"][t]["joints"].values():
        joint["x"] += dx
    return data


class HeldPose(unittest.TestCase):
    """A pose is held only where the person is hidden between two figures."""

    def test_an_absence_inside_an_appearance_is_held(self):
        self.assertEqual(drawn(rig(cut=(), refused=range(20, 26))), set(range(60)))

    def test_nothing_is_held_before_the_first_figure(self):
        self.assertEqual(drawn(rig(cut=(), refused=range(6))), set(range(6, 60)))

    def test_nothing_is_held_after_the_last_figure(self):
        self.assertEqual(drawn(rig(cut=(), refused=range(54, 60))), set(range(54)))

    def test_a_pose_is_not_held_from_the_other_side_of_a_cut(self):
        data = {**rig(cut=(), refused=range(30, 36)), "cuts": [30]}
        self.assertEqual(drawn(data), set(range(60)) - set(range(30, 36)))

    def test_a_figure_rebuilt_at_the_start_of_a_shot_is_drawn(self):
        self.assertEqual(drawn(rig(cut=range(20))), set(range(60)))

    def test_a_person_out_of_view_is_not_held(self):
        data = rig(cut=(), refused=range(20, 26))
        for t in range(20, 26):
            data["frames"][t]["subjectPresence"] = "out_of_view"
        self.assertEqual(drawn(data), set(range(60)) - set(range(20, 26)))


class JobMoho(unittest.TestCase):
    """The .moho of one job, or of one member of a scene, shows a figure on the
    frames the web and the scene exports show it."""

    def shown(self, path, count):
        with zipfile.ZipFile(path) as archive:
            project = json.loads(archive.read("Project.mohoproj"))
        layer = next(x for x in project["layers"] if x["type"] == "BoneLayer")
        keys = layer["layer_effects"]["visibility"]
        # Key 0 is the setup frame; video frame t is key t + 1.
        return [[v for when, v in zip(keys["when"], keys["val"]) if when <= t + 1][-1] for t in range(count)]

    def test_hidden_frames_are_hidden_and_rebuilt_ones_shown(self):
        data = rig(frames=80, refused=range(30, 55))
        clean = cleanup_human(data)
        for t, key in [(60, place.HELD), (61, place.HELD), (70, place.ABSENT)]:
            clean["frames"][t] = {**clean["frames"][t], "available": False, key: True}
        with tempfile.TemporaryDirectory() as folder:
            for served, fixed, vector in ((clean, False, True), (fixed_rig(clean, raw=data), True, True),
                                          (fixed_rig(clean, raw=data), True, False)):
                with self.subTest(fixed=fixed, vector=vector):
                    expected = place.visible(served, build.character(served, "P1")).tolist()
                    self.assertTrue(rebuilt(served) and all(expected[t] for t in rebuilt(served)))
                    self.assertFalse(any(expected[t] for t in (45, 60, 61, 70)))
                    path = write_motion_project(served, Path(folder) / "a.moho", fixed=fixed, vector=vector)
                    self.assertEqual(self.shown(path, len(expected)), expected)


class Unconfirmed(unittest.TestCase):
    """Frames whose identity was not confirmed have section None. They do not
    make a short absence a shot of its own."""

    def gap(self, after=0, cuts=()):
        data = rig(cut=(), refused=range(30, 36))
        for t, frame in enumerate(data["frames"]):
            frame["section"] = None if 30 <= t < 36 else after if t >= 36 else 0
        data["cuts"] = list(cuts)
        return drawn(data) & set(range(30, 36))

    def test_the_pose_is_held_between_two_frames_of_one_section(self):
        self.assertEqual(self.gap(), set(range(30, 36)))

    def test_no_pose_is_held_from_one_section_to_another(self):
        self.assertEqual(self.gap(after=1), set())

    def test_no_pose_is_held_across_a_cut_inside_the_absence(self):
        self.assertEqual(self.gap(cuts=[33]), set())


class Jump(unittest.TestCase):
    """Of two frames a jump apart, the one with less to support it goes."""

    def test_a_bad_frame_before_a_good_stretch_does_not_take_the_good_one(self):
        data = moved(rig(cut=(), refused=[28]), 29, 400)
        frames = cleanup_human(data)["frames"]
        for t in (29, 30):
            self.assertAlmostEqual(frames[t]["joints"]["pelvis"]["x"], 200 + 2 * t, delta=8)

    def test_a_bad_frame_after_a_good_stretch_is_the_one_dropped(self):
        data = moved(rig(cut=(), refused=[32]), 31, 400)
        frames = cleanup_human(data)["frames"]
        for t in (30, 31):
            self.assertAlmostEqual(frames[t]["joints"]["pelvis"]["x"], 200 + 2 * t, delta=8)


def invented_above(data, names=("nose", "left_elbow", "left_front_paw")):
    """data whose reader puts names in the picture while the torso is past the edge."""
    for t in CUT:
        for k, name in enumerate(names):
            data["frames"][t]["joints"][name].update(x=260. + 10 * k, y=20., status="tracked")
    return data


class UnseenTorso(unittest.TestCase):
    """Where the picture shows no top of the torso, nothing hung on it is declared measured."""
    ABOVE = ("head", "elbow_L", "wrist_L")

    def made(self, data, mode=None):
        served = cleanup_human(data)
        if mode:
            served = fixed_rig(served, raw=data, mode=mode)
        return served, build.character(guess.mark(served), "P1")

    def test_head_and_arms_read_without_a_torso_are_declared_guesses(self):
        for mode in (None, "fixed", "foreshortened"):
            served, made = self.made(invented_above(rig()), mode)
            self.assertIn(30, made["rebuilt"])
            for name in self.ABOVE:
                self.assertEqual(made["states"][name][30], "inferred", (mode, name))
                self.assertTrue(made["drawAsGuess"][name][30], (mode, name))
            self.assertEqual(made["states"]["knee_L"][30], "measured")
            self.assertEqual(made["states"]["ankle_L"][30], "measured")

    def test_the_declaration_moves_no_joint(self):
        data = invented_above(rig())
        joint = cleanup_human(data)["frames"][30]["joints"]["left_elbow"]
        self.assertEqual((joint["x"], joint["y"], joint["status"]), (270., 20., "tracked"))

    def test_one_shoulder_read_is_no_torso_top_without_the_neck(self):
        _, made = self.made(invented_above(rig(), ("nose", "left_shoulder", "left_elbow")))
        self.assertEqual(made["states"]["shoulder_L"][30], "inferred")
        self.assertEqual(made["states"]["head"][30], "inferred")

    def test_a_neck_above_the_bottom_edge_leaves_the_arms_measured(self):
        arms = ("left_elbow", "right_elbow", "left_front_paw", "right_front_paw")
        _, made = self.made(cut_at_the_bottom(arms))
        self.assertIn(30, made["rebuilt"])
        for name in ("elbow_L", "wrist_L", "elbow_R", "wrist_R"):
            self.assertEqual(made["states"][name][30], "measured", name)

    def test_a_face_above_the_bottom_edge_stays_measured(self):
        _, made = self.made(cut_at_the_bottom(("nose", "left_elbow", "right_elbow", "left_front_paw")))
        self.assertEqual(made["states"]["head"][30], "measured")

    def test_a_body_leaving_through_a_side_keeps_what_is_in_view(self):
        for side in (-1, 1):
            data = cut_at_the_side(side, ("nose", "left_elbow", "left_front_paw"))
            _, made = self.made(data)
            self.assertIn(30, made["rebuilt"], side)
            for name in self.ABOVE:
                self.assertEqual(made["states"][name][30], "measured", (side, name))

    def test_a_neck_past_a_corner_is_a_side_cut(self):
        data = invented_above(rig())
        for t in CUT:
            data["frames"][t]["joints"]["neck"]["x"] = -40.0
        _, made = self.made(data)
        self.assertEqual(made["states"]["head"][30], "measured")

    def test_the_top_of_the_picture_is_below_a_black_bar(self):
        data = {**rig(), "picture": [0, 30, WIDTH, HEIGHT]}
        for t in CUT:
            data["frames"][t]["joints"]["neck"]["y"] = 10.0
            for name in ("nose", "left_elbow", "left_front_paw"):
                data["frames"][t]["joints"][name].update(y=60.0, status="tracked")
        _, made = self.made(data)
        self.assertEqual(made["states"]["head"][30], "inferred")

    def test_a_reviewed_joint_keeps_its_word(self):
        data = invented_above(rig())
        served = cleanup_human(data)
        frames = [{**f, "reviewed": ["left_elbow"]} if t == 30 else f for t, f in enumerate(served["frames"])]
        made = build.character(guess.mark({**served, "frames": frames}), "P1")
        self.assertEqual(made["states"]["elbow_L"][30], "measured")
        self.assertEqual(made["states"]["wrist_L"][30], "inferred")

    def test_a_torso_in_the_picture_keeps_what_it_read(self):
        _, made = self.made(rig())
        for name in self.ABOVE:
            self.assertEqual(made["states"][name][10], "measured")


class CutOff(unittest.TestCase):
    def test_a_person_with_legs_in_the_picture_gets_a_figure(self):
        data = rig()
        self.assertFalse(without_rebuild(data)["frames"][30]["available"])
        frame = cleanup_human(data)["frames"][30]
        self.assertTrue(frame["available"])
        self.assertEqual(frame["joints"]["neck"]["status"], "missing")
        self.assertEqual(frame["joints"]["left_knee"]["status"], "tracked")
        self.assertNotIn("torsoOutside", frame)
        self.assertLess(abs(frame["joints"]["neck"]["x"] - (200 + 60)), 20)

    def test_the_document_says_which_frames_were_rebuilt(self):
        data = rig()
        served = guess.mark(cleanup_human(data))
        made = build.character(served, "P1")
        self.assertEqual(made["rebuilt"], rebuilt(served))
        self.assertIn(30, made["rebuilt"])
        self.assertNotIn("rebuilt", build.character(guess.mark(without_rebuild(data)), "P1"))

    def test_a_joint_that_was_read_is_never_moved(self):
        data = rig()
        served = cleanup_human(data)
        for t in CUT:
            for name in LEGS:
                read, shown = data["frames"][t]["joints"][name], served["frames"][t]["joints"][name]
                if read["y"] < HEIGHT and read["y"] >= 0:
                    self.assertEqual((shown["x"], shown["y"]), (read["x"], read["y"]), (t, name))

    def test_other_frames_are_the_same_with_and_without_the_rebuild(self):
        data = rig()
        base, served = without_rebuild(data), cleanup_human(data)
        for mode in ("stretch", "fixed", "foreshortened"):
            first, second = base, served
            if mode != "stretch":
                first, second = fixed_rig(base, raw=data, mode=mode), fixed_rig(served, raw=data, mode=mode)
            for t, (a, b) in enumerate(zip(first["frames"], second["frames"])):
                if not served["frames"][t].get(cut_off.FIELD) and a["available"]:
                    self.assertEqual(a["joints"], b["joints"], (mode, t))

    def test_a_refused_reading_never_brings_a_figure_back(self):
        data = rig(refused=CUT)
        for frame in data["frames"][CUT.start:CUT.stop]:
            frame["subjectPresence"] = "tracked"
        served = cleanup_human(data)
        self.assertFalse(any(served["frames"][t].get(cut_off.FIELD) for t in range(60)))

    def test_a_rebuilt_frame_does_not_bridge_an_absence_into_a_held_pose(self):
        # Legs stay for half of the cut, nothing for the other half.
        data = rig(frames=60, refused=range(30, 40))
        base, served = fixed_rig(without_rebuild(data), raw=data), fixed_rig(cleanup_human(data), raw=data)
        self.assertTrue(any(f.get(cut_off.FIELD) for f in served["frames"]))
        for t, (old, new) in enumerate(zip(base["frames"], served["frames"])):
            if new["available"]:
                continue
            self.assertLessEqual(bool(new.get("drawn")), bool(old.get("drawn")), t)

    def test_marks_outside_the_rebuild_do_not_change(self):
        data = rig()
        base, served = fixed_rig(without_rebuild(data), raw=data), fixed_rig(cleanup_human(data), raw=data)
        for t, (old, new) in enumerate(zip(base["frames"], served["frames"])):
            if not new.get(cut_off.FIELD):
                self.assertEqual(old.get("drawAsGuess"), new.get("drawAsGuess"), t)
        # Both ends read: the bone stays solid on the rebuilt frame.
        self.assertNotIn("left_hind_paw", served["frames"][30]["drawAsGuess"])

    def test_a_torso_unread_in_the_picture_is_not_cut_off(self):
        data = rig(cut=())
        for t in CUT:
            for name in ("neck", "pelvis"):
                data["frames"][t]["joints"][name]["status"] = "missing"
        self.assertFalse(rebuilt(cleanup_human(data)))

    def test_a_torso_refused_in_the_picture_is_not_cut_off(self):
        # A lone jump of the torso while it stays in the picture is an outlier.
        data = rig(cut=())
        for name in ("neck", "pelvis"):
            data["frames"][30]["joints"][name]["y"] -= 150
        self.assertNotIn(30, rebuilt(cleanup_human(data)))

    def test_another_shot_says_nothing_about_where_the_torso_is(self):
        data = rig()
        for t in CUT:
            data["frames"][t]["joints"]["pelvis"]["status"] = "missing"
        self.assertTrue(rebuilt(cleanup_human(data)))
        self.assertFalse(rebuilt(cleanup_human({**data, "cuts": [CUT.start, CUT.stop]})))

    def test_a_short_gap_in_the_torso_follows_the_path_between_its_sides(self):
        data = rig(cut=range(20, 28))
        for t in range(20, 28):
            data["frames"][t]["joints"]["neck"]["x"] += 90
        neck = cleanup_human(data)["frames"][24]["joints"]["neck"]
        self.assertLess(abs(neck["y"] - (200 - 90)), 20)

    def test_over_a_long_gap_the_reading_outside_the_picture_counts(self):
        data = rig()
        first = cleanup_human(data)["frames"][30]["joints"]["neck"]["x"]
        for t in CUT:
            data["frames"][t]["joints"]["neck"]["x"] += 40
        self.assertGreater(cleanup_human(data)["frames"][30]["joints"]["neck"]["x"] - first, 10)

    def test_one_frame_alone_would_flash_and_is_not_shown(self):
        data = rig(refused=[t for t in CUT if t != 30])
        self.assertFalse(rebuilt(cleanup_human(data)))
        data = rig(refused=CUT[1:])
        self.assertEqual(rebuilt(cleanup_human(data)), [CUT.start])

    def test_a_held_pose_beside_a_rebuilt_frame_continues_from_it(self):
        data = rig(cut=range(20, 28), refused=range(20, 23))
        served = cleanup_human(data)
        self.assertEqual(rebuilt(served), list(range(23, 28)))
        for motion in (served, fixed_rig(served, raw=data)):
            held, next_one = (motion["frames"][t]["joints"]["neck"] for t in (22, 23))
            self.assertLess(abs(held["y"] - next_one["y"]), 60)

    def test_a_torso_refused_in_the_picture_outweighs_one_read_outside(self):
        # The neck stays outside; for one frame the pelvis jumps into view.
        data = rig()
        self.assertIn(30, rebuilt(cleanup_human(data)))
        data["frames"][30]["joints"]["pelvis"]["y"] = 100.
        self.assertNotIn(30, rebuilt(cleanup_human(data)))

    def test_a_lone_jump_past_the_edge_is_no_sign_of_a_cut(self):
        data = rig(cut=())
        data["frames"][30]["joints"]["neck"]["status"] = "missing"
        data["frames"][30]["joints"]["pelvis"]["y"] = HEIGHT + 100.
        self.assertFalse(rebuilt(cleanup_human(data)))

    def test_a_torso_thrown_far_out_is_no_sign_of_a_cut(self):
        data = rig(cut=())
        for t in range(28, 34):
            data["frames"][t]["joints"]["neck"]["y"] = -float(HEIGHT)
            data["frames"][t]["joints"]["pelvis"]["status"] = "missing"
        self.assertFalse(rebuilt(cleanup_human(data)))

    def test_a_torso_read_past_the_edge_is_not_guessed_inside_it(self):
        data = rig()
        for t in CUT:
            for name in LEGS:
                data["frames"][t]["joints"][name]["y"] += 250
        frame = cleanup_human(data)["frames"][30]
        self.assertTrue(frame[cut_off.FIELD])
        for name in ("neck", "pelvis"):
            self.assertLess(frame["joints"][name]["y"], 0, name)

    def test_a_torso_the_clean_up_saw_and_dropped_is_no_hole(self):
        # For one frame the hips come just into view, the neck staying just
        # above: the clean-up drops it as a lone torso, so it is still cut off.
        data = rig()
        for joint in data["frames"][30]["joints"].values():
            joint["y"] += 30
            joint["status"] = "tracked"
        made = rebuilt(cleanup_human(data))
        self.assertLessEqual({29, 30, 31}, set(made))

    def test_a_torso_dropped_as_a_tracking_jump_is_not_rebuilt(self):
        data = rig()
        pose = readings.read_pose(data)
        jumped = np.zeros(60, bool)
        jumped[30] = True
        with mock.patch.object(cut_off, "rebuild", lambda *args: args):
            served, data, pose, measured, seen, _, breaks, midpoints = cleanup_human(data)
        made = rebuilt(cut_off.rebuild(served, data, pose, measured, seen, jumped, breaks, midpoints))
        self.assertNotIn(30, made)
        self.assertIn(29, made)

    def test_a_torso_unread_between_two_cut_off_frames_is_bridged(self):
        data = unread_torso(rig(), range(28, 31))
        frame = cleanup_human(data)["frames"][29]
        self.assertTrue(frame[cut_off.FIELD])
        self.assertEqual(frame["joints"]["neck"]["status"], "missing")
        self.assertEqual(rebuilt(cleanup_human(data)), list(CUT))

    def test_a_frame_the_stretch_adds_leaves_the_figures_around_it(self):
        # The nose reads past the edge except on the added frames: a run of them
        # all would hang the nose on the neck everywhere.
        data = unread_torso(rig(), range(28, 31))
        clean = cleanup_human(data)["frames"]
        plain = clean[24]["joints"]["nose"]
        for t in range(28, 31):
            data["frames"][t]["joints"]["nose"]["status"] = "missing"
        served = cleanup_human(data)["frames"]
        self.assertEqual(served[24]["joints"]["nose"], plain)
        self.assertEqual(served[31]["joints"]["nose"]["x"], clean[31]["joints"]["nose"]["x"])
        step = served[29]["joints"]["nose"]["x"] - served[27]["joints"]["nose"]["x"]
        self.assertAlmostEqual(step, 4, delta=3)

    def test_a_long_stretch_without_a_torso_is_not_bridged(self):
        data = unread_torso(rig(), range(24, 36))
        made = rebuilt(cleanup_human(data))
        self.assertFalse(set(made) & set(range(24, 36)))

    def test_a_torso_unread_after_the_last_cut_off_frame_is_not_extended(self):
        data = unread_torso(rig(), range(36, 40))
        self.assertEqual(rebuilt(cleanup_human(data)), list(range(20, 36)))

    def test_too_few_joints_are_not_bridged(self):
        data = unread_torso(rig(), range(28, 31))
        for name in LEGS[:1]:
            data["frames"][29]["joints"][name]["status"] = "missing"
        made = rebuilt(cleanup_human(data))
        self.assertNotIn(29, made)

    def test_a_joint_that_keeps_its_place_counts_more(self):
        # The left ankle swings about the pelvis, the knees hold still.
        data = rig()
        for t in range(60):
            if t not in CUT:
                data["frames"][t]["joints"]["left_hind_paw"]["x"] += 80 * (t % 2)
            data["frames"][t]["joints"]["neck"]["status"] = data["frames"][t]["joints"]["neck"]["status"] if t not in CUT else "missing"
        necks = [cleanup_human(data)["frames"][t]["joints"]["neck"]["x"] - 2 * t for t in (29, 30)]
        for x in necks:
            self.assertLess(abs(x - 200), 8)

    def test_an_unread_limb_hangs_on_its_parent(self):
        data = rig(seen=LEGS)
        for t in CUT:
            data["frames"][t]["joints"]["left_elbow"]["status"] = "missing"
            shoulder = data["frames"][t]["joints"]["left_shoulder"]
            shoulder["x"] += 60
        frame = cleanup_human(data)["frames"][30]["joints"]
        offset = frame["left_elbow"]["x"] - frame["left_shoulder"]["x"]
        self.assertAlmostEqual(offset, BODY["left_elbow"][0] - BODY["left_shoulder"][0], delta=3)

    def test_a_guessed_joint_does_not_shake(self):
        data = rig()
        for t in CUT:
            data["frames"][t]["joints"]["nose"]["x"] += 12 * (t % 2)
        served = cleanup_human(data)
        x = np.array([served["frames"][t]["joints"]["nose"]["x"] - 2 * t for t in CUT])
        self.assertLess(np.abs(np.diff(x[5:])).max(), 8)

    def test_a_limb_read_past_the_edge_only_part_of_the_run_is_not_taken_from_it(self):
        data = rig()
        for t in CUT:
            data["frames"][t]["joints"]["nose"]["x"] += 50
        data["frames"][25]["joints"]["nose"]["status"] = "missing"
        nose = cleanup_human(data)["frames"][30]["joints"]["nose"]
        self.assertAlmostEqual(nose["x"], 200 + 60, delta=15)

    def test_rebuilt_frames_are_counted_as_visible(self):
        data = rig()
        base, served = without_rebuild(data), cleanup_human(data)
        self.assertEqual(served["quality"]["visibleFrames"] - base["quality"]["visibleFrames"], len(rebuilt(served)))

    def test_the_fixed_rig_lays_a_rebuilt_frame_on_what_was_read(self):
        # Legs read far from where the rebuilt body would put them.
        data = rig()
        for t in CUT:
            for name in LEGS:
                data["frames"][t]["joints"][name]["x"] += 60
        for mode in ("fixed", "foreshortened"):
            frame = fixed_rig(cleanup_human(data), raw=data, mode=mode)["frames"][30]["joints"]
            gap = np.mean([frame[n]["x"] - data["frames"][30]["joints"][n]["x"] for n in LEGS])
            self.assertLess(abs(gap), 12, mode)
        for name in LEGS:
            self.assertAlmostEqual(frame[name]["x"], data["frames"][30]["joints"][name]["x"], 6, name)

    def test_a_bone_of_a_rebuilt_frame_can_be_foreshortened(self):
        data = rig()
        for t in CUT:
            hip, knee = (data["frames"][t]["joints"][n] for n in ("left_hip", "left_knee"))
            data["frames"][t]["joints"]["left_hind_paw"]["y"] = data["frames"][t]["joints"]["left_knee"]["y"] + 10
        served = cleanup_human(data)
        factors = fixed_rig(served, raw=data, mode="foreshortened")["frames"][30]["lengthFactors"]
        self.assertLess(factors["left_hind_paw"], .7)

    def test_a_midpoint_without_its_sides_is_not_a_fourth_joint(self):
        arms = ("left_elbow", "right_elbow", "left_front_paw")
        self.assertFalse(rebuilt(cleanup_human(cut_at_the_bottom(arms))))

    def test_a_midpoint_without_its_sides_stays_a_guess_on_a_rebuilt_frame(self):
        arms = ("left_elbow", "right_elbow", "left_front_paw", "right_front_paw")
        frame = cleanup_human(cut_at_the_bottom(arms))["frames"][30]
        self.assertTrue(frame[cut_off.FIELD])
        self.assertEqual(frame["joints"]["neck"]["status"], "inferred")
        self.assertEqual(frame["unreadMidpoints"], {"neck": "tracked"})

    def test_a_guessed_bone_of_the_figure_is_cut_to_the_rig_length(self):
        points = np.array([(0., 0.), (0., -100.), (0., -130.)])
        read = np.array([False, False, False])
        _, factors = place_rebuilt(points, read, [(0, 1), (1, 2)], np.array([40., 60.]), 0, "foreshortened")
        self.assertAlmostEqual(factors[0], 1 + foreshortening.TOLERANCE)
        self.assertAlmostEqual(factors[1], .5)

    def test_the_figure_is_laid_on_the_joints_read(self):
        points = np.array([(0., 0.), (0., -100.), (0., -200.)])
        read = np.array([False, True, True])
        placed, _ = place_rebuilt(points, read, [(0, 1), (1, 2)], np.array([50., 50.]), 0, "fixed")
        np.testing.assert_allclose(placed[read].mean(axis=0), points[read].mean(axis=0))

    def test_a_rebuild_does_not_change_how_its_neighbours_are_marked(self):
        for how in ("drawn", "absent"):
            gap = range(16, 21)
            if how == "drawn":
                # A short gap: its held pose was shown, as a guess.
                base = marked_frames({})
                base["frames"][21:31] = marked_frames({})["frames"][31:41]
                made = {**base, "frames": list(base["frames"])}
                for t in gap:
                    made["frames"][t] = marked_frames({t: how})["frames"][t]
            else:
                base, made = marked_frames({}), marked_frames({t: how for t in gap})
                for frame in made["frames"][21:31]:
                    frame[place.ABSENT] = True       # as the rebuild leaves them
            old, new = guess.mark(base)["frames"], guess.mark(made)["frames"]
            for t in range(len(old)):
                if t not in gap:
                    self.assertEqual(old[t].get(guess.FIELD), new[t].get(guess.FIELD), (how, t))

    def test_three_joints_are_not_enough(self):
        served = cleanup_human(rig(seen=LEGS[:3]))
        self.assertFalse(any(frame.get(cut_off.FIELD) for frame in served["frames"]))

    def test_the_fixed_rig_places_a_rebuilt_frame_on_its_read_joints(self):
        data = rig()
        made = fixed_rig(cleanup_human(data), raw=data)
        frame = made["frames"][30]
        self.assertTrue(frame["available"])
        gap = [np.hypot(frame["joints"][n]["x"] - data["frames"][30]["joints"][n]["x"],
                        frame["joints"][n]["y"] - data["frames"][30]["joints"][n]["y"]) for n in LEGS]
        self.assertLess(max(gap), 10)

    def test_the_foreshortened_rig_does_not_move_a_read_joint_of_a_rebuilt_frame(self):
        data = rig()
        frame = fixed_rig(cleanup_human(data), raw=data, mode="foreshortened")["frames"][30]
        for name in LEGS:
            read = data["frames"][30]["joints"][name]
            self.assertAlmostEqual(frame["joints"][name]["x"], read["x"], 6, name)
            self.assertAlmostEqual(frame["joints"][name]["y"], read["y"], 6, name)


def legs_only(seen=LEGS):
    """A shot that never shows the torso, then a shot of the whole person."""
    data = rig(seen=seen, cut=range(0, 40))
    data["cuts"] = [40]
    return data


class NoTorso(unittest.TestCase):
    def test_a_shot_of_legs_alone_gets_no_body(self):
        self.assertEqual(rebuilt(cleanup_human(legs_only())), [])

    def test_a_shoulder_in_the_picture_is_a_torso_to_build_on(self):
        data = legs_only(seen=(*LEGS, "left_shoulder"))
        for frame in data["frames"][:40]:
            frame["joints"]["neck"].update(y=5., status="tracked")
            frame["joints"]["pelvis"].update(y=float(HEIGHT + 10), status="tracked")
            frame["joints"]["left_shoulder"].update(y=10., status="tracked")
        self.assertTrue(rebuilt(cleanup_human(data)))

    def test_an_arm_hung_on_a_neck_above_the_picture_is_no_torso(self):
        data = legs_only(seen=(*LEGS, "left_shoulder"))
        for frame in data["frames"][:40]:
            frame["joints"]["left_shoulder"].update(y=10., status="tracked")
        self.assertEqual(rebuilt(cleanup_human(data)), [])


if __name__ == "__main__":
    unittest.main()

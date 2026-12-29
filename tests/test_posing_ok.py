"""What "ok" says and what it changes (nothing); what a trial must say; what neighbours are worth."""

import io
import json
import re
from contextlib import redirect_stderr
from unittest import mock
import unittest
import zipfile

import numpy as np

from clip2rig import jumps, posing, shown
from clip2rig.interchange.service import motion_of
from clip2rig.motion.motion_cleanup import DEFAULT_SMOOTH, cleanup_human
from clip2rig.pipeline import EDGES
from clip2rig.pose import corrections
from tests.test_corrections import INFO, pose
from tests.test_posing import CommandTests, Served, answered, clip
from clip2rig.web import job_records, run_files, job_runs


MODES = ("measured", "fixed", "foreshortened")
STAMP = re.compile(rb'[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}|"(created|modified)_date":"[^"]*"')


def unzipped(found):
    """A .moho is a zip with ids and dates made anew at every export: the rest of its members is what it says."""
    if not found.startswith(b"PK"):
        return found
    with zipfile.ZipFile(io.BytesIO(found)) as packed:
        return {name: STAMP.sub(b"ID", packed.read(name)) for name in packed.namelist()}


class OkClip(Served):
    """The clean-up draws the left wrist of frame 8 elsewhere than rig.json reads it, and the right
    wrist of frames 6 to 11 is not read, so it is dashed."""

    def setUp(self):
        super().setUp()
        path = self.job / "rig.json"
        data = json.loads(path.read_text())
        data["frames"][8]["joints"]["left_front_paw"].update(x=300.0, y=10.0)     # one wild reading
        for frame in range(6, 12):
            data["frames"][frame]["joints"]["right_front_paw"]["status"] = "missing"
        path.write_text(json.dumps(data))

    def served(self, joint="left_front_paw", frame=8):
        drawn = shown.read(self.job / "rig.json")[1]["frames"][frame]["joints"][joint]
        return drawn["x"], drawn["y"]

    def films(self):
        """The delivered motion in every mode, and every file of the job but the review record."""
        data = json.loads((self.job / "rig.json").read_text())
        return ([motion_of(data, DEFAULT_SMOOTH, mode) for mode in MODES],
                {name: unzipped(found) for name, found in self.files().items()
                 if name not in ("corrections.json", "meta.json")})

    def answer(self, drawings, path="", **more):
        return self.post(path, {"version": self.version(), "drawings": drawings, **more})

    def everything_ok(self):
        data, now = shown.read(self.job / "rig.json")
        drawings = []
        for index, frame in enumerate(now["frames"]):
            said = {}
            for name, joint in frame["joints"].items():
                there = 0 <= joint["x"] < now["width"] and 0 <= joint["y"] < now["height"]
                drawn = joint.get("status") != "missing" or name in frame.get("drawAsGuess", ())
                if there and drawn:
                    said[name] = "ok"
            drawings.append({"frame": index, "joints": said})
        return drawings


class OkIsAStatement(OkClip):
    def test_everything_ok_leaves_the_film_as_it_was_in_every_mode(self):
        before, drawings = self.films(), self.everything_ok()
        with mock.patch.object(job_runs, "refine_job", side_effect=AssertionError("ran again")):
            found = self.answer(drawings)
        self.assertEqual(found.status_code, 202, found.get_json())
        self.assertEqual(found.get_json()["kept"], [])
        self.assertEqual(found.get_json()["seen"], sum(len(d["joints"]) for d in drawings))
        self.assertEqual(self.films(), before)
        again = self.answer(drawings)       # said twice: still nothing to run
        self.assertEqual(again.status_code, 202, again.get_json())
        self.assertEqual(self.films(), before)

    def test_ok_adds_nothing_to_what_a_point_changes(self):
        point = {"frame": 8, "joints": {"left_wrist": [200, 128]}}
        self.assertEqual(self.answer([point]).status_code, 202)
        alone = self.films()
        self.assertEqual(self.answer([{"frame": 8, "joints": {"left_wrist": "remove"}}]).status_code, 202)
        others = [{"frame": f, "joints": {"left_hip": "ok", "right_wrist": "ok"}} for f in (4, 8, 9, 14)]
        self.assertEqual(self.answer([point, *others]).status_code, 202)
        self.assertEqual(self.films(), alone)

    def test_ok_on_a_wrist_whose_elbow_is_moved_stays_where_it_was_drawn(self):
        drawn = self.served()
        found = self.answer([{"frame": 8, "joints": {"left_elbow": [150, 100], "left_wrist": "ok"}}])
        self.assertEqual(found.status_code, 202, found.get_json())
        kept = found.get_json()["kept"]
        self.assertEqual([(k["frame"], k["joint"]) for k in kept], [(8, "left_wrist")])
        np.testing.assert_allclose((kept[0]["x"], kept[0]["y"]), drawn, atol=.1)
        np.testing.assert_allclose(self.served(), drawn, atol=1)

    def test_only_what_carries_the_joint_pins(self):
        found = self.answer([{"frame": 8, "joints": {"left_hip": [150, 140], "right_elbow": [100, 100],
                                                     "left_wrist": "ok"}}], "/check")
        self.assertEqual(found.get_json()["kept"], [])

    def test_ok_beside_a_hidden_elbow_a_moved_shoulder_or_both_hips_stays_where_it_was_drawn(self):
        for other in ({"left_elbow": "hidden"}, {"left_shoulder": [100, 60]},
                      {"left_hip": [150, 150], "right_hip": [110, 150]}):
            drawn = self.served()
            found = self.answer([{"frame": 8, "joints": {**other, "left_wrist": "ok"}}])
            self.assertEqual(found.status_code, 202, found.get_json())
            self.assertEqual([k["joint"] for k in found.get_json()["kept"]], ["left_wrist"], other)
            np.testing.assert_allclose(self.served(), drawn, atol=1, err_msg=str(other))
            self.assertEqual(self.post("", {"version": self.version(), "undo": True}).status_code, 202)

    def test_ok_on_an_unread_joint_beside_the_changed_frames_is_pinned(self):
        said = [{"frame": 5, "joints": {"right_wrist": [120, 128]}}, {"frame": 8, "joints": {"right_wrist": "ok"}}]
        drawn = self.served("right_front_paw", 8)
        found = self.answer(said)
        self.assertEqual([(k["frame"], k["joint"]) for k in found.get_json()["kept"]], [(8, "right_wrist")])
        np.testing.assert_allclose(self.served("right_front_paw", 8), drawn, atol=1)

    def test_a_pinned_dashed_joint_stays_a_guess(self):
        frames = [{"joints": pose(), "drawAsGuess": ["left_front_paw"]}]
        frames[0]["joints"]["left_front_paw"]["status"] = "missing"
        said = [{"frame": 0, "joints": {"left_wrist": "ok", "left_elbow": [150, 100]}}]
        found = corrections.merge([], said, INFO, frames)
        self.assertIn({"frame": 0, "joint": "left_front_paw", "guess": [198.0, 128.0]}, found)

    def test_ok_on_a_frame_without_a_drawn_skeleton_is_refused(self):
        frames = [{"joints": pose(), "available": False}]
        with self.assertRaisesRegex(ValueError, "skeleton"):
            corrections.merge([], [{"frame": 0, "joints": {"left_wrist": "ok"}}], INFO, frames)

    def test_check_the_worklist_and_undo_see_it(self):
        said = [{"frame": 8, "joints": {"left_wrist": "ok"}}]
        trial = self.answer(said, "/check").get_json()
        self.assertEqual((trial["seen"], trial["stretches"]), (1, [[8, 9]]))
        first = self.version()
        self.assertEqual(self.answer(said).status_code, 202)
        self.assertNotIn(8, [d["frame"] for d in self.get("/worklist").get_json()["drawings"]])
        roles = {d["frame"]: d["role"] for d in self.get("/sheet?start=8&end=12").get_json()["drawings"]}
        self.assertEqual(roles[8], "answered")
        self.assertEqual(self.get("/jumps?frames=8").get_json()["stretches"], [[8, 9]])
        before = self.films()
        undone = self.post("", {"version": self.version(), "undo": True})
        self.assertEqual(undone.status_code, 202, undone.get_json())
        self.assertEqual((self.version(), self.films()), (first, before))

    def test_a_persons_ok_holds_against_an_agent_and_an_agents_ok_writes_over_nothing(self):
        agreed = [{"frame": 8, "joints": {"left_wrist": "ok"}}]
        self.assertEqual(self.answer(agreed, by="user").status_code, 202)
        self.assertEqual(self.answer(self.wrist(9)).status_code, 409)
        self.assertEqual(self.answer(agreed).status_code, 202)
        self.assertEqual(self.answer([{"frame": 14, "joints": {"left_wrist": [200, 128]}}], by="user").status_code, 202)
        other = [{"frame": 15, "joints": {"left_wrist": "ok"}}]
        self.assertEqual(self.answer(other).status_code, 202)


class CorrectionOfAClipWithHeadMarks(Served):
    def test_the_films_of_every_bone_mode_keep_the_head(self):
        marks = [{"ears": [150.0, 40.0], "eyes": [158.0, 46.0]} for _ in range(24)]
        (self.job / "head-marks.json").write_text(json.dumps(marks))
        answer = self.post("", {"version": self.version(), "drawings": self.wrist()})
        self.assertEqual(answer.status_code, 202, answer.get_json())
        self.assertIsNone(job_records.jobs["abc"].get("error"))
        for name in ("measured", "fixed", "foreshortened"):
            path = run_files.motion_file(self.job / "rig.json", self.job / run_files.MOTION_VERSION, name, "rig", DEFAULT_SMOOTH)
            frames = json.loads(path.read_text())["frames"]
            self.assertEqual([i for i, f in enumerate(frames) if "headOffset" not in f], [], name)


class TrialSaysAll(Served):
    def check(self, drawings, **more):
        return self.post("/check", {"version": self.version(), "drawings": drawings, **more}).get_json()

    def test_two_answers_for_one_held_drawing_and_answers_outside_the_range(self):
        found = self.check([{"frame": 8, "joints": {"left_wrist": [200, 128]}},
                            {"frame": 9, "joints": {"left_wrist": [240, 128]}},
                            {"frame": 16, "joints": {"left_wrist": [200, 128]}}], range=[8, 12])
        said = "\n".join(found["warnings"])
        self.assertIn("8, 9", said)
        self.assertIn("16", said)
        self.assertIn("10", said)       # in the range, not answered
        self.assertIn(found["warnings"][0], found["text"])

    def test_points_on_a_frame_nothing_draws_are_named(self):
        data = answered(clip(), 4)
        data["frames"][4]["available"] = False
        found = jumps.report(data, data, clip(), [4])
        self.assertEqual(found["not_drawn"], [4])
        self.assertIn("not shown", jumps.text(found))

    def test_a_missing_version_and_a_busy_job_are_said_plainly(self):
        for path in ("", "/check"):
            answer = self.post(path, {"drawings": self.wrist()})
            self.assertEqual(answer.status_code, 400, path)
            self.assertIn("version", answer.get_json()["error"])
        with mock.patch.dict(job_records.jobs["abc"], {"status": "running"}):
            answer = self.post("/check", {"version": "x", "drawings": self.wrist()})
        self.assertEqual(answer.status_code, 409)
        self.assertIn("try again", json.dumps(answer.get_json(), ensure_ascii=False)
                      if answer.is_json else answer.get_data(as_text=True))


class TorsoAnsweredGivesASkeleton(unittest.TestCase):
    def test_a_frame_the_reviewer_gave_a_torso_is_drawn(self):
        frames = [{"joints": pose()} for _ in range(40)]
        for index in range(10, 30):
            for name in ("neck", "pelvis"):
                frames[index]["joints"][name]["status"] = "missing"
        data = {"method": "RTMPose-m", "fps": 24., "width": 320, "height": 240, "bones": EDGES, "frames": frames}
        self.assertFalse(cleanup_human(data)["frames"][18].get("available", True))
        for name in ("neck", "pelvis"):
            frames[18]["joints"][name].update(status="tracked", source="review_hint")
        served = cleanup_human(data)
        self.assertTrue(served["frames"][18].get("available", True))
        self.assertFalse(served["frames"][15].get("available", True))


class Neighbours(unittest.TestCase):
    wide = {"left_shoulder": (260, 72), "right_shoulder": (60, 72), "left_hip": (200, 136), "right_hip": (120, 136)}

    def test_each_side_is_compared_on_its_own_and_a_broken_one_is_said(self):
        data = answered(clip(f2=self.wide, f3=self.wide), 4, 5)
        found = jumps.report(data, data, clip(), [4])["trunk_against_neighbours"][0]
        before, after = found["sides"]
        self.assertEqual((before["side"], before["frames"]), ("before", [2, 3]))
        self.assertLess(before["against"]["shoulders"], -.7)
        self.assertEqual(after["against"]["shoulders"], 0)
        self.assertTrue(before["contradicts"])
        self.assertFalse(after["contradicts"])

    def test_a_sound_trunk_is_not_marked_and_a_narrow_one_side_on_is_not(self):
        self.assertEqual(jumps.contradicts({"torso": 100, "shoulders": 70, "hips": 34}), [])
        self.assertEqual(jumps.contradicts({"torso": 100, "shoulders": 20, "hips": 8}), [])
        said = jumps.contradicts({"torso": 133, "shoulders": 312, "hips": 90})
        self.assertEqual(len(said), 2)


class Pictures(Served):
    def test_the_label_lies_above_the_picture(self):
        data, now = shown.read(self.job / "rig.json")
        (_w, height), window = posing.layout(data, now, 8, posing.DETAIL)
        picture = posing.detail(self.job, 8, "to answer")
        plain = posing.bare(self.job, 8, window, (_w, height))
        np.testing.assert_array_equal(picture[posing.BAR + height // 2, 5], plain[height // 2, 5])
        self.assertGreaterEqual(picture.shape[0], posing.BAR + height)

    def test_a_read_joint_below_a_guessed_one_is_drawn_filled(self):
        def centre(status):
            data = clip(1)
            joint = data["frames"][0]["joints"]["left_front_paw"]
            joint["status"] = status
            data["frames"][0]["drawAsGuess"] = ["left_front_paw"]
            part = np.zeros((240, 320, 3), np.uint8)
            shown.skeleton(part, (0, 0, 1), data, data, 0)
            return int(part[128, 198].sum())
        self.assertGreater(centre("tracked"), 300)        # its colour
        self.assertLess(centre("missing"), 100)            # dark: the ring is hollow


class Commands(CommandTests):
    def test_the_sheet_fetches_one_large_picture_for_the_range_only(self):
        said = self.run_rigctl("worklist", "abc", "--start", "8", "--end", "12", "--sheet")
        written = [line for line in said.splitlines() if line.startswith("picture")]
        self.assertEqual(len([line for line in written if "-pose-" in line]), 2)
        self.assertIn("0.6-0.75", said)
        self.assertIn("long hidden run", said)
        only = self.run_rigctl("worklist", "abc", "--start", "8", "--end", "12", "--sheet", "--overview")
        self.assertNotIn("-pose-", only)

    def test_a_broken_answers_file_is_said_plainly(self):
        path = self.job / "bad.json"
        path.write_text("{\"version\": ")
        for text, word in (('{"version": ', "JSON"), ('{"drawings": []}', "version"), ('[1]', "JSON")):
            path.write_text(text)
            with self.assertRaises(SystemExit) as stopped, redirect_stderr(io.StringIO()):
                self.run_rigctl("correct", "abc", str(path))
            self.assertIn(word, str(stopped.exception))
        with self.assertRaises(SystemExit):
            self.run_rigctl("correct", "abc", str(self.job / "none.json"))


class Shapes(unittest.TestCase):
    """The size of a drawing's picture, for bodies of any shape."""

    def plan(self, wide, tall):
        with mock.patch.object(posing.focus, "window", return_value=([0, 0, 1.0], [wide, tall])), \
                mock.patch.object(posing.focus, "subject_box", return_value=None), \
                mock.patch.object(posing, "neighbours_of", return_value=[4, 6]):
            data = {"width": 1920, "height": 1080, "frames": [{"joints": {}} for _ in range(8)]}
            return posing.detail_plan(None, data, data, 5)

    def test_no_picture_is_larger_than_one_can_be_read_at(self):
        for wide, tall in ((300, 900), (600, 600), (533, 500), (900, 560), (1100, 500), (1920, 400)):
            whole, *_rest = self.plan(wide, tall)
            self.assertLessEqual(max(whole), posing.LONGEST, (wide, tall))

    def test_a_tall_body_s_neighbours_are_drawn_wide_enough_to_read(self):
        *_rest, strip = self.plan(300, 500)
        self.assertGreaterEqual(strip[0][1][0], 300)
        self.assertGreaterEqual(strip[0][1][1], 500)

    def test_the_halves_lie_the_way_that_draws_the_body_largest(self):
        _whole, paired, size, _window, _strip = self.plan(533, 500)
        self.assertTrue(paired)
        self.assertGreaterEqual(size[0], 770)
        _whole, paired, size, _window, _strip = self.plan(1100, 500)
        self.assertFalse(paired)
        self.assertGreater(size[0], 780)

if __name__ == "__main__":
    unittest.main()

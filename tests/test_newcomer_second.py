"""What the second newcomer agent met: a hand is no body, a missing camera is named, one page says how to correct an answer."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from clip2rig.camera import extract, schema
from clip2rig.tracking import point_pictures
from clip2rig.web import job_records, point_check_api, webapp
from tests.test_cast import MEDIA
from tests.test_point_check import Checking
from tests.test_point_route import LEFT_100, RIGHT_100, seen
from tools import rig_route_state, rigctl_results

ROOT = Path(__file__).resolve().parents[1]
HAND = [94, 40, 100, 48]
SHOTS = [{"shot": 4, "frames": [225, 275], "kind": "static"}, {"shot": 5, "frames": [275, 330], "kind": "failed"},
         {"shot": 6, "frames": [330, 340], "kind": "blank"}]
LACKING = "1 of 2 shots (no camera: shot 5, frame 275-330)"


def part(*numbers):
    return {"seen": [[n, *HAND, False] for n in numbers], "sure": True}


class OnlyAHandTest(Checking):
    def answer_both(self, second):
        self.answered({"0": {"P1": seen(LEFT_100, 1, 2, 3), "P2": seen(RIGHT_100, 1, 2, 3)},
                       "1": {"P1": seen(LEFT_100, 1, 2, 3), "P2": second}})
        return self.check()

    def track(self, found):
        said = {shot: {"code": one["code"], "right": True} for shot, one in found["shots"].items()}
        done = self.confirm(said)
        self.assertLess(done.status_code, 300, done.get_json())
        return {a["frame"] for a in job_records.find_job("beta")["subjectAnchors"] if 30 <= a["frame"] < 60}

    def test_nobody_is_tracked_from_a_hand_and_the_shot_counts_as_not_there(self):
        found = self.answer_both(part(1, 2))
        self.assertEqual(found["shots"]["1"]["members"]["P2"], "only a part, not tracked")
        self.assertEqual(self.track(found), set())
        absent = json.loads((webapp.SCENES / f"{self.scene}.cast" / "not-here.json").read_text())
        self.assertEqual(absent["beta"], [[30, 60, "agent"]])

    def test_beside_a_whole_body_only_the_body_becomes_a_mark(self):
        found = self.answer_both({"seen": [[1, *RIGHT_100, True], [2, *HAND, False]], "sure": True})
        self.assertEqual(self.track(found), {point_pictures.shot_frames(30, 60, MEDIA["fps"])[0]})

    def test_the_check_page_draws_the_hand_as_a_part(self):
        drawn = []
        real = point_check_api.check_rows

        def rows(*args):
            drawn.append(real(*args))
            return drawn[-1]
        with mock.patch.object(point_check_api, "check_rows", rows):
            self.answer_both(part(2))
        [row] = [row for row in drawn[0][0] if row["shot"] == 1]
        self.assertEqual([tile["parts"] for tile in row["frames"]], [[], ["P2"], []])
        self.assertIn("P2: only a part", row["title"])



class MissingCameraTest(unittest.TestCase):
    def test_the_shots_without_a_camera_are_counted_and_named(self):
        self.assertEqual(rig_route_state.camera_missing(SHOTS), LACKING)
        self.assertEqual(rig_route_state.camera_missing(SHOTS[:1] + SHOTS[2:]), "")

    def test_quality_does_not_call_such_a_camera_simply_passed(self):
        found = {"verdict": "PASS", "label": "passed", "findings": [], "cameraShots": SHOTS,
                 "scopes": {"camera": {"label": "passed", "reason": None}, "characters": {"label": "passed", "reason": None}}}
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            rigctl_results.print_quality(SimpleNamespace(pictures=3, scene=True, job="s"), found)
        self.assertIn(f"camera only: passed on {LACKING} · rig only: passed\n", said.getvalue())

    def test_the_warning_says_what_was_not_measured_not_what_is_in_the_picture(self):
        self.assertNotIn("plain", extract.NO_BACKGROUND)
        self.assertIn("could be measured", extract.NO_BACKGROUND)
        self.assertEqual(schema.shot_entry(5, 275, 330, "failed", warnings=[extract.NO_BACKGROUND])["kind"], "failed")

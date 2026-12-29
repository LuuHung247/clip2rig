"""Faults a review found after the pointing commands went in: a person awaited but not said, a member
without a rig, pictures of a tall video, and what `point` ends with."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from clip2rig.tracking import point_pictures
from tools import rig_mcp
from tests.test_agent_route import JOB, OTHER, SCENE, Case, scene_routes

BASE = f"/api/scenes/{SCENE}"
FAILED_PICK = {"job": JOB, "label": "Ann", "start": 0, "end": 47, "by": "user", "frame": 3, "error": "boom",
               "ask": "that person must pick again themselves"}
QUESTIONS = [{"shot": 0, "member": "P1", "why": "unsure"}, {"shot": 1, "member": "P2", "why": "unsure"}]


def awaiting(verdict="PASS", questions=(), failed=()):
    routes = scene_routes(verdict=verdict, cast={"status": "ready", "questions": [], "failedPicks": list(failed)})
    routes["GET", BASE] = {**routes["GET", BASE], **({"questions": list(questions)} if questions else {})}
    return routes


class PersonAwaited(Case):
    def test_passed_with_point_questions_open_is_not_said_to_wait_for_nothing(self):
        self.serve(awaiting(questions=QUESTIONS))
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 5, said)
        self.assertNotIn("nothing waits", said)
        self.assertIn("2 questions left for a person", said)
        self.assertIn(f"point-confirm {SCENE} 0:P1 1:P2 --person", said)
        next_step = said[said.index("NEXT:"):]
        self.assertIn("a person", next_step)
        self.assertNotIn("on the web", said)      # no page answers a point question yet

    def test_a_persons_failed_pick_is_said_to_wait_for_them(self):
        self.serve(awaiting(verdict="LOOK", failed=[FAILED_PICK]))
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 5, said)
        self.assertNotIn("nothing waits", said)
        self.assertIn("1 question left for a person", said)
        self.assertIn("that person must pick again themselves", said[said.index("NEXT:"):])


class TheToolsSayTheyWaitToo(Case):
    def said(self, name, routes, **arguments):
        self.serve(routes)
        return json.loads(rig_mcp.TOOLS[name][0](**arguments)[0]["text"])

    def test_the_scene(self):
        said = self.said("rig_scene", awaiting(questions=QUESTIONS), scene=SCENE)
        self.assertEqual(said["state"], "waiting_for_person")
        self.assertIn("2 point questions", " ".join(said["waiting_for_person"]))

    def test_nothing_left_to_point_at_is_not_done_while_a_pick_of_theirs_failed(self):
        routes = awaiting(failed=[FAILED_PICK])
        routes["GET", f"{BASE}/point"] = {"status": "ready", "version": "v", "shots": [], "questions": []}
        said = self.said("rig_point", routes, scene=SCENE)
        self.assertEqual(said["state"], "waiting_for_person")
        self.assertIn("that person must pick again themselves", " ".join(said["waiting_for_person"]))

    def test_an_answer_that_leaves_only_their_questions(self):
        routes = awaiting(questions=QUESTIONS)
        routes["POST", f"{BASE}/point"] = {"recorded": 1, "open": 0, "started": [], "failed": [],
                                           "questions": QUESTIONS}
        said = self.said("rig_point_answer", routes, scene=SCENE, version="v", answers={})
        self.assertEqual(said["state"], "waiting_for_person")


class NotDoneWhileAPersonIsAwaited(Case):
    """Each kind of thing that leaves a shot without its rig is named apart, and none of them ends as done."""

    def cast(self, **more):
        routes = scene_routes(verdict="PASS", cast={"status": "ready", "questions": [], **more})
        routes["GET", BASE] = {**routes["GET", BASE],     # the server says the same questions in both places
                               **({"questions": QUESTIONS} if more.get("asked") else {})}
        self.serve(routes)
        return self.run_cli("cast", SCENE)

    def test_cast_names_the_point_questions_a_person_answers(self):
        said, code = self.cast(asked=["0:P1", "1:P2"])
        self.assertEqual(code, 5, said)
        self.assertIn(f"point-confirm {SCENE} 0:P1 1:P2 --person", said)

    def test_cast_with_a_persons_failed_pick(self):
        said, code = self.cast(failedPicks=[FAILED_PICK])
        self.assertEqual(code, 5, said)
        self.assertIn("that person must pick again themselves", said)

    def test_cast_with_a_shot_nobody_may_be_picked_in(self):
        taken = {"id": "q1", "label": "Ann", "job": JOB, "start": 0, "end": 47, "by": ["P2"],
                 "marks": [{"member": "P2", "label": "Ben", "job": OTHER, "frame": 4, "by": "agent", "only": True}]}
        said, code = self.cast(taken=[taken])
        self.assertEqual(code, 3, said)
        self.assertIn(f"cast-answer {SCENE} q1 not_here", said)
        self.assertNotIn("no who-is-who question", said)

    def test_an_answer_that_starts_nothing_ends_as_the_scene_stands(self):
        routes = awaiting(questions=QUESTIONS)
        routes["POST", f"{BASE}/cast"] = {"recorded": "not_here"}
        self.serve(routes)
        said, code = self.run_cli("cast-answer", SCENE, "q1", "not_here")
        self.assertEqual(code, 5, said)
        self.assertIn(f"point-confirm {SCENE}", said)

    def test_quality_of_a_scene_waits_for_a_point_question_too(self):
        self.serve(awaiting(questions=QUESTIONS))
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertEqual(code, 5, said)

    def test_what_the_agent_still_has_to_do_wins(self):
        routes = scene_routes(verdict="UNCHECKED", cast={"status": "ready", "questions": []})
        routes["GET", BASE] = {**routes["GET", BASE], "questions": QUESTIONS}
        self.serve(routes)
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 3, said)

    def test_cast_with_nothing_waiting(self):
        said, code = self.cast()
        self.assertEqual(code, 0, said)


def unrigged(marked=True):
    routes = scene_routes(verdict="UNCHECKED",
                          cast={"status": "ready", "questions": [], "notRigged": ["P2"]})
    routes["GET", f"{BASE}/motion/quality"] = (409, {"error": "Job no result yet tracking."})
    anchors = [{"frame": 0, "points": [[1, 2]], "confirmed": "agent"}] if marked else []
    routes["GET", f"/api/videos/{OTHER}"] = {"status": "ready", "progress": 1, "subjectAnchors": anchors}
    return routes


class MemberWithoutARig(Case):
    def test_cast_says_who_has_no_rig_and_does_not_end_well(self):
        self.serve(unrigged())
        said, code = self.run_cli("cast", SCENE)
        self.assertEqual(code, 3, said)
        self.assertIn("Ben", said)
        self.assertIn("no skeleton yet", said)
        self.assertIn(f"rigctl.py track {OTHER}", said)
        self.assertNotIn("no who-is-who question", said)

    def test_the_scene_offers_the_step_that_gives_a_rig_not_a_check_that_is_refused(self):
        self.serve(unrigged())
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 3, said)
        self.assertIn("Ben has no skeleton yet", said)
        self.assertIn(f"NEXT: rigctl.py track {OTHER}", said)
        self.assertNotIn(f"quality {SCENE}", said)
        self.assertIn("rig_point_answer", said)         # the way without a command line

    def test_somebody_never_marked_is_shown_on_a_frame_first(self):
        self.serve(unrigged(marked=False))
        said, _code = self.run_cli("scene", SCENE)
        self.assertIn(f"rigctl.py candidates {OTHER} 0", said)
        self.assertIn(f"track {OTHER} --add FRAME:X,Y", said)


class NothingToPointAt(Case):
    """`point` ends as `scene` would: 0 only when the scene leaves the agent nothing."""

    def point(self, **scene):
        routes = scene_routes(**scene)
        routes["GET", f"{BASE}/point"] = {"status": "ready", "version": "v", "shots": [], "questions": [],
                                          "open": 0, "total": 2}
        self.serve(routes)
        return self.run_cli("point", SCENE)

    def test_a_finished_scene(self):
        said, code = self.point()
        self.assertEqual(code, 0, said)
        self.assertIn(f"NEXT: rigctl.py motion-export {SCENE}", said)

    def test_questions_are_shown_before_a_follow_still_to_be_checked(self):
        routes = awaiting(questions=QUESTIONS)
        routes["GET", f"{BASE}/point"] = {"status": "ready", "version": "v", "shots": [], "open": 0, "total": 2,
                                          "questions": QUESTIONS, "followUnchecked": True}
        self.serve(routes)
        said, code = self.run_cli("point", SCENE)
        self.assertEqual(code, 5, said)
        self.assertIn(f"point-confirm {SCENE} 0:P1 1:P2 --person", said)
        self.assertIn("marks the agent", said)
        self.assertNotIn("not tracked yet", said)

    def test_a_scene_with_who_is_who_open(self):
        said, code = self.point(cast={"status": "ready", "questions": [{"id": "q"}]})
        self.assertEqual(code, 3, said)
        self.assertIn(f"NEXT: rigctl.py cast {SCENE}", said)


class Layout(unittest.TestCase):
    """A shot picture: each frame as large as a viewer's limits allow, and a place on it still the same place."""

    MARK = (.3, .7)         # of the frame, from its left and top

    def saved(self, width, height, count=3):
        image = np.full((height, width, 3), 128, np.uint8)
        centre = (int(width * self.MARK[0]), int(height * self.MARK[1]))
        cv2.circle(image, centre, max(width, height) // 60, (0, 0, 255), -1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.jpg"
            with mock.patch.object(point_pictures, "_read",
                                   return_value={n: image for n in range(count)}):
                point_pictures.shot_picture(None, list(range(count)), path)
            return cv2.imread(str(path))

    def frames(self, picture):
        """[x, y, w, h] of the frames drawn: what is not the black margin."""
        lit = (picture.astype(int).sum(axis=2) > 200).astype(np.uint8)
        lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((45, 45), np.uint8))    # not the grid's numbers
        _n, _labels, stats, _centres = cv2.connectedComponentsWithStats(lit)
        return [row[:4] for row in stats[1:] if row[4] > 10_000]

    def check(self, width, height, least):
        picture = self.saved(width, height)
        self.assertLessEqual(max(picture.shape[:2]), 1568)
        self.assertLessEqual(picture.shape[0] * picture.shape[1], 1_150_000)
        frames = self.frames(picture)
        self.assertEqual(len(frames), 3)
        for x, y, w, h in frames:
            self.assertGreaterEqual(w, least[0])
            self.assertGreaterEqual(h, least[1])
            self.assertLess(abs(w / h - width / height), .02)
            part = picture[y:y + h, x:x + w].astype(int)
            ys, xs = np.nonzero((part[:, :, 2] > 200) & (part[:, :, 1] < 90) & (part[:, :, 0] < 90))
            for found, true in zip((xs.mean() / w, ys.mean() / h), self.MARK):
                self.assertLess(abs(found - true) * 100, 1)     # an answer is in 0..100 of the frame
        return frames

    def test_a_tall_video_is_side_by_side(self):
        frames = self.check(720, 1280, (420, 750))
        self.assertEqual(len({int(y) for _x, y, _w, _h in frames}), 1)

    def test_a_wide_video_stays_stacked(self):
        frames = self.check(1920, 1080, (760, 425))
        self.assertEqual(len({int(x) for x, _y, _w, _h in frames}), 1)

    def test_a_square_video(self):
        self.check(1080, 1080, (490, 490))


class TaskText(unittest.TestCase):
    """The wording a wide video is asked with is the one the blind test measured, byte for byte, but for "whole":
    it had no effect then, and says what it does now."""

    WHOLE = ('''"whole" is true as soon as the head or the torso is seen; false for only a hand, a foot, a sliver, or a body almost
wholly hidden: nobody is tracked from such a box, and with no other box in the shot the member counts as not there.
''', '''"whole" is true when the head or torso and at least part of the limbs are seen well enough to lay a stick
figure on them; false for a hand, a foot, a sliver, or a body almost wholly hidden.
''')

    MEASURED = "f6ee2d032ec973c839a5ae768d740772955bc784a6a830225d7b11346ad8bd5d"

    def test_a_wide_video_keeps_the_measured_text(self):
        for size in ((1920, 1080), (1280, 720), (640, 480), (320, 200)):
            text = point_pictures.task(*size)
            self.assertIn(self.WHOLE[0], text)
            measured = text.removesuffix(point_pictures.MORE).replace(*self.WHOLE)     # what was said after it stands apart
            self.assertEqual(hashlib.sha256(measured.encode()).hexdigest(), self.MEASURED, size)

    def test_how_a_long_shot_is_shown_is_said_only_with_one(self):
        self.assertNotIn("A long shot", point_pictures.task(1920, 1080))
        self.assertIn("A long shot", point_pictures.task(1920, 1080, long=True))

    def test_tall_and_square_say_how_their_frames_are_read(self):
        for size in ((720, 1280), (1080, 1080)):
            text = point_pictures.task(*size)
            self.assertIn("read left to right, then down", text)
            self.assertNotIn("from the top", text)


if __name__ == "__main__":
    unittest.main()


class PickedAndStillNoSkeleton(Case):
    """A shot somebody picked for that still has no rig is a person's: not a question, and not done."""

    STILL = {"member": "P1", "job": JOB, "label": "Ann", "start": 0, "end": 47, "gone": [[10, 30]]}

    def test_it_waits_for_a_person_and_is_named(self):
        self.serve(scene_routes(verdict="PASS", cast={"status": "ready", "questions": [],
                                                      "stillMissing": [self.STILL]}))
        for command in ("scene", "cast"):
            with self.subTest(command):
                said, code = self.run_cli(command, SCENE)
                self.assertEqual(code, 5, said)
                self.assertIn("picked, still no skeleton yet: Ann frame 10-29", said)
                self.assertNotIn("nothing waits", said)

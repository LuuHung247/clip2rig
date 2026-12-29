"""Faults an agent met while making nine clips through the route."""

import json
import contextlib
import io
from pathlib import Path
import re
import shlex
import tempfile
import threading
import unittest
from unittest import mock

from urllib.error import HTTPError
from urllib.parse import urlsplit

import cv2
import numpy as np

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, anchor_rules, run_files, check_runs, job_runs, track_api,
    question_api,
)
from clip2rig import agent_queue, card, review
from clip2rig.job_cache import JobCache
from clip2rig.tracking import cast, cast_scan
from clip2rig.tracking.sam_tracking import shots_to_search
from tests.test_anchor_provenance import FOUND, HOST, MAIN, MEDIA, USER, Base, sent
from tests import test_cast
from tools import rigctl, rig_route_words, rigctl_server
from tests.test_cast import BLUE, LEFT, RED, RIGHT, SCENE

SHOT = (30, MEDIA["frameCount"])        # the shot of FOUND, at frame 40


def check(anchor, frame=None):
    return {"id": "c1", "kind": "check", "anchor": anchor, "frame": anchor if frame is None else frame,
            "candidates": [{"index": 0, "box": [10, 10, 50, 90]}]}


class CheckTileShowsTheRig(unittest.TestCase):
    """"Is the rig on the person?" is asked on a frame that shows the rig."""

    def ask(self, shown):
        frames = [{"available": t in shown, "joints": {"neck": {"x": 100, "y": 100 + t, "status": "tracked"},
                                                       "pelvis": {"x": 100, "y": 200, "status": "tracked"}}}
                  for t in range(30)]
        rig = {"width": 640, "height": 360, "fps": 10, "cuts": [20], "bones": [], "frames": frames}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rig.json").write_text(json.dumps(rig))
            with mock.patch.object(agent_queue, "cleaned_motion", lambda raw, _smooth: raw), \
                    mock.patch.object(agent_queue, "frame_labels", lambda *_: ["visible"] * 30), \
                    mock.patch.object(agent_queue.picture, "area", return_value=None), \
                    mock.patch.object(agent_queue, "person_boxes", return_value=[]), \
                    mock.patch.object(agent_queue, "read_frame",
                                      return_value=np.zeros((360, 640, 3), np.uint8)):
                queue, _tiles = agent_queue._found(folder, [{"frame": 5, "points": [[1, 1]], "auto": True}], 2,
                                                   object(), agent_queue.load_state(folder))
        return [(c["anchor"], c["frame"]) for c in queue["checks"]]

    def test_the_nearest_frame_of_the_anchors_shot_with_a_rig(self):
        self.assertEqual(self.ask(range(30)), [(5, 5)])
        self.assertEqual(self.ask([2, 9, 25]), [(5, 2)])
        self.assertEqual(self.ask([9, 25]), [(5, 9)])

    def test_no_rig_in_the_shot_is_no_question_about_it(self):
        self.assertEqual(self.ask([25]), [])


class WrongRigAnswer(unittest.TestCase):
    QUEUE = {"tasks": [{"id": "t1", "kind": "pick", "frame": 3, "candidates": []}], "checks": [check(5, 9)]}

    def test_it_takes_the_anchor_off_and_places_nothing(self):
        self.assertEqual(agent_queue.resolve(self.QUEUE, {"c1": "wrong"}, 640, 360), ([], [], []))
        self.assertEqual(agent_queue.replaced(self.QUEUE, {"c1": "wrong"}), [5])
        with self.assertRaises(ValueError):
            agent_queue.resolve(self.QUEUE, {"t1": "wrong"}, 640, 360)

    def test_ok_is_said_of_the_anchor_and_a_box_elsewhere_replaces_it(self):
        self.assertEqual(agent_queue.resolve(self.QUEUE, {"c1": "ok"}, 640, 360)[2], [5])
        self.assertEqual(agent_queue.replaced(self.QUEUE, {"c1": "ok"}), [])
        (added,), _s, _c = agent_queue.resolve(self.QUEUE, {"c1": 0}, 640, 360)
        self.assertEqual((added["frame"], agent_queue.replaced(self.QUEUE, {"c1": 0})), (9, [5]))
        self.assertEqual(agent_queue.replaced({"checks": [check(5)]}, {"c1": 0}), [])


class WrongRigRun(Base):
    def setUp(self):
        super().setUp()
        (job_records.location(self.job) / "rig.json").write_text(json.dumps({"cuts": [30]}))

    def answer(self, value, anchor=40, frame=None):
        queue = {"visible_ratio": 1., "tasks": [], "checks": [check(anchor, frame)]}
        with mock.patch.object(job_runs.agent_queue, "cached", return_value=queue):
            return self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": {"c1": value}})

    def closed(self):
        return job_runs.subject_pose.call_args.kwargs.get("closed")

    def test_the_shot_is_not_searched_again_and_stays_so_on_the_next_run(self):
        answer = self.answer("wrong")
        self.assertEqual((answer.status_code, answer.get_json()["removed"]), (202, 1), answer.get_json())
        self.assertEqual(sorted(self.anchors()), [0, 20])
        self.assertEqual(self.closed(), [SHOT])
        self.assertEqual(json.loads((job_records.location(self.job) / "meta.json").read_text())["absentShots"],
                         [list(SHOT)])
        self.assertEqual(self.track([sent(a) for a in self.job["subjectAnchors"]]).status_code, 202)
        self.assertEqual(self.closed(), [SHOT])

    def test_a_mark_put_in_the_shot_opens_it_again(self):
        self.answer("wrong")
        self.assertEqual(self.track([sent(USER), sent(MAIN), {"frame": 50, "points": [[70., 80.]]}]).status_code, 202)
        self.assertIsNone(self.closed())
        self.assertEqual(self.job.get("absentShots"), [])

    def test_a_persons_mark_stays(self):
        answer = self.answer("wrong", anchor=0)
        found = answer.get_json()
        self.assertEqual((found["started"], found["removed"]), (False, 0), found)
        self.assertIn("a person's", found["refused"])
        self.assertIn(0, self.anchors())
        self.assertNotIn("absentShots", self.job)

    def test_a_box_given_on_another_frame_replaces_the_anchor_without_closing_the_shot(self):
        self.assertEqual(self.answer(0, frame=45).status_code, 202)
        self.assertEqual(sorted(self.anchors()), [0, 20, 45])
        self.assertIsNone(self.closed())

    def test_the_only_anchor_is_not_taken_off_to_have_another_person_chosen(self):
        self.job["subjectAnchors"] = [dict(FOUND)]
        answer = self.answer("wrong")
        self.assertEqual(answer.status_code, 409)
        self.assertEqual(self.job["subjectAnchors"], [FOUND])

    def test_a_box_that_may_not_be_placed_leaves_the_anchor_it_would_replace(self):
        with mock.patch.object(anchor_rules, "waits_for_a_person", return_value="A person said they are not here; ask them."):
            found = self.answer(0, frame=45).get_json()
        self.assertEqual((found["started"], found["removed"]), (False, 0), found)
        self.assertIn("ask them", found["refused"])
        self.assertEqual(sorted(self.anchors()), [0, 20, 40])

    def test_a_run_that_cannot_start_leaves_nothing_behind(self):
        with mock.patch.object(track_api, "start_track", return_value=({"error": "busy"}, 409)):
            self.assertEqual(self.answer("wrong").status_code, 409)
        self.assertNotIn("absentShots", self.job)


class ReviewTileHeight(unittest.TestCase):
    """A review tile is 360 px high for a person 185 px or taller in the video, 480 px for a smaller one."""

    def height(self, tall):
        status = "tracked" if tall else "missing"
        joints = {"neck": {"x": 300, "y": 100, "status": status}, "pelvis": {"x": 300, "y": 100 + tall,
                                                                             "status": status}}
        rig = {"width": 640, "height": 480, "fps": 10, "bones": [], "frames": [{"joints": joints}]}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rig.json").write_text(json.dumps(rig))
            with mock.patch.object(review, "cleaned_motion", lambda raw, _smooth: raw), \
                    mock.patch.object(review, "read_frame", return_value=np.zeros((480, 640, 3), np.uint8)):
                picture, _count = review.review_sheet(folder, [0], bones="measured")
        return picture.shape[0]

    def test_a_frame_where_nobody_is_read_shows_the_whole_picture_small(self):
        self.assertEqual(self.height(0), 360)

    def test_by_the_height_of_the_person(self):
        self.assertEqual([self.height(tall) for tall in (60, 184, 185, 300)], [480, 480, 360, 360])


class SheetsWhileTheyAreReplaced(unittest.TestCase):
    def test_the_queue_is_not_read_as_old_between_its_pictures(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rig.json").write_text("{}")
            queue = {"format": agent_queue.QUEUE_FORMAT, "tasks": [], "checks": [], "sheets": [[1, 1]]}
            agent_queue.save_state(folder, {"queue": queue, "rig_mtime": (folder / "rig.json").stat().st_mtime})
            found = []
            with agent_queue._saving:       # a builder between removing the old pictures and writing the new
                reader = threading.Thread(target=lambda: found.append(agent_queue.cached(folder)))
                reader.start()
                reader.join(.3)
                self.assertEqual(found, [])
                (folder / agent_queue.SHEET_FILE).write_bytes(b"x")
            reader.join(5)
        self.assertEqual(found, [queue])


class Search(unittest.TestCase):
    def test_a_shot_somebody_answered_about_is_left_alone(self):
        cuts = [0, 30, 60]
        self.assertEqual(shots_to_search(cuts, {}, 10, True, None), [(0, 30), (30, 60)])
        self.assertEqual(shots_to_search(cuts, {}, 10, True, [(30, 60)]), [(0, 30)])
        self.assertEqual(shots_to_search(cuts, {}, 10, False, None), [])


class SavedQuestions(test_cast.Base):
    """Who-is-who answered from a list read earlier."""

    def setUp(self):
        super().setUp()
        for target, name, value in ((webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes),
                                    (job_records, "jobs", self.memory), (job_line, "cast_scans", {}),
                                    (job_line, "asked_runs", {}), (job_runs, "export_rig", mock.Mock()),
                                    (run_files, "warm_motion", mock.Mock()), (check_runs, "check_outputs", mock.Mock()),
                                    (job_runs, "cast_after_tracking", False),
                                    (job_runs, "subject_pose",
                                     mock.Mock(return_value=([], None, [], [], None, None))),
                                    (job_line.executor, "submit", lambda run, *a: run(*a))):
            patch = mock.patch.object(target, name, value, create=True)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(cast_scan, "scan", side_effect=test_cast.fake_shots(lambda: self.scan))
        patch.start()
        self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()
        self.url = f"/api/scenes/{SCENE}/cast"

    def ask(self):
        self.client.get(self.url, headers=HOST)
        return self.client.get(self.url, headers=HOST).get_json()

    def post(self, question, box, by="agent"):
        number = next(c["n"] for c in question["candidates"] if c["box"] == box)
        return self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": number, "by": by})

    def listed(self):
        return {q["member"]: q for q in self.ask()["questions"]}

    @staticmethod
    def numbers(question):
        return {str(c["box"]): c["n"] for c in question["candidates"]}

    def test_an_answer_leaves_the_other_question_and_its_numbers_as_they_were(self):
        saved = self.listed()
        self.assertEqual(self.post(saved["P1"], LEFT, "user").status_code, 202)
        after = self.listed()["P2"]
        self.assertEqual(after["id"], saved["P2"]["id"])
        for box, number in self.numbers(after).items():
            self.assertEqual(number, self.numbers(saved["P2"])[box])
        self.assertEqual(self.post(saved["P2"], RIGHT).status_code, 202)

    def test_a_question_cut_differently_says_what_replaced_it(self):
        saved = self.listed()["P1"]
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 33, 60))
        found = self.post(saved, LEFT)
        self.assertEqual(found.status_code, 409)
        self.assertIn(cast.question_id("alpha", 33, 60), found.get_json()["error"])

    def test_an_answered_question_says_it_is_closed(self):
        saved = self.listed()["P1"]
        self.assertEqual(self.post(saved, LEFT).status_code, 202)
        found = self.post(saved, LEFT)
        self.assertEqual(found.status_code, 409)
        self.assertIn("is closed", found.get_json()["error"])

    def test_while_one_member_is_tracked_the_others_can_be_answered(self):
        saved = self.listed()
        with mock.patch.object(job_line.executor, "submit"):       # the run does not end
            self.assertEqual(self.post(saved["P1"], LEFT).status_code, 202)
            self.assertEqual(self.memory["alpha"]["status"], "running")
            taken = self.post(saved["P2"], LEFT)
            self.assertEqual(taken.status_code, 409, "the body P1's run was given is not to be had")
            self.assertIn("P1", taken.get_json()["error"])
            own = self.post(saved["P1"], RIGHT)
            self.assertEqual(own.status_code, 409)
            self.assertIn("is being tracked", own.get_json()["error"])
            self.assertEqual(self.post(saved["P2"], RIGHT).status_code, 202)

    def two_shots_open(self):
        """Both members anchored in the first of three shots: two questions each."""
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 20, 40, 60))
        self.scan = test_cast.fake_scan({shot: [(LEFT, RED), (RIGHT, BLUE)] for shot in range(3)}, (0, 20, 40, 60))
        return {(q["member"], q["start"]): q for q in self.ask()["questions"]}

    def batch(self, *answers, by="agent"):
        said = []
        for question, answer in answers:
            if isinstance(answer, list):
                answer = next(c["n"] for c in question["candidates"] if c["box"] == answer)
            said.append({"id": question["id"], "answer": answer})
        found = self.client.post(self.url, headers=HOST, json={"answers": said, "by": by})
        return found.status_code, found.get_json()

    def test_answers_given_together_track_each_member_once(self):
        saved = self.two_shots_open()
        code, found = self.batch((saved["P1", 20], LEFT), (saved["P2", 20], RIGHT),
                                 (saved["P1", 40], LEFT), (saved["P2", 40], RIGHT))
        self.assertEqual(code, 202, found)
        self.assertEqual([r["id"] for r in found["runs"]], ["alpha", "beta"])
        self.assertEqual([r.get("error") for r in found["results"]], [None] * 4)
        self.assertEqual(job_runs.subject_pose.call_count, 2)
        for name in ("alpha", "beta"):
            self.assertEqual(len(self.memory[name]["subjectAnchors"]), 3)
        self.assertEqual(len(question_api.cast_history.read(self.scenes / f"{SCENE}.cast")), 4)

    def test_one_refused_answer_does_not_stop_the_others(self):
        saved = self.two_shots_open()
        code, found = self.batch((saved["P1", 20], LEFT), (saved["P2", 20], LEFT), (saved["P1", 20], RIGHT),
                                 ({"id": "last"}, "undo_last"), (saved["P2", 40], "not_here"))
        self.assertEqual(code, 202, found)
        errors = [r.get("error") for r in found["results"]]
        self.assertEqual((errors[0], errors[4]), (None, None))
        self.assertIn("P1", errors[1])                       # the body this same batch gave to P1
        self.assertIn("is closed", errors[2])
        self.assertIn("undo_last", errors[3])
        self.assertEqual([r["id"] for r in found["runs"]], ["alpha"])
        self.assertEqual(len(self.cast().said_absent()), 1)

    def test_answers_of_a_run_that_could_not_start_say_so(self):
        saved = self.two_shots_open()
        with mock.patch.object(track_api, "start_track", return_value=({"error": "busy"}, 409)):
            code, found = self.batch((saved["P1", 20], LEFT))
        self.assertEqual((code, found["runs"], found["results"][0]["error"]), (200, [], "busy"))
        self.assertEqual(question_api.cast_history.read(self.scenes / f"{SCENE}.cast"), [])

    def only_p1_to_see(self, level):
        """Shot 1 holds one person, who P1 has a mark on."""
        self.scan = test_cast.fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(LEFT, BLUE)]})
        self.memory["alpha"]["subjectAnchors"].append({**test_cast.anchor(40, LEFT), **level})

    def for_agent(self):
        self.client.get(self.url, headers=HOST)
        return self.client.get(self.url + "?for=agent", headers=HOST).get_json()

    def test_an_agent_is_not_asked_who_somebody_is_when_it_may_pick_nobody(self):
        self.only_p1_to_see({"confirmed": "agent"})
        found = self.for_agent()
        self.assertEqual((found["questions"], found["open"]), ([], 0))
        self.assertEqual([(t["label"], t["start"], t["end"], t["by"]) for t in found["taken"]], [("B", 30, 60, ["P1"])])
        everybody = self.ask()                  # a person may still pick over an agent's mark
        self.assertEqual([(q["member"], q["taken"]) for q in everybody["questions"]], [("P2", ["P1"])])
        self.assertNotIn("taken", everybody)

    def test_the_apps_own_mark_does_not_close_a_question(self):
        self.only_p1_to_see({"auto": True})
        found = self.for_agent()
        self.assertEqual([q["member"] for q in found["questions"]], ["P2"])
        self.assertNotIn("taken", found)

    def test_one_body_nobody_holds_keeps_the_question(self):
        self.only_p1_to_see({"confirmed": "agent"})
        self.scan = test_cast.fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(LEFT, BLUE), (RIGHT, RED)]})
        self.assertEqual([q["member"] for q in self.for_agent()["questions"]], ["P2"])


class WrongRigOfAJobOnDisk(WrongRigRun):
    """After a restart no job is in memory."""

    def setUp(self):
        super().setUp()
        folder = job_records.location(self.job)
        writer = cv2.VideoWriter(str(folder / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), MEDIA["fps"], (320, 200))
        for _ in range(MEDIA["frameCount"]):
            writer.write(np.full((200, 320, 3), 90, np.uint8))
        writer.release()
        (folder / "skeleton.moho").write_text("{}")
        job_records.save_meta(self.job)
        job_records.jobs.clear()

    def meta(self):
        return json.loads((job_records.location(self.job) / "meta.json").read_text())

    def test_the_run_is_given_the_closed_shot(self):
        found = self.answer("wrong")
        self.assertEqual(found.status_code, 202, found.get_json())
        self.assertEqual(self.closed(), [SHOT])
        self.assertEqual(self.meta()["absentShots"], [list(SHOT)])

    def test_a_restart_in_the_middle_of_the_run_keeps_it(self):
        with mock.patch.object(job_line.executor, "submit"):
            self.assertEqual(self.answer("wrong").status_code, 202)
        job_records.jobs.clear()
        self.assertEqual(self.meta().get("absentShots"), [list(SHOT)])
        self.assertEqual(job_records.get_job("alpha")["absentShots"], [list(SHOT)])

    def test_a_run_that_cannot_start_writes_nothing(self):
        with mock.patch.object(track_api, "start_track", return_value=({"error": "busy"}, 409)):
            self.assertEqual(self.answer("wrong").status_code, 409)
        self.assertNotIn("absentShots", self.meta())
        self.assertNotIn("absentShots", job_records.get_job("alpha"))

    # the job in memory is what the tests of the parent class look at
    test_the_shot_is_not_searched_again_and_stays_so_on_the_next_run = None
    test_a_mark_put_in_the_shot_opens_it_again = None
    test_a_persons_mark_stays = None
    test_a_box_given_on_another_frame_replaces_the_anchor_without_closing_the_shot = None
    test_the_only_anchor_is_not_taken_off_to_have_another_person_chosen = None
    test_a_run_that_cannot_start_leaves_nothing_behind = None


class OneBodyOneMember(SavedQuestions):
    """A mark newer than the holder's last run counts, whatever that run followed on its frame."""

    def setUp(self):
        super().setUp()
        for name, first, later in (("alpha", LEFT, None), ("beta", RIGHT, LEFT)):
            boxes = {frame: first for frame in range(30)}
            boxes.update({frame: later for frame in range(30, 60)} if later else {})
            JobCache(self.jobs / name / "preview.mp4").save_cuts((0, 30, 60))
            JobCache(self.jobs / name / "preview.mp4").save_track({0: [0, 0]}, boxes)

    def question(self):
        return {q["member"]: q for q in self.ask()["questions"]}

    def pick_right(self, question):
        return {"id": question["id"], "answer": next(c["n"] for c in question["candidates"] if c["box"] == RIGHT)}

    BETA_AT_RIGHT = {"id": "beta", "answer": "at", "frame": 40, "point": [230, 100]}

    def send(self, *items, by="agent"):
        body = {"answers": list(items), "by": by} if len(items) > 1 else {**items[0], "by": by}
        found = self.client.post(self.url, headers=HOST, json=body)
        return found.status_code, found.get_json()

    def test_shown_by_hand_then_picked_for_another_is_refused(self):
        asked = self.question()
        _code, found = self.send(self.BETA_AT_RIGHT, self.pick_right(asked["P1"]))
        self.assertEqual([("error" in r) for r in found["results"]], [False, True], found)

    def test_picked_then_shown_by_hand_for_another_is_refused(self):
        asked = self.question()
        _code, found = self.send(self.pick_right(asked["P1"]), self.BETA_AT_RIGHT)
        self.assertEqual([("error" in r) for r in found["results"]], [False, True], found)

    def test_a_persons_answer_on_that_body_is_not_shared(self):
        asked = self.question()
        self.assertEqual(self.send(self.BETA_AT_RIGHT, by="user")[0], 202)
        code, found = self.send(self.pick_right(asked["P1"]))
        self.assertEqual(code, 409, found)
        self.assertIn("P2", found["error"])

    def test_nor_while_the_holders_run_is_going(self):
        asked = self.question()
        with mock.patch.object(job_line.executor, "submit"):
            self.assertEqual(self.send(self.BETA_AT_RIGHT)[0], 202)
            code, found = self.send(self.pick_right(asked["P1"]))
        self.assertEqual(code, 409, found)

    def test_shown_by_hand_on_a_body_held_by_an_agent_is_refused(self):
        asked = self.question()
        self.assertEqual(self.send(self.pick_right(asked["P1"]))[0], 202)
        code, found = self.send(self.BETA_AT_RIGHT)
        self.assertEqual(code, 409, found)
        self.assertIn("P1", found["error"])

    # the parent's own tests run once, in the parent
    test_an_answer_leaves_the_other_question_and_its_numbers_as_they_were = None
    test_a_question_cut_differently_says_what_replaced_it = None
    test_an_answered_question_says_it_is_closed = None
    test_while_one_member_is_tracked_the_others_can_be_answered = None
    test_answers_given_together_track_each_member_once = None
    test_one_refused_answer_does_not_stop_the_others = None
    test_answers_of_a_run_that_could_not_start_say_so = None
    test_an_agent_is_not_asked_who_somebody_is_when_it_may_pick_nobody = None
    test_the_apps_own_mark_does_not_close_a_question = None
    test_one_body_nobody_holds_keeps_the_question = None


class PartlyStarted(SavedQuestions):
    def test_the_member_whose_run_raised_is_named_and_asked_again(self):
        saved = self.two_shots_open()
        real = track_api.start_track

        def start(job_id, payload):
            if job_id == "beta":
                raise RuntimeError("disk full")
            return real(job_id, payload)

        with mock.patch.object(track_api, "start_track", start):
            code, found = self.batch((saved["P1", 20], LEFT), (saved["P2", 20], RIGHT))
        self.assertEqual(code, 202, found)
        self.assertEqual([r["id"] for r in found["runs"]], ["alpha"])
        self.assertEqual([(m["id"], m["name"]) for m in found["notStarted"]], [("beta", "B")])
        self.assertEqual(sorted(found["results"][1]), ["error", "id"])
        self.assertEqual([e["job"] for e in question_api.cast_history.read(self.scenes / f"{SCENE}.cast")], ["alpha"])
        self.assertIn(saved["P2", 20]["id"], [q["id"] for q in self.ask()["questions"]])

    test_an_answer_leaves_the_other_question_and_its_numbers_as_they_were = None
    test_a_question_cut_differently_says_what_replaced_it = None
    test_an_answered_question_says_it_is_closed = None
    test_while_one_member_is_tracked_the_others_can_be_answered = None
    test_answers_given_together_track_each_member_once = None
    test_one_refused_answer_does_not_stop_the_others = None
    test_answers_of_a_run_that_could_not_start_say_so = None
    test_an_agent_is_not_asked_who_somebody_is_when_it_may_pick_nobody = None
    test_the_apps_own_mark_does_not_close_a_question = None
    test_one_body_nobody_holds_keeps_the_question = None


class OnlyOverruledLeft(SavedQuestions):
    """alpha's mark of shot 0 is on the body a person gave to beta: no run uses it."""

    def setUp(self):
        super().setUp()
        for name in ("alpha", "beta"):
            JobCache(self.jobs / name / "preview.mp4").save_cuts((0, 30, 60))
            JobCache(self.jobs / name / "preview.mp4").save_track({0: [0, 0]}, {f: LEFT for f in range(60)})
        self.memory["beta"]["subjectAnchors"] = [test_cast.anchor(0, LEFT)]
        self.memory["alpha"]["subjectAnchors"] = [test_cast.anchor(0, LEFT, auto=True),
                                                  test_cast.anchor(40, RIGHT, auto=True)]
        (self.jobs / "beta" / "meta.json").write_text(json.dumps(self.memory["beta"]))

    def test_the_last_usable_mark_is_not_taken_off(self):
        queue = {"visible_ratio": 1., "tasks": [], "checks": [check(40)]}
        with mock.patch.object(job_runs.agent_queue, "cached", return_value=queue):
            found = self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": {"c1": "wrong"}})
        self.assertEqual(found.status_code, 409, found.get_json())
        job_runs.subject_pose.assert_not_called()

    def test_a_run_left_with_no_usable_mark_does_not_choose_somebody(self):
        job = self.memory["alpha"]
        job["absentShots"] = [[30, 60]]
        job["subjectAnchors"] = [test_cast.anchor(0, LEFT, auto=True)]
        found = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "by": "agent", "anchors": [{"frame": 0, "points": job["subjectAnchors"][0]["points"],
                                                           "box": LEFT}],
            "anchorsVersion": request_book.version_of(job)})
        self.assertEqual(found.status_code, 202, found.get_json())
        given = job_runs.subject_pose.call_args
        self.assertEqual((given.args[2], given.kwargs.get("closed")), ({}, [(30, 60)]))
        self.assertEqual(job["absentShots"], [[30, 60]])

    test_an_answer_leaves_the_other_question_and_its_numbers_as_they_were = None
    test_a_question_cut_differently_says_what_replaced_it = None
    test_an_answered_question_says_it_is_closed = None
    test_while_one_member_is_tracked_the_others_can_be_answered = None
    test_answers_given_together_track_each_member_once = None
    test_one_refused_answer_does_not_stop_the_others = None
    test_answers_of_a_run_that_could_not_start_say_so = None
    test_an_agent_is_not_asked_who_somebody_is_when_it_may_pick_nobody = None
    test_the_apps_own_mark_does_not_close_a_question = None
    test_one_body_nobody_holds_keeps_the_question = None


class Reply(io.BytesIO):
    def __init__(self, found):
        super().__init__(found.data)
        self.headers, self.status = found.headers, found.status_code


class RemedyOfAnUnaskedShot(SavedQuestions):
    """The commands printed for a shot not asked about, run as printed against the server."""

    def setUp(self):
        super().setUp()

        def urlopen(request, timeout=None):
            parts = urlsplit(request.full_url)
            found = self.client.open(parts.path + (f"?{parts.query}" if parts.query else ""), headers=HOST,
                                     method=request.get_method(), data=request.data,
                                     content_type=request.headers.get("Content-type"))
            if found.status_code >= 400:
                raise HTTPError(request.full_url, found.status_code, "no", {}, io.BytesIO(found.data))
            return Reply(found)

        for name, value in (("urlopen", urlopen), ("OUT", self.root / "out"), ("POLL_SECONDS", 0),
                            ("PATIENCE", None), ("WAITS", False)):
            patch = mock.patch.object(rigctl_server, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_cli(self, *argv):
        out, code = io.StringIO(), 0
        with mock.patch("sys.argv", ["rigctl", *argv]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            try:
                rigctl.main()
            except SystemExit as error:
                code = error.code
                print(code)
        return out.getvalue(), code

    def printed(self, level):
        self.only_p1_to_see(level)
        self.client.get(self.url, headers=HOST)
        said, code = self.run_cli("cast", SCENE)
        self.assertEqual(code, 3, said)
        return said, [shlex.split(found) for found in re.findall(r"`rigctl\.py ([^`]*)`", said)]

    def marks(self):
        return {a["frame"]: a["points"][0] for a in self.memory["alpha"]["subjectAnchors"]}

    def taken(self):
        return self.client.get(self.url + "?for=agent", headers=HOST).get_json().get("taken", [])

    def test_moving_the_agents_mark_brings_the_question_back(self):
        _said, commands = self.printed({"confirmed": "agent"})
        move = next(c for c in commands if "at" in c)
        move[move.index("--at") + 1] = "40:230,100"
        said, _code = self.run_cli(*move, "--no-wait")
        self.assertEqual(self.marks()[40], [230, 100], said)

    def test_taking_the_agents_mark_off_brings_the_question_back(self):
        _said, commands = self.printed({"confirmed": "agent"})
        said, _code = self.run_cli(*next(c for c in commands if c[0] == "track"), "--no-wait")
        self.assertEqual(sorted(self.marks()), [0], said)
        self.assertEqual(self.taken(), [])

    def test_saying_the_member_is_not_there_closes_it(self):
        _said, commands = self.printed({"confirmed": "agent"})
        said, _code = self.run_cli(*next(c for c in commands if "not_here" in c), "--no-wait")
        self.assertEqual(self.taken(), [], said)
        self.assertEqual(len(self.cast().said_absent()), 1)

    def test_a_persons_mark_gets_no_command_that_changes_it(self):
        # a shot where a person holds every body has no question at all: the lines are tried on their own
        lines = "\n".join(rig_route_words.taken_lines(SCENE, [{
            "id": "q", "label": "B", "start": 30, "end": 60, "by": ["P1"],
            "marks": [{"member": "P1", "label": "A", "job": "alpha", "frame": 40, "by": "user", "only": False}]}]))
        self.assertIn("a person's", lines)
        self.assertNotRegex(lines, r"cast-answer \S+ alpha at|rigctl\.py track")

    def test_an_agent_cannot_change_a_persons_mark_with_either_command(self):
        self.only_p1_to_see({})
        self.client.get(self.url, headers=HOST)
        before = self.marks()
        self.run_cli("cast-answer", SCENE, "alpha", "at", "--at", "40:230,100", "--no-wait")
        self.run_cli("track", "alpha", "--remove", "40", "--keep-auto", "--no-wait")
        self.assertEqual(self.marks(), before)

    test_an_answer_leaves_the_other_question_and_its_numbers_as_they_were = None
    test_a_question_cut_differently_says_what_replaced_it = None
    test_an_answered_question_says_it_is_closed = None
    test_while_one_member_is_tracked_the_others_can_be_answered = None
    test_answers_given_together_track_each_member_once = None
    test_one_refused_answer_does_not_stop_the_others = None
    test_answers_of_a_run_that_could_not_start_say_so = None
    test_an_agent_is_not_asked_who_somebody_is_when_it_may_pick_nobody = None
    test_the_apps_own_mark_does_not_close_a_question = None
    test_one_body_nobody_holds_keeps_the_question = None


class BatchWhoseRunsFailed(SavedQuestions):
    """The card was full: every answer of the batch stays listed, with the way to give it again."""

    def fail(self, by):
        saved = self.two_shots_open()
        job_runs.subject_pose.side_effect = card.CardBusy("Another program still holds the graphics card.")
        code, found = self.batch((saved["P1", 20], LEFT), (saved["P1", 40], LEFT), (saved["P2", 20], RIGHT), by=by)
        self.assertEqual(code, 202, found)
        for name in ("alpha", "beta"):
            self.assertEqual(len(self.memory[name]["subjectAnchors"]), 1, "nothing was stored")
        job_runs.subject_pose.side_effect = None
        return self.ask()["failedPicks"]

    def test_a_persons_answers_are_all_listed_as_theirs(self):
        failed = self.fail("user")
        self.assertEqual(sorted((p["label"], p["start"]) for p in failed), [("A", 20), ("A", 40), ("B", 20)])
        self.assertTrue(all("ask" in p and "repeat" not in p and p["by"] == "user" for p in failed), failed)
        self.assertEqual({p["error"] for p in failed}, {"Another program still holds the graphics card."})

    def test_an_agents_answers_come_with_the_command_that_gives_the_same_pick(self):
        failed = self.fail("agent")
        self.assertEqual(len(failed), 3, failed)
        for pick in failed:
            _command, _scene, question, number = pick["repeat"].split()
            found = self.client.post(self.url, headers=HOST, json={"id": question, "answer": int(number)})
            self.assertEqual(found.status_code, 202, found.get_json())
        self.assertNotIn("failedPicks", self.ask())
        for name, count in (("alpha", 3), ("beta", 2)):
            anchors = self.memory[name]["subjectAnchors"]
            self.assertEqual(len(anchors), count)
            self.assertTrue(all("box" in a for a in anchors), anchors)   # the pick, not a point alone

    def test_they_are_still_listed_after_a_restart(self):
        self.fail("user")
        for job in self.memory.values():
            job.pop("error", None)          # what a restart forgets
            job["status"] = "complete"
        self.assertEqual(len(self.ask()["failedPicks"]), 3)

    test_an_answer_leaves_the_other_question_and_its_numbers_as_they_were = None
    test_a_question_cut_differently_says_what_replaced_it = None
    test_an_answered_question_says_it_is_closed = None
    test_while_one_member_is_tracked_the_others_can_be_answered = None
    test_answers_given_together_track_each_member_once = None
    test_one_refused_answer_does_not_stop_the_others = None
    test_answers_of_a_run_that_could_not_start_say_so = None
    test_an_agent_is_not_asked_who_somebody_is_when_it_may_pick_nobody = None
    test_the_apps_own_mark_does_not_close_a_question = None
    test_one_body_nobody_holds_keeps_the_question = None


if __name__ == "__main__":
    unittest.main()

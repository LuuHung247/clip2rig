"""An agent points at the members of a scene before they are tracked
(GET and POST /api/scenes/{id}/point). The tracker is a stand-in."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import (
    webapp, job_records, job_line, run_files, check_runs, job_runs, frames_api, point_check_api,
)
from clip2rig.job_cache import AGENT, PERSON, JobCache, trust
from clip2rig.tracking import point_pictures, pointing, sam_tracking, subject_tracking, detectors
from clip2rig.tracking.main_choice import NobodyLeft
from tests.test_cast import HOST, LEFT, MEDIA, RIGHT, anchor
from tools import rigctl, rigctl_server

# boxes of LEFT and RIGHT in 0..100 of a 320x200 frame
LEFT_100, RIGHT_100 = [6.25, 10, 25, 90], [62.5, 10, 81.25, 90]


def seen(box, *numbers, **more):
    return {"seen": [[n, *box, True] for n in numbers], "sure": True, **more}


NOWHERE = {"seen": [], "sure": True}


class Base(unittest.TestCase):
    """Two declared members, uploaded and never tracked. Shots 0-30 and 30-60."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        self.memory, self.ran = {}, []
        for patch in (*(mock.patch.object(module, name, value) for module, name, value in (
                (webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes), (job_records, "jobs", self.memory), (job_line, "cast_scans", {}),
                (frames_api, "shot_searches", {}), (run_files, "warm_motion", mock.Mock()), (check_runs, "check_outputs", mock.Mock()),
                (point_check_api, "found_bodies", mock.Mock(return_value=None)),
                (check_runs, "check_scene", mock.Mock()), (job_runs, "subject_pose", self.follow), (job_runs, "export_rig", self.write_rig))),
                      mock.patch.object(job_line.executor, "submit", lambda run, *a: run(*a))):
            patch.start()
            self.addCleanup(patch.stop)
        for name in ("alpha", "beta"):
            self.add_job(name)
        self.client = webapp.app.test_client()
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "by": "user", "members": [
            {"job": "alpha", "label": "A", "marks": [{"frame": 0, "box": LEFT}]},
            {"job": "beta", "label": "B", "marks": [{"frame": 0, "box": RIGHT}]}]})
        self.assertEqual(made.status_code, 201, made.get_json())
        self.scene = made.get_json()["id"]
        self.url = f"/api/scenes/{self.scene}/point"

    def add_job(self, name, status="ready"):
        folder = self.jobs / name
        folder.mkdir(parents=True)
        writer = cv2.VideoWriter(str(folder / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 200))
        for _ in range(60):
            writer.write(np.full((200, 320, 3), 90, np.uint8))
        writer.release()
        self.memory[name] = {"id": name, "name": name, "status": status, "media": dict(MEDIA), "createdAt": 1}
        job_records.save_meta(self.memory[name])

    def follow(self, video, media, marks, report, reviewed_boxes, search_unmarked, held, **options):
        self.ran.append({"job": video.parent.name, "marks": dict(marks), "boxes": dict(reviewed_boxes), **options})
        JobCache(video).save_cuts((0, 30, 60))
        if not marks:
            raise NobodyLeft("nobody")
        return marks, None, [30], [], None, None

    def write_rig(self, folder, media, marks, *unused, ready=None, absent=None):
        (folder / "rig.json").write_text(json.dumps({"method": "m", "cuts": [30], "frames": []}))
        (folder / "skeleton.moho").write_bytes(b"x")

    def cuts_found(self, cuts=(0, 30, 60)):
        return mock.patch.object(job_records.review, "job_cuts", return_value=list(cuts))

    def look(self, cuts=(0, 30, 60), **query):
        with self.cuts_found(cuts):
            found = self.client.get(self.url, headers=HOST, query_string=query)
        return found.get_json()

    def say(self, answers, look=True, **more):
        """The answers, and unless look=False the "right" an agent's still need before anything is done."""
        first = self.send({"version": self.look()["version"], "answers": answers, **more})
        return self.looked(first, more) if look else first

    def looked(self, first, more, cuts=(0, 30, 60)):
        if first.status_code >= 300 or not first.get_json().get("toCheck"):
            return first
        second = self.confirm(cuts=cuts, **({"run": more["run"]} if "run" in more else {}))
        if second.status_code >= 300:
            return second
        said = {**second.get_json(), **{key: first.get_json()[key] for key in ("recorded", "ignored")}}
        return mock.Mock(status_code=second.status_code, get_json=lambda: said)

    def send(self, body, cuts=(0, 30, 60)):
        with self.cuts_found(cuts):
            return self.client.post(self.url, headers=HOST, json=body)

    def check(self, cuts=(0, 30, 60), **query):
        with self.cuts_found(cuts):
            return self.client.get(f"{self.url}/check", headers=HOST, query_string=query).get_json()

    def confirm(self, checked=None, cuts=(0, 30, 60), **more):
        found = self.check(cuts)
        if checked is None:
            checked = {shot: {"code": said["code"], "right": True, "nobody": True}
                       for shot, said in found["shots"].items()}
        return self.send({"version": found["version"], "checked": checked, "by": "agent", **more}, cuts)

    def both(self, shot0=None, shot1=None):
        same = {"P1": seen(LEFT_100, 1, 2, 3), "P2": seen(RIGHT_100, 1, 2, 3)}
        return {"0": shot0 or same, "1": shot1 or same}

    def anchors(self, name):
        return {a["frame"]: (trust(a), a.get("box")) for a in self.memory[name].get("subjectAnchors") or []}


class DeclareTest(Base):
    def test_a_scene_takes_uploaded_members_and_keeps_their_marks_as_a_persons(self):
        self.assertEqual(self.anchors("alpha"), {0: (PERSON, LEFT)})
        self.assertEqual(self.memory["alpha"]["status"], "ready")

    def test_a_member_nobody_marked_and_never_tracked_is_refused(self):
        self.add_job("gamma")
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "members": [{"job": "gamma"}]})
        self.assertEqual(made.status_code, 400)

    def test_marks_an_agent_declares_are_an_agents(self):
        self.add_job("gamma")
        self.client.post("/api/scenes", headers=HOST, json={"name": "n", "members": [
            {"job": "gamma", "marks": [{"frame": 3, "box": LEFT}]}]})
        self.assertEqual(self.anchors("gamma"), {3: (AGENT, LEFT)})

    def test_marks_say_which_rate_they_count_while_it_can_change(self):
        self.add_job("gamma")
        self.memory["gamma"]["media"]["rateGeneration"] = 1
        member = {"job": "gamma", "marks": [{"frame": 0, "box": LEFT}]}
        for fps, code in ((None, 400), (20., 400), (10., 201)):
            made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "members": [member], "fps": fps})
            self.assertEqual(made.status_code, code, fps)

    def test_an_uploading_job_is_refused(self):
        self.add_job("gamma", status="preparing")
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "members": [
            {"job": "gamma", "marks": [{"frame": 0, "box": LEFT}]}]})
        self.assertEqual(made.status_code, 400)

    def test_the_cast_is_not_asked_about_before_every_member_has_a_rig(self):
        found = self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json()
        self.assertEqual((found["questions"], found["notRigged"]), ([], ["P1", "P2"]))


class AskTest(Base):
    def test_gives_the_frozen_task_and_one_picture_per_shot(self):
        found = self.look()
        self.assertEqual((found["status"], found["open"], found["total"]), ("ready", 2, 2))
        self.assertEqual(found["task"], point_pictures.TASK + point_pictures.MORE)
        self.assertEqual([(s["shot"], s["frames"]) for s in found["shots"]], [(0, [5, 15, 25]), (1, [35, 45, 55])])
        for url in (found["references"], found["shots"][1]["picture"]):
            picture = self.client.get(url, headers=HOST)
            self.assertEqual((picture.status_code, picture.mimetype), (200, "image/jpeg"), url)

    def test_a_long_film_comes_in_calls(self):
        found = self.look(limit=1)
        self.assertEqual(([s["shot"] for s in found["shots"]], found["open"]), ([0], 2))
        self.say({"0": self.both()["0"]})
        found = self.look(limit=1)
        self.assertEqual(([s["shot"] for s in found["shots"]], found["open"]), ([1], 1))

    def test_cuts_are_found_on_the_job_line_first(self):
        with mock.patch.object(job_records.review, "job_cuts", return_value=None), \
                mock.patch.object(job_records.review, "find_cuts") as find:
            found = self.client.get(self.url, headers=HOST).get_json()
        self.assertEqual((found["status"], found["detail"]), ("running", "cuts"))
        find.assert_called_once()


class AnswerTest(Base):
    def test_a_cut_search_the_check_started_can_be_called_off(self):
        queue = []
        with mock.patch.object(job_records.review, "job_cuts", return_value=None), \
                mock.patch.object(job_line.executor, "submit", lambda run, *args: queue.append((run, args))), \
                mock.patch.dict(frames_api.shot_tickets, clear=True):
            self.client.get(f"{self.url}/check", headers=HOST)
            said = self.client.delete("/api/videos/alpha/shots", headers=HOST)
        self.assertEqual((said.status_code, len(queue)), (200, 1))
        with mock.patch.object(job_records.review, "find_cuts") as find:
            queue[0][0](*queue[0][1])
        find.assert_not_called()

    def test_each_box_becomes_an_agents_anchor_and_a_persons_shot_is_left_alone(self):
        answered = self.say(self.both())
        self.assertEqual(answered.status_code, 202, answered.get_json())
        self.assertEqual(answered.get_json()["started"], ["P1", "P2"])
        self.assertEqual(answered.get_json()["kept"], [{"member": "P1", "shot": 0}, {"member": "P2", "shot": 0}])
        self.assertEqual(self.anchors("alpha"), {0: (PERSON, LEFT), 35: (AGENT, LEFT), 45: (AGENT, LEFT),
                                                 55: (AGENT, LEFT)})
        self.assertEqual([run["closed"] for run in self.ran], [[(0, 30), (30, 60)]] * 2)
        self.assertEqual(self.ran[0]["boxes"][45], LEFT)

    def test_nothing_runs_before_every_shot_is_answered_unless_asked(self):
        first = {"1": self.both()["1"]}
        self.assertEqual(self.say(first).get_json()["open"], 1)
        self.assertEqual(self.ran, [])
        self.assertEqual(self.say({}, run=True).status_code, 202)
        self.assertEqual([run["closed"] for run in self.ran], [[(30, 60)]] * 2)

    def test_run_gives_a_marked_member_without_a_rig_one_from_their_marks(self):
        """Every answer about them a question: `track JOB` would still follow their marks, and so does run."""
        self.add_job("gamma")
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "by": "agent", "members": [
            {"job": "gamma", "marks": [{"frame": 3, "box": LEFT}]}]})
        self.url = f"/api/scenes/{made.get_json()['id']}/point"
        marked = self.anchors("gamma")
        unsure = {"0": {"P1": seen(LEFT_100, 1, sure=False)}}
        self.assertEqual(self.say(unsure).get_json()["started"], [])
        self.assertEqual(self.ran, [])
        done = self.say({}, run=True)
        self.assertEqual((done.status_code, done.get_json()["started"]), (202, ["P1"]), done.get_json())
        self.assertEqual(sorted(self.ran[-1]["marks"]), sorted(marked))
        self.assertEqual(self.anchors("gamma"), marked)         # nothing added, moved or dropped

    def test_answers_that_are_all_questions_still_leave_a_marked_member_a_rig(self):
        self.add_job("gamma")
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "by": "agent", "members": [
            {"job": "gamma", "marks": [{"frame": 3, "box": LEFT}]}]})
        self.url = f"/api/scenes/{made.get_json()['id']}/point"
        done = self.say({shot: {"P1": seen(LEFT_100, 1, sure=False)} for shot in ("0", "1")})
        self.assertEqual((done.status_code, done.get_json()["started"]), (202, ["P1"]), done.get_json())
        self.assertEqual(sorted(self.ran[-1]["marks"]), [3])
        self.assertEqual(list(self.anchors("gamma")), [3])

    def agents_own(self):
        """A member marked by an agent only, and tracked from a sure answer."""
        self.add_job("gamma")
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "by": "agent", "members": [
            {"job": "gamma", "marks": [{"frame": 3, "box": LEFT}]}]})
        self.url = f"/api/scenes/{made.get_json()['id']}/point"
        both = {shot: {"P1": seen(LEFT_100, 1, 2, 3)} for shot in ("0", "1")}
        self.assertEqual(self.say(both).get_json()["started"], ["P1"])
        return self.anchors("gamma")

    def test_answers_that_give_no_anchor_keep_the_rig_a_member_has(self):
        before, ran = self.agents_own(), len(self.ran)
        unsure = {shot: {"P1": seen(LEFT_100, 1, sure=False)} for shot in ("0", "1")}
        for answers, more in ((unsure, {}), ({}, {"run": True})):
            done = self.say(answers, **more).get_json()
            self.assertEqual(done["started"], [])
            self.assertEqual(done["kept"], [{"member": "P1", "why": "no sure answer"}])
            self.assertEqual(done["unrun"], [])            # nothing to send again
            self.assertEqual([q["member"] for q in done["questions"]], ["P1", "P1"])
        self.assertEqual(len(self.ran), ran)
        self.assertEqual(self.anchors("gamma"), before)

    def test_not_there_in_one_shot_and_unsure_in_the_other_keeps_the_rig_too(self):
        before = self.agents_own()
        done = self.say({"0": {"P1": NOWHERE}, "1": {"P1": seen(LEFT_100, 1, sure=False)}}).get_json()
        self.assertEqual((done["started"], done["unrun"]), ([], []))
        self.assertEqual(self.anchors("gamma"), before)

    def test_not_there_in_every_shot_does_empty_the_rig(self):
        self.agents_own()
        done = self.say({"0": {"P1": NOWHERE}, "1": {"P1": NOWHERE}}).get_json()
        self.assertEqual(done["started"], ["P1"])
        self.assertEqual(self.anchors("gamma"), {})

    def test_not_in_the_shot_and_only_on_a_screen_give_no_rig_and_no_search(self):
        answers = self.both(shot1={"P1": NOWHERE, "P2": seen(RIGHT_100, 1, screen=True)})
        self.assertEqual(self.say(answers).status_code, 202)
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            self.assertEqual(self.anchors(name), {0: (PERSON, box)})
        self.assertEqual(self.client.get("/api/videos/alpha", headers=HOST).get_json()["agentNotHere"], [[30, 60]])
        self.assertEqual(self.client.get("/api/videos/beta", headers=HOST).get_json()["agentNotHere"], [[30, 60]])

    def test_a_member_in_no_shot_is_given_an_empty_rig_and_nobody_is_chosen_for_them(self):
        self.add_job("gamma", status="complete")
        self.memory["gamma"]["subjectAnchors"] = [anchor(35, LEFT, auto=True)]
        self.client.put(f"/api/scenes/{self.scene}", headers=HOST, json={"by": "user", "members": [
            {"job": "alpha"}, {"job": "beta"}, {"job": "gamma"}]})
        self.memory["beta"]["subjectAnchors"].append({**anchor(31, LEFT), "confirmed": "agent"})
        with mock.patch.object(pointing, "references", return_value=[
                {"id": "P1", "marks": [{"frame": 0, "box": LEFT}]}]), \
                mock.patch.object(point_pictures, "references"):
            answered = self.say({shot: {"P1": seen(LEFT_100, 2), "P2": NOWHERE, "P3": NOWHERE}
                                 for shot in ("0", "1")})
        self.assertEqual(answered.status_code, 202, answered.get_json())
        self.assertEqual(self.anchors("gamma"), {})
        self.assertEqual([run["marks"] for run in self.ran if run["job"] == "gamma"], [{}])

    def test_the_tracker_chooses_nobody_for_a_pointed_member_without_an_anchor(self):
        with mock.patch.object(detectors, "models", return_value=(None, None)), \
                mock.patch.object(subject_tracking.transitions, "shot_starts", return_value=[0, 30, 60]):
            with self.assertRaises(NobodyLeft):
                subject_tracking.track_subject(self.jobs / "alpha" / "preview.mp4", MEDIA, {}, None,
                                               lambda *a: None, closed=[(0, 30)])

    def test_a_persons_anchor_is_never_changed_by_an_agent(self):
        self.say(self.both())
        self.memory["alpha"]["subjectAnchors"] = [
            {**a, "confirmed": "user"} if a["frame"] == 45 else a for a in self.memory["alpha"]["subjectAnchors"]]
        before = self.anchors("alpha")
        answered = self.say(self.both(shot1={"P1": NOWHERE, "P2": NOWHERE})).get_json()
        self.assertIn({"member": "P1", "shot": 1}, answered["kept"])
        self.assertEqual(self.anchors("alpha"), before)
        self.assertEqual(self.anchors("beta"), {0: (PERSON, RIGHT)})

    def test_the_same_answer_again_runs_nothing(self):
        self.say(self.both())
        self.ran.clear()
        self.assertEqual(self.say(self.both()).get_json()["started"], [])
        self.assertEqual(self.ran, [])

    def test_a_narrow_box_is_widened_to_what_an_anchor_may_be(self):
        self.say(self.both(shot1={"P1": seen([50, 10, 51, 90], 2), "P2": NOWHERE}))
        self.assertEqual(self.memory["alpha"]["status"], "complete")
        box = self.anchors("alpha")[45][1]
        self.assertEqual(box[2] - box[0], 12)

    def test_refuses_what_it_cannot_read(self):
        good = self.both()
        for answers in ({"7": good["0"]}, {"0": {"P1": NOWHERE}}, {"0": {**good["0"], "P9": NOWHERE}},
                        {"0": {"P1": seen([30, 10, 20, 90], 1), "P2": NOWHERE}},
                        {"0": {"P1": seen(LEFT_100, 4), "P2": NOWHERE}},
                        {"0": {"P1": seen(LEFT_100, 1, 1), "P2": NOWHERE}}):
            self.assertEqual(self.say(answers).status_code, 400, answers)
        self.assertEqual(self.ran, [])
        self.assertEqual(self.look()["open"], 2)

    def test_refuses_answers_to_other_pictures(self):
        with self.cuts_found():
            found = self.client.post(self.url, headers=HOST, json={"version": "old", "answers": self.both()})
        self.assertEqual(found.status_code, 409)
        version = self.look()["version"]
        for job in self.memory.values():
            job["media"]["fps"] = 20.
        with self.cuts_found():
            found = self.client.post(self.url, headers=HOST, json={"version": version, "answers": self.both()})
        self.assertEqual(found.status_code, 409)

    def test_refuses_while_a_member_is_tracked(self):
        version = self.look()["version"]
        self.memory["beta"]["status"] = "running"
        with self.cuts_found():
            found = self.client.post(self.url, headers=HOST, json={"version": version, "answers": self.both()})
        self.assertEqual(found.status_code, 409)

    def test_the_answer_can_be_undone(self):
        self.say(self.both(shot1={"P1": NOWHERE, "P2": seen(RIGHT_100, 1)}))
        self.ran.clear()
        cast_url = f"/api/scenes/{self.scene}/cast"
        for _ in range(2):
            undone = self.client.post(cast_url, headers=HOST, json={"id": "", "answer": "undo_last"})
            self.assertEqual(undone.status_code, 202, undone.get_json())
        self.assertEqual(self.anchors("alpha"), {0: (PERSON, LEFT)})
        self.assertEqual(self.anchors("beta"), {0: (PERSON, RIGHT)})
        self.assertNotIn("agentNotHere", self.client.get("/api/videos/alpha", headers=HOST).get_json())
        self.assertEqual([run.get("closed") for run in self.ran], [None, None])
        self.assertEqual(self.look()["open"], 2)


class QuestionTest(Base):
    """What the agent is not sure of, or gives to two members, waits for a person."""

    def doubted(self):
        return self.say(self.both(shot1={"P1": seen(LEFT_100, 2, sure=False), "P2": seen(RIGHT_100, 2)})).get_json()

    def asked(self, found):
        return [(q["shot"], q["member"], q["why"]) for q in found["questions"]]

    def scene_questions(self):
        return self.asked({"questions": [], **self.client.get(f"/api/scenes/{self.scene}", headers=HOST).get_json()})

    def test_an_unsure_answer_is_not_applied_and_waits_for_a_person(self):
        said = self.doubted()
        self.assertEqual(self.asked(said), [(1, "P1", "unsure")])
        self.assertEqual(self.anchors("alpha"), {0: (PERSON, LEFT)})
        self.assertEqual(self.ran[0]["closed"], [(0, 30), (30, 60)])
        found = self.look()
        self.assertEqual((found["open"], self.asked(found)), (0, [(1, "P1", "unsure")]))
        picture = self.client.get(found["questions"][0]["picture"], headers=HOST)
        self.assertEqual((picture.status_code, picture.mimetype), (200, "image/jpeg"))
        self.assertEqual(self.scene_questions(), [(1, "P1", "unsure")])
        cast_view = self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json()
        self.assertEqual(cast_view["asked"], ["1:P1"])

    def test_an_unsure_not_there_is_a_question_too(self):
        said = self.say(self.both(shot1={"P1": {"seen": [], "sure": False}, "P2": seen(RIGHT_100, 2)})).get_json()
        self.assertEqual(self.asked(said), [(1, "P1", "unsure")])
        self.assertNotIn("agentNotHere", self.client.get("/api/videos/alpha", headers=HOST).get_json())

    def test_an_agent_cannot_confirm_its_own_unsure_answer(self):
        self.doubted()
        self.ran.clear()
        again = self.say(self.both(shot1={"P1": seen(LEFT_100, 2), "P2": seen(RIGHT_100, 2)})).get_json()
        self.assertEqual((self.asked(again), again["started"]), ([(1, "P1", "unsure")], []))
        refused = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": [anchor(0, LEFT), anchor(45, LEFT)], "by": "agent",
            "anchorsVersion": self.client.get("/api/videos/alpha", headers=HOST).get_json()["anchorsVersion"]})
        self.assertEqual(refused.status_code, 409, refused.get_json())
        confirm = self.say({}, confirm=[{"shot": 1, "member": "P1"}], by="agent")
        self.assertEqual(confirm.status_code, 400)
        self.assertEqual(self.anchors("alpha"), {0: (PERSON, LEFT)})

    def test_a_person_confirms_the_box(self):
        self.doubted()
        said = self.say({}, confirm=[{"shot": 1, "member": "P1"}], by="user")
        self.assertEqual(said.status_code, 202, said.get_json())
        self.assertEqual(said.get_json()["questions"], [])
        self.assertEqual(self.anchors("alpha")[45], (PERSON, LEFT))

    def test_two_members_on_one_body_both_wait_even_when_sure(self):
        said = self.say(self.both(shot1={"P1": seen(LEFT_100, 2), "P2": seen(LEFT_100, 2)})).get_json()
        self.assertEqual(self.asked(said), [(1, "P1", "same_body"), (1, "P2", "same_body")])
        first = said["questions"][0]
        self.assertEqual((first["with"], first["metBy"], 30 <= first["frame"] < 60), ("P2", "given", True))
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            self.assertEqual(self.anchors(name), {0: (PERSON, box)})

    def test_bodies_that_only_lean_on_each_other_are_two(self):
        said = self.say(self.both(shot1={"P1": seen([10, 10, 40, 90], 2), "P2": seen([25, 10, 55, 90], 2)})).get_json()
        self.assertEqual(said["questions"], [])

    def test_a_persons_mark_wins_over_a_box_on_the_same_body(self):
        self.memory["alpha"]["subjectAnchors"].append(anchor(45, LEFT))
        said = self.say(self.both(shot1={"P1": seen(LEFT_100, 2), "P2": seen(LEFT_100, 2)})).get_json()
        self.assertEqual(self.asked(said), [(1, "P2", "same_body")])
        self.assertEqual(self.anchors("alpha")[45], (PERSON, LEFT))

    def test_a_persons_answer_is_not_replaced_by_an_agent(self):
        self.say(self.both(shot1={"P1": NOWHERE, "P2": seen(RIGHT_100, 2)}), by="user")
        self.say(self.both())
        self.assertNotIn(45, self.anchors("alpha"))

    def test_two_follows_that_end_on_one_body_both_wait(self):
        def on_one_body(folder, media, marks, *unused, **more):
            self.write_rig(folder, media, marks)
            cache = JobCache(folder / "preview.mp4")
            box = LEFT if folder.name == "alpha" else RIGHT
            cache.save_track(marks, {t: box if t < 30 else LEFT for t in range(60)})

        with mock.patch.object(job_runs, "export_rig", on_one_body):
            said = self.say(self.both())
        self.assertEqual(said.status_code, 202)
        found = self.look()
        self.assertEqual(self.asked(found), [(1, "P1", "same_body"), (1, "P2", "same_body")])
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            self.assertEqual(self.anchors(name), {0: (PERSON, box)})
        self.assertEqual(self.ran[-1]["closed"], [(0, 30), (30, 60)])

    def test_a_follow_held_for_a_question_is_checked_once_its_questions_are_written(self):
        for name in ("gamma", "delta"):
            self.add_job(name)
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "n", "by": "agent", "members": [
            {"job": "gamma", "marks": [{"frame": 3, "box": LEFT}]},
            {"job": "delta", "marks": [{"frame": 3, "box": RIGHT}]}]})
        self.scene = made.get_json()["id"]
        self.url = f"/api/scenes/{self.scene}/point"

        def on_one_body(folder, media, marks, *unused, **more):
            self.write_rig(folder, media, marks)
            JobCache(folder / "preview.mp4").save_track(marks, {t: LEFT for t in range(60)})

        with mock.patch.object(job_runs, "export_rig", on_one_body):
            self.assertEqual(self.say(self.both()).status_code, 202)
        held = {name: self.anchors(name) for name in ("gamma", "delta")}
        found = self.look()
        self.assertEqual(len(found["questions"]), 4)
        self.assertEqual({q["why"] for q in found["questions"]}, {"same_body"})
        # the rigs stay as they are and nothing is waiting to be tracked: only the questions are left
        self.assertFalse(found["followUnchecked"])
        ran = len(self.ran)
        again = self.say({}, run=True).get_json()
        self.assertEqual((again["started"], again["unrun"], again["followUnchecked"]), ([], [], False))
        self.assertEqual(len(self.ran), ran)
        self.assertEqual({name: self.anchors(name) for name in held}, held)

    def test_undo_does_not_let_an_agent_answer_its_unsure_shot_again(self):
        self.doubted()
        for _ in range(2):
            self.client.post(f"/api/scenes/{self.scene}/cast", headers=HOST, json={"id": "", "answer": "undo_last"})
        self.say(self.both())
        self.assertNotIn(45, self.anchors("alpha"))

class UnpointedTest(Base):
    def test_a_job_nobody_pointed_at_is_tracked_with_the_same_call(self):
        self.memory["alpha"]["status"] = "ready"
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": [anchor(0, LEFT)], "by": "user"})
        self.assertEqual(answer.status_code, 202)
        self.assertNotIn("closed", self.ran[0])

    def test_without_closed_shots_the_search_looks_where_it_did(self):
        cuts = [0, 30, 60]
        self.assertEqual(sam_tracking.shots_to_search(cuts, {0: None}, 10, True, None), [(30, 60)])
        self.assertEqual(sam_tracking.shots_to_search(cuts, {0: None}, 10, True, [(30, 60)]), [])
        self.assertEqual(sam_tracking.shots_to_search(cuts, {0: None}, 10, False, None), [])


class ToolTest(Base):
    def run_cli(self, argv, replies, code=0):
        """The calls, stdout and stderr of one command that must end with this exit code of the route."""
        calls, out, err = [], io.StringIO(), io.StringIO()

        def call(path, method="GET", body=None, headers=None, raw=False):
            calls.append((method, path, body and json.loads(body)))
            return replies.pop(0)

        got = 0
        # with nothing left to point at, `point` ends with the state of the scene: here who-is-who is open
        state = {"scene": "s", "job": "j", "name": "n", "people": [], "build": None, "failed": [], "holes": [],
                 "film": False, "camera": {"status": "complete", "shots": []},
                 "cast": {"status": "ready", "open": 1, "notFound": []},
                 "quality": {"verdict": "PASS", "person": 0, "mine": 0, "blocked": False, "job": {"state": "idle"}}}
        with mock.patch.object(rigctl.rig_route, "settle", return_value=state), \
                mock.patch.object(rigctl_server, "call", call), mock.patch.object(rigctl_server, "POLL_SECONDS", 0), \
                mock.patch("sys.argv", ["rigctl", *argv]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            try:
                rigctl.main()
            except SystemExit as stopped:
                got = stopped.code
        self.assertEqual(got, code, err.getvalue())
        return calls, out.getvalue(), err.getvalue()

    def found(self, **more):
        return {"status": "ready", "version": "v", "task": "T", "open": 1, "total": 1, "members": [],
                "references": "/r.jpg", "shots": [{"shot": 3, "picture": "/p/shot_003.jpg", "frames": [1, 2, 3]}],
                **more}

    def test_a_person_runs_the_stored_answers_without_an_answers_file(self):
        calls, _, _ = self.run_cli(["point-answer", "s", "--run", "--person"],
                                   [self.found(shots=[]), {"started": [], "open": 0}], code=3)
        self.assertEqual(calls[1], ("POST", "/api/scenes/s/point",
                                    {"version": "v", "answers": {}, "by": "user", "run": True}))

    def test_without_an_answers_file_there_is_only_the_run(self):
        calls, _, _ = self.run_cli(["point-answer", "s", "--person"], [],
                                   code="point-answer needs answers.json, or --run to track from the stored answers.")
        self.assertEqual(calls, [])

    def test_point_writes_the_folder_the_task_text_speaks_of(self):
        folder = self.root / "ask"
        _, _, said = self.run_cli(["point", "s", "--out", str(folder)], [self.found(), b"r", b"p"], code=3)
        self.assertIn(f"NEXT: rigctl.py point-answer s {folder}/answers.json", said)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["pages.json", "references.jpg", "shot_003.jpg", "task.txt", "version.txt"])
        self.assertEqual(json.loads((folder / "pages.json").read_text()),
                         [{"shot": 3, "picture": "shot_003.jpg", "frames": [1, 2, 3]}])
        (folder / "answers.json").write_text(json.dumps({"3": {}}))
        calls, _, said = self.run_cli(["point-answer", "s", str(folder / "answers.json")],
                                      [{"recorded": 1, "open": 0, "started": [], "failed": []}], code=3)
        self.assertEqual(calls, [("POST", "/api/scenes/s/point",
                                  {"version": "v", "answers": {"3": {}}, "by": "agent"})])
        self.assertIn("NEXT: rigctl.py cast s", said)

    def test_point_exits_with_the_codes_of_the_route(self):
        folder = self.root / "ask"
        folder.mkdir()
        (folder / "answers.json").write_text("{}")
        answer = ["point-answer", "s", str(folder / "answers.json"), "--version", "v"]
        posted = {"recorded": 1, "open": 0, "started": [], "failed": []}
        # a question waits for a person: only they can be told to confirm
        asked = {"questions": [{"shot": 3, "member": "P1", "why": "unsure", "picture": "/q.jpg"}]}
        for argv, replies in ((["point", "s", "--out", str(folder)], [self.found(shots=[], **asked), b"q"]),
                              (answer, [{**posted, **asked}]),
                              (["point-confirm", "s", "3:P1", "--person"], [self.found(), {**posted, **asked}])):
            _, _, said = self.run_cli(argv, replies, code=3)
            self.assertIn("point-confirm s 3:P1 --person", said)
        # shots still to answer
        _, _, said = self.run_cli(answer, [{**posted, "open": 2}], code=3)
        self.assertIn("NEXT: rigctl.py point s", said)
        # stored and not run
        _, _, said = self.run_cli(["point", "s", "--out", str(folder)],
                                  [self.found(shots=[], unrun=["P1"])], code=3)
        self.assertIn(f"point-answer s {folder}/run.json --run", said)
        self.assertEqual((folder / "run.json").read_text(), "{}")
        # still tracking
        self.run_cli(["point", "s", "--no-wait"], [{"status": "running", "detail": "tracking", "shots": []}], code=4)
        self.run_cli([*answer, "--no-wait"], [{**posted, "started": ["P1"]}], code=4)
        # a run that was refused or that failed
        self.run_cli(answer, [{**posted, "failed": [{"member": "P1", "error": "no"}]}], code=1)
        scene = {"members": [{"id": "P1", "job": "j"}]}
        running = {"status": "running", "detail": "tracking", "shots": []}
        _, _, said = self.run_cli(answer, [{**posted, "started": ["P1"]}, scene, running, self.found(shots=[]),
                                              {"error": "broken"}, self.found(shots=[])], code=1)
        self.assertIn("P1: broken", said)
        # tracked, nothing left: the who-is-who questions come next
        _, _, said = self.run_cli(answer, [{**posted, "started": ["P1"]}, scene, running, self.found(shots=[]),
                                           {"error": None}, self.found(shots=[])], code=3)
        self.assertIn("NEXT: rigctl.py cast s", said)

    def test_a_rig_kept_for_want_of_a_sure_answer_is_said(self):
        folder = self.root / "ask"
        folder.mkdir()
        (folder / "answers.json").write_text("{}")
        posted = {"recorded": 1, "open": 0, "started": [], "failed": [],
                  "kept": [{"member": "P1", "why": "no sure answer"}]}
        _, _, said = self.run_cli(["point-answer", "s", str(folder / "answers.json"), "--version", "v"], [posted], code=3)
        self.assertIn("P1: the current skeleton is kept, the question stays open (kept: no sure answer)", said)

    def test_mcp_gives_the_pictures_and_takes_the_answers(self):
        from tools import rig_mcp_server, rig_mcp_posing
        found = {"status": "ready", "version": "v", "task": "T", "open": 1, "total": 1, "members": [],
                 "references": "/r.jpg", "shots": [{"shot": 0, "picture": "/p/0.jpg", "frames": [1, 2, 3]}]}
        with mock.patch.object(rig_mcp_server, "call", side_effect=[found, b"r", b"p"]):
            content = rig_mcp_posing.rig_point("s")
        self.assertEqual([part["type"] for part in content], ["text", "image", "image"])
        with mock.patch.object(rig_mcp_server, "call", return_value={"started": []}) as call:
            rig_mcp_posing.rig_point_answer("s", "v", {"0": {}})
        self.assertEqual(json.loads(call.call_args.args[2]), {"version": "v", "answers": {"0": {}}, "by": "agent"})


if __name__ == "__main__":
    unittest.main()

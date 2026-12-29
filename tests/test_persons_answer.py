"""A person's answer is replaced only by a person: while no run has stored it, an agent neither outdates it, answers
where it speaks, nor takes the body it gives."""

import json
import unittest
from unittest import mock

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, anchor_rules, job_runs, run_queue, answer_api,
)
from clip2rig import card, ledger, reading
from clip2rig.job_cache import PERSON, JobCache, trust
from tests import test_corrections, test_point_owner as owner
from tests.test_cast import HOST, LEFT, RIGHT, anchor

PERSONS = {"frame": 50, "point": [50, 100], "by": "user"}


class Waiting(owner.Owned):
    """A person's request that found the card held, or failed for good."""

    def held(self, call):
        with mock.patch.object(job_runs, "subject_pose", side_effect=card.CardBusy(card.FULL)):
            done = call()
        self.assertEqual(done.status_code, 202, done.get_json())
        [row] = [row for row in request_book.book().stopped() if ledger.sender_of(row) == "user"]
        return row

    def failed_pick(self):
        self.first()
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            done = self.cast(id="alpha", answer="at", **PERSONS)
        self.assertEqual(done.status_code, 202, done.get_json())

    def picks(self):
        return self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json().get("failedPicks", [])

    def run_again(self, row):
        return self.post(f"/api/requests/{row['id']}", {"by": "user"})


class NotOutdatedTest(Waiting):
    def test_an_agents_run_leaves_a_persons_request_to_be_run_and_both_marks_stay(self):
        self.first()
        without = [a for a in self.stored() if not 30 <= a["frame"] < 60]
        self.assertEqual(self.track(without, "user").status_code, 202)
        row = self.held(lambda: self.track([*self.stored(), anchor(47, LEFT)], "user"))
        done = self.track([*self.stored(), anchor(12, LEFT)], "agent")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertFalse(request_book.overtaken(row))
        done = self.run_again(row)
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertLessEqual({12, 47}, {a["frame"] for a in self.stored()})
        self.assertEqual(trust(next(a for a in self.stored() if a["frame"] == 47)), PERSON)
        self.assertEqual(request_book.book().stopped("alpha"), [])

    def test_a_persons_later_run_of_the_same_shot_replaces_it(self):
        self.first()
        row = self.held(lambda: self.track([*self.stored(), anchor(47, LEFT)], "user"))
        self.assertEqual(self.track([*self.stored(), anchor(50, LEFT)], "user").status_code, 202)
        self.assertTrue(request_book.overtaken(row))


class NotAnsweredByAnAgentTest(Waiting):
    def refused(self, done):
        self.assertEqual(done.status_code, 409, done.get_json())
        self.assertIn("a person has answered", done.get_json()["error"].lower())

    def test_a_waiting_pick_keeps_its_shot(self):
        self.first()
        self.assertEqual(self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "user").status_code, 202)
        self.held(lambda: self.cast(id="alpha", answer="at", **PERSONS))
        self.refused(self.cast(id="alpha", answer="at", frame=52, point=[230, 100], by="agent"))
        self.refused(self.track([*self.stored(), anchor(55, RIGHT)], "agent"))
        # its own other shot is open
        done = self.track([*self.stored(), anchor(12, LEFT)], "agent")
        self.assertEqual(done.status_code, 202, done.get_json())

    def test_a_failed_pick_is_neither_answered_nor_taken_back(self):
        self.failed_pick()
        question = {"job": "alpha", "start": 30, "end": 60}
        with mock.patch.object(anchor_rules.cast.Cast, "question", return_value=question):
            self.refused(self.cast(id="q", answer="not_here", by="agent"))
        self.refused(self.cast(id="alpha", answer="at", frame=50, point=[230, 100], by="agent"))
        self.assertEqual([p["frame"] for p in self.picks()], [50])

    def test_nobody_else_is_given_the_body_of_a_waiting_pick(self):
        self.first()
        both = [a for a in self.stored("beta") if not 30 <= a["frame"] < 60]
        self.assertEqual(self.track(both, "agent", "beta").status_code, 202)
        self.assertEqual(self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "user").status_code, 202)
        self.held(lambda: self.cast(id="alpha", answer="at", **PERSONS))
        done = self.cast(id="beta", answer="at", frame=50, point=[50, 100], by="agent")
        self.assertEqual(done.status_code, 409, done.get_json())

    def test_an_agents_point_answer_there_is_left_out(self):
        self.failed_pick()
        done = self.answer(self.both())
        self.assertIn("person_unfinished", [item["why"] for item in done.get_json()["ignored"]], done.get_json())


class SettledTest(Waiting):
    """What is unfinished blocks exactly where it is listed, and a person's later word about it ends both."""

    def blocked(self, name="alpha"):
        return job_records.pending.spans(webapp.SCENES, webapp.JOBS, name)

    def nothing_unfinished(self):
        self.assertEqual((self.picks(), self.blocked()), ([], []))

    def test_the_body_given_to_another_member_by_a_person(self):
        self.failed_pick()
        both = [a for a in self.stored("beta") if not 30 <= a["frame"] < 60]
        self.assertEqual(self.track([*both, anchor(50, LEFT)], "user", "beta").status_code, 202)
        self.nothing_unfinished()

    def test_not_here_said_later(self):
        self.failed_pick()
        with mock.patch.object(anchor_rules.cast.Cast, "question",
                               return_value={"job": "alpha", "start": 45, "end": 55}):
            self.assertEqual(self.cast(id="q", answer="not_here", by="user").status_code, 200)
        self.nothing_unfinished()

    def test_dropped_by_the_one_command_the_list_names(self):
        self.failed_pick()
        [pick] = self.picks()
        self.assertIn("alpha:50 drop.", pick["ask"])
        self.assertEqual(self.cast(id="alpha:50", answer="drop", by="agent").status_code, 403)
        self.assertEqual(self.cast(id="alpha:50", answer="drop", by="user").status_code, 200)
        self.nothing_unfinished()

    def test_a_later_mark_about_another_shot_carries_a_waiting_one_along(self):
        self.first()
        without = [a for a in self.stored() if not 30 <= a["frame"] < 60]
        self.assertEqual(self.track(without, "user").status_code, 202)
        JobCache(webapp.JOBS / "alpha" / "preview.mp4").save_cuts((0, 30, 60))
        self.held(lambda: self.track([*self.stored(), anchor(47, LEFT)], "user"))
        self.assertEqual(self.track([*self.stored(), anchor(12, LEFT)], "user").status_code, 202)
        self.assertLessEqual({12, 47}, {a["frame"] for a in self.stored()})
        self.assertEqual(self.blocked(), [])

    def test_an_agent_neither_takes_a_mark_away_there(self):
        self.first()
        JobCache(webapp.JOBS / "alpha" / "preview.mp4").save_cuts((0, 30, 60))
        self.held(lambda: self.track([*self.stored(), anchor(47, LEFT)], "user"))
        gone = [a for a in self.stored() if not 30 <= a["frame"] < 60]
        self.assertEqual(self.track(gone, "agent").status_code, 409)

    def follow_and_keep(self, video, media, marks, report, reviewed_boxes, *args, **options):
        """A run that goes where its marks are: the box of each, through its shot."""
        found = self.follow(video, media, marks, report, reviewed_boxes, *args, **options)
        JobCache(video).save_track(marks, {at: box for frame, box in reviewed_boxes.items()
                                           for at in range(frame // 30 * 30, frame // 30 * 30 + 30)})
        return found

    def test_an_agents_mark_on_the_body_by_a_bare_point_is_overruled_when_its_run_ends(self):
        self.first()
        self.assertEqual(self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "user").status_code, 202)
        both = [a for a in self.stored("beta") if not 30 <= a["frame"] < 60]
        self.assertEqual(self.track(both, "agent", "beta").status_code, 202)
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            self.assertEqual(self.cast(id="alpha", answer="at", **PERSONS).status_code, 202)
        with mock.patch.object(job_runs, "subject_pose", side_effect=self.follow_and_keep):
            done = self.track([*self.stored("beta"), anchor(55, LEFT)], "agent", "beta")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertIn("overruled", done.get_json()["warning"])
        [mark] = [a for a in self.stored("beta") if a["frame"] == 55]
        self.assertEqual(mark.get("overruled"), "P1")


    def test_an_agent_does_not_replay_its_stopped_answers_into_that_shot(self):
        with mock.patch.object(job_runs, "subject_pose", side_effect=card.CardBusy(card.FULL)):
            self.assertEqual(self.answer(self.both()).status_code, 202)
        rows = [row for row in request_book.book().stopped("alpha") if ledger.sender_of(row) == "agent"]
        self.assertTrue(rows)
        JobCache(webapp.JOBS / "alpha" / "preview.mp4").save_cuts((0, 30, 60))
        self.held(lambda: self.track([*self.stored(), anchor(47, LEFT)], "user"))
        for row in rows:
            self.assertEqual(self.post(f"/api/requests/{row['id']}", {"by": "agent"}).status_code, 409)
        self.assertEqual([a["frame"] for a in self.stored() if 30 <= a["frame"] < 60], [])

    def test_a_tile_without_candidates_is_not_offered_in_that_shot(self):
        self.failed_pick()
        job = job_records.find_job("alpha")
        job["subjectAnchors"] = [anchor(0, LEFT)]
        queue = {"tasks": [{"id": "t", "frame": 55, "candidates": []}, {"id": "u", "frame": 25, "candidates": []}],
                 "checks": [], "stop": False}
        self.assertEqual([item["id"] for item in answer_api.offerable(job, queue)["tasks"]], ["u"])


    def test_the_body_given_to_another_by_their_pick_settles_it(self):
        self.failed_pick()
        done = self.cast(id="beta", answer="at", **PERSONS)
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertEqual((self.picks(), self.blocked()), ([], []))


    def test_a_scene_is_another_state_once_their_answer_waits(self):
        self.first()
        deck = anchor_rules.cast.Cast(webapp.SCENES, webapp.JOBS, self.scene, job_records.find_job)
        before = deck.state()
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            self.assertEqual(self.cast(id="alpha", answer="at", **PERSONS).status_code, 202)
        self.assertNotEqual(deck.state(), before)

    def test_a_damaged_record_is_not_nobody_said_anything(self):
        self.failed_pick()
        (webapp.JOBS / "alpha" / "meta.json").write_text("{")
        with self.assertRaises(reading.Damaged):
            job_records.pending.spans(webapp.SCENES, webapp.JOBS, "alpha")


class TwoScenesTest(Waiting):
    """One job in two scenes: what blocks in either is listed in both, and a damaged record stops its own only."""

    def second(self):
        self.add_job("gamma")
        made = self.post("/api/scenes", {"name": "m", "by": "user", "members": [
            {"job": "alpha", "label": "A"}, {"job": "gamma", "label": "G", "marks": [{"frame": 0, "box": RIGHT}]}]})
        self.assertEqual(made.status_code, 201, made.get_json())
        return made.get_json()["id"]

    def view_of(self, scene):
        return self.client.get(f"/api/scenes/{scene}/cast", headers=HOST)

    def test_a_pick_given_in_one_scene_is_listed_in_the_other(self):
        self.failed_pick()
        other = self.second()
        [pick] = self.view_of(other).get_json()["failedPicks"]
        self.assertEqual((pick["job"], pick["frame"], pick["scene"]), ("alpha", 50, self.scene))
        self.assertIn(f"cast-answer {self.scene} alpha:50 drop", pick["ask"])
        self.assertNotIn("scene", self.picks()[0])

    def damaged(self):
        self.failed_pick()
        path = self.scenes / f"{self.scene}.cast" / "answers.json"
        path.write_text("{")
        return path

    def test_a_damaged_record_of_answers_is_refused_and_not_written_over(self):
        path = self.damaged()
        done = self.view_of(self.scene)
        self.assertEqual(done.status_code, 503)
        self.assertIn("answers.json", done.get_json()["error"])
        self.assertEqual(self.cast(id="alpha", answer="at", frame=50, point=[50, 100], by="agent").status_code, 503)
        self.assertEqual(self.track([*self.stored(), anchor(55, LEFT)], "agent").status_code, 503)
        self.assertEqual(path.read_text(), "{")

    def test_a_damaged_record_stops_its_own_scenes_only(self):
        self.damaged()
        for name in ("delta", "epsilon"):
            self.add_job(name)
        made = self.post("/api/scenes", {"name": "far", "by": "user", "members": [
            {"job": "delta", "label": "D", "marks": [{"frame": 0, "box": LEFT}]},
            {"job": "epsilon", "label": "E", "marks": [{"frame": 0, "box": RIGHT}]}]})
        for url in (f"/api/scenes/{made.get_json()['id']}/cast", f"/api/scenes/{made.get_json()['id']}",
                    "/api/scenes", "/api/products", "/api/videos/delta", "/api/videos/alpha"):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url, headers=HOST).status_code, 200)


    def damage(self, scene):
        folder = self.scenes / f"{scene}.cast"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "answers.json").write_text("{")

    def test_a_persons_track_changes_nothing_when_another_scene_of_the_video_is_damaged(self):
        self.first()
        self.damage(self.second())
        before, rows = self.stored(), len(request_book.book().open())
        for _ in range(2):      # and again: the video is not left running
            done = self.track([*before, anchor(47, LEFT)], "user")
            self.assertEqual(done.status_code, 503, done.get_json())
            self.assertIn("answers.json", done.get_json()["error"])
        self.assertEqual((job_records.find_job("alpha")["status"], len(request_book.book().open())), ("complete", rows))

    def test_damaged_before_the_run_the_persons_request_is_kept_with_the_file(self):
        self.first()
        other, queued = self.second(), []
        with mock.patch.object(job_line.executor, "submit", lambda *call: queued.append(call)):
            done = self.track([*self.stored(), anchor(47, LEFT)], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.damage(other)
        run, *args = queued[0]
        run(*args)
        [row] = [row for row in request_book.book().stopped("alpha") if ledger.sender_of(row) == "user"]
        self.assertIn("answers.json", row["reason"])
        self.assertNotEqual(job_records.find_job("alpha")["status"], "running")


class SetAsidePointsTest(Waiting):
    """A person's stopped joint points are dropped by a later run only where it tracked the frames again."""

    def stopped_points(self, frame):
        self.first()
        book = request_book.book()
        row = book.add("corrections", "alpha", {"sender": "user", "gave": [frame], "payload": {}})
        book.stop(row, "Card busy.")
        return row

    def listed(self):
        return job_records.pending.point_frames(webapp.SCENES, webapp.JOBS, "alpha")

    def run_that_changes(self, frames):
        """A person's run whose new reading differs from the old one on these frames."""
        def read_as(folder, moved):
            drawn = [{"joints": {"nose": {"x": int(at in moved)}}} for at in range(60)]
            (folder / "rig.json").write_text(json.dumps({"method": "m", "cuts": [30], "frames": drawn}))
            (folder / "skeleton.moho").write_bytes(b"x")

        def write(folder, media, marks, *unused, ready=None, absent=None):
            if ready:
                ready()
            read_as(folder, frames)

        read_as(webapp.JOBS / "alpha", set())
        with mock.patch.object(job_runs, "export_rig", side_effect=write):
            done = self.track([*self.stored(), anchor(50, LEFT)], "user")
        self.assertEqual(done.status_code, 202, done.get_json())

    def test_points_on_frames_the_run_left_as_they_were_stay_listed(self):
        self.stopped_points(4)
        self.run_that_changes({50})
        self.assertEqual(self.listed(), {4})
        self.assertNotIn("pointsSetAside", job_records.find_job("alpha"))

    def test_points_on_frames_tracked_again_are_set_aside_and_said(self):
        self.stopped_points(4)
        self.run_that_changes({4, 50})
        self.assertEqual(self.listed(), set())
        self.assertEqual(job_records.find_job("alpha")["pointsSetAside"], [4])
        self.assertEqual(self.client.get("/api/videos/alpha", headers=HOST).get_json()["pointsSetAside"], [4])


    def test_a_stopped_hints_run_is_judged_by_its_frames_as_a_correction_is(self):
        self.first()
        book = request_book.book()
        row = book.add("run", "alpha", {"sender": "user", "gave": [4], "payload": {
            "mode": "subject", "jointHints": [{"frame": 4, "joint": "nose", "point": [1, 2]}]}})
        book.stop(row, "Card busy.")
        job = job_records.find_job("alpha")
        job.update(applying=book.get(row)["seq"] + 1, applyingPoints=True, applyingPerson=True, applyingGave=[50])
        request_book.applied(job)
        job_records.save_meta(job)
        self.assertEqual(self.listed(), {4})


class SaidNotPretendedTest(Waiting):
    def test_a_mark_that_cannot_be_compared_is_taken_with_a_warning(self):
        self.first()
        job_records.find_job("beta")["subjectAnchors"].append({"frame": 25, "points": [[310, 10]]})      # not followed
        done = self.track([*self.stored(), anchor(12, LEFT)], "agent")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertIn("overruled", done.get_json()["warning"])


class OnlyMarkTest(Waiting):
    def test_wrong_is_not_offered_for_the_only_mark(self):
        self.first()
        job_records.find_job("alpha")["subjectAnchors"] = [anchor(10, LEFT, auto=True)]
        queue = {"tasks": [], "checks": [{"id": "c1", "frame": 10, "candidates": []}], "stop": False}
        [check] = answer_api.offerable(job_records.find_job("alpha"), queue)["checks"]
        self.assertTrue(check["only"])


class JointPointsTest(unittest.TestCase):
    setUp = test_corrections.EndpointTests.setUp
    version = test_corrections.EndpointTests.version
    send = test_corrections.EndpointTests.send

    def test_an_agent_does_not_answer_where_a_persons_points_wait(self):
        drawing = {"frame": 4, "joints": {"left_wrist": [200, 128]}}
        with mock.patch.object(job_line.executor, "submit", lambda *a: None):
            done = self.send(version=self.version(), drawings=[drawing], by="user")
        self.assertEqual(done.status_code, 202, done.get_json())
        [row] = request_book.book().open()
        request_book.book().stop(row["id"], ledger.CUT_SHORT)
        run_queue.stopped(job_records.find_job(row["owner"]))
        done = self.send(version=self.version(), drawings=[drawing], by="agent")
        self.assertEqual(done.status_code, 409, done.get_json())
        done = self.send(version=self.version(), drawings=[{**drawing, "frame": 8}], by="agent")
        self.assertEqual(done.status_code, 202, done.get_json())

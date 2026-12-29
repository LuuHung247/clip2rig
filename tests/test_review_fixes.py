"""Faults a review found: a stopped run run again, a person's work after a failed
run, answers silently left out, an agent's undo, a failed who-is-who pick."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import server
from clip2rig.web import job_records, job_line, request_book, job_runs, run_queue
from clip2rig import ledger
from clip2rig.job_cache import PERSON, trust
from clip2rig.pose import corrections, head_mark
from tests import test_corrections, test_point_owner as owner
from tests.test_cast import HOST, LEFT, RIGHT, anchor
from tests.test_point_route import LEFT_100, NOWHERE, RIGHT_100, seen

WEB = {**HOST, "Origin": "http://127.0.0.1"}     # a browser names its origin: a person


class Stopped(owner.Owned):
    def stop_runs(self, call):
        """call() accepts its runs; the server ends before they are made, twice."""
        with mock.patch.object(job_line.executor, "submit", lambda *a: None):
            made = call()
        self.assertLess(made.status_code, 300, made.get_json())
        for row in request_book.book().open():
            request_book.book().stop(row["id"], ledger.CUT_SHORT)
            run_queue.stopped(job_records.find_job(row["owner"]))
        return {row["owner"]: row["id"] for row in request_book.book().stopped()}

    def retry(self, request_id, headers=HOST):
        with mock.patch.object(job_records.review, "job_cuts", return_value=[0, 30, 60]):
            return self.client.post(f"/api/requests/{request_id}", headers=headers)

    def say_not_here(self):
        folder = self.scenes / f"{self.scene}.cast"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "not-here.json").write_text(json.dumps({"alpha": [[30, 60]]}))


class RetryTest(Stopped):
    def test_a_stopped_point_run_can_be_run_again(self):
        left = self.stop_runs(lambda: self.answer(self.both()))
        done = self.retry(left["alpha"])
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertIn(45, [a["frame"] for a in self.stored()])
        self.assertNotIn("alpha", [row["owner"] for row in request_book.book().stopped()])

    def test_it_is_not_replayed_over_what_a_person_changed_since(self):
        left = self.stop_runs(lambda: self.answer(self.both()))
        done = self.track([*self.stored(), anchor(47, RIGHT)], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        kept = self.stored()
        for headers in (HOST, WEB):
            done = self.retry(left["alpha"], headers)
            self.assertIn(done.status_code, (404, 409), done.get_json())
        self.assertEqual(self.stored(), kept)

    def test_it_is_not_replayed_where_a_person_has_since_said_no(self):
        left = self.stop_runs(lambda: self.answer(self.both()))
        self.say_not_here()
        done = self.retry(left["alpha"], WEB)
        self.assertEqual(done.status_code, 409, done.get_json())
        self.assertIn("point", done.get_json()["error"])
        self.assertNotIn(45, [a["frame"] for a in self.stored()])

    def test_an_agent_does_not_retry_a_persons_run_over_a_change(self):
        self.first()
        left = self.stop_runs(lambda: self.track([*self.stored(), anchor(47, LEFT)], "user"))
        done = self.track([*self.stored(), anchor(50, RIGHT)], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        kept = self.stored()
        if "alpha" in {row["owner"] for row in request_book.book().stopped()}:
            self.assertEqual(self.retry(left["alpha"]).status_code, 409)
        self.assertEqual(self.stored(), kept)


class FailedRunTest(owner.Owned):
    def fail_a_persons_run(self):
        self.first()
        folder = self.jobs / "alpha"
        corrections.save(folder, {"points": [{"frame": 40, "joint": "nose", "point": [1, 2]}], "history": [],
                                  "legacy": False, "reading": corrections.reading_hash(folder)})
        head_mark.save(folder, {"marks": [{"id": "a", "frame": 40, "radius": 9.0, "by": "user",
                                           "everywhere": False}], "history": [], "requests": [], "tracked": None})
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            done = self.track([*self.stored(), anchor(47, LEFT)], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertEqual(job_records.find_job("alpha")["status"], "ready")

    def test_an_agent_still_does_not_wipe_a_persons_work(self):
        self.fail_a_persons_run()
        folder = self.jobs / "alpha"
        done = self.track(self.stored(), "agent")
        self.assertEqual(done.status_code, 409, done.get_json())
        self.assertEqual(len(corrections.load(folder)["points"]), 1)
        self.assertEqual(len(head_mark.load(folder)["marks"]), 1)

    def test_the_other_members_are_still_asked_about(self):
        self.fail_a_persons_run()
        found = self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json()
        self.assertNotIn("notRigged", found)

    def test_the_removed_shot_is_said_to_be_blocked_whole(self):
        self.first()
        done = self.track([a for a in self.stored() if a["frame"] != 45], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        refused = self.track([*self.stored(), anchor(50, RIGHT)], "agent")
        self.assertEqual(refused.status_code, 409, refused.get_json())
        self.assertIn("that whole shot", refused.get_json()["error"])


class FailedPickTest(owner.Owned):
    def test_a_pick_whose_run_failed_is_shown_with_the_way_to_repeat_it(self):
        self.first()
        done = self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            done = self.cast(id="alpha", answer="at", frame=50, point=[50, 100], by="user")
        self.assertEqual(done.status_code, 202, done.get_json())
        found = self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json()
        [failed] = found["failedPicks"]
        self.assertEqual((failed["job"], failed["frame"], failed["by"]), ("alpha", 50, "user"))
        self.assertTrue(failed["error"])
        # theirs to repeat: no command an agent could run in their name
        self.assertNotIn("repeat", failed)
        self.assertIn("A person", failed["ask"])
        self.assertNotIn("--person", json.dumps(failed))
        self.assertTrue(found["last"]["failed"])
        # repeated, and this time it runs: nothing is left to say
        done = self.cast(id="alpha", answer="at", frame=50, point=[50, 100], by="user")
        self.assertEqual(done.status_code, 202, done.get_json())
        found = self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json()
        self.assertNotIn("failedPicks", found)
        self.assertNotIn("failed", found["last"])


    def test_a_failed_pick_is_listed_beside_a_mark_the_shot_already_had(self):
        self.first()
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            done = self.cast(id="alpha", answer="at", frame=50, point=[50, 100], by="user")
        self.assertEqual(done.status_code, 202, done.get_json())
        url = f"/api/scenes/{self.scene}/cast"
        [failed] = self.client.get(url, headers=HOST).get_json()["failedPicks"]
        self.assertEqual(failed["frame"], 50)
        # a mark given afterwards answers the shot another way
        done = self.track([*self.stored(), anchor(57, RIGHT)], "user")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertNotIn("failedPicks", self.client.get(url, headers=HOST).get_json())

    def test_a_failed_pick_whose_body_another_member_has_since_been_given_is_dropped(self):
        self.first()
        done = self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "agent")
        self.assertEqual(done.status_code, 202, done.get_json())
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            done = self.cast(id="alpha", answer="at", frame=50, point=[50, 100], by="agent")
        self.assertEqual(done.status_code, 202, done.get_json())
        url = f"/api/scenes/{self.scene}/cast"
        self.assertIn("failedPicks", self.client.get(url, headers=HOST).get_json())
        self.memory["beta"]["subjectAnchors"].append({"frame": 50, "points": [[50, 100]]})       # a person's
        self.assertNotIn("failedPicks", self.client.get(url, headers=HOST).get_json())

    def test_an_agents_failed_pick_keeps_its_command(self):
        self.first()
        done = self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "agent")
        self.assertEqual(done.status_code, 202, done.get_json())
        with mock.patch.object(job_runs, "subject_pose", side_effect=RuntimeError("boom")):
            done = self.cast(id="alpha", answer="at", frame=47, point=[50, 100], by="agent")
        self.assertEqual(done.status_code, 202, done.get_json())
        found = self.client.get(f"/api/scenes/{self.scene}/cast", headers=HOST).get_json()
        [failed] = found["failedPicks"]
        self.assertEqual(failed["repeat"], f"cast-answer {self.scene} alpha at --at 47:50,100")


class IgnoredAnswerTest(owner.Owned):
    def test_what_is_left_out_is_said_and_not_counted(self):
        done = self.answer({"1": self.both()["1"]}, by="user")
        self.assertEqual(done.status_code, 200, done.get_json())
        done = self.answer({"1": {"P1": NOWHERE, "P2": NOWHERE}}).get_json()
        self.assertEqual(done["recorded"], 0)
        self.assertEqual([(i["shot"], i["member"], i["why"]) for i in done["ignored"]],
                         [(1, "P1", "person_answered"), (1, "P2", "person_answered")])

    def test_an_open_question_is_not_answered_over(self):
        doubt = {"P1": seen(owner.ODD_100, 1, 2, 3, sure=False), "P2": seen(RIGHT_100, 1, 2, 3)}
        self.answer({"1": doubt})
        done = self.answer({"1": {"P1": seen(LEFT_100, 1, 2, 3), "P2": seen(RIGHT_100, 1, 2, 3)}}).get_json()
        self.assertEqual(done["recorded"], 1)
        self.assertEqual([(i["member"], i["why"]) for i in done["ignored"]], [("P1", "open_question")])


class UndoTest(unittest.TestCase):
    setUp = test_corrections.EndpointTests.setUp
    version = test_corrections.EndpointTests.version
    send = test_corrections.EndpointTests.send     # unsigned: an agent's
    points = test_corrections.EndpointTests.points

    def person(self, **payload):
        return self.client.post(self.url, json={**payload, "by": "user"}, headers=HOST)

    def test_an_agent_does_not_bring_back_what_a_person_removed(self):
        self.send(version=self.version(), drawings=[{"frame": 4, "joints": {"left_wrist": [200, 128]}}])
        done = self.person(version=self.version(), drawings=[{"frame": 4, "joints": {"left_wrist": "remove"}}])
        self.assertEqual(done.status_code, 202, done.get_json())
        refused = self.send(version=self.version(), undo=True)
        self.assertEqual(refused.status_code, 409, refused.get_json())
        self.assertEqual(self.points(), [])
        self.assertEqual(self.person(version=self.version(), undo=True).status_code, 202)

    def test_a_stopped_correction_is_not_replayed_over_a_persons(self):
        with mock.patch.object(job_line.executor, "submit", lambda *a: None):
            self.send(version=self.version(), drawings=[{"frame": 4, "joints": {"left_wrist": [200, 128]}}])
        [row] = request_book.book().open()
        request_book.book().stop(row["id"], ledger.CUT_SHORT)
        job_records.jobs["abc"].update(status="complete")
        self.person(version=self.version(), drawings=[{"frame": 4, "joints": {"left_wrist": [90, 90]}}])
        kept = self.points()
        for left in request_book.book().stopped():
            done = self.client.post(f"/api/requests/{left['id']}", headers=HOST)
            self.assertEqual(done.status_code, 409, done.get_json())
        self.assertEqual(self.points(), kept)

    def wrist(self, send, frame, answer):
        return send(version=self.version(), drawings=[{"frame": frame, "joints": {"left_wrist": answer}}])

    def test_a_request_taken_up_again_does_not_answer_over_a_persons_point(self):
        with mock.patch.object(job_line.executor, "submit", lambda *a: None):
            self.wrist(self.send, 4, [200, 128])
        [row] = request_book.book().open()
        job_records.jobs["abc"].update(status="complete")
        folder = self.job
        store = corrections.load(folder)
        theirs = {**row["body"]["result"]["points"][0], "point": [90, 90]}
        corrections.save(folder, {**corrections.replace(store, [theirs]), "writers": ["user"], "agent": []})
        planned, refused = run_queue.plan_again(job_records.jobs["abc"], row)       # after a restart
        self.assertIsNone(planned)
        self.assertIn("a person", refused)
        request_book.book().stop(row["id"], refused)
        job_records.jobs["abc"].update(status="complete")
        done = self.client.post(f"/api/requests/{row['id']}", headers={**HOST, "Origin": "http://127.0.0.1"})
        self.assertEqual(done.status_code, 409, done.get_json())     # a person's click does not sign it
        self.assertEqual(self.points(), [theirs])
    def test_an_agent_does_not_put_back_what_a_person_removed(self):
        self.wrist(self.person, 4, [90, 90])
        self.assertEqual(self.wrist(self.person, 4, "remove").status_code, 202)
        for frame in (4, 5):        # drawn on twos: one drawing
            for answer in ([90, 90], [200, 128], "hidden", "unsure", "ok"):
                refused = self.wrist(self.send, frame, answer)
                self.assertEqual(refused.status_code, 409, (frame, answer, refused.get_json()))
        self.assertEqual(self.points(), [])
        self.assertEqual(self.wrist(self.send, 6, [200, 128]).status_code, 202)      # the next drawing
        self.assertEqual(self.wrist(self.person, 4, [90, 90]).status_code, 202)     # they may change their mind

    def test_remove_of_a_joint_nothing_was_stored_for_is_a_no_too(self):
        done = self.wrist(self.person, 4, "remove")
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertEqual(self.wrist(self.send, 5, [200, 128]).status_code, 409)

    def test_a_person_removing_an_agents_point_or_undoing_it_says_no_too(self):
        self.wrist(self.send, 4, [200, 128])
        self.wrist(self.person, 4, "remove")
        self.assertEqual(self.wrist(self.send, 4, [200, 128]).status_code, 409)
        self.wrist(self.send, 8, [200, 128])
        self.assertEqual(self.person(version=self.version(), undo=True).status_code, 202)
        self.assertEqual(self.wrist(self.send, 8, [200, 128]).status_code, 409)

    def test_the_old_form_does_not_put_it_back_either(self):
        hints = lambda by, *points: self.client.post("/api/videos/abc/track", headers=HOST, json={
            "mode": "subject", "by": by, "jointHints": list(points)})
        point = {"frame": 4, "joint": "nose", "point": [200, 128]}
        self.assertEqual(hints("user", point).status_code, 202)
        self.assertEqual(hints("user").status_code, 202)
        refused = hints("agent", point)
        self.assertEqual(refused.status_code, 409, refused.get_json())
        self.assertIn("removed", refused.get_json()["error"])

    def test_another_frame_of_the_drawing_a_person_answered_is_theirs_too(self):
        self.wrist(self.person, 4, [90, 90])         # drawn on twos: 4 and 5 are one drawing
        for answer in ([200, 128], "hidden", "unsure"):
            refused = self.wrist(self.send, 5, answer)
            self.assertEqual(refused.status_code, 409, (answer, refused.get_json()))
        self.assertEqual(self.wrist(self.send, 5, "ok").status_code, 202)        # says the same
        self.assertEqual(self.wrist(self.send, 6, [200, 128]).status_code, 202)  # the next drawing

    def test_a_persons_ok_makes_an_agents_point_theirs(self):
        self.wrist(self.send, 4, [200, 128])
        self.assertEqual(self.wrist(self.person, 4, "ok").status_code, 202)
        for answer in ([90, 90], "remove"):
            refused = self.wrist(self.send, 4, answer)
            self.assertEqual(refused.status_code, 409, (answer, refused.get_json()))
        self.assertEqual(len(self.points()), 1)


class HeadUndoTest(unittest.TestCase):
    def test_an_agent_does_not_bring_back_a_mark_a_person_cleared(self):
        store = head_mark.put({"marks": [], "history": [], "requests": []}, 1, 9., "agent")
        store = head_mark.clear(store, "user")
        with self.assertRaises(head_mark.Refused):
            head_mark.undo(store, "agent")
        self.assertEqual(len(head_mark.undo(store, "user")["marks"]), 1)


class RouteRulesTest(unittest.TestCase):
    """What every route command keeps to, for the pointing ones too."""

    def test_the_pointing_commands_take_wait_and_no_wait(self):
        from tools import rigctl
        commands = next(a for a in rigctl.parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
        for name in ("point", "point-answer", "point-confirm"):
            self.assertLessEqual({"--wait", "--no-wait"}, set(commands[name]._option_string_actions), name)

    def test_a_pointing_picture_is_one_a_viewer_does_not_shrink_and_its_size_is_said(self):
        from clip2rig.tracking import point_pictures
        with tempfile.TemporaryDirectory() as folder:
            for height, width in ((1080, 1920), (1920, 1080)):
                path = Path(folder) / "shot.jpg"
                images = {n: np.zeros((height, width, 3), np.uint8) for n in (1, 2, 3)}
                with mock.patch.object(point_pictures, "_read", return_value=images):
                    point_pictures.shot_picture(None, [1, 2, 3], path)
                wide, tall = point_pictures.size(path)
                self.assertLessEqual(max(wide, tall), 1568)
                self.assertLessEqual(wide * tall, 1_150_000)

    def test_only_a_persons_questions_left_is_the_end_of_the_agents_part(self):
        from tools import rig_route_state
        state = {"scene": "s", "job": "a", "build": None, "failed": [], "holes": [], "asked": 2,
                 "camera": {"status": "ready"},
                 "cast": {"status": "ready", "open": 0, "failedPicks": [
                     {"label": "A", "frame": 3, "error": "boom", "ask": "that person must pick again themselves"}]},
                 "quality": {"verdict": "LOOK", "person": 0, "mine": 0, "blocked": False, "job": {"state": "idle"}}}
        self.assertEqual(rig_route_state.exit_code(state), rig_route_state.FOR_PERSON)
        [why, command, *_] = rig_route_state.steps_of(state)[0]
        self.assertIn("agent's part done, 3 questions left for a person", why)
        self.assertTrue(command.startswith("motion-export"))
        said = "\n".join(rig_route_state.persons_lines(state))
        self.assertIn("point-confirm", said)
        self.assertIn("that person must pick again themselves", said)


class CliTest(unittest.TestCase):
    def test_cast_lists_the_open_questions_beside_a_failed_pick(self):
        from tools import rig_route, rigctl, rigctl_server
        questions = [{"id": "q1", "job": "a", "start": 0, "end": 30, "candidates": []},
                     {"id": "q2", "job": "b", "start": 30, "end": 60, "candidates": []}]
        failed = [{"job": "a", "start": 0, "end": 30, "label": "A", "frame": 3, "by": "user", "error": "boom",
                   "ask": "that person must pick again themselves"}]
        said, calls = io.StringIO(), [{"status": "ready", "questions": questions, "failedPicks": failed}]
        with mock.patch.object(rigctl_server, "call", lambda *a, **k: calls[0]), \
                mock.patch("sys.argv", ["rigctl", "cast", "s"]), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(said), self.assertRaises(SystemExit) as stopped:
            rigctl.main()
        self.assertEqual(stopped.exception.code, rig_route.ANSWER)     # q2 is the agent's to answer
        self.assertIn("that person must pick again themselves", said.getvalue())
        self.assertIn("cast-answer s q2", said.getvalue())       # not the one that keeps failing
        self.assertNotIn("--person", said.getvalue())

    def test_point_says_what_was_left_out_and_exits_1(self):
        from tests.test_point_route import ToolTest
        tool = ToolTest("test_point_exits_with_the_codes_of_the_route")
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "answers.json").write_text("{}")
            left = {"shot": 1, "member": "P1", "label": "A", "why": "person_answered"}
            _, _, said = tool.run_cli(["point-answer", "s", f"{folder}/answers.json", "--version", "v"],
                                      [{"recorded": 0, "open": 0, "started": [], "failed": [], "ignored": [left]}],
                                      code=1)
        self.assertIn("ignored: ", said)


if __name__ == "__main__":
    unittest.main()

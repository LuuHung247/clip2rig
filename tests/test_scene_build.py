"""A scene asked for in one request is made by the server: whether or not a page stays open."""

import json
import os
import unittest
from unittest import mock

import server
from clip2rig.web import (
    job_records, job_line, anchor_rules, camera_jobs, check_runs, cast_scanning, job_runs, question_api,
    products_api, restarting,
)
from clip2rig.outputs.catalog import Catalog
from clip2rig.outputs.summary import Summaries
from tests.test_interchange_api import HOST, MEDIA, Base


class Fixture(Base):
    def setUp(self):
        super().setUp()
        # the server's container runs with the reloader on; what resumes must not depend on that here
        env = mock.patch.dict(os.environ, {"CLIP2RIG_RELOAD": "0"})
        env.start()
        self.addCleanup(env.stop)
        (self.scenes / next(self.scenes.glob("*.json")).name).unlink()
        job_records.jobs.clear()
        (self.jobs / "vid").mkdir()
        (self.jobs / "vid" / "preview.mp4").write_bytes(b"video")
        job_records.jobs["vid"] = {"id": "vid", "name": "zoë.mp4", "status": "ready", "media": MEDIA, "createdAt": 1.}
        job_records.save_meta(job_records.jobs["vid"])
        self.queue, self.broken = [], set()
        self.addCleanup(job_line.scene_builds.tickets.clear)     # queued here and never run
        self.addCleanup(job_line.queued_runs.clear)
        for target, name, stand_in in (
                (job_line.executor, "submit", lambda run, *args: self.queue.append((run, args))),
                (job_runs, "run_job", self.tracked), (check_runs, "check_scene", mock.Mock()),
                (question_api, "cast_view", mock.Mock()), (camera_jobs.cameras, "start", mock.Mock()),
                (cast_scanning, "fill_shown_later", mock.Mock())):      # a thread that outlives the test
            patch = mock.patch.object(target, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)

    def tracked(self, job, mode, marks, *_rest):
        """A run without the models: what run_job leaves behind."""
        folder = self.jobs / job["id"]
        if marks and min(marks) in self.broken:
            job_records.state(job, status="ready", progress=0, error="Could not follow.")
            return
        for name in ("rig.json", "skeleton.moho"):
            (folder / name).write_text("{}")
        job_records.state(job, status="complete", progress=1, error=None, method="RTMPose-m",
                     subjectAnchors=[{"frame": f, "points": [p]} for f, p in sorted(marks.items())])
        job_records.save_meta(job)

    def drain(self, count=None):
        done = 0
        while self.queue and done != count:
            run, args = self.queue.pop(0)
            run(*args)
            done += 1

    def people(self, *frames):
        return [{"name": f"N{frame}", "frame": frame, "point": [5, 5]} for frame in frames]

    def start(self, *frames, **extra):
        return self.client.post("/api/scene-builds", headers=HOST,
                                json={"video": "vid", "people": self.people(*frames), "by": "user", **extra})

    def build(self, build_id):
        return self.get(f"scene-builds/{build_id}").get_json()

    def members(self, scene_id):
        return [(m["id"], m["label"]) for m in self.get(f"scenes/{scene_id}").get_json()["members"]]


class Builds(Fixture):
    def test_one_request_tracks_everybody_and_makes_the_scene_with_camera_and_questions(self):
        answer = self.start(1, 2)
        self.assertEqual(answer.status_code, 202)
        made = answer.get_json()
        self.assertEqual([p["name"] for p in made["people"]], ["N1", "N2"])
        self.assertEqual(len(self.queue), 2)
        self.drain()
        done = self.build(made["id"])
        self.assertTrue(done["finished"])
        self.assertEqual(self.members(done["scene"]), [("P1", "N1"), ("P2", "N2")])
        self.assertEqual(self.get("scene-builds").get_json()["builds"], [])
        # a page opened on the video after it all ended still finds the scene
        self.assertEqual(self.get("scene-builds?video=vid").get_json()["builds"][0]["scene"], done["scene"])
        camera_jobs.cameras.start.assert_called_once()
        question_api.cast_view.assert_called_once_with(done["scene"])

    def test_after_a_restart_in_the_middle_the_rest_is_tracked(self):
        made = self.start(1, 2).get_json()
        self.drain(1)
        self.queue.clear()          # the process is gone, and what it had queued
        job_records.jobs.clear()
        job_line.queued_runs.clear()
        restarting.take_up_what_was_left()
        self.assertEqual(len(self.queue), 1)
        self.drain()
        self.assertEqual([label for _, label in self.members(self.build(made["id"])["scene"])], ["N1", "N2"])

    def restart(self):
        self.queue.clear()          # the process is gone, and what it had queued
        job_records.jobs.clear()
        job_line.scene_builds.tickets.clear()
        job_line.queued_runs.clear()
        restarting.take_up_what_was_left()

    def die_during_the_next_run(self):
        run, args = self.queue.pop(0)
        with mock.patch.object(job_runs, "run_job", side_effect=SystemExit), self.assertRaises(SystemExit):
            run(*args)

    def test_a_run_that_takes_the_server_down_twice_is_left_for_the_person_to_start(self):
        made = self.start(1, 2).get_json()
        for _ in range(2):
            self.die_during_the_next_run()
            self.restart()
        first, second = self.build(made["id"])["people"]
        self.assertEqual(first["state"], "failed")
        self.assertIn("Run again", first["error"])
        # the one who was only waiting never ran, so restarts do not count against them
        self.assertEqual(second["state"], "waiting")
        self.assertEqual(len(self.queue), 1)

    def test_restarts_before_a_run_starts_do_not_use_up_its_tries(self):
        made = self.start(1).get_json()
        for _ in range(4):
            self.restart()
        self.assertEqual(self.build(made["id"])["people"][0]["state"], "waiting")
        self.drain()
        self.assertTrue(self.build(made["id"])["finished"])

    def test_only_the_reloaded_child_resumes_not_the_process_that_watches_it(self):
        self.start(1)
        self.queue.clear()
        job_records.jobs.clear()
        job_line.queued_runs.clear()
        with mock.patch.dict(os.environ, {"CLIP2RIG_RELOAD": "1"}):
            os.environ.pop("WERKZEUG_RUN_MAIN", None)
            restarting.take_up_what_was_left()
            self.assertEqual(self.queue, [])
            os.environ["WERKZEUG_RUN_MAIN"] = "true"
            restarting.take_up_what_was_left()
        self.assertEqual(len(self.queue), 1)

    def test_a_bad_plan_does_not_stop_the_server_from_starting(self):
        made = self.start(1).get_json()
        builds = self.scenes / "builds"
        (builds / ("0" * 32 + ".json")).write_text('{"id": "x"}')
        (builds / ("1" * 32 + ".json")).write_text("[1]")
        plan = json.loads((builds / f"{made['id']}.json").read_text())
        (builds / ("2" * 32 + ".json")).write_text(json.dumps({**plan, "id": "2" * 32, "createdAt": 0.}))
        self.queue.clear()
        job_records.jobs.clear()
        job_line.queued_runs.clear()
        real = job_records.find_job
        with mock.patch.object(job_records, "find_job", side_effect=[RuntimeError("boom"), real(made["people"][0]["job"])] + [real(made["people"][0]["job"])] * 20):
            restarting.take_up_what_was_left()
        self.assertEqual(len(self.queue), 1)

    def cancel(self, build_id):
        self.assertEqual(self.client.delete(f"/api/scene-builds/{build_id}", headers=HOST, json={"by": "user"}).status_code, 200)

    def track_by_hand(self, job):
        answer = self.client.post(f"/api/videos/{job}/track", headers=HOST, json={
            "mode": "subject", "by": "user", "anchors": [{"frame": 4, "points": [[6, 6]]}]})
        self.assertEqual(answer.status_code, 202, answer.get_json())
        self.drain()
        self.assertEqual(job_records.find_job(job)["status"], "complete")
        self.assertEqual([a["frame"] for a in job_records.find_job(job)["subjectAnchors"]], [4])

    def test_a_run_asked_for_after_cancelling_a_failed_person_is_not_dropped(self):
        self.broken = {2}
        made = self.start(1, 2).get_json()
        self.drain()
        self.broken = set()
        self.cancel(made["id"])
        self.track_by_hand(made["people"][1]["job"])

    def test_a_run_asked_for_after_removing_a_failed_person_is_not_dropped(self):
        self.broken = {2}
        made = self.start(1, 2).get_json()
        self.drain()
        self.broken = set()
        job = made["people"][1]["job"]
        self.assertEqual(self.client.delete(f"/api/scene-builds/{made['id']}/people/{job}", headers=HOST, json={"by": "user"}).status_code, 200)
        self.track_by_hand(job)

    def test_marks_are_stored_as_whoever_asked_for_the_build(self):
        for extra, by in (({}, "agent"), ({"by": "user"}, "user")):
            job_records.jobs["vid"].pop("subjectAnchors", None)
            body = {"video": "vid", "people": self.people(1, 2), **extra}
            made = self.client.post("/api/scene-builds", headers=HOST, json=body).get_json()
            self.restart()
            with mock.patch.object(job_runs, "run_job") as run:
                self.drain()
            self.assertEqual([call.args[-1] for call in run.call_args_list], [by, by])
            self.cancel(made["id"])
        answer = self.client.post("/api/scene-builds", headers=HOST,
                                  json={"video": "vid", "people": self.people(1), "by": "me"})
        self.assertEqual(answer.status_code, 400)

    def test_running_a_person_again_needs_a_current_page(self):
        self.broken = {2}
        made = self.start(1, 2).get_json()
        self.drain()
        url = f"/api/scene-builds/{made['id']}/people/{made['people'][1]['job']}"
        page = {**HOST, "Origin": "http://" + HOST["Host"]}
        self.assertEqual(self.client.post(url, headers=page, json={}).status_code, 409)
        self.assertEqual(self.client.post(url, headers=HOST, json={"by": "me"}).status_code, 400)
        self.assertEqual(self.client.post(url, headers=HOST, json=[1]).status_code, 400)
        self.assertEqual(self.queue, [])

    def test_the_build_is_pending_until_its_people_are_in_the_scene(self):
        made = self.start(1, 2).get_json()
        self.assertTrue(made["pending"])
        with mock.patch.object(job_line.scene_builds, "job_done"):
            self.drain()
        between = self.build(made["id"])
        self.assertEqual((between["pending"], between["finished"]), (True, False))
        job_line.scene_builds.advance(made["id"])
        self.assertFalse(self.build(made["id"])["pending"])

    def test_a_restart_after_the_scene_is_made_takes_up_the_camera(self):
        with mock.patch.object(job_line.scene_builds.host, "made"):
            made = self.start(1).get_json()
            self.drain()
        camera_jobs.cameras.start.assert_not_called()
        self.restart()
        camera_jobs.cameras.start.assert_called_once()

    def test_a_finished_build_is_checked_like_any_other_new_result(self):
        self.start(1, 2)
        self.drain()
        check_runs.check_scene.assert_called_once()

    def test_a_restart_checks_the_scene_even_when_its_camera_is_already_there(self):
        with mock.patch.object(job_line.scene_builds.host, "made"):
            made = self.start(1).get_json()
            self.drain()
        with mock.patch.object(job_line.scene_builds.host, "camera_wanted", return_value=False):
            self.restart()
        check_runs.check_scene.assert_called_once_with(self.build(made["id"])["scene"])
        camera_jobs.cameras.start.assert_not_called()

    def test_a_build_under_way_counts_as_busy_so_no_check_or_film_starts_beside_it(self):
        def quiet():        # nothing else says that the machine is at work
            with mock.patch.object(job_records, "jobs", {}):
                return check_runs.processing()

        seen = []
        real = job_line.scene_builds.host.made
        with mock.patch.object(job_line.scene_builds.host, "made",
                               side_effect=lambda *args: (seen.append(quiet()), real(*args))):
            self.start(1, 2)
            self.assertTrue(quiet(), "queued")
            self.drain()
        self.assertEqual(seen, [True], "between the last run and the camera solve")
        self.assertFalse(quiet())

    def test_cancelled_and_failed_builds_do_not_stay_busy(self):
        self.broken = {1, 2}
        first = self.start(1, 2).get_json()
        self.drain()
        self.assertFalse(job_line.scene_builds.busy())
        self.cancel(first["id"])
        made = self.start(3).get_json()
        self.assertTrue(job_line.scene_builds.busy())
        self.cancel(made["id"])
        self.assertFalse(job_line.scene_builds.busy())

    def test_a_crash_between_writing_the_scene_and_the_plan_makes_no_second_scene(self):
        for scene in (None, "again"):
            if scene:
                scene = self.build(made["id"])["scene"]
            made = self.start(2 if scene else 1, **({"scene": scene} if scene else {})).get_json()
            save = job_line.scene_builds._save

            def dies_once_the_scene_is_written(build):
                if any(p.get("joined") for p in build["people"]):
                    raise SystemExit
                save(build)

            run, args = self.queue.pop(0)
            with mock.patch.object(job_line.scene_builds, "_save", dies_once_the_scene_is_written), \
                    self.assertRaises(SystemExit):
                run(*args)
            self.restart()
            self.drain()
            done = self.build(made["id"])
            self.assertTrue(done["finished"], done)
            self.assertEqual(len(self.get("scenes").get_json()["scenes"]), 1)
        self.assertEqual(self.members(done["scene"]), [("P1", "N1"), ("P2", "N2")])

    def test_a_list_for_a_body_is_refused_not_an_error(self):
        made = self.start(1).get_json()
        self.drain()
        scene = self.build(made["id"])["scene"]
        for method, url in ((self.client.post, "/api/videos/vid/copy"), (self.client.put, f"/api/scenes/{scene}"),
                            (self.client.post, "/api/scenes")):
            self.assertEqual(method(url, headers=HOST, json=[1]).status_code, 400, url)

    def test_one_failure_does_not_block_the_others_and_that_person_can_be_run_again(self):
        self.broken = {2}
        made = self.start(1, 2, 3).get_json()
        self.drain()
        part = self.build(made["id"])
        self.assertEqual([label for _, label in self.members(part["scene"])], ["N1", "N3"])
        self.assertEqual([(p["name"], p["state"]) for p in part["people"] if p["state"] != "done"], [("N2", "failed")])
        self.assertEqual(len(self.get("scene-builds").get_json()["builds"]), 1)
        self.broken = set()
        lost = part["people"][1]["job"]
        self.assertEqual(self.client.post(f"/api/scene-builds/{made['id']}/people/{lost}", headers=HOST,
                                          json={"by": "user"}).status_code, 202)
        self.drain()
        self.assertEqual(self.members(part["scene"]), [("P1", "N1"), ("P2", "N3"), ("P3", "N2")])
        self.assertTrue(self.build(made["id"])["finished"])

    def test_two_tabs_starting_the_same_scene_make_one(self):
        first, second = self.start(1, 2), self.start(1, 2)
        self.assertEqual((second.status_code, second.get_json()["id"]), (200, first.get_json()["id"]))
        self.assertEqual(len(self.queue), 2)
        other = self.start(3)
        self.assertEqual(other.status_code, 409)
        self.assertEqual(other.get_json()["build"], first.get_json()["id"])

    def test_a_person_removed_while_running_is_left_out_and_not_run_if_still_queued(self):
        made = self.start(1, 2, 3).get_json()
        running, queued = made["people"][0]["job"], made["people"][1]["job"]
        for job in (running, queued):
            self.assertEqual(self.client.delete(f"/api/scene-builds/{made['id']}/people/{job}", headers=HOST, json={"by": "user"}).status_code, 200)
        self.drain()
        self.assertEqual([label for _, label in self.members(self.build(made["id"])["scene"])], ["N3"])
        self.assertFalse((self.jobs / queued / "rig.json").exists())
        self.assertEqual(job_records.find_job(queued)["status"], "ready")

    def test_cancelling_runs_nothing_more_and_makes_no_scene(self):
        made = self.start(1, 2).get_json()
        self.assertEqual(self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST, json={"by": "user"}).status_code, 200)
        self.drain()
        self.assertEqual(self.get("scenes").get_json()["scenes"], [])
        self.assertEqual(self.get("scene-builds").get_json()["builds"], [])

    def test_people_are_added_to_a_scene_that_exists(self):
        scene = self.build(self.start(1).get_json()["id"])
        self.drain()
        scene = self.build(scene["id"])["scene"]
        self.assertEqual(self.start(2, scene=scene).status_code, 202)
        self.drain()
        self.assertEqual(self.members(scene), [("P1", "N1"), ("P2", "N2")])

    def test_what_cannot_be_tracked_is_refused_before_anything_is_made(self):
        for people in ([], self.people(*range(9)), [{"name": "", "frame": 1, "point": [1, 1]}],
                       [{"name": "a", "frame": 10**6, "point": [1, 1]}], [{"name": "a", "frame": 1, "point": [-1, 1]}]):
            answer = self.client.post("/api/scene-builds", headers=HOST, json={"video": "vid", "people": people, "by": "user"})
            self.assertEqual(answer.status_code, 400, people)
        self.assertEqual((self.queue, list(self.jobs.glob("*/preview.mp4"))), ([], [self.jobs / "vid" / "preview.mp4"]))


class Answers(Fixture):
    """What was answered is kept by the server, so the last answer can be undone from any page."""

    def setUp(self):
        super().setUp()
        self.scene = None
        made = self.start(1, 2).get_json()
        self.drain()
        self.scene = self.build(made["id"])["scene"]
        self.job = made["people"][1]["job"]

    def answer(self, answer, id_="last", by="user", **extra):
        return self.client.post(f"/api/scenes/{self.scene}/cast", headers=HOST,
                                json={"id": id_, "answer": answer, "by": by, **extra})

    def marks(self):
        return [(a["frame"], a["points"][0]) for a in job_records.find_job(self.job)["subjectAnchors"]]

    def last(self):
        return self.get(f"scenes/{self.scene}/cast").get_json().get("last")

    def test_a_person_shown_by_hand_can_be_undone_from_a_page_that_never_saw_it(self):
        got = self.answer("at", self.job, frame=3, point=[7, 7])
        self.assertEqual(got.status_code, 202, got.get_json())
        self.drain()
        self.assertEqual(self.marks(), [(2, [5, 5]), (3, [7, 7])])
        self.assertEqual((self.last()["kind"], self.last()["label"]), ("hand", "N2"))
        self.assertEqual(self.answer("undo_last", by="agent").status_code, 409)
        self.assertEqual(self.answer("undo_last").status_code, 202)
        self.drain()
        self.assertEqual(self.marks(), [(2, [5, 5])])
        self.assertIsNone(self.last())
        self.assertEqual(self.answer("undo_last").status_code, 409)

    def test_a_chosen_candidate_is_undone_back_to_what_was_there(self):
        picked = {"job": self.job, "lost": [], "anchor": {"frame": 2, "points": [[9, 9]]}}
        with mock.patch.object(anchor_rules.cast.Cast, "pick", return_value=picked), \
                mock.patch.object(anchor_rules.cast.Cast, "question", return_value={"job": self.job, "start": 0, "end": 40}):
            self.assertEqual(self.answer(0, "q").status_code, 202)
        self.drain()
        self.assertEqual(self.marks(), [(2, [9, 9])])
        self.assertEqual(self.answer("undo_last").status_code, 202)
        self.drain()
        self.assertEqual(self.marks(), [(2, [5, 5])])

    def test_not_here_is_the_last_answer_until_undone(self):
        question = {"job": self.job, "start": 0, "end": 40}
        with mock.patch.object(anchor_rules.cast.Cast, "question", return_value=question):
            self.assertEqual(self.answer("not_here", "q").status_code, 200)
        self.assertEqual(self.last()["kind"], "not_here")
        self.assertEqual(self.answer("undo_last").status_code, 200)
        self.assertIsNone(self.last())

    def test_a_rerun_that_fails_keeps_the_skeleton_the_person_had(self):
        self.broken = {1}                               # the run with the new mark fails
        self.assertEqual(self.answer("at", self.job, frame=1, point=[700, 700]).status_code, 202)
        self.drain()
        job = job_records.find_job(self.job)
        self.assertEqual((job["status"], job["error"]), ("complete", "Could not follow."))
        self.assertEqual(self.marks(), [(2, [5, 5])])
        self.broken = set()                             # and the question can be answered again
        self.assertEqual(self.answer("at", self.job, frame=3, point=[700, 700]).status_code, 202)


class Listed(Fixture):
    """A scene being made is one row of the list of products."""

    def setUp(self):
        super().setUp()
        catalog, summaries = Catalog(products_api.HOST), Summaries(products_api.HOST, start=False)
        for patch in (mock.patch.object(products_api.products, "catalog", catalog),
                      mock.patch.object(products_api.products, "summaries", summaries)):
            patch.start()
            self.addCleanup(patch.stop)

    def rows(self):
        return self.get("outputs?view=list").get_json()["products"]

    def test_one_row_with_the_progress_then_the_scene(self):
        made = self.start(1, 2).get_json()
        for person in made["people"]:
            job_records.find_job(person["job"]).update(status="running", progress=.5)
        row, = self.rows()
        self.assertEqual((row["name"], row["url"], row["state"]["code"], row["state"]["text"]),
                         ("zoë", "/?people=vid", "running", "Building the scene 50 %"))
        self.assertEqual((row["tracked"], row["people"]), (False, []))
        gone = self.client.delete(row["api"], headers=HOST, json={"by": "user", "clip": True})
        self.assertEqual(gone.status_code, 409, gone.get_json())
        self.drain()
        row, = self.rows()
        self.assertEqual((row["kind"], row["state"]["code"]), ("scene", "done"))

    def test_cancelling_takes_the_copied_videos_off_the_list_and_keeps_the_upload(self):
        made = self.start(1, 2, 3).get_json()
        first, *copies = (person["job"] for person in made["people"])
        self.drain(1)
        self.assertEqual(self.client.delete(f"/api/scene-builds/{made['id']}/people/{copies[0]}",
                                            headers=HOST, json={"by": "user"}).status_code, 200)
        self.assertEqual(self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST, json={"by": "user"}).status_code, 200)
        self.drain()
        row, = self.rows()
        self.assertEqual((row["kind"], row["name"], len(row.get("versions") or [])), ("video", "zoë.mp4", 0))
        self.assertTrue(all((self.jobs / job / "preview.mp4").is_file() for job in copies))

    def test_a_failed_person_adds_no_row_of_their_own(self):
        self.broken = {2}
        self.start(1, 2)
        self.drain()
        row, = self.rows()
        self.assertEqual(row["kind"], "scene")

    def test_when_nobody_could_be_read_the_row_says_why(self):
        self.broken = {1, 2}
        self.start(1, 2)
        self.drain()
        row, = self.rows()
        self.assertEqual((row["url"], row["state"]["code"]), ("/?people=vid", "failed"))
        self.assertEqual(row["state"]["text"], "Failed: N1: Could not follow.")


class CardFull(Base):
    """A run that the graphics card had no room for."""

    class OutOfMemoryError(RuntimeError):
        pass

    def run_rig(self, *raised):
        job = {"id": "full", "name": "a.mp4", "status": "running", "media": MEDIA, "createdAt": 1.}
        (self.jobs / "full").mkdir()
        (self.jobs / "full" / "preview.mp4").write_bytes(b"video")
        job_records.jobs["full"] = job
        marks = {1: [[5, 5]]}
        with mock.patch.object(job_runs, "subject_pose", side_effect=raised) as pose, \
                mock.patch.object(job_line.card, "free", return_value=None), \
                mock.patch.object(job_line.card, "PAUSES", (0., .01, .01)), \
                mock.patch.object(cast_scanning.memory, "release_card") as release:
            job_runs.run_job(job, "subject", marks, job_runs.stages_of(job, "subject", False))
        return job, pose.call_count, release.call_count

    def test_it_is_tried_once_more_after_the_card_is_let_go(self):
        job, calls, released = self.run_rig(self.OutOfMemoryError("x"), ValueError("Second time."))
        self.assertEqual((calls, released, job["error"]), (2, 1, "Second time."))

    def test_after_a_few_repeats_it_says_the_card_is_full(self):
        job, calls, _ = self.run_rig(self.OutOfMemoryError("x"), *[RuntimeError("CUDA out of memory.")] * 3)
        self.assertEqual((calls, job["status"]), (4, "ready"))
        self.assertIn("The graphics card ran out of memory. It is not clear", job["error"])
        self.assertNotIn("shorter", job["error"])

    def test_the_words_of_other_libraries_for_a_full_card_count_too(self):
        for text in ("CUDA_ERROR_OUT_OF_MEMORY", "CUDA BFCArena Failed to allocate memory for requested buffer of size 1",
                     "CUBLAS failure 3: the resource allocation failed"):
            self.assertTrue(job_runs.card_full(RuntimeError(text)), text)
        self.assertFalse(job_runs.card_full(RuntimeError("boom")))


if __name__ == "__main__":
    unittest.main()

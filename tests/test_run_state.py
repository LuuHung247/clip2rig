"""What a page is told of work that waits, and the order of the line."""

import os
import threading
import unittest
from unittest import mock

import numpy as np

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, camera_jobs, check_runs, quality_api, camera_api, job_runs,
    products_api, builds_api, restarting,
)
from clip2rig import ledger
from clip2rig.interchange import auto_check, quality_run
from clip2rig.tracking import sam_tracking, sam_video, sam_click
from clip2rig.tracking.memory import JobExecutor
from tests.test_interchange_api import HOST
from tests.test_scene_build import Fixture

RUN_JOB = job_runs.run_job        # the fixture puts a stand-in in its place


class Line(Fixture):
    def held(self):
        """The first run of the line, under way until the returned event is set."""
        began, release = threading.Event(), threading.Event()
        run, args = self.queue.pop(0)
        with mock.patch.object(job_runs, "run_job", lambda *a, **k: (began.set(), release.wait(30))):
            thread = threading.Thread(target=run, args=args)
            thread.start()
            self.assertTrue(began.wait(10))
        self.addCleanup(thread.join, 10)
        self.addCleanup(release.set)
        return release

    def test_a_queued_run_says_its_place_and_what_it_waits_for(self):
        first, second = self.start(1, 2).get_json()["people"]
        self.held()
        told = self.get(f"videos/{second['job']}").get_json()
        self.assertEqual((told["queuePlace"], told["mode"]), (1, "subject"))
        self.assertIn("building the skeleton", told["queueBehind"])
        self.assertIn(job_records.find_job(first["job"])["name"], told["queueBehind"])
        person = self.get("scene-builds?video=vid").get_json()["builds"][0]["people"][1]
        self.assertEqual((person["place"], person["behind"]), (1, told["queueBehind"]))

    def test_a_run_taken_up_after_a_restart_already_says_its_mode(self):
        made = self.start(1).get_json()
        self.queue.clear()
        job_records.jobs.clear()
        job_line.queued_runs.clear()
        job_line.scene_builds.tickets.clear()
        restarting.take_up_what_was_left()
        self.assertEqual(self.get(f"videos/{made['people'][0]['job']}").get_json()["mode"], "subject")

    def test_a_camera_nobody_asked_for_goes_behind_every_waiting_run(self):
        solved = mock.Mock()
        camera_api.background.submit(solved, webapp.JOBS / "vid")
        self.start(1)
        self.drain(1)           # the camera's turn: a run waits
        solved.assert_not_called()
        self.assertEqual(len(self.queue), 2)
        self.drain(1)           # the run
        self.drain()
        solved.assert_called_once()

    def test_the_camera_of_a_new_scene_is_solved_in_that_way(self):
        self.start(1)
        self.drain()
        self.assertIs(camera_jobs.cameras.start.call_args.args[5], camera_api.background)


class Camera(Fixture):
    def test_a_queued_solve_says_its_place(self):
        line = JobExecutor(max_workers=1)
        release = threading.Event()
        self.addCleanup(line.shutdown)
        self.addCleanup(release.set)
        line.submit(release.wait, 30)
        folder = webapp.JOBS / "vid"
        line.submit(print)
        line.submit(camera_jobs.cameras._solve, folder)
        queued = {"status": "running", "progress": 0., "detail": None, "error": None}
        with mock.patch.object(job_line, "executor", line), \
                mock.patch.object(camera_jobs.cameras, "status", side_effect=lambda _: dict(queued)):
            told = camera_api.camera_status(folder)
            self.assertEqual((told["queuePlace"], told["queueBehind"]), (2, "other work"))
            release.set()
            line.submit(lambda: None).result(10)
            self.assertNotIn("queuePlace", camera_api.camera_status(folder))

    def test_only_a_solve_that_began_is_counted_against_taking_it_up_again(self):
        made = self.start(1).get_json()
        self.drain()
        builds = job_line.scene_builds
        folder = webapp.JOBS / builds.load(made["id"])["follow"]
        with mock.patch.object(builds_api.BuildHost, "camera_wanted", return_value=True), \
                mock.patch.object(builds_api.BuildHost, "made") as again:
            for _ in range(5):          # restarts while it waits
                builds._resume_camera(made["id"])
            self.assertEqual(again.call_count, 5)
            for _ in range(ledger.TRIES):       # and two that took the server down
                camera_api.background.turn(mock.Mock(), folder)
            builds._resume_camera(made["id"])
        self.assertEqual(again.call_count, 5)
        self.assertNotIn("follow", builds.load(made["id"]))


class SharedClick(Fixture):
    def test_the_error_names_the_person_and_frame_and_only_choosing_again_is_offered(self):
        made = self.start(1).get_json()
        failed = sam_click.SharedBody()
        failed.frame = 41
        with mock.patch.object(job_runs, "run_job", RUN_JOB), \
                mock.patch.object(job_runs, "subject_pose", side_effect=failed):
            self.drain()
        person = self.build(made["id"])["people"][0]
        self.assertEqual(person["error"], "Cannot separate N1 at the clicked point, frame 42: the box around that point is already "
                         "another character's. Drop this mark and pick again on that person's body, or on a frame that shows them better.")
        self.assertTrue(person["chooseAgain"])
        again = self.client.post(f"/api/scene-builds/{made['id']}/people/{person['job']}", headers=HOST, json={})
        self.assertEqual(again.status_code, 409)


class Checks(unittest.TestCase):
    def setUp(self):
        self.thread = auto_check.CheckThread(lambda: True, start=False)
        self.jobs = quality_run.Jobs()
        for module, target, stand_in in ((check_runs, "check_thread", self.thread), (job_line, "under_way", "rigging fight.mp4")):
            patch = mock.patch.object(module, target, stand_in)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(check_runs, "processing", lambda: True)
        patch.start()
        self.addCleanup(patch.stop)

    def told(self, key):
        with mock.patch.object(request_book, "book", return_value=mock.Mock(stopped=lambda: [])):
            return quality_api.asked_status(self.jobs, key)

    def test_an_automatic_check_says_what_it_waits_for(self):
        self.jobs.queue("one", lambda **_: None, self.thread)
        told = self.told("one")
        self.assertEqual((told["queued"], told["waiting"]), (True, True))
        self.assertEqual(told["detail"], "Waiting for the machine to finish rigging fight.mp4")

    def test_an_asked_check_says_how_many_are_before_it(self):
        for key in ("one", "two"):
            self.jobs.start(key, lambda **_: None, self.thread)
        self.assertEqual(self.told("two")["detail"], "Waiting for its turn · 1 checks or films are ahead")
        self.assertEqual((self.told("two")["queued"], self.told("two")["waiting"]), (True, False))
        self.assertEqual(self.told("one")["detail"], "About to start")


class Following(unittest.TestCase):
    """The frames done are told while SAM goes, not only at the end of a chunk."""

    def test_every_frame_counts_from_the_start(self):
        said = []

        def direction(*args, **kwargs):
            sam_video.frame_seen()
            sam_video.frame_seen()
            args[11](50)
            return {0: np.array([0, 0, 4, 4], float)}, False

        reader = mock.Mock(reviewed_boxes={}, describe=lambda *a: [None])
        with mock.patch.object(sam_video, "predictor", return_value=None), \
                mock.patch.object(sam_video, "load_chunk"), \
                mock.patch.object(sam_click, "click_seed", return_value=None), \
                mock.patch.object(sam_tracking, "track_direction", direction):
            sam_tracking.sam_sections(None, reader, {0: (1, 1)}, [(0, 0, 100)], (8, 8), ".", 10,
                                      lambda key, ratio, detail=None: said.append(detail),
                                      lambda *a: (0, np.array([0, 0, 4, 4], float)), search_unmarked=False)
        counts = [detail.rsplit(", ", 1)[1] for detail in said]
        self.assertEqual(counts, ["0/100 frames", "1/100 frames", "2/100 frames", "50/100 frames",
                                  "51/100 frames", "52/100 frames", "100/100 frames"])
        sam_video.frame_seen()
        self.assertEqual(len(said), 7)


if __name__ == "__main__":
    unittest.main()


class Start(unittest.TestCase):
    """What only the running app does."""

    def started(self, auto_cast):
        with mock.patch.object(job_runs, "cast_after_tracking", False), \
                mock.patch.object(job_runs, "queue_after_tracking", False), \
                mock.patch.object(check_runs.auto_checks, "enabled", False), \
                mock.patch.dict(os.environ, {"CLIP2RIG_AUTO_CAST": auto_cast, "CLIP2RIG_RELOAD": "0"}), \
                mock.patch.object(job_line, "executor"), mock.patch.object(webapp.app, "run"), \
                mock.patch.object(restarting, "take_up_what_was_left"), mock.patch.object(builds_api, "warm_lists"), \
                mock.patch.object(products_api, "check_outdated"), mock.patch.object(restarting, "leave"):
            server.main()
            return job_runs.cast_after_tracking

    def test_the_server_scans_for_people_after_tracking_unless_told_not_to(self):
        self.assertTrue(self.started("1"))
        self.assertFalse(self.started("0"))

    def test_a_scan_in_the_line_behind_a_run_that_waits_for_the_card_holds_nothing_back(self):
        waiting = threading.Event()
        waiting.set()
        with mock.patch.dict(job_line.cast_scans, {"s": {"state": "queued"}}, clear=True), \
                mock.patch.dict(job_records.jobs, clear=True), mock.patch.object(job_line, "card_waiting", waiting):
            self.assertFalse(check_runs.processing())

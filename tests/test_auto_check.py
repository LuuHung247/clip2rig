"""The quality check that starts by itself once an export's data is final."""

import contextlib
import io
import json
import threading
import time
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import (
    webapp, job_records, job_line, anchor_rules, run_files, camera_jobs, motion_docs, check_runs,
    cast_scanning, job_runs, frames_api, products_api,
)
from clip2rig.interchange import auto_check, quality, quality_run
from clip2rig.outputs.summary import Summaries
from tools import rig_qa_verdict
from tests.test_interchange_api import HOST, SCENE
from tests.test_interchange_moho import camera
from tests.test_quality_gate import Gate


class Stepped(auto_check.CheckThread):
    def __init__(self, busy=lambda: False):
        super().__init__(busy, start=False, hold=motion_docs.exporting_now)

    def run_all(self):
        while self.step():
            pass


class Queue:
    """An executor that runs when told to."""

    def __init__(self):
        self.waiting = []

    def submit(self, run, *args):
        self.waiting.append((run, args))

    submit_idle = submit

    def run_all(self):
        while self.waiting:
            run, args = self.waiting.pop(0)
            run(*args)


class Auto(Gate):
    def setUp(self):
        super().setUp()
        self.assertFalse(check_runs.auto_checks.enabled, "importing the server must not switch checks on")
        # The real check thread, stepped by hand: nothing runs until run_all().
        self.queue = Stepped(check_runs.processing)
        for patch in (mock.patch.object(check_runs.auto_checks, "enabled", True),
                      mock.patch.object(check_runs.auto_checks, "executor", self.queue),
                      mock.patch.object(check_runs, "check_thread", self.queue)):
            patch.start()
            self.addCleanup(patch.stop)

    def check(self, options="", **body):
        response = self.client.post(self.url(options=options), headers=HOST, json=body or None)
        self.assertEqual(response.status_code, 202, response.data)
        self.queue.run_all()
        return self.verdict()

    def checked(self):
        return [args[args.index("--out") + 1] for module, args in self.commands if module == "tools.rig_qa"]

    def verdict(self, base=f"scenes/{SCENE}"):
        return self.get(f"{base}/motion/quality").json

    def new_scene(self):
        response = self.client.post("/api/scenes", headers=HOST, json={
            "name": "New", "members": [{"job": "alpha"}, {"job": "beta"}]})
        self.assertEqual(response.status_code, 201, response.data)
        return response.json["id"]


class TriggerTests(Auto):
    def test_a_new_scene_is_checked_without_asking(self):
        scene = self.new_scene()
        self.assertEqual(self.verdict(f"scenes/{scene}")["job"]["state"], "running")
        self.queue.run_all()
        self.assertEqual(self.verdict(f"scenes/{scene}")["verdict"], "PASS")
        self.assertEqual(len(self.checked()), 1)
        self.assertIn(scene, self.checked()[0])

    def test_tracking_checks_the_video_and_the_scenes_that_hold_it(self):
        job = job_records.find_job("alpha")
        with mock.patch.dict(job_records.jobs, {"alpha": job}), \
                mock.patch.object(job_runs, "human_pose", return_value=([], "x")), \
                mock.patch.object(job_runs, "export_rig"), mock.patch.object(run_files, "warm_motion"), \
                mock.patch.object(job_records, "save_meta"):
            job.update(status="running")
            job_runs.run_job(job, "human", {}, mock.Mock())
            self.queue.run_all()
        self.assertEqual(self.verdict()["verdict"], "PASS")
        self.assertEqual(self.verdict("videos/alpha")["verdict"], "PASS")
        self.assertEqual(len(self.checked()), 2)

    def test_a_camera_solve_checks_the_video_and_the_scenes_that_use_it(self):
        with mock.patch.object(camera_jobs.cameras, "extract", lambda *a, **k: camera()):
            response = self.client.post("/api/videos/alpha/camera", headers=HOST, json={})
        self.assertEqual(response.status_code, 202, response.data)
        self.queue.run_all()
        self.assertEqual(self.verdict()["verdict"], "PASS")
        self.assertEqual(self.verdict("videos/alpha")["verdict"], "PASS")

    def test_data_already_checked_is_not_checked_again(self):
        self.check()
        check_runs.check_outputs("alpha")
        self.queue.run_all()
        self.assertEqual(len([c for c in self.checked() if SCENE in c]), 1)

    def test_it_runs_politely_and_a_person_s_check_does_not(self):
        with mock.patch.object(quality_run, "run_child", wraps=self.child) as child:
            self.new_scene()
            self.queue.run_all()
            self.assertEqual(sorted(child.call_args.kwargs), ["low", "stop"])
            self.check()
            self.assertEqual(child.call_args.kwargs, {})
        args = self.commands[0][1]
        self.assertEqual(args[args.index("--workers") + 1], "1")

    def test_switched_off_nothing_starts(self):
        with mock.patch.object(check_runs.auto_checks, "enabled", False):
            self.new_scene()
        self.assertFalse(self.queue.step())

    def test_reading_old_items_starts_nothing(self):
        for path in ("scenes", f"scenes/{SCENE}", "videos/alpha", f"scenes/{SCENE}/motion/quality", "products"):
            self.get(path)
        self.assertFalse(self.queue.step())

    def test_a_failed_check_fails_no_job_and_is_said(self):
        with mock.patch.object(quality_run, "run_child", lambda *a, **k: 2):
            scene = self.new_scene()
            self.queue.run_all()
        view = self.verdict(f"scenes/{scene}")
        self.assertEqual((view["verdict"], view["job"]["state"]), ("UNCHECKED", "error"))
        self.assertEqual(self.get("videos/alpha").json["status"], "complete")


class OutdatedTests(Auto):
    """After the rules change every stored result is out of date."""

    def setUp(self):
        super().setUp()
        self.check()
        self.new = self.new_scene()
        self.queue.run_all()
        self.commands.clear()
        self.made_with = rig_qa_verdict.QA_VERSION
        # The list of products reads on a thread of its own, which would outlive the folders of this test.
        for patch in (mock.patch.object(rig_qa_verdict, "QA_VERSION", "newer rules"),
                      mock.patch.object(products_api.products, "summaries", Summaries(products_api.HOST, start=False))):
            patch.start()
            self.addCleanup(patch.stop)

    def names(self):
        return [path.split("/")[-4].removesuffix(".quality") for path in self.checked()]

    def another_clip(self):
        """A newer scene of a clip of its own."""
        (self.jobs / "beta" / "preview.mp4").write_bytes(b"another upload")
        response = self.client.post("/api/scenes", headers=HOST, json={
            "name": "Other clip", "members": [{"job": "beta"}, {"job": "alpha"}]})
        self.queue.run_all()
        self.commands.clear()
        return response.json["id"]

    def test_the_current_ones_are_checked_again_by_themselves_newest_first(self):
        with mock.patch.object(rig_qa_verdict, "QA_VERSION", "older rules"):
            other = self.another_clip()
        products_api.check_outdated()
        self.queue.run_all()
        self.assertEqual(self.names(), [other, self.new])     # videos never checked are left alone

    def test_one_that_is_opened_while_it_waits_goes_ahead_of_the_others(self):
        with mock.patch.object(rig_qa_verdict, "QA_VERSION", "older rules"):
            other = self.another_clip()
        products_api.check_outdated()
        self.queue.step()                                   # what is out of date is looked up first
        view = self.verdict(f"scenes/{self.new}")
        self.assertEqual((view["job"]["state"], view["previous"]), ("running", "Passed"))
        listed = {s["id"]: s for s in self.get("scenes").json["scenes"]}
        self.assertEqual((listed[self.new]["checking"], listed[self.new]["previous"]), ("waiting", "Passed"))
        self.queue.run_all()
        self.assertEqual(self.names(), [self.new, other])

    def test_a_result_that_only_the_data_left_behind_is_checked_again_too(self):
        with mock.patch.object(rig_qa_verdict, "QA_VERSION", self.made_with):
            products_api.check_outdated()
            self.queue.run_all()
            self.assertEqual(self.names(), [])          # nothing changed, nothing is checked
            # As after a new version of the motion code: an export holds other data, the rules are the same.
            path = self.jobs / "alpha" / "rig.json"
            data = json.loads(path.read_text())
            for joint in data["frames"][3]["joints"].values():
                joint["x"] += 9
            path.write_text(json.dumps(data))
            self.touch(path)
            products_api.check_outdated()
            self.queue.run_all()
            self.assertEqual(self.names(), [self.new])

    def test_an_older_version_is_left_until_it_is_opened(self):
        products_api.check_outdated()
        self.queue.run_all()
        self.assertEqual(self.names(), [self.new])
        view = self.verdict()                                  # the panel of the older scene
        self.assertEqual((view["job"]["state"], view["status"]["state"]), ("running", "waiting"))
        self.assertEqual(view["status"]["text"], "Waiting to be checked again · earlier result: Passed (out of date)")
        self.queue.run_all()
        self.assertEqual(self.names(), [self.new, SCENE])
        self.assertEqual(self.verdict()["verdict"], "PASS")

    def test_the_page_of_an_older_version_opens_it_too(self):
        self.get(f"outputs/scene/{SCENE}")
        self.queue.run_all()
        self.assertEqual(self.names(), [SCENE])

    def test_the_list_of_products_opens_nothing(self):
        self.get("outputs?view=list")
        self.get("scenes")
        self.assertEqual(self.names(), [])
        self.assertNotIn("running", [check_runs.checks.status(str(self.scenes / f"{SCENE}.quality" / "all"))["state"]])

    def test_what_is_in_the_bin_is_not_checked(self):
        (self.scenes / f"{self.new}.removed").write_text("1")
        (self.scenes / f"{SCENE}.removed").write_text("1")
        products_api.check_outdated()
        self.queue.run_all()
        self.assertEqual(self.names(), [])

    def members_checked(self):
        with mock.patch.object(rig_qa_verdict, "QA_VERSION", self.made_with):
            check_runs.check_outputs("alpha")
            check_runs.check_outputs("beta")
            self.queue.run_all()
        self.commands.clear()

    def test_an_outdated_scene_opened_is_checked_before_a_member_opened_before_it(self):
        self.members_checked()
        check_runs.recheck("video", "alpha")
        check_runs.recheck("scene", SCENE)
        self.queue.run_all()
        self.assertEqual(self.names(), [SCENE, "alpha"])

    def test_an_outdated_member_opened_overtakes_no_other_member(self):
        self.members_checked()
        check_runs.check_outputs("beta")
        check_runs.recheck("video", "alpha")
        self.queue.run_all()
        self.assertEqual([name for name in self.names() if name in ("alpha", "beta")], ["beta", "alpha"])

    def test_what_has_just_been_made_goes_before_them(self):
        products_api.check_outdated()
        self.queue.step()
        third = self.new_scene()
        self.queue.run_all()
        self.assertIn(third, self.checked()[0])


class WaitTests(Auto):
    def test_it_waits_while_a_video_is_tracked_or_a_camera_solved(self):
        self.assertFalse(check_runs.processing())
        for busy in (mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}),
                     mock.patch.dict(job_records.jobs, {"x": {"status": "preparing"}}),
                     mock.patch.dict(camera_jobs.cameras.running, {"x": {}})):
            with busy:
                self.assertTrue(check_runs.processing())
        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):
            scene = self.new_scene()
            self.queue.run_all()
            job = self.verdict(f"scenes/{scene}")["job"]
            self.assertEqual((job["state"], job["waiting"], job["detail"]), ("running", True, "Waiting for the machine to finish what is running"))
            self.assertEqual(self.checked(), [])
        self.queue.run_all()
        self.assertEqual(len(self.checked()), 1)


class SceneFirstTests(Auto):
    """What somebody waits for after a build is the scene's verdict, not its members' own."""

    def of_a_scene(self):
        return [Path(path).parts[-4] == "scenes" or ".quality" in path for path in self.checked()]

    def test_scenes_are_checked_before_the_members_queued_before_them(self):
        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):    # the build: nothing starts yet
            check_runs.check_outputs("alpha")
            check_runs.check_outputs("beta")
            self.new_scene()
            check_runs.check_outputs("alpha")       # its camera has just been solved
        self.queue.run_all()
        # the new scene and the one that already held them, then the two members
        self.assertEqual(self.of_a_scene(), [True, True, False, False], self.checked())

    def test_the_scene_s_line_counts_no_member_ahead_of_it(self):
        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):
            check_runs.check_outputs("beta")        # also asks for the scene that already holds beta
            scene = self.new_scene()
        store = webapp.SCENES / f"{scene}.quality" / "all"
        self.assertEqual(self.queue.ahead(check_runs.checks.entry(str(store))), 1)     # that scene, not beta
        self.queue.run_all()

    def test_scenes_keep_their_own_order(self):
        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):
            first, second = self.new_scene(), self.new_scene()
        self.queue.run_all()
        order = [path for path in self.checked() if first in path or second in path]
        self.assertIn(first, order[0])
        self.assertIn(second, order[1])


class HeldTests(Auto):
    def test_an_upload_and_a_cast_scan_are_work_too(self):
        with mock.patch.dict(job_records.jobs, {"x": {"status": "uploading"}}):
            self.assertTrue(check_runs.processing())
        seen = []

        def scan(*_args, **_kwargs):
            seen.append(check_runs.processing())
            raise RuntimeError("no model")

        deck = mock.Mock()
        deck.missing.return_value = [(0, 10, 5, [])]
        with mock.patch.dict(job_line.cast_scans, clear=True), mock.patch.object(job_line, "executor") as worker, \
                mock.patch.object(anchor_rules.cast, "Cast", return_value=deck), \
                mock.patch.object(cast_scanning.cast_scan, "scan", scan), \
                mock.patch.object(cast_scanning, "cast_cues", return_value=["histogram"]), \
                mock.patch.object(cast_scanning, "give_back"), mock.patch.object(frames_api, "give_back"):
            cast_scanning.queue_scan("s")
            self.assertTrue(check_runs.processing(), "queued")
            cast_scanning.queue_scan("s")
            worker.submit.assert_called_once_with(cast_scanning.scan_cast, "s")
            with self.assertLogs(webapp.app.logger, "ERROR"):
                cast_scanning.scan_cast("s")
            self.assertEqual(seen, [True], "running")
            self.assertFalse(check_runs.processing(), "a scan that failed holds nothing")

    def test_no_check_starts_while_a_file_is_exported(self):
        seen = []

        def export(target):
            scene = self.new_scene()
            self.queue.run_all()
            seen.append((scene, list(self.checked()), check_runs.processing()))
            return {}

        with mock.patch.object(motion_docs, "send_motion", export):
            self.get(f"scenes/{SCENE}/motion/export?format=json")
        [(scene, checked, stops)] = seen
        self.assertEqual((checked, stops), ([], False))        # held back; one under way is not stopped
        self.queue.run_all()
        self.assertIn(scene, self.checked()[0])


class ManualTests(Auto):
    """What a person asks for runs on the check thread, not on the queue of tracking and camera solves."""

    def setUp(self):
        super().setUp()
        self.gpu = Queue()
        patch = mock.patch.object(job_line, "executor", self.gpu)
        patch.start()
        self.addCleanup(patch.stop)

    def ask(self, scene=SCENE, tail="quality", options="", **body):
        return self.client.post(f"/api/scenes/{scene}/motion/{tail}{options}", headers=HOST, json=body or None)

    def test_checks_and_films_do_not_queue_with_tracking(self):
        self.assertEqual(self.ask().status_code, 202)
        self.assertEqual(self.ask(tail="film").status_code, 202)
        self.assertEqual(self.gpu.waiting, [])
        self.queue.run_all()
        self.assertEqual([module for module, _args in self.commands], ["tools.rig_qa", "tools.scene_film"])

    def test_a_person_does_not_wait_and_goes_first(self):
        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):
            self.new_scene()
            self.assertEqual(self.ask().status_code, 202)
            self.queue.run_all()
            self.assertEqual(len(self.checked()), 1)
            self.assertIn(SCENE, self.checked()[0])
        self.queue.run_all()
        self.assertEqual(len(self.checked()), 2)

    def test_it_takes_over_a_waiting_automatic_check(self):
        scene = self.new_scene()
        with mock.patch.object(quality_run, "run_child", wraps=self.child) as child:
            self.assertEqual(self.ask(scene, cast={"version": 1, "rig": [{"id": "P1"}]}).status_code, 202)
            self.assertFalse(self.verdict(f"scenes/{scene}")["job"]["waiting"])
            self.queue.run_all()
        self.assertEqual((len(self.checked()), child.call_args.kwargs), (1, {}))
        self.assertIn("--cast", self.commands[0][1])
        self.assertEqual(self.verdict(f"scenes/{scene}")["job"]["state"], "idle")

    def test_taking_over_with_other_options_still_checks_the_default_export(self):
        scene = self.new_scene()
        self.assertEqual(self.ask(scene, options="?smooth=0").status_code, 202)
        self.queue.run_all()
        self.assertEqual(len(self.checked()), 2)
        self.assertEqual(self.verdict(f"scenes/{scene}")["verdict"], "PASS")

    def test_a_check_already_running_is_not_started_twice(self):
        seen = []

        def child(module, args, progress, seconds, low=False):
            seen.append(self.ask().status_code)
            return self.child(module, args, progress, seconds, low)

        with mock.patch.object(quality_run, "run_child", child):
            self.ask()
            self.queue.run_all()
        self.assertEqual(seen, [409])

    def test_a_cast_sent_during_a_check_is_checked_after_it(self):
        cast = {"version": 1, "rig": [{"id": "P1"}]}
        answers = []

        def child(module, args, progress, seconds, **kwargs):
            done = self.child(module, args, progress, seconds)
            if not answers:             # the check has read its (empty) cast
                answers.append(self.ask(cast=cast).status_code)
            return done

        with mock.patch.object(quality_run, "run_child", child):
            self.ask()
            self.queue.run_all()
        self.assertEqual(answers, [202])
        self.assertEqual(len(self.commands), 2)       # the first read the members, then theirs
        self.assertEqual(json.loads((webapp.SCENES / f"{SCENE}.quality" / "all" / "cast.json").read_text()), cast)
        self.assertEqual(self.verdict()["verdict"], "PASS")

    def test_agents_send_their_cast_even_when_a_check_is_on_its_way(self):
        from tools import rigctl_server, rigctl_results, rig_mcp_server, rig_mcp_results
        cast = {"version": 1, "rig": [{"id": "P1"}]}

        def call(path, method="GET", body=None, headers=None, raw=False):
            response = self.client.open(path, method=method, data=body, headers={**HOST, **(headers or {})})
            data = response.data if raw else response.json
            self.queue.run_all()            # the server works on while a client polls
            return data

        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):
            check_runs.check_scene(SCENE)
            with mock.patch.object(rig_mcp_server, "call", call), mock.patch.object(rig_mcp_server, "POLL_SECONDS", 0):
                rig_mcp_results.rig_quality(scene=SCENE, cast=cast)
        self.assertIn("--cast", self.commands[-1][1])
        file = self.root / "cast.json"
        file.write_text(json.dumps(cast))
        (self.scenes / f"{SCENE}.quality" / "all" / "cast.json").unlink()
        with mock.patch.dict(job_records.jobs, {"x": {"status": "running"}}):
            check_runs.check_scene(SCENE)
            before = len(self.commands)
            with mock.patch.object(rigctl_server, "call", call), mock.patch.object(rigctl_server, "POLL_SECONDS", 0), \
                    mock.patch.object(rigctl_server, "OUT", self.root / "out"), contextlib.redirect_stdout(io.StringIO()):
                rigctl_results.cmd_quality(mock.Mock(job=SCENE, scene=True, member=None, scope=None, cast=str(file), recheck=True, pictures=3))
        self.assertEqual(len(self.commands), before + 1)
        self.assertIn("--cast", self.commands[-1][1])


class BegunTests(unittest.TestCase):
    """One thread: an automatic check already under way must not make a person wait."""

    def setUp(self):
        self.thread, self.jobs, self.ran = auto_check.CheckThread(lambda: False), quality_run.Jobs(), []
        self.begun, self.films = threading.Event(), quality_run.Jobs()
        self.hold = threading.Event()           # lets the automatic run finish
        self.addCleanup(self.hold.set)

    def automatic(self, progress, stop=None):
        """As quality_run.run_check: it works until done, or until told to stop."""
        self.begun.set()
        self.ran.append("automatic")
        while not self.hold.wait(.01):
            if stop is not None and stop.is_set():
                self.ran.append("stopped")
                raise quality.Stopped()
        self.ran.append("automatic done")

    def person(self, name):
        done = threading.Event()

        def run(progress, stop=None):
            self.ran.append(name)
            done.set()
        return run, done

    def start_automatic(self):
        self.jobs.queue("scene", self.automatic, self.thread)
        self.assertTrue(self.begun.wait(5))

    def finish(self):
        self.hold.set()
        deadline = time.monotonic() + 5
        while self.jobs.status("scene")["state"] == "running" and time.monotonic() < deadline:
            time.sleep(.01)

    def test_a_job_that_starts_stops_it_and_it_runs_again_after(self):
        busy = threading.Event()
        self.thread = auto_check.CheckThread(busy.is_set)
        self.start_automatic()
        busy.set()
        deadline = time.monotonic() + 5
        while "stopped" not in self.ran and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.ran, ["automatic", "stopped"])
        self.begun.clear()
        busy.clear()
        self.assertTrue(self.begun.wait(5))
        self.finish()
        self.assertEqual(self.ran[2:], ["automatic", "automatic done"])

    def test_what_a_person_asks_for_stops_it_and_it_runs_again_after(self):
        for jobs, key in ((self.jobs, "other scene"), (self.films, "scene")):
            self.ran.clear(), self.begun.clear(), self.hold.clear()
            self.start_automatic()
            run, done = self.person("person")
            jobs.start(key, run, self.thread)
            self.assertTrue(done.wait(2), "the person waits behind the automatic check")
            self.assertEqual(self.ran[:3], ["automatic", "stopped", "person"])
            self.finish()
            self.assertEqual(self.ran, ["automatic", "stopped", "person", "automatic", "automatic done"])

    def test_the_same_check_asked_for_is_the_one_under_way(self):
        self.start_automatic()
        self.jobs.start("scene", self.person("again")[0], self.thread)       # no 409, nothing lost
        self.finish()
        self.assertEqual(self.ran, ["automatic", "automatic done"])

    def test_other_options_or_a_new_cast_go_first(self):
        for how in ({"covers": False}, {"changed": True}):
            self.ran.clear(), self.begun.clear(), self.hold.clear()
            self.start_automatic()
            run, done = self.person("person")
            self.jobs.start("scene", run, self.thread, **how)
            self.assertTrue(done.wait(2))
            self.finish()
            # The automatic one is queued again; a real one then finds its report made.
            self.assertEqual(self.ran, ["automatic", "stopped", "person", "automatic", "automatic done"], how)


class AgainTests(unittest.TestCase):
    def test_one_run_per_key_and_one_more_for_what_changed_meanwhile(self):
        jobs, queue, runs = quality_run.Jobs(), Queue(), []

        def run(progress):
            runs.append(len(runs))
            if len(runs) == 1:          # the data changes twice while this runs
                jobs.queue("k", run, queue)
                jobs.queue("k", run, queue)
                self.assertEqual(queue.waiting, [])
                jobs.start("k", run, queue)      # asked for: it is the run under way
                self.assertEqual(queue.waiting, [])

        jobs.queue("k", run, queue)
        first, args = queue.waiting.pop()
        first(*args)
        self.assertEqual(jobs.status("k")["state"], "running")     # never idle in between
        queue.run_all()
        self.assertEqual((runs, jobs.status("k")["state"]), ([0, 1], "idle"))


class LowTests(unittest.TestCase):
    def test_a_stopped_child_dies_with_everything_it_started(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "sleeper.py").write_text("import time\nprint('PROGRESS .1 x', flush=True)\ntime.sleep(60)\n")
            stop, began = threading.Event(), time.monotonic()
            with mock.patch.object(quality, "CODE", Path(folder)), self.assertRaises(quality.Stopped):
                quality_run.run_child("sleeper", [], lambda *_: stop.set(), 30, low=True, stop=stop)
            self.assertLess(time.monotonic() - began, 10)

    def test_a_low_child_is_niced(self):
        with mock.patch.object(quality_run.subprocess, "Popen") as popen:
            popen.return_value.stdout = []
            popen.return_value.wait.return_value = 0
            popen.return_value.poll.return_value = 0
            quality_run.run_child("m", [], None, 5, low=True)
            self.assertEqual(popen.call_args.args[0][:3], ["nice", "-n", "19"])
            quality_run.run_child("m", [], None, 5)
            self.assertNotEqual(popen.call_args.args[0][0], "nice")


if __name__ == "__main__":
    unittest.main()

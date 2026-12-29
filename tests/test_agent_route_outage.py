"""The scene route when the server restarts, errs or is slow, and what scripts read from its output."""

import contextlib
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from http.client import RemoteDisconnected
from pathlib import Path
from unittest import mock
from urllib.error import URLError

from tools import rig_route_state, rigctl
from tests.test_agent_route import (JOB, MEDIA, OTHER, SCENE, Case, build, empty_queue, scene_routes)

BASE = f"/api/scenes/{SCENE}"
GONE = [URLError(ConnectionRefusedError(111, "refused")), RemoteDisconnected("closed"), ConnectionResetError(104, "reset"),
        502]


class Clock:
    """time.monotonic and time.sleep that cost nothing."""

    def __init__(self, test):
        self.now = 0.
        for name, value in (("monotonic", lambda: self.now), ("sleep", self.sleep)):
            patch = mock.patch.object(rig_route_state.time, name, value)
            patch.start()
            test.addCleanup(patch.stop)

    def sleep(self, seconds):
        self.now += seconds


class Tools(Case):
    def tool(self, name, **arguments):
        from tools import rig_mcp
        found = rig_mcp.handle({"method": "tools/call", "params": {"name": name, "arguments": arguments}})
        first = found["content"][0]["text"]
        return (first if found["isError"] else json.loads(first)), found["isError"]


class Outage(Tools):
    def holes(self, **more):
        routes = scene_routes(**more)
        routes[("GET", f"/api/videos/{OTHER}/agent")] = empty_queue(tasks=[{"id": "t1"}])
        return routes

    def flaky(self, routes, path, failure, times=3, method="GET"):
        routes[(method, path)] = [failure] * times + [routes[(method, path)]]
        return routes

    def test_a_read_that_fails_and_recovers_changes_nothing(self):
        for path in (BASE, "/api/scene-builds", f"/api/videos/{OTHER}/agent", f"{BASE}/cast", f"{BASE}/motion/quality",
                     f"/api/videos/{JOB}/camera", f"{BASE}/coverage"):
            for failure in (502, RemoteDisconnected("closed")):
                with self.subTest(path=path, failure=failure):
                    self.serve(self.flaky(self.holes(), path, failure))
                    said, code = self.run_cli("scene", SCENE)
                    self.assertEqual(code, 3, said)
                    self.assertIn(f"queue {OTHER}", said[said.index("STILL OPEN:"):])
                    self.assertIn("50%", said)

    def test_every_kind_of_lost_connection_is_waited_out_by_both_tools(self):
        for failure in GONE:
            with self.subTest(failure=failure):
                routes = self.flaky(scene_routes(), f"/api/videos/{JOB}/camera", failure)
                self.serve(routes)
                said, code = self.run_cli("scene", SCENE)
                self.assertEqual(code, 0, said)
                self.assertNotIn("Traceback", said)
                self.serve(self.flaky(scene_routes(), f"/api/videos/{JOB}/camera", failure))
                said, error = self.tool("rig_scene", scene=SCENE)
                self.assertEqual((error, said["state"]), (False, "done"), said)

    def test_a_server_that_stays_away_is_still_running_not_failed_or_done(self):
        for failure in GONE:
            with self.subTest(failure=failure):
                Clock(self)
                self.serve({**scene_routes(), ("GET", BASE): failure})
                with mock.patch.object(rig_route_state, "POLL_SECONDS", 10):
                    said, code = self.run_cli("scene", SCENE, "--wait", "30")
                self.assertEqual(code, 4, said)
                self.assertIn("not answer", said)
                self.assertNotIn("There is no scene", said)
                self.assertNotIn("Traceback", said)
                with mock.patch.object(rig_route_state, "POLL_SECONDS", 10):
                    said, error = self.tool("rig_scene", scene=SCENE, seconds=30)
                self.assertEqual((error, said["state"]), (False, "running"), said)
                self.assertIn("not answer", said["note"])

    def test_an_error_the_server_explains_is_a_failure_and_is_not_asked_again(self):
        said_why = (500, {"error": "Could not check which character"})
        for path in (BASE, f"/api/videos/{JOB}/camera"):
            with self.subTest(path=path):
                Clock(self)
                fake = self.serve({**scene_routes(), ("GET", path): said_why})
                said, code = self.run_cli("scene", SCENE, "--wait", "30")
                # a message as the exit code is status 1, printed
                self.assertIsInstance(code, str, said)
                self.assertIn("Could not check which character", code)
                self.assertNotIn("not answer", said)
                self.assertEqual(len([1 for _, asked, _, _ in fake.seen if asked == path]), 1)
                said, error = self.tool("rig_scene", scene=SCENE)
                self.assertTrue(error, said)
                self.assertIn("Could not check which character", said)

    def test_a_command_that_does_not_wait_says_one_line(self):
        for failure in GONE:
            with self.subTest(failure=failure):
                fake = self.serve({("GET", "/api/outputs"): failure})
                said, code = self.run_cli("scenes")
                self.assertIsInstance(code, str, said)
                self.assertNotIn("\n", code.strip())
                self.assertEqual(len(fake.seen), 1)
                said, error = self.tool("rig_scene")
                self.assertTrue(error, said)

    def test_only_a_missing_scene_reads_as_missing(self):
        fake = self.serve({**scene_routes(), ("GET", BASE): 404})
        said, code = self.run_cli("scene", SCENE)
        self.assertIn("There is no scene", said)
        self.assertEqual(len(fake.seen), 1)
        routes = scene_routes()
        routes[("GET", f"{BASE}/coverage")] = 404          # being tracked again
        self.serve(routes)
        self.assertIn("no result yet", self.run_cli("scene", SCENE)[0])
        routes[("GET", f"/api/videos/{OTHER}/agent")] = (403, {"error": "forbidden"})
        self.serve(routes)
        said, code = self.run_cli("scene", SCENE)
        self.assertIn("403", str(code), said)
        said, error = self.tool("rig_scene", scene=SCENE)
        self.assertTrue(error, said)

    def test_a_write_whose_answer_was_lost_is_not_sent_again(self):
        for failure in (RemoteDisconnected("closed"), 502):
            with self.subTest(failure=failure):
                fake = self.serve({("POST", f"{BASE}/cast"): failure})
                said, code = self.run_cli("cast-answer", SCENE, "q1", "0")
                self.assertIn("may or may not", str(code), said)
                self.assertEqual(len(fake.bodies("POST", f"{BASE}/cast")), 1)
                said, error = self.tool("rig_answer", scene=SCENE, answers={"q1": 0})
                self.assertTrue(error)
                self.assertIn("may or may not", said)
                self.assertEqual(len(fake.bodies("POST", f"{BASE}/cast")), 2)

    def test_build_waits_out_a_restart(self):
        view = build("done", "done", SCENE)
        routes = {**scene_routes(), ("GET", "/api/scene-builds"): {"builds": [build("running", "waiting")]},
                  ("GET", f"/api/scene-builds/{'d' * 32}"): [502, RemoteDisconnected("x"), view],
                  ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA}}
        self.serve(routes)
        said, code = self.run_cli("build", JOB)
        self.assertEqual(code, 0, said)


class OneDeadline(Tools):
    def test_rig_build_waits_no_longer_than_it_was_asked_to(self):
        clock = Clock(self)
        running, scene = build("running", "waiting"), build("done", "done", SCENE)
        routes = scene_routes(camera="running")
        routes[("GET", "/api/scene-builds")] = {"builds": [running]}
        routes[("GET", f"/api/scene-builds/{'d' * 32}")] = [running] * 40 + [scene]
        self.serve(routes)
        with mock.patch.object(rig_route_state, "POLL_SECONDS", 10):
            said, error = self.tool("rig_build", job=JOB, seconds=500)
        self.assertFalse(error, said)
        self.assertEqual(said["state"], "running")
        self.assertLessEqual(clock.now, 530)


class AfterAWrite(Tools):
    """The server took a write and then stayed away: nothing says to send it again."""

    def setUp(self):
        super().setUp()
        Clock(self)
        patch = mock.patch.object(rig_route_state, "POLL_SECONDS", 100)
        patch.start()
        self.addCleanup(patch.stop)
        (self.root / "v.mp4").write_bytes(b"film")
        self.video = str(self.root / "v.mp4")

    def away(self, **routes):
        return self.serve({("POST", "/api/videos"): {"id": JOB}, ("GET", f"/api/videos/{JOB}"): URLError("refused"),
                           **{key: value for key, value in routes.items()}})

    def test_rig_start_gives_the_job_and_says_tracking_was_not_sent(self):
        self.away()
        for arguments, following in (({}, "rig_people"), ({"track": False}, "rig_people")):
            said, error = self.tool("rig_start", video=self.video, **arguments)
            self.assertFalse(error, said)
            self.assertEqual((said["job"], said["track_sent"], said["state"]), (JOB, False, "running"))
            self.assertIn(following, said["next"])
            self.assertNotIn("rig_start", said["next"])
            self.assertNotIn("Run this command again", said["note"])

    def test_rig_start_after_tracking_was_sent_points_to_rig_wait(self):
        self.serve({("POST", "/api/videos"): {"id": JOB}, ("POST", f"/api/videos/{JOB}/track"): {"status": "running"},
                    ("GET", f"/api/videos/{JOB}"): [{"status": "ready", "media": MEDIA}] * 2 + [URLError("refused")]})
        said, _ = self.tool("rig_start", video=self.video, film_rate=True)
        self.assertEqual((said["job"], said["track_sent"], said["next"]), (JOB, True, "rig_wait"))

    def test_nothing_sent_yet_may_be_run_again(self):
        self.serve({("GET", BASE): URLError("refused")})
        said, _ = self.tool("rig_scene", scene=SCENE, seconds=200)
        self.assertEqual(said["next"], "rig_scene")

    def test_upload_names_the_job_and_status(self):
        self.away()
        said, code = self.run_cli("upload", self.video)
        self.assertEqual(code, 4, said)
        self.assertIn(f"status {JOB}", said)
        self.assertNotIn("Run this command again", said)

    def test_a_build_and_a_pick_point_to_the_state(self):
        view = build("running", "waiting")
        self.serve({("GET", f"/api/videos/{JOB}/candidates"): {"candidates": [{"index": 0, "box": [0, 0, 9, 9],
                                                                              "centre": [5, 5]}]},
                    ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA},
                    ("POST", "/api/scene-builds"): view, ("GET", f"/api/scene-builds/{'d' * 32}"): 502,
                    ("POST", f"{BASE}/cast"): {"status": "running", "id": OTHER}, ("GET", BASE): 502,
                    ("GET", f"/api/videos/{OTHER}"): 502})
        for argv, following in ((("build", JOB, "Ann=0:0"), f"rigctl.py build {JOB}"),
                                (("cast-answer", SCENE, "q1", "0"), f"rigctl.py scene {SCENE}")):
            with self.subTest(argv=argv):
                said, code = self.run_cli(*argv)
                self.assertEqual(code, 4, said)
                self.assertIn(following, said)
                self.assertNotIn("Run this command again", said)
        said, _ = self.tool("rig_build", job=JOB, people=[{"name": "Ann", "frame": 0, "box": 0}])
        self.assertIn("no people", said["next"])

    def test_answers_sent_together_are_one_write(self):
        for failure in (502, RemoteDisconnected("closed")):
            with self.subTest(failure=failure):
                fake = self.serve({("POST", f"{BASE}/cast"): failure})
                said, error = self.tool("rig_answer", scene=SCENE, answers={"q1": "not_here", "q2": "not_here"})
                self.assertTrue(error, said)
                self.assertIn("may or may not", said)
                self.assertEqual(len(fake.bodies("POST", f"{BASE}/cast")), 1)


class Scripts(Case):
    def split(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with mock.patch("sys.argv", ["rigctl", *argv]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rigctl.main()
            except SystemExit as error:
                code = error.code
        return out.getvalue(), err.getvalue(), code

    def test_upload_ends_with_the_job_id_and_hints_go_beside(self):
        (self.root / "v.mp4").write_bytes(b"film")
        media = {**MEDIA, "fps": 60.0, "filmRate": {"fps": 24.0, "repeated": .6, "moving": 2, "at": [1.0]}}
        self.serve({("POST", "/api/videos"): {"id": JOB},
                    ("GET", f"/api/videos/{JOB}"): {"status": "ready", "progress": 1, "media": media}})
        out, err, code = self.split("upload", str(self.root / "v.mp4"))
        self.assertEqual(out.strip().splitlines()[-1], JOB)
        self.assertIn(f"film-rate {JOB} film", err)
        self.assertIn("NEXT:", err)

    def test_json_output_still_parses(self):
        question = {"id": "q1", "job": OTHER, "label": "Ben", "start": 0, "end": 47, "candidates": []}
        self.serve({**scene_routes(), ("GET", f"{BASE}/cast"): {"status": "ready", "questions": [question]},
                    ("POST", f"{BASE}/cast"): {"recorded": "not_here"},
                    ("GET", f"/api/videos/{JOB}/head-size"): {"marks": [], "used": []}})
        for argv in (("cast", SCENE), ("cast-answer", SCENE, "q1", "not_here")):
            with self.subTest(argv=argv):
                out, err, _ = self.split(*argv)
                for line in out.splitlines():       # cast prints one JSON object a line, then picture paths
                    json.loads(line)
                self.assertIn("NEXT:", err)
        baseline = self.split("head-size", JOB)[0]
        self.assertNotIn("NEXT:", baseline)

    def test_a_running_pick_prints_short_json(self):
        routes = scene_routes()
        routes[("POST", f"{BASE}/cast")] = {"status": "running", "id": OTHER, "name": "Ben", "stages": [1]}
        routes[("GET", f"/api/videos/{OTHER}")] = {"status": "complete", "error": None}
        self.serve(routes)
        out, err, code = self.split("cast-answer", SCENE, "q1", "0")
        self.assertEqual(json.loads(out), {"status": "running", "id": OTHER, "name": "Ben"})
        self.assertIn("STILL OPEN", err)

    def test_a_person_is_printed_when_their_state_changes_only(self):
        views = []
        for left in (30, 20, 10):
            view = build("running", "waiting", stage="x")
            view["people"][0].update(stage="Follow person", count=f"{40 - left}/48", left=left)
            views.append(view)
        routes = {**scene_routes(), ("GET", "/api/scene-builds"): {"builds": [views[0]]},
                  ("GET", f"/api/scene-builds/{'d' * 32}"): [*views, build("done", "done", SCENE)]}
        self.serve(routes)
        said, code = self.run_cli("build", JOB)
        before = said[:said.index("scene ")]
        self.assertEqual(len(re.findall(r"^Ann: running", before, re.M)), 1, said)
        self.assertEqual(len(re.findall(r"^Ben: waiting", before, re.M)), 1, said)

    def test_a_job_that_waits_is_not_said_to_run(self):
        state = {"status": "running", "progress": 0}
        for more, line in (({"queuePlace": 2, "queueBehind": "Ann"}, "waiting: place 2 in line, after Ann"),
                           ({"note": "waiting for the card"}, "waiting: waiting for the card"), ({}, "running 0%")):
            with self.subTest(more=more):
                self.assertEqual(rig_route_state.how_far({**state, **more}), line)


if __name__ == "__main__":
    unittest.main()

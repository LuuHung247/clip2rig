"""The scene route from a file to an export through rigctl and the MCP server, against a fake server."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

from tools import rig_mcp, rig_route, rig_route_state, rigctl, rigctl_server, rig_mcp_server

SCENE, JOB, OTHER = "c" * 32, "a" * 32, "b" * 32
MEDIA = {"width": 320, "height": 200, "fps": 24.0, "frameCount": 48}
BOXES = [{"index": 0, "box": [10, 20, 50, 120], "centre": [30.0, 70.0], "score": .9},
         {"index": 1, "box": [200, 20, 260, 140], "centre": [230.0, 80.0], "score": .8}]


class Response(io.BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(data)
        self.headers = headers or {}


class Fake:
    """routes: {(method, path): answer or list of answers taken in turn (the last one stays)}."""

    def __init__(self, routes):
        self.routes, self.seen = routes, []

    def __call__(self, request, timeout=None):
        parts = urlsplit(request.full_url)
        method, path = request.get_method(), parts.path
        body = None
        if request.data and request.data[:1] in (b"{", b"["):
            body = json.loads(request.data)
        self.seen.append((method, path, parse_qs(parts.query), body))
        if len(self.seen) > 3000:     # a loop that never ends would fill the memory of the machine
            raise SystemExit("fake server: too many requests")
        if (method, path) not in self.routes:
            raise AssertionError(f"unexpected {method} {path}")
        found = self.routes[(method, path)]
        if isinstance(found, list):
            found = found.pop(0) if len(found) > 1 else found[0]
        if isinstance(found, BaseException):
            raise found
        if isinstance(found, int) or isinstance(found, tuple):
            code, said = found if isinstance(found, tuple) else (found, {"error": "no"})
            raise HTTPError(request.full_url, code, "no", {}, io.BytesIO(json.dumps(said).encode()))
        if isinstance(found, bytes):
            return Response(found)
        return Response(json.dumps(found).encode())

    def bodies(self, method, path):
        return [body for m, p, _q, body in self.seen if (m, p) == (method, path)]


def person(name, job, state, **more):
    return {"job": job, "name": name, "frame": 0, "point": [30, 70], "state": state, "error": None, "stage": None,
            "count": None, "left": None, "place": None, "note": None, "progress": 0, **more}


def build(state_a, state_b, scene=None, **more):
    people = [person("Ann", JOB, state_a), person("Ben", OTHER, state_b, **more)]
    done = all(p["state"] in ("done", "failed") for p in people)
    return {"id": "d" * 32, "video": JOB, "scene": scene, "name": "route-test", "people": people,
            "finished": bool(scene) and state_b == "done", "pending": not done}


def empty_queue(**more):
    return {"visible_ratio": 1, "round": 0, "stop": False, "skipped_without_people": 0, "tasks": [], "checks": [],
            "image": None, **more}


def scene_routes(camera="complete", cast=None, verdict="PASS", opened=0, checking="idle", film=False):
    base = f"/api/scenes/{SCENE}"
    shots = [{"index": 0, "start": 0, "end": 47, "kind": "static", "confidence": "high", "warnings": []}]
    return {
        ("GET", base): {"id": SCENE, "name": "route-test", "videoUrl": "/v", "members": [
            {"id": "P1", "job": JOB, "label": "Ann"}, {"id": "P2", "job": OTHER, "label": "Ben"}]},
        ("GET", "/api/scene-builds"): {"builds": []},
        ("GET", f"/api/videos/{JOB}/agent"): empty_queue(),
        ("GET", f"/api/videos/{OTHER}/agent"): empty_queue(),
        ("GET", f"{base}/coverage"): {"members": [{"id": "P1", "frames": 48, "visible_ratio": 1.0, "held_by_other": 0},
                                                  {"id": "P2", "frames": 48, "visible_ratio": .5, "held_by_other": 0}]},
        ("GET", f"/api/videos/{JOB}/camera"): {
            "status": camera, "progress": .5 if camera == "running" else 1, "error": None, "detail": None,
            "camera": {"shots": shots, "fps": 24, "width": 320, "height": 200} if camera == "complete" else None},
        ("GET", f"{base}/cast"): cast or {"status": "ready", "questions": []},
        ("GET", f"{base}/motion/quality"): {
            "verdict": verdict, "label": "l", "open": opened, "motionSha256": "s" * 64, "cameraSolved": True,
            "job": {"state": checking, "progress": .3, "detail": "checking", "waiting": False, "error": None},
            "scopes": {}},
        ("GET", f"{base}/motion/film"): {"ready": film, "motionSha256": "s" * 64,
                                         "job": {"state": "idle", "progress": 0, "detail": None, "error": None}},
    }


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for patch in (mock.patch.object(rigctl_server, "OUT", self.root / "agent"),
                      mock.patch.object(rigctl_server, "POLL_SECONDS", 0), mock.patch.object(rig_route, "POLL_SECONDS", 0),
                      mock.patch.object(rig_mcp_server, "POLL_SECONDS", 0),
                      mock.patch.object(rig_route_state, "POLL_SECONDS", 0),
                      # what the last command left says nothing of this one
                      *(mock.patch.object(module, name, value) for module in (rigctl_server, rig_mcp_server)
                        for name, value in (("PATIENCE", None), ("WAITS", False)))):
            patch.start()
            self.addCleanup(patch.stop)

    def serve(self, routes):
        fake = Fake(routes)
        for module in (rigctl_server, rig_mcp_server):
            patch = mock.patch.object(module, "urlopen", fake)
            patch.start()
            self.addCleanup(patch.stop)
        return fake

    def run_cli(self, *argv):
        out = io.StringIO()
        code = 0
        with mock.patch("sys.argv", ["rigctl", *argv]), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            try:
                rigctl.main()
            except SystemExit as error:
                code = error.code
                if isinstance(code, str):
                    print(code)
        return out.getvalue(), code


class Clocks(Case):
    def test_a_command_leaves_no_clock_for_what_the_process_does_next(self):
        args = argparse.Namespace(job="x", wait=5, no_wait=False, scene=False, member=None, cast=None, recheck=False)
        rig_route.Cli(rigctl).guarded("quality", lambda _: 0)(args)
        self.assertEqual((rigctl_server.DEADLINE, rigctl_server.PATIENCE, rigctl_server.WAITS), (None, None, False))


class OnlyMark(unittest.TestCase):
    def test_the_check_of_a_videos_only_mark_is_offered_as_one_wrong_cannot_answer(self):
        import server
        from clip2rig.web import anchor_rules, answer_api
        check = {"id": "c1", "kind": "check", "anchor": 0, "frame": 0, "candidates": []}
        for anchors, only in (([{"frame": 0, "points": [[1, 1]]}], True),
                              ([{"frame": 0, "points": [[1, 1]]}, {"frame": 9, "points": [[1, 1]]}], False)):
            with mock.patch.object(anchor_rules, "held_marks", return_value=set()), \
                    mock.patch.object(anchor_rules.claims, "overruled", return_value={}):
                offered = answer_api.offerable({"id": "x", "subjectAnchors": anchors}, {"tasks": [], "checks": [check]})
            self.assertEqual(offered["checks"][0].get("only", False), only)


class Upload(Case):
    def test_the_frame_rate_suggestion_and_the_next_command_are_said(self):
        (self.root / "v.mp4").write_bytes(b"film")
        media = {**MEDIA, "fps": 60.0, "filmRate": {"fps": 24.0, "repeated": .6, "moving": 2, "at": [1.0]}}
        self.serve({("POST", "/api/videos"): {"id": JOB},
                    ("GET", f"/api/videos/{JOB}"): {"status": "ready", "progress": 1, "media": media}})
        said, code = self.run_cli("upload", str(self.root / "v.mp4"), "--name", "route-test")
        self.assertEqual(code, 3)
        self.assertIn(f"film-rate {JOB} film", said)
        self.assertIn(f"candidates {JOB}\n", said)

    def test_changing_the_rate_waits_and_forgets_the_old_frame_numbers(self):
        (self.root / "agent").mkdir()
        (self.root / "agent" / f"{JOB}.fps").write_text("60.0")
        fake = self.serve({("POST", f"/api/videos/{JOB}/film-rate"): {"status": "preparing"},
                           ("GET", f"/api/videos/{JOB}"): [{"status": "preparing", "progress": .5},
                                                           {"status": "ready", "progress": 1, "media": MEDIA}]})
        said, code = self.run_cli("film-rate", JOB, "film")
        self.assertEqual(code, 0)
        self.assertEqual(fake.bodies("POST", f"/api/videos/{JOB}/film-rate"), [{"rate": "film"}])
        self.assertFalse((self.root / "agent" / f"{JOB}.fps").exists())
        self.assertIn("24", said)


class People(Case):
    def test_candidates_leads_to_build(self):
        self.serve({("GET", f"/api/videos/{JOB}/candidates"): {"candidates": BOXES, "image": "/api/x.jpg"},
                    ("GET", "/api/x.jpg"): b"jpg",
                    ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA}})
        said, _ = self.run_cli("candidates", JOB, "0")
        self.assertIn(f"build {JOB} ", said)
        self.assertEqual((self.root / "agent" / f"{JOB}.fps").read_text(), "24.0")


class Build(Case):
    def routes(self, *views):
        return {**scene_routes(),
                ("GET", f"/api/videos/{JOB}/candidates"): {"candidates": BOXES, "image": "/i"},
                ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA, "anchorsVersion": "v1"},
                ("POST", "/api/scene-builds"): views[0],
                ("GET", f"/api/scene-builds/{'d' * 32}"): list(views[1:]) or [views[0]],
                ("GET", "/api/scene-builds"): {"builds": [views[-1]]}}

    def test_numbers_become_clicks_and_the_wait_ends_with_the_scene(self):
        running = build("running", "waiting", stage="x")
        running["people"][0].update(stage="Follow person", count="3/48", left=20)
        fake = self.serve(self.routes(running, running, build("done", "done", SCENE)))
        said, code = self.run_cli("build", JOB, "Ann=0:1", "Ben=12:40,50")
        self.assertEqual(code, 0, said)
        sent = fake.bodies("POST", "/api/scene-builds")[0]
        self.assertEqual(sent["people"], [{"name": "Ann", "frame": 0, "point": [230.0, 80.0]},
                                          {"name": "Ben", "frame": 12, "point": [40.0, 50.0]}])
        self.assertEqual((sent["video"], sent["by"], sent["anchorsVersion"]), (JOB, "agent", "v1"))
        self.assertIn("Follow person 3/48", said)
        self.assertIn(f"motion-export {SCENE} --scene", said)

    def test_a_box_that_is_not_there_says_what_to_do_and_sends_nothing(self):
        fake = self.serve(self.routes(build("done", "done", SCENE)))
        said, code = self.run_cli("build", JOB, "Ann=0:7")
        self.assertNotEqual(code, 0)
        self.assertIn(f"candidates {JOB} 0", said)
        self.assertEqual(fake.bodies("POST", "/api/scene-builds"), [])

    def test_a_wrong_spec_shows_the_form(self):
        self.serve(self.routes(build("done", "done", SCENE)))
        said, code = self.run_cli("build", JOB, "Ann")
        self.assertNotEqual(code, 0)
        self.assertIn("NAME=FRAME:NUMBER", said)

    def test_without_people_it_follows_the_build_and_a_failure_names_the_ways_out(self):
        failed = build("done", "failed", SCENE, error="Cannot separate two people")
        fake = self.serve(self.routes(failed))
        said, code = self.run_cli("build", JOB)
        self.assertEqual(code, 1, said)
        self.assertEqual(fake.bodies("POST", "/api/scene-builds"), [])
        self.assertIn("Cannot separate", said)
        self.assertIn(f"build {JOB} --drop Ben", said)
        self.assertIn(f"build {JOB} --retry Ben", said)

    def test_the_one_wait_of_build_ends_with_everything_open(self):
        view = build("done", "done", SCENE)
        routes = self.routes(view)
        question = {"id": "q1", "job": OTHER, "label": "Ben", "start": 0, "end": 47, "candidates": []}
        routes.update(scene_routes(cast={"status": "ready", "questions": [question]}, verdict="LOOK", opened=2))
        routes[("GET", "/api/scene-builds")] = {"builds": [view]}
        routes[("GET", f"/api/videos/{JOB}/camera")] = [
            {"status": "running", "progress": .4}, routes[("GET", f"/api/videos/{JOB}/camera")]]
        routes[("GET", f"/api/videos/{OTHER}/agent")] = empty_queue(tasks=[{"id": "t1"}, {"id": "t2"}])
        routes[("GET", f"/api/videos/{JOB}")] = {"status": "ready", "media": MEDIA}
        self.serve(routes)
        said, code = self.run_cli("build", JOB, "Ann=0:0")
        self.assertEqual(code, 3, said)
        listed = said[said.index("STILL OPEN:"):]
        places = [listed.index(word) for word in (f"cast {SCENE}", f"queue {OTHER}", f"quality {SCENE} --scene")]
        self.assertEqual(places, sorted(places), listed)
        self.assertNotIn(f"queue {JOB}: ", listed)

    def test_retry_drop_and_cancel(self):
        view = build("done", "failed", error="x")
        routes = self.routes(view, build("done", "done", SCENE))
        person_path = f"/api/scene-builds/{'d' * 32}/people/{OTHER}"
        routes[("POST", person_path)] = build("running", "waiting")
        routes[("DELETE", person_path)] = {"removed": OTHER}
        routes[("DELETE", f"/api/scene-builds/{'d' * 32}")] = {"cancelled": "d"}
        routes[("GET", "/api/scene-builds")] = {"builds": [view]}
        fake = self.serve(routes)
        self.assertEqual(self.run_cli("build", JOB, "--retry", "Ben")[1], 0)     # the run asked again ends well
        self.assertEqual(fake.bodies("POST", person_path), [{"by": "agent"}])
        self.assertEqual(self.run_cli("build", JOB, "--drop", "Ben")[1], 1)      # this fake still lists the failure
        self.assertEqual(self.run_cli("build", JOB, "--cancel")[1], 0)
        self.assertIn(("DELETE", f"/api/scene-builds/{'d' * 32}"), [s[:2] for s in fake.seen])

    def test_an_agent_does_not_cancel_what_a_person_started(self):
        view = {**build("running", "waiting"), "by": "user"}
        fake = self.serve(self.routes(view))
        said, code = self.run_cli("build", JOB, "--cancel")
        self.assertNotEqual(code, 0)
        self.assertEqual([s for s in fake.seen if s[0] == "DELETE"], [])
        self.assertIn("--person", said)

    def test_an_interrupted_wait_says_how_to_resume(self):
        self.serve(self.routes(build("running", "waiting")))
        with mock.patch.object(rig_route.time, "sleep", side_effect=KeyboardInterrupt):
            said, code = self.run_cli("build", JOB, "Ann=0:0")
        self.assertEqual(code, 130)
        self.assertIn(f"build {JOB}", said)

    def test_a_wait_that_runs_out_of_time_is_not_an_error(self):
        self.serve(self.routes(build("running", "waiting")))
        said, code = self.run_cli("build", JOB, "Ann=0:0", "--wait", "0")
        self.assertEqual(code, 4, said)
        self.assertIn(f"build {JOB}", said)

    def test_a_scene_already_being_built_and_a_server_that_is_off(self):
        routes = self.routes(build("done", "done", SCENE))
        routes[("POST", "/api/scene-builds")] = (409, {"error": "This scene is being built (maybe from another tab)."})
        self.serve(routes)
        said, code = self.run_cli("build", JOB, "Ann=0:0")
        self.assertNotEqual(code, 0)
        self.assertIn(f"build {JOB}", said)
        with mock.patch.object(rigctl_server, "urlopen", side_effect=URLError("refused")):
            said, code = self.run_cli("build", JOB, "--wait", "0")
        self.assertEqual(code, 4, said)             # a resumed wait: nothing says the work stopped
        self.assertIn("docker compose", said)


class Scene(Case):
    def test_the_next_step_follows_the_state(self):
        question = {"id": "q1", "member": "P2", "job": OTHER, "label": "Ben", "start": 0, "end": 47, "candidates": []}
        for state, expected in (
                ({"camera": "none"}, f"camera {JOB}\n"),
                ({"cast": {"status": "ready", "open": 1, "questions": [question]}}, f"cast {SCENE}\n"),
                ({"verdict": "UNCHECKED"}, f"quality {SCENE} --scene\n"),
                ({"verdict": "LOOK", "opened": 2}, f"quality {SCENE} --scene\n"),
                ({}, f"motion-export {SCENE} --scene --format all")):
            with self.subTest(state=state):
                self.serve(scene_routes(**state))
                said, code = self.run_cli("scene", SCENE)
                self.assertEqual(code, 3 if state else 0, said)
                following = said[said.index("NEXT:"):]
                self.assertIn(expected.strip(), following.splitlines()[0], said)
                self.assertIn(f"job {OTHER}", said)

    def test_a_scene_still_taking_people_in_leads_back_to_build(self):
        routes = scene_routes()
        routes[("GET", "/api/scene-builds")] = {"builds": [{**build("done", "running"), "scene": SCENE}]}
        self.serve(routes)
        said, _ = self.run_cli("scene", SCENE, "--wait", "0")
        self.assertIn(f"build {JOB}", said)
        found = rig_mcp.handle({"method": "tools/call",
                                "params": {"name": "rig_scene", "arguments": {"scene": SCENE, "seconds": 0}}})
        self.assertEqual(json.loads(found["content"][0]["text"])["next"][0]["tool"], "rig_build")

    def test_a_person_being_tracked_again_is_said_once_not_as_errors(self):
        routes = scene_routes(cast={"status": "running", "detail": "tracking", "questions": []})
        routes[("GET", f"/api/videos/{OTHER}/report")] = 409
        routes[("GET", f"/api/scenes/{SCENE}/motion/quality")] = 409
        routes[("GET", f"/api/scenes/{SCENE}/motion/film")] = 409
        self.serve(routes)
        said, code = self.run_cli("scene", SCENE, "--wait", "0")
        self.assertEqual(code, 4, said)
        self.assertNotIn("409", said)
        self.assertIn("tracking", said)

    def test_it_waits_for_the_camera_and_the_check(self):
        routes = scene_routes()
        done = routes[("GET", f"/api/videos/{JOB}/camera")]
        routes[("GET", f"/api/videos/{JOB}/camera")] = [{"status": "running", "progress": .4, "detail": "solving"},
                                                        done]
        self.serve(routes)
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 0, said)
        self.assertIn("40%", said)
        self.assertIn("motion-export", said)

    def test_a_failed_camera_and_a_failed_person_are_a_failure(self):
        routes = scene_routes()
        routes[("GET", f"/api/videos/{JOB}/camera")] = {"status": "error", "error": "broken"}
        self.serve(routes)
        self.assertEqual(self.run_cli("scene", SCENE)[1], 1)
        routes = scene_routes()
        routes[("GET", "/api/scene-builds")] = {"builds": [{**build("done", "failed", error="x"), "scene": SCENE}]}
        self.serve(routes)
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 1, said)
        self.assertIn(f"build {JOB} --retry Ben", said)

    def test_a_name_or_a_person_can_be_changed_and_the_server_is_told_who_asks(self):
        routes = scene_routes()
        routes[("PUT", f"/api/scenes/{SCENE}")] = {"members": [{"id": "P1", "label": "Ann"}]}
        fake = self.serve(routes)
        self.assertEqual(self.run_cli("member", SCENE, "Ben", "--rename", "Nam")[1], 0)
        self.assertEqual(self.run_cli("member", SCENE, "P2", "--remove")[1], 0)
        self.assertEqual(fake.bodies("PUT", f"/api/scenes/{SCENE}"), [
            {"members": [{"job": JOB, "label": "Ann"}, {"job": OTHER, "label": "Nam"}], "by": "agent"},
            {"members": [{"job": JOB, "label": "Ann"}], "by": "agent"}])

    def test_the_servers_refusal_is_said(self):
        routes = scene_routes()
        routes[("PUT", f"/api/scenes/{SCENE}")] = (403, {"error": "Ben has a person's mark: only a person can change it."})
        self.serve(routes)
        said, code = self.run_cli("member", SCENE, "Ben", "--remove")
        self.assertIn("only a person", str(code), said)

    def test_scenes_lists_finished_ones(self):
        item = {"kind": "scene", "id": SCENE, "name": "route-test", "people": [{"label": "Ann"}], "film": None,
                "quality": {"text": "Passed 9 places"}, "url": f"/?scene={SCENE}", "state": {"code": "done"}}
        self.serve({("GET", "/api/outputs"): {"products": [item, {**item, "id": OTHER, "name": "other"}]}})
        said, _ = self.run_cli("scenes", "--name", "route")
        self.assertIn(SCENE, said)
        self.assertNotIn(OTHER, said)
        self.assertIn(f"scene {SCENE}", said)
        self.assertIn("Passed 9 places", said)

    def test_only_a_person_removes(self):
        fake = self.serve({("DELETE", f"/api/outputs/scene/{SCENE}"): {"removed": 1}})
        said, code = self.run_cli("remove", SCENE)
        self.assertNotEqual(code, 0)
        self.assertEqual(fake.seen, [])
        self.assertIn("--person", said)
        self.assertEqual(self.run_cli("remove", SCENE, "--person")[1], 0)
        self.assertEqual(fake.bodies("DELETE", f"/api/outputs/scene/{SCENE}"), [{"by": "user"}])


class Questions(Case):
    def test_cast_and_queue_say_what_comes_next(self):
        question = {"id": "q1", "member": "P2", "job": OTHER, "label": "Ben", "start": 0, "end": 47,
                    "candidates": [{"n": 0, "picture": "/p"}]}
        queue = {"visible_ratio": 1, "round": 0, "stop": True, "skipped_without_people": 0, "tasks": [],
                 "checks": [], "image": None}
        self.serve({("GET", f"/api/scenes/{SCENE}/cast"): {"status": "ready", "questions": [question]},
                    ("GET", "/p"): b"jpg", ("GET", f"/api/videos/{JOB}/agent"): queue})
        said, code = self.run_cli("cast", SCENE)
        self.assertEqual(code, 3, said)
        self.assertIn(f"cast-answer {SCENE} q1 ", said)
        said, code = self.run_cli("queue", JOB)
        self.assertEqual(code, 0, said)
        self.assertIn("nothing to point at", said)

    def test_a_person_shown_by_hand_needs_no_raw_request(self):
        fake = self.serve({("POST", f"/api/scenes/{SCENE}/cast"): {"status": "running"},
                           ("GET", f"/api/videos/{OTHER}"): {"status": "complete", "media": MEDIA}})
        said, code = self.run_cli("cast-answer", SCENE, OTHER, "at", "--at", "12:40,50", "--no-wait")
        self.assertEqual(code, 4, said)
        self.assertEqual(fake.bodies("POST", f"/api/scenes/{SCENE}/cast"),
                         [{"id": OTHER, "answer": "at", "by": "agent", "frame": 12, "point": [40.0, 50.0]}])


class Answers(Case):
    def test_a_pick_is_said_shortly_and_waited_for(self):
        routes = scene_routes()
        routes[("POST", f"/api/scenes/{SCENE}/cast")] = {"status": "running", "id": OTHER, "name": "Ben",
                                                         "stages": [{"label": "long"}], "media": MEDIA}
        routes[("GET", f"/api/videos/{OTHER}")] = [{"status": "running"}, {"status": "complete", "error": None}]
        self.serve(routes)
        said, code = self.run_cli("cast-answer", SCENE, "q1", "0")
        self.assertEqual(code, 0, said)
        self.assertIn("following Ben", said)
        self.assertNotIn("stages", said)
        self.assertIn("STILL OPEN", said)

    def six_answers(self, **rerun):
        routes = scene_routes(cast={"status": "running", "detail": "scan", "progress": .1, "questions": []})
        routes[("POST", f"/api/scenes/{SCENE}/cast")] = {
            "results": [{"id": "q1", "picked": 0}, {"id": "q2", "recorded": "not_here"}],
            "runs": [{"id": OTHER, "name": "Ben"}]}
        routes[("GET", f"/api/videos/{OTHER}")] = [{"status": "running", "progress": .5, "error": None},
                                                   {"status": "complete", "error": None, **rerun}]
        return self.serve(routes)

    def test_answers_go_in_one_request_and_only_their_runs_are_waited_for(self):
        fake = self.six_answers()
        said, code = self.run_cli("cast-answer", SCENE, "q1", "0", "q2", "not_here")
        self.assertEqual(fake.bodies("POST", f"/api/scenes/{SCENE}/cast"), [
            {"answers": [{"id": "q1", "answer": 0}, {"id": "q2", "answer": "not_here"}], "by": "agent"}])
        self.assertEqual(code, 4, said)          # the scan goes on, and is not waited for
        self.assertIn("STILL RUNNING: who is who", said)
        self.assertEqual(sum(path == f"/api/videos/{OTHER}" for _, path in
                             [(m, p) for m, p, *_ in fake.seen]), 2, said)

    def test_a_run_that_failed_is_said(self):
        self.six_answers(status="ready", error="Nobody found.")
        said, code = self.run_cli("cast-answer", SCENE, "q1", "0", "q2", "not_here")
        self.assertIn("Ben: the new run failed: Nobody found.", said)
        self.assertEqual(code, 1, said)

    def test_a_refused_answer_is_said_and_needs_an_answer_again(self):
        routes = scene_routes()
        routes[("POST", f"/api/scenes/{SCENE}/cast")] = {"results": [{"id": "q1", "error": "is closed"},
                                                                     {"id": "q2", "recorded": "not_here"}], "runs": []}
        self.serve(routes)
        said, code = self.run_cli("cast-answer", SCENE, "q1", "0", "q2", "not_here")
        self.assertEqual(code, 3, said)
        self.assertIn("q1: is closed", said)

    def test_a_shot_not_asked_about_is_never_done(self):
        taken = {"id": "q9", "label": "Ben", "job": OTHER, "start": 10, "end": 30, "by": ["P1"],
                 "marks": [{"member": "P1", "label": "Ann", "job": JOB, "frame": 12, "by": "agent", "only": False}]}
        self.serve(scene_routes(cast={"status": "ready", "questions": [], "taken": [taken]}))
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 3, said)
        for part in ("Ben", "frames 10-29", "P1", "rigctl.py cast " + SCENE):
            self.assertIn(part, said)

    def test_the_newest_answer_is_taken_back(self):
        fake = self.serve({**scene_routes(), ("POST", f"/api/scenes/{SCENE}/cast"): {"undone": "not_here"}})
        said, code = self.run_cli("cast-answer", SCENE, "last", "undo_last")
        self.assertEqual(code, 0, said)
        self.assertEqual(fake.bodies("POST", f"/api/scenes/{SCENE}/cast"),
                         [{"id": "last", "answer": "undo_last", "by": "agent"}])

    def test_a_persons_answer_is_refused_with_code_1(self):
        self.serve({("POST", f"/api/scenes/{SCENE}/cast"): (409, {"error": "This answer is a person's."})})
        said, code = self.run_cli("cast-answer", SCENE, "last", "undo_last")
        self.assertIn("a person's", str(code) + said)


class Checked(Case):
    def test_the_verdict_says_what_to_do(self):
        finding = {"id": "f1", "name": "n", "severity": "medium", "decision": None, "picture": None}
        for found, expected in (
                ({"verdict": "PASS", "open": 0}, f"motion-export {SCENE} --scene"),
                ({"verdict": "LOOK", "open": 1, "findings": [finding]}, f"quality-review {SCENE} decisions.json"),
                ({"verdict": "FAIL", "open": 0}, f"quality {SCENE} --scene --recheck"),
                ({"verdict": "LOOK", "open": 0, "cameraSolved": False}, f"scene {SCENE}")):
            with self.subTest(found=found):
                # what starts nothing and finds nothing to answer reads the scene, to end as it stands
                self.serve({**scene_routes(), ("GET", f"/api/scenes/{SCENE}/motion/quality"): {
                    "label": "l", "motionSha256": "s" * 64, "job": {"state": "idle", "error": None}, **found}})
                said, code = self.run_cli("quality", SCENE, "--scene")
                self.assertEqual(code, 3 if found["open"] or found["verdict"] == "FAIL" else 0, said)
                self.assertIn(expected, said)


class Exported(Case):
    def test_all_formats_each_with_its_verdict(self):
        base = f"/api/scenes/{SCENE}"
        formats = [{"key": "moho", "extension": ".moho", "carries": ["characters", "camera"]},
                   {"key": "bvh", "extension": ".bvh", "carries": ["characters"]}]
        fake = self.serve({("GET", f"{base}/motion/formats"): {"formats": formats, "hasCamera": True},
                           ("GET", f"{base}/motion/export"): [b"PK moho", b"PK two people"],
                           ("GET", f"{base}/motion/quality"): {"verdict": "PASS", "label": "passed"}})
        out = self.root / "out"
        said, code = self.run_cli("motion-export", SCENE, "--scene", "--format", "all", "--out", str(out))
        self.assertEqual(code, 0, said)
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["motion-bvh.zip", "motion-bvh.zip.quality.json", "motion-moho.moho",
                          "motion-moho.moho.quality.json"])
        self.assertEqual([q["format"] for m, p, q, _b in fake.seen if p.endswith("/export")], [["moho"], ["bvh"]])

    def test_the_film_is_made_waited_for_and_saved(self):
        base = f"/api/scenes/{SCENE}/motion/film"
        idle = {"state": "idle", "progress": 0, "detail": None, "error": None}
        fake = self.serve({("GET", f"/api/scenes/{SCENE}"): {"members": [{"label": "Ann", "job": JOB}]},
                           ("GET", base): [{"ready": False, "job": idle},
                                           {"ready": False, "job": {**idle, "state": "running", "progress": .5}},
                                           {"ready": True, "job": idle}],
                           ("POST", base): {"ready": False, "job": {**idle, "state": "running"}},
                           ("GET", f"{base}/video"): b"mp4"})
        out = self.root / "f.mp4"
        said, code = self.run_cli("film", SCENE, "--scene", "--out", str(out))
        self.assertEqual(code, 0, said)
        self.assertEqual(out.read_bytes(), b"mp4")
        self.assertIn(("POST", base), [s[:2] for s in fake.seen])
        self.assertIn(str(out), said)
        self.assertIn(f"head-size {JOB} --sheet", said)


class Help(Case):
    def test_the_exit_codes_are_listed(self):
        said, _ = self.run_cli("--help", "all")
        for line in ("EXIT CODES", "needs an answer", "still running"):
            self.assertIn(line, said)

    def test_help_alone_shows_the_route_in_order(self):
        said, code = self.run_cli("--help")
        self.assertEqual(code, 0)
        places = [said.index(word) for word in ("upload VIDEO", "candidates JOB", "build JOB", "scene SCENE",
                                                "quality SCENE --scene", "motion-export SCENE")]
        self.assertEqual(places, sorted(places))


class LeftRuns(Case):
    """Answers that wait in a stopped request: named by the scene, with the command; a person's are theirs."""
    AGENT = {"name": "Ben", "job": OTHER, "id": "r1", "kind": "run", "reason": "card busy", "by": "agent",
             "repeat": f"run-again {OTHER} r1"}
    PERSON = {"name": "Ann", "job": JOB, "id": "r2", "kind": "run", "reason": "card busy", "by": "user",
              "ask": "ask them"}

    def scene(self, *left):
        routes = scene_routes()
        routes[("GET", f"/api/scenes/{SCENE}")]["stopped"] = list(left)
        state = {"status": "complete", "progress": 1, "error": None}
        routes[("GET", f"/api/videos/{OTHER}")] = {**state, "stopped": [self.AGENT]}
        routes[("GET", f"/api/videos/{JOB}")] = {**state, "stopped": [self.PERSON]}
        routes[("GET", f"/api/videos/{OTHER}/report")] = {"name": "Ben", "method": "m", "visible_ratio": 1,
                                                         "frames": 1, "reasons": {}, "anchors": [], "weak_shots": []}
        routes[("POST", "/api/requests/r1")] = {}
        return self.serve(routes)

    def test_the_scene_gives_the_command_for_an_agents_and_names_a_persons_as_theirs(self):
        self.scene(self.AGENT, self.PERSON)
        said, _code = self.run_cli("scene", SCENE)
        self.assertIn(f"run-again {OTHER} r1", said)
        self.assertIn("waiting for a person: Ann", said)
        self.assertNotIn(f"run-again {JOB}", said)

    def test_the_command_runs_the_request_and_a_persons_only_by_them(self):
        fake = self.scene()
        said, code = self.run_cli("run-again", OTHER, "r1")
        self.assertEqual(code, 0, said)
        self.assertEqual(fake.bodies("POST", "/api/requests/r1"), [{"by": "agent"}])
        said, code = self.run_cli("run-again", JOB, "r2")
        self.assertIn("ask them", said)
        self.assertNotIn(("POST", "/api/requests/r2"), [seen[:2] for seen in fake.seen])

    def test_a_run_that_failed_is_not_said_to_be_done_though_the_member_still_has_its_rig(self):
        failed = {"status": "complete", "progress": 1, "error": "Nobody found.", "anchorsVersion": "v"}
        routes = scene_routes()
        routes[("GET", f"/api/videos/{OTHER}")] = {**failed, "stopped": []}
        routes[("POST", f"/api/videos/{OTHER}/agent")] = {"started": True}
        routes[("POST", f"/api/videos/{OTHER}/track")] = {}
        routes[("POST", f"/api/videos/{OTHER}/corrections")] = {}
        self.serve(routes)
        # rigctl sends no correction the server would refuse: one needs a version and a drawing
        (self.root / "a.json").write_text('{"version": "v", "drawings": [{"frame": 0, "joints": {}}]}')
        for command in (("answer", OTHER, '{"t1": 0}'), ("track", OTHER, "--add", "1:2,3"),
                        ("correct", OTHER, str(self.root / "a.json"))):
            said, code = self.run_cli(*command)
            self.assertNotEqual(code, 0, said)
            self.assertIn("Nobody found.", said)
            self.assertIn("not applied", said)
        for name, arguments in (("rig_wait", {"job": OTHER}), ("rig_correct", {"job": OTHER, "version": "v", "drawings": []})):
            found = rig_mcp.handle({"method": "tools/call", "params": {"name": name, "arguments": arguments}})
            self.assertTrue(found["isError"], found)
            self.assertIn("not applied", found["content"][0]["text"])

    def test_an_upload_that_cannot_be_prepared_is_a_failure(self):
        (self.root / "v.mp4").write_bytes(b"film")
        self.serve({("POST", "/api/videos"): {"id": JOB},
                    ("GET", f"/api/videos/{JOB}"): {"status": "error", "progress": 0, "error": "Broken file."}})
        said, code = self.run_cli("upload", str(self.root / "v.mp4"))
        self.assertNotEqual(code, 0, said)
        found = rig_mcp.handle({"method": "tools/call", "params": {"name": "rig_start",
                                "arguments": {"video": str(self.root / "v.mp4"), "track": False}}})
        self.assertTrue(found["isError"], found)

    def test_what_is_not_an_answer_is_left_to_a_person(self):
        upload = {"id": "r3", "kind": "prepare", "reason": "x"}
        fake = self.serve({("GET", f"/api/videos/{JOB}"): {"status": "ready", "stopped": [upload]}})
        said, code = self.run_cli("run-again", JOB, "r3", "--drop")
        self.assertNotEqual(code, 0, said)
        found = rig_mcp.handle({"method": "tools/call", "params": {"name": "rig_run_again",
                                "arguments": {"job": JOB, "request": "r3", "drop": True}}})
        self.assertTrue(found["isError"], found)
        self.assertEqual([seen for seen in fake.seen if seen[0] != "GET"], [])

    def test_the_tool_does_the_same(self):
        fake = self.scene()
        found = [rig_mcp.handle({"method": "tools/call", "params": {"name": "rig_run_again", "arguments": given}})
                 for given in ({"job": OTHER, "request": "r1"}, {"job": JOB, "request": "r2"})]
        self.assertEqual([answer["isError"] for answer in found], [False, True])
        self.assertEqual(fake.bodies("POST", "/api/requests/r1"), [{"by": "agent"}])


class Mcp(Case):
    def tool(self, name, **arguments):
        found = rig_mcp.handle({"method": "tools/call", "params": {"name": name, "arguments": arguments}})
        first = found["content"][0]["text"]
        return (first if found["isError"] else json.loads(first)), found

    def test_upload_without_tracking_then_people(self):
        (self.root / "v.mp4").write_bytes(b"film")
        fake = self.serve({("POST", "/api/videos"): {"id": JOB},
                           ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA},
                           ("GET", f"/api/videos/{JOB}/candidates"): {"frame": 12, "candidates": BOXES, "image": "/i"},
                           ("GET", "/i"): b"jpg"})
        said, _ = self.tool("rig_start", video=str(self.root / "v.mp4"), track=False)
        self.assertEqual((said["job"], said["next"]), (JOB, "rig_people"))
        self.assertNotIn(("POST", f"/api/videos/{JOB}/track"), [s[:2] for s in fake.seen])
        said, found = self.tool("rig_people", job=JOB)
        self.assertEqual([b["index"] for b in said["people"]], [0, 1])
        self.assertEqual((said["frame"], said["frame_in_films"]), (12, 13))
        self.assertEqual(found["content"][1]["type"], "image")

    def test_build_then_scene(self):
        routes = scene_routes()
        routes.update({("GET", f"/api/videos/{JOB}/candidates"): {"candidates": BOXES, "image": "/i"},
                       ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA},
                       ("POST", "/api/scene-builds"): build("running", "waiting"),
                       ("GET", f"/api/scene-builds/{'d' * 32}"): [build("done", "done", SCENE)]})
        fake = self.serve(routes)
        said, _ = self.tool("rig_build", job=JOB, people=[{"name": "Ann", "frame": 0, "box": 0},
                                                          {"name": "Ben", "frame": 0, "point": [1, 2]}])
        self.assertEqual((said["scene"], said["state"]), (SCENE, "done"))
        self.assertEqual(fake.bodies("POST", "/api/scene-builds")[0]["people"][0]["point"], [30.0, 70.0])
        said, _ = self.tool("rig_scene", scene=SCENE)
        self.assertEqual(said["next"][0]["tool"], "rig_motion_export")

    def test_a_shot_not_asked_about_waits_for_the_agent(self):
        taken = {"id": "q9", "label": "Ben", "job": OTHER, "start": 10, "end": 30, "by": ["P1"], "marks": []}
        self.serve(scene_routes(cast={"status": "ready", "questions": [], "taken": [taken]}))
        said, _ = self.tool("rig_scene", scene=SCENE)
        self.assertEqual(said["state"], "needs_answer")
        self.assertIn("q9", json.dumps(said))
        self.assertEqual(said["next"][0]["tool"], "rig_queue")

    def test_who_is_who_is_asked_and_answered_together(self):
        question = {"id": "q1", "member": "P2", "job": OTHER, "label": "Ben", "start": 0, "end": 47,
                    "candidates": [{"n": 0, "picture": "/p"}]}
        fake = self.serve({("GET", f"/api/scenes/{SCENE}/cast"): {"status": "ready", "questions": [question]},
                           ("GET", "/p"): b"jpg", ("POST", f"/api/scenes/{SCENE}/cast"): {
                               "results": [{"id": "q1", "picked": 0}, {"id": "q2", "error": "is closed"}],
                               "runs": [{"id": OTHER, "name": "Ben"}]}})
        said, found = self.tool("rig_queue", scene=SCENE)
        self.assertEqual((said["questions"][0]["id"], said["next"]), ("q1", "rig_answer"))
        self.assertEqual(found["content"][1]["type"], "image")
        said, _ = self.tool("rig_answer", scene=SCENE, answers={"q1": 0, "q2": "not_here"})
        self.assertEqual(([a["id"] for a in said["answered"]], [a["id"] for a in said["refused"]]), (["q1"], ["q2"]))
        self.assertEqual(said["runs"], [{"id": OTHER, "name": "Ben"}])
        self.assertEqual(fake.bodies("POST", f"/api/scenes/{SCENE}/cast"), [
            {"answers": [{"id": "q1", "answer": 0}, {"id": "q2", "answer": "not_here"}], "by": "agent"}])

    def test_all_formats_and_the_film(self):
        base = f"/api/scenes/{SCENE}"
        self.serve({("GET", f"{base}/motion/formats"): {"hasCamera": False, "formats": [
            {"key": "json", "extension": ".json", "carries": ["characters"]},
            {"key": "cam", "extension": ".cam", "carries": ["camera"]}]},
            ("GET", f"{base}/motion/export"): b"{}",
            ("GET", f"{base}/motion/quality"): {"verdict": "LOOK", "label": "not passed"},
            ("GET", f"{base}/motion/film"): {"ready": True, "job": {"state": "idle", "error": None}},
            ("GET", f"{base}/motion/film/video"): b"mp4"})
        said, _ = self.tool("rig_motion_export", format="all", out=str(self.root / "o"), scene=SCENE)
        self.assertEqual([item["format"] for item in said["saved"]], ["json"])
        said, _ = self.tool("rig_motion_export", format="film", out=str(self.root / "f.mp4"), scene=SCENE)
        self.assertEqual((self.root / "f.mp4").read_bytes(), b"mp4")

    def test_a_check_that_does_not_pass_says_what_to_do(self):
        self.serve({("GET", f"/api/scenes/{SCENE}/motion/quality"): {
            "verdict": "FAIL", "label": "l", "open": 0, "motionSha256": "s" * 64,
            "job": {"state": "idle", "error": None}}})
        _said, found = self.tool("rig_quality", scene=SCENE)
        self.assertIn("advice", found["content"][-2]["text"])

    def test_three_tools_are_added_and_no_name_twice(self):
        names = [tool["name"] for tool in rig_mcp.tool_list()]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual({"rig_people", "rig_build", "rig_scene"}, set(names))


if __name__ == "__main__":
    unittest.main()

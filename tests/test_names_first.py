"""A scene of several people gets its camera after they are named; a one-person one as soon as before.
The solve reads the rigs and cannot stop part way, so until then it is off the line. And an agent can call a
solve off over the command line and MCP, by the rules of the page's button."""
import json
import unittest
from unittest import mock

import server
from clip2rig.web import job_records, job_line, request_book, camera_jobs, cast_scanning, camera_api, check_runs
from clip2rig.camera import names_first
from clip2rig.camera import service as camera_service
from clip2rig.tracking import cast
from clip2rig.pipeline import MODELS

from tests import test_route_follow as follow
from tests.test_cast import HOST, LEFT, RIGHT, SCENE, anchor

QUIET = 600

needs_reader = unittest.skipUnless((MODELS / "rtmpose-m.onnx").is_file(), "needs the RTMPose weights")


class NamesFirst(follow.Followed):
    def setUp(self):
        super().setUp()
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            job = self.memory[name]
            job["subjectAnchors"] = [anchor(0, box)]
            self.write_rig(self.jobs / name, job["media"], {0: job["subjectAnchors"][0]["points"][0]})
            job_records.save_meta(job)
            (self.jobs / name / "camera.json").unlink()
        self.line, self.done, self.time = [], [], 0.
        self.names = names_first.NamesFirst(camera_api.names_wait, QUIET, clock=lambda: self.time, tick=None)
        for target, name, value in ((camera_api, "camera_names", self.names), (camera_api, "camera_after_names", True),
                                    (camera_jobs, "cameras", camera_service.CameraJobs(self.extract)),
                                    (job_line.executor, "submit", lambda run, *a: self.line.append((run, a))),
                                    (camera_service, "load_camera", self.load_camera)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def load_camera(self, folder):
        if not (folder / "camera.json").is_file():
            raise camera_service.NotSolved("not yet")
        return {"shots": [], "fps": 10}

    def extract(self, *_args, **_options):
        self.done.append("camera")
        return {"shots": []}

    def kinds(self):
        """What waits in the line, in its order."""
        return ["camera" if run == camera_api.background.turn else
                "scan" if run is cast_scanning.scan_cast else "run" for run, _a in self.line]

    def drain(self):
        while self.line:
            run, args = self.line.pop(0)
            if run is cast_scanning.scan_cast:
                self.done.append("scan")
            elif run != camera_api.background.turn:
                self.done.append("run")
            run(*args)

    def made(self):
        job_line.scene_builds.host.made(SCENE, "alpha")

    def camera(self):
        return self.client.get("/api/videos/alpha/camera", headers=HOST).get_json()

    def questions(self):
        return self.client.get(f"/api/scenes/{SCENE}/cast", headers=HOST).get_json()["questions"]

    def answer_all(self):
        for _ in range(4):
            if not (found := self.questions()):
                return
            question = found[0]
            box = LEFT if question["member"] == "P1" else RIGHT
            number = next(c["n"] for c in question["candidates"] if c["box"] == box)
            done = self.client.post(f"/api/scenes/{SCENE}/cast", headers=HOST, json={
                "id": question["id"], "answer": number, "by": "agent"})
            self.assertLess(done.status_code, 300, done.get_json())
            self.names.release()        # as the ticker would, with the re-run still in the line
            self.assertNotIn("camera", self.kinds())
            self.drain()

    # ---- the order

    def test_the_questions_come_before_the_camera(self):
        self.made()
        self.assertEqual(self.kinds(), ["scan"])
        self.drain()
        self.assertEqual(self.done, ["scan"])
        self.assertTrue(self.questions())
        view = self.camera()
        self.assertEqual((view["status"], view.get("held")), ("running", True), view)

    def test_it_is_solved_once_the_names_are_answered_after_their_runs(self):
        self.made()
        self.drain()
        self.answer_all()
        self.names.release()
        self.drain()
        self.assertEqual((self.done[0], self.done[-1], self.done.count("camera")), ("scan", "camera", 1), self.done)
        self.assertIn("run", self.done)
        self.assertEqual(self.camera()["status"], "complete")

    def test_nobody_answering_it_is_solved_in_the_end(self):
        self.made()
        self.drain()
        self.time = QUIET - 1
        self.names.release()
        self.assertEqual(self.kinds(), [])
        self.time = QUIET
        self.names.release()
        self.drain()
        self.assertEqual(self.done, ["scan", "camera"])

    def test_an_answer_starts_the_quiet_time_again(self):
        self.made()
        self.drain()
        self.time = QUIET - 1
        question = self.questions()[0]
        self.client.post(f"/api/scenes/{SCENE}/cast", headers=HOST, json={
            "id": question["id"], "answer": "unsure", "reason": "blurred picture, no face to be seen", "by": "agent"})
        self.time = QUIET + 1
        self.names.release()
        self.assertNotIn("camera", self.kinds())

    def test_one_put_in_the_line_is_parked_again_when_a_run_has_come(self):
        self.made()
        self.drain()
        self.time = QUIET
        self.names.release()
        self.assertEqual(self.kinds(), ["camera"])
        self.memory["beta"]["status"] = "running"
        run, args = self.line.pop(0)
        run(*args)
        self.assertEqual((self.kinds(), self.done), ([], ["scan"]))
        self.assertTrue(self.camera()["held"])

    def test_one_person_is_not_made_to_wait(self):
        (self.scenes / f"{SCENE}.json").write_text(json.dumps(
            {"id": SCENE, "name": "n", "members": [{"id": "P1", "job": "alpha", "label": "A"}]}))
        self.made()
        self.assertEqual(self.kinds()[0], "camera")

    def test_a_film_of_one_shot_has_nobody_to_name_again(self):
        self.made()
        self.drain()
        with mock.patch.object(cast.Cast, "cuts", lambda _deck: (0, 60)), \
                mock.patch.object(cast.Cast, "open_shots", lambda _deck: [{"member": "P1", "shot": 0, "gone": [[8, 20]]}]):
            self.assertIsNone(camera_api.names_wait(SCENE))

    def test_a_held_camera_keeps_no_check_waiting(self):
        self.made()
        self.drain()
        self.assertTrue(self.camera()["held"])
        self.assertFalse(check_runs.processing())
        self.names.drop(self.jobs / "alpha")
        self.assertTrue(check_runs.processing(), "a solve in the line still does")

    def test_asked_by_name_it_is_solved_now(self):
        self.made()
        self.drain()
        done = self.client.post("/api/videos/alpha/camera", headers=HOST, json={"by": "agent"})
        self.assertEqual(done.status_code, 202, done.get_json())
        self.assertNotIn("held", done.get_json())
        self.drain()
        self.assertEqual(self.done, ["scan", "run", "camera"])      # the second is the noted request

    # ---- the route

    @needs_reader
    def test_the_route_names_people_before_it_asks_for_the_camera(self):
        self.questions()        # the first look queues the scan
        self.drain()
        said, _code = self.cli("scene", SCENE)
        self.assertLess(said.index(f"rigctl.py cast {SCENE}"), said.index("rigctl.py camera alpha"), said)

    @needs_reader
    def test_a_held_camera_is_not_waited_for_and_is_listed_last(self):
        self.made()
        self.drain()
        said, _code = self.cli("scene", SCENE)
        self.assertNotIn("STILL RUNNING", said)
        self.assertIn("camera: solved only after naming is done", said)
        self.assertLess(said.index(f"rigctl.py cast {SCENE}"), said.index("rigctl.py camera alpha"), said)
        shown, _code = self.cli("camera", "alpha", "--show")
        self.assertIn("after the who-is-who questions are answered", shown)
        self.assertEqual(self.tool("rig_camera_read", job="alpha")["status"], "held")

    @needs_reader
    def test_while_only_a_persons_questions_remain_no_camera_step_is_listed(self):
        self.made()
        self.drain()
        for question in self.questions():
            done = self.client.post(f"/api/scenes/{SCENE}/cast", headers=HOST, json={
                "id": question["id"], "answer": "unsure", "reason": "blurred picture, no face to be seen", "by": "agent"})
            self.assertLess(done.status_code, 300, done.get_json())
        said, code = self.cli("scene", SCENE)
        self.assertNotIn("rigctl.py camera alpha", said)
        self.assertEqual(code, 5, said)
        self.assertEqual(self.tool("rig_scene", scene=SCENE)["state"], "waiting_for_person")
        self.assertTrue(self.camera()["held"])

    def test_what_follows_a_scene_needs_no_request(self):
        self.made()
        self.drain()
        self.made()             # as at resume: the scan is stored, the questions are worked out

    # ---- calling a solve off

    def cancel(self, **body):
        return self.client.delete("/api/videos/alpha/camera", headers=HOST, **body)

    def test_an_agent_calls_off_its_own_solve_on_the_command_line_and_over_mcp(self):
        for call in (lambda: self.cli("camera", "alpha", "--cancel"),
                     lambda: self.tool("rig_camera_solve", job="alpha", cancel=True)):
            self.cli("camera", "alpha", "--no-wait")
            self.assertEqual(self.camera()["status"], "running")
            did = call()
            self.assertEqual(self.camera()["status"], "none", did)
            self.line.clear()

    def test_a_persons_solve_is_not_an_agents_to_call_off(self):
        self.cli("camera", "alpha", "--no-wait", "--person")
        said, code = self.cli("camera", "alpha", "--cancel")
        self.assertNotEqual(code, 0, said)
        self.assertIn("only a person can cancel", f"{said}{code}")
        self.assertIn("only a person can cancel", self.tool("rig_camera_solve", job="alpha", cancel=True)["error"])
        self.assertEqual(self.camera()["status"], "running")
        # the page's button: the browser names its origin
        done = self.client.delete("/api/videos/alpha/camera", headers={**HOST, "Origin": "http://127.0.0.1"})
        self.assertEqual(done.status_code, 200, done.get_json())

    def persons_scene(self):
        builds = [{"follow": "alpha", "by": "user"}]
        patch = mock.patch.object(job_line.scene_builds, "every", lambda: builds)
        patch.start()
        self.addCleanup(patch.stop)

    def test_in_a_persons_scene_an_agent_calls_off_what_it_asked_for_itself(self):
        self.persons_scene()
        self.made()
        self.assertEqual(self.cancel().status_code, 403)        # the scene's own solve is theirs
        self.cli("camera", "alpha", "--no-wait")
        done = self.cancel(json={"by": "agent"})
        self.assertEqual(done.status_code, 200, done.get_json())

    def test_an_agent_calling_off_its_own_leaves_a_persons_stopped_request(self):
        row = request_book.book().add("camera", "alpha", {"path": "", "payload": {"by": "user"}}, "camera")
        request_book.book().stop(row, "card busy")
        self.cli("camera", "alpha", "--no-wait")
        self.assertEqual(self.cancel(json={"by": "agent"}).status_code, 200)
        self.assertEqual(request_book.book().get(row)["state"], "stopped")

    def test_asking_by_another_member_is_asking_for_the_scenes_solve(self):
        self.made()
        self.drain()
        done = self.client.post("/api/videos/beta/camera", headers=HOST, json={"by": "agent"})
        self.assertEqual(done.status_code, 202, done.get_json())
        for name in ("alpha", "beta"):
            view = self.client.get(f"/api/videos/{name}/camera", headers=HOST).get_json()
            self.assertEqual(view["status"], "running", name)
        again = self.client.post("/api/videos/alpha/camera", headers=HOST, json={"by": "agent"})
        self.assertEqual(again.status_code, 409, again.get_json())
        self.assertEqual(self.kinds(), ["run"])
        self.drain()
        self.assertEqual(self.done.count("camera"), 1)

    def test_an_agent_calling_off_a_scenes_solve_leaves_the_scene_to_ask_again(self):
        self.made()
        with mock.patch.object(job_line.scene_builds, "camera_cancelled") as dropped:
            self.cli("camera", "alpha", "--cancel")
            self.assertFalse(dropped.called)
        self.assertEqual(self.camera()["status"], "none")


for _name in dir(follow.Followed):        # its set-up only
    if _name.startswith("test_") and _name not in vars(NamesFirst):
        setattr(NamesFirst, _name, None)


if __name__ == "__main__":
    unittest.main()

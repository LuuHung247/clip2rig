"""What cost a new agent time on its first use of the route."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest import mock

from tests.test_agent_route import JOB, MEDIA, OTHER, SCENE, Case, scene_routes
from tools import rig_route, rigctl, rig_mcp_results

BASE = f"/api/scenes/{SCENE}"
QUALITY = f"{BASE}/motion/quality"


def routes(**how):
    return {**scene_routes(**how),
            ("GET", f"{BASE}/coverage"): {"members": [
                {"id": "P1", "frames": 48, "visible_ratio": 1.0, "held_by_other": 0},
                {"id": "P2", "frames": 48, "visible_ratio": .25, "held_by_other": 12}]}}


def finding(ident, check="swap", **more):
    return {"id": ident, "check": check, "name": check, "person": "P1", "severity": "medium", "decision": None,
            "start": 0, "end": 5, "note": None, "picture": None, **more}


def judged(*findings, **more):
    return {"verdict": "LOOK", "label": "needs a look", "scope": "all", "motionSha256": "s" * 64, "cameraSolved": True,
            "open": len(findings), "confirmed": 0, "findings": list(findings), "blockers": [], "checks": [],
            "scopes": {}, "pictures": [], "job": {"state": "idle", "progress": 1, "detail": None, "error": None,
                                                  "waiting": False}, **more}


ASKS_PERSON = finding("person_without_rig:?:0-47", "person_without_rig", person="?", person_only=True)


class Coverage(Case):
    def test_a_scene_says_the_coverage_of_its_own_rigs_not_of_the_jobs(self):
        self.serve(routes())
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 0, said)
        self.assertIn("P2 Ben: skeleton on 25% of 48 frames", said)
        self.assertIn("12 frames are another person's body", said)
        self.assertNotIn("50%", said)


class SceneCoverage(unittest.TestCase):
    def test_the_server_counts_what_web_film_and_exports_draw(self):
        import server
        from clip2rig.web import webapp, job_records, run_files, motion_docs, scenes_api
        scene = {"id": SCENE, "members": [{"id": "P1", "job": JOB, "label": "Ann"},
                                          {"id": "P2", "job": OTHER, "label": "Ben"}]}
        held = [{"available": False, "heldByOther": True}] * 24 + [{"available": True}] * 24
        gap = [{"available": True}] * 20 + [{"available": False}] * 4 + [{"available": True}] * 24
        folders = {"P1": Path("P1"), "P2": Path("P2")}
        served = {"P1": {"fps": 24, "frames": gap}, "P2": {"fps": 24, "frames": held}}
        with mock.patch.object(job_records.scene_store, "load_scene", return_value=scene), \
                mock.patch.object(motion_docs, "owned_folders", return_value=folders), \
                mock.patch.object(job_records, "get_job", return_value={"status": "complete"}), \
                mock.patch.object(run_files.head_point, "read_raw", lambda path: path.parent.name), \
                mock.patch.object(run_files, "served_motion", lambda name, _smooth: served[name]), mock.patch.object(scenes_api, "served_motion", lambda name, _smooth: served[name]):
            found = webapp.app.test_client().get(f"{BASE}/coverage").get_json()["members"]
        # a gap shorter than half a second stays drawn; another member's body never is
        self.assertEqual(found, [{"id": "P1", "frames": 48, "visible_ratio": 1.0, "held_by_other": 0},
                                 {"id": "P2", "frames": 48, "visible_ratio": .5, "held_by_other": 24}])


class Waiting(Case):
    NAMES = ("upload", "track", "refine", "correct", "answer", "cast", "cast-answer", "quality", "camera", "shots",
             "film-rate", "film", "build", "scene")

    def test_every_command_that_starts_or_watches_work_takes_wait_and_no_wait(self):
        commands = next(a for a in rigctl.parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
        for name in self.NAMES:
            with self.subTest(name):
                self.assertLessEqual({"--wait", "--no-wait"}, set(commands[name]._option_string_actions))

    def test_a_wrong_option_shows_the_usage_of_the_command_called(self):
        said, code = self.run_cli("answer", JOB, "{}", "--nope")
        self.assertEqual(code, 2)
        self.assertIn("usage: rigctl answer", said)
        self.assertIn("--nope", said)

    def running(self):
        return {("POST", f"/api/videos/{JOB}/agent"): {"started": True},
                ("GET", f"/api/videos/{JOB}"): {"status": "running", "progress": .5, "media": MEDIA,
                                                "anchorsVersion": "v1"}}

    def test_no_wait_leaves_running_work_and_says_how_to_look(self):
        fake = self.serve(self.running())
        said, code = self.run_cli("answer", JOB, '{"t1": 0}', "--no-wait")
        self.assertEqual(code, 4, said)
        self.assertIn(f"status {JOB}", said)
        self.assertEqual(len(fake.bodies("POST", f"/api/videos/{JOB}/agent")), 1)

    def test_a_wait_that_runs_out_ends_with_the_running_code(self):
        self.serve(self.running())
        said, code = self.run_cli("answer", JOB, '{"t1": 0}', "--wait", "0")
        self.assertEqual(code, 4, said)
        self.assertIn(f"status {JOB}", said)


class Help(unittest.TestCase):
    def test_the_route_marks_what_uses_the_card_and_what_only_watches(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            with mock.patch("sys.argv", ["rigctl", "--help", "all"]):
                rigctl.main()
        said = out.getvalue()
        for line, mark in (("rigctl.py candidates JOB  ", "[CARD]"), ("rigctl.py build JOB Ann", "[CARD]"),
                           ("rigctl.py scene SCENE  ", "[READ]"), ("rigctl.py camera JOB --show", "[READ]")):
            with self.subTest(line):
                self.assertIn(mark, next(row for row in said.splitlines() if line in row))


class Faults(unittest.TestCase):
    def test_no_message_sends_the_caller_to_the_server_log(self):
        from clip2rig.interchange import quality
        for text in (quality.CHECK_FAILED, quality.FILM_FAILED):
            self.assertNotIn("log", text.lower())


class BusyCard(Case):
    def test_the_servers_words_reach_the_caller(self):
        self.serve({("GET", f"/api/videos/{JOB}/candidates"): (503, {"error": "The graphics card is busy."})})
        said, code = self.run_cli("candidates", JOB, "0")
        self.assertIn("The graphics card is busy.", f"{said}{code}")


class WhoAnswers(Case):
    def test_only_a_persons_questions_left_is_the_end_of_the_agents_part(self):
        self.serve({**routes(verdict="LOOK", opened=1), ("GET", QUALITY): judged(ASKS_PERSON)})
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 5, said)
        self.assertIn("agent's part done, 1 question left for a person", said)
        self.assertNotIn(f"rigctl.py quality {SCENE}", said)

    def test_quality_separates_what_the_agent_answers_from_what_a_person_does(self):
        self.serve({("GET", QUALITY): judged(finding("swap:P1:0-5"), ASKS_PERSON)})
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertEqual(code, 3, said)
        mine, theirs = said.index("YOU (agent) MAY ANSWER"), said.index("WAITING FOR A PERSON")
        self.assertLess(mine, said.index("swap:P1:0-5"))
        self.assertLess(theirs, said.rindex(ASKS_PERSON["id"]))
        self.assertLess(said.index("swap:P1:0-5"), theirs)

    def test_quality_with_only_a_persons_question_waits_for_them(self):
        self.serve({**routes(verdict="LOOK", opened=1), ("GET", QUALITY): judged(ASKS_PERSON)})
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertEqual(code, 5, said)
        self.assertIn("agent's part done, 1 question left for a person", said)
        self.assertNotIn("quality-review", said)

    def test_what_a_person_confirmed_before_waits_for_a_person(self):
        old = finding("swap:P1:0-5", earlier={"by": "person", "decision": "confirmed", "reason": "r" * 12})
        self.serve({**routes(verdict="LOOK", opened=1), ("GET", QUALITY): judged(old)})
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertEqual(code, 5, said)


    def test_the_mcp_tool_keeps_a_persons_question_out_of_the_agents_list(self):
        self.serve({("GET", QUALITY): judged(ASKS_PERSON)})
        said = json.loads(rig_mcp_results.rig_quality(scene=SCENE)[0]["text"])
        self.assertEqual(said["answer_yourself"], [])
        self.assertEqual(said["waiting_for_person"], [ASKS_PERSON["id"]])
        self.assertEqual(said["next"], "rig_motion_export")
        self.assertIn("1 question left for a person", said["note"])


class StillRunning(Case):
    def test_after_build_the_running_work_is_named(self):
        self.serve(routes(camera="running", verdict="UNCHECKED"))
        said, code = self.run_cli("scene", SCENE, "--no-wait")
        self.assertEqual(code, 4, said)
        self.assertIn("STILL RUNNING: camera 50%", said)
        self.assertNotIn("still working", said)


if __name__ == "__main__":
    unittest.main()

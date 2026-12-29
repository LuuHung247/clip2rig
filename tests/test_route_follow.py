"""The advice of a blocked verdict, followed literally on the real server until an end, over the command
line and over MCP, for a job and for a scene."""
import io
import json
import re
from pathlib import Path
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import urlsplit

import server
from clip2rig.web import job_records, anchor_rules, camera_jobs, quality_api, job_runs, run_files
from clip2rig import card, scene_guard
from clip2rig.pose import corrections
from clip2rig.camera import service as camera_service
from clip2rig.camera import schema
from clip2rig.interchange import quality, quality_review

from tests import test_route_nine as nine
from tests.test_cast import HOST, SCENE, Rivals
from tests.test_route_ends import report
from tools import rig_mcp, rig_qa, rig_qa_verdict, rigctl, rigctl_server, rig_mcp_server

AUTO = {"frame": 30, "points": [[60.0, 100.0]], "auto": True, "match": .9}
RIG_FAULT, CAMERA_FAULT = {"share": .2}, {"unmeasured": .9}


class Followed(nine.SavedQuestions):
    write_rig = Rivals.write_rig

    def setUp(self):
        super().setUp()
        self.solves = []
        for name in ("alpha", "beta"):
            job = self.memory[name]
            job.update(createdAt=1, subjectAnchors=[*job["subjectAnchors"], dict(AUTO)])
            self.write_rig(self.jobs / name, job["media"], {a["frame"]: a["points"][0] for a in job["subjectAnchors"]})
            (self.jobs / name / "camera.json").write_text("{}")
            job_records.save_meta(job)

        def urlopen(request, timeout=None):
            parts = urlsplit(request.full_url)
            found = self.client.open(parts.path + (f"?{parts.query}" if parts.query else ""), headers=HOST,
                                     method=request.get_method(), data=request.data,
                                     content_type=request.headers.get("Content-type"))
            if found.status_code >= 400:
                raise HTTPError(request.full_url, found.status_code, "no", {}, io.BytesIO(found.data))
            return nine.Reply(found)

        def checked(_jobs, _run, target, changed=False):
            path = Path(target["store"]) / "sha" / "qa" / "report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")

        def exported(folder, *_args, **options):
            if ready := options.get("ready"):
                ready()
            path = folder / "rig.json"
            path.write_text(path.read_text())

        def extract(*_args, **_options):
            outcome = self.solves.pop(0) if self.solves else None
            if outcome:
                raise outcome
            return {"shots": []}

        patches = [(quality_api, "start_job", checked), (job_runs, "export_rig", exported), (camera_jobs.cameras, "extract", extract),
                   (quality, "current", lambda *_a, **_k: ("sha", None)),
                   (quality, "load_report", lambda _folder: json.loads(json.dumps(self.report))),
                   (quality, "_cast_current", lambda *_a: True),
                   (camera_service, "load_camera", lambda _folder: {"shots": [], "fps": 10}),
                   (schema, "save", lambda _doc, path: path.write_text("{}")),
                   (rigctl_server, "urlopen", urlopen), (rigctl_server, "OUT", self.root / "out"), (rigctl_server, "POLL_SECONDS", 0),
                   (rigctl_server, "PATIENCE", None), (rigctl_server, "WAITS", False),
                   (rig_mcp_server, "urlopen", urlopen), (rig_mcp_server, "POLL_SECONDS", 0)]
        for target, name, value in patches:
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.fault(RIG_FAULT)

    def fault(self, how):
        rules = {name: (codes, rule) for name, (codes, rule) in rig_qa.GATE.items()}
        _verdict, checks = rig_qa_verdict.gate(
            rules, [], {"share": how.get("share", 1.), "with_rig": 1, "sampled_people": 1},
            {"no_camera_share": how.get("unmeasured", 0)}, {}, (rig_qa.MIN_COVERAGE, rig_qa.MAX_NO_CAMERA))
        self.report = report(checks=checks)

    def cli(self, *argv):
        out = io.StringIO()
        with mock.patch("sys.argv", ["rigctl", *argv]), mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
            try:
                rigctl.main()
            except SystemExit as error:
                print(error.code, file=out)
                return out.getvalue(), error.code
        return out.getvalue(), 0

    def correct(self, name, by="agent"):
        """Three joints of this job corrected by hand."""
        folder = self.jobs / name
        points = [{"frame": f, "joint": "left_front_paw", "point": [10.0, 10.0]} for f in (0, 1, 2)]
        store = corrections.load(folder)
        corrections.save(folder, corrections.authored(store, corrections.replace(store, points), points, by))

    def corrected(self):
        return {name: len(corrections.placed(corrections.load(self.jobs / name)["points"])) for name in ("alpha", "beta")}

    def kept(self, before):
        """No step taken on advice lowers the number of corrected joints."""
        self.assertTrue(all(self.corrected()[name] >= count for name, count in before.items()), self.corrected())

    def follow_cli(self, ident, *flag):
        said, code, taken = *self.cli("quality", ident, *flag), []
        for _ in range(5):
            if not (step := re.search(r"Try one command: (.+?), then:", said)):
                if code == 0:       # done is not passed: the text has to say it
                    self.assertRegex(said, "VERDICT: PASS|NOT PASSED")
                return said, code, taken
            taken.append(step[1])
            before = self.corrected()
            self.cli(*step[1].split())
            self.kept(before)
            said, code = self.cli("quality", ident, *flag, "--recheck")
        self.fail(f"no end: {taken}")

    def tool(self, called, **arguments):
        found = rig_mcp.handle({"method": "tools/call", "params": {"name": called, "arguments": arguments}})
        first = found["content"][0]["text"]
        return {"error": first} if found.get("isError") else json.loads(first)

    def follow_mcp(self, **who):
        found, taken = self.tool("rig_quality", **who), []
        for _ in range(5):
            if not (step := re.search(r"Try once: (\w+) (\{.*?\})", found.get("note", ""))):
                return found, taken
            taken.append(step[1])
            before = self.corrected()
            did = self.tool(step[1], **json.loads(step[2]))
            self.kept(before)
            self.assertNotIn("error", did)
            found = self.tool("rig_quality", recheck=True, **who)
        self.fail(f"no end: {taken}")

    def auto_kept(self):
        for name in ("alpha", "beta"):
            self.assertIn(30, {a["frame"] for a in self.memory[name]["subjectAnchors"] if a.get("auto")}, name)

    def test_a_job_on_the_command_line(self):
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), (["track alpha --keep-auto"], 0), said)
        self.assertIn("OUTPUT NOT PASSED", said)
        self.auto_kept()

    def test_a_scene_on_the_command_line(self):
        said, code, taken = self.follow_cli(SCENE, "--scene")
        self.assertIn("OUTPUT NOT PASSED", said)
        self.assertEqual(taken, ["track alpha --keep-auto"], said)
        self.auto_kept()

    def test_a_job_over_mcp(self):
        found, taken = self.follow_mcp(job="alpha")
        self.assertEqual((taken, found["state"]), (["rig_track"], "failed"), found)
        self.auto_kept()

    def test_a_scene_over_mcp(self):
        found, taken = self.follow_mcp(scene=SCENE)
        self.assertEqual((taken, found["state"]), (["rig_track"], "failed"), found)
        self.auto_kept()

    def test_a_run_that_is_not_the_agents_ends_without_being_advised(self):
        with mock.patch.object(anchor_rules, "handwork_refusal", lambda _job, by, *_a: "a person's points" if by == "agent"
                               else None):
            said, code, taken = self.follow_cli("alpha")
            found, asked = self.follow_mcp(job="alpha")
        self.assertEqual((taken, asked, code, found["state"]), ([], [], 0, "failed"), said)
        self.assertIn("a person's points", said)
        self.assertIn("a person's points", found["note"])

    def test_a_job_an_agent_corrected_is_not_run_again(self):
        self.correct("alpha")
        said, code, taken = self.follow_cli("alpha")
        found, asked = self.follow_mcp(job="alpha")
        self.assertEqual((taken, asked, code, found["state"]), ([], [], 0, "failed"), said)
        for told in (said, found["note"]):
            for part in ("3 fixed joints", "track alpha --keep-auto", "worklist alpha"):
                self.assertIn(part, told)
        self.assertNotIn("--person", said)
        self.assertEqual(self.corrected()["alpha"], 3)

    def test_a_job_a_person_corrected_is_not_run_again(self):
        self.correct("alpha", "user")
        said, code, taken = self.follow_cli("alpha")
        found, asked = self.follow_mcp(job="alpha")
        self.assertEqual((taken, asked, code, found["state"]), ([], [], 0, "failed"), said)
        self.assertIn("track alpha --keep-auto --person", said)

    def test_a_scene_runs_again_only_who_has_no_correction(self):
        for by in ("agent", "user"):
            self.correct("alpha", by)
            for follow, step in ((lambda: self.follow_cli(SCENE, "--scene")[::2], "track beta --keep-auto"),
                                 (lambda: self.follow_mcp(scene=SCENE), "rig_track")):
                (self.scenes / f"{SCENE}.quality" / "all" / "mend.json").unlink(missing_ok=True)
                self.memory["beta"].pop("madeBy", None)     # as if made by another version
                said, taken = follow()
                self.assertEqual(taken, [step], said)
                self.assertIn("3 fixed joints", str(said))
            self.assertEqual(self.corrected()["alpha"], 3)

    def test_a_run_made_knowingly_says_what_it_takes_and_is_undone_as_its_writers_step(self):
        for by, may in (("agent", True), ("user", False)):
            self.correct("alpha")
            if by == "agent":
                did = self.tool("rig_track", job="alpha")
                self.assertEqual(did["correctionsSetAside"], 3, did)
            else:
                said, _code = self.cli("track", "alpha", "--keep-auto", "--person")
                self.assertLess(said.index("drops 3 fixed joints"), said.index("running subject"), said)
            store = corrections.load(self.jobs / "alpha")
            self.assertEqual((store["points"], store["history"][-1].get("by")), ([], by))
            after = corrections.undo(store)["points"]
            why = scene_guard.corrections_refusal(store, after, True, [])
            self.assertEqual((why is None, len(after)), (may, 3), why)

    def test_the_count_is_told_also_of_a_video_whose_last_run_failed(self):
        self.correct("alpha")
        self.memory["alpha"].update(status="ready", error="failed")
        self.assertEqual(self.client.get("/api/videos/alpha", headers=HOST).get_json()["correctedPoints"], 3)

    def test_a_run_that_fails_ends_with_its_reason(self):
        job_runs.subject_pose.side_effect = ValueError("no person found")
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), (["track alpha --keep-auto"], 0), said)
        self.assertIn("no person found", said)
        found, asked = self.follow_mcp(job="alpha")
        self.assertEqual((asked, found["state"]), ([], "failed"), found)
        self.assertIn("no person found", found["note"])

    def test_a_run_that_had_no_card_is_not_a_try(self):
        outcomes = [card.CardBusy("card busy")]

        def pose(*_args, **_options):
            if outcomes:
                raise outcomes.pop()
            return [], None, [], [], None, None
        job_runs.subject_pose.side_effect = pose
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), (["track alpha --keep-auto"] * 2, 0), said)

    def test_a_rig_this_server_made_of_the_same_marks_is_not_run_again(self):
        self.memory["alpha"]["madeBy"] = run_files.made_by()
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), ([], 0), said)
        self.assertIn(quality_review.SAME_RUN, said)

    def test_a_rig_of_another_version_is(self):
        self.memory["alpha"]["madeBy"] = {**run_files.made_by(), "motion": "older"}
        self.assertEqual(self.follow_cli("alpha")[2], ["track alpha --keep-auto"])

    def test_a_camera_solved_again_with_the_same_fault(self):
        self.fault(CAMERA_FAULT)
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), (["camera alpha"], 0), said)
        found, taken = self.follow_mcp(scene=SCENE)
        self.assertEqual(found["state"], "failed", found)

    def test_a_solve_that_fails_ends_with_its_reason(self):
        self.fault(CAMERA_FAULT)
        self.solves = [schema.CameraError("no background seen")]
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), (["camera alpha"], 0), said)
        self.assertIn("no background seen", said)

    def test_a_solve_without_card_memory_is_not_a_try(self):
        self.fault(CAMERA_FAULT)
        self.solves = [card.CardBusy("busy")]
        said, code, taken = self.follow_cli("alpha")
        self.assertEqual((taken, code), (["camera alpha", "camera alpha"], 0), said)


for _name in dir(nine.SavedQuestions):       # its set-up only: its tests run in their own file
    if _name.startswith("test_"):
        setattr(Followed, _name, None)


if __name__ == "__main__":
    unittest.main()

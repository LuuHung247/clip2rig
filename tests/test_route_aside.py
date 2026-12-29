"""An answer that tracks a member again sets their hand-corrected joints aside. The count is said before
the answer is sent and in the reply, over the command line and over MCP, for who-is-who, pointing and the
queue, and by the follow that starts by itself. Undo brings the joints back."""
import json
import re
import unittest
from unittest import mock

import server
from clip2rig.web import (
    job_records, job_line, request_book, anchor_rules, video_api, check_runs, job_runs, frames_api,
    answer_api, point_check_api, point_api,
)
from clip2rig.pose import corrections
from clip2rig.tracking import pointing

from tests import test_route_follow as follow
from tests.test_cast import HOST, LEFT, RIGHT, SCENE, anchor
from tests.test_point_route import LEFT_100, RIGHT_100, seen
from tools import rigctl

HELD = [{"member": "P1", "label": "A", "job": "alpha", "joints": 3, "agent": 3, "person": 0}]


class SetAside(follow.Followed):
    def setUp(self):
        super().setUp()
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            job = self.memory[name]
            job["subjectAnchors"] = [anchor(0, box)]
            self.write_rig(self.jobs / name, job["media"], {0: job["subjectAnchors"][0]["points"][0]})
            job_records.save_meta(job)
        self.correct("alpha")
        found = [{"id": "t1", "kind": "look", "frame": 45, "candidates": []}]
        queue = {"visible_ratio": .5, "round": 1, "stop": False, "skipped_without_people": 0,
                 "skips_remembered": 0, "tasks": found, "checks": [], "sheets": []}
        added = [{"frame": 45, "points": [[60.0, 100.0]], "confirmed": "agent"}]
        for target, name, value in (
                (job_runs.agent_queue, "cached", lambda _folder: queue),
                (job_runs.agent_queue, "resolve", lambda *_a: (added, [], [])),
                (job_runs.agent_queue, "record", lambda *_a: None),
                (anchor_rules, "wrong_shots", lambda *_a: []),
                (job_records.review, "job_cuts", lambda *_a: [0, 30, 60]),
                (point_check_api, "found_bodies", lambda *_a: None),
                (check_runs, "check_scene", lambda *_a: None),
                (frames_api, "shot_searches", {})):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def held(self):
        return len(corrections.placed(corrections.load(self.jobs / "alpha")["points"]))

    def question(self):
        return next(q for q in self.ask()["questions"] if q["member"] == "P1")

    def number(self, question, box=LEFT):
        return next(c["n"] for c in question["candidates"] if c["box"] == box)

    def said(self, *argv):
        said, code = self.cli(*argv)
        return said

    def before_on_cli(self, *argv):
        said = self.said(*argv)
        found = next(json.loads(line)["correctedJoints"] for line in said.splitlines()
                     if line.startswith("{") and "correctedJoints" in line)
        self.assertEqual(found, self.expected(found), said)

    def expected(self, found):
        return HELD if "member" in found[0] else [{key: HELD[0][key] for key in ("job", "joints", "agent", "person")}]

    def told_after(self, said):
        self.assertIn("drops 3 fixed joints", said)
        self.assertEqual(self.held(), 0, said)

    def printed(self, said):
        """Every undo command the tool printed, as words."""
        return [command.split() for command in re.findall(r"rigctl\.py (correct \S+ --undo[\w \-]*)", said)]

    def obey(self, said, least):
        """Run what was printed; the corrected joints never fall below what there was."""
        for command in self.printed(said):
            self.cli(*command)
            self.assertGreaterEqual(self.held(), least, said)

    def undone_on_cli(self):
        said = self.said("scene", SCENE)
        commands = self.printed(said)
        self.assertTrue(commands, said)
        self.said(*commands[0])
        self.assertEqual(self.held(), 3)

    def undone_on_mcp(self):
        version = self.tool("rig_worklist", job="alpha")["version"]
        self.assertNotIn("error", self.tool("rig_correct", job="alpha", version=version, undo=True))
        self.assertEqual(self.held(), 3)

    # ---- who is who

    def test_who_is_who_on_the_command_line(self):
        question = self.question()
        self.before_on_cli("cast", SCENE)
        self.told_after(self.said("cast-answer", SCENE, question["id"], str(self.number(question))))
        self.undone_on_cli()

    def test_who_is_who_over_mcp(self):
        question = self.question()
        self.assertEqual(self.tool("rig_queue", scene=SCENE)["correctedJoints"], HELD)
        did = self.tool("rig_answer", scene=SCENE, answers={question["id"]: self.number(question)})
        self.assertEqual(did["answered"][0]["correctionsWillSetAside"], 3, did)
        self.undone_on_mcp()

    def test_several_who_is_who_answers(self):
        found = {q["member"]: q for q in self.ask()["questions"]}
        answers = {found["P1"]["id"]: self.number(found["P1"]), found["P2"]["id"]: self.number(found["P2"], RIGHT)}
        did = self.tool("rig_answer", scene=SCENE, answers=answers)
        self.assertEqual({run["id"]: run.get("correctionsWillSetAside") for run in did["runs"]},
                         {"alpha": 3, "beta": None}, did)
        self.undone_on_mcp()

    def test_several_who_is_who_answers_on_the_command_line(self):
        found = {q["member"]: q for q in self.ask()["questions"]}
        said = self.said("cast-answer", SCENE, found["P1"]["id"], str(self.number(found["P1"])),
                         found["P2"]["id"], str(self.number(found["P2"], RIGHT)), "--no-wait")
        self.told_after(said)

    # ---- the queue

    def test_the_queue_on_the_command_line(self):
        self.before_on_cli("queue", "alpha")
        self.told_after(self.said("answer", "alpha", '{"t1": "skip"}'))
        self.undone_on_cli()

    def test_the_queue_over_mcp(self):
        self.assertEqual(self.tool("rig_queue", job="alpha")["correctedJoints"],
                         [{"job": "alpha", "joints": 3, "agent": 3, "person": 0}])
        did = self.tool("rig_answer", job="alpha", answers={"t1": "skip"})
        self.assertEqual(did["correctionsWillSetAside"], 3, did)
        self.undone_on_mcp()

    # ---- pointing

    def pointed(self):
        """Answers that move P1 in shot 1."""
        same = {"P1": seen(LEFT_100, 1, 2, 3), "P2": seen(RIGHT_100, 1, 2, 3)}
        return {"0": same, "1": same}

    def checked(self):
        found = self.client.get(f"/api/scenes/{SCENE}/point/check", headers=HOST).get_json()
        return found["version"], {shot: {"code": said["code"], "right": True, "nobody": True}
                                  for shot, said in found["shots"].items()}

    def test_pointing_over_mcp(self):
        view = self.tool("rig_point", scene=SCENE)
        self.assertEqual(view["correctedJoints"], HELD, view)
        did = self.tool("rig_point_answer", scene=SCENE, version=view["version"], answers=self.pointed())
        if not did.get("started"):
            version, checked = self.checked()
            did = self.tool("rig_point_checked", scene=SCENE, version=version, checked=checked)
        self.assertEqual(did["correctionsWillSetAside"], {"P1": 3}, did)
        self.undone_on_mcp()

    def test_pointing_on_the_command_line(self):
        self.before_on_cli("point", SCENE)
        folder = self.root / "out" / f"point-{SCENE[:8]}"
        (folder / "answers.json").write_text(json.dumps(self.pointed()))
        said = self.said("point-answer", SCENE, str(folder / "answers.json"), "--no-wait")
        if "correctionsSetAside" not in said:
            version, checked = self.checked()
            (folder / "checked.json").write_text(json.dumps({"version": version, "checked": checked}))
            said = self.said("point-checked", SCENE, str(folder / "checked.json"), "--no-wait")
        self.told_after(said)
        self.undone_on_cli()

    # ---- the route

    def test_the_next_step_says_it(self):
        said = self.said("scene", SCENE)
        self.assertRegex(said, r"A \(job alpha\): 3 fixed joints")
        self.assertRegex(said, r"who-is-who[^\n]*3 fixed joints[^\n]*rigctl\.py cast ")
        found = self.tool("rig_scene", scene=SCENE)
        self.assertEqual(found["cast"]["correctedJoints"], HELD, found)
        self.assertIn("3 fixed joints", json.dumps(found["open"], ensure_ascii=False))

    def test_a_follow_that_tracks_again_by_itself_leaves_it_in_the_route(self):
        folder = self.scenes / f"{SCENE}.cast"
        folder.mkdir(exist_ok=True)
        ran = []

        def held_back(deck, record, _by, result, only=None):
            if ran:
                return
            ran.append(True)
            result.setdefault("correctionsWillSetAside", {})["P1"] = answer_api.rerun_member(
                self.memory["alpha"], self.memory["alpha"]["subjectAnchors"], "agent")[0]["correctionsWillSetAside"]
        record = {**pointing.read(folder), "follow": True,
                  "entries": [{"id": "e", "job": "alpha", "state": "open", "by": "agent", "span": [30, 60]}]}
        with mock.patch.object(pointing, "read", lambda _folder: json.loads(json.dumps(record))), \
                mock.patch.object(pointing, "followed_one_body", lambda *_a: None), \
                mock.patch.object(pointing, "anchors", lambda *_a: ([anchor(0, RIGHT)], [], [])), \
                mock.patch.object(pointing, "save", lambda *_a: None), \
                mock.patch.object(point_api, "run_pointed", held_back):
            point_api.follow_scene(SCENE)
        self.assertEqual(self.held(), 0)
        job_records.jobs.clear()         # a restart: said from what is on disk
        self.memory.update({name: job_records.disk_job(name) for name in ("alpha", "beta")})
        said = self.said("scene", SCENE)
        self.assertRegex(said, r"A \(job alpha\): dropped 3 fixed joints")
        self.assertEqual(self.tool("rig_scene", scene=SCENE)["cast"]["correctedJoints"][0]["setAside"]["joints"], 3)
        self.undone_on_cli()
        self.assertNotIn("dropped 3 fixed joints", self.said("scene", SCENE))

    def test_track_says_it_again_after_the_run_with_how_to_undo(self):
        said = self.said("track", "alpha", "--keep-auto")
        self.assertIn("drops 3 fixed joints", said)
        self.assertGreater(said.rindex("dropped 3 fixed joints"), said.index("running subject"))
        self.told_after(said)
        self.undone_on_cli()

    # ---- the hint is never ahead of the outcome, and names its step

    def edit(self):
        """An agent's own correction, then one more: the last step a plain undo would take back."""
        folder = self.jobs / "alpha"
        store = corrections.load(folder)
        points = [*store["points"], {"frame": 5, "joint": "left_front_paw", "point": [11.0, 11.0]}]
        corrections.save(folder, corrections.authored(store, corrections.replace(store, points), points[-1:], "agent"))

    def answered_cli(self):
        question = self.question()
        return self.said("cast-answer", SCENE, question["id"], str(self.number(question)))

    def nothing_to_undo(self, said):
        self.assertNotIn(": dropped ", said)
        self.assertEqual(self.printed(said), [], said)
        self.obey(said + self.said("scene", SCENE), 4)
        self.assertEqual(self.held(), 4)

    def test_a_run_that_fails_takes_nothing_and_offers_no_undo(self):
        self.edit()
        job_runs.subject_pose.side_effect = ValueError("no person found")
        said = self.answered_cli()
        self.assertIn("4 fixed joints are still there", said)
        self.nothing_to_undo(said)
        self.nothing_to_undo(self.said("track", "alpha", "--keep-auto"))
        self.assertNotIn("correctionsSetAside", self.tool("rig_track", job="alpha"))
        self.assertEqual(self.held(), 4)

    def test_a_run_that_is_called_off_takes_nothing_and_offers_no_undo(self):
        self.edit()
        job_runs.subject_pose.side_effect = video_api.stop.Stopped()
        said, _code = self.cli("track", "alpha", "--keep-auto")
        self.nothing_to_undo(said)

    def test_a_restart_in_the_middle_of_a_run_offers_no_undo(self):
        self.edit()
        lost = []
        with mock.patch.object(job_line.executor, "submit", lambda run, *a: lost.append((run, a))):
            said = self.said("track", "alpha", "--keep-auto", "--no-wait")
        self.assertTrue(lost)
        job_records.jobs.clear()
        self.memory.update({name: job_records.disk_job(name) for name in ("alpha", "beta")})
        self.nothing_to_undo(said)

    def test_the_printed_undo_takes_back_nothing_but_what_it_names(self):
        self.edit()
        said = self.said("track", "alpha", "--keep-auto")
        command = self.printed(said)[0]
        self.said(*command)
        self.assertEqual(self.held(), 4)
        self.obey(said, 4)          # said again, after it was obeyed
        folder = self.jobs / "alpha"
        store = corrections.load(folder)
        corrections.save(folder, corrections.authored(store, corrections.replace(store, []), [], "agent"))
        self.said(*command)
        self.assertEqual(self.held(), 0)    # an older step's command does not reach past a newer one

    def test_a_persons_step_is_offered_to_the_person(self):
        said = self.said("track", "alpha", "--keep-auto", "--person")
        self.assertIn("only a person can undo it", said)
        command = self.printed(said)[0]
        self.assertIn("--person", command)
        refused, code = self.cli(*command[:-1])
        self.assertNotEqual(code, 0, refused)
        self.said(*command)
        self.assertEqual(self.held(), 3)

    def test_one_count_and_marks_that_say_ok_are_not_in_it(self):
        folder = self.jobs / "alpha"
        store = corrections.load(folder)
        points = [*store["points"], {"frame": 6, "joint": "left_front_paw", "ok": True}]
        corrections.save(folder, corrections.authored(store, corrections.replace(store, points), points[-1:], "agent"))
        said = self.said("track", "alpha", "--keep-auto")
        self.assertIn("drops 3 fixed joints", said)
        self.assertIn("dropped 3 fixed joints", said)

    # ---- a run that fails

    def test_a_failed_rerun_leaves_the_marks_of_the_other_and_the_mode_as_they_were(self):
        job = self.memory["alpha"]
        job.update(opponentAnchors=[{"frame": 0, "points": [[220.0, 100.0]]}], mode="subject",
                   anchoredShotsOnly=False)
        job_records.save_meta(job)
        was = json.loads(json.dumps({k: job[k] for k in ("mode", "anchoredShotsOnly", "opponentAnchors")}))
        job_runs.subject_pose.side_effect = ValueError("no person found")
        done = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": job["subjectAnchors"], "anchoredShotsOnly": True, "rerun": True,
            "opponentAnchors": [{"frame": 45, "points": [[200.0, 90.0]]}], "by": "user",
            "anchorsVersion": request_book.version_of(job)})
        self.assertEqual(done.status_code, 202, done.get_json())
        job = self.memory["alpha"]
        self.assertIn("no person found", job["error"])
        self.assertEqual({k: job.get(k) for k in was}, was)
        self.assertEqual(json.loads((self.jobs / "alpha" / "meta.json").read_text())["opponentAnchors"],
                         was["opponentAnchors"])


for _name in dir(follow.Followed):        # its set-up only
    if _name.startswith("test_") and _name not in vars(SetAside):
        setattr(SetAside, _name, None)


if __name__ == "__main__":
    unittest.main()

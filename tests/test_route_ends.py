"""A route that reaches its end: what an agent cannot decide goes to a person, once, and is counted."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import webapp, job_line, run_files, job_runs
from clip2rig import card, stop
from clip2rig.camera import service as camera_service
from clip2rig.interchange import quality, quality_review
from tests import test_route_nine as nine
from tests.test_agent_route import JOB, SCENE, Case
from tests.test_route_first_use import QUALITY, finding, judged, routes
from tools import rig_mcp, rig_qa, rig_qa_common, rig_qa_verdict, rig_route_state, rigctl, rig_route_words

REASON = "the strip does not show whose arm it is"


def report(*findings, checks=None):
    checks = checks or {"swap": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r", "detail": "",
                                 "stands": False},
                        "jumps": {"status": "FAIL", "codes": ["off_body"], "rule": "the rig is on the body",
                                  "detail": "", "stands": False}}
    return {"findings": list(findings), "checks": checks, "strips": [], "sheets": [], "fps": 24.,
            "motion_sha256": "sha"}


def medium():
    places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in ((0, 9), (20, 40))]
    return {**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "n"), "owner": "rig"}


def high():
    return {"check": "off_body", "person": "P1", "start": 50, "end": 60, "severity": "high", "owner": "rig"}


class Unsure(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Path(temp.name) / "sha"
        (self.store / "qa").mkdir(parents=True)
        (self.store / "qa" / "report.json").write_text("{}")
        self.report = report(medium(), high())
        for patch in (mock.patch.object(quality, "load_report", lambda _f: json.loads(json.dumps(self.report))),
                      mock.patch.object(quality, "_cast_current", lambda *_a: True)):
            patch.start()
            self.addCleanup(patch.stop)

    def parts(self, view):
        return [part for item in view["findings"] for part in item.get("ranges", [item])]

    def say(self, ids, decision="unsure", by="agent"):
        return quality_review.decide(self.store, [{"id": i, "decision": decision, "reason": REASON} for i in ids], by)

    def ids(self):
        return [part["id"] for part in self.parts(quality.view(self.store))]

    def test_one_count_of_places_for_the_view_and_the_route(self):
        view = quality.view(self.store)
        mine, theirs = rig_route_state.split(view)
        self.assertEqual((view["open"], len(mine), len(theirs)), (2, 2, 0))

    def test_unsure_is_never_fine_and_waits_for_a_person_high_included(self):
        ids = self.ids()
        view = self.say(ids)
        self.assertEqual((view["verdict"], view["sendable"], view["open"], view["unsure"], view["confirmed"]),
                         ("FAIL", False, 3, 3, 0))
        self.assertEqual([p["unsure"]["reason"] for p in self.parts(view)], [REASON] * 3)
        mine, theirs = rig_route_state.split(view)
        self.assertEqual((mine, sorted(theirs)), ([], sorted(ids)))
        self.assertFalse(rig_route_state.blocking(view), "nothing left that the agent can do")
        self.assertIn("3 items an agent is unsure of", view["unchecked"])
        self.assertEqual(quality.summary(view)["unsure"], 3)

    def test_a_high_fault_nobody_answered_still_blocks(self):
        view = self.say([i for i in self.ids() if i.startswith("readers")])
        self.assertTrue(rig_route_state.blocking(view))
        self.assertEqual((view["verdict"], view["unsure"]), ("FAIL", 2))

    def test_an_unsure_medium_alone_stays_look(self):
        self.report = report(medium(), checks={"swap": {"status": "LOOK", "codes": ["readers_disagree"],
                                                        "rule": "r", "detail": ""}})
        view = self.say(self.ids())
        self.assertEqual((view["verdict"], view["sendable"], view["open"]), ("LOOK", False, 2))

    def test_an_agent_says_it_once_and_then_it_is_a_persons(self):
        first = self.ids()[0]
        self.say([first])
        for decision in ("unsure", "dismissed", "confirmed"):
            with self.assertRaisesRegex(quality.Refused, "a person"):
                self.say([first], decision)
        view = self.say([first], "dismissed", "person")
        self.assertNotIn("unsure", self.parts(view)[0])

    def test_unsure_is_not_said_over_an_answer_nor_by_a_person(self):
        first = self.ids()[0]
        with self.assertRaises(quality.QualityError):
            self.say([first], "unsure", "person")
        self.say([first], "dismissed")
        with self.assertRaises(quality.Refused):
            self.say([first])

    def test_it_is_gone_when_what_was_measured_changes(self):
        self.say(self.ids())
        moved = high()
        moved["end"] = 70
        self.report = report(medium(), moved)
        self.assertEqual(quality.view(self.store)["unsure"], 2)


class OnlyWhatThePicturesDecide(unittest.TestCase):
    setUp, parts, say, ids = Unsure.setUp, Unsure.parts, Unsure.say, Unsure.ids

    def test_a_check_that_fails_without_the_finding_does_not_wait_for_a_person(self):
        jump = {"check": "camera_jump", "person": "camera", "start": 3, "end": 4, "severity": "high"}
        covered = {"share": 1., "with_rig": 9, "sampled_people": 9}
        for share, waits in ((0., True), (.6, False)):
            _verdict, checks = rig_qa_verdict.gate(
                {"camera": (("camera_jump",), "r")}, [jump], covered, {"no_camera_share": share}, {}, (.9, .25))
            self.assertEqual(quality._all_unsure(checks["camera"], [{**jump, "unsure": {"reason": REASON}}]),
                             waits, share)

    def test_a_fault_of_the_data_is_not_said_unsure(self):
        for check in ("camera_jump", "camera_unmeasured", "mismatch", "reprojection", "world_jump", "cast",
                      "missing_character", "camera_halved"):
            self.report = report({**high(), "check": check})
            [ident] = self.ids()
            with self.subTest(check), self.assertRaisesRegex(quality.Refused, "--recheck"):
                self.say([ident])

    def test_a_drift_with_its_pins_drawn_is_judged_by_the_picture(self):
        drift = {**high(), "check": "camera_drift"}
        self.report = report(drift)
        with self.assertRaises(quality.Refused):
            self.say(self.ids())        # no picture was drawn: nothing to judge
        self.report["strips"] = [{"file": "strip_01.jpg", "check": "camera_drift", "person": "P1",
                                  "start": 50, "end": 60}]
        self.assertEqual(self.say(self.ids())["unsure"], 1)


class Verdicts(unittest.TestCase):
    """A job whose verdict is made of the findings and checks a test names."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.job = self.folder / "jobs" / "alpha"
        self.job.mkdir(parents=True)
        for name in ("rig.json", "camera.json"):
            (self.job / name).write_text("{}")
        self.target = {"members": [("P1", "Ann", self.job)], "camera_dir": self.job,
                       "store": self.folder / "store", "jobs": {"P1": "alpha", "camera": "alpha"}}
        self.sha = self.target["store"] / "sha"
        (self.sha / "qa").mkdir(parents=True)
        (self.sha / "qa" / "report.json").write_text("{}")
        for patch in (mock.patch.object(quality, "load_report", lambda _f: json.loads(json.dumps(self.report))),
                      mock.patch.object(quality, "_cast_current", lambda *_a: True)):
            patch.start()
            self.addCleanup(patch.stop)

    def made(self, found, share=1., unmeasured=0., not_run=()):
        rules = {name: (codes, rule) for name, (codes, rule) in rig_qa.GATE.items()}
        _verdict, checks = rig_qa_verdict.gate(
            rules, found, {"share": share, "with_rig": 1, "sampled_people": 1}, {"no_camera_share": unmeasured},
            dict.fromkeys(not_run, "Did not run."), (rig_qa.MIN_COVERAGE, rig_qa.MAX_NO_CAMERA))
        self.report = {**report(checks=checks), "findings": found}



class EveryStateEnds(Verdicts):
    """Every kind of finding, at both severities, and every check that fails without one: an agent that answers
    what it may and then does what the route names reaches an end."""

    def answer(self, ident, choice):
        try:
            quality_review.decide(self.sha, [{"id": ident, "decision": choice, "reason": REASON}])
            return True
        except (quality.Refused, quality.QualityError):
            return False

    def end(self, choice):
        (self.sha / "review.json").unlink(missing_ok=True)
        (self.target["store"] / quality_review.MEND).unlink(missing_ok=True)
        for step in range(12):
            view = quality.view(self.sha)
            mine, theirs = rig_route_state.split(view)
            if mine:
                self.assertTrue(any(self.answer(mine[0], way) for way in (choice, "confirmed", "dismissed", "unsure")),
                                f"{mine[0]} has no answer at all")
                continue
            if not rig_route_state.blocking(view):
                return "person" if theirs else "passed"
            mend = quality_review.mend(self.target, view, self.report)
            if mend["tried"]:
                return "failed"
            self.assertIn(mend["kind"], ("camera", "rig", "check"))
            # what the named command does: it writes its file again and the data comes out the same
            file = {"camera": self.job / "camera.json", "rig": self.job / "rig.json",
                    "check": self.sha / "qa" / "report.json"}[mend["kind"]]
            at = file.stat().st_mtime_ns + 10 ** 9 * (step + 1)
            os.utime(file, ns=(at, at))
        self.fail("no end")

    def test_every_finding_of_every_check(self):
        codes = [code for codes, _rule in rig_qa.GATE.values() for code in codes]
        for code in codes:
            for severity in ("high", "medium"):
                for choice in ("confirmed", "dismissed", "unsure"):
                    with self.subTest(code=code, severity=severity, choice=choice):
                        self.made([{"check": code, "person": "P1", "start": 3, "end": 9, "severity": severity,
                                    "owner": "rig"}])
                        end = self.end(choice)
                        if severity == "high" and choice == "confirmed":
                            self.assertNotEqual(end, "passed")

    def test_every_check_that_fails_without_a_finding(self):
        for name, how in (("coverage", {"share": .2}), ("camera", {"unmeasured": .9}),
                          *((check, {"not_run": (check,)}) for check in rig_qa.GATE)):
            with self.subTest(name, how=how):
                self.made([], **how)
                self.assertEqual(self.end("confirmed"), "failed")

    def test_two_kinds_of_data_fault_name_one_command_after_the_other(self):
        self.made([{"check": code, "person": "P1", "start": 3, "end": 9, "severity": "high"}
                   for code in ("mismatch", "off_body")], not_run=())
        self.answer(self.report["findings"][1].get("id") or "off_body:P1:3-9", "confirmed")
        first = quality_review.mend(self.target, quality.view(self.sha), self.report)
        self.assertEqual((first["kind"], first["job"], first["tried"]), ("camera", "alpha", False))
        os.utime(self.job / "camera.json", ns=(10 ** 18 * 2,) * 2)
        then = quality_review.mend(self.target, quality.view(self.sha), self.report)
        self.assertEqual((then["kind"], then["tried"]), ("rig", False))


class Solves(Verdicts):
    """What counts as the camera having been solved again."""

    def setUp(self):
        super().setUp()
        self.made([], unmeasured=.9)
        self.state = self.job / camera_service.STATE_FILE
        self.at = 10 ** 18

    def solve(self, status=None, error=None, wrote=True):
        """One look: the camera's state file as a solve leaves it."""
        if status:
            self.at += 10 ** 9
            if wrote:
                self.state.write_text(json.dumps({"status": status, "error": error}))
                os.utime(self.state, ns=(self.at, self.at))
        return quality_review.mend(self.target, quality.view(self.sha), self.report,
                            {"status": status or "complete", "error": error})

    def test_a_queued_solve_is_still_running_and_no_try(self):
        self.solve()
        for _ in range(3):
            way = self.solve("running")
            self.assertEqual((way["tried"], way.get("running")), (False, True))

    def test_no_room_on_the_card_is_no_try(self):
        self.solve()
        for _ in range(3):
            self.assertFalse(self.solve("error", camera_service.NO_ROOM + ".")["tried"])
            self.assertFalse(self.solve("error", camera_service.RESTARTED)["tried"])

    def test_a_failure_is_the_end_with_its_reason(self):
        self.solve()
        self.solve("running")
        way = self.solve("error", "no background seen")
        self.assertEqual((way["tried"], way["why"]), (True, "no background seen"))

    def test_a_failure_from_before_the_fault_was_named_is_not_this_try(self):
        self.state.write_text(json.dumps({"status": "error", "error": "old"}))
        for _ in range(2):
            self.assertFalse(quality_review.mend(self.target, quality.view(self.sha), self.report,
                                          {"status": "error", "error": "old"})["tried"])

    def test_a_finished_solve_that_kept_the_better_one_counts(self):
        self.solve()
        self.solve("running")
        self.assertTrue(self.solve("error", camera_service.UNFIT_KEPT)["tried"])


class SaysTheWay(unittest.TestCase):
    FOUND = {"verdict": "FAIL", "open": 0, "confirmed": 0, "findings": [], "blockers": [{"name": "contract"}],
             "motionSha256": "s", "cameraSolved": True,
             "mend": {"kind": "camera", "job": "alpha", "tried": False, "faults": ["Video/rig/camera do not match"]}}

    def test_the_one_command_is_named_and_unsure_is_not_offered(self):
        said = "\n".join(rig_route_words.quality_advice(self.FOUND, SCENE, True))
        self.assertIn("camera alpha", said)
        self.assertNotIn("unsure", said)

    def test_after_it_the_command_is_done_and_the_user_is_told(self):
        found = {**self.FOUND, "mend": {**self.FOUND["mend"], "tried": True}}
        said = "\n".join(rig_route_words.quality_advice(found, SCENE, True))
        for part in ("do not match", ".quality.json", "must tell the user"):
            self.assertIn(part, said)
        self.assertNotIn("camera alpha", said)
        state = {"build": None, "failed": [], "camera": {"status": "complete", "shots": []}, "scene": SCENE,
                 "job": JOB, "cast": {"status": "ready", "open": 0}, "holes": [],
                 "quality": {"verdict": "FAIL", "mine": 0, "person": 0, "blocked": True, "job": None,
                             "mend": found["mend"]}}
        self.assertEqual((rig_route_state.exit_code(state), rig_route_state.open_items(state)),
                         (rig_route_state.DONE, []))
        state["quality"]["person"] = 1
        self.assertEqual(rig_route_state.exit_code(state), rig_route_state.FOR_PERSON)
        state["quality"]["person"] = 0
        self.assertIn("tell the user", "\n".join(rig_route_state.dead_lines(state)))
        state["quality"]["mend"] = self.FOUND["mend"]
        [item] = rig_route_state.open_items(state)
        self.assertEqual((rig_route_state.exit_code(state), item[2]), (rig_route_state.ANSWER, "camera alpha"))


class NoReRunOverCorrections(unittest.TestCase):
    """The other steps that would track a video again are not advised for one with corrected joints either."""

    def test_stale_stopped_and_failed_runs(self):
        state = {"build": None, "failed": [], "camera": {"status": "complete", "shots": []}, "scene": SCENE,
                 "job": JOB, "holes": [], "people": [{"id": "P1", "name": "Ann", "job": "alpha"}],
                 "cast": {"status": "ready", "open": 0, "failedPicks": [
                     {"job": "alpha", "label": "Ann", "frame": 3, "start": 0, "end": 9, "by": "agent", "error": "x",
                      "repeat": "cast-answer s q 0"}]},
                 "stale": [{"job": "alpha", "label": "Ann", "frames": [4]}],
                 "stopped": [{"job": "alpha", "id": 7, "repeat": "run-again alpha 7", "kind": "track",
                              "error": "x", "name": "Ann"}],
                 "quality": {"verdict": "PASS", "mine": 0, "person": 0, "blocked": False, "job": None}}
        state["heldRuns"] = {"alpha": 3}
        self.assertEqual(rig_route_state.open_items(state), [])
        said = "\n".join(rig_route_state.dead_lines(state))
        for part in ("3 fixed joints", "track alpha --keep-auto"):
            self.assertIn(part, said)
        self.assertEqual(rig_route_state.exit_code(state), rig_route_state.FAILED)

    def test_the_count_is_read_only_for_who_would_be_run(self):
        asked = []

        def get(path):
            asked.append(path)
            return {"correctedPoints": 1}

        found = rig_route_state.held_runs(get, {"stale": [{"job": "alpha"}], "stopped": [], "cast": {}})
        self.assertEqual((found, asked), ({"alpha": 1}, ["/api/videos/alpha"]))


class Route(Case):
    def test_a_scene_and_its_quality_say_the_same_count(self):
        grouped = finding("g", ranges=[{"id": "a", "decision": None, "start": 0, "end": 5},
                                       {"id": "b", "decision": None, "start": 9, "end": 12}])
        self.serve({**routes(), ("GET", QUALITY): judged(grouped, open=2)})
        scene, _ = self.run_cli("scene", SCENE)
        found, _ = self.run_cli("quality", SCENE, "--scene")
        for said in (scene, found):
            self.assertIn("2 items to look at (2 for you, 0 for a person)", said)

    def test_only_unsure_faults_left_is_the_persons_turn(self):
        fault = finding("off_body:P1:50-60", "off_body", severity="high",
                        unsure={"by": "agent", "reason": REASON})
        view = judged(fault, verdict="FAIL", open=1, unsure=1,
                      blockers=[{"name": "jumps", "rule": "r", "status": "FAIL", "detail": "", "fault": "off",
                                 "waits": True}])
        self.serve({**routes(), ("GET", QUALITY): view})
        said, code = self.run_cli("quality", SCENE, "--scene")
        self.assertEqual(code, 5, said)
        self.assertIn("agent not sure", said)
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 5, said)



class Waiting(Case):
    """By default a command waits for the work, however long, as long as something still moves."""

    def building(self, pending, stage="Read joints"):
        return {"id": "b" * 32, "video": JOB, "scene": None if pending else SCENE, "pending": pending, "finished": not pending,
                "by": "agent", "people": [{"name": "Ann", "job": JOB, "state": "tracking", "stage": stage,
                                           "count": None, "left": None}]}

    def clock(self, step):
        """A clock that goes `step` seconds at every look."""
        now = [0.]

        def tick():
            now[0] += step
            return now[0]
        patch = mock.patch.object(rigctl.time, "monotonic", tick)
        patch.start()
        self.addCleanup(patch.stop)

    def run_build(self, views, *argv):
        self.serve({**routes(), ("GET", "/api/scene-builds"): [{"builds": [views[0]]}, {"builds": []}],
                    ("GET", "/api/scene-builds/" + "b" * 32): list(views)})
        return self.run_cli("build", JOB, *argv)

    def test_it_waits_past_nine_minutes_while_the_work_moves(self):
        self.clock(100)
        views = [self.building(True, f"Read joints {n}") for n in range(30)] + [self.building(False)]
        said, code = self.run_build(views)
        self.assertEqual(code, 0, said)
        self.assertNotIn("still running", said)

    def test_it_stops_when_nothing_moves_for_long(self):
        self.clock(100)
        said, code = self.run_build([self.building(True)] * 200)
        self.assertEqual(code, 4, said)
        self.assertIn("nchanged", said.lower())

    def test_a_stated_wait_stays_a_limit(self):
        self.clock(100)
        views = [self.building(True, f"Read joints {n}") for n in range(30)] + [self.building(False)]
        said, code = self.run_build(views, "--wait", "540")
        self.assertEqual(code, 4, said)
        self.assertIn("Not done after 540s, still running", said)


class Passes(unittest.TestCase):
    def test_the_second_reading_of_the_joints_is_named(self):
        for detail, said in (("12/287 frame", "Read joints"), ("Second reading 3/40 frame", "Read joints: Second reading"),
                             ("FAB reading 3/287 frame", "Read joints: FAB reading")):
            job = {"stages": [{"key": "pose", "label": "Read joints", "status": "running", "detail": detail,
                               "count": [3, 40], "left": None}]}
            self.assertEqual(job_line.running_step(job)["stage"], said)


class CannotTell(nine.SavedQuestions):
    """A question the agent cannot close goes to a person, and does not come back to an agent."""

    def agents(self):
        return self.client.get(f"{self.url}?for=agent", headers=nine.HOST).get_json()

    def send(self, question, answer="unsure", by="agent", batch=False, reason=REASON):
        body = {"id": question["id"], "answer": answer, **({"reason": reason} if reason else {})}
        return self.client.post(self.url, headers=nine.HOST,
                                json={"answers": [body], "by": by} if batch else {**body, "by": by})

    def test_said_once_it_is_a_persons_with_what_was_offered(self):
        question = self.two_shots_open()["P1", 20]
        for batch in (False, True):
            found = self.send(question, batch=batch)
            self.assertEqual(found.status_code, 200, found.get_json())
        found = self.agents()
        self.assertNotIn(question["id"], [q["id"] for q in found["questions"]])
        self.assertEqual([(u["id"], u["seen"]) for u in found["unsure"]],
                         [(question["id"], len(question["candidates"]))])
        self.assertIn(question["id"], [q["id"] for q in self.ask()["questions"]], "a person still answers it")

    def test_it_is_asked_again_only_when_somebody_new_is_offered(self):
        question = self.two_shots_open()["P1", 20]
        self.send(question)
        path = self.scenes / f"{nine.SCENE}.cast" / "unsure.json"
        stored = json.loads(path.read_text())
        stored[question["id"]]["offers"] = stored[question["id"]]["offers"][1:]
        path.write_text(json.dumps(stored))
        self.assertIn(question["id"], [q["id"] for q in self.agents()["questions"]])

    def test_the_reason_is_asked_for_and_shown_to_the_person(self):
        question = self.two_shots_open()["P1", 20]
        for reason in (None, "too short"):
            self.assertEqual(self.send(question, reason=reason).status_code, 400)
        self.assertEqual(self.send(question).status_code, 200)
        self.assertEqual([u["reason"] for u in self.agents()["unsure"]], [REASON])
        [shown] = [q for q in self.ask()["questions"] if q["id"] == question["id"]]
        self.assertEqual(shown["unsure"], {"by": "agent", "reason": REASON})

    def test_a_person_does_not_say_it(self):
        question = self.two_shots_open()["P1", 20]
        self.assertEqual(self.send(question, by="user").status_code, 400)

    def picks(self, *effects, submit=None):
        """Pick the same body once for each effect the reading of its run ends with; the listed pick."""
        saved = self.two_shots_open()
        job_runs.subject_pose.side_effect = effects[0]
        self.post(saved["P1", 20], nine.test_cast.LEFT)
        for effect in effects[1:]:
            [listed] = self.ask()["failedPicks"]
            _command, _scene, ident, number = listed["repeat"].split()
            job_runs.subject_pose.side_effect = effect
            self.client.post(self.url, headers=nine.HOST, json={"id": ident, "answer": int(number)})
        [listed] = self.ask()["failedPicks"]
        return listed

    def test_an_agents_pick_whose_runs_twice_found_nothing_is_a_persons(self):
        nothing = ValueError("No person at the chosen point.")
        found = self.picks(nothing, nothing)
        self.assertNotIn("repeat", found)
        self.assertIn("2 runs", found["ask"])

    def test_a_failure_of_the_machine_is_not_an_answer_about_the_picture(self):
        for name, effect, said in (("busy", card.CardBusy("Card busy."), "Card busy."),
                                   ("by hand", stop.Stopped(), "called off")):
            with self.subTest(name):
                self.setUp()
                found = self.picks(effect, effect, effect)
                self.assertIn("repeat", found)
                self.assertIn(said, found["error"])

    def test_the_same_crash_twice_on_the_same_input_is_not_run_again(self):
        broken = json.JSONDecodeError("Expecting value", "x", 0)
        for name, effect in (("crash", RuntimeError("boom at 0x7f01")), ("disk", OSError("disk")),
                             ("cache", broken)):
            with self.subTest(name):
                self.setUp()
                self.assertIn("repeat", self.picks(effect))
                self.setUp()
                found = self.picks(effect, effect)
                self.assertNotIn("repeat", found)
                self.assertNotIn("ask", found)
                self.assertIn("failed the same way twice", found["stop"])
                self.assertTrue(found["error"])

    def test_another_error_or_another_input_counts_anew(self):
        one, two = RuntimeError("boom"), RuntimeError("bang")
        self.assertIn("repeat", self.picks(one, two))
        self.setUp()
        self.assertNotIn("repeat", self.picks(one, one))
        for change in ({"v": 2}, {"v": 3}):     # other software reads the same input anew
            with mock.patch.object(run_files, "made_by", return_value=change):
                [found] = self.ask()["failedPicks"]
            self.assertIn("repeat", found)

    def test_a_record_of_runs_of_another_shape_is_said_damaged(self):
        self.picks(ValueError("No person found."))
        [path] = Path(webapp.JOBS).rglob("pick-runs.json")
        for text in ("[1]", '[{"mark": 1}]', "{}", "{oops"):
            path.write_text(text)
            found = self.client.get(self.url, headers=nine.HOST)
            self.assertEqual((found.status_code, path.read_text()), (503, text))

    def test_a_failed_pick_of_a_question_said_unsure_offers_no_repeat(self):
        saved = self.two_shots_open()
        job_runs.subject_pose.side_effect = card.CardBusy("x")
        self.post(saved["P1", 20], nine.test_cast.LEFT)
        self.assertIn("repeat", self.ask()["failedPicks"][0])
        self.assertEqual(self.send(saved["P1", 20]).status_code, 200)
        found = self.agents()
        self.assertEqual((found.get("failedPicks", []), [u["id"] for u in found["unsure"]]),
                         ([], [saved["P1", 20]["id"]]))

    def test_a_member_that_waits_its_turn_is_said_queued(self):
        self.two_shots_open()
        job = next(iter(self.memory.values()))
        for extra, said in (({}, "tracking"), ({"note": "Card busy"}, "queued"), ({"queuePlace": 2}, "queued")):
            with mock.patch.dict(job, {"status": "running", **extra}):
                self.assertEqual(self.agents()["detail"], said, extra)

    def test_after_unsure_the_agent_does_not_answer_it_after_all(self):
        question = self.two_shots_open()["P1", 20]
        self.send(question)
        at = {"id": question["job"], "answer": "at", "frame": question["start"], "point": [30, 40], "by": "agent"}
        for batch in (False, True):
            for answer in ("not_here", question["candidates"][0]["n"]):
                found = self.send(question, answer=answer, batch=batch, reason=None)
                said = found.get_json()["results"][0] if batch else found.get_json()
                self.assertIn("unsure", said.get("error", ""), answer)
        found = self.client.post(self.url, headers=nine.HOST, json=at)
        self.assertEqual(found.status_code, 409, found.get_json())
        self.assertEqual(self.send(question, answer="not_here", by="user", reason=None).status_code, 200)

    def test_only_the_runs_that_looked_are_counted(self):
        busy, nothing = card.CardBusy("x"), ValueError("No person found.")
        self.assertIn("repeat", self.picks(nothing, busy, busy))
        self.setUp()
        self.assertNotIn("repeat", self.picks(nothing, busy, nothing))

    def test_a_run_the_server_did_not_live_to_end_is_not_counted(self):
        saved = self.two_shots_open()
        with mock.patch.object(job_line.executor, "submit"):
            self.post(saved["P1", 20], nine.test_cast.LEFT)
        for job in self.memory.values():
            job["status"] = "ready"
        [found] = self.ask()["failedPicks"]
        self.assertIn("repeat", found)


for _name in dir(nine.SavedQuestions):      # the parent's own tests run once, in the parent
    if _name.startswith("test_"):
        setattr(CannotTell, _name, None)


class Declare(Case):
    """Members of a scene are named without tracking anybody, from the command line."""

    ROUTES = {("GET", f"/api/videos/{JOB}/candidates"): {"candidates": [
        {"index": 0, "box": [10, 20, 50, 120], "centre": [30, 70]},
        {"index": 1, "box": [100, 20, 150, 120], "centre": [125, 70]}]},
        ("GET", f"/api/videos/{JOB}"): {"id": JOB, "anchorsVersion": "v1"},
        ("POST", f"/api/videos/{JOB}/copy"): {"id": "b" * 32},
        ("POST", "/api/scenes"): {"id": SCENE, "members": [{"id": "P1", "label": "Ann"}, {"id": "P2", "label": "Ben"}]}}

    def test_each_person_gets_a_job_and_their_boxes(self):
        fake = self.serve(self.ROUTES)
        said, code = self.run_cli("declare", JOB, "Ann=0:0", "Ben=0:1", "Ann=9:0", "--name", "duet")
        self.assertEqual(code, 3, said)
        [body] = fake.bodies("POST", "/api/scenes")
        self.assertEqual((body["name"], body["by"], body["anchorsVersion"] if "anchorsVersion" in body else None),
                         ("duet", "agent", "v1"))
        self.assertEqual([(m["job"], m["label"], [(k["frame"], k["box"]) for k in m["marks"]]) for m in body["members"]],
                         [(JOB, "Ann", [(0, [10, 20, 50, 120]), (9, [10, 20, 50, 120])]),
                          ("b" * 32, "Ben", [(0, [100, 20, 150, 120])])])
        self.assertIn(f"point {SCENE}", said)

    def test_nothing_is_copied_for_a_box_that_is_not_there(self):
        fake = self.serve(self.ROUTES)
        _said, code = self.run_cli("declare", JOB, "Ann=0:0", "Ben=0:7")
        self.assertNotIn(code, (0, 3))
        self.assertFalse(fake.bodies("POST", f"/api/videos/{JOB}/copy"))


class Refused(Case):
    def test_the_copies_of_a_refused_scene_are_removed_with_the_mark_they_were_made_with(self):
        fake = self.serve({**Declare.ROUTES, ("POST", "/api/scenes"): (409, {"error": "a person said otherwise"}),
                             ("DELETE", f"/api/videos/{'b' * 32}/copy"): {"removed": "b" * 32}})
        _said, code = self.run_cli("declare", JOB, "Ann=0:0", "Ben=0:1")
        self.assertNotIn(code, (0, 3))
        [made] = fake.bodies("POST", f"/api/videos/{JOB}/copy")
        self.assertEqual(fake.bodies("DELETE", f"/api/videos/{'b' * 32}/copy"), [{"declare": made["declare"]}])


class Copy(nine.SavedQuestions):
    def copy(self, token="t" * 32):
        saved = self.two_shots_open()
        self.source = saved["P1", 20]["job"]
        return self.client.post(f"/api/videos/{self.source}/copy", headers=nine.HOST,
                                json={"name": "x", **({"declare": token} if token else {})}).get_json()["id"]

    def remove(self, job, token="t" * 32):
        return self.client.delete(f"/api/videos/{job}/copy", headers=nine.HOST, json={"declare": token}).status_code

    def test_only_the_declare_that_made_it_takes_it_back(self):
        made = self.copy()
        self.assertEqual((self.remove(self.source), self.remove(made, "u" * 32)), (409, 409))
        self.assertIn('"declare"', (Path(webapp.JOBS) / made / "meta.json").read_text(), "kept over a restart")
        self.assertEqual(self.remove(made), 200)
        self.assertFalse((Path(webapp.JOBS) / made).exists())

    def test_a_copy_anybody_has_written_to_stays(self):
        for path, body in (("track", {"mode": "subject"}), ("camera", {"mode": "nonsense"}), ("clean", {})):
            with self.subTest(path):
                self.setUp()
                made = self.copy()
                self.client.post(f"/api/videos/{made}/{path}", headers=nine.HOST, json=body)
                self.assertEqual(self.remove(made), 409)
        self.setUp()
        self.assertEqual(self.remove(self.copy(token=None), None), 409, "a copy of the web page is nobody's to take")


for _name in dir(nine.SavedQuestions):
    if _name.startswith("test_"):
        setattr(Copy, _name, None)


class Queued(unittest.TestCase):
    def follows(self, found):
        follows = {"seen": {"/x": found}, "at": 0}
        rig_route_state.moved(follows, "/x", "GET", found)

    def test_a_job_that_waits_its_turn_is_not_standing_still(self):
        for found in ({"status": "running", "queuePlace": 2}, {"status": "running", "detail": "queued"},
                      {"status": "running", "note": "Card busy"}, {"job": {"state": "running", "queued": True}},
                      {"builds": [{"pending": True, "people": [{"state": "running", "place": 1}]}]}):
            self.follows(found)
        with self.assertRaises(rig_route_state.Unfinished):
            self.follows({"status": "running", "progress": .4})


class Dead(unittest.TestCase):
    def test_a_pick_that_is_not_run_again_ends_the_route_as_failed(self):
        pick = {"job": JOB, "label": "Ann", "frame": 3, "start": 0, "end": 9, "error": "boom", "by": "agent",
                "stop": "failed twice"}
        state = {"build": None, "failed": [], "camera": {"status": "complete", "shots": []}, "scene": SCENE,
                 "job": JOB, "cast": {"status": "ready", "open": 0, "failedPicks": [pick]}, "holes": [],
                 "quality": {"verdict": "PASS", "mine": 0, "person": 0, "blocked": False, "job": None}}
        self.assertEqual((rig_route_state.exit_code(state), rig_route_state.persons_count(state),
                          rig_route_state.open_items(state)), (rig_route_state.FAILED, 0, []))
        self.assertIn("failed twice", "\n".join(rig_route_state.dead_lines(state)))


class Mcp(Case):
    """An agent on the MCP server has the same ways as one on the command line."""

    def tool(self, called, **arguments):
        found = rig_mcp.handle({"method": "tools/call", "params": {"name": called, "arguments": arguments}})
        first = found["content"][0]["text"]
        return first if found["isError"] else json.loads(first)

    def clock(self, step):
        now = [1000.]

        def tick():
            now[0] += step
            return now[0]
        patch = mock.patch.object(rig_mcp.time, "monotonic", tick)
        patch.start()
        self.addCleanup(patch.stop)

    def waiting(self, moving):
        running = lambda n: {"status": "running", "stages": [  # noqa: E731
            {"status": "running", "label": "Read joints", "progress": n / 100}]}
        views = [running(n if moving else 0) for n in range(30)]
        report = {"frames": 48, "visible_ratio": 1, "reasons": {}, "anchors": []}
        return self.serve({("GET", f"/api/videos/{JOB}"): [*views, {"status": "complete"}] if moving else views[:1],
                           ("GET", f"/api/videos/{JOB}/report"): report})

    def test_a_wait_without_seconds_lasts_as_long_as_the_work_moves(self):
        self.clock(100)
        self.waiting(True)
        self.assertEqual(self.tool("rig_wait", job=JOB)["status"], "complete")

    def test_a_wait_without_seconds_says_when_nothing_moves(self):
        self.clock(100)
        self.waiting(False)
        said = self.tool("rig_wait", job=JOB)
        self.assertEqual(said["state"], "running")
        self.assertIn("nchanged", said["note"].lower())

    def test_stated_seconds_stay_a_limit(self):
        self.clock(100)
        self.waiting(True)
        self.assertEqual(self.tool("rig_wait", job=JOB, seconds=540)["next"], "rig_wait")

    def test_who_is_who_takes_unsure_with_its_reason_and_lists_it(self):
        url = f"/api/scenes/{SCENE}/cast"
        unsure = [{"id": "q", "label": "Ann", "job": JOB, "start": 30, "end": 60, "seen": 3, "reason": REASON}]
        fake = self.serve({("POST", url): {"recorded": "unsure"},
                             ("GET", url): {"status": "ready", "questions": [], "unsure": unsure}})
        self.tool("rig_answer", scene=SCENE, answers={"q": {"unsure": REASON}})
        self.assertEqual(fake.bodies("POST", url), [{"id": "q", "answer": "unsure", "reason": REASON, "by": "agent"}])
        self.assertEqual(self.tool("rig_queue", scene=SCENE)["unsure"], unsure)

    def test_declare_names_members_without_tracking(self):
        fake = self.serve(Declare.ROUTES)
        said = self.tool("rig_declare", job=JOB, name="duet",
                         people=[{"name": "Ann", "frame": 0, "box": 0}, {"name": "Ben", "frame": 0, "box": 1}])
        self.assertEqual((said["scene"], said["next"]), (SCENE, "rig_point"))
        [body] = fake.bodies("POST", "/api/scenes")
        self.assertEqual(([m["job"] for m in body["members"]], body["by"]), ([JOB, "b" * 32], "agent"))

    def test_from_the_command_line_the_reason_is_sent(self):
        url = f"/api/scenes/{SCENE}/cast"
        fake = self.serve({**routes(), ("POST", url): {"recorded": "unsure"}})
        self.run_cli("cast-answer", SCENE, "q", "unsure", "--reason", REASON)
        self.assertEqual(fake.bodies("POST", url), [{"id": "q", "answer": "unsure", "reason": REASON, "by": "agent"}])


class Told(Case):
    def test_the_route_ends_with_it_at_the_persons_turn(self):
        cast = {"status": "ready", "questions": [], "unsure": [
            {"id": "q", "label": "Ann", "job": JOB, "start": 30, "end": 60, "seen": 3, "reason": REASON}]}
        self.serve({**routes(), ("GET", f"/api/scenes/{SCENE}/cast"): cast})
        said, code = self.run_cli("scene", SCENE)
        self.assertEqual(code, 5, said)
        self.assertIn("agent is not sure who", said)
        said, code = self.run_cli("cast", SCENE)
        self.assertEqual(code, 5, said)
        self.assertIn("agent is not sure who", said)
        self.assertIn(REASON, said)


if __name__ == "__main__":
    unittest.main()

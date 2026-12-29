"""Whatever an agent does, what a person decided stays, and nothing an agent was
unsure of becomes an anchor."""

import json
import unittest
from unittest import mock

import server
from clip2rig.web import job_records, job_line, request_book, run_files, job_runs, point_api
from clip2rig.job_cache import PERSON, JobCache, trust
from clip2rig.pose import corrections, head_mark
from clip2rig.tracking import point_pictures, pointing
from tests.test_cast import HOST, LEFT, RIGHT, anchor
from tests import test_point_route as route_tests
from tests.test_point_route import LEFT_100, NOWHERE, RIGHT_100, seen

# a box nobody else uses, for what the agent is not sure of
ODD_100 = [30, 20, 45, 70]
ODD = [96, 40, 144, 140]


class Owned(route_tests.Base):
    def write_rig(self, folder, media, marks, *unused, ready=None, absent=None):
        if ready:
            ready()
        super().write_rig(folder, media, marks)

    def post(self, url, body, cuts=(0, 30, 60), method="post"):
        with mock.patch.object(job_records.review, "job_cuts", return_value=list(cuts)):
            return getattr(self.client, method)(url, headers=HOST, json=body)

    def answer(self, answers, cuts=(0, 30, 60), **more):
        with mock.patch.object(job_records.review, "job_cuts", return_value=list(cuts)):
            version = self.client.get(self.url, headers=HOST).get_json().get("version")
        first = self.post(self.url, {"version": version, "answers": answers, **more}, cuts)
        return self.looked(first, more, cuts)

    def view(self, cuts=(0, 30, 60)):
        with mock.patch.object(job_records.review, "job_cuts", return_value=list(cuts)):
            return self.client.get(self.url, headers=HOST).get_json()

    def stored(self, name="alpha"):
        return job_records.find_job(name).get("subjectAnchors") or []

    def track(self, anchors, by, name="alpha"):
        job = job_records.find_job(name)
        return self.post(f"/api/videos/{name}/track", {
            "mode": "subject", "anchors": anchors, "by": by, "anchorsVersion": request_book.version_of(job)})

    def cast(self, **body):
        return self.post(f"/api/scenes/{self.scene}/cast", {"id": "", **body})

    def record(self):
        return pointing.read(self.scenes / f"{self.scene}.cast")

    def entries(self, **wanted):
        return [e for e in self.record()["entries"] if all(e[k] == v for k, v in wanted.items())]

    def first(self):
        """Both members tracked from an agent's answers."""
        done = self.answer(self.both())
        self.assertEqual(done.status_code, 202, done.get_json())


# What a person decided. Each leaves alpha with that decision about shot 1 (frames 30-60).

def persons_anchor(test):
    test.first()
    done = test.track([*test.stored(), anchor(47, LEFT)], "user")
    test.assertEqual(done.status_code, 202, done.get_json())


def removed_anchor(test):
    persons_anchor(test)
    done = test.track([a for a in test.stored() if a["frame"] != 47], "user")
    test.assertEqual(done.status_code, 202, done.get_json())


def removed_pointed(test):
    """They take away one that was pointed at."""
    test.first()
    done = test.track([a for a in test.stored() if a["frame"] != 45], "user")
    test.assertEqual(done.status_code, 202, done.get_json())


def answer_not_run(test):
    done = test.answer({"1": test.both()["1"]}, by="user")
    test.assertEqual(done.status_code, 200, done.get_json())


def not_here(test):
    done = test.answer({"0": test.both()["0"], "1": {"P1": NOWHERE, "P2": seen(RIGHT_100, 1, 2, 3)}}, by="user")
    test.assertEqual(done.status_code, 202, done.get_json())


def not_here_said_in_the_cast(test):
    """"Not here" answered to "who is who": no pointing answer says it."""
    folder = test.scenes / f"{test.scene}.cast"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "not-here.json").write_text(json.dumps({"alpha": [[30, 60]]}))


def a_persons_build(test):
    """A build a person started, its run still in the line."""
    test.add_job("vid")
    with mock.patch.object(job_line.executor, "submit", lambda run, *a: None):
        made = test.post("/api/scene-builds", {"video": "vid", "by": "user", "people": [
            {"name": "N", "frame": 40, "point": [50, 100]}]})
    test.assertEqual(made.status_code, 202, made.get_json())


def joint_correction(test):
    test.first()
    folder = test.jobs / "alpha"
    corrections.save(folder, {"points": [{"frame": 40, "joint": "nose", "point": [1, 2]}], "history": [],
                              "legacy": False, "reading": corrections.reading_hash(folder)})


def head_size(test):
    test.first()
    head_mark.save(test.jobs / "alpha", {
        "marks": [{"id": "a", "frame": 40, "radius": 9.0, "by": "user", "everywhere": False}],
        "history": [], "requests": [], "tracked": run_files.tracked_by(job_records.find_job("alpha"))})


def open_question(test):
    done = test.answer({"0": test.both()["0"], "1": {"P1": seen(ODD_100, 1, 2, 3, sure=False),
                                                    "P2": seen(RIGHT_100, 1, 2, 3)}})
    test.assertEqual(done.status_code, 202, done.get_json())


DECISIONS = (persons_anchor, removed_anchor, removed_pointed, answer_not_run, not_here, not_here_said_in_the_cast,
             a_persons_build, joint_correction, head_size, open_question)


# Everything an agent can do.

def point_answer(test):
    test.answer({"1": test.both()["1"]}, run=True)


def re_answer(test):
    test.answer(test.both(), run=True)
    test.answer(test.both(), run=True)


def confirm(test):
    test.answer({}, confirm=[{"shot": 1, "member": "P1"}], run=True)


def undo_last(test):
    for _ in range(3):
        test.cast(answer="undo_last")


def track_add(test):
    test.track([*test.stored(), anchor(50, RIGHT)], "agent")


def track_remove(test):
    test.track([a for a in test.stored() if not 30 <= a["frame"] < 60], "agent")
    test.track([a for a in test.stored() if trust(a) < PERSON], "agent")


def cast_pick(test):
    test.cast(id="alpha", answer="at", frame=50, point=[200, 100])


def redeclare(test):
    test.post(f"/api/scenes/{test.scene}", {"by": "agent", "members": [
        {"job": "alpha", "label": "A", "marks": [{"frame": 50, "box": ODD}]},
        {"job": "beta", "label": "B"}]}, method="put")


def rename_and_remove(test):
    test.post(f"/api/scenes/{test.scene}", {"members": [{"job": "beta", "label": "C"}]}, method="put")
    test.track([*test.stored(), anchor(50, RIGHT)], "agent")


def rename_member(test):
    done = test.post(f"/api/scenes/{test.scene}", {"by": "agent", "members": [
        {"job": "alpha", "label": "Z"}, {"job": "beta", "label": "B"}]}, method="put")
    test.assertIn(done.status_code, (400, 403))


def build_cancel(test):
    for build in job_line.scene_builds.every():
        test.client.delete(f"/api/scene-builds/{build['id']}", headers=HOST, json={"by": "agent"})


def build_drop(test):
    for build in job_line.scene_builds.every():
        for person in build["people"]:
            test.client.delete(f"/api/scene-builds/{build['id']}/people/{person['job']}", headers=HOST)


def second_build(test):
    """The same person again, into the scene."""
    test.post("/api/scene-builds", {"video": "alpha", "scene": test.scene, "by": "agent", "people": [
        {"name": "A", "frame": 40, "point": [50, 100]}]})


def empty_run(test):
    test.answer({}, run=True)


def after_restart(test):
    test.memory.clear()
    test.view()
    test.answer({}, run=True)


def after_cut_change(test):
    cuts = (0, 20, 60)
    test.view(cuts)
    test.answer({}, cuts, run=True)
    test.answer(test.both(), cuts, run=True)


ROUTES = (point_answer, re_answer, confirm, undo_last, track_add, track_remove, cast_pick, redeclare,
          rename_and_remove, rename_member, build_cancel, build_drop, second_build, empty_run, after_restart,
          after_cut_change)


def persons(test):
    """All that a person has said, read from what is stored."""
    found = {}
    for name in ("alpha", "beta"):
        job, folder = job_records.find_job(name), test.jobs / name
        found[name] = {
            "anchors": [[a["frame"], a.get("box")] for a in job.get("subjectAnchors") or [] if trust(a) >= PERSON],
            "removed": job.get("personRemoved") or [],
            "points": [p for p in corrections.load(folder)["points"] if not p.get("agent")]
            if (folder / "rig.json").is_file() else [],
            "heads": [m for m in head_mark.load(folder)["marks"] if m["by"] == "user"],
        }
    scene = json.loads((test.scenes / f"{test.scene}.json").read_text())
    found["members"] = [(m["id"], m["job"], m["label"]) for m in scene["members"]]
    found["builds"] = [(b["id"], [p["job"] for p in b["people"]]) for b in job_line.scene_builds.every()
                       if b.get("by") == "user"]
    found["answers"] = sorted((e["job"], e["span"], e["rows"]) for e in test.record()["entries"] if e["by"] == "user")
    absent = test.scenes / f"{test.scene}.cast" / "not-here.json"
    said = json.loads(absent.read_text()) if absent.is_file() else {}
    found["absent"] = sorted((job, one) for job, many in said.items() for one in many if len(one) == 2)
    found["open"] = sorted({e["job"] for e in test.entries(state="open")})
    return found


def forget_runs():
    job_line.scene_builds.tickets.clear()
    job_line.queued_runs.clear()


class TableTest(unittest.TestCase):
    def test_what_a_person_decided_is_the_same_after_anything_an_agent_does(self):
        for decision in DECISIONS:
            for route in ROUTES:
                with self.subTest(decision=decision.__name__, route=route.__name__):
                    test = Owned()
                    test.setUp()
                    try:
                        self.check(test, decision, route)
                    finally:
                        test.doCleanups()
                        forget_runs()

    def check(self, test, decision, route):
        decision(test)
        before = persons(test)
        route(test)
        after = persons(test)
        if decision is answer_not_run:       # running it is what it waits for: as the person's
            for name in ("alpha", "beta"):
                added = [a for a in after[name]["anchors"] if a not in before[name]["anchors"]]
                self.assertTrue(all(30 <= frame < 60 for frame, _ in added), added)
                self.assertTrue(all(a in after[name]["anchors"] for a in before[name]["anchors"]))
                after[name]["anchors"] = before[name]["anchors"]
        self.assertEqual(after, before)
        if decision is open_question:
            self.assertNotIn(ODD, [a.get("box") for a in test.stored()])
        if decision is removed_pointed and route is not track_add:
            self.assertNotIn(45, [a["frame"] for a in test.stored()])
        if decision in (not_here, not_here_said_in_the_cast):
            self.assertEqual([a for a in test.stored() if 30 <= a["frame"] < 60], [])


class ReportedTest(Owned):
    def test_a_persons_answer_an_agent_runs_keeps_a_persons_trust(self):
        answer_not_run(self)
        self.answer({"0": self.both()["0"]})
        marks = {a["frame"]: trust(a) for a in self.stored() if a["frame"] >= 30}
        self.assertTrue(marks)
        self.assertEqual(set(marks.values()), {PERSON})

    def test_an_answer_is_applied_once(self):
        self.answer(self.both(), by="user")
        kept = [a for a in self.stored() if a["frame"] != 45]
        self.assertEqual(self.track(kept, "user").status_code, 202)
        self.answer({}, run=True)
        self.assertNotIn(45, [a["frame"] for a in self.stored()])

    def test_an_unsure_answer_is_not_applied_when_the_persons_anchor_goes(self):
        persons_anchor(self)
        self.answer({"1": {"P1": seen(ODD_100, 1, 2, 3, sure=False), "P2": seen(RIGHT_100, 1)}}, run=True)
        self.track([a for a in self.stored() if a["frame"] != 47], "user")
        self.answer({}, run=True)
        self.assertNotIn(ODD, [a.get("box") for a in self.stored()])

    def test_a_cut_change_keeps_the_question_and_the_answer_not_yet_run(self):
        open_question(self)
        found = self.view((0, 20, 60))
        self.assertEqual([(q["member"], q["shot"], q["why"]) for q in found["questions"]], [("P1", 1, "unsure")])
        self.assertEqual(self.track([*self.stored(), anchor(45, LEFT)], "agent").status_code, 409)

    def test_an_answer_whose_shot_is_gone_becomes_a_question(self):
        answer_not_run(self)
        found = self.view((0, 50, 60))
        self.assertEqual(sorted({q["why"] for q in found["questions"]}), ["cut_changed"])
        self.answer({}, (0, 50, 60), run=True)
        self.assertEqual([a for a in self.stored() if a["frame"] >= 30], [])

    def test_an_agent_does_not_add_a_person_who_is_said_not_to_be_there(self):
        not_here_said_in_the_cast(self)
        done = self.answer({"1": self.both()["1"]}, run=True).get_json()
        self.assertEqual([a for a in self.stored() if a["frame"] >= 30], [])
        self.assertEqual(done["questions"], [])

    def test_sure_and_screen_are_true_or_false(self):
        for key in ("sure", "screen"):
            done = self.answer({"0": {"P1": seen(LEFT_100, 1, **{key: "false"}), "P2": NOWHERE}})
            self.assertEqual(done.status_code, 400, key)

    def test_an_agent_declares_no_mark_in_a_shot_with_a_question(self):
        self.answer({"1": {"P1": seen(ODD_100, 1, sure=False), "P2": seen(RIGHT_100, 1)}})
        done = self.post(f"/api/scenes/{self.scene}", {"members": [
            {"job": "alpha", "marks": [{"frame": 35, "box": ODD}]}, {"job": "beta"}]}, method="put")
        self.assertEqual(done.status_code, 409)
        self.assertNotIn(35, [a["frame"] for a in self.stored()])

    def test_an_agent_run_leaves_a_persons_corrections_and_a_persons_run_says_so(self):
        joint_correction(self)
        refused = self.track([*self.stored(), anchor(50, LEFT)], "agent")
        self.assertEqual(refused.status_code, 409)
        done = self.answer({"1": {"P1": seen(ODD_100, 1, 2, 3), "P2": seen(RIGHT_100, 1)}}, by="user", run=True)
        self.assertEqual(done.get_json()["correctionsWillSetAside"], {"P1": 1})

    def test_a_follow_left_unchecked_is_shown_and_caught_up(self):
        with mock.patch.object(point_api, "follow_scene"):         # as after a restart
            self.first()
        self.assertTrue(self.record()["follow"])
        self.assertFalse(self.view()["followUnchecked"])
        self.assertFalse(self.record()["follow"])

    def test_a_follow_waiting_for_a_member_stays_open(self):
        with mock.patch.object(point_api, "follow_scene"):
            self.first()
        job_records.find_job("beta")["status"] = "ready"
        self.assertTrue(self.view()["followUnchecked"])

    def test_a_follow_run_that_fails_is_not_tried_for_ever(self):
        def on_one_body(folder, media, marks, *unused, ready=None, absent=None):
            self.write_rig(folder, media, marks)
            box = LEFT if folder.name == "alpha" else RIGHT
            JobCache(folder / "preview.mp4").save_track(marks, {t: box if t < 30 else LEFT for t in range(60)})

        starts = []

        def every_later_run_fails(*args, **kwargs):
            starts.append(1)
            if len(starts) > 2:         # the two first runs; every follow run fails
                raise ValueError("refused")
            return self.follow(*args, **kwargs)

        with mock.patch.object(job_runs, "export_rig", on_one_body), \
                mock.patch.object(job_runs, "subject_pose", every_later_run_fails):
            self.answer(self.both())
            self.view()
        # two answers, then each member's one try (and one more where a test runs them inside one another)
        self.assertGreater(len(starts), 2)
        self.assertLess(len(starts), 6)
        tried = len(starts)
        self.view()
        self.assertEqual(len(starts), tried)
        self.assertTrue(self.record()["follow"])

    def test_stored_and_not_run_is_said(self):
        answer_not_run(self)
        self.assertEqual(self.view()["unrun"], ["P1", "P2"])

    def test_confirm_with_a_shot_that_is_no_number(self):
        open_question(self)
        done = self.answer({}, by="user", confirm=[{"shot": [1], "member": "P1"}])
        self.assertEqual(done.status_code, 400)

    def test_of_three_on_one_body_the_persons_member_is_named(self):
        members = [({"id": f"P{n}"}, {"id": name, "media": {}, "subjectAnchors": []})
                   for n, name in enumerate(("a", "b", "c"), 1)]
        record = {**pointing.empty(), "cuts": [0, 30], "version": ""}
        frames = point_pictures.shot_frames(0, 30)
        answer = {"seen": [[1, *LEFT_100, True]], "sure": True, "screen": False}
        pointing.take(record, {"0": {"c": {**answer, "by": "user"}}}, members)
        pointing.take(record, {"0": {"a": {**answer, "by": "agent"}, "b": {**answer, "by": "agent"}}}, members)
        pointing.release(record, 0, members, {"by": "agent"})       # looked at and called right
        self.assertEqual({e["job"]: e.get("with") for e in record["entries"] if e["state"] == "open"},
                         {"a": "c", "b": "c"})
        self.assertTrue(frames)

    def test_old_pictures_go_and_a_big_body_without_a_length_is_refused(self):
        self.view()
        self.view((0, 20, 60))
        self.assertEqual(len(list((self.scenes / f"{self.scene}.cast" / "point").iterdir())), 1)
        import io
        done = self.client.post(self.url, headers={**HOST, "Transfer-Encoding": "chunked"},
                                input_stream=io.BytesIO(b"x" * (1024 * 1024 + 9)), content_type="application/json",
                                environ_overrides={"wsgi.input_terminated": True})
        self.assertEqual(done.status_code, 413)


if __name__ == "__main__":
    unittest.main()

"""An agent does not rename or take out a person of a scene that a person had a say in."""

import json
import unittest
from unittest import mock

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_files, check_runs, job_runs,
)
from clip2rig import cast_history
from clip2rig.pose import corrections, head_mark
from tests import test_cast
from tests.test_interchange_api import HOST, MEDIA
from tests.test_scene_build import Fixture
from tests.test_cast import LEFT, RIGHT, anchor

SCENE = "e" * 32
ONE, TWO = "one", "two"


def marks(who):
    anchor = {"frame": 0, "points": [[10, 10]]}
    return [{**anchor, "auto": True}] if who == "auto" else [anchor if who is None else {**anchor, "confirmed": who}]


class Guard(Fixture):
    def setUp(self):
        super().setUp()
        for name in (ONE, TWO):
            job_records.jobs[name] = {"id": name, "name": name, "status": "complete", "media": MEDIA,
                                 "subjectAnchors": marks("agent")}
            (webapp.JOBS / name).mkdir(parents=True, exist_ok=True)
        self.scene()

    def scene(self, **named):
        webapp.SCENES.mkdir(parents=True, exist_ok=True)
        (webapp.SCENES / f"{SCENE}.json").write_text(json.dumps({"id": SCENE, "name": "n", "members": [
            {"id": f"P{n}", "job": job, "label": job, **({"namedBy": named[job]} if job in named else {})}
            for n, job in enumerate((ONE, TWO), 1)]}))

    def stored(self):
        return json.loads((webapp.SCENES / f"{SCENE}.json").read_text())["members"]

    def put(self, members, by="agent", **headers):
        return self.client.put(f"/api/scenes/{SCENE}", headers={**HOST, **headers}, json={
            "members": [{"job": job, "label": label} for job, label in members], **({"by": by} if by else {})})

    def changes(self, by="agent"):
        """Status of renaming the second person, then of taking them out."""
        found = []
        for members in ([(ONE, ONE), (TWO, "new")], [(ONE, ONE)]):
            before = (webapp.SCENES / f"{SCENE}.json").read_text()
            found.append(self.put(members, by).status_code)
            (webapp.SCENES / f"{SCENE}.json").write_text(before)
        return found

    def test_what_an_agent_made_it_may_change(self):
        for named in ({}, {TWO: "agent"}):
            self.scene(**named)
            self.assertEqual(self.changes(), [200, 200], named)
        self.assertEqual(self.changes(by=None), [200, 200])      # a script that says nothing is an agent

    def test_a_name_a_person_gave_stays(self):
        self.scene(**{TWO: "user"})
        self.assertEqual(self.changes(), [403, 403])
        self.assertEqual(self.changes(by="user"), [200, 200])

    def test_a_persons_mark_stays(self):
        for who in (None, "user"):
            job_records.jobs[TWO]["subjectAnchors"] = marks(who)
            self.assertEqual(self.changes(), [403, 403], who)

    def test_unknown_with_only_automatic_marks_stays(self):
        job_records.jobs[TWO]["subjectAnchors"] = marks("auto")
        self.assertEqual(self.changes(), [403, 403])
        self.scene(**{TWO: "agent"})
        self.assertEqual(self.changes(), [200, 200])

    def test_a_correction_stays(self):
        (webapp.JOBS / TWO / "corrections.json").write_text(json.dumps(
            {"points": [{"frame": 0, "joint": "neck", "point": [1, 2]}], "history": [], "legacy": False}))
        self.assertEqual(self.changes(), [403, 403])

    def test_a_head_size_of_a_person_stays(self):
        for by, expected in (("agent", 200), ("user", 403)):
            head_mark.save(webapp.JOBS / TWO, head_mark.put(head_mark.load(webapp.JOBS / "none"), 0, 9., by))
            self.assertEqual(self.changes(), [expected, expected], by)

    def test_a_cast_answer_of_a_person_stays(self):
        deck = webapp.SCENES / f"{SCENE}.cast"
        for by, expected in (("agent", 200), ("user", 403)):
            cast_history.write(deck, [{"kind": "pick", "job": TWO, "label": TWO, "start": 0, "end": 5, "by": by}])
            self.assertEqual(self.changes(), [expected, expected], by)
        cast_history.write(deck, [])
        for said, expected in (([[0, 5, "agent"]], 200), ([[0, 5]], 403)):
            (deck / "not-here.json").write_text(json.dumps({TWO: said}))
            self.assertEqual(self.changes(), [expected, expected], said)

    def test_what_a_person_said_stays_said_after_it_is_set_aside(self):
        job_records.jobs[TWO]["removedAnchors"] = marks(None)
        self.assertEqual(self.changes(), [403, 403])
        job_records.jobs[TWO]["removedAnchors"] = marks("agent")
        self.assertEqual(self.changes(), [200, 200])

    def test_corrections_set_aside_or_undone_still_count(self):
        folder = webapp.JOBS / TWO
        point = {"frame": 0, "joint": "neck", "point": [1, 2]}
        made = corrections.replace(corrections.load(folder), [point])
        for store in (corrections.replace(made, []), corrections.undo(made)):
            corrections.save(folder, store)
            self.assertEqual(self.changes(), [403, 403])

    def test_a_head_size_of_a_person_dropped_by_a_new_run_still_counts(self):
        folder = webapp.JOBS / TWO
        store = head_mark.bound(head_mark.put(head_mark.load(folder), 0, 9., "user"), "before")
        head_mark.save(folder, head_mark.forget(store, "after"))
        self.assertEqual(self.changes(), [403, 403])
        again = head_mark.forget(head_mark.bound(head_mark.put(head_mark.load(folder), 0, 9., "agent"), "after"), "next")
        head_mark.save(folder, again)
        self.assertEqual(self.changes(), [403, 403])

    def test_the_answers_about_a_removed_person_return_with_the_same_job(self):
        deck = webapp.SCENES / f"{SCENE}.cast"
        deck.mkdir(parents=True, exist_ok=True)
        (deck / "not-here.json").write_text(json.dumps({TWO: [[0, 5]]}))
        self.assertEqual(self.put([(ONE, ONE)], "user").status_code, 200)
        self.assertNotIn(TWO, job_views.said_absent())
        self.assertEqual(self.put([(ONE, ONE), (TWO, TWO)]).status_code, 200)
        self.assertEqual(job_views.said_absent()[TWO], {"notHere": [[0, 5]]})
        self.assertEqual(self.put([(ONE, ONE)]).status_code, 403)

    def test_who_named_is_recorded(self):
        self.assertEqual(self.put([(ONE, ONE), (TWO, "Ann")], "user").status_code, 200)
        self.assertEqual([m.get("namedBy") for m in self.stored()], [None, "user"])
        self.assertEqual(self.put([(ONE, "Ben"), (TWO, "Ann")]).status_code, 200)
        self.assertEqual([m.get("namedBy") for m in self.stored()], ["agent", "user"])
        for body, expected in (({"by": "user"}, ["user"]), ({}, [None])):
            made = self.client.post("/api/scenes", headers=HOST,
                                    json={"name": "x", "members": [{"job": ONE, "label": "a"}], **body}).get_json()
            self.assertEqual([m.get("namedBy") for m in made["members"]], expected)

    def test_a_build_records_who_named(self):
        made = self.start(1).get_json()
        self.drain()
        scene = self.build(made["id"])["scene"]
        found = json.loads((webapp.SCENES / f"{scene}.json").read_text())["members"]
        self.assertEqual([m.get("namedBy") for m in found], [made["by"]])

    def test_an_agent_does_not_drop_or_cancel_what_a_person_is_building(self):
        made = self.start(1, 2).get_json()          # by a person, nothing has run yet
        url = f"/api/scene-builds/{made['id']}"
        second = f"{url}/people/{made['people'][1]['job']}"
        for body in (None, {"by": "agent"}):
            for path in (second, url):
                self.assertEqual(self.client.delete(path, headers=HOST, json=body).status_code, 403, (path, body))
        old = self.client.delete(url, headers={**HOST, "Origin": "http://127.0.0.1"})
        self.assertEqual(old.status_code, 409)
        self.assertEqual(self.client.delete(url, headers=HOST, json={"by": "nobody"}).status_code, 400)
        self.assertEqual(self.client.delete(second, headers=HOST, json={"by": "user"}).status_code, 200)
        self.assertEqual(self.client.delete(url, headers=HOST, json={"by": "user"}).status_code, 200)

    def test_an_agent_cancels_its_own_build(self):
        made = self.start(1, by="agent").get_json()
        self.assertEqual(self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST).status_code, 200)

    def test_an_old_web_page_is_told_to_reload(self):
        self.assertEqual(self.put([(ONE, ONE)], None, Origin="http://127.0.0.1").status_code, 409)


class Retracked(test_cast.Base):
    """An agent tracks a person again, with the real run and stub models."""

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                      mock.patch.object(job_records, "jobs", self.memory), mock.patch.object(job_line, "cast_scans", {}),
                      mock.patch.object(job_line.executor, "submit", lambda run, *a: run(*a)),
                      *(mock.patch.object(module, name, return_value=None) for module, name in
                        ((job_runs, "export_rig"), (run_files, "warm_motion"), (check_runs, "check_outputs"), (anchor_rules, "set_aside"))),
                      mock.patch.object(job_runs, "subject_pose", return_value=([], None, [], [], None, None))):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()

    def track(self, mode="subject", **body):
        version = request_book.anchors_version(self.memory["alpha"]["subjectAnchors"])
        return self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": mode, "by": "agent", "anchorsVersion": version, **body})

    def removal(self):
        return self.client.put(f"/api/scenes/{test_cast.SCENE}", headers=HOST,
                               json={"members": [{"job": "beta", "label": "B"}], "by": "agent"}).status_code

    def test_a_run_notes_for_good_that_a_person_marked_the_job(self):
        self.add_job("alpha", [anchor(0, LEFT)])
        self.assertEqual(self.track(anchors=[anchor(0, LEFT), anchor(40, RIGHT)]).status_code, 202)
        self.assertTrue(self.memory["alpha"]["personMarked"])
        self.memory["alpha"].update(subjectAnchors=[{**anchor(0, LEFT), "confirmed": "agent"}], removedAnchors=[])
        self.assertEqual(self.removal(), 403)

    def test_no_run_of_an_agent_frees_a_person_marked_by_hand(self):
        for body in ({"anchors": [anchor(40, RIGHT)]}, {"mode": "human", "anchors": []}):
            with self.subTest(body=body):
                self.add_job("alpha", [anchor(0, LEFT)])
                self.track(**body)          # refused, or the mark is set aside: either way it still counts
                self.assertEqual(self.removal(), 403)


if __name__ == "__main__":
    unittest.main()

"""A person's pointed answer is "applied" only when what it says is stored where it binds: anchors for a box,
not-here.json for "not here" and "only on a screen". Every kind of word, against every way a run can start."""

import json
import unittest
from unittest import mock

import server
from clip2rig.web import webapp, job_records, job_line
from clip2rig.tracking import pending, pointing
from tests import test_point_owner as owner
from tests.test_cast import HOST, LEFT, RIGHT, anchor
from tests.test_point_route import LEFT_100, NOWHERE, RIGHT_100, seen

ODD_100 = [30, 20, 45, 70]
KINDS = {      # what a person says of P1 on frames 30-60
    "box": seen(ODD_100, 1, 2, 3),
    "partial": {"seen": [[n, *ODD_100, False] for n in (1, 2, 3)], "sure": True},
    "not here": NOWHERE,
    "screen": {**seen(ODD_100, 1, 2, 3), "screen": True},
    "unsure": {**seen(ODD_100, 1, 2, 3), "sure": False},
}
NO_ANCHORS = ("not here", "screen", "partial")


class Bound(owner.Owned):
    def said(self, kind, tracked):
        if tracked:
            self.first()
        done = self.answer({"1": {"P1": KINDS[kind], "P2": seen(RIGHT_100, 1, 2, 3)}}, by="user", run=False)
        self.assertEqual(done.status_code, 200, done.get_json())
        self.assertEqual(self.held(), [(30, 60)])

    def held(self):
        return pending.spans(webapp.SCENES, webapp.JOBS, job_records.find_job("alpha"))

    def entries_of_alpha(self):
        return [e for e in self.record()["entries"] if e["job"] == "alpha" and e["by"] == "user"]

    def assert_bound_or_waiting(self):
        """"applied" is stored where it binds; else it still blocks its shot. Nothing an agent does ends it."""
        job = job_records.find_job("alpha")
        absent = [tuple(s[:2]) for s in json.loads(self.not_here().read_text()).get("alpha", [])
                  if len(s) == 2] if self.not_here().is_file() else []
        entries = self.entries_of_alpha()
        self.assertTrue(entries)
        for entry in entries:
            start, end = entry["span"]
            self.assertIn(entry["state"], ("pending", "applied"), entry)
            if entry["state"] == "pending":
                self.assertIn((start, end), self.held())
            elif pointing._written(entry, job["media"]):
                have = [a["box"] for a in self.stored() if start <= a["frame"] < end and a.get("box")]
                self.assertTrue(all(a["box"] in have for a in pointing._written(entry, job["media"])), entry)
            else:
                self.assertTrue(any(a <= start and end <= b for a, b in absent), (entry, absent))

    def not_here(self):
        return self.scenes / f"{self.scene}.cast" / "not-here.json"

    def mark_refused(self):
        done = self.track([*self.stored(), anchor(47, LEFT)], "agent")
        self.assertEqual(done.status_code, 409, done.get_json())

    def run_on(self, answers, cuts=(0, 30, 60), **more):
        with self.cuts(cuts):
            version = self.client.get(self.url, headers=HOST).get_json()["version"]
        return self.post(self.url, {"version": version, "answers": answers, **more}, cuts)

    def cuts(self, cuts):
        return mock.patch.object(job_records.review, "job_cuts", return_value=list(cuts))


# every way a run can start: (test, by)

def direct_track(test, by):
    test.track([*test.stored(), anchor(12, LEFT)], by)


def removing_track(test, by):
    test.track([a for a in test.stored() if not 30 <= a["frame"] < 60], by)


def cast_at(test, by):
    test.cast(id="alpha", answer="at", frame=12, point=[50, 100], by=by)


def build(test, by):
    with mock.patch.object(job_line.scene_builds.host, "made"):       # the scene's camera and checks: not asked here
        test.post("/api/scene-builds", {"video": "alpha", "by": by,
                                         "people": [{"name": "A", "frame": 12, "point": [50, 100]}]})


def point_run(test, by):
    test.run_on({}, by=by, run=True)


def after_a_cut(test, by):
    test.run_on({"0": {"changes_at": 10, "saw": "x"}}, by=by, run=False)
    seen_ = {"P1": NOWHERE, "P2": seen(RIGHT_100, 1)}
    test.run_on({"0": seen_, "1": seen_}, (0, 10, 30, 60), by="user", run=True)


WAYS = (direct_track, removing_track, cast_at, build, point_run, after_a_cut)


class EveryKindEveryWayTest(Bound):
    def test_applied_only_where_it_binds(self):
        for kind in KINDS:
            for way in WAYS:
                for by in ("agent", "user"):
                    for tracked in (False, True):
                        if by == "user" and way is removing_track:
                            continue        # their own later word of the shot: ends it, as it should
                        # a job never tracked differs only for the words that write no anchor
                        if not tracked and (kind not in NO_ANCHORS or way in (point_run, after_a_cut)):
                            continue
                        with self.subTest(f"{kind} / {way.__name__} by {by} / tracked before: {tracked}"):
                            self.doCleanups()
                            self.setUp()
                            self.said(kind, tracked)
                            way(self, by)
                            self.assert_bound_or_waiting()
                            if kind in NO_ANCHORS:
                                self.mark_refused()

    def test_point_run_stores_every_kind_where_it_binds(self):
        for kind in KINDS:
            for by in ("agent", "user"):
                with self.subTest(f"{kind} by {by}"):
                    self.doCleanups()
                    self.setUp()
                    self.said(kind, True)
                    point_run(self, by)
                    self.assertEqual({e["state"] for e in self.entries_of_alpha()}, {"applied"})
                    self.assert_bound_or_waiting()


class AnswerThatWritesNoAnchorTest(Bound):
    """The three ways it was lost."""

    def waiting(self):
        self.assertEqual([e["state"] for e in self.entries_of_alpha()], ["pending"])
        self.assertEqual(self.held(), [(30, 60)])
        self.mark_refused()

    def test_an_agents_run_about_another_shot(self):
        self.said("not here", False)
        self.mark_refused()
        done = self.track([*self.stored(), anchor(12, LEFT)], "agent")
        self.assertEqual(done.status_code, 202, done.get_json().get("error"))
        self.waiting()

    def test_an_agents_run_that_removes_its_own_anchors_there(self):
        self.said("not here", True)
        done = self.track([a for a in self.stored() if not 30 <= a["frame"] < 60], "agent")
        self.assertEqual(done.status_code, 409, done.get_json())
        self.waiting()

    def test_their_own_later_mark_in_another_shot(self):
        self.said("not here", False)
        self.assertEqual(self.track([*self.stored(), anchor(12, LEFT)], "user").status_code, 202)
        self.waiting()
        done = self.cast(id="alpha", answer="at", frame=50, point=[50, 100], by="agent")
        self.assertEqual(done.status_code, 409, done.get_json())

"""An anchor the app chose itself stays marked as such through every re-run."""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_files, motion_docs, check_runs,
    job_runs, corrections_api, frames_api,
)
from clip2rig import agent_queue
from clip2rig.job_cache import AGENT, JobCache
from clip2rig.tracking import ownership
from tools import rigctl, rigctl_server

HOST = {"Host": "127.0.0.1"}
MEDIA = {"width": 320, "height": 200, "fps": 10., "frameCount": 60}
USER = {"frame": 0, "points": [[50., 100.]]}
MAIN = {"frame": 20, "points": [[60.25, 90.5]], "box": [20., 20., 100.5, 161.], "auto": True, "main": True}
FOUND = {"frame": 40, "points": [[230., 100.]], "box": [200., 20., 260., 180.], "auto": True, "match": .21}
ADDED = {"frame": 50, "points": [[70., 80.]]}


SHOWN, OTHER = '{"frames": [{"joints": {}}]}', '{"frames": [{"joints": {}, "available": false}]}'


def sent(anchor):
    """What a client sends back: no provenance."""
    return {key: anchor[key] for key in ("frame", "points", "box") if key in anchor}


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name) / "alpha"
        folder.mkdir()
        self.job = {"id": "alpha", "name": "alpha", "status": "complete", "media": MEDIA, "method": "RTMPose-m",
                    "subjectAnchors": [dict(USER), dict(MAIN), dict(FOUND)]}
        for target, name, value in (
                (webapp, "JOBS", Path(temp.name)), (webapp, "SCENES", Path(temp.name) / "scenes"),
                (job_records, "jobs", {"alpha": self.job}),
                (job_runs, "export_rig", mock.Mock()), (run_files, "warm_motion", mock.Mock()),
                (check_runs, "check_outputs", mock.Mock()),
                (job_runs, "subject_pose", mock.Mock(return_value=([], None, [], [], None, None))),
                (job_line.executor, "submit", lambda run, *args: run(*args))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()

    def anchors(self):
        self.assertEqual((self.job["status"], self.job.get("error")), ("complete", None))
        return {a["frame"]: a for a in self.job["subjectAnchors"]}

    def assert_kept(self):
        found = self.anchors()
        self.assertEqual((found[20], found[40]), (MAIN, FOUND))
        self.assertNotIn("auto", found[0])

    def track(self, anchors, mode="subject"):
        """A run by a client that has just read the job, as the web and rigctl do."""
        read = request_book.anchors_version(self.job.get("subjectAnchors") or [])
        return self.client.post("/api/videos/alpha/track", headers=HOST,
                                json={"mode": mode, "anchors": anchors, "anchorsVersion": read, "by": "user"})


class ReRunTest(Base):
    def test_a_manual_anchor_leaves_the_automatic_ones_automatic(self):
        self.assertEqual(self.track([sent(USER), sent(MAIN), sent(FOUND), ADDED]).status_code, 202)
        self.assert_kept()
        self.assertNotIn("auto", self.anchors()[50])

    def test_an_agent_answer_leaves_the_automatic_ones_automatic(self):
        queue = {"visible_ratio": 1., "tasks": [], "checks": []}
        with mock.patch.object(job_runs.agent_queue, "cached", return_value=queue), \
                mock.patch.object(job_runs.agent_queue, "resolve", return_value=([dict(ADDED)], [], [])), \
                mock.patch.object(job_runs.agent_queue, "record"):
            answer = self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": {}})
        self.assertEqual(answer.status_code, 202)
        self.assert_kept()

    def test_a_correction_run_does_not_touch_the_anchors(self):
        data = {"frames": [], "method": "RTMPose-m"}
        with mock.patch.object(corrections_api, "correctable", return_value=(self.job, job_records.location(self.job), None)), \
                mock.patch.object(job_runs.worklist, "drawings", return_value={"drawings": []}), \
                mock.patch.object(job_views.corrections, "load", return_value={"points": [], "legacy": False}), \
                mock.patch.object(job_views.corrections, "version", return_value="v"), \
                mock.patch.object(job_views.corrections, "undo", return_value={"points": [], "legacy": False}), \
                mock.patch.object(job_views.corrections, "place"), mock.patch.object(job_views.corrections, "save"), \
                mock.patch.object(job_records.review, "read_json", return_value=data), \
                mock.patch.object(job_runs, "apply_hints", return_value=0), mock.patch.object(corrections_api, "apply_hints", return_value=0):
            answer = self.client.post("/api/videos/alpha/corrections", headers=HOST,
                                      json={"version": "v", "undo": True})
        self.assertEqual(answer.status_code, 202)
        self.assert_kept()

    def test_a_mark_moved_in_the_same_frame_is_the_users(self):
        moved = {"frame": 40, "points": [[228., 100.]], "box": FOUND["box"]}
        self.assertEqual(self.track([sent(USER), sent(MAIN), moved]).status_code, 202)
        self.assertEqual(self.anchors()[40], moved)

    def test_the_same_point_with_another_box_is_the_users(self):
        redrawn = {"frame": 40, "points": FOUND["points"], "box": [190., 20., 270., 180.]}
        self.assertEqual(self.track([sent(USER), sent(MAIN), redrawn]).status_code, 202)
        self.assertNotIn("auto", self.anchors()[40])


class ReplacedMovieTest(Base):
    """The character movie of a rig that a run is about to replace."""

    def rerun(self, overruled, rig):
        folder = job_records.location(self.job)
        (folder / "rig.json").write_text(SHOWN)
        (folder / job_records.PUPPET_FILE).write_bytes(b"movie")
        self.job["subjectAnchors"] = [dict(USER), {**FOUND, **({"overruled": "P2"} if overruled else {})}]

        def export(folder, *_args, ready=None, **_kwargs):
            (folder / "rig.build").write_text(rig)
            ready()
            (folder / "rig.build").replace(folder / "rig.json")

        with mock.patch.object(job_runs, "export_rig", side_effect=export), mock.patch.object(job_runs, "mark_overruled"):
            self.assertEqual(self.track([sent(USER), ADDED]).status_code, 202)
        self.anchors()
        return (folder / job_records.PUPPET_FILE).is_file(), len(list(folder.glob(f"replaced/*/{job_records.PUPPET_FILE}")))

    def test_it_is_moved_when_the_rig_that_somebody_else_took_is_replaced(self):
        self.assertEqual(self.rerun(True, OTHER), (False, 1))

    def test_it_stays_when_the_new_rig_is_the_same(self):
        self.assertEqual(self.rerun(True, SHOWN), (True, 0))

    def test_it_is_moved_when_an_ordinary_run_changes_the_rig(self):
        self.assertEqual(self.rerun(False, OTHER), (False, 1))

    def test_it_stays_when_an_ordinary_run_gives_the_same_rig(self):
        self.assertEqual(self.rerun(False, SHOWN), (True, 0))


class MovieMarksRunTest(Base):
    def test_a_run_that_only_moves_the_head_marks_puts_the_movie_aside(self):
        folder = job_records.location(self.job)
        (folder / "rig.json").write_text(SHOWN)
        (folder / run_files.head_point.FILE).write_text('[{"nose": [5.0, 5.0, true]}]')
        (folder / job_records.PUPPET_FILE).write_bytes(b"movie")

        def export(folder, *_args, ready=None, **_kwargs):
            (folder / run_files.head_point.FILE).write_text('[{"nose": [90.0, 5.0, true]}]')
            (folder / "rig.build").write_text(SHOWN)
            ready()
            (folder / "rig.build").replace(folder / "rig.json")

        with mock.patch.object(job_runs, "export_rig", side_effect=export), mock.patch.object(job_runs, "mark_overruled"):
            self.assertEqual(self.track([sent(USER), ADDED]).status_code, 202)
        self.assertFalse((folder / job_records.PUPPET_FILE).is_file())


class ModeTest(Base):
    """A mode without subject anchors removes the stored ones."""

    def run_as(self, mode, **extra):
        with mock.patch.object(job_runs, "human_pose", return_value=([], "MediaPipe Full")):
            return self.client.post("/api/videos/alpha/track", headers=HOST,
                                    json={"mode": mode, "anchors": [], "by": "user", **extra})

    def test_it_is_refused_without_the_version_the_anchors_were_read_at(self):
        before = [dict(a) for a in self.job["subjectAnchors"]]
        for extra in ({}, {"anchorsVersion": "old"}):
            answer = self.run_as("human", **extra)
            self.assertEqual(answer.status_code, 409, extra)
            self.assertEqual(answer.get_json()["anchorsVersion"], request_book.anchors_version(before))
            self.assertEqual((self.job["status"], self.job["subjectAnchors"]), ("complete", before))

    def test_with_it_the_anchors_are_removed_kept_aside_and_come_back_as_they_were(self):
        before = [dict(a) for a in self.job["subjectAnchors"]]
        self.assertEqual(self.run_as("human", anchorsVersion=request_book.anchors_version(before)).status_code, 202)
        self.assertEqual((self.anchors(), self.job["removedAnchors"]), ({}, before))
        stored = json.loads((job_records.location(self.job) / "meta.json").read_text())
        self.assertEqual(stored["removedAnchors"], before)
        self.assertEqual(self.track([sent(USER), sent(MAIN), sent(FOUND)]).status_code, 202)
        self.assert_kept()

    def test_sending_the_anchors_along_does_not_let_a_mode_without_them_erase_them(self):
        before = [dict(a) for a in self.job["subjectAnchors"]]
        for mode in ("human", "creature"):
            answer = self.run_as(mode, anchors=[sent(a) for a in before])
            self.assertEqual((answer.status_code, self.job["subjectAnchors"]), (409, before), mode)

    def test_without_the_version_the_same_point_without_its_box_is_a_change(self):
        redrawn = {key: FOUND[key] for key in ("frame", "points")}
        answer = self.client.post("/api/videos/alpha/track", headers=HOST,
                                  json={"mode": "subject", "anchors": [sent(USER), sent(MAIN), redrawn]})
        self.assertEqual(answer.status_code, 409)

    def test_removed_anchors_are_still_there_after_a_restart(self):
        folder = job_records.location(self.job)
        for name in ("preview.mp4", "rig.json", "skeleton.moho"):
            (folder / name).write_bytes(b"x")
        self.job.update(removedAnchors=[dict(USER)], subjectAnchors=[])
        job_records.save_meta(self.job)
        self.assertEqual(job_records.disk_job("alpha")["removedAnchors"], [USER])

    def test_a_run_that_brings_the_mark_back_ends_the_removal(self):
        self.job.update(removedAnchors=[dict(USER)], subjectAnchors=[])
        self.assertEqual(self.track([sent(USER)]).status_code, 202)
        self.assertEqual(self.job["removedAnchors"], [])

    def test_a_job_without_anchors_needs_no_version(self):
        self.job["subjectAnchors"] = []
        self.assertEqual(self.run_as("human").status_code, 202)
        self.assertNotIn("removedAnchors", self.job)


class DroppedTest(Base):
    """A run that drops an anchor writes it down, version or not."""

    def test_the_anchors_of_a_person_a_subject_run_drops_are_kept_aside(self):
        agent = {**ADDED, "confirmed": "agent"}
        self.job["subjectAnchors"] = [dict(USER), dict(FOUND), agent]
        self.assertEqual(self.track([]).status_code, 202)
        self.assertEqual(self.job["removedAnchors"], [USER, agent])    # the app's own is chosen afresh

    def test_one_new_anchor_in_place_of_the_stored_ones_records_them(self):
        self.assertEqual(self.track([ADDED]).status_code, 202)
        self.assertEqual(self.job["removedAnchors"], [USER])

    def test_a_run_that_keeps_every_anchor_records_none(self):
        self.assertEqual(self.track([sent(USER), sent(MAIN), sent(FOUND)]).status_code, 202)
        self.assertEqual(self.job.get("removedAnchors", []), [])


class RemovedListTest(Base):
    """removedAnchors: merged by frame; only a person's run takes entries off it."""
    EARLY, LATE = {"frame": 0, "points": [[50., 100.]]}, {"frame": 30, "points": [[80., 90.]]}

    def setUp(self):
        super().setUp()
        self.job["subjectAnchors"] = [dict(self.EARLY), dict(self.LATE)]

    def post(self, anchors, by="user"):
        read = request_book.anchors_version(self.job.get("subjectAnchors") or [])
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": anchors, "anchorsVersion": read, "by": by})
        self.assertEqual(answer.status_code, 202, answer.get_json())
        return [a["frame"] for a in self.job.get("removedAnchors", [])]

    def test_one_removal_after_another_keeps_both(self):
        self.assertEqual(self.post([sent(self.EARLY)]), [30])
        self.assertEqual(self.post([ADDED]), [0, 30])

    def test_an_agent_run_never_takes_from_it(self):
        self.post([sent(self.EARLY)])
        self.assertEqual(self.post([sent(self.EARLY), ADDED], by="agent"), [30])
        self.refused([sent(self.EARLY), ADDED, sent(self.LATE)])
        self.assertEqual([a["frame"] for a in self.job["removedAnchors"]], [30])

    def refused(self, anchors):
        """An agent may not mark where a person took a mark away."""
        read, before = request_book.anchors_version(self.job.get("subjectAnchors") or []), self.job["subjectAnchors"]
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": anchors, "anchorsVersion": read, "by": "agent"})
        self.assertEqual(answer.status_code, 409, answer.get_json())
        self.assertEqual(self.job["subjectAnchors"], before)

    def test_a_persons_run_with_the_frame_back_takes_it_off(self):
        self.post([sent(self.EARLY)])
        self.assertEqual(self.post([sent(self.EARLY), sent(self.LATE)]), [])

    def test_a_moved_mark_is_not_a_removal(self):
        self.post([sent(self.EARLY)])
        self.assertEqual(self.post([{"frame": 0, "points": [[55., 100.]]}]), [30])

    def test_a_mark_brought_back_beside_others_keeps_who_said_it(self):
        self.job["subjectAnchors"][1]["confirmed"] = "agent"
        self.post([sent(self.EARLY)])
        self.post([sent(self.EARLY), sent(self.LATE)])
        self.assertEqual(self.job["subjectAnchors"][1]["confirmed"], "agent")


class AgentAgainstPersonTest(Base):
    """person > agent: an agent neither changes a person's mark nor its record."""
    EARLY, LATE, post = RemovedListTest.EARLY, RemovedListTest.LATE, RemovedListTest.post

    def setUp(self):
        super().setUp()
        self.job["subjectAnchors"] = [dict(self.EARLY), dict(self.LATE)]

    def ask(self, anchors):
        read = request_book.anchors_version(self.job["subjectAnchors"])
        return self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": anchors, "anchorsVersion": read, "by": "agent"})

    def test_an_agent_moving_a_persons_mark_in_its_frame_is_refused(self):
        before = [dict(a) for a in self.job["subjectAnchors"]]
        answer = self.ask([sent(self.EARLY), {"frame": 30, "points": [[81., 90.]]}])
        self.assertEqual((answer.status_code, self.job["subjectAnchors"]), (409, before))
        self.assertIn("frame 31 (tool: 30)", answer.get_json()["error"])

    def refused(self, anchors, mode="subject"):
        before = [dict(a) for a in self.job["subjectAnchors"]]
        read = request_book.anchors_version(before)
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": mode, "anchors": anchors, "anchorsVersion": read, "by": "agent"})
        self.assertEqual((answer.status_code, self.job["subjectAnchors"], self.job.get("removedAnchors", [])),
                         (409, before, []))
        return answer.get_json()["error"]

    def test_an_agent_may_not_drop_a_persons_mark(self):
        error = self.refused([sent(self.EARLY)])
        self.assertIn("frame 31 (tool: 30)", error)
        self.assertIn("only a person", error)

    def test_nor_put_its_own_beside_the_place_of_one(self):
        self.refused([sent(self.EARLY), {"frame": 31, "points": [[80., 90.]]}])

    def test_nor_drop_its_box(self):
        self.job["subjectAnchors"][1]["box"] = [60., 40., 100., 140.]
        self.refused([sent(self.EARLY), {"frame": 30, "points": [[80., 90.]]}])

    def test_nor_run_a_mode_that_keeps_no_anchors(self):
        self.assertIn("frame 1 (tool: 0), 31 (tool: 30)", self.refused([], mode="human"))

    def test_an_agent_adds_beside_the_marks_it_sends_back_as_they_are(self):
        self.assertEqual(self.ask([sent(self.EARLY), sent(self.LATE), ADDED]).status_code, 202)

    def test_the_newer_of_two_marks_of_the_same_trust_is_the_removed_record(self):
        newer = {"frame": 30, "points": [[81., 91.]]}
        job = {"subjectAnchors": [newer], "removedAnchors": [dict(self.LATE)]}
        self.assertEqual(anchor_rules.removed_anchors(job, [], "subject", None), [newer])

    def test_one_answer_on_a_persons_mark_leaves_the_rest_of_the_round_standing(self):
        queue = {"tasks": [], "checks": [], "visible_ratio": 1.}
        added = [{"frame": 30, "points": [[10., 10.]]}, dict(ADDED)]
        with mock.patch.object(agent_queue, "cached", return_value=queue), \
                mock.patch.object(agent_queue, "resolve", return_value=(added, [{"frame": 5}], [])), \
                mock.patch.object(agent_queue, "record") as record:
            answer = self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": []})
        found = answer.get_json()
        self.assertEqual((answer.status_code, found["anchors_added"]), (202, 1), found)
        self.assertIn("frame 31 (tool: 30)", found["refused"])
        self.assertEqual(record.call_args.args[1], [{"frame": 5}])
        self.assertEqual({a["frame"]: a["points"] for a in self.job["subjectAnchors"]},
                         {0: self.EARLY["points"], 30: self.LATE["points"], 50: ADDED["points"]})

    def test_an_agent_marks_nothing_on_a_removed_frame(self):
        self.post([sent(self.EARLY)])
        read = request_book.anchors_version(self.job["subjectAnchors"])
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchorsVersion": read, "by": "agent",
            "anchors": [sent(self.EARLY), {"frame": 30, "points": [[10., 10.]]}]})
        self.assertEqual(answer.status_code, 409, answer.get_json())
        self.assertIn("ask them", answer.get_json()["error"])
        self.assertEqual(self.job["removedAnchors"], [self.LATE])


class UnnamedRequestTest(Base):
    """A request that does not say who sends it is an agent's; an old web page is told to reload."""

    def post(self, anchors, **extra):
        headers = {**HOST, **extra.pop("headers", {})}
        read = request_book.anchors_version(self.job.get("subjectAnchors") or [])
        return self.client.post("/api/videos/alpha/track", headers=headers, json={
            "mode": "subject", "anchors": anchors, "anchorsVersion": read, **extra})

    def test_it_may_not_drop_a_persons_mark(self):
        self.assertEqual(self.post([ADDED]).status_code, 409)
        self.assertEqual([a["frame"] for a in self.job["subjectAnchors"]], [0, 20, 40])

    def test_what_it_adds_is_the_agents(self):
        self.assertEqual(self.post([sent(USER), sent(MAIN), sent(FOUND), ADDED]).status_code, 202)
        self.assertEqual(self.anchors()[50], {**ADDED, "confirmed": "agent"})
        self.assert_kept()

    def test_an_old_web_page_is_told_to_reload(self):
        answer = self.post([sent(USER), ADDED], headers={"Origin": "http://127.0.0.1"})
        self.assertEqual(answer.status_code, 409)
        self.assertIn("Reload the page", answer.get_json()["error"])
        self.assertEqual([a["frame"] for a in self.job["subjectAnchors"]], [0, 20, 40])
        self.assertEqual(self.post([sent(USER), ADDED], headers={"Origin": "http://127.0.0.1"},
                                   by="user").status_code, 202)


class OpponentTest(Base):
    """The other fighter's marks: a missing list is no change, and the trust rule holds for them too."""
    THEIRS = [{"frame": 10, "points": [[200., 90.]]}]

    def setUp(self):
        super().setUp()
        self.job["opponentAnchors"] = [dict(a) for a in self.THEIRS]

    def version(self):
        return self.client.get("/api/videos/alpha", headers=HOST).get_json()["anchorsVersion"]

    def post(self, by, **opponents):
        read = self.version()
        return self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": [sent(a) for a in self.job["subjectAnchors"]], "anchorsVersion": read,
            "by": by, **opponents})

    def test_two_tabs_do_not_overwrite_each_others_marks_of_the_other_person(self):
        old = self.version()
        moved = [{"frame": 10, "points": [[150., 90.]]}]
        self.assertEqual(self.post("user", opponentAnchors=moved).status_code, 202)
        self.job["status"] = "complete"
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "anchors": [sent(a) for a in self.job["subjectAnchors"]], "anchorsVersion": old,
            "by": "user", "opponentAnchors": []})
        self.assertEqual((answer.status_code, answer.get_json()["anchorsVersion"]), (409, self.version()))
        self.assertNotEqual(old, self.version())
        self.assertEqual([a["points"] for a in self.job["opponentAnchors"]], [[[150., 90.]]])

    def test_a_job_without_the_other_person_keeps_the_version_it_had(self):
        self.assertEqual(request_book.anchors_version([USER]), request_book.anchors_version([USER], []))

    def test_a_run_without_the_list_keeps_it(self):
        for by in ("user", "agent"):
            self.assertEqual(self.post(by).status_code, 202)
            self.assertEqual(self.job["opponentAnchors"], self.THEIRS, by)

    def test_an_empty_list_of_a_person_removes_it(self):
        self.assertEqual(self.post("user", opponentAnchors=[]).status_code, 202)
        self.assertEqual(self.job["opponentAnchors"], [])

    def test_an_agent_may_not_remove_or_move_a_persons(self):
        for given in ([], [{"frame": 10, "points": [[150., 90.]]}]):
            answer = self.post("agent", opponentAnchors=given)
            self.assertEqual(answer.status_code, 409, given)
            self.assertIn("frame 11 (tool: 10)", answer.get_json()["error"])
            self.assertEqual(self.job["opponentAnchors"], self.THEIRS)

    def test_the_other_persons_marks_need_a_subject_mark(self):
        for extra in ({}, {"opponentAnchors": self.THEIRS}):
            read = self.version()
            answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
                "mode": "subject", "anchors": [], "anchorsVersion": read, "by": "user", **extra})
            self.assertEqual(answer.status_code, 400, extra)
            self.assertIn("other person", answer.get_json()["error"])
            self.assertEqual(self.job["status"], "complete")

    def test_what_an_agent_adds_is_the_agents_and_it_may_take_it_back(self):
        added = {"frame": 30, "points": [[210., 90.]]}
        self.assertEqual(self.post("agent", opponentAnchors=[*self.THEIRS, added]).status_code, 202)
        self.assertEqual(self.job["opponentAnchors"], [*self.THEIRS, {**added, "confirmed": "agent"}])
        self.assertEqual(self.post("agent", opponentAnchors=self.THEIRS).status_code, 202)
        self.assertEqual(self.job["opponentAnchors"], self.THEIRS)


class ScriptTest(unittest.TestCase):
    """tools/track_job.sh against a stand-in server."""

    def run_script(self, *arguments, code=202, reply=None):
        posted = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def answer(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.answer(200, {"status": "complete", "anchorsVersion": "stored"})

            def do_POST(self):
                posted.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.answer(code, reply or {})

        stand_in = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(stand_in.server_close)
        threading.Thread(target=stand_in.serve_forever, daemon=True).start()
        self.addCleanup(stand_in.shutdown)
        script = Path(__file__).parents[1] / "tools" / "track_job.sh"
        done = subprocess.run(["bash", str(script), "alpha", "subject", *arguments], capture_output=True, text=True,
                              env={**os.environ, "RIG_API": f"http://127.0.0.1:{stand_in.server_port}"}, timeout=30)
        return done, posted[0]

    def test_it_says_it_has_read_the_anchors_only_when_its_caller_does(self):
        done, body = self.run_script()
        self.assertEqual((done.returncode, body), (0, {"mode": "subject", "by": "agent", "anchors": []}), done.stderr)
        done, body = self.run_script(json.dumps([ADDED]), "v1")
        self.assertEqual((done.returncode, body), (0, {
            "mode": "subject", "by": "agent", "anchors": [ADDED], "anchorsVersion": "v1"}))

    def test_a_replay_of_stored_anchors_says_so(self):
        _, body = self.run_script(json.dumps([ADDED]), "", "user")
        self.assertEqual((body["by"], "anchorsVersion" in body), ("user", False))

    def test_the_other_script_that_starts_a_run_names_the_sender(self):
        tools = Path(__file__).parents[1] / "tools"
        self.assertIn('\\"by\\":\\"$by\\"', (tools / "run_job.sh").read_text(encoding="utf-8"))

    def test_a_refusal_is_printed(self):
        done, _ = self.run_script(code=409, reply={"error": "The marks changed."})
        self.assertEqual(done.returncode, 1)
        self.assertIn("The marks changed.", done.stderr)


class MovieTest(Base):
    def rig(self, x=10., facing=None, status="tracked"):
        frame = {"joints": {"neck": {"x": x, "y": 5., "status": status}}, **({"facing": facing} if facing is not None else {})}
        return {"fps": 10, "width": 1920, "height": 1080, "bones": [], "frames": [frame]}

    def same(self, a, b):
        folder = job_records.location(self.job)
        (folder / "a.json").write_text(json.dumps(a))
        (folder / "b.json").write_text(json.dumps(b))
        return run_files.same_rig(folder / "a.json", folder / "b.json")

    def test_the_noise_of_a_second_reading_is_the_same_movie_and_a_change_is_not(self):
        self.assertTrue(self.same(self.rig(), self.rig(10.001)))
        self.assertTrue(self.same(self.rig(facing=359.8), self.rig(facing=.1)))
        for other in (self.rig(13.), self.rig(status="missing"), self.rig(facing=90.)):
            self.assertFalse(self.same(self.rig(), other), other)
        self.assertFalse(self.same(self.rig(facing=10.), self.rig(facing=90.)))

    def test_a_damaged_or_odd_rig_is_a_different_one_and_never_stops_a_run(self):
        folder = job_records.location(self.job)
        (folder / "new.json").write_text(json.dumps(self.rig()))
        no_frames = {key: value for key, value in self.rig().items() if key != "frames"}
        null_joint = {**self.rig(), "frames": [{"joints": {"neck": None}}]}
        for old in ('{"fps": 10, "fra', "[]", json.dumps(no_frames), json.dumps(null_joint),
                    json.dumps({**self.rig(), "frames": []}), json.dumps(self.rig(float("nan"))),
                    json.dumps(self.rig(facing="up"))):
            (folder / "old.json").write_text(old)
            self.assertFalse(run_files.same_rig(folder / "old.json", folder / "new.json"), old)

    def test_other_cuts_are_another_movie(self):
        self.assertFalse(self.same({**self.rig(), "cuts": [1]}, {**self.rig(), "cuts": [2]}))

    def test_head_marks_count_as_what_the_movie_shows(self):
        folder = job_records.location(self.job)
        old, new = folder / "old.json", folder / "new.json"
        self.assertTrue(run_files.same_marks(old, new, 1.))
        new.write_text('[{"nose": [5.0, 5.0, true]}]')
        self.assertFalse(run_files.same_marks(old, new, 1.))
        for text, same in (('[{"nose": [5.5, 5.0, true]}]', True), ('[{"nose": [15.0, 5.0, true]}]', False),
                           ('[{"nose": [5.0, 5.0, false]}]', False), ('[null]', False), ('[{', False)):
            old.write_text(text)
            self.assertEqual(run_files.same_marks(old, new, 1.), same, text)

    def test_small_changes_cannot_add_up_behind_a_movie(self):
        folder = job_records.location(self.job)
        (folder / "rig.json").write_text(json.dumps(self.rig(10.)))
        (folder / job_records.PUPPET_FILE).write_bytes(b"movie")
        os.utime(folder / job_records.PUPPET_FILE, (1, 1))
        os.utime(folder / "rig.json", (1, 1))
        for x in (11.5, 13.):       # each within reach of the rig before it
            run_files.note_movie_rig(folder)
            (folder / "rig.json").write_text(json.dumps(self.rig(x)))
        self.assertEqual(json.loads((folder / run_files.MOVIE_RIG).read_text()), self.rig(10.))
        (folder / job_records.PUPPET_FILE).write_bytes(b"rendered again")     # from the rig as it is
        run_files.note_movie_rig(folder)
        self.assertEqual(json.loads((folder / run_files.MOVIE_RIG).read_text()), self.rig(13.))
        run_files.keep_replaced(folder)
        self.assertFalse((folder / run_files.MOVIE_RIG).exists())
        self.assertEqual(len(list(folder.glob(f"replaced/*/{run_files.MOVIE_RIG}"))), 1)

    def movie(self, data, mtime, rig_mtime=None):
        folder = job_records.location(self.job)
        (folder / job_records.PUPPET_FILE).write_bytes(data)
        os.utime(folder / job_records.PUPPET_FILE, (mtime, mtime))
        if rig_mtime is not None:
            os.utime(folder / "rig.json", (rig_mtime, rig_mtime))
        run_files.note_movie_rig(folder)
        kept = folder / run_files.MOVIE_RIG
        return json.loads(kept.read_text()) if kept.is_file() else None

    def test_another_movie_is_known_by_what_it_holds_not_by_its_time(self):
        folder = job_records.location(self.job)
        (folder / "rig.json").write_text(json.dumps(self.rig(10.)))
        self.assertEqual(self.movie(b"first", 100, rig_mtime=50), self.rig(10.))
        (folder / "rig.json").write_text(json.dumps(self.rig(20.)))
        self.assertEqual(self.movie(b"first", 900), self.rig(10.))         # touched: the same movie
        self.assertEqual(self.movie(b"second", 10), self.rig(20.))         # cp -p of another, older time

    def test_a_movie_older_than_the_rig_and_without_copies_shows_an_unknown_rig(self):
        folder = job_records.location(self.job)
        (folder / "rig.json").write_text(json.dumps(self.rig(10.)))
        self.assertIsNone(self.movie(b"old", 50, rig_mtime=100))
        self.assertIsNone(self.movie(b"old", 50, rig_mtime=1))        # and stays unknown

    def test_a_correction_keeps_the_rig_of_the_movie_before_it_writes(self):
        folder = job_records.location(self.job)
        (folder / "rig.json").write_text(json.dumps({**self.rig(10.), "method": "RTMPose-m"}))
        (folder / job_records.PUPPET_FILE).write_bytes(b"movie")
        before = json.loads((folder / "rig.json").read_text())

        def export(folder, *_args, **_kwargs):
            (folder / "rig.json").write_text(json.dumps(self.rig(99.)))

        with mock.patch.object(job_runs, "export_rig", side_effect=export), \
                mock.patch.object(job_runs, "apply_hints", return_value=0), mock.patch.object(corrections_api, "apply_hints", return_value=0):
            job_runs.refine_job(self.job, {"points": [], "legacy": True, "history": []}, mock.Mock())
        self.assertEqual(json.loads((folder / run_files.MOVIE_RIG).read_text()), before)

    def test_only_the_last_movie_is_kept_and_the_job_says_it_was_put_away(self):
        folder = job_records.location(self.job)
        for reading in (1, 2):
            (folder / "rig.json").write_text(json.dumps(self.rig(reading)))
            (folder / job_records.PUPPET_FILE).write_bytes(b"movie %d" % reading)
            run_files.keep_replaced(folder)
        self.assertEqual([p.read_bytes() for p in folder.glob(f"replaced/*/{job_records.PUPPET_FILE}")], [b"movie 2"])
        self.assertEqual(len(list(folder.glob("replaced/*/rig.json"))), 2)
        self.assertTrue(job_views.info_for(self.job)["puppetSetAside"])
        (folder / job_records.PUPPET_FILE).write_bytes(b"new")
        self.assertNotIn("puppetSetAside", job_views.info_for(self.job))


class BlockedSceneTest(Base):
    def test_a_failed_run_of_a_member_that_lost_an_anchor_says_what_it_holds_up(self):
        self.job["subjectAnchors"] = [dict(USER), {**FOUND, "overruled": "P2"}]
        with mock.patch.object(job_records, "scene_member", return_value="P1"), \
                mock.patch.object(job_runs, "subject_pose", side_effect=ValueError("Could not follow.")):
            self.track([sent(USER)])
            self.assertIn("character P1", self.job["error"])
            self.assertTrue(self.job["error"].startswith("Could not follow."))
            with webapp.app.test_request_context(), self.assertRaises(Exception) as refused:
                motion_docs.motion_member("alpha")
        self.assertIn("character P1", refused.exception.description)

    def test_a_failed_run_of_any_other_job_says_only_why(self):
        with mock.patch.object(job_runs, "subject_pose", side_effect=ValueError("Could not follow.")):
            self.track([sent(USER)])
        self.assertEqual(self.job["error"], "Could not follow.")


def confirmed(anchor, by):
    return {**sent(anchor), "confirmed": by, **({"main": True} if anchor.get("main") else {})}


class ConfirmTest(Base):
    """Saying "this is the right person" makes the anchor the user's."""

    def answer(self, answers):
        check = {"id": "c1", "kind": "check", "frame": 40}
        queue = {"visible_ratio": 1., "tasks": [], "checks": [check]}
        with mock.patch.object(job_runs.agent_queue, "cached", return_value=queue), \
                mock.patch.object(job_runs.agent_queue, "record"):
            return self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": answers})

    def test_a_person_who_saves_an_automatic_anchor_confirms_it(self):
        self.assertEqual(self.track([sent(USER), sent(MAIN), {**sent(FOUND), "confirmed": "user"}]).status_code, 202)
        found = self.anchors()
        self.assertEqual((found[40], found[20]), (confirmed(FOUND, "user"), MAIN))

    def test_an_agent_answering_ok_confirms_it_as_an_agent_without_a_run(self):
        self.assertEqual(self.answer({"c1": "ok"}).get_json()["started"], False)
        self.assertEqual(self.anchors()[40], confirmed(FOUND, "agent"))
        stored = json.loads((job_records.location(self.job) / "meta.json").read_text())
        self.assertEqual(stored["subjectAnchors"][2], confirmed(FOUND, "agent"))
        self.assertIn((40, AGENT), [(f, level) for f, _, level in ownership.user_anchors(job_records.location(self.job))])

    def test_a_client_that_only_sends_the_list_back_confirms_nothing(self):
        self.assertEqual(self.track([sent(a) for a in (USER, MAIN, FOUND)]).status_code, 202)
        self.assert_kept()

    def test_a_confirmation_outlives_a_run_by_a_client_that_does_not_send_it(self):
        self.track([sent(USER), sent(MAIN), {**sent(FOUND), "confirmed": "user"}])
        self.track([sent(USER), sent(MAIN), sent(FOUND), ADDED])
        self.assertEqual(self.anchors()[40], confirmed(FOUND, "user"))

    def send(self, anchors, **extra):
        return self.client.post("/api/videos/alpha/track", headers=HOST,
                                json={"mode": "subject", "anchors": anchors, "by": "user", **extra})

    MOVED = {"frame": 40, "points": [[228., 100.]], "box": FOUND["box"], "confirmed": "agent"}

    def test_a_marked_anchor_that_may_be_a_stale_copy_is_refused_not_dropped(self):
        for tab, by in ((FOUND, {}), (confirmed(FOUND, "agent"), {}), (FOUND, {"by": "user"})):
            self.job["subjectAnchors"] = [dict(USER), dict(self.MOVED)]
            answer = self.send([sent(USER), tab], **by)
            self.assertEqual(answer.status_code, 409, tab)
            self.assertIn("frame 41 (tool: 40)", answer.get_json()["error"])
            self.assertEqual((self.job["status"], self.job["subjectAnchors"]), ("complete", [USER, self.MOVED]))
        job_runs.subject_pose.assert_not_called()

    def test_without_the_version_a_run_may_only_repeat_and_add(self):
        stored = [confirmed(USER, "user"), dict(self.MOVED)]
        theirs = {"frame": 40, "points": [[100., 100.]], "confirmed": "agent"}
        for given, by in (([sent(USER), theirs], {"by": "agent"}), ([sent(USER), theirs], {}),
                          ([sent(USER)], {}), ([], {})):
            self.job["subjectAnchors"] = [dict(a) for a in stored]
            answer = self.send(given, **by)
            self.assertEqual((answer.status_code, self.job["subjectAnchors"]), (409, stored), given)
        self.assertEqual(self.send([sent(USER), sent(self.MOVED), ADDED]).status_code, 202)
        self.assertEqual(self.anchors()[40], self.MOVED)

    def test_an_apps_old_point_is_never_raised_to_an_agents_word(self):
        self.job["subjectAnchors"] = [dict(USER), {**FOUND, "points": [[228., 100.]]}]
        for by in ({"by": "agent"}, {"by": "user"}, {}):
            self.assertEqual(self.send([sent(USER), FOUND], **by).status_code, 409, by)
        self.assertEqual(self.job["subjectAnchors"][1]["points"], [[228., 100.]])

    def test_the_reading_a_client_started_from_decides(self):
        version = lambda: self.client.get("/api/videos/alpha", headers=HOST).get_json()["anchorsVersion"]  # noqa: E731
        old = version()
        self.job["subjectAnchors"] = [dict(USER), dict(self.MOVED)]
        for tab in ([sent(USER), sent(FOUND)], [sent(USER), FOUND], [sent(USER)]):
            answer = self.send(tab, anchorsVersion=old)
            self.assertEqual((answer.status_code, answer.get_json()["anchorsVersion"]), (409, version()), tab)
        self.assertEqual(self.job["subjectAnchors"], [USER, self.MOVED])
        # up to date, a moved point is an edit whatever mark it still carries
        mine = {**self.MOVED, "points": [[229., 100.]]}
        self.assertEqual(self.send([sent(USER), mine], anchorsVersion=version()).status_code, 202)
        self.assertEqual(self.anchors()[40], sent(mine))

    def test_rigctl_sends_the_reading_it_started_from(self):
        state = {"subjectAnchors": [], "anchorsVersion": "v7"}
        with mock.patch.object(rigctl_server, "job", return_value=state), \
                mock.patch.object(rigctl_server, "call", return_value={}) as call, \
                contextlib.redirect_stdout(io.StringIO()):
            args = rigctl.parser().parse_args(["track", "alpha", "--add", "5:1,2", "--no-wait"])
            args.run(args)
        self.assertEqual(json.loads(call.call_args.args[2])["anchorsVersion"], "v7")

    def test_a_persons_word_on_an_older_point_still_wins(self):
        self.job["subjectAnchors"] = [dict(USER), {**FOUND, "points": [[228., 100.]], "confirmed": "agent"}]
        del self.job["subjectAnchors"][1]["auto"]
        self.track([sent(USER), confirmed(FOUND, "user")])
        self.assertEqual(self.anchors()[40], confirmed(FOUND, "user"))

    def test_an_agents_ok_updates_who_is_overruled(self):
        with mock.patch.object(job_runs, "mark_overruled") as marked:
            self.answer({"c1": "ok"})
        marked.assert_called_once_with("alpha")

    def test_a_run_that_cannot_compare_the_members_does_not_stay_running(self):
        with mock.patch.object(anchor_rules.claims, "overruled", side_effect=OSError("disk")):
            self.track([sent(USER)])
        self.assertEqual(self.job["status"], "ready")
        self.assertTrue(self.job["error"])

    def test_an_agents_word_does_not_follow_a_point_it_never_saw(self):
        moved = {"frame": 40, "points": [[228., 100.]], "box": FOUND["box"]}
        for client in (moved, {**sent(FOUND), "box": [190., 20., 270., 180.]}):
            self.job["subjectAnchors"] = [dict(USER), confirmed(FOUND, "agent")]
            self.send([sent(USER), {**client, "confirmed": "agent"}],
                      anchorsVersion=request_book.anchors_version(self.job["subjectAnchors"]))
            self.assertEqual(self.anchors()[40], client)

    def test_a_client_cannot_turn_a_persons_word_into_an_agents(self):
        self.track([sent(USER), sent(MAIN), {**sent(FOUND), "confirmed": "user"}])
        self.track([{**sent(USER), "confirmed": "agent"}, sent(MAIN), {**sent(FOUND), "confirmed": "agent"}])
        found = self.anchors()
        self.assertEqual((found[0], found[40]["confirmed"]), (sent(USER), "user"))

    def test_an_agents_confirmation_is_not_asked_again_and_ranks_between(self):
        anchors = [confirmed(FOUND, "agent"), MAIN]
        self.assertEqual(agent_queue.identity_candidates(anchors, set()), [])
        for given, wanted in (([MAIN, confirmed(FOUND, "agent")], 40), ([FOUND, MAIN], 20),
                              ([confirmed(FOUND, "agent"), USER], 0),
                              ([confirmed(FOUND, "agent"), MAIN, confirmed({**ADDED, "auto": True}, "user")], 50)):
            clean = {"frames": [{"joints": {}} for _ in range(60)]}
            with mock.patch.object(agent_queue, "subject_box", return_value=[1, 1, 30, 30]), \
                    mock.patch.object(agent_queue, "read_frame"), \
                    mock.patch.object(agent_queue.focus, "tile") as tile:
                agent_queue.reference_tile(None, {"bones": []}, clean, given, 320, 200)
            self.assertIn(f"frame {wanted},", tile.call_args.args[2], given)

    def test_an_anchor_added_through_the_agent_path_is_the_agents(self):
        queue = {"visible_ratio": 1., "tasks": [], "checks": []}
        with mock.patch.object(job_runs.agent_queue, "cached", return_value=queue), \
                mock.patch.object(job_runs.agent_queue, "resolve", return_value=([dict(ADDED)], [], [])), \
                mock.patch.object(job_runs.agent_queue, "record"):
            self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": {}})
        self.assertEqual(self.anchors()[50], {**ADDED, "confirmed": "agent"})
        self.assertNotIn("confirmed", self.anchors()[0])
        self.assert_kept()

    def test_a_request_marked_as_an_agents_marks_only_what_it_adds_or_moves(self):
        moved = {"frame": 40, "points": [[228., 100.]], "confirmed": "user"}
        answer = self.client.post("/api/videos/alpha/track", headers=HOST, json={
            "mode": "subject", "by": "agent", "anchors": [sent(USER), sent(MAIN), moved, ADDED],
            "anchorsVersion": request_book.anchors_version(self.job["subjectAnchors"])})
        self.assertEqual(answer.status_code, 202)
        found = self.anchors()
        self.assertEqual((found[0], found[20]), (USER, MAIN))
        self.assertEqual((found[40]["confirmed"], found[50]["confirmed"]), ("agent", "agent"))

    def test_only_a_person_or_an_agent_can_send_a_run(self):
        answer = self.client.post("/api/videos/alpha/track", headers=HOST,
                                  json={"mode": "subject", "by": "robot", "anchors": [sent(USER)]})
        self.assertEqual((answer.status_code, self.job["status"]), (400, "complete"))

    def test_an_agents_anchor_stays_the_agents_in_a_new_job(self):
        self.job["subjectAnchors"] = []
        self.track([sent(USER), {**ADDED, "confirmed": "agent"}])
        self.assertEqual(self.anchors()[50]["confirmed"], "agent")

    def test_rigctl_says_what_a_mode_without_anchors_removes(self):
        with mock.patch.object(rigctl_server, "job", return_value={"subjectAnchors": [USER], "anchorsVersion": "v7"}), \
                mock.patch.object(rigctl_server, "call", return_value={}) as call, \
                contextlib.redirect_stdout(io.StringIO()) as said:
            args = rigctl.parser().parse_args(["track", "alpha", "--mode", "human", "--no-wait"])
            args.run(args)
        self.assertIn("delete 1", said.getvalue())
        self.assertEqual(json.loads(call.call_args.args[2])["anchorsVersion"], "v7")

    def test_rigctl_says_when_an_agent_is_driving(self):
        for extra, wanted in (([], "agent"), (["--agent"], "agent"), (["--person"], "user")):
            with mock.patch.object(rigctl_server, "job", return_value={"subjectAnchors": []}), \
                    mock.patch.object(rigctl_server, "call", return_value={}) as call, \
                    contextlib.redirect_stdout(io.StringIO()):
                args = rigctl.parser().parse_args(["track", "alpha", "--add", "5:1,2", "--no-wait", *extra])
                args.run(args)
            self.assertEqual(json.loads(call.call_args.args[2]).get("by"), wanted)

    def test_a_confirmation_cannot_replace_a_run_that_has_begun(self):
        stale = {**self.job, "subjectAnchors": [dict(a) for a in self.job["subjectAnchors"]]}
        running = {**self.job, "status": "running"}
        job_records.jobs["alpha"] = running
        self.assertFalse(job_runs.confirm_anchors(stale, [40], "agent")[1])
        self.assertIs(job_records.jobs["alpha"], running)
        self.assertEqual(running["subjectAnchors"], [USER, MAIN, FOUND])

    def test_a_confirmation_goes_onto_the_anchors_of_now_not_an_old_list(self):
        stale = {**self.job, "subjectAnchors": [dict(a) for a in self.job["subjectAnchors"]]}
        newer = {**self.job, "subjectAnchors": [dict(USER), dict(MAIN), dict(FOUND), dict(ADDED)]}
        job_records.jobs["alpha"] = newer
        job, done = job_runs.confirm_anchors(stale, [40], "agent")
        self.assertTrue(done)
        self.assertIs(job, newer)
        self.assertEqual([a["frame"] for a in newer["subjectAnchors"]], [0, 20, 40, 50])
        self.assertEqual(newer["subjectAnchors"][2], confirmed(FOUND, "agent"))

    def test_a_point_that_replaced_the_one_seen_is_not_confirmed(self):
        stale = {**self.job, "subjectAnchors": [dict(a) for a in self.job["subjectAnchors"]]}
        self.job["subjectAnchors"] = [dict(USER), {**FOUND, "points": [[100., 100.]]}]
        job_runs.confirm_anchors(stale, [40], "agent")
        self.assertNotIn("confirmed", self.job["subjectAnchors"][1])

    def test_a_run_after_a_confirmation_keeps_it(self):
        job_runs.confirm_anchors(self.job, [40], "agent")
        self.track([sent(a) for a in (USER, MAIN, FOUND)])
        self.assertEqual(self.anchors()[40], confirmed(FOUND, "agent"))

    def test_an_answer_to_a_job_that_started_running_is_refused(self):
        with mock.patch.object(frames_api, "complete_job", return_value={**self.job}):
            self.job["status"] = "running"
            answer = self.answer({"c1": "ok"})
        self.assertEqual(answer.status_code, 409)
        self.assertIs(job_records.jobs["alpha"], self.job)

    def test_confirmations_are_not_part_of_the_job(self):
        seen = []
        job_runs.subject_pose.side_effect = lambda *a, **k: (seen.append(job_views.info_for(self.job)),
                                                           (_ for _ in ()).throw(ValueError("x")))
        self.track([sent(USER), {**sent(FOUND), "confirmed": "user"}])
        self.assertEqual(self.job["status"], "ready")
        self.assertNotIn("confirmations", {**seen[0], **self.job})

    def test_only_a_person_or_an_agent_can_confirm(self):
        answer = self.track([sent(USER), {**sent(FOUND), "confirmed": True}])
        self.assertEqual((answer.status_code, self.job["status"]), (400, "complete"))


class LostMainTest(Base):
    """A main anchor saved without its mark is still the one the job cache names."""

    BOX = [20.5, 20., 101., 160.5]

    def stored(self, anchor):
        folder = job_records.location(self.job)
        for name in ("preview.mp4", "rig.json", "skeleton.moho"):
            (folder / name).write_bytes(b"x")
        JobCache(folder / "preview.mp4").save_main_subject(20, self.BOX)
        (folder / "meta.json").write_text(json.dumps({"media": MEDIA, "subjectAnchors": [anchor]}))
        return job_records.disk_job("alpha")["subjectAnchors"], ownership.user_anchors(folder)

    def test_the_centre_of_the_stored_box_on_its_frame_is_the_main_anchor(self):
        anchors, users = self.stored({"frame": 20, "points": [[60.75, 90.25]]})
        self.assertEqual(anchors, [{"frame": 20, "points": [[60.75, 90.25]], "auto": True, "main": True}])
        self.assertEqual(users, [])

    def test_anything_else_is_left_as_it_is(self):
        centre = [[60.75, 90.25]]
        for anchor in ({"frame": 20, "points": [[60.7, 90.25]]}, {"frame": 21, "points": centre},
                       {"frame": 20, "points": centre, "box": self.BOX},
                       {"frame": 20, "points": centre, "confirmed": "user"}):
            self.assertEqual(self.stored(anchor)[0], [anchor])


if __name__ == "__main__":
    unittest.main()

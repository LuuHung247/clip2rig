"""Every accepted request ends exactly once: done, cancelled, or stopped and kept with its body."""

from collections import Counter
import json
import random
import sqlite3
import unittest
from unittest import mock

import server
from clip2rig.web import (
    job_records, job_line, request_book, job_views, anchor_rules, run_files, camera_jobs, check_runs,
    cast_scanning, job_runs, track_api, builds_api, restarting,
)
from clip2rig import ledger, stop
from tests.test_interchange_api import HOST, MEDIA
from tests.test_scene_build import Fixture


def read_only():
    """The database can be opened and read, and nothing can be written to it."""
    real = sqlite3.connect
    return mock.patch.object(ledger.sqlite3, "connect",
                             lambda path, **options: real(f"file:{path}?mode=ro", uri=True, **options))


def no_close():
    """What ends a row fails, as with a full disk, after the result is saved."""
    return mock.patch.multiple(ledger.Ledger, done=lambda *args: False, done_before=lambda *args: 0)


PAGE = {**HOST, "Origin": "http://127.0.0.1"}       # the button of the page, pressed by a person


class Died(BaseException):
    """The process ends here, as under kill -9: nothing after this line happens."""


class Server(Fixture):
    """A server that can be killed, with stand-in runs that leave what real ones leave."""

    def setUp(self):
        super().setUp()
        self.dies = self.meanwhile = None
        self.seen = []          # (job, frames marked or "points") of every run that began
        for target, name, stand_in in (
                (cast_scanning, "serving_process", lambda: True), (job_runs, "refine_job", self.refined),
                (check_runs, "check_outputs", mock.Mock()), (builds_api, "warm_lists", mock.Mock()),
                (job_runs.worklist, "drawings", lambda *args: {"drawings": []}),
                (job_views.corrections, "merge", lambda points, drawings, *args: points + drawings)):
            patch = mock.patch.object(target, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)

    def add_video(self, name, tracked=False):
        folder = self.jobs / name
        folder.mkdir(exist_ok=True)
        (folder / "preview.mp4").write_bytes(b"video")
        job = {"id": name, "name": name, "status": "ready", "media": MEDIA, "createdAt": 1.}
        if tracked:
            (folder / "rig.json").write_text(json.dumps({"frames": [{"joints": {}}] * MEDIA["frameCount"]}))
            (folder / "skeleton.moho").write_text("{}")
            job.update(status="complete", method="RTMPose-m", subjectAnchors=[{"frame": 0, "points": [[1, 1]]}])
        job_records.jobs[name] = job
        job_records.save_meta(job)

    def tracked(self, job, mode, marks, stages, *rest):
        self.seen.append((job["id"], sorted(marks or {})))
        if self.dies:
            raise Died
        (self.jobs / job["id"] / "rig.json").write_text(json.dumps({"frames": [{"joints": {}}]}))
        (self.jobs / job["id"] / "skeleton.moho").write_text("{}")
        self.check_order(job)
        request_book.applied(job)
        job_records.state(job, status="complete", progress=1, error=None, method="RTMPose-m",
                     **({"subjectAnchors": [{"frame": f, "points": [p]} for f, p in sorted(marks.items())]}
                        if marks else {}))
        job_records.save_meta(job)
        if self.meanwhile:
            meanwhile, self.meanwhile = self.meanwhile, None
            meanwhile()

    def refined(self, job, store, stages):
        self.seen.append((job["id"], "points"))
        if self.dies:
            raise Died
        job_views.corrections.save(self.jobs / job["id"], store)
        self.check_order(job)
        request_book.applied(job)
        job_records.state(job, status="complete", progress=1, error=None)
        job_records.save_meta(job)

    def check_order(self, job):
        """What a person asked for later is never overwritten by what they asked for before."""
        meta = self.jobs / job["id"] / "meta.json"
        name = "appliedPoints" if job["applyingPoints"] else "appliedSeq"
        before = json.loads(meta.read_text()).get(name) or 0
        self.assertGreater(job["applying"], before, job["id"])

    def marked(self, name):
        return [a["frame"] for a in self.get(f"videos/{name}").get_json()["subjectAnchors"]]

    def restart(self):
        self.queue.clear()
        job_line.queued_runs.clear()
        job_records.jobs.clear()
        job_line.answer_reruns.clear()
        job_line.scene_builds.tickets.clear()
        restarting.take_up_what_was_left()

    def kill_during_the_next_run(self):
        self.dies = True
        run, args = self.queue.pop(0)
        try:
            run(*args)          # one called off while it waited never gets as far as dying
        except Died:
            pass
        self.dies = False
        self.restart()

    def post(self, path, payload):
        answer = self.client.post(f"/api/{path}", headers=HOST, json=payload)
        self.assertLess(answer.status_code, 300, answer.get_json())
        return answer.get_json()

    def track(self, name, frame):
        job = self.get(f"videos/{name}").get_json()
        return self.post(f"videos/{name}/track", {"mode": "subject", "by": "user",
            "anchorsVersion": job["anchorsVersion"], "anchors": [{"frame": frame, "points": [[9, 9]]}]})

    def stopped(self, name):
        return self.get(f"videos/{name}").get_json().get("stopped", [])


class Review(Server):
    """The six findings of the review of 1df0dbd."""

    def test_a_request_accepted_while_a_run_is_ending_is_run(self):
        self.add_video("a")
        self.track("a", 1)
        self.meanwhile = lambda: self.track("a", 2)     # the job already shows complete
        run, args = self.queue.pop(0)
        run(*args)
        self.restart()
        self.drain()
        self.assertEqual(self.seen, [("a", [1]), ("a", [2])])

    def cut_twice(self):
        for _ in range(2):
            self.kill_during_the_next_run()
        self.assertEqual(self.queue, [])

    def test_hints_of_a_run_cut_twice_are_kept_and_run_again_in_one_click(self):
        self.add_video("a", tracked=True)
        hints = [{"frame": 1, "joint": "nose", "point": [2, 2]}]
        self.post("videos/a/track", {"mode": "subject", "by": "user", "jointHints": hints})
        self.cut_twice()
        [left] = self.stopped("a")
        self.assertEqual(request_book.book().get(left["id"])["body"]["payload"]["jointHints"], hints)
        self.post(f"requests/{left['id']}", {"by": "user"})
        self.drain()
        self.assertEqual(len(self.seen), 3)
        self.assertEqual(self.stopped("a"), [])

    def test_a_corrections_set_cut_twice_is_neither_stored_nor_emptied(self):
        self.add_video("a", tracked=True)
        points = [{"frame": 1, "joint": "nose", "point": [1, 1]}]
        version = self.get("videos/a/corrections").get_json()["version"]
        self.post("videos/a/corrections", {"version": version, "drawings": points})
        self.cut_twice()
        self.assertEqual(self.get("videos/a/corrections").get_json()["points"], [])
        [left] = self.stopped("a")
        self.post(f"requests/{left['id']}", {"by": "user"})
        self.drain()
        self.assertEqual(self.get("videos/a/corrections").get_json()["points"], points)

    def test_why_it_was_stopped_outlives_more_restarts_and_it_can_be_thrown_away(self):
        self.add_video("a")
        self.track("a", 1)
        self.cut_twice()
        self.restart()
        self.restart()
        [left] = self.stopped("a")
        self.assertEqual(left["reason"], ledger.CUT_SHORT)
        self.client.delete(f"/api/requests/{left['id']}", headers=PAGE)
        self.assertEqual(self.stopped("a"), [])

    def test_a_stopped_request_is_not_dropped_by_a_new_one_that_is_refused(self):
        self.add_video("a")
        left = request_book.book().add("camera", "a", {"path": "/api/videos/a/camera", "payload": {"mode": "auto"}}, "camera")
        request_book.book().stop(left, ledger.CUT_SHORT)
        with mock.patch.object(camera_jobs.cameras, "start", side_effect=camera_jobs.camera_service.CameraBusy("Busy.")):
            answer = self.client.post(f"/api/requests/{left}", headers=HOST)
        self.assertEqual(answer.status_code, 409)
        self.assertEqual([row["id"] for row in self.stopped("a")], [left])

    def test_a_stopped_request_overtaken_by_newer_marks_can_only_be_thrown_away(self):
        self.add_video("a")
        self.track("a", 1)
        self.cut_twice()
        self.track("a", 2)
        [left] = self.stopped("a")
        self.assertNotIn("outdated", left)      # not while the newer one has no result
        self.drain()
        [left] = self.stopped("a")
        self.assertEqual((left["reason"], left["outdated"]), (ledger.OUTDATED, True))
        self.assertEqual(self.client.post(f"/api/requests/{left['id']}", headers=HOST).status_code, 409)
        # frame 1 was still waiting: their later request about another frame carried it along
        self.assertEqual([a["frame"] for a in self.get("videos/a").get_json()["subjectAnchors"]], [1, 2])
        self.client.delete(f"/api/requests/{left['id']}", headers=PAGE)
        self.assertEqual(self.stopped("a"), [])

    def test_a_later_joint_edit_does_not_outdate_a_stopped_anchor_run(self):
        self.add_video("a", tracked=True)
        self.track("a", 1)
        self.cut_twice()
        version = self.get("videos/a/corrections").get_json()["version"]
        self.post("videos/a/corrections", {"version": version, "drawings": [{"frame": 1, "joint": "nose", "point": [1, 1]}]})
        self.drain()
        [left] = self.stopped("a")
        self.assertNotIn("outdated", left)
        self.post(f"requests/{left['id']}", {"by": "user"})
        self.drain()
        self.assertEqual(self.marked("a"), [1])

    def test_a_stopped_upload_is_listed_by_itself_with_its_name(self):
        folder = self.jobs / "new"
        folder.mkdir()
        (folder / "original").write_bytes(b"film")
        left = request_book.book().add("prepare", "new", {"name": "a.mp4", "createdAt": 1.})
        request_book.book().stop(left, ledger.CUT_SHORT)
        self.restart()
        found = self.get("outputs?view=list").get_json()
        self.assertEqual(found["stopped"], [{"id": left, "kind": "prepare", "reason": ledger.CUT_SHORT, "name": "a.mp4"}])
        self.assertNotIn("new", [item["id"] for item in found["products"]])

    def test_runs_are_taken_up_in_the_order_they_were_accepted(self):
        self.add_video("a")
        self.add_video("b")
        self.track("a", 1)
        self.track("b", 2)
        self.kill_during_the_next_run()         # a had started, b had not
        self.drain()
        self.assertEqual(self.seen[1:], [("a", [1]), ("b", [2])])


class Order(Server):
    """A row that could not be closed decides nothing: the order of the requests does."""

    def test_a_row_left_open_is_not_replayed_over_newer_marks(self):
        self.add_video("a")
        self.track("a", 1)
        with no_close():
            self.drain()
        self.track("a", 2)
        self.drain()
        self.restart()
        self.drain()
        self.assertEqual((self.marked("a"), self.seen), ([2], [("a", [1]), ("a", [2])]))
        self.assertEqual(request_book.book().open(), [])

    def test_nor_is_it_when_the_newer_row_could_not_be_closed_either(self):
        self.add_video("a")
        self.track("a", 1)
        with no_close():
            self.drain()
            self.track("a", 2)
            self.drain()
        self.restart()
        self.drain()
        self.assertEqual((self.marked("a"), len(self.seen)), ([2], 2))
        self.assertEqual(request_book.book().open(), [])

    def test_a_done_request_closes_the_older_open_rows_of_its_job_at_once(self):
        self.add_video("a")
        self.track("a", 1)
        with no_close():
            self.drain()
        self.track("a", 2)
        self.drain()
        self.assertEqual(request_book.book().open(), [])


class RealRun(Server):
    def setUp(self):
        real = job_runs.run_job
        super().setUp()
        rig = {"frames": [{"joints": {}}] * MEDIA["frameCount"], "method": "RTMPose-m", "cuts": []}

        def export(where, *args, ready=None, **kwargs):
            (where / "rig.json").write_text(json.dumps(rig))
            (where / "skeleton.moho").write_text("moho")

        count = MEDIA["frameCount"]
        pose = ([{}] * count, [0] * count, [], [], ["tracked"] * count, [None] * count)
        for module, name, stand_in in ((job_runs, "run_job", real), (job_runs, "subject_pose", lambda *args, **kwargs: pose),
                               (job_runs, "export_rig", export), (run_files, "warm_motion", mock.Mock())):
            patch = mock.patch.object(module, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_number_of_the_request_is_saved_with_its_result(self):
        self.add_video("a")
        self.track("a", 1)
        [row] = request_book.book().open()
        self.drain()
        meta = json.loads((self.jobs / "a" / "meta.json").read_text())
        self.assertEqual(meta["appliedSeq"], row["seq"])


class Unusable(Server):
    """The book of requests is damaged, or cannot be opened or written: the server starts all the same."""

    def test_a_damaged_one_is_moved_aside_and_the_person_is_told(self):
        self.add_video("a")
        self.track("a", 1)
        request_book.book().path.write_bytes(b"not a database, " * 100)
        self.restart()
        [aside] = self.jobs.glob(".requests.damaged-*.db")
        self.assertIn("may be lost", self.get("outputs?view=list").get_json()["notice"])
        self.track("a", 2)
        self.drain()
        self.assertEqual(self.marked("a"), [2])

    def refused(self):
        self.restart()
        self.assertEqual(self.get("videos/a").status_code, 200)
        answer = self.client.post("/api/videos/a/track", headers=HOST, json={
            "mode": "subject", "by": "user", "anchors": [{"frame": 1, "points": [[9, 9]]}]})
        self.assertEqual((answer.status_code, answer.get_json()["error"]), (503, request_book.NOT_NOTED))
        self.assertEqual((self.queue, job_records.find_job("a")["status"]), ([], "ready"))
        folders = set(self.jobs.iterdir())
        answer = self.client.post("/api/videos", headers={**HOST, "X-Video-Name": "b.mp4"}, data=b"film")
        self.assertEqual(answer.status_code, 503)
        self.assertEqual(set(self.jobs.iterdir()), folders)
        self.assertIn("cannot write the request book", self.get("outputs?view=list").get_json()["notice"])

    def test_one_that_cannot_be_opened_refuses_every_request(self):
        self.add_video("a")
        request_book.book().path.mkdir()
        self.refused()

    def test_one_that_cannot_be_written_refuses_every_request(self):
        self.add_video("a")
        request_book.book().forget(request_book.book().add("run", "a", {}))     # the file is there
        with read_only():
            self.refused()


class Reused(Server):
    def done_by_a_build(self):
        made = self.start(1).get_json()
        self.drain()
        return made["people"][0]["job"]

    def reuse(self, job_id):
        return job_line.scene_builds.host.reuse(job_id, 1, [5, 5], None)

    def test_a_person_made_by_another_version_tracker_or_model_is_made_again(self):
        job_id = self.done_by_a_build()
        self.assertTrue(self.reuse(job_id))
        for patch in (mock.patch.object(run_files, "MOTION_VERSION", "motion-next"),
                      mock.patch.object(run_files.job_cache, "CACHE_VERSION", -1),
                      mock.patch.object(run_files, "tracker_name", lambda: "another"),
                      mock.patch.dict(job_records.os.environ, {"CLIP2RIG_FAB_MODEL": "another"})):
            with patch:
                self.assertFalse(self.reuse(job_id))

    def test_spares_that_no_longer_match_are_dropped_at_start(self):
        made = self.start(1, 2).get_json()
        self.drain(1)
        self.client.delete(f"/api/scene-builds/{made['id']}", headers=HOST, json={"by": "user"})
        spare = self.scenes / "builds" / "spare" / "vid.json"
        self.restart()
        self.assertTrue(spare.is_file())
        with mock.patch.object(run_files, "MOTION_VERSION", "motion-next"):
            self.restart()
        self.assertFalse(spare.is_file())


class Randomized(Server):
    """Accept, finish, kill, restart, cancel, throw away and run again, in any order."""

    def test_every_accepted_request_ends_exactly_once_in_order(self):
        for seed in range(60):
            with self.subTest(seed=seed):
                self.one(random.Random(seed))

    def one(self, rng):
        starts, accepted = {}, set()
        begin = ledger.Ledger.start

        def began(book, request_id):
            row = book.get(request_id)
            starts.setdefault(row["owner"], []).append(row["seq"])
            return begin(book, request_id)

        def watch():        # every end of an open row, written down by the database itself
            request_book.book().forget(request_book.book().add("run", "nobody", {}))
            with sqlite3.connect(request_book.book().path) as db:
                db.execute("CREATE TABLE ends (id TEXT)")
                db.execute("CREATE TRIGGER ended AFTER UPDATE OF state ON request WHEN NEW.state IN "
                           "('done','cancelled') AND OLD.state NOT IN ('done','cancelled') "
                           "BEGIN INSERT INTO ends VALUES (NEW.id); END")

        def ends():
            with sqlite3.connect(request_book.book().path) as db:
                return Counter(row[0] for row in db.execute("SELECT id FROM ends"))

        request_book.book().path.unlink(missing_ok=True)     # each seed starts with nothing asked
        watch()
        self.queue.clear()
        job_line.queued_runs.clear()
        names = [f"v{rng.randrange(10 ** 9)}" for _ in range(3)]
        for name in names:
            self.add_video(name, tracked=True)

        def rows(where=""):         # read past the ledger's own queries: they are what is judged
            return request_book.book()._run(f"SELECT * FROM request {where}", rows=True)

        def note():
            accepted.update(row["id"] for row in rows())

        def ask():
            name, kind = rng.choice(names), rng.choice(("marks", "marks", "points"))
            if job_records.get_job(name)["status"] not in ("ready", "complete"):
                return
            if kind == "marks":
                self.track(name, rng.randrange(MEDIA["frameCount"]))
            else:
                version = self.get(f"videos/{name}/corrections").get_json()["version"]
                self.post(f"videos/{name}/corrections",
                          {"version": version, "drawings": [{"frame": 1, "joint": "nose", "point": [1, 1]}]})

        def finish():
            if self.queue:
                self.meanwhile = (lambda: (ask(), note())) if rng.random() < .3 else None
                self.drain(1)
                self.meanwhile = None

        def kill():
            if self.queue:
                self.kill_during_the_next_run()

        def cancel():
            tickets = [t for t in job_line.queued_runs.values() if not (t.done or t.is_set() or t.started)]
            if tickets:
                rng.choice(tickets).set()

        def answer_stopped():
            rows = request_book.book().stopped()
            if not rows:
                return
            row = rng.choice(rows)
            if rng.random() < .5:
                self.client.delete(f"/api/requests/{row['id']}", headers=HOST)
            else:
                self.client.post(f"/api/requests/{row['id']}", headers=HOST)

        def close_fails():
            with no_close():
                finish()

        def unwritable():
            name = rng.choice(names)
            queued = len(self.queue)
            with read_only():
                if job_records.find_job(name)["status"] in ("ready", "complete"):
                    answer = self.client.post(f"/api/videos/{name}/track", headers=HOST, json={
                        "mode": "subject", "by": "user", "anchorsVersion": self.get(f"videos/{name}").get_json()
                        ["anchorsVersion"], "anchors": [{"frame": 3, "points": [[9, 9]]}]})
                    self.assertEqual(answer.status_code, 503, answer.get_json())
            self.assertEqual(len(self.queue), queued)

        def damaged():
            if rng.random() < .3:       # rarer: it takes everything asked so far with it
                request_book.book().path.write_bytes(b"not a database, " * 100)
                self.restart()
                accepted.clear()
                watch()

        with mock.patch.object(ledger.Ledger, "start", began):
            for _ in range(40):
                rng.choice((ask, ask, finish, finish, close_fails, kill, self.restart, cancel, answer_stopped,
                            unwritable, damaged))()
                note()
            for _ in range(10):
                self.restart()
                self.drain()
                note()
        self.assertEqual(rows("WHERE state IN ('waiting','started')"), [])
        counted = ends()
        for request_id in accepted:
            row = request_book.book().get(request_id)
            self.assertIn(row["state"], ("done", "cancelled", "stopped"), row)
            self.assertEqual(counted[request_id], 0 if row["state"] == "stopped" else 1, row)
            if row["state"] == "stopped":
                self.assertEqual(row["reason"], ledger.CUT_SHORT, row)    # nothing was refused
                self.assertTrue(row["body"]["payload"] and row["reason"], row)
        for row in request_book.book().stopped():
            meta = json.loads((self.jobs / row["owner"] / "meta.json").read_text())
            name = "appliedPoints" if ledger.points_only(row) else "appliedSeq"
            self.assertEqual(request_book.stopped_view(row).get("outdated", False), row["seq"] < (meta.get(name) or 0))
        for owner, order in starts.items():
            self.assertEqual(order, sorted(order), owner)
        for row in request_book.book().stopped():
            request_book.book().cancel(row["id"])


class QueueAnswers(Server):
    """An answer of the queue (or a point) whose run found the card held, or was killed, is not lost."""
    QUEUE = {"visible_ratio": .5, "round": 0, "tasks": [
        {"id": "t1", "kind": "pick", "frame": 2, "start": 2, "end": 3, "candidates": [{"index": 0, "box": [1, 1, 20, 40]}]},
        {"id": "t2", "kind": "look", "frame": 3, "start": 3, "end": 4, "candidates": [], "window": [0, 0, 1],
         "size": [8, 8]}], "checks": [
        {"id": "c1", "kind": "check", "frame": 0, "anchor": 0, "candidates": []}]}

    def setUp(self):
        super().setUp()
        self.held = False
        patch = mock.patch.object(job_runs.agent_queue, "cached", return_value=self.QUEUE)
        patch.start()
        self.addCleanup(patch.stop)

    def tracked(self, job, mode, marks, stages, *rest):
        if self.held:
            return job_runs.run_failed(job, stages, job_runs.CARD_FULL)
        return super().tracked(job, mode, marks, stages, *rest)

    def fail_run(self, path, payload):
        self.held = True
        self.post(path, payload)
        self.drain()
        self.held = False
        self.restart()
        [left] = self.stopped("a")
        return left

    def anchors(self):
        return {a["frame"]: a for a in self.get("videos/a").get_json()["subjectAnchors"]}

    def test_a_pick_and_a_look_point_are_kept_and_repeated_with_their_box(self):
        self.add_video("a", tracked=True)
        look = {"point": [4, 4], "size": [8, 8]}
        left = self.fail_run("videos/a/agent", {"answers": {"t1": 0, "t2": look}})
        self.assertEqual((left["by"], left["repeat"]), ("agent", f"run-again a {left['id']}"))
        self.post(f"requests/{left['id']}", {"by": "agent"})
        self.drain()
        self.assertEqual(self.seen[-1], ("a", [0, 2, 3]))
        self.assertEqual(self.stopped("a"), [])

    def test_a_wrong_is_kept_with_the_shot_it_closed(self):
        self.add_video("a", tracked=True)
        job_records.jobs["a"]["subjectAnchors"] = [{"frame": 0, "points": [[1, 1]], "auto": True},
                                              {"frame": 5, "points": [[2, 2]]}]
        job_records.save_meta(job_records.jobs["a"])
        with mock.patch.object(anchor_rules, "wrong_shots", return_value=[[0, 4]]):
            left = self.fail_run("videos/a/agent", {"answers": {"c1": "wrong"}})
        self.assertEqual(job_records.find_job("a")["absentShots"], [[0, 4]])
        self.post(f"requests/{left['id']}", {"by": "agent"})
        self.drain()
        self.assertEqual(self.seen[-1], ("a", [5]))

    def test_a_persons_mark_and_points_are_listed_as_theirs(self):
        self.add_video("a", tracked=True)
        job = self.get("videos/a").get_json()
        left = self.fail_run("videos/a/track", {"mode": "subject", "by": "user", "anchorsVersion": job["anchorsVersion"],
                                            "anchors": [{"frame": 2, "points": [[9, 9]]}]})
        self.assertEqual(left["by"], "user")
        self.assertIn("ask", left)
        self.assertNotIn("repeat", left)

    def test_joint_points_of_a_run_killed_twice_are_listed_with_their_author(self):
        """Applying points needs no card: only the server ending leaves them unrun."""
        points = [{"frame": 1, "joint": "nose", "joints": {"nose": [1, 1]}, "point": [1, 1]}]
        for by in ("agent", "user"):
            self.add_video("a", tracked=True)
            version = self.get("videos/a/corrections").get_json()["version"]
            self.post("videos/a/corrections", {"version": version, "drawings": points, "by": by})
            for _ in range(2):
                self.kill_during_the_next_run()
            [left] = self.stopped("a")
            self.assertEqual((left["by"], "repeat" in left, "ask" in left), (by, by == "agent", by == "user"))
            self.client.delete(f"/api/requests/{left['id']}", headers=HOST)

    def test_answers_of_a_killed_run_are_run_at_the_next_start(self):
        self.add_video("a", tracked=True)
        self.post("videos/a/agent", {"answers": {"t1": 0}})
        self.kill_during_the_next_run()
        self.drain()
        self.assertEqual(self.seen[-1], ("a", [0, 2]))
        self.assertEqual(self.stopped("a"), [])

    def held_run(self, payload, caller=None):
        self.held = True
        self.assertEqual(track_api.start_track("a", payload, caller)[1], 202)
        self.drain()
        self.held = False
        self.restart()
        return self.stopped("a")[-1]

    def refused(self, left, **sent):
        for method in (self.client.post, self.client.delete):
            answer = method(f"/api/requests/{left['id']}", headers=HOST, **sent)
            self.assertEqual(answer.status_code, 403, answer.get_json())

    def test_a_persons_answer_that_only_takes_away_is_theirs_and_the_server_keeps_an_agent_off_it(self):
        self.add_video("a", tracked=True)
        left = self.held_run({"mode": "subject", "by": "user", "anchors": []}, "user")
        self.assertEqual((left["by"], "ask" in left, "repeat" in left), ("user", True, False))
        self.refused(left)
        self.refused(left, json={"by": "agent"})
        self.assertEqual([row["id"] for row in self.stopped("a")], [left["id"]])
        answer = self.client.delete(f"/api/requests/{left['id']}", headers={**HOST, "Origin": "http://127.0.0.1"})
        self.assertEqual(answer.status_code, 200, answer.get_json())

    def test_an_agent_sending_the_same_does_not_take_a_persons_request_over(self):
        self.add_video("a", tracked=True)
        payload = {"mode": "subject", "anchors": [{"frame": 2, "points": [[9, 9]]}]}
        left = self.held_run({**payload, "by": "user"}, "user")
        # it would take away stored marks the person's waiting request takes away: not an agent's to do
        self.assertEqual(track_api.start_track("a", {**payload, "by": "agent"}, "agent")[1], 409)
        self.assertIn(left["id"], [row["id"] for row in self.stopped("a")])

    def test_an_old_row_is_a_persons_when_its_sender_is_not_known(self):
        self.add_video("a", tracked=True)
        for kind, body, by in (("run", {"payload": {"by": anchor_rules.AUTHORED, "anchors": []}}, "user"),
                               ("run", {"payload": {"by": "agent", "anchors": []}}, "agent"),
                               ("run", {"payload": {}}, "user"), ("corrections", {"payload": {}}, "user"),
                               ("corrections", {"payload": {}, "by": "agent"}, "agent")):
            row = request_book.book().add(kind, "a", body)
            request_book.book().stop(row, ledger.CUT_SHORT)
            self.assertEqual(self.stopped("a")[-1]["by"], by, body)
            request_book.book().cancel(row)

    def test_an_older_answer_says_that_a_newer_one_was_given_for_its_frame(self):
        self.add_video("a", tracked=True)
        first = self.fail_run("videos/a/agent", {"answers": {"t1": 0}})
        self.assertNotIn("newer answer", first["reason"])
        for answers in ({"t2": {"point": [4, 4], "size": [8, 8]}}, {"t1": "skip", "t2": {"point": [5, 5], "size": [8, 8]}}):
            job_records.jobs.clear()         # the failed job is read from its files again
            self.held = True
            with mock.patch.object(request_book, "replace_stopped"):
                self.post("videos/a/agent", {"answers": answers})
                self.drain()
            self.held = False
        rows = {row["id"]: row["reason"] for row in self.stopped("a")}
        self.assertNotIn("newer answer", rows.pop(first["id"]))           # another frame
        older, newer = rows.values()
        self.assertRegex(older, r"newer answer.*\d\d:\d\d")
        self.assertNotIn("newer answer", newer)

    def test_the_scene_names_what_is_left_of_its_members(self):
        self.add_video("a", tracked=True)
        left = self.fail_run("videos/a/agent", {"answers": {"t1": 0}})
        self.assertEqual(request_book.left_runs([{"job": "a", "label": "Ann"}]),
                         [{"name": "Ann", "job": "a", **left}])


class Card(unittest.TestCase):
    def test_what_is_not_known_is_not_blamed_on_another_program(self):
        self.assertIn("not clear", job_runs.CARD_UNSURE)
        self.assertNotIn("Close Moho", job_runs.CARD_UNSURE)


if __name__ == "__main__":
    unittest.main()

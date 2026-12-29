"""A file that cannot be read, or one operation that fails, never loses a person's mark."""

import contextlib
import errno
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, run_files, check_runs, job_runs,
)
from clip2rig import atomic, ledger, reading

HOST = {"Host": "127.0.0.1"}
MEDIA = {"width": 320, "height": 200, "fps": 10., "frameCount": 60}
MARK = {"frame": 0, "points": [[50., 100.]]}
OTHER, OWN = "1" * 32, "2" * 32          # scenes of {alpha, beta} and of {gamma, delta}
FILE_EVENTS = ("open", "os.rename", "os.remove", "os.mkdir", "os.listdir", "os.scandir", "sqlite3.connect",
               "tempfile.mkstemp")
fault = {}          # {root, at, seen, events} while armed


def _inject(event, args):
    if not fault or event not in FILE_EVENTS or not args or not str(args[0]).startswith(fault["root"]):
        return
    fault["seen"] += 1
    fault["events"].append((event, str(args[0])[len(fault["root"]):]))
    if fault["seen"] == fault["at"]:
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(args[0]))


sys.addaudithook(_inject)


def export(folder, *args, ready=None, **kwargs):
    if ready:
        ready()
    atomic.write_text(folder / "rig.json", json.dumps({"frames": [], "cuts": []}))
    atomic.write_text(folder / "skeleton.moho", "moho")


class Track(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        for target, name, value in (
                (webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes), (job_records, "jobs", {}),
                (job_runs, "export_rig", export), (run_files, "warm_motion", mock.Mock()),
                (check_runs, "check_outputs", mock.Mock()),
                (job_runs, "subject_pose", mock.Mock(return_value=([], None, [], [], None, None))),
                (job_line.executor, "submit", lambda run, *args: run(*args))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()
        self.make()

    def make(self):
        shutil.rmtree(self.jobs, ignore_errors=True)
        shutil.rmtree(self.scenes, ignore_errors=True)
        job_records.jobs.clear()
        for name in ("alpha", "beta", "gamma", "delta"):
            (self.jobs / name).mkdir(parents=True)
            (self.jobs / name / "preview.mp4").write_bytes(b"")
            self.write(self.jobs / name / "meta.json", {"id": name, "name": name, "media": MEDIA})
        for scene, members in ((OTHER, ("alpha", "beta")), (OWN, ("gamma", "delta"))):
            self.write(self.scenes / f"{scene}.json", {"id": scene, "name": scene[:2], "createdAt": 0, "members": [
                {"id": f"P{n}", "job": job, "label": job} for n, job in enumerate(members, 1)]})

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")

    def cast(self, name, scene=OTHER):
        return self.scenes / f"{scene}.cast" / name

    def track(self):
        return self.client.post("/api/videos/gamma/track", headers=HOST,
                                json={"mode": "subject", "anchors": [MARK], "by": "user"})

    def rows(self):
        return [(row["state"], row["reason"]) for row in
                [*request_book.book().open(), *request_book.book().stopped()] if row["owner"] == "gamma"]

    def stored(self):
        meta = json.loads((self.jobs / "gamma" / "meta.json").read_text(encoding="utf-8"))
        return [anchor["frame"] for anchor in meta.get("subjectAnchors") or []]

    def assert_tracked(self):
        job = job_records.jobs["gamma"]
        self.assertEqual((job["status"], job.get("error"), self.stored(), self.rows()),
                         ("complete", None, [0], []))

    def assert_kept(self):
        job = job_records.jobs["gamma"]
        self.assertNotEqual(job["status"], "running")
        self.assertEqual([state for state, _ in self.rows()], ["stopped"])
        return self.rows()[0][1]


@contextlib.contextmanager
def forbidden(path):
    real = Path.read_text

    def read(found, *args, **kwargs):
        if found == path:
            raise PermissionError(errno.EACCES, "Permission denied", str(found))
        return real(found, *args, **kwargs)
    with mock.patch.object(Path, "read_text", read):
        yield


class Reach(Track):
    """Only the files of a scene that holds the job can stop its run."""

    def test_a_damaged_answer_of_another_scene(self):
        self.write(self.cast("point.json"), "{")
        self.write(self.cast("not-here.json", OWN), {"gamma": [[0, 60]]})
        self.assertEqual(self.track().status_code, 202)
        self.assert_tracked()
        self.assertEqual(json.loads(self.cast("not-here.json", OWN).read_text()), {"gamma": []})
        self.assertEqual(self.cast("point.json").read_text(), "{")

    def test_an_unreadable_file_of_another_scene(self):
        for path in (self.scenes / f"{OTHER}.json", self.cast("not-here.json"), self.cast("point.json")):
            with self.subTest(path.name):
                self.make()
                self.write(self.cast("not-here.json"), {})
                self.write(self.cast("point.json"), {})
                with forbidden(path), self.assertLogs(level=logging.WARNING):
                    self.assertEqual(self.track().status_code, 202)
                self.assert_tracked()


class BeforeSaving(Track):
    def test_an_unreadable_answer_keeps_the_request(self):
        for name in ("not-here.json", "point.json"):
            with self.subTest(name):
                self.make()
                self.write(self.cast(name, OWN), {})
                with forbidden(self.cast(name, OWN)):
                    self.assertEqual(self.track().status_code, 202)
                self.assertIn(name, self.assert_kept())
                self.assertFalse((self.jobs / "gamma" / "rig.json").exists())


class AfterSaving(Track):
    def test_a_step_that_fails_is_shown_and_the_rest_run(self):
        self.write(self.cast("not-here.json", OWN), {"gamma": [[0, 60]]})
        with mock.patch.object(job_runs, "mark_overruled", side_effect=OSError("disk")):
            self.assertEqual(self.track().status_code, 202)
        self.assert_tracked()
        self.assertEqual(json.loads(self.cast("not-here.json", OWN).read_text()), {"gamma": []})
        job_records.jobs.clear()         # said after a restart too
        self.assertIn("Run this video again", job_views.info_for(job_records.find_job("gamma"))["sceneWarning"])
        self.track()
        self.assertNotIn("sceneWarning", job_views.info_for(job_records.find_job("gamma")))

    def test_a_step_that_protects_nothing_fails_quietly(self):
        with mock.patch.object(run_files, "warm_motion", side_effect=RuntimeError("x")):
            self.assertEqual(self.track().status_code, 202)
        self.assert_tracked()
        self.assertNotIn("sceneWarning", job_views.info_for(job_records.jobs["gamma"]))


class NeverLeftRunning(Track):
    def test_an_answer_that_cannot_be_built_still_queues_the_run(self):
        real = job_views.info_for
        with mock.patch.object(job_views, "info_for", side_effect=[OSError("x"), real]):
            self.track()
        self.assert_tracked()

    def test_a_run_that_cannot_start(self):
        with mock.patch.object(job_runs, "stages_of", side_effect=OSError("x")):
            self.track()
        self.assert_kept()


class LastingFailure(unittest.TestCase):
    def reads(self, path, code=errno.EIO):
        """How many times a read that keeps failing is tried."""
        work = mock.Mock(side_effect=OSError(code, os.strerror(code)))
        with self.assertRaises(OSError):
            reading.retried(work, path)
        return work.call_count

    def test_a_file_that_just_failed_is_tried_once(self):
        with mock.patch.object(reading.time, "sleep"), mock.patch.dict(reading._failed, clear=True):
            self.assertEqual([self.reads("a"), self.reads("a"), self.reads("b")], [4, 1, 4])
            later = reading.time.monotonic() + reading.REMEMBERED + 1
            with mock.patch.object(reading.time, "monotonic", return_value=later):
                self.assertEqual(self.reads("a"), 4)

    def test_a_file_that_reads_again_is_forgotten(self):
        with mock.patch.object(reading.time, "sleep"), mock.patch.dict(reading._failed, clear=True):
            self.reads("a")
            self.assertEqual(reading.retried(lambda: "read", "a"), "read")
            self.assertEqual(self.reads("a"), 4)


class RequestBook(unittest.TestCase):
    def test_a_book_that_cannot_be_looked_at_is_unavailable(self):
        book = ledger.Ledger(tempfile.gettempdir())
        with mock.patch.object(Path, "exists", side_effect=OSError(errno.EIO, "x")), \
                self.assertLogs(ledger.log, "ERROR"):
            with self.assertRaises(ledger.Unavailable):
                book.get("x")
            self.assertEqual((book.open(), book.start("x")), ([], False))
        ledger.BROKEN.discard(book.path)


class Sweep(Track):
    def test_one_failure_at_any_file_operation_loses_nothing(self):
        def run(at):
            self.make()
            self.write(self.cast("not-here.json", OWN), {"gamma": [[0, 60]]})
            fault.update(root=str(self.root), at=at, seen=0, events=[])
            try:
                return self.track().status_code
            except OSError:
                return 500
            finally:
                events.append(fault["events"][at - 1] if 0 < at <= fault["seen"] else None)
                fault.clear()

        events, lost, failed, silent = [], [], [], []
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        with mock.patch.dict(webapp.app.config, PROPAGATE_EXCEPTIONS=False):
            run(0)
            fault.update(root=str(self.root), at=0, seen=0, events=[])
            self.make()
            fault.update(seen=0, events=[])
            self.write(self.cast("not-here.json", OWN), {"gamma": [[0, 60]]})
            fault.update(seen=0, events=[])
            self.track()
            total = fault["seen"]
            fault.clear()
            for at in range(1, total + 1):
                code, job = run(at), job_records.jobs.get("gamma")
                at_what = (at, events[-1], code)
                status = job["status"] if job else None
                if code != 202:         # refused to its sender: nothing was accepted, or it is in the book
                    if status == "running":
                        lost.append(at_what)
                    continue
                kept = [state for state, _ in self.rows()]
                saved = (self.jobs / "gamma" / "rig.json").is_file()
                if status == "running" or self.stored() != [0] and kept != ["stopped"]:
                    lost.append(at_what)
                elif saved and (job.get("error") or status != "complete"):
                    failed.append(at_what)
                elif self.stored() == [0] and json.loads(
                        self.cast("not-here.json", OWN).read_text()) != {"gamma": []} \
                        and "unfinished" not in job:
                    silent.append(at_what)
        self.assertGreater(total, 30)
        self.assertEqual((total, lost, failed, silent), (total, [], [], []))


if __name__ == "__main__":
    unittest.main()

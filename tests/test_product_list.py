"""GET /api/products keeps what it derives from files under their stamps: the answer is the
same as a fresh one after every change, and an unchanged job is not read again."""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import (
    webapp, job_records, request_book, job_views, run_files, camera_jobs, motion_docs, job_runs, products_api,
    builds_api,
)
from clip2rig.pose import head_mark

SCENE = "c" * 32
MEDIA = {"width": 320, "height": 200, "fps": 10., "frameCount": 60}
opened = None       # while a list: the files and databases opened, the folders listed


def hook(event, args):
    if opened is not None and event in ("open", "os.scandir", "os.listdir", "sqlite3.connect"):
        opened.append((event, str(args[0]) if args else ""))


sys.addaudithook(hook)


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        self.jobs.mkdir()
        self.scenes.mkdir()
        self.memory = {}
        for module, name, value in ((webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes), (job_records, "jobs", self.memory)):
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.forget()
        for number, name in enumerate(("alpha", "beta", "gamma")):
            self.add(name, createdAt=100 + number)
        self.write(self.scenes / f"{SCENE}.json", {"id": SCENE, "name": "n", "createdAt": 1, "members": [
            {"id": "P1", "job": "alpha", "label": "A"}, {"id": "P2", "job": "beta", "label": "B"}]})

    def forget(self):
        job_views.listed.clear()

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        job_records.atomic.write_text(path, json.dumps(data))

    def add(self, name, **meta):
        folder = self.jobs / name
        folder.mkdir()
        (folder / "preview.mp4").write_bytes(b"not read")
        self.write(folder / "meta.json", {"id": name, "name": name, "media": MEDIA, **meta})

    def change(self, job, **fields):
        path = self.jobs / job / "meta.json"
        self.write(path, {**json.loads(path.read_text()), **fields})

    def answer(self):
        with webapp.app.app_context():
            return webapp.app.json.response(job_views.list_products()).get_data(as_text=True)

    def listed(self):
        """The kept answer, after proving that a fresh one is the same."""
        kept = self.answer()
        self.forget()
        fresh = self.answer()
        self.assertEqual(kept, fresh)
        return {item["id"]: item for item in json.loads(kept)["products"]}

    def check(self, change):
        self.answer()
        self.answer()
        change()
        return self.listed()


class Changes(Base):
    def test_rename_shows_on_the_next_call(self):
        found = self.check(lambda: self.change("alpha", name="new name"))
        self.assertEqual(found["alpha"]["name"], "new name")

    def test_finished_run_shows(self):
        def run():
            (self.jobs / "alpha" / "rig.json").write_text("{}")
            (self.jobs / "alpha" / "skeleton.moho").write_text("")
        self.assertEqual(self.check(run)["alpha"]["status"], "complete")

    def test_persons_answer_shows(self):
        path = self.scenes / f"{SCENE}.cast" / "not-here.json"
        self.assertEqual(self.check(lambda: self.write(path, {"alpha": [[0, 5]]}))["alpha"]["notHere"], [[0, 5]])
        self.assertEqual(self.check(lambda: self.write(path, {"alpha": [[0, 9]]}))["alpha"]["notHere"], [[0, 9]])

    def test_scene_put_in_the_bin_and_back(self):
        self.write(self.scenes / f"{SCENE}.cast" / "not-here.json", {"alpha": [[0, 5]]})
        mark = self.scenes / f"{SCENE}.removed"
        self.assertNotIn("notHere", self.check(lambda: mark.write_text("1"))["alpha"])
        self.assertIn("notHere", self.check(mark.unlink)["alpha"])

    def test_deletion_and_restore(self):
        mark = self.jobs / "alpha" / "removed"
        self.assertNotIn("alpha", self.check(lambda: mark.write_text("1")))
        self.assertIn("alpha", self.check(mark.unlink))

    def test_folder_gone_and_restored_with_other_content(self):
        kept = self.root / "kept"
        shutil.copytree(self.jobs / "alpha", kept)
        self.assertNotIn("alpha", self.check(lambda: shutil.rmtree(self.jobs / "alpha")))
        meta = json.loads((kept / "meta.json").read_text())
        (kept / "meta.json").write_text(json.dumps({**meta, "name": "older"}))
        self.assertEqual(self.check(lambda: kept.rename(self.jobs / "alpha"))["alpha"]["name"], "older")

    def test_meta_rewritten_in_place(self):
        path = self.jobs / "alpha" / "meta.json"
        found = self.check(lambda: path.write_text(path.read_text().replace('"alpha"}', '"a"}').replace(
            '"name": "alpha"', '"name": "in place"')))
        self.assertEqual(found["alpha"]["name"], "in place")

    def test_new_job_shows(self):
        self.assertIn("delta", self.check(lambda: self.add("delta")))

    def test_puppet_movie_added_set_aside_and_removed(self):
        folder = self.jobs / "alpha"
        self.assertIn("puppetUrl", self.check(lambda: (folder / "puppet.mp4").write_text("m"))["alpha"])
        aside = folder / "replaced" / "1"

        def move():
            aside.mkdir(parents=True)
            (folder / "puppet.mp4").rename(aside / "puppet.mp4")
        self.assertTrue(self.check(move)["alpha"]["puppetSetAside"])
        self.assertNotIn("puppetSetAside", self.check((aside / "puppet.mp4").unlink)["alpha"])

    def test_head_note_shows_and_goes(self):
        path = self.jobs / "alpha" / head_mark.FILE
        note = {"marks": [], "history": [], "dropped": "gone"}
        self.assertEqual(self.check(lambda: self.write(path, note))["alpha"]["headSizeNote"], "gone")
        self.assertNotIn("headSizeNote", self.check(path.unlink)["alpha"])

    def test_stopped_request_shows_and_goes(self):
        row = request_book.book().add("run", "alpha", {"payload": {}})
        self.assertNotIn("stopped", self.listed()["alpha"])
        found = self.check(lambda: request_book.book().stop(row, "why"))
        self.assertEqual(found["alpha"]["stopped"][0]["reason"], "why")
        self.assertNotIn("stopped", self.check(lambda: request_book.book().cancel(row))["alpha"])

    def test_media_read_from_the_preview_again_when_it_changes(self):
        self.change("alpha", media=None)
        with mock.patch.object(job_records, "video_info",
                               lambda path: {**MEDIA, "frameCount": path.stat().st_size}), mock.patch.object(camera_jobs, "video_info",
                               lambda path: {**MEDIA, "frameCount": path.stat().st_size}), mock.patch.object(products_api, "video_info",
                               lambda path: {**MEDIA, "frameCount": path.stat().st_size}):
            found = self.check(lambda: (self.jobs / "alpha" / "preview.mp4").write_bytes(b"123"))
        self.assertEqual(found["alpha"]["media"]["frameCount"], 3)

    def test_old_anchor_gets_its_mark_once_the_cache_says_so(self):
        folder = self.jobs / "alpha"
        self.change("alpha", subjectAnchors=[{"frame": 0, "points": [[5., 5.]]}])
        (folder / "cache").mkdir()
        motion_docs.content_digest(folder / "preview.mp4")
        found = self.check(lambda: job_runs.JobCache(folder / "preview.mp4").save_main_subject(0, [0, 0, 10, 10]))
        self.assertTrue(found["alpha"]["subjectAnchors"][0]["auto"])

    def test_job_in_memory_is_answered_from_memory(self):
        self.answer()
        self.memory["alpha"] = {"id": "alpha", "name": "alpha", "status": "running", "progress": .1,
                                "createdAt": 100, "media": MEDIA}
        self.assertEqual(self.listed()["alpha"]["status"], "running")
        self.memory["alpha"]["progress"] = .5
        self.assertEqual(self.listed()["alpha"]["progress"], .5)


class Cost(Base):
    def test_nothing_of_an_unchanged_job_is_read_again(self):
        global opened
        self.write(self.scenes / f"{SCENE}.cast" / "not-here.json", {"alpha": [[0, 5]]})
        request_book.book().add("run", "alpha", {"payload": {}})
        self.answer()
        self.answer()
        opened = []
        self.answer()
        events, opened = opened, None
        self.assertEqual([event for event in events if event[0] != "sqlite3.connect"], [])
        self.assertEqual(len(events), 1, "one look at the requests for the whole list")

    def test_only_the_changed_job_is_read(self):
        global opened
        self.answer()
        self.change("beta", name="x")
        opened = []
        self.answer()
        events, opened = opened, None
        read = {Path(path).parent.name for event, path in events if event == "open"}
        self.assertEqual(read, {"beta"})

    def test_memory_holds_no_more_than_the_jobs_there_are(self):
        self.answer()
        for name in ("alpha", "beta"):
            shutil.rmtree(self.jobs / name)
        self.answer()
        self.assertEqual(job_views.listed.jobs(), {"gamma"})


class Start(Base):
    def test_the_list_is_read_before_the_first_visitor(self):
        with mock.patch.dict(os.environ, {"WERKZEUG_RUN_MAIN": "true", "CLIP2RIG_RELOAD": "1"}), \
                mock.patch.object(products_api.products.catalog, "entries", return_value=[]):
            builds_api.warm_lists().join(30)
        self.assertEqual(job_views.listed.jobs(), {"alpha", "beta", "gamma"})


class Together(Base):
    def test_a_job_deleted_while_it_is_read(self):
        self.add("old", createdAt=None)
        real = job_records.restore_main

        def restore(folder, *args):
            shutil.rmtree(folder)
            return real(folder, *args)

        with mock.patch.object(job_records, "restore_main", restore):
            self.assertGreater(job_records.disk_job("old", wait=False)["createdAt"], 0)

    def test_calls_at_the_same_time(self):
        for number in range(30):
            self.add(f"job{number}", createdAt=number)
        stop, failed = threading.Event(), []

        def ask():
            try:
                while not stop.is_set():
                    json.loads(self.answer())
            except Exception as error:      # reported by the test below
                failed.append(error)

        threads = [threading.Thread(target=ask) for _ in range(4)]
        for thread in threads:
            thread.start()
        try:
            for number in range(30):
                self.change(f"job{number}", name=f"new{number}")
                if number % 3 == 0:
                    shutil.rmtree(self.jobs / f"job{number}")
        finally:
            stop.set()
            for thread in threads:
                thread.join()
        self.assertEqual(failed, [])
        found = self.listed()
        self.assertEqual(found["job1"]["name"], "new1")
        self.assertNotIn("job0", found)


if __name__ == "__main__":
    unittest.main()

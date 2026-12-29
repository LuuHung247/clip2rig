"""Cached exports are a cache: of the current data only, within one size over all jobs, oldest use first."""

import contextlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Lock
from unittest import mock

from clip2rig.camera import service as camera_service
from clip2rig.interchange import quality_store, service


class Cache(unittest.TestCase):
    def setUp(self):
        made = tempfile.TemporaryDirectory()
        self.addCleanup(made.cleanup)
        self.root = Path(made.name) / "jobs" / "first" / "motion-exports" / "job"
        self.locks, self.stamp, self.fails = {}, "s1", False
        for patch in (mock.patch.object(service, "export_document", lambda *_: {"camera": None}),
                      mock.patch.object(service, "convert", self.convert),
                      mock.patch.object(service, "export_notes", lambda *_: ""),
                      mock.patch.object(service, "has_camera", lambda _: False),
                      mock.patch.object(service, "_stamp", lambda *_: self.stamp)):
            patch.start()
            self.addCleanup(patch.stop)

    def convert(self, _doc, _key, output, _camera):
        if self.fails:
            raise ValueError("boom")
        output.write_text(self.stamp)
        return output

    def export(self, stamp, key="json", held=None):
        self.stamp = stamp
        return service.cached_export(self.root, [], self.root, key,
                                     lambda path: self.locks.setdefault(str(path), Lock()), "v", held=held)

    def age(self, path, days):
        at = time.time() - days * 86400
        os.utime(path.parent.parent, (at, at))

    def versions(self, key="json", root=None):
        return sorted(p.parent.name for p in (root or self.root).glob(f"*/{key}-*"))

    def other_job(self, name):
        self.root = self.root.parents[2] / name / "motion-exports" / "job"
        return self.root

    def test_only_what_belongs_to_the_current_data_stays_whatever_the_format(self):
        self.export("s1", "bvh")
        self.export("s1")
        self.export("s2")
        self.assertEqual((self.versions(), self.versions("bvh")), (["s2"], []))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["s2"])

    def test_an_export_that_fails_sweeps_nothing(self):
        self.export("s1")
        self.fails = True
        with self.assertRaises(ValueError):
            self.export("s2")
        self.assertIn("s1", self.versions())

    def test_one_that_is_being_served_stays(self):
        held = []
        path = self.export("s1", held=held)
        self.export("s2")
        self.assertTrue(path.is_file())
        for lock in held:
            lock.__exit__(None, None, None)
        self.assertEqual(quality_store.held(), ())
        self.export("s2")
        self.assertFalse(path.exists())

    def test_all_jobs_together_stay_within_the_size_the_oldest_use_goes_first(self):
        first = self.root
        self.age(self.export("s1"), 3)
        second = self.other_job("b")
        self.age(self.export("s1"), 2)
        self.root = first
        self.export("s1")           # used again: now the younger of the two
        third = self.other_job("c")
        with mock.patch.object(service, "EXPORT_BYTES", 5):       # two files of two bytes
            self.export("s1")
        self.assertEqual([self.versions(root=r) for r in (first, second, third)], [["s1"], [], ["s1"]])

    def test_one_that_is_being_written_or_sent_is_not_removed_for_size(self):
        first = self.root
        held = []
        self.age(self.export("s1", held=held), 3)
        second = self.other_job("b")
        self.age(self.export("s1"), 2)
        [writing] = second.glob("s1/json-*")
        lock = self.locks[str(writing)]
        third = self.other_job("c")
        with lock, mock.patch.object(service, "EXPORT_BYTES", 0):
            self.export("s1")
        self.assertEqual([self.versions(root=r) for r in (first, second, third)], [["s1"]] * 3,
                         "what was just made is served even over the size")
        for hold in held:
            hold.__exit__(None, None, None)
        with mock.patch.object(service, "EXPORT_BYTES", 0):
            service.trim_exports(first.parents[2], lambda path: self.locks.setdefault(str(path), Lock()))
        self.assertEqual([self.versions(root=r) for r in (first, second, third)], [[]] * 3)

    def test_a_folder_swept_between_making_and_holding_is_made_again(self):
        real, swept = Path.mkdir, []

        def mkdir(path, *args, **kwargs):
            if path.name.startswith("json-") and not swept:
                swept.append(path)
                raise FileNotFoundError(path)
            return real(path, *args, **kwargs)

        with mock.patch.object(Path, "mkdir", mkdir):
            self.assertTrue(self.export("s1").is_file())
        self.assertTrue(swept)

    def test_a_camera_folder_swept_between_making_and_holding_is_made_again(self):
        real, swept = Path.mkdir, []

        def mkdir(path, *args, **kwargs):
            if path.name.startswith("camera-camera-json") and not swept:
                swept.append(path)
                raise FileNotFoundError(path)
            return real(path, *args, **kwargs)

        folder = self.root.parents[1]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "camera.json").write_text("{}")
        formats = {"camera-json": {"extension": ".json",
                                   "export": lambda _doc, output, _shot: output.write_text("x") and output}}
        with mock.patch.object(Path, "mkdir", mkdir), mock.patch.object(camera_service, "load_camera", lambda _: {"shots": []}):
            made = camera_service.cached_export(folder, "camera-json", None, formats,
                                                lambda path: self.locks.setdefault(str(path), Lock()))
        self.assertTrue(swept and made.is_file())

    def test_camera_exports_are_within_the_same_size(self):
        jobs = self.root.parents[2]
        for name, days in (("a", 3), ("b", 2)):
            made = jobs / name / "camera-exports" / "stamp" / "camera-json.json" / "done" / "x.json"
            made.parent.mkdir(parents=True)
            made.write_text("xx")
            at = time.time() - days * 86400
            os.utime(made.parent.parent, (at, at))
        with mock.patch.object(service, "EXPORT_BYTES", 2):
            service.trim_exports(jobs, lambda path: self.locks.setdefault(str(path), Lock()))
        self.assertEqual([(jobs / n / "camera-exports" / "stamp").exists() for n in "ab"], [False, True])

    def test_the_folder_is_held_while_it_is_written(self):
        def convert(_doc, _key, output, _camera):
            with self.assertRaises(BlockingIOError), quality_store.unused(output.parent.parent):
                pass
            output.write_text("x")
            return output

        with mock.patch.object(service, "convert", convert):
            self.export("s1")
        self.assertEqual(quality_store.held(), ())


if __name__ == "__main__":
    unittest.main()

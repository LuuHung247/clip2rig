import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest import mock

import numpy as np

import server
from clip2rig.web import webapp, job_records, run_files, motion_docs, scenes_api
from clip2rig import single_flight
from clip2rig.interchange import quality, service

CALLERS = 4


class Held:
    """A slow function: counts its runs and ends when told to."""

    def __init__(self, result=None, error=None):
        self.result, self.error, self.runs = result, error, 0
        self.begun, self.end = Event(), Event()

    def __call__(self, *args, **kwargs):
        self.runs += 1
        self.begun.set()
        self.end.wait(5)
        if self.error:
            raise self.error
        return self.result


def together(held, call):
    """call() from CALLERS threads, the last ones while the first is under way."""
    with ThreadPoolExecutor(CALLERS) as pool:
        first = pool.submit(call)
        held.begun.wait(5)
        rest = [pool.submit(call) for _ in range(CALLERS - 1)]
        for future in rest:     # none of them can end before the run does
            with unittest.TestCase().assertRaises(TimeoutError):
                future.result(.05)
        held.end.set()
        return [first, *rest]


class JoinTest(unittest.TestCase):
    def test_callers_at_once_share_one_run_and_nothing_is_kept(self):
        held = Held(result="made")
        results = [f.result() for f in together(held, lambda: single_flight.join("a", held))]
        self.assertEqual((results, held.runs), (["made"] * CALLERS, 1))
        single_flight.join("a", held)
        self.assertEqual(held.runs, 2)

    def test_an_error_reaches_everyone_and_the_next_call_runs_again(self):
        held = Held(error=KeyError("gone"))
        for future in together(held, lambda: single_flight.join("b", held)):
            with self.assertRaises(KeyError):
                future.result()
        self.assertEqual(held.runs, 1)
        self.assertEqual(single_flight.join("b", lambda: 3), 3)

    def test_other_keys_do_not_wait(self):
        held = Held()
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(single_flight.join, "c", held)
            held.begun.wait(5)
            self.assertEqual(single_flight.join("d", lambda: 4), 4)
            held.end.set()
            first.result()


def overtaken(held, first, later):
    """first() under way, then later(): the runs begun while the first is still held."""
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(first)
        held.begun.wait(5)
        held.begun.clear()
        two = pool.submit(later)
        held.begun.wait(1)      # set only by a run of its own
        runs = held.runs
        held.end.set()
        one.exception(), two.exception()
    return runs


class DocumentTest(unittest.TestCase):
    def asked(self, stamps, fresh=False):
        """Runs made for two calls, the second while the first is under way, with these data stamps."""
        held = Held(error=ValueError("stop here"))
        stamps = iter(stamps)
        with tempfile.TemporaryDirectory() as folder:
            target = {"members": [], "camera_dir": Path(folder), "store": Path(folder) / "quality"}
            with mock.patch.object(service, "export_document", held), \
                    mock.patch.object(service, "_stamp", lambda *_: next(stamps)):
                return overtaken(held, lambda: quality.current(target, version="v"),
                                 lambda: quality.current(target, version="v", fresh=fresh))

    def test_a_call_after_new_data_does_not_join_the_build_of_the_old(self):
        self.assertEqual(self.asked(["old", "new"]), 2)

    def test_a_fresh_build_does_not_join_one_under_way(self):
        self.assertEqual(self.asked(["same", "same"], fresh=True), 2)


    def test_the_motion_document_asked_for_at_once_is_built_once(self):
        held = Held(error=ValueError("stop here"))
        with tempfile.TemporaryDirectory() as folder:
            target = {"members": [], "camera_dir": Path(folder), "store": Path(folder) / "quality"}
            with mock.patch.object(service, "export_document", held):
                for future in together(held, lambda: quality.current(target, version="v")):
                    with self.assertRaises(ValueError):
                        future.result()
        self.assertEqual(held.runs, 1)

    def coverage(self, held, folders):
        """A function asking for the coverage of the scene named, its one rig read from folders[name]."""
        def scene(_scenes, name):
            return {"id": name, "members": [{"id": "P1", "job": "a"}]}

        patches = [mock.patch.object(job_records.scene_store, "load_scene", scene),
                   mock.patch.object(motion_docs, "owned_folders", lambda found: {"P1": folders[found["id"]]}),
                   mock.patch.object(job_records, "get_job", return_value={"status": "complete"}),
                   mock.patch.object(run_files.head_point, "read_raw", return_value={}),
                   mock.patch.object(scenes_api.place, "visible_frames", return_value=np.array([True, False])),
                   mock.patch.object(run_files, "served_motion", held), mock.patch.object(scenes_api, "served_motion", held)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return lambda name: webapp.app.test_client().get(f"/api/scenes/{name}/coverage",
                                                         headers={"Host": "127.0.0.1"})

    def rig(self, root, name, text="{}"):
        """A folder with a rig.json of a set time."""
        folder = Path(root) / name
        folder.mkdir(exist_ok=True)
        (folder / "rig.json").write_text(text)
        os.utime(folder / "rig.json", ns=(10 ** 18, 10 ** 18))
        return folder

    def test_coverage_asked_for_at_once_cleans_each_rig_once(self):
        held = Held(result={"frames": []})
        with tempfile.TemporaryDirectory() as root:
            ask = self.coverage(held, {"s": self.rig(root, "a")})
            answers = [f.result() for f in together(held, lambda: ask("s"))]
        self.assertEqual([a.status_code for a in answers], [200] * CALLERS, answers[0].data)
        self.assertEqual({a.get_json()["members"][0]["visible_ratio"] for a in answers}, {.5})
        self.assertEqual(held.runs, 1)

    def test_coverage_of_a_changed_rig_does_not_join_the_old_one(self):
        held = Held(result={"frames": []})
        with tempfile.TemporaryDirectory() as root:
            ask = self.coverage(held, {"s": self.rig(root, "a")})

            def later():
                self.rig(root, "a", '{"new": 1}')
                return ask("s")

            self.assertEqual(overtaken(held, lambda: ask("s"), later), 2)

    def test_coverage_of_two_jobs_with_rigs_of_one_time_and_size_is_not_shared(self):
        held = Held(result={"frames": []})
        with tempfile.TemporaryDirectory() as root:
            ask = self.coverage(held, {"s": self.rig(root, "a"), "t": self.rig(root, "b")})
            self.assertEqual(overtaken(held, lambda: ask("s"), lambda: ask("t")), 2)


if __name__ == "__main__":
    unittest.main()

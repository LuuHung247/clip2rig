import importlib
import sys
import threading
import types
import unittest
import weakref
from concurrent.futures import CancelledError
from functools import lru_cache
from unittest.mock import Mock, patch

from clip2rig import pipeline
from clip2rig.tracking import memory
from clip2rig.tracking import detectors
from clip2rig.tracking.pose_reading import fab_pass


ALL_MODELS = memory.CARD_MODELS + memory.HOST_MODELS


class MemoryTest(unittest.TestCase):
    def test_free_pages_are_returned_on_glibc(self):
        self.assertTrue(memory.give_back())

    def test_a_job_gives_memory_back_even_when_it_fails(self):
        with patch.object(pipeline, "give_back") as back, \
                patch.object(pipeline, "_diagnosed_pose", side_effect=ValueError("no subject")):
            with self.assertRaises(ValueError):
                pipeline.subject_pose("v", {}, {}, lambda *a: None)
        back.assert_called_once_with()

    def test_the_request_handlers_that_load_models_borrow_them(self):
        from clip2rig import agent_queue, review

        for function in (review.candidates, agent_queue.build):
            self.assertTrue(hasattr(function, "__wrapped__"), function)

    def test_the_server_queue_is_this_executor(self):
        import server
        from clip2rig.web import job_line

        self.assertIsInstance(job_line.executor, memory.JobExecutor)

    def test_every_cache_named_for_release_exists(self):
        for module, name in ALL_MODELS:
            self.assertTrue(hasattr(getattr(importlib.import_module(module), name), "cache_clear"), module)


class Cancelled(BaseException):
    pass


def fake_modules():
    """The modules that hold models, each cache a real lru_cache of objects."""
    modules = {}
    for module, name in ALL_MODELS:
        holder = modules.setdefault(module, types.ModuleType(module))
        setattr(holder, name, lru_cache(maxsize=1)(object))
    return modules


class ReleaseTest(unittest.TestCase):
    """What is on the card and in host memory around the jobs of the queue."""

    def setUp(self):
        self.fake = fake_modules()
        for patcher in (patch.dict(sys.modules, self.fake), patch.multiple(memory, _users=0, _jobs=0, _later=None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.pool = memory.JobExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)

    def load(self, caches=ALL_MODELS):
        for module, name in caches:
            getattr(self.fake[module], name)()

    def loaded(self, caches):
        return sum(getattr(self.fake[module], name).cache_info().currsize for module, name in caches)

    def state(self):
        return self.loaded(memory.CARD_MODELS), self.loaded(memory.HOST_MODELS)

    def queued(self, *jobs):
        """Run the jobs as a queue that is full from the start."""
        gate = threading.Event()
        first = self.pool.submit(gate.wait, 5)
        waiting = [self.pool.submit(job) for job in jobs]
        gate.set()
        first.result()
        return waiting

    def test_a_camera_solve_after_a_failed_rig_job_has_the_card(self):
        def rig():
            self.load()
            raise ValueError("no subject")

        failed, camera = self.queued(rig, self.state)
        self.assertEqual(camera.result(), (0, len(memory.HOST_MODELS)))     # host models stay while queued
        self.assertRegex(str(failed.exception()), "no subject")
        self.pool.submit(int).result()
        self.assertEqual(self.state(), (0, 0))

    def test_a_camera_solve_after_a_fully_cached_rig_job_has_the_card(self):
        def rig():
            self.load(memory.CARD_MODELS)
            return fab_pass(None, None, [], [], {}, {}, None)          # nothing left for FAB to read

        cached, camera = self.queued(rig, self.state)
        self.assertEqual(cached.result(), ([], [], {}))
        self.assertEqual(camera.result(), (0, 0))

    def test_a_camera_solve_right_after_a_request_has_the_card(self):
        with patch.object(memory, "Timer"):
            memory.borrows_models(lambda: self.load(memory.CARD_MODELS))()
        self.assertEqual(self.loaded(memory.CARD_MODELS), len(memory.CARD_MODELS))
        self.assertEqual(self.pool.submit(self.state).result(), (0, 0))

    def test_five_rig_jobs_in_a_row_each_start_with_a_clean_card(self):
        def rig():
            found = self.state()
            self.load()
            return found

        results = [job.result() for job in self.queued(*[rig] * 5)]
        self.assertEqual(results[0], (0, 0))
        self.assertEqual(results[1:], [(0, len(memory.HOST_MODELS))] * 4)
        self.assertEqual(self.state(), (0, 0))                        # idle: nothing is left

    def test_a_request_that_ends_during_a_job_is_cleared_when_the_queue_ends(self):
        def job():
            memory.borrows_models(lambda: self.load(memory.CARD_MODELS))()

        with patch.object(memory, "Timer") as timer:
            self.pool.submit(job).result()
        timer.assert_not_called()
        self.assertEqual(self.state(), (0, 0))

    def test_a_cancelled_job_keeps_its_error_and_leaves_nothing(self):
        for stop in (Cancelled, CancelledError):
            def job(error=stop):
                self.load()
                raise error()

            with self.assertRaises(stop):
                self.pool.submit(job).result()
            self.assertEqual(self.state(), (0, 0))

    def test_a_job_cancelled_before_it_ran_is_not_counted(self):
        gate = threading.Event()
        running = self.pool.submit(gate.wait, 5)
        waiting = self.pool.submit(int)
        self.assertTrue(waiting.cancel())
        gate.set()
        running.result()
        self.pool.submit(int).result()
        self.assertEqual(memory._users, 0)

    def readers(self):
        """Stand-ins for the two places a detector comes from; neither is real."""
        tracking = self.fake["clip2rig.tracking.detectors"]
        tracking.models = lru_cache(maxsize=1)(Mock(side_effect=lambda directory: ("card", "pose")))
        tracking.cpu_detector = lru_cache(maxsize=1)(Mock(side_effect=lambda directory: "cpu"))
        return tracking

    def read(self):
        with memory.request_detector("dir") as detector:
            return detector

    def test_a_request_on_an_idle_server_uses_the_card(self):
        tracking = self.readers()
        self.assertEqual(self.read(), "card")
        self.assertEqual(tracking.cpu_detector.cache_info().currsize, 0)

    def test_a_request_during_a_camera_solve_creates_no_card_session(self):
        tracking = self.readers()
        solving, done = threading.Event(), threading.Event()
        solve = self.pool.submit(lambda: (solving.set(), done.wait(5)))
        solving.wait(5)
        self.assertEqual(memory.borrows_models(self.read)(), "cpu")
        self.assertEqual(tracking.models.cache_info().misses, 0)
        done.set()
        solve.result()
        self.pool.submit(int).result()
        self.assertEqual(tracking.cpu_detector.cache_info().currsize, 0)       # released with the rest

    def test_a_job_that_arrives_while_the_card_session_loads_keeps_the_card(self):
        tracking = self.readers()
        jobs = []

        def load(directory):
            jobs.append(self.pool.submit(int))
            return "card", "pose"

        tracking.models = lru_cache(maxsize=1)(load)
        self.assertEqual(self.read(), "cpu")
        self.assertEqual(tracking.models.cache_info().currsize, 0)
        jobs[0].result(timeout=5)

    def test_a_job_starts_after_a_request_is_done_with_the_card(self):
        self.readers()
        ran = threading.Event()
        with memory.request_detector("dir"):
            job = self.pool.submit(ran.set)
            self.assertFalse(ran.wait(.2))
            self.assertEqual(self.read(), "cpu")            # a later request does not wait
        job.result(timeout=5)
        self.assertTrue(ran.is_set())

    def test_the_cpu_detector_has_two_threads_and_no_card_provider(self):
        ort, rtmlib = Mock(), Mock()
        folder = Mock()
        folder.__truediv__ = lambda self, name: Mock(is_file=lambda: True, __str__=lambda self: name)
        with patch.dict(sys.modules, {"onnxruntime": ort, "rtmlib": rtmlib}):
            detector = detectors.cpu_detector.__wrapped__(folder)
        self.assertEqual(rtmlib.YOLOX.call_args.kwargs, {"device": "cpu"})
        options = ort.SessionOptions.return_value
        self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (2, 1))
        self.assertEqual(ort.InferenceSession.call_args.kwargs,
                         {"sess_options": options, "providers": ["CPUExecutionProvider"]})
        self.assertIs(detector.session, ort.InferenceSession.return_value)

    def test_requests_in_a_row_keep_the_models_then_let_go(self):
        read = memory.borrows_models(self.load)
        with patch.object(memory, "Timer") as timer:
            read()
            read()
        self.assertEqual(self.state(), (len(memory.CARD_MODELS), len(memory.HOST_MODELS)))
        timer.return_value.cancel.assert_called_once_with()     # the second call put it off
        seconds, then = timer.call_args.args
        self.assertEqual(seconds, memory.REQUEST_IDLE_SECONDS)
        then()
        self.assertEqual(self.state(), (0, 0))

    def test_a_release_that_fails_hides_nothing_and_is_counted_out(self):
        def job():
            raise ValueError("the job's own")

        with patch.object(memory, "give_back", side_effect=RuntimeError("no trim")), self.assertLogs(level="WARNING"):
            with self.assertRaisesRegex(ValueError, "the job's own"):
                self.pool.submit(job).result()
        self.assertEqual(memory._users, 0)

    def test_release_never_raises(self):
        torch = Mock()
        torch.cuda.is_initialized.side_effect = RuntimeError("driver gone")
        self.load()
        with patch.dict(sys.modules, {"torch": torch}), self.assertLogs(level="WARNING"):
            memory.release_models()
        self.assertEqual(self.state(), (0, 0))

    def test_a_failed_jobs_locals_are_let_go_its_causes_too(self):
        class Model:
            pass

        held = []

        def inner():
            model = Model()
            held.append(weakref.ref(model))
            raise MemoryError("card full")

        def job():
            try:
                inner()
            except MemoryError as error:
                raise ValueError("failed") from error

        future = self.pool.submit(job)
        self.assertIsInstance(future.exception(), ValueError)
        self.assertIsNone(held[0]())


if __name__ == "__main__":
    unittest.main()

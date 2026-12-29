"""The card runs out in the middle of a stage: a stand-in card that does it at a chosen moment."""

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import server
from clip2rig.web import webapp, job_records, job_runs
from clip2rig import agent_queue, card, diagnostics, stop
from clip2rig.pose import fab_reader
from clip2rig.tracking import memory, detectors, pose_reading, sam_video

GB = 1024 ** 3
FULL = "CUDA out of memory. Tried to allocate 634.00 MiB."
# what ONNX Runtime said on 26 Dec while another program filled the card
CUBLAS = ("[ONNXRuntimeError] : 1 : FAIL : Exception during initialization: cuda_call.cc:114 CUBLAS failure 3: the "
          "resource allocation failed ; GPU=0 ; line=230 ; expr=cublasCreate(&cublas_handle_); ")
CUDNN = ("[ONNXRuntimeError] : 1 : FAIL : Exception during initialization: cuda_call.cc:114 CUDNN failure 4000: "
         "CUDNN_STATUS_INTERNAL_ERROR ; GPU=0 ; line=234 ; expr=cudnnCreate(&cudnn_handle_); ")
ARENA = ("[ONNXRuntimeError] : 1 : FAIL : Exception during initialization: bfc_arena.cc:358 void* "
         "onnxruntime::BFCArena::AllocateRawInternal(size_t, bool) Failed to allocate memory for requested buffer "
         "of size 1327104")


class Recognised(unittest.TestCase):
    def test_what_libraries_say_of_a_full_card(self):
        for text in (FULL, CUBLAS, CUDNN, f"CUDA session: {ARENA}", "CUDA error 2", "CUDA failure 2: out of memory",
                     "cudaErrorMemoryAllocation", "TensorRT: CUDA error code 2"):
            self.assertTrue(card.out_of_memory(RuntimeError(text)), text)

    def test_other_failures_are_not_a_full_card(self):
        for text in ("boom", "CUDA error: unspecified launch failure", "CUDA error 209", "CUDA failure 24",
                     "CUDNN failure 4000: CUDNN_STATUS_INTERNAL_ERROR ; expr=cudnnConvolutionForward(",
                     "CUBLAS failure 4: an invalid value was passed", ARENA,
                     "CUBLAS failure 8: the function requires a feature ; expr=cublasCreate(&cublas_handle_)",
                     "CUDNN failure 1: CUDNN_STATUS_NOT_INITIALIZED ; expr=cudnnCreate(&cudnn_handle_)",
                     "CUDNN failure 4009: CUDNN_STATUS_NOT_SUPPORTED ; expr=cudnnCreate(&cudnn_handle_)",
                     "DefaultCPUAllocator: not enough memory: you tried to allocate 8 bytes"):
            self.assertFalse(card.out_of_memory(RuntimeError(text)), text)

    def test_a_session_the_card_refused_to_make_says_so(self):
        with self.assertRaises(RuntimeError) as raised:
            detectors.made(mock.Mock(side_effect=RuntimeError(ARENA)), "cuda")
        self.assertTrue(card.out_of_memory(raised.exception))
        with self.assertRaises(RuntimeError) as raised:
            detectors.made(mock.Mock(side_effect=RuntimeError(ARENA)), "cpu")
        self.assertFalse(card.out_of_memory(raised.exception))     # the host is full

    def test_a_session_refused_while_the_card_has_room_is_the_hosts_memory(self):
        with mock.patch.object(card, "free", return_value=3 * GB), self.assertRaises(RuntimeError) as raised:
            detectors.made(mock.Mock(side_effect=RuntimeError(ARENA)), "cuda")
        self.assertFalse(card.out_of_memory(raised.exception))


MIB = 1024 ** 2


class Holders(unittest.TestCase):
    """Who holds the card is counted per process."""

    def listed(self, listed, own=7):
        for patch in (mock.patch.object(card, "_listed", lambda: {p: b * MIB for p, b in listed.items()}),
                      mock.patch.object(card, "_own_pid", return_value=own),
                      mock.patch.object(card, "_cuda", return_value=mock.Mock())):
            patch.start()
            self.addCleanup(patch.stop)

    def test_what_this_process_holds_outside_torch_is_not_somebody_elses(self):
        self.listed({7: 966, 100: 45, 101: 123})
        self.assertEqual(card.others(), 168 * MIB)
        self.assertFalse(card.held())

    def test_the_message_lists_what_was_measured(self):
        self.listed({7: 966, 100: 45, 101: 800})
        self.assertEqual(card.blame(), f"{card.FULL} Other programs were measured holding 845 MiB "
                                       "(PID 101: 800 MiB, PID 100: 45 MiB).")

    def test_nobody_else_is_said_only_when_that_was_measured(self):
        self.listed({7: 966})
        self.assertIn("No other program", card.blame())

    def test_a_process_that_cannot_be_told_apart_means_unknown(self):
        self.listed({7: 966, 101: 800}, own=None)
        self.assertEqual((card.others(), card.held(), card.blame()), (None, True, f"{card.UNSURE} {card.CLOSE}"))


class OwnProcess(unittest.TestCase):
    def test_it_is_the_one_that_grew_when_this_process_took_memory(self):
        torch = mock.Mock()
        torch.cuda.memory_reserved.return_value = torch.cuda.memory_allocated.return_value = 0
        lists = [{100: 45 * MIB}, {100: 45 * MIB, 2699790: 160 * MIB}]
        with mock.patch.object(card, "_listed", side_effect=lists), mock.patch.object(card, "_own", None), \
                mock.patch.object(card, "_looked", -card.PROBE_AGAIN):
            self.assertEqual(card._own_pid(torch), 2699790)

    def test_a_look_that_told_nothing_is_not_made_again_at_once(self):
        with mock.patch.object(card, "_listed", return_value=None) as listed, \
                mock.patch.object(card, "_own", None), mock.patch.object(card, "_looked", -card.PROBE_AGAIN):
            self.assertEqual([card._own_pid(mock.MagicMock()) for _ in range(3)], [None] * 3)
        self.assertEqual(listed.call_count, 1)


class Threshold(unittest.TestCase):
    def test_fab_starts_with_no_less_than_it_takes_and_no_more_than_it_has_worked_with(self):
        # measured on the 4 GB card: torch reserves 2992 MiB; a load and its frames succeeded with 3036 free
        self.assertTrue(2992 * MIB <= card.NEED["fab"] <= 3036 * MIB, card.NEED["fab"] // MIB)


class Compose(unittest.TestCase):
    def test_the_api_on_the_card_lets_torch_grow_its_segments(self):
        text = (Path(server.__file__).parent / "compose.gpu.yaml").read_text()
        self.assertRegex(text, r"PYTORCH_CUDA_ALLOC_CONF: .?expandable_segments:True")


class FirstUseOfTheCard(unittest.TestCase):
    def test_torch_is_on_the_card_before_the_first_onnx_session(self):
        import onnxruntime
        import torch

        detectors.onnx_device.cache_clear()
        self.addCleanup(detectors.onnx_device.cache_clear)
        with mock.patch.object(onnxruntime, "get_available_providers", lambda: ["CUDAExecutionProvider"]), \
                mock.patch.object(card, "missing", return_value=False), \
                mock.patch.object(onnxruntime, "preload_dlls", create=True), \
                mock.patch.object(torch, "zeros", side_effect=RuntimeError(FULL)) as first:
            for _ in range(2):      # a full card: nothing is kept, the next look tries again
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    detectors.onnx_device()
        self.assertEqual(first.call_count, 2)


class StandIn(unittest.TestCase):
    """A card with `free` GB, held by somebody else unless `alone`, and a clock that only pauses move."""

    def setUp(self):
        self.free, self.alone, self.clock, self.said, self.let_go = 3., False, 0., [], 0

        def pause(seconds):
            stop.check()
            self.clock += seconds

        for patch in (mock.patch.object(card, "free", lambda: int(self.free * GB)),
                      mock.patch.object(card, "programs", lambda: [(5, 2 * GB)]),
                      mock.patch.object(card, "held", lambda: not self.alone),
                      mock.patch.object(card, "kept", lambda: 0),
                      mock.patch.object(card, "release"), mock.patch.object(card.stop, "pause", pause),
                      mock.patch.object(card.time, "monotonic", lambda: self.clock),
                      mock.patch.object(memory, "release_card")):
            patch.start()
            self.addCleanup(patch.stop)
        hearing = card.telling(self.said.append)
        hearing.__enter__()
        self.addCleanup(hearing.__exit__, None, None, None)

    def dropped(self):
        self.let_go += 1

    def failing(self, *times, value="done", error=FULL):
        """A piece of work that runs out on the calls numbered in times."""
        calls = []

        def work():
            calls.append(self.clock)
            if len(calls) in times:
                raise RuntimeError(error)
            return value
        return work, calls


class Again(StandIn):
    def test_it_is_made_again_after_letting_go(self):
        work, calls = self.failing(1)
        self.assertEqual(card.again("follow", work, self.dropped), "done")
        self.assertEqual((len(calls), self.let_go), (2, 1))

    def test_it_waits_with_the_words_of_a_stage(self):
        work, calls = self.failing(1)

        def taken():
            self.free = .2
            self.addCleanup(setattr, self, "free", 3.)
            return work()

        def pause(seconds):
            self.clock += seconds
            self.free = 3.

        with mock.patch.object(card.stop, "pause", pause):
            first = []
            self.assertEqual(card.again("follow", lambda: work() if first else (first.append(1), taken())[1]), "done")
        self.assertRegex(self.said[0], r"^The graphics card is busy: about 1\.1 GB needed, 0\.2 GB free, waiting$")
        self.assertIsNone(self.said[-1])

    def test_a_few_times_and_then_who_holds_the_card(self):
        work, calls = self.failing(*range(1, 99))
        with self.assertRaises(card.CardBusy) as raised:
            card.again("follow", work)
        self.assertEqual(len(calls), 1 + len(card.PAUSES))
        self.assertTrue(str(raised.exception).startswith(card.FULL), raised.exception)
        self.assertGreaterEqual(calls[-1] - calls[0], sum(card.PAUSES))
        self.assertIsNone(self.said[-1])

    def test_one_waiting_time_for_the_whole_run(self):
        with mock.patch.object(card, "LIMIT", sum(card.PAUSES) + 1), card.one_budget():
            card.again("follow", self.failing(1, 2, 3)[0])
            with self.assertRaises(card.CardBusy):
                card.again("follow", self.failing(1, 2, 3)[0])
        self.assertLessEqual(self.clock, sum(card.PAUSES) + 2)
        self.clock = 0
        with card.one_budget():     # the next run starts anew
            self.assertEqual(card.again("follow", self.failing(1, 2, 3)[0]), "done")

    def test_pieces_of_one_run_share_the_repeats(self):
        with card.one_budget():
            card.again("follow", self.failing(1, 2)[0])
            work, calls = self.failing(1, 2)
            with self.assertRaises(card.CardBusy):
                card.again("follow", work)
        self.assertEqual(len(calls), 2)

    def test_the_waits_before_stages_count_in_the_runs_time(self):
        def freed_at(moment):
            def pause(more):
                self.clock += more
                if self.clock >= moment:
                    self.free = 3.
            return mock.patch.object(card.stop, "pause", pause)

        with card.one_budget():
            self.free = .2
            with freed_at(400):
                card.wait("follow")
            self.free = .2
            with freed_at(800), self.assertRaises(card.CardBusy):
                card.wait("follow")
        self.assertLessEqual(self.clock, card.LIMIT + card.POLL)

    def test_a_persons_job_is_given_way_to_during_the_whole_pause(self):
        work, _ = self.failing(1, 2)
        with self.assertRaises(card.GiveWay), card.giving_way(lambda: self.clock > 4, card.GiveWay):
            card.again("follow", work)
        self.assertLess(self.clock, 10)

    def test_a_run_called_off_is_not_made_again(self):
        ticket, calls = stop.Ticket(), []

        def work():
            calls.append(1)
            ticket.set()
            raise RuntimeError(FULL)

        with stop.watching(ticket), self.assertRaises(stop.Stopped):
            card.again("follow", work)
        self.assertEqual(len(calls), 1)

    def test_a_card_nobody_else_holds_is_tried_twice_and_says_the_error(self):
        self.alone = True
        work, calls = self.failing(*range(1, 99))
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            card.again("follow", work)
        self.assertEqual(len(calls), 2)

    def test_another_failure_is_not_repeated(self):
        work, calls = self.failing(1, error="boom")
        with self.assertRaisesRegex(RuntimeError, "boom"):
            card.again("follow", work)
        self.assertEqual(len(calls), 1)

    def test_the_wait_between_repeats_is_cancelled_with_the_run(self):
        ticket = stop.Ticket()
        work, calls = self.failing(*range(1, 99))

        def pause(seconds):
            ticket.set()
            stop.check()

        with mock.patch.object(card.stop, "pause", pause), stop.watching(ticket), self.assertRaises(stop.Stopped):
            card.again("follow", work)
        self.assertFalse(card.waiting.is_set())
        self.assertIn(self.said[-1:], ([], [None]))


class SamChunk(StandIn):
    """A chunk of SAM 2 that runs out half way is read again whole."""

    def run_chunks(self, fail_at):
        seen, calls, masks = [], [], {}

        def chunk(model, loaded, *args):
            calls.append(loaded)
            out = args[-1]
            for index in range(3):
                if (len(calls), index) == fail_at:
                    raise RuntimeError(FULL)
                sam_video.frame_seen()
                out[index] = f"{loaded} {index}"
            return {index: f"box {loaded} {index}" for index in range(3)}, loaded

        def mark():
            before = len(seen)
            return lambda: seen.__delitem__(slice(before, None))

        sam_video._watching.seen, sam_video._watching.mark = lambda: seen.append(1), mark
        self.addCleanup(setattr, sam_video._watching, "seen", None)
        self.addCleanup(setattr, sam_video._watching, "mark", None)
        with mock.patch.object(sam_video, "_propagate_with_diagnostics", chunk):
            found = [sam_video.propagate(object(), name, 0, box=[0, 0, 1, 1], masks=masks)
                     for name in ("a", "b")]
        return found, masks, len(seen), len(calls)

    def test_the_result_and_the_count_are_those_of_an_undisturbed_run(self):
        undisturbed = self.run_chunks(None)
        disturbed = self.run_chunks((2, 2))
        self.assertEqual(disturbed[:3], undisturbed[:3])
        self.assertEqual((undisturbed[3], disturbed[3]), (2, 3))


class FabFrame(StandIn):
    """FAB runs out while reading a frame: that frame is read again by a reader loaded anew."""

    def run_pass(self, fail_on=(), load_fails=0, engine=False, load=None, read=None):
        loads, reads = [], []
        given = load, read

        def load(*_args):
            loads.append(1)
            if len(loads) <= load_fails:
                raise RuntimeError(FULL)
            return mock.Mock(backend="x.engine" if engine else "torch")

        def read(_predictor, frame, _box):
            reads.append(int(frame[0, 0, 0]))
            if len(reads) in fail_on:
                raise RuntimeError(FULL)
            point = (np.array([float(frame[0, 0, 0]), 1.]), True)
            return {name: point for name in (*fab_reader.MHR_INDEX, "neck", "pelvis")}, float(frame[0, 0, 0])

        load, read = given[0] or load, given[1] or read
        frames = [np.full((64, 64, 3), i, np.uint8) for i in range(4)]
        owner = {i: (0, np.array([0., 0., 64., 64.])) for i in range(4)}
        poses, ratios = [None] * 4, []
        with mock.patch.object(fab_reader, "available", return_value=True), \
                mock.patch.object(fab_reader, "free_gpu"), mock.patch.object(fab_reader, "release") as released, \
                mock.patch.object(fab_reader, "reader", load), mock.patch.object(fab_reader, "read_with_yaw", read), \
                mock.patch.object(fab_reader, "drop_engine") as drop, \
                mock.patch.object(detectors, "release_onnx_models"), \
                mock.patch.object(pose_reading, "decode_frames", lambda *_: enumerate(frames)):
            result = pose_reading.fab_pass(None, None, poses, [0, 1, 2, 3], {}, owner,
                                               lambda _stage, ratio, detail: ratios.append(detail), True)
        drop.assert_not_called()
        return (result, [p and p["neck"][0].tolist() for p in poses], ratios), reads, len(loads), released.call_count

    def test_the_same_readings_as_an_undisturbed_run(self):
        undisturbed, reads, loads, _ = self.run_pass()
        self.assertEqual((reads, loads), ([0, 1, 2, 3], 1))
        for engine in (False, True):
            disturbed, reads, loads, released = self.run_pass(fail_on=(3,), engine=engine)
            self.assertEqual(disturbed, undisturbed)
            self.assertEqual((reads, loads, released), ([0, 1, 2, 2, 3], 2, 2))

    def test_a_load_that_runs_out_is_made_again(self):
        undisturbed = self.run_pass()[0]
        disturbed, reads, loads, _ = self.run_pass(load_fails=2)
        self.assertEqual((disturbed, reads, loads), (undisturbed, [0, 1, 2, 3], 3))

    def test_the_reader_is_loaded_at_most_once_per_repeat_of_the_run(self):
        loads = []

        def load(*_args):
            loads.append(1)
            return mock.Mock(backend="torch")

        point = (np.array([1., 1.]), True)
        found = {name: point for name in (*fab_reader.MHR_INDEX, "neck", "pelvis")}
        read = mock.Mock(side_effect=[RuntimeError(FULL), (found, 0.)] * 20)
        with self.assertRaises(card.CardBusy), card.one_budget():
            self.run_pass(load=load, read=read)
        self.assertEqual(len(loads), 1 + len(card.PAUSES))

    def test_a_card_that_stays_taken_ends_the_run_with_what_to_close(self):
        with self.assertRaises(card.CardBusy):
            self.run_pass(load_fails=99)


class JointFrame(StandIn):
    """RTMPose runs out on one frame: that frame alone is read again."""

    def read_all(self, fail_on):
        reads = []

        def read(_pose, _second, _frame, box):
            reads.append(int(box[0]))
            if len(reads) in fail_on:
                raise RuntimeError(f"CUDA session: {ARENA}")
            return {"neck": int(box[0])}, 1

        tracks = [{i: np.array([i, 0., i + 9, 9.]) for i in range(4)}]
        frames = [(i, np.full((16, 16, 3), i * 60, np.uint8)) for i in range(4)]
        with mock.patch.object(pose_reading, "read_joints", read), \
                mock.patch.object(pose_reading, "confident", lambda _pose: True), \
                mock.patch.object(pose_reading, "repeats", lambda *_: False), \
                mock.patch.object(pose_reading, "decode_frames", lambda *_: iter(frames)):
            poses, _, _ = pose_reading.read_poses(None, None, tracks, 4, lambda *_: None)
        return poses, reads

    def test_the_same_poses_as_an_undisturbed_run(self):
        undisturbed, reads = self.read_all(())
        disturbed, again = self.read_all((3,))
        self.assertEqual(disturbed, undisturbed)
        self.assertEqual((reads, again), ([0, 1, 2, 3], [0, 1, 2, 2, 3]))


class Diagnosed(StandIn):
    def test_a_frame_read_again_is_noted_once(self):
        points, scores, calls = np.zeros((1, 17, 2)), np.ones((1, 17)), []

        def read(_pose, _second, _frame, _box):
            diagnostics.current().raw_pose(points, scores, None)
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError(FULL)
            return {"neck": 0}, 0

        tracks = [{i: np.array([0., 0., 9, 9]) for i in range(2)}]
        frames = [(i, np.full((16, 16, 3), i * 60, np.uint8)) for i in range(2)]
        with diagnostics.Diagnostics("clip", 2) as noted, mock.patch.object(pose_reading, "read_joints", read), \
                mock.patch.object(pose_reading, "confident", lambda _pose: True), \
                mock.patch.object(pose_reading, "repeats", lambda *_: False), \
                mock.patch.object(pose_reading, "decode_frames", lambda *_: iter(frames)):
            pose_reading.read_poses(None, None, tracks, 2, lambda *_: None)
        self.assertEqual([len(row["rtmpose"]) for row in noted.rows], [1, 1])


class Behind(StandIn):
    def stored(self, *raised):
        with mock.patch.object(job_records, "find_job", return_value={"status": "complete"}), \
                mock.patch.object(job_records, "location", return_value=Path("/nowhere")), \
                mock.patch.object(agent_queue, "cached", return_value=None), \
                mock.patch.object(agent_queue, "build", side_effect=raised) as build, \
                mock.patch.object(detectors, "models", return_value=(object(), None)):
            job_runs.store_agent_queue("alpha")
        return build.call_count

    def test_the_queue_of_the_agent_is_made_later(self):
        self.assertEqual(self.stored(RuntimeError(CUBLAS), {}), 2)

    def test_one_that_never_gets_room_is_left_to_be_made_without_failing_the_worker(self):
        with self.assertLogs(webapp.app.logger, level="WARNING") as logs:
            self.assertEqual(self.stored(*[RuntimeError(CUBLAS)] * 9), 1 + len(card.PAUSES))
        self.assertIn("left for the request", logs.output[-1])


if __name__ == "__main__":
    unittest.main()

"""FAB's body forward replayed from a CUDA graph: what is replayed, when, and that wrong readings are never given out."""

import contextlib
import inspect
import sys
import threading
import types
import unittest
from unittest import mock

import torch

from clip2rig import card
from clip2rig.pose import fab_reader


class Card:
    """torch.cuda as far as a graph goes, on the host: a forward made while capturing is what replay() makes
    again, from the very tensors it was given, into the very tensor it returned."""

    def __init__(self):
        self.log, self.capturing, self.replays, self.autocast = [], False, 0, None
        self.recorded = None
        self.fail_recording = self.fail_replay = None
        self.error_of_graph = 0.      # pixels the graph reads beside the eager forward
        self.cached = 0               # bytes the allocator holds back until empty_cache

    def patches(self):
        owner = self

        class Stream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                owner.log.append(f"{self.name} waits for {other.name}")

        self.current, self.own = Stream("current"), Stream("graph")
        self.on = self.current

        @contextlib.contextmanager
        def on_stream(stream):
            before, owner.on = owner.on, stream
            try:
                yield
            finally:
                owner.on = before

        @contextlib.contextmanager
        def autocast(device, dtype):
            owner.autocast = (device, dtype)
            try:
                yield
            finally:
                owner.autocast = None

        @contextlib.contextmanager
        def capture(graph, stream):
            owner.capturing, before, owner.on = True, owner.on, stream
            try:
                yield
                if owner.fail_recording:
                    raise owner.fail_recording
            finally:
                owner.capturing, owner.on = False, before

        class Graph:
            def replay(self):
                if owner.fail_replay:
                    raise owner.fail_replay
                owner.replays += 1
                inputs, output = owner.recorded
                output.copy_(Model.value(*inputs) + owner.error_of_graph)

        return (mock.patch("torch.autocast", autocast), mock.patch("torch.cuda.stream", on_stream),
                mock.patch("torch.cuda.current_stream", lambda: owner.current),
                mock.patch("torch.cuda.graph", capture), mock.patch("torch.cuda.CUDAGraph", Graph),
                mock.patch.object(fab_reader, "graph_stream", lambda: owner.own),
                mock.patch("torch.cuda.empty_cache", lambda: setattr(owner, "cached", 0)))


class Part:
    def forward(self):
        return None


class Model:
    def __init__(self, card_):
        self.card, self.calls, self.drift, self.slips = card_, [], 0., []
        self.off = 0.       # pixels the job's own thread alone reads off: the engine it took on a full card
        self.body = types.SimpleNamespace(inputs_in_01=False, backbone=Part(), decoder=Part())

    @staticmethod
    def value(img, c, s, o, K, affine):
        """Keypoints that depend on every input differently."""
        total = sum(weight * part.sum() for weight, part in zip((1, 10, 100, 1000, 10000, 100000),
                                                               (img, c, s, o, K, affine)))
        return torch.stack([total, total + 1, total + 2]).repeat(len(img), 1, 1)

    def __call__(self, img, c, s, o, K, affine):
        output = self.value(img, c, s, o, K, affine) + self.drift + (self.slips.pop(0) if self.slips else 0.)
        if threading.current_thread() is threading.main_thread():
            output = output + self.off
        self.calls.append({"autocast": self.card.autocast, "stream": self.card.on.name,
                           "capturing": self.card.capturing, "thread": threading.get_ident(),
                           "inference": torch.is_inference_mode_enabled()})
        if self.card.capturing:
            self.card.recorded = ((img, c, s, o, K, affine), output)
        return {"pred_keypoints_2d": output}


class Predictor:
    def __init__(self, card_=None, device="cuda", body_graph=None, mask_extent=False):
        self.device, self.body_graph, self.mask_extent = device, body_graph, mask_extent
        self.model, self.backend = Model(card_), "torch"


def frame(value, people=1):
    return [torch.full((people, 2), float(value + n)) for n in range(6)]


class GraphCase(unittest.TestCase):
    free = 4 << 30

    def setUp(self):
        inference = torch.inference_mode()      # as predict, which calls the forward
        inference.__enter__()
        self.addCleanup(inference.__exit__, None, None, None)
        self.card = Card()
        for patch in (*self.card.patches(), mock.patch.object(card, "free", lambda: self.free - self.card.cached),
                      mock.patch.object(fab_reader, "_distrusted", False),
                      mock.patch.object(fab_reader, "_unchecked", None)):
            patch.start()
            self.addCleanup(patch.stop)
        self.predictor = fab_reader.replayed(Predictor(self.card))
        self.model, self.read = self.predictor.model, self.predictor.body_graph

    def assert_reads(self, found, inputs):
        self.assertTrue(torch.equal(found["pred_keypoints_2d"], Model.value(*inputs)))


class ReplayTests(GraphCase):
    def test_every_frame_is_read_from_its_own_inputs(self):
        frames = [frame(value) for value in (1, 2, 7, 3)]
        for inputs in frames:
            self.assert_reads(self.read(*inputs), inputs)
        self.assertEqual(sum(call["capturing"] for call in self.model.calls), 1)     # recorded once

    def test_one_input_alone_changing_is_seen(self):
        first = frame(1)
        self.read(*first)
        for changed in range(6):
            inputs = [value + (9 if n == changed else 0) for n, value in enumerate(first)]
            self.assert_reads(self.read(*inputs), inputs)

    def test_the_callers_tensors_are_not_written_into(self):
        first = frame(1)
        self.read(*first)
        self.read(*frame(50))
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(first, frame(1))))

    def test_three_warm_ups_on_the_graph_stream_then_the_recording_in_order_with_the_callers(self):
        self.read(*frame(1))
        on_graph = [call["capturing"] for call in self.model.calls if call["stream"] == "graph"]
        self.assertEqual(on_graph, [False, False, False, True])
        self.assertEqual(self.card.log, ["graph waits for current", "current waits for graph"])

    def test_every_forward_is_bfloat16_and_the_model_is_told_the_crop_is_in_0_1(self):
        self.read(*frame(1))
        self.read(*frame(2, people=2))
        self.assertEqual({call["autocast"] for call in self.model.calls}, {("cuda", torch.bfloat16)})
        self.assertIs(self.model.body.inputs_in_01, True)

    def test_recorded_in_a_thread_of_its_own(self):
        self.read(*frame(1))
        here = threading.get_ident()
        for call in self.model.calls:
            self.assertEqual(call["thread"] != here, call["stream"] == "graph")
            if call["stream"] == "graph":
                self.assertTrue(call["inference"])

    def test_another_number_of_people_is_read_eagerly(self):
        self.read(*frame(1))
        replays = self.card.replays
        self.assert_reads(self.read(*frame(2, people=2)), frame(2, people=2))
        self.assertEqual(self.card.replays, replays)
        self.assertFalse(self.read.eager)       # the graph is kept for the frames it was recorded for

    def test_too_little_free_card_reads_eagerly_records_nothing_and_says_so_once(self):
        self.free = fab_reader.GRAPH_ROOM - 1
        with self.assertLogs(level="WARNING") as logged:
            for value in (1, 2, 3):
                self.assert_reads(self.read(*frame(value)), frame(value))
        self.assertEqual(len(logged.records), 1)
        self.assertIn(f"{(fab_reader.GRAPH_ROOM - 1) >> 20} MB", logged.output[0])
        self.assertEqual([call["stream"] for call in self.model.calls], ["current"] * 3)
        self.assertEqual(self.card.replays, 0)

    def test_what_the_allocator_only_keeps_is_given_back_before_the_room_is_measured(self):
        self.card.cached = 1 << 30
        self.free = fab_reader.GRAPH_ROOM + 1
        self.read(*frame(1))
        self.assertFalse(self.read.eager)

    def test_room_enough_is_above_what_recording_took(self):
        self.assertEqual(fab_reader.GRAPH_ROOM, 400 * 1024 ** 2)

    def test_a_graph_that_cannot_be_recorded_leaves_the_eager_forward(self):
        self.card.fail_recording = RuntimeError("operation not supported while capturing")
        with self.assertLogs(level="WARNING"):
            self.assert_reads(self.read(*frame(1)), frame(1))
        self.assert_reads(self.read(*frame(2)), frame(2))
        self.assertEqual(sum(call["capturing"] for call in self.model.calls), 1)

    def test_a_full_card_while_recording_or_replaying_is_raised(self):
        self.card.fail_recording = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.read(*frame(1))
        self.assertFalse(self.read.eager)
        self.card.fail_recording = None
        self.read(*frame(1))
        self.card.fail_replay = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.read(*frame(2))


class WrongReadingTests(GraphCase):
    """A reading that does not hold costs the job its graph, nothing else: it is read on eagerly in a thread of
    its own, whose engines were not chosen on a full card."""

    def off_after_recording(self, pixels, failure=None):
        """The job's own thread reads `pixels` off once a recording has run."""
        record = self.read.record

        def recording(inputs):
            try:
                if failure:
                    raise failure
                return record(inputs)
            finally:
                self.model.off = pixels

        self.read.record = recording

    def assert_reads_on_aside(self, frames=(1, 2, 3)):
        with self.assertLogs(level="WARNING") as logged:
            self.assert_reads(self.read(*frame(frames[0])), frame(frames[0]))
        replays = self.card.replays
        for value in frames[1:]:
            self.assert_reads(self.read(*frame(value)), frame(value))
        self.assertEqual(len([line for line in logged.output if "eagerly" in line]), 1)
        self.assertEqual(self.card.replays, replays)
        self.assertIsNone(self.read.recorded)
        self.assertNotEqual(self.model.calls[-1]["thread"], threading.get_ident())
        self.assertTrue(self.model.calls[-1]["inference"])
        self.assertEqual(self.model.calls[-1]["autocast"], ("cuda", torch.bfloat16))

    def test_a_job_thread_that_moved_is_left(self):
        self.off_after_recording(.1)
        self.assert_reads_on_aside()

    def test_so_is_one_that_moved_in_a_recording_that_failed(self):
        self.off_after_recording(3., RuntimeError("not supported"))
        self.assert_reads_on_aside()

    def test_a_graph_that_reads_otherwise_is_dropped(self):
        self.card.error_of_graph = .1
        self.assert_reads_on_aside()

    def test_readings_that_are_not_numbers_drop_it(self):
        self.card.error_of_graph = float("nan")
        self.assert_reads_on_aside()

    def test_a_graph_that_cannot_be_replayed_is_dropped_in_the_check(self):
        self.card.fail_replay = RuntimeError("CUDA capture invalid")
        self.assert_reads_on_aside()

    def test_a_graph_that_cannot_be_replayed_is_dropped_at_a_later_frame(self):
        self.read(*frame(1))
        self.card.fail_replay = RuntimeError("CUDA capture invalid")
        self.assert_reads_on_aside((2, 3, 4))

    def test_the_next_job_records_again_and_is_held_to_readings_made_aside(self):
        self.off_after_recording(2.)
        self.assert_reads_on_aside()
        again = fab_reader.replayed(Predictor(self.card))
        again.model.off = 2.        # the job's thread is as it was left
        for value in (5, 6):
            self.assert_reads(again.body_graph(*frame(value)), frame(value))
        self.assertIsNotNone(again.body_graph.recorded)
        recording = {call["thread"] for call in again.model.calls if call["capturing"]}
        eager = {call["thread"] for call in again.model.calls if call["stream"] == "current"}
        self.assertTrue(recording)
        self.assertFalse(recording & eager)     # recorded on the thread that captures, not aside

    def test_rounding_is_let_through(self):
        self.off_after_recording(.01)
        self.card.error_of_graph = -.01
        self.read(*frame(1))
        self.assertFalse(self.read.eager)

    def test_a_check_the_card_cut_short_is_finished_by_the_next_reader(self):
        record = self.read.record

        def recording(inputs):
            self.model.forward_full = True
            return record(inputs)

        self.read.record = recording
        forward = self.read.forward

        def full(*inputs):
            if getattr(self.model, "forward_full", False) and threading.current_thread() is threading.main_thread():
                raise RuntimeError("CUDA out of memory")
            return forward(*inputs)

        self.read.forward = full
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.read(*frame(1))
        again = fab_reader.replayed(Predictor(self.card))
        again.model.off = 2.
        self.free = 0       # no graph to tell the two apart: the unfinished check must
        with self.assertLogs(level="WARNING"):
            self.assert_reads(again.body_graph(*frame(5)), frame(5))
        self.assertIsNone(again.body_graph.recorded)


class SlipTests(GraphCase):
    """About one reading in a hundred is 1 px off by itself: that alone drops nothing."""

    def test_any_one_reading_off_by_itself_is_read_again(self):
        for place in range(2):      # before the recording, and in the recording thread's warm-ups
            with self.subTest(place=place):
                self.setUp()
                self.model.slips = [0.] * place + [1.]
                self.read(*frame(1))
                self.assertFalse(self.read.eager)
                self.assert_reads(self.read(*frame(2)), frame(2))
        for place in (5, 6):        # the eager reading after the recording, and the one after that
            with self.subTest(place=place):
                self.setUp()
                self.model.slips = [0.] * place + [1.]
                self.assert_reads(self.read(*frame(1)), frame(1))
                self.assertFalse(self.read.eager)

    def test_two_readings_off_after_the_recording_are_read_a_third_time(self):
        self.model.slips = [0.] * 6 + [1., 2.]
        self.assert_reads(self.read(*frame(1)), frame(1))
        self.assertFalse(self.read.eager)

    def test_no_two_readings_alike_reads_on_aside(self):
        self.model.slips = [1., 2., 3.]
        with self.assertLogs(level="WARNING"):
            self.assert_reads(self.read(*frame(1)), frame(1))
        self.assertEqual(self.card.replays, 0)
        self.assertTrue(self.read.eager)


class OnePathTests(GraphCase):
    """One forward whatever the film's length: nothing is compiled."""

    def test_no_reading_compiles(self):
        fake = types.ModuleType("fab.precision")
        fake.compile_body = mock.Mock()
        with mock.patch.dict(sys.modules, {"fab": types.ModuleType("fab"), "fab.precision": fake}):
            for value in (1, 2):
                self.assert_reads(self.read(*frame(value)), frame(value))
        fake.compile_body.assert_not_called()

    def test_the_reader_takes_no_length_of_film(self):
        self.assertEqual(list(inspect.signature(fab_reader.reader).parameters), [])

    def cut_the_check_short(self):
        """The first eager reading after the recording finds the card full, once."""
        record, forward, full = self.read.record, self.read.forward, []

        def recording(inputs):
            full.append(True)
            return record(inputs)

        def reading(*inputs):
            if full == [True] and threading.current_thread() is threading.main_thread():
                full.append("done")
                raise RuntimeError("CUDA out of memory")
            return forward(*inputs)

        self.read.record, self.read.forward = recording, reading

    def test_the_same_reader_after_a_check_cut_short_checks_and_records_again(self):
        self.cut_the_check_short()
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.read(*frame(1))
        self.assertIsNone(self.read.recorded)
        self.assert_reads(self.read(*frame(2)), frame(2))
        self.assert_reads(self.read(*frame(3)), frame(3))
        self.assertFalse(self.read.eager)


class ReaderTests(GraphCase):
    def test_the_reader_replays_its_pytorch_forward(self):
        fab_reader.reader.cache_clear()
        self.addCleanup(fab_reader.reader.cache_clear)
        loaded = Predictor(self.card)
        with mock.patch.object(fab_reader, "engine_file", lambda: None), \
                mock.patch.object(fab_reader, "load", lambda _fast: loaded), \
                mock.patch.object(fab_reader, "give_back"):
            self.assertIsInstance(fab_reader.reader().body_graph, fab_reader.Replayed)

    def test_a_predictor_with_its_own_graph_or_no_card_is_left_alone(self):
        for predictor in (Predictor(body_graph="its own"), Predictor(device="cpu"), Predictor(mask_extent=True)):
            before = predictor.body_graph
            self.assertIs(fab_reader.replayed(predictor).body_graph, before)

    def test_switched_off(self):
        with mock.patch.object(fab_reader, "GRAPH", "0"):
            self.assertIsNone(fab_reader.replayed(Predictor()).body_graph)


class StreamTests(unittest.TestCase):
    def test_every_recording_is_on_the_one_stream(self):
        fab_reader.graph_stream.cache_clear()
        self.addCleanup(fab_reader.graph_stream.cache_clear)
        with mock.patch("torch.cuda.Stream", side_effect=object):
            self.assertIs(fab_reader.graph_stream(), fab_reader.graph_stream())


if __name__ == "__main__":
    unittest.main()

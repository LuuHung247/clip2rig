"""A graphics card another program holds: the wait for it, on a fake meter."""

import sys
import threading
import time
import unittest
from unittest import mock

from clip2rig import card, stop

GB = 1024 ** 3


class FakeCard:
    """What is free, reading by reading; the last value stays."""

    def __init__(self, *free):
        self.free, self.released, self.slept = list(free), 0, 0.

    def meter(self):
        value = self.free.pop(0) if len(self.free) > 1 else self.free[0]
        return value if value is None else int(value * GB)


class Fake(unittest.TestCase):
    def use(self, *free):
        fake = FakeCard(*free)
        said = []

        def pause(seconds):
            stop.check()
            fake.slept += seconds

        for patch in (mock.patch.object(card, "free", fake.meter), mock.patch.object(card.stop, "pause", pause),
                      mock.patch.object(card.time, "monotonic", lambda: fake.slept),
                      mock.patch.object(card, "release", lambda: setattr(fake, "released", fake.released + 1)),
                      mock.patch.dict(card.NEED, {"stage": 2 * GB})):
            patch.start()
            self.addCleanup(patch.stop)
        hearing = card.telling(said.append)
        hearing.__enter__()
        self.addCleanup(hearing.__exit__, None, None, None)
        return fake, said


class Wait(Fake):
    def test_a_free_card_costs_nothing_and_says_nothing(self):
        fake, said = self.use(3.)
        card.wait("stage")
        self.assertEqual((fake.slept, said, fake.released), (0, [], 1))

    def test_it_waits_with_a_line_until_the_memory_is_back(self):
        fake, said = self.use(.5, .7, 2.5)
        card.wait("stage")
        self.assertEqual(said, ["The graphics card is busy: about 2.0 GB needed, 0.5 GB free, waiting",
                                "The graphics card is busy: about 2.0 GB needed, 0.7 GB free, waiting", None])
        self.assertEqual(fake.slept, 2 * card.POLL)
        self.assertFalse(card.waiting.is_set())

    def test_a_card_that_never_frees_ends_with_what_to_close(self):
        fake, said = self.use(.5)
        with self.assertRaises(card.CardBusy) as raised:
            card.wait("stage")
        self.assertIn("Close Moho, Blender, games", str(raised.exception))
        self.assertGreaterEqual(fake.slept, card.LIMIT)
        self.assertLess(fake.slept, card.LIMIT + 2 * card.POLL)
        self.assertEqual((said[-1], card.waiting.is_set()), (None, False))

    def test_the_wait_is_cancelled_with_the_run(self):
        fake, said = self.use(.5)
        ticket = stop.Ticket()
        said_once = []
        with card.telling(lambda text: (said_once.append(text), ticket.set() if text else None)), \
                stop.watching(ticket), self.assertRaises(stop.Stopped):
            card.wait("stage")
        self.assertIsNone(said_once[-1])
        self.assertFalse(card.waiting.is_set())

    def test_without_a_card_nothing_is_waited_for(self):
        fake, said = self.use(None)
        card.wait("stage")
        self.assertEqual((fake.slept, said), (0, []))


class Words(unittest.TestCase):
    def test_every_library_s_word_for_a_full_card_counts(self):
        class OutOfMemoryError(RuntimeError):
            pass

        for error in (OutOfMemoryError("x"), RuntimeError("CUDA_ERROR_OUT_OF_MEMORY"),
                      RuntimeError("CUDA BFCArena Failed to allocate memory for requested buffer of size 1"),
                      RuntimeError("CUBLAS failure 3: the resource allocation failed ; expr=cublasCreate(&h);")):
            self.assertTrue(card.out_of_memory(error), str(error))
        self.assertFalse(card.out_of_memory(RuntimeError("boom")))

    def test_every_heavy_stage_fits_a_free_4_gb_card(self):
        """Otherwise it would wait for ever on a machine with nothing else running."""
        for name, need in card.NEED.items():
            self.assertLess(need, 3.3 * GB, name)


if __name__ == "__main__":
    unittest.main()

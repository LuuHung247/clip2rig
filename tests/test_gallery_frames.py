"""The gallery's frames, walked to instead of sought one by one, are the same bytes."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from clip2rig.tracking import sam_tracking


class Counting:
    def __init__(self, capture):
        self.capture, self.seeks = capture, 0

    def set(self, *args):
        self.seeks += 1
        return self.capture.set(*args)

    def __getattr__(self, name):
        return getattr(self.capture, name)


class WalkedFramesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.video = str(Path(folder.name) / "clip.mp4")
        writer = cv2.VideoWriter(cls.video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        noise = np.random.default_rng(1)
        for _ in range(150):
            writer.write(noise.integers(0, 255, (48, 64, 3), np.uint8))
        writer.release()

    def capture(self):
        capture = cv2.VideoCapture(self.video)
        self.addCleanup(capture.release)
        return capture

    def sought(self, index):
        capture = self.capture()
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        return capture.read()[1]

    def test_frames_are_byte_identical_to_seeking_each_one(self):
        picks = [0, 3, 4, 31, 32, 100, 103, 149]
        got = list(sam_tracking.frames_at(self.capture(), picks))
        self.assertEqual([index for index, _ in got], picks)
        for index, frame in got:
            np.testing.assert_array_equal(frame, self.sought(index), str(index))

    def test_short_gaps_are_walked_and_long_ones_sought(self):
        capture = Counting(self.capture())
        list(sam_tracking.frames_at(capture, [0, 5, 10, 140]))
        self.assertEqual(capture.seeks, 1)

    def test_a_capture_left_further_on_seeks_back(self):
        capture = self.capture()
        capture.set(cv2.CAP_PROP_POS_FRAMES, 90)
        [(_, frame)] = sam_tracking.frames_at(capture, [2])
        np.testing.assert_array_equal(frame, self.sought(2))

    def test_a_frame_past_the_end_is_none(self):
        self.assertIsNone(dict(sam_tracking.frames_at(self.capture(), [148, 200]))[200])


if __name__ == "__main__":
    unittest.main()

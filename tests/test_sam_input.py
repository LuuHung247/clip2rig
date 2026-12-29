"""SAM 2's input tensor: the same numbers as a whole-chunk build, without
holding whole-chunk copies on the way."""

import tracemalloc
import unittest

import cv2
import numpy as np

from clip2rig.tracking import sam_video

try:
    import torch
except ImportError:
    torch = None


def frames(count):
    random = np.random.default_rng(1)
    return [random.integers(0, 256, (90, 160, 3), np.uint8) for _ in range(count)]


@unittest.skipIf(torch is None, "torch is not installed")
class FramesTensorTests(unittest.TestCase):
    def test_same_bits_as_the_whole_chunk_formula(self):
        found = frames(3)
        size = (sam_video.IMAGE_SIZE,) * 2
        stacked = np.stack([cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_CUBIC)
                            for frame in found]).astype(np.float32) / 255.
        expected = ((stacked - sam_video.IMAGE_MEAN) / sam_video.IMAGE_STD).transpose(0, 3, 1, 2)
        made = sam_video.frames_tensor(found).numpy()
        self.assertEqual(made.dtype, np.float32)
        self.assertEqual(made.tobytes(), np.ascontiguousarray(expected).tobytes())

    def test_building_it_holds_little_more_than_the_result(self):
        found = frames(8)
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        made = sam_video.frames_tensor(found)
        _now, peak = tracemalloc.get_traced_memory()
        self.assertLess(peak, 1.5 * made.numpy().nbytes)


class Capture:
    """Enough of cv2.VideoCapture over a list of frames."""

    def __init__(self, found):
        self.found, self.at = found, 0

    def set(self, _property, index):
        self.at = index

    def grab(self):
        self.at += 1
        return self.at <= len(self.found)

    def read(self):
        if not self.grab():
            return False, None
        return True, self.found[self.at - 1].copy()


@unittest.skipIf(torch is None, "torch is not installed")
class ChunkTests(unittest.TestCase):
    def test_keeps_only_the_frames_the_looks_are_sampled_from(self):
        found = frames(40)
        indices = list(range(0, 40, 1))
        kept, images = sam_video.load_chunk(Capture(found), indices)
        every = sam_video.LOOK_EVERY
        self.assertEqual([at for at, frame in enumerate(kept) if frame is not None], list(range(0, 40, every)))
        np.testing.assert_array_equal(kept[every], found[every])
        torch.testing.assert_close(images, sam_video.frames_tensor(found), rtol=0, atol=0)

    def test_a_repeated_index_is_an_error_not_an_unfilled_row(self):
        with self.assertRaisesRegex(ValueError, "3 frames for 4 places"):
            sam_video.load_chunk(Capture(frames(3)), [0, 1, 1, 2])

    def test_a_short_video_is_still_an_error(self):
        with self.assertRaises(ValueError):
            sam_video.load_chunk(Capture(frames(3)), [0, 1, 5])


if __name__ == "__main__":
    unittest.main()

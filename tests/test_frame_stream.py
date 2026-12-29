import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig import transitions
from clip2rig.tracking import frame_stream

FPS, COUNT, WIDTH, HEIGHT = 24000 / 1001, 420, 160, 32


def bits_image(index):
    """The frame number as black and white blocks, readable after compression."""
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for bit in range(10):
        image[:, bit * 16:(bit + 1) * 16] = 255 * (index >> bit & 1)
    return image


def read_number(image):
    step = image.shape[1] // 10
    return sum(1 << bit for bit in range(10) if image[:, bit * step:(bit + 1) * step].mean() > 127)


@unittest.skipUnless(frame_stream.available(), "needs ffmpeg")
class FrameStreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.video = Path(cls.folder.name) / "numbered.mp4"
        # Long GOPs with B-frames: the case where seeking can land on a wrong frame.
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", f"{WIDTH}x{HEIGHT}", "-r", "24000/1001", "-i", "pipe:0", "-c:v", "libx264",
                        "-g", "100", "-bf", "3", "-pix_fmt", "yuv420p", str(cls.video)],
                       input=b"".join(bits_image(i).tobytes() for i in range(COUNT)), check=True)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def read(self, ranges, **options):
        return [(index, read_number(image))
                for index, image in frame_stream.frames(self.video, WIDTH, HEIGHT, ranges, **options)]

    def test_reads_more_ranges_than_a_flat_ffmpeg_expression_allows(self):
        wanted = list(range(0, COUNT, 2))
        self.assertEqual(self.read([(i, i + 1) for i in wanted]), [(i, i) for i in wanted])

    def test_seeking_lands_on_the_exact_frame(self):
        for start in (1, 99, 100, 101, 257, COUNT - 1):
            with self.subTest(start=start):
                self.assertEqual(self.read([(start, start + 1)], fps=FPS), [(start, start)])

    def test_seeking_keeps_later_ranges_in_place(self):
        wanted = [150, 151, 152, 260, 399]
        self.assertEqual(self.read([(150, 153), (260, 261), (399, 400)], fps=FPS), [(i, i) for i in wanted])

    def test_ranges_may_come_in_any_order(self):
        self.assertEqual(self.read([(200, 202), (10, 11)]), [(10, 10), (200, 200), (201, 201)])

    def test_ffmpeg_is_told_to_stop_at_the_last_wanted_frame(self):
        # Without a limit ffmpeg holds the last picture back and decodes the video to its end to deliver it.
        with mock.patch.object(frame_stream.subprocess, "Popen", wraps=subprocess.Popen) as started:
            self.assertEqual(self.read([(10, 12), (20, 21)]), [(10, 10), (11, 11), (20, 20)])
        command = started.call_args.args[0]
        self.assertEqual(command[command.index("-frames:v") + 1], "3")
        # The limit changes no frame, so it is no part of the name of a stored list of shot changes.
        self.assertNotIn("-frames:v", transitions._reading(frame_stream.frames))
        self.assertIn('"-pix_fmt", "bgr24"', transitions._reading(frame_stream.frames))

    def test_no_ranges_reads_the_whole_video(self):
        self.assertEqual(self.read(None), [(i, i) for i in range(COUNT)])

    def test_missing_frames_are_an_error(self):
        with self.assertRaises(ValueError):
            self.read([(COUNT - 1, COUNT + 1)])


if __name__ == "__main__":
    unittest.main()

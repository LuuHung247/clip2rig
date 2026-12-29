"""A long video gets longer to be checked and drawn."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from clip2rig.interchange import quality_run


class TimeLimitTest(unittest.TestCase):
    def test_the_limit_grows_with_the_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60, (64, 64))
            for _ in range(40):
                writer.write(np.zeros((64, 64, 3), np.uint8))
            writer.release()

            with mock.patch.object(quality_run, "SECONDS_PER_FRAME", 2.):
                self.assertEqual(quality_run.time_limit(path, 10), 80)
                self.assertEqual(quality_run.time_limit(path, 3600), 3600)
                self.assertEqual(quality_run.time_limit("/nowhere.mp4", 3600), 3600)


if __name__ == "__main__":
    unittest.main()

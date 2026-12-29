"""tools/motion3d_check.py follows the file it checks and does not hide failures."""

import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.motion3d import maths

from tests import motion3d_fake as fake
from tests.test_motion3d_files import saved
from tools import motion3d, motion3d_check


class Check(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        folder = self.temp.name
        saved(folder, P1=fake.raw([(0, 4)] * 20))
        motion3d._FILMS.clear()
        patch = mock.patch.object(motion3d, "solved_camera", lambda raws: fake.camera((0, 20)))
        patch.start()
        self.addCleanup(patch.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            motion3d.write(Namespace(raw=folder, name="c", out=f"{folder}/out", no_clean=True, camera="any"))
        self.args = Namespace(raw=folder, name="c", out=f"{folder}/out", video_root=None, no_video=True)

    def test_the_figures_are_those_of_the_written_file(self):
        before = motion3d_check.figures(self.args)[3]["P1"]
        path = Path(self.args.out) / "c-P1.bvh"
        lines = path.read_text().split("\n")
        start = next(k for k, line in enumerate(lines) if line.startswith("Frame Time")) + 1
        for k in range(start, len(lines)):
            channels = lines[k].split()
            if channels:
                channels[1] = str(float(channels[1]) + 100)       # the whole body a metre higher
                lines[k] = " ".join(channels)
        path.write_text("\n".join(lines))
        after = motion3d_check.figures(self.args)[3]["P1"]
        for key in ("median", "p95"):
            self.assertAlmostEqual(after["lowestFootCm"][key], before["lowestFootCm"][key] + 100, delta=.2)
        self.assertAlmostEqual(after["floor"]["written"]["footMedian"], before["floor"]["written"]["footMedian"] + 100,
                               delta=.2)
        self.assertNotEqual(after["floor"]["written"], before["floor"]["written"])

    def test_nothing_is_measured_across_a_cut(self):
        at = np.zeros((6, 3, 3))
        at[3:] = 500
        self.assertEqual(motion3d_check.jitter(at, np.ones(6, bool), [(0, 3), (3, 6)]), 0)
        turns = np.tile(np.eye(3), (6, 3, 1, 1))
        turns[3:] = maths.about("y", 90.)
        self.assertEqual(motion3d_check.frame_turns(turns, np.ones(6, bool), [(0, 3), (3, 6)])[1].tolist(),
                         [True, True, False, True, True])

    def test_it_rebuilds_with_the_options_the_file_was_written_with(self):
        real, asked = motion3d.build, []

        def spy(raws, **kwargs):
            asked.append(kwargs)
            return real(raws, **kwargs)

        with mock.patch.object(motion3d, "build", spy):
            report = motion3d_check.figures(self.args)[3]
        # every rebuild that stands for the file follows it; the two references say what they change
        followed = [kw for kw in asked if kw.get("camera") == "any"]
        self.assertEqual(len(followed), len(asked) - 1)
        self.assertTrue(any(kw.get("clean") is False for kw in followed))
        self.assertTrue(all(kw.get("clean") is False for kw in asked))
        self.assertNotIn("boneLengthSpreadCm", report["P1"])

    def test_a_video_that_cannot_be_read_is_an_error(self):
        document, raws, people, _ = motion3d_check.figures(self.args)
        with self.assertRaisesRegex(SystemExit, "ffmpeg"):
            motion3d_check.video(self.args, document, raws, people)


if __name__ == "__main__":
    unittest.main()

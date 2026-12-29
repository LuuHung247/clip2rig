import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from clip2rig.camera import shots as shot_module
from clip2rig.camera.shots import is_blank, split_shots
from clip2rig.camera.tracks import read_frames, track_background


def noisy(seed, height=180, width=320):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (height // 12, width // 12, 3)).astype(np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def write(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return {"width": 320, "height": 180, "fps": 30., "frameCount": len(frames)}


class BlankTest(unittest.TestCase):
    def test_black_colour_and_title_card_are_blank(self):
        black = np.zeros((180, 320), np.uint8)
        card = black.copy()
        cv2.putText(card, "ROUND 1", (90, 100), cv2.FONT_HERSHEY_DUPLEX, 1.2, 255, 2)
        self.assertTrue(is_blank([black] * 5))
        self.assertTrue(is_blank([black + 200] * 5))
        self.assertTrue(is_blank([card] * 5))

    def test_pictures_and_faded_pictures_are_not_blank(self):
        picture = cv2.cvtColor(noisy(1), cv2.COLOR_BGR2GRAY)
        fade = [(picture * k).astype(np.uint8) for k in (0, .2, .7, 1, 1, 1)]
        self.assertFalse(is_blank([picture] * 5))
        self.assertFalse(is_blank(fade))


class VideoTest(unittest.TestCase):
    def test_reads_more_ranges_than_one_ffmpeg_filter_holds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            info = write(path, [np.full((180, 320, 3), i % 250, np.uint8) for i in range(260)])
            wanted = list(range(0, 260, 2))                      # 130 separate ranges
            read = dict(read_frames(path, info, [(i, i + 1) for i in wanted], (320, 180)))
        self.assertEqual(sorted(read), wanted)
        self.assertAlmostEqual(float(read[200].mean()), 200, delta=4)

    def test_cut_splits_and_tracks_follow_a_pan(self):
        wide = noisy(2, 180, 640)
        pan = [wide[:, 3 * t:3 * t + 320] for t in range(30)]
        black = [np.zeros((180, 320, 3), np.uint8)] * 20
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            info = write(path, black + pan)
            # the detector is tested in test_camera_cuts; here only what is made of it
            with mock.patch.object(shot_module, "find_transitions", return_value=[(20, 20)]):
                shots = split_shots(path, info)
            with mock.patch.object(shot_module, "find_transitions", return_value=[(16, 24)]):
                mixed = split_shots(path, info)
            tracks = track_background(path, info, 20, 50, None)
        self.assertEqual([(s["start"], s["end"], s["blank"]) for s in shots], [(0, 20, True), (20, 50, False)])
        self.assertEqual([(s["start"], s["end"], s["in"], s["out"]) for s in mixed],
                         [(0, 20, 0, 4), (20, 50, 4, 0)])
        self.assertEqual((tracks.start, tracks.xy.shape[0]), (20, 30))
        both = np.isfinite(tracks.xy[0, :, 0]) & np.isfinite(tracks.xy[20, :, 0])
        self.assertGreater(both.sum(), 30)
        moved = np.median(tracks.xy[20, both] - tracks.xy[0, both], axis=0)
        np.testing.assert_allclose(moved, [-60, 0], atol=.5)


if __name__ == "__main__":
    unittest.main()

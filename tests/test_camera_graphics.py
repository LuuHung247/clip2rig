"""The per-frame mask of on-screen graphics: tight, and only while they show."""

import unittest
from unittest import mock

import cv2
import numpy as np

from clip2rig.camera import graphics

SIZE = (640, 360)
INFO = {"width": 640, "height": 360, "fps": 24., "frameCount": 90}


def world(seed=4):
    rng = np.random.default_rng(seed)
    image = np.full((400, 1400, 3), 110, np.uint8)
    for _ in range(400):
        cv2.circle(image, (int(rng.integers(1400)), int(rng.integers(400))), int(rng.integers(4, 14)),
                   rng.integers(0, 256, 3).tolist(), -1)
    return image


def clip():
    """A pan; a caption shows on frames 20-59 only."""
    scene, frames, letters = world(), [], np.zeros(SIZE[::-1], np.uint8)
    cv2.putText(letters, "HUNAN 24", (60, 320), cv2.FONT_HERSHEY_DUPLEX, 1.4, 255, 3)
    for t in range(90):
        frame = scene[20:380, 6 * t:6 * t + 640].copy()
        if 20 <= t < 60:
            frame[letters > 0] = 250
        frames.append(frame)
    return frames, letters > 0


class GraphicsTests(unittest.TestCase):
    def test_the_mask_follows_the_strokes_and_the_time_the_caption_shows(self):
        frames, letters = clip()
        region = np.zeros(SIZE[::-1], bool)
        region[275:340, 45:300] = True
        read = lambda _v, _i, ranges, size: ((t, frames[t]) for a, b in ranges for t in range(a, b))  # noqa: E731
        with mock.patch.object(graphics, "read_frames", read):
            masks = dict(graphics.shot_masks("clip", INFO, 0, 90, region))
        self.assertEqual(sorted(masks), list(range(90)))
        self.assertEqual(masks[40].dtype, np.uint8)
        self.assertEqual(masks[40].shape, (360, 640))
        drawn = masks[40] > 0
        self.assertGreater(drawn[letters].mean(), .9)
        near = cv2.dilate(letters.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
        self.assertFalse((drawn & ~near).any(), "nothing farther than 9 px from a stroke")
        self.assertEqual(int(masks[5].max()), 0)
        self.assertEqual(int(masks[75].max()), 0)

    def test_a_caption_wiping_away_is_masked_to_its_last_visible_frame(self):
        frames, letters = clip()
        rows = np.nonzero(letters.any(axis=1))[0]
        height = len(rows)
        clean, _ = clip()
        for k, t in enumerate(range(60, 66)):      # less of the caption each frame, from the top
            cut = rows[0] + height * (k + 1) // 8
            frame = clean[t]
            frame[cut:rows[-1] + 1][letters[cut:rows[-1] + 1]] = 250
        region = np.zeros(SIZE[::-1], bool)
        region[275:340, 45:300] = True
        read = lambda _v, _i, ranges, size: ((t, frames[t]) for a, b in ranges for t in range(a, b))  # noqa: E731
        frames = clean
        with mock.patch.object(graphics, "read_frames", read):
            masks = dict(graphics.shot_masks("clip", INFO, 0, 90, region))
        for t in (60, 63, 65):
            visible = letters & (frames[t][..., 0] == 250)
            self.assertGreater((masks[t] > 0)[visible].mean(), .9, t)
        self.assertEqual(int(masks[68].max()), 0)

    def test_without_a_region_every_frame_is_empty(self):
        masks = list(graphics.shot_masks("clip", INFO, 0, 3, None))
        self.assertEqual([t for t, _ in masks], [0, 1, 2])
        self.assertEqual(max(int(m.max()) for _, m in masks), 0)


if __name__ == "__main__":
    unittest.main()

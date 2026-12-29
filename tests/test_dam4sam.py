import unittest
from unittest.mock import patch
import numpy as np

from clip2rig.tracking.sam_video import dam4sam_mask_box, merge_dam4sam_directions


class Dam4SamOutputTests(unittest.TestCase):
    def test_mask_conversion_matches_current_path(self):
        from clip2rig.tracking.sam_video import mask_box
        mask = np.zeros((100, 200), dtype=bool)
        mask[10:40, 20:70] = True
        np.testing.assert_array_equal(dam4sam_mask_box(mask), mask_box(mask, 200, 100))
        self.assertIsNone(dam4sam_mask_box(np.zeros_like(mask)))
        tiny = np.zeros_like(mask)
        tiny[0, 0] = True
        self.assertIsNone(dam4sam_mask_box(tiny))

    def test_merge_anchor_and_lost_frames(self):
        anchor = np.array([1., 2., 3., 4.])
        backward = {0: None, 1: anchor, 2: None}
        forward = {2: anchor, 3: None, 4: anchor}
        merged = merge_dam4sam_directions(forward, backward)
        self.assertEqual(set(merged), {1, 2, 4})
        np.testing.assert_array_equal(merged[2], anchor)

    def test_direction_orders_frames_and_closes_tracker(self):
        from clip2rig.tracking import sam_video
        class Tracker:
            def __init__(self):
                self.values = []
                self.closed = False
            def init(self, frame, box):
                self.values.append(int(frame[0, 0, 0]))
                return np.ones((2, 2), bool), 1.0
            def track(self, frame):
                self.values.append(int(frame[0, 0, 0]))
                return np.zeros((2, 2), bool), 0.0
            def close(self):
                self.closed = True
        tracker = Tracker()
        progress = []
        def read(_capture, indices):
            return [np.full((2, 2, 3), i, np.uint8) for i in indices]
        with patch.object(sam_video, "read_frames", read):
            result = sam_video.dam4sam_direction(None, tracker, 3, [0, 0, 1, 1], 1, 5, -1, progress.append)
        self.assertEqual(tracker.values, [3, 2, 1])
        self.assertTrue(tracker.closed)
        self.assertIsNotNone(result[3])
        self.assertIsNone(result[2])
        self.assertEqual(progress, [1, 1])

if __name__ == '__main__':
    unittest.main()

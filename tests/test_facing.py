"""Facing views for characters with front/back/profile art."""

import unittest

import numpy as np

from clip2rig.tracking.facing import body_yaw, classify, facing_document, smooth_yaw, view_runs

FPS = 30.


class FacingTests(unittest.TestCase):
    def test_yaw_of_a_body_facing_camera_away_and_sideways(self):
        # Camera space: x right, y down, z away. Facing the camera, the
        # person's left shoulder is on the image right.
        front = body_yaw([1, -1, 0], [-1, -1, 0], [1, 1, 0], [-1, 1, 0])
        back = body_yaw([-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0])
        right = body_yaw([0, -1, 1], [0, -1, -1], [0, 1, 1], [0, 1, -1])
        self.assertAlmostEqual(front, 0, places=5)
        self.assertAlmostEqual(abs(back), 180, places=5)
        self.assertAlmostEqual(right, 90, places=5)

    def test_hysteresis_keeps_a_view_near_the_boundary(self):
        yaws = np.array([0, 40, 50, 55, 48, 60, 61, 80], float)
        self.assertEqual(classify(yaws), ["front"] * 7 + ["right"])

    def test_wraps_through_180_without_passing_front(self):
        smoothed = smooth_yaw([170, 178, -178, -170], FPS)
        self.assertTrue(all(abs(abs(v) - 175) < 10 or abs(v) > 160 for v in smoothed))
        self.assertEqual(set(classify(smoothed)), {"back"})

    def test_single_frame_flip_is_read_as_misreading(self):
        yaws = [10.] * 40 + [-170.] * 6 + [12.] * 40
        self.assertEqual([r["view"] for r in view_runs(yaws, FPS)], ["front"])

    def test_a_turn_hidden_in_a_gap_is_not_undone(self):
        yaws = [5.] * 30 + [None] * 20 + [175.] * 30
        # Kept as a real turn, eased through the profile drawing.
        self.assertEqual([r["view"] for r in view_runs(yaws, FPS)], ["front", "right", "back"])

    def test_a_fast_spin_keeps_its_profile_drawings(self):
        # One full turn in 24 frames at 30 fps: 15 degrees a frame.
        yaws = [0.] * 20 + [((15. * k + 180.) % 360.) - 180. for k in range(1, 25)] + [0.] * 20
        views = [r["view"] for r in view_runs(yaws, FPS)]
        self.assertEqual(views, ["front", "right", "back", "left", "front"])

    def test_short_flicker_is_merged_and_cuts_split_runs(self):
        yaws = [0.] * 30 + [90.] * 2 + [0.] * 30 + [180.] * 30
        runs = view_runs(yaws, FPS, cuts=[62])
        self.assertEqual([r["view"] for r in runs], ["front", "back"])
        self.assertEqual(runs[1]["start"], 62)

    def test_document_skips_frames_without_reading(self):
        frames = [{"facing": None}] * 5 + [{"facing": 175.}] * 20
        doc = facing_document(frames, FPS, cuts=[5])
        self.assertEqual(doc["runs"], [{"start": 5, "end": 25, "view": "back"}])

    def test_swapped_shoulders_turn_the_body_around(self):
        from clip2rig.pipeline import side_aware_facing

        names = ["left_shoulder", "right_shoulder"]
        before = np.array([[[10, 0], [0, 0]], [[10, 0], [0, 0]]], float)
        after = before.copy()
        after[1] = after[1][::-1]          # frame 1 relabelled
        self.assertEqual(side_aware_facing({0: 20., 1: 20.}, before, after, names), [20., -160.])


if __name__ == "__main__":
    unittest.main()

import unittest

import cv2
import numpy as np

from clip2rig.pose.joint_hints import apply_hints
from clip2rig.web.anchor_rules import joint_hints, subject_marks


class JointHintTests(unittest.TestCase):
    def test_hint_tracks_local_missing_points_and_stops_at_a_cut(self):
        rng = np.random.default_rng(34)
        base = cv2.GaussianBlur(rng.integers(0, 256, (96, 128, 3), dtype=np.uint8), (5, 5), 0)
        frames = []
        for index in range(9):
            joints = {key: {"x": 50 + index, "y": y, "status": status} for key, y, status in (
                ("pelvis", 61, "tracked"), ("neck", 30, "tracked"),
                ("left_elbow", 43, "tracked" if index == 2 else "missing"),
            )}
            frames.append({"section": 0, "joints": joints})
        data = {"frames": frames, "fps": 30, "width": 128, "height": 96, "cuts": [6]}
        count = apply_hints(data, [{"frame": 3, "joint": "left_elbow", "point": [53, 43]}],
                            lambda indices: ((i, np.roll(base, i, axis=1)) for i in indices))
        self.assertGreaterEqual(count, 2)
        self.assertEqual(frames[3]["joints"]["left_elbow"]["source"], "review_hint")
        self.assertEqual(frames[4]["joints"]["left_elbow"]["source"], "hint_flow")
        self.assertAlmostEqual(frames[4]["joints"]["left_elbow"]["x"], 54, places=1)
        self.assertNotIn("source", frames[2]["joints"]["left_elbow"])
        self.assertEqual(frames[6]["joints"]["left_elbow"]["status"], "missing")

    def test_rejects_duplicate_hints_and_an_invalid_subject_box(self):
        info = {"frameCount": 10, "width": 100, "height": 100}
        hint = {"frame": 2, "joint": "neck", "point": [50, 50]}
        with self.assertRaises(ValueError):
            joint_hints([hint, hint], info)
        with self.assertRaises(ValueError):
            subject_marks([{"frame": 2, "points": [[50, 50]], "box": [0, 0, 20, 20]}], info, {})

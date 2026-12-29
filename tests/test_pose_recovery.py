import unittest

import numpy as np

from clip2rig.pose.pose_recovery import fill_torso, recover_poses


class PoseRecoveryTests(unittest.TestCase):
    def test_recovers_moving_torso_in_the_same_track_only(self):
        rng = np.random.default_rng(9)
        texture = rng.integers(0, 256, (80, 55, 3), dtype=np.uint8)
        points = np.array([[[50. + i, 38.], [53. + i, 89.]] for i in range(10)])
        frames = np.zeros((10, 128, 128, 3), dtype=np.uint8)
        for index, frame in enumerate(frames):
            frame[26:106, 24 + index:79 + index] = texture
        def decode(indices):
            return ((index, frames[index]) for index in indices)

        observed = np.ones(points.shape[:2], dtype=bool)
        observed[2:8] = False
        expected = points.copy()
        points[2:8] = 0
        info = {"fps": 30, "width": 128, "height": 128}
        result = recover_poses(decode, points, observed, ["neck", "pelvis"], [0] * 10, info)
        self.assertTrue(result[2:8].all())
        self.assertFalse(result[observed].any())
        np.testing.assert_allclose(points, expected, atol=.3)

        points[2:8] = 0
        result = recover_poses(decode, points, observed, ["neck", "pelvis"], [0] * 5 + [1] * 5, info)
        self.assertFalse(result.any())

    def test_follows_box_motion_when_torso_is_temporarily_unreadable(self):
        path = np.array([30, 34, 41, 52, 61, 63])
        points = np.array([[[x, 45.], [x, 25.]] for x in path])
        boxes = {index: np.array([x - 20, 15, x + 20, 65]) for index, x in enumerate(path)}
        measured = np.ones(points.shape[:2], dtype=bool)
        measured[1:-1, 0] = False
        points[1:-1, 0] = 0
        inferred = fill_torso(points, measured, np.zeros_like(measured), ["pelvis", "neck"], [0] * 6, boxes, 30)
        self.assertTrue(inferred[1:-1, 0].all())
        self.assertFalse(inferred[:, 1].any())
        np.testing.assert_allclose(points[:, 0], np.column_stack((path, np.full(6, 45.))))

        del boxes[2]
        inferred = fill_torso(points, measured, np.zeros_like(measured), ["pelvis", "neck"], [0] * 6, boxes, 30)
        self.assertFalse(inferred.any())

"""FAB output mapped to the pipeline's joints, and the third pass's choices."""

import unittest

import numpy as np

from clip2rig.pose import fab_reader
from clip2rig.tracking.pose_reading import confident, fab_pass, pose_quality


def person(visible=1.):
    points = np.arange(140, dtype=float).reshape(70, 2)
    visibility = np.zeros((84, 3))
    visibility[:, 0] = visible
    visibility[:, 2] = 1 - visible
    return {"keypoints2d": points, "keypoint_visibility": visibility}


class JointMappingTests(unittest.TestCase):
    def test_mhr_points_land_on_the_pipeline_names(self):
        joints = fab_reader.joints([person()])
        np.testing.assert_allclose(joints["left_front_paw"][0], [124., 125.])  # MHR 62: left wrist
        np.testing.assert_allclose(joints["right_hind_paw"][0], [28., 29.])    # MHR 14: right ankle
        np.testing.assert_allclose(joints["neck"][0], (np.array([10., 11.]) + [12., 13.]) / 2)
        self.assertTrue(confident(joints))

    def test_joints_placed_outside_the_crop_are_not_trusted(self):
        joints = fab_reader.joints([person(visible=.2)])
        self.assertEqual(pose_quality(joints), (False, 0))

    def test_no_person_gives_nothing(self):
        self.assertIsNone(fab_reader.joints([]))

    def test_template_projection_is_preferred_over_the_dense_head(self):
        found = person()
        found["keypoints2d_projected"] = found["keypoints2d"] + 100
        np.testing.assert_allclose(fab_reader.joints([found])["nose"][0], [100., 101.])


class ReaderGapTests(unittest.TestCase):
    def test_gap_is_the_median_joint_distance_in_torso_lengths(self):
        first = fab_reader.joints([person()])
        moved = {name: (point + [0, 18.], good) for name, (point, good) in first.items()}
        torso = np.linalg.norm(np.subtract(first["neck"][0], first["pelvis"][0]))
        self.assertAlmostEqual(fab_reader.reader_gap(first, moved), 18. / max(torso, 8.))
        self.assertAlmostEqual(fab_reader.reader_gap(first, first), 0.)

    def test_no_gap_without_enough_shared_joints(self):
        self.assertIsNone(fab_reader.reader_gap(fab_reader.joints([person()]), fab_reader.joints([person(.2)])))
        self.assertIsNone(fab_reader.reader_gap(None, fab_reader.joints([person()])))


class FabPassTests(unittest.TestCase):
    def test_nothing_happens_without_fab(self):
        original = fab_reader.available
        fab_reader.available = lambda: False
        try:
            poses = [fab_reader.joints([person(visible=.2)])]
            self.assertEqual(fab_pass(None, None, poses, [0], {}, {0: (0, np.zeros(4))}, lambda *a: None), ([], [], {}))
        finally:
            fab_reader.available = original


if __name__ == "__main__":
    unittest.main()

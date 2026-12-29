import tempfile
import unittest
from pathlib import Path

import numpy as np

from clip2rig.job_cache import JobCache, pose_entry
from clip2rig.tracking.pose_reading import infer_lying_torso, pose_quality


def reading():
    return {
        "left_shoulder": (np.array([30., 50.]), True),
        "left_hip": (np.array([70., 52.]), True),
        "left_elbow": (np.array([25., 65.]), True),
        "left_knee": (np.array([85., 60.]), True),
        "neck": (np.array([30., 50.]), False),
        "pelvis": (np.array([70., 52.]), False),
    }


class LyingTorsoTests(unittest.TestCase):
    def test_infers_torso_and_preserves_cache_provenance(self):
        joints = reading()
        box = np.array([10., 20., 100., 80.])
        infer_lying_torso(joints, box, (100, 120))
        self.assertTrue(pose_quality(joints)[0])
        self.assertEqual(joints["neck"][1], "inferred")
        self.assertEqual(joints["pelvis"][1], "inferred")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mp4"
            video.touch()
            cache = JobCache(video)
            cache.save_poses({0: pose_entry(box, joints)})
            restored = cache.reusable_pose(cache.poses(), 0, box)
            self.assertEqual(restored["neck"][1], "inferred")

    def test_rejects_joints_outside_box_or_image_and_inconsistent_limbs(self):
        for name, point in (("left_knee", [101., 60.]), ("left_elbow", [30., 50.]),
                            ("left_hip", [31., 75.]), ("left_shoulder", [float("nan"), 50.])):
            joints = reading()
            joints[name] = (np.array(point), True)
            infer_lying_torso(joints, [10, 20, 100, 80], (100, 120))
            self.assertFalse(pose_quality(joints)[0], name)

    def test_missing_limb_does_not_create_a_torso(self):
        joints = reading()
        joints["left_knee"] = (joints["left_knee"][0], False)
        infer_lying_torso(joints, [10, 20, 100, 80], (100, 120))
        self.assertFalse(pose_quality(joints)[0])


if __name__ == "__main__":
    unittest.main()

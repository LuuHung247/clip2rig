"""Regression against recorded, visually checked knockdown pose readings."""
import json
import unittest
from pathlib import Path

import numpy as np

from clip2rig.tracking.pose_reading import infer_lying_torso


class RealLyingTorsoTests(unittest.TestCase):
    def test_knockdown_readings_with_missing_midpoints(self):
        fixture = json.loads((Path(__file__).parent / 'test_data' / 'lying_torso_real.json').read_text())
        for case in fixture['cases']:
            with self.subTest(frame=case['frame']):
                joints = {name: (np.asarray(value[0], dtype=float), value[1])
                          for name, value in case['joints'].items()}
                # Simulate loss of midpoint detections; limb coordinates and box
                # are the original cached model readings.
                for name in ('neck', 'pelvis'):
                    joints[name] = (joints[name][0], False)
                infer_lying_torso(joints, case['box'], fixture['image_shape'])
                self.assertEqual(joints['neck'][1], 'inferred')
                self.assertEqual(joints['pelvis'][1], 'inferred')

    def test_non_person_box_does_not_accept_recorded_joints(self):
        fixture = json.loads((Path(__file__).parent / 'test_data' / 'lying_torso_real.json').read_text())
        joints = {name: (np.asarray(value[0], dtype=float), value[1])
                  for name, value in fixture['cases'][0]['joints'].items()}
        for name in ('neck', 'pelvis'):
            joints[name] = (joints[name][0], False)
        infer_lying_torso(joints, [0, 0, 150, 100], fixture['image_shape'])
        self.assertFalse(joints['neck'][1])
        self.assertFalse(joints['pelvis'][1])


if __name__ == '__main__':
    unittest.main()

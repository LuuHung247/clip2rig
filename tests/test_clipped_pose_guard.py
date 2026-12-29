"""Opt-in clipped-subject guard using recorded independent model readings."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from clip2rig.job_cache import JobCache
from clip2rig.pose.afterimage import clipped_weak_reading, prefer_clipped_reading
from clip2rig.pose import fab_reader
from clip2rig.tracking.pose_reading import COCO_JOINTS, fab_pass, read_poses, infer_lying_torso, pose_quality

FIXTURE = json.loads((Path(__file__).parent / 'test_data' / 'diag_015_clipped_pose.json').read_text())
CASES = {case['frame']: case for case in FIXTURE['frames']}
PAIRS = json.loads((Path(__file__).parent / 'test_data' / 'diag_018_clipped_pairs.json').read_text())['frames']


def readings(case):
    raw = case['rtmpose']
    rtm = {name: (np.array(raw[name][:2]), raw[name][2] >= .35) for name in COCO_JOINTS}
    for name, part in [('neck', 'shoulder'), ('pelvis', 'hip')]:
        a, b = raw['left_' + part], raw['right_' + part]
        rtm[name] = ((np.array(a[:2]) + b[:2]) / 2, min(a[2], b[2]) >= .2)
    fab = {name: (np.array(point[:2]), point[2]) for name, point in case['fab'].items()}
    return rtm, fab


def recorded_readings(case):
    """Reconstruct read_joints, including its retry and lying-torso policy."""
    candidates = []
    for raw in case['rtmpose']:
        rtm, _ = readings({'rtmpose': raw, 'fab': case['fab']})
        infer_lying_torso(rtm, case['box'], case['image_shape'][:2])
        candidates.append(rtm)
    return max(candidates, key=pose_quality), {
        name: (np.array(point[:2]), point[2]) for name, point in case['fab'].items()
    }


class ClippedPoseGuardTest(unittest.TestCase):
    def test_blind_pair_diagnostics(self):
        # Expectations are recorded for all pairs, including ties and cases
        # without a fresh reading. Null is unknown, never a guard decision.
        lost = {1098, 1100, 1106, 1114, 1938, 1941, 2607, 2759, 2764, 2766}
        preserved = {'A': {599, 657, 1147, 1150, 1153},
                     'B': {2368},
                     'C': {573, 582, 668, 767, 771, 775, 795, 798, 3157},
                     'D': {842, 857, 1806, 3196}, 'E': {3913}}
        for case in PAIRS:
            with self.subTest(fighter=case['fighter'], frame=case['frame']):
                if case['old'] is None:
                    self.assertFalse(case['rtmpose'] and case['fab'] and case['box'])
                    continue
                rtm, fab = recorded_readings(case)
                self.assertEqual(clipped_weak_reading(rtm, case['box'], case['image_shape']), case['old'])
                self.assertEqual(prefer_clipped_reading(fab, rtm, case['box'], case['image_shape']), case['new'])
                if case['fighter'] == 'D' and case['frame'] in lost:
                    self.assertTrue(case['old'])
                    self.assertFalse(case['new'])
                if case['frame'] in preserved.get(case['fighter'], set()):
                    self.assertTrue(case['new'])

    def test_template_with_no_valid_points_does_not_override(self):
        case = CASES[655]
        rtm, _ = readings(case)
        self.assertFalse(prefer_clipped_reading({}, rtm, case['box'], FIXTURE['image_shape']))
        self.assertFalse(prefer_clipped_reading({'nose': (np.array([float('nan'), 0]), True)},
                                                rtm, case['box'], FIXTURE['image_shape']))

    def test_in_frame_corroborated_template_is_kept_and_yaw_preserved(self):
        case = next(c for c in PAIRS if c['fighter'] == 'D' and c['frame'] == 1098)
        rtm, fab = recorded_readings(case)
        poses = [rtm]
        with patch.dict(os.environ, {'CLIP2RIG_CLIPPED_POSE_GUARD': '1', 'CLIP2RIG_AFTERIMAGE_GUARD': '0'}), \
             patch.object(fab_reader, 'available', return_value=True), \
             patch.object(fab_reader, 'free_gpu'), patch.object(fab_reader, 'release'), \
             patch.object(fab_reader, 'reader', return_value=object()), \
             patch.object(fab_reader, 'read_with_yaw', return_value=(fab, 30.)), \
             patch("clip2rig.tracking.detectors.release_onnx_models"), \
             patch("clip2rig.tracking.pose_reading.decode_frames",
                   return_value=iter([(0, np.zeros(case['image_shape'], np.uint8))])):
            _, _, yaws = fab_pass(None, None, poses, [0], {}, {0: (0, np.array(case['box']))},
                                  lambda *a: None, True)
        self.assertEqual(yaws, {0: 30.})
        np.testing.assert_array_equal(poses[0]['neck'][0], fab['neck'][0])

    def test_recorded_clipped_frames_and_visible_controls(self):
        for frame in (645, 650, 655, 660, 665):
            case = CASES[frame]
            self.assertTrue(clipped_weak_reading(readings(case)[0], case['box'], FIXTURE['image_shape']), frame)
        for frame in (281, 640, 670):
            case = CASES[frame]
            self.assertFalse(clipped_weak_reading(readings(case)[0], case['box'], FIXTURE['image_shape']), frame)

    def test_weak_reading_interior_and_invalid_box_are_not_rejected(self):
        weak, _ = readings(CASES[650])
        self.assertFalse(clipped_weak_reading(weak, [100, 100, 200, 200], FIXTURE['image_shape']))
        self.assertFalse(clipped_weak_reading(weak, [0, 0, 0, 0], FIXTURE['image_shape']))
        self.assertFalse(clipped_weak_reading(None, [0, 0, 100, 100], FIXTURE['image_shape']))

    def test_opt_in_selects_measured_reading_and_no_template_yaw(self):
        case = CASES[655]
        rtm, fab = readings(case)
        owner = {0: (0, np.array(case['box'])), 1: (0, np.array(case['box']))}
        for enabled in ('0', '1'):
            poses = [rtm, dict(rtm)]
            with self.subTest(enabled=enabled), patch.dict(os.environ, {'CLIP2RIG_CLIPPED_POSE_GUARD': enabled,
                                                                       'CLIP2RIG_AFTERIMAGE_GUARD': '0'}), \
                 patch.object(fab_reader, 'available', return_value=True), \
                 patch.object(fab_reader, 'free_gpu'), patch.object(fab_reader, 'release'), \
                 patch.object(fab_reader, 'reader', return_value=object()), \
                 patch.object(fab_reader, 'read_with_yaw', return_value=(fab, 30.)), \
                 patch("clip2rig.tracking.detectors.release_onnx_models"), \
                 patch("clip2rig.tracking.pose_reading.decode_frames",
                       return_value=iter([(0, np.zeros(FIXTURE['image_shape'], np.uint8))])):
                changed, disputed, yaws = fab_pass(None, None, poses, [0], {1: 0}, owner, lambda *a: None, True)
            self.assertEqual(changed, [0, 1])
            if enabled == '1':
                self.assertEqual(disputed, [0, 1])
                self.assertEqual(yaws, {})
                self.assertFalse(poses[0]['neck'][1])
                np.testing.assert_array_equal(poses[1]['neck'][0], rtm['neck'][0])
            else:
                self.assertEqual(yaws, {0: 30., 1: 30.})
                np.testing.assert_array_equal(poses[0]['neck'][0], fab['neck'][0])

    def test_cache_is_separate_and_not_used_as_independent_reader(self):
        case = CASES[655]
        rtm, fab = readings(case)
        box = np.array(case['box'])
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'video.mp4'
            video.touch()
            with patch.dict(os.environ, {'CLIP2RIG_CLIPPED_POSE_GUARD': '0', 'CLIP2RIG_AFTERIMAGE_GUARD': '0'}):
                default = JobCache(video)
            with patch.dict(os.environ, {'CLIP2RIG_CLIPPED_POSE_GUARD': '1', 'CLIP2RIG_AFTERIMAGE_GUARD': '0'}):
                guarded = JobCache(video)
                self.assertNotEqual(default.stamp, guarded.stamp)
                from clip2rig.job_cache import pose_entry
                guarded.save_poses({0: pose_entry(box, fab)})
                with patch("clip2rig.tracking.pose_reading.decode_frames",
                           return_value=iter([(0, np.zeros(FIXTURE['image_shape'], np.uint8))])), \
                     patch("clip2rig.tracking.pose_reading.read_joints", return_value=(rtm, False)) as reader:
                    poses, _, _ = read_poses(None, object(), [{0: box}], 1, lambda *a: None, cache=guarded)
                reader.assert_called_once()
                np.testing.assert_array_equal(poses[0]['neck'][0], rtm['neck'][0])


if __name__ == '__main__':
    unittest.main()

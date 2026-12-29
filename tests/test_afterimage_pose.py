"""Experimental reader choice against recorded FAB projections and boxes."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from clip2rig.job_cache import JobCache
from clip2rig.pose.afterimage import prefer_alternate
from clip2rig.pose import fab_reader
from clip2rig.tracking.mask_pose import Mask, MaskStore
from clip2rig.tracking.pose_reading import fab_pass, read_poses


FIXTURE = json.loads((Path(__file__).parent / 'test_data' / 'afterimage_real.json').read_text())


def reading(case):
    return {n: (np.asarray(p, dtype=float), good) for n, (p, good) in case['joints'].items()}


def alternate(case):
    """Synthetic plausible alternate; the original RTMPose was not cached."""
    box = np.asarray(case['box'])
    size = box[2:] - box[:2]
    result = {name: (box[:2] + size * [.5, .5], True) for name in case['joints']}
    result['neck'] = (box[:2] + size * [.5, .25], True)
    result['pelvis'] = (box[:2] + size * [.5, .7], True)
    return result


class RecordedCases(unittest.TestCase):
    def test_recorded_bad_torso_and_good_box(self):
        case = FIXTURE['cases'][0]
        self.assertTrue(prefer_alternate(reading(case), alternate(case), case['box']))

    def test_box_is_not_treated_as_precise_mask(self):
        for case in FIXTURE['cases'][1:]:
            with self.subTest(job=case['job'], frame=case['frame']):
                self.assertFalse(prefer_alternate(reading(case), alternate(case), case['box']))

    def test_no_candidate_for_missing_bad_or_degenerate_alternate(self):
        case = FIXTURE['cases'][0]
        original, other, box = reading(case), alternate(case), case['box']
        self.assertFalse(prefer_alternate(original, None, box))
        self.assertFalse(prefer_alternate(original, other, [0, 0, 0, 0]))
        other['neck'] = (np.array([np.nan, 1]), True)
        self.assertFalse(prefer_alternate(original, other, box))
        other = alternate(case)
        for name in list(other)[:8]:
            if name not in ('neck', 'pelvis'):
                other[name] = (other[name][0], False)
        self.assertFalse(prefer_alternate(original, other, box))
        other = alternate(case)
        other['pelvis'] = (other['neck'][0].copy(), True)
        self.assertFalse(prefer_alternate(original, other, box))


class PipelineChoice(unittest.TestCase):
    def run_pass(self, enabled, observed=None, **extra):
        case = FIXTURE['cases'][0]
        observed, template = observed or alternate(case), reading(case)
        poses = [observed, dict(observed)]
        owner = {i: (0, np.asarray(case['box'])) for i in (0, 1)}
        with patch.dict(os.environ, {'CLIP2RIG_AFTERIMAGE_GUARD': enabled}), \
             patch.object(fab_reader, 'available', return_value=True), \
             patch.object(fab_reader, 'free_gpu'), patch.object(fab_reader, 'release'), \
             patch.object(fab_reader, 'reader', return_value=object()), \
             patch.object(fab_reader, 'read_with_yaw', return_value=(template, 30.)), \
             patch("clip2rig.tracking.detectors.release_onnx_models"), \
             patch("clip2rig.tracking.pose_reading.decode_frames", return_value=iter([(0, np.zeros((8, 8, 3), np.uint8))])):
            result = fab_pass(None, None, poses, [0], {1: 0}, owner, lambda *args: None, everything=True, **extra)
        return poses, result, observed, template

    def test_opt_in_keeps_other_reader_and_propagates_repeats(self):
        poses, (changed, disputed, yaws), observed, _ = self.run_pass('1')
        self.assertEqual(changed, [0, 1])
        self.assertEqual(disputed, [0, 1])
        self.assertEqual(yaws, {})
        np.testing.assert_array_equal(poses[0]['neck'][0], observed['neck'][0])
        np.testing.assert_array_equal(poses[1]['neck'][0], observed['neck'][0])

    def test_the_reading_not_kept_is_handed_on_where_both_saw_one_body(self):
        case = FIXTURE['cases'][0]
        near = {name: (point + 1, good) for name, (point, good) in reading(case).items()}
        store = MaskStore({0: Mask(case['box'], np.ones((64, 64), bool))})
        others = {}
        self.run_pass('0', observed=near, masks=store, others=others)
        self.assertEqual(sorted(others), [0, 1])
        np.testing.assert_array_equal(others[1]['neck'][0], near['neck'][0])

    def test_default_keeps_fab_and_yaw(self):
        poses, (_, _, yaws), _, template = self.run_pass('0')
        np.testing.assert_array_equal(poses[0]['neck'][0], template['neck'][0])
        self.assertEqual(yaws, {0: 30., 1: 30.})

    def test_guarded_pass_reads_rtmmodel_again_instead_of_chosen_cache(self):
        case = FIXTURE['cases'][0]
        model_pose, old_template = alternate(case), reading(case)
        box = np.asarray(case['box'])
        with tempfile.TemporaryDirectory() as path:
            video = Path(path) / 'video.mp4'
            video.touch()
            with patch.dict(os.environ, {'CLIP2RIG_AFTERIMAGE_GUARD': '1'}):
                cache = JobCache(video)
                from clip2rig.job_cache import pose_entry
                cache.save_poses({0: pose_entry(box, old_template)})
                with patch("clip2rig.tracking.pose_reading.decode_frames",
                           return_value=iter([(0, np.zeros((8, 8, 3), np.uint8))])), \
                     patch("clip2rig.tracking.pose_reading.read_joints", return_value=(model_pose, False)) as reader:
                    poses, _, _ = read_poses(None, object(), [{0: box}], 1, lambda *a: None, cache=cache)
                reader.assert_called_once()
                np.testing.assert_array_equal(poses[0]['neck'][0], model_pose['neck'][0])

    def test_cache_variants_are_isolated(self):
        with tempfile.TemporaryDirectory() as path:
            video = Path(path) / 'video.mp4'
            video.touch()
            with patch.dict(os.environ, {'CLIP2RIG_AFTERIMAGE_GUARD': '0'}):
                a = JobCache(video)
                a.save_facing({1: 20})
            with patch.dict(os.environ, {'CLIP2RIG_AFTERIMAGE_GUARD': '1'}):
                b = JobCache(video)
                self.assertEqual(b.facing(), {})
            self.assertNotEqual(a.stamp, b.stamp)


if __name__ == '__main__':
    unittest.main()

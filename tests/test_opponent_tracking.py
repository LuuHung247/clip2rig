import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from clip2rig.tracking.opponent_tracking import (exclusive_masks, wrong_person, exclude_opponent,
    track_pair_direction)
from clip2rig.tracking.sam_tracking import find_again
from clip2rig.job_cache import JobCache
from tests.test_speed_paths import Reader, looks_of, SUBJECT


class OpponentTests(unittest.TestCase):
    def test_logits_partition_and_tie(self):
        first = np.array([[2, 1, -1], [2, -1, -1.]])
        second = np.array([[1, 3, 5], [2, -1, .2]])
        a, b = exclusive_masks(first, second)
        np.testing.assert_array_equal(a, [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(b, [[0, 1, 1], [0, 0, 1]])
        self.assertFalse((a & b).any())

    def test_previous_opponent_overlap_rejects_only_high_iou(self):
        rival = np.zeros((8, 8), bool)
        rival[1:5, 1:5] = True
        self.assertTrue(wrong_person(rival.copy(), rival))
        other = np.zeros_like(rival)
        other[4:8, 4:8] = True
        self.assertFalse(wrong_person(other, rival))
        self.assertFalse(wrong_person(other, None))

    def test_pose_image_excludes_opponent_without_modifying_source(self):
        original = np.full((4, 4, 3), 200, np.uint8)
        mask = np.array([[1, 0], [0, 0]], bool)
        result = exclude_opponent(original, mask)
        self.assertTrue((result[:2, :2] == 0).all())
        self.assertTrue((result[2:, :] == 200).all())
        self.assertTrue((original == 200).all())

    def test_read_poses_receives_masked_image(self):
        from clip2rig.tracking.pose_reading import read_poses
        image = np.full((4, 4, 3), 255, np.uint8)
        mask = np.array([[1, 0], [0, 0]], bool)
        seen = []
        def read(_pose, _second, frame, _box):
            seen.append(frame.copy())
            return {'neck': (np.array([1, 1]), True)}, 0
        with patch("clip2rig.tracking.pose_reading.decode_frames", return_value=iter([(0, image)])), \
             patch("clip2rig.tracking.pose_reading.read_joints", side_effect=read), \
             patch("clip2rig.tracking.pose_reading.confident", return_value=True):
            read_poses(None, None, [{0: np.array([0., 0., 4., 4.])}], 1, lambda *a: None,
                       opponent_masks={0: mask})
        self.assertTrue((seen[0][:2, :2] == 0).all())
        self.assertTrue((seen[0][2:, :] == 255).all())

    def test_refind_rejects_opponent_and_reports_distance(self):
        boxes = [[100, 50, 160, 250], [300, 50, 360, 250]]
        reader = Reader(boxes, [SUBJECT, SUBJECT])
        selected = find_again(reader, looks_of(SUBJECT), 110., [10], opponent_box=np.array(boxes[0]), with_score=True)
        self.assertEqual(selected[0], 10)
        np.testing.assert_allclose(selected[1], boxes[1])
        self.assertAlmostEqual(selected[2], 0.)
        self.assertIsNone(find_again(reader, looks_of(SUBJECT), 110., [10]))

    def test_refind_uses_opponent_position_at_each_frame(self):
        boxes = [[100, 50, 160, 250], [300, 50, 360, 250]]
        reader = Reader(boxes, [SUBJECT, SUBJECT])
        found = find_again(reader, looks_of(SUBJECT), 110., [5], opponent_box=lambda i: np.array(boxes[1]), with_score=True)
        np.testing.assert_allclose(found[1], boxes[0])

    def test_lost_in_final_chunk_prompts_again(self):
        seed = np.array([5., 5., 20., 20.])
        rival = np.array([30., 5., 45., 20.])
        mask = np.zeros((128, 128), bool)
        mask[13:50, 76:115] = True
        frames = [np.full((50, 50, 3), 100, np.uint8) for _ in range(12)]
        calls = []
        def propagate(_model, chunk, prompt, sb, sm, ob, om, reverse, keep, previous):
            calls.append((prompt, sb, om))
            size = len(chunk[0])
            found = {i: (seed if len(calls) > 1 or i < 2 else None) for i in range(size)}
            return found, {i: mask for i in range(size)}, [None, np.ones((50, 50), bool)]
        class ReaderMock:
            def scored(self, index):
                return np.array([seed]), np.array([.9])
            def describe(self, index, boxes):
                return [np.ones((16, 8), np.float32) / 128]
        ref = np.ones((16, 8), np.float32) / 128
        with patch("clip2rig.tracking.sam_video.load_chunk", side_effect=lambda c, ids: ([frames[i] for i in ids], None)), \
             patch('clip2rig.tracking.opponent_tracking.propagate_pair', side_effect=propagate), \
             patch('clip2rig.tracking.sam_tracking.appearance', return_value=ref):
            counted = []
            result = track_pair_direction(None, ReaderMock(), None, 0, seed, rival, 0, 12, 1, ref, 1, 1, counted.append, {})
        # the frames gone through a second time are not new ones
        self.assertEqual(sum(counted), 12)
        self.assertGreaterEqual(len(calls), 2)
        self.assertIsNotNone(calls[1][2])
        self.assertIn(11, result)

    def test_sam_sections_routes_two_anchors_to_pair_tracker(self):
        from clip2rig.tracking.sam_tracking import sam_sections
        subject = np.array([1., 1., 10., 20.])
        rival = np.array([30., 1., 40., 20.])
        class ReaderMock:
            def boxes(self, index):
                return np.array([subject, rival])
            def describe(self, index, boxes):
                return [np.ones((16, 8), np.float32)]
        def pair(_capture, _reader, _model, anchor, seed, other, start, end, step, *args):
            np.testing.assert_array_equal(seed, subject)
            np.testing.assert_array_equal(other, rival)
            return {anchor: seed}
        with patch("clip2rig.tracking.sam_video.predictor", return_value=object()), \
             patch('clip2rig.tracking.opponent_tracking.track_pair_direction', side_effect=pair) as call:
            tracks, _ = sam_sections(None, ReaderMock(), {5: [5, 5]}, [(5, 0, 10)], (50, 30),
                                     '/models', 30, lambda *args: None,
                                     lambda reader, anchor, point, start, end, reach: (anchor, subject),
                                     cuts=[0, 10], search_unmarked=False,
                                     opponent_marks={5: [35, 5]}, opponent_masks={})
        self.assertEqual(call.call_count, 2)
        self.assertIn(5, tracks[0])

    def test_cache_distinguishes_opponent_anchors(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'preview.mp4'
            video.touch()
            default = JobCache(video).stamp
            a = JobCache(video, {1: [2, 3]}).stamp
            b = JobCache(video, {1: [4, 3]}).stamp
            self.assertEqual(len({default, a, b}), 3)

    def test_missing_opponent_falls_back_and_records_warning(self):
        from clip2rig.diagnostics import Diagnostics
        from clip2rig.tracking.sam_tracking import sam_sections
        subject = np.array([1., 1., 10., 20.])
        class ReaderMock:
            def boxes(self, index):
                return np.array([subject])
            def describe(self, index, boxes):
                return [np.ones((16, 8), np.float32)]
        diag = Diagnostics('/tmp/video.mp4', 10)
        paired = set()
        def single(*args, **kwargs):
            diag.direction_masks = {5: {'source': 'sam', 'sam': None}}
            return {5: subject}, False
        with diag, patch("clip2rig.tracking.sam_video.predictor", return_value=object()), \
             patch('clip2rig.tracking.sam_tracking.track_direction', side_effect=single) as single_call, \
             patch("clip2rig.tracking.sam_video.load_chunk"), \
             patch("clip2rig.tracking.sam_click.click_seed", return_value=None), \
             patch('clip2rig.tracking.opponent_tracking.track_pair_direction') as pair_call:
            tracks, _ = sam_sections(None, ReaderMock(), {5: [5, 5]}, [(5, 0, 10)], (50, 30),
                                     '/models', 30, lambda *args: None,
                                     lambda *args: (5, subject), cuts=[0, 10], search_unmarked=False,
                                     opponent_marks={5: [35, 5]}, paired_shots=paired)
        self.assertEqual(single_call.call_count, 2)
        pair_call.assert_not_called()
        self.assertIn(5, tracks[0])
        self.assertEqual(paired, set())
        self.assertEqual(diag.rows[5]['warnings'][0]['code'], 'opponent_anchor_not_found')

    def test_missing_nearest_opponent_uses_another_in_same_shot(self):
        from clip2rig.tracking.sam_tracking import sam_sections
        subject = np.array([1., 1., 10., 20.])
        rival = np.array([30., 1., 40., 20.])
        class ReaderMock:
            def boxes(self, index):
                return np.array([subject] if index == 5 else [subject, rival])
            def describe(self, index, boxes):
                return [np.ones((16, 8), np.float32)]
        with patch("clip2rig.tracking.sam_video.predictor", return_value=object()), \
             patch('clip2rig.tracking.sam_tracking.track_direction', return_value=({5: rival}, False)), \
             patch('clip2rig.tracking.opponent_tracking.track_pair_direction', return_value={5: subject}) as pair:
            paired = set()
            sam_sections(None, ReaderMock(), {5: [5, 5]}, [(5, 0, 10)], (50, 30), '/models', 30,
                         lambda *args: None, lambda *args: (5, subject), cuts=[0, 10],
                         search_unmarked=False, opponent_marks={5: [35, 5], 7: [35, 5]}, paired_shots=paired)
        self.assertEqual(pair.call_count, 2)
        self.assertEqual(paired, {0})

    def test_presence_only_skips_paired_shots(self):
        from clip2rig.tracking.subject_presence import check_presence
        states = check_presence(None, [], [0, 3, 6], 30, (50, 30), skip_shots={1})
        self.assertEqual(states, ['unconfirmed'] * 3 + ['lost_track'] * 3)


if __name__ == '__main__':
    unittest.main()

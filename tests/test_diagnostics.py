import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from clip2rig.diagnostics import Diagnostics, read_frame, unpack_mask
from clip2rig import pipeline
from tools.diag_frame import render, selected_mask


class DiagnosticsTest(unittest.TestCase):
    def test_selected_mask_reads_only_the_recorded_run(self):
        import gzip
        case = json.loads((Path(__file__).parent / 'test_data' / 'diag_015_mask.json').read_text())
        row = {'frame': case['frame'], 'sam': case['sam']}
        self.assertNotIn('mask64', row['sam'])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'diag'
            folder.mkdir()
            other = {'frame': case['frame'], 'sam': {'id': case['sam']['id'] + 1, 'mask64': 'wrong'}}
            with gzip.open(folder / 'sam_runs.jsonl.gz', 'wt') as out:
                for entry in (other, case['run']):
                    out.write(json.dumps(entry) + '\n')
            encoded = selected_mask(tmp, row)
            self.assertEqual(encoded, case['run']['sam']['mask64'])
            self.assertGreater(unpack_mask(encoded).sum(), 0)
            self.assertIsNone(selected_mask(tmp, {'frame': row['frame'], 'sam': None}))
            self.assertIsNone(selected_mask(tmp, {'frame': row['frame'] + 1, 'sam': row['sam']}))

    def test_round_trip_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            video = job / 'preview.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((64, 64, 3), np.uint8))
            writer.release()
            diag = Diagnostics(video, 1)
            diag.index = 0
            diag.raw_pose(np.array([[[10., 20.]]]), np.array([[.75]]), {'nose': 0})
            mask = np.zeros((64, 64), np.uint8)
            mask[10:20, 20:30] = 1
            import base64
            diag.rows[0]['sam'] = {'box': [0, 0, 30, 30], 'area': 100, 'confidence': None,
                                   'mask64': base64.b64encode(np.packbits(mask).tobytes()).decode()}
            poses = [{'nose': {'x': 10., 'y': 20., 'status': 'missing'}}]
            diag.finish(poses, [0], [0], ['present'], {0: [0, 0, 30, 30]}, set(), {0: 'rtmpose'})
            diag.write()
            row = read_frame(job, 0)
            self.assertEqual(row['rtmpose'][0]['nose'], [10., 20., .75])
            self.assertEqual(row['sources']['nose'], 'unknown')
            np.testing.assert_array_equal(unpack_mask(row['sam']['mask64']), mask)
            self.assertEqual(render(job, 0).shape, (64, 64, 3))
            from clip2rig.diagnostics import MotionDiagnostics
            raw = {'frames': [{'joints': {'nose': {'x': 10., 'y': 20., 'status': 'tracked'}}}]}
            after = {'frames': [{'joints': {'nose': {'x': 15., 'y': 24., 'status': 'tracked'}}}]}
            trace = MotionDiagnostics(job, raw, 2)
            trace.capture('stretch', after)
            trace.write()
            with patch('tools.diag_frame.cv2.arrowedLine', wraps=cv2.arrowedLine) as arrow:
                render(job, 0)
                self.assertEqual(arrow.call_args.args[1:3], ((10, 20), (15, 24)))
            with self.assertRaises(ValueError):
                read_frame(job, 2)

    def test_enabled_does_not_change_pose_result(self):
        info = {'frameCount': 2, 'fps': 30, 'width': 64, 'height': 64}
        reading = {n: (np.array([float(i), float(i)]), True) for i, n in enumerate(
            ['neck', 'pelvis', 'left_shoulder', 'right_shoulder'])}
        result = ([reading, reading], [0, 0], [], [], ['present'] * 2,
                  {0: np.array([0, 0, 20, 20]), 1: np.array([0, 0, 20, 20])}, set(), {})
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'track_subject', return_value=result), \
             patch.object(pipeline, 'consistent_sides', side_effect=lambda p, v, *a: (p, v, {})), \
             patch.object(pipeline, 'recover_poses', side_effect=lambda read, p, v, *a: np.zeros_like(v)), \
             patch.object(pipeline, 'fill_torso', side_effect=lambda p, v, *a: np.zeros_like(v)):
            video = Path(tmp) / 'preview.mp4'
            with patch.dict(os.environ, {'CLIP2RIG_DIAG': '0'}):
                off = pipeline.subject_pose(video, info, {}, lambda *a: None)
            with patch.dict(os.environ, {'CLIP2RIG_DIAG': '1'}):
                on = pipeline.subject_pose(video, info, {}, lambda *a: None)
            self.assertEqual(json.dumps(off), json.dumps(on))
            with patch.object(pipeline, 'read_project', return_value={}), \
                 patch.object(pipeline, 'make_project', return_value=({'layers': [{'skeleton': {'bones': []}}]}, {}, [])), \
                 patch.object(pipeline, 'verify'):
                pipeline.export_rig(Path(tmp), info, off[0], 'RTMPose', off[1], off[2], off[4], off[5])
                rig_off = (Path(tmp) / 'rig.json').read_bytes()
                pipeline.export_rig(Path(tmp), info, on[0], 'RTMPose', on[1], on[2], on[4], on[5])
                self.assertEqual(rig_off, (Path(tmp) / 'rig.json').read_bytes())
            self.assertTrue((Path(tmp) / 'diag' / 'frames.jsonl.gz').exists())


class DiagnosticProvenanceTest(unittest.TestCase):
    def test_splice_and_final_owner_keep_their_own_masks(self):
        from clip2rig.tracking import sam_tracking as sam, sam_video
        box = np.array([0., 0., 20., 20.])
        with tempfile.TemporaryDirectory() as tmp, Diagnostics(Path(tmp) / 'preview.mp4', 5) as diag:
            def propagate(_model, _loaded, _prompt, *_args, **_kwargs):
                for local, index in enumerate(diag.sam_indices):
                    diag.sam_run[index] = {'id': diag.sam_sequence, 'box': box.tolist(),
                                           'mask64': str(index), 'object_score_logit': 2., 'predicted_iou': .8}
                return {i: box for i in range(len(diag.sam_indices))}, None
            with patch.object(sam_video, 'load_chunk', side_effect=lambda _c, ids: ([np.zeros((4, 4, 3)) for _ in ids], None)), \
                 patch.object(sam_video, 'propagate', side_effect=propagate), \
                 patch.object(sam, 'appearance', return_value=None), \
                 patch.object(sam, 'leaves_known', return_value=2):
                boxes, spliced = sam.track_direction(None, None, None, 0, box, 0, 5, 1, (20, 20), None, 1,
                                                      skip=1, known={2: box, 3: box, 4: box})
            self.assertTrue(spliced)
            self.assertEqual(set(boxes), set(range(5)))
            provenance = diag.direction_masks
            self.assertEqual(provenance[1]['source'], 'sam')
            self.assertEqual(provenance[2]['source'], 'cache')
            first = provenance[1]['sam']
            later = {'id': 99, 'mask64': 'other', 'object_score_logit': -3., 'predicted_iou': .1}
            diag.track_masks = [provenance, {1: {'source': 'sam', 'sam': later},
                                            2: {'source': 'interpolated', 'sam': None},
                                            3: {'source': 'bridge', 'sam': None}}]
            diag.select_tracks([boxes, {1: box, 2: box, 3: box}])
            self.assertEqual(diag.rows[0]['sam']['id'], first['id'])
            self.assertEqual(diag.rows[1]['sam']['id'], 99)
            self.assertEqual(diag.rows[1]['sam']['object_score_logit'], -3.)
            for index, source in ((2, 'interpolated'), (3, 'bridge')):
                self.assertEqual(diag.rows[index]['mask_source'], source)
                self.assertIsNone(diag.rows[index]['sam'])
            self.assertTrue(diag.rows[4]['cache_hit'])
            self.assertEqual(len(diag.sam_runs), 5)

    def test_bridge_marks_the_committed_span_without_masks(self):
        from clip2rig.tracking import sam_tracking as sam, sam_video
        box = np.array([0., 0., 20., 20.])
        tracks = [{0: box, 3: box}]
        presence = ['tracked', 'lost_track', 'lost_track', 'recovered']
        with tempfile.TemporaryDirectory() as tmp, Diagnostics(Path(tmp) / 'preview.mp4', 4) as diag, \
             patch.object(sam_video, 'load_chunk', return_value=None), \
             patch.object(sam_video, 'propagate', return_value=({i: box for i in range(4)}, None)), \
             patch.object(sam, 'overlap', return_value=1.), \
             patch('clip2rig.tracking.subject_presence.same_motion', return_value=True):
            diag.track_masks = [{}]
            sam.bridge_mask_gaps(None, None, tracks, presence, [0, 4], 10)
            diag.select_tracks(tracks)
            for i in (1, 2):
                self.assertEqual(diag.rows[i]['mask_source'], 'bridge')
                self.assertIsNone(diag.rows[i]['sam'])
            self.assertEqual(presence[1:3], ['recovered', 'recovered'])

    def test_motion_trace_has_actual_outlier_gap_and_displacements(self):
        from clip2rig.diagnostics import MotionDiagnostics, read_motion_frame
        from clip2rig.motion.motion_cleanup import cleanup_human
        from clip2rig.motion.fixed_bones import fixed_rig
        from tests.test_motion_cleanup import sample
        raw = sample()
        with tempfile.TemporaryDirectory() as tmp:
            diag = MotionDiagnostics(tmp, raw, 2)
            clean = cleanup_human(raw, diag=diag)
            fixed = fixed_rig(clean, raw=raw, diag=diag)
            diag.capture('stretch', clean)
            diag.capture('fixed', fixed)
            diag.write()
            spike = read_motion_frame(tmp, 7)['joints']['nose']
            self.assertIn('outlier', spike['stages']['stretch']['reasons'])
            self.assertTrue(spike['stages']['stretch']['filtered'])
            self.assertGreater(spike['stages']['stretch']['distance_px'], 100)
            self.assertEqual(spike['stages']['stretch']['after'][0], clean['frames'][7]['joints']['nose']['x'])
            self.assertEqual(spike['stages']['fixed']['after'][0], fixed['frames'][7]['joints']['nose']['x'])
            gap = read_motion_frame(tmp, 16)['joints']['nose']['stages']['stretch']
            self.assertIn('unavailable_gap', gap['reasons'])
            self.assertFalse(read_motion_frame(tmp, 7)['cache_hit']['stretch'])
            diag.capture('stretch', clean, cache_hit=True)
            diag.write()
            self.assertTrue(read_motion_frame(tmp, 7)['cache_hit']['stretch'])
            self.assertIsNone(read_motion_frame(tmp, 7)['joints']['nose']['stages']['stretch']['filtered'])

    def test_selected_mask_thinning_does_not_remove_run_mask(self):
        import gzip
        with tempfile.TemporaryDirectory() as tmp, Diagnostics(Path(tmp) / 'preview.mp4', 1) as diag:
            sam = {'id': 1, 'mask64': 'encoded'}
            diag.sam_runs = [{'frame': 0, 'sam': sam}]
            diag.track_masks = [{0: {'source': 'sam', 'sam': sam}}]
            diag.select_tracks([{0: [0, 0, 1, 1]}])
            diag.finish([{'nose': {'x': 1, 'y': 1, 'status': 'tracked'}}], [0], [],
                        ['tracked'], {0: [0, 0, 1, 1]}, set(), {})
            diag.write()
            self.assertNotIn('mask64', read_frame(tmp, 0)['sam'])
            with gzip.open(Path(tmp) / 'diag' / 'sam_runs.jsonl.gz', 'rt') as source:
                self.assertEqual(json.loads(source.readline())['sam']['mask64'], 'encoded')

    def test_pose_cache_hit_is_explicit(self):
        from clip2rig.tracking import pose_reading
        box = np.array([0., 0., 20., 20.])
        class Cache:
            hits = {}
            def poses(self): return {0: {'cached': True}}
            def reusable_pose(self, cache, index, box): return {'nose': (np.array([1., 1.]), True)}
            def save_poses(self, entries): pass
        with tempfile.TemporaryDirectory() as tmp, Diagnostics(Path(tmp) / 'preview.mp4', 1) as diag, \
             patch.object(pose_reading, 'decode_frames', return_value=[]), \
             patch.dict(os.environ, {'CLIP2RIG_AFTERIMAGE_GUARD': '0'}):
            pose_reading.read_poses(None, None, [{0: box}], 1, lambda *args: None, cache=Cache())
            self.assertTrue(diag.rows[0]['cache_hit'])
            self.assertTrue(diag.rows[0]['pose_cache_hit'])
            self.assertNotIn('rtmpose', diag.rows[0])

    def test_mixed_cache_interpolation_marks_cache_dependency(self):
        from clip2rig.tracking.sam_tracking import diagnostic_interpolation
        tracks = {0: [0], 1: [1], 2: [2]}
        boxes = {0: [0], 2: [2]}
        provenance = {0: {'source': 'cache', 'sam': None, 'cache_hit': True},
                      2: {'source': 'sam', 'sam': {'id': 1}}}
        middle = diagnostic_interpolation(tracks, boxes, provenance)[1]
        self.assertEqual(middle['source'], 'interpolated')
        self.assertTrue(middle['cache_hit'])
        self.assertIsNone(middle['sam'])

    def test_cached_direction_and_stride_interpolation(self):
        from clip2rig.tracking import sam_tracking as sam, sam_video
        box = np.array([0., 0., 20., 20.])
        class Cache:
            def last_track(self, _marks): return {}
            def section_key(self, *args): return 'key'
            def direction(self, _key, _start, _end, step): return {0: box, 2: box} if step == 1 else {}
            def save_track(self, *args): pass
        with tempfile.TemporaryDirectory() as tmp, Diagnostics(Path(tmp) / 'preview.mp4', 3) as diag, \
             patch.object(sam_video, 'predictor', return_value=None), patch.dict(os.environ, {'CLIP2RIG_TRACKER': 'sam'}):
            tracks, _ = sam.sam_sections(None, None, {0: [1, 1]}, [(0, 0, 3)], (20, 20), tmp, 60,
                                         lambda *args: None, None, [0, 3], Cache(), False)
            diag.select_tracks(tracks)
            self.assertEqual(diag.rows[0]['mask_source'], 'cache')
            self.assertEqual(diag.rows[1]['mask_source'], 'interpolated')
            self.assertTrue(diag.rows[1]['cache_hit'])
            self.assertIsNone(diag.rows[1]['sam'])


class SamScoresTest(unittest.TestCase):
    def test_decoder_scores_follow_each_mask(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is required; run this test in the container')
        from contextlib import nullcontext
        from clip2rig.tracking import sam_video

        class Decoder(torch.nn.Module):
            def forward(self, value):
                return (None, torch.tensor([[value / 10]]), None, torch.tensor([[value]]))

        class Predictor:
            def __init__(self): self.sam_mask_decoder = Decoder()
            def init_state(self, **kwargs): return {}
            def add_new_points_or_box(self, state, **kwargs): self.sam_mask_decoder(1.)
            def propagate_in_video(self, state, **kwargs):
                yield 0, [1], torch.ones((1, 1, 4, 4))
                self.sam_mask_decoder(2.)
                yield 1, [1], torch.ones((1, 1, 4, 4))
            def reset_state(self, state): pass

        frames = [np.zeros((4, 4, 3), np.uint8)] * 2
        with tempfile.TemporaryDirectory() as tmp, Diagnostics(Path(tmp) / 'preview.mp4', 2) as diag, \
             patch.object(sam_video, 'preloaded', return_value=nullcontext()), \
             patch.object(torch, 'autocast', return_value=nullcontext()), \
             patch.object(sam_video, 'tensor_box', return_value=np.array([0., 0., 4., 4.])):
            diag.start_sam_run([0, 1])
            sam_video.propagate(Predictor(), (frames, None), 0, box=[0, 0, 4, 4])
            diag.end_sam_run()
            self.assertEqual(diag.sam_run[0]['object_score_logit'], 1.)
            self.assertEqual(diag.sam_run[1]['object_score_logit'], 2.)
            self.assertAlmostEqual(diag.sam_run[1]['predicted_iou'], .2)


class MotionPipelineIntegrationTest(unittest.TestCase):
    def test_warm_motion_records_build_and_cache_without_changing_outputs(self):
        try:
            import flask  # noqa: F401
        except ImportError:
            self.skipTest('flask is required; run this test in the container')
        import importlib
        from tests.test_motion_cleanup import sample
        from clip2rig.diagnostics import read_motion_frame
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'RUNTIME', Path(tmp) / 'runtime'):
            server = importlib.import_module('server')
            from clip2rig.web import run_files
            class Stages:
                def start(self, *_args): pass
                def done(self, *_args): pass
            folders = [Path(tmp) / name for name in ('off', 'on')]
            for folder in folders:
                folder.mkdir()
                (folder / 'rig.json').write_text(json.dumps(sample()))
                (folder / 'skeleton.moho').write_bytes(b'fake')
            def write_fake(_data, path, **_kwargs):
                path.write_bytes(b'fake project')
            with patch.object(run_files, 'write_motion_project', side_effect=write_fake):
                with patch.dict(os.environ, {'CLIP2RIG_DIAG': '0'}):
                    run_files.warm_motion(folders[0], Stages())
                with patch.dict(os.environ, {'CLIP2RIG_DIAG': '1'}):
                    run_files.warm_motion(folders[1], Stages())
                    row = read_motion_frame(folders[1], 7)
                    self.assertFalse(row['cache_hit']['stretch'])
                    self.assertFalse(row['cache_hit']['fixed'])
                    run_files.warm_motion(folders[1], Stages())
                    row = read_motion_frame(folders[1], 7)
                    self.assertTrue(row['cache_hit']['stretch'])
                    self.assertTrue(row['cache_hit']['fixed'])
            self.assertEqual((folders[0] / 'rig.json').read_bytes(), (folders[1] / 'rig.json').read_bytes())
            for name in ('stretch-s2.json', 'fixed-s2.json'):
                self.assertEqual((folders[0] / run_files.MOTION_VERSION / name).read_bytes(),
                                 (folders[1] / run_files.MOTION_VERSION / name).read_bytes())


if __name__ == '__main__':
    unittest.main()

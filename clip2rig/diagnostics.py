"""Optional, observational per-frame diagnostics for the human tracker.

Null fields mean the observation was unavailable (e.g. a cache hit), not zero.
Frame numbers are zero-based, as in rig.json.
"""
import base64
from contextvars import ContextVar
import gzip
import json
import logging
from functools import wraps
import os
from pathlib import Path

import numpy as np

_current = ContextVar('diagnostics', default=None)


def current():
    return _current.get()


def enabled():
    return os.environ.get('CLIP2RIG_DIAG', '1') != '0'


def observational(method):
    @wraps(method)
    def guarded(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception:
            logging.exception("Diagnostic capture failed in %s", method.__name__)
    return guarded


class Diagnostics:
    def __init__(self, video, count):
        self.video = Path(video)
        self.rows = [{'frame': i} for i in range(count)]
        self.index = None
        self.sam_indices = None
        self.sam_run = None
        self.sam_sequence = 0
        self.track_masks = []
        self.sam_runs = []
        self.fab_selected = set()
        self.all_masks = os.environ.get('CLIP2RIG_DIAG_MASKS', '') == 'all'

    def __enter__(self):
        self.token = _current.set(self)
        return self

    def __exit__(self, *_args):
        _current.reset(self.token)

    @observational
    def raw_pose(self, points, scores, names):
        if self.index is None:
            return
        coco = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder',
                'right_shoulder', 'left_elbow', 'right_elbow', 'left_front_paw', 'right_front_paw',
                'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_hind_paw', 'right_hind_paw']
        raw = {name: [float(points[0, i, 0]), float(points[0, i, 1]), float(scores[0, i])]
               for i, name in enumerate(coco) if i < points.shape[1]}
        self.rows[self.index].setdefault('rtmpose', []).append(raw)

    @observational
    def start_sam_run(self, indices):
        self.sam_indices = indices
        self.sam_sequence += 1
        self.sam_run = {}

    @observational
    def end_sam_run(self):
        if self.sam_run is not None:
            self.sam_runs.extend({'frame': index, 'sam': sam} for index, sam in self.sam_run.items())
        self.sam_indices = None

    @observational
    def mask(self, local, visible, box, scores=None):
        if self.sam_indices is None or self.sam_run is None or local >= len(self.sam_indices):
            return
        import torch.nn.functional as F
        index = self.sam_indices[local]
        small = F.interpolate(visible[None, None].float(), size=(64, 64), mode='nearest')[0, 0]
        self.sam_run[index] = {'id': self.sam_sequence, 'box': None if box is None else np.asarray(box).tolist(),
                               'area': int(visible.sum().item()), 'object_score_logit': (scores or {}).get('object_score_logit'),
                               'predicted_iou': (scores or {}).get('predicted_iou'),
                               'mask64': base64.b64encode(np.packbits(small.cpu().numpy().astype(np.uint8)).tobytes()).decode('ascii')}

    @observational
    def select_tracks(self, tracks):
        # Same ownership rule as read_poses and final box flattening: later track wins.
        for section, track in enumerate(tracks):
            provenance = self.track_masks[section] if section < len(self.track_masks) else {}
            for index in track:
                entry = provenance.get(index)
                row = self.rows[index]
                sam = entry.get('sam') if entry else None
                row['sam'] = dict(sam) if sam is not None else None
                row['mask_source'] = entry.get('source') if entry else ('detector_recovery' if row.get('_recovered') else 'unavailable')
                row['track_id'] = section
                row['track_cache_hit'] = bool(entry and entry.get('cache_hit'))
                row['cache_hit'] = row['track_cache_hit'] or bool(row.get('pose_cache_hit'))

    @observational
    def finish(self, poses, sections, cuts, presence, boxes, disputed, sources, observations=None):
        for i, row in enumerate(self.rows):
            row.setdefault('sam', None)
            row.setdefault('mask_source', None)
            row.setdefault('track_id', None)
            row.setdefault('cache_hit', False)
            row.setdefault('rtmpose', None)
            row.setdefault('fab', None)
            row['box'] = np.asarray(boxes[i]).tolist() if i in boxes else None
            row['cut'] = i in cuts
            row['presence'] = presence[i] if presence else None
            row['section'] = sections[i]
            row['disputed'] = i in disputed
            row['final'] = poses[i]
            row['sources'] = {name: ('inferred' if point.get('status') == 'inferred' else
                                     ('held' if observations is not None and observations[i] is None else 'unknown')
                                     if point.get('status') == 'missing' else sources.get(i, 'unknown'))
                              for name, point in poses[i].items()}
            reasons = []
            if i not in boxes:
                reasons.append('no_subject_box')
            if any(point.get('status') == 'missing' for point in poses[i].values()):
                reasons.append('missing_joint')
            if i in disputed:
                reasons.append('readers_disagree')
            row['reasons'] = reasons
            row['filtered'] = None  # later motion cleanup is a separate export operation
            row['discarded'] = i not in boxes
            if row['sam'] is not None and not self.all_masks and not reasons:
                row['sam'].pop('mask64', None)

    def write(self):
        folder = self.video.parent / 'diag'
        folder.mkdir(exist_ok=True)
        temp = folder / 'frames.jsonl.gz.tmp'
        try:
            with gzip.open(temp, 'wt', encoding='utf-8') as out:
                for row in self.rows:
                    out.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            temp.replace(folder / 'frames.jsonl.gz')
            temp_runs = folder / 'sam_runs.jsonl.gz.tmp'
            try:
                with gzip.open(temp_runs, 'wt', encoding='utf-8') as out:
                    for entry in self.sam_runs:
                        out.write(json.dumps(entry, separators=(',', ':'), allow_nan=False) + '\n')
                temp_runs.replace(folder / 'sam_runs.jsonl.gz')
            finally:
                temp_runs.unlink(missing_ok=True)
        finally:
            temp.unlink(missing_ok=True)


def read_frame(job, frame):
    with gzip.open(Path(job) / 'diag' / 'frames.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['frame'] == frame:
                return row
    raise ValueError(f'Frame {frame} not found')


def unpack_mask(encoded):
    return np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)).reshape(64, 64)


class MotionDiagnostics:
    """Observations from the default preview build; never modifies the rig."""
    def __init__(self, folder, raw, smooth):
        self.folder, self.raw, self.smooth = Path(folder), raw, smooth
        self.reasons = {}
        self.stages = {}

    @observational
    def mark(self, stage, reason, mask, names):
        for i, j in np.argwhere(mask):
            self.reasons.setdefault((stage, int(i), names[int(j)]), set()).add(reason)

    @observational
    def capture(self, stage, result, cache_hit=False):
        self.stages[stage] = (result, cache_hit)

    def write(self):
        folder = self.folder / 'diag'
        folder.mkdir(exist_ok=True)
        temp = folder / 'motion.jsonl.gz.tmp'
        try:
            with gzip.open(temp, 'wt', encoding='utf-8') as out:
                for i, frame in enumerate(self.raw['frames']):
                    joints = {}
                    for name, before in frame['joints'].items():
                        item = {'before': [before['x'], before['y']], 'stages': {}}
                        for stage, (result, hit) in self.stages.items():
                            after = result['frames'][i]['joints'][name]
                            delta = [after['x'] - before['x'], after['y'] - before['y']]
                            reasons = sorted(self.reasons.get((stage, i, name), ()))
                            if hit:
                                reasons.append('cache_details_unavailable')
                            item['stages'][stage] = {'after': [after['x'], after['y']],
                                'delta_px': delta, 'distance_px': float(np.hypot(*delta)),
                                'status': after['status'], 'reasons': reasons,
                                'filtered': None if hit else 'outlier' in reasons,
                                'interpolated': None if hit else 'gap_interpolation' in reasons}
                        joints[name] = item
                    out.write(json.dumps({'frame': i, 'smooth': self.smooth,
                        'cache_hit': {stage: hit for stage, (_, hit) in self.stages.items()},
                        'joints': joints}, separators=(',', ':'), allow_nan=False) + '\n')
            temp.replace(folder / 'motion.jsonl.gz')
        finally:
            temp.unlink(missing_ok=True)


def read_motion_frame(job, frame):
    path = Path(job) / 'diag' / 'motion.jsonl.gz'
    if not path.exists():
        return None
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return next((row for line in stream if (row := json.loads(line))['frame'] == frame), None)

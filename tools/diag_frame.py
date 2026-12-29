#!/usr/bin/env python3
"""Render a zero-based diagnostic frame: python tools/diag_frame.py JOB FRAME."""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from clip2rig.diagnostics import read_frame, read_motion_frame, unpack_mask


def selected_mask(job, row):
    """Return only the winning SAM run's mask, if it was recorded.

    Ordinary frames omit mask64 in frames.jsonl.gz to save space; the mask
    remains in sam_runs. Interpolated and cached boxes have no SAM owner and
    must not accidentally inherit another run's mask.
    """
    sam = row.get('sam') or {}
    if sam.get('mask64'):
        return sam['mask64']
    run_id = sam.get('id')
    path = Path(job) / 'diag' / 'sam_runs.jsonl.gz'
    if run_id is None or not path.is_file():
        return None
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            entry = json.loads(line)
            candidate = entry.get('sam') or {}
            if entry.get('frame') == row['frame'] and candidate.get('id') == run_id:
                return candidate.get('mask64')
    return None


def render(job, index):
    row = read_frame(job, index)
    capture = cv2.VideoCapture(str(Path(job) / 'preview.mp4'))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f'Could not decode frame {index}')
    sam = row.get('sam') or {}
    encoded = selected_mask(job, row)
    if encoded:
        mask = cv2.resize(unpack_mask(encoded), (image.shape[1], image.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        image[mask] = (image[mask] * .65 + np.array([255, 120, 0]) * .35).astype(np.uint8)
    box = sam.get('box') or row.get('box')
    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 200, 0), 2)
    def draw(points, color, kind):
        for name, p in points.items():
            if kind == 'final':
                x, y, score = p['x'], p['y'], p['status']
            else:
                x, y, score = p
            if not np.isfinite([x, y]).all():
                continue
            pos = (int(x), int(y))
            cv2.circle(image, pos, 4, color, -1)
            label = f'{name} {score:.2f}' if isinstance(score, (float, int)) else f'{name} {score}'
            cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)
    for raw in row.get('rtmpose') or []:
        draw(raw, (0, 255, 0), 'raw')
    draw(row.get('fab') or {}, (255, 0, 255), 'raw')
    draw(row.get('final', {}), (0, 0, 255), 'final')
    motion = read_motion_frame(job, index)
    if motion:
        for joint in motion['joints'].values():
            stage = joint.get('stages', {}).get('stretch')
            if stage and stage['distance_px'] > .5:
                before, after = joint['before'], stage['after']
                if np.isfinite(before + after).all():
                    cv2.arrowedLine(image, tuple(map(int, before)), tuple(map(int, after)),
                                    (0, 255, 255), 1, cv2.LINE_AA, tipLength=.25)
    cv2.putText(image, f"mask_source: {row.get('mask_source') or 'none'}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, 'SAM cyan | RTMPose green | FAB magenta | final red | cleanup yellow', (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('frame', type=int)
    parser.add_argument('--out', type=Path, help='Output PNG (default: diag/frame-N.png)')
    args = parser.parse_args()
    path = args.out or args.job / 'diag' / f'frame-{args.frame}.png'
    if not cv2.imwrite(str(path), render(args.job, args.frame)):
        raise OSError(f'Could not write {path}')
    print(path)


if __name__ == '__main__':
    main()

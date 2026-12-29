"""Compare tracked rat landmarks and render the selected 2D skeleton."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


JOINTS = ["nose", "neck", "pelvis", "right_front_paw", "left_front_paw",
          "right_hind_paw", "left_hind_paw"]
EDGES = [
    ("pelvis", "neck"), ("neck", "nose"),
    ("neck", "right_shoulder"), ("neck", "left_shoulder"),
    ("right_shoulder", "right_elbow"), ("left_shoulder", "left_elbow"),
    ("right_elbow", "right_front_paw"), ("left_elbow", "left_front_paw"),
    ("pelvis", "right_hip"), ("pelvis", "left_hip"),
    ("right_hip", "right_knee"), ("left_hip", "left_knee"),
    ("right_knee", "right_hind_paw"), ("left_knee", "left_hind_paw"),
]
# Neck and pelvis have no single equivalent MediaPipe landmark.
MEDIAPIPE_IDS = (0, None, None, 16, 15, 32, 31)
CROP_ORIGIN = (40, 420)


def read_frames(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        rate = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames or rate <= 0:
        raise ValueError(f"Cannot read {path}")
    return frames, rate


def read_marks(path):
    return {int(i): pts for i, pts in json.loads(path.read_text()).items()}


def linear_tracks(marks, count):
    indices = np.arange(count)
    paths = np.empty((count, len(JOINTS), 2))
    for joint in range(len(JOINTS)):
        samples = [(i, pts[joint]) for i, pts in marks.items() if pts[joint]]
        times, points = zip(*samples)
        for axis in range(2):
            paths[:, joint, axis] = np.interp(indices, times, np.asarray(points)[:, axis])
    return paths


def flow_tracks(frames, anchors):
    # Color crop keeps the optical flow focused on the subject.
    offset = np.array([160, 420])
    gray = [cv2.resize(cv2.cvtColor(f[420:1060, 160:600], cv2.COLOR_BGR2GRAY), (220, 320))
            for f in frames]
    records = {}
    for seed, joints in anchors.items():
        indexed = [(j, p) for j, p in enumerate(joints) if p]
        track = {seed: ((np.float32([p for _, p in indexed]) - offset) * .5).astype("float32")}
        good = {seed: np.ones(len(indexed), dtype=bool)}
        for direction in (-1, 1):
            last = seed
            points = track[seed].copy()
            valid = good[seed].copy()
            for step in range(1, 16):
                i = seed + direction * step
                if not 0 <= i < len(frames):
                    break
                next_points, ok, _ = cv2.calcOpticalFlowPyrLK(
                    gray[last], gray[i], points, None, winSize=(17, 17), maxLevel=2
                )
                back, back_ok, _ = cv2.calcOpticalFlowPyrLK(
                    gray[i], gray[last], next_points, None, winSize=(17, 17), maxLevel=2
                )
                valid &= ok[:, 0].astype(bool) & back_ok[:, 0].astype(bool)
                valid &= np.linalg.norm(back - points, axis=1) < 2
                track[i], good[i] = next_points.copy(), valid.copy()
                last, points = i, next_points
        times = sorted(track)
        for column, (joint, _) in enumerate(indexed):
            records[f"{seed},{joint}"] = [{
                "indices": times,
                "xy": [(track[t][column] * 2 + offset).tolist() for t in times],
                "visible": [bool(good[t][column]) for t in times],
            }]
    return records


def combine_tracks(records, anchors, count):
    baseline = linear_tracks(anchors, count)
    residuals = np.zeros_like(baseline)
    weights = np.zeros((count, len(JOINTS)))
    indices = np.arange(count)
    for key, windows in records.items():
        seed, joint = map(int, key.split(","))
        contribution = np.zeros((count, 2))
        overlaps = np.zeros(count)
        for window in windows:
            times = window["indices"]
            first, last = times[0], times[-1]
            frame_ids = indices[first:last+1]
            # Preserve a local track only where the model reports it visible.
            local_visible = np.interp(frame_ids, times, window["visible"]) >= .75
            coords = np.column_stack([
                np.interp(frame_ids, times, np.asarray(window["xy"])[:, axis])
                for axis in range(2)
            ])
            contribution[frame_ids] += coords * local_visible[:, None]
            overlaps[frame_ids] += local_visible
        keep = overlaps > 0
        contribution[keep] /= overlaps[keep, None]
        # Favor the nearest marked pose and blend overlapping predictions.
        distance = np.abs(indices - seed)
        strength = np.maximum(0, 1 - distance / 17) ** 2 * keep
        residuals[:, joint] += (contribution - baseline[:, joint]) * strength[:, None]
        weights[:, joint] += strength

    result = baseline + residuals / np.maximum(weights[..., None], .08)
    # A one-frame smooth removes tracking noise while keeping quick paw reversals.
    result[1:-1] = .15 * result[:-2] + .7 * result[1:-1] + .15 * result[2:]
    for frame, points in anchors.items():
        for joint, point in enumerate(points):
            if point is not None:
                result[frame, joint] = point
    visible = weights > .08
    for frame, points in anchors.items():
        for joint, point in enumerate(points):
            if point is None:
                visible[frame, joint] = False
    return result, visible


def mediapipe_tracks(path, cropped):
    data = json.loads(path.read_text())
    dimensions = np.array([data["width"], data["height"]])
    origin = np.array(CROP_ORIGIN if cropped else (0, 0))
    result = np.full((len(data["frames"]), len(JOINTS), 2), np.nan)
    for i, frame in enumerate(data["frames"]):
        if frame["landmarks"]:
            for j, index in enumerate(MEDIAPIPE_IDS):
                if index is not None:
                    point = frame["landmarks"][index]
                    result[i, j] = np.array([point["x"], point["y"]]) * dimensions + origin
    return result


def contain_paws(frames, tracked, visible):
    projected, seen = tracked.copy(), visible.copy()
    for index, image in enumerate(frames):
        # Green-screen pixels cannot contain extremities of this character.
        blue, green, red = cv2.split(image[420:1060, 160:600])
        foreground = (green.astype("int16") - np.maximum(blue, red) < 65).astype("uint8")
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        yy, xx = np.nonzero(foreground)
        if not len(xx):
            continue
        for joint in range(3, len(JOINTS)):
            x, y = projected[index, joint] - [160, 420]
            ix, iy = round(x), round(y)
            inside = 0 <= iy < foreground.shape[0] and 0 <= ix < foreground.shape[1]
            if inside and foreground[iy, ix]:
                continue
            distance = np.square(xx - x) + np.square(yy - y)
            closest = np.argmin(distance)
            if distance[closest] > 4:
                projected[index, joint] = (xx[closest] + 160, yy[closest] + 420)
                seen[index, joint] = False
    return projected, seen


def score(tracks, markers):
    result = []
    expected = 0
    for frame, points in markers.items():
        for joint, point in enumerate(points):
            if point is None or MEDIAPIPE_IDS[joint] is None:
                continue
            expected += 1
            estimate = tracks[frame, joint]
            if np.isfinite(estimate).all():
                result.append(np.linalg.norm(estimate - point))
    return {
        "matched": len(result),
        "expected": expected,
        "median_px": round(float(np.median(result)), 1) if result else None,
        "p90_px": round(float(np.percentile(result, 90)), 1) if result else None,
        "within_25_px": sum(bool(distance <= 25) for distance in result),
    }


def make_joints(tracked):
    out = dict(zip(JOINTS, tracked))
    neck, pelvis = out["neck"], out["pelvis"]
    spine = pelvis - neck
    across = np.array([spine[1], -spine[0]])
    for side, sign in (("right", -1), ("left", 1)):
        shoulder = neck + .14 * spine + sign * .225 * across
        hip = pelvis + .11 * spine + sign * .235 * across
        out[f"{side}_shoulder"] = shoulder
        out[f"{side}_hip"] = hip
        out[f"{side}_elbow"] = .47 * shoulder + .53 * out[f"{side}_front_paw"]
        out[f"{side}_knee"] = .47 * hip + .53 * out[f"{side}_hind_paw"]
    return out


def write_selected(directory, frames, fps, selected, tracked, visible, prefix="best"):
    path = directory / f"{prefix}-overlay-raw.mp4"
    # Preview keeps source pixels and removes the empty margin around the subject.
    x, y, width, height = 160, 400, 440, 680
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise ValueError(f"Cannot create {path}")
    data = []
    try:
        for i, (frame, sample, statuses) in enumerate(zip(frames, tracked, visible)):
            joints = make_joints(sample)
            status = dict(zip(JOINTS, statuses))
            image = frame[y:y+height, x:x+width].copy()
            locations = {name: tuple(np.rint(point - [x, y]).astype(int)) for name, point in joints.items()}
            for start, end in EDGES:
                color = (230, 180, 20) if end.startswith("left_") else (230, 50, 235)
                if not status.get(end, True):
                    color = (180, 180, 180)
                cv2.line(image, locations[start], locations[end], (36, 24, 42), 7, cv2.LINE_AA)
                cv2.line(image, locations[start], locations[end], color, 4, cv2.LINE_AA)
            for name, point in locations.items():
                cv2.circle(image, point, 5 if name in JOINTS else 3, (30, 24, 33), -1, cv2.LINE_AA)
                cv2.circle(image, point, 3 if name in JOINTS else 1, (250, 250, 250), -1, cv2.LINE_AA)
            writer.write(image)
            data.append({
                "frame": i, "time_seconds": round(i / fps, 6),
                "joints": {
                    k: {"x": round(float(p[0]), 2), "y": round(float(p[1]), 2),
                        "status": ("estimated" if k not in status else
                                   "tracked" if status[k] else "inferred")}
                    for k, p in joints.items()
                },
            })
    finally:
        writer.release()

    (directory / f"{prefix}-skeleton.json").write_text(json.dumps({
        "source": "https://www.youtube.com/shorts/BzyTKOxokdo",
        "method": selected, "fps": fps, "width": frames[0].shape[1],
        "height": frames[0].shape[0], "coordinates": "source_video_pixels_top_left_origin",
        "bones": EDGES, "frames": data,
    }, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cotracks", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    cv2.setNumThreads(2)
    frames, fps = read_frames(directory.parent / "source.mp4")
    anchors = read_marks(directory / "moc-khop" / "anchors.json")
    holdout = read_marks(directory / "moc-khop" / "checkpoints.json")
    count = len(frames)
    linear = linear_tracks(anchors, count)
    candidates = {"Linear anchors": (linear, np.zeros(linear.shape[:2], dtype=bool))}
    candidates["Optical flow + anchors"] = combine_tracks(flow_tracks(frames, anchors), anchors, count)
    if args.cotracks:
        records = json.loads(args.cotracks.read_text())
        candidates["CoTracker3 + anchors"] = combine_tracks(records, anchors, count)
        optical, optical_visible = candidates["Optical flow + anchors"]
        deep, deep_visible = candidates["CoTracker3 + anchors"]
        # Prefer local optical flow when both agree, use the video model where
        # optical flow has lost the point, and retain anchor interpolation in gaps.
        agrees = np.linalg.norm(optical - deep, axis=-1) <= 30
        blend = np.where(
            deep_visible & optical_visible & agrees, .35,
            np.where(deep_visible, 1., 0.),
        )
        hybrid = optical * (1 - blend[..., None]) + deep * blend[..., None]
        candidates["CoTracker3 + optical flow + anchors"] = (
            hybrid, deep_visible | optical_visible
        )
        candidates["CoTracker3 + optical flow + anchors + foreground"] = contain_paws(
            frames, hybrid, deep_visible | optical_visible
        )
    results = {name: score(values, holdout) for name, (values, _) in candidates.items()}
    for prefix, folder in (("mediapipe", "khung-goc"), ("crop", "khung-crop")):
        for size in ("lite", "full", "heavy"):
            path = directory / "mediapipe" / folder / f"{prefix}-{size}.json"
            data = mediapipe_tracks(path, prefix == "crop")
            label = f"MediaPipe {size.title()}" + (" (crop)" if prefix == "crop" else "")
            results[label] = score(data, holdout)
            results[label]["pose_frames"] = int(np.isfinite(data[:, 0, 0]).sum())
    best = min(candidates, key=lambda name: (
        -results[name]["within_25_px"], results[name]["median_px"], results[name]["p90_px"]
    ))
    print(json.dumps({"selected": best, "results": results}, indent=2))
    if not args.report_only:
        output = directory / "cotracker3"
        (output / "comparison.json").write_text(json.dumps({
            "selected": best, "holdout_frame_count": len(holdout), "results": results,
        }, indent=2) + "\n")
        write_selected(output, frames, fps, best, *candidates[best])


if __name__ == "__main__":
    main()

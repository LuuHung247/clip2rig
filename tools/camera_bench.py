"""Score the 3D camera against ground truth: raw Depth Anything 3 and refined.

    python -m tools.camera_bench --clips sintel_alley_1,tum_walking_xyz
    python -m tools.camera_bench --zoom tum_walking_xyz     # exact zoom truth

Network output and tracks are cached per clip, so refinement changes can be
re-scored without the GPU (delete the cache after changing da3.py or tracks.py).
Ground truth: npz with extrinsics (OpenCV world-to-camera), fov_y in degrees
and valid, one row per video frame.
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import da3, geometry, solve3d
from clip2rig.camera.masks import build_masks
from clip2rig.camera.tracks import track_background

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / ".runtime" / "camera-bench"
CACHE = ROOT / ".runtime" / "camera-dev"
ZOOM_END = 1.5       # the digital zoom goes from 1x to this factor
MIN_EXTENT = 1e-3    # ground truth that moves less has no path to compare


def clip_paths(name):
    """(video, ground truth) of a clip: a zoom made here, or the manifest's."""
    zoomed = CACHE / f"{name}.mp4"
    if zoomed.is_file():
        return zoomed, CACHE / f"{name}.npz"
    for clip in json.loads((BENCH / "manifest.json").read_text(encoding="utf-8")):
        if clip["id"] == name and clip.get("groundTruth"):
            return BENCH / clip["video"], BENCH / clip["groundTruth"]
    raise SystemExit(f"No ground truth for {name} in the manifest")


def video_info(path):
    capture = cv2.VideoCapture(str(path))
    try:
        info = {"width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": capture.get(cv2.CAP_PROP_FPS), "frameCount": int(capture.get(cv2.CAP_PROP_FRAME_COUNT))}
    finally:
        capture.release()
    if not info["frameCount"]:
        raise SystemExit(f"Cannot read {path}")
    return info


def make_zoom(source, limit=None):
    """Centre-crop a real clip by a known, growing factor: the field of view
    changes exactly, the camera path stays."""
    video, truth_path = clip_paths(source)
    info, truth = video_info(video), np.load(truth_path)
    count = min(info["frameCount"], limit or info["frameCount"])
    factor = np.linspace(1, ZOOM_END, count)
    CACHE.mkdir(parents=True, exist_ok=True)
    name = f"zoom_{source}"
    size = (info["width"], info["height"])
    writer = cv2.VideoWriter(str(CACHE / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], size)
    capture = cv2.VideoCapture(str(video))
    for s in factor:
        ok, frame = capture.read()
        if not ok:
            raise SystemExit(f"{video} ended early")
        w, h = size[0] / s, size[1] / s
        matrix = np.float32([[s, 0, -s * (size[0] - w) / 2], [0, s, -s * (size[1] - h) / 2]])
        writer.write(cv2.warpAffine(frame, matrix, size, flags=cv2.INTER_LINEAR))
    capture.release()
    writer.release()
    fov = np.broadcast_to(truth["fov_y"], (info["frameCount"],))[:count]
    zoomed = np.degrees(2 * np.arctan(np.tan(np.radians(fov) / 2) / factor))
    np.savez(CACHE / f"{name}.npz", extrinsics=truth["extrinsics"][:count], fov_y=zoomed,
             valid=truth["valid"][:count])
    return name


def cached(path, build):
    if path.is_file():
        return pickle.loads(path.read_bytes())   # our own cache files only
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))
    return value


def prepare(name, size, ray):
    """(info, tracks xy, Initial, seconds per frame of tracking and network)."""
    video, _ = clip_paths(name)
    info = video_info(video)

    def track():
        start = time.time()
        masks = build_masks(video, info, 0, info["frameCount"])
        tracks = track_background(video, info, 0, info["frameCount"], masks)
        small = da3.model_shape(info["width"], info["height"])
        return tracks.xy, masks.background(0, small) == 0, (time.time() - start) / info["frameCount"]

    xy, subject, track_time = cached(CACHE / f"{name}.masked.pkl", track)

    def network():
        import torch

        keys = da3.select_keyframes(xy / info["height"])
        start = time.time()
        initial = da3.estimate(video, info, 0, keys, use_ray_pose=ray, size=size)
        return initial, (time.time() - start) / info["frameCount"], torch.cuda.max_memory_allocated() / 2**30

    initial, net_time, peak = cached(CACHE / f"{name}.{size}{'-ray' if ray else ''}.pkl", network)
    return info, xy, subject, initial, {"track": track_time, "network": net_time, "peakGB": peak}


def cameras_from_w2c(w2c):
    rotations = np.transpose(w2c[:, :3, :3], (0, 2, 1))
    return rotations, -np.einsum("tij,tj->ti", rotations, w2c[:, :3, 3])


def raw_estimate(initial, info):
    """The network alone: keyframe poses interpolated, one focal length."""
    count = info["frameCount"]
    rotations, centres = solve3d._interpolate(initial.keys, initial.w2c, count)
    fov = np.degrees(2 * np.arctan(info["height"] / 2 / np.median(initial.focal)))
    return np.transpose(rotations, (0, 2, 1)), centres, np.full(count, fov)


def refined_estimate(solution):
    """Solution3D (shot space) back to OpenCV camera-to-world."""
    rotations = np.array([geometry.FLIP @ geometry.matrix_from_quat(q) @ geometry.FLIP
                          for q in solution.rotations])
    return rotations, solution.positions @ geometry.FLIP, solution.fov_y


def _angle(matrices):
    trace = np.einsum("tii->t", matrices)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def align_similarity(source, target):
    """Umeyama: source centres mapped onto target with scale, rotation, shift."""
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a / len(a))
    sign = np.diag([1, 1, np.linalg.det(u @ vt)])
    rotation = u @ sign @ vt
    variance = (a ** 2).sum() / len(a)
    scale = float((s * np.diag(sign)).sum() / variance) if variance > 1e-12 else 0.
    return scale * a @ rotation.T + target.mean(0)


def score(estimate, truth):
    rotations, centres, fov = estimate
    w2c = truth["extrinsics"][:len(fov)]
    valid = np.asarray(truth["valid"], bool)[:len(fov)]
    w2c4 = np.tile(np.eye(4), (len(w2c), 1, 1))
    w2c4[:, :3] = w2c[:, :3]
    true_r, true_c = cameras_from_w2c(w2c4)
    fov, rotations, centres = fov[:len(w2c)], rotations[:len(w2c)], centres[:len(w2c)]
    first = int(np.argmax(valid))   # rows without ground truth hold nothing usable
    rel = rotations[first].T @ rotations
    true_rel = true_r[first].T @ true_r
    absolute = _angle(np.transpose(rel, (0, 2, 1)) @ true_rel)[valid]
    step = np.transpose(rel[:-1], (0, 2, 1)) @ rel[1:]
    true_step = np.transpose(true_rel[:-1], (0, 2, 1)) @ true_rel[1:]
    per_frame = _angle(np.transpose(step, (0, 2, 1)) @ true_step)[valid[1:] & valid[:-1]]
    aligned = align_similarity(centres[valid], true_c[valid])
    ate = float(np.sqrt(((aligned - true_c[valid]) ** 2).sum(1).mean()))
    extent = float(np.linalg.norm(true_c[valid] - true_c[valid].mean(0), axis=1).max())
    fov_truth = np.broadcast_to(truth["fov_y"], (len(truth["extrinsics"]),))[:len(fov)]
    return {"ate": ate, "atePct": 100 * ate / extent if extent > MIN_EXTENT else None, "extent": extent,
            "rpeDeg": float(per_frame.mean()), "absDeg": float(absolute.mean()),
            "absMaxDeg": float(absolute.max()), "fovDeg": float(np.median(np.abs(fov - fov_truth)[valid])),
            "turnDeg": float(_angle(true_rel)[valid].max())}


def evaluate(name, size, ray):
    info, xy, subject, initial, times = prepare(name, size, ray)
    truth = dict(np.load(clip_paths(name)[1]))
    out = {"clip": name, "size": size, "ray": ray, "frames": info["frameCount"], **times,
           "raw": score(raw_estimate(initial, info), truth)}
    start = time.time()
    full = solve3d.refine(initial, xy, info, subject=subject)
    out["refine"] = (time.time() - start) / info["frameCount"]
    out["refined"] = score(refined_estimate(full), truth)
    chosen = full
    if full.parallax < solve3d.PARALLAX_NEEDED:     # what extract.py would pick
        chosen = solve3d.refine(initial, xy, info, rotation_only=True, subject=subject)
    out["chosen"] = score(refined_estimate(chosen), truth)
    out.update(parallax=full.parallax, residual=float(np.median(chosen.residual)),
               inliers=float(np.median(chosen.inliers)), warnings=len(chosen.warnings),
               rotationOnly=chosen is not full)
    return out


def row(result):
    cells = [result["clip"], f"{result['frames']}", f"{result['raw']['turnDeg']:.1f}",
             f"{result['raw']['extent']:.3f}"]
    for kind in ("raw", "chosen"):
        s = result[kind]
        cells += [f"{s['ate']:.4f}", "-" if s["atePct"] is None else f"{s['atePct']:.0f}",
                  f"{s['rpeDeg']:.3f}", f"{s['absDeg']:.2f}", f"{s['fovDeg']:.1f}"]
    cells += [f"{result['parallax']:.2f}{'R' if result['rotationOnly'] else ''}",
              f"{result['residual']:.2f}", f"{result['inliers']:.2f}",
              f"{1000 * (result['track'] + result['network'] + result['refine']):.0f}"]
    return " | ".join(cells)


HEADER = ("clip | frames | gt turn° | gt extent | raw: ATE | ATE% | RPE° | abs° | fov° | "
          "refined: ATE | ATE% | RPE° | abs° | fov° | parallax | res px | inliers | ms/frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", default="")
    parser.add_argument("--zoom", help="make and score a digital zoom of this clip")
    parser.add_argument("--zoom-frames", type=int, default=150)
    parser.add_argument("--size", default=da3.model_name())
    parser.add_argument("--ray", action="store_true", help="use the ray head for poses")
    args = parser.parse_args()
    names = [n for n in args.clips.split(",") if n]
    if args.zoom:
        names.append(make_zoom(args.zoom, args.zoom_frames))
    print(HEADER, flush=True)
    for name in names:
        result = evaluate(name, args.size, args.ray)
        print(row(result), flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / "results.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

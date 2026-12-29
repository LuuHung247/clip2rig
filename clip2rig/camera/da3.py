"""Depth Anything 3 as an initial guess for the 3D camera: poses, focal, depth.

The model only sees a few dozen frames at once, so keyframes are chosen by
background motion, run in overlapping windows and chained with a similarity
transform from the shared frames. Nothing here needs a GPU at import time.
"""

import json
import logging
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from clip2rig import card
from clip2rig.camera import room
from clip2rig.tracking.frame_stream import frames as video_frames

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIZE = "base"
LONG_SIDE = 504          # the resolution the released models were trained around
PATCH = 14
# Frames per run. Fixed, not fitted to what happens to be free, or the same video
# gives another camera on a busy card. 16 is not enough: on a walk around a subject
# it starts the solve from another focal length (18 degrees for 16) and 17 frames
# are lost. Measured, base at 504x280: 32 frames reserve 3.3 GB with the depth head
# on 8 frames at a time, 2.2 GB on 2, and give the same cameras.
WINDOW = 32
HEAD_CHUNK = 2           # frames the depth head reads at a time
WINDOW_PIXELS = WINDOW * 504 * 280
MIN_WINDOW = 4
MIN_KEYFRAMES, MAX_KEYFRAMES = 12, 150
FRAMES_PER_KEYFRAME = 8      # densest a slow shot needs
MOTION_PER_KEYFRAME = .04    # background travel, in frame heights, between keyframes
STILL_MOTION = .002          # per-frame floor so a static stretch is still sampled
SMEARED_GAP = 16             # a long smear still gets one keyframe in this many frames
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


log = logging.getLogger(__name__)


class Unavailable(RuntimeError):
    """No GPU, no weights or no model code: the caller falls back to 2D."""


class OutOfMemory(Unavailable):
    """The card is too full right now: worth waiting for."""


@dataclass
class Initial:
    keys: np.ndarray    # (K,) frame offsets from the shot start, increasing
    w2c: np.ndarray     # (K, 4, 4) OpenCV world-to-camera
    focal: np.ndarray   # (K,) focal length in source pixels
    depth: np.ndarray   # (K, h, w) along the optical axis, solver units
    conf: np.ndarray    # (K, h, w)
    window: int = None  # frames read at a time
    halved: bool = False  # fewer than asked: the card stayed full


def weights_dir():
    return Path(os.environ.get("CLIP2RIG_DA3") or ROOT / ".runtime" / "da3")


def model_name():
    return os.environ.get("CLIP2RIG_DA3_SIZE") or DEFAULT_SIZE


def model_shape(width, height, long_side=LONG_SIDE):
    """(w, h) for the network: long side fixed, both sides whole patches."""
    scale = long_side / max(width, height)
    return tuple(max(PATCH, round(side * scale / PATCH) * PATCH) for side in (width, height))


@contextmanager
def loaded(size=None):
    """The network on the GPU, released on exit so other jobs get the memory."""
    size = size or model_name()
    home = weights_dir()
    config, weights = home / size / "config.json", home / size / "model.safetensors"
    if not config.is_file() or not weights.is_file():
        raise Unavailable(f"Depth Anything 3 weights ({size}) are missing in {home}.")
    model = _on_cpu(str(home), str(config), str(weights))
    import torch

    if not torch.cuda.is_available():
        raise Unavailable(f"{card.NO_CARD} to run Depth Anything 3.")
    card.wait("depth")
    try:
        room.when_room(model.cuda, undo=model.cpu)
        yield model
    finally:
        model.cpu()      # the caller still holds a reference: move, do not just drop
        torch.cuda.empty_cache()


@lru_cache(maxsize=1)    # every shot asks again; only the move to the GPU is repeated
def _on_cpu(home, config, weights):
    home = Path(home)
    sys.path[:0] = [p for p in (str(home / "src" / "src"), str(home / "site")) if p not in sys.path]
    try:
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from depth_anything_3.cfg import create_object
    except ImportError as error:
        raise Unavailable(f"Depth Anything 3 is not installed: {error}") from error
    model = create_object(OmegaConf.create(json.loads(Path(config).read_text())["config"]))
    state = {key.removeprefix("model."): value for key, value in load_file(weights).items()}
    _check_keys(model, model.load_state_dict(state, strict=False))
    _in_chunks(model)
    return model.eval()


def _in_chunks(model):
    model.head.forward = partial(model.head.forward, chunk_size=HEAD_CHUNK)


def _check_keys(model, result):
    """A missing key is harmless only when it is another name of a tensor that
    was loaded (the ray head reuses one LayerNorm across its four levels)."""
    everything = dict(model.named_parameters(remove_duplicate=False))
    missing = set(result.missing_keys)
    loaded_ids = {id(value) for key, value in everything.items() if key not in missing}
    real = [key for key in missing if key not in everything or id(everything[key]) not in loaded_ids]
    if real or result.unexpected_keys:
        raise Unavailable(f"DA3 weights do not fit the model: missing {real[:3]}, "
                  f"unexpected {list(result.unexpected_keys)[:3]}.")


def run_window(model, images, use_ray_pose=False):
    """images: BGR arrays of one size. Returns (w2c, K, depth, conf) numpy."""
    import torch

    x = torch.from_numpy(np.stack(images)[..., ::-1].copy()).cuda().float().permute(0, 3, 1, 2) / 255
    x = (x - torch.tensor(MEAN, device=x.device)[:, None, None]) / torch.tensor(STD, device=x.device)[:, None, None]
    try:
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            out = model(x[None], use_ray_pose=use_ray_pose)
    except torch.OutOfMemoryError as error:
        torch.cuda.empty_cache()
        raise OutOfMemory("Not enough GPU memory for Depth Anything 3.") from error
    w2c = np.tile(np.eye(4), (len(images), 1, 1))
    w2c[:, :3] = out.extrinsics[0].float().cpu().numpy()[:, :3]
    return (w2c, out.intrinsics[0].float().cpu().numpy(),
            out.depth[0].float().cpu().numpy(), out.depth_conf[0].float().cpu().numpy())


def select_keyframes(xy, smeared=None):
    """Frame offsets spread evenly over how far the background has travelled.
    xy: (T, N, 2) tracks in frame heights, NaN where a point is not visible.
    smeared: (T,) bool, frames whose picture the network cannot read well."""
    count = len(xy)
    steps = np.full(count, STILL_MOTION)
    for t in range(1, count):
        move = np.linalg.norm(xy[t] - xy[t - 1], axis=-1)
        move = move[np.isfinite(move)]
        if len(move):
            steps[t] += np.median(move)
    travelled = np.cumsum(steps) - steps[0]
    wanted = max(MIN_KEYFRAMES, math.ceil(count / FRAMES_PER_KEYFRAME),
                 math.ceil(travelled[-1] / MOTION_PER_KEYFRAME))
    wanted = min(wanted, MAX_KEYFRAMES, count)
    picked = np.searchsorted(travelled, np.linspace(0, travelled[-1], wanted))
    keys = np.unique(np.concatenate([[0], np.minimum(picked, count - 1), [count - 1]]))
    if smeared is None or not np.any(smeared):
        return keys
    blurred = np.flatnonzero(smeared)
    readable = np.union1d(np.flatnonzero(~np.asarray(smeared)),
                          [0, count - 1, *blurred[SMEARED_GAP - 1::SMEARED_GAP]])
    return np.unique(readable[np.abs(readable[None] - keys[:, None]).argmin(1)])


def window_size(shape):
    """Frames that fit at once: 16:9 gets 32, squarer pictures fewer."""
    return max(MIN_WINDOW, min(WINDOW, WINDOW_PIXELS // (shape[0] * shape[1])))


def windows(count, size=WINDOW):
    """Index ranges covering `count` keyframes, neighbours sharing a quarter."""
    if count <= size:
        return [(0, count)]
    overlap = size // 4
    starts = list(range(0, count - size, size - overlap)) + [count - size]
    return [(s, s + size) for s in starts]


def _nearest_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def similarity(w2c_from, depth_from, w2c_to, depth_to, conf):
    """(s, R, t) taking the `from` world to the `to` world using frames both
    saw: rotation from the camera orientations, scale from the depth ratio
    (works even when the camera never moved), translation from the centres."""
    rot_from, rot_to = w2c_from[:, :3, :3], w2c_to[:, :3, :3]
    centre_from = -np.einsum("tji,tj->ti", rot_from, w2c_from[:, :3, 3])
    centre_to = -np.einsum("tji,tj->ti", rot_to, w2c_to[:, :3, 3])
    votes = np.einsum("tji,tjk->tik", rot_to, rot_from)    # R_to^T R_from
    rotation = _nearest_rotation(votes.sum(axis=0))
    for _ in range(3):      # down-weight frames whose vote disagrees
        angle = np.arccos(np.clip((np.einsum("tij,ij->t", votes, rotation) - 1) / 2, -1, 1))
        rotation = _nearest_rotation(np.einsum("t,tij->ij", 1 / (angle + .01), votes))
    ratios = []
    for a, b, c in zip(depth_from, depth_to, conf):
        sure = (c >= np.median(c)) & (a > 1e-6) & (b > 1e-6)
        ratios.append(np.median(b[sure] / a[sure]) if sure.any() else np.nan)
    if not np.isfinite(ratios).any():
        raise Unavailable("Depth Anything 3 returned an invalid depth.")
    scale = float(np.nanmedian(ratios))
    shift = np.median(centre_to - scale * centre_from @ rotation.T, axis=0)
    return scale, rotation, shift


def apply_similarity(w2c, depth, scale, rotation, shift):
    """Move cameras and depths into the other world."""
    rots = w2c[:, :3, :3]
    centres = -np.einsum("tji,tj->ti", rots, w2c[:, :3, 3])
    new_rots = rots @ rotation.T
    out = np.tile(np.eye(4), (len(w2c), 1, 1))
    out[:, :3, :3] = new_rots
    out[:, :3, 3] = -np.einsum("tij,tj->ti", new_rots, scale * centres @ rotation.T + shift)
    return out, depth * scale


def chain(parts):
    """parts: [(start, end, w2c, depth, conf)] over keyframe indices, in order,
    each overlapping the previous one. Returns merged (w2c, depth, conf)."""
    start, end, w2c, depth, conf = parts[0]
    merged_w2c, merged_depth, merged_conf = w2c.copy(), depth.copy(), conf.copy()
    for start, end, w2c, depth, conf in parts[1:]:
        shared = len(merged_w2c) - start
        s, r, t = similarity(w2c[:shared], depth[:shared], merged_w2c[start:], merged_depth[start:], conf[:shared])
        moved, scaled = apply_similarity(w2c[shared:], depth[shared:], s, r, t)
        merged_w2c = np.concatenate([merged_w2c, moved])
        merged_depth = np.concatenate([merged_depth, scaled])
        merged_conf = np.concatenate([merged_conf, conf[shared:]])
    return merged_w2c, merged_depth, merged_conf


def _run_all(model, images, size, use_ray_pose, progress):
    """All windows of one shot: (parts, K, frames per window). A full card is
    waited for; smaller windows only if it stays full."""
    def run(size):
        parts, k = [], np.zeros((len(images), 3, 3))
        spans = windows(len(images), size)
        for number, (a, b) in enumerate(spans):
            w2c, k[a:b], depth, conf = run_window(model, images[a:b], use_ray_pose)
            parts.append((a, b, w2c, depth, conf))
            if progress:
                progress((number + 1) / len(spans))
        return parts, k

    while True:
        try:
            return (*room.when_room(lambda: run(size)), size)
        except (card.CardBusy, card.TooBig):
            smaller = _smaller(len(images), size)
            if smaller is None:
                raise
            size = smaller
            log.warning("The GPU stayed full: Depth Anything 3 reads %d frames at a time", size)


def _smaller(count, size):
    """The next halved size that splits `count` keyframes differently, or None."""
    smaller = size
    while smaller > MIN_WINDOW:
        smaller = max(MIN_WINDOW, smaller // 2)
        if windows(count, smaller) != windows(count, size):
            return smaller
    return None


def estimate(video, info, start, keys, use_ray_pose=False, size=None, progress=None):
    """Run the network over the keyframes (offsets from `start`)."""
    width, height = info["width"], info["height"]
    shape = model_shape(width, height)
    wanted = {int(start + k) for k in keys}
    span = [(int(start + keys[0]), int(start + keys[-1]) + 1)]
    # fps lets ffmpeg jump to the shot instead of decoding the video up to it.
    images = [image.copy() for index, image in video_frames(video, width, height, span, size=shape, fps=info["fps"])
              if index in wanted]
    if len(images) != len(wanted):
        raise ValueError("Could not read all the frames of the video.")
    wanted_size = window_size(shape)
    with loaded(size) as model:
        parts, k, used = _run_all(model, images, wanted_size, use_ray_pose, progress)
    focal = (k[:, 0, 0] * width / shape[0] + k[:, 1, 1] * height / shape[1]) / 2
    w2c, depth, conf = chain(parts)
    return Initial(np.asarray(keys), w2c, focal, depth, conf, min(used, len(images)),
                   windows(len(images), used) != windows(len(images), wanted_size))

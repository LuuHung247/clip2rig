"""Learned optical flow (RAFT) for the frames plain optical flow cannot follow.

A fast pan smears the background: it is still visible, but Lucas-Kanade loses
its points. RAFT still reads such pairs. It is only asked when tracks are being
lost, and it is optional: without a GPU, memory or weights the tracker behaves
as if this module did not exist, and says so once.
"""

import hashlib
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np

from clip2rig import card
from clip2rig.camera import room

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
# torchvision RAFT large, C_T_SKHT_V2 (BSD-3-Clause code and weights): the best of
# the released ones on real blurred pairs. It was trained on Sintel among others,
# so do not take its Sintel scores as evidence.
URL = "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
WEIGHTS = "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
SHA256 = "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"
LONG_SIDE = 640          # network input; 16:9 becomes 640x360, about 250 MB of GPU memory
STEP = 8                 # both sides must divide by this
MIN_SIDE = 128           # smallest input RAFT's correlation pyramid accepts
UPDATES = 12
GIVE_UP = 5              # pairs in a row that do not fit before the shot does without
DEEP_FB = 1.5              # forward-backward disagreement of the learned flow, work pixels
RING = 12                  # radius of the neighbourhood a learned motion must agree with
SMOOTH, SMOOTH_RATE = 1., .04    # allowed difference from it: pixels, plus share of the motion
SEED_SPACING = 32        # pixels between grid points

_cache = {}              # the network, kept on the CPU between shots


class Unavailable(RuntimeError):
    pass


def weights_dir():
    return Path(os.environ.get("CLIP2RIG_CAMERA_WEIGHTS") or ROOT / ".runtime" / "camera-weights")


def network_size(width, height, long_side=LONG_SIDE):
    scale = long_side / max(width, height)
    return tuple(max(MIN_SIDE, round(side * scale / STEP) * STEP) for side in (width, height))


def load():
    """The network on the CPU, verified against its pinned hash."""
    if "raft" in _cache:
        return _cache["raft"]
    path = weights_dir() / WEIGHTS
    if not path.is_file():
        raise Unavailable(f"missing weights {path} (tools/camera_setup.sh)")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise Unavailable(f"wrong checksum of {path}")
    try:
        import torch
        from torchvision.models.optical_flow import raft_large
    except ImportError as error:
        raise Unavailable(f"torchvision is not installed: {error}") from error
    if not torch.cuda.is_available():
        raise Unavailable("no GPU")
    model = raft_large()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    _cache["raft"] = model.eval()
    return _cache["raft"]


class DeepFlow:
    """Forward and backward flow between two BGR pictures of one size. One per
    shot: release() hands the card back. Returns None when it cannot run."""

    def __init__(self, long_side=LONG_SIDE, updates=UPDATES):
        self.long_side, self.updates = long_side, updates
        self.model, self.off, self.full = None, False, 0
        self.starved = 0        # pairs done without because the network does not fit the card
        self.pairs, self.seconds = 0, 0.

    def __call__(self, first, second):
        """(forward, backward), each (h, w, 2) pixels of the given pictures."""
        if self.off:
            return None
        start = time.time()
        try:
            found = room.when_room(lambda: self._run(first, second), undo=self.release)
        except card.CardBusy:
            self.release()
            raise
        except Exception as error:     # optional: any other failure means the old behaviour
            self.release()
            unfit = isinstance(error, card.TooBig)
            self.full += 1
            self.starved += unfit
            if not unfit or self.full >= GIVE_UP:
                log.warning("Learned optical flow is off, fast motion is tracked without it: %s", error)
                self.off = True
            return None
        self.full = 0
        self.pairs += 1
        self.seconds += time.time() - start
        return found

    def _run(self, first, second):
        if self.model is None:
            self.model = load()       # kept before the move: release() undoes half a move
            self.model.cuda()
        import torch

        height, width = first.shape[:2]
        size = network_size(width, height, self.long_side)
        images = np.stack([cv2.resize(image, size, interpolation=cv2.INTER_AREA)[..., ::-1]
                           for image in (first, second)])
        batch = torch.from_numpy(images.copy()).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.inference_mode():      # one direction at a time halves the memory
            flows = np.stack([self.model(batch[[a]], batch[[1 - a]], num_flow_updates=self.updates)[-1][0]
                              .permute(1, 2, 0).cpu().numpy() for a in (0, 1)])
        # torchvision keeps the last correlation volumes (75 MB) on the module, where
        # moving it to the CPU does not reach them: the depth network needs that room.
        self.model.corr_block.corr_pyramid = []
        ratio = np.float32([width / size[0], height / size[1]])
        return tuple(cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) * ratio for flow in flows)

    def release(self):
        if self.model is None:
            return
        import torch

        self.model.cpu()
        self.model = None
        torch.cuda.empty_cache()


def sample(field, points):
    """Values of an (h, w, 2) field at (N, 2) positions."""
    if not len(points):
        return np.zeros((0, 2), np.float32)
    where = np.asarray(points, np.float32)[None]
    return cv2.remap(field, where[..., 0], where[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def carried(points, forward, backward):
    """Where the learned flow takes the points, and whether that can be believed:
    it must come back, and move like its neighbourhood (not an edge of a mover)."""
    motion = sample(forward, points)
    moved = (points + motion).astype(np.float32)
    height, width = forward.shape[:2]
    inside = np.all((moved >= 1) & (moved <= (width - 2, height - 2)), 1)
    back = np.linalg.norm(motion + sample(backward, moved), axis=1)
    angles = np.arange(8) * np.pi / 4
    ring = RING * np.stack([np.cos(angles), np.sin(angles)], 1)
    around = sample(forward, (points[:, None] + ring).reshape(-1, 2)).reshape(-1, 8, 2)
    odd = np.linalg.norm(motion - np.median(around, axis=1), axis=1)
    smooth = odd < SMOOTH + SMOOTH_RATE * np.linalg.norm(motion, axis=1)
    return moved, inside & (back < DEEP_FB) & smooth


def grid_seeds(mask, taken):
    """A regular grid on textured background, clear of the points already held."""
    height, width = mask.shape
    xs = np.arange(SEED_SPACING // 2, width - 1, SEED_SPACING)
    ys = np.arange(SEED_SPACING // 2, height - 1, SEED_SPACING)
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    free = mask.copy()
    for x, y in taken:
        cv2.circle(free, (int(x), int(y)), SEED_SPACING // 2, 0, -1)
    return grid[free[grid[:, 1], grid[:, 0]] > 0].astype(np.float32)

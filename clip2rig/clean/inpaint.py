"""LaMa on the parts of a frame that a mask covers, in batches of equal tiles."""

import hashlib
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / ".runtime" / "clean" / "models" / "big-lama.pt"
SHA256 = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"
TILE = (640, 360)          # the size LaMa was measured at
CONTEXT = 48               # pixels of clean picture a tile keeps around what it fills
STEP = 8                   # LaMa halves the picture three times
BATCH = 1                  # larger batches were no faster and took five times the memory
HALF_FROM = 900            # rows from which the fill is made at half size: as close to the
                           # truth as at full size on 1080p letters, in half the time
PLANS = 16                 # masks whose tiles are remembered


class Unavailable(RuntimeError):
    pass


def model_path():
    return Path(os.environ.get("CLIP2RIG_CLEAN_MODEL") or MODEL)


def load(device):
    """The network on device, verified against its pinned hash."""
    path = model_path()
    if not path.is_file():
        raise Unavailable(f"The text removal model is missing: {path} (big-lama.pt, see docs/clean.md).")
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != SHA256:
        raise Unavailable(f"The text removal model has a wrong checksum: {path}")
    import torch

    return torch.jit.load(str(path), map_location=device).eval()


def _origin(low, high, size, limit):
    """Where a tile side starts so that [low, high) sits in its middle."""
    return int(np.clip((low + high - size) // 2, 0, limit - size))


def tiles(mask, size=TILE, context=CONTEXT):
    """[(x, y, part)]: tiles over the masked pixels. Each pixel is in the `part`
    (bool, tile sized) of exactly one tile, at least `context` from that tile's
    edges unless the edge is the picture's own."""
    height, width = mask.shape
    wide, high = min(size[0], width), min(size[1], height)
    # A tile as wide as the picture has no inner edge to keep away from.
    reach_x = wide if wide == width else max(1, wide - 2 * context)
    reach_y = high if high == height else max(1, high - 2 * context)
    left = mask.astype(bool).copy()
    found = []
    while left.any():
        top = int(np.argmax(left.any(1)))
        band = left[top:top + reach_y]
        first = int(np.argmax(band.any(0)))
        ys, xs = np.nonzero(band[:, first:first + reach_x])
        x = _origin(first + int(xs.min()), first + int(xs.max()) + 1, wide, width)
        y = _origin(top, top + int(ys.max()) + 1, high, height)      # from the band's top, never below it
        part = np.zeros((high, wide), bool)
        rows, columns = slice(top - y, top - y + reach_y), slice(first - x, first - x + reach_x)
        part[rows, columns] = left[y:y + high, x:x + wide][rows, columns]
        left[y:y + high, x:x + wide] &= ~part
        found.append((x, y, part))
    return found


class Filler:
    """Fills masked pixels of BGR frames; every other pixel is left as it was."""

    def __init__(self, net, device, batch=BATCH, scale=None):
        self.net, self.device, self.batch, self.scale = net, device, batch, scale
        self._plans = {}

    def _scale(self, height):
        return self.scale or (2 if height >= HALF_FROM else 1)

    def plan(self, key, mask):
        if key not in self._plans:
            scale = self._scale(mask.shape[0])
            while len(self._plans) >= PLANS:
                self._plans.pop(next(iter(self._plans)))
            self._plans[key] = tiles(mask, (TILE[0] * scale, TILE[1] * scale), CONTEXT * scale)
        return self._plans[key]

    def __call__(self, frames, keys, masks):
        """frames: BGR uint8, changed in place; masks[keys[i]] covers frames[i]."""
        groups = {}                                  # tiles of one size go in one batch
        for frame, key in zip(frames, keys):
            mask = masks.get(key)
            if mask is None:
                continue
            for x, y, part in self.plan(key, mask):
                groups.setdefault(part.shape, []).append((frame, mask, x, y, part))
        for (high, wide), jobs in groups.items():
            scale = self._scale(jobs[0][0].shape[0])
            step = STEP * scale
            pad = ((0, -high % step), (0, -wide % step))
            for start in range(0, len(jobs), self.batch):
                chunk = jobs[start:start + self.batch]
                # Taken before anything is written: tiles of one frame overlap.
                pictures = np.stack([np.pad(f[y:y + high, x:x + wide, ::-1], (*pad, (0, 0)), "symmetric")
                                     for f, _m, x, y, _p in chunk])
                holes = np.stack([np.pad(m[y:y + high, x:x + wide], pad, "symmetric")
                                  for _f, m, x, y, _p in chunk])
                filled = self.run(pictures, holes, scale)
                for (frame, _mask, x, y, part), result in zip(chunk, filled):
                    frame[y:y + high, x:x + wide][part] = result[:high, :wide][part]

    def run(self, pictures, holes, scale=1):
        """(n, h, w, 3) RGB uint8 and (n, h, w) bool -> (n, h, w, 3) BGR uint8,
        filled at 1/scale of the size."""
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            image = torch.from_numpy(pictures.copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
            mask = torch.from_numpy(holes.astype(np.float32)).to(self.device)[:, None]
            if scale > 1:       # a small pixel is a hole when any of its pixels is
                image, mask = F.avg_pool2d(image, scale), F.max_pool2d(mask, scale)
            out = self.net(image, mask)
            if scale > 1:
                out = F.interpolate(out, scale_factor=scale, mode="bicubic", align_corners=False)
            out = (out.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1)
            return out.cpu().numpy()[..., ::-1]

"""DISK features matched by LightGlue: finds the same place across viewpoints
that defeat SIFT. Optional: without the GPU or the weights the SIFT links stand.

DISK and LightGlue code and weights are Apache-2.0 (SuperPoint is not used: its
weights are non-commercial). Matches are only candidates; world.py verifies them
like any others.
"""

import logging
import sys

import numpy as np

from clip2rig import card
from clip2rig.camera import room
from clip2rig.camera.da3 import ROOT

log = logging.getLogger(__name__)

SITE = ROOT / ".runtime" / "camera-site"
WEIGHTS = ROOT / ".runtime" / "camera-weights"
DISK, GLUE = WEIGHTS / "disk-depth.pth", WEIGHTS / "disk_lightglue.pth"
KEYPOINTS = 2048


class Deep:
    """Load on first use, release with close()."""

    def __init__(self):
        self.models, self.cache, self.broken = None, {}, False
        self.starved = False      # broken because it does not fit the card: worth telling the user

    def _load(self):
        import torch

        if str(SITE) not in sys.path:
            sys.path.append(str(SITE))       # appended: the image's own packages win
        from kornia.feature import DISK as Extractor, LightGlue

        if not torch.cuda.is_available():
            raise RuntimeError("no GPU")
        extractor = Extractor()
        extractor.load_state_dict(torch.load(DISK, map_location="cpu", weights_only=True)["extractor"])
        matcher = LightGlue(features=None, input_dim=128)
        state = torch.load(GLUE, map_location="cpu", weights_only=True)
        for i in range(matcher.conf.n_layers):     # the released names predate kornia's
            for kind in ("self_attn", "cross_attn"):
                state = {k.replace(f"{kind}.{i}", f"transformers.{i}.{kind}"): v for k, v in state.items()}
        missing = set(matcher.load_state_dict(state, strict=False).missing_keys)
        if missing & dict(matcher.named_parameters()).keys():
            raise RuntimeError("LightGlue weights do not fit the model")
        return extractor.eval().cuda(), matcher.eval().cuda()

    def ready(self):
        if self.models is None and not self.broken:
            if not (DISK.is_file() and GLUE.is_file()):
                self.broken = True
            else:
                try:
                    self.models = room.when_room(self._load)
                except (ImportError, RuntimeError, OSError) as error:
                    log.warning("Wide baseline matcher unavailable: %s", error)
                    self.broken = True
                    self.starved = isinstance(error, card.TooBig)
        return self.models is not None

    def _extract(self, key, image, mask):
        import torch

        if key not in self.cache:
            x = torch.from_numpy(image[..., ::-1].copy()).cuda().float().permute(2, 0, 1)[None] / 255
            found = self.models[0](x, n=KEYPOINTS, window_size=5, score_threshold=0., pad_if_not_divisible=True)[0]
            points = found.keypoints
            at = points.round().long()
            keep = torch.from_numpy(mask).cuda()[at[:, 1].clamp(0, mask.shape[0] - 1),
                                                 at[:, 0].clamp(0, mask.shape[1] - 1)] > 0
            self.cache[key] = points[keep].cpu(), found.descriptors[keep].cpu()
        return self.cache[key]

    def matches(self, key_a, image_a, mask_a, key_b, image_b, mask_b):
        """((M, 2), (M, 2)) matched background pixels of two BGR pictures, or
        None when the matcher cannot run."""
        if not self.ready():
            return None
        import torch

        def find():
            with torch.inference_mode():
                first = self._extract(key_a, image_a, mask_a)
                second = self._extract(key_b, image_b, mask_b)
                if min(len(first[0]), len(second[0])) < 2:
                    return None
                size = torch.tensor([[image_a.shape[1], image_a.shape[0]]], device="cuda")
                data = {f"image{n}": {"keypoints": k[None].cuda(), "descriptors": d[None].cuda(), "image_size": size}
                        for n, (k, d) in enumerate((first, second))}
                return first, second, self.models[1](data)["matches"][0].cpu().numpy()

        try:
            found = room.when_room(find)
        except card.TooBig as error:
            log.warning("Wide baseline matcher out of memory: %s", error)
            self.close()
            self.broken = self.starved = True
            return None
        if found is None:
            return None
        first, second, pairs = found
        return (first[0].numpy()[pairs[:, 0]].astype(np.float32),
                second[0].numpy()[pairs[:, 1]].astype(np.float32))

    def close(self):
        if self.models is not None:
            import torch

            for model in self.models:
                model.cpu()
            self.models = None
            torch.cuda.empty_cache()

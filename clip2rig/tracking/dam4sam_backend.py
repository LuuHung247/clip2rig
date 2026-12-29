"""Experimental DAM4SAM adapter; loaded only when explicitly enabled."""
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

_VENDOR = str(Path(__file__).resolve().parents[2] / "third_party" / "dam4sam")


class Dam4SamTracker:
    def __init__(self, checkpoint, config, device):
        import torch
        from hydra import initialize_config_module
        from hydra.core.global_hydra import GlobalHydra

        if _VENDOR not in sys.path:
            sys.path.insert(0, _VENDOR)
        # The app's installed SAM package may already have initialized Hydra.
        # Isolate composition and restore its singleton after building the model.
        global_hydra = GlobalHydra.instance()
        previous = global_hydra.hydra
        global_hydra.clear()
        try:
            import dam4sam_sam2  # initializes its own Hydra search path on first import
            from dam4sam_tracker import DAM4SAMTracker
            if not global_hydra.is_initialized():
                initialize_config_module("dam4sam_sam2", version_base="1.2")
            name = Path(config).name
            configs = {"sam2.1_hiera_t.yaml": "sam21pp_hiera_t.yaml",
                       "sam2.1_hiera_s.yaml": "sam21pp_hiera_s.yaml",
                       "sam2.1_hiera_b+.yaml": "sam21pp_hiera_b+.yaml",
                       "sam2.1_hiera_l.yaml": "sam21pp_hiera_l.yaml"}
            if name not in configs:
                raise ValueError(f"Unsupported DAM4SAM config: {config}")
            self._tracker = DAM4SAMTracker(str(checkpoint), configs[name], device)
        finally:
            global_hydra.clear()
            global_hydra.hydra = previous
        self._torch = torch
        self.device = torch.device(device)

    @contextmanager
    def _inference(self):
        torch = self._torch
        with torch.inference_mode():
            if self.device.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast("cuda", dtype=dtype):
                    yield
            else:
                yield

    def init(self, frame_rgb, box_xyxy):
        from PIL import Image
        x1, y1, x2, y2 = map(float, box_xyxy)
        with self._inference():
            result = self._tracker.initialize(Image.fromarray(frame_rgb), None, [x1, y1, x2-x1, y2-y1])
        return np.asarray(result["pred_mask"], dtype=bool), 1.0

    def track(self, frame_rgb):
        from PIL import Image
        with self._inference():
            result = self._tracker.track(Image.fromarray(frame_rgb))
        return np.asarray(result["pred_mask"], dtype=bool), float(result.get("score", 1.0))

    def close(self):
        self._tracker = None
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()

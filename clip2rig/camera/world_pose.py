"""Body joints of the main person on a key frame, read by the project's RTMPose.

On the CPU: the card belongs to the 3D networks. A missing or failing model
only costs the joint measures, never the solve.
"""

import logging

import numpy as np

from clip2rig.camera import masks

log = logging.getLogger(__name__)


class PoseReader:
    """(BGR image, box) -> ((17, 2) COCO pixels, (17,) scores), or None."""

    def __init__(self):
        self.model, self.broken = None, False

    def __call__(self, image, box):
        if self.broken:
            return None
        try:
            if self.model is None:
                from rtmlib import RTMPose

                path = masks.MODELS / "rtmpose-m.onnx"
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.model = RTMPose(str(path), model_input_size=(192, 256), backend="onnxruntime", device="cpu")
            points, scores = self.model(image, bboxes=[list(box)])
        except Exception:      # any model failure: go on without joints
            log.warning("Pose model failed, people are measured by boxes and rigs only", exc_info=True)
            self.broken = True
            return None
        return np.asarray(points[0], float), np.asarray(scores[0], float)


class PoseCache:
    """Joints of the largest detected person per key frame, read when asked."""

    def __init__(self, pictures, reader):
        self.pictures, self.reader, self.found = pictures, reader, {}

    def __call__(self, frame):
        if frame not in self.found:
            boxes = self.pictures.boxes[frame]
            main = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
            self.found[frame] = None if main is None else self.reader(self.pictures.images[frame], main)
        return self.found[frame]

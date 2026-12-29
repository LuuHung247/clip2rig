"""What is not background: people and characters, and static overlays
(HUD, logo, subtitles, stream borders; found by overlay.py).
"""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from clip2rig import picture, stop

from . import overlay as overlays
from .tracks import read_frames, work_size

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("CLIP2RIG_MODELS", ROOT / ".runtime" / "models"))
DETECT_SECONDS, MAX_DETECTIONS = .5, 60
BOX_PAD, RIG_PAD, HEAD_PAD = .08, .25, .15
SAME_PERSON = .3           # overlap of a detection and a rig that are one person
MIN_USABLE = .15            # below this share the border strips are used instead
BORDER_STRIP = .12


def rig_boxes(rigs, frame, width, height):
    boxes = []
    for rows in rigs:
        joints = rows.get(frame)
        if not joints:
            continue
        points = np.array([(j["x"], j["y"]) for j in joints.values()
                           if j.get("status") != "missing"], float).reshape(-1, 2)
        if len(points) < 2:
            continue
        low, high = points.min(0), points.max(0)
        pad = RIG_PAD * max(*(high - low), .08 * height)
        boxes.append([low[0] - pad, low[1] - pad - HEAD_PAD * (high[1] - low[1]), high[0] + pad, high[1] + pad])
    return np.array(boxes, float).reshape(-1, 4)


def padded(boxes):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    size = boxes[:, 2:] - boxes[:, :2]
    return boxes + np.hstack([-size, size]) * BOX_PAD


def default_detector():
    """One per process: loading it for every shot costs more than some shots."""
    path = MODELS / "yolox-humanart-m.onnx"
    if not path.is_file():
        raise ValueError("The person detection model is missing. Build the API Docker image again.")
    return _yolox(str(path))


@lru_cache(maxsize=1)
def _yolox(path):
    from rtmlib import YOLOX

    return YOLOX(path, device="cpu")     # the GPU belongs to the 3D solver


class Masks:
    def __init__(self, width, height, overlay, frames, boxes, passing=(), area=None):
        """frames: sorted video frames that have boxes (source pixels). passing:
        [(first frame, frame after the last, box in source pixels)] of captions."""
        self.passing, self.area = list(passing), area
        self.width, self.height, self.overlay = width, height, overlay
        self.frames, self.boxes = np.asarray(frames, int), boxes

    def people(self, frame):
        """Boxes on a frame: those of the samples on both sides of it."""
        if not len(self.frames):
            return np.zeros((0, 4))
        after = int(np.searchsorted(self.frames, frame))
        near = {min(after, len(self.frames) - 1)}
        if after and (after >= len(self.frames) or self.frames[after] != frame):
            near.add(after - 1)
        return np.vstack([self.boxes[i] for i in sorted(near)])

    def background(self, frame: int, size: tuple[int, int]) -> np.ndarray:
        """uint8 (h, w), 255 = usable background."""
        width, height = size
        mask = np.full((height, width), 255, np.uint8)
        if self.overlay is not None:
            mask[cv2.resize(self.overlay.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0] = 0
        ratio = np.array([width / self.width, height / self.height] * 2)
        for first, stop, box in self.passing:
            if first <= frame < stop:
                x0, y0, x1, y1 = np.asarray(box) * ratio
                mask[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = 0
        if self.area is not None:       # a bar, and any lettering in it, is not scenery
            x0, y0, x1, y1 = np.round(np.asarray(self.area) * np.tile(ratio[:2], 2)).astype(int)
            mask[:y0], mask[y1:], mask[:, :x0], mask[:, x1:] = 0, 0, 0, 0
        clear = mask.copy()
        for x0, y0, x1, y1 in self.people(frame) * ratio:
            mask[max(0, int(y0)):max(0, int(np.ceil(y1))), max(0, int(x0)):max(0, int(np.ceil(x1)))] = 0
        if (mask > 0).mean() < MIN_USABLE:
            dx, dy = int(width * BORDER_STRIP), int(height * BORDER_STRIP)
            border = clear.copy()
            border[dy:height - dy, dx:width - dx] = 0
            mask |= border
        return mask


def sample(start, end, step, most):
    step = max(step, -(-(end - start) // most))
    return list(range(start, end, step))


def detect_people(video, info, start, end, detector, progress):
    size = work_size(info)
    wanted = sample(start, end, max(1, round(info["fps"] * DETECT_SECONDS)), MAX_DETECTIONS)
    if wanted[-1] != end - 1:
        wanted.append(end - 1)
    ratio = np.array([info["width"] / size[0], info["height"] / size[1]] * 2)
    frames, boxes = [], []
    area = picture.area(video)
    for index, image in read_frames(video, info, [(i, i + 1) for i in wanted], size):
        frames.append(index)
        seen, offset = picture.inside(area, image, size[0] / info["width"])
        found = np.asarray(detector(seen), float).reshape(-1, 4) + offset
        boxes.append(padded(found) * ratio)
        if progress:
            progress(len(frames) / len(wanted))
    return frames, boxes


def _overlaps(boxes, others):
    """Intersection over union, (boxes, others)."""
    low = np.maximum(boxes[:, None, :2], others[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(axis=2)
    area, other = ((b[:, 2:] - b[:, :2]).prod(axis=1) for b in (boxes, others))
    return shared / np.maximum(area[:, None] + other[None] - shared, 1e-6)


def bystanders(found, rigged):
    """Detections that are not one of the rigged characters. Each rig accounts for
    one detection at most: the partner in its arms is still somebody else."""
    if not len(found) or not len(rigged):
        return found
    overlaps, left = _overlaps(found, rigged), np.ones(len(found), bool)
    while overlaps.max() >= SAME_PERSON:
        person, rig = np.unravel_index(overlaps.argmax(), overlaps.shape)
        left[person] = False
        overlaps[person], overlaps[:, rig] = 0, 0
    return found[left]


def build_masks(video, info, start, end, rigs=(), progress=None, detector=None) -> Masks:
    """rigs: loaded rig.json dicts, exact on every frame. The people nobody rigged
    move too, so the detector looks for them all the same (image -> boxes, default
    YOLOX on the CPU)."""
    width, height = info["width"], info["height"]
    ticket = stop.current()

    def graphics():     # reads the same frames as the detector and owes it nothing
        with stop.watching(ticket):
            return overlays.find_parts(video, info, start, end)

    with ThreadPoolExecutor(1) as beside:
        sought = beside.submit(graphics)
        frames, boxes = detect_people(video, info, start, end, detector or default_detector(), progress)
        overlay, found = sought.result()
    size = work_size(info)
    ratio = np.array([width / size[0], height / size[1]] * 2)
    passing = [(first, last, np.array([x, y, x + w, y + h]) * ratio) for first, last, (x, y, w, h) in found]
    if rigs:
        rows = [{row["frame"]: row["joints"] for row in rig["frames"]} for rig in rigs]
        others = Masks(width, height, None, frames, [
            bystanders(found, rig_boxes(rows, frame, width, height)) for frame, found in zip(frames, boxes)])
        frames = list(range(start, end))
        boxes = [np.vstack([rig_boxes(rows, frame, width, height), others.people(frame)]) for frame in frames]
    return Masks(width, height, overlay, frames, boxes, passing, picture.area(video))

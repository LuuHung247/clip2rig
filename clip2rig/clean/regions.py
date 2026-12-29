"""Which pixels of which frames are painted on the screen, and who is under them."""

from collections.abc import Mapping

import cv2
import numpy as np

from clip2rig.camera import graphics
from clip2rig.camera import masks as camera_masks
from clip2rig.camera.tracks import read_frames, work_size

JOIN_AT_1080 = 9           # source pixels: half the gap closed between strokes
RIM_AT_1080 = 5            # source pixels added around them
PEOPLE_SECONDS = .5


class Masks(Mapping):
    """{span index: source-size bool mask}, one bit a pixel: a wiping caption
    has another mask on every frame."""

    def __init__(self):
        self._packed = {}

    def add(self, index, mask):
        self._packed[index] = (np.packbits(mask), mask.shape)

    def __getitem__(self, index):
        bits, shape = self._packed[index]
        return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)

    def __iter__(self):
        return iter(self._packed)

    def __len__(self):
        return len(self._packed)


def runs(frames):
    """(spans, masks) from (frame, mask) in order: a span is a stretch of one mask."""
    spans, masks, last = [], Masks(), None
    for number, mask in frames:
        mask = mask > 0
        if last is not None and np.array_equal(mask, last):
            spans[-1]["end"] = number + 1
            continue
        spans.append({"start": number, "end": number + 1})
        if mask.any():
            masks.add(len(spans) - 1, mask)
        last = mask
    return spans, masks


def widened(mask):
    """The strokes with the gaps between them closed and the soft rim and shadow
    of letters taken in: what is left of a letter shows as specks."""
    rows = mask.shape[0]
    side = lambda size: np.ones((max(1, round(size * rows / 1080)) * 2 + 1,) * 2, np.uint8)    # noqa: E731
    joined = cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_CLOSE, side(JOIN_AT_1080))
    return cv2.dilate(joined, side(RIM_AT_1080))


def find(video, info, progress=None):
    """(spans, masks) of the graphics the camera module sees, frame by frame."""
    def frames():
        for number, mask in graphics.overlay_masks(video, info):
            if progress:
                progress(number / max(1, info["frameCount"]))
            yield number, widened(mask) if mask.any() else mask
    return runs(frames())


def fixed(info, image):
    """The same mask for every frame, from a grey or binary picture."""
    mask = cv2.resize((image > 127).astype(np.uint8), (info["width"], info["height"]),
                      interpolation=cv2.INTER_NEAREST) > 0
    spans = [{"start": 0, "end": info["frameCount"]}]
    return spans, ({0: mask} if mask.any() else {})


def boxes(info, items):
    """(spans, masks) from hand-drawn boxes: [{"box": [x0, y0, x1, y1],
    "frames": [first, stop]}] in source pixels, end exclusive; without "frames"
    a box holds on every frame. A span is a stretch with the same boxes."""
    count, width, height = info["frameCount"], info["width"], info["height"]
    shown = []
    for item in items:
        first, stop = item.get("frames") or (0, count)
        x0, y0, x1, y1 = (int(round(v)) for v in item["box"])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0 or stop <= first:
            raise ValueError(f"The mask box is not valid: {item}")
        shown.append((max(0, first), min(count, stop), (x0, y0, x1, y1)))
    edges = sorted({0, count, *(e for first, stop, _box in shown for e in (first, stop) if 0 < e < count)})
    spans, masks = [], {}
    for index, (start, end) in enumerate(zip(edges, edges[1:])):
        spans.append({"start": start, "end": end})
        mask = np.zeros((height, width), bool)
        for first, stop, (x0, y0, x1, y1) in shown:
            if first <= start and end <= stop:
                mask[y0:y1, x0:x1] = True
        if mask.any():
            masks[index] = mask
    return spans, masks


def under_people(video, info, spans, masks, detector=None):
    """{frame: share of its masked pixels inside a person's box}, only frames with any.
    Boxes, not outlines: an upper bound, from samples half a second apart."""
    detector = detector or camera_masks.default_detector()
    size = work_size(info)
    ratio = np.array([info["width"] / size[0], info["height"] / size[1]] * 2)
    step = max(1, round(info["fps"] * PEOPLE_SECONDS))
    shares = {}
    stretches = []              # neighbouring spans are sampled as one
    for index in sorted(masks):
        start, end = spans[index]["start"], spans[index]["end"]
        if stretches and stretches[-1][1] == start:
            stretches[-1][1] = end
            stretches[-1][2].append(index)
        else:
            stretches.append([start, end, [index]])
    for start, end, indices in stretches:
        wanted = sorted({*range(start, end, step), end - 1})
        seen, boxes = [], []
        for number, image in read_frames(video, info, [(n, n + 1) for n in wanted], size):
            seen.append(number)
            boxes.append(camera_masks.padded(detector(image)) * ratio)
        people = camera_masks.Masks(info["width"], info["height"], None, seen, boxes)
        for index in indices:
            small = cv2.resize(masks[index].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            for frame in range(spans[index]["start"], spans[index]["end"]):
                covered = np.zeros(small.shape, bool)
                for x0, y0, x1, y1 in people.people(frame) / ratio:
                    covered[max(0, int(y0)):max(0, int(np.ceil(y1))), max(0, int(x0)):max(0, int(np.ceil(x1)))] = True
                share = (covered & small).sum() / max(1, small.sum())
                if share > 0:
                    shares[frame] = round(float(share), 3)
    return shares

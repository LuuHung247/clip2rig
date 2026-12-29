"""The people of a video, without names: short tracklets inside each shot and a
few masked crops of each, described for ranking against the declared cast.

Shot by shot, so a scan can be stopped and only the shots still missing are
computed. Only small features are kept, never frames.
"""

from pathlib import Path

import cv2
import numpy as np

from clip2rig import picture
from clip2rig.tracking.sam_tracking import overlap
from clip2rig.tracking.sam_video import MODEL_CONFIG, MODEL_FILE
from clip2rig.tracking.detectors import STRONG_SCORE, models, scored_boxes

STRIDE = 3        # frames between detections
CROPS = 5         # crops described per tracklet
# Two detections are one tracklet only when each is the other's sole neighbour:
# a wrong join puts two people under one name, a missed one only asks twice.
JOIN_IOU, NEAR_IOU = .4, .25
MAX_GAP = 2       # samples a detection may be missing
SAME_MASK = .5    # two masks are one body when most of all they cover is shared


def link(rows):
    """rows: [(frame, boxes, scores)] of one shot. Returns tracklets; a person
    detected once (fast movement, a short appearance) is one too."""
    done, active = [], []
    for frame, boxes, scores in rows:
        near = np.array([[overlap(a["boxes"][-1], b) for b in boxes] for a in active]).reshape(len(active), len(boxes))
        used, kept = set(), []
        for i, track in enumerate(active):
            j = int(near[i].argmax()) if len(boxes) else -1
            if (j >= 0 and near[i, j] >= JOIN_IOU and (near[i] >= NEAR_IOU).sum() == 1
                    and (near[:, j] >= NEAR_IOU).sum() == 1):
                track["frames"].append(frame)
                track["boxes"].append(boxes[j])
                track["scores"].append(scores[j])
                track["gap"] = 0
                used.add(j)
                kept.append(track)
            elif track["gap"] < MAX_GAP and not (near[i] >= NEAR_IOU).any():
                track["gap"] += 1
                kept.append(track)
            else:
                done.append(track)
        kept += [{"frames": [frame], "boxes": [b], "scores": [scores[j]], "gap": 0}
                 for j, b in enumerate(boxes) if j not in used]
        active = kept
    return sorted(done + active, key=lambda track: track["frames"][0])


def cut(mask, box):
    """The part of a frame mask inside the box, with where it sits."""
    x1, y1, x2, y2 = np.asarray(box).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    return x1, y1, mask[y1:max(y1, y2), x1:max(x1, x2)].copy()


def _shared(a, b):
    """Intersection over union of two cut masks."""
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right = min(a[0] + a[2].shape[1], b[0] + b[2].shape[1])
    bottom = min(a[1] + a[2].shape[0], b[1] + b[2].shape[0])
    if right <= left or bottom <= top:
        return 0.
    part = lambda m: m[2][top - m[1]:bottom - m[1], left - m[0]:right - m[0]]     # noqa: E731
    both = int((part(a) & part(b)).sum())
    return both / max(1, int(a[2].sum()) + int(b[2].sum()) - both)


def join(tracklets, ends, stride):
    """Which person each tracklet is, as the index of its first piece. Where two
    people stand close the boxes cannot say who went where; the pixels often can.
    A piece continues another only when it starts one sample after it ends, the
    two masks are mostly the same pixels, and neither has a second such partner.
    ends: (first mask, last mask) of each tracklet, as cut() gives them."""
    after = [[j for j, b in enumerate(tracklets)
              if b.get("shot") == a.get("shot") and b["frames"][0] == a["frames"][-1] + stride
              and ends[i][1] is not None and ends[j][0] is not None
              and _shared(ends[i][1], ends[j][0]) > SAME_MASK]
             for i, a in enumerate(tracklets)]
    claims = [sum(j in found for found in after) for j in range(len(tracklets))]
    group = list(range(len(tracklets)))
    for i in sorted(range(len(tracklets)), key=lambda i: tracklets[i]["frames"][0]):
        if len(after[i]) == 1 and claims[after[i][0]] == 1:
            group[after[i][0]] = group[i]
    return group


def histogram(frame, box, mask):
    """Hue and saturation of the person's own pixels in the inner part of the box."""
    x1, y1, x2, y2 = np.asarray(box).astype(int)
    pad_x, pad_y = (x2 - x1) // 6, (y2 - y1) // 6
    inner = (slice(max(0, y1 + pad_y), max(0, y2 - pad_y)), slice(max(0, x1 + pad_x), max(0, x2 - pad_x)))
    if frame[inner].size == 0:
        return np.zeros(128, np.float32)
    hsv = cv2.cvtColor(frame[inner], cv2.COLOR_BGR2HSV)
    found = cv2.calcHist([hsv], [0, 1], mask[inner].astype(np.uint8), [16, 8], [0, 180, 0, 256])
    return cv2.normalize(found, None, 1, 0, cv2.NORM_L1).ravel()


def box_masks(frame, boxes):
    """Without a segmenter every pixel of the box counts."""
    return np.ones((len(boxes), *frame.shape[:2]), bool)


def segmenter(directory):
    """masks(frame, boxes) from SAM 2.1 tiny, on the GPU when there is one."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2ImagePredictor(build_sam2(MODEL_CONFIG, str(Path(directory) / MODEL_FILE), device=device))

    def masks(frame, boxes):
        with torch.inference_mode():
            predictor.set_image(frame[..., ::-1].copy())
            found = predictor.predict(box=np.asarray(boxes), multimask_output=False)[0]
        return np.asarray(found).reshape(len(boxes), *frame.shape[:2]) > 0

    return masks


class Interrupted(Exception):
    """The scan was asked to make way."""


class _Reader:
    """Frames of a video in rising order, without a seek."""

    def __init__(self, video):
        self.capture, self.next = cv2.VideoCapture(str(video)), 0

    def read(self, index):
        while self.next <= index:
            if not self.capture.grab():
                return None
            self.next += 1
        ok, image = self.capture.retrieve()
        return image if ok else None


def component(tracklets, chosen, stride):
    """The chosen tracklets and every one join() could tie to them, directly or
    through others: those a sample before or after whose boxes overlap. Masks
    lie inside their boxes, so nothing outside can matter to the chosen ones."""
    near = [[] for _ in tracklets]
    for i, a in enumerate(tracklets):
        for j, b in enumerate(tracklets):
            if b["frames"][0] == a["frames"][-1] + stride and overlap(np.asarray(a["boxes"][-1], float),
                                                                       np.asarray(b["boxes"][0], float)) > 0:
                near[i].append(j)
                near[j].append(i)
    found, todo = set(chosen), list(chosen)
    while todo:
        for j in near[todo.pop()]:
            if j not in found:
                found.add(j)
                todo.append(j)
    return found


def _tracklets(rows):
    """Tracklets of one shot's detections, with the frames worth a mask."""
    beside = {frame: boxes for frame, boxes, _ in rows}
    found = []
    for track in link(rows):
        # clear crops: sure detections that nobody else covers, spread over the tracklet
        clear = [score * (1 - max([overlap(box, other) for other in beside[frame]
                                   if not np.array_equal(other, box)] or [0.]))
                 for frame, box, score in zip(track["frames"], track["boxes"], track["scores"])]
        picks = [int(part[np.argmax([clear[i] for i in part])])
                 for part in np.array_split(np.arange(len(clear)), min(CROPS, len(clear)))]
        best = max(picks, key=lambda i: clear[i])
        boxes = [[round(float(v), 1) for v in box] for box in track["boxes"]]
        found.append({"frames": track["frames"], "boxes": boxes, "show": [track["frames"][best], boxes[best]],
                      "picks": picks, "raw": track["boxes"], "clear": clear[best]})
    return found


def scan(video, shots, model_dir, detect=None, mask=None, embed=None, stop=None, progress=None):
    """Yields, for every (start, end, choose) of shots in rising order,
    {"tracklets": [{"frames", "boxes", "show": [frame, box]}],
    "who": tracklet of each crop, "hist": (crops, 128), "reid": (crops, n) or None}.

    choose is None to describe everybody, or choose(tracklets) -> the indices
    of those wanted: then only they, and what may belong to them, get masks and
    crops. detect(frame) -> (boxes, scores), mask(frame, boxes) and
    embed(crops) -> unit vectors replace the models; embed is None without a
    re-identification model. stop() true ends the scan with Interrupted;
    progress(done) is told how much of the asked frames is behind."""
    total, before = max(1, sum(end - start for start, end, _ in shots)), 0

    def step(share):
        if stop is not None and stop():
            raise Interrupted
        if progress is not None:
            progress((before + share) / total)

    step(0)
    if detect is None:
        detector = models(Path(model_dir))[0]
        area = picture.area(video)
        detect = lambda image: scored_boxes(detector, image, STRONG_SCORE, area)     # noqa: E731
    detecting, cropping = _Reader(video), _Reader(video)
    for start, end, choose in shots:
        rows = []
        for frame in range(start, end, STRIDE):
            step((frame - start) / 4)        # detection is about a quarter of the work
            image = detecting.read(frame)
            if image is None:
                break
            boxes, scores = detect(image)
            rows.append((frame, list(boxes), list(scores)))
        tracklets = _tracklets(rows)
        described = range(len(tracklets)) if choose is None else component(tracklets, choose(tracklets), STRIDE)
        wanted = {}
        for n in sorted(described):
            track = tracklets[n]
            # masks of the picked crops, and of both ends for join()
            for i in sorted({*track["picks"], 0, len(track["frames"]) - 1}):
                wanted.setdefault(track["frames"][i], []).append((n, i, track["raw"][i], i in track["picks"]))
        if wanted and mask is None:
            step((end - start) / 4)
            mask = segmenter(model_dir)
        who, hists, vectors = [], [], []
        ends = [[None, None] for _ in tracklets]
        for done, frame in enumerate(sorted(wanted)):
            step((end - start) * (.25 + .75 * done / len(wanted)))
            image = cropping.read(frame)
            if image is None:
                break
            people, crops = wanted[frame], []
            for (n, i, box, picked), found in zip(people, mask(image, [box for _, _, box, _ in people])):
                if i == 0:
                    ends[n][0] = cut(found, box)
                if i == len(tracklets[n]["frames"]) - 1:
                    ends[n][1] = cut(found, box)
                if not picked:
                    continue
                who.append(n)
                hists.append(histogram(image, box, found))
                if embed is not None:
                    x1, y1, x2, y2 = np.asarray(box).astype(int)
                    crops.append(np.where(found[y1:y2, x1:x2, None], image[y1:y2, x1:x2], 128).astype(np.uint8))
            if crops:
                vectors.extend(embed(crops))
        people, who = _merged(tracklets, [t["clear"] for t in tracklets], join(tracklets, ends, STRIDE), who)
        before += end - start
        yield {"tracklets": people, "who": np.array(who, int),
               "hist": np.array(hists, np.float32).reshape(-1, 128),
               "reid": np.array(vectors, np.float32) if vectors else None}


def _merged(tracklets, clearest, group, who):
    """The joined pieces as one tracklet each, and the crops renumbered."""
    order = sorted(set(group))
    people = []
    for head in order:
        pieces = sorted((i for i, g in enumerate(group) if g == head), key=lambda i: tracklets[i]["frames"][0])
        people.append({"frames": [f for i in pieces for f in tracklets[i]["frames"]],
                       "boxes": [b for i in pieces for b in tracklets[i]["boxes"]],
                       "show": tracklets[max(pieces, key=clearest.__getitem__)]["show"]})
    number = {head: n for n, head in enumerate(order)}
    return people, [number[group[i]] for i in who]

"""Do two frames show the same scene? A change of shot is a change of the view."""

from __future__ import annotations

import cv2
import numpy as np

from clip2rig.tracking import frame_stream

SAME_VIEW = .6                          # correlation of two pictures of one view
FLAT = 2.                               # grey deviation: nothing but noise
SHIFT = .15                             # of the frame the view may move meanwhile
RETURN = 8                              # frames within which a flash or a passing thing is gone
REPEAT = 1.                             # grey levels: a frame this close to the last one is a repeat
BLOCKS, BLOCK_TEXTURE, BLOCK_ALIKE = 6, 6., .8
SAME_PARTS = .3                         # of the picture unchanged: no wipe ever keeps that
OUTLINE, SAME_OUTLINE = 100., .25       # Sobel strength of an outline; gradient left of it where it stayed
STAYED = .1                             # of the outlines in place: more, and only light or backdrop changed
BAR = 24                                # grey of a black bar beside the picture
FEATURE_SIZE = (480, 270)
MIN_INLIERS = 20                        # of scenery matching across a claimed transition
MOVED = 1.5                             # pixels: matches that stay put are logos and HUDs
SPREAD = .15                            # of the picture the matching scenery must cover
# A lens cannot zoom by this factor from one frame to the next, a punch-in does.
PUNCH_SCALE, SMOOTH_SCALE = 1.3, 1.1
# Change left after moving the frame before along the optical flow, of the change
# before moving it. Camera moves leave .3 to .65, dissolves .75 and more.
MOTION_LEFT = .68
SEAM_STRONG, SEAM_SHARE = 85, .8        # percentile of a row's steps; rows the line must cross
SEAM_TRAVEL = .25                       # of the picture the line moves


def _normal(grey):
    """Local contrast, so light changes and fades do not matter."""
    grey = grey.astype(np.float32)
    mean = cv2.GaussianBlur(grey, (0, 0), 5)
    spread = np.sqrt(np.maximum(cv2.GaussianBlur((grey - mean) ** 2, (0, 0), 5), 0))
    return (grey - mean) / (spread + 4.)


def view_similarity(a, b):
    """Best correlation of two pictures over small shifts, -1..1. A picture of
    one grey (black between shots) has no view: it only matches another one."""
    flat = [float(picture.std()) < FLAT for picture in (a, b)]
    if any(flat):
        return float(all(flat) and abs(float(a.mean()) - float(b.mean())) < 4 * FLAT)
    a, b = _normal(a), _normal(b)
    dy, dx = int(a.shape[0] * SHIFT), int(a.shape[1] * SHIFT)
    return float(cv2.matchTemplate(a, b[dy:-dy, dx:-dx], cv2.TM_CCOEFF_NORMED).max())


def same_view(greys, a, b, limit=SAME_VIEW):
    """Some frame shortly before frames a..b-1 shows the view of one shortly
    after. A flash or a passing thing covers several frames, so more than the
    nearest two are compared."""
    before = greys[max(0, a - RETURN):a][::-1]
    after = greys[b:b + RETURN]
    return any(view_similarity(i, j) >= limit for i in before for j in after)


def scene_motion(before, after):
    """2x3 similarity of the scenery of one picture found moved in the other, or None."""
    finder = cv2.SIFT_create(800, contrastThreshold=.02)
    (first, a), (second, b) = (finder.detectAndCompute(g, None) for g in (before, after))
    if a is None or b is None or len(first) < 2 or len(second) < 2:
        return None
    pairs = [p[0] for p in cv2.BFMatcher().knnMatch(a, b, 2) if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    source = np.float32([first[p.queryIdx].pt for p in pairs]).reshape(-1, 2)
    target = np.float32([second[p.trainIdx].pt for p in pairs]).reshape(-1, 2)
    moved = np.linalg.norm(target - source, axis=1) > MOVED
    if moved.sum() < MIN_INLIERS:
        return None
    source, target = source[moved], target[moved]
    model, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=3.)
    if inliers is None or inliers.sum() < MIN_INLIERS:
        return None
    area = cv2.contourArea(cv2.convexHull(source[inliers.ravel() > 0]))
    return model if area >= SPREAD * before.shape[0] * before.shape[1] else None


class Frames:
    """Frames of the video at FEATURE_SIZE, in grey. Seeking into a long video
    costs seconds a time, so what is needed is loaded together, in one pass."""

    def __init__(self, video, count=None):
        self.video, self.count, self.kept = video, count, {}

    def load(self, ranges):
        """Frames of the [start, end) ranges."""
        end = self.count if self.count is not None else max((b for _a, b in ranges), default=0)
        missing = {i for a, b in ranges for i in range(max(0, a), min(b, end))} - self.kept.keys()
        if missing:
            spans = frame_stream.merge_ranges(missing, 1)
            for i, image in frame_stream.frames(self.video, 0, 0, spans, size=FEATURE_SIZE):
                self.kept[i] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def get(self, *ranges):
        self.load(ranges)
        return [self.kept[i] for a, b in ranges for i in range(a, b) if i in self.kept]


def ends(a, b):
    """The ranges of the two frames on either side of a claimed transition."""
    return (a - 1, a), (b, b + 1)


def around(k):
    """The ranges a punch-in at frame k is measured on."""
    return ((k - 2, k + 2),)


def continues(frames, a, b):
    """True when the frames around a claimed transition show one moving scene."""
    return scene_motion(*frames.get(*ends(a, b))) is not None


def punched(frames, k):
    """A cut to a closer or wider framing: the scenery jumps in size at frame k
    and moves smoothly on both sides of it."""
    near = frames.get(*around(k))
    scales = []
    for before, after in zip(near, near[1:]):
        model = scene_motion(before, after)
        scale = 0. if model is None else float(np.hypot(*model[:, 0]))
        scales.append(scale if scale > .1 else 1.)      # nothing to compare: not a jump
    jump = max(scales[1], 1 / scales[1])
    return jump >= PUNCH_SCALE and all(max(s, 1 / s) <= SMOOTH_SCALE for s in (scales[0], scales[2]))


def same_parts(before, after):
    """Share of the textured blocks that are alike in both pictures. Something
    large leaving the lens travels like a wipe but leaves the rest as it was."""
    alike = textured = 0
    height, width = before.shape[0] // BLOCKS, before.shape[1] // BLOCKS
    for y in range(BLOCKS):
        for x in range(BLOCKS):
            window = (slice(y * height, (y + 1) * height), slice(x * width, (x + 1) * width))
            a, b = before[window].astype(np.float32), after[window].astype(np.float32)
            if min(a.std(), b.std()) >= BLOCK_TEXTURE:
                textured += 1
                alike += float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std())) >= BLOCK_ALIKE
    return alike / textured if textured >= BLOCKS else 0.


def outlines_stayed(before, after):
    """Share of the outlines of either picture that the other has at the same place,
    as strong and facing the same way. A mix of two views keeps almost none; a
    backdrop fading behind figures and lettering keeps them all."""
    lit = np.maximum(before, after) > BAR
    rows, columns = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
    if len(rows) < 3 or len(columns) < 3:
        return 0.
    inside = np.ix_(rows[1:-1], columns[1:-1])          # black bars and their edges are not the picture
    first, second = (np.stack([cv2.Sobel(g.astype(np.float32), cv2.CV_32F, x, 1 - x)[inside] for x in (1, 0)])
                     for g in (before, after))
    strength = np.maximum(np.hypot(*first), np.hypot(*second))
    outline = strength >= OUTLINE
    stayed = outline & (np.hypot(*(first - second)) <= SAME_OUTLINE * strength)
    return float(stayed.sum() / max(1, outline.sum()))


def unchanged(greys, a, b):
    """The view, or much of the picture, is the same before and after frames a..b-1."""
    return same_view(greys, a, b) or same_parts(greys[a - 1], greys[b]) >= SAME_PARTS


def only_motion(greys):
    """Every frame is the one before it, moved: nothing is mixed in. A dissolve
    changes brightness, a hidden cut changes everything; no motion explains either."""
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    greys = [np.ascontiguousarray(g) for g in greys]
    height, width = greys[0].shape
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    left = []
    for before, after in zip(greys, greys[1:]):
        change = float(cv2.absdiff(after, before).mean())
        if change < REPEAT:
            continue
        flow = finder.calc(after, before, None)
        moved = cv2.remap(before, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        left.append(float(cv2.absdiff(after, moved).mean()) / change)
    return bool(left) and max(left) < MOTION_LEFT


def travelling_seam(frames):
    """A slide shows two unrelated pictures side by side: a straight line from
    edge to edge, somewhere else on every frame. A fast pan has edges too, but
    none that crosses nearly every row and also travels."""
    for axis in (1, 0):
        shares, places = [], []
        for frame in frames:
            step = np.abs(np.diff(frame.astype(np.float32), axis=axis)).sum(2)
            step = step if axis == 1 else step.T
            strong = step > np.maximum(np.percentile(step, SEAM_STRONG, axis=1), 6.)[:, None]
            strong |= np.roll(strong, 1, axis=1)             # a soft or slanted-by-a-pixel line
            width = step.shape[1]
            inner = strong[:, width // 40:width - width // 40].mean(0)
            shares.append(inner.max())
            places.append(int(inner.argmax()) / width)
        if shares and np.median(shares) >= SEAM_SHARE and np.ptp(places) >= SEAM_TRAVEL:
            return True
    return False

"""What the video itself says, independent of the rig and of the camera solve:
hard cuts, the motion of the background, and how well a camera explains it.

Screen units as in clip2rig/camera/geometry.py.
"""

import cv2
import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.lk import detect_corners, textured
from clip2rig.camera.pinned import find_pinned
from clip2rig.camera.tracks import work_size
from tools.rig_qa_common import frames

TRACK_WIDTH, PAIR_SECONDS, MIN_MATCHES, BACK_ERROR = 640, .25, 15, 1.
THUMB = (64, 36)
SHARE_CELL = .25           # screen units: a part of the picture with one say in the residual
CUT_STAYS = 20.             # grey levels between the ends of a fade that changed the picture
FLAT = ("planar", "static")
# Camera centres closer than this share of the distance count as not moving. A
# handheld walk moves only .3% in 6 frames, and its parallax is not drift.
STILL_CENTRE = 1e-4


def thumbnail(frame):
    return cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)


def graphics(video, info, start, end):
    """[(first frame, frame after the last, (x0, y0, x1, y1) frame pixels)] of the
    logos and captions of the frames [start, end). Their sharp letters would take
    every corner of a plain wall. The camera's finder is used: it judges the
    pictures alone, never the solved camera."""
    zoom = np.array([info["width"], info["height"]]) / work_size(info)
    return [(first, stop, np.r_[(x, y) * zoom, (x + w, y + h) * zoom])
            for first, stop, (x, y, w, h) in find_pinned(video, info, start, end)]


def painted_between(painted, first, last):
    """Boxes of the graphics that show in any of the frames first..last."""
    return [box for start, stop, box in painted if start <= last and stop > first]


def cells_of(boxes):
    """Grid cells (of OVERLAY_CELL pixels) that the (x0, y0, x1, y1) boxes cover."""
    return {(x, y) for x0, y0, x1, y1 in boxes
            for x in range(int(x0 // OVERLAY_CELL), int(x1 // OVERLAY_CELL) + 1)
            for y in range(int(y0 // OVERLAY_CELL), int(y1 // OVERLAY_CELL) + 1)}


class Tracker:
    """Follow background points frame by frame. steps[t] = (from, to) pixels of
    frame t-1 -> t; pairs = [(a, b, from, to)] over PAIR_SECONDS."""

    def __init__(self, fps):
        self.length = frames(PAIR_SECONDS, fps)
        self.steps, self.pairs = {}, []
        self.gray = self.start = None
        self.origin = self.points = np.zeros((0, 2), np.float32)

    def add(self, t, frame, boxes):
        """boxes: (N, 4) frame pixels to keep points away from (people, graphics).
        They count when points are seeded, for the next PAIR_SECONDS."""
        zoom = TRACK_WIDTH / frame.shape[1]
        small = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.gray is not None and len(self.points):
            moved, ok = self._flow(gray)
            self.steps[t] = (self.points[ok] / zoom, moved[ok] / zoom)
            self.origin, self.points = self.origin[ok], moved[ok]
        if self.start is None or t - self.start >= self.length:
            if self.start is not None and len(self.points) >= MIN_MATCHES:
                self.pairs.append((self.start, t, self.origin / zoom, self.points / zoom))
            mask = np.full(gray.shape, 255, np.uint8)
            for x0, y0, x1, y1 in np.asarray(boxes, float).reshape(-1, 4) * zoom:
                cv2.rectangle(mask, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
            # Corners cell by cell: taken over the whole picture at once, a bright
            # moving thing has them all and a dim wall or wood none.
            self.points = detect_corners(gray, mask & textured(gray, small), [])
            self.origin, self.start = self.points.copy(), t
        self.gray = gray

    def _flow(self, gray):
        ahead, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, ahead, None)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1)
        return ahead, good & (np.linalg.norm(back - self.points, axis=1) < BACK_ERROR)


def _plane(entry, screen, inverse=False):
    """2D camera model: screen = scale * R(-roll) @ (X - (x, y))."""
    p = entry or {"x": 0., "y": 0., "scale": 1., "roll": 0.}
    c, s = np.cos(p["roll"]), np.sin(p["roll"])
    turn = np.array([[c, s], [-s, c]])
    if inverse:
        return screen @ turn / p["scale"] + (p["x"], p["y"])
    return p["scale"] * (screen - (p["x"], p["y"])) @ turn.T


def _typical(error, at):
    """Median over the parts of the picture of their median error. A thing that
    moves has many points in little room; scenery is spread around it."""
    cells = np.unique(np.floor(at / SHARE_CELL).astype(int), axis=0, return_inverse=True)[1].ravel()
    parts = [np.nanmedian(error[cells == k]) for k in range(cells.max() + 1) if np.isfinite(error[cells == k]).any()]
    return float(np.median(parts)) if parts else float("nan")


def camera_residual(kind, first, second, a, b):
    """Typical distance (screen units) between background points b and where the
    camera frames `first` -> `second` say the points a can be."""
    if kind in FLAT:
        return _typical(np.linalg.norm(_plane(second["planar"], _plane(first["planar"], a, True)) - b, axis=1), b)
    ra, rb = (geometry.matrix_from_quat(f["rotation"]) for f in (first, second))
    pa, pb = (np.asarray(f["position"], float) for f in (first, second))
    rays = np.c_[a / geometry.distance_for(first["fovY"]), -np.ones(len(a))] @ ra.T
    if np.linalg.norm(pb - pa) < STILL_CENTRE * max(1e-6, np.linalg.norm(pa)):
        far = pb + rays
        seen = geometry.project(far, pb, second["rotation"], second["fovY"])
        return _typical(np.linalg.norm(seen - b, axis=1), b)
    # The camera moves and depth is unknown: the point must lie on the line that
    # its ray from the first camera draws in the second.
    distance = np.linalg.norm(pa)
    near = geometry.project(pa + rays * .5 * distance, pb, second["rotation"], second["fovY"])
    far = geometry.project(pa + rays * 3 * distance, pb, second["rotation"], second["fovY"])
    line = far - near
    length = np.linalg.norm(line, axis=1)
    cross = np.abs(line[:, 0] * (b - near)[:, 1] - line[:, 1] * (b - near)[:, 0])
    gap = np.where(length > 1e-6, cross / np.maximum(length, 1e-6), np.linalg.norm(b - near, axis=1))
    return _typical(gap, b)


# Screen overlays (logos, captions): still while the rest of the picture moves.
STILL_PIXELS, MOVING_PIXELS, OVERLAY_CELL, OVERLAY_PAIRS = 1., 5., 16, 3


def overlay_cells(pairs):
    """Grid cells of the screen that hold something pinned to the screen."""
    seen = {}
    for _start, _end, a, b in pairs:
        motion = np.linalg.norm(b - a, axis=1)
        if len(motion) and np.percentile(motion, 80) > MOVING_PIXELS:
            for cell in {tuple(c) for c in (a[motion < STILL_PIXELS] // OVERLAY_CELL).astype(int)}:
                seen[cell] = seen.get(cell, 0) + 1
    fixed = {cell for cell, times in seen.items() if times >= OVERLAY_PAIRS}
    # A point drifts across a cell border easily: the neighbours count too.
    return {(x + dx, y + dy) for x, y in fixed for dx in (-1, 0, 1) for dy in (-1, 0, 1)}


def without_overlays(pairs):
    """The pairs without points pinned to the screen. A logo would otherwise win
    the median over a plain wall and read as camera drift, or hide real drift."""
    fixed = overlay_cells(pairs)
    out = []
    for start, end, a, b in pairs:
        keep = np.array([tuple(c) not in fixed or np.linalg.norm(q - p) >= STILL_PIXELS
                         for c, p, q in zip((a // OVERLAY_CELL).astype(int), a, b)], bool)
        if keep.sum() >= MIN_MATCHES:
            out.append((start, end, a[keep], b[keep]))
    return out


def without_people(pairs, detections, score=.55):
    """The pairs without points on a detected person, for a document with no rig
    to keep the trackers off them. detections: [(frame, boxes, scores)] sampled."""
    if not detections:
        return pairs
    times = np.array([t for t, _boxes, _scores in detections])
    out = []
    for start, end, a, b in pairs:
        keep = np.ones(len(a), bool)
        for frame, points in ((start, a), (end, b)):
            _t, boxes, scores = detections[int(np.abs(times - frame).argmin())]
            for x0, y0, x1, y1 in np.asarray(boxes, float)[np.asarray(scores) >= score]:
                keep &= ~((points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1))
        out.append((start, end, a[keep], b[keep]))
    return out


def drift(camera, pairs, cuts, size, count, people=None):
    """(T,) camera residual against the background, NaN where not measurable.
    people: detector samples of a document without rigs; what moves with them
    must not speak against the camera."""
    if people:
        # Judged without the people, and excused if all the points together
        # still find the background (a box hides scenery too).
        clean = drift(camera, without_people(pairs, people), cuts, size, count)
        return np.where(np.isfinite(clean), np.fmin(clean, drift(camera, pairs, cuts, size, count)), np.nan)
    out = np.full(count, np.nan)
    solved = {f["frame"]: (shot["kind"], shot["index"], f) for shot in camera["shots"] for f in shot["frames"]}
    for start, end, a, b in without_overlays(pairs):
        if any(start < cut <= end for cut in cuts) or start not in solved or end not in solved:
            continue
        kind, shot, first = solved[start]
        _kind, other, second = solved[end]
        if shot != other or not (first["valid"] and second["valid"]):
            continue
        screen = [geometry.pixels_to_screen(p, *size) for p in (a, b)]
        out[start:end + 1] = np.fmax(out[start:end + 1], camera_residual(kind, first, second, *screen))
    return out

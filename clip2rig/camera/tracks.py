"""Background point tracks of one shot.

Chaining optical flow frame to frame drifts, so every point is also matched
back to the keyframe it was born on (drift only grows when that template has to
be replaced), and points that left the picture are found again on later
keyframes, which closes loops in pans that come back.

A frame losing too many points (a smeared fast pan) is tracked again from
learned flow (deepflow.py). Points measured on such frames are "soft", less
exact: they are pulled back onto their template once a sharp frame lets them.
"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from clip2rig.tracking import frame_stream

from .deepflow import DeepFlow, carried, grid_seeds
from .joins import Anchors, View, jump_guesses
from .lk import detect_corners, flow, normalise, textured
from .stitch import BLUR_SHARE

WORK_HEIGHT = 540          # half of 1080p: LK noise stays below 0.5 px at 1080p
TEMPLATE_LIMIT = .8        # larger corrections mean the template no longer fits
KEY_GAP = 12               # frames between keyframes
EARLY_KEY_GAP = 4          # soonest new keyframe when points are being lost fast
MAX_REF_KEYS = 5           # templates older than this many keyframes are replaced
MIN_SURVIVORS = .12        # below this share a frame is unmeasurable (blur, flash, fade)
MAX_SKIP = 12              # unmeasurable frames bridged before starting over
MIN_LIFE = 4               # frames a track needs to be kept
LIBRARY_GAP, LIBRARY_SIZE = 30, 24   # old keyframes kept for re-finding points
REVIVE_MATCHES = 25        # ORB inliers needed to trust that an old view is back
REVIVE_TRIES = 2
# Off: it measures 10 to 30 % more frames of real fights, but one Sintel cave clip turns
# less exactly with it and a dark film keeps fewer inliers.
RESCUE = False
RESCUE_SHARE = .75         # plain flow keeping fewer of the points asks the learned flow
RESCUE_HOLD = .9           # ... and goes on asking until it keeps this many again
RESCUE_POINTS = 80         # ... as does keeping fewer points than this
NEAR_GUESS = 1.5           # plain flow this close to the learned guess is the sub-pixel answer
SOFT_RECOVER = 4., 12.     # a soft point this close to its template is put back: blurred, sharp frame
AGREED, DRIFT = 15, 2.     # recovered points that must agree on a correction of at least this
RESTART_AGREED = 12        # fresh points on one motion that show a frame can still be measured
FEW_POINTS = 24            # with fewer left, fresh ones are added to the old
SEED_BELOW = 300           # with fewer points, a grid carries the picture through


@dataclass
class Tracks:
    """One shot; T frames, N points; source-resolution pixels."""
    xy: np.ndarray       # (T, N, 2) float32, NaN when not visible
    start: int           # video frame of row 0
    links: list = field(default_factory=list)   # joins.Link: direct picture matches
    sharp: np.ndarray = None                    # (T,) picture sharpness, low when blurred
    smeared: np.ndarray = None                  # (T,) bool: blurred and followed by learned flow only
    starved: bool = False                       # the learned flow was wanted and does not fit the card


def work_size(info):
    height = min(WORK_HEIGHT, info["height"])
    width = int(round(info["width"] * height / info["height"] / 2)) * 2
    return width, height - height % 2


def read_frames(video, info, ranges, size):
    """Yield (index, BGR image at size) for every frame in the [start, end) ranges."""
    if not ranges:
        return
    if frame_stream.available():
        # fps lets ffmpeg jump to the first range instead of decoding all before it.
        yield from frame_stream.frames(video, info["width"], info["height"], ranges, size=size, fps=info["fps"])
        return
    capture = cv2.VideoCapture(str(video))
    try:
        for start, end in ranges:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            for index in range(start, end):
                success, frame = capture.read()
                if not success:
                    return
                yield index, cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    finally:
        capture.release()


class Tracker:
    def __init__(self, deep=None):
        """deep: (previous, current BGR) -> (forward, backward) flow, or None."""
        self.deep = deep
        self.image, self.detail, self.row = None, None, 0   # of the last measured frame
        self.soft = np.zeros(0, bool)
        self.seeds = []          # (row, ids, points) added to an earlier frame
        self.rescuing = False    # the last frame needed the learned flow
        self.rescued = []        # rows measured with it
        self.onset = 0           # row the latest run of such frames began on
        self.ids = np.zeros(0, int)
        self.points = np.zeros((0, 2), np.float32)
        self.velocity = np.zeros((0, 2), np.float32)
        self.ref_key = np.zeros(0, int)
        self.ref_points = np.zeros((0, 2), np.float32)
        self.stale = np.zeros(0, bool)
        self.keys = {}           # frame -> grey image still used as a template
        self.library = []        # (frame, grey, View, ids, points)
        self.previous = None
        self.last = None         # (row, grey, usable corners mask) of the frame just before, measured or not
        self.count, self.skipped, self.seeded = 0, 0, 0

    def keep(self, chosen):
        for name in ("ids", "points", "velocity", "ref_key", "ref_points", "stale", "soft"):
            setattr(self, name, getattr(self, name)[chosen])

    def add(self, t, ids, points):
        self.ids = np.r_[self.ids, ids].astype(int)
        self.points = np.vstack([self.points, points]).astype(np.float32)
        flowing = np.median(self.velocity, axis=0) if len(self.velocity) else np.zeros(2)
        self.velocity = np.vstack([self.velocity, np.zeros_like(points) + flowing]).astype(np.float32)
        self.ref_key = np.r_[self.ref_key, np.full(len(ids), t)].astype(int)
        self.ref_points = np.vstack([self.ref_points, points]).astype(np.float32)
        self.stale = np.r_[self.stale, np.zeros(len(ids), bool)]
        self.soft = np.r_[self.soft, np.zeros(len(ids), bool)]

    def seed(self):
        """Grid points on the last frame, so there is something to carry when
        corners cannot be found on the blurred frames that follow."""
        if len(self.points) >= SEED_BELOW:
            return 0
        new = grid_seeds(self.detail, self.points)
        ids = np.arange(self.count, self.count + len(new))
        self.count += len(new)
        self.add(max(self.keys), ids, new)
        if len(new):
            self.stale[-len(new):] = True      # no template: renewed at the next keyframe
            self.soft[-len(new):] = True
        return len(new)

    def rescue(self, grey, image, moved, ok):
        """Track again from the learned flow: (moved, ok), or None without it."""
        flows = None if self.deep is None or image is None else self.deep(self.image, image)
        if flows is None:
            return None
        held = len(self.points)
        seeded = self.seed()
        if seeded:
            moved = np.vstack([moved, self.points[held:]])
            ok = np.r_[ok, np.zeros(seeded, bool)]
        guess, believed = carried(self.points, *flows)
        fine, fine_ok = flow(self.previous, grey, self.points, guess, 1)
        fine_ok &= np.linalg.norm(fine - guess, axis=1) < NEAR_GUESS
        # On a smear plain flow passes its own checks while wrong: where the
        # learned flow is sure, it has the last word.
        ok = ok & ~(believed & (np.linalg.norm(moved - guess, axis=1) >= NEAR_GUESS))
        learned = believed & ~ok & ~fine_ok    # only the network vouches for these
        moved = np.where(ok[:, None], moved, np.where(fine_ok[:, None], fine, guess)).astype(np.float32)
        ok = ok | fine_ok | learned
        used = np.flatnonzero(ok[held:]) + held
        if len(used):
            self.seeds.append((self.row, self.ids[used].copy(), self.points[used].copy()))
        return moved, ok

    def advance(self, grey, mask, image=None):
        """Move the live points onto this frame; False if it cannot be measured."""
        moved, ok = flow(self.previous, grey, self.points, self.points + self.velocity)
        if ok.mean() < .5:
            for guess in jump_guesses(self.previous, grey, mask, self.points):
                other, other_ok = flow(self.previous, grey, self.points, guess)
                if other_ok.sum() > ok.sum():
                    moved, ok = other, other_ok
        found = None
        enough = RESCUE_HOLD if self.rescuing else RESCUE_SHARE
        smeared = bool(ok.mean() < enough or ok.sum() < RESCUE_POINTS)
        if smeared and not self.rescuing:
            self.onset = self.row + 1
        self.rescuing = smeared
        if self.rescuing:
            found = self.rescue(grey, image, moved, ok)
        if found is not None:
            moved, ok = found
        if ok.sum() < max(8, MIN_SURVIVORS * len(ok)):
            found = self.fresh(grey, mask)
            if found is None:
                return False
            self.keep(np.zeros(len(self.ids), bool))
            self.born(*found)
            return True
        if found is not None:
            self.soft |= ok          # measured on a smear: all of them a little off
            self.rescued.append(self.row)
        self.velocity = moved - self.points
        self.points = moved
        self.keep(ok)
        self.anchor(grey, blurred=found is not None)
        rows = self.points.astype(int)
        self.keep(mask[rows[:, 1], rows[:, 0]] > 0)
        if len(self.points) < FEW_POINTS:
            more = self.fresh(grey, mask)
            if more is not None:
                self.born(*more)
        return True

    def fresh(self, grey, mask):
        """(corners on the frame just before, where they are now) for those that
        move as one, or None. Old points can run out on a smear while the frames
        still show each other: held only against the last frame that worked,
        everything after would get further and further from it."""
        _row, before, usable = self.last
        corners = detect_corners(before, usable, [])
        if len(corners) < RESTART_AGREED:
            return None
        best, moved = np.zeros(0, int), None
        for guess in [corners, *jump_guesses(before, grey, mask, corners)]:
            found, ok = flow(before, grey, corners, guess)
            if ok.sum() < RESTART_AGREED:
                continue
            _matrix, inliers = cv2.estimateAffinePartial2D(corners[ok], found[ok], ransacReprojThreshold=3.)
            if inliers is None:
                continue
            agreeing = np.flatnonzero(ok)[inliers.ravel() > 0]
            if len(agreeing) >= max(RESTART_AGREED, .5 * ok.sum(), len(best) + 1):
                best, moved = agreeing, found
        if moved is None:
            return None
        rows = moved[best].astype(int)
        best = best[mask[rows[:, 1], rows[:, 0]] > 0]
        return corners[best], moved[best]

    def born(self, corners, moved):
        """Add the points of fresh(): new tracks from the frame just before."""
        row, before, _usable = self.last
        ids = np.arange(self.count, self.count + len(corners))
        self.count += len(corners)
        self.keys[row] = before
        self.add(row, ids, corners)
        self.seeds.append((row, ids, corners))
        first = len(self.points) - len(corners)
        self.velocity[first:] = moved - corners
        self.points[first:] = moved

    def anchor(self, grey, blurred=False):
        """Pull every point back onto its keyframe template. A blurred frame
        cannot prove a template wrong: the point turns soft and tries later."""
        before, was_soft = self.points.copy(), self.soft.copy()
        for key in np.unique(self.ref_key):
            chosen = np.flatnonzero((self.ref_key == key) & ~self.stale)
            if not len(chosen):
                continue
            soft = self.soft[chosen]
            refined, ok = flow(self.keys[key], grey, self.ref_points[chosen], self.points[chosen], 0)
            if soft.any():          # drifted further than LK reaches at one level
                wider, wider_ok = flow(self.keys[key], grey, self.ref_points[chosen[soft]],
                                       self.points[chosen[soft]], 2)
                refined[soft], ok[soft] = wider, wider_ok
            limit = np.where(soft, SOFT_RECOVER[0 if blurred else 1], TEMPLATE_LIMIT)
            close = ok & (np.linalg.norm(refined - self.points[chosen], axis=1) < limit)
            self.points[chosen[close]] = refined[close]
            self.soft[chosen[close]] = False
            if blurred:
                self.soft[chosen[~close]] = True
            else:
                self.stale[chosen[~close & ~soft]] = True
        self.correct(before, was_soft)

    def correct(self, before, was_soft):
        """Drift picked up on a smear is shared by the scene. When points with
        templates from before it come back shifted together, move the other old
        ones the same way and drop those born on the drifted chain."""
        old = self.ref_key < self.onset
        back = was_soft & ~self.soft & old
        if back.sum() < AGREED:
            return
        matrix, inliers = cv2.estimateAffinePartial2D(before[back], self.points[back], ransacReprojThreshold=3.)
        if matrix is None or inliers.sum() < max(AGREED, .4 * back.sum()):
            return
        moved = before @ matrix[:, :2].T + matrix[:, 2]
        if np.median(np.linalg.norm(moved[back] - before[back], axis=1)) < DRIFT:
            return
        height, width = self.previous.shape
        adrift = self.soft & old
        self.points[adrift] = np.clip(moved[adrift], 0, (width - 1, height - 1))
        self.keep(old)

    def revive(self, t, grey, view):
        """Re-find points of older keyframes that show the same part of the scene.
        A soft point counts as lost: an old view places it better."""
        live = set(self.ids[~self.soft].tolist())
        found = []
        for _frame, image, old, ids, points in self.library:
            dead = np.array([i not in live for i in ids])
            if dead.sum() >= 8:
                matrix, inliers = old.similarity_to(view)
                if inliers >= REVIVE_MATCHES:
                    found.append((inliers, image, matrix, ids[dead], points[dead]))
        for _inliers, image, matrix, ids, points in sorted(found, key=lambda f: -f[0])[:REVIVE_TRIES]:
            fresh = np.array([i not in live for i in ids])
            height, width = grey.shape
            warped = cv2.warpAffine(image, matrix, (width, height))
            guess = (points[fresh] @ matrix[:, :2].T + matrix[:, 2]).astype(np.float32)
            inside = np.all((guess >= 1) & (guess <= (width - 2, height - 2)), 1)
            guess, ids = guess[inside], ids[fresh][inside]
            moved, ok = flow(warped, grey, guess, guess, 1)
            ok &= np.linalg.norm(moved - guess, axis=1) < 3.
            if ok.any():
                self.keep(~np.isin(self.ids, ids[ok]))     # soft ones move there
                self.add(t, ids[ok], moved[ok])
                live.update(ids[ok].tolist())

    def keyframe(self, t, grey, mask, detail):
        view = View(grey, mask)
        self.keys[t] = grey
        self.revive(t, grey, view)
        rows = self.points.astype(int)
        self.keep(mask[rows[:, 1], rows[:, 0]] > 0)
        oldest = sorted(self.keys)[-MAX_REF_KEYS:][0]
        renew = self.stale | ((self.ref_key < oldest) & ~self.soft)
        self.ref_key[renew], self.ref_points[renew], self.stale[renew] = t, self.points[renew], False
        new = detect_corners(grey, mask & detail, self.points)
        ids = np.arange(self.count, self.count + len(new))
        self.count += len(new)
        self.add(t, ids, new)
        self.seeded = len(self.ids)
        used = set(self.ref_key.tolist()) | {t}
        self.keys = {k: v for k, v in self.keys.items() if k in used}
        if (not self.library or t - self.library[-1][0] >= LIBRARY_GAP) and len(self.ids):
            self.library.append((t, grey, view, self.ids.copy(), self.points.copy()))
            if len(self.library) > LIBRARY_SIZE:
                del self.library[1::2]         # thin evenly, the first view stays

    def step(self, t, grey, mask, detail, image=None):
        """Returns (ids, work-pixel positions) seen on frame t."""
        if self.previous is not None and len(self.ids):
            if not self.advance(grey, mask, image):
                self.skipped += 1
                self.last = t, grey, mask & detail
                if self.skipped <= MAX_SKIP:
                    return self.ids[:0], self.points[:0]
                self.keep(np.zeros(len(self.ids), bool))
        self.skipped = 0
        last = max(self.keys, default=None)
        if last is None or t - last >= KEY_GAP or (t - last >= EARLY_KEY_GAP and len(self.ids) < .6 * self.seeded):
            self.keyframe(t, grey, mask, detail)
        self.previous = grey
        self.image, self.detail, self.row = image, mask & detail, t
        self.last = t, grey, mask & detail
        return self.ids.copy(), self.points.copy()


def track_background(video: Path, info: dict, start: int, end: int, masks, progress=None,
                     deep=None) -> Tracks:
    """Tracks of [start, end). masks may be None (the whole picture is background).
    deep replaces the learned flow (see Tracker); False tracks without it, True with it."""
    size = work_size(info)
    deep = RESCUE if deep is None else deep
    deep = DeepFlow() if deep is True else deep or None
    tracker, seen = Tracker(deep), []
    anchors = Anchors((info["width"], info["height"]), size)
    try:
        for index, image in read_frames(video, info, [(start, end)], size):
            mask = np.full(size[::-1], 255, np.uint8) if masks is None else masks.background(index, size)
            grey = normalise(image)
            seen.append(tracker.step(index - start, grey, mask, textured(grey, image), image))
            anchors.offer(index - start, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
            if progress and (index - start) % 30 == 0:
                progress((index - start + 1) / (end - start))
    finally:
        if hasattr(deep, "release"):
            deep.release()           # the 3D solver needs the card next
    if len(seen) != end - start:
        raise ValueError("Could not read all the frames of the video.")
    xy = np.full((end - start, max(tracker.count, 1), 2), np.nan, np.float32)
    scale = np.array([info["width"] / size[0], info["height"] / size[1]], np.float32)
    for row, ids, points in tracker.seeds:     # first: a frame's own positions win
        xy[row, ids] = (points + .5) * scale
    for row, (ids, points) in enumerate(seen):
        # OpenCV puts pixel centres on integers; screen units use pixel edges.
        xy[row, ids] = (points + .5) * scale
    visible = np.isfinite(xy[..., 0]).sum(0) >= MIN_LIFE   # flickers only cost memory
    anchors.close()
    sharp = np.array(anchors.sharp)
    smeared = np.zeros(end - start, bool)
    smeared[tracker.rescued] = True
    smeared &= sharp < BLUR_SHARE * np.median(sharp)
    return Tracks(xy[:, visible], start, anchors.links, sharp, smeared,
                  bool(getattr(deep, "starved", 0)))

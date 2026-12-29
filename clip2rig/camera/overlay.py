"""On-screen graphics, and shots with no background left.

Inside one shot an overlay shows only while the camera moves: its fine structure
stays where it is while the scenery around it goes elsewhere. Across a cut everything changes except what is painted on the screen: health bars, logos,
captions. Two frames of different shots are compared by their fine structure, so
a half transparent logo counts and a flash or a fade over an unchanged scene does
not; and they are evidence only when most of the rest differs, so shots of one
scenery (there and back, a punch-in) never lose their background.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .pinned import find_pinned
from .tracks import read_frames, work_size

HEIGHT = 270                # evidence is sought at half the work size of a 1080p video
SAMPLES = 4                 # frames looked at per shot
PARTNERS = 12               # other shots each shot is held against, spread over the video
DETAIL_SIGMA = 3.           # fine structure: what is left after this much blur
WINDOW = 7                  # pixels a match is judged on
TEXTURE = 6.                # grey deviation of the fine structure worth comparing
FAINT = 1.                  # below it there is only noise to compare
ALIKE = .85                 # correlation of the fine structure of one painted element
CELLS = (16, 9)
SIMILAR = .5                # correlation that says "perhaps the same thing", through a flash or noise
SAME_CELL = .5              # share of a cell's structure that similar: the cell shows the same
DIFFERENT = .65             # share of textured cells that must differ for a pair to say anything
ONE_SCENE = .55              # below it the two frames, so the two shots, share their scenery
FEW_CELLS = 6
KEPT = 2                    # frames of each shot a match must show on: chance does not return
SPECK = 60                  # pixels: smaller matches are chance
GROW, CLOSE = 5, 9
TOO_MUCH = .45              # of the picture: that is shared scenery, not graphics
DARK, FLAT_BAR, BAR_MOST = 20, 6., .25
BAR_STEP = 8.               # grey levels: a bar ends abruptly, a dim picture does not
BLACK = 2.                  # grey deviation of digital black, a bar whatever follows
# Scenery of one shot found elsewhere in another: this many matches agree on one
# move, cover this share of the picture, and are not the ones that stay put.
SCENERY, SPREAD, MOVED = 20, .15, 1.5
# Nothing to measure the camera on (at work size): one grey fills most of what is
# left of the background, and few of its cells hold a corner.
CORNER, CORNERS = 4e-4, 4   # corner strength, and corner pixels that make a cell textured
PLAIN, PLAIN_TONES = .6, 3  # share of the background within +-tones of its main grey
BARE = .2                   # share of its cells with texture; measured (grey, cells): a flat-shaded hall 61 %, 28 %; a title 96 %, 14 %; a white game 98 %, 7 %
# Inside one shot (find_overlay).
FRAMES, ANCHORS = 32, 12    # frames looked at, and how many of them start a pair
STEPS = (1, 2, 4, 8, 16, 31)
MOVING = .55                # share of textured cells that differ while the camera moves
EVERYWHERE = .9             # so many differ: it moved, whatever the matched points say
STILL = 1.                  # pixels (of HEIGHT): a matched point that stayed put
AGREE, AGREE_SPREAD = 15, .15  # moved points on one motion, and the picture they cover
HELD = .6                   # share of the pairs, and of the farthest, a pixel stays in
TWO_WAY, AROUND = .4, 9     # weaker over stronger direction of structure; a line can slide


def _box(values):
    return cv2.boxFilter(values, cv2.CV_32F, (WINDOW, WINDOW))


class Picture:
    """A grey frame with its fine structure and where that is worth comparing."""

    def __init__(self, grey):
        self.grey = grey
        smooth = grey.astype(np.float32)
        self.detail = smooth - cv2.GaussianBlur(smooth, (0, 0), DETAIL_SIGMA)
        self.power = _box(self.detail * self.detail)
        self.textured = self.power >= TEXTURE ** 2
        self._points = None

    def points(self):
        if self._points is None:
            self._points = cv2.SIFT_create(800, contrastThreshold=.02).detectAndCompute(self.grey, None)
        return self._points


def matching(a, b, share=None):
    """Pixels whose surroundings carry fine structure of the same shape in both pictures."""
    together = _box(a.detail * b.detail)
    return a.textured & b.textured & (together >= (ALIKE if share is None else share) * np.sqrt(np.maximum(a.power * b.power, 0)))


def similar(a, b):
    """Pixels with fine structure in either picture and the like of it, however
    faint, in the other: a flash or a fade takes contrast, not shape."""
    together = _box(a.detail * b.detail)
    seen = (a.textured | b.textured) & (np.minimum(a.power, b.power) >= FAINT ** 2)
    return seen & (together >= SIMILAR * np.sqrt(np.maximum(a.power * b.power, 0)))


def evidence(a, b):
    """The matching pixels of two pictures; None when too much is alike (or too
    empty) for what matches to stand out as painted on; False when the two are
    plainly one scene."""
    either = a.textured | b.textured
    total = cv2.resize(either.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA)
    alike = cv2.resize(similar(a, b).astype(np.float32), CELLS, interpolation=cv2.INTER_AREA)
    textured = total > .03
    if textured.sum() < FEW_CELLS:
        return None
    different = (alike[textured] < SAME_CELL * total[textured]).mean()
    if different < ONE_SCENE:
        return False
    return matching(a, b) if different >= DIFFERENT else None


def _matched(a, b):
    """Positions of the same points in two pictures."""
    (first, x), (second, y) = a.points(), b.points()
    if x is None or y is None or len(first) < 2 or len(second) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    pairs = [p[0] for p in cv2.BFMatcher().knnMatch(x, y, 2) if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    source = np.float32([first[p.queryIdx].pt for p in pairs]).reshape(-1, 2)
    target = np.float32([second[p.trainIdx].pt for p in pairs]).reshape(-1, 2)
    return source, target


def _one_move(source, target):
    """Which matched points follow one pan, turn and zoom, or None."""
    if len(source) < 3:
        return None
    _model, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=3.)
    return None if inliers is None else inliers.ravel() > 0


def _area(points):
    return cv2.contourArea(cv2.convexHull(points)) if len(points) > 2 else 0.


def moved_scenery(a, b):
    """The scenery of one picture is in the other, panned or zoomed."""
    source, target = _matched(a, b)
    # not what stays put, nor its twins: the two health bars are one drawing twice
    painted = cv2.dilate(matching(a, b).astype(np.uint8), np.ones((WINDOW,) * 2, np.uint8)) > 0
    at = source.astype(int)
    moved = (np.linalg.norm(target - source, axis=1) > MOVED) & ~painted[at[:, 1], at[:, 0]]
    if moved.sum() < SCENERY:
        return False
    source, target = source[moved], target[moved]
    inliers = _one_move(source, target)
    if inliers is None or inliers.sum() < SCENERY:
        return False
    return _area(source[inliers]) >= SPREAD * a.grey.size


def bars(greys):
    """Black bars at the sides or top and bottom of every frame of a shot."""
    stack = np.stack(greys)
    mask = np.zeros(stack.shape[1:], bool)
    for axis, size in ((0, stack.shape[2]), (1, stack.shape[1])):
        lines = stack.transpose(2, 0, 1) if axis == 0 else stack.transpose(1, 0, 2)
        lines = lines.reshape(size, -1)
        dark = (lines.max(1) <= DARK) | ((lines.mean(1) <= DARK) & (lines.std(1) <= FLAT_BAR))
        level = lines.mean(1)
        for flags, levels, sign in ((dark, level, 1), (dark[::-1], level[::-1], -1)):
            run = int(np.argmin(flags)) if not flags.all() else size
            if not 0 < run <= BAR_MOST * size:
                continue            # none, or a dark backdrop rather than a bar
            inside = lines[:run] if sign == 1 else lines[size - run:]
            if inside.std() > BLACK and levels[min(run + 1, size - 1)] - levels[run - 1] < BAR_STEP:
                continue            # a dim picture: it has grain and no edge
            cut = slice(None, run) if sign == 1 else slice(size - run, None)
            if axis == 0:
                mask[:, cut] = True
            else:
                mask[cut] = True
    return mask


def _cleaned(found):
    """Matched pixels -> overlay: specks dropped, gaps of bars and letters closed."""
    found = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((CLOSE,) * 2, np.uint8))
    _count, labels, stats, _centres = cv2.connectedComponentsWithStats(found)
    large = stats[:, cv2.CC_STAT_AREA] >= SPECK
    large[0] = False
    found = cv2.dilate(large[labels].astype(np.uint8), np.ones((GROW,) * 2, np.uint8)) > 0
    return found if found.mean() <= TOO_MUCH else np.zeros_like(found)


def shared(mine, theirs):
    """Overlay pixels the two shots prove for each other, or None. A pixel must match on KEPT frames of both: a HUD may blink or count,
    but what matches by chance does not come back."""
    if moved_scenery(mine[len(mine) // 2], theirs[len(theirs) // 2]):
        return None
    hits = {}
    for i, a in enumerate(mine):
        for j, b in enumerate(theirs):
            same = evidence(a, b)
            if same is False:
                return None                 # there and back: nothing to learn from these two
            if same is not None:
                hits[i, j] = same
    if not hits:
        return None
    found = []
    for side in (0, 1):
        frames = {}
        for key, same in hits.items():
            frames[key[side]] = frames.get(key[side], False) | same
        found.append(np.sum(list(frames.values()), 0) >= KEPT)
    return found[0] & found[1]


def _partners(shots, mine):
    """Other shots spread over the video, the neighbours included."""
    others = [s for s in shots if s != mine]
    if len(others) <= PARTNERS:
        return others
    near = sorted(others, key=lambda s: abs(s - mine))[:2]
    spread = [others[int(k)] for k in np.linspace(0, len(others) - 1, PARTNERS - 2).round()]
    return sorted({*near, *spread})


def across_shots(samples):
    """{shot: [grey frames]} -> {shot: bool overlay} from what survives the cuts."""
    pictures = {shot: [Picture(g) for g in greys] for shot, greys in samples.items() if greys}
    order = sorted(pictures)
    found = {shot: np.zeros(pictures[shot][0].grey.shape, bool) for shot in order}
    for shot, other in sorted({tuple(sorted((s, o))) for s in order for o in _partners(order, s)}):
        proven = shared(pictures[shot], pictures[other])
        if proven is not None:
            found[shot] |= proven
            found[other] |= proven
    return {shot: _cleaned(found[shot]) for shot in order}


def _sample_frames(span):
    first, stop = span["start"] + span.get("in", 0), span["end"] - span.get("out", 0)
    if stop <= first:
        first, stop = span["start"], span["end"]
    return sorted({int(round(k)) for k in np.linspace(first, stop - 1, SAMPLES + 2)[1:-1]})


def video_overlays(video, info, spans, progress=None):
    """{span index: bool mask at work_size, or None}. spans as split_shots gives
    them; blank spans are neither searched nor used as evidence. One decode pass.
    To be joined with the overlay find_overlay() sees inside the shot."""
    size, small = _small_size(info)
    wanted = {i: _sample_frames(span) for i, span in enumerate(spans) if not span.get("blank")}
    frames = sorted({n for numbers in wanted.values() for n in numbers})
    greys = {}
    for index, image in read_frames(video, info, [(n, n + 1) for n in frames], small):
        greys[index] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if progress:
            progress(.7 * len(greys) / len(frames))
    samples = {i: [greys[n] for n in numbers if n in greys] for i, numbers in wanted.items()}
    found = across_shots(samples)
    result = {}
    for index in range(len(spans)):
        mask = found.get(index)
        if mask is not None:
            mask = mask | bars(samples[index])
        result[index] = (cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                         if mask is not None and mask.any() else None)
    if progress:
        progress(1.)
    return result


def _backdrop(grey, mask):
    """(share of the background that is one grey, share of its cells with texture)."""
    usable = mask > 0
    if not usable.any():
        return 1., 0.
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0      # not the mask's own edges
    corner = (cv2.cornerMinEigenVal(grey, 5) > CORNER) & inner
    area = cv2.resize(usable.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA)
    count = cv2.resize(corner.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA) * (grey.size / area.size)
    there = area > .25
    textured = (count[there] >= CORNERS).mean() if there.any() else 0.
    tones = np.convolve(np.bincount(grey[usable], minlength=256), np.ones(2 * PLAIN_TONES + 1))
    return tones.max() / usable.sum(), textured


def measurable(greys, backgrounds):
    """Has a shot enough background to say how the camera moved? greys: a few of
    its frames at work size; backgrounds: Masks.background() of the same frames,
    overlays and people already out. False for a plain backdrop, where only what
    is painted on the screen holds still and "static" would be made up."""
    seen = [_backdrop(grey, mask) for grey, mask in zip(greys, backgrounds)]
    if not seen:
        return False
    plain, textured = np.median(seen, axis=0)
    return not (plain >= PLAIN and textured < BARE)


def camera_moved(a, b):
    """Has the scenery of a shot gone elsewhere between two of its frames? Most
    cells must differ, and the points that moved must agree on one motion, cover
    the picture and outnumber those that stayed: a big actor in front of a
    locked camera changes many cells too."""
    either = a.textured | b.textured
    total = cv2.resize(either.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA)
    alike = cv2.resize(matching(a, b, SIMILAR).astype(np.float32), CELLS, interpolation=cv2.INTER_AREA)
    textured = total > .03
    if textured.sum() < FEW_CELLS:
        return False
    different = (alike[textured] < SAME_CELL * total[textured]).mean()
    if different < MOVING or different >= EVERYWHERE:
        return different >= EVERYWHERE
    source, target = _matched(a, b)
    moved = np.linalg.norm(target - source, axis=1) > STILL
    inliers = _one_move(source[moved], target[moved])
    if inliers is None:
        return False
    agreeing = source[moved][inliers]
    return (len(agreeing) >= max(AGREE, (~moved).sum())
            and _area(agreeing) >= AGREE_SPREAD * a.grey.size)


def _moving_pairs(pictures):
    """(i, j) with the camera moved between them: from each anchor the nearest
    such frame and the farthest, where a slowly moving far background shows."""
    count, pairs = len(pictures), set()
    for i in sorted({int(k) for k in np.linspace(0, max(0, count - 2), ANCHORS)}):
        later = sorted({i + s for s in (*STEPS, count - 1 - i) if 0 < s and i + s < count})
        near = next((j for j in later if camera_moved(pictures[i], pictures[j])), None)
        if near is not None:
            far = next(j for j in reversed(later) if j == near or camera_moved(pictures[i], pictures[j]))
            pairs |= {(i, near), (i, far)}
    return sorted(pairs)


def _two_way(picture):
    """Pixels with structure in two directions. Along a single line (a horizon, a
    bamboo stem) a moving camera leaves the picture unchanged."""
    dx = cv2.Sobel(picture.detail, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(picture.detail, cv2.CV_32F, 0, 1)
    xx, yy, xy = (cv2.boxFilter(v, -1, (AROUND, AROUND)) for v in (dx * dx, dy * dy, dx * dy))
    half, gap = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    return half - gap >= TWO_WAY * (half + gap)


def inside_shot(greys):
    """Grey frames of one shot, in time order -> bool overlay, or None when the
    camera is not seen to move."""
    pictures = [Picture(g) for g in greys]
    pairs = _moving_pairs(pictures) if len(pictures) > 1 else []
    if len(pairs) < 2:
        return None
    hits = {(i, j): matching(pictures[i], pictures[j]) for i, j in pairs}
    farthest = sorted(pairs, key=lambda p: p[0] - p[1])[:max(2, len(pairs) // 3)]
    static = np.mean([hits[p] for p in pairs], axis=0) >= HELD
    static &= np.mean([hits[p] for p in farthest], axis=0) >= HELD
    sides = {i: _two_way(pictures[i]) for i, _j in pairs}
    proof = np.mean([hits[i, j] & sides[i] for i, j in pairs], axis=0) >= HELD
    static &= cv2.dilate(proof.astype(np.uint8), np.ones((AROUND,) * 2, np.uint8)) > 0
    return _cleaned(static) | bars(greys)


def _small_size(info):
    size = work_size(info)
    height = min(HEIGHT, size[1])
    return size, (int(round(size[0] * height / size[1] / 2)) * 2, height)


@lru_cache(maxsize=64)       # 0.5 MB a shot
def _inside(video, _stamp, width, height, fps, start, end):
    info = {"width": width, "height": height, "fps": fps}
    size, small = _small_size(info)
    wanted = sorted({int(round(k)) for k in np.linspace(start, end - 1, FRAMES)}) if end > start else []
    greys = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for _index, image
             in read_frames(Path(video), info, [(n, n + 1) for n in wanted], small)]
    found = inside_shot(greys)
    if found is not None:
        found = cv2.resize(found.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return found, tuple(find_pinned(video, info, start, end)) if greys else ()


def find_parts(video, info, start, end):
    """(what stays for most of the shot or None, what is there for a part of it as
    [(first frame, frame after the last, (x, y, width, height))]), at work_size.
    Remembered, as shots are asked for again."""
    path = Path(video)
    stamp = path.stat().st_mtime_ns if path.is_file() else 0
    steady, passing = _inside(str(path), stamp, info["width"], info["height"], info["fps"], start, end)
    return None if steady is None else steady.copy(), list(passing)


def find_overlay(video, info, start, end):
    """bool image at work_size of the overlays of [start, end) seen while the
    camera moves, for most of the shot (inside_shot) or a part of it (pinned.py),
    or None: everywhere graphics can be, whenever."""
    steady, passing = find_parts(video, info, start, end)
    if not passing:
        return steady
    if steady is None:
        steady = np.zeros(work_size(info)[::-1], bool)
    for _first, _stop, (x, y, width, height) in passing:
        steady[y:y + height, x:x + width] = True
    return steady


def combined(inside, across):
    """The overlay of a shot from both kinds of evidence; either may be None."""
    if inside is None or across is None:
        return across if inside is None else inside
    return inside | across

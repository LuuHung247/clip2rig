"""Transitions that can be modelled from the two sharp pictures around them.

The network misses wipes, irises and slides, where both pictures stay sharp and
only a boundary travels, and is unsure about long dissolves. Each is tried as a
model: every frame in between must be made of the last old and the first new
picture, and the share of the new one must grow steadily from none to all.
Repeated frames (animation on twos) are left out, so the boundary moves on
every frame looked at.
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE = (32, 18)                  # enough to place a boundary, cheap to try every window
REPEAT = 1.                      # grey levels: a frame this close to the last one is a repeat
PAUSE = 4                        # frames a picture of a transition may be held (twos, threes, fours)
LENGTHS = range(3, 17)           # distinct mixed frames of a wipe or slide
CHANGE = 14.                     # grey levels between the two pictures worth telling apart
# Unexplained share of the change. Both pictures keep moving in real edits, so the
# fit is never exact; unrelated frames sit at .5 and above.
ERROR, SHARP_ERROR = .30, .36
# Change between neighbouring frames beside the boundary over that elsewhere. A wipe
# changes a strip; camera moves change the whole picture, so they sit near 1.
STRIP, SHARP_STRIP = 3., 4.
LOOK = .6                        # a slide whose middle frame is worse than this is not fitted
STRIP_MARGIN = .06               # of the travel: one column of SIZE each side, for soft edges
FIRST, LAST, STEP_MAX = .45, .55, .5     # share of the travel at the ends, largest jump
MOVING = .6                      # share of the steps in which the boundary must advance
EXTEND = 4                       # frames the fitted motion may add at either end
CHUNK = 128                      # windows fitted at once
BLEND_SPAN = range(6, 33)        # distinct frame steps of a dissolve looked for around a network run
SHORT = range(3, 18)             # ... and of one short enough to try everywhere: 2 to 16 mixed pictures
BLEND_STEP, BLEND_BACK = .4, .05  # share of the new picture: largest rise from one frame to the next, and fall
EASED = 1.5                      # ... or this many times the mean rise, as an eased mix of few frames does
TIGHT = .9                       # of the largest change: a window reaching it spans the whole dissolve
BLEND_ERROR = .18                # a mix of two pictures is explained far better than a move
BLEND_GAIN = .6                  # ... and far better than by either picture alone


def _shapes():
    """Per shape: when (0..1) each pixel passes from the old to the new picture."""
    width, height = SIZE
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = (x + .5) / width, (y + .5) / height
    radius = np.hypot(x + .5 - width / 2, y + .5 - height / 2) / np.hypot(width / 2, height / 2)
    ramps = [u, 1 - u, v, 1 - v, (u + v) / 2, 1 - (u + v) / 2, (1 - u + v) / 2, (u + 1 - v) / 2,
             radius, 1 - radius]
    return [ramp.ravel() for ramp in ramps]


SHAPES = _shapes()
ORDERS = [np.argsort(ramp, kind="stable") for ramp in SHAPES]


def travels(shares):
    """The boundary crosses the picture steadily in one direction; over the last axis."""
    steps = np.diff(shares, axis=-1)
    return ((steps >= 0).all(-1) & ((steps > 0).mean(-1) >= MOVING) & (shares[..., 0] <= FIRST)
            & (shares[..., -1] >= LAST) & (steps.max(-1) <= STEP_MAX))


def shape_fits(old, new, between):
    """(error, share per frame) of a boundary of every shape, all windows and all
    positions at once: old and new (windows, pixels), between (windows, frames, pixels)."""
    keep, take = np.abs(between - old[:, None]), np.abs(between - new[:, None])
    base = keep.sum(2)[..., None]
    errors, shares = [], []
    for order in ORDERS:
        cost = np.concatenate([base, np.cumsum((take - keep)[..., order], 2) + base], 2)
        best = cost.argmin(2)
        errors.append((np.take_along_axis(cost, best[..., None], 2)[..., 0] / old.shape[1]).mean(1))
        shares.append(best / old.shape[1])
    return np.stack(errors, 1), np.stack(shares, 1)


def strip_ratio(frames, ramp, shares):
    """How much the change between neighbours is concentrated where the boundary passed."""
    full = np.r_[0., shares, 1.]
    found = []
    for k in range(1, len(frames)):
        low, high = full[k - 1], full[k]
        inside = (ramp >= low - STRIP_MARGIN) & (ramp <= high + STRIP_MARGIN)
        if high <= low or inside.all() or not inside.any():
            continue
        change = np.abs(frames[k] - frames[k - 1])
        found.append(change[inside].mean() / max(change[~inside].mean(), .5))
    return float(np.median(found)) if found else 0.


def slid(old, new, axis, forward):
    """Every stage of one picture pushing the other out, (positions, pixels)."""
    width, height = SIZE
    old, new = old.reshape(height, width), new.reshape(height, width)
    size = old.shape[axis]
    pair = np.concatenate([old, new] if forward else [new, old], axis)
    offsets = range(size + 1) if forward else range(size, -1, -1)
    return np.stack([pair.take(np.arange(o, o + size), axis).ravel() for o in offsets])


# Which pixel of the old picture followed by the new one each stage of a slide shows.
_PIXELS = np.arange(SIZE[0] * SIZE[1])
SLIDES = [slid(_PIXELS, _PIXELS + _PIXELS.size, axis, forward) for axis in (0, 1) for forward in (True, False)]


def slide_fits(old, new, between, change):
    """Per window: [(error, share per frame)] of the slides worth fitting."""
    pair = np.concatenate([old, new], 1)
    middle = between[:, between.shape[1] // 2]
    found = [[] for _ in old]
    for table in SLIDES:
        made = pair.take(table, 1)                          # (windows, positions, pixels)
        apart = cv2.absdiff(made.reshape(-1, old.shape[1]), np.repeat(middle, len(table), 0))
        looks = cv2.reduce(apart, 1, cv2.REDUCE_AVG).reshape(len(old), len(table))
        for i in np.flatnonzero(looks.min(1) <= LOOK * change).tolist():       # cheap look first
            apart, at = cv2.batchDistance(between[i], made[i], cv2.CV_32F, normType=cv2.NORM_L1, K=1)
            error = float((apart[:, 0] / old.shape[1]).mean())
            found[i].append((error / float(change[i]), at[:, 0] / (len(table) - 1)))
    return found


def moving_edges(windows):
    """Per window (frames, pixels) from a clean old picture to a clean new one:
    (score, error, shares, slides) of the best wipe or slide, or None when no
    boundary explains the frames. Lower scores are surer."""
    old, new, between = windows[:, 0], windows[:, -1], windows[:, 1:-1]
    change = np.abs(new - old).mean(1)
    fits = [[] for _ in windows]
    wanted = np.flatnonzero(change >= CHANGE)
    # No boundary of any shape can do better than the nearer picture per pixel.
    nearer = np.minimum(np.abs(between[wanted] - old[wanted, None]), np.abs(between[wanted] - new[wanted, None]))
    either = wanted[nearer.mean((1, 2)) <= SHARP_ERROR * change[wanted]]
    if len(either):
        errors, shares = shape_fits(old[either], new[either], between[either])
        errors = errors / change[either, None].astype(float)
        for row, shape in np.argwhere((errors <= SHARP_ERROR) & travels(shares)).tolist():
            i, error = int(either[row]), float(errors[row, shape])
            strip = strip_ratio(windows[i], SHAPES[shape], shares[row, shape])
            if strip >= (STRIP if error <= ERROR else SHARP_STRIP):
                fits[i].append((error / min(strip, 6.), error, shares[row, shape], False))
    if len(wanted):
        for i, slides in zip(wanted.tolist(), slide_fits(old[wanted], new[wanted], between[wanted], change[wanted])):
            fits[i] += [(error / STRIP, error, share, True) for error, share in slides
                        if error <= ERROR and travels(share)]
    return [min(found, key=lambda f: f[0]) if found else None for found in fits]


def fitted_edges(times, shares, first, last):
    """(first mixed, first clean) of a boundary moving at constant speed; the ends of
    a transition look almost like the clean pictures, so a matcher sees them late."""
    inside = (shares > 0) & (shares < 1)
    if inside.sum() < 2:
        return first, last
    slope, offset = np.polyfit(times[inside], shares[inside], 1)
    if slope <= 0:
        return first, last
    begin = int(np.floor(-offset / slope)) + 1
    end = int(np.ceil((1 - offset) / slope))
    return min(first, max(begin, first - EXTEND)), max(last, min(end, last + EXTEND))


def distinct(greys):
    """(indices of frames that differ from the one before, their small pictures)."""
    small = np.stack([cv2.resize(g, SIZE, interpolation=cv2.INTER_AREA) for g in greys]).astype(np.float32)
    small = small.reshape(len(greys), -1)
    step = np.r_[REPEAT, np.abs(np.diff(small, axis=0)).mean(1)]
    kept = np.flatnonzero(step >= REPEAT)
    return kept, small[kept]


def unbroken(kept, first, last):
    """No still picture between the mixed frames: a boundary does not pause, and
    without this a few frames of a nearly motionless shot could span seconds."""
    return np.diff(kept[first + 1:last + 1]).max(initial=0) <= PAUSE


def windows_of(kept, step, busy, length):
    """First frames of the windows with `length` mixed frames worth fitting."""
    if len(kept) <= length + 1:
        return np.zeros(0, int)
    view = np.lib.stride_tricks.sliding_window_view
    first = np.arange(len(kept) - length - 1)
    # every step of a boundary changes a part of the picture, and none pauses
    moving = view(step[1:], length + 1)[first].min(1) >= REPEAT
    steady = view(np.diff(kept)[1:], length)[first].max(1) <= PAUSE
    before = np.r_[0, np.cumsum(busy)]
    free = before[kept[first + length + 1]] == before[kept[first] + 1]
    return first[moving & steady & free]


def edges(greys, taken):
    """[(score, first mixed, first clean, slides)] outside `taken`, surest first."""
    kept, small = distinct(greys)
    busy = np.zeros(len(greys), bool)
    for a, b in taken:
        busy[a:max(a, b)] = True
    step = np.r_[0., np.abs(np.diff(small, axis=0)).mean(1)]
    found = []
    for length in LENGTHS:
        firsts = windows_of(kept, step, busy, length)
        for start in range(0, len(firsts), CHUNK):
            chunk = firsts[start:start + CHUNK]
            for first, fit in zip(chunk.tolist(), moving_edges(small[chunk[:, None] + np.arange(length + 2)])):
                if fit:
                    last = first + length + 1
                    a, b = fitted_edges(kept[first + 1:last], fit[2], int(kept[first + 1]), int(kept[last]))
                    found.append((fit[0], a, b, fit[3]))
    return sorted(found)


def largest_rise(span):
    """Of the share of the new picture in one of `span` steps from the old to the new."""
    return max(BLEND_STEP, EASED / span)


def blend_fit(frames):
    """(error, share of the new picture per frame) of a dissolve, or None."""
    old, new, between = frames[0], frames[-1], frames[1:-1]
    span = new - old
    change = float(np.abs(span).mean())
    if change < CHANGE:
        return None
    shares = (between - old) @ span / float(span @ span)
    error = float(np.abs(between - old - shares[:, None] * span).mean()) / change
    alone = float(np.minimum(np.abs(between - old), np.abs(between - new)).mean()) / change
    steps = np.diff(np.r_[0., shares, 1.])
    if (error > BLEND_ERROR or error > BLEND_GAIN * alone or steps.min() < -BLEND_BACK
            or steps.max() > largest_rise(len(frames) - 1)):
        return None
    return error, shares


def dissolve(kept, small, a, b):
    """The longest dissolve around frames a..b of the network's weak run, or None."""
    low, high = np.searchsorted(kept, a), np.searchsorted(kept, b)
    best = None
    for first in range(max(0, low - BLEND_SPAN[-1]), min(low + 1, len(kept))):
        for last in range(max(high - 1, first + BLEND_SPAN[0]), min(first + BLEND_SPAN[-1] + 2, len(kept))):
            fit = blend_fit(small[first:last + 1]) if unbroken(kept, first, last) else None
            if fit and (best is None or last - first > best[0]):
                best = (last - first, first, last, fit[1])
    if best is None:
        return None
    _length, first, last, shares = best
    return fitted_edges(kept[first + 1:last], np.clip(shares, 0, 1), int(kept[first + 1]), int(kept[last]))


def steady_windows(small, gram, span):
    """First frames of the windows of `span` steps whose share of the last picture
    rises from none to all. Sharing needs only products of pictures (gram[k] is
    each frame with the one k later), so every window of a film is tried."""
    first = np.arange(len(small) - span)
    across = gram[0][first] - gram[span][first]
    size = gram[0][first + span] - gram[span][first] + across            # |new - old| squared
    # (frame - old) . (new - old), per frame inside the window
    dots = np.stack([gram[span - k][first + k] - gram[k][first] + across for k in range(1, span)], 1)
    size = np.maximum(size, 1.)
    steps = np.diff(dots / size[:, None], prepend=0., append=1., axis=1)
    wanted = ((size >= small.shape[1] * CHANGE ** 2) & (steps.min(1) >= -BLEND_BACK)
              & (steps.max(1) <= largest_rise(span)))
    return first[wanted].tolist()


def blends(greys):
    """Short dissolves anywhere in the film, whether the network saw them or not:
    [(change, frames, error, first mixed, first clean)] of every window of frames
    that are a steady mix of the picture before and the picture after."""
    kept, small = distinct(greys)
    wide = small.astype(np.float64)
    gram = [np.einsum("ij,ij->i", wide[:len(wide) - k], wide[k:]) for k in range(min(len(wide), SHORT[-1] + 1))]
    found = []
    for span in SHORT:
        if span >= len(kept):
            break
        for first in steady_windows(small, gram, span):
            last = first + span
            fit = blend_fit(small[first:last + 1]) if unbroken(kept, first, last) else None
            if fit:
                change = float(np.abs(small[last] - small[first]).mean())
                # the window itself: its ends are the two clean pictures the fit was made on
                found.append((change, span, fit[0], int(kept[first + 1]), int(kept[last])))
    return found


def whole_blends(windows, accept):
    """One (first mixed, first clean) per dissolve among the windows of blends():
    of those that reach the largest change, the shortest; `accept(a, b)` turns
    down windows that are no change of shot."""
    left = sorted((w for w in windows if w[3] < w[4]), key=lambda w: -w[0])
    found = []
    while left:
        top = left[0]
        if not accept(top[3], top[4]):
            left = left[1:]
            continue
        near = [w for w in left if w[3] < top[4] and w[4] > top[3] and w[0] >= TIGHT * top[0]]
        _change, _span, _error, a, b = next(w for w in sorted(near, key=lambda w: (w[1], w[2])) if accept(w[3], w[4]))
        found.append((a, b))
        left = [w for w in left if not (w[3] < b and w[4] > a)]
    return found

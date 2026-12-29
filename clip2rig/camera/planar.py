"""2D camera (pan, zoom, roll) of one shot from its background tracks.

Every frame is a similarity of one fixed scene plane. A first pass registers the
frames in order, staying on the points that have agreed so far (one parallax
layer). Then all frames and scene points are refined together with a robust
loss, so the error is bounded by the tracks instead of growing with each frame.

Internally: pixels at 1080p height, origin at the image centre, y up.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

from .geometry import pixels_to_screen
from .stitch import (LINK_TOLERANCE, SEQUENTIAL_LIMIT, UNIT, apply, blurred_rows, compose, disagreement, inverse,
                     invert, link_entry, rejoin, with_joins)

INLIER = 3.                # pixels; inside this a track point agrees with a frame
HYPOTHESES = 200           # point pairs tried per frame in the first pass
PAIR_SPAN = 60.            # closer pairs give a poor zoom and roll
SEED_BASELINE, SEED_POINTS = 15, 30   # frames and shared points to pick the first layer
EDGE_BAND = .3             # outer share of the tracked area counted as edge
CELL = 160.                # points of one cell share a vote: the largest area wins, not the busiest
MIN_POINTS = 6             # fewer agreeing points cannot measure a similarity
MAX_KEYS = 500             # frames in the joint refinement, the others are resected
PER_FRAME = 300            # observations per keyframe in the refinement
SCALES = (8., 6., 4., 3., 2., 1.5, 1.2, 1., .8, .8)   # annealed robust scale, pixels
TRACK_SCALE = 1.5           # a track is background up to about 2 px of error, however tight SCALES end
SMOOTH_PRIOR = 1e-4        # only decides frames that nothing else constrains
STATIC_PIXELS = 1.         # corners moving less than this mean a locked-off camera
SMOOTH_WINDOW = 7
SMOOTH_LIMIT = .06         # largest correction by smoothing, pixels: below shake and noise


@dataclass
class PlanarSolution:
    values: np.ndarray     # (T, 4): x, y, scale, roll in geometry.py's planar model
    residual: np.ndarray   # (T,) median background error, pixels at 1080p height
    inliers: np.ndarray    # (T,) share of background tracks explained
    warnings: list = field(default_factory=list)
    breaks: list = field(default_factory=list)   # rows whose place relative to the rows before is a guess
    joined: list = field(default_factory=list)   # rows rejoined by matching pictures: approximate
    observed: np.ndarray | None = None     # (T,) whether any background track is seen in the frame


def fit(source, target, weights=None):
    """Least-squares similarity (a, b, tx, ty)."""
    w = np.ones(len(source)) if weights is None else weights
    total = w.sum()
    cs, ct = (w[:, None] * source).sum(0) / total, (w[:, None] * target).sum(0) / total
    s, t = source - cs, target - ct
    norm = (w * (s * s).sum(1)).sum()
    a = (w * (s * t).sum(1)).sum() / norm
    b = (w * (s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0])).sum() / norm
    return np.array([a, b, ct[0] - a * cs[0] + b * cs[1], ct[1] - b * cs[0] - a * cs[1]])


def consensus(source, target, weights, expected):
    """Similarity agreed on by the most weight: (params, members) or (None, 0).

    Hypotheses come from point pairs; `expected` (the motion carried on) is one
    more, so a moving thing must gather clearly more weight to take over."""
    count = len(source)
    if count < MIN_POINTS:
        return None, 0
    rng = np.random.default_rng(count)
    first = rng.choice(count, HYPOTHESES, p=weights / weights.sum())
    second = rng.choice(count, HYPOTHESES, p=weights / weights.sum())
    s, t = source[second] - source[first], target[second] - target[first]
    norm = (s * s).sum(1)
    far = norm > PAIR_SPAN ** 2
    a = (s * t).sum(1)[far] / norm[far]
    b = (s[far, 0] * t[far, 1] - s[far, 1] * t[far, 0]) / norm[far]
    origin = source[first][far]
    shift = target[first][far] - apply(np.stack([a, b, 0 * a, 0 * a], 1), origin)
    guesses = np.vstack([np.column_stack([a, b, shift]), expected])
    error = np.linalg.norm(apply(guesses[:, None], source) - target, axis=2)
    best = int(np.argmax((np.maximum(0, 1 - (error / SEQUENTIAL_LIMIT) ** 2) * weights).sum(1)))
    chosen = error[best] < SEQUENTIAL_LIMIT
    if chosen.sum() < MIN_POINTS:
        return None, 0
    return fit(source[chosen], target[chosen], weights[chosen]), int(chosen.sum())


def area_weights(positions):
    """1 / number of points in the same cell, more near the picture's edges:
    scenery surrounds the subject, so it wins when two layers are equally big."""
    _, cell, count = np.unique(np.floor(positions / CELL), axis=0, return_inverse=True, return_counts=True)
    reach = np.abs(positions).max(0, initial=1.)
    outer = (np.abs(positions) > (1 - EDGE_BAND) * reach).any(1)
    return (1. + outer) / count[cell.ravel()]


def seed_scores(points, visible):
    """Choose the layer to follow over a baseline long enough for movers to move;
    between neighbouring frames a held drawing looks exactly like background."""
    score = np.full(points.shape[1], .5)
    for later in range(min(SEED_BASELINE, len(points) - 1), 0, -1):
        both = np.flatnonzero(visible[0] & visible[later])
        if len(both) >= SEED_POINTS:
            found, _ = consensus(points[0, both], points[later, both], area_weights(points[later, both]),
                                 np.array([1., 0., 0., 0.]))
            if found is not None:
                agree = np.linalg.norm(apply(found, points[0, both]) - points[later, both], axis=1)
                score[both] = np.where(agree < SEQUENTIAL_LIMIT, 1., .2)
                break
    return score


def initialise(points, visible, links=None, joins=None, blurred=None):
    """Register frames in order. Returns params (T, 4) and plane points (N, 2).

    links: {row b: link_entry}. Where the path disagrees
    with one, the link wins and (a, b, motion) is appended to joins."""
    count, total = points.shape[:2]
    params = np.tile([1., 0., 0., 0.], (count, 1))
    scene = np.zeros((total, 2))
    known = np.zeros(total, bool)
    score = seed_scores(points, visible)
    for t in range(count):
        if t:
            params[t] = params[t - 1]
            old = np.flatnonzero(visible[t] & known)
            expected = 2 * params[t - 1] - params[max(t - 2, 0)]
            weights = score[old] * area_weights(points[t, old])
            found, _ = consensus(scene[old], points[t, old], weights, expected) if len(old) else (None, 0)
            if found is not None:
                params[t] = found
                error = np.linalg.norm(apply(found, scene[old]) - points[t, old], axis=1)
                score[old] = .7 * score[old] + .3 * (error < INLIER)
                # A lost or moving point gets a new position when nothing else holds it.
                known[old[score[old] < .15]] = False
                score[old[score[old] < .15]] = .5
        if links and t in links:
            a, blind, motion, overrules = links[t]
            path = compose(params[t], inverse(params[a]))
            if disagreement(params[a], params[t], motion) > LINK_TOLERANCE and overrules(path):
                rejoin(t, (a, blind, motion), (params, scene, known, score), points, visible,
                       np.zeros(count, bool) if blurred is None else blurred)
                joins.append((a, t, motion))
        new = np.flatnonzero(visible[t] & ~known)
        scene[new] = invert(params[t], points[t, new])
        known[new] = True
    return params, scene


def observations(points, visible, keys, first=0):
    """(key index, track, position) for the refinement, longest tracks first;
    tracks from column `first` on (the joins) always get in."""
    seen = visible[keys]
    length = seen.sum(0)
    rank = length.copy()
    rank[first:] += len(keys)
    order = np.argsort(-rank)
    order = order[length[order] >= 2]
    used = np.zeros(len(keys), int)
    chosen = []
    for track in order:
        rows = np.flatnonzero(seen[:, track])
        if used[rows].min() < PER_FRAME:
            used[rows] += 1
            chosen.append(track)
    chosen = np.array(chosen, int)
    rows, columns = np.nonzero(seen[:, chosen])
    return rows, chosen[columns], points[keys][rows, chosen[columns]]


def track_weights(error, track, total, scale):
    """Down-weight whole tracks: a point on a moving thing fits some frames by chance."""
    order = np.lexsort((error, track))
    lengths = np.bincount(track, minlength=total)
    first = np.r_[0, np.cumsum(lengths)[:-1]]
    present = lengths > 0
    high = np.zeros(total)
    high[present] = error[order][first[present] + (lengths[present] * 3) // 4]
    return 1. / (1. + (high / (1.5 * scale)) ** 4)


def normal_step(params, scene, rows, track, target, weight):
    """One Gauss-Newton step with the scene points eliminated (Schur complement)."""
    frames, total, m = len(params), len(scene), len(rows)
    x, y = scene[track, 0], scene[track, 1]
    a, b = params[rows, 0], params[rows, 1]
    error = (apply(params[rows], scene[track]) - target).ravel()
    one, zero = np.ones(m), np.zeros(m)
    blocks = np.stack([x, -y, one, zero, y, x, zero, one], 1).reshape(-1)
    columns = (4 * rows[:, None] + np.tile(np.arange(4), 2)).reshape(-1)
    jf = sparse.csr_matrix((blocks, (np.repeat(np.arange(2 * m), 4), columns)), (2 * m, 4 * frames))
    columns = (2 * track[:, None] + np.tile(np.arange(2), 2)).reshape(-1)
    jp = sparse.csr_matrix((np.stack([a, -b, b, a], 1).reshape(-1),
                            (np.repeat(np.arange(2 * m), 2), columns)), (2 * m, 2 * total))
    w = np.repeat(weight, 2)
    prior, pull = frame_priors(params)
    hff = jf.T @ jf.multiply(w[:, None]) + prior
    cross = jf.T @ jp.multiply(w[:, None])
    diagonal = np.bincount(track, weight * (a * a + b * b), total) + 1e-6
    inverse = sparse.diags(np.repeat(1. / diagonal, 2))
    gf, gp = jf.T @ (w * error) + pull, jp.T @ (w * error)
    reduced = hff - cross @ inverse @ cross.T
    df = spsolve(reduced.tocsc(), -gf + cross @ (inverse @ gp))
    dp = inverse @ (-gp - cross.T @ df)
    return params + df.reshape(-1, 4), scene + dp.reshape(-1, 2)


def frame_priors(params):
    """Fix the first frame to identity; weakly tie neighbours to fill gaps."""
    frames = len(params)
    difference = sparse.diags([-np.ones(frames - 1), np.ones(frames - 1)], [0, 1], (frames - 1, frames))
    scales = sparse.diags([UNIT ** 2, UNIT ** 2, 1., 1.])      # a, b move far pixels
    smooth = sparse.kron(difference.T @ difference, scales * SMOOTH_PRIOR)
    anchor = np.zeros(4 * frames)
    anchor[:4] = np.array([UNIT ** 2, UNIT ** 2, 1., 1.]) * 1e6
    matrix = smooth + sparse.diags(anchor + 1e-9)
    pull = smooth @ params.ravel()
    pull[:4] += anchor[:4] * (params[0] - [1., 0., 0., 0.])
    return matrix.tocsr(), pull


def refine(params, scene, rows, track, target, firm=None):
    """Joint robust refinement. Returns params, scene points and track weights."""
    total = len(scene)
    weights = np.zeros(total)
    for scale in SCALES:
        error = np.linalg.norm(apply(params[rows], scene[track]) - target, axis=1)
        weights = track_weights(error, track, total, max(scale, TRACK_SCALE))
        if firm is not None:
            weights[firm] = 1.      # a picture match is not voted out by what it corrects
        weight = weights[track] / (1. + (error / scale) ** 2) ** 2
        params, scene = normal_step(params, scene, rows, track, target, weight + 1e-6)
    return params, scene, weights


def resect(start, scene, target):
    """Robust similarity of one frame against known scene points."""
    params = start
    for scale in (6., 3., 1.5, 1.2, 1.2):
        error = np.linalg.norm(apply(params, scene) - target, axis=1)
        weight = 1. / (1. + (error / scale) ** 2) ** 2
        if (error < 3 * scale).sum() < MIN_POINTS:
            return None
        params = fit(scene, target, weight)
    return params if (np.linalg.norm(apply(params, scene) - target, axis=1) < INLIER).sum() >= MIN_POINTS else None


def fill(params, good):
    """Interpolate the frames that could not be measured."""
    index = np.arange(len(params))
    if good.any() and not good.all():
        for column in range(4):
            params[~good, column] = np.interp(index[~good], index[good], params[good, column])
    return params


def find_breaks(params, scene, trusted, points, visible, good, chained):
    """Rows where fewer than MIN_POINTS background tracks reach across from
    earlier rows: after a whip pan too blurred to follow, each side is solved
    well and their offset is not. One row per run."""
    count = len(params)
    first, last = np.full(len(scene), count), np.full(len(scene), -1)
    for t in np.flatnonzero(good):
        chosen = np.flatnonzero(visible[t] & trusted)
        near = chosen[np.linalg.norm(apply(params[t], scene[chosen]) - points[t, chosen], axis=1) < INLIER]
        first[near], last[near] = np.minimum(first[near], t), t
    rows = [t for t in range(1, count) if good[t:].any()
            and not chained[t] and ((first < t) & (last >= t)).sum() < MIN_POINTS]
    return [t for t in rows if t - 1 not in rows]


def solve_frames(points, visible, links, blurred):
    """(params, scene, trusted tracks, measured frames, breaks, joins, points, visible)."""
    count = len(points)
    joins = []
    params, scene = initialise(points, visible, links, joins, blurred)
    tracked = points.shape[1]
    keys = np.arange(0, count, -(-count // MAX_KEYS))
    if joins:
        keys = np.unique(np.r_[keys, [row for a, b, _ in joins for row in (a, b)]])
        points, visible = with_joins(points, visible, joins)
        grid = points.shape[1] - len(scene)
        scene = np.vstack([scene, np.zeros((grid, 2))])
        for k in range(grid):
            column = len(scene) - grid + k
            row = int(np.argmax(visible[:, column]))
            scene[column] = invert(params[row], points[row, column])
    total = points.shape[1]
    rows, track, target = observations(points, visible, keys, tracked)
    trusted = np.zeros(total, bool)
    if len(keys) > 1 and len(rows) >= MIN_POINTS:
        names, compact = np.unique(track, return_inverse=True)
        key_params, key_scene, weights = refine(params[keys], scene[names], rows, compact, target,
                                                names >= tracked)
        scene[names] = key_scene
        params[keys] = key_params
        trusted[names] = weights > .5
    else:
        trusted[:] = True
    good, chained = np.zeros(count, bool), np.zeros(count, bool)
    for t in range(count):
        chosen = visible[t] & trusted
        found = None if chosen.sum() < MIN_POINTS else resect(params[t], scene[chosen], points[t, chosen])
        if found is None and any(a < t < b for a, b, _ in joins):   # guess too far off: search
            found, _ = consensus(scene[chosen], points[t, chosen], np.ones(chosen.sum()), params[t])
        if found is None and t and good[t - 1]:          # tracks born after the last keyframe
            before = visible[t] & visible[t - 1]
            if before.sum() >= MIN_POINTS:
                found = resect(params[t - 1], invert(params[t - 1], points[t - 1, before]), points[t, before])
                chained[t] = found is not None
        if found is not None:
            params[t], good[t] = found, True
    breaks = find_breaks(params, scene, trusted, points, visible, good, chained)
    return fill(params, good), scene, trusted, good, breaks, joins, points, visible


def quality(params, scene, trusted, points, visible, good):
    count = len(params)
    residual, inliers = np.zeros(count), np.zeros(count)
    for t in np.flatnonzero(good):
        chosen = np.flatnonzero(visible[t])
        error = np.linalg.norm(apply(params[t], scene[chosen]) - points[t, chosen], axis=1)
        members = error[trusted[chosen]]
        residual[t] = np.median(members) if len(members) else np.median(error)
        inliers[t] = (error < INLIER).mean()
    if good.any():
        index = np.arange(count)
        residual[~good] = np.interp(index[~good], index[good], residual[good])
    return residual, inliers


def to_values(params):
    a, b = params[:, 0], params[:, 1]
    scale = np.hypot(a, b)
    centre = np.array([invert(p, np.zeros(2)) for p in params]) / UNIT   # the plane point at screen centre
    return np.column_stack([centre, scale, np.unwrap(-np.arctan2(b, a))])


def is_static(params, info):
    half = UNIT * info["width"] / info["height"]
    corners = np.array([[-half, -UNIT], [half, -UNIT], [-half, UNIT], [half, UNIT]])
    moved = np.linalg.norm(apply(params[:, None], corners) - corners, axis=2).max(1)
    return np.quantile(moved, .98) < STATIC_PIXELS


def smooth(values):
    """Zero-phase smoothing that may only move a value by less than the noise."""
    if len(values) < SMOOTH_WINDOW:
        return values
    curves = values.copy()
    curves[:, 2] = np.log(curves[:, 2])
    limit = SMOOTH_LIMIT / UNIT * np.array([1., 1., .5, .5])
    change = savgol_filter(curves, SMOOTH_WINDOW, 2, axis=0, mode="interp") - curves
    curves += np.clip(change, -limit, limit)
    curves[:, 2] = np.exp(curves[:, 2])
    curves -= curves[0] - [0., 0., 1., 0.]
    return curves


def solver_points(xy, info):
    """Tracks in the solver's units, float32 and in chunks: long shots are large."""
    points = np.empty(xy.shape, np.float32)
    for first in range(0, len(xy), 256):
        points[first:first + 256] = pixels_to_screen(xy[first:first + 256], info["width"], info["height"]) * UNIT
    return points


def solve_planar(tracks, info) -> PlanarSolution:
    points = solver_points(tracks.xy, info)
    visible = np.isfinite(points[..., 0])
    count = len(points)
    still = np.tile([0., 0., 1., 0.], (count, 1))
    if count < 2 or visible.sum(1).max(initial=0) < MIN_POINTS:
        warnings = ["Not enough background points to measure the camera; kept still."] if count > 1 else []
        return PlanarSolution(still, np.zeros(count), np.zeros(count), warnings, observed=visible.any(1))
    observed = visible.any(1)
    links = {link.b: link_entry(link, info) for link in tracks.links}
    params, scene, trusted, good, breaks, joins, points, visible = solve_frames(points, visible, links, blurred_rows(tracks.sharp, visible))
    warnings = []
    if joins:
        warnings.append(f"{len(joins)} places were rejoined by image matching because the background could not be followed; "
                "those stretches are only approximate, check them.")
    if not good[1:].all():
        warnings.append(f"{int((~good[1:]).sum())}/{count} frames could not be measured (blurred, dark or hidden); interpolated.")
    if breaks:
        warnings.append(f"The camera pans too fast to follow the background in {len(breaks)} places; after each one the position is only a guess.")
    if not breaks and is_static(params, info):
        params = np.tile([1., 0., 0., 0.], (count, 1))
        values = still
    else:
        values = smooth(to_values(params))
    good[0] = good[0] or visible[0].sum() >= MIN_POINTS
    residual, inliers = quality(params, scene, trusted, points, visible, good)
    return PlanarSolution(values, residual, inliers, warnings, breaks, [b for _, b, _ in joins], observed)

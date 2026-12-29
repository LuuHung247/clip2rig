"""3D camera of one shot: Depth Anything 3 guess, refined on background tracks.

Every model (tripod or travelling camera, fixed or changing focal length) is
scored on observations it never saw, so the simplest one that explains the
footage wins and `parallax` says whether translation was needed at all.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation, Slerp

from clip2rig.camera import ba, da3, room
from clip2rig.camera import subject as subject_region
from clip2rig.camera.da3 import Initial, Unavailable
from clip2rig.camera.geometry import FLIP, distance_for, from_opencv
from clip2rig.job_cache import video_key

__all__ = ["Solution3D", "Unavailable", "solve_3d", "refine"]

REFERENCE_HEIGHT = 1080
BA_FRAMES, BA_TRACKS = 120, 700   # enough to pin the camera; the rest is resected
MIN_TRACK_FRAMES = 3
FRAME_TRACKS = 40                 # no frame is left with fewer in the joint adjustment
HELD_OUT = .15               # share of observations kept back to score models
INLIER_PIXELS = 4.           # at 1080p
MIN_FRAME_POINTS = 8         # below this a frame is bridged, not measured
SCORE_CAP = 6.               # held-out errors beyond this are movers, not model
NOISE_PIXELS = .6            # a tripod fit this good needs no translation
ZOOM_GAIN = .85              # zoom must cut the held-out error this much
ZOOM_KNOT_FRAMES = 8
PARALLAX_NEEDED = .2
MOVER_PIXELS = 2.5            # a track this far off most of the time is not background
MAX_POINTS = 2000            # exported reference geometry


@dataclass
class Solution3D:
    positions: np.ndarray  # (T, 3) shot space of geometry.py
    rotations: np.ndarray  # (T, 4)
    fov_y: np.ndarray      # (T,) degrees
    points: np.ndarray     # (M, 3) sparse static points, shot space
    residual: np.ndarray   # (T,) median reprojection error, pixels at 1080p height
    inliers: np.ndarray    # (T,)
    parallax: float        # how much the data needs translation, 0 = pure rotation
    warnings: list
    observed: np.ndarray | None = None     # (T,) whether the adjustment saw any background in the frame


@dataclass(frozen=True)
class Data:
    uv: np.ndarray       # (T, N, 2) pixels at 1080p height from the centre, NaN = unseen
    keys: np.ndarray     # keyframe offsets
    rotations: np.ndarray  # (T, 3, 3) first guess
    centres: np.ndarray    # (T, 3)
    focal: float           # first guess, 1080p pixels
    focal_keys: np.ndarray  # the network's focal per keyframe, smoothed: hints at a zoom
    points: np.ndarray     # (N, 3) from the network depth
    anchor: np.ndarray     # (N, 3)
    depth: np.ndarray      # (N,) distance from the anchor; NaN = unknown
    seen: np.ndarray       # (T, N) log depth the network saw in that frame; NaN = none


@dataclass(frozen=True)
class Fit:
    state: ba.State
    knot_times: np.ndarray
    errors: np.ndarray     # held-out reprojection errors, same order in every fit
    rotation_only: bool
    zooming: bool


def _interpolate(keys, w2c, count):
    """Camera rotation and centre of every frame from the keyframes."""
    rots = w2c[:, :3, :3]
    centres = -np.einsum("tji,tj->ti", rots, w2c[:, :3, 3])
    times = np.arange(count)
    if len(keys) == 1:
        return np.repeat(rots, count, axis=0), np.repeat(centres, count, axis=0)
    every = Slerp(keys, Rotation.from_matrix(rots))(times).as_matrix()
    return every, np.stack([np.interp(times, keys, centres[:, i]) for i in range(3)], 1)


def _lift(uv, initial, focal, rotations, centres, info):
    """A 3D point per track: median of what the keyframes that see it say."""
    count, width, height = uv.shape[1], info["width"], info["height"]
    world = np.full((len(initial.keys), count, 3), np.nan)
    per_view = np.full(uv.shape[:2], np.nan, np.float32)
    dh, dw = initial.depth.shape[1:]
    for k, frame in enumerate(initial.keys):
        seen = np.flatnonzero(np.isfinite(uv[frame]).all(axis=1))
        pixel = uv[frame, seen] * height / REFERENCE_HEIGHT    # source px from centre
        col = np.clip(((pixel[:, 0] / width + .5) * dw).astype(int), 0, dw - 1)
        row = np.clip(((pixel[:, 1] / height + .5) * dh).astype(int), 0, dh - 1)
        depth = initial.depth[k, row, col]
        rays = np.column_stack([uv[frame, seen] / focal, np.ones(len(seen))])
        local = rays * depth[:, None]
        sound = depth > 1e-6
        world[k, seen[sound]] = local[sound] @ rotations[frame] + centres[frame]
        per_view[frame, seen[sound]] = np.log(depth[sound])
    known = np.isfinite(world[..., 0])
    points, anchor = np.zeros((count, 3)), np.zeros((count, 3))
    lifted = known.any(axis=0)
    points[lifted] = np.nanmedian(world[:, lifted], axis=0)
    key_centres = centres[initial.keys]
    anchor[lifted] = (known[:, lifted].T @ key_centres) / known[:, lifted].sum(axis=0)[:, None]
    depth = np.where(lifted, np.linalg.norm(points - anchor, axis=1), np.nan)
    typical = np.median(depth[lifted]) if lifted.any() else 1.
    for j in np.flatnonzero(~lifted):      # never on a keyframe: put it mid-scene
        frame = np.flatnonzero(np.isfinite(uv[:, j, 0]))[0]
        ray = np.append(uv[frame, j] / focal, 1.)
        points[j] = ray * typical @ rotations[frame] + centres[frame]
        anchor[j] = centres[frame]
    return points, anchor, depth, per_view


def _prepare(initial, tracks_xy, info):
    """Network guess and tracks in the units of the bundle adjustment."""
    height, width, count = info["height"], info["width"], len(tracks_xy)
    uv = (np.asarray(tracks_xy, float) - [width / 2, height / 2]) * (REFERENCE_HEIGHT / height)
    uv = uv[:, np.isfinite(uv[..., 0]).sum(axis=0) >= MIN_TRACK_FRAMES]
    # Solver unit = typical depth of the first keyframe, so priors fit any scene.
    unit = float(np.median(initial.depth[0][initial.depth[0] > 1e-6]))
    w2c = initial.w2c.copy()
    w2c[:, :3, 3] /= unit
    scaled = replace(initial, w2c=w2c, depth=initial.depth / unit)
    rotations, centres = _interpolate(scaled.keys, w2c, count)
    focal = float(np.median(initial.focal)) * REFERENCE_HEIGHT / height
    points, anchor, depth, seen = _lift(uv, scaled, focal, rotations, centres, info)
    per_key = ndimage.median_filter(initial.focal, 5, mode="nearest") * REFERENCE_HEIGHT / height
    return Data(uv, scaled.keys, rotations, centres, focal, per_key, points, anchor, depth, seen), unit


def _problem(data, frames, tracks, knot_times, anchor, depth, hold=HELD_OUT, views=False):
    """Observations of the chosen frames and tracks. views: hold every frame to
    the depth the network saw from it, not only every point to one distance."""
    uv = data.uv[np.ix_(frames, tracks)]
    frame, point = np.nonzero(np.isfinite(uv[..., 0]))
    use = np.random.default_rng(0).random(len(frame)) >= hold
    basis, _ = ba.focal_basis(frames, knot_times=knot_times)
    seen = data.seen[np.ix_(frames, tracks)][frame, point] if views else None
    if views:      # one distance per point only where no frame's own depth says more
        depth = np.where(np.bincount(point[use & np.isfinite(seen)], minlength=len(tracks)) > 0, np.nan, depth)
    return ba.Problem(frame, point, uv[frame, point], use, np.asarray(frames), basis,
                      float(np.log(data.focal)), anchor, depth,
                      heading=data.rotations[frames], log_depth=seen)


def _subset(data):
    """Frames and tracks for the joint adjustment: spread in time, long first."""
    count = len(data.uv)
    frames = np.unique(np.round(np.linspace(0, count - 1, min(count, BA_FRAMES))).astype(int))
    seen = np.isfinite(data.uv[frames, :, 0])
    usable = np.flatnonzero(seen.sum(axis=0) >= MIN_TRACK_FRAMES)
    if len(usable) > BA_TRACKS:
        # Keep the whole shot covered: take the longest tracks of each
        # starting tenth in turn.
        start = seen[:, usable].argmax(axis=0) * 10 // len(frames)
        order = np.lexsort((-seen[:, usable].sum(axis=0), start))
        rank = np.empty(len(usable))
        rank[order] = np.arange(len(order)) - np.searchsorted(start[order], start[order])
        usable = usable[np.argsort(rank, kind="stable")[:BA_TRACKS]]
        usable = _topped_up(data, frames, usable)
    return frames, np.sort(usable)


def _topped_up(data, frames, chosen):
    """The longest tracks win the cap, and a stretch where only short ones live
    (a smear the tracker restarted on) would have none left to hold its frames."""
    seen = np.isfinite(data.uv[..., 0])
    usable = seen[frames].sum(axis=0) >= MIN_TRACK_FRAMES
    length = seen.sum(axis=0)
    taken = np.zeros(seen.shape[1], bool)
    taken[chosen] = True
    for row in seen:
        short = FRAME_TRACKS - int(taken[row].sum())
        if short > 0:
            more = np.flatnonzero(row & usable & ~taken)
            taken[more[np.argsort(-length[more], kind="stable")[:short]]] = True
    return np.flatnonzero(taken)


def _scores(first, second):
    """Held-out error of two models on the observations either can explain
    (what neither explains is a moving thing and says nothing about them)."""
    mine = np.minimum(first.errors, second.errors) < SCORE_CAP
    if not mine.any():
        return SCORE_CAP, SCORE_CAP
    return tuple(float(np.minimum(f.errors[mine], SCORE_CAP).mean()) for f in (first, second))


def _without_movers(problem, state):
    """A moving thing is wrong for most of its life, not for one frame: stop
    fitting whole tracks that stay badly explained."""
    error = np.linalg.norm(ba.residuals(problem, state), axis=1)
    order = np.lexsort((error, problem.point))
    count = np.bincount(problem.point, minlength=len(state.points))
    first = np.cumsum(count) - count
    seen = count > 0
    upper = np.full(len(state.points), np.nan)
    upper[seen] = error[order][(first + (count * 3) // 4)[seen]]   # 75th percentile
    moving = upper > max(MOVER_PIXELS, 2 * np.nanmedian(upper))
    return replace(problem, use=problem.use & ~moving[problem.point])


def _fit(data, frames, tracks, rotation_only, zoom, views=False):
    """One joint adjustment of a given camera model."""
    _, knot_times = ba.focal_basis(frames, ZOOM_KNOT_FRAMES if zoom else None)
    anchor, depth = data.anchor[tracks], data.depth[tracks]
    points, centres = data.points[tracks], data.centres[frames]
    if rotation_only:      # every camera at one spot; keep each point's distance
        points = points - anchor
        anchor, centres = np.zeros_like(anchor), np.zeros_like(centres)
    problem = _problem(data, frames, tracks, knot_times, anchor, depth, views=views)
    knots = np.full(len(knot_times), np.log(data.focal))
    if zoom:      # start from the zoom the network saw and hold its average
        knots = np.interp(knot_times, data.keys, np.log(data.focal_keys))
        problem = replace(problem, log_focal=float(knots.mean()))
    state = ba.State(data.rotations[frames], centres, knots, points)
    moves = not rotation_only
    state = ba.solve(problem, state, points=False, centres=moves, focal=False, scales=(24., 8.), iterations=4)
    state = ba.solve(problem, state, centres=moves)
    state = ba.solve(_without_movers(problem, state), state, centres=moves, scales=(6., 3., 2.))
    errors = np.linalg.norm(ba.residuals(problem, state), axis=1)[~problem.use]
    return Fit(state, knot_times, errors, rotation_only, zoom)


def _hold_depth(data, frames, tracks, fit, fits):
    """The chosen travelling camera adjusted again, every frame held to the depth
    the network saw from it, so that the whole path keeps one unit of length. The
    camera model is chosen without this: it must not decide whether there is travel."""
    if fit.rotation_only:      # its picture says nothing about distance
        return fit
    if ("depth", fit.zooming) not in fits:
        fits["depth", fit.zooming] = _fit(data, frames, tracks, False, fit.zooming, views=True)
    return fits["depth", fit.zooming]


def _beats(challenger, holder):
    new, old = _scores(challenger, holder)
    return new < ZOOM_GAIN * old


def _parallax(turn, full):
    """0 when a tripod explains the held-out points as well as a moving camera."""
    still, moving = _scores(turn, full)
    return float(np.clip(1 - moving / still, 0, 1)) if still > NOISE_PIXELS else 0.


def _choose(data, frames, tracks, rotation_only, fits):
    """The simplest model the held-out observations allow, plus parallax.
    fits keeps the adjustments, the same whichever model the caller asks for."""
    def fit(turning, zoom):
        if (turning, zoom) not in fits:
            fits[turning, zoom] = _fit(data, frames, tracks, turning, zoom)
        return fits[turning, zoom]

    turn = fit(True, False)
    zoom_turn = fit(True, True) if len(frames) > 2 * ZOOM_KNOT_FRAMES else None
    zoomed = zoom_turn is not None and _beats(zoom_turn, turn)
    best_turn = zoom_turn if zoomed else turn
    full = fit(False, False)
    parallax = _parallax(best_turn, full)
    if rotation_only:
        return best_turn, parallax, []
    if not zoomed:
        return full, parallax, []
    if parallax > PARALLAX_NEEDED:
        both = fit(False, True)
        if _beats(both, full):
            return both, parallax, []
    turned, travelled = _scores(best_turn, full)
    if turned <= travelled * 1.05:
        return best_turn, 0., []
    return full, parallax, ["Zoom cannot be told from moving the camera in or out: the focal length is kept fixed."]


def _resect(data, fit, tracks):
    """Pose every frame against the adjusted points."""
    count = len(data.uv)
    every = np.arange(count)
    points = fit.state.points
    anchor, depth = data.anchor[tracks], data.depth[tracks]
    if fit.rotation_only:
        anchor = np.zeros_like(anchor)
    problem = _problem(data, every, tracks, fit.knot_times, anchor, depth, hold=0, views=not fit.rotation_only)
    frames = _subset(data)[0]
    solved = ba.State(fit.state.rotations, fit.state.centres, fit.state.knots, points)
    if len(frames) == count:
        rotations, centres = solved.rotations, solved.centres
    else:
        rotations = Slerp(frames, Rotation.from_matrix(solved.rotations))(every).as_matrix()
        centres = np.stack([np.interp(every, frames, solved.centres[:, i]) for i in range(3)], 1)
    state = ba.State(rotations, centres, solved.knots, points)
    state = ba.solve(problem, state, points=False, centres=not fit.rotation_only, focal=False,
                     first=False, scales=(6., 2.))
    return problem, state


def _quality(problem, state, count):
    """Per-frame median error and inlier share; bridged frames score zero."""
    error = np.linalg.norm(ba.residuals(problem, state), axis=1)
    residual, inliers = np.full(count, np.nan), np.zeros(count)
    for t in range(count):
        mine = error[problem.frame == t]
        if len(mine) >= MIN_FRAME_POINTS:
            residual[t] = np.median(mine)
            inliers[t] = np.mean(mine < INLIER_PIXELS)
    known = np.flatnonzero(np.isfinite(residual))
    worst = residual[known].max() if len(known) else 99.
    return np.where(np.isfinite(residual), np.minimum(residual, 999), max(worst, INLIER_PIXELS)), inliers


def _reference_depth(initial, subject):
    """Depth of the subject on the first frame if a mask shows one, else the
    median of the scene."""
    depth = initial.depth[0]
    if subject is not None:
        taken = subject_region.region(ndimage.label(subject)[0])
        if taken is not None:
            values = depth[taken & (depth > 1e-6)]
            if len(values):
                return float(np.median(values))
    return float(np.median(depth[depth > 1e-6]))


def _output(data, state, problem, reference, warnings, parallax):
    """Solver cameras to shot space."""
    count = len(data.uv)
    focal = np.exp(problem.basis @ state.knots)
    fov = np.degrees(2 * np.arctan(REFERENCE_HEIGHT / 2 / focal))
    extrinsics = np.tile(np.eye(4), (count, 1, 1))
    extrinsics[:, :3, :3] = state.rotations
    extrinsics[:, :3, 3] = -np.einsum("tij,tj->ti", state.rotations, state.centres)
    positions, rotations = from_opencv(extrinsics, fov[0], reference)
    residual, inliers = _quality(problem, state, count)
    error = np.full(len(state.points), np.inf)
    norms = np.linalg.norm(ba.residuals(problem, state), axis=1)
    for j in range(len(state.points)):
        mine = norms[problem.point == j]
        if len(mine):
            error[j] = np.median(mine)
    good = state.points[error < INLIER_PIXELS]
    good = good[np.linspace(0, len(good) - 1, min(len(good), MAX_POINTS)).astype(int)] if len(good) else good
    first_r, first_c = state.rotations[0].T, state.centres[0]
    points = (good - first_c) @ first_r @ FLIP * (distance_for(fov[0]) / reference) + [0, 0, distance_for(fov[0])]
    bridged = int((inliers == 0).sum())
    if bridged:
        warnings.append(f"{bridged}/{count} frames lack background points: the movement is interpolated.")
    if np.median(residual) > INLIER_PIXELS or np.median(inliers) < .5:
        warnings.append("Large reprojection error: the 3D camera is not reliable.")
    return Solution3D(positions, rotations, fov, points, residual, inliers, parallax, warnings,
                      observed=np.bincount(problem.frame, minlength=count) > 0)


def refine(initial, tracks_xy, info, rotation_only=False, subject=None, progress=None, fits=None):
    """Adjust the network's guess on (T, N, 2) source-pixel background tracks.
    subject: bool mask of the first frame's foreground, at any resolution.
    fits: a dict to share between the two calls on the same inputs."""
    data, unit = _prepare(initial, tracks_xy, info)
    frames, tracks = _subset(data)
    seen = np.isfinite(data.uv[np.ix_(frames, tracks)][..., 0])
    if len(tracks) < MIN_FRAME_POINTS or seen.sum(axis=1).max(initial=0) < MIN_FRAME_POINTS:
        return _unrefined(data, initial, unit, subject, rotation_only)
    fits = {} if fits is None else fits
    fit, parallax, warnings = _choose(data, frames, tracks, rotation_only, fits)
    fit = _hold_depth(data, frames, tracks, fit, fits)
    if progress:
        progress(.8)
    problem, state = _resect(data, fit, tracks)
    if not rotation_only and parallax < PARALLAX_NEEDED:
        warnings.append("Almost no parallax: translation and depth are not reliable.")
    reference = _reference_depth(initial, _resize(subject, initial.depth[0].shape)) / unit
    return _output(data, state, problem, reference, warnings, parallax)


def _resize(mask, shape):
    if mask is None:
        return None
    rows = np.linspace(0, mask.shape[0] - 1, shape[0]).round().astype(int)
    cols = np.linspace(0, mask.shape[1] - 1, shape[1]).round().astype(int)
    return mask[np.ix_(rows, cols)]


def _unrefined(data, initial, unit, subject, rotation_only):
    """No usable background tracks: the network's guess, clearly marked."""
    count = len(data.uv)
    centres = np.zeros_like(data.centres) if rotation_only else data.centres
    basis, _ = ba.focal_basis(np.arange(count))
    none = np.zeros(0, int)
    problem = ba.Problem(none, none, np.zeros((0, 2)), none.astype(bool), np.arange(count), basis,
                         float(np.log(data.focal)), np.zeros((0, 3)), np.zeros(0))
    state = ba.State(data.rotations, centres, np.array([np.log(data.focal)]), np.zeros((0, 3)))
    reference = _reference_depth(initial, _resize(subject, initial.depth[0].shape)) / unit
    warnings = ["Could not track background points: only a rough estimate from Depth Anything 3."]
    return _output(data, state, problem, reference, warnings, 0.)


_LAST = {}   # one shot's network output and fits: the caller asks for both camera models


def _initial_guess(video, info, start, end, xy, smeared, progress):
    path = Path(video)
    keys = da3.select_keyframes(xy / info["height"], smeared)
    key = (str(path), video_key(path), start, end, da3.model_name(), hash(np.nan_to_num(xy).tobytes()),
           keys.tobytes())
    solve = room.current()
    # A halved run serves the solve that made it; the next solve gets a fresh try.
    if key not in _LAST or _LAST[key][0].halved and _LAST[key][2] != solve.serial:
        initial = da3.estimate(video, info, start, keys, progress=progress)
        _LAST.clear()
        _LAST[key] = initial, {}, solve.serial
    initial, fits, _ = _LAST[key]
    solve.windows.append((initial.window, initial.halved))
    return initial, fits


def solve_3d(video, info, start, end, masks, tracks, rotation_only=False, progress=None):
    """3D camera of video frames [start, end). Raises Unavailable without GPU."""
    rows = slice(start - tracks.start, end - tracks.start)
    xy = tracks.xy[rows]
    smeared = None if tracks.smeared is None else tracks.smeared[rows]
    initial, fits = _initial_guess(video, info, start, end, xy, smeared,
                             (lambda f: progress(.6 * f)) if progress else None)
    subject = None
    if masks is not None:
        h, w = initial.depth.shape[1:]
        subject = masks.background(start, (w, h)) == 0
    return refine(initial, xy, info, rotation_only, subject, progress, fits)

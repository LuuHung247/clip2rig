"""One solved camera model of a shot, how well it explains the picture, and the
choice between 2D, turning and travelling: the simplest model that does."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace

import numpy as np

from clip2rig.camera import da3
from clip2rig.camera import geometry
from clip2rig.camera.gravity import INLIER_DEG
from clip2rig.camera.schema import ROLL_CHOSE_3D

log = logging.getLogger(__name__)

BASE_FOV = 40.              # nominal vertical lens of 2D shots; zoom is a change of it
PIXELS = 540.               # one screen unit in pixels at 1080p height
# "Within the noise": sub-pixel trackers sit near 0.3-1 px at 1080p on a solved
# background, so a 90th percentile under 1.5 px leaves nothing for 3D to explain.
EXPLAINS_PX, EXPLAINS_INLIERS = 1.5, .8
STATIC_PX = 2.              # corner travel over a whole shot that still counts as locked off
CLEAR_RATIO, CLEAR_PX = .75, .3  # a richer model must remove a quarter of the error and 0.3 px
PARALLAX_NEEDED = .2         # held-out gain of travelling over turning; the same bar as solve3d.py
CLEAR_SHARE = .15           # ... or explain this much more of the background
ONE_SCENE = .3              # a turn moves all scenery alike, so the 2D solve must find this much of it too
FOV_RANGE = (3., 120.)      # a 460 mm to a 7 mm lens; outside it is a solver artefact
STILL_TRAVEL = .02          # a "3D" camera that moves less than this only turns
MAX_TRAVEL = 30.            # half frame heights the camera may move in one shot
SEEN = .9                   # share of the sparse points the camera path must have in view
SEEN_CAMERAS, SEEN_MARGIN = 64, 1.1
JERK_PX, JERK_RATIO = 12., 3.    # frame-to-frame acceleration only a broken solve adds
FRAME_PX, FRAME_INLIERS = 8., .2  # a frame outside these is marked invalid
# (confidence, median residual px, 90th percentile px, median inliers, valid-frame share)
GRADES = (("high", 1., 2., .7, .95), ("medium", 2.5, 5., .45, .8), ("low", FRAME_PX, math.inf, FRAME_INLIERS, .5))
MAX_POINTS = 2000
FLAT_KEPT = "Using the 2D solve: the 3D one did not run or is not clearly better."


@dataclass
class Candidate:
    """One solved model of one shot, T frames."""
    kind: str
    solver: str
    positions: np.ndarray
    rotations: np.ndarray
    fov_y: np.ndarray
    planar: np.ndarray          # (T, 4) x, y, scale, roll
    residual: np.ndarray
    inliers: np.ndarray
    valid: np.ndarray
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    parallax: float | None = None
    warnings: tuple = ()
    broken: bool = False        # parts of the path hang together by guesswork only
    rejoined: bool = False      # ... or by matching pictures on both sides of a gap
    other: Candidate | None = None      # the solve of the same frames that was not taken
    start: int = 0              # video frame of rotations[0], set on `other`
    observed: np.ndarray | None = None  # (T,) False: no background seen at all; None: not known

    def stats(self):
        good = self.residual[self.valid]
        return {"residualPx": _round(np.median(good)) if good.size else None,
                "residualP90Px": _round(np.percentile(good, 90)) if good.size else None,
                "inliers": _round(np.median(self.inliers)), "coverage": _round(self.valid.mean()),
                **({"parallax": _round(self.parallax)} if self.parallax is not None else {})}


def _round(value):
    return round(float(value), 3)


# ---- geometry of a candidate ----------------------------------------------

def _corners(planar, aspect):
    """Screen position (T, 4) of the frame corners of the reference plane, complex."""
    ref = np.array([complex(x, y) for x in (-aspect, aspect) for y in (-1, 1)])
    x, y, scale, roll = planar.T
    return (scale * np.exp(-1j * roll))[:, None] * (ref[None] - (x + 1j * y)[:, None])


def motion_px(planar, aspect):
    """How far the corners travel from the first frame, pixels at 1080p."""
    screen = _corners(planar, aspect)
    return float(np.percentile(np.abs(screen - screen[0]).max(1), 98)) * PIXELS


def jerk_px(candidate, aspect):
    """Frame-to-frame acceleration of the picture, pixels at 1080p. Measured on the
    corners of each frame at subject distance, so a camera may turn or travel anywhere."""
    count = len(candidate.positions)
    if count < 3:
        return 0.
    corners = np.array([[x, y] for x in (-aspect, aspect) for y in (-1., 1.)])
    distance = geometry.distance_for(candidate.fov_y[0])
    jerks = []
    for t in range(1, count - 1):
        half = math.tan(math.radians(candidate.fov_y[t]) / 2) * distance
        local = np.column_stack([corners * half, np.full(4, -distance)])
        world = local @ geometry.matrix_from_quat(candidate.rotations[t]).T + candidate.positions[t]
        before, after = (geometry.project(world, candidate.positions[k], candidate.rotations[k], candidate.fov_y[k])
                         for k in (t - 1, t + 1))
        jerks.append(np.linalg.norm(before + after - 2 * corners, axis=1).max())
    return float(np.percentile(np.nan_to_num(jerks, nan=np.inf), 95)) * PIXELS


def seen_share(candidate, aspect):
    """Share of the sparse points that some camera of the path has in its picture."""
    seen = np.zeros(len(candidate.points), bool)
    for t in np.unique(np.linspace(0, len(candidate.positions) - 1, SEEN_CAMERAS).round().astype(int)):
        screen = geometry.project(candidate.points, candidate.positions[t], candidate.rotations[t], candidate.fov_y[t])
        with np.errstate(invalid="ignore"):
            seen |= (np.abs(screen) <= [SEEN_MARGIN * aspect, SEEN_MARGIN]).all(1)
    return float(seen.mean()) if len(seen) else 1.


def plane_similarity(positions, rotations, fov_y, aspect):
    """Best 2D pan/zoom/roll of the z = 0 plane for each 3D camera, (T, 4);
    NaN where the plane is behind the camera."""
    grid = np.array([[x, y, 0.] for x in np.linspace(-aspect, aspect, 5) for y in np.linspace(-1, 1, 5)])
    ref = grid[:, 0] + 1j * grid[:, 1]
    out = np.full((len(positions), 4), np.nan)
    for t, (position, rotation, fov) in enumerate(zip(positions, rotations, fov_y)):
        seen = geometry.project(grid, position, rotation, fov)
        ok = np.isfinite(seen).all(1)
        if ok.sum() < 3:
            continue
        design = np.stack([ref[ok], np.ones(ok.sum())], 1)
        a, b = np.linalg.lstsq(design, seen[ok, 0] + 1j * seen[ok, 1], rcond=None)[0]
        if abs(a) > 1e-6:
            centre = -b / a
            out[t] = centre.real, centre.imag, abs(a), -np.angle(a)
    known = np.isfinite(out[:, 3])
    out[known, 3] = np.unwrap(out[known, 3])
    return out


def _fill(values, good):
    """Replace bad rows by linear interpolation between good ones (holding the ends)."""
    index = np.arange(len(values))
    flat = values.reshape(len(values), -1)
    filled = np.stack([np.interp(index, index[good], column[good]) for column in flat.T], 1)
    return filled.reshape(values.shape)


def _validity(finite, residual, inliers):
    residual = np.where(np.isfinite(residual), residual, np.inf)
    inliers = np.where(np.isfinite(inliers), inliers, 0.)
    return finite & (residual <= FRAME_PX) & (inliers >= FRAME_INLIERS), residual, inliers


def planar_candidate(solution, count):
    values = np.asarray(solution.values, float)
    if values.shape != (count, 4):
        raise ValueError(f"planar solution has shape {values.shape}, expected {(count, 4)}")
    finite = np.isfinite(values).all(1) & (values[:, 2] > 0)
    valid, residual, inliers = _validity(finite, np.asarray(solution.residual, float),
                                         np.asarray(solution.inliers, float))
    if not finite.any():
        raise ValueError("planar solution has no finite frame")
    found = from_planar("planar", _fill(values, finite), residual, inliers, valid, tuple(solution.warnings))
    return replace(found, broken=bool(getattr(solution, "breaks", ())),
                   rejoined=bool(getattr(solution, "joined", ())), observed=getattr(solution, "observed", None))


def from_planar(kind, values, residual, inliers, valid, warnings=()):
    cameras = [geometry.planar_to_camera(*row, BASE_FOV) for row in values]
    positions, rotations, fov_y = (np.array(column) for column in zip(*cameras))
    return Candidate(kind, "planar", positions, rotations, fov_y, values, residual, inliers, valid,
                     warnings=warnings)


def spatial_candidate(solution, count, aspect, rotation_only):
    positions = np.asarray(solution.positions, float)
    rotations = np.asarray(solution.rotations, float)
    fov_y = np.asarray(solution.fov_y, float)
    if (positions.shape, rotations.shape, fov_y.shape) != ((count, 3), (count, 4), (count,)):
        raise ValueError("3D solution does not cover every frame of the shot")
    norm = np.linalg.norm(rotations, axis=1)
    finite = (np.isfinite(positions).all(1) & np.isfinite(norm) & (norm > 1e-9)
              & np.isfinite(fov_y) & (fov_y > 0) & (fov_y < 179))
    if not finite.any():
        raise ValueError("3D solution has no finite frame")
    rotations = _fill(rotations / np.where(finite, norm, 1.)[:, None], finite)
    rotations /= np.linalg.norm(rotations, axis=1)[:, None]
    positions, fov_y = _fill(positions, finite), _fill(fov_y, finite)
    planar = plane_similarity(positions, rotations, fov_y, aspect)
    seen = np.isfinite(planar).all(1)
    valid, residual, inliers = _validity(finite, np.asarray(solution.residual, float),
                                         np.asarray(solution.inliers, float))
    planar = _fill(planar, seen) if seen.any() else np.tile([0., 0., 1., 0.], (count, 1))
    points = np.asarray(solution.points, float).reshape(-1, 3)
    points = points[np.isfinite(points).all(1)]
    points = points[::max(1, math.ceil(len(points) / MAX_POINTS))]
    travel = np.linalg.norm(positions - positions[0], axis=1).max()
    kind = "rotation" if rotation_only or travel <= STILL_TRAVEL else "full3d"
    return Candidate(kind, "solve3d", positions, rotations, fov_y,
                     planar, residual, inliers, valid, points, float(solution.parallax),
                     tuple(solution.warnings), observed=getattr(solution, "observed", None))


# ---- choosing the model ---------------------------------------------------

def explains(candidate):
    stats = candidate.stats()
    return (not candidate.broken and stats["residualP90Px"] is not None and stats["residualP90Px"] <= EXPLAINS_PX
            and stats["inliers"] >= EXPLAINS_INLIERS and stats["coverage"] >= .95)


def explained(candidate):
    """Share of the background points the model accounts for, over the whole shot.
    The residual alone flatters a model that fits few points and drops the rest."""
    return float(np.mean(candidate.inliers))


def clearly_better(richer, simpler):
    if grade(richer) == "none":
        return False
    if grade(simpler) == "none":
        return True
    gain = explained(richer) - explained(simpler)
    if gain >= CLEAR_SHARE:
        return True
    new, old = richer.stats()["residualPx"], simpler.stats()["residualPx"]
    if simpler.broken:
        # Joining the gaps does not pay for missing what both measured: a turn
        # that fits a scrolling 2D background clearly worse is the wrong camera.
        return gain >= 0 and not (old <= CLEAR_RATIO * new and new - old >= CLEAR_PX)
    return gain >= 0 and new <= CLEAR_RATIO * old and old - new >= CLEAR_PX


def implausible(candidate, planar, aspect):
    """Why a 3D solution cannot be a real camera, or None."""
    if candidate.fov_y.min() < FOV_RANGE[0] or candidate.fov_y.max() > FOV_RANGE[1]:
        return "impossible lens angle"
    if candidate.kind == "full3d":
        if np.linalg.norm(candidate.positions - candidate.positions[0], axis=1).max() > MAX_TRAVEL:
            return "camera travels impossibly far"
        if seen_share(candidate, aspect) < SEEN:
            return "impossible depth"
    smooth = jerk_px(planar, aspect) if planar is not None else JERK_PX
    if jerk_px(candidate, aspect) > max(JERK_PX, JERK_RATIO * smooth):
        return "camera path jumps"
    return None


def grade(candidate):
    stats = candidate.stats()
    if stats["residualPx"] is None:
        return "none"
    for name, median, p90, inliers, coverage in GRADES:
        if (stats["residualPx"] <= median and stats["residualP90Px"] <= p90
                and stats["inliers"] >= inliers and stats["coverage"] >= coverage):
            if candidate.broken:
                return "low"
            return "medium" if name == "high" and candidate.rejoined else name
    return "none"


def _doubted(turn, planar):
    """(candidate, warnings). A turn on the spot shifts the whole background as one,
    which the 2D solve sees as well. When it does not, the points are on things that
    move by themselves: a close-up in which people fill the picture."""
    if turn.kind != "rotation" or planar is None or explained(planar) >= ONE_SCENE:
        return turn, []
    return replace(turn, broken=True), ["Almost no background visible in this shot (close-up?): the camera is only a guess."]


def _turned_wrong(flat, spatial, drift):
    """Whether the single pictures say the flat camera rolls wrong and the other one does not:
    a tilted camera that pans, told as one flat plate, turns its pan into roll. drift(candidate)
    is the witness's answer in degrees, None when it cannot tell."""
    if drift is None or grade(spatial) == "none" or explained(spatial) < explained(flat):
        return False
    said = drift(flat)
    if said is None or said <= INLIER_DEG:
        return False
    other = drift(spatial)
    return other is not None and other <= INLIER_DEG


def choose(planar, solve_spatial, mode, aspect, drift=None):
    """(candidate or None, warnings). solve_spatial(rotation_only) -> Candidate.
    drift: see _turned_wrong. Where both a flat and a 3D camera were solved, the one
    not taken comes along in candidate.other."""
    if mode == "planar" or (mode == "auto" and planar is not None and explains(planar)):
        return planar, []
    warnings = []

    def attempt(rotation_only):
        label = "rotation" if rotation_only else "3D"
        try:
            found = solve_spatial(rotation_only)
        except Exception as error:
            log.exception("3D solve (rotation_only=%s) failed", rotation_only)
            unavailable = isinstance(error, (da3.Unavailable, ImportError))
            warnings.append("The 3D solver did not run (no GPU or model)." if unavailable
                else f"The {label} camera solve failed.")
            return None
        reason = implausible(found, planar, aspect)
        if reason:
            warnings.append(f"Dropped the {label} solve: {reason}.")
            return None
        return found

    best = attempt(True)
    # parallax is the solver's held-out gain of moving the camera over only turning it
    if best is None or (not explains(best) and best.parallax >= PARALLAX_NEEDED):
        full = attempt(False)
        if full is not None and (best is None or grade(full) != "none"
                                 and (grade(best) == "none" or explained(full) >= explained(best))):
            best = full
    if best is not None and (mode == "3d" or planar is None or clearly_better(best, planar)):
        best, doubts = _doubted(best, planar)
        return _beside(best, planar), warnings + doubts
    if best is not None and _turned_wrong(planar, best, drift):
        best, doubts = _doubted(best, planar)
        return _beside(best, planar), list(dict.fromkeys(warnings + [ROLL_CHOSE_3D] + doubts))
    if planar is not None:
        warnings.append(FLAT_KEPT)
        if best is not None:
            planar = _beside(planar, best)
    return planar, list(dict.fromkeys(warnings))


def _beside(taken, other):
    return taken if other is None else replace(taken, other=other)

"""Camera of the frames a transition mixes with the neighbouring shot.

Nothing can be measured there: two pictures are on screen at once. A camera does
not stop because a dissolve starts, so it keeps the motion of the nearest clean
frames at constant speed, never faster than the shot was seen to move. These
frames are marked invalid.
"""

from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from clip2rig.camera import geometry

WINDOW_SECONDS = .25       # of clean frames that define the motion at an end
TOP_SPEED = 90             # percentile of the shot's own frame-to-frame change
FOV_LIMITS = (3., 120.)    # the lens range extract.py accepts


def velocity(values, valid, at_end, window):
    """Per-frame change at one end of (T, D): a line fitted through the valid
    frames near it, no faster than the shot usually moves."""
    edge = len(values) - 1 if at_end else 0
    near = np.flatnonzero(valid & (np.abs(np.arange(len(values)) - edge) < window))
    if len(near) < 2:
        return np.zeros(values.shape[1])
    slope = np.polyfit(near, values[near], 1)[0]
    steps = np.linalg.norm(np.diff(values, axis=0), axis=1)
    measured = steps[valid[1:] & valid[:-1]]
    top = float(np.percentile(measured, TOP_SPEED)) if len(measured) else 0.
    speed = float(np.linalg.norm(slope))
    return slope if speed <= top else slope * (top / speed)


def carried_on(values, valid, lead, tail, window):
    """(lead + T + tail, D): the rows with constant-velocity motion beyond both ends."""
    before = values[0] + velocity(values, valid, False, window) * np.arange(-lead, 0)[:, None]
    after = values[-1] + velocity(values, valid, True, window) * np.arange(1, tail + 1)[:, None]
    return np.concatenate([before, values, after])


def _turns(rotations, edge):
    """Rotation of every frame seen from the edge frame, as rotation vectors."""
    base = geometry.matrix_from_quat(rotations[edge]).T
    return np.array([cv2.Rodrigues(base @ geometry.matrix_from_quat(q))[0].ravel() for q in rotations])


def _turned_on(rotations, valid, lead, tail, window):
    out = []
    for count, edge, at_end in ((lead, 0, False), (tail, len(rotations) - 1, True)):
        spin = velocity(_turns(rotations, edge), valid, at_end, window)
        base = geometry.matrix_from_quat(rotations[edge])
        steps = range(1, count + 1) if at_end else range(-count, 0)
        quats = [geometry.quat_from_matrix(base @ cv2.Rodrigues(spin * step)[0]) for step in steps]
        for n, quat in enumerate(quats):              # same sign as the neighbour, no long way round
            if np.dot(quat, rotations[edge]) < 0:
                quats[n] = -quat
        out.append(np.array(quats).reshape(count, 4))
    return np.concatenate([out[0], rotations, out[1]])


def _planar_on(planar, valid, lead, tail, window):
    logs = planar.copy()
    logs[:, 2] = np.log(planar[:, 2])
    out = carried_on(logs, valid, lead, tail, window)
    out[:, 2] = np.exp(out[:, 2])
    return out


def extend(candidate, lead, tail, fps, base_fov):
    """The candidate of the clean frames, `lead` frames longer at the start and
    `tail` at the end. base_fov is the nominal lens of 2D solves."""
    if not lead and not tail:
        return candidate
    window, valid = max(2, round(fps * WINDOW_SECONDS)), candidate.valid
    planar = _planar_on(candidate.planar, valid, lead, tail, window)
    if candidate.solver == "planar":                  # the 3D form follows from the 2D one
        cameras = [geometry.planar_to_camera(*row, base_fov) for row in planar]
        positions, rotations, fov_y = (np.array(column) for column in zip(*cameras))
    else:
        positions = carried_on(candidate.positions, valid, lead, tail, window)
        rotations = _turned_on(candidate.rotations, valid, lead, tail, window)
        fov_y = np.exp(carried_on(np.log(candidate.fov_y)[:, None], valid, lead, tail, window))[:, 0]
        fov_y = np.clip(fov_y, *FOV_LIMITS)

    def pad(values, empty):
        return np.pad(values, (lead, tail), constant_values=empty)

    return replace(candidate, positions=positions, rotations=rotations, fov_y=fov_y, planar=planar,
                   residual=pad(candidate.residual, np.nan), inliers=pad(candidate.inliers, 0.),
                   valid=pad(valid, False),
                   observed=None if candidate.observed is None else np.pad(candidate.observed, (lead, tail),
                                                                           constant_values=True))


def blended(candidate, base_fov):
    """The candidate of the clean frames, every frame in which no background was seen blended between
    the frames around it: there the solve had nothing to go by. A stretch with such a frame on one
    side only holds that camera; with none the solve stays as it is. None of these frames is valid.
    Comes before extend()."""
    observed = candidate.observed
    if observed is None or observed.all() or not observed.any():
        return candidate
    seen, blind = np.flatnonzero(observed), np.flatnonzero(~observed)

    def between(values):
        out = values.copy()
        flat = values.reshape(len(values), -1)
        out[blind] = np.stack([np.interp(blind, seen, column[seen]) for column in flat.T], 1
                              ).reshape(out[blind].shape)
        return out

    logs = candidate.planar.copy()
    logs[:, 2] = np.log(logs[:, 2])
    planar = between(logs)
    planar[:, 2] = np.exp(planar[:, 2])
    planar[seen] = candidate.planar[seen]
    if candidate.solver == "planar":                  # the 3D form follows from the 2D one
        positions, rotations, fov_y = (candidate.positions.copy(), candidate.rotations.copy(),
                                       candidate.fov_y.copy())
        for n in blind:
            positions[n], rotations[n], fov_y[n] = geometry.planar_to_camera(*planar[n], base_fov)
    else:
        positions = between(candidate.positions)
        fov_y = candidate.fov_y.copy()
        fov_y[blind] = np.exp(between(np.log(candidate.fov_y)))[blind]
        rotations = candidate.rotations.copy()
        times = np.clip(blind, seen[0], seen[-1])
        if len(seen) > 1:
            turns = Slerp(seen, Rotation.from_quat(candidate.rotations[seen][:, [1, 2, 3, 0]]))(times)
            made = turns.as_quat()[:, [3, 0, 1, 2]]
        else:
            made = np.tile(candidate.rotations[seen[0]], (len(blind), 1))
        # the same sign as the solve's own quaternions
        made[np.einsum("ij,ij->i", made, candidate.rotations[blind]) < 0] *= -1
        rotations[blind] = made
    return replace(candidate, positions=positions, rotations=rotations, fov_y=fov_y, planar=planar)

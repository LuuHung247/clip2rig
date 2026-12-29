"""Robust sparse bundle adjustment: camera poses, a focal curve and points.

Cameras are OpenCV style, x_cam = R (X - C). Observations are pixels measured
from the image centre at 1080p height, so every weight below has one meaning
for any video. Levenberg-Marquardt with the points eliminated (Schur).
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

SIGMA_PIXEL = 1.       # tracker noise
SIGMA_DEPTH = .15      # trust in the network's depth, log units
SIGMA_TURN = .004      # change of angular speed between frames, radians
SIGMA_MOVE = .004      # change of speed between frames, share of scene depth
SIGMA_FOCAL = .30      # trust in the network's focal length, log units, per observation
SIGMA_ZOOM = .004      # change of zoom speed between focal knots, log units
SIGMA_HEADING = .15    # trust in the network's orientation, radians, per observation
SIGMA_VIEW = .05       # trust in the network's depth of one point in one frame, log units
VIEW_SCALE = 1.        # Cauchy width of those, in sigmas: depth edges and movers
ROBUST_SCALES = (12., 6., 3., 2.)   # Cauchy width shrinks as the fit settles


@dataclass(frozen=True)
class Problem:
    frame: np.ndarray    # (n,) camera of each observation
    point: np.ndarray    # (n,) point of each observation
    uv: np.ndarray       # (n, 2)
    use: np.ndarray      # (n,) bool; False = held out for scoring
    times: np.ndarray    # (T,) video time of each camera, in frames
    basis: np.ndarray    # (T, K) log focal of a camera = basis @ knots
    log_focal: float     # prior
    anchor: np.ndarray   # (M, 3) where each point's depth was measured from
    depth: np.ndarray    # (M,) that depth; NaN = no prior
    scene: float = 1.    # typical depth, the unit of SIGMA_MOVE
    heading: np.ndarray | None = None   # (T, 3, 3) the network's rotations
    log_depth: np.ndarray | None = None   # (n,) log depth the network saw along the axis; NaN = none


@dataclass(frozen=True)
class State:
    rotations: np.ndarray   # (T, 3, 3) world to camera
    centres: np.ndarray     # (T, 3)
    knots: np.ndarray       # (K,) log focal
    points: np.ndarray      # (M, 3)


def camera_points(problem, state):
    f = problem.frame
    return np.einsum("nij,nj->ni", state.rotations[f], state.points[problem.point] - state.centres[f])


def residuals(problem, state):
    """(n, 2) reprojection error; points behind their camera get a huge one."""
    local = camera_points(problem, state)
    focal = np.exp(problem.basis @ state.knots)[problem.frame]
    front = local[:, 2] > 1e-6
    projected = focal[:, None] * local[:, :2] / np.where(front, local[:, 2], 1)[:, None]
    return np.where(front[:, None], projected - problem.uv, 1e4)


def _depth_residuals(problem, state):
    """(n,) log of each observation's depth over the network's, in sigmas; 0
    where there is nothing to compare."""
    z = camera_points(problem, state)[:, 2]
    known = np.isfinite(problem.log_depth) & (z > 1e-6)
    return np.where(known, np.log(np.where(known, z, 1)) - np.where(known, problem.log_depth, 0), 0) / SIGMA_VIEW


def _with_depth(problem, state, raw, jacobians):
    """The observations with a third row each: the depth the network saw from
    that very camera. Unlike one distance per point it holds the unit of every
    stretch of the path, however short its tracks."""
    res = _depth_residuals(problem, state)
    local = camera_points(problem, state)
    known = res != 0
    robust = np.sqrt(problem.use * known / (1 + (res / VIEW_SCALE) ** 2))
    axis = state.rotations[problem.frame][:, 2]
    pose = np.zeros((len(res), 1, 6))
    pose[:, 0, 0], pose[:, 0, 1] = local[:, 1], -local[:, 0]      # d z by the turn
    pose[:, 0, 3:] = -axis
    scale = robust / (SIGMA_VIEW * np.where(known, local[:, 2], 1))
    rows = (pose * scale[:, None, None], np.zeros((len(res), 1, problem.basis.shape[1])),
            (axis * scale[:, None])[:, None, :])
    return (np.column_stack([raw, res * robust]),
            tuple(np.concatenate(pair, axis=1) for pair in zip(jacobians, rows)))


def _blocks(rows, cols, values, shape):
    return sparse.csr_matrix((values.ravel(), (rows.ravel(), cols.ravel())), shape=shape)


def _observation_jacobians(problem, state, weight):
    """Weighted blocks per observation: by its camera's pose (n, 2, 6; turn,
    centre), by the focal knots (n, 2, K) and by its point (n, 2, 3)."""
    n = len(problem.frame)
    local = camera_points(problem, state)
    focal = np.exp(problem.basis @ state.knots)[problem.frame]
    z = np.where(local[:, 2] > 1e-6, local[:, 2], 1)
    proj = np.zeros((n, 2, 3))
    proj[:, 0, 0] = proj[:, 1, 1] = focal / z
    proj[:, :, 2] = -focal[:, None] * local[:, :2] / z[:, None] ** 2
    cross = np.zeros((n, 3, 3))    # d(exp(w) x)/dw = -[x]_x
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = local[:, 2], -local[:, 1], local[:, 0]
    cross[:, 1, 0], cross[:, 2, 0], cross[:, 2, 1] = -local[:, 2], local[:, 1], -local[:, 0]
    rot = state.rotations[problem.frame]
    pose = np.concatenate([proj @ cross, -proj @ rot], axis=2) * weight[:, None, None]
    zoom = (focal[:, None] * local[:, :2] / z[:, None] * weight[:, None])[:, :, None] * \
        problem.basis[problem.frame][:, None, :]
    return pose, zoom, proj @ rot * weight[:, None, None]


def _grouped(index, count, blocks):
    """Sum of the (n, ...) blocks of each of `count` groups."""
    n = len(index)
    members = sparse.csr_matrix((np.ones(n), (index, np.arange(n))), shape=(count, n))
    return (members @ blocks.reshape(n, int(np.prod(blocks.shape[1:])))).reshape(count, *blocks.shape[1:])


def _normal_equations(problem, jacobians, res, cameras, points):
    """J^T J and J^T r of the observations, block by block, which is far cheaper
    than multiplying out the sparse jacobian. Returns the camera matrix (6T + K,
    sparse), its gradient and, with free points, their (M, 3, 3) blocks, the
    (6T + K, M, 3) coupling and their (M, 3) gradient."""
    pose, zoom, point = jacobians
    t, k, f = len(problem.times), problem.basis.shape[1], problem.frame
    pose_t, zoom_t, point_t = (j.transpose(0, 2, 1) for j in (pose, zoom, point))
    r = res[:, :, None]
    diagonal = sparse.bsr_matrix((_grouped(f, t, pose_t @ pose), np.arange(t), np.arange(t + 1)),
                                 shape=(6 * t, 6 * t))
    side = _grouped(f, t, pose_t @ zoom).reshape(6 * t, k)
    corner = (zoom_t @ zoom).sum(axis=0)
    hess = sparse.bmat([[diagonal, sparse.csr_matrix(side)],
                        [sparse.csr_matrix(side.T), sparse.csr_matrix(corner)]], format="csr")
    grad = np.concatenate([_grouped(f, t, pose_t @ r).ravel(), (zoom_t @ r).sum(axis=0).ravel()])
    if not points:
        return hess, grad, None
    p, count = problem.point, cameras
    own = _grouped(p, count, point_t @ point)
    coupling = np.zeros((6 * t + k, count, 3))
    # A track is seen once per frame: each (camera, point) block is one observation.
    coupling[6 * f[:, None] + np.arange(6), p[:, None]] = pose_t @ point
    coupling[6 * t:] = _grouped(p, count, zoom_t @ point).transpose(1, 0, 2)
    return hess, grad, (own, coupling, _grouped(p, count, point_t @ r)[:, :, 0])


def _second_difference(times):
    """(T-2, T) matrix giving the change of velocity at every inner frame."""
    t = len(times)
    if t < 3:
        return sparse.csr_matrix((0, t))
    before, after = np.diff(times)[:-1].astype(float), np.diff(times)[1:].astype(float)
    mid = (before + after) / 2
    values = np.stack([1 / before, -1 / before - 1 / after, 1 / after], 1) / mid[:, None]
    rows = np.repeat(np.arange(t - 2), 3)
    cols = (np.arange(t - 2)[:, None] + np.arange(3)).ravel()
    return sparse.csr_matrix((values.ravel(), (rows, cols)), shape=(t - 2, t))


def _priors(problem, state, jacobian=True):
    """(residual, jacobian) of smooth motion, focal and depth priors. Without
    jacobian, which takes most of the time, the second value is None."""
    t, k, m = len(problem.times), problem.basis.shape[1], len(state.points)
    width = 6 * t + k + 3 * m
    second = _second_difference(problem.times)
    if jacobian:
        rows = sparse.kron(second, np.eye(3))
        lift = [sparse.kron(sparse.identity(t), np.eye(6)[s]).tocsr() for s in (slice(0, 3), slice(3, 6))]
    turns = Rotation.from_matrix(state.rotations[1:] @ state.rotations[:-1].transpose(0, 2, 1)).as_rotvec()
    speed = turns / np.diff(problem.times)[:, None]
    spans = (problem.times[2:] - problem.times[:-2]) / 2
    res = [(np.diff(speed, axis=0) / spans[:, None]).ravel() / SIGMA_TURN,
           (second @ state.centres).ravel() / (SIGMA_MOVE * problem.scene)]
    jac = []
    if jacobian:
        pad = sparse.csr_matrix((rows.shape[0], width - 6 * t))
        jac = [sparse.hstack([rows @ lift[0] / SIGMA_TURN, pad]),
               sparse.hstack([rows @ lift[1] / (SIGMA_MOVE * problem.scene), pad])]
    bend = _second_difference(np.arange(k))
    # The average focal length is held as firmly as the data is large, or free
    # depths and translation trade it away; the shape of a zoom stays free.
    hold = np.sqrt(problem.use.sum()) / SIGMA_FOCAL
    focal_rows = sparse.vstack([np.full((1, k), hold / k), sparse.identity(k) / SIGMA_FOCAL,
                                bend / SIGMA_ZOOM]).tocsr()
    target = np.concatenate([[hold], np.full(k, 1 / SIGMA_FOCAL)]) * problem.log_focal
    res.append(focal_rows @ state.knots - np.concatenate([target, np.zeros(bend.shape[0])]))
    if jacobian:
        jac.append(sparse.hstack([sparse.csr_matrix((focal_rows.shape[0], 6 * t)), focal_rows,
                                  sparse.csr_matrix((focal_rows.shape[0], 3 * m))]))
    if problem.heading is not None:
        # Short tracks let the orientation creep over a shot; the network's does not.
        off = Rotation.from_matrix(state.rotations @ problem.heading.transpose(0, 2, 1)).as_rotvec()
        seen = np.bincount(problem.frame[problem.use], minlength=t)
        hold = np.sqrt(seen) / SIGMA_HEADING
        res.append((off * hold[:, None]).ravel())
        if jacobian:
            jac.append(sparse.hstack([sparse.diags(np.repeat(hold, 3)) @ lift[0],
                                      sparse.csr_matrix((3 * t, width - 6 * t))]))
    known = np.flatnonzero(np.isfinite(problem.depth))
    away = state.points[known] - problem.anchor[known]
    dist = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
    # Weighted by how often the point is seen: one prior against dozens of
    # observations would let translation and free depths absorb a focal error.
    weight = np.sqrt(np.bincount(problem.point[problem.use], minlength=m)[known]) / SIGMA_DEPTH
    res.append(np.log(dist / problem.depth[known]) * weight)
    if not jacobian:
        return np.concatenate(res), None
    cols = 6 * t + k + 3 * known[:, None] + np.arange(3)
    jac.append(_blocks(np.repeat(np.arange(len(known))[:, None], 3, 1), cols,
                       away / dist[:, None] ** 2 * weight[:, None], (len(known), width)))
    return np.concatenate(res), sparse.vstack(jac).tocsr()


def _cost(problem, state, scale):
    error = np.sum(residuals(problem, state)[problem.use] ** 2, axis=1) / SIGMA_PIXEL ** 2
    prior, _ = _priors(problem, state, jacobian=False)
    cost = scale ** 2 * np.log1p(error / scale ** 2).sum() + prior @ prior
    if problem.log_depth is not None:
        off = _depth_residuals(problem, state)[problem.use] / VIEW_SCALE
        cost += VIEW_SCALE ** 2 * np.log1p(off ** 2).sum()
    return float(cost)


def _solve_step(problem, jacobians, res, prior, columns, damping, count):
    """Damped normal equations over the free columns; point blocks are inverted
    3x3 at a time. prior: (residual, jacobian over all columns); count: points."""
    t, k = len(problem.times), problem.basis.shape[1]
    split = 6 * t + k
    cameras = columns[columns < split]
    free_points = len(columns) > len(cameras)
    hess, grad, points = _normal_equations(problem, jacobians, res, count, free_points)
    prior_res, prior_jac = prior
    extra = (prior_jac.T @ prior_jac).tocsr()    # cameras and points never share a prior
    extra_grad = prior_jac.T @ prior_res
    u = (hess + extra[:split, :split])[cameras][:, cameras]
    u = u + sparse.diags(damping * u.diagonal() + 1e-9)
    g = (grad + extra_grad[:split])[cameras]
    if not free_points:
        return -np.atleast_1d(spsolve(u.tocsc(), g))
    own, coupling, point_grad = points
    rows = split + np.arange(3 * count).reshape(count, 3)
    own = own + np.asarray(extra[np.repeat(rows, 3, axis=1).ravel(), np.tile(rows, 3).ravel()]).reshape(count, 3, 3)
    point_grad = point_grad + extra_grad[rows]
    own = own + damping * own * np.eye(3) + 1e-9 * np.eye(3)
    inverse = np.linalg.inv(own)
    w = coupling[cameras]
    lifted = np.einsum("cmi,mij->cmj", w, inverse, optimize=True).reshape(len(cameras), 3 * count)
    w = w.reshape(len(cameras), 3 * count)
    schur = u.toarray() - lifted @ w.T
    # Cholesky: several times faster than a general solve when cores are busy.
    step_cameras = -linalg.solve(schur, g - lifted @ point_grad.ravel(), assume_a="pos")
    step_points = -np.einsum("mij,mj->mi", inverse, point_grad + (w.T @ step_cameras).reshape(count, 3))
    return np.concatenate([step_cameras, step_points.ravel()])


def _apply(state, step, t, k):
    pose = step[:6 * t].reshape(t, 6)
    turned = Rotation.from_rotvec(pose[:, :3]).as_matrix() @ state.rotations
    return State(turned, state.centres + pose[:, 3:], state.knots + step[6 * t:6 * t + k],
                 state.points + step[6 * t + k:].reshape(-1, 3))


def _free_columns(problem, state, points, centres, focal, first):
    t, k, m = len(problem.times), problem.basis.shape[1], len(state.points)
    free = np.ones(6 * t + k + 3 * m, bool)
    if not centres:
        free[:6 * t].reshape(t, 6)[:, 3:] = False
    if not first:
        free[:6] = False       # gauge: the first camera defines the world
    free[6 * t:6 * t + k] = focal
    free[6 * t + k:] = points
    return np.flatnonzero(free)


def solve(problem, state, points=True, centres=True, focal=True, first=False,
          scales=ROBUST_SCALES, iterations=5):
    """Return the refined state. points/centres/focal/first say what may move."""
    t, k = len(problem.times), problem.basis.shape[1]
    columns = _free_columns(problem, state, points, centres, focal, first)
    full = 6 * t + k + 3 * len(state.points)
    damping = 1e-4
    for scale in scales:
        cost = _cost(problem, state, scale)
        for _ in range(iterations):
            raw = residuals(problem, state)
            weight = problem.use / (1 + np.sum(raw ** 2, axis=1) / (scale * SIGMA_PIXEL) ** 2)
            weight = np.sqrt(weight) / SIGMA_PIXEL
            prior_res, prior_jac = _priors(problem, state)
            step = np.zeros(full)
            seen, jacobians = raw * weight[:, None], _observation_jacobians(problem, state, weight)
            if problem.log_depth is not None:
                seen, jacobians = _with_depth(problem, state, seen, jacobians)
            step[columns] = _solve_step(problem, jacobians, seen, (prior_res, prior_jac), columns, damping,
                                        len(state.points))
            trial = _apply(state, step, t, k)
            trial_cost = _cost(problem, trial, scale)
            if not np.isfinite(trial_cost) or trial_cost >= cost:
                damping *= 10
                continue
            done = cost - trial_cost < 1e-4 * cost
            state, cost, damping = trial, trial_cost, max(damping / 5, 1e-6)
            if done:
                break
    return state


def focal_basis(times, spacing=None, knot_times=None):
    """One constant (spacing None) or piecewise-linear knots every `spacing`."""
    if knot_times is None:
        count = 1 if spacing is None else max(2, int(round((times[-1] - times[0]) / spacing)) + 1)
        knot_times = np.linspace(times[0], times[-1], count) if count > 1 else np.array([times[0]])
    basis = np.stack([np.interp(times, knot_times, row) for row in np.eye(len(knot_times))], 1)
    return basis, knot_times

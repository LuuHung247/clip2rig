import unittest

import numpy as np

from clip2rig.camera import ba


def scene(frames=12, points=50):
    rng = np.random.default_rng(1)
    frame, point = np.nonzero(rng.random((frames, points)) < .7)
    basis, _ = ba.focal_basis(np.arange(frames), 4)
    depth = np.where(rng.random(points) < .8, 6., np.nan)
    problem = ba.Problem(frame, point, rng.normal(0, 100, (len(frame), 2)), rng.random(len(frame)) > .15,
                         np.arange(frames), basis, np.log(900.), np.zeros((points, 3)), depth,
                         heading=np.tile(np.eye(3), (frames, 1, 1)))
    state = ba.State(np.tile(np.eye(3), (frames, 1, 1)), rng.normal(0, .1, (frames, 3)),
                     np.full(basis.shape[1], np.log(900.)), rng.normal(0, 1, (points, 3)) + [0, 0, 6])
    return problem, state


def dense_step(problem, jacobians, res, prior, columns, damping, points):
    """The same damped step from the jacobian written out in full."""
    pose, zoom, point = jacobians
    t, k = len(problem.times), problem.basis.shape[1]
    full = np.zeros((2 * len(problem.frame), 6 * t + k + 3 * points))
    for i, (f, p) in enumerate(zip(problem.frame, problem.point)):
        full[2 * i:2 * i + 2, 6 * f:6 * f + 6] = pose[i]
        full[2 * i:2 * i + 2, 6 * t:6 * t + k] = zoom[i]
        full[2 * i:2 * i + 2, 6 * t + k + 3 * p:6 * t + k + 3 * p + 3] = point[i]
    jac = np.vstack([full, prior[1].toarray()])[:, columns]
    hess = jac.T @ jac
    hess += np.diag(damping * np.diag(hess) + 1e-9)
    return -np.linalg.solve(hess, jac.T @ np.concatenate([res.ravel(), prior[0]]))


class SolveStepTest(unittest.TestCase):
    def test_block_normal_equations_give_the_dense_step_for_every_kind_of_fit(self):
        problem, state = scene()
        raw = ba.residuals(problem, state)
        weight = np.sqrt(problem.use / (1 + np.sum(raw ** 2, axis=1) / 144))
        prior = ba._priors(problem, state)
        for free in ((True, True, True, False), (True, False, True, False),
                     (False, True, False, True), (False, False, False, False)):
            with self.subTest(free=free):
                columns = ba._free_columns(problem, state, *free)
                jacobians = ba._observation_jacobians(problem, state, weight)
                res = raw * weight[:, None]
                found = ba._solve_step(problem, jacobians, res, prior, columns, 1e-3, len(state.points))
                expected = dense_step(problem, jacobians, res, prior, columns, 1e-3, len(state.points))
                np.testing.assert_allclose(found, expected, atol=1e-6 * np.abs(expected).max())

    def test_priors_without_jacobian_give_the_same_residuals(self):
        problem, state = scene()
        np.testing.assert_array_equal(ba._priors(problem, state, jacobian=False)[0], ba._priors(problem, state)[0])


if __name__ == "__main__":
    unittest.main()

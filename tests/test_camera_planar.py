import math
import unittest

import numpy as np

from clip2rig.camera.geometry import planar_to_camera, project, screen_to_pixels
from clip2rig.camera.planar import solve_planar
from clip2rig.camera.tracks import Tracks

INFO = {"width": 1280, "height": 720, "fps": 30.}
BASE_FOV = 40.


def make_tracks(path, noise=.3, movers=0, seed=0):
    """Plane points seen by the camera of geometry.py; movers drift on their own."""
    rng = np.random.default_rng(seed)
    scene = rng.uniform((-4, -2), (4, 2), (500, 2))
    xy = np.full((len(path), len(scene), 2), np.nan, np.float32)
    own = rng.uniform(-.01, .01, 2) + (.012, .004)
    for t, (x, y, scale, roll) in enumerate(path):
        plane = scene.copy()
        plane[:movers] += own * t
        position, rotation, fov = planar_to_camera(x, y, scale, roll, BASE_FOV)
        world = np.column_stack([plane, np.zeros(len(plane))])
        screen = project(world, position, rotation, fov)
        pixels = screen_to_pixels(screen, INFO["width"], INFO["height"]) + rng.normal(0, noise, (len(scene), 2))
        inside = (np.abs(screen[:, 0]) < 16 / 9) & (np.abs(screen[:, 1]) < 1)
        xy[t, inside] = pixels[inside]
    return Tracks(xy, 0)


def moving_path(count=60):
    u = np.linspace(0, 1, count)
    return np.column_stack([1.2 * u, -.3 * u * u, np.exp(.4 * u), math.radians(12) * u])


class PlanarSolverTest(unittest.TestCase):
    def assert_path(self, solution, path, xy=.002, zoom=.003, roll=.002):
        np.testing.assert_allclose(solution.values[:, :2], path[:, :2], atol=xy)
        np.testing.assert_allclose(solution.values[:, 2], path[:, 2], rtol=zoom)
        np.testing.assert_allclose(solution.values[:, 3], path[:, 3], atol=roll)

    def test_pan_zoom_roll_match_geometry_signs(self):
        path = moving_path()
        solution = solve_planar(make_tracks(path), INFO)
        self.assert_path(solution, path)
        np.testing.assert_array_equal(solution.values[0], [0, 0, 1, 0])
        self.assertLess(float(np.median(solution.residual)), 1.)
        self.assertGreater(float(np.median(solution.inliers)), .9)

    def test_frames_without_any_background_point_are_said_to_be_unseen(self):
        tracks = make_tracks(moving_path())
        xy = tracks.xy.copy()
        xy[25:30] = np.nan
        observed = solve_planar(Tracks(xy, 0), INFO).observed
        self.assertEqual(np.flatnonzero(~observed).tolist(), list(range(25, 30)))

    def test_a_jump_no_track_bridges_is_reported(self):
        path = moving_path()
        path[30:, 0] += 1.
        tracks = make_tracks(path)
        first, second = tracks.xy.copy(), tracks.xy.copy()
        first[28:], second[:32] = np.nan, np.nan            # four blurred frames in a whip pan
        solution = solve_planar(Tracks(np.concatenate([first, second], 1), 0), INFO)
        self.assertEqual(len(solution.breaks), 1)
        self.assertTrue(28 <= solution.breaks[0] <= 32)
        self.assertTrue(any("pans too fast" in warning for warning in solution.warnings))

    def test_a_blurred_gap_that_tracks_bridge_is_not_a_break(self):
        path = moving_path()
        tracks = make_tracks(path)
        tracks.xy[28:32] = np.nan
        solution = solve_planar(tracks, INFO)
        self.assertEqual(solution.breaks, [])
        self.assert_path(solution, path, xy=.004)

    def test_static_shot_is_exactly_still(self):
        path = np.tile([0., 0., 1., 0.], (40, 1))
        solution = solve_planar(make_tracks(path, movers=150), INFO)
        np.testing.assert_array_equal(solution.values, path)

    def test_moving_minority_does_not_steer(self):
        path = moving_path()
        solution = solve_planar(make_tracks(path, movers=180), INFO)
        self.assert_path(solution, path, xy=.004, zoom=.005, roll=.004)

    def test_shake_survives_smoothing(self):
        path = np.tile([0., 0., 1., 0.], (60, 1))
        path[1:, :2] = np.random.default_rng(3).normal(0, .008, (59, 2))
        solution = solve_planar(make_tracks(path, noise=.15), INFO)
        np.testing.assert_allclose(solution.values[:, :2], path[:, :2], atol=.001)

    def test_unmeasurable_frames_are_interpolated_and_reported(self):
        path = np.tile([0., 0., 1., 0.], (60, 1))
        path[:, 0] = np.linspace(0, 1, 60)
        tracks = make_tracks(path)
        tracks.xy[30:34] = np.nan
        solution = solve_planar(tracks, INFO)
        np.testing.assert_allclose(solution.values[:, 0], path[:, 0], atol=.003)
        self.assertTrue((solution.inliers[30:34] == 0).all())
        self.assertIn("4/60", solution.warnings[0])

    def test_no_tracks_at_all_stays_still(self):
        solution = solve_planar(Tracks(np.full((5, 3, 2), np.nan, np.float32), 0), INFO)
        np.testing.assert_array_equal(solution.values, np.tile([0, 0, 1, 0], (5, 1)))
        self.assertTrue(solution.warnings)


if __name__ == "__main__":
    unittest.main()

import math
import unittest

import numpy as np

from clip2rig.camera import geometry as g, schema


class GeometryTest(unittest.TestCase):
    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            q = rng.normal(size=4); q /= np.linalg.norm(q)
            np.testing.assert_allclose(g.matrix_from_quat(g.quat_from_matrix(g.matrix_from_quat(q))), g.matrix_from_quat(q), atol=1e-9)

    def test_euler_round_trip_and_signs(self):
        rng = np.random.default_rng(2)
        for angles in rng.uniform(-1.4, 1.4, (100, 3)):
            np.testing.assert_allclose(g.euler_from_matrix(g.matrix_from_euler(*angles)), angles, atol=1e-9)
        forward = np.array([0, 0, -1.])
        self.assertLess((g.matrix_from_euler(.3, 0, 0) @ forward)[0], 0)   # +pan: left
        self.assertGreater((g.matrix_from_euler(0, .3, 0) @ forward)[1], 0)  # +tilt: up

    def test_planar_camera_matches_the_2d_model(self):
        rng = np.random.default_rng(3)
        for x, y, s, roll in zip(*rng.uniform(-1, 1, (2, 50)), rng.uniform(.4, 3, 50), rng.uniform(-2, 2, 50)):
            points = np.c_[rng.uniform(-1, 1, (8, 2)), np.zeros(8)]
            c, k = math.cos(-roll), math.sin(-roll)
            expected = s * (points[:, :2] - [x, y]) @ np.array([[c, -k], [k, c]]).T
            np.testing.assert_allclose(g.project(points, *g.planar_to_camera(x, y, s, roll, 30.)), expected, atol=1e-9)

    def test_from_opencv_reprojects_the_same_pixels(self):
        rng = np.random.default_rng(4)
        fov, width, height, depth = 40., 1920, 1080, 7.
        focal = height / 2 / math.tan(math.radians(fov) / 2)
        extrinsics = []
        for i in range(6):
            r = g.matrix_from_euler(*rng.uniform(-.2, .2, 3)); extrinsics.append(np.c_[r, rng.uniform(-1, 1, 3)])
        extrinsics = np.array(extrinsics)
        first_r, first_t = extrinsics[0][:, :3], extrinsics[0][:, 3]
        cam = np.c_[rng.uniform(-2, 2, (20, 2)), rng.uniform(5, 12, 20)]
        world = (cam - first_t) @ first_r
        positions, quats = g.from_opencv(extrinsics, fov, depth)
        ours = cam @ g.FLIP * (g.distance_for(fov) / depth) + [0, 0, g.distance_for(fov)]
        np.testing.assert_allclose(positions[0], [0, 0, g.distance_for(fov)], atol=1e-9)
        for e, p, q in zip(extrinsics, positions, quats):
            view = world @ e[:, :3].T + e[:, 3]
            pixels = view[:, :2] / view[:, 2:] * focal + [width / 2, height / 2]
            np.testing.assert_allclose(g.screen_to_pixels(g.project(ours, p, q, fov), width, height), pixels, atol=1e-6)


class SchemaTest(unittest.TestCase):
    info = {"width": 1920, "height": 1080, "fps": 24., "frameCount": 4}

    def test_accepts_complete_and_rejects_gaps(self):
        frames = [schema.frame_entry(i, (0, 0, 3.7), (1, 0, 0, 0), 30., (0, 0, 1, 0)) for i in range(2, 4)]
        blank = schema.shot_entry(0, 0, 2, "blank")
        schema.document(self.info, [blank, schema.shot_entry(1, 2, 4, "static", frames)])
        with self.assertRaises(schema.CameraError):
            schema.document(self.info, [blank, schema.shot_entry(1, 2, 4, "static", frames[:1])])
        with self.assertRaises(schema.CameraError):
            schema.document(self.info, [blank])
        with self.assertRaises(schema.CameraError):
            schema.document(self.info, [blank, schema.shot_entry(1, 2, 4, "static", [frames[0], {**frames[1], "fovY": float("nan")}])])


if __name__ == "__main__":
    unittest.main()

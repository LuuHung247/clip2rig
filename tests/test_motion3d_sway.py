import unittest

import numpy as np

from clip2rig.motion3d import fit, maths, pin, scene, skeleton, sway
from tests.test_motion3d import body

FPS = 30


class Calm(unittest.TestCase):
    def test_a_run_towards_the_camera_and_a_quick_turn_back_survive_without_delay(self):
        t = np.arange(90) / FPS
        speed = np.clip((t - 1.5) * 800, -400, 400)     # stopped and gone again at nearly 1 g
        run = 900 + np.cumsum(speed) / FPS
        found = sway.calm(run, 10., np.zeros(90, bool), FPS)
        self.assertLess(np.abs(found - run).max(), 8)
        self.assertLess(abs(int(found.argmin()) - int(run.argmin())), 2)
        np.testing.assert_allclose(sway.calm(run[::-1], 10., np.zeros(90, bool), FPS)[::-1], found)

    def test_an_error_of_single_frames_does_not_move_the_body(self):
        noise = np.random.default_rng(0).normal(size=120) * 10
        found = sway.calm(400 + noise, 10., np.zeros(120, bool), FPS)
        self.assertLess(np.sqrt(np.mean(np.diff(found, 2) ** 2)) * FPS ** 2, sway.PUSH)
        self.assertLess(np.std(found - 400), 5)

    def test_read_frames_stay_as_told(self):
        told, known = 400 + 20 * np.sin(np.arange(40) / 3), np.arange(40) % 4 == 0
        np.testing.assert_array_equal(sway.calm(told, 10., known, FPS)[known], told[known])


    def test_a_cut_is_no_movement(self):
        far = np.r_[np.full(12, 300.), np.full(12, 700.)]
        root, read = np.outer(far, [0., 0, -1]), np.ones(24, bool)
        read[9:15] = False
        views = [{"position": [0., 0, 0]}] * 24
        np.testing.assert_allclose(fit._calmed(root, read, views, FPS, [(0, 12), (12, 24)]), root, atol=1e-6)


class Held(unittest.TestCase):
    def test_a_foot_read_to_and_fro_along_the_ray_does_not_shake_the_body(self):
        person, frames = body((0, 92, -500), 60), 60
        knee = skeleton.NAMES.index("LeftUpLeg")
        shake = np.random.default_rng(1).normal(size=frames) * 4
        person["turns"][:, knee] = maths.about("x", shake)
        held = np.zeros(frames, bool)
        held[10:50] = True
        still = {(side, joint): held if side == "Left" else np.zeros(frames, bool)
                 for side in pin.SIDES for joint in pin.POINTS}
        done = pin.solve(person, still, np.array([0., 92, 0]), FPS, 50)
        self.assertLess(np.sqrt(np.mean(np.diff(done["root"][:, 2], 2) ** 2)) * FPS ** 2, 2 * sway.PUSH)
        self.assertLess(np.ptp(scene.positions(done)[10:50, skeleton.NAMES.index("LeftFoot"), 2]), 2.5)


if __name__ == "__main__":
    unittest.main()

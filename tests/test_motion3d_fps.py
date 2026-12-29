"""The same film at another rate or picture size gives the same result."""

import unittest

import numpy as np

from clip2rig.motion3d import film, maths, scene
from tests import motion3d_fake as fake


class Rates(unittest.TestCase):
    def depth(self, fps):
        """Depth of a person who steps back and returns, at second s."""
        seconds = np.arange(0, 2, 1 / fps)
        away = 4 + np.where(np.abs(seconds - 1) < .2, 1., 0)
        raw = fake.raw(np.c_[np.zeros_like(away), away], fps)
        body = scene.person({**raw, "read": np.ones(len(away), bool), "fps": fps}, fake.NAMES)
        return np.interp([.7, .85, 1., 1.15, 1.3], seconds, -body["root"][:, 2])

    def test_depth_is_smoothed_over_the_same_time(self):
        np.testing.assert_allclose(self.depth(60), self.depth(30), atol=4)

    def test_at_30_frames_nothing_changed(self):
        turns = maths.about("z", np.random.default_rng(0).uniform(-20, 20, 30))
        # one frame of spread over two on each side, as before the times were in seconds
        by_hand = []
        for t in range(30):
            near = turns[max(0, t - 2):t + 3]
            steps = np.arange(max(0, t - 2), max(0, t - 2) + len(near)) - t
            weight = np.exp(-.5 * steps ** 2 - .5 * (maths.turn(near, turns[t]) / 25.) ** 2)
            by_hand.append((weight[:, None, None] * near).sum(0))
        np.testing.assert_allclose(maths.smooth_rotations(turns, 30), maths.nearest(np.array(by_hand)))

    def picture(self, step, frames=20, scale=1.):
        t = np.arange(float(frames))[:, None, None]
        moving = np.random.default_rng(0).uniform(0, 500, (1, 30, 2)) * scale + t * [step, 0]
        caption = np.broadcast_to(np.full((1, 10, 2), 40.), (frames, 10, 2))
        return np.concatenate([moving, caption], 1)

    def test_lettering_is_found_at_another_rate_and_size(self):
        for step, fps, height in ((4, 30, 1080), (2, 60, 1080), (8, 30, 2160), (2.7, 30, 720)):
            self.assertEqual(film.without_lettering(self.picture(step), fps, height).shape[1], 30, (step, fps, height))

    def test_a_short_shot_is_measured_over_the_same_time(self):
        def off(frames):
            picture = self.picture(2, frames)[:, :30]
            still = np.tile(np.eye(3), (frames, 1, 1))
            return film.residual(picture, still, np.full(frames, 40.), 1920, 1080, 30, range(frames))
        self.assertAlmostEqual(off(60), 30)
        self.assertAlmostEqual(off(20), 30)


if __name__ == "__main__":
    unittest.main()

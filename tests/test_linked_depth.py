"""A 3D shot linked into the shared world: its figures are as far as its scaled cameras."""

import unittest

import numpy as np

from clip2rig.camera import geometry
from tests.test_linked_flat_shot import STILL, TURN_Y, by_hand, in_world, link


class LinkedDepth(unittest.TestCase):
    def check(self, doc, hips, neck):
        got = in_world(doc)
        np.testing.assert_allclose(got[0], hips, atol=1e-5)
        np.testing.assert_allclose(got[1], neck, atol=1e-5)

    def test_a_3d_shot_s_figures_are_as_far_as_its_scaled_cameras(self):
        # The camera at (100, 0, 10); in its own shot the person is one unit ahead, in the world ten.
        self.check(by_hand("full3d", link(10., STILL, [100, 0, 0])), [100, 0, 0], [105, 2.5, 0])
        # Scaled by 10 and turned: the camera at (110, 0, 0) looking towards -x.
        self.check(by_hand("full3d", link(10., TURN_Y, [100, 0, 0])), [100, 0, 0], [100, 2.5, -5])

    def test_from_any_viewpoint_the_linked_figure_is_the_shot_s_figure_moved_by_the_link(self):
        world = link(18.7, geometry.quat_from_matrix(geometry.matrix_from_euler(.4, -.3, .1)).tolist(), [3, -2, 7])
        turn = geometry.matrix_from_quat(world["rotation"])
        for own, linked in zip(in_world(by_hand("full3d", None)), in_world(by_hand("full3d", world))):
            np.testing.assert_allclose(linked, 18.7 * turn @ own + world["position"], atol=1e-4)


if __name__ == "__main__":
    unittest.main()

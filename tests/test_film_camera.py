"""The film and the quality check see the camera the exporters write."""

import unittest

import numpy as np

from clip2rig.camera.export import common as camera_common
from tests.test_held_camera import after_a_cut, second_shot
from tools import rig_qa_world, scene_film_world


class SameCamera(unittest.TestCase):
    def test_frames_without_a_measurement_show_what_the_exporters_write(self):
        for invalid in (range(8), range(10, 14), range(second_shot())):
            doc = after_a_cut(invalid)
            expected = [k.position for k in camera_common.camera_keys(doc["camera"])]
            film = scene_film_world.Scene(doc)
            positions, _r, _f, known = rig_qa_world.camera_arrays(doc["camera"], doc["frameCount"])
            np.testing.assert_allclose(film.position, expected)
            np.testing.assert_allclose(positions, expected)
            self.assertEqual(int((~known).sum()), len(invalid))
            self.assertEqual(int((~film.valid).sum()), len(invalid))

    def test_figures_of_a_shot_seen_by_another_camera_stay_in_front_of_it(self):
        doc = after_a_cut(range(second_shot()))
        film = scene_film_world.Scene(doc)
        for person in film.people:
            for t in range(doc["frameCount"]):
                local = (person.world[t] - film.position[t]) @ film.rotation[t]
                self.assertTrue(np.isfinite(local).all() and (local[:, 2] < 0).all(), t)


if __name__ == "__main__":
    unittest.main()

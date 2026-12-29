import unittest

import cv2
import numpy as np

from clip2rig.camera.joins import Anchors, Link
from clip2rig.camera.planar import solve_planar
from clip2rig.camera.tracks import Tracks

INFO = {"width": 960, "height": 540, "fps": 30.}
SIZE = (960, 540)


def scenery(seed, width=2000, height=540):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (height // 20, width // 20)).astype(np.uint8)
    image = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(600):
        x, y = int(rng.integers(width)), int(rng.integers(height))
        cv2.rectangle(image, (x, y), (x + 24, y + 16), int(rng.integers(0, 256)), -1)
    return image


def links_of(frames):
    anchors = Anchors(SIZE, SIZE)
    mask = np.full(SIZE[::-1], 255, np.uint8)
    for row, frame in enumerate(frames):
        anchors.offer(row, frame, mask)
    anchors.close()
    return anchors.links


class AnchorTest(unittest.TestCase):
    def test_sharp_frames_are_linked_across_a_blurred_jump(self):
        world = scenery(1)
        blurred = cv2.blur(world[:, 200:1160], (101, 1))
        frames = [world[:, :960]] * 8 + [blurred] * 8 + [world[:, 500:1460]] * 8
        link = links_of(frames)[-1]
        np.testing.assert_allclose(link.matrix[:2, 2], [-500, 0], atol=1.)
        self.assertLess(link.a, 8)
        self.assertGreaterEqual(link.b, 16)

    def test_unrelated_pictures_are_not_linked(self):
        frames = [scenery(1)[:, :960]] * 8 + [scenery(2)[:, :960]] * 8
        self.assertEqual(links_of(frames), [])


def split_tracks(shift, linked):
    """A scene seen still, then `shift` pixels to the right, with no point in common."""
    rng = np.random.default_rng(0)
    xy = np.full((40, 200, 2), np.nan, np.float32)
    xy[:20, :100] = rng.uniform((20, 20), (940, 520), (100, 2))
    xy[20:, 100:] = rng.uniform((20, 20), (940, 520), (100, 2))
    matrix = np.array([[1, 0, -shift], [0, 1, 0], [0, 0, 1.]])
    return Tracks(xy, 0, [Link(15, 20, matrix, .8, (19, 20))] if linked else [])


class RejoinTest(unittest.TestCase):
    def test_a_link_places_the_far_side_and_says_it_is_approximate(self):
        solution = solve_planar(split_tracks(300, True), INFO)
        np.testing.assert_allclose(solution.values[20:, 0], 300 / 270, atol=.01)
        np.testing.assert_allclose(solution.values[:20, 0], 0, atol=.01)
        self.assertEqual((solution.joined, solution.breaks), ([20], []))
        self.assertIn("approximate", solution.warnings[-1])

    def test_without_a_link_the_gap_stays_a_reported_break(self):
        solution = solve_planar(split_tracks(300, False), INFO)
        self.assertEqual((solution.joined, solution.breaks), ([], [20]))

    def test_a_link_that_says_nothing_moved_keeps_the_shot_static(self):
        solution = solve_planar(split_tracks(0, True), INFO)
        self.assertEqual(solution.joined, [])
        self.assertTrue((solution.values == [0, 0, 1, 0]).all())


if __name__ == "__main__":
    unittest.main()

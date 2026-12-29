"""The picture of a video with black bars, and what is given that rectangle."""

import unittest

import numpy as np

from clip2rig import picture
from clip2rig.tracking.detectors import scored_boxes


def frame(seed, level=1.):
    image = np.zeros((200, 320), np.uint8)
    noise = np.random.default_rng(seed).integers(30, 200, (148, 320))
    image[26:174] = (noise * level).astype(np.uint8)
    return image


class Area(unittest.TestCase):
    def test_black_bars_are_left_out(self):
        self.assertEqual(picture.area_of([frame(k) for k in range(12)]), (0, 26, 320, 174))

    def test_bars_at_the_sides_too(self):
        turned = [frame(k).T for k in range(12)]
        self.assertEqual(picture.area_of(turned), (26, 0, 174, 320))

    def test_dark_scenes_do_not_shrink_it(self):
        frames = [frame(k, .08) for k in range(9)] + [frame(k) for k in range(3)]
        self.assertEqual(picture.area_of(frames), (0, 26, 320, 174))

    def test_a_subtitle_and_a_channel_mark_in_the_bars_do_not_widen_it(self):
        frames = [frame(k) for k in range(12)]
        for image in frames:
            image[182:192, 100:220:3] = 255         # lettering
            image[4:18, 150:175] = 180              # a mark
        self.assertEqual(picture.area_of(frames), (0, 26, 320, 174))

    def test_a_dim_picture_without_an_edge_has_no_bar(self):
        fade = np.tile(np.linspace(0, 90, 200).astype(np.uint8)[:, None], (1, 320))
        self.assertEqual(picture.area_of([fade] * 8), (0, 0, 320, 200))

    def test_a_lit_middle_with_dim_sides_is_all_picture(self):
        frames = []
        for k in range(12):
            image = np.random.default_rng(k).integers(2, 20, (200, 320)).astype(np.uint8)
            image[:, 32:224] = np.random.default_rng(k + 50).integers(60, 200, (200, 192))
            frames.append(image)
        self.assertEqual(picture.area_of(frames), (0, 0, 320, 200))

    def test_a_short_full_frame_section_widens_a_letterboxed_film(self):
        full = [np.random.default_rng(k).integers(30, 200, (200, 320)).astype(np.uint8) for k in range(3)]
        frames = [frame(k) for k in range(57)] + full
        self.assertEqual(picture.area_of(frames), (0, 0, 320, 200))

    def test_night_is_picture(self):
        night = [np.random.default_rng(k).integers(0, 18, (200, 320)).astype(np.uint8) for k in range(10)]
        for image in night[:3]:
            image[60:140, 80:240] = 150
        self.assertEqual(picture.area_of(night), (0, 0, 320, 200))

    def test_a_vignette_is_picture(self):
        y, x = np.mgrid[-1:1:200j, -1:1:320j]
        fall = np.clip(1.2 - np.hypot(x, y), 0, 1)
        frames = [(np.random.default_rng(k).integers(60, 220, (200, 320)) * fall).astype(np.uint8) for k in range(8)]
        self.assertEqual(picture.area_of(frames), (0, 0, 320, 200))

    def test_compression_noise_leaves_a_bar_a_bar(self):
        frames = [frame(k) for k in range(12)]
        for k, image in enumerate(frames):
            noise = np.random.default_rng(k + 9).integers(0, 5, (200, 320)).astype(np.uint8)
            image[:26], image[174:] = noise[:26], noise[174:]
        self.assertEqual(picture.area_of(frames), (0, 26, 320, 174))

    def test_no_bar_no_change(self):
        full = [np.random.default_rng(k).integers(30, 200, (200, 320)).astype(np.uint8) for k in range(8)]
        self.assertEqual(picture.area_of(full), (0, 0, 320, 200))


class Detector(unittest.TestCase):
    def test_it_sees_the_picture_alone_and_answers_in_the_frame(self):
        seen = []

        def detector(image):
            seen.append(image.shape[:2])
            return np.array([[10., 0., 60., 100.]])

        boxes, _scores = scored_boxes(detector, np.zeros((200, 320, 3), np.uint8), area=(0, 26, 320, 174))
        self.assertEqual(seen, [(148, 320)])
        np.testing.assert_array_equal(boxes, [[10., 26., 60., 126.]])


if __name__ == "__main__":
    unittest.main()

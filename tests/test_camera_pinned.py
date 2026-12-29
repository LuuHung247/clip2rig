"""Captions that stay for part of a shot must not pass for background."""

import unittest
from unittest import mock

import cv2
import numpy as np

from clip2rig.camera import pinned

SIZE = (960, 540)


def scenery(seed=3):
    rng = np.random.default_rng(seed)
    image = np.full((700, 1200), 120, np.uint8)
    for _ in range(500):
        centre = int(rng.integers(1200)), int(rng.integers(700))
        cv2.circle(image, centre, int(rng.integers(5, 20)), int(rng.integers(0, 256)), -1)
    return image


def view(world, x):
    return world[80:620, x:x + SIZE[0]].copy()


def captioned(frame):
    cv2.rectangle(frame, (30, 440), (420, 500), 20, -1)
    cv2.putText(frame, "AUGUST 24  HUNAN", (40, 482), cv2.FONT_HERSHEY_DUPLEX, 1.1, 250, 2)
    return frame


def walls(seed=5):
    """Flat grey walls, soft stains, a few long edges: what parkour arenas and
    gyms look like, and where a matcher likes to say that nothing moved."""
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.normal(120, 14, (700, 1600)).astype(np.float32), (0, 0), 6)
    for y in (150, 330, 560):
        image[y:y + 12] = 70
    for x in (200, 700, 1250):
        image[:, x:x + 10] = 170
    for x, y in rng.integers(0, (1600, 700), (220, 2)):
        cv2.circle(image, (int(x), int(y)), 3, 150, -1)         # chalk marks and scuffs
    image += rng.normal(0, 1.5, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def two_lines(frame):
    for row, text in ((450, "2024 TIANMEN MOUNTAIN LADDER PARKOUR FINAL DAY"),
                      (492, "MORE THAN SEVENTY RUNNERS ON NINE HUNDRED STEPS")):
        cv2.putText(frame, text, (40, row), cv2.FONT_HERSHEY_DUPLEX, 1.0, 250, 2)
    cv2.putText(frame, "NEWS TV", (30, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.2, 30, 3)
    return frame


class PinnedTests(unittest.TestCase):
    def test_wide_captions_and_a_logo_over_a_fast_pan_on_flat_walls(self):
        world = walls()
        pairs = [(two_lines(view(world, x)), two_lines(view(world, x + 90))) for x in (0, 130, 270, 420)]
        mask = pinned.pinned_mask(pairs, SIZE[::-1])
        self.assertGreater(mask[430:500, 45:700].mean(), .6)
        self.assertLess(mask[80:400].mean(), .01)


    def test_a_caption_over_a_pan_is_found_and_the_scenery_is_left(self):
        world = scenery()
        pairs = [(captioned(view(world, x)), captioned(view(world, x + 40))) for x in (0, 60, 120)]
        mask = pinned.pinned_mask(pairs, SIZE[::-1])
        self.assertGreater(mask[455:490, 45:340].mean(), .8)
        self.assertLess(mask[:380].mean(), .01)

    def test_a_line_of_text_is_covered_whole_with_its_gaps(self):
        # a letter left out keeps sharp corners that never move: on a flat wall
        # they are all the background there is
        def spaced(frame):
            for x in (40, 130, 220, 310):
                cv2.putText(frame, "RUN", (x, 482), cv2.FONT_HERSHEY_DUPLEX, 1.1, 250, 2)
            return frame
        world = walls()
        pairs = [(spaced(view(world, x)), spaced(view(world, x + 90))) for x in (0, 130, 270, 420)]
        mask = pinned.pinned_mask(pairs, SIZE[::-1])
        self.assertGreater(mask[462:482, 42:370].mean(), .99)
        self.assertLess(mask[80:400].mean(), .01)

    def test_half_a_caption_is_completed_by_pairs_that_only_held_still(self):
        world = scenery()
        def half(frame):
            left = captioned(frame.copy())
            frame[430:510, :230] = left[430:510, :230]
            return frame
        moving = [(half(view(world, x)), half(view(world, x + 40))) for x in (0, 60)]
        whole = [(captioned(view(world, 120)), captioned(view(world, 160)))]
        resting = [(captioned(view(world, 200)), captioned(view(world, 200)))] * 2
        mask = pinned.pinned_mask(moving + whole + resting, SIZE[::-1])
        self.assertGreater(mask[455:490, 45:340].mean(), .8)
        self.assertLess(mask[:380].mean(), .01)

    def test_a_caption_is_masked_for_the_time_it_shows(self):
        world = scenery()
        shown = {*range(40, 90), *range(190, 240)}

        def read(_video, _info, ranges, _size):
            for index, _end in ranges:
                frame = view(world, index * 4 // 5)
                yield index, cv2.cvtColor(captioned(frame) if index in shown else frame, cv2.COLOR_GRAY2BGR)

        info = {"width": 960, "height": 540, "fps": 24.}
        with mock.patch.object(pinned, "read_frames", read):
            found = pinned.find_pinned("clip.mp4", info, 0, 280)
        self.assertEqual(len(found), 2)                         # two captions at one place
        for (first, stop, _box), (begin, end) in zip(found, ((40, 90), (190, 240))):
            self.assertTrue(begin - 40 <= first <= begin and end <= stop <= end + 40, (first, stop))

    def test_a_pan_without_graphics_has_nothing_pinned(self):
        world = scenery()
        pairs = [(view(world, x), view(world, x + 40)) for x in (0, 60, 120)]
        self.assertIsNone(pinned.pinned_mask(pairs, SIZE[::-1]))

    def test_the_background_of_a_locked_camera_is_not_graphics(self):
        world, actor = scenery(), scenery(9)[100:420, 100:420]
        pairs = []
        for x in (0, 60, 120):
            first, second = view(world, 0), view(world, 0)
            first[100:420, x + 100:x + 420], second[100:420, x + 140:x + 460] = actor, actor
            pairs.append((first, second))
        self.assertIsNone(pinned.pinned_mask(pairs, SIZE[::-1]))

    def test_one_chance_pair_is_not_enough(self):
        world = scenery()
        pair = (captioned(view(world, 0)), captioned(view(world, 40)))
        self.assertIsNone(pinned.pinned_mask([pair], SIZE[::-1]))


if __name__ == "__main__":
    unittest.main()

"""The film's skeleton can be seen on any picture, and hides nothing."""

import unittest

import numpy as np

from tools import scene_film_view as view

SKIN = (75, 105, 150)          # BGR
ORANGE = (90, 170, 255)


class Person:
    """neck, a left arm, a right arm and a head; the right wrist is under the head circle."""
    parents = [-1, 0, 0, 0]
    side = [None, "L", "R", None]
    head, neck, top = 3, 0, None

    def __init__(self, guessed=()):
        self.guessed = np.zeros((1, 4), bool)
        self.guessed[0, list(guessed)] = True


POINTS = np.array([[200., 200.], [60., 200.], [340., 200.], [200., 120.]])


def draw(background, person=None, points=POINTS, head=40, thickness=4, colour=ORANGE):
    image = np.full((400, 400, 3), background, np.uint8)
    view.figure(image, person or Person(), points, colour, thickness, head, 0)
    return image


def luminance(pixels):
    c = pixels.astype(float) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return c @ [.0722, .7152, .2126]


def contrast(a, b):
    a, b = luminance(a) + .05, luminance(b) + .05
    return np.maximum(a, b) / np.minimum(a, b)


class Readable(unittest.TestCase):
    def test_every_bone_stands_out_from_any_background(self):
        for background in ((0, 0, 0), (255, 255, 255), (119, 119, 119), SKIN, ORANGE):
            image = draw(background)
            for x in (110, 290):                      # the middle of each arm
                stroke = image[190:211, x]
                best = contrast(stroke, np.array(background, np.uint8)).max()
                self.assertGreater(best, 3, (background, x))

    def test_left_and_right_differ_by_tone(self):
        image = draw(SKIN)
        left, right = image[200, 110], image[200, 290]
        self.assertGreater(contrast(left, right), 3, (left, right))

    def test_the_head_is_a_ring_with_a_centre_mark_and_covers_nothing(self):
        image = draw(SKIN)
        self.assertTrue((image[120, 218] == SKIN).all())          # inside the ring
        self.assertFalse((image[120, 200] == SKIN).all())         # its centre
        self.assertFalse((image[120, 240] == SKIN).all())         # the ring
        under = np.array([[200., 200.], [60., 200.], [225., 120.], [200., 120.]])
        covered = draw(SKIN, points=under)
        self.assertGreater(contrast(covered[120, 214:237], np.array(SKIN, np.uint8)).max(), 3)

    def test_a_guess_is_broken_and_its_gaps_show_the_picture(self):
        solid, dashed = draw(SKIN), draw(SKIN, Person(guessed=(1,)))
        gaps = lambda image: (image[200, 75:160] == SKIN).all(1).sum()
        self.assertEqual(gaps(solid), 0)
        self.assertGreater(gaps(dashed), 10)


if __name__ == "__main__":
    unittest.main()

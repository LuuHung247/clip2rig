"""A guess is told from a reading at a glance, and its place is read as easily."""

from pathlib import Path
import re
import unittest

import cv2
import numpy as np

from clip2rig import agent_queue
from tools import scene_film_look as look
from tools import scene_film_view as view
from tools.scene_film_draw import LEGEND, SAMPLE_Y, _samples, BACKGROUND
from tests.test_film_readable import ORANGE, Person, draw

GREY = (119, 119, 119)


def runs(flags):
    """Lengths of the runs of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, int), [0]])))
    return [int(b - a) for a, b in zip(edges[::2], edges[1::2])]


def arm(length, thickness, guessed=True):
    """The left arm, `length` pixels from the neck: (the picture, its neck)."""
    points = np.array([[350., 200.], [350. - length, 200.], [390., 200.], [350., 60.]])
    return draw(GREY, Person(guessed=(1,) if guessed else ()), points, head=20, thickness=thickness), points


def painted(row, colour):
    return (np.abs(row.astype(int) - colour) <= 40).all(1)


class Limbs(unittest.TestCase):
    def test_a_guess_is_long_dashes_of_the_persons_own_shade(self):
        for thickness, length in ((10, 120), (10, 280), (4, 70), (2, 60)):
            image, points = arm(length, thickness)
            row = image[200, int(points[1][0]):351]
            dashes = runs(painted(row, view.shade(ORANGE, "L")))
            self.assertGreaterEqual(len(dashes), 3, (thickness, length))
            gaps = runs((row == GREY).all(1))
            self.assertGreaterEqual(len(gaps), 2, (thickness, length))
            self.assertLess(max(gaps), np.median(dashes), (thickness, length, dashes, gaps))
            self.assertGreater(sum(dashes), .45 * len(row), (thickness, length))

    def test_a_limb_too_short_for_three_dashes_is_a_hollow_line(self):
        for thickness, length in ((10, 40), (10, 18), (4, 20)):
            image, points = arm(length, thickness)
            middle = int(350 - length / 2)
            across = image[200 - thickness:201 + thickness, middle]
            self.assertEqual(len(runs(painted(across, view.shade(ORANGE, "L")))), 2, (thickness, length))

    def test_a_hollow_line_still_shows_its_hole_four_times_smaller(self):
        image, points = arm(40, 10)
        small = cv2.resize(image, (100, 100), interpolation=cv2.INTER_AREA)
        across = small[46:55, 82].astype(int)                   # over the middle of the arm
        light = across.sum(1) > 420
        self.assertEqual(len(runs(light)), 2, across.tolist())

    def test_a_reading_stays_one_full_line(self):
        image, points = arm(200, 10, guessed=False)
        self.assertEqual(len(runs(painted(image[200, 160:341], view.shade(ORANGE, "L")))), 1)

    def test_the_joint_of_a_guess_is_a_ring_and_of_a_reading_a_dot(self):
        for guessed in (True, False):
            image, points = arm(200, 10, guessed)
            centre, side = image[200, 150], image[200 - (6 if guessed else 4), 150]
            np.testing.assert_allclose(side, view.shade(ORANGE, "L"), atol=20)
            self.assertEqual(bool((np.abs(centre.astype(int) - look.RIMS[0]) <= 20).all()), guessed)

    def test_a_guessed_head_is_a_ring_of_the_same_dashes_in_full_colour(self):
        image = draw(GREY, Person(guessed=(3,)), head=40, thickness=6)
        turn = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        ring = image[np.round(120 + 40 * np.sin(turn)).astype(int), np.round(200 + 40 * np.cos(turn)).astype(int)]
        own = painted(ring, ORANGE)
        self.assertGreater(own.mean(), .55)
        self.assertGreaterEqual(len(runs(own)), 3)

    def test_the_dashes_lie_between_the_ends_and_never_vanish(self):
        for length in range(0, 400, 7):
            for width in (2, 4, 10, 30):
                pieces = look.spans(float(length), width, margin=look.margin(width))
                if pieces is not None:
                    self.assertGreaterEqual(len(pieces), 3)
                    self.assertTrue(all(0 <= a < b <= length for a, b in pieces))


class Legend(unittest.TestCase):
    def test_the_key_shows_the_look_it_names(self):
        panel = np.full((540, 960, 3), BACKGROUND, np.uint8)
        _samples(panel)
        x, _word, side, guessed = LEGEND[-1]
        self.assertTrue(guessed)
        row = panel[SAMPLE_Y, x - 2:x + 110]
        self.assertGreaterEqual(len(runs(painted(row, view.shade((150, 150, 150), side)))), 3)


class Sheets(unittest.TestCase):
    def test_the_claim_pictures_dash_a_guessed_bone(self):
        joints = {"neck": {"x": 20, "y": 50, "status": "tracked"}, "nose": {"x": 220, "y": 50, "status": "tracked"}}
        for guessed in ((), ("nose",)):
            picture = np.zeros((100, 260, 3), np.uint8)
            agent_queue.draw_boxes(joints=joints, bones=[("neck", "nose")], guessed=guessed)(picture, (0, 0, 1))
            self.assertEqual(len(runs(picture[50, 20:221].any(1))) >= 3, bool(guessed), guessed)


class Web(unittest.TestCase):
    def test_the_web_preview_draws_by_the_same_numbers(self):
        text = (Path(__file__).resolve().parents[1] / "ui/src/features/studio/look.ts").read_text()
        said = {name: float(value) for name, value in re.findall(r"const ([A-Z_]+) = ([\d.]+)", text)}
        for name in ("DASH", "GAP", "LEAST_GAP", "SHORTEST", "DASHES", "SPILL", "LEAST_DASH", "WIDER", "HOLE", "OUTLINE"):
            self.assertEqual(said[name], getattr(look, name), name)


if __name__ == "__main__":
    unittest.main()

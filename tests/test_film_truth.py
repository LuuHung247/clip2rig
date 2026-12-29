"""The film says what the data says: a 2D camera's own values, sides told apart
by tone, and no figure where there is no rig."""

import math
import unittest

import cv2
import numpy as np

from clip2rig.camera import geometry, schema as camera_schema
from tests.test_film_readable import contrast
from tests.test_scene_film import document, picture
from tools import scene_film_view as view
from tools.scene_film_draw import COLOURS, HELD, MIN_FONT, NO_RIG, Film, font
from tools.scene_film_world import Scene

SKIN = (75, 105, 150)          # BGR


def flat_document(x=.05, y=.02, scale=1.1):
    """One person before a 2D camera that travels right and up and zooms in."""
    doc = document(people=1)
    width, height, count = doc["width"], doc["height"], doc["frameCount"]
    info = {"width": width, "height": height, "fps": doc["fps"], "frameCount": count}
    frames = [camera_schema.frame_entry(t, *geometry.planar_to_camera(x * t, y * t, scale, 0., 40.),
                                        planar=(x * t, y * t, scale, 0.)) for t in range(count)]
    camera = camera_schema.document(info, [camera_schema.shot_entry(0, 0, count, "planar", frames,
                                                                  confidence="high")])
    return {**doc, "camera": camera, "cuts": []}


def texts_at(film, t):
    film.compose(t, picture(film.scene.doc))
    return [text for _xy, text, _size, _bold in film.texts]


class FlatCamera(unittest.TestCase):
    def test_a_2d_camera_shows_how_far_it_travelled_and_how_it_zoomed(self):
        doc = flat_document()
        film = Film(Scene(doc))
        texts = texts_at(film, 10)
        aspect = doc["width"] / doc["height"]
        self.assertIn(f"{100 * .5 * 1.1 / (2 * aspect):+.0f}%", texts)
        self.assertIn(f"{100 * .2 * 1.1 / 2:+.0f}%", texts)
        self.assertIn("×1.00", texts)
        self.assertFalse(any("Pan" in t or "Tilt" in t or "Focal length" in t for t in texts), texts)

    def test_the_name_of_a_graph_ends_before_the_graph(self):
        film = Film(Scene(flat_document()))
        film.compose(10, picture(film.scene.doc))
        for (x, _y), text, size, bold in film.texts:
            if x == 1300 and size == MIN_FONT:
                self.assertLess(x + font(size, bold).getlength(text), 1280 + 190 - 8, text)

    def test_zoom_is_told_against_the_first_frame_of_the_shot(self):
        doc = flat_document()
        frames = doc["camera"]["shots"][0]["frames"]
        frames[10]["planar"]["scale"] = 2.2
        values = Scene(doc).flat_values(doc["camera"]["shots"][0])
        self.assertAlmostEqual(values[10, 2], 2.)

    def test_roll_is_told_against_the_first_frame_of_the_shot(self):
        doc = flat_document()
        shot = doc["camera"]["shots"][0]
        for k, frame in enumerate(shot["frames"]):
            roll = math.radians(1 + .2 * k)
            frame["planar"]["roll"] = roll
            frame["rotation"] = [math.cos(roll / 2), 0., 0., math.sin(roll / 2)]
        values = Scene(doc).flat_values(shot)
        self.assertAlmostEqual(values[0, 3], 0.)
        self.assertAlmostEqual(values[10, 3], 2.)

    def test_a_3d_camera_keeps_degrees(self):
        film = Film(Scene(document()))
        texts = texts_at(film, 14)
        self.assertIn("Pan", texts)
        self.assertTrue(any(t.endswith("°") for t in texts))


# Linear RGB as seen: Machado, Oliveira and Fernandes 2009, severity 1.
EYES = {"normal": np.eye(3),
        "protan": np.array([[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]]),
        "deutan": np.array([[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]]),
        "tritan": np.array([[1.255528, -.076749, -.178779], [-.078411, .930809, .147602], [.004733, .691367, .303900]])}


def lightness(pixel, matrix):
    """CIE L* of a BGR pixel as that eye sees it."""
    rgb = pixel[::-1] / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    y = float(np.clip(matrix @ linear, 0, 1) @ [.2126, .7152, .0722])
    return 116 * np.cbrt(y) - 16 if y > (6 / 29) ** 3 else y * (29 / 3) ** 3


def seen_small(colour, background):
    """A left and a right arm drawn as on the film's footage, then shown a third the size.
    background: a grey level, or None for stripes."""
    from tests.test_film_readable import POINTS, Person
    image = np.full((402, 450, 3), 0 if background is None else background, np.uint8)
    if background is None:
        for x in range(0, 450, 24):
            image[:, x:x + 12] = (60, 90, 200)
            image[:, x + 12:x + 24] = (225, 235, 245)
    view.figure(image, Person(), POINTS + [25, 0], colour, 10, 40, 0)
    return cv2.resize(image, (150, 134), interpolation=cv2.INTER_AREA).astype(float)


class Sides(unittest.TestCase):
    def test_the_sides_of_every_colour_stay_apart_in_a_small_picture(self):
        """640 px wide, as colour normal and colour blind eyes see the lightness."""
        for background in (30, 225, None):
            for colour in COLOURS:
                small = seen_small(colour, background)
                for name, matrix in EYES.items():
                    left, right = (lightness(small[y, x], matrix) for x, y in ((37, 67), (113, 67)))
                    self.assertGreater(left - right, 35, (colour, background, name))

    def test_people_stay_apart_on_both_sides(self):
        for side in "LR":
            shades = [np.array(view.shade(c, side)) for c in COLOURS[:5]]
            for i, a in enumerate(shades):
                for b in shades[i + 1:]:
                    self.assertGreater(np.abs(a - b).max(), 25)

    def test_each_limb_is_drawn_in_the_shade_of_its_side(self):
        from tests.test_film_readable import POINTS, Person, draw
        image = draw(SKIN)
        for x, side in ((110, "L"), (290, "R")):
            np.testing.assert_allclose(image[200, x], view.shade(COLOURS[0], side), atol=8)


class Gaps(unittest.TestCase):
    """What the film shows of a person in a frame without a rig is what the exports hold."""

    def film_of(self, *absent, people=2, cuts=None):
        doc = document(people=people)
        for t in absent:
            doc["characters"][people - 1]["present"][t] = False
        if cuts is not None:
            doc = {**doc, "cuts": cuts, "camera": None}
        return Film(Scene(doc))

    def notes(self, film, t):
        return [text for text in texts_at(film, t) if text in (NO_RIG, HELD)]

    def footage(self, film, t):
        return film.compose(t, picture(film.scene.doc))[:1000, :1280]

    def test_a_short_gap_is_the_held_pose_dashed_and_called_held(self):
        film = self.film_of(14)
        person = film.scene.people[1]
        self.assertTrue(person.shown[14] and person.guessed[14].all())
        self.assertEqual(self.notes(film, 14), [HELD])
        alone = self.film_of(people=1)
        self.assertTrue((self.footage(film, 14) != self.footage(alone, 14)).any())
        self.assertEqual(self.notes(film, 15), [])

    def test_a_long_gap_draws_nothing_and_says_there_is_no_rig(self):
        film = self.film_of(*range(8, 24))              # in the shot of frames 6-11, then gone for good
        self.assertFalse(film.scene.people[1].shown[10])
        self.assertEqual(self.notes(film, 10), [NO_RIG])
        np.testing.assert_array_equal(self.footage(film, 10), self.footage(self.film_of(people=1), 10))

    def test_nothing_is_said_of_somebody_who_is_not_in_the_shot(self):
        film = self.film_of(*range(12, 24), cuts=[12])
        self.assertEqual(self.notes(film, 14), [])


if __name__ == "__main__":
    unittest.main()

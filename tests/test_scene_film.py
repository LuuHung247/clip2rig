"""The comparison film: layout, messages on unsolved shots, and frame alignment
(output k shows video frame from + k and Moho frame from + k + 1)."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from clip2rig.interchange import build, schema
from tests.test_interchange_moho import camera, motion
from tools import scene_film
from tools.scene_film_draw import HEIGHT, MIN_FONT, NO_CAMERA, WIDTH, Film, fitted, font
from tools.scene_film_moho import MockError, mock_folder
from tools.scene_film_world import Scene


def document(solved=True, people=2):
    members = [(f"P{i + 1}", f"Person {i + 1}", motion(x=400. + 260 * i)) for i in range(people)]
    return build.document(members, camera() if solved else None, "test")


def picture(doc, level=0):
    return np.full((doc["height"], doc["width"], 3), level, np.uint8)


class FakeMoho:
    def __init__(self):
        self.asked = []

    def render(self, t, width, height):
        self.asked.append(t + 1)
        return np.full((height, width, 3), 200, np.uint8)


class LayoutTests(unittest.TestCase):
    def written(self, film, t):
        frame = film.compose(t, picture(film.scene.doc))
        self.assertEqual(frame.shape, (HEIGHT, WIDTH, 3))
        for (x, y), text, size, bold in film.texts:
            self.assertGreaterEqual(size, MIN_FONT, text)
            self.assertTrue(x >= 0 and y >= 0 and y + size <= HEIGHT, (text, x, y))
            self.assertLessEqual(x + font(size, bold).getlength(text), WIDTH, text)
        return [text for _xy, text, _size, _bold in film.texts]

    def test_unsolved_shot_says_so_and_solved_shot_shows_the_camera(self):
        film = Film(Scene(document()), FakeMoho())
        failed = self.written(film, 8)
        self.assertIn(NO_CAMERA, failed)
        self.assertFalse(any("Focal length" in t for t in failed))
        solved = self.written(film, 14)
        self.assertNotIn(NO_CAMERA, solved)
        self.assertTrue(any("Focal length" in t for t in solved))

    def test_a_shot_marked_for_its_roll_says_so(self):
        doc = document()
        said = "The camera tilt of this shot needs a look"
        self.assertNotIn(said, self.written(Film(Scene(doc), FakeMoho()), 14))
        for shot in doc["camera"]["shots"]:
            shot["quality"] = {**(shot.get("quality") or {}), "rollParted": 23.}
        self.assertIn(said, self.written(Film(Scene(doc), FakeMoho()), 14))
        self.assertIn(said, self.written(Film(Scene(doc)), 14))

    def test_without_a_camera_and_without_the_mock(self):
        film = Film(Scene(document(solved=False)))
        texts = self.written(film, 0)
        self.assertIn(NO_CAMERA, texts)
        self.assertEqual([t for t in texts if "Moho" in t or "--" in t], [])     # no panel, no command line

    def test_without_the_mock_the_video_and_its_rig_take_the_room(self):
        doc = document()
        film = Film(Scene(doc))
        white = (film.compose(14, picture(doc, 255)) > 250).all(2)
        self.assertGreaterEqual(int(np.ptp(np.nonzero(white.sum(0) > 200)[0])) + 1, 1270)

    def test_any_number_of_people_and_long_names(self):
        for people in (1, 9):
            doc = document(people=people)
            doc["characters"][0]["label"] = "a very long name " * 8
            names = [t for t in self.written(Film(Scene(doc)), 14) if t.startswith(("Person", "a very"))]
            self.assertEqual(len(names), people)

    def test_camera_only_document(self):
        doc = schema.validate({**document(), "characters": []})
        self.written(Film(Scene(doc)), 14)

    def test_picture_keeps_its_proportion(self):
        self.assertEqual(fitted(1920, 800), (960, 400, 0, 70))
        self.assertEqual(fitted(960, 720), (720, 540, 120, 0))


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.doc = document()
        self.video = self.root / "in.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 24,
                                 (self.doc["width"], self.doc["height"]))
        for t in range(self.doc["frameCount"]):
            writer.write(picture(self.doc, 10 * t))
        writer.release()

    def test_output_frame_is_video_frame_n_and_moho_frame_n_plus_one(self):
        moho = FakeMoho()
        film = Film(Scene(self.doc), moho)
        span = scene_film.span_of(self.doc, 13, 17)
        out = list(scene_film.frames(film, scene_film.footage(self.video, self.doc, span)))
        self.assertEqual(moho.asked, [14, 15, 16, 17, 18])
        # a patch of the footage panel no skeleton or label reaches
        self.assertEqual([round(float(f[500, 40].mean()) / 10) for f in out], [13, 14, 15, 16, 17])

    def test_written_file_has_exactly_the_span(self):
        output = scene_film.write(Film(Scene(self.doc)), self.video, self.root / "out.mp4",
                                  scene_film.span_of(self.doc, 2, 6))
        capture = cv2.VideoCapture(str(output))
        self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
        capture.release()
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["in.avi", "out.mp4"])

    def test_bad_span_short_video_and_wrong_video_are_refused(self):
        with self.assertRaises(scene_film.FilmError):
            scene_film.span_of(self.doc, 5, 99)
        longer = {**self.doc, "frameCount": 40}
        with self.assertRaises(scene_film.FilmError):
            list(scene_film.footage(self.video, longer, range(20, 40)))
        with self.assertRaises(scene_film.FilmError):
            list(scene_film.footage(self.video, {**self.doc, "height": self.doc["height"] * 2}, range(1)))


class InputTests(unittest.TestCase):
    def test_camera_file_replaces_the_camera_of_the_document(self):
        with tempfile.TemporaryDirectory() as temp:
            path = schema.save(document(solved=False), Path(temp) / "m.motion.json")
            solved = Path(temp) / "camera.json"
            solved.write_text(json.dumps(camera()))
            self.assertIsNone(scene_film.document_of(str(path))["camera"])
            self.assertEqual(len(scene_film.document_of(str(path), str(solved))["camera"]["shots"]), 4)

    def test_missing_mock_is_explained(self):
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(MockError, "--moho-mock"):
            mock_folder(temp)


if __name__ == "__main__":
    unittest.main()

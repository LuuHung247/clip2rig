"""Where the camera fixes and the head size warning meet in one place of the exporters."""

import unittest

import numpy as np

from clip2rig.interchange import readback, schema
from clip2rig.interchange.export import figure
from tests import export_samples
from tests.export_case import Case
from tests.test_export_warning import guessed
from tools import scene_film_world

FORMATS = ("json", "moho", "gltf", "blender", "bvh", "spine", "aftereffects", "csv")


def first_shot_unmeasured():
    """A made-up video, its first shot without one measured camera."""
    doc = export_samples.document()
    first, *others = doc["camera"]["shots"]
    first = {**first, "frames": [{**frame, "valid": False} for frame in first["frames"]]}
    return schema.validate({**doc, "camera": {**doc["camera"], "shots": [first, *others]}})


class FirstShot(Case):
    def test_a_video_that_starts_without_a_measured_camera_still_exports(self):
        doc = first_shot_unmeasured()
        for key in FORMATS:
            with self.subTest(format=key):
                readback.verify(self.expect(key, doc), key, self.write(key, doc))
        for person in scene_film_world.Scene(doc).people:
            self.assertTrue(np.isfinite(person.world).all())


class AfterEffects(Case):
    def test_a_guessed_head_is_named_in_the_first_line(self):
        doc = guessed()
        text = self.write("aftereffects", doc).read_text(encoding="ascii")
        line = text.split("\n")[0]
        self.assertTrue(line.startswith("// ") and "P1 (Zoe)" in line, line[:80])
        self.assertTrue(figure.head_warning(doc))
        readback.verify(doc, "aftereffects", self.write("aftereffects", doc))


if __name__ == "__main__":
    unittest.main()

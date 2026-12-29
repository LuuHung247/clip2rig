"""motion.json made before headRadius has a head centre and no size: the circle is still there."""

import json
import unittest

import numpy as np

from clip2rig.interchange import readback, schema
from tests import export_samples
from tests.export_case import Case

FORMATS = ("json", "moho", "gltf", "blender", "bvh", "spine", "aftereffects", "csv")


class HeadWithoutRadius(Case):
    def document(self):
        doc = export_samples.document(with_camera=False)
        count = doc["frameCount"]
        person = {k: v for k, v in doc["characters"][0].items() if k != "headRadius"}
        positions = {**person["positions"], "hips": [[0, 0]] * count, "neck": [[0, .5]] * count}
        person = {**person, "positions": positions, "scale": [1.] * count, "headCenter": [[0, .7]] * count}
        return schema.validate({**doc, "characters": [person]})

    def test_every_format_reads_back(self):
        doc = self.document()
        for key in FORMATS:
            with self.subTest(format=key):
                readback.verify(self.expect(key, doc), key, self.write(key, doc))

    def test_the_radius_is_the_usual_head_of_that_torso(self):
        text = self.write("aftereffects", self.document()).read_text(encoding="utf-8")
        people = json.loads(text.split("var PEOPLE = ")[1].split(";\n")[0])
        centre, edge = (np.array(null["positions"][0]) for null in people[0]["head"])
        self.assertAlmostEqual(float(np.linalg.norm(edge - centre)), .17 * .5 * 540, delta=.1)


if __name__ == "__main__":
    unittest.main()

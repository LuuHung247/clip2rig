"""The camera can go on where a character's tracking cuts: no After Effects null may glide across."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from clip2rig.interchange.export import aftereffects
from tests.interchange_readers import document
from tests.test_interchange import COUNT, camera


class CutTest(unittest.TestCase):
    def test_nulls_hold_at_every_cut_of_the_document(self):
        doc = {**document(camera()), "cuts": [6, 9]}       # the camera's shots change at 6 only
        with tempfile.TemporaryDirectory() as folder:
            text = aftereffects.export(doc, Path(folder) / "a.jsx").read_text(encoding="ascii")
        self.assertEqual(json.loads(re.search(r"var CUTS = (\[.*\]);\n", text).group(1)), [6, 9, COUNT])
        self.assertIn("move.setInterpolationTypeAtKey(CUTS[h], KeyframeInterpolationType.LINEAR", text)


if __name__ == "__main__":
    unittest.main()

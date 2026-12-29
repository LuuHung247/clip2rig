"""Write one adapter's file for a document, in a folder of its own."""

import tempfile
import unittest
from pathlib import Path

from clip2rig.interchange.export import registry

HOLDS_CAMERA = ("json", "moho", "gltf", "blender", "aftereffects", "csv")


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, key, doc):
        adapter = registry()[key]
        if "camera" not in adapter.FORMAT["carries"]:
            doc = {**doc, "camera": None}
        return Path(adapter.export(doc, self.root / f"out{adapter.FORMAT['extension']}"))

    def expect(self, key, doc):
        return doc if "camera" in registry()[key].FORMAT["carries"] else {**doc, "camera": None}

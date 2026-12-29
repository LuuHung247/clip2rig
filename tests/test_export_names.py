"""Every file a person receives speaks motion.json's words; the tracker's own
joint names (from its first animal rig) stay inside the code."""

import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

from clip2rig import pipeline
from clip2rig.interchange.export import registry
from tests import export_samples
from tests.test_moho_download import with_head

# The tracker's words. "hip_L" is a human name, "left_hip" is not.
INTERNAL = re.compile(r"front_paw|hind_paw|(?<![A-Za-z])(?:left|right)_(?:shoulder|elbow|hip|knee)|pelvis|nose")


def texts(path):
    """Everything readable in a written file: a zip's members, else its bytes."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return [text for name in archive.namelist() for text in (name, archive.read(name).decode("utf-8"))]
    return [Path(path).read_bytes().decode("utf-8", "ignore")]


class Names(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def check(self, path):
        for text in texts(path):
            self.assertEqual(sorted(set(INTERNAL.findall(text))), [])

    def test_no_adapter_writes_a_tracker_name(self):
        for doc in (export_samples.document(), export_samples.document(with_camera=False)):
            for key, adapter in registry().items():
                with self.subTest(key, camera=doc["camera"] is not None):
                    self.check(adapter.export(doc, self.folder / f"a{adapter.FORMAT['extension']}"))

    def test_the_moho_download_of_a_job_names_bones_and_drawings_like_motion_json(self):
        for vector in (True, False):
            with self.subTest(vector=vector):
                data = with_head("fixed")
                data["frames"][4] = {**data["frames"][4], "drawAsGuess": ["left_front_paw"]}
                path = pipeline.write_motion_project(data, self.folder / "a.moho", fixed=True, vector=vector)
                self.check(path)
                layer = json.loads(zipfile.ZipFile(path).read("Project.mohoproj"))["layers"][0]
                names = [bone["name"] for bone in layer["skeleton"]["bones"]]
                self.assertLessEqual({"hip", "forearm_L", "shin_R"}, set(names))
                self.assertEqual(len(names), len(set(names)))
                drawings = [child["name"] for child in layer["layers"]]
                self.assertEqual(len(drawings), len(set(drawings)))
                if vector:
                    self.assertIn("Vector - forearm_L", drawings)

    def test_the_stored_moho_file_of_a_new_job_too(self):
        data = export_samples.motion(640, 360, 24., "fixed", .3)
        info = {key: data[key] for key in ("fps", "width", "height")}
        pipeline.export_rig(self.folder, info, [f["joints"] for f in data["frames"]], "test")
        self.check(self.folder / "skeleton.moho")


if __name__ == "__main__":
    unittest.main()

"""Every download of the camera tab is read back: the whole video and each shot."""

import copy
import tempfile
import unittest
from pathlib import Path

from clip2rig.camera import service
from clip2rig.interchange import readback
from tests import export_samples as samples


class CameraDownloadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.camera = samples.camera(1920, 1080, 30000 / 1001)
        self.formats = service.registry()

    def write(self, key, doc, shot):
        path = self.root / f"{key}-{shot}{self.formats[key]['extension']}"
        return self.formats[key]["export"](doc, path, shot)

    def test_every_format_has_a_reader(self):
        self.assertEqual(set(readback.CAMERA_READERS), set(self.formats))

    def test_every_format_whole_and_by_shot(self):
        for key in self.formats:
            for shot in (None, 0, 1):
                with self.subTest(key, shot=shot):
                    report = readback.verify_camera(self.camera, key, self.write(key, self.camera, shot), shot)
                    self.assertLess(report.camera, 1)

    def test_a_shot_linked_to_the_shared_world_stays_in_its_own_space_alone(self):
        camera = copy.deepcopy(self.camera)
        camera["shots"][1]["world"] = {"scale": 2., "rotation": [1, 0, 0, 0], "position": [3., 0, 0],
                                     "method": "scene", "confidence": "high"}
        for key in self.formats:
            for shot in (None, 1):
                with self.subTest(key, shot=shot):
                    readback.verify_camera(camera, key, self.write(key, camera, shot), shot)

    def test_a_shot_nothing_was_measured_in_still_downloads(self):
        camera = copy.deepcopy(self.camera)
        camera["shots"][0].update(kind="failed", frames=[])
        for key in self.formats:
            with self.subTest(key):
                readback.verify_camera(camera, key, self.write(key, camera, 0), 0)

    def test_a_dropped_zoom_is_caught(self):
        wrong = copy.deepcopy(self.camera)
        for shot in wrong["shots"]:
            for frame in shot["frames"]:
                frame["fovY"] = 40.
        for key in self.formats:
            with self.subTest(key):
                with self.assertRaisesRegex(readback.ReadbackError, "frame"):
                    readback.verify_camera(self.camera, key, self.write(key, wrong, None))

    def test_the_download_is_refused_and_nothing_is_left(self):
        item = self.formats["nuke"]
        other = lambda doc, path, shot=None: item["export"](doc, path, 0)  # noqa: E731
        checked = readback.checked_cameras({"nuke": {**item, "export": other}})
        with self.assertRaisesRegex(ValueError, "shows it is wrong"):
            checked["nuke"]["export"](self.camera, self.root / "a.chan", 1)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

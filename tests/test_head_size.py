"""The head is as large in every file as the app draws it, shot by shot."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from clip2rig.interchange import build, schema
from clip2rig.interchange.readback import maths, moho
from clip2rig.pipeline import write_motion_project
from tests import export_samples as samples

SIZE = (1920, 1080)
FPS = 24000 / 1001


def circle(path, frames):
    """(layer, radius and neck-to-pelvis length on screen, in screen units) per frame."""
    project = moho.project(path)
    layer, = [la for la in project["layers"] if la["type"] == "BoneLayer"]
    view = moho.camera(project, frames)
    outline = maths.project(moho.circle_points(layer, frames), view)
    bones = [b["name"] for b in layer["skeleton"]["bones"]]
    joints = maths.project(moho.layer_points(layer, frames)[0], view)
    radius = np.linalg.norm(outline - outline.mean(1, keepdims=True), axis=2).mean(1)
    torso = np.linalg.norm(joints[:, bones.index("spine")] - joints[:, 0], axis=1)
    return layer, radius, torso


class OldMohoDownloadTest(unittest.TestCase):
    def test_the_head_follows_the_shot_in_every_mode_and_framing(self):
        for mode in samples.MODES:
            for framing in ("video", "stage"):
                with self.subTest(mode=mode, framing=framing), tempfile.TemporaryDirectory() as folder:
                    data = samples.motion(*SIZE, FPS, mode, .3)
                    path = write_motion_project(data, Path(folder) / "a.moho", fixed=mode != "measured",
                                                framing=framing)
                    frames = np.arange(1, samples.COUNT + 1.)
                    layer, radius, torso = circle(path, frames)
                    seen = [f["headRadius"] / np.hypot(f["joints"]["neck"]["x"] - f["joints"]["pelvis"]["x"],
                                                       f["joints"]["neck"]["y"] - f["joints"]["pelvis"]["y"])
                            for f in data["frames"]]
                    np.testing.assert_allclose(radius / torso, seen, rtol=2e-3)
                    # Half a frame before a cut the head still has the old size.
                    for cut in data["cuts"]:
                        held = circle(path, np.array([cut, cut + .5]))[1]
                        self.assertAlmostEqual(held[1] / held[0], 1, 6)


class DocumentTest(unittest.TestCase):
    def test_the_document_holds_the_size_the_app_draws(self):
        data = samples.motion(*SIZE, FPS, "foreshortened", .3)
        person = build.document([("P1", "A", data)])["characters"][0]
        np.testing.assert_allclose(np.array(person["headRadius"]) * 540, [f["headRadius"] for f in data["frames"]],
                                   atol=.01)

    def test_a_document_without_it_stays_valid_and_a_wrong_one_does_not(self):
        doc = json.loads(schema.dumps(samples.document()))
        for person in doc["characters"]:
            del person["headRadius"]
        schema.validate(doc)
        for wrong in ([1.], [0.] * samples.COUNT, [float("nan")] * samples.COUNT):
            doc["characters"][0]["headRadius"] = wrong
            self.assertRaisesRegex(schema.MotionError, "head size", schema.validate, doc)


if __name__ == "__main__":
    unittest.main()

"""Every format holds the motion at every picture shape, frame rate and bone mode."""

import unittest

from clip2rig.interchange import readback
from clip2rig.interchange.export import registry
from tests import export_samples as samples
from tests.export_case import HOLDS_CAMERA, Case

SIZES = ((800, 1200), (960, 720), (1920, 1080))
RATES = (24000 / 1001, 30000 / 1001)


class RoundTripTest(Case):
    def test_every_format_has_a_reader(self):
        self.assertEqual(set(readback.READERS), set(registry()))

    def test_every_shape_rate_and_bone_mode(self):
        for size in SIZES:
            for fps in RATES:
                for mode in samples.MODES:
                    for with_camera in (True, False):
                        doc = samples.document(size, fps, mode, with_camera)
                        for key in registry():
                            with self.subTest(size=size, fps=round(fps, 3), mode=mode, camera=with_camera, key=key):
                                found = readback.verify(self.expect(key, doc), key, self.write(key, doc))
                                self.assertEqual(found.people, 2)
                                self.assertLess(max(found.largest, found.camera), 1)

    def test_a_camera_alone(self):
        doc = {**samples.document(), "characters": []}
        for key in HOLDS_CAMERA:
            with self.subTest(key):
                readback.verify(doc, key, self.write(key, doc))


if __name__ == "__main__":
    unittest.main()

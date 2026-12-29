"""A joint outside the picture, past the frame or in a black bar, is not measured."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from clip2rig import picture, pipeline
from clip2rig.interchange import build
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.motion import guess

NAMES = ("pelvis", "neck", "nose", "left_knee")


def raw(knee_y, picture=None):
    """A person standing in a 640x360 video; the knee is read at height knee_y."""
    at = {"pelvis": (320, 220), "neck": (320, 130), "nose": (324, 100), "left_knee": (330, knee_y)}
    frames = [{"frame": i, "joints": {name: {"x": float(at[name][0] + i), "y": float(at[name][1]),
                                             "status": "tracked"} for name in NAMES}} for i in range(24)]
    return {"method": "RTMPose-m", "fps": 24, "width": 640, "height": 360, "frames": frames,
            "bones": [["pelvis", "neck"], ["neck", "nose"], ["pelvis", "left_knee"]],
            **({"picture": picture} if picture else {})}


def served(data):
    return guess.mark(cleanup_human(data))


def document(motion):
    return build.document([("P1", None, motion)])["characters"][0]


class OutsideThePicture(unittest.TestCase):
    def test_a_knee_read_in_a_black_bar_is_outside_and_drawn_as_a_guess(self):
        motion = served(raw(330, picture=[0, 44, 640, 316]))
        frame = motion["frames"][10]
        self.assertEqual(frame["outsidePicture"], ["left_knee"])
        self.assertNotEqual(frame["joints"]["left_knee"]["status"], "tracked")
        self.assertIn("left_knee", frame[guess.FIELD])
        character = document(motion)
        self.assertEqual(character["states"]["knee_L"][10], "missing")
        self.assertEqual(character["missingReason"]["knee_L"][10], "outside")
        self.assertEqual(character["states"]["head"][10], "measured")

    def test_past_the_frame_it_is_the_same_and_the_reading_still_places_it(self):
        motion = served(raw(380))
        self.assertEqual(motion["frames"][10]["outsidePicture"], ["left_knee"])
        self.assertAlmostEqual(motion["frames"][10]["joints"]["left_knee"]["y"], 380, delta=1)
        self.assertEqual(document(motion)["missingReason"]["knee_L"][10], "outside")
        rig = fixed_rig(motion, raw=raw(380))
        self.assertEqual(rig["frames"][10]["outsidePicture"], ["left_knee"])

    def test_inside_the_picture_nothing_changes(self):
        for data in (raw(315, picture=[0, 44, 640, 316]), raw(330)):
            motion = served(data)
            self.assertNotIn("outsidePicture", motion["frames"][10])
            self.assertEqual(motion["frames"][10]["joints"]["left_knee"]["status"], "tracked")

    def test_the_job_keeps_the_picture_area_it_was_read_in(self):
        info = {"fps": 24, "width": 640, "height": 360}
        joints = [{name: {"x": 300. + 3 * k, "y": 100. + 8 * k, "status": "tracked"} for k, name in enumerate(sorted({end for edge in pipeline.EDGES for end in edge}))}]
        for area, kept in (((0, 44, 640, 316), [0, 44, 640, 316]), ((0, 0, 640, 360), None), (None, None)):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(picture, "area", return_value=area):
                pipeline.export_rig(Path(folder), info, joints, "RTMPose-m")
                data = json.loads((Path(folder) / "rig.json").read_text())
            self.assertEqual(data.get("picture"), kept)


if __name__ == "__main__":
    unittest.main()

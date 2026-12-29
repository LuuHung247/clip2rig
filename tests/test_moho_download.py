"""The .moho download of a rig (not the motion.json one), with a head bone, in every bone mode."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import webapp, job_records, run_files
from demo.export_moho import MohoMismatch, read_project
from clip2rig import pipeline
from tests import export_samples


def with_head(mode):
    """Served motion whose head is measured: its middle moves about on the neck."""
    data = export_samples.motion(1920, 1080, 24., mode, .4)
    frames = [{**f, "headOffset": [6. * (n % 5), -60. - 4. * (n % 7)], "headRadius": 40.}
              for n, f in enumerate(data["frames"])]
    return {**data, "frames": frames}


class Download(unittest.TestCase):
    def test_every_bone_mode_and_framing_holds_the_head(self):
        with tempfile.TemporaryDirectory() as temp:
            for mode in ("measured", "fixed", "foreshortened"):
                for framing in ("video", "stage"):
                    with self.subTest(mode=mode, framing=framing):
                        path = pipeline.write_motion_project(with_head(mode), Path(temp) / "a.moho",
                                                             fixed=mode != "measured", framing=framing)
                        bones = read_project(path)["layers"][0]["skeleton"]["bones"]
                        if mode == "fixed":
                            keyed = [b["name"] for b in bones if len(b["anim_scale"]["val"]) > 1]
                            self.assertEqual(keyed, ["head_center"])

    def test_a_stored_file_is_never_served_in_place_of_the_writer(self):
        data = with_head("measured")
        data["frames"][3] = {**data["frames"][3], "available": False, "heldByOther": True}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rig.json").write_text(json.dumps(data), encoding="utf-8")
            (folder / "skeleton.moho").write_bytes(b"written when the job ran")
            path = run_files.motion_file(folder / "rig.json", folder / "cache", "measured", "moho", 1)
            layer = read_project(path)["layers"][0]
        self.assertIn(False, layer["layer_effects"]["visibility"]["val"])

    def test_a_failed_export_says_why(self):
        def broken(*_args, **_kwargs):
            raise MohoMismatch("bone to joint head_center is 40 pixels off")
        with mock.patch.object(run_files, "motion_file", broken), \
                mock.patch.dict(job_records.jobs, {"alpha": {"id": "alpha", "name": "a.mp4", "status": "complete"}}):
            response = webapp.app.test_client().get("/api/videos/alpha/moho", headers={"Host": "127.0.0.1"})
        self.assertEqual(response.status_code, 500)
        self.assertIn("head_center", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()

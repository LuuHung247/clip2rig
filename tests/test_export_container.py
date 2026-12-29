"""An export that comes as a zip (BVH of several people, or with its list of
guesses) is never saved under a name an importer would open as one .bvh."""

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clip2rig.camera.export import FORMATS
from clip2rig.interchange import service
from tools import rig_mcp, rig_route_words, rigctl_server, rigctl_results, rig_mcp_server, rig_mcp_results

ZIP, BVH = b"PK\x03\x04rest", b"HIERARCHY\n"


class Saved(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def names(self):
        return sorted(p.name for p in self.folder.iterdir() if not p.name.endswith(".quality.json"))

    def test_rigctl_and_the_mcp_tool_rename_a_zip_asked_for_as_bvh(self):
        for data, name in ((ZIP, "walk.zip"), (BVH, "walk.bvh")):
            out = self.folder / "walk.bvh"
            args = argparse.Namespace(job="j", scene=False, format="bvh", out=str(out), no_camera=False,
                                      smooth=2, stretch=False)
            with self.subTest("rigctl", name=name), mock.patch.object(rigctl_server, "call", return_value=data), \
                    mock.patch.object(rigctl_results, "say_quality", return_value={}):
                rigctl_results.cmd_motion_export(args)
                self.assertEqual(self.names(), [name])
                (self.folder / name).unlink()
            with self.subTest("mcp", name=name), mock.patch.object(rig_mcp_server, "call", return_value=data), \
                    mock.patch.object(rig_mcp_results, "beside", return_value={}):
                said = rig_mcp_results.rig_motion_export("bvh", str(out), job="j")[0]["text"]
                self.assertEqual(self.names(), [name])
                self.assertIn(name, said)
                (self.folder / name).unlink()

    def export(self, out, key="bvh", data=BVH, quality=None):
        def call(path, raw=False, **_more):
            if raw:
                return data
            if isinstance(quality, Exception):
                raise quality
            return {"verdict": "PASS", "label": "l"}

        with mock.patch.object(rig_mcp_server, "call", call):
            return rig_mcp_results.rig_motion_export(key, str(out), job="j")

    def test_the_mcp_tool_writes_over_an_export_and_nothing_else(self):
        out, own = self.folder / "walk.bvh", self.folder / "own.bvh"
        own.write_text("mine")
        with self.assertRaisesRegex(rig_mcp_server.ToolError, "not overwritten"):
            self.export(own)
        with self.assertRaisesRegex(rig_mcp_server.ToolError, ".bvh"):
            self.export(self.folder / ".bashrc")
        self.assertEqual((own.read_text(), self.names()), ("mine", ["own.bvh"]))
        with self.assertRaises(rig_mcp_server.ToolError):      # the server left between the file and its verdict
            self.export(out, quality=rig_mcp_server.ToolError("gone"))
        for data in (BVH, BVH + b"again"):
            self.export(out, data=data)
            self.assertEqual(out.read_bytes(), data)

    def test_the_other_tools_that_save_keep_to_it_too(self):
        own = {name: self.folder / name for name in ("a.moho", "a.csv", "motion-bvh.bvh", "film.mp4")}
        for path in own.values():
            path.write_text("mine")
        motion = rig_mcp.TOOLS["rig_motion_export"][0]
        with mock.patch.object(rig_mcp_server, "call", lambda _path, raw=False, **_more: BVH if raw else {}), \
                mock.patch.object(rig_route_words, "formats_for", return_value=[("bvh", ".bvh")]), \
                mock.patch.object(rig_route_words, "film"):
            for save in (lambda: rig_mcp_results.rig_export("j", str(own["a.moho"])),
                         lambda: rig_mcp_results.rig_camera_export("j", "csv", str(own["a.csv"])),
                         lambda: motion(format="all", out=str(self.folder), job="j"),
                         lambda: motion(format="film", out=str(own["film.mp4"]), job="j")):
                with self.assertRaisesRegex(rig_mcp_server.ToolError, "not overwritten"):
                    save()
        self.assertEqual({path.read_text() for path in own.values()}, {"mine"})

    def test_every_format_has_its_extension(self):
        formats = [(item["key"], item["extension"]) for item in FORMATS]
        formats += [(item.FORMAT["key"], item.FORMAT["extension"]) for item in service.registry().values()]
        self.assertEqual({**dict(formats), "film": ".mp4"}, rig_mcp_results.EXTENSIONS)

    def test_a_moho_file_is_a_zip_and_keeps_its_name(self):
        self.assertEqual(rig_route_words.container("a/walk.moho", ZIP), Path("a/walk.moho"))


if __name__ == "__main__":
    unittest.main()

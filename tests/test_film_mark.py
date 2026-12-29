"""A film is marked with what really drew it."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clip2rig.interchange import service, quality_film

ROOT = Path(__file__).resolve().parents[1]


class Record(unittest.TestCase):
    def test_it_holds_what_the_film_imports(self):
        code = ("import json, tools.scene_film; from clip2rig.interchange import quality_film; "
                "print(json.dumps(quality_film.film_record()))")
        record = json.loads(subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, check=True,
                                           capture_output=True, text=True).stdout)
        for name in ("tools/scene_film_world.py", "clip2rig/camera/world_place.py", "demo/export_moho.py",
                     "clip2rig/export/moho_vector.py", "clip2rig/interchange/place.py"):
            self.assertIn(name, record["modules"])

    def test_only_the_code_that_decides_the_picture_makes_a_film_stale(self):
        real = service.file_digest
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"RIG_MOHO_MOCK": ""}):
            film = Path(temp) / "film.mp4"
            film.write_bytes(b"film")
            names = ("clip2rig/interchange/quality.py", "clip2rig/interchange/service.py",
                     "clip2rig/interchange/quality_store.py", "clip2rig/scenes.py", "clip2rig/pose/head_mark.py",
                     "tools/scene_film_draw.py", "clip2rig/motion/guess.py")
            quality_film.mark_of(film).write_text(json.dumps(
                {"modules": {name: real(ROOT / name) for name in names}, "mock": None}))
            for name in names:
                changed = ROOT / name
                with self.subTest(name), mock.patch.object(
                        service, "file_digest", lambda path: "new" if Path(path) == changed else real(path)):
                    self.assertEqual(quality_film.film_current(film), name not in names[-2:])

    def test_whatever_a_drawing_module_takes_from_the_project_decides_the_picture(self):
        for source in sorted((ROOT / "tools").glob("scene_film_*.py")):
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.ImportFrom) or node.module.split(".")[0] not in ("clip2rig", "tools",
                                                                                             "demo"):
                    continue
                for alias in node.names:
                    module = ROOT / f"{node.module}.{alias.name}".replace(".", "/")
                    path = module.with_suffix(".py") if module.with_suffix(".py").is_file() else \
                        ROOT / (node.module.replace(".", "/") + ".py")
                    name = path.relative_to(ROOT).as_posix()
                    self.assertTrue(quality_film.decides_picture(name), f"{source.name} takes {name}")

    def test_a_changed_mock_makes_the_film_stale(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"RIG_MOHO_MOCK": ""}):
            root = Path(temp)
            for name in ("moho_doc.py", "moho_render.py"):
                (root / name).write_text("A = 1\n")
            film = root / "film.mp4"
            film.write_bytes(b"film")
            quality_film.write_mark(film, temp)
            self.assertTrue(quality_film.film_current(film))
            (root / "moho_render.py").write_text("A = 2\n")
            self.assertFalse(quality_film.film_current(film))

    def test_a_mark_that_lists_no_module_vouches_for_nothing(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"RIG_MOHO_MOCK": ""}):
            film = Path(temp) / "film.mp4"
            film.write_bytes(b"film")
            quality_film.mark_of(film).write_text(json.dumps({"modules": {}, "mock": None}))
            self.assertFalse(quality_film.film_current(film))

    def test_a_film_without_the_moho_panel_is_stale_once_there_is_a_mock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            film = root / "film.mp4"
            film.write_bytes(b"film")
            with mock.patch.dict(os.environ, {"RIG_MOHO_MOCK": ""}):
                quality_film.write_mark(film)
                self.assertTrue(quality_film.film_current(film))
            for name in ("moho_doc.py", "moho_render.py"):
                (root / name).write_text("A = 1\n")
            with mock.patch.dict(os.environ, {"RIG_MOHO_MOCK": temp}):
                self.assertFalse(quality_film.film_current(film))

    def test_what_was_loaded_before_drawing_is_what_is_recorded(self):
        before = {"modules": {"server.py": "as loaded"}, "mock": None}
        record = quality_film.film_record(None, before)
        self.assertEqual(record["modules"]["server.py"], "as loaded")
        self.assertIn("clip2rig/export/moho_template.json", record["modules"])

    def test_the_film_tool_marks_what_was_loaded_before_it_drew(self):
        from tools import scene_film
        order = []
        with mock.patch.object(scene_film, "document_of", lambda *_a: {}), \
                mock.patch.object(scene_film, "span_of", lambda *_a: (0, 0)), \
                mock.patch.object(scene_film, "Scene"), mock.patch.object(scene_film, "Film"), \
                mock.patch.object(scene_film, "write", lambda *_a: order.append("draw") or "out.mp4"), \
                mock.patch.object(quality_film, "film_record", lambda *_a: order.append("record") or "loaded"), \
                mock.patch.object(quality_film, "write_mark") as write_mark, mock.patch("builtins.print"):
            scene_film.main(["motion.json", "video.mp4", "out.mp4"])
        self.assertEqual(order, ["record", "draw"])
        write_mark.assert_called_once_with("out.mp4", None, "loaded")


if __name__ == "__main__":
    unittest.main()

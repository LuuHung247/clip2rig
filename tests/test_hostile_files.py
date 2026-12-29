"""Files somebody else made: a motion.json, a scene file and a .moho that try more than being read."""

import json
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

from clip2rig import scenes
from clip2rig.camera.export import moho_apply
from clip2rig.interchange import schema
from clip2rig.interchange.export import aftereffects
from tests import export_samples

CODE = "$.global.CANARY = 1); //"


class Files(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class Motion(Files):
    def document(self, **fields):
        doc = json.loads(json.dumps(export_samples.document()))
        person = doc["characters"][0]
        person.update(label=CODE, headCenter=[[0, .7]] * doc["frameCount"], **fields)
        for name in ("headRadius", "headState"):
            person.pop(name, None)
        return doc

    def test_an_id_that_ends_in_a_line_break_is_refused(self):
        with self.assertRaises(schema.MotionError):
            schema.validate(self.document(id="P1\n"))

    def test_the_warning_of_the_script_stays_one_comment_line(self):
        script = self.root / "x.jsx"
        with mock.patch.object(aftereffects.figure, "head_warning", return_value=f"P1\n{CODE}\r{CODE}\u2028{CODE}"):
            aftereffects.export(self.document(id="P1"), script)
        before = script.read_text(encoding="utf-8").partition("(function")[0].splitlines()
        self.assertIn("CANARY", before[0])
        self.assertEqual([line for line in before if line.strip() and not line.startswith("//")], [])


class Scene(Files):
    GOOD = "a" * 32

    def stored(self, **fields):
        folder = self.root / "scenes"
        folder.mkdir(exist_ok=True)
        (folder / f"{self.GOOD}.json").write_text(json.dumps(
            {"id": self.GOOD, "name": "x", "members": [{"id": "P1", "job": "j"}], **fields}))
        return folder

    def test_a_file_does_not_choose_another_path(self):
        self.assertEqual(scenes.load_scene(self.stored(), self.GOOD)["name"], "x")
        for fields in ({"id": "../../outside"}, {"id": "b" * 32}, {"members": [{"id": "../P1", "job": "j"}]},
                       {"members": [{"id": "P1", "job": "../../j"}]}, {"members": [{"id": "P1\n", "job": "j"}]}):
            folder = self.stored(**fields)
            with self.subTest(fields), self.assertRaises(scenes.SceneCorrupt):
                scenes.load_scene(folder, self.GOOD)
            self.assertEqual(scenes.list_scenes(folder), [])
            self.assertEqual(scenes.broken_files(folder), [f"{self.GOOD}.json"])


class Moho(Files):
    PROJECT = '{"project_data":{},"layers":[]}'

    def packed(self, *entries):
        path = self.root / "sent.moho"
        with warnings.catch_warnings(), zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            warnings.simplefilter("ignore")     # one name twice is what is tried
            for name, content in entries:
                archive.writestr(name, content)
        return path

    def test_a_small_file_that_unpacks_to_a_large_project_is_refused(self):
        path = self.packed(("Project.mohoproj", b"[" + b" " * (65 << 20)))
        self.assertLess(path.stat().st_size, 1 << 20)
        plain = self.root / "plain.moho"
        with plain.open("wb") as file:
            file.truncate(65 << 20)
        with mock.patch.object(moho_apply.json, "loads", side_effect=AssertionError("parsed")):
            for sent in (path, plain):
                with self.subTest(sent.name), self.assertRaisesRegex(moho_apply.ProjectError, "too large: 65 MB"):
                    moho_apply.read(sent)

    def test_the_other_entries_count_too_and_one_name_twice_is_read_once_each(self):
        path = self.packed(("Project.mohoproj", self.PROJECT), ("a", b"1"), ("a", b"22"))
        self.assertEqual(moho_apply.read(path)[1], [("a", b"1"), ("a", b"22")])
        with mock.patch.object(moho_apply, "MAX_UNPACKED", 20), self.assertRaises(moho_apply.ProjectError):
            moho_apply.read(path)


if __name__ == "__main__":
    unittest.main()

"""A guessed bone is said where an animator looks: Moho's timeline markers and
layer comment, a text file beside the BVH. The motion is not touched."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from clip2rig import pipeline
from clip2rig.export import moho_vector
from clip2rig.interchange import readback, schema
from clip2rig.interchange.export import registry
from clip2rig.motion import guess
from tests import export_samples
from tests.test_moho_download import with_head


def marked(doc, **spans):
    """P1 with the bones ending at these joints drawn as guesses on [start, end)."""
    first = doc["characters"][0]
    flags = {joint: [start <= t < end for t in range(doc["frameCount"])] for joint, (start, end) in spans.items()}
    return schema.validate({**doc, "characters": [{**first, "drawAsGuess": flags}, *doc["characters"][1:]]})


def project(path):
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("Project.mohoproj"))


def keys(made):
    channel = made["animated_values"]["timeline_markers"]
    return dict(zip(channel["when"], channel["val"])), channel


class Places(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, key, doc):
        adapter = registry()[key]
        path = adapter.export(doc, self.folder / f"a{adapter.FORMAT['extension']}")
        readback.verify(doc, key, path)
        return path

    def test_markers_change_where_the_guessed_set_changes(self):
        found = guess.changes([("a", 0, 10), ("b", 5, 10), ("a", 12, 20)], 20)
        self.assertEqual(found, [(0, "guessed: a"), (5, "guessed: a, b"), (10, "end guessed"), (12, "guessed: a")])

    def test_moho_says_guesses_on_the_timeline_and_the_layer(self):
        for with_camera in (True, False):
            with self.subTest(camera=with_camera):
                doc = marked(export_samples.document(with_camera=with_camera), ankle_L=(4, 9))
                made = project(self.write("moho", doc))
                found, channel = keys(made)
                self.assertEqual(channel["when"], sorted(set(channel["when"])))
                self.assertEqual(len(channel["interp"]), len(channel["when"]))
                self.assertIn("guessed: P1 shin_L", found[5])      # video frame 4 is Moho frame 5
                self.assertIn("end guessed", found[10])
                layers = [layer for layer in made["layers"] if layer["type"] == "BoneLayer"]
                self.assertIn("shin_L 5-9", layers[0]["layer_user_comments"])
                self.assertEqual(layers[1]["layer_user_comments"], "")

    def test_shot_markers_stay(self):
        plain = keys(project(self.write("moho", export_samples.document())))[0]
        cut = export_samples.CUT
        doc = marked(export_samples.document(), ankle_L=(cut, cut + 6))
        found = keys(project(self.write("moho", doc)))[0]
        self.assertTrue(plain[cut + 1])
        self.assertEqual(found[cut + 1], f"{plain[cut + 1]} · guessed: P1 shin_L")

    def test_a_second_kind_of_mark_joins_the_first(self):
        made = {}
        moho_vector.add_markers(made, [(3, "guessed: shin_L")])
        moho_vector.add_markers(made, [(3, "camera not measured"), (8, "camera measured")])
        self.assertEqual(keys(made)[0], {-1000000: "", 4: "guessed: shin_L · camera not measured", 9: "camera measured"})

    def test_the_job_download_says_them_too(self):
        data = with_head("fixed")
        for t in range(4, 9):
            data["frames"][t] = {**data["frames"][t], "drawAsGuess": ["left_hind_paw"]}
        made = project(pipeline.write_motion_project(data, self.folder / "b.moho", fixed=True))
        self.assertIn("guessed: shin_L", keys(made)[0][5])
        self.assertIn("shin_L 5-9", made["layers"][0]["layer_user_comments"])

    def test_bvh_carries_the_list_in_a_file_beside_it(self):
        doc = export_samples.document()
        doc = {**doc, "characters": [{**doc["characters"][0], "present": [True] * doc["frameCount"]}]}
        self.assertEqual(self.write("bvh", doc).suffix, ".bvh")
        path = self.write("bvh", marked(doc, ankle_L=(4, 9)))
        self.assertEqual(path.suffix, ".zip")
        with zipfile.ZipFile(path) as archive:
            self.assertEqual(sorted(archive.namelist()), ["P1.bvh", "guesses.txt"])
            self.assertIn("P1 shin_L 5-9", archive.read("guesses.txt").decode())


if __name__ == "__main__":
    unittest.main()

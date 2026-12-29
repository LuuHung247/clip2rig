import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from clip2rig.interchange import readback, schema
from clip2rig.interchange.export import registry
from clip2rig.interchange.readback import glb, scripts, spine, tables
from tests import interchange_readers as readers
from tests.test_interchange import COUNT, camera

KEYS = ("gltf", "blender", "bvh", "spine", "aftereffects", "csv")
CARRIES = {"gltf": True, "blender": True, "bvh": False, "spine": False, "aftereffects": True, "csv": True}
PIXELS = .05


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, key, doc, **options):
        adapter = registry()[key]
        return adapter.export(doc, self.folder / f"out{adapter.FORMAT['extension']}", **options)

    def documents(self, **kwargs):
        for name, shot_camera in (("camera", camera()), ("no camera", None)):
            with self.subTest(name):
                yield readers.document(shot_camera, **kwargs)

    def close(self, a, b, tolerance=PIXELS):
        np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)


class RegistryTest(Case):
    def test_every_format_but_the_document_itself_says_what_it_loses(self):
        for key, adapter in registry().items():
            self.assertEqual(bool(adapter.FORMAT.get("loses")), key != "json", key)

    def test_formats_say_what_they_carry(self):
        for key in KEYS:
            info = registry()[key].FORMAT
            self.assertEqual("camera" in info["carries"], CARRIES[key], key)
            self.assertIn("characters", info["carries"])
            self.assertTrue(info["label"] and info["description"] and info["extension"].startswith("."))

    def test_camera_only_documents(self):
        doc = {**readers.document(camera()), "characters": []}
        for key in KEYS:
            with self.subTest(key):
                if CARRIES[key]:
                    self.assertTrue(self.write(key, doc).stat().st_size)
                else:
                    self.assertRaises(schema.MotionError, self.write, key, doc)


class GltfTest(Case):
    def test_joints_project_onto_the_video(self):
        for fixed in (True, False):
            for doc in self.documents(fixed=fixed):
                readback.verify(doc, "gltf", self.write("gltf", doc))

    def test_rotations_carry_the_direction_of_an_only_child(self):
        doc = readers.document(camera(), fixed=False)
        read = glb.Glb(self.write("gltf", doc))
        names = {node.get("name"): i for i, node in enumerate(read.json["nodes"])}
        for end in ("P1_forearm_L", "P1_shin_R"):
            rest = np.array(read.json["nodes"][names[end]]["translation"])
            now = read.value(names[end], "translation", np.arange(COUNT) / 24, rest)
            self.close(now / np.linalg.norm(now, axis=1)[:, None], np.tile(rest / np.linalg.norm(rest), (COUNT, 1)), 1e-3)

    def test_each_character_is_a_skinned_skeleton(self):
        read = glb.Glb(self.write("gltf", readers.document(camera())))
        nodes = read.json["nodes"]
        self.assertEqual(len(read.json["skins"]), 2)
        self.assertEqual(len({node.get("name") for node in nodes}), len(nodes))
        node = next(node for node in nodes if node.get("name") == "P1_mesh")
        skin = read.json["skins"][node["skin"]]
        attributes = read.json["meshes"][node["mesh"]]["primitives"][0]["attributes"]
        inverse = read.array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        cache, time = {}, np.array([4 / 24])
        posed, owners = [], []
        for point, joints, weights in zip(*(read.array(attributes[k]) for k in ("POSITION", "JOINTS_0", "WEIGHTS_0"))):
            blend = sum(w * read.world(skin["joints"][int(j)], time, cache)[0] @ inverse[int(j)]
                        for j, w in zip(joints, weights) if w)
            posed.append((blend @ np.r_[point, 1])[:3])
            owners.append(skin["joints"][int(joints[0])])
        for owner in set(owners):
            joint = read.world(owner, time, cache)[0, :3, 3]
            self.assertLess(np.linalg.norm(np.array(posed) - joint, axis=1).min(), 1e-4)


class BlenderTest(Case):
    def test_bones_are_named_and_joints_project_onto_the_video(self):
        for doc in self.documents(fixed=False):
            path = self.write("blender", doc)
            readback.verify(doc, "blender", path)
            people = scripts.blender_data(path)[1]["characters"]
            self.assertEqual([p["name"] for p in people], ["P1", "P2"])
            for data, person in zip(people, doc["characters"]):
                self.assertEqual([b["name"] for b in data["bones"]],
                                 [j["bone"] or j["name"] for j in person["joints"]])

    def test_bone_rotations_reach_the_joints(self):
        path = self.write("blender", readers.document(camera(), fixed=False))
        for data in scripts.blender_data(path)[1]["characters"]:
            for i, bone in enumerate(data["bones"][1:], 1):
                rest = np.subtract(bone["tail"], bone["head"])
                turns, stretch = np.array(data["turns"])[:, i], np.array(data["stretch"])[:, i, None]
                reach = np.einsum("tij,j->ti", turns, rest) * stretch
                self.close(np.array(data["heads"])[:, i] + reach, np.array(data["tails"])[:, i], 1e-4)

    def test_cuts_are_shot_markers(self):
        path = self.write("blender", readers.document())
        self.assertEqual(scripts.blender_data(path)[1]["cuts"], [6])


class BvhTest(Case):
    def files(self, doc):
        path = self.write("bvh", doc)
        self.assertEqual(path.suffix, ".zip")
        with zipfile.ZipFile(path) as archive:
            return {name: readers.Bvh(archive.read(name).decode()) for name in archive.namelist()}

    def test_one_file_per_character_with_fixed_bones(self):
        doc = readers.document()
        files = self.files(doc)
        self.assertEqual(sorted(files), ["P1.bvh", "P2.bvh"])
        bvh = files["P1.bvh"]
        self.assertEqual((bvh.count, round(1 / bvh.frame_time, 3)), (COUNT, 24))
        single = self.write("bvh", {**doc, "characters": doc["characters"][:1]})
        self.assertEqual(single.suffix, ".bvh")

    def test_a_changing_size_keeps_bone_lengths(self):
        bvh = self.files(readers.document())["P1.bvh"]
        lengths = [np.linalg.norm(at["spine"] - at["hip"]) for at in map(bvh.named, range(COUNT))]
        self.close(lengths, lengths[0], 1e-3)


class SpineTest(Case):
    def test_joints_project_onto_the_video(self):
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                doc = {**readers.document(fixed=fixed)}
                path = self.write("spine", doc)
                self.assertTrue(spine.Spine(path).json["skeleton"]["spine"].startswith("4.2"))
                readback.verify(doc, "spine", path)

    def test_one_skeleton_with_a_root_per_character(self):
        bones = spine.Spine(self.write("spine", readers.document())).json["bones"]
        self.assertEqual([b["name"] for b in bones if b.get("parent") == "root"], ["P1", "P2"])
        self.assertEqual(len({b["name"] for b in bones}), len(bones))
        only = spine.Spine(self.write("spine", readers.document(), character="P2")).json["bones"]
        self.assertEqual([b["name"] for b in only if b.get("parent") == "root"], ["P2"])


def with_absence(shot_camera):
    """6 fps, so half a second is 3 frames: P2 is gone for frames 4-9, P1 only for frame 1."""
    doc = readers.document(shot_camera and {**shot_camera, "fps": 6.})
    doc["fps"] = 6.
    doc["characters"][0]["present"][1] = False
    doc["characters"][1]["present"][4:10] = [False] * 6
    return doc


SHOWN = [True] * 4 + [False] * 6 + [True] * 2


class AbsenceTest(Case):
    def test_gltf_steps_the_character_scale(self):
        read = glb.Glb(self.write("gltf", with_absence(camera())))
        names = {node.get("name"): i for i, node in enumerate(read.json["nodes"])}
        frames = [0, 3, 3.9, 4, 5.5, 9.9, 10, 11]
        scale = read.value(names["P2"], "scale", np.array(frames) / 6, [1, 1, 1])
        self.close(scale, [[float(SHOWN[int(f)])] * 3 for f in frames], 1e-6)
        self.close(read.value(names["P1"], "scale", np.array([1 / 6]), [1, 1, 1]), [[1, 1, 1]], 1e-6)

    def test_spine_shrinks_the_character_to_nothing_in_one_step(self):
        doc = with_absence(None)
        frames = [1, 3, 3.9, 4, 7, 9.9, 10]
        at = spine.Spine(self.write("spine", doc)).world(np.array(frames) / 6)
        size = np.linalg.norm(at["P2_head"][0] - at["P2_hip"][0], axis=1)
        self.assertEqual([bool(v > 1) for v in size[1:]], [SHOWN[int(f)] for f in frames[1:]])
        self.assertGreater(np.linalg.norm(at["P1_head"][0][0] - at["P1_hip"][0][0]), 1)

    def test_blender_hides_the_armature(self):
        path = self.write("blender", with_absence(camera()))
        text = path.read_text(encoding="utf-8")
        first, second = scripts.blender_data(path)[1]["characters"]
        self.assertEqual((first["hidden"], second["hidden"]), ([], [[1, False], [5, True], [11, False]]))
        self.assertIn('keyframe_insert("hide_render"', text)

    def test_after_effects_hides_the_figure(self):
        first, second = scripts.ae_data(self.write("aftereffects", with_absence(None)))[1]
        # P1's absence is short: held, so drawn paler and never as a normal figure.
        self.assertEqual(first["opacity"]["values"], [100, 55, 100])
        self.close(second["opacity"]["times"], [0, 4 / 6, 10 / 6], 1e-9)
        self.assertEqual(second["opacity"]["values"], [100, 0, 100])

    def test_csv_has_a_visible_column(self):
        rows = tables.rows(self.write("csv", with_absence(None)))
        for row in rows:
            expected = SHOWN[int(row["frame"])] if row["character"] == "P2" else True
            self.assertEqual(row["visible"], str(int(expected)))

    def test_bvh_says_it_cannot_hide_anyone(self):
        self.assertIn("absent", registry()["bvh"].FORMAT["loses"])


class AfterEffectsTest(Case):
    def test_nulls_project_onto_the_video(self):
        for doc in self.documents():
            path = self.write("aftereffects", doc)
            readback.verify(doc, "aftereffects", path)
            names = [j["name"] for p in scripts.ae_data(path)[1] for j in p["joints"]]
            self.assertEqual(len(set(names)), len(names))
            self.assertIn("createPath", path.read_text(encoding="ascii"))


class CsvTest(Case):
    def test_one_row_per_frame_character_and_joint(self):
        for doc in self.documents():
            rows = tables.rows(self.write("csv", doc))
            self.assertEqual(len(rows), COUNT * 2 * 15)
            self.assertEqual("fov_y_deg" in rows[0], doc["camera"] is not None)
            people = {p["id"]: p for p in doc["characters"]}
            for row in rows:
                t, person = int(row["frame"]), people[row["character"]]
                self.close([float(row["pixel_x"]), float(row["pixel_y"])],
                           readers.pixels(person["positions"][row["joint"]][t]))
                self.close([float(row["screen_x"]), float(row["screen_y"])], person["positions"][row["joint"]][t], 1e-6)
                self.assertEqual(row["state"], person["states"][row["joint"]][t])
                self.assertEqual(row["shot"], "2" if t >= 6 else "1")


if __name__ == "__main__":
    unittest.main()

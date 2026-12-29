import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from demo.export_moho import rest_pose
from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.interchange import build, place, quality, schema
from clip2rig.interchange.export import registry
from tools import rig_qa

BONES = [["pelvis", "neck"], ["neck", "nose"], ["neck", "right_shoulder"], ["neck", "left_shoulder"],
         ["right_shoulder", "right_elbow"], ["left_shoulder", "left_elbow"], ["right_elbow", "right_front_paw"],
         ["left_elbow", "left_front_paw"], ["pelvis", "right_hip"], ["pelvis", "left_hip"], ["right_hip", "right_knee"],
         ["left_hip", "left_knee"], ["right_knee", "right_hind_paw"], ["left_knee", "left_hind_paw"]]
WIDTH, HEIGHT, COUNT = 1920, 1080, 12


def motion(scales=None, fixed=True):
    """The rest figure walking right, drawn at a per-frame size."""
    scales = np.ones(COUNT) if scales is None else scales
    frames = []
    for t, scale in enumerate(scales):
        joints = {name: {"x": 900 + 10 * t + x * 540 * scale, "y": 500 - y * 540 * scale, "status": "tracked"}
                  for name, (x, y) in rest_pose().items()}
        frames.append({"frame": t, "joints": joints, "available": True, "facing": 90., **({"scale": scale} if fixed else {})})
    frames[3]["joints"]["nose"]["status"] = "missing"
    return {"fps": 24., "width": WIDTH, "height": HEIGHT, "bones": BONES, "cuts": [6], "frames": frames,
            **({"referenceLengths": {}} if fixed else {})}


def camera(kinds=("planar", "full3d")):
    rng, shots = np.random.default_rng(5), []
    for index, kind in enumerate(kinds):
        start = index * 6
        frames = []
        for t in range(start, start + 6):
            if kind == "planar":
                pose = geometry.planar_to_camera(.05 * t, .02 * t, 1 + .1 * t, .03 * t, 40.)
            else:
                rotation = geometry.quat_from_matrix(geometry.matrix_from_euler(*rng.uniform(-.3, .3, 3)))
                pose = (rng.uniform(-.5, .5, 3) + [0, 0, 2.7], rotation, rng.uniform(35, 50))
            frames.append(camera_schema.frame_entry(t, *pose))
        shots.append(camera_schema.shot_entry(index, start, start + 6, kind, frames, confidence="high"))
    return camera_schema.document({"width": WIDTH, "height": HEIGHT, "fps": 24., "frameCount": COUNT}, shots)


def columns(doc):
    frames = [f for shot in doc["camera"]["shots"] for f in shot["frames"]]
    return [[f[key] for f in frames] for key in ("position", "rotation", "fovY")]


class DocumentTest(unittest.TestCase):
    def test_joints_are_neutral_screen_positions(self):
        doc = build.document([("P1", "Zoë", motion())])
        person = doc["characters"][0]
        self.assertEqual(person["joints"][0], {"name": "hips", "parent": None, "bone": "hip", "rest": [0., 0.]})
        self.assertFalse(any("paw" in joint["name"] for joint in person["joints"]))
        x, y = rest_pose()["pelvis"]
        np.testing.assert_allclose(person["positions"]["hips"][0], [(900 - 960) / 540 + x, (540 - 500) / 540 + y], atol=1e-4)
        self.assertEqual(person["states"]["head"][3], "missing")
        self.assertEqual(doc["cuts"], [6])

    def test_fixed_bones_are_rest_length_times_scale(self):
        scales = np.linspace(.5, 2, COUNT)
        person = build.document([("P1", None, motion(scales))])["characters"][0]
        rest = {j["name"]: np.array(j["rest"]) for j in person["joints"]}
        for joint in person["joints"][1:]:
            seen = np.linalg.norm(np.subtract(person["positions"][joint["name"]], person["positions"][joint["parent"]]), axis=1)
            np.testing.assert_allclose(seen, np.linalg.norm(rest[joint["name"]] - rest[joint["parent"]]) * scales, atol=1e-3)

    def test_measured_bones_have_scale_one(self):
        person = build.document([("P1", None, motion(np.linspace(1, 2, COUNT), fixed=False))])["characters"][0]
        self.assertEqual((person["boneLengths"], set(person["scale"])), ("measured", {1.}))

    def test_saved_document_loads_unchanged(self):
        doc = build.document([("P1", None, motion()), ("P2", None, motion())], camera())
        with tempfile.TemporaryDirectory() as folder:
            path = registry()["json"].export(doc, Path(folder) / "a.motion.json")
            self.assertEqual(schema.load(path), doc)

    def test_a_document_named_as_before_the_rename_is_read_and_keeps_its_hash(self):
        doc = build.document([("P1", None, motion())])
        former = {**doc, "format": "rig-studio.motion"}
        schema.validate(former)
        self.assertEqual(quality.checked_text(doc), quality.checked_text(former))

    def test_cuts_of_every_member_and_the_camera_are_kept(self):
        other = {**motion(), "cuts": [4]}
        self.assertEqual(build.document([("P1", None, motion()), ("P2", None, other)])["cuts"], [4, 6])
        self.assertEqual(build.document([("P2", None, other)], camera())["cuts"], [4, 6])

    def test_a_solver_that_gave_up_on_a_blend_does_not_make_a_cut(self):
        doc = camera()
        doc["shots"][0].update(kind="failed", frames=[], transition={"in": 0, "out": 2})
        doc["shots"][1]["transition"] = {"in": 1, "out": 0}
        made = build.document(camera=camera_schema.validate(doc))
        self.assertEqual(made["cuts"], [])
        self.assertEqual(made["transitions"], [{"frame": 6, "start": 4, "end": 7}])
        self.assertEqual(made["unsolved"], [{"start": 0, "end": 6}])
        self.assertEqual(camera_schema.scene_numbers(doc["shots"]), [1, 1])

    def test_a_blend_between_two_solved_cameras_stays_a_cut_and_is_named(self):
        doc = camera()
        doc["shots"][0]["transition"] = {"in": 0, "out": 2}
        made = build.document(camera=camera_schema.validate(doc))
        self.assertEqual((made["cuts"], made["transitions"]), ([6], [{"frame": 6, "start": 4, "end": 6}]))
        self.assertNotIn("unsolved", made)

    def test_a_hard_cut_into_an_unsolved_shot_is_still_a_cut(self):
        doc = camera()
        doc["shots"][0].update(kind="failed", frames=[])
        made = build.document(camera=camera_schema.validate(doc))
        self.assertEqual(made["cuts"], [6])
        self.assertNotIn("transitions", made)
        self.assertEqual(camera_schema.scene_numbers(doc["shots"]), [1, 2])

    def test_a_fade_out_of_a_blank_shot_keeps_its_cut(self):
        doc = camera()
        doc["shots"][0].update(kind="blank", frames=[], transition={"in": 0, "out": 2})
        doc["shots"][1].update(kind="failed", frames=[])
        self.assertEqual(build.document(camera=camera_schema.validate(doc))["cuts"], [6])

    def test_qa_with_another_camera_reads_its_boundaries_as_build_does(self):
        other = camera()
        other["shots"][0].update(kind="failed", frames=[], transition={"in": 0, "out": 2})
        with tempfile.TemporaryDirectory() as folder:
            motion_path = schema.save(build.document([("P1", None, {**motion(), "cuts": []})]), Path(folder) / "a.motion.json")
            camera_path = Path(folder) / "camera.json"
            camera_schema.save(other, camera_path)
            read = rig_qa.load_document(motion_path, camera_path)
        built = build.document([("P1", None, {**motion(), "cuts": []})], other)
        self.assertEqual({k: read.get(k) for k in ("cuts", "transitions", "unsolved")},
                         {k: built.get(k) for k in ("cuts", "transitions", "unsolved")})

    def test_wrong_transitions_and_unsolved_ranges_are_refused(self):
        good = build.document(camera=camera())
        for name, value in (("transitions", [{"frame": 6, "start": 7, "end": 8}]),
                            ("transitions", [{"frame": 6, "start": 4}]),
                            ("transitions", [{"frame": COUNT, "start": 4, "end": COUNT}]),
                            ("transitions", {}), ("unsolved", [{"start": 6, "end": 6}]),
                            ("unsolved", [{"start": 0, "end": COUNT + 1}]), ("unsolved", [{"start": 0.5, "end": 6}])):
            with self.subTest(name=name, value=value), self.assertRaises(schema.MotionError):
                schema.validate({**good, name: value})

    def test_camera_alone_is_a_document(self):
        self.assertEqual(build.document(camera=camera())["characters"], [])

    def test_broken_documents_are_refused(self):
        good = build.document([("P1", None, motion())])
        def broken(change):
            doc = copy.deepcopy(good); change(doc, doc["characters"][0]); return doc
        cases = {
            "format": lambda d, c: d.update(format="x"), "version": lambda d, c: d.update(version=9),
            "missing field": lambda d, c: d.pop("fps"), "short track": lambda d, c: c["scale"].pop(),
            "nan": lambda d, c: c["positions"]["head"].__setitem__(0, [float("nan"), 0]),
            "child first": lambda d, c: c["joints"].reverse(), "state": lambda d, c: c["states"]["head"].__setitem__(0, "?"),
            "same id": lambda d, c: d["characters"].append(c), "unsafe id": lambda d, c: c.update(id="../x"),
            "cut outside": lambda d, c: d.update(cuts=[COUNT]), "zero scale": lambda d, c: c["scale"].__setitem__(0, 0),
            "nothing": lambda d, c: d.update(characters=[])}
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(schema.MotionError):
                schema.validate(broken(change))


class PlaceTest(unittest.TestCase):
    def test_only_long_absences_hide_a_character(self):
        doc = build.document([("P1", None, motion())])
        for present, expected in (("111111111111", "111111111111"), ("110000111111", "110000111111"),
                                  ("110001111111", "111111111111"), ("000011110000", "000011110000"),
                                  ("000000000000", "000000000000")):
            person = {**doc["characters"][0], "present": [c == "1" for c in present]}
            shown = place.visible({**doc, "fps": 8.}, person)
            self.assertEqual("".join("1" if v else "0" for v in shown), expected)

    def test_world_points_project_back_onto_the_screen(self):
        doc = build.document([("P1", None, motion(np.linspace(.6, 1.5, COUNT)))], camera())
        person = doc["characters"][0]
        poses = columns(doc)
        world = place.world_points(doc, person, *poses)
        for t, pose in enumerate(zip(*poses)):
            np.testing.assert_allclose(geometry.project(world[t], *pose), place.screen_points(person)[t], atol=1e-9)
        np.testing.assert_allclose(world[:6, :, 2], 0, atol=1e-9)      # 2D shots: on the reference plane

    def test_a_person_keeps_their_size_in_the_world_of_a_3d_shot(self):
        doc = build.document([("P1", None, motion(np.linspace(.6, 1.5, COUNT)))], camera())
        world = place.world_points(doc, doc["characters"][0], *columns(doc))[6:]
        names = [j["name"] for j in doc["characters"][0]["joints"]]
        torso = np.linalg.norm(world[:, names.index("neck")] - world[:, names.index("hips")], axis=1)
        np.testing.assert_allclose(torso, torso[0], rtol=1e-3)


if __name__ == "__main__":
    unittest.main()

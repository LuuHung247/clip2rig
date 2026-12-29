"""The Moho adapter, checked by reading the .moho back: bone FK, then the layer
transform, then the camera of docs/camera/MOHO.md, compared in pixels at 1080p.
"""

import copy
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from demo.export_moho import rest_pose
from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.interchange import build, place, schema
from clip2rig.interchange.export import moho, registry
from clip2rig.pipeline import write_motion_project
from tests.test_camera_export import channel_at, moho_camera, read_project, rot
from tests.test_interchange import BONES, HEIGHT, WIDTH

COUNT = 24


def motion(size=1., x=700., growth=0., fixed=True, cuts=(6, 12, 18), count=COUNT):
    """The rest figure walking and waving, its size changing over time."""
    frames = []
    for t in range(count):
        scale = size * (1 + growth * t / count)
        pose = {name: np.array(value) for name, value in rest_pose().items()}
        swing = rot("z", .9 * math.sin(t / 3))[:2, :2]
        elbow = pose["right_elbow"]
        pose["right_front_paw"] = elbow + swing @ (pose["right_front_paw"] - elbow)
        joints = {name: {"x": x + 12 * t + px * 540 * scale, "y": 560 - py * 540 * scale, "status": "tracked"}
                  for name, (px, py) in pose.items()}
        frames.append({"frame": t, "joints": joints, "available": True, "facing": None,
                       **({"scale": scale} if fixed else {})})
    return {"fps": 24., "width": WIDTH, "height": HEIGHT, "bones": BONES, "cuts": list(cuts), "frames": frames,
            **({"referenceLengths": {}} if fixed else {})}


def camera():
    """Planar pan/zoom/roll, a failed shot, a travelling 3D shot and a tripod shot."""
    info = {"width": WIDTH, "height": HEIGHT, "fps": 24., "frameCount": COUNT}
    planar = [camera_schema.frame_entry(t, *geometry.planar_to_camera(.05 * t, .02 * t, 1 + .1 * t, .06 * t, 40.))
              for t in range(6)]
    def spatial(start, moving):
        frames = []
        for t in range(start, start + 6):
            u = t - start
            rotation = geometry.quat_from_matrix(rot("y", .5 + .1 * u) @ rot("x", -.3 + .04 * u) @ rot("z", .2 * u))
            position = (1 + .1 * u * moving, .4, 2.7 - .2 * u * moving)
            frames.append(camera_schema.frame_entry(t, position, rotation, 40 + u))
        return frames
    return camera_schema.document(info, [
        camera_schema.shot_entry(0, 0, 6, "planar", planar, confidence="high"),
        camera_schema.shot_entry(1, 6, 12, "failed"),
        camera_schema.shot_entry(2, 12, 18, "full3d", spatial(12, 1), confidence="medium"),
        camera_schema.shot_entry(3, 18, 24, "rotation", spatial(18, 0), confidence="medium")])


def bone_tips(bones, frame):
    tips, headings = [], []
    for bone in bones:
        parent = bone["parent"]
        heading = channel_at(bone["anim_angle"], frame)
        if parent < 0:
            position = channel_at(bone["anim_pos"], frame)
            base = np.array([position["x"], position["y"]])
        else:
            heading += headings[parent]
            base = tips[parent]
        length = bone["length"] * channel_at(bone["anim_scale"], frame)
        headings.append(heading)
        tips.append(base + length * np.array([math.cos(heading), math.sin(heading)]))
    return np.array(tips)


def layer_world(layer, frame):
    """translation + Ry Rx Rz @ scale @ point, the layer convention the adapter states."""
    values = {name: channel_at(layer["transforms"][name], frame) for name in
              ("translation", "scale", "rotation_x", "rotation_y", "rotation_z")}
    assert layer["origin"] == {"x": 0., "y": 0.}
    matrix = rot("y", values["rotation_y"]) @ rot("x", values["rotation_x"]) @ rot("z", values["rotation_z"])
    points = bone_tips(layer["skeleton"]["bones"], frame)
    points = np.c_[points, np.zeros(len(points))] * [values["scale"][k] for k in "xyz"]
    return points @ matrix.T + [values["translation"][k] for k in "xyz"]


def bone_layers(project):
    return [layer for layer in project["layers"] if layer["type"] == "BoneLayer"]


def errors(path, doc):
    """Pixel distance of every rendered joint from where the document saw it."""
    project = read_project(path)
    out = []
    for layer, person in zip(bone_layers(project), doc["characters"]):
        screen = place.screen_points(person)
        for t in range(doc["frameCount"]):
            position, matrix, fov = moho_camera(project["animated_values"], t + 1)
            local = (layer_world(layer, t + 1) - position) @ matrix
            seen = local[:, :2] / -local[:, 2:3] / math.tan(math.radians(fov) / 2)
            out.append(np.linalg.norm(seen - screen[t], axis=1).max() * 540)
    return np.array(out)


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def export(self, doc, name="out.moho", **options):
        return moho.export(doc, self.root / name, **options)


class NoCameraTests(Base):
    def test_registered_with_characters_and_camera(self):
        self.assertIs(registry()["moho"], moho)
        self.assertEqual(set(moho.FORMAT["carries"]), {"characters", "camera"})

    def test_one_character_equals_the_existing_fixed_export(self):
        data = motion(growth=.8, cuts=())
        old = read_project(write_motion_project(data, self.root / "old.moho", fixed=True, framing="video"))
        new = read_project(self.export(build.document([("P1", "A", data)])))
        (a,), (b,) = bone_layers(old), bone_layers(new)
        self.assertEqual(len(a["skeleton"]["bones"]), len(b["skeleton"]["bones"]))
        self.assertEqual(len(a["layers"]), len(b["layers"]))
        for one, two in zip(a["skeleton"]["bones"], b["skeleton"]["bones"]):
            self.assertEqual(one["parent"], two["parent"])
            self.assertAlmostEqual(one["length"], two["length"], delta=1e-4)
            for name in ("anim_pos", "anim_angle", "anim_scale"):
                self.assertEqual(one[name]["when"], two[name]["when"])
                flat = lambda v: np.array([list(x.values()) if isinstance(x, dict) else x for x in v])  # noqa: E731
                np.testing.assert_allclose(flat(one[name]["val"]), flat(two[name]["val"]), atol=1e-3)
        zoom = [p["animated_values"]["camera_zoom"] for p in (old, new)]
        self.assertEqual(zoom[0]["when"], zoom[1]["when"])
        np.testing.assert_allclose(zoom[0]["val"], zoom[1]["val"], atol=1e-4)
        self.assertEqual(old["project_data"]["end_frame"], new["project_data"]["end_frame"])

    def test_bones_are_named_for_the_moho_agent(self):
        layer, = bone_layers(read_project(self.export(build.document([("P1", "Zoë", motion())]))))
        self.assertEqual(layer["name"], "Zoë")
        names = [bone["name"] for bone in layer["skeleton"]["bones"]]
        self.assertEqual(names[:3], ["hip", "spine", "head"])
        self.assertIn("forearm_L", names)

    def test_several_characters_keep_their_own_size_and_bone_lengths(self):
        doc = build.document([("P1", "A", motion(.6, 400, growth=.5)), ("P2", "B", motion(1.3, 1100))])
        path = self.export(doc)
        project = read_project(path)
        self.assertEqual([l["name"] for l in bone_layers(project)], ["A", "B"])
        self.assertEqual(len(set(project["animated_values"]["camera_zoom"]["val"])), 1)
        for layer in bone_layers(project):
            for bone in layer["skeleton"]["bones"]:
                # One key, not one per frame that happens to read 1: an animator can then pose it.
                self.assertEqual(bone["anim_scale"]["val"], [1.])
        self.assertLess(errors(path, doc).max(), .5)

    def test_measured_bones_stretch(self):
        doc = build.document([("P1", "A", motion(growth=.5, fixed=False))])
        self.assertLess(errors(self.export(doc), doc).max(), .5)

    def test_cuts_are_steps_on_every_animated_channel(self):
        doc = build.document([("P1", "A", motion()), ("P2", "B", motion(.7, 1200))])
        project = read_project(self.export(doc))
        for layer in bone_layers(project):
            channels = [layer["transforms"]["scale"], *[b[n] for b in layer["skeleton"]["bones"][1:]
                                                        for n in ("anim_angle", "anim_scale")]]
            for channel in channels:
                if len(channel["when"]) == 1:        # constant: nothing to interpolate
                    continue
                modes = dict(zip(channel["when"], (i["im"] for i in channel["interp"])))
                self.assertEqual([modes[cut] for cut in doc["cuts"]], [3, 3, 3])
                self.assertEqual(modes[2], 0)

    def test_an_absent_character_is_hidden(self):
        data = motion()
        for frame in data["frames"][3:20]:
            frame["available"] = False
        keys = [layer["layer_effects"]["visibility"] for layer in
                bone_layers(moho.project_of(build.document([("P1", None, data), ("P2", None, motion())])))]
        self.assertEqual((keys[0]["when"], keys[0]["val"]), ([0, 4, 21], [True, False, True]))
        self.assertEqual({i["im"] for i in keys[0]["interp"]}, {3})
        self.assertEqual((keys[1]["when"], keys[1]["val"]), ([0], [True]))

    def test_without_vector_art_the_layer_is_empty(self):
        layer, = bone_layers(read_project(self.export(build.document([("P1", "A", motion())]), vector=False)))
        self.assertEqual(layer["layers"], [])

    def test_a_rest_pose_with_a_zero_length_bone_is_refused(self):
        doc = build.document([("P1", "A", motion())])
        doc["characters"][0]["joints"][1]["rest"] = [0., 0.]
        with self.assertRaises(schema.MotionError):
            self.export(doc)


class CameraTests(Base):
    def document(self):
        return build.document([("P1", "A", motion(.6, 400, growth=.8)), ("P2", "B", motion(1.3, 1100))], camera())

    def test_joints_land_on_the_screen_through_the_solved_camera(self):
        doc = self.document()
        error = errors(self.export(doc), doc)
        self.assertLess(error.max(), .5, np.round(error, 2))

    def test_the_solved_camera_is_the_only_camera(self):
        doc = self.document()
        project = read_project(self.export(doc))
        from clip2rig.camera.export import moho as camera_moho
        alone = camera_moho.make_project(doc["camera"])
        for name in ("camera_track", "camera_zoom", "camera_roll", "camera_pan_tilt", "timeline_markers"):
            self.assertEqual(project["animated_values"][name], alone["animated_values"][name], name)
        self.assertEqual(project["layers"][0]["name"], alone["layers"][0]["name"])

    def test_a_figure_stands_at_a_depth_in_3d_shots_and_on_the_plane_in_2d_ones(self):
        project = read_project(self.export(self.document()))
        for layer in bone_layers(project):
            np.testing.assert_allclose(layer_world(layer, 3)[:, 2], 0, atol=1e-4)
            sizes = [channel_at(layer["transforms"]["scale"], t)["x"] for t in range(13, 19)]
            np.testing.assert_allclose(sizes, sizes[0], rtol=1e-3)        # a person keeps their size
            self.assertGreater(abs(channel_at(layer["transforms"]["rotation_y"], 13)), .3)
            modes = dict(zip(layer["transforms"]["translation"]["when"],
                             (i["im"] for i in layer["transforms"]["translation"]["interp"])))
            self.assertEqual([modes[0], modes[6], modes[12], modes[18]], [3, 3, 3, 3])

    def test_a_camera_alone_is_exported(self):
        project = read_project(self.export(build.document(camera=camera())))
        self.assertEqual(bone_layers(project), [])
        self.assertEqual(project["project_data"]["end_frame"], COUNT)


if __name__ == "__main__":
    unittest.main()

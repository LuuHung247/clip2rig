"""Samples calculated by hand, checked on
the raw numbers inside every written file.

No expected number here comes from camera/geometry.py. The samples are written
there with a camera looking along +Z; ours looks along -Z, so a camera point
(1, 1, 4) is (1, 1, -4) here. Picture: 800 x 1200, vertical FOV 90, f = 600 px.
"""

import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from clip2rig.camera import geometry, schema as camera_schema
from clip2rig.interchange import readback, schema
from clip2rig.interchange.export import registry
from clip2rig.interchange.readback import bvh, glb, maths, moho, scripts, spine, tables

# The point projects to pixel (550, 450): screen units from the centre, y up.
SEEN = (.25, .25)
ZOOMED = (.375, .375)           # pixel (625, 375) once f has grown from 600 to 900
NARROW = 2 * math.degrees(math.atan(600 / 900))
# Pan 90 then tilt 90: Ry(+90) Rx(+90) as (w, x, y, z).
UP = (.5, .5, .5, -.5)


def person(positions, joints, scale=1., factors=None):
    """joints: [(name, parent, bone, rest)]; positions: one list of screen points per joint."""
    count = len(positions[0])
    names = [j[0] for j in joints]
    return {
        "id": "P1", "label": "A", "boneLengths": "fixed" if factors is None else "foreshortened",
        "joints": [{"name": n, "parent": p, "bone": b, "rest": list(rest)} for n, p, b, rest in joints],
        "positions": {n: [list(map(float, v)) for v in values] for n, values in zip(names, positions)},
        "states": {n: ["measured"] * count for n in names},
        "present": [True] * count, "scale": [scale] * count, "facing": [None] * count,
        **({"lengthFactors": factors} if factors is not None else {})}


def document(people, camera=None, size=(800, 1200), count=1):
    return schema.validate({
        "format": schema.FORMAT, "version": schema.VERSION, "source": "hand", "width": size[0], "height": size[1],
        "fps": 24., "frameCount": count, "cuts": [], "camera": camera, "characters": people})


def shot(position, frames=((90, (1, 0, 0, 0)),), kind="static"):
    """frames: [(fovY, rotation)] of one shot."""
    info = {"width": 800, "height": 1200, "fps": 24., "frameCount": len(frames)}
    entries = [camera_schema.frame_entry(t, position, rotation, fov) for t, (fov, rotation) in enumerate(frames)]
    return camera_schema.document(info, [camera_schema.shot_entry(0, 0, len(frames), kind, entries)])


ROOT = ("hips", None, "hip", (0, 0))
CHILD = ("spine", "hips", "spine", (0, .25))


def standing(points, camera):
    """A two-joint figure; `points` is where the root is seen on each frame."""
    child = [(x, y + .25) for x, y in points]
    return document([person([points, child], [ROOT, CHILD])], camera, count=len(points))


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def files(self, doc):
        """{format: path}, each one also read back against the document."""
        out = {}
        for key, adapter in registry().items():
            given = doc if "camera" in adapter.FORMAT["carries"] else {**doc, "camera": None}
            out[key] = Path(adapter.export(given, self.root / f"{key}{adapter.FORMAT['extension']}"))
            readback.verify(given, key, out[key])
        return out

    def close(self, got, want, tolerance=1e-3):
        np.testing.assert_allclose(np.asarray(got, float), want, rtol=0, atol=tolerance)

    # raw values -------------------------------------------------------

    def gltf_point(self, path, name, frame=0):
        read = glb.Glb(path)
        node = next(i for i, n in enumerate(read.json["nodes"]) if n.get("name") == name)
        return read.world(node, np.array([frame / 24]), {})[0, :3, 3]

    def moho_tips(self, path, frame=0):
        layer = next(la for la in moho.project(path)["layers"] if la["type"] == "BoneLayer")
        points, _shown = moho.layer_points(layer, np.array([frame + 1.]))
        return layer["skeleton"]["bones"], points[0]


class OwnMathTest(unittest.TestCase):
    """The reader's formulas and the exporters' formulas, each against the numbers."""

    def test_projection(self):
        camera = (np.zeros((1, 3)), np.eye(3)[None], np.array([90.]))
        self.assertTrue(np.allclose(maths.project(np.array([[[1., 1, -4]]]), camera), SEEN))
        self.assertTrue(np.allclose(geometry.project([1, 1, -4], (0, 0, 0), (1, 0, 0, 0), 90), SEEN))
        pixel = geometry.screen_to_pixels(SEEN, 800, 1200)
        self.assertTrue(np.allclose(pixel, (550, 450)))
        self.assertTrue(np.allclose(geometry.pixels_to_screen((550, 450), 800, 1200), SEEN))

    def test_rotation_order(self):
        up = np.array([0., 1, 0])
        right = maths.turn("y", math.pi / 2) @ maths.turn("x", math.pi / 2)
        other = maths.turn("x", math.pi / 2) @ maths.turn("y", math.pi / 2)
        self.assertTrue(np.allclose(right @ up, (1, 0, 0)))
        self.assertTrue(np.allclose(other @ up, (0, 0, 1)))
        for theirs in (geometry.matrix_from_euler(math.pi / 2, math.pi / 2, 0), geometry.matrix_from_quat(UP),
                       maths.quat_matrix(UP)):
            self.assertTrue(np.allclose(theirs @ up, (1, 0, 0)))


class ProjectionTest(Case):
    def test_a_portrait_picture(self):
        out = self.files(standing([SEEN], shot((0, 0, 4))))
        data, people, _cuts = scripts.ae_data(out["aftereffects"])
        self.close(data["positions"][0], (400, 600, -2400))
        self.close(data["zooms"][0], 600)
        self.close(people[0]["joints"][0]["positions"][0], (1000, 0, 0))
        camera, characters = scripts.blender_data(out["blender"])
        self.close(camera["positions"][0], (0, -4, 0))
        self.close(camera["lenses"][0], 12)
        self.close(characters["characters"][0]["heads"][0][0], (1, 0, 1))
        self.close(self.gltf_point(out["gltf"], "P1_hip"), (1, 1, 0))
        self.close(glb.Glb(out["gltf"]).json["cameras"][0]["perspective"]["yfov"], math.pi / 2)
        project = moho.project(out["moho"])
        self.close(list(project["animated_values"]["camera_track"]["val"][1].values()), (0, 0, 4))
        self.close(project["animated_values"]["camera_zoom"]["val"][1], 60 / 90)
        self.close(self.moho_tips(out["moho"])[1][0], (1, 1, 0))
        row = tables.rows(out["csv"])[0]
        self.close([row[k] for k in ("screen_x", "screen_y", "pixel_x", "pixel_y", "fov_y_deg", "tz")],
                   (.25, .25, 550, 450, 90, 4))
        # Spine is in pixels from the centre; BVH in 100 units per half picture height.
        self.close(spine.Spine(out["spine"]).world(np.zeros(1))["P1_hip"][0][0], (150, 150))
        self.close(bvh.Bvh(out["bvh"].read_text(encoding="utf-8")).positions()[0, 0], (25, 25, 0))
        self.close(schema.load(out["json"])["characters"][0]["positions"]["hips"][0], SEEN)


class TranslationTest(Case):
    def test_the_camera_stands_one_to_the_right(self):
        """World (2, 1, 0) from a camera at x = 1: the same picture. Taken off twice it would be u = 400."""
        out = self.files(standing([SEEN], shot((1, 0, 4))))
        data, people, _cuts = scripts.ae_data(out["aftereffects"])
        self.close(data["positions"][0], (1000, 600, -2400))
        self.close(people[0]["joints"][0]["positions"][0], (1600, 0, 0))
        camera, characters = scripts.blender_data(out["blender"])
        self.close(camera["positions"][0], (1, -4, 0))
        self.close(characters["characters"][0]["heads"][0][0], (2, 0, 1))
        self.close(self.gltf_point(out["gltf"], "P1_hip"), (2, 1, 0))
        self.close(self.moho_tips(out["moho"])[1][0], (2, 1, 0))
        self.close(tables.rows(out["csv"])[0]["tx"], 1)


class RotationTest(Case):
    def test_pan_then_tilt_keeps_its_order(self):
        """The camera's own up must point along world +x (the other order gives +z)."""
        out = self.files(standing([SEEN], shot((0, 0, 4), ((90, UP),), "rotation")))
        sign = lambda q: np.asarray(q, float) * np.sign(np.asarray(q, float)[np.argmax(np.abs(q))])  # noqa: E731
        node = next(n for n in glb.Glb(out["gltf"]).json["nodes"] if "camera" in n)
        self.close(sign(node["rotation"]), (.5, .5, -.5, .5), 1e-6)                    # (x, y, z, w)
        camera, _people = scripts.blender_data(out["blender"])
        half = math.sqrt(.5)
        self.close(sign(camera["rotations"][0]), (0, half, half, 0), 1e-6)             # z up
        self.close([tables.rows(out["csv"])[0][k] for k in ("qw", "qx", "qy", "qz")], UP, 1e-6)
        data = scripts.ae_data(out["aftereffects"])[0]
        self.close(scripts.ae_rotations(data["orientations"])[0] @ (0, -1, 0), (1, 0, 0), 1e-6)   # AE: up is -y
        view = moho.camera(moho.project(out["moho"]), np.array([1.]))
        self.close(view[1][0] @ (0, 1, 0), (1, 0, 0), 1e-6)


class ZoomTest(Case):
    def test_the_lens_grows_from_600_to_900(self):
        lens = ((90, (1, 0, 0, 0)), (NARROW, (1, 0, 0, 0)))
        out = self.files(standing([SEEN, ZOOMED], shot((0, 0, 4), lens)))
        data, people, _cuts = scripts.ae_data(out["aftereffects"])
        self.close(data["zooms"], (600, 900))
        self.close(people[0]["joints"][0]["positions"], [(1000, 0, 0)] * 2, .01)       # it stands still
        self.close(scripts.blender_data(out["blender"])[0]["lenses"], (12, 18))
        self.close(glb.Glb(out["gltf"]).json["cameras"][0]["extras"]["yfovRadians"],
                   (math.pi / 2, math.radians(NARROW)), 1e-5)
        self.close(moho.project(out["moho"])["animated_values"]["camera_zoom"]["val"][1:],
                   (60 / 90, 60 / NARROW), 1e-5)
        self.close([row["fov_y_deg"] for row in tables.rows(out["csv"]) if row["joint"] == "hips"], (90, NARROW))
        self.close(spine.Spine(out["spine"]).world(np.array([1 / 24]))["P1_hip"][0][0], (225, 225), .1)
        self.close(bvh.Bvh(out["bvh"].read_text(encoding="utf-8")).positions()[1, 0], (37.5, 37.5, 0))


class ForeshortenedTest(Case):
    """Rest A (0,0), B (0,4), C (3,4); size 1.5; AB shows half its length, BC all of it.
    A child that inherited its parent's factor would make BC 2.25 long instead of 4.5."""

    def test_a_child_keeps_its_own_length(self):
        joints = [("hips", None, "hip", (0, 0)), ("b", "hips", "spine", (0, 4)), ("c", "b", "neck", (3, 4))]
        seen = [(0, 0), (3, 0), (3, 4.5)]
        doc = document([person([[p] for p in seen], joints, 1.5, {"b": [.5], "c": [1.]})], size=(1920, 1080))
        out = self.files(doc)
        bones, tips = self.moho_tips(out["moho"])
        self.close([b["anim_scale"]["val"][min(1, len(b["anim_scale"]["val"]) - 1)] for b in bones[1:]], (.5, 1))
        # One person and no camera: the size 1.5 is Moho's camera zoom, not the bones. Moho's default
        # camera has a half angle of 15 degrees; 1.5 times larger has tan(half) 1.5 times smaller.
        self.close(moho.project(out["moho"])["animated_values"]["camera_zoom"]["val"][1],
                   30 / math.degrees(math.atan(math.tan(math.radians(15)) / 1.5)), 1e-5)
        self.close(tips[:, :2] * 1.5, seen)
        _camera, characters = scripts.blender_data(out["blender"])
        person_data = characters["characters"][0]
        self.close(person_data["stretch"][0][1:], (.75, 1.5))
        self.close(person_data["tails"][0][1:], [(3, 0, 0), (3, 0, 4.5)])
        world = spine.Spine(out["spine"]).world(np.zeros(1))
        # B is where BC starts. Spine keeps AB's own drawn length (rest x size) and moves the child along it.
        self.close([world["P1_neck"][0][0], world["P1_neck"][1][0]], [(1620, 0), (1620, 2430)], .01)
        read = bvh.Bvh(out["bvh"].read_text(encoding="utf-8"))
        by_name = dict(zip([j["name"] for j in read.joints], read.positions()[0]))
        self.close([by_name["spine"], by_name["neck"]], [(300, 0, 0), (300, 450, 0)])
        people = scripts.ae_data(out["aftereffects"])[1]
        self.close([j["positions"][0] for j in people[0]["joints"]],
                   [(960, 540, 0), (2580, 540, 0), (2580, -1890, 0)])
        for name, want in (("P1_spine", (3, 0, 0)), ("P1_neck", (3, 4.5, 0))):
            self.close(self.gltf_point(out["gltf"], name), want)

    def test_zipped_bvh_of_two_people_reads_the_same(self):
        doc = standing([SEEN], None)
        other = {**doc["characters"][0], "id": "P2"}
        path = registry()["bvh"].export({**doc, "characters": [doc["characters"][0], other]}, self.root / "two.bvh")
        with zipfile.ZipFile(path) as archive:
            read = bvh.Bvh(archive.read("P2.bvh").decode())
        self.close(read.positions()[0, 0], (25, 25, 0))


if __name__ == "__main__":
    unittest.main()

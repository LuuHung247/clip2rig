"""Every export is read back and its camera rebuilt with that format's own
conventions; random 3D points must land where geometry.project puts them.
The truth is built here, independently of the export helpers.
"""

import ast
import csv
import json
import math
import re
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from clip2rig.camera import geometry, schema
from clip2rig.camera.export import FORMATS, common, moho, moho_calibration

WIDTH, HEIGHT, FPS = 1920, 1080, 24.
ASPECT = WIDTH / HEIGHT
EXPORTERS = {f["key"]: f for f in FORMATS}


def rot(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def planar_frames():
    frames = []
    for n in range(20):
        planar = (.04 * n, -.02 * n, 1 + .03 * n, .025 * n)
        position, rotation, fov = geometry.planar_to_camera(*planar, 30.)
        frames.append(schema.frame_entry(n, position, rotation, fov, planar))
    return frames


def spatial_frames(start, count):
    """A full 3D move: more than a whole turn of pan, steep tilt, rolling."""
    frames = []
    for n in range(count):
        t = n / (count - 1)
        matrix = rot("y", math.radians(430 * t)) @ rot("x", math.radians(70 * math.sin(3 * t))) \
            @ rot("z", math.radians(130 * t))
        position = (2 * t, math.sin(4 * t) - 0., geometry.distance_for(30.) - 3 * t)
        frames.append(schema.frame_entry(start + n, position, geometry.quat_from_matrix(matrix), 30 + 25 * t))
    return frames


def document():
    info = {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frameCount": 55}
    points = [(.5, .4, 0.), (-.8, .1, -1.5), (.2, -.6, .7)]
    return schema.document(info, [
        schema.shot_entry(0, 0, 20, "planar", planar_frames(), confidence="high"),
        schema.shot_entry(1, 20, 25, "blank"),
        schema.shot_entry(2, 25, 55, "full3d", spatial_frames(25, 30), confidence="medium",
                          description={"size": "wide", "summary": "Camera circles"}, points=points)])


def truth(doc, shot=None):
    """[(position, quat, fov)] per video frame; a blank shot holds the last one."""
    cameras, last = [], None
    for entry in doc["shots"]:
        for n in range(entry["end"] - entry["start"]):
            if entry["frames"]:
                f = entry["frames"][n]
                last = (np.array(f["position"]), np.array(f["rotation"]), f["fovY"])
            cameras.append(last)
    if shot is None:
        return cameras
    return cameras[doc["shots"][shot]["start"]:doc["shots"][shot]["end"]]


def points_for(camera, seed):
    """Random world points in view of a camera, at random depths."""
    rng = np.random.default_rng(seed)
    position, quat, fov = camera
    screen = rng.uniform((-ASPECT, -1), (ASPECT, 1), (20, 2))
    depth = rng.uniform(.5, 8, (20, 1))
    local = np.hstack([screen / geometry.distance_for(fov), -np.ones((20, 1))]) * depth
    return position + local @ geometry.matrix_from_quat(quat).T


def projected(points, position, matrix, fov):
    local = (points - position) @ matrix
    return local[:, :2] / -local[:, 2:3] / math.tan(math.radians(fov) / 2)


# Readers: each returns [(position, camera-to-world matrix, fovY)] in our world.

def channel_at(channel, frame):
    when, val = channel["when"], channel["val"]
    i = max(k for k, w in enumerate(when) if w <= frame)
    value = val[i]
    if frame != when[i] and i + 1 < len(when) and channel["interp"][i]["im"] != 3:
        t = (frame - when[i]) / (when[i + 1] - when[i])
        if isinstance(value, dict):
            return {k: v + (val[i + 1][k] - v) * t for k, v in value.items()}
        return value + (val[i + 1] - value) * t
    return value


def moho_camera(values, frame):
    """The matrix lm_track_camera.lua builds: Rz(roll), Rx(-tilt), Ry(-pan), then
    inverted. Written out here so the exporter's own table is not the judge."""
    track = channel_at(values["camera_track"], frame)
    pan_tilt = channel_at(values["camera_pan_tilt"], frame)
    roll = channel_at(values["camera_roll"], frame)
    view = rot("z", roll) @ rot("x", -pan_tilt["x"]) @ rot("y", -pan_tilt["y"])
    fov = 60. / channel_at(values["camera_zoom"], frame)
    return np.array([track[k] for k in "xyz"]), view.T, fov


def read_project(path):
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("Project.mohoproj"))


def read_moho(path):
    project = read_project(path)
    end = project["project_data"]["end_frame"]
    return [moho_camera(project["animated_values"], k) for k in range(1, end + 1)]


def read_blender(path):
    literal = re.search(r"DATA = json\.loads\((.*)\)\n", path.read_text(encoding="utf-8")).group(1)
    data = json.loads(ast.literal_eval(literal))
    back = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    return [(back @ p, back @ geometry.matrix_from_quat(q),
             2 * math.degrees(math.atan(data["sensorHeight"] / 2 / lens)))
            for p, q, lens in zip(data["positions"], data["rotations"], data["lenses"])]


def read_glb(path):
    raw = path.read_bytes()
    magic, version, total = struct.unpack("<4sII", raw[:12])
    assert (magic, version, total) == (b"glTF", 2, len(raw))
    size = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + size]), raw[28 + size:]


def read_gltf(path):
    document_, binary = read_glb(path)

    def values(index):
        accessor = document_["accessors"][index]
        view = document_["bufferViews"][accessor["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        data = np.frombuffer(binary, "<f4", accessor["count"] * width, view["byteOffset"])
        return data.reshape(-1, width).astype(float)

    animation, cameras = document_["animations"][0], {}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        target = channel["target"]
        if "node" in target:
            number, key = document_["nodes"][target["node"]]["camera"], target["path"]
        else:
            pointer = target["extensions"]["KHR_animation_pointer"]["pointer"]
            number, key = int(pointer.split("/")[2]), "yfov"
        cameras.setdefault(number, {})[key] = values(sampler["output"])
    out = []
    for number in sorted(cameras):
        c = cameras[number]
        np.testing.assert_allclose(c["yfov"][:, 0], document_["cameras"][number]["extras"]["yfovRadians"],
                                   rtol=1e-6)
        out += [(p, geometry.matrix_from_quat(q[[3, 0, 1, 2]]), math.degrees(f))
                for p, q, f in zip(c["translation"], c["rotation"], c["yfov"][:, 0])]
    return out


def read_nuke(path):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    assert [int(r[0]) for r in rows] == list(range(1, len(rows) + 1))
    return [(np.array(r[1:4]), rot("y", math.radians(r[5])) @ rot("x", math.radians(r[4]))
             @ rot("z", math.radians(r[6])), r[7]) for r in rows]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [(np.array([float(r[k]) for k in ("tx", "ty", "tz")]),
             geometry.matrix_from_quat([float(r[k]) for k in ("qw", "qx", "qy", "qz")]),
             float(r["fov_y_deg"])) for r in rows]


def read_json(path):
    return [(p, geometry.matrix_from_quat(q), f) for p, q, f in truth(schema.load(path))]


def ae_data(path):
    return json.loads(re.search(r"var DATA = (.*);\n", path.read_text()).group(1))


class ExportCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.doc = Path(folder.name), document()

    def write(self, key, shot=None, **options):
        entry = EXPORTERS[key]
        return entry["export"](self.doc, self.folder / f"cam{entry['extension']}", shot, **options)

    def assert_same(self, cameras, shot=None, limit=.1):
        expected = truth(self.doc, shot)
        if shot == 1:
            expected = truth(self.doc)[20:25]
        self.assertEqual(len(cameras), len(expected))
        worst = 0.
        for n, (got, want) in enumerate(zip(cameras, expected)):
            points = points_for(want, n)
            a = geometry.screen_to_pixels(geometry.project(points, *want), WIDTH, HEIGHT)
            b = geometry.screen_to_pixels(projected(points, *got), WIDTH, HEIGHT)
            worst = max(worst, float(np.linalg.norm(a - b, axis=1).max()))
        self.assertLess(worst, limit)


class RoundTripTest(ExportCase):
    readers = {"moho": read_moho, "blender": read_blender, "gltf": read_gltf, "nuke": read_nuke,
               "csv": read_csv, "json": read_json}

    def test_whole_video_and_single_shots(self):
        for key, reader in self.readers.items():
            for shot in (None, 0, 2):
                with self.subTest(format=key, shot=shot):
                    self.assert_same(reader(self.write(key, shot)), shot)

    def test_after_effects_pixels(self):
        for shot in (None, 2):
            data = ae_data(self.write("aftereffects", shot))
            worst = 0.
            for n, want in enumerate(truth(self.doc, shot)):
                rx, ry, rz = (math.radians(v) for v in data["orientations"][n])
                matrix = rot("x", rx) @ rot("y", ry) @ rot("z", rz)
                points = points_for(want, n)
                in_ae = points * [1, -1, -1] * HEIGHT / 2 + [WIDTH / 2, HEIGHT / 2, 0]
                local = (in_ae - data["positions"][n]) @ matrix
                got = local[:, :2] / local[:, 2:3] * data["zooms"][n] + [WIDTH / 2, HEIGHT / 2]
                expected = geometry.screen_to_pixels(geometry.project(points, *want), WIDTH, HEIGHT)
                worst = max(worst, float(np.abs(got - expected).max()))
            self.assertLess(worst, .1)

    def test_every_format_is_listed_finite_and_handles_a_blank_shot(self):
        for entry in FORMATS:
            with self.subTest(format=entry["key"]):
                self.assertTrue(entry["label"] and entry["description"])
                path = self.write(entry["key"], 1)
                data = path.read_bytes()
                if data[:2] == b"PK":
                    data = zipfile.ZipFile(path).read("Project.mohoproj")
                self.assertNotIn(b"NaN", data)
                self.assertEqual(list(self.folder.glob("*.build")), [])

    def test_unknown_shot_is_refused(self):
        with self.assertRaises(schema.CameraError):
            self.write("nuke", 7)


class MohoProjectTest(ExportCase):
    def test_setup_frame_cuts_markers_and_no_spin(self):
        project = read_project(self.write("moho"))
        values = project["animated_values"]
        self.assertEqual(project["project_data"]["end_frame"], 55)
        self.assertEqual(values["camera_zoom"]["when"], list(range(56)))
        self.assertEqual(values["camera_zoom"]["val"][0], 2.)
        # The cut at video frame 25: the previous key holds, sub-frames included.
        self.assertEqual(moho_camera(values, 25.9)[2], moho_camera(values, 25)[2])
        for name in ("camera_roll", "camera_pan_tilt"):
            angles = values[name]["val"][26:]
            for a, b in zip(angles, angles[1:]):
                steps = [b[k] - a[k] for k in a] if isinstance(a, dict) else [b - a]
                self.assertLess(max(map(abs, steps)), math.radians(20))
        self.assertGreater(values["camera_pan_tilt"]["val"][55]["y"], math.tau)
        markers = values["timeline_markers"]
        self.assertEqual(markers["when"][1:], [1, 21, 26])
        self.assertIn("circles", markers["val"][3])

    def test_reference_groups_show_only_during_their_shot(self):
        project = read_project(self.write("moho"))
        groups = project["layers"][0]["layers"]
        self.assertEqual(len(groups), 3)
        for frame in (1, 20, 21, 26, 55):
            shown = [channel_at(g["layer_effects"]["visibility"], frame) for g in groups]
            self.assertEqual(shown, [1 <= frame < 21, 21 <= frame < 26, frame >= 26])
        points = [l for l in groups[2]["layers"] if l["name"].startswith("Point")]
        depths = [l["transforms"]["translation"]["val"][0]["z"] for l in points]
        self.assertEqual(depths, [0., -1.5, .7])
        # One closed outline per layer, the only mesh layout known to open in Moho.
        for layer in groups[2]["layers"]:
            self.assertEqual((len(layer["mesh"]["curves"]), len(layer["mesh"]["shapes"])), (1, 1))

    def test_point_cap(self):
        project = read_project(self.write("moho", 2, points_cap=2))
        names = [layer["name"] for layer in project["layers"][0]["layers"][0]["layers"]]
        self.assertEqual(sum(name.startswith("Point") for name in names), 2)

    def test_reduced_keys_stay_within_tolerance(self):
        path = self.write("moho", keys="reduced", tolerance=1.)
        keys = read_project(path)["animated_values"]["camera_track"]["when"]
        self.assertLess(len(keys), 45)
        for edge in (1, 20, 26, 55):
            self.assertIn(edge, keys)
        self.assert_same(read_moho(path), limit=2.)


class ConventionTest(ExportCase):
    def test_orbit_camera_script_keeps_looking_at_the_centre(self):
        """lm_orbitcamera.lua: track = (0, 0, r) turned by angle about Y, pan = angle."""
        for angle in (.3, 1.7, 4.):
            position = rot("y", angle) @ (0, 0, 2.)
            _, matrix, fov = moho.camera_of(position, 2., 0., 0., angle)
            screen = projected(np.zeros((1, 3)), position, matrix, fov)
            np.testing.assert_allclose(screen, [[0, 0]], atol=1e-9)

    def test_angles_survive_gimbal_lock(self):
        quats = [geometry.quat_from_matrix(rot("y", .4) @ rot("x", math.pi / 2) @ rot("z", .2 * n))
                 for n in range(4)]
        for row, quat in zip(common.euler_track(quats, "yxz"), quats):
            np.testing.assert_allclose(common.euler_matrix(row, "yxz"), geometry.matrix_from_quat(quat),
                                       atol=1e-6)

    def calibration(self, roll_sign, is_view):
        """A stand-in for the Lua script's output, using a matrix with a scale."""
        lua = (Path(__file__).parents[1] / "tools/moho/camera_calibration.lua").read_text(encoding="utf-8")
        table = lua.split("local PROBES = {")[1].split("\n}")[0]
        probes = [list(map(float, m.split(","))) for m in re.findall(r"\{([^}]*)\}", table)]
        lines = []
        for n, (tx, ty, tz, roll, tilt, pan) in enumerate(probes, 1):
            matrix = rot("y", pan) @ rot("x", tilt) @ rot("z", roll * roll_sign)
            track = np.array([tx, ty, tz])
            linear = 3 * matrix.T if is_view else 3 * matrix
            origin = -linear @ track if is_view else track
            numbers = [n, tx, ty, tz, 2, roll, tilt, pan]
            for point in np.vstack([np.zeros(3), np.eye(3)]):
                numbers += list(linear @ point + origin)
            lines.append(" ".join(f"{v:.7f}" for v in numbers))
        path = self.folder / "calibration.txt"
        path.write_text("\n".join(lines))
        return moho_calibration.solve(path)

    def test_calibration_recovers_the_convention_from_either_matrix(self):
        for is_view in (True, False):
            found = self.calibration(-1, is_view)
            self.assertEqual(found["convention"], moho.CONVENTION)
            self.assertEqual(found["matrix"], "view" if is_view else "camera")
        self.assertEqual(self.calibration(1, True)["convention"]["roll_sign"], 1)


if __name__ == "__main__":
    unittest.main()

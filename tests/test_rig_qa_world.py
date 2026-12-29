"""Owner of rig/camera faults, proven on a synthetic panning video: one error is
added to only the rig, only the camera, only the cut list or only the depth."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import geometry
from tests.test_rig_qa import BODY, raw_of
from tools import rig_qa, rig_qa_scene, rig_qa_world

WIDTH, HEIGHT, FPS, FRAMES, FOV = 640, 360, 24., 96, 40.
PAN = 2.   # pixels the picture moves left per frame


def scene():
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (HEIGHT // 4, (WIDTH + 400) // 4), np.uint8)
    return cv2.cvtColor(cv2.resize(noise, (WIDTH + 400, HEIGHT), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def standing():
    """A person standing still on the floor, so it moves with the background."""
    offsets = np.array([(dx, dy) for _p, dx, dy in BODY.values()], float)
    return np.stack([offsets + (420 - PAN * t, 220) for t in range(FRAMES)])


def plane_points():
    """Background points on the plane z = 0, in screen units of the first frame."""
    return [[x, y, 0.] for x in np.linspace(-1.2, 1.5, 10) for y in np.linspace(-.8, .8, 6)]


def camera(error=None, kind="planar"):
    frames = []
    for t in range(FRAMES):
        x = PAN * t / (HEIGHT / 2) + (error[t] if error is not None else 0.)
        position, rotation, fov = geometry.planar_to_camera(x, 0., 1., 0., FOV)
        frames.append({"frame": t, "valid": True, "position": list(position), "rotation": list(rotation),
                       "fovY": fov, "planar": {"x": x, "y": 0., "scale": 1., "roll": 0.}})
    return {"version": 1, "source": None, "width": WIDTH, "height": HEIGHT, "fps": FPS, "frameCount": FRAMES,
            "shots": [{"index": 0, "start": 0, "end": FRAMES, "kind": kind, "solver": None, "confidence": "high",
                       "quality": {}, "warnings": [], "gravity": None, "description": None, "points": plane_points(),
                       "frames": frames}]}


def document(served, cam, scale=None, cuts=()):
    screen = geometry.pixels_to_screen(served, WIDTH, HEIGHT)
    character = {
        "id": "P1", "label": "P1", "boneLengths": "measured",
        "joints": [{"name": n, "parent": p, "bone": None, "rest": [0., 0.]} for n, (p, _x, _y) in BODY.items()],
        "positions": {n: screen[:, k].tolist() for k, n in enumerate(BODY)},
        "states": {n: ["measured"] * FRAMES for n in BODY}, "present": [True] * FRAMES,
        "scale": list(scale) if scale is not None else [1.] * FRAMES, "facing": [None] * FRAMES}
    return {"format": "clip2rig.motion", "version": 1, "source": "test", "width": WIDTH, "height": HEIGHT,
            "fps": FPS, "frameCount": FRAMES, "cuts": list(cuts), "camera": cam, "characters": [character]}


class CameraCutTest(unittest.TestCase):
    def test_only_a_boundary_between_two_blank_shots_is_left_out(self):
        kinds = [(0, "full3d"), (10, "blank"), (20, "blank"), (30, "planar")]
        shots = [{"start": start, "kind": kind} for start, kind in kinds]
        camera = {"shots": shots}
        skip = set(rig_qa_world.title_card_cuts(camera))
        self.assertEqual(rig_qa_world.camera_cut_list(camera, skip), [10, 30])

    def test_a_declared_fade_counts_only_when_the_picture_changes(self):
        shots = [{"start": 0}, {"start": 20, "transition": {"in": 5, "out": 0}},
                 {"start": 40, "transition": {"in": 5, "out": 0}}]
        thumbs = np.zeros((60, 4, 4, 3), np.uint8)
        thumbs[15:] = np.linspace(0, 200, 11).astype(np.uint8)[np.minimum(np.arange(45), 10)][:, None, None, None]
        self.assertEqual(rig_qa_world.fade_cuts({"shots": shots}, thumbs), [20])


class ResidualTest(unittest.TestCase):
    def test_parallax_of_a_slowly_moving_camera_is_not_drift(self):
        points = np.array([[x, y, z] for x in (-1., 0., 1.) for y in (-.5, .5) for z in (-3., 0., 1.)])
        first, second = ({"position": p, "rotation": [1., 0., 0., 0.], "fovY": FOV}
                         for p in ([0., 0., 3.], [.012, 0., 3.]))
        a, b = (geometry.project(points, f["position"], f["rotation"], FOV) for f in (first, second))
        self.assertLess(rig_qa_scene.camera_residual("full3d", first, second, a, b), 1e-4)


class SpreadTest(unittest.TestCase):
    """A moving thing with most of the points, in one corner of the picture, does
    not outvote the still scenery around it."""

    def test_a_crowd_of_points_on_one_thing_is_not_the_background(self):
        rng = np.random.default_rng(4)
        scenery = rng.uniform((-1.6, -.9), (1.6, .9), (40, 2))
        thing = rng.uniform((.5, -.4), (.9, 0.), (120, 2))
        still = {"planar": {"x": 0., "y": 0., "scale": 1., "roll": 0.}}
        a = np.r_[scenery, thing]
        b = np.r_[scenery, thing + (.2, 0.)]
        self.assertLess(rig_qa_scene.camera_residual("planar", still, still, a, b), 1e-6)


class OverlayTest(unittest.TestCase):
    def test_a_logo_is_dropped_and_the_moving_picture_stays(self):
        rng = np.random.default_rng(2)
        logo = rng.uniform((40, 40), (180, 70), (40, 2))
        wall = rng.uniform((300, 200), (900, 600), (20, 2))
        pairs = [(6 * k, 6 * k + 6, np.r_[logo, wall], np.r_[logo, wall + (60, 0)]) for k in range(4)]
        for _start, _end, a, b in rig_qa_scene.without_overlays(pairs):
            self.assertEqual(len(a), 20)
            self.assertGreater(np.linalg.norm(b - a, axis=1).min(), 50)


class CaptionTest(unittest.TestCase):
    """A caption over flat walls has most of the corners of the picture. It does
    not move with the camera, so it must not be tracked as background."""

    def test_a_right_camera_under_a_caption_is_not_drift(self):
        width, height, count, pan = 960, 540, 72, 6
        rng = np.random.default_rng(5)
        world = cv2.GaussianBlur(rng.normal(120, 14, (height, width + pan * count)).astype(np.float32), (0, 0), 6)
        for y in (60, 200, 330):
            world[y:y + 12] = 100
        for x in range(150, world.shape[1], 260):
            world[:, x:x + 10] = 142
        for x, y in rng.integers(0, (world.shape[1], height), (60, 2)):
            cv2.circle(world, (int(x), int(y)), 3, 134, -1)
        world = np.clip(world, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "v.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24., (width, height))
            for t in range(count):
                frame = world[:, pan * t:pan * t + width].copy()
                for row, text in ((450, "2024 TIANMEN MOUNTAIN LADDER PARKOUR FINAL DAY"),
                                  (492, "MORE THAN SEVENTY RUNNERS ON NINE HUNDRED STEPS"),
                                  (525, "BROADCAST LIVE FROM HUNAN PROVINCE EVERY EVENING")):
                    cv2.putText(frame, text, (40, row), cv2.FONT_HERSHEY_DUPLEX, 1.0, 250, 2)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
            writer.release()
            doc = {"cuts": [], "fps": 24., "frameCount": count}
            serial = type("Serial", (), {"map": staticmethod(lambda f, jobs: [f(j) for j in jobs])})
            _seen, _steps, pairs, *_rest = rig_qa.look_at_video(serial, doc, video, [], list(range(count)), 0)
        middle = geometry.pixels_to_screen(np.array([[width / 2, height / 2]]), width, height)[0]
        moved = [geometry.pixels_to_screen(np.array([[width / 2 + pan * t, height / 2]]), width, height)[0] - middle
                 for t in range(count)]
        frames = [{"frame": t, "valid": True, "planar": {"x": float(m[0]), "y": float(m[1]), "scale": 1., "roll": 0.}}
                  for t, m in enumerate(moved)]
        camera = {"shots": [{"index": 0, "kind": "planar", "start": 0, "frames": frames}]}
        drift = rig_qa_scene.drift(camera, pairs, [], (width, height), count)
        self.assertGreater(np.isfinite(drift).mean(), .7)
        self.assertLess(np.nanmax(drift), rig_qa_world.CAMERA_DRIFT)


class MovingThingsTest(unittest.TestCase):
    """People and props without a rig can carry most of the background points."""

    def test_points_on_a_detected_person_are_left_out_of_a_video_without_rigs(self):
        a = np.array([[10., 10], [500, 300], [900, 500]])
        detections = [(0, np.array([[400., 200, 600, 400]]), np.array([.9]))]
        (_s, _e, kept, moved), = rig_qa_scene.without_people([(0, 6, a, a + 1)], detections)
        np.testing.assert_array_equal(kept, a[[0, 2]])
        np.testing.assert_array_equal(moved, a[[0, 2]] + 1)


class UnmeasuredTest(unittest.TestCase):
    def test_a_long_stretch_nothing_compared_asks_a_short_one_is_noted_blank_is_not(self) -> None:
        drift = np.zeros(120)
        drift[10:40] = drift[50:55] = drift[60:90] = np.nan
        camera = {"shots": [{"kind": "planar", "frames": [{"frame": t} for t in range(60)]},
                            {"kind": "blank", "frames": [{"frame": t} for t in range(60, 120)]}]}

        found = rig_qa_world.camera_unmeasured(drift, camera, np.zeros(120, int), 24.)

        self.assertEqual([(f["check"], f["start"], f["end"], f["severity"], f["owner"]) for f in found],
                         [("camera_unmeasured", 10, 39, "medium", "camera"),
                          ("camera_unmeasured", 50, 54, "low", "camera")])


class OwnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.video = Path(cls.folder.name) / "v.mp4"
        writer = cv2.VideoWriter(str(cls.video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        world = scene()
        for t in range(FRAMES):
            shift = np.float32([[1, 0, -PAN * t], [0, 1, 0]])
            writer.write(cv2.warpAffine(world, shift, (WIDTH, HEIGHT)))
        writer.release()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def report(self, doc, truth=None):
        folder = Path(self.folder.name) / self.id().rsplit(".", 1)[-1]
        folder.mkdir()
        (folder / "motion.json").write_text(json.dumps(doc))
        raw = {**raw_of(standing() if truth is None else truth), "fps": FPS, "cuts": []}
        (folder / "rig.json").write_text(json.dumps(raw))
        return rig_qa.run(folder / "motion.json", self.video, folder / "out", [folder / "rig.json"], workers=1)

    def owners(self, report, *checks):
        return {f["owner"] for f in report["findings"] if f["check"] in checks and f["severity"] != "low"}

    def test_clean_input_has_no_world_findings(self):
        report = self.report(document(standing(), camera()))
        for check in ("foot_slide", "world_jump", "reprojection", "camera_drift", "cut_mismatch", "mismatch"):
            self.assertEqual(self.owners(report, check), set(), check)

    def test_fault_only_in_the_rig(self):
        served = standing()
        served[:, :, 0] += np.clip(np.arange(FRAMES) - 30, 0, 40)[:, None] * 4.
        report = self.report(document(served, camera()))
        self.assertEqual(self.owners(report, "foot_slide"), {"rig"})
        self.assertEqual(self.owners(report, "camera_drift"), set())

    def test_fault_only_in_the_camera(self):
        error = np.clip(np.arange(FRAMES) - 30, 0, 40) * .02
        report = self.report(document(standing(), camera(error)))
        drift = next(s for s in report["strips"] if s["check"] == "camera_drift")
        # The pins of the wrong camera leave the background they started on.
        self.assertGreater(max(g for g in drift["pin_gap_px"] if g is not None), 4)
        self.assertEqual(self.owners(report, "camera_drift"), {"camera"})
        self.assertEqual(self.owners(report, "foot_slide"), {"camera"})

    def test_fault_only_in_the_cut_list(self):
        served = standing()
        served[50:, :, 0] += 150
        report = self.report(document(served, camera(), cuts=[50]))
        self.assertIn("integration", self.owners(report, "cut_mismatch"))
        # The listed cut is not in the video, so it does not hide the jump.
        self.assertTrue(any(f["check"] == "root_jump" for f in report["findings"]))

    def test_right_alone_and_wrong_together(self):
        """A 3D shot places the figure by its size; a wrong size moves it in depth."""
        scale = 1. + np.clip(np.arange(FRAMES) - 30, 0, 40) * .02
        report = self.report(document(standing(), camera(kind="rotation"), scale))
        self.assertEqual(self.owners(report, "foot_slide"), {"integration"})


if __name__ == "__main__":
    unittest.main()

"""A film camera that travels: followed where the background and the people bear it out."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.motion3d import film, travel, world
from tests import motion3d_fake as fake
from tests.test_motion3d_files import saved, write
from tools import motion3d

FRAMES, UNIT = 60, 200.          # cm per unit of the made-up solve


def person(places, job, area):
    """A reading whose mask is a block that fills `area` of the picture, apart from the other person's."""
    raw = fake.raw(places, job=job)
    wide, left = int(round(area * 90 * 160 / 80)), 2 if job == "one" else 100
    raw["masks"][:, 5:85, left:left + wide] = True
    return raw


def moving_shot(folder, unit=UNIT, stand=(0, 4), areas=(.1,)):
    """A camera that slides 1.2 m to the right past a person who stands still."""
    slide = np.linspace(0, 1.2, FRAMES)       # metres
    raw = person(np.c_[stand[0] - slide, np.full(FRAMES, stand[1])], "one", areas[0])
    others = {f"P{i + 2}": person(np.c_[stand[0] - slide, np.full(FRAMES, 2 * stand[1])], f"{i}", area)
              for i, area in enumerate(areas[1:])}       # twice as far off as the one the solve measured from
    raws = saved(folder, P1=raw, **others)
    random = np.random.default_rng(0)
    # a wall behind and, under the person's feet, the floor they stand on
    scatter = np.concatenate([random.uniform([-4, -1.4, -14], [5, 2, -5], (150, 3)),
                              random.uniform([-.8, -1.41, -stand[1] - .1], [.8, -1.39, -stand[1] + .1], (60, 3))])
    background = np.stack([film.pixels(scatter - [s, 0, 0], 2 * np.degrees(np.arctan(360 / fake.FOCAL)),
                                       fake.WIDTH, fake.HEIGHT) for s in slide])
    moved = np.zeros((FRAMES, len(raws), 2, 3, 2))        # the patches under the feet go where the feet go
    for side, points in enumerate(((13, 15, 17), (14, 18, 20))):
        moved[:-1, 0, side] = np.diff(raw["kp2d"][:, list(points)], axis=0)
    np.savez(Path(folder) / "film.npz", background=background, moved=moved,
             followed=np.ones((FRAMES, len(raws), 2, 3), bool), people=list(raws), stamp=film_stamp(raws))
    document = fake.camera((0, FRAMES))
    document["shots"][0]["kind"] = "full3d"
    away = 4 * 100 / unit                      # the camera's distance to the subject, in the solve's units
    for t, frame in enumerate(document["shots"][0]["frames"]):
        frame["position"] = [float(slide[t]) * 100 / unit, 0, float(away)]
    return raws, document, background


def film_stamp(raws):
    import json
    return json.dumps(film.stamp(raws))


class Travel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        motion3d._FILMS.clear()

    def test_the_path_explains_a_background_that_turning_cannot(self):
        _, document, background = moving_shot(self.folder)
        still = np.tile(np.eye(3), (FRAMES, 1, 1))
        path = np.array([f["position"] for f in document["shots"][0]["frames"]]) - [0, 0, 2]
        fov = np.full(FRAMES, document["shots"][0]["frames"][0]["fovY"])
        turning = film.residual(background, still, fov, fake.WIDTH, fake.HEIGHT, 30, range(FRAMES))
        moving = travel.background_off(background, still, path, fov, fake.WIDTH, fake.HEIGHT, 30, range(FRAMES))
        self.assertGreater(turning, 20)
        self.assertLess(moving, 1)

    def test_the_person_stays_where_they_stand_while_the_camera_moves(self):
        _, document, _ = moving_shot(self.folder)
        result = write(self.folder, document)[0]
        entry = result["cameraChoice"][0]
        self.assertEqual(entry["chosen"], "travelling")
        self.assertAlmostEqual(entry["travel"]["cmPerUnit"], UNIT, delta=UNIT * .1)
        self.assertEqual(entry["travel"]["how"], world.FITTED)
        across = np.array([view["position"][0] for view in result["frames"]])
        self.assertAlmostEqual(np.ptp(across), 120, delta=12)
        from clip2rig.motion3d import bvh
        hips = bvh.read((Path(self.folder) / "out" / "c-P1.bvh").read_text())["root"]
        self.assertLess(np.ptp(hips[:, 0]), 6)

    def test_a_path_of_unknown_length_keeps_the_camera_held(self):
        _, document, _ = moving_shot(self.folder)
        with mock.patch.object(world, "UNKNOWN_UNIT", 0.):
            result = write(self.folder, document)[0]
        entry = result["cameraChoice"][0]
        self.assertEqual((entry["chosen"], entry["verdict"]), ("held", world.UNDETERMINED))
        self.assertIsNone(entry["travel"].get("cmPerUnit"))
        self.assertLess(np.ptp([view["position"] for view in result["frames"]], axis=0).max(), 1e-6)

    def test_a_camera_held_after_all_keeps_nothing_of_the_solve(self):
        _, document, _ = moving_shot(self.folder)
        frames = document["shots"][0]["frames"]
        for t, frame in enumerate(frames):
            half = np.radians(t / 4) / 2
            frame.update(rotation=[np.cos(half), 0, np.sin(half), 0], valid=not 20 <= t < 30, fovY=frame["fovY"] - 10)
        record = [{"shot": 0, "range": [0, FRAMES - 1], "solveKind": "full3d", "solveConfidence": "high",
                   "chosen": "travelling", "turned": False, "verdict": "",
                   "backgroundOffPx": {"held": 50., "solved": 60., "travel": 1.}}]
        with mock.patch.object(world, "UNKNOWN_UNIT", 0.), \
                mock.patch.object(motion3d, "choose", lambda *_: ({0}, record)):
            result = write(self.folder, document)[0]
        self.assertEqual([span["source"] for span in result["camera"]], ["held"])
        for key in ("target", "position", "fovY"):
            self.assertLess(np.ptp([view[key] for view in result["frames"]], axis=0).max(), 1e-6, key)


if __name__ == "__main__":
    unittest.main()

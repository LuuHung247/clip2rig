"""What a third reading of the 3D export found."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.motion3d import bvh, document, shared, skeleton, stage
from tests.test_motion3d_shared import FLAG, build, on_one_body, person
from tests.test_motion3d_stage import FPS, T, body, clip
from tools import motion3d_read

index = skeleton.NAMES.index


def turn(axis, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]] if axis == "x" else [[c, -s, 0], [s, c, 0], [0, 0, 1]])


class SharedPerFrame(unittest.TestCase):
    """Flagged frames on which the job has the two apart are not the stretch's to settle."""

    def two(self, wrong):
        """Frames 10-19 both on P2's body; 20-23 the job has them apart and `wrong`'s reading alone is
        on the other's body."""
        one, two = person([(-1, 4)] * 30), person([(1, 4)] * 30, "two")
        raws = {"P1": one, "P2": two}
        own = {who: {k: raw[k].copy() for k in ("served", "kp2d", "points", "cam_t")} for who, raw in raws.items()}
        on_one_body(one, two, range(10, 20))
        for who, raw in raws.items():
            for key in ("served", "kp2d", "points", "cam_t"):
                raw[key][20:24] = own[who][key][20:24]
        other = "P2" if wrong == "P1" else "P1"
        for key in ("kp2d", "points", "cam_t"):
            raws[wrong][key][20:24] = own[other][key][20:24]
        raws[wrong]["why"][20:24], raws[wrong]["doubt"][20:24] = FLAG, True
        with mock.patch.object(shared, "owner", lambda *a: (0, shared.CONTINUITY)):
            return build(raws)

    def check(self, wrong, right):
        bodies, record = self.two(wrong)
        self.assertEqual(list(bodies[wrong]["kind"][20:24]), ["fitted"] * 4)
        self.assertEqual(list(bodies[right]["kind"][20:24]), ["read"] * 4)
        self.assertEqual([s["range"] for s in record], [[10, 19]])

    def test_the_owners_own_wrong_reading_is_not_taken_as_read(self):
        self.check("P1", "P2")

    def test_the_others_own_joints_are_still_fitted(self):
        self.check("P2", "P1")

    def test_a_conflict_with_a_third_person_stays_out_of_this_pair(self):
        one, two = person([(0, 4)] * 30), person([(0, 4)] * 30, "two")
        three = person([(0, 4)] * 30, "three")       # the job has all three in one place
        three["kp2d"][:], three["cam_t"][:, 0] = three["kp2d"] + 300, 1     # read elsewhere, and rightly
        on_one_body(one, two, range(10, 20))
        _, record = build({"P1": one, "P2": two, "P3": three})
        self.assertEqual([{s["owner"], s["other"]} for s in record], [{"P1", "P2"}])


class Zoom(unittest.TestCase):
    def test_readings_at_half_the_focal_length_measure_the_same_path(self):
        import json
        import tempfile
        from pathlib import Path
        from tests.test_motion3d_files import write
        from tests.test_motion3d_travel import UNIT, film_stamp, moving_shot
        from tools import motion3d
        with tempfile.TemporaryDirectory() as folder:
            motion3d._FILMS.clear()
            raws, solved, _ = moving_shot(folder)
            path = Path(folder) / "P1.npz"
            raw = dict(np.load(path))
            meta = json.loads(str(raw["meta"]))
            meta["focal"] /= 2
            raw["meta"], raw["cam_t"][:, 2] = json.dumps(meta), raw["cam_t"][:, 2] / 2
            np.savez(path, **raw)
            seen = dict(np.load(Path(folder) / "film.npz"))
            seen["stamp"] = film_stamp({"P1": motion3d.load(path)})
            np.savez(Path(folder) / "film.npz", **seen)
            result = write(folder, solved)[0]
        entry = result["cameraChoice"][0]
        self.assertEqual(entry["chosen"], "travelling", entry)
        self.assertAlmostEqual(entry["travel"]["cmPerUnit"], UNIT, delta=UNIT * .1)
        self.assertAlmostEqual(np.ptp([v["position"][0] for v in result["frames"]]), 120, delta=12)


class Subject(unittest.TestCase):
    """The unit of the path is read off the one the solve measured from."""

    def run_two(self, areas):
        import tempfile
        from tests.test_motion3d_files import saved, write
        from tests.test_motion3d_travel import UNIT, moving_shot
        from tools import motion3d
        with tempfile.TemporaryDirectory() as folder:
            motion3d._FILMS.clear()
            _, solved, _ = moving_shot(folder, areas=areas)
            return write(folder, solved)[0]["cameraChoice"][0], UNIT

    def test_a_second_person_further_off_does_not_move_the_length(self):
        entry, unit = self.run_two((.1, .03))
        self.assertAlmostEqual(entry["travel"]["cmPerUnit"], unit, delta=unit * .1)

    def test_a_solve_with_no_subject_to_measure_from_is_measured_by_the_feet(self):
        entry, unit = self.run_two((0, 0))
        self.assertAlmostEqual(entry["travel"]["cmPerUnit"], unit, delta=unit * .1)


class Floor(unittest.TestCase):
    def pose(self, seed):
        """Sitting and lying poses, some of them into the floor."""
        random = np.random.default_rng(seed)
        one = body(0.)
        for t in range(T):
            lying = t % 2
            one["turns"][t, 0] = turn("x", -90 + random.uniform(-25, 25)) if lying else turn("x", 0)
            for side in ("Left", "Right"):
                one["turns"][t, index(side + "UpLeg")] = turn("x", random.uniform(-110, 40))
                one["turns"][t, index(side + "Leg")] = turn("x", random.uniform(0, 140))
            one["root"][t, 1] = random.uniform(-10, 25)
        return one

    def test_no_joint_of_a_sitting_or_lying_body_stays_under_the_floor(self):
        for seed in range(4):
            moved = stage.apply(self.pose(seed), np.full(T, -1), np.ones(T, bool), None, FPS)[0]
            at = bvh.forward(skeleton.PARENTS, moved["offsets"], moved["root"], moved["turns"])[0]
            self.assertGreater(at[..., 1].min(), -.01)

    def stands(self, height):
        return stage.settle(clip(height), np.zeros(T, int), np.ones(T, bool), None, FPS, 50.)[2]

    def test_a_stand_pulled_down_or_up_to_the_floor_is_on_record(self):
        for height, done in ((30., stage.LOWERED), (-20., stage.RAISED_UP), (100., stage.KEPT)):
            entry = self.stands(np.full(T, height))[0]
            self.assertEqual((entry["range"], entry["heightCm"], entry["done"]), ([0, T - 1], height, done))

    def test_a_stand_too_short_to_know_is_said_to_go_with_its_neighbours(self):
        height = np.where((np.arange(T) >= 80) & (np.arange(T) < 90), 120., 0.)
        self.assertEqual([e["done"] for e in self.stands(height)][1], stage.UNKNOWN)


def staged(people, fps=FPS, unposed=()):
    """document.staged of bodies {who: (body, anchors (T,))}."""
    bodies, torso = {}, {}
    for who, (one, anchors) in people.items():
        kind = np.full(T, "needsPose" if who in unposed else "read", object)
        bodies[who] = {**one, "kind": kind, "contact": anchors, "rests": {}}
        torso[who] = 150.
    views = [{"position": [0, 100, 600], "target": [0, 100, 0], "up": [0, 1, 0], "fovY": 40.}] * T
    return document.staged(bodies, views, (1280, 720), fps, [(0, T)], torso)[1]


def standing(rest_y, frames=slice(None), x=0.):
    one = body(rest_y)
    one["root"][:, 0] = x
    anchors = np.full(T, -1)
    anchors[frames] = index("LeftToeBase")
    return one, anchors


class Verdict(unittest.TestCase):
    def test_a_well_borne_out_correction_is_usable(self):
        record = staged({"P1": standing(8.)})["P1"]
        self.assertEqual([(v["range"], v["usable"]) for v in record["verdict"]], [([0, T - 1], True)])
        self.assertEqual(record["standFrames"], T)

    def test_a_long_move_on_few_standing_frames_is_not(self):
        record = staged({"P1": standing(30., slice(10))})["P1"]
        self.assertFalse(record["verdict"][0]["usable"])
        self.assertIn("10 standing frames", record["verdict"][0]["why"])

    def test_a_pose_bent_far_off_the_picture_is_not(self):
        one = body(0.)
        one["offsets"][index("RightFoot")] = [0, -100, -1]     # that leg reaches 55 cm under the floor
        record = staged({"P1": (one, np.full(T, -1))})["P1"]
        self.assertFalse(record["verdict"][0]["usable"])
        self.assertIn("off the film", record["verdict"][0]["why"])

    def test_a_stand_of_unknown_height_is_not(self):
        one, anchors = standing(0.)
        one["root"][80:90, 1] += 120
        record = staged({"P1": (one, anchors)})["P1"]
        self.assertFalse(record["verdict"][0]["usable"])
        self.assertEqual(record["standFrames"], T - 10)

    def usable(self, one, two):
        record = staged({"P1": one, "P2": two})
        return [record[who]["verdict"][0]["usable"] for who in ("P1", "P2")]

    def test_of_two_who_touch_and_are_parted_the_one_moved_stays_with_the_film(self):
        self.assertEqual(self.usable(standing(0.), standing(30., x=25.)), [True, False])
        self.assertEqual(self.usable(standing(30.), standing(0., x=25.)), [False, True])
        self.assertEqual(self.usable(standing(30.), standing(0., x=300.)), [True, True])

    def test_two_moved_opposite_ways_both_stay_with_the_film(self):
        self.assertEqual(self.usable(standing(30.), standing(-25., x=25.)), [False, False])


class Video(unittest.TestCase):
    class Short:
        def __init__(self, count):
            self.left = count

        def read(self):
            self.left -= 1
            return self.left >= 0, self.left

    def test_a_video_that_ends_early_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "ends at frame 5"):
            list(motion3d_read.pictures_of({"P1": self.Short(9), "P2": self.Short(5)}, 8))
        self.assertEqual(len(list(motion3d_read.pictures_of({"P1": self.Short(8)}, 8))), 8)


if __name__ == "__main__":
    unittest.main()

"""What tools/motion3d.py reads and writes: film evidence, people, jobs."""

import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.motion3d import film, world
from tests import motion3d_fake as fake
from tools import motion3d


def saved(folder, **people):
    for who, raw in people.items():
        np.savez(Path(folder) / f"{who}.npz", **{**raw, "meta": json.dumps(raw["meta"])})
    return {who: motion3d.load(Path(folder) / f"{who}.npz") for who in people}


def film_file(folder, raws, **changed):
    count = len(next(iter(raws.values()))["status"])
    stamp = {**film.stamp(raws), **changed}
    np.savez(Path(folder) / "film.npz", background=np.zeros((count, 0, 2)),
             moved=np.zeros((count, len(raws), 2, 3, 2)), followed=np.zeros((count, len(raws), 2, 3), bool),
             people=list(raws), stamp=json.dumps(stamp))


def write(folder, document=None):
    said = io.StringIO()
    with mock.patch.object(motion3d, "solved_camera", lambda raws: document), contextlib.redirect_stdout(said):
        motion3d.write(Namespace(raw=folder, name="c", out=f"{folder}/out", no_clean=False, camera="choose"))
    return json.loads(Path(f"{folder}/out/c-camera.json").read_text()), said.getvalue()


class FilmFile(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = self.temp.name
        self.raws = saved(self.folder, P1=fake.raw([(0, 4)] * 12))

    def test_evidence_of_other_readings_is_refused(self):
        for changed in ({"count": 11}, {"first": 3}, {"video": "two/preview.mp4"}, {"readings": "0"}):
            film_file(self.folder, self.raws, **changed)
            motion3d._FILMS.clear()
            with self.assertRaisesRegex(SystemExit, "motion3d_film"):
                motion3d.film_of(self.raws)

    def test_the_readings_it_was_made_for_are_accepted(self):
        film_file(self.folder, self.raws)
        motion3d._FILMS.clear()
        self.assertIsNotNone(motion3d.film_of(self.raws))

    def test_a_missing_file_is_said_and_nothing_is_claimed_judged(self):
        motion3d._FILMS.clear()
        document, said = write(self.folder, fake.camera((0, 12)))
        self.assertIn("not judged", document["cameraChoice"][0]["verdict"])
        self.assertIn("film.npz", " ".join(document["notes"]))
        self.assertIn("film.npz", said)

class People(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = self.temp.name
        self.unread = fake.raw([(1, 4)] * 12, job="two")
        self.unread["fab"][:] = False
        motion3d._FILMS.clear()

    def test_one_read_frame_is_said_and_doubts_the_distance_of_the_others(self):
        one = fake.raw([(0, 4)] * 40)
        one["fab"][:] = np.arange(40) == 20
        saved(self.folder, P1=one)
        document, said = write(self.folder)
        shot = document["floor"]["shots"][0]
        self.assertIn("P1 was read in 1 of 40 frames", shot["doubts"][0])
        self.assertIn("P1 was read in 1 of 40 frames", said)
        self.assertAlmostEqual(shot["unsure"]["depthCm"]["P1"], 40, delta=8)

    def test_a_shot_that_is_read_through_has_no_doubts(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 40))
        document, said = write(self.folder)
        self.assertEqual((document["floor"]["shots"][0]["doubts"], document["floor"]["shots"][0]["levelsCm"]), ([], []))
        self.assertNotIn("WARNING: frames", said)

    def test_a_person_without_a_usable_frame_is_named(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 12), P2=self.unread)
        document, said = write(self.folder, fake.camera((0, 12)))
        self.assertEqual([p["person"] for p in document["persons"]], ["P1"])
        self.assertEqual(document["missingPersons"], [{"person": "P2", "job": "two", "why": motion3d.NO_FRAME}])
        self.assertIn("P2", said)

    def test_nobody_at_all_is_an_explained_stop(self):
        saved(self.folder, P2=self.unread)
        with self.assertRaisesRegex(SystemExit, "P2"):
            write(self.folder, fake.camera((0, 12)))

    def test_read_starts_from_an_empty_folder_of_readings(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 12), P2=self.unread)
        np.savez(Path(self.folder) / "film.npz", background=np.zeros(1))
        np.savez(Path(self.folder) / "other.npz", something=np.zeros(1))
        motion3d.clear_readings(Path(self.folder))
        self.assertEqual([p.name for p in Path(self.folder).glob("*.npz")], ["other.npz"])

    def gap_of(self, names, a=4, b=10):
        raw = fake.raw([(0, 4)] * 12)
        raw["fab"][a:b] = False
        from clip2rig import shown
        raw["ok"][a:b] = np.isin(shown.ASKED, names)
        saved(self.folder, P1=raw)

    def test_a_fitted_frame_says_which_limbs_had_nothing_to_go_by(self):
        self.gap_of(["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_elbow", "left_front_paw"])
        entry = write(self.folder, fake.camera((0, 12)))[0]["persons"][0]
        self.assertEqual(entry["fitted"], [[4, 9]])
        self.assertEqual(entry["blendedLimbs"], {part: [[4, 9]] for part in (
            "head", "leftThigh", "leftShin", "rightThigh", "rightShin", "rightUpperArm", "rightForearm")})

    def test_a_person_out_of_the_picture_needs_no_pose(self):
        self.gap_of([], 1, 11)
        with mock.patch.object(motion3d, "out_of_view", lambda raw: np.isin(np.arange(12), range(1, 9))):
            entry = write(self.folder, fake.camera((0, 12)))[0]["persons"][0]
        self.assertEqual(entry["absent"], [[1, 8]])
        self.assertEqual([g["range"] for g in entry["needsPose"]], [[9, 10]])

    def levels(self, one, two):
        document = fake.camera((0, 12), (12, 24))
        for shot in document["shots"]:
            shot["gravity"] = {"up": [0, 1, 0], "confidence": 1.}
        saved(self.folder, P1=fake.raw([(-1, 4)] * 24, level=one), P2=fake.raw([(1, 5)] * 24, level=two, job="two"))
        return write(self.folder, document)[0]["floor"]

    def test_a_person_has_one_size_in_every_shot_and_it_is_not_said_to_be_sure(self):
        given = []
        real = world.onefit.fit
        saved(self.folder, P1=fake.raw([(-1, 4)] * 24), P2=fake.raw([(1, 5)] * 24, job="two", level=1.5))
        with mock.patch.object(world.onefit, "fit", lambda one: given.append(one) or real(one)):
            document, _ = write(self.folder, fake.camera((0, 12), (12, 24)))
        factors = [document["floor"]["persons"][who]["sizeFactor"] for who in ("P1", "P2")]
        self.assertEqual(["sizes" in one for one in given], [False, False, True, True])
        for one in given[2:]:
            np.testing.assert_allclose([np.exp(size) for size, _ in one["sizes"]], factors, atol=1e-3)
        for shot in document["floor"]["shots"]:
            self.assertGreater(min(shot["unsure"]["size"].values()), .02)

    def test_a_shot_whose_fit_did_not_end_is_not_usable(self):
        saved(self.folder, P1=fake.raw([(0, 4)] * 12))
        with mock.patch.object(world.onefit, "STEPS", 0):
            document, _ = write(self.folder, fake.camera((0, 12)))
        shot, verdict = document["floor"]["shots"][0], document["persons"][0]["verdict"][0]
        self.assertFalse(shot["settled"] or verdict["usable"])
        self.assertIsNone(shot["unsure"]["floorCm"])
        self.assertIn(world.UNSETTLED, [bad["why"] for bad in verdict["bad"]])

    def test_people_on_two_levels_are_not_made_to_stand_on_one(self):
        found = self.levels(1.4, 2.6)
        for person in found["persons"].values():
            self.assertAlmostEqual(person["sizeFactor"], 1, delta=.1)

    def test_one_level_read_a_little_apart_is_brought_nearer_together(self):
        found = self.levels(1.4, 1.5)
        sizes = [found["persons"][who]["sizeFactor"] for who in ("P1", "P2")]
        self.assertGreater(sizes[0] / sizes[1], 1.01)      # the rest may be the camera's tilt


class Jobs(unittest.TestCase):
    def test_jobs_of_different_footage_are_refused(self):
        rig = {"width": 1280, "height": 720, "fps": 30, "frames": [{}] * 10}
        motion3d.one_footage({"P1": rig, "P2": dict(rig)})
        for changed in ({"width": 640}, {"fps": 24}, {"frames": [{}] * 9}):
            with self.assertRaisesRegex(SystemExit, "same footage"):
                motion3d.one_footage({"P1": rig, "P2": {**rig, **changed}})

    def test_videos_of_another_film_are_refused(self):
        grey = np.full((8, 8, 3), 100, np.uint8)
        grey = grey + (np.arange(8) * 9)[None, :, None].astype(np.uint8)
        motion3d.same_picture([{"P1": grey, "P2": grey + 3}])
        with self.assertRaisesRegex(SystemExit, "P2"):
            motion3d.same_picture([{"P1": grey, "P2": grey + 60}])


if __name__ == "__main__":
    unittest.main()

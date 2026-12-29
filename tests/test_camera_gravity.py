"""Gravity vector mathematics, without model weights."""

import math
import unittest
from unittest import mock

import numpy as np

from clip2rig.camera import geometry, gravity

INFO = {"width": 1920, "height": 1080, "fps": 30., "frameCount": 100}


def quat(pan=0., tilt=0., roll=0.):
    return geometry.quat_from_matrix(geometry.matrix_from_euler(*map(math.radians, (pan, tilt, roll))))


def reading(rotation, up=(0., 1., 0.), evidence=.06, error=0.):
    """What a perfect model says about shot-space `up` from a camera, optionally
    leaned by `error` degrees about the view axis."""
    local = geometry.matrix_from_quat(rotation).T @ np.asarray(up, float)
    lean = geometry.matrix_from_euler(0, 0, math.radians(error))
    return gravity.Reading(lean @ local, evidence, 40.)


def between(a, b):
    return math.degrees(math.acos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


class RollWitness(unittest.TestCase):
    """roll_parting: the solved roll against what single pictures show."""

    def parting(self, solved, shown, wild=None, **kwargs):
        """solved, shown: roll of the solve and of the camera that took the pictures, per frame."""
        rotations = [quat(roll=r) for r in solved]
        taken = [quat(roll=r) for r in shown]
        with mock.patch.object(gravity, "_readings", lambda _video, frames: {
                i: reading(taken[f - 100], error=(wild or {}).get(i, 0.), **kwargs) for i, f in enumerate(frames)}):
            return gravity.roll_parting("clip.mp4", INFO, 100, rotations).parting

    def test_a_tilted_camera_and_a_real_turn_of_it_agree(self):
        turn = np.linspace(5, 30, 300)
        self.assertLess(self.parting(turn, turn), .1)

    def test_a_roll_the_pictures_do_not_show_is_measured(self):
        self.assertGreater(self.parting(np.linspace(0, 34, 300), np.zeros(300)), 20)

    def test_pictures_without_a_clear_vertical_say_nothing(self):
        self.assertIsNone(self.parting(np.zeros(300), np.zeros(300), evidence=.01))

    def asked(self, sure, frames=300):
        """(witness, batches read): 20 pictures, those with index in `sure` clear."""
        batches = []
        def read(_video, wanted):
            batches.append(len(wanted))
            index = {int(100 + t): k for k, t in enumerate(np.linspace(0, frames - 1, 20).round())}
            return {i: reading(quat(), evidence=.06 if index[f] in sure else .001) for i, f in enumerate(wanted)}
        with mock.patch.object(gravity, "_readings", read):
            return gravity.roll_parting("clip.mp4", INFO, 100, [quat()] * frames), batches

    def test_five_spread_pictures_are_asked_first_and_none_sure_ends_it(self):
        witness, batches = self.asked(set())
        self.assertEqual((witness.parting, witness.sure, witness.read, batches), (None, 0, 5, [5]))

    def test_one_sure_picture_of_the_five_reads_the_rest(self):
        witness, batches = self.asked(set(range(20)))
        self.assertEqual((batches, witness.sure, witness.read, witness.span, witness.whole),
                         ([5, 15], 20, 20, (100, 399), True))

    def test_the_part_that_was_compared_is_reported(self):
        witness, _batches = self.asked(set(range(0, 10)))
        self.assertEqual((witness.sure, witness.read, witness.whole), (10, 20, False))
        self.assertEqual(witness.span[0], 100)
        self.assertLess(witness.span[1], 399)

    def test_two_cameras_of_one_shot_are_judged_on_the_same_readings(self):
        seen, batches = {}, []
        def read(_video, wanted):
            batches.append(len(wanted))
            return {i: reading(quat()) for i in range(len(wanted))}
        with mock.patch.object(gravity, "_readings", read):
            first = gravity.roll_parting("clip.mp4", INFO, 100, [quat()] * 300, seen)
            turned = [quat(roll=r) for r in np.linspace(0, 30, 300)]
            second = gravity.roll_parting("clip.mp4", INFO, 100, turned, seen)
        self.assertEqual(sum(batches), 20)
        self.assertLess(first.parting, .1)
        self.assertGreater(second.parting, 15)

    def test_a_solve_that_flips_for_the_last_third_is_contradicted(self):
        for turned in (60., 90., 180.):
            solved = np.where(np.arange(300) < 200, 0., turned)
            self.assertGreater(self.parting(solved, np.zeros(300)), gravity.INLIER_DEG, turned)

    def test_two_cameras_are_compared_on_the_same_pictures(self):
        def read(_video, wanted):
            return {i: reading(quat()) for i in range(len(wanted))}
        with mock.patch.object(gravity, "_readings", read):
            level = gravity.roll_parting("clip.mp4", INFO, 100, [quat()] * 300)
            flipped = gravity.roll_parting("clip.mp4", INFO, 100,
                                           [quat(roll=180 if t >= 200 else 0) for t in range(300)])
        self.assertEqual((flipped.sure, flipped.span), (level.sure, level.span))

    def test_a_missing_model_is_told_apart_from_a_failure(self):
        with mock.patch.object(gravity, "_readings", lambda *_: {}), \
                mock.patch.object(gravity, "_model", side_effect=FileNotFoundError("weights")), \
                self.assertRaises(gravity.ReaderMissing):
            gravity.roll_parting("clip.mp4", INFO, 100, [quat()] * 300)

    def test_a_card_too_small_is_said_where_the_job_shows_its_step(self):
        from clip2rig import card
        said = []
        with card.telling(said.append), mock.patch.object(gravity, "_read_frames", lambda *_: {0: None}), \
                mock.patch.object(gravity, "_calibrate", lambda _image: reading(quat())), \
                mock.patch.object(gravity, "_on_gpu", side_effect=card.TooBig(card.TOO_BIG)):
            gravity._readings("clip.mp4", [0])
        self.assertIn("CPU", " ".join(filter(None, said)))

    def test_one_wild_picture_of_five_is_left_out(self):
        for wild in range(5):
            self.assertLess(self.parting(np.zeros(60), np.zeros(60), wild={wild: 30.}), 1.)

    def test_one_wild_picture_of_many_is_left_out(self):
        self.assertLess(self.parting(np.zeros(600), np.zeros(600), wild={17: -40.}), 1.)

    def test_a_steep_view_does_not_magnify_the_reader_s_noise(self):
        lean = np.radians(65)
        def read(noise):        # the reader's vertical off by `noise` degrees of arc, not of roll
            local = np.array([0., math.cos(lean), math.sin(lean)])
            up = local + math.radians(noise) * np.array([1., 0., 0.])
            return gravity.Reading(up / np.linalg.norm(up), .06, 40.)
        rotations = [quat(tilt=-65)] * 300
        noise = [0, 2, 2, 0, -2, -2, 0, 2, 2, 0]
        with mock.patch.object(gravity, "_readings", lambda _video, frames: {
                i: read(noise[i % len(noise)]) for i in range(len(frames))}):
            self.assertLess(gravity.roll_parting("clip.mp4", INFO, 100, rotations).parting, 5.)

    def test_a_reader_that_cannot_run_is_an_error_not_an_answer(self):
        with mock.patch.object(gravity, "_readings", lambda *_: {}), \
                mock.patch.object(gravity, "_model"), self.assertRaises(RuntimeError):
            gravity.roll_parting("clip.mp4", INFO, 100, [quat()] * 300)

    def test_a_run_called_off_stops_between_pictures(self):
        from clip2rig import stop
        ticket, read = stop.Ticket(), []
        def calibrate(_image):
            read.append(1)
            ticket.set()
            return reading(quat())
        with stop.watching(ticket), mock.patch.object(gravity, "_calibrate", calibrate), \
                mock.patch.object(gravity, "_read_frames", lambda *_: {0: None, 1: None, 2: None}), \
                mock.patch.object(gravity, "_on_gpu", side_effect=RuntimeError("no GPU")), \
                self.assertRaises(stop.Stopped):
            gravity._readings("clip.mp4", [0, 1, 2])
        self.assertEqual(len(read), 1)

    def test_only_the_small_picture_the_model_reads_is_kept(self):
        import cv2, tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/clip.avi"
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 960))
            for _ in range(3):
                out.write(np.zeros((960, 1280, 3), np.uint8))
            out.release()
            kept = gravity._read_frames(path, [0, 2])
        self.assertEqual({image.shape[0] for image in kept.values()}, {gravity.MODEL_HEIGHT})


class SignTest(unittest.TestCase):
    def test_level_opencv_up_is_our_plus_y(self):
        np.testing.assert_allclose(gravity.camera_up([0, -1, 0]), [0, 1, 0], atol=1e-12)

    def test_camera_looking_down_reports_negative_look(self):
        # GeoCalib: up leans towards the viewer (negative OpenCV z) when pitched down.
        up = gravity.camera_up([0, -math.cos(.2), -math.sin(.2)])
        look, roll = gravity.view_angles(up, (1, 0, 0, 0))
        self.assertAlmostEqual(look, -math.degrees(.2), places=6)
        self.assertAlmostEqual(roll, 0, places=6)

    def test_view_angles_recover_the_rotation(self):
        for tilt, roll in ((20, 0), (-35, 15), (0, -25), (10, 40)):
            look, found = gravity.view_angles([0, 1, 0], quat(30, tilt, roll))
            self.assertAlmostEqual(look, tilt, places=5)
            self.assertAlmostEqual(found, roll, places=5)


class RollConflictTest(unittest.TestCase):
    """Level readings against a camera that was solved as rolling."""

    def conflict(self, solved, read=None, evidence=.06):
        rotations = [quat(roll=r) for r in solved]
        seen = [quat(roll=r) for r in (solved if read is None else read)]
        return gravity.roll_conflict([reading(q, evidence=evidence) for q in seen], rotations)

    def test_a_real_roll_that_the_pictures_show_is_no_conflict(self):
        self.assertLess(self.conflict([0, 8, 16, 24, 32]), .1)

    def test_a_roll_the_pictures_do_not_show_is_a_conflict(self):
        self.assertGreater(self.conflict([0, 16, 30, 36, 38], read=[0] * 5), gravity.INLIER_DEG)

    def test_one_wild_reading_is_not_a_conflict(self):
        self.assertLess(self.conflict([0] * 5, read=[0, 0, 60, 0, 0]), .1)

    def test_unreadable_pictures_say_nothing(self):
        self.assertIsNone(self.conflict([0, 16, 30, 36, 38], read=[0] * 5, evidence=.001))

    def believed(self, solved, read):
        readings = [reading(quat(roll=r), evidence=.06) for r in read]
        rotations = [quat(roll=r) for r in solved]
        level = gravity.level_frames(readings, rotations)
        return gravity.roll_conflict([readings[i] for i in level], [rotations[i] for i in level])

    def test_large_tilts_read_short_do_not_count_against_the_cameras(self):
        solved, read = [0, 10, 20, 50, 55], [0, 10, 20, 36, 41]
        self.assertGreater(self.conflict(solved, read), gravity.INLIER_DEG)
        self.assertLess(self.believed(solved, read), .1)

    def test_a_drift_within_the_readable_range_still_counts(self):
        self.assertGreater(self.believed([0, 16, 30, 36, 38], [0] * 5), gravity.INLIER_DEG)

    def test_with_every_frame_tilted_far_there_is_nothing_to_believe(self):
        self.assertIsNone(self.believed([60] * 5, [48] * 5))


class CombineTest(unittest.TestCase):
    def test_up_is_expressed_in_shot_space(self):
        world = geometry.matrix_from_euler(0, math.radians(12), math.radians(-20)) @ [0, 1, 0]
        rotations = [quat(p, t, r) for p, t, r in ((0, 0, 0), (25, 5, 0), (50, -8, 3))]
        found = gravity.combine_up([reading(q, world) for q in rotations], rotations)
        self.assertLess(between(found["up"], world), .01)
        self.assertGreater(found["confidence"], .95)

    def test_one_wild_reading_is_ignored_but_costs_confidence(self):
        rotations = [quat()] * 5
        readings = [reading(q) for q in rotations[:4]] + [reading(rotations[4], error=60)]
        found = gravity.combine_up(readings, rotations)
        self.assertLess(between(found["up"], [0, 1, 0]), .01)
        self.assertTrue(.2 < found["confidence"] < .7, found)

    def test_frames_that_disagree_badly_give_nothing(self):
        rotations = [quat()] * 4
        readings = [reading(q, error=e) for q, e in zip(rotations, (-50, -15, 20, 55))]
        self.assertIsNone(gravity.combine_up(readings, rotations))

    def test_small_scatter_lowers_confidence(self):
        rotations = [quat()] * 4
        tight = gravity.combine_up([reading(q) for q in rotations], rotations)
        loose = gravity.combine_up([reading(q, error=e) for q, e in zip(rotations, (-6, -2, 3, 6))], rotations)
        self.assertLess(loose["confidence"], tight["confidence"])

    def test_image_without_cues_has_no_confidence(self):
        found = gravity.combine_up([reading(quat(), evidence=.01)] * 3, [quat()] * 3)
        self.assertEqual(found["confidence"], 0)

    def test_single_frame_is_capped(self):
        found = gravity.combine_up([reading(quat())], [quat()])
        self.assertAlmostEqual(found["confidence"], gravity.SINGLE_FRAME, places=3)


class EstimateTest(unittest.TestCase):
    def test_samples_frames_and_pairs_them_with_rotations(self):
        frames = list(range(100, 160))
        rotations = np.array([quat(pan=i) for i in range(60)])
        asked = []

        def fake(video, wanted):
            asked.extend(wanted)
            return {i: reading(rotations[f - 100]) for i, f in enumerate(wanted)}

        with mock.patch.object(gravity, "_readings", fake):
            found = gravity.estimate_gravity("x.mp4", INFO, frames, rotations)
        self.assertEqual(len(asked), gravity.MAX_SAMPLES)
        self.assertEqual((asked[0], asked[-1]), (100, 159))
        self.assertLess(between(found["up"], [0, 1, 0]), .01)

    def test_model_that_cannot_run_gives_none_and_says_why(self):
        with mock.patch.object(gravity, "_read_frames", lambda video, frames: {0: None}), \
             mock.patch.object(gravity, "_calibrate", side_effect=ImportError("no geocalib")), \
             self.assertLogs(gravity.log, "WARNING"):
            self.assertIsNone(gravity.estimate_gravity("x.mp4", INFO, [0], [quat()]))

    def test_fov_keeps_frame_order_with_nan_for_unread(self):
        with mock.patch.object(gravity, "_readings", lambda video, frames: {1: reading(quat())}):
            fov = gravity.estimate_fov("x.mp4", INFO, [5, 6])
        self.assertTrue(np.isnan(fov[0]))
        self.assertEqual(fov[1], 40.)

    def test_unreadable_video_gives_none(self):
        self.assertIsNone(gravity.estimate_gravity("/nonexistent.mp4", INFO, [0], [quat()]))
        self.assertIsNone(gravity.estimate_fov("/nonexistent.mp4", INFO, [0]))


class TrustedUpTest(unittest.TestCase):
    """One rule for every reader of a shot's up vector."""

    def test_an_up_read_without_confidence_is_no_up(self):
        for estimate in (None, {"up": [.6, .8, 0.], "confidence": .006}):
            self.assertIsNone(gravity.trusted_up({"gravity": estimate}))
        self.assertIsNone(gravity.trusted_up({}))

    def test_a_trusted_up_comes_back_as_a_unit_vector(self):
        got = gravity.trusted_up({"gravity": {"up": [1.2, 1.6, 0.], "confidence": gravity.MIN_CONFIDENCE}})
        np.testing.assert_allclose(got, [.6, .8, 0.])


if __name__ == "__main__":
    unittest.main()

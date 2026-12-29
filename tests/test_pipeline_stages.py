"""Sample reader correctness and pipeline stage reporting."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import subprocess
import unittest

import cv2
import numpy as np

from clip2rig.tracking.sam_tracking import chunk_indices
from clip2rig.stages import PLANS, PREPARE, Stages
from clip2rig.tracking.subject_tracking import SampleReader, seed_near


class ChunkBoundaryTests(unittest.TestCase):
    def test_keeps_the_off_stride_shot_boundary_in_both_directions(self):
        self.assertEqual(chunk_indices(4, 9, 1, 2, 3), [4, 6, 8, 9])
        self.assertEqual(chunk_indices(9, 4, -1, 2, 3), [4, 5, 7, 9])
        self.assertEqual(chunk_indices(4, 20, 1, 2, 3), [4, 6, 8])


class MainSubjectMotionTests(unittest.TestCase):
    def test_uncertain_motion_does_not_favor_a_huge_weak_box(self):
        from clip2rig.tracking.main_choice import choose_main_subject

        large = [40, 20, 200, 170]
        readable = [140, 85, 205, 155]

        class Candidates:
            def scored(self, index):
                return (np.array([readable]), np.array([.93])) if index else (np.array([large]), np.array([.79]))

        found = choose_main_subject(Candidates(), 24, 24., (240, 180), lambda _index, boxes: [None] * len(boxes))
        self.assertEqual(found[0], 12)

    def test_independent_motion_rejects_a_poster_moving_with_its_surroundings(self):
        from clip2rig.tracking.main_choice import choose_main_subject, independent_motion

        rng = np.random.default_rng(10)
        background = cv2.GaussianBlur(rng.integers(0, 256, (160, 240), dtype=np.uint8), (5, 5), 0)
        poster = np.array([25, 32, 85, 128])
        subject = np.array([130, 45, 186, 129])
        after = np.roll(background, shift=3, axis=1)
        after[45:129, 138:194] = background[45:129, 130:186]
        self.assertLess(independent_motion([background, after], poster), .02)

        class TwoDetections:
            def scored(self, index):
                return np.array([poster, subject]), np.array([.99, .9])

        found = choose_main_subject(TwoDetections(), 24, 24., (240, 160),
                                    lambda _index, boxes: [independent_motion([background, after], box) for box in boxes])
        np.testing.assert_array_equal(found[1], subject)


def encoded_video(folder, count=120):
    """Each frame draws a box whose x position encodes the frame index."""
    path = Path(folder) / "frames.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for index in range(count):
        frame = np.zeros((240, 320, 3), np.uint8)
        x = 20 + 2 * index
        frame[60:180, x:x + 40] = (40, 40, 220)
        writer.write(frame)
    writer.release()
    return path


def detector(frame):
    columns = np.flatnonzero(frame[120, :, 2] > 128)
    return np.array([[columns[0], 60, columns[-1] + 1, 180]], float) if len(columns) else np.zeros((0, 4))


def frame_of(boxes):
    return int(round((boxes[0, 0] - 20) / 2))


class SampleReaderTests(unittest.TestCase):
    def test_forward_and_backward_requests_return_the_exact_frame(self):
        with TemporaryDirectory() as folder:
            capture = cv2.VideoCapture(str(encoded_video(folder)))
            reader = SampleReader(capture, detector, block=40)
            samples = list(range(0, 120, 6))
            wanted = set(samples)
            anchor = 60
            order = [anchor] + [i for i in reversed(samples) if i < anchor] + [i for i in samples if i > anchor]
            for index in order:
                self.assertEqual(frame_of(reader.boxes(index, wanted)), index)
            # One seek per backward block plus the jumps, far below one per request.
            self.assertLessEqual(reader.seeks, 5)
            self.assertLess(reader.seeks, len(order) / 3)
            capture.release()

    def test_describe_reuses_histograms_of_detected_boxes(self):
        with TemporaryDirectory() as folder:
            capture = cv2.VideoCapture(str(encoded_video(folder)))
            reader = SampleReader(capture, detector, block=40)
            boxes = reader.boxes(30)
            seeks = reader.seeks
            hist, = reader.describe(30, boxes)
            self.assertIsNotNone(hist)
            self.assertEqual(reader.seeks, seeks)
            capture.release()


class ZoomTests(unittest.TestCase):
    def test_zoom_finds_a_subject_too_small_for_the_full_frame(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[400:430, 600:612] = (40, 40, 220)  # 12 x 30 px figure

        def detector(image):
            # Sees the figure only when it covers enough of the input image.
            ys, xs = np.nonzero(image[:, :, 2] > 128)
            if not len(xs) or len(xs) / image[:, :, 0].size < .004:
                return np.zeros((0, 4))
            return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], float)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "small.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
            for _ in range(5):
                writer.write(frame)
            writer.release()
            capture = cv2.VideoCapture(str(path))
            reader = SampleReader(capture, detector, block=10)
            self.assertEqual(len(reader.boxes(2)), 0)
            boxes, _ = reader.zoom(2, np.array([596., 396., 616., 434.]))
            self.assertEqual(len(boxes), 1)
            self.assertTrue(595 <= boxes[0, 0] <= 605 and 395 <= boxes[0, 1] <= 405)
            capture.release()


class SeedTests(unittest.TestCase):
    def test_seed_is_taken_from_a_neighbour_when_the_clicked_frame_has_no_box(self):
        class Reader:
            def boxes(self, index):
                return np.zeros((0, 4)) if index == 50 else np.array([[100., 100., 140., 200.]])
        index, seed = seed_near(Reader(), 50, [120, 150], 0, 100, 6)
        self.assertIn(index, (49, 51))
        np.testing.assert_equal(seed, [100., 100., 140., 200.])
        self.assertIsNone(seed_near(Reader(), 50, [10, 10], 0, 100, 6)[1])


class StageTests(unittest.TestCase):
    def test_stages_track_status_progress_and_timing(self):
        job = {}
        stages = Stages(job, Lock(), PLANS["human"])
        stages.report("pose", .5, "1/2")
        pose = job["stages"][0]
        self.assertEqual((pose["status"], pose["progress"], pose["detail"]), ("running", .5, "1/2"))
        self.assertAlmostEqual(job["progress"], .82 * .5)
        stages.done("pose")
        self.assertEqual(pose["status"], "done")
        self.assertGreaterEqual(pose["endedAt"], pose["startedAt"])
        stages.start("identity")
        stages.fail("Test error")
        statuses = [stage["status"] for stage in job["stages"]]
        self.assertEqual(statuses, ["done", "error", "skipped", "skipped", "skipped"])

    def test_tracking_keeps_finished_preparation_stages(self):
        job = {}
        prepare = Stages(job, Lock(), PREPARE)
        prepare.done("upload")
        prepare.done("prepare")
        Stages(job, Lock(), PLANS["subject"], keep=("upload", "prepare"))
        keys = [stage["key"] for stage in job["stages"]]
        self.assertEqual(keys[:3], ["upload", "prepare", "cuts"])
        self.assertEqual(job["stages"][1]["status"], "done")


if __name__ == "__main__":
    unittest.main()


class MaskBoxTests(unittest.TestCase):
    def test_mask_box_pads_the_subject_and_ignores_specks(self):
        from clip2rig.tracking.sam_video import mask_box
        mask = np.zeros((720, 1280), bool)
        mask[300:500, 600:700] = True
        box = mask_box(mask, 1280, 720)
        self.assertTrue(box[0] < 600 and box[2] > 700 and box[1] < 300 and box[3] > 500)
        speck = np.zeros((720, 1280), bool)
        speck[10:13, 10:13] = True
        self.assertIsNone(mask_box(speck, 1280, 720))
        self.assertIsNone(mask_box(None, 1280, 720))


class ReidentifyTests(unittest.TestCase):
    def test_subject_is_found_again_only_when_clear_and_not_in_a_crowd(self):
        from clip2rig.tracking.sam_tracking import find_subject
        from clip2rig.tracking.subject_tracking import appearance

        costume = np.zeros((200, 200, 3), np.uint8)
        costume[:] = (30, 30, 200)
        gallery = [appearance(costume, np.array([0., 0., 200., 200.]))]

        class Reader:
            def __init__(self, boxes, colours):
                self.boxes, self.colours = boxes, colours

            def scored(self, index):
                return self.boxes, np.full(len(self.boxes), .9)

            def describe(self, index, boxes):
                frame = np.zeros((300, 600, 3), np.uint8)
                for box, colour in zip(self.boxes, self.colours):
                    x1, y1, x2, y2 = box.astype(int)
                    frame[y1:y2, x1:x2] = colour
                return [appearance(frame, box) for box in boxes]

        alone = Reader(np.array([[100., 50., 160., 250.]]), [(30, 30, 200)])
        found = find_subject(alone, gallery, 0, 30, 5)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], 0)
        other = Reader(np.array([[100., 50., 160., 250.]]), [(200, 160, 40)])
        self.assertIsNone(find_subject(other, gallery, 0, 30, 5))
        crowd = Reader(np.array([[10., 50., 60., 250.], [100., 50., 160., 250.], [300., 50., 360., 250.]]),
                       [(30, 30, 200)] * 3)
        self.assertIsNone(find_subject(crowd, gallery, 0, 30, 5))
        # A body another member holds is not a candidate, whatever it wears.
        held = {index: [np.array([104., 52., 162., 250.])] for index in range(30)}
        claimed = []
        self.assertIsNone(find_subject(alone, gallery, 0, 30, 5, held, claimed))
        self.assertTrue(claimed)
        partner = Reader(np.array([[100., 50., 160., 250.], [300., 50., 360., 250.]]),
                         [(30, 30, 200), (200, 160, 40)])
        found = find_subject(partner, gallery, 0, 30, 5, {
            index: [np.array([304., 52., 362., 250.])] for index in range(30)})
        self.assertEqual(found[1][0], 100.)
        # The claimed body stays a rival: someone who only happens to be under
        # the match limit, and no nearer than it, is not the subject.
        bystander = Reader(partner.boxes, [(30, 30, 200)] * 2)
        self.assertIsNone(find_subject(bystander, gallery, 0, 30, 5, held))


class MainSubjectTests(unittest.TestCase):
    def test_main_subject_is_a_clear_single_full_body_view(self):
        from clip2rig.tracking.main_choice import choose_main_subject

        frames = {
            0: [([10, 10, 1270, 715], .95)],                            # face close-up, too tall
            30: [([100, 200, 160, 500], .9), ([600, 200, 660, 500], .9)],  # two people of one size
            60: [([500, 400, 560, 720], .9)],                          # cut by the bottom edge
            90: [([600, 150, 700, 600], .85)],                         # clear full body
        }

        class Reader:
            def scored(self, index):
                items = frames.get(index, [])
                return (np.array([box for box, _ in items], float).reshape(-1, 4),
                        np.array([score for _, score in items], float))

        found = choose_main_subject(Reader(), 120, 60., (1280, 720))
        self.assertIsNotNone(found)
        self.assertEqual(found[0], 90)
        np.testing.assert_equal(found[1], [600, 150, 700, 600])
        self.assertIsNone(choose_main_subject(Reader(), 90, 60., (1280, 720)))


class FrameRateTests(unittest.TestCase):
    def test_irregular_average_rates_snap_to_standard_fractions(self):
        from fractions import Fraction
        from clip2rig.pipeline import standard_rate

        self.assertEqual(standard_rate(Fraction(12763000, 212929)), Fraction(60000, 1001))
        self.assertEqual(standard_rate(Fraction(24000, 1001)), Fraction(24000, 1001))
        self.assertEqual(standard_rate(Fraction(30)), Fraction(30))
        self.assertEqual(standard_rate(Fraction(120)), Fraction(60))  # capped like before


class InterlaceTests(unittest.TestCase):
    """A box sliding fast. Interlaced, its edge is a comb: odd rows are later than even ones."""

    def prepared(self, folder, *interlace):
        from clip2rig.pipeline import prepare_video

        source, output = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "color=gray:s=320x240:r=50:d=1,format=yuv420p[a];color=white:s=60x160:r=50:d=1[b];"
                        "[a][b]overlay=x=t*200:y=40", *interlace, "-crf", "10", str(source)], check=True)
        prepare_video(source, output)
        capture = cv2.VideoCapture(str(output))
        capture.set(cv2.CAP_PROP_POS_FRAMES, 10)
        ok, frame = capture.read()
        capture.release()
        self.assertTrue(ok)
        rows = frame[60:180].astype(float).mean(2)
        return np.abs(rows[1:-1] - (rows[:-2] + rows[2:]) / 2).max()

    def test_interlaced_video_comes_out_without_a_comb(self):
        with TemporaryDirectory() as folder:
            self.assertLess(self.prepared(folder, "-vf", "tinterlace=interleave_top,setfield=tff",
                                          "-flags", "+ildct+ilme"), 25)

    def test_progressive_video_is_left_alone(self):
        with TemporaryDirectory() as folder:
            self.assertLess(self.prepared(folder), 25)


class SpeedupTests(unittest.TestCase):
    def test_ranges_merge_short_holes(self):
        from clip2rig.tracking.frame_stream import merge_ranges
        self.assertEqual(merge_ranges([5, 6, 7, 20, 21, 200], 60), [(5, 22), (200, 201)])

    def test_cache_round_trips_and_invalidates_with_the_video(self):
        import os
        from clip2rig.job_cache import JobCache, pose_entry

        with TemporaryDirectory() as folder:
            video = Path(folder) / "preview.mp4"
            video.write_bytes(b"x" * 10)
            cache = JobCache(video)
            cache.save_cuts([0, 50, 100])
            key = cache.section_key(10, [100.4, 200.6], 0, 50, ["tiny", 768])
            cache.save_section(key, {10: np.array([1., 2., 3., 4.])})
            joints = {"neck": (np.array([5., 6.]), True)}
            cache.save_poses({10: pose_entry(np.array([1., 2., 3., 4.]), joints)})
            again = JobCache(video)
            self.assertEqual(again.cuts(), [0, 50, 100])
            np.testing.assert_equal(again.section(key)[10], [1., 2., 3., 4.])
            cached = again.poses()
            self.assertIsNotNone(again.reusable_pose(cached, 10, np.array([1.5, 2., 3., 4.])))
            self.assertIsNone(again.reusable_pose(cached, 10, np.array([4., 2., 3., 4.])))
            video.write_bytes(b"y" * 11)  # a new preview
            os.utime(video, None)
            self.assertIsNone(JobCache(video).cuts())

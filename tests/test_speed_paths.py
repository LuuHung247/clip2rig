"""Shortcuts that skip model work: repeated frames, GPU mask boxes and finding
the subject again after SAM 2 loses it."""

from collections import deque
import unittest

import numpy as np

from clip2rig.tracking.subject_tracking import appearance
from clip2rig.tracking.pose_reading import repeats


def coloured_frame(boxes, colours, size=(300, 600)):
    frame = np.zeros((*size, 3), np.uint8)
    for box, colour in zip(boxes, colours):
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        frame[y1:y2, x1:x2] = colour
    return frame


class RepeatTests(unittest.TestCase):
    def test_compression_noise_counts_as_a_repeat(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (240, 320, 3), np.uint8)
        noisy = np.clip(frame.astype(int) + rng.integers(-1, 2, frame.shape), 0, 255).astype(np.uint8)
        self.assertTrue(repeats(noisy, frame, np.array([50., 40., 200., 220.])))

    def test_a_moving_limb_inside_the_box_is_not_a_repeat(self):
        before = coloured_frame([[100, 50, 160, 250]], [(30, 30, 200)])
        after = coloured_frame([[100, 50, 160, 250], [160, 100, 200, 120]], [(30, 30, 200), (30, 30, 200)])
        self.assertFalse(repeats(after, before, np.array([90., 40., 210., 260.])))

    def test_change_outside_the_box_is_ignored(self):
        before = coloured_frame([[100, 50, 160, 250]], [(30, 30, 200)])
        after = before.copy()
        after[:, 400:] = 255
        self.assertTrue(repeats(after, before, np.array([90., 40., 210., 260.])))

    def test_degenerate_box_is_never_a_repeat(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        self.assertFalse(repeats(frame, frame, np.array([50., 50., 50.5, 80.])))


class TensorBoxTests(unittest.TestCase):
    def test_matches_the_numpy_box(self):
        import torch

        from clip2rig.tracking.sam_video import mask_box, tensor_box

        mask = np.zeros((720, 1280), bool)
        mask[300:500, 600:700] = True
        mask[450:460, 820:830] = True
        np.testing.assert_allclose(tensor_box(torch.from_numpy(mask), 1280, 720), mask_box(mask, 1280, 720))

    def test_empty_and_speck_masks_are_lost(self):
        import torch

        from clip2rig.tracking.sam_video import tensor_box

        self.assertIsNone(tensor_box(torch.zeros((720, 1280), dtype=torch.bool), 1280, 720))
        speck = torch.zeros((720, 1280), dtype=torch.bool)
        speck[10:13, 10:13] = True
        self.assertIsNone(tensor_box(speck, 1280, 720))


class Reader:
    """Every frame shows the same people; scores are all confident."""

    def __init__(self, boxes, colours):
        self.boxes, self.colours = np.asarray(boxes, float), colours

    def scored(self, index):
        return self.boxes, np.full(len(self.boxes), .9)

    def describe(self, index, boxes):
        frame = coloured_frame(self.boxes, self.colours)
        return [appearance(frame, box) for box in boxes]


SUBJECT = (30, 30, 200)
PASSER_BY = (200, 160, 40)


def looks_of(colour):
    return deque([appearance(coloured_frame([[0, 0, 200, 200]], [colour]), np.array([0., 0., 200., 200.]))])


class FindAgainTests(unittest.TestCase):
    def test_subject_alone_is_found_on_the_first_candidate(self):
        from clip2rig.tracking.sam_tracking import find_again

        found = find_again(Reader([[100, 50, 160, 250]], [SUBJECT]), looks_of(SUBJECT), 110., range(10, 20))
        self.assertEqual(found[0], 10)
        np.testing.assert_allclose(found[1], [100, 50, 160, 250])

    def test_someone_else_alone_is_not_taken(self):
        from clip2rig.tracking.sam_tracking import find_again

        self.assertIsNone(find_again(Reader([[100, 50, 160, 250]], [PASSER_BY]), looks_of(SUBJECT), 110., range(5)))

    def test_subject_next_to_a_passer_by_is_picked_out(self):
        from clip2rig.tracking.sam_tracking import find_again

        reader = Reader([[100, 50, 160, 250], [300, 50, 360, 250]], [PASSER_BY, SUBJECT])
        found = find_again(reader, looks_of(SUBJECT), 110., range(3))
        np.testing.assert_allclose(found[1], [300, 50, 360, 250])

    def test_implausible_size_is_rejected(self):
        from clip2rig.tracking.sam_tracking import find_again

        # Box scale is about 110 px; a recent median of 1000 px is 9x off.
        self.assertIsNone(find_again(Reader([[100, 50, 160, 250]], [SUBJECT]), looks_of(SUBJECT), 1000., range(5)))

    def test_crowds_are_left_alone(self):
        from clip2rig.tracking.sam_tracking import find_again

        boxes = [[10 + 90 * k, 50, 70 + 90 * k, 250] for k in range(3)]
        reader = Reader(boxes, [SUBJECT, PASSER_BY, PASSER_BY])
        self.assertIsNone(find_again(reader, looks_of(SUBJECT), 110., range(5)))


if __name__ == "__main__":
    unittest.main()


class SpliceTests(unittest.TestCase):
    def setUp(self):
        self.known = {index: np.array([100. + index, 50., 160. + index, 250.]) for index in range(0, 100)}

    def test_track_agreeing_near_the_edge_joins(self):
        from clip2rig.tracking.sam_tracking import joins_known

        indices = list(range(20, 40, 2))
        boxes = {index: self.known[index] + 3 for index in indices}
        self.assertTrue(joins_known(boxes, indices, self.known, 1))
        self.assertTrue(joins_known(boxes, indices, self.known, -1))

    def test_different_subject_or_lost_edge_does_not_join(self):
        from clip2rig.tracking.sam_tracking import joins_known

        indices = list(range(20, 40, 2))
        elsewhere = {index: self.known[index] + 300 for index in indices}
        self.assertFalse(joins_known(elsewhere, indices, self.known, 1))
        lost_edge = {index: self.known[index] for index in indices[:-1]}
        self.assertFalse(joins_known(lost_edge, indices, self.known, 1))

    def test_gap_in_the_previous_track_does_not_join(self):
        from clip2rig.tracking.sam_tracking import joins_known

        indices = list(range(20, 40, 2))
        boxes = {index: self.known[index] for index in indices}
        holed = {index: box for index, box in self.known.items() if not 30 <= index < 40}
        self.assertFalse(joins_known(boxes, indices, holed, 1))

    def test_spliced_boxes_stay_inside_the_section_and_direction(self):
        from clip2rig.tracking.sam_tracking import known_beyond

        self.assertEqual(sorted(known_beyond(self.known, 40, 10, 60, 1)), list(range(41, 60)))
        self.assertEqual(sorted(known_beyond(self.known, 40, 10, 60, -1)), list(range(10, 40)))


class LastTrackCacheTests(unittest.TestCase):
    def test_round_trip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from clip2rig.job_cache import JobCache

        with TemporaryDirectory() as folder:
            video = Path(folder) / "preview.mp4"
            video.write_bytes(b"x")
            cache = JobCache(video)
            self.assertEqual(cache.last_track({300: [10., 20.]}), {})
            cache.save_track({300: [10., 20.]}, {7: np.array([1.234, 2., 3., 4.])})
            np.testing.assert_allclose(JobCache(video).last_track({300: [10., 20.], 5400: [5., 5.]})[7],
                                       [1.23, 2., 3., 4.])

    def test_removing_an_anchor_drops_the_previous_track(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from clip2rig.job_cache import JobCache

        with TemporaryDirectory() as folder:
            video = Path(folder) / "preview.mp4"
            video.write_bytes(b"x")
            cache = JobCache(video)
            cache.save_track({300: [10., 20.], 900: [30., 40.]}, {7: np.array([1., 2., 3., 4.])})
            self.assertEqual(cache.last_track({300: [10., 20.]}), {})

    def test_moving_an_anchor_in_the_same_frame_drops_the_previous_track(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from clip2rig.job_cache import JobCache

        with TemporaryDirectory() as folder:
            video = Path(folder) / "preview.mp4"
            video.write_bytes(b"x")
            cache = JobCache(video)
            cache.save_track({300: [10., 20.]}, {7: np.array([1., 2., 3., 4.])})
            self.assertEqual(cache.last_track({300: [400., 20.]}), {})
            self.assertIn(7, cache.last_track({300: [10.5, 20.], 900: [1., 1.]}))


class SeedScoreTests(unittest.TestCase):
    def test_weak_detector_box_is_not_used_as_a_seed(self):
        from clip2rig.tracking.sam_tracking import find_again, find_subject

        class Weak(Reader):
            def scored(self, index):
                return self.boxes, np.full(len(self.boxes), .41)

        weak = Weak([[100, 50, 160, 250]], [SUBJECT])
        self.assertIsNone(find_again(weak, looks_of(SUBJECT), 110., range(5)))
        self.assertIsNone(find_subject(weak, list(looks_of(SUBJECT)), 0, 30, 5))


class SecondReaderTests(unittest.TestCase):
    @staticmethod
    def model(score):
        def read(frame, bboxes):
            return np.zeros((1, 17, 2)), np.full((1, 17), score)
        read.calls = 0
        return read

    def test_confident_reading_is_not_retried(self):
        from clip2rig.tracking.pose_reading import read_joints

        joints, retried = read_joints(self.model(.9), self.model(.95), None, np.zeros(4))
        self.assertFalse(retried)

    def test_rejected_reading_takes_the_better_second_reading(self):
        from clip2rig.tracking.pose_reading import pose_quality, read_joints

        joints, retried = read_joints(self.model(.1), self.model(.8), None, np.zeros(4))
        self.assertTrue(retried)
        self.assertEqual(pose_quality(joints), (True, 15))

    def test_worse_second_reading_is_ignored(self):
        from clip2rig.tracking.pose_reading import pose_quality, read_joints

        joints, retried = read_joints(self.model(.3), self.model(.05), None, np.zeros(4))
        self.assertTrue(retried)
        self.assertEqual(pose_quality(joints)[1], 2)  # neck and pelvis pass the midpoint score

    def test_without_a_second_reader_nothing_changes(self):
        from clip2rig.tracking.pose_reading import read_joints

        joints, retried = read_joints(self.model(.1), None, None, np.zeros(4))
        self.assertFalse(retried)


class KeepPreviousTrackTests(unittest.TestCase):
    def test_holes_jumped_by_a_re_find_are_filled_from_the_previous_run(self):
        from clip2rig.tracking.sam_tracking import fill_from_known

        box = np.array([1., 1., 5., 5.])
        boxes = {index: box for index in (*range(0, 40, 2), *range(90, 101, 2))}
        known = {index: box for index in range(0, 101)}
        filled = fill_from_known(boxes, known, 0, 101, skip=2)
        self.assertEqual(sorted(filled), list(range(39, 90)))

    def test_a_new_track_that_drifts_off_the_previous_one_yields_to_it(self):
        from clip2rig.tracking import sam_tracking, sam_video

        subject, elsewhere = np.array([100., 50., 160., 250.]), np.array([300., 10., 380., 120.])
        # The previous run tracked frames 0-59; the new anchor sits at 99 after a fade.
        known = {index: subject for index in range(0, 60)}
        original = sam_video.load_chunk, sam_video.propagate, sam_tracking.find_again
        try:
            sam_video.load_chunk = lambda capture, indices: ([np.zeros((300, 400, 3), np.uint8)] * len(indices), None)
            # SAM keeps a box on every frame, but on something else.
            sam_video.propagate = lambda model, chunk, prompt, box=None, mask=None, reverse=False, keep=None, **kw: (
                {local: elsewhere for local in range(len(chunk[0]))}, None)
            sam_tracking.find_again = lambda *args, **kwargs: None
            boxes, spliced = sam_tracking.track_direction(None, None, None, 99, elsewhere,
                                                          0, 100, -1, (400, 300), None, 6, skip=1, known=known)
        finally:
            sam_video.load_chunk, sam_video.propagate, sam_tracking.find_again = original
        self.assertTrue(spliced)
        self.assertTrue(all(np.array_equal(boxes[index], subject) for index in range(0, 60)))
        self.assertTrue(all(index in boxes for index in range(60, 100)))

    def test_an_added_anchor_that_loses_the_subject_keeps_the_previous_boxes(self):
        from clip2rig.tracking import sam_tracking, sam_video

        known = {index: np.array([100., 50., 160., 250.]) for index in range(0, 100)}
        original = sam_video.load_chunk, sam_video.propagate, sam_tracking.find_again
        try:
            sam_video.load_chunk = lambda capture, indices: ([np.zeros((300, 400, 3), np.uint8)] * len(indices), None)
            # SAM loses the subject right after the prompt frame; nothing is found again.
            sam_video.propagate = lambda model, chunk, prompt, box=None, mask=None, reverse=False, keep=None, **kw: (
                {prompt: np.array([100., 50., 160., 250.])}, None)
            sam_tracking.find_again = lambda *args, **kwargs: None
            boxes, spliced = sam_tracking.track_direction(None, None, None, 80, np.array([100., 50., 160., 250.]),
                                                          40, 100, -1, (400, 300), None, 6, skip=2, known=known)
        finally:
            sam_video.load_chunk, sam_video.propagate, sam_tracking.find_again = original
        self.assertTrue(spliced)
        self.assertEqual(sorted(boxes), list(range(40, 81)))

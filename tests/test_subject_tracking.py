import unittest

import numpy as np

from clip2rig.tracking.subject_tracking import appearance, follow, next_box, select_box, smooth_boxes


class SubjectTrackingTests(unittest.TestCase):
    def test_anchor_selects_subject_even_when_distractor_is_first(self):
        billboard = [110, 150, 157, 231]
        subject = [65, 45, 125, 133]
        boxes = np.array([billboard, subject])
        np.testing.assert_equal(select_box(boxes, [93, 90]), subject)
        self.assertIsNone(select_box(boxes, [10, 10]))

    def test_track_stops_when_subject_disappears(self):
        seed = np.array([40, 20, 80, 100])
        detections = {
            6: np.array([[45, 22, 85, 102], [150, 80, 205, 180]]),
            12: np.array([[145, 80, 200, 180]]),
            18: np.array([[142, 80, 197, 180]]),
            24: np.array([[52, 24, 92, 104]]),
        }
        self.assertEqual(set(follow(detections.__getitem__, 0, seed, sorted(detections), 13)), {0, 6})

    def test_flip_from_upright_to_sideways_keeps_the_track(self):
        upright = np.array([100., 100., 140., 200.])
        sideways = np.array([[75., 130., 175., 170.]])
        np.testing.assert_equal(next_box(sideways, upright, np.array([120., 150.])), sideways[0])

    def test_reach_grows_with_time_since_last_detection(self):
        previous = np.array([100., 100., 140., 200.])
        moved = np.array([[190., 100., 230., 200.]])
        self.assertIsNone(next_box(moved, previous, np.array([120., 150.]), elapsed=.05))
        np.testing.assert_equal(next_box(moved, previous, np.array([120., 150.]), elapsed=.4), moved[0])

    def test_appearance_rejects_a_differently_dressed_neighbour(self):
        frame = np.zeros((300, 400, 3), np.uint8)
        frame[100:200, 100:140] = (30, 30, 200)   # red costume
        frame[100:200, 150:190] = (200, 160, 40)  # blue pedestrian next to it
        seed = np.array([100., 100., 140., 200.])
        boxes = np.array([[150., 100., 190., 200.]])
        describe = lambda _index, items: [appearance(frame, box) for box in items]  # noqa: E731
        self.assertEqual(set(follow(lambda _i: boxes, 0, seed, [3], 15, 30., describe)), {0})
        same = np.array([[104., 100., 144., 200.]])
        frame[100:200, 140:144] = (30, 30, 200)
        self.assertEqual(set(follow(lambda _i: same, 0, seed, [3], 15, 30., describe)), {0, 3})

    def test_track_resumes_after_a_long_miss_only_when_the_subject_is_unambiguous(self):
        frame = np.zeros((300, 600, 3), np.uint8)
        frame[100:200, 100:140] = (30, 30, 200)   # subject before the miss
        frame[100:200, 400:440] = (30, 30, 200)   # same costume, far away, after the miss
        frame[100:200, 480:520] = (200, 160, 40)  # someone else
        seed = np.array([100., 100., 140., 200.])
        later = np.array([[400., 100., 440., 200.], [480., 100., 520., 200.]])
        detections = {3: np.zeros((0, 4)), 6: np.zeros((0, 4)), 30: later}
        describe = lambda _i, items: [appearance(frame, box) for box in items]  # noqa: E731
        track = follow(detections.__getitem__, 0, seed, [3, 6, 30], 15, 30., describe)
        np.testing.assert_equal(track[30], later[0])
        # Two lookalikes after the miss: refuse rather than guess.
        frame[100:200, 480:520] = (30, 30, 200)
        track = follow(detections.__getitem__, 0, seed, [3, 6, 30], 15, 30., describe)
        self.assertNotIn(30, track)

    def test_low_confidence_boxes_never_continue_a_track(self):
        frame = np.zeros((300, 600, 3), np.uint8)
        frame[100:200, 100:140] = (30, 30, 200)
        describe = lambda _i, items: [appearance(frame, box) for box in items]  # noqa: E731
        seed = np.array([100., 100., 140., 200.])
        weak = (np.array([[104., 100., 144., 200.]]), np.array([.05]))
        strong = (np.array([[104., 100., 144., 200.]]), np.array([.8]))
        self.assertNotIn(3, follow(lambda _i: weak, 0, seed, [3], 15, 30., describe))
        self.assertIn(3, follow(lambda _i: strong, 0, seed, [3], 15, 30., describe))

    def test_box_smoothing_steadies_jitter_and_keeps_runs_apart(self):
        rng = np.random.default_rng(2)
        boxes = {}
        for t in range(120):
            x = 100 + 2 * t + rng.normal(0, 6)
            boxes[t] = np.array([x, 100 + rng.normal(0, 6), x + 60 + rng.normal(0, 6), 220.])
        boxes[200] = np.array([500., 100., 560., 220.])  # separate run, left untouched
        smooth = smooth_boxes(boxes, 60.)
        raw = np.diff([boxes[t][0] for t in range(120)])
        steady = np.diff([smooth[t][0] for t in range(120)])
        self.assertLess(np.std(steady), np.std(raw) / 3)
        np.testing.assert_allclose(smooth[200], boxes[200])


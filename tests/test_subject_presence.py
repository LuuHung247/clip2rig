import unittest
from unittest.mock import patch

import numpy as np

from clip2rig.tracking.subject_presence import check_presence
from clip2rig.tracking.sam_tracking import bridge_mask_gaps


SUBJECT = np.array([[1.], [0.]], dtype=np.float32)
OTHER = np.array([[0.], [1.]], dtype=np.float32)
CENTRE = np.array([60, 30, 90, 80])


class Evidence:
    def __init__(self, candidates=None):
        self.candidates = candidates or {}

    def look(self, index, box):
        return SUBJECT

    def scored(self, index):
        boxes = [box for box, _ in self.candidates.get(index, [])]
        return np.array(boxes).reshape(-1, 4), np.full(len(boxes), .9)

    def describe(self, index, boxes):
        return [hist for box in boxes for candidate, hist in self.candidates[index]
                if np.array_equal(candidate, box)]

    def zoom(self, index, box):
        return None

    def turned(self, index, turns):
        return np.empty((0, 4)), np.array([]), []


class PresenceTests(unittest.TestCase):
    def test_agreeing_detections_recover_a_short_gap_inside_same_track(self):
        tracks = [{0: CENTRE, 5: CENTRE}]
        evidence = Evidence({index: [(CENTRE, SUBJECT)] for index in (1, 4)})
        states = check_presence(evidence, tracks, [0, 6], 30, (150, 120))
        self.assertEqual(states, ["tracked", *(["recovered"] * 4), "tracked"])
        self.assertEqual(set(tracks[0]), set(range(6)))

    def test_detections_in_long_gap_report_loss_but_do_not_bridge(self):
        tracks = [{0: CENTRE, 21: CENTRE}]
        evidence = Evidence({index: [(CENTRE, SUBJECT)] for index in (9, 13)})
        states = check_presence(evidence, tracks, [0, 22], 30, (150, 120))
        self.assertEqual([index for index, state in enumerate(states) if state == "lost_track"], list(range(9, 14)))
        self.assertEqual(states[6], "unconfirmed")
        self.assertEqual(set(tracks[0]), {0, 21})

    def test_exit_is_distinct_from_unexplained_loss_or_an_unmarked_shot(self):
        exits_left = np.array([0, 30, 19, 80])
        tracks = [{0: CENTRE, 4: np.array([14, 30, 35, 80]), 8: exits_left}]
        states = check_presence(Evidence(), tracks, [0, 25, 50], 30, (150, 120))
        self.assertEqual(set(states[9:25]), {"out_of_view"})
        self.assertEqual(set(states[25:]), {"unconfirmed"})
        states = check_presence(Evidence(), [{0: CENTRE, 4: CENTRE, 8: CENTRE}],
                               [0, 25], 30, (150, 120))
        self.assertEqual(set(states[9:]), {"unconfirmed"})

    def test_a_widening_mask_touching_the_border_does_not_prove_absence(self):
        tracks = [{0: CENTRE, 4: CENTRE, 8: np.array([3, 30, 117, 80])}]
        states = check_presence(Evidence(), tracks, [0, 25], 30, (150, 120))
        self.assertEqual(set(states[9:]), {"unconfirmed"})

    def test_other_person_never_repairs_the_target_track(self):
        tracks = [{0: CENTRE, 5: CENTRE}]
        evidence = Evidence({index: [(CENTRE, OTHER)] for index in (1, 4)})
        states = check_presence(evidence, tracks, [0, 6], 30, (150, 120))
        self.assertEqual(states[1:5], ["unconfirmed"] * 4)

    def test_three_consistent_detections_recover_only_the_visible_island_in_a_long_gap(self):
        tracks = [{0: CENTRE, 30: CENTRE}]
        evidence = Evidence({index: [(CENTRE, SUBJECT)] for index in (9, 13, 17)})
        states = check_presence(evidence, tracks, [0, 31], 30, (150, 120))
        self.assertEqual(states[9:18], ["recovered"] * 9)
        self.assertEqual(states[3], "unconfirmed")
        self.assertEqual(set(tracks[0]), {0, 30})
        self.assertEqual(set(tracks[1]), set(range(9, 18)))

    @patch("clip2rig.tracking.sam_video.load_chunk")
    @patch("clip2rig.tracking.sam_video.propagate")
    def test_mask_bridge_requires_consistent_endpoints_in_the_same_shot(self, propagate, _load):
        tracks = [{0: CENTRE}, {4: CENTRE}]
        presence = ["tracked", "unconfirmed", "unconfirmed", "unconfirmed", "recovered"]
        propagate.return_value = ({index: CENTRE for index in range(5)}, None)
        bridge_mask_gaps(None, None, tracks, presence, [0, 2, 5], 20)
        propagate.assert_not_called()
        bridge_mask_gaps(None, None, tracks, presence, [0, 5], 20)
        self.assertEqual(presence, ["tracked"] + ["recovered"] * 4)
        self.assertEqual(set(tracks[0]), {0, 1, 2, 3})

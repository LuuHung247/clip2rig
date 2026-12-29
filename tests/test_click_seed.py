"""A click names a pixel of the person: SAM 2 is not started on somebody the click is not on."""

import contextlib
import unittest
from unittest import mock

import numpy as np

from clip2rig.tracking import sam_tracking, subject_tracking, sam_video, sam_click
from clip2rig.tracking.mask_pose import Mask

try:
    import torch
except ImportError:
    torch = None

SIZE = (100, 200)                       # height, width
BOX = np.array([20., 10., 90., 90.])    # the detector's box under the click: two people in it
CLICK = [70., 20.]


def area(x1, y1, x2, y2):
    mask = np.zeros(SIZE, bool)
    mask[y1:y2, x1:x2] = True
    return mask


OTHER, CLICKED = area(20, 30, 50, 90), area(60, 12, 85, 70)


class Model:
    """What the video predictor segments from the detector's box."""

    def __init__(self, box):
        self.box, self.asked = box, 0

    def init_state(self, **_):
        return {}

    def reset_state(self, _state):
        pass

    def add_new_points_or_box(self, _state, frame_idx, obj_id, **prompt):
        self.asked += 1
        return 0, [1], torch.from_numpy(np.where(self.box, 1., -1.)[None, None])


def stored(mask):
    """A mask as another member's cache holds it."""
    rows, columns = np.nonzero(mask)
    box = [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]
    return Mask(box, np.ones((64, 64), bool))


PART = area(65, 14, 75, 25)             # the hat of the clicked person


@unittest.skipIf(torch is None, "torch is not installed")
class ClickSeedTests(unittest.TestCase):
    def seed(self, box_mask, proposals=(), others=()):
        self.model, self.asked = Model(box_mask), []
        chunk = ([np.zeros((*SIZE, 3), np.uint8)], None)

        def propose(_image, point):
            self.asked.append(point)
            return list(proposals)

        with mock.patch.object(sam_video, "preloaded", lambda *a: contextlib.nullcontext()):
            return sam_click.click_seed(self.model, chunk, BOX, CLICK, [stored(o) for o in others], propose)

    def test_a_box_that_gives_the_clicked_person_is_kept(self):
        self.assertIsNone(self.seed(CLICKED))
        self.assertIsNone(self.seed(CLICKED, others=[OTHER]))
        self.assertEqual(self.asked, [])

    def assert_seed(self, expected, *args, **kwargs):
        _, mask = self.seed(*args, **kwargs)
        np.testing.assert_array_equal(mask, expected)

    def test_a_click_outside_the_box_mask_takes_the_largest_body_of_the_box(self):
        box, mask = self.seed(OTHER, [(PART, .9), (CLICKED, .5)])
        self.assertEqual(box.tolist(), [60., 12., 85., 70.])
        np.testing.assert_array_equal(mask, CLICKED)

    def test_beside_the_person_the_background_does_not_start(self):
        floor = area(0, 0, 200, 100)            # holds the click, runs out of the box
        gap = area(65, 14, 75, 25)              # holds the click, fills little of the box
        for found in (floor, gap, area(60, 12, 130, 95)):
            self.assertIsNone(self.seed(OTHER, [(found, .9)]))

    def test_a_hat_gives_way_to_its_wearer(self):
        self.assert_seed(CLICKED, OTHER, [(PART, .9), (CLICKED, .5)])
        self.assertIsNone(self.seed(OTHER, [(PART, .9)]))

    def test_a_box_that_gives_another_member_gives_way_to_a_proposal_inside_it(self):
        theirs = area(20, 30, 90, 90)           # the lower body in the box is the other member
        self.assert_seed(PART, theirs, [(PART, .9), (area(0, 0, 200, 100), .99)], others=[theirs])

    def test_a_proposal_on_another_body_is_not_taken_for_being_large(self):
        theirs = area(20, 30, 90, 90)
        self.assert_seed(PART, theirs, [(PART, .5), (area(20, 12, 90, 90), .9)], others=[theirs])

    def test_with_no_proposal_clear_of_the_box_mask_the_best_one_starts(self):
        theirs, best = area(20, 12, 90, 90), area(20, 12, 90, 70)
        self.assert_seed(best, theirs, [(area(30, 15, 90, 60), .2), (best, .4)], others=[area(20, 45, 90, 90)])

    def test_with_another_members_box_and_nothing_to_start_the_person_is_told(self):
        for found in (area(0, 0, 200, 100), area(0, 0, 0, 0)):
            with self.assertRaisesRegex(ValueError, "another character"):
                self.seed(OTHER, [(found, .9)], others=[OTHER])

    def test_a_click_just_beside_the_outline_is_on_the_person(self):
        # within 2% of the box's height (1.6 px): a person clicks no finer
        self.assertIsNone(self.seed(area(71, 12, 85, 70)))
        self.assertIsNotNone(self.seed(area(74, 12, 85, 70), [(CLICKED, .9)]))

    def test_a_click_that_segments_nothing_under_itself_changes_nothing(self):
        for found in (area(0, 0, 0, 0), OTHER):
            self.assertIsNone(self.seed(OTHER, [(found, .9)]))


class Reader:
    def __init__(self, reviewed=None):
        self.reviewed_boxes = reviewed or {}
        self.described = []

    def boxes(self, _index):
        return np.array([BOX])

    def describe(self, _index, boxes):
        self.described.append(boxes[0].tolist())
        return [None]

    def look(self, _index, box):
        return None


class SectionTests(unittest.TestCase):
    def sections(self, seeded, reader, cache=None, refused=None):
        runs = []

        def direction(_capture, _reader, _model, anchor, seed, start, end, step, size, reference, stride,
                      progress, skip=1, known=None, masks=None, first_mask=None):
            runs.append((seed.tolist(), known, first_mask))
            return {anchor: seed}, False

        with mock.patch.object(sam_video, "predictor", return_value=object()), \
                mock.patch.object(sam_video, "load_chunk", return_value=([], None)), \
                mock.patch.object(sam_click, "click_seed", return_value=seeded, side_effect=refused) as ask, \
                mock.patch.object(sam_tracking, "track_direction", side_effect=direction):
            sam_tracking.sam_sections(None, reader, {5: CLICK}, [(5, 0, 10)], (200, 100), "/models", 30,
                                      lambda *a: None, lambda reader, anchor, *a: (anchor, BOX),
                                      cuts=[0, 10], search_unmarked=False, cache=cache)
        return ask, runs

    def test_both_directions_start_from_the_clicked_person(self):
        seed = np.array([60., 12., 85., 70.])
        reader = Reader()
        _, runs = self.sections((seed, CLICKED), reader)
        self.assertEqual([(box, mask is CLICKED) for box, _, mask in runs], [(seed.tolist(), True)] * 2)
        self.assertEqual(reader.described, [seed.tolist()])

    def test_a_previous_run_on_the_other_person_is_not_spliced_back(self):
        cache = mock.Mock(**{"last_track.return_value": {7: BOX}, "section_key.return_value": "k",
                             "direction.return_value": None})
        _, runs = self.sections((np.array([60., 12., 85., 70.]), CLICKED), Reader(), cache)
        self.assertEqual([known for _, known, _ in runs], [{}, {}])
        _, runs = self.sections(None, Reader(), cache)
        self.assertEqual([known for _, known, _ in runs], [{7: BOX}] * 2)
        # tracks stored before clicks were checked are not reused for a click
        self.assertIn("click-checked", cache.section_key.call_args.args[4])

    def test_a_click_that_cannot_be_told_apart_says_which_frame(self):
        with self.assertRaises(sam_click.SharedBody) as failed:
            self.sections(None, Reader(), refused=sam_click.SharedBody())
        self.assertEqual(failed.exception.frame, 5)

    def test_a_box_drawn_by_hand_is_not_second_guessed(self):
        ask, runs = self.sections(None, Reader(reviewed={5: BOX.tolist()}))
        ask.assert_not_called()
        self.assertEqual([mask for _, _, mask in runs], [None, None])


class PartTests(unittest.TestCase):
    """A click that gave only a hat or a hand is said to the person, who can draw a box."""

    def parts(self, height, people, reviewed=()):
        boxes = np.array([BOX, *[[100, 0, 140, h] for h in people]], float)

        class Scored:
            def scored(self, _index):
                return boxes, np.ones(len(boxes))

        masks = {5: Mask([60, 10, 80, 10 + height], np.ones((64, 64), bool))}
        return subject_tracking.clicked_parts(Scored(), masks, {5: CLICK, 9: CLICK}, reviewed)

    def test_under_a_quarter_of_the_other_peoples_height_is_a_part(self):
        self.assertEqual(self.parts(20, [90, 100]), [5])
        self.assertEqual(self.parts(30, [90, 100]), [])

    def test_the_box_under_the_click_is_no_measure_and_alone_nothing_is_said(self):
        self.assertEqual(self.parts(5, []), [])

    def test_a_drawn_box_is_not_questioned(self):
        self.assertEqual(self.parts(20, [90, 100], reviewed={5}), [])


if __name__ == "__main__":
    unittest.main()

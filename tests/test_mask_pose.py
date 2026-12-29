import unittest

import numpy as np

from clip2rig.tracking.mask_pose import Mask, MaskStore, choose, on_subject, seen_only, usual_areas

NAMES = ("nose", "neck", "pelvis", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_hip", "right_hip", "left_knee", "right_knee", "left_hind_paw", "right_hind_paw")
BOX = (0., 0., 200., 400.)


def person(x, names=NAMES):
    """A standing skeleton centred on column x."""
    offsets = {"nose": (0, 40), "neck": (0, 80), "pelvis": (0, 200), "left_shoulder": (20, 80),
               "right_shoulder": (-20, 80), "left_elbow": (30, 140), "right_elbow": (-30, 140),
               "left_hip": (15, 200), "right_hip": (-15, 200), "left_knee": (15, 290),
               "right_knee": (-15, 290), "left_hind_paw": (15, 370), "right_hind_paw": (-15, 370)}
    return {n: (np.array([x + offsets[n][0], offsets[n][1]], float), True) for n in names}


def column(left, right, top=0., bottom=400.):
    """A mask of BOX filled between the given source columns and rows."""
    xs = (np.arange(64) + .5) * 200 / 64
    ys = (np.arange(64) + .5) * 400 / 64
    return Mask(BOX, np.outer((ys >= top) & (ys < bottom), (xs >= left) & (xs < right)))


class ChooseTest(unittest.TestCase):
    def test_keeps_fab_when_both_readings_sit_on_the_subject(self):
        self.assertEqual(choose(person(60), person(62), column(20, 100)), "fab")

    def test_takes_rtmpose_when_fab_read_the_person_in_front(self):
        self.assertEqual(choose(person(60), person(150), column(20, 100)), "rtmpose")

    def test_front_subject_keeps_its_own_reading_over_the_partner_hidden_behind(self):
        # The partner's joints project into the front person's silhouette, all
        # but one, so FAB on the partner still scores high.
        front, partner = person(90), person(40)
        self.assertEqual(choose(front, partner, column(30, 130)), "rtmpose")

    def test_a_tie_between_two_bodies_stays_with_the_previous_frame_s_body(self):
        front, partner, mask = person(90), person(40), column(0, 130)
        self.assertEqual(choose(front, partner, mask, previous=person(88)), "rtmpose")
        self.assertEqual(choose(front, partner, mask, previous=person(42)), "fab")
        self.assertEqual(choose(front, partner, mask), "fab")

    def test_reads_nothing_on_two_bodies_neither_solidly_on_the_subject(self):
        self.assertEqual(choose(person(90), person(40), column(50, 80)), "none")

    def test_two_readings_of_one_body_keep_fab_even_if_rtmpose_scores_higher(self):
        self.assertEqual(choose(person(90), person(82), column(68, 130)), "fab")

    def test_a_reading_of_another_body_with_few_joints_does_not_replace_fab(self):
        torso = person(90, ("neck", "pelvis", "left_shoulder", "left_hip"))
        self.assertEqual(choose(torso, person(40), column(30, 130)), "fab")

    def test_a_reading_without_one_read_joint_vetoes_nothing(self):
        fab, mask = person(65), column(55, 70)
        empty = {name: (point, name in ("neck", "pelvis")) for name, (point, _) in person(120).items()}
        self.assertEqual(choose(person(120), fab, mask), "none")
        self.assertEqual(choose(empty, fab, mask), "fab")

    def test_reads_nothing_when_neither_is_on_the_subject(self):
        self.assertEqual(choose(person(150), person(160), column(10, 80)), "none")

    def test_rejects_the_only_reading_on_someone_else(self):
        self.assertEqual(choose(person(150), None, column(10, 80)), "none")

    def test_legs_hidden_behind_another_person_are_not_punished(self):
        self.assertEqual(choose(person(60), person(60), column(20, 100, bottom=220)), "fab")

    def test_without_a_mask_the_old_rule_applies(self):
        self.assertEqual(choose(person(60), person(150), None), "fab")
        self.assertEqual(choose(person(60), None, None), "rtmpose")

    def test_fab_without_torso_is_not_taken(self):
        fab = person(60, ("nose", "left_elbow"))
        fab.update(neck=(np.zeros(2), False), pelvis=(np.zeros(2), False))
        self.assertEqual(choose(person(60), fab, column(20, 100)), "rtmpose")


class SliverTest(unittest.TestCase):
    def test_sliver_keeps_only_joints_that_are_seen(self):
        mask = column(40, 80, bottom=100)
        kept = seen_only(person(60), mask, usual=200. * 400. / 2)
        self.assertTrue(kept["neck"][1])
        self.assertFalse(kept["left_hind_paw"][1])

    def test_a_normally_visible_subject_keeps_every_joint(self):
        kept = seen_only(person(60), column(20, 100), usual=column(20, 100).area)
        self.assertTrue(all(good for _, good in kept.values()))

    def test_usual_area_is_the_median_of_the_section(self):
        masks = {0: column(0, 100), 1: column(0, 100), 2: column(0, 10)}
        areas = usual_areas(MaskStore(masks), {0: 0, 1: 0, 2: 0})
        self.assertAlmostEqual(areas[0], column(0, 100).area)


class StoreTest(unittest.TestCase):
    def test_masks_survive_the_cache(self):
        store = MaskStore({3: column(20, 100)})
        found = MaskStore.decode(store.encode()).get(3, BOX)
        np.testing.assert_array_equal(found.grid, column(20, 100).grid)

    def test_a_skipped_frame_uses_the_neighbour_moved_with_the_box(self):
        store = MaskStore({2: column(20, 100)})
        found = store.get(3, (10., 0., 210., 400.))
        self.assertEqual(found.box[0], 10.)

    def test_a_frame_with_a_mismatched_mask_does_not_borrow_a_neighbour(self):
        wide = Mask((0., 0., 900., 400.), column(20, 100).grid)
        self.assertIsNone(MaskStore({3: wide, 4: column(20, 100)}).get(3, BOX))

    def test_a_sliver_s_own_mask_counts_although_the_smoothed_box_misses_it(self):
        sliver = Mask((180., 300., 200., 330.), np.ones((64, 64), bool))
        store = MaskStore({1: column(0, 200), 2: column(0, 200), 3: sliver})
        self.assertIs(store.get(3, (150., 290., 200., 370.)), sliver)

    def test_a_mask_of_another_box_is_ignored(self):
        self.assertIsNone(MaskStore({2: column(20, 100)}).get(2, (600., 0., 800., 400.)))


class FrameEdgeTest(unittest.TestCase):
    def test_joints_below_the_frame_say_nothing_about_whose_body_it_is(self):
        # Legs out of frame: FAB's template still places them, RTMPose does not.
        rtmpose = person(60)
        for name in ("left_knee", "right_knee", "left_hind_paw", "right_hind_paw", "left_hip", "right_hip", "pelvis"):
            rtmpose[name] = (rtmpose[name][0], False)
        mask = column(20, 100, bottom=190)
        self.assertEqual(choose(rtmpose, person(60), mask, size=(200, 190)), "fab")

    def test_ears_and_eyes_are_not_counted_as_joints(self):
        joints = person(60)
        plain = on_subject(joints, column(20, 100))
        joints.update(ears=(np.array([190., 40.]), True), eyes=(np.array([190., 40.]), True))
        self.assertEqual(on_subject(joints, column(20, 100)), plain)


if __name__ == "__main__":
    unittest.main()

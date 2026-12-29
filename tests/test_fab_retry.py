"""The second FAB reading from a larger box, refereed by RTMPose."""

import unittest
from unittest import mock

import numpy as np

from clip2rig.pose import fab_retry

BOX = np.array([100., 100., 300., 500.])  # diagonal 447 px
NAMES = (*fab_retry.COCO, "neck", "pelvis")


def reading(shift=0., torso=True):
    return {name: (np.array([150. + 10 * i + shift, 200. + 15 * i]), torso or name not in ("neck", "pelvis"))
            for i, name in enumerate(NAMES)}


def opinion():
    points, scores = np.zeros((17, 2)), np.zeros(17)
    for name, index in fab_retry.COCO.items():
        points[index], scores[index] = reading()[name][0], .8
    return points, scores


def retry(first, second):
    with mock.patch.object(fab_retry.fab_reader, "read_with_yaw", return_value=(second, 30.)) as read:
        return fab_retry.retry("predictor", None, BOX, first, opinion()), read


class RetryTests(unittest.TestCase):
    def test_the_larger_box_replaces_a_reading_far_from_the_referee(self):
        better = reading(5)

        found, read = retry(reading(150), better)

        self.assertIs(found[0], better)
        self.assertEqual(found[1], 30.)
        np.testing.assert_allclose(read.call_args.args[2], [60, 20, 340, 580])

    def test_a_reading_that_agrees_is_not_read_again(self):
        found, read = retry(reading(20), reading())

        self.assertIsNone(found)
        read.assert_not_called()

    def test_the_first_reading_stays_unless_the_second_is_clearly_closer(self):
        self.assertIsNone(retry(reading(100), reading(95))[0])
        self.assertIsNone(retry(reading(150), reading(0, torso=False))[0])
        self.assertIsNone(retry(reading(150), None)[0])

    def test_without_a_referee_nothing_is_read(self):
        self.assertIsNone(fab_retry.retry("predictor", None, BOX, reading(150), None))
        self.assertEqual(fab_retry.opinions(None, [(0, None)], {0: (0, BOX)}), {})

    def test_the_referee_reads_only_frames_with_a_box(self):
        model = mock.Mock(return_value=(np.zeros((1, 17, 2)), np.ones((1, 17))))

        found = fab_retry.opinions(model, [(0, "a"), (1, "b")], {1: (0, BOX)})

        self.assertEqual(list(found), [1])
        model.assert_called_once()


if __name__ == "__main__":
    unittest.main()

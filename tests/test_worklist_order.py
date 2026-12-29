"""The doubtful drawings are asked worst first, not in film order."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clip2rig import worklist

A, B, C = "joint_missing", "readers_disagree", "limb_jump"


class OrderTest(unittest.TestCase):
    def asked(self, why, groups=None, cuts=(), **given):
        """[first frame] of the drawings a worklist asks, in its order."""
        groups = groups or [[t, t + 1] for t in range(len(why))]
        with tempfile.TemporaryDirectory() as folder:
            data = {"width": 100, "height": 100, "cuts": list(cuts), "frames": [{}] * len(why)}
            (Path(folder) / "rig.json").write_text(json.dumps(data), encoding="utf-8")
            with mock.patch.object(worklist, "drawings", lambda _folder: {"drawings": groups}), \
                    mock.patch.object(worklist, "doubts", lambda *_a: [set(reasons) for reasons in why]), \
                    mock.patch.object(worklist.shown, "read", lambda _path: (data, data)), \
                    mock.patch.object(worklist, "present", lambda *_a: {}):
                found = worklist.worklist(Path(folder), [], limit=99, **{"mode": "doubtful", **given})
        return [item["frame"] for item in found["drawings"]]

    def test_more_reasons_come_first_and_ties_keep_film_order(self):
        self.assertEqual(self.asked([[A], [], [A, B], [], [A, B, C], [], [B]]), [4, 2, 0, 6])

    def test_among_equals_the_longer_stretch_comes_first_in_film_order(self):
        self.assertEqual(self.asked([[A], [], [B], [C], [A], [], [A], [B]]), [2, 3, 4, 6, 7, 0])

    def test_a_cut_ends_a_stretch(self):
        self.assertEqual(self.asked([[A], [A], [A], [], [B], [B]], cuts=[1]), [1, 2, 4, 5, 0])

    def test_a_held_drawing_counts_its_worst_frame_not_all_its_reasons_together(self):
        why = [[A], [B], [C], [], [A, B]]
        self.assertEqual(self.asked(why, groups=[[0, 3], [3, 4], [4, 5]]), [4, 0])

    def test_pages_and_ranges_follow_the_same_order(self):
        why = [[A], [], [A, B], [], [A, B, C]]
        self.assertEqual(self.asked(why, offset=1), [2, 0])
        self.assertEqual(self.asked(why, end=3), [2, 0])

    def test_every_drawing_is_still_listed_in_film_order(self):
        self.assertEqual(self.asked([[A], [], [A, B]], mode="all"), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

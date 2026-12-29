import unittest

from clip2rig.agent_queue import anchors_for_round, holes, resolve


class HolesOnlyWhereAnAnchorCanHelp(unittest.TestCase):
    def test_keeps_long_untracked_runs_longest_first(self):
        labels = ["visible"] * 10 + ["unconfirmed"] * 20 + ["visible"] * 5 + ["lost_track"] * 40
        found = holes(labels, [0, len(labels)], 30)
        self.assertEqual([(h["start"], h["end"]) for h in found], [(35, 75), (10, 30)])

    def test_leaves_short_runs_rejected_joints_and_out_of_view_to_the_pipeline(self):
        labels = (["unconfirmed"] * 5 + ["visible"] * 5 + ["pose_rejected"] * 60
                  + ["out_of_view"] * 60)
        self.assertEqual(holes(labels, [0, len(labels)], 30), [])

    def test_runs_stop_at_shot_cuts(self):
        labels = ["unconfirmed"] * 40
        found = holes(labels, [0, 20, 40], 30)
        self.assertEqual([(h["start"], h["end"]) for h in found], [(0, 20), (20, 40)])

    def test_remembered_skips_are_not_asked_again(self):
        labels = ["unconfirmed"] * 60
        self.assertEqual(holes(labels, [0, 60], 30, skips=[[0, 50]]), [])
        self.assertEqual(len(holes(labels, [0, 60], 30, skips=[[0, 20]])), 1)


QUEUE = {
    "tasks": [
        {"id": "t1", "kind": "pick", "frame": 100, "start": 90, "end": 130,
         "candidates": [{"index": 0, "box": [10, 20, 50, 120]}, {"index": 1, "box": [300, 20, 340, 120]}],
         "window": [0., 0., 1.]},
        {"id": "t2", "kind": "look", "frame": 500, "start": 400, "end": 600, "candidates": [],
         "window": [0., 0., 4.], "size": [480, 270]},
    ],
    "checks": [{"id": "c1", "kind": "check", "frame": 270,
                "candidates": [{"index": 0, "box": [100, 100, 200, 300]}], "window": [0., 0., 2.]}],
}


class Answers(unittest.TestCase):
    def test_box_number_becomes_a_box_anchor(self):
        anchors, skips, confirmed = resolve(QUEUE, {"t1": 1, "c1": "ok"}, 1920, 1080)
        self.assertEqual(anchors, [{"frame": 100, "points": [[320., 70.]], "box": [300, 20, 340, 120]}])
        self.assertEqual((skips, confirmed), ([], [270]))

    def test_skip_is_remembered_as_a_range(self):
        _anchors, skips, _confirmed = resolve(QUEUE, {"t2": "skip"}, 1920, 1080)
        self.assertEqual(skips, [[400, 600]])

    def test_look_point_is_mapped_from_tile_to_frame_pixels(self):
        anchors, _skips, _confirmed = resolve(QUEUE, {"t2": {"point": [100, 50], "size": [480, 270]}}, 1920, 1080)
        self.assertEqual(anchors, [{"frame": 500, "points": [[400., 200.]]}])

    def test_wrong_identity_answers_with_the_right_box(self):
        anchors, _skips, confirmed = resolve(QUEUE, {"c1": 0}, 1920, 1080)
        self.assertEqual(anchors[0]["frame"], 270)
        self.assertEqual(confirmed, [])

    def test_rejects_unknown_tiles_boxes_and_shapes(self):
        for answers in ({"t9": 0}, {"t1": 5}, {"t1": [1, 2]}, {"c1": "skip"}, {"t2": {"point": [999, 10], "size": [480, 270]}}, {}, None):
            with self.assertRaises(ValueError):
                resolve(QUEUE, answers, 1920, 1080)


class NextRoundAnchors(unittest.TestCase):
    def test_keeps_every_anchor_so_no_shot_is_lost(self):
        existing = [{"frame": 10, "points": [[1, 1]], "auto": True, "main": True},
                    {"frame": 50, "points": [[2, 2]], "auto": True, "match": .4},
                    {"frame": 90, "points": [[4, 4]]}]
        added = [{"frame": 120, "points": [[5, 5]], "box": [0, 0, 10, 10]}]
        result = anchors_for_round(existing, added)
        self.assertEqual([a["frame"] for a in result], [10, 50, 90, 120])
        self.assertNotIn("auto", result[0])

    def test_answer_in_the_same_frame_replaces_a_wrong_automatic_anchor(self):
        existing = [{"frame": 50, "points": [[2, 2]], "auto": True}]
        added = [{"frame": 50, "points": [[9, 9]], "box": [0, 0, 18, 18]}]
        self.assertEqual(anchors_for_round(existing, added), added)


if __name__ == "__main__":
    unittest.main()

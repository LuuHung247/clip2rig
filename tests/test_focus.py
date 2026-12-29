"""The pictures an agent answers from: large where it matters, the whole frame small beside it."""

import unittest

import numpy as np

from clip2rig import agent_queue, focus


def inside(window, size, box):
    left, top, scale = window
    return (left <= box[0] and top <= box[1] and box[2] <= left + size[0] * scale + .5
            and box[3] <= top + size[1] * scale + .5)


class Focus(unittest.TestCase):
    def test_a_small_far_person_fills_a_tall_picture(self):
        box = [900, 300, 930, 380]
        window, size = focus.window([box], 1920, 1080)
        self.assertGreaterEqual(size[1], 480)
        self.assertTrue(inside(window, size, box))
        self.assertGreater((box[3] - box[1]) / window[2], 150)      # no longer tiny

    def test_everybody_asked_for_is_in_it_and_it_stays_inside_the_frame(self):
        for width, height, boxes in ((1280, 720, [[10, 200, 80, 600], [1100, 100, 1270, 700]]),
                                     (720, 1280, [[300, 50, 420, 1250]]), (640, 360, [])):
            with self.subTest(width=width, boxes=boxes):
                window, size = focus.window(boxes, width, height)
                self.assertTrue(all(inside(window, size, box) for box in boxes))
                left, top, scale = window
                self.assertGreaterEqual(min(left, top), 0)
                self.assertLessEqual(left + size[0] * scale, width + 1)
                self.assertLessEqual(top + size[1] * scale, height + 1)

    def test_the_whole_frame_stands_small_beside_it(self):
        frame = np.full((720, 1280, 3), 90, np.uint8)
        tile, window, size = focus.tile(frame, [[600, 200, 700, 500]], "frame 1 (0.0 s)")
        self.assertEqual(tile.shape[:2], (size[1], size[0] + focus.INSET_W))
        self.assertEqual(int(tile[size[1] // 2, size[0] // 2, 0]), 90)
        self.assertTrue((tile[:, size[0]:] == 90).all(axis=2).any())

    def test_the_label_says_the_time_of_the_frame_and_the_length_of_the_hole(self):
        self.assertEqual(agent_queue.label("t1", 342, 30., 129), "t1 · frame 342 (11.4 s), 4.3 s missing")
        self.assertEqual(agent_queue.label("c1", 30, 30.), "c1 · frame 30 (1.0 s)")

    def test_tiles_of_different_widths_leave_no_wide_grey_between_them(self):
        tiles = [np.zeros((480, w, 3), np.uint8) for w in (567, 1101, 1101)]
        pictures, places = focus.sheets(tiles)
        self.assertEqual(places, [(0, 0, 0), (0, 0, 488), (1, 0, 0)])
        self.assertEqual(pictures[0].shape[:2], (968, 1101))

    def test_where_the_person_was_last_seen(self):
        joints = lambda x: {"a": {"x": x, "y": 100, "status": "measured"}, "b": {"x": x, "y": 200, "status": "measured"}}
        frames = [{"joints": joints(n * 10), "available": n in (2, 8)} for n in range(10)]
        self.assertEqual(focus.last_seen(frames, [0, 10], 5, 640, 360), focus.subject_box(joints(20), 640, 360))
        self.assertEqual(focus.last_seen(frames, [0, 5, 10], 6, 640, 360), focus.subject_box(joints(80), 640, 360))
        self.assertIsNone(focus.last_seen(frames, [0, 2, 10], 0, 640, 360))


class Outlined(unittest.TestCase):
    def test_the_black_edge_has_the_width_of_the_text(self):
        picture = np.full((60, 420, 3), 128, np.uint8)
        focus.outlined(picture, "radius 23.5 px radius 23.5 px", (8, 40), .6, (0, 255, 255))
        dark, lit = (picture == 0).all(axis=2), (picture == (0, 255, 255)).all(axis=2)
        right = lambda mask: np.flatnonzero(mask.any(axis=0)).max()
        self.assertLessEqual(abs(int(right(dark)) - int(right(lit))), 2)


class LookPoint(unittest.TestCase):
    def test_a_point_is_read_in_the_picture_it_was_given_on(self):
        queue = {"tasks": [{"id": "t1", "kind": "look", "frame": 3, "candidates": [], "start": 0, "end": 9,
                            "window": [100., 50., .5], "size": [800, 480]}], "checks": []}
        added, _skips, _confirmed = agent_queue.resolve(queue, {"t1": {"point": [700, 400], "size": [800, 480]}}, 1280, 720)
        self.assertEqual(added[0]["points"], [[450.0, 250.0]])
        with self.assertRaises(ValueError):
            agent_queue.resolve(queue, {"t1": {"point": [801, 10], "size": [800, 480]}}, 1280, 720)


if __name__ == "__main__":
    unittest.main()

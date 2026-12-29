import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from clip2rig import card
from clip2rig.camera import deepflow, tracks
from clip2rig.camera.deepflow import DeepFlow, carried, grid_seeds, network_size

WIDTH, HEIGHT = 640, 360
SHIFT = 200         # pixels a frame during the whip: beyond plain flow on a smear


def scenery(width=2000, height=HEIGHT, seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (height // 12, width // 12)).astype(np.uint8)
    image = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(900):
        x, y = int(rng.integers(width)), int(rng.integers(height))
        cv2.rectangle(image, (x, y), (x + 14, y + 9), int(rng.integers(0, 256)), -1)
    return image


def whip(sharp=4, swing=(1, 2, 1), noise=1.5):
    """(grey frames, camera x per frame): still, a smeared pan there and back, still."""
    world, rng = scenery(), np.random.default_rng(1)
    blurred = len(swing)
    offsets = [0] * sharp + [SHIFT * k for k in swing] + [0] * sharp
    frames = []
    for row, x in enumerate(offsets):
        picture = world[:, x:x + WIDTH]
        if sharp <= row < sharp + blurred:
            picture = cv2.blur(world[:, x:x + WIDTH], (151, 1))
        frames.append(np.clip(picture + rng.normal(0, noise, picture.shape), 0, 255).astype(np.uint8))
    return frames, offsets


class ExactFlow:
    """Stands in for the network: knows how far each picture has panned."""

    def __init__(self, frames, offsets, error=0.):
        self.where = {frame.tobytes(): x for frame, x in zip(frames, offsets)}
        self.error, self.calls = error, 0

    def __call__(self, first, second):
        self.calls += 1
        step = self.where[second[..., 0].tobytes()] - self.where[first[..., 0].tobytes()]
        forward = np.zeros((*first.shape[:2], 2), np.float32)
        forward[..., 0] = -step + self.error
        backward = np.zeros_like(forward)
        backward[..., 0] = step - self.error
        return forward, backward


def run(frames, deep):
    tracker, seen = tracks.Tracker(deep), []
    mask = np.full((HEIGHT, WIDTH), 255, np.uint8)
    for row, grey in enumerate(frames):
        seen.append(tracker.step(row, grey, mask, mask, np.dstack([grey] * 3)))
    for row, ids, points in tracker.seeds:
        have = set(seen[row][0].tolist())
        new = [i for i, name in enumerate(ids) if name not in have]
        seen[row] = np.r_[seen[row][0], ids[new]], np.vstack([seen[row][1], points[new]])
    return seen


def motion(seen, first, second):
    """(shared points, their median motion, share within 1.5 px of it)."""
    a, b = dict(zip(*seen[first])), dict(zip(*seen[second]))
    moved = np.array([b[i] - a[i] for i in a.keys() & b.keys()])
    if not len(moved):
        return 0, None, 0.
    middle = np.median(moved, axis=0)
    return len(moved), middle, float((np.linalg.norm(moved - middle, axis=1) < 1.5).mean())


class RestartTest(unittest.TestCase):
    """Old points run out on a smear while the frames after it still show each
    other: they must be measured, not held against the last frame that worked."""

    def moving(self, seen, rows):
        for row in rows:
            count, moved, agreeing = motion(seen, row, row + 1)
            self.assertGreater(count, 30, row)
            self.assertAlmostEqual(float(moved[0]), -20, delta=1.5, msg=row)

    def test_a_scene_the_old_points_are_not_in_is_picked_up_from_the_next_frame(self):
        first, then = scenery(), scenery(seed=4)
        frames = [first[:, 20 * t:20 * t + WIDTH] for t in range(5)]
        frames += [then[:, 20 * t:20 * t + WIDTH] for t in range(5, 16)]
        self.moving(run(frames, None), range(5, 15))


class CarriedTest(unittest.TestCase):
    def test_a_motion_that_comes_back_is_believed(self):
        forward = np.tile(np.float32([10, 0]), (100, 200, 1))
        moved, believed = carried(np.float32([[50, 50], [195, 50]]), forward, -forward)
        np.testing.assert_allclose(moved[0], [60, 50])
        self.assertEqual(believed.tolist(), [True, False])    # the second leaves the picture

    def test_one_way_motion_and_the_edge_of_a_mover_are_not(self):
        forward = np.zeros((100, 200, 2), np.float32)
        points = np.float32([[50, 50]])
        self.assertFalse(carried(points, forward + 5, forward)[1][0])
        forward[45:56, 45:56] = 20           # a small thing moving its own way
        backward = np.zeros_like(forward)
        backward[45:56, 65:76] = -20
        self.assertFalse(carried(points, forward, backward)[1][0])

    def test_seeds_stay_on_background_and_clear_of_points(self):
        mask = np.zeros((128, 128), np.uint8)
        mask[:, :64] = 255
        seeds = grid_seeds(mask, np.float32([[16, 16]]))
        self.assertTrue((seeds[:, 0] < 64).all())
        self.assertNotIn([16, 16], seeds.tolist())
        self.assertEqual(len(seeds), 7)


class RescueTest(unittest.TestCase):
    def test_tracks_survive_a_blurred_pan_and_return_to_their_templates(self):
        frames, offsets = whip()
        deep = ExactFlow(frames, offsets, error=.8)        # the network is not sub-pixel
        seen = run(frames, deep)
        last = len(frames) - 1
        for row in range(1, len(frames)):
            count, middle, _ = motion(seen, row - 1, row)
            self.assertGreater(count, 40, f"row {row}")
            self.assertAlmostEqual(float(middle[0]), offsets[row - 1] - offsets[row], delta=2.)
        before, after = dict(zip(*seen[3])), dict(zip(*seen[last]))
        pan = np.float32([offsets[3] - offsets[last], 0])
        errors = np.linalg.norm([after[i] - before[i] - pan for i in before.keys() & after.keys()], axis=1)
        self.assertGreater(len(errors), 40)
        self.assertLess(float(np.median(errors)), .5)     # back on their templates, not .8 px a frame off
        self.assertGreater(deep.calls, 0)
        self.assertTrue(all(len(seen[row][0]) for row in range(last + 1)))

    def test_without_learned_flow_only_what_the_frames_show_is_measured(self):
        frames, offsets = whip()
        seen = run(frames, None)
        for row in (3, 6):          # sharp to smear: nothing links them
            self.assertEqual(motion(seen, row, row + 1)[0], 0, row)
        for row in (4, 5):          # smear to smear: fresh points, and right ones
            count, middle, _ = motion(seen, row, row + 1)
            self.assertGreater(count, 40, row)
            self.assertAlmostEqual(float(middle[0]), offsets[row] - offsets[row + 1], delta=2.)

    def test_sharp_footage_never_asks_the_network(self):
        world = scenery()
        frames = [world[:, 3 * i:3 * i + WIDTH].copy() for i in range(8)]
        deep = ExactFlow(frames, [3 * i for i in range(8)])
        run(frames, deep)
        self.assertEqual(deep.calls, 0)


class DeepFlowTest(unittest.TestCase):
    def test_without_weights_it_is_off_after_one_line(self):
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CLIP2RIG_CAMERA_WEIGHTS": folder}), \
                mock.patch.dict(deepflow._cache, clear=True):
            deep = DeepFlow()
            with self.assertLogs(deepflow.log, "WARNING") as logs:
                self.assertIsNone(deep(image, image))
                self.assertIsNone(deep(image, image))
            self.assertEqual(len(logs.output), 1)

    def test_a_card_that_stays_full_ends_the_solve_and_frees_the_network(self):
        deep, image = DeepFlow(), np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        with mock.patch.object(DeepFlow, "_run", side_effect=RuntimeError("CUDA out of memory")), \
                mock.patch.object(deep, "release") as release, mock.patch.object(deepflow.time, "sleep"), \
                self.assertRaises(card.CardBusy):
            deep(image, image)
        release.assert_called()

    def test_missing_weights_turn_the_flow_off(self):
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        with mock.patch.object(DeepFlow, "_run", side_effect=deepflow.Unavailable("no weights")), \
                self.assertLogs(deepflow.log, "WARNING"):
            deep = DeepFlow()
            deep(image, image)
        self.assertTrue(deep.off)

    def test_input_size_divides_by_eight_and_keeps_the_shape(self):
        self.assertEqual(network_size(960, 540), (640, 360))
        self.assertEqual(network_size(540, 960), (360, 640))


if __name__ == "__main__":
    unittest.main()

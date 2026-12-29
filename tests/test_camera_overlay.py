"""Overlays proven across cuts, and shots with no background left. No video files."""

import unittest
from unittest import mock

import cv2
import numpy as np

from clip2rig.camera import overlay, pinned

SIZE = (480, 270)


def scenery(seed, width=640, height=360):
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 120, np.uint8)
    for _ in range(700):
        x, y = int(rng.integers(width)), int(rng.integers(height))
        cv2.circle(image, (x, y), int(rng.integers(3, 12)), int(rng.integers(0, 256)), -1)
    return image


def shot(seed, step=3, frames=4):
    """A panning shot."""
    world = scenery(seed)
    return [world[40:310, 20 + step * 7 * k:500 + step * 7 * k].copy() for k in range(frames)]


def hud(frame, opacity=1.):
    drawn = np.zeros_like(frame)
    for image, value in ((drawn, 255),):
        cv2.rectangle(image, (20, 16), (200, 36), value, 2)
        cv2.putText(image, "PLAYER 1", (20, 60), cv2.FONT_HERSHEY_DUPLEX, .8, value, 2)
        cv2.putText(image, "CHANNEL", (330, 250), cv2.FONT_HERSHEY_DUPLEX, .9, value, 2)
    out = frame.astype(np.float32)
    out[drawn > 0] = (1 - opacity) * out[drawn > 0] + opacity * 250
    return out.astype(np.uint8), drawn > 0


def with_hud(frames, opacity=1., every=1):
    return [hud(f, opacity)[0] if k % every == 0 else f for k, f in enumerate(frames)]


TRUTH = hud(np.zeros(SIZE[::-1], np.uint8))[1]


def near(mask):
    return cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


class AcrossShotsTests(unittest.TestCase):
    def check_found(self, mask, recall=.8):
        self.assertGreater(mask[TRUTH].mean(), recall)
        self.assertLess(mask[~near(TRUTH)].mean(), .02)

    def test_what_survives_the_cuts_is_painted_on_locked_shots_too(self):
        samples = {0: with_hud(shot(1, step=0)), 1: with_hud(shot(2, step=0)), 2: with_hud(shot(3))}
        for mask in overlay.across_shots(samples).values():
            self.check_found(mask)

    def test_a_half_transparent_and_a_blinking_overlay_are_found(self):
        samples = {0: with_hud(shot(1), .65), 1: with_hud(shot(2), .65, every=2)}
        self.check_found(overlay.across_shots(samples)[0], recall=.75)

    def test_a_hud_on_only_some_shots_of_a_montage_is_found_on_those(self):
        samples = {0: with_hud(shot(1)), 1: shot(2), 2: with_hud(shot(3)), 3: shot(4)}
        found = overlay.across_shots(samples)
        self.check_found(found[2])
        self.assertLess(found[3].mean(), .02)

    def test_the_same_scenery_twice_keeps_all_its_background(self):
        back = shot(1)
        punched = [cv2.resize(f[50:220, 90:390], SIZE) for f in back]
        flashed = [(f * .5 + 127).astype(np.uint8) for f in back]
        for name, again in (("there and back", back), ("punch-in", punched), ("flash", flashed)):
            with self.subTest(name):
                for mask in overlay.across_shots({0: back, 1: again}).values():
                    self.assertFalse(mask.any())

    def test_a_flash_that_leaves_little_contrast_is_still_the_same_scenery(self):
        # soft scenery with a few crisp things: only those stay above the texture limit
        for strength in (.5, .35):
            soft = [cv2.addWeighted(cv2.GaussianBlur(f, (0, 0), 1.5), .3, f, 0, 80) for f in shot(1)]
            for frame in soft:
                cv2.putText(frame, "SIGN", (150, 150), cv2.FONT_HERSHEY_DUPLEX, 2., 255, 3)
            flashed = [(f * strength + 255 * (1 - strength)).astype(np.uint8) for f in soft]
            with self.subTest(strength):
                for mask in overlay.across_shots({0: soft, 1: flashed}).values():
                    self.assertFalse(mask.any())

    def test_two_sceneries_without_graphics_lose_nothing(self):
        for mask in overlay.across_shots({0: shot(1), 1: shot(2), 2: shot(3, step=0)}).values():
            self.assertLess(mask.mean(), .01)


class VideoTests(unittest.TestCase):
    def test_masks_come_at_the_work_size_from_one_read_and_blank_shots_get_none(self):
        frames = with_hud(shot(1)) + with_hud(shot(2)) + [np.zeros(SIZE[::-1], np.uint8)] * 4
        calls = []

        def reader(_video, _info, ranges, size):
            calls.append(size)
            for a, _b in ranges:
                yield a, cv2.cvtColor(cv2.resize(frames[a], size), cv2.COLOR_GRAY2BGR)

        spans = [{"start": k, "end": k + 4, "blank": k == 8} for k in (0, 4, 8)]
        with mock.patch.object(overlay, "read_frames", reader):
            found = overlay.video_overlays("v", {"width": 960, "height": 540, "fps": 24.}, spans)
        self.assertEqual((len(calls), found[2], found[0].shape), (1, None, (540, 960)))
        self.assertTrue(found[0].any())

    def test_black_side_bars_are_overlay_and_a_dark_backdrop_is_not(self):
        boxed = [np.pad(f[:, 60:420], ((0, 0), (60, 60))) for f in shot(1)]
        found = overlay.bars(boxed)
        self.assertTrue(found[:, :60].all())
        self.assertFalse(found[:, 70:410].any())
        dark = [np.zeros(SIZE[::-1], np.uint8)] * 3
        self.assertFalse(overlay.bars(dark).any())

    def test_evidence_from_inside_and_across_is_joined(self):
        one, two = np.eye(3, dtype=bool), np.zeros((3, 3), bool)
        two[0, 2] = True
        self.assertIs(overlay.combined(None, one), one)
        self.assertIs(overlay.combined(one, None), one)
        self.assertEqual(overlay.combined(one, two).sum(), 4)


def travel(world, step, frames=32, down=0):
    return [world[40 + down * k:310 + down * k, 20 + step * k:500 + step * k].copy() for k in range(frames)]


def noisy(frames, deviation, gain=1.):
    rng = np.random.default_rng(3)
    return [(f * gain + rng.normal(0, deviation, f.shape)).clip(0, 255).astype(np.uint8) for f in frames]


class InsideShotTests(unittest.TestCase):
    def check_found(self, frames, recall=.8):
        mask = overlay.inside_shot(with_hud(frames))
        self.assertGreater(mask[TRUTH].mean(), recall)
        self.assertLess(mask[~near(TRUTH)].mean(), .01)

    def check_nothing(self, frames):
        mask = overlay.inside_shot(frames)
        if mask is not None:
            self.assertLess(mask.mean(), .01)

    def test_graphics_are_found_in_a_pan_slow_or_fast_grainy_or_not(self):
        world = scenery(1, width=1400, height=500)
        self.check_found(travel(world, 8))
        self.check_found(travel(world, 1), recall=.7)
        self.check_found(noisy(travel(world, 8), 4))

    def test_a_far_background_that_barely_moves_stays(self):
        world, far = scenery(2, width=1400), scenery(3, width=1400)
        frames = travel(world, 8)
        for k, frame in enumerate(frames):
            frame[:110] = far[40:150, 20 + k // 2:500 + k // 2]
        self.check_nothing(frames)

    def test_a_followed_runner_may_go_the_scenery_may_not(self):
        frames = travel(scenery(4, width=1400), 8)
        runner = scenery(5, 70, 140)
        for frame in frames:
            frame[80:220, 200:270] = runner
        mask = overlay.inside_shot(frames)
        mask[70:230, 190:280] = False
        self.assertLess(mask.mean(), .01)

    def test_lines_along_the_motion_stay(self):
        """Stems in a tilt: the picture hardly changes along them."""
        rng = np.random.default_rng(6)
        world = np.full((800, 640), 130, np.uint8)
        for x in range(30, 620, 23):
            cv2.line(world, (x, 0), (x, 799), int(rng.integers(0, 90)), 4)
        world[:, :200] = scenery(7, 200, 800)
        self.check_nothing(travel(world, 0, down=12))

    def test_dark_film_loses_nothing(self):
        self.check_nothing(noisy(travel(scenery(8, width=1400), 8), 3, gain=.15))

    def test_no_camera_motion_is_no_evidence(self):
        locked = travel(scenery(9), 0)
        self.assertIsNone(overlay.inside_shot(noisy(locked, 3)))
        big = scenery(10, 900, 270)
        for k, frame in enumerate(locked):
            frame[:, 100:290] = big[:, 8 * k:8 * k + 190]       # a big actor
        self.assertIsNone(overlay.inside_shot(locked))
        self.assertIsNone(overlay.inside_shot(locked[:1]))

    def test_find_overlay_reads_once_and_gives_the_work_size(self):
        frames = with_hud(travel(scenery(11, width=1400), 8))
        info = {"width": 960, "height": 540, "fps": 24.}
        calls = []

        def read(_video, _info, ranges, size):
            calls.append(len(ranges))
            for index, _end in ranges:
                yield index, cv2.cvtColor(cv2.resize(frames[index], size), cv2.COLOR_GRAY2BGR)

        with mock.patch.object(overlay, "read_frames", read), mock.patch.object(pinned, "read_frames", read):
            mask = overlay.find_overlay("no-such-video", info, 0, len(frames))
            first = len(calls)
            overlay.find_overlay("no-such-video", info, 0, len(frames))
        self.assertEqual(mask.shape, (540, 960))
        self.assertEqual((first, len(calls)), (2, 2))      # the shot and its short pairs


class MeasurableTests(unittest.TestCase):
    def measurable(self, grey, cover=None):
        mask = np.full(grey.shape, 255, np.uint8)
        if cover:
            x0, y0, x1, y1 = cover
            mask[y0:y1, x0:x1] = 0
        return overlay.measurable([grey] * 3, [mask] * 3)

    def test_a_plain_backdrop_is_not_measurable_black_or_white(self):
        for value in (0, 250):
            grey = np.full((540, 960), value, np.uint8)
            grey[100:500, 300:660] = scenery(4, 360, 400)     # the characters, masked
            self.assertFalse(self.measurable(grey, cover=(300, 100, 660, 500)))

    def test_a_locked_scene_and_a_dark_noisy_one_are_measurable(self):
        real = cv2.resize(scenery(5), (960, 540))
        self.assertTrue(self.measurable(real))
        night = (real * .12).astype(np.float32) + np.random.default_rng(1).normal(0, 3, real.shape)
        self.assertTrue(self.measurable(night.clip(0, 255).astype(np.uint8)))

    def test_a_plain_drawing_with_a_few_things_in_it_is_measurable(self):
        grey = np.full((540, 960), 200, np.uint8)
        for x in range(40, 900, 90):
            for y in (60, 300, 460):
                cv2.rectangle(grey, (x, y), (x + 30, y + 24), 40, 2)
        self.assertTrue(self.measurable(grey))

    def shares(self, grey):
        return tuple(round(float(share), 2) for share in overlay._backdrop(grey, np.full(grey.shape, 255, np.uint8)))

    def test_a_flat_shaded_hall_is_measurable_though_its_floor_is_one_grey(self):
        hall = np.full((540, 960), 141, np.uint8)
        hall[:190] = 108
        for x in range(20, 960, 160):       # arches along the far wall, a drum before each
            cv2.ellipse(hall, (x + 50, 120), (45, 90), 0, 180, 360, 35, -1)
            cv2.rectangle(hall, (x + 5, 120), (x + 95, 185), 35, -1)
            cv2.rectangle(hall, (x + 105, 150), (x + 135, 215), 190, -1)
        plain, textured = self.shares(hall)
        self.assertGreaterEqual(plain, overlay.PLAIN)
        self.assertTrue(.2 < textured < .35, textured)      # as measured on such a film: 61 % and 28 %
        self.assertTrue(self.measurable(hall))

    def test_a_title_on_black_is_plain(self):
        title = np.zeros((540, 960), np.uint8)
        cv2.putText(title, "FIGHT PRACTICE", (280, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 200, 5)
        cv2.putText(title, "20-01-31", (400, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 200, 3)
        self.assertGreater(self.shares(title)[1], .05)
        self.assertFalse(self.measurable(title))

    def test_nothing_left_is_not_measurable(self):
        grey = scenery(6)
        self.assertFalse(overlay.measurable([grey], [np.zeros_like(grey)]))
        self.assertFalse(overlay.measurable([], []))


if __name__ == "__main__":
    unittest.main()

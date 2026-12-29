import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from clip2rig.clean import export, inpaint, regions
from clip2rig.pipeline import inspect_video
from clip2rig.tracking import frame_stream


class Flat(inpaint.Filler):
    """A stand-in for the network: fills with one green."""

    def __init__(self):
        super().__init__(None, "cpu", batch=3)
        self.seen = []

    def run(self, pictures, holes, scale=1):
        self.seen.append(pictures.shape)
        return np.full(pictures.shape, (0, 255, 0), np.uint8)


def nobody(image):
    return np.zeros((0, 4))


def video(path, frames=30, size=(320, 180), audio=True):
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size[0]}x{size[1]}:rate=24"]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440"]
    command += ["-frames:v", str(frames), "-shortest", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, check=True)


def read(path, info=(320, 180)):
    return [f.copy() for _i, f in frame_stream.frames(path, *info, None)]


class TilesTest(unittest.TestCase):
    def check(self, mask, size=(640, 360), context=48):
        covered = np.zeros(mask.shape, int)
        for x, y, part in inpaint.tiles(mask, size, context):
            high, wide = part.shape
            self.assertTrue(0 <= x <= mask.shape[1] - wide and 0 <= y <= mask.shape[0] - high)
            covered[y:y + high, x:x + wide] += part
            rows, columns = np.nonzero(part)
            for near, start, limit, side in ((rows, y, mask.shape[0], high), (columns, x, mask.shape[1], wide)):
                self.assertTrue(start == 0 or near.min() >= context)
                self.assertTrue(start + side == limit or near.max() < side - context)
        np.testing.assert_array_equal(covered, mask.astype(int))

    def test_every_masked_pixel_is_in_exactly_one_tile(self):
        random = np.random.default_rng(1)
        for _ in range(20):
            mask = np.zeros((1080, 1920), bool)
            for _box in range(5):
                x, y = random.integers(0, 1900), random.integers(0, 1060)
                mask[y:y + random.integers(1, 400), x:x + random.integers(1, 1600)] = True
            self.check(mask)

    def test_a_small_mark_takes_one_tile(self):
        mask = np.zeros((1080, 1920), bool)
        mask[20:80, 30:200] = True
        self.assertEqual(len(inpaint.tiles(mask)), 1)

    def test_a_picture_smaller_than_a_tile(self):
        mask = np.zeros((90, 130), bool)
        mask[:, 60:70] = True
        self.check(mask)

    def test_only_masked_pixels_change_and_odd_sizes_are_padded(self):
        random = np.random.default_rng(2)
        frame = random.integers(0, 255, (187, 331, 3), np.uint8)
        before, mask = frame.copy(), np.zeros((187, 331), bool)
        mask[10:50, 100:300] = True
        filler = Flat()
        filler([frame], [0], {0: mask})
        np.testing.assert_array_equal(frame[~mask], before[~mask])
        self.assertTrue((frame[mask] == (0, 255, 0)).all())
        self.assertTrue(all(h % 8 == 0 and w % 8 == 0 for _n, h, w, _c in filler.seen))


class ExportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source, self.out = self.folder / "in.mp4", self.folder / "out.mp4"
        video(self.source)

    def run_clean(self, find, filler=None):
        with patch.object(export, "CHUNK", 8):
            return export.clean_video(self.source, self.out, filler=filler or Flat(), find=find,
                                      detector=nobody, lock=False)

    def test_an_unmasked_video_is_returned_as_it_is(self):
        report = self.run_clean(lambda *_: ([{"start": 0, "end": 30}], {}))
        self.assertFalse(report["changed"])
        self.assertEqual(self.out.read_bytes(), self.source.read_bytes())

    def test_frames_and_sound_are_kept_and_a_cut_changes_the_mask(self):
        left, right = np.zeros((180, 320), bool), np.zeros((180, 320), bool)
        left[20:60, 20:80], right[100:150, 200:280] = True, True
        spans = [{"start": 0, "end": 13}, {"start": 13, "end": 30}]
        given = []

        class Spy(Flat):
            def __call__(self, frames, keys, masks):
                given.extend(keys)
                super().__call__(frames, keys, masks)

        report = self.run_clean(lambda *_: (spans, {0: left, 1: right}), Spy())
        self.assertEqual(report["frames"], 30)
        self.assertEqual(given, [0] * 13 + [1] * 17)
        _video, audio, rate = inspect_video(self.out)
        self.assertIsNotNone(audio)
        self.assertEqual(rate, 24)
        source, out = read(self.source), read(self.out)
        self.assertEqual(len(out), 30)
        inner = np.s_[30:50, 30:70]
        for number, frame in enumerate(out):
            green = frame[inner][..., 1].mean() > 230 and frame[inner][..., 2].mean() < 40
            self.assertEqual(bool(green), number < 13, number)
        kept = ~(left | right)
        self.assertLess(np.abs(out[5].astype(int) - source[5])[kept].mean(), 3)

    def test_a_person_under_a_caption_is_marked(self):
        mask = np.zeros((180, 320), bool)
        mask[150:170, 100:200] = True
        spans = [{"start": 0, "end": 30}]
        shares = regions.under_people(self.source, {"width": 320, "height": 180, "fps": 24.}, spans,
                                      {0: mask}, lambda image: np.array([[90., 100., 150., 180.]]))
        self.assertEqual(sorted(shares), list(range(30)))
        self.assertTrue(.4 < shares[0] < .8)

    def test_equal_masks_in_a_row_are_one_span(self):
        first, second = np.zeros((4, 6), np.uint8), np.zeros((4, 6), np.uint8)
        first[1, 2] = second[3, 5] = 255
        blank = np.zeros((4, 6), np.uint8)
        spans, masks = regions.runs(enumerate([blank, first, first, second, blank]))
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(0, 1), (1, 3), (3, 4), (4, 5)])
        self.assertEqual(sorted(masks), [1, 2])
        np.testing.assert_array_equal(masks[2], second > 0)
        self.assertIsNone(masks.get(0))

    def test_gaps_between_strokes_and_their_rim_are_taken_in(self):
        mask = np.zeros((1080, 1920), np.uint8)
        mask[500:520, 300:310] = mask[500:520, 322:332] = 255
        wide = regions.widened(mask)
        self.assertTrue(wide[495:525, 295:337].all())
        self.assertFalse(wide[:, :290].any() or wide[:, 345:].any())

    def test_a_large_picture_is_filled_at_half_size(self):
        import torch
        seen = []
        def net(image, mask):
            seen.append(tuple(image.shape[2:]))
            return image * (1 - mask) + mask * .5
        frame = np.full((1080, 1920, 3), 90, np.uint8)
        frame[500:520, 300:420] = 255
        mask = np.zeros((1080, 1920), bool)
        mask[500:520, 300:420] = True
        before = frame.copy()
        inpaint.Filler(net, torch.device("cpu"))([frame], [0], {0: mask})
        self.assertEqual(seen, [(360, 640)])
        np.testing.assert_array_equal(frame[~mask], before[~mask])
        self.assertLess(abs(int(frame[510, 360, 0]) - 128), 3)

    def test_a_fixed_mask_is_scaled_to_the_video(self):
        image = np.zeros((90, 160), np.uint8)
        image[:45] = 255
        _spans, masks = regions.fixed({"width": 320, "height": 180, "frameCount": 30}, image)
        self.assertEqual(masks[0].shape, (180, 320))
        self.assertAlmostEqual(masks[0].mean(), .5)

    def test_boxes_hold_only_on_their_frames(self):
        spans, masks = regions.boxes({"frameCount": 30, "width": 320, "height": 180}, [
            {"box": [0, 0, 40, 20]}, {"box": [100, 100, 400, 200], "frames": [10, 20]}])
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(0, 10), (10, 20), (20, 30)])
        self.assertEqual([int(m.sum()) for m in masks.values()], [800, 800 + 220 * 80, 800])
        with self.assertRaises(ValueError):
            regions.boxes({"frameCount": 30, "width": 320, "height": 180}, [{"box": [5, 5, 5, 9]}])

    def test_a_missing_or_wrong_model_is_said(self):
        with patch.dict(os.environ, {"CLIP2RIG_CLEAN_MODEL": str(self.folder / "none.pt")}):
            with self.assertRaisesRegex(inpaint.Unavailable, "missing"):
                inpaint.load("cpu")
        (self.folder / "bad.pt").write_bytes(b"x")
        with patch.dict(os.environ, {"CLIP2RIG_CLEAN_MODEL": str(self.folder / "bad.pt")}):
            with self.assertRaisesRegex(inpaint.Unavailable, "checksum"):
                inpaint.load("cpu")


if __name__ == "__main__":
    unittest.main()

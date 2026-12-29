"""What the suggestion of a film rate says, on files where it must not be taken for granted.

Nothing is ever converted without a person: each made-up file here carries a film
cadence and, somewhere, something that really moves at the file's rate. No level
separates the faintest of that from codec noise.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from clip2rig import pipeline

WIDTH, HEIGHT, BITS = 640, 360, 10
FRAMES = 360        # six seconds at 60


def scenery(width):
    rng = np.random.default_rng(0)
    picture = np.full((HEIGHT, width), 70, np.uint8)
    for i in range(width // 8):
        x, y = int(rng.integers(0, width - 40)), int(rng.integers(100, HEIGHT - 40))
        cv2.rectangle(picture, (x, y), (x + int(rng.integers(8, 40)), y + int(rng.integers(8, 40))),
                      int(rng.integers(50, 95)), -1 if i % 3 else 2)    # a quiet stage
    return picture


BACK = scenery(WIDTH * 6)


def number(picture, n):
    for bit in range(BITS):
        picture[30:80, 12 + bit * 62:60 + bit * 62] = 235 if n >> bit & 1 else 16
    return picture


def frame(n, scroll=0):
    """Film frame n over a stage moved `scroll` pixels."""
    picture = number(BACK[:, scroll:scroll + WIDTH].copy(), n)
    x = 20 + n * 9 % 560
    picture[200:260, x:x + 50] = 225
    return picture


def cadence(t, rate):
    return t * rate // 60


def encode(path, pictures, *codec, rate=60):
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", str(rate), "-i", "-", *(codec or ("-c:v", "libx264", "-crf", "20")), "-pix_fmt", "yuv420p",
               str(path)]
    subprocess.run(command, input=b"".join(picture.tobytes() for picture in pictures), check=True)


def numbers(video):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)
    return [sum(1 << bit for bit in range(BITS) if f[45:65, 24 + bit * 62:48 + bit * 62].mean() > 125)
            for f in frames]


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def prepared(self, pictures, *codec, again=(), **how):
        source = self.folder / "source.mp4"
        encode(source, pictures, *codec)
        if again:
            second = self.folder / "second.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), *again, "-pix_fmt", "yuv420p",
                            str(second)], check=True)
            source = second
        return pipeline.prepare_video(source, self.folder / "preview.mp4", **how)

    def left_alone(self, pictures):
        """The suggestion for a file that is kept as it is, or None."""
        info = self.prepared(pictures)
        self.assertEqual((info["fps"], info["frameCount"]), (60., len(pictures)))
        self.assertNotIn("cadence", info)
        return info.get("filmRate")


class RealMotionTest(Case):
    def test_a_stage_scrolling_at_60_under_a_slower_sprite(self):
        for rate, speed in ((30, 5), (24, 2), (15, 1), (12, 3)):
            with self.subTest(sprite=rate, pixels_per_frame=speed):
                found = self.left_alone([frame(cadence(t, rate), t * speed) for t in range(FRAMES)])
                if found:
                    self.assertEqual(found["moving"], 1)
                    self.assertLess(found["at"][0], .5)

    def test_faint_fast_and_short_motion_is_never_converted_by_itself(self):
        def dot(t, picture):
            x = 40 + t * 2 % 560
            picture[130:138, x:x + 8] = 110

        def line(t, picture):
            cv2.line(picture, (20 + t * 6 % 600, 90), (20 + t * 6 % 600, 180), 110, 1, cv2.LINE_AA)

        def attack(t, picture):     # six frames at 60 every two seconds
            if t % 120 in range(40, 46):
                cv2.line(picture, (420, 190), (600, 100 + (t % 120 - 40) * 20), 235, 10)

        for draw in (dot, line, attack):
            with self.subTest(draw.__name__):
                pictures = []
                for t in range(FRAMES):
                    picture = frame(cadence(t, 24))
                    draw(t, picture)
                    pictures.append(picture)

                self.left_alone(pictures)

    def test_a_stretch_of_true_60_is_pointed_at(self):
        pictures = [frame(cadence(t, 30) % 1000) for t in range(1200)]
        pictures += [frame(t % 1000, t * 2) for t in range(600)]
        pictures += [frame(cadence(t, 30) % 1000) for t in range(1200)]

        found = self.left_alone(pictures)

        if found:
            # one or more of the windows looked at fall into the ten seconds from 20 s
            self.assertGreaterEqual(found["moving"], 1)
            self.assertTrue(all(19 <= second <= 30 for second in found["at"]), found["at"])

    def test_frames_dropped_every_so_often_keep_time_or_nothing_is_offered(self):
        for every in (30, 42, 60, 90, 120):
            with self.subTest(dropped_every=every):
                pictures = [frame(cadence(t, 24) % 1000) for t in range(1800)]
                pictures = [picture for i, picture in enumerate(pictures) if i % every != every - 1]

                info = self.prepared(pictures, film=True)

                if "cadence" not in info:
                    continue
                first = {}      # the file frame where each film frame appears first
                for i, n in enumerate(cadence(t, 24) for t in range(1800) if t % every != every - 1):
                    first.setdefault(n, i)
                shown = numbers(self.folder / "preview.mp4")
                late = [abs(k / info["fps"] - first[n] / 60) for k, n in enumerate(shown)
                        if n in first and (k == 0 or shown[k - 1] != n)]
                self.assertLessEqual(max(late), .0425)


class CleanFilmTest(Case):
    def film(self):
        return [frame(cadence(t, 24)) for t in range(FRAMES)]

    def suggested_then_converted(self, info):
        self.assertEqual((info["fps"], info["frameCount"]), (60., FRAMES))
        found = info["filmRate"]
        self.assertEqual(found["fps"], 24.)
        self.assertAlmostEqual(found["repeated"], .6, delta=.05)     # measured: noise costs a little
        chosen = pipeline.prepare_video(self.folder / "source.mp4", self.folder / "chosen.mp4", film=True)
        self.assertEqual((chosen["fps"], chosen["frameCount"]), (24., 144))
        self.assertNotIn("filmRate", chosen)
        self.assertEqual(numbers(self.folder / "chosen.mp4"), list(range(144)))
        return found

    def test_a_clean_film_has_nothing_moving(self):
        x264 = ("-c:v", "libx264", "-crf")
        for crf in ("18", "28"):
            with self.subTest(crf=crf):
                self.assertEqual(self.suggested_then_converted(self.prepared(self.film(), *x264, crf))["moving"], 0)

    def test_film_grain_is_still_suggested(self):
        rng = np.random.default_rng(1)
        grained = [np.clip(frame(n) + rng.normal(0, 8, (HEIGHT, WIDTH)), 0, 255).astype(np.uint8) for n in range(144)]

        self.suggested_then_converted(self.prepared([grained[cadence(t, 24)] for t in range(FRAMES)]))

    def test_a_very_coarse_file_is_still_suggested(self):
        self.suggested_then_converted(self.prepared(self.film(), "-c:v", "libx264", "-crf", "35"))


class MixedFileTest(Case):
    def test_the_share_said_is_the_measured_one_and_a_mixed_file_gets_no_suggestion(self):
        for part in (0., .1, .25, .5, .7):
            with self.subTest(part_at_60=part):
                pictures = []
                for t in range(1800):
                    picture = frame(cadence(t, 24) % 1000)
                    if t >= 1800 * (1 - part):      # something small moves on every frame
                        picture[130:146, 40 + t * 2 % 560:56 + t * 2 % 560] = 150
                    pictures.append(picture)

                found = self.prepared(pictures).get("filmRate")

                if part >= .25:
                    self.assertIsNone(found)
                else:
                    self.assertAlmostEqual(found["repeated"], .6 * (1 - part), delta=.04)

if __name__ == "__main__":
    unittest.main()

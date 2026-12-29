"""A slower film stored at a higher rate is found and undone, and nothing else is.

Every made-up film carries its frame number as black and white blocks, so the
copy can be read back: every film frame once, in order.
"""

from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from clip2rig import cadence, pipeline

SIXTY, FILM = Fraction(60), Fraction(24)
NTSC = Fraction(24000, 1001)


def flags_of(film, rate=SIXTY, seconds=8, phase=0.):
    """Which frames of a file at `rate` show a new frame of a film at `film`."""
    step = float(rate / film)
    shown = np.floor((np.arange(int(seconds * rate)) - phase) / step + 1e-6).astype(int)
    return np.r_[True, np.diff(shown) != 0]


class FindTest(unittest.TestCase):
    def test_common_cadences(self):
        for film, rate in ((24, 60), (25, 60), (30, 60), (24, 30), (25, 50)):
            with self.subTest(film=film, rate=rate):
                found = cadence.find(flags_of(Fraction(film), Fraction(rate)), Fraction(rate))

                self.assertEqual(found[0], film)

    def test_a_minute_tells_23976_from_24(self):
        for film in (NTSC, FILM):
            with self.subTest(film=film):
                flags = flags_of(film, seconds=60)

                rate, sections = cadence.find(flags, SIXTY)
                chosen = cadence.picks(flags, SIXTY, rate, sections)

                self.assertEqual(rate, film)
                late = chosen - np.arange(len(chosen)) * float(SIXTY / film)
                self.assertLess(np.abs(late).max(), 2.5)

    def test_a_phase_jump_is_followed_and_still_parts_decide_nothing(self):
        flags = np.r_[flags_of(FILM, seconds=4), np.zeros(600, bool), flags_of(FILM, seconds=4, phase=1.)]

        film, sections = cadence.find(flags, SIXTY)
        chosen = cadence.picks(flags, SIXTY, film, sections)

        self.assertEqual(film, FILM)
        self.assertEqual(len(chosen), round(len(flags) / 2.5))
        taken = np.searchsorted(chosen, np.r_[np.flatnonzero(flags), len(flags)])
        self.assertLessEqual(int((np.diff(taken)[:-1] == 0).sum()), 1)     # one jump, one picture

    def test_every_section_keeps_its_own_time_and_loses_only_at_its_jump(self):
        rng = np.random.default_rng(1)
        flags = np.concatenate([flags_of(FILM, seconds=int(rng.integers(2, 5)), phase=float(rng.choice([0, .5, 1, 1.5])))[
            :-int(rng.integers(1, 5))] for _ in range(20)])
        changes = np.flatnonzero(flags)

        chosen = cadence.picks(flags, SIXTY, *cadence.find(flags, SIXTY))

        shown = changes[np.searchsorted(changes, chosen, side="right") - 1]
        first = np.r_[True, np.diff(shown) != 0]
        late = (np.arange(len(chosen)) * 2.5 - shown)[first] / 60
        self.assertLess(np.abs(late).max(), 1 / 24)
        lost = len(changes) - len(np.unique(shown))
        self.assertLessEqual(lost, 19)

    def test_a_short_clip_is_taken_for_the_whole_rate(self):
        self.assertEqual(cadence.find(flags_of(NTSC, seconds=8), SIXTY)[0], FILM)

    def test_no_cadence(self):
        every = np.ones(600, bool)
        now_and_then = np.ones(600, bool)
        now_and_then[::23] = False          # a file that doubled a frame here and there
        still = np.zeros(600, bool)
        for name, flags, rate in (("true 60", every, 60), ("single repeats", now_and_then, 30),
                                  ("nothing moves", still, 60), ("no room", flags_of(FILM, Fraction(25)), 25)):
            with self.subTest(name):
                self.assertIsNone(cadence.find(flags, Fraction(rate)))

    def test_noise_on_every_frame_is_no_evidence(self):
        noise = np.random.default_rng(0).uniform(10, 14, 600)

        found = cadence.classify(noise, noise)

        self.assertLess(found.mean(), .05)


WIDTH, HEIGHT, BITS = 320, 180, 10


def drawing(n):
    picture = np.full((HEIGHT, WIDTH), 40, np.uint8)
    for bit in range(BITS):
        picture[20:60, 6 + bit * 31:30 + bit * 31] = 230 if n >> bit & 1 else 20
    x = 10 + n * 7 % 260
    picture[100:150, x:x + 40] = 200
    return picture


def numbers(video):
    """The film frame each frame of `video` shows."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)
    return [sum(1 << bit for bit in range(BITS) if frame[30:50, 10 + bit * 31:26 + bit * 31].mean() > 125)
            for frame in frames]


def write(path, pictures, rate, *codec, filters="null"):
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", str(rate), "-i", "-", "-vf", filters, *(codec or ("-c:v", "libx264", "-crf", "20")),
               "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, input=b"".join(picture.tobytes() for picture in pictures), check=True)


class PrepareTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def prepared(self, source, film=True):
        """`film`: converted as a person would choose it. These drawings are tiny
        and hard-edged, so their encoders' ringing reads as movement and they pass
        for mixed files; that test is off here (see test_cadence_guard) so that the
        conversion itself is tried."""
        with mock.patch.object(cadence, "MIXED", 0.):
            info = pipeline.prepare_video(source, self.folder / "preview.mp4", film=film)
        return info, numbers(self.folder / "preview.mp4")

    def test_24_in_60_by_several_encoders_gives_every_frame_once(self):
        film = [drawing(n) for n in range(96)]
        for codec, suffix in ((("-c:v", "libx264", "-crf", "30"), "mp4"),
                              (("-c:v", "mpeg4", "-q:v", "5"), "mp4"),
                              (("-c:v", "libvpx-vp9", "-b:v", "300k"), "webm")):
            with self.subTest(codec=codec[1]):
                source = self.folder / f"source.{suffix}"
                write(source, film, 24, *codec, filters="fps=60")

                info, shown = self.prepared(source)

                self.assertEqual(shown, list(range(96)))
                self.assertEqual((info["fps"], info["frameCount"], info["duration"]), (24., 96, 4.))
                self.assertEqual(info["cadence"]["originalFps"], 60.)

    def test_a_cut_inside_a_step_and_a_dissolve_lose_no_frame(self):
        stored = [drawing(int(t * 2 // 5)) for t in range(300)]
        del stored[147]                              # an edit at the file's rate
        for i, t in enumerate(range(60, 72)):       # a dissolve made at the file's rate
            stored[t] = (stored[t] * (1 - i / 24) + stored[t + 40] * (i / 24)).astype(np.uint8)
        source = self.folder / "source.mp4"
        write(source, stored, 60)

        info, shown = self.prepared(source)

        self.assertEqual(info["fps"], 24.)
        outside = [n for n in range(120) if not 22 <= n <= 30]
        self.assertEqual([n for n in outside if shown.count(n) != 1], [])

    def test_sound_stays_and_a_true_60_film_is_untouched(self):
        source = self.folder / "source.mp4"
        write(source, [drawing(n) for n in range(180)], 60)

        info, shown = self.prepared(source, film=False)

        self.assertEqual(shown, list(range(180)))
        self.assertEqual(info["fps"], 60.)
        self.assertNotIn("cadence", info)

        write(source, [drawing(n) for n in range(72)], 24, filters="fps=60")
        with_sound = self.folder / "sound.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-f", "lavfi", "-i",
                        "sine=duration=3", "-c:v", "copy", "-c:a", "aac", str(with_sound)], check=True)

        info, shown = self.prepared(with_sound)

        self.assertEqual((info["fps"], info["audio"], len(shown)), (24., True, 72))


if __name__ == "__main__":
    unittest.main()

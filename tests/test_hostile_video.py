"""A file sent as a video that opens other files, never ends or grows, and every ordinary container beside it."""

import subprocess
import sys
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from clip2rig import cadence, pipeline, upload_input
from clip2rig.tracking import frame_stream

# extension: how ffmpeg is told to write it
CONTAINERS = {
    "mp4": [], "mov": [], "mkv": [], "avi": [], "ts": [], "flv": [], "mxf": ["-c:v", "mpeg2video"],
    "webm": ["-c:v", "libvpx"], "ogv": ["-c:v", "libtheora"], "wmv": [], "mpg": [], "3gp": ["-c:v", "mpeg4"],
    "gif": [], "nut": ["-c:v", "mpeg4"], "h264": [], "m4v": [], "mjpeg": [], "y4m": [], "vob": ["-f", "vob"],
    "dv": ["-s", "720x576"], "gxf": ["-s", "720x576", "-c:v", "mpeg2video"], "rm": ["-c:v", "rv20", "-s", "176x144"],
    "apng": [], "ivf": ["-c:v", "libvpx"], "swf": ["-c:v", "flv1"], "asf": [],
}


def ff(*arguments):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, arguments)], check=True)


def hls(url, end="#EXT-X-ENDLIST\n"):
    return f"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:3\n#EXTINF:2.0,\n{url}\n{end}"


def dash(url):
    return (f'<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" '
            f'mediaPresentationDuration="PT2S" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011"><Period>'
            f'<AdaptationSet mimeType="video/mp4"><Representation id="1" codecs="avc1.42c00d" bandwidth="1000" '
            f'width="160" height="90"><BaseURL>{url}</BaseURL></Representation></AdaptationSet></Period></MPD>')


@unittest.skipUnless(frame_stream.available(), "needs ffmpeg")
class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.clip = cls.root / "private.ts"
        ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=1", "-c:v", "libx264", "-threads", "1", cls.clip)
        ff("-i", cls.clip, "-c", "copy", cls.root / "private.mp4")

    def setUp(self):
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(pipeline, "hardware_encoder", lambda: False).start()
        self.output = self.root / "preview.mp4"
        self.output.unlink(missing_ok=True)

    def sent(self, content):
        path = self.root / "original"
        path.write_text(content)
        return path


class Playlists(Case):
    def cases(self):
        inside, film = f"file://{self.clip}", f"file://{self.root}/private.mp4"
        return {"hls": hls(inside), "hls, plain path": hls(self.clip), "hls, mp4": hls(film),
                "hls without its end": hls(inside, end=""), "dash": dash(film),
                "concat": f"ffconcat version 1.0\nfile '{self.clip}'\n"}

    def test_none_is_opened(self):
        for name, content in self.cases().items():
            with self.subTest(name):
                began = time.monotonic()
                with self.assertRaises(subprocess.CalledProcessError):
                    pipeline.prepare_video(self.sent(content), self.output)
                self.assertLess(time.monotonic() - began, 10)
                self.assertFalse(self.output.exists())

    def test_nor_by_a_reader_that_was_not_told_what_ffprobe_found(self):
        source = self.sent(hls(f"file://{self.clip}"))
        probe = pipeline.probe_media(self.clip)
        rate = Fraction(25)
        found = Fraction(25), [(0, 0.)], range(25)
        readers = {
            "look": lambda: cadence.differences(source, "null"),
            "encode": lambda: pipeline.encode(pipeline.encode_command(source, self.output, None, rate), 1, print),
            "film rate": lambda: pipeline.write_at_film_rate(source, self.output, probe, rate, found, print),
        }
        for name, read in readers.items():
            with self.subTest(name), self.assertRaises((subprocess.CalledProcessError, KeyError)):
                read()
        copying = pipeline.copy_command(source, self.output, probe, rate, "{}")
        self.assertIn("-format_whitelist", copying[copying.index("pipe:0"):copying.index(str(source))])

    def test_every_ordinary_container_still_opens(self):
        for extension, how in CONTAINERS.items():
            path = self.root / f"clip.{extension}"
            ff("-i", self.clip, *how, path)
            unnamed = path.replace(self.root / "original")      # as an upload is kept
            with self.subTest(extension):
                self.assertGreater(pipeline.prepare_video(unnamed, self.output)["frameCount"], 5)


class TooMuch(Case):
    def refused(self, source, said):
        with self.assertRaisesRegex(ValueError, said):
            pipeline.prepare_video(source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".preview*")), [])

    def test_two_pictures_hours_apart(self):
        source = self.root / "gap.mkv"
        ff("-f", "lavfi", "-i", "color=c=gray:s=64x64:r=25:d=0.08", "-vf", "setpts=N*7200/TB", "-fps_mode",
           "passthrough", "-c:v", "libx264", "-threads", "1", source)
        self.assertLess(source.stat().st_size, 3000)
        self.refused(source, "120 minutes long, over the 60 minute limit")

    def test_a_file_longer_than_it_says(self):
        with mock.patch.object(upload_input, "MAX_SECONDS", .2), \
                mock.patch.object(pipeline, "media_duration", lambda _track: 0.):
            self.refused(self.clip, "over the")

    def test_a_joined_recording_whose_clock_jumps_is_let_in(self):
        parts = [self.root / "one.ts", self.root / "two.ts"]
        for part, start in zip(parts, (0, 9000)):
            ff("-i", self.clip, "-c", "copy", "-output_ts_offset", start, part)
        joined = self.root / "joined.ts"
        joined.write_bytes(b"".join(part.read_bytes() for part in parts))
        self.assertGreater(float(pipeline.probe_media(joined)["format"]["duration"]), 8000)
        one = pipeline.prepare_video(self.clip, self.output)["frameCount"]
        self.assertAlmostEqual(pipeline.prepare_video(joined, self.output)["frameCount"], 2 * one, delta=2)

    def test_what_is_written_and_looked_at_ends_at_the_limit(self):
        for command in (pipeline.encode_command("a", "b", None, Fraction(25)),
                        pipeline.copy_command(self.clip, "b", pipeline.probe_media(self.clip), Fraction(24), "{}")):
            self.assertEqual(command[command.index("-t") + 1], "3601")
        with mock.patch.object(upload_input, "TIME_LIMIT", ("-t", "0.2")):
            self.assertEqual(len(cadence.differences(self.clip, "null")[0]), 5)

    def test_a_picture_larger_than_8k(self):
        source = self.root / "wide.avi"
        ff("-f", "lavfi", "-i", "color=c=gray:s=8192x8192:r=25:d=0.04", "-c:v", "mjpeg", source)
        self.refused(source, "8192×8192 picture is too large")

    def test_half_an_hour_at_60_frames_and_8k_standing_are_let_in(self):
        upload_input.check_size(1800, 4320, 8192)
        self.assertGreaterEqual(upload_input.MAX_SECONDS * 60, 1800 * 60)

    def test_a_preview_leaves_the_disk_some_room(self):
        usage = upload_input.shutil.disk_usage(self.root)
        with mock.patch.object(upload_input, "KEEP_FREE", usage.free + (1 << 30)), self.assertRaises(OSError):
            pipeline.prepare_video(self.clip, self.output)
        with mock.patch.object(upload_input.shutil, "disk_usage",
                               return_value=mock.Mock(free=upload_input.KEEP_FREE + 5000)):
            pipeline.encode(upload_input.within_disk(
                pipeline.encode_command(self.clip, self.output, None, Fraction(25))), 1, lambda _ratio: None)
        self.assertLess(self.output.stat().st_size, 50000)


class Stalling(Case):
    def encode(self, script, seconds):
        with mock.patch.object(upload_input, "STALLED_SECONDS", seconds):
            pipeline.encode([sys.executable, "-c", f"import sys, time\n{script}"], 1, lambda _ratio: None)

    def test_an_encode_that_makes_no_progress_is_stopped(self):
        began = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "No progress"):
            self.encode("while True: print('frame=1\\nprogress=continue', flush=True); time.sleep(.1)", 1)
        self.assertLess(time.monotonic() - began, 20)

    def test_a_slow_one_that_goes_on_is_not(self):
        self.encode("for t in range(12): print(f'frame={t}', flush=True); time.sleep(.25)", 1.5)

    def test_a_damaged_film_with_many_errors_does_not_hang(self):
        self.encode("sys.stderr.write('damaged\\n' * 100000); print('frame=1')", 20)

    def test_a_reader_whose_ffmpeg_says_nothing_is_stopped(self):
        silent = [sys.executable, "-c", "import time; time.sleep(60)"]
        with mock.patch.object(upload_input, "STALLED_SECONDS", 1), self.assertRaises(upload_input.Stalled):
            cadence.rewrite(silent, silent, [0], Fraction(24))


if __name__ == "__main__":
    unittest.main()

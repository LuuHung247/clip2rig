"""A tracked job's cache is not reused after a change in how poses are read."""

import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clip2rig import job_cache

PACKAGE = Path(job_cache.__file__).parent
# Environment switches that cannot change a cached value: where files are, how
# the preview is encoded (a new preview has its own size and time) and what is
# written for diagnosis. Weights loaded a different way are the same weights.
NO_EFFECT = {"CLIP2RIG_MODELS", "CLIP2RIG_LOCOTRACK", "CLIP2RIG_ENCODER", "CLIP2RIG_DIAG", "CLIP2RIG_DIAG_MASKS",
             "CLIP2RIG_FAB_SKIP_INIT", "CLIP2RIG_FAB_REVIVE",     # a refilled reader is checked bit for bit
             "CLIP2RIG_CAST_REID"}     # ranks cast candidates; their scan is stamped with its cues
# Packages whose code runs while the cached values are computed.
CACHED = ("pose", "tracking")


class StampTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.video = Path(temp.name) / "preview.mp4"
        self.video.write_bytes(b"video")
        clean = {name: value for name, value in os.environ.items() if not name.startswith("CLIP2RIG_")}
        patcher = mock.patch.dict(os.environ, clean, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def stamp(self, **env):
        with mock.patch.dict(os.environ, env):
            return job_cache.JobCache(self.video).stamp

    def test_poses_read_before_the_retry_and_head_marks_are_not_reused(self):
        stat = self.video.stat()
        old = self.video.parent / "cache" / f"poses-mask-v1-v15-{stat.st_size}-{stat.st_mtime_ns}.json"
        old.parent.mkdir()
        old.write_text(json.dumps({"0": {"box": [0, 0, 1, 1], "joints": {}}}))
        self.assertEqual(job_cache.JobCache(self.video).poses(), {})

    def test_every_switch_that_changes_cached_values_changes_the_stamp(self):
        usual = self.stamp()
        for name, value in (("CLIP2RIG_FAB", "0"), ("CLIP2RIG_FAB_ALL", "0"), ("CLIP2RIG_FAB_RETRY", "0"),
                            ("CLIP2RIG_FAB_ENGINE", "auto"),
                            ("CLIP2RIG_FAB_MODEL", "fab-h"), ("CLIP2RIG_FAB_GRAPH", "0"), ("CLIP2RIG_TRACKER", "detect"),
                            ("CLIP2RIG_SAM_COMPILE", "0"), ("CLIP2RIG_AFTERIMAGE_GUARD", "1"),
                            ("CLIP2RIG_CLIPPED_POSE_GUARD", "1")):
            with self.subTest(name):
                self.assertNotEqual(self.stamp(**{name: value}), usual)

    def test_a_switch_gives_the_stamp_it_gave_before_the_rename(self):
        former = hashlib.sha256(b'[["RIG_WEB_TRACKER","detect"]]').hexdigest()[:12]
        self.assertIn(f"-env-{former}-", self.stamp(CLIP2RIG_TRACKER="detect"))

    def test_a_switch_set_to_its_default_keeps_the_stamp(self):
        self.assertEqual(self.stamp(**job_cache.SWITCHES), self.stamp())

    def test_a_new_switch_is_declared_for_the_cache_or_as_harmless(self):
        read = set()
        for package in CACHED:
            for path in (PACKAGE / package).glob("*.py"):
                read |= set(re.findall(r'environ[^\n]*?"(CLIP2RIG_\w+)"', path.read_text(encoding="utf-8")))
                read |= set(re.findall(r'"(CLIP2RIG_\w+_GUARD)"', path.read_text(encoding="utf-8")))
        self.assertIn("CLIP2RIG_FAB_RETRY", read)
        self.assertEqual(read - set(job_cache.SWITCHES) - NO_EFFECT, set())


if __name__ == "__main__":
    unittest.main()

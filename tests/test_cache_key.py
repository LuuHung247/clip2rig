"""Job caches are named by what the preview holds, not by when its file was written."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from clip2rig import job_cache
from clip2rig.job_cache import JobCache, preview_mark, video_key
from clip2rig.tracking import subject_tracking, detectors
from tools import link_caches


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.video = self.folder / "preview.mp4"
        self.video.write_bytes(b"the preview of one job")

    def old_cache(self, cuts, mtime_ns=None, size=None):
        """A cuts file as it was named by size and modification time."""
        found = self.video.stat()
        path = (self.video.parent / "cache" /
                f"cuts-v{job_cache.CACHE_VERSION}-{size or found.st_size}-{mtime_ns or found.st_mtime_ns}.json")
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(cuts))
        return path


class Kept(Case):
    def saved(self):
        JobCache(self.video).save_cuts([4])

    def test_a_touched_preview_keeps_its_caches(self):
        self.saved()
        os.utime(self.video, (1, 1))
        self.assertEqual(JobCache(self.video).cuts(), [4])

    def test_a_relinked_or_copied_preview_keeps_its_caches(self):
        self.saved()
        other = self.folder / "other"
        shutil.copy(self.video, other)          # a new time, the same bytes
        os.utime(other, (2, 2))
        for put in (os.link, shutil.copy):
            self.video.unlink()
            put(other, self.video)
            self.assertEqual(JobCache(self.video).cuts(), [4])

    def test_another_preview_of_the_same_size_does_not(self):
        self.saved()
        self.video.write_bytes(b"THE PREVIEW OF ONE JOB")
        self.assertIsNone(JobCache(self.video).cuts())

    def test_the_digest_of_meta_json_is_taken_while_its_file_is_unchanged(self):
        mark = {**preview_mark(self.video), "sha256": "ab" * 32}
        (self.folder / "meta.json").write_text(json.dumps({"preview": mark}))
        self.assertIn("-c" + "ab" * 8, video_key(self.video))
        os.utime(self.video, (1, 1))
        self.assertNotIn("-c" + "ab" * 8, video_key(self.video))


class OldNames(Case):
    def test_caches_of_the_file_as_it_is_are_found_and_stay_under_the_old_name(self):
        old = self.old_cache([3])
        self.old_cache([9], mtime_ns=5)          # of an earlier preview
        self.assertEqual(JobCache(self.video).cuts(), [3])
        self.assertTrue(old.is_file())

    def test_a_cache_with_another_time_is_not_guessed_to_be_this_previews(self):
        self.old_cache([3], mtime_ns=5)
        self.assertIsNone(JobCache(self.video).cuts())

    def test_a_stamp_of_another_size_is_another_preview(self):
        self.old_cache([3], mtime_ns=5, size=7)
        self.assertEqual(job_cache.old_caches(self.video), ([], []))

    def test_links_given_once_hold_after_the_preview_is_copied(self):
        self.old_cache([3])
        JobCache(self.video)
        os.utime(self.video, (1, 1))
        self.assertEqual(JobCache(self.video).cuts(), [3])

    def test_a_copy_that_stopped_half_way_is_made_again(self):
        old = self.old_cache([3, 4, 5])
        target = job_cache.content_name(old, video_key(self.video))
        target.write_text("[3,")
        self.assertEqual(JobCache(self.video).cuts(), [3, 4, 5])

    def test_what_was_written_under_the_content_name_stays(self):
        self.old_cache([3, 4, 5])
        JobCache(self.video).save_cuts([8])
        self.assertEqual(JobCache(self.video).cuts(), [8])


class TrackingCuts(Case):
    def test_tracking_takes_the_one_list_and_keeps_what_it_went_by(self):
        class Enough(Exception):
            pass

        def report(stage, ratio, *_detail):
            if stage == "cuts" and ratio == 1.:
                raise Enough

        video = self.folder / "preview.mp4"
        video.write_bytes(b"one video")
        JobCache(video).save_cuts([0, 10, 50])      # an earlier run's, from another finder
        with mock.patch.object(subject_tracking.transitions, "shot_starts", return_value=[0, 20, 50]), \
                mock.patch.object(detectors, "models", return_value=(None, None)), self.assertRaises(Enough):
            subject_tracking.track_subject(video, {"frameCount": 50, "fps": 30.}, {}, None, report)
        self.assertEqual(JobCache(video).cuts(), [0, 20, 50])


class Tool(Case):
    def test_it_lists_first_links_on_request_and_says_what_it_cannot_tell(self):
        jobs = self.folder / "jobs"
        for name, mtime_ns in (("sure", None), ("unsure", 5)):
            (jobs / name).mkdir(parents=True)
            self.video = jobs / name / "preview.mp4"
            self.video.write_bytes(b"a preview")
            self.old_cache([3], mtime_ns=mtime_ns)
        before = sorted(jobs.rglob("*"))

        dry = link_caches.run(jobs, apply=False)
        self.assertEqual(sorted(jobs.rglob("*")), before)
        self.assertEqual((len(dry["link"]), [name for name, _why in dry["undecided"]]), (1, ["unsure"]))

        link_caches.run(jobs, apply=True)
        self.assertEqual(JobCache(jobs / "sure" / "preview.mp4").cuts(), [3])
        self.assertEqual(link_caches.run(jobs, apply=True)["link"], [])


if __name__ == "__main__":
    unittest.main()

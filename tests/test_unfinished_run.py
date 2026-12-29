"""A run that does not finish leaves what the last finished one found."""

import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import server
from clip2rig.web import webapp, job_records, job_line, run_files, check_runs, cast_scanning, job_runs
from clip2rig import job_cache
from clip2rig.job_cache import JobCache
from clip2rig.tracking import sam_tracking, sam_video, sam_click
from clip2rig.tracking.mask_pose import GRID, Mask, MaskStore

MEDIA = {"width": 320, "height": 200, "frameCount": 4, "fps": 10.}
MARKS = {1: [[50, 50]]}
OLD, NEW = [10., 10., 90., 190.], [200., 10., 280., 190.]


def found(video, box):
    """What tracking and the readings after it write, in their order."""
    cache = JobCache(video)
    cache.save_track({1: MARKS[1][0]}, {t: np.array(box) for t in range(4)})
    cache.save_disputed([int(box[0])])
    cache.save_facing({0: box[0]})
    cache.save_off_subject({int(box[0])})
    return cache


def stored(video):
    cache = JobCache(video)
    return ({t: list(box) for t, box in cache.tracked_boxes().items()}, cache.disputed(), cache.facing(),
            cache.off_subject())


class UnfinishedRunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.jobs = root / "jobs"
        (self.jobs / "vid").mkdir(parents=True)
        (root / "scenes").mkdir()
        self.video = self.jobs / "vid" / "preview.mp4"
        self.video.write_bytes(b"video")
        found(self.video, OLD)
        self.before = stored(self.video)
        self.job = {"id": "vid", "name": "a.mp4", "status": "running", "media": MEDIA, "createdAt": 1.}
        for patcher in (mock.patch.object(webapp, "JOBS", self.jobs),
                        mock.patch.object(webapp, "SCENES", root / "scenes"),
                        mock.patch.dict(job_records.jobs, {"vid": self.job}),
                        *(mock.patch.object(module, name)
                          for module, name in ((run_files, "warm_motion"), (check_runs, "check_outputs"), (cast_scanning, "scan_after_tracking"), (cast_scanning, "fill_shown_later")))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_job(self, tracking_ends=None, writing_ends=None):
        def tracking(video, *args, **kwargs):
            self.closed = kwargs.get("closed")
            cache = found(video, NEW)
            self.assertEqual(list(cache.tracked_boxes()[0]), NEW)      # the run reads its own
            if tracking_ends:
                raise tracking_ends
            return [], [], [], [], [], None

        with mock.patch.object(job_runs, "subject_pose", side_effect=tracking), \
                mock.patch.object(job_runs, "export_rig", side_effect=writing_ends):
            job_runs.run_job(self.job, "subject", MARKS, job_runs.stages_of(self.job, "subject", False))

    def test_a_finished_run_keeps_what_it_found(self):
        self.run_job()
        self.assertEqual(self.job["status"], "complete", self.job.get("error"))
        self.assertEqual(stored(self.video)[0][0], NEW)
        self.assertEqual(stored(self.video)[1], {200})

    def test_a_finished_run_has_who_is_shown_worked_out(self):
        self.run_job()
        cast_scanning.fill_shown_later.assert_called_once_with("vid")

    def test_a_run_that_fails_keeps_nothing(self):
        for where, ends in (("tracking", {"tracking_ends": ValueError("no")}),
                            ("reading", {"tracking_ends": RuntimeError("broke")}),
                            ("writing the rig", {"writing_ends": ValueError("full disk")})):
            with self.subTest(where):
                self.run_job(**ends)
                self.assertEqual(stored(self.video), self.before)

    def test_a_run_that_is_cut_off_keeps_nothing(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_job(tracking_ends=KeyboardInterrupt())
        self.assertEqual(stored(self.video), self.before)

    def test_what_was_said_to_be_wrong_or_not_here_outlives_a_run_cut_off(self):
        self.job["absentShots"] = [[2, 4]]
        job_records.save_meta(self.job)
        scenes = webapp.SCENES / ("b" * 32 + ".cast")
        scenes.mkdir()
        (scenes / "not-here.json").write_text(json.dumps({"vid": [[0, 1, "agent"]]}))
        with self.assertRaises(KeyboardInterrupt):
            self.run_job(tracking_ends=KeyboardInterrupt())
        self.assertEqual(json.loads((self.jobs / "vid" / "meta.json").read_text())["absentShots"], [[2, 4]])
        self.assertEqual(stored(self.video), self.before)
        self.assertEqual(self.closed, [(0, 1), (2, 4)])
        self.run_job()
        self.assertEqual(self.closed, [(0, 1), (2, 4)])

    def test_a_killed_process_keeps_nothing(self):
        script = ("import os, signal, sys, numpy as np\n"
                  "from clip2rig import job_cache\n"
                  "with job_cache.one_run():\n"
                  "    cache = job_cache.JobCache(sys.argv[1])\n"
                  "    cache.save_track({1: [50, 50]}, {0: np.array([200., 10., 280., 190.])})\n"
                  "    cache.save_disputed([200])\n"
                  "    os.kill(os.getpid(), signal.SIGKILL)\n")
        ended = subprocess.run([sys.executable, "-c", script, str(self.video)],
                               cwd=Path(job_cache.__file__).parents[1])
        self.assertEqual(ended.returncode, -signal.SIGKILL)
        self.assertEqual(stored(self.video), self.before)


FOLLOWED = np.array([10., 10., 90., 190.])
SEEN = [0, 1, 2, 3, 4, 5]


class CardFull(RuntimeError):
    pass


class MasksOfAFollowedShotTest(unittest.TestCase):
    """The masks a follow made are there for every run that reuses the follow."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.jobs = root / "jobs"
        (self.jobs / "vid").mkdir(parents=True)
        (root / "scenes").mkdir()
        self.video = self.jobs / "vid" / "preview.mp4"
        self.video.write_bytes(b"video")
        self.job = {"id": "vid", "name": "a.mp4", "status": "running", "media": {**MEDIA, "frameCount": 6},
                    "createdAt": 1.}
        self.followed, self.masked, self.failures = 0, [], []
        for patcher in (mock.patch.object(webapp, "JOBS", self.jobs),
                        mock.patch.object(webapp, "SCENES", root / "scenes"),
                        mock.patch.dict(job_records.jobs, {"vid": self.job}),
                        mock.patch.object(job_line.card, "wait"),
                        mock.patch.object(cast_scanning.memory, "release_card"),
                        mock.patch.object(job_runs, "card_full", lambda error: isinstance(error, CardFull)),
                        mock.patch.object(sam_video, "predictor", return_value=object()),
                        mock.patch.object(sam_video, "load_chunk", return_value=([], None)),
                        mock.patch.object(sam_click, "click_seed", return_value=None),
                        mock.patch.object(sam_tracking, "track_direction", self.direction),
                        *(mock.patch.object(module, name)
                          for module, name in ((run_files, "warm_motion"), (check_runs, "check_outputs"), (cast_scanning, "scan_after_tracking")))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def direction(self, _capture, _reader, _model, anchor, seed, start, end, step, size, reference, stride,
                  progress, skip=1, known=None, masks=None, first_mask=None):
        self.followed += 1
        frames = [f for f in range(start, end) if (f - anchor) * step >= 0]
        masks.update({f: Mask(FOLLOWED, np.ones((GRID, GRID), bool)) for f in frames})
        return {f: FOLLOWED for f in frames}, False

    def tracking(self, video, *args, **kwargs):
        """What a run does up to the pose step, with the app's follow."""
        cache = JobCache(video)
        store = cache.masks()
        reader = mock.Mock(reviewed_boxes={}, describe=lambda *a: [None])
        sam_tracking.sam_sections(None, reader, {0: (50, 50)}, [(0, 0, 6)], (320, 200), "/models", 10,
                                  lambda *a: None, lambda *a: (0, FOLLOWED), cuts=[0, 6], cache=cache,
                                  search_unmarked=False, masks=store.masks)
        self.masked.append(sorted(store.masks))
        cache.save_masks(store)
        if self.failures:
            raise self.failures.pop(0)
        return [], [], [], [], [], None

    def run_job(self, writing=None):
        with mock.patch.object(job_runs, "subject_pose", self.tracking), \
                mock.patch.object(job_runs, "export_rig", side_effect=writing):
            job_runs.run_job(self.job, "subject", {0: (50, 50)},
                           job_runs.stages_of(self.job, "subject", False))

    def reused(self):
        """A run after whatever happened: it follows nothing again and has every mask."""
        followed, self.failures = self.followed, []
        self.run_job()
        self.assertEqual(self.job["status"], "complete", self.job.get("error"))
        self.assertEqual(self.followed, followed)
        self.assertEqual(self.masked[-1], SEEN)
        self.assertEqual(sorted(JobCache(self.video).masks().masks), SEEN)

    def test_a_run_that_dies_after_the_follow_loses_no_mask(self):
        for where, failure, writing in (("pose", ValueError("broke"), None), ("killed", KeyboardInterrupt(), None),
                                        ("export", None, ValueError("full disk"))):
            with self.subTest(where):
                for path in (self.jobs / "vid" / "cache").glob("*.json"):
                    path.unlink()
                self.failures = [failure] if failure else []
                try:
                    self.run_job(writing)
                except KeyboardInterrupt:
                    pass
                self.reused()

    def test_the_try_after_a_full_card_has_the_masks(self):
        self.failures = [CardFull("out of memory")]
        self.run_job()
        self.assertEqual(self.masked, [SEEN, SEEN])
        self.assertEqual(sorted(JobCache(self.video).masks().masks), SEEN)

    def test_killed_between_the_rig_and_the_cache(self):
        with mock.patch.object(job_cache, "keep_run", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_job()
        self.reused()

    def test_a_direction_stored_without_masks_is_followed_again(self):
        self.run_job()
        cache = JobCache(self.video)
        folder = self.jobs / "vid" / "cache"
        for path in folder.glob("direction-*.json"):
            found = json.loads(path.read_text())
            found.pop("masks")
            path.write_text(json.dumps(found))
        self.reused()                       # the finished run's masks still hold them
        cache.save_masks(MaskStore())
        followed = self.followed
        self.run_job()
        self.assertEqual(self.followed, followed + 2)
        self.assertEqual(self.masked[-1], SEEN)
        self.reused()                       # and now they are stored with it


if __name__ == "__main__":
    unittest.main()

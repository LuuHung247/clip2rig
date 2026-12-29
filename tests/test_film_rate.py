"""A person's choice of frame rate: asked for, whole or not at all, and only before anything counts frames."""

import json
import os
import subprocess
import time
import unittest
from unittest import mock

import server
from clip2rig.web import job_records, job_line, request_book, video_api
from tests.test_ledger import HOST
from tests.test_scene_build import Fixture

STORED = {"width": 640, "height": 360, "fps": 60.0, "frameCount": 600, "duration": 10.0, "audio": False,
          "filmRate": {"fps": 24.0, "repeated": .6, "moving": 0, "at": []}}
FILM = {"width": 640, "height": 360, "fps": 24.0, "frameCount": 240, "duration": 10.0, "audio": False,
        "cadence": {"originalFps": 60.0, "fps": 24.0}}
JOB = "a" * 32


def made(source, output, progress, film=False):
    output.write_bytes(b"24" if film else b"60")
    return dict(FILM if film else STORED)


class Rate(Fixture):
    def setUp(self):
        super().setUp()
        self.folder = self.jobs / JOB
        self.folder.mkdir()
        (self.folder / "preview.mp4").write_bytes(b"60")
        (self.folder / job_records.SOURCE).write_bytes(b"upload")
        job_records.save_meta({"id": JOB, "name": "clip", "status": "ready", "media": dict(STORED), "createdAt": 1.})
        job_records.jobs.clear()         # a server restarted since the upload
        job_records.rate_changes.clear()
        self.queued = []
        for patch in (mock.patch.object(job_line.intake, "submit", lambda run, *args: self.queued.append((run, args))),
                      mock.patch.object(video_api, "prepare_video", made)):
            patch.start()
            self.addCleanup(patch.stop)

    def press(self, rate="film"):
        return self.client.post(f"/api/videos/{JOB}/film-rate", headers=HOST, json={"rate": rate})

    def convert(self):
        run, args = self.queued.pop(0)
        run(*args)

    def seen(self):
        return self.get(f"videos/{JOB}").get_json()

    def meta(self):
        return json.loads((self.folder / "meta.json").read_text())

    def pair(self):
        return (self.folder / "preview.mp4").read_bytes(), self.meta()["media"]["fps"]

    def track(self, **more):
        return self.client.post(f"/api/videos/{JOB}/track", headers=HOST,
                                json={"mode": "subject", "by": "user", "anchorsVersion": self.seen()["anchorsVersion"],
                                      "anchors": [{"frame": 500, "points": [[9, 9]]}], **more})

    def test_during_the_change_of_a_job_read_from_disk_everything_else_is_refused(self):
        self.assertEqual(self.press().status_code, 202)

        self.assertEqual(self.seen()["status"], "preparing")
        self.assertEqual(self.press().status_code, 409)
        refused = [self.track(), *(self.client.post(f"/api/videos/{JOB}/{route}", headers=HOST, json={})
                                   for route in ("camera", "clean", "copy"))]
        for answer in refused:      # the one reason a person can act on: wait
            self.assertEqual(answer.status_code, 409)
            self.assertIn("frame rate is being changed", answer.get_json()["error"])
        self.assertEqual(len(self.queued), 1)

    def test_the_pair_changes_together_and_can_be_changed_back(self):
        self.press()
        self.convert()

        self.assertEqual(self.pair(), (b"24", 24.))
        self.assertTrue(self.seen()["rateOpen"])
        self.press("file")
        self.convert()
        self.assertEqual(self.pair(), (b"60", 60.))

    def test_a_restart_before_the_commit_leaves_the_old_pair(self):
        self.press()
        job_records.jobs.clear()
        job_records.rate_changes.clear()

        self.assertEqual((self.seen()["status"], self.seen()["media"]["fps"]), ("ready", 60.))
        self.assertEqual(self.pair(), (b"60", 60.))

    def test_a_restart_between_the_commit_and_the_rename_finishes_the_new_pair(self):
        (self.folder / "preview-next.mp4").write_bytes(b"24")
        job_records.save_meta({"id": JOB, "name": "clip", "status": "ready", "media": dict(FILM), "createdAt": 1.,
                          "previewNext": True})

        self.assertEqual(self.seen()["media"]["fps"], 24.)
        self.assertEqual(self.pair(), (b"24", 24.))

    def test_cancel_and_failure_keep_the_old_pair(self):
        self.press()
        self.assertEqual(self.client.delete(f"/api/videos/{JOB}/film-rate", headers=HOST).status_code, 200)
        self.convert()
        self.assertEqual((self.seen()["status"], self.pair()), ("ready", (b"60", 60.)))

        with mock.patch.object(video_api, "prepare_video", side_effect=OSError("disk")):
            self.press()
            self.convert()
        self.assertEqual((self.seen()["status"], self.pair()), ("ready", (b"60", 60.)))
        self.assertTrue(self.seen()["rateOpen"])

    def test_once_something_counts_frames_the_choice_is_gone(self):
        self.assertEqual(self.track(fps=24).status_code, 409)       # a page that counts other frames
        self.assertTrue((self.folder / job_records.SOURCE).is_file())

        self.assertLess(self.track(fps=60).status_code, 400)

        self.assertFalse((self.folder / job_records.SOURCE).exists())
        seen = self.seen()
        self.assertNotIn("filmRate", seen["media"])
        self.assertNotIn("rateOpen", seen)
        self.assertEqual(self.press().status_code, 409)

    def test_marks_kept_by_the_server_refuse_it(self):
        job_records.save_meta({"id": JOB, "name": "clip", "status": "ready", "media": dict(STORED), "createdAt": 1.,
                          "subjectAnchors": [{"frame": 3, "points": [[1, 1]]}]})

        self.assertEqual(self.press().status_code, 409)
        self.assertEqual(self.queued, [])

    def test_the_upload_says_the_choice_and_without_it_nothing_is_converted(self):
        for headers, film in (({}, False), ({"X-Film-Rate": "film"}, True)):
            asked = []

            def shared(source, digest, output, jobs, progress, film=False):
                asked.append(film)
                output.write_bytes(b"p")
                return dict(FILM if film else STORED), False

            with mock.patch.object(video_api, "prepare_shared", shared):
                sent = self.client.post("/api/videos", headers={**HOST, **headers, "X-Video-Name": "a.mp4"},
                                        data=b"video")
                self.convert()
            self.assertEqual((sent.status_code, asked), (202, [film]))
            self.assertTrue((self.jobs / sent.get_json()["id"] / job_records.SOURCE).is_file())


class VersionTest(Rate):
    """A caller that read the video before its rate changed is not taken at its word."""

    def post(self, route, **body):
        return self.client.post(f"/api/videos/{JOB}/{route}", headers=HOST, json=body)

    def marks(self, **more):
        return self.post("track", mode="subject", by="agent", anchors=[{"frame": 120, "points": [[9, 9]]}], **more)

    def test_an_agent_that_read_before_the_change_is_refused(self):
        before = self.seen()["anchorsVersion"]
        self.press()
        self.convert()

        self.assertNotEqual(self.seen()["anchorsVersion"], before)
        self.assertEqual(self.marks(anchorsVersion=before).status_code, 409)
        self.assertEqual(self.marks().status_code, 409)         # says nothing about what it counted
        self.assertLess(self.marks(anchorsVersion=self.seen()["anchorsVersion"]).status_code, 400)

    def test_changed_and_changed_back_is_another_version_too(self):
        before = self.seen()["anchorsVersion"]
        for rate in ("film", "file"):
            self.press(rate)
            self.convert()

        self.assertNotEqual(self.seen()["anchorsVersion"], before)

    def test_every_request_that_names_frames_must_say_what_it_counts(self):
        builds = {"video": JOB, "by": "agent", "people": [{"name": "A", "frame": 3, "point": [9, 9]}]}
        asked = [self.post("corrections", drawings=[]), self.post("agent", answers=[]), self.marks(),
                 self.client.post("/api/scene-builds", headers=HOST, json=builds)]

        for answer in asked:
            self.assertEqual(answer.status_code, 409)
            self.assertIn("anchorsVersion", answer.get_json()["error"])

    def test_a_video_whose_rate_was_never_a_choice_is_as_before(self):
        job_records.save_meta({"id": JOB, "name": "clip", "status": "ready", "createdAt": 1.,
                          "media": {k: v for k, v in STORED.items() if k != "filmRate"}})

        self.assertEqual(self.seen()["anchorsVersion"], request_book.anchors_version([]))
        self.assertLess(self.marks().status_code, 400)


class KeptUploadTest(Rate):
    def test_a_week_without_a_run_ends_the_choice(self):
        old_time = time.time() - job_records.SOURCE_SECONDS - 60
        os.utime(self.folder / job_records.SOURCE, (old_time, old_time))

        self.assertNotIn("rateOpen", self.seen())
        self.assertNotIn("filmRate", self.seen()["media"])
        self.assertIn("7 days", self.press().get_json()["error"])
        video_api.drop_old_sources()
        self.assertFalse((self.folder / job_records.SOURCE).exists())

    def test_a_disk_below_the_floor_keeps_no_upload(self):
        def shared(source, digest, output, jobs, progress, film=False):
            output.write_bytes(b"p")
            return dict(FILM if film else STORED), False

        full = mock.Mock(free=video_api.FREE_BYTES - 1)
        with mock.patch.object(video_api, "prepare_shared", shared), \
                mock.patch.object(video_api.shutil, "disk_usage", return_value=full):
            job = self.client.post("/api/videos", headers={**HOST, "X-Film-Rate": "film", "X-Video-Name": "a.mp4"},
                                   data=b"video").get_json()["id"]
            self.convert()

        self.assertFalse((self.jobs / job / job_records.SOURCE).exists())
        self.assertFalse((self.jobs / job / "original").exists())
        seen = self.get(f"videos/{job}").get_json()
        self.assertIn("disk is nearly full", json.dumps(seen["stages"], ensure_ascii=False))
        self.assertNotIn("rateOpen", seen)

    def test_a_half_made_copy_is_removed_at_start_and_a_committed_one_is_not(self):
        partial = self.folder / ".preview-next-abc.mp4"
        partial.write_bytes(b"half")
        (self.folder / "preview-next.mp4").write_bytes(b"24")
        job_records.save_meta({"id": JOB, "name": "clip", "status": "ready", "media": dict(FILM), "createdAt": 1.,
                          "previewNext": True})

        video_api.clear_partial_changes()

        self.assertEqual((partial.exists(), (self.folder / "preview-next.mp4").exists()), (False, True))


class SoundTest(unittest.TestCase):
    """The press on a real file: the film's rate, the same pictures, the sound where it was."""

    def test_the_converted_copy_is_as_long_as_its_sound(self):
        import tempfile
        from pathlib import Path
        from clip2rig import pipeline
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "in.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
                            "-f", "lavfi", "-i", "sine", "-t", "6", "-vf", "fps=60:round=up", "-c:v", "libx264",
                            "-c:a", "aac", str(source)], check=True)

            info = pipeline.prepare_video(source, Path(temp) / "out.mp4", film=True)

            streams = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(Path(temp) / "out.mp4")],
                capture_output=True, check=True, text=True).stdout)["streams"]
            times = {s["codec_type"]: (float(s["start_time"]), float(s["duration"])) for s in streams}
        self.assertEqual((info["fps"], info["audio"]), (24., True))
        for video, audio in zip(times["video"], times["audio"]):
            self.assertAlmostEqual(video, audio, delta=1 / 24)


if __name__ == "__main__":
    unittest.main()

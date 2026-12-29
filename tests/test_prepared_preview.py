import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import unittest
from unittest import mock

from clip2rig import pipeline, prepared


def make_clip(path, seconds=1, size="128x96"):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi",
                    "-i", f"testsrc=size={size}:rate=12:duration={seconds}", "-c:v", "mpeg4", str(path)], check=True)
    return path


class X264(unittest.TestCase):
    """A temporary folder, and the CPU encoder so no test needs a GPU."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patch = mock.patch.object(pipeline, "hardware_encoder", lambda: False)
        patch.start()
        self.addCleanup(patch.stop)
        self.clip = make_clip(self.root / "clip.mp4")


class PrepareWrites(X264):
    def test_a_preview_linked_elsewhere_is_replaced_and_never_written_into(self):
        output, shared = self.root / "preview.mp4", self.root / "other-job.mp4"
        pipeline.prepare_video(self.clip, output)
        os.link(output, shared)
        before = shared.read_bytes()
        pipeline.prepare_video(make_clip(self.root / "new.mp4", seconds=2), output)
        self.assertEqual(shared.read_bytes(), before)
        self.assertNotEqual(output.read_bytes(), before)

    def test_a_failed_encode_leaves_the_old_preview_and_no_stray_file(self):
        output = self.root / "preview.mp4"
        pipeline.prepare_video(self.clip, output)
        before, names = output.read_bytes(), sorted(os.listdir(self.root))
        with mock.patch.object(pipeline, "encoder_args", lambda: ["-c:v", "no-such-encoder"]):
            with self.assertRaises(subprocess.CalledProcessError):
                pipeline.prepare_video(self.clip, output)
        self.assertEqual(output.read_bytes(), before)
        self.assertEqual(sorted(os.listdir(self.root)), names)


class OnePreparationPerContent(X264):
    def setUp(self):
        super().setUp()
        self.jobs = self.root / "jobs"
        self.digest = hashlib.sha256(self.clip.read_bytes()).digest()
        self.encodes = 0
        real = pipeline.prepare_video

        def counted(*args, **kwargs):
            self.encodes += 1
            return real(*args, **kwargs)

        self.real = real
        patch = mock.patch.object(pipeline, "prepare_video", counted)
        patch.start()
        self.addCleanup(patch.stop)

    def job(self, name):
        folder = self.jobs / name
        folder.mkdir(parents=True)
        return folder

    def prepare(self, folder, clip=None):
        clip = clip or self.clip
        digest = hashlib.sha256(clip.read_bytes()).digest()
        return prepared.prepare_shared(clip, digest, folder / "preview.mp4", self.jobs)

    def test_the_second_job_of_the_same_video_gets_a_hard_link(self):
        first, second = self.job("a"), self.job("b")
        made, reused = self.prepare(first)
        again, reused_again = self.prepare(second)
        self.assertEqual((reused, reused_again, self.encodes), (False, True, 1))
        self.assertEqual(made, again)
        self.assertTrue(os.path.samefile(first / "preview.mp4", second / "preview.mp4"))
        self.assertEqual(sorted(os.listdir(second)), ["prepared.json", "preview.mp4"])

    def test_another_video_or_another_recipe_is_encoded_again(self):
        self.prepare(self.job("a"))
        self.assertFalse(self.prepare(self.job("b"), make_clip(self.root / "other.mp4", seconds=2))[1])
        for number, patch in enumerate((
                mock.patch.object(prepared, "PREPARE_VERSION", prepared.PREPARE_VERSION + 1),
                mock.patch.object(pipeline, "encoder_args", lambda: ["-c:v", "libx264", "-crf", "30"]),
                mock.patch.object(pipeline, "KEYFRAME_SECONDS", 2),
                mock.patch.object(prepared, "ffmpeg_build", lambda: "ffmpeg version 99"))):
            with patch:
                self.assertFalse(self.prepare(self.job(f"changed{number}"))[1])
        self.assertEqual(self.encodes, 6)

    def test_deleting_a_job_harms_no_other(self):
        first, second = self.job("a"), self.job("b")
        self.prepare(first)
        self.prepare(second)
        before = (second / "preview.mp4").read_bytes()
        shutil.rmtree(first)
        self.assertEqual((second / "preview.mp4").read_bytes(), before)
        self.assertTrue(self.prepare(self.job("c"))[1])    # the second one still holds it
        for folder in self.jobs.iterdir():
            shutil.rmtree(folder)
        self.assertFalse(self.prepare(self.job("d"))[1])   # nothing is kept anywhere else

    def test_a_preview_changed_after_it_was_made_is_not_shared(self):
        first = self.job("a")
        self.prepare(first)
        other = self.root / "other-preview.mp4"
        self.real(make_clip(self.root / "other.mp4", seconds=2), other)
        os.replace(other, first / "preview.mp4")
        self.assertFalse(self.prepare(self.job("b"))[1])

    def test_without_hard_links_the_preview_is_copied(self):
        first, second = self.job("a"), self.job("b")
        self.prepare(first)
        refuse = OSError(errno.EPERM, "Operation not permitted")
        with mock.patch.object(prepared.os, "link", side_effect=refuse):
            reused = self.prepare(second)[1]
        self.assertEqual((reused, self.encodes), (True, 1))
        self.assertFalse(os.path.samefile(first / "preview.mp4", second / "preview.mp4"))
        self.assertEqual((first / "preview.mp4").read_bytes(), (second / "preview.mp4").read_bytes())
        self.assertEqual(json.loads((second / "prepared.json").read_text())["size"],
                         (second / "preview.mp4").stat().st_size)

    def both_at_once(self, ending):
        """Two jobs of one video together; `ending(folder)` finishes the first encode."""
        first, second = self.job("a"), self.job("b")
        started, go, results = Event(), Event(), {}
        counted = pipeline.prepare_video

        def held(source, output, progress=lambda _ratio: None):
            if Path(output).parent == first:
                self.encodes += 1
                started.set()
                self.assertTrue(go.wait(30))
                return ending(first, lambda: self.real(source, output, progress))
            return counted(source, output, progress)

        def run(folder):
            try:
                results[folder.name] = self.prepare(folder)[1]
            except Exception as error:
                results[folder.name] = error

        with mock.patch.object(pipeline, "prepare_video", held):
            threads = [Thread(target=run, args=(folder,)) for folder in (first, second)]
            threads[0].start()
            self.assertTrue(started.wait(30))
            threads[1].start()
            threads[1].join(.5)
            waited = threads[1].is_alive()
            go.set()
            for thread in threads:
                thread.join(60)
        self.assertTrue(waited, "the second job did not wait for the first")
        return results, second

    def test_two_at_once_encode_once(self):
        results, _second = self.both_at_once(lambda _folder, encode: encode())
        self.assertEqual(results, {"a": False, "b": True})
        self.assertEqual(self.encodes, 1)

    def test_the_second_finishes_when_the_first_fails(self):
        def fail(_folder, _encode):
            raise subprocess.CalledProcessError(1, "ffmpeg")

        results, second = self.both_at_once(fail)
        self.assertIsInstance(results["a"], subprocess.CalledProcessError)
        self.assertIs(results["b"], False)
        self.assertEqual(pipeline.video_info(second / "preview.mp4")["frameCount"], 12)

    def test_the_second_finishes_when_the_first_is_deleted(self):
        def deleted(folder, encode):
            shutil.rmtree(folder)
            return encode()

        results, second = self.both_at_once(deleted)
        self.assertIsInstance(results["a"], Exception)
        self.assertIs(results["b"], False)
        self.assertEqual(pipeline.video_info(second / "preview.mp4")["frameCount"], 12)


class UploadsShareOnePreview(X264):
    def test_two_uploads_of_one_video_end_with_one_file(self):
        import server
        from clip2rig.web import webapp, job_records, job_line

        jobs = self.root / "jobs"
        jobs.mkdir()
        with mock.patch.object(webapp, "JOBS", jobs), mock.patch.object(job_line.intake, "submit",
                                                                       lambda run, *args: run(*args)):
            client = webapp.app.test_client()
            ids = []
            for _ in range(2):
                answer = client.post("/api/videos", data=self.clip.read_bytes(),
                                     headers={"X-Video-Name": "clip.mp4"})
                self.assertEqual(answer.status_code, 202, answer.get_json())
                ids.append(answer.get_json()["id"])
            seen = [client.get(f"/api/videos/{job}").get_json() for job in ids]
        for job in ids:
            job_records.jobs.pop(job, None)
        self.assertEqual([job["status"] for job in seen], ["ready", "ready"])
        self.assertTrue(os.path.samefile(jobs / ids[0] / "preview.mp4", jobs / ids[1] / "preview.mp4"))
        self.assertIn("reused", seen[1]["stages"][1]["detail"])


if __name__ == "__main__":
    unittest.main()

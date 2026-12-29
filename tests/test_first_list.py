"""The first lists after a start: what was worked out once is kept, and no visitor waits for the rest."""

import hashlib
import json
import os
import unittest
from unittest import mock

import server
from clip2rig.web import job_records, motion_docs, products_api, builds_api
from clip2rig import job_cache
from clip2rig.interchange import quality, service
from clip2rig.outputs.catalog import Catalog
from clip2rig.outputs.summary import Summaries
from tests.test_interchange_api import HOST, MEDIA, SCENE, Base


def no_reading(*_args, **_kwargs):
    raise AssertionError("a whole file was read")


class Fixture(Base):
    def setUp(self):
        super().setUp()
        job_records.jobs.clear()         # as after a start: everything is on disk
        for job_id in ("alpha", "beta"):
            folder = self.jobs / job_id
            (folder / "preview.mp4").write_bytes(job_id.encode() * 100)
            (folder / "skeleton.moho").write_text("{}")
            (folder / "cache").mkdir()
            (folder / "meta.json").write_text(json.dumps({"id": job_id, "name": f"{job_id}.mp4", "media": MEDIA,
                                                          "subjectAnchors": [{"frame": 0, "points": [[5, 5]]}]}))
        self.forget()
        self.addCleanup(self.forget)
        # The verdict of a document, without building one; the reading thread is stepped by hand.
        patch = mock.patch.object(quality, "state", return_value=self.checked({"verdict": "UNCHECKED",
                                                                              "rigVerdict": "UNCHECKED"}))
        self.state = patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(Summaries, "_draw_pictures")     # the previews here are not videos
        patch.start()
        self.addCleanup(patch.stop)
        self.restart()

    @staticmethod
    def checked(said):
        short = lambda verdict: {"verdict": verdict, "label": "", "reason": None, "unchecked": None}  # noqa: E731
        return {"verdict": said["verdict"], "label": "", "motionSha256": "a" * 64, "fps": 24., "stale": False,
                "unchecked": None, "scopes": {"all": short(said["verdict"]), "characters": short(said["rigVerdict"])}}

    def restart(self):
        """What a new process has: what is on disk."""
        self.forget()
        self.summaries = Summaries(products_api.HOST, start=False)
        for patch in (mock.patch.object(products_api.products, "summaries", self.summaries),
                      mock.patch.object(products_api.products, "catalog", Catalog(products_api.HOST))):
            patch.start()
            self.addCleanup(patch.stop)

    def settle(self):
        while self.summaries.thread.step():
            pass

    def forget(self):
        """What a restart forgets."""
        job_cache._digest.cache_clear()
        job_cache._unkept.clear()
        service._cached_digest.cache_clear()

    def unread(self):
        return mock.patch.object(hashlib, "file_digest", no_reading)


class Kept(Fixture):
    def test_a_digest_worked_out_once_is_not_worked_out_again_after_a_restart(self):
        video = self.jobs / "alpha" / "preview.mp4"
        key, whole = job_cache.video_key(video), service.file_digest(video)
        self.forget()
        with self.unread():
            self.assertEqual((job_cache.video_key(video), service.file_digest(video)), (key, whole))

    def test_another_preview_under_the_same_name_is_read_again(self):
        video = self.jobs / "alpha" / "preview.mp4"
        before = service.file_digest(video)
        video.write_bytes(b"another" * 100)
        self.touch(video)
        self.assertNotEqual(service.file_digest(video), before)

    def test_nothing_is_kept_beside_other_files(self):
        other = self.root / "template.py"
        other.write_text("x")
        service.file_digest(other)
        self.assertEqual([path.name for path in self.root.iterdir() if path.is_file()], ["template.py"])


class Lists(Fixture):
    def test_the_lists_answer_without_reading_any_video(self):
        with self.unread():
            products = self.get("products")
            scenes = self.get("scenes")
        self.assertEqual((products.status_code, scenes.status_code), (200, 200))
        self.assertEqual({item["id"] for item in products.get_json()["products"]} - {"demo"}, {"alpha", "beta"})
        self.assertEqual([item["id"] for item in scenes.get_json()["scenes"]], [SCENE])

    def test_a_checked_scene_is_not_built_in_the_request_and_is_kept_across_a_restart(self):
        with mock.patch.object(quality, "has_reports", return_value=True):
            with mock.patch.object(motion_docs, "scene_motion", side_effect=no_reading), self.unread():
                scene, = self.get("scenes").get_json()["scenes"]
            self.assertEqual((scene["verdict"], scene["reading"]), ("UNCHECKED", True))
            self.settle()
            said = {"verdict": "PASS", "rigVerdict": "LOOK"}
            self.state.return_value = self.checked(said)
            self.touch(self.jobs / "alpha" / "rig.json")        # something changed: read once more
            self.get("scenes")
            self.settle()
            self.restart()
            with mock.patch.object(motion_docs, "scene_motion", side_effect=no_reading), self.unread():
                scene, = self.get("scenes").get_json()["scenes"]
        self.assertEqual({key: scene.get(key) for key in (*said, "reading")}, {**said, "reading": None})

    def test_the_serving_process_reads_what_the_lists_need_in_the_background_at_start(self):
        with mock.patch.dict(os.environ, {"CLIP2RIG_RELOAD": "1"}):
            os.environ.pop("WERKZEUG_RUN_MAIN", None)
            self.assertIsNone(builds_api.warm_lists())
            os.environ["WERKZEUG_RUN_MAIN"] = "true"
            thread = builds_api.warm_lists()
        self.assertTrue(thread.daemon)
        thread.join(30)
        self.assertEqual({job: job_cache.noted_digest(self.jobs / job / "preview.mp4") is not None
                          for job in ("alpha", "beta")}, {"alpha": True, "beta": True})
        self.settle()
        with mock.patch.object(quality, "has_reports", return_value=True), \
                mock.patch.object(motion_docs, "scene_motion", side_effect=no_reading):
            scene, = self.get("scenes").get_json()["scenes"]
        self.assertNotIn("reading", scene)

    def test_a_digest_that_cannot_be_written_still_ends_the_reading(self):
        with mock.patch.object(job_cache.atomic, "write_text", side_effect=OSError("read only")):
            builds_api.note_digests()
        self.assertFalse((self.jobs / "alpha" / job_cache.DIGEST_FILE).exists())
        with mock.patch.object(quality, "has_reports", return_value=True):
            scene, = self.get("scenes").get_json()["scenes"]
            self.assertTrue(scene["reading"])
            self.settle()
            with mock.patch.object(motion_docs, "scene_motion", side_effect=no_reading), self.unread():
                scene, = self.get("scenes").get_json()["scenes"]
        self.assertNotIn("reading", scene)


if __name__ == "__main__":
    unittest.main()

"""Clean video in the app: what would be removed is shown first, and the cleaned
video is one more output; nothing else reads it."""

import json
import unittest
from functools import partial
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

import numpy as np

import server
from clip2rig.web import job_records, job_line, camera_jobs, check_runs
from clip2rig.clean import export, inpaint, regions, service
from tests.test_clean_video import Flat, nobody, read, video
from tests.test_interchange_api import HOST, Base

SIZE = (320, 180)
FRAMES = 30
BOX = {"box": [10, 10, 90, 40], "frames": [0, 20]}
INFO = {"width": SIZE[0], "height": SIZE[1], "fps": 24., "frameCount": FRAMES}


def one_logo(video_path, info, progress=None):
    return regions.boxes(info, [BOX])


def nothing(video_path, info, progress=None):
    return [{"start": 0, "end": info["frameCount"]}], {}


class Api(Base):
    def setUp(self):
        super().setUp()
        self.preview = self.jobs / "alpha" / "preview.mp4"
        video(self.preview, FRAMES, SIZE)
        job_records.jobs["alpha"]["media"] = {**INFO, "audio": True}
        cleans = service.CleanJobs(find=one_logo,
                                   remove=partial(export.clean_video, filler=Flat(), detector=nobody, lock=False))
        inline = mock.Mock(submit=lambda run, *args: run(*args))
        for patch in (mock.patch.object(camera_jobs, "cleans", cleans), mock.patch.object(job_line, "executor", inline),
                      mock.patch.object(export, "GPU_LOCK", self.root / "gpu.lock")):
            patch.start()
            self.addCleanup(patch.stop)

    def post(self, step, job="alpha"):
        return self.client.post(f"/api/videos/{job}/clean", headers=HOST, json={"step": step})

    def view(self):
        return self.get("videos/alpha/clean").json


class StepTests(Api):
    def test_what_was_found_is_shown_before_anything_is_removed(self):
        self.assertEqual(self.view()["status"], "none")
        self.assertEqual(self.post("find").status_code, 202)
        view = self.view()
        self.assertEqual(view["status"], "found")
        self.assertEqual(view["found"]["ranges"], [{"start": 0, "end": 20}])
        self.assertEqual(view["found"]["fps"], 24.)
        picture = self.get("videos/alpha/clean/picture")
        self.assertEqual((picture.status_code, picture.data[:2]), (200, b"\xff\xd8"))
        self.assertEqual(self.get("videos/alpha/clean/video").status_code, 404)

    def test_the_cleaned_video_is_one_more_file(self):
        before = self.preview.read_bytes()
        rig = (self.jobs / "alpha" / "rig.json").read_bytes()
        self.post("find")
        self.assertEqual(self.post("remove").status_code, 202)
        view = self.view()
        self.assertEqual(view["status"], "complete", view)
        self.assertEqual(view["report"]["underPeople"], 0)
        self.assertEqual((self.preview.read_bytes(), (self.jobs / "alpha" / "rig.json").read_bytes()), (before, rig))
        self.assertEqual(self.get("videos/alpha/video").data, before)
        response = self.get("videos/alpha/clean/video?download=1")
        self.assertIn("alpha-sach.mp4", unquote(response.headers["Content-Disposition"]))
        out = self.root / "out.mp4"
        out.write_bytes(response.data)
        frames = read(out, SIZE)
        self.assertEqual(len(frames), FRAMES)
        green = np.array([0, 255, 0])
        self.assertLess(np.abs(frames[5][25, 50].astype(int) - green).max(), 40)
        self.assertGreater(np.abs(frames[25][25, 50].astype(int) - green).max(), 40)

    def test_nothing_found_leaves_nothing_to_remove(self):
        camera_jobs.cleans.find = nothing
        self.post("find")
        view = self.view()
        self.assertEqual((view["status"], view["found"]["ranges"]), ("found", []))
        self.assertEqual(self.post("remove").status_code, 409)

    def test_looking_again_drops_the_older_result(self):
        self.post("find")
        self.post("remove")
        self.post("find")
        self.assertEqual(self.view()["status"], "found")
        self.assertEqual(self.get("videos/alpha/clean/video").status_code, 404)


class PictureTests(unittest.TestCase):
    """What would be removed cannot be taken for scenery, even scenery of one colour."""

    def test_the_rest_is_dimmed_and_the_region_outlined_and_hatched(self):
        frame = np.full((180, 320, 3), (40, 40, 220), np.uint8)          # a red wall
        mask = np.zeros(frame.shape[:2], bool)
        mask[60:120, 100:220] = True
        shown = service.marked(frame, mask)
        np.testing.assert_array_equal(frame[0, 0], (40, 40, 220))          # the frame is not changed
        self.assertLess(int(shown[20, 20, 2]), 100)                        # the rest is dark
        inside = shown[70:110, 110:210].reshape(-1, 3)
        stripes = (inside == service.MARK).all(axis=1).mean()
        self.assertTrue(.1 < stripes < .5, stripes)                        # hatched, picture between
        self.assertGreater((inside == frame[0, 0]).all(axis=1).mean(), .4)
        self.assertTrue((shown[90, 92:100] == (255, 255, 255)).all(axis=1).any())   # a bright outline
        self.assertTrue((shown[90, 90:100] == 0).all(axis=1).any())                 # with a dark edge


class RouteTests(Api):
    def test_bad_requests(self):
        self.assertEqual(self.post("remove").status_code, 409)          # nothing looked for yet
        self.assertEqual(self.post("paint").status_code, 400)
        self.assertEqual(self.post("find", "nobody").status_code, 404)
        for path in ("videos/..%2Falpha/clean", "videos/nobody/clean/video", "videos/a.b/clean/picture"):
            self.assertEqual(self.get(path).status_code, 404, path)

    def test_one_run_per_video_and_the_others_wait_their_turn(self):
        waiting = []
        with mock.patch.object(job_line, "executor", mock.Mock(submit=lambda run, *args: waiting.append((run, args)))):
            self.assertEqual(self.post("find").status_code, 202)
            self.assertEqual(self.post("find").status_code, 409)
            self.assertEqual(self.view()["status"], "running")
            self.assertTrue(check_runs.processing())        # the automatic check waits for it too
        run, args = waiting.pop()
        run(*args)
        self.assertEqual(self.view()["status"], "found")

    def test_a_failure_is_said_and_can_be_run_again(self):
        def broken(*args, **kwargs):
            raise inpaint.Unavailable("The text removal model is missing: /x/big-lama.pt")
        self.post("find")
        remove = camera_jobs.cleans.remove
        camera_jobs.cleans.remove = broken
        self.post("remove")
        view = self.view()
        self.assertEqual((view["status"], view["error"]), ("error", service.NO_MODEL))
        self.assertTrue(view["found"]["ranges"])
        camera_jobs.cleans.remove = remove
        self.post("remove")
        self.assertEqual(self.view()["status"], "complete")

    def test_a_restart_in_the_middle_reads_as_an_error(self):
        folder = self.jobs / "alpha" / "clean"
        folder.mkdir()
        (folder / "state.json").write_text(json.dumps({"status": "running"}))
        view = self.view()
        self.assertEqual((view["status"], view["error"]), ("error", service.RESTARTED))


if __name__ == "__main__":
    unittest.main()

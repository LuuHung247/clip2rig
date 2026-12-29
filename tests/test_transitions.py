"""One list of shot changes per video: made once, and used by everything that needs it."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from clip2rig import pipeline, transitions
from clip2rig.camera import cuts, shots, views
from tools import rig_qa

INFO = {"fps": 24., "frameCount": 60, "width": 96, "height": 54}


def texture(seed, width=400):
    small = np.random.default_rng(seed).integers(0, 256, (9, width // 6)).astype(np.uint8)
    return cv2.resize(small, (width, 54), interpolation=cv2.INTER_CUBIC)


def panned(seed, count, speed):
    wide = texture(seed)
    return [wide[:, speed * k:speed * k + 96] for k in range(count)]


class FastMotion(unittest.TestCase):
    def test_a_cut_amid_fast_motion_is_found_though_the_network_is_unsure(self):
        greys = panned(3, 12, 2) + panned(4, 12, 2)
        step = cuts.steps_of(greys)
        ratio = step[12] / np.median(np.delete(step[7:18], 5))
        self.assertTrue(cuts.PUNCH < ratio < cuts.SPIKE, ratio)
        self.assertFalse(views.same_view(greys, 12, 12, cuts.SPIKE_VIEW))
        self.assertEqual(cuts.spikes(greys, step), [(12, 12)])


class OneList(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.jobs = Path(folder.name)
        self.found = mock.patch.object(cuts, "find_transitions", return_value=[(20, 20), (36, 44)]).start()
        self.addCleanup(mock.patch.stopall)

    def job(self, name, content=b"one video"):
        (self.jobs / name).mkdir()
        video = self.jobs / name / "preview.mp4"
        video.write_bytes(content)
        return video

    def test_tracking_and_camera_read_one_list_that_is_made_once(self):
        video = self.job("a")
        self.assertEqual(transitions.shot_starts(video, INFO), [0, 20, 40, 60])
        self.assertEqual(shots.find_transitions(video, INFO), [(20, 20), (36, 44)])
        self.assertEqual(transitions.shot_starts(self.job("b"), INFO), [0, 20, 40, 60])
        self.assertEqual(self.found.call_count, 1)

    def test_another_video_or_another_finder_looks_again(self):
        transitions.find(self.job("a"), INFO)
        transitions.find(self.job("b", b"two video"), INFO)
        with mock.patch.object(transitions, "CODE", "other"):
            transitions.find(self.job("c"), INFO)
        self.assertEqual(self.found.call_count, 3)

    def test_a_damaged_list_or_one_of_another_length_is_not_taken(self):
        transitions.find(self.job("a"), INFO)
        stored = next((self.jobs / "a" / "cache").glob("transitions-*.json"))
        for name, content in enumerate(("[[0", "{}", '{"count": 61, "found": []}', '{"count": 60, "found": [1]}')):
            stored.write_text(content)
            self.assertEqual(transitions.find(self.job(f"b{name}"), INFO), [(20, 20), (36, 44)])
            next((self.jobs / f"b{name}" / "cache").glob("transitions-*.json")).unlink()
        self.assertEqual(self.found.call_count, 5)

    def test_a_video_outside_a_job_keeps_nothing_beside_it(self):
        video = self.jobs / "clip.mp4"
        video.write_bytes(b"x")
        transitions.find(video, INFO)
        self.assertEqual([path.name for path in self.jobs.iterdir()], ["clip.mp4"])


class NoNetwork(unittest.TestCase):
    def test_without_its_weights_the_same_finder_still_sees_a_hard_cut(self):
        greys = panned(3, 30, 1) + panned(4, 30, 1)
        with tempfile.TemporaryDirectory() as folder:
            video = str(Path(folder) / "clip.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 24, (96, 54))
            for grey in greys:
                writer.write(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
            writer.release()
            with mock.patch.object(cuts, "network", side_effect=cuts.Unavailable("none")):
                self.assertEqual(transitions.find(video, INFO), [(30, 30)])


class PageRequest(unittest.TestCase):
    """GET /shots reads a stored list; without one it queues the finder."""

    def get(self, folder, job):
        import server
        from clip2rig.web import webapp, job_records, job_line
        with mock.patch.dict(job_records.jobs, {job["id"]: job}), mock.patch.object(webapp, "JOBS", folder.parent), \
                mock.patch.object(job_records, "location", lambda _job: folder), \
                mock.patch.object(job_line, "executor") as line, \
                mock.patch.object(cuts, "find_transitions", side_effect=AssertionError("ran in the request")):
            client = webapp.app.test_client()
            answers = [client.get(f"/api/videos/{job['id']}/shots", headers={"Host": "127.0.0.1"}) for _ in range(2)]
        return answers, line

    def test_without_a_list_the_work_is_queued_once(self):
        job = {"id": "queued-shots", "status": "ready", "media": {"frameCount": 40, "fps": 30.}}
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / job["id"]
            folder.mkdir()
            (folder / "preview.mp4").write_bytes(b"v")
            (first, second), line = self.get(folder, job)
        self.assertEqual((first.status_code, first.get_json()["status"]), (202, "running"))
        self.assertEqual(second.status_code, 202)
        line.submit.assert_called_once()

    def test_a_stored_list_is_answered_at_once(self):
        job = {"id": "stored-shots", "status": "ready", "media": {"frameCount": 40, "fps": 30.}}
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / job["id"]
            folder.mkdir()
            (folder / "preview.mp4").write_bytes(b"v")
            with mock.patch.object(cuts, "find_transitions", return_value=[(20, 20)]):
                transitions.find(folder / "preview.mp4", job["media"])
            (first, _second), line = self.get(folder, job)
        self.assertEqual([(s["start"], s["end"]) for s in first.get_json()["shots"]], [(0, 20), (20, 40)])
        line.submit.assert_not_called()


class MissingNetwork(unittest.TestCase):
    """The result says which finder made the cuts, and the check shows it."""

    def test_the_rig_names_its_finder(self):
        info = {"fps": 24, "width": 640, "height": 360, "frameCount": 1}
        names = sorted({end for edge in pipeline.EDGES for end in edge})
        joints = [{name: {"x": 300. + 3 * k, "y": 100. + 8 * k, "status": "tracked"} for k, name in enumerate(names)}]
        for missing, finder in ((False, "network"), (True, "rules")):
            network = mock.patch.object(cuts, "network", side_effect=cuts.Unavailable("x") if missing else None)
            with tempfile.TemporaryDirectory() as folder, network:
                pipeline.export_rig(Path(folder), info, joints, "RTMPose-m", cuts=[0, 1])
                self.assertEqual(json.loads((Path(folder) / "rig.json").read_text())["cutFinder"], finder)

    def test_the_check_says_it(self):
        checks = {"camera": {}, "cuts": {"detail": ""}, "identity": {"detail": ""}, "jumps": {"detail": ""}}
        with mock.patch.object(rig_qa.rig_qa_verdict, "gate", return_value=(None, checks)):
            found, _alone = rig_qa.judged_checks([], {}, {"rules_cuts": True}, {})
        self.assertIn("TransNetV2", found["cuts"]["detail"])


if __name__ == "__main__":
    unittest.main()

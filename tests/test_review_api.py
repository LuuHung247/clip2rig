"""Input checks of the review endpoints that agents call."""

import unittest

from werkzeug.exceptions import BadRequest

import server
from clip2rig.web import webapp, job_records, job_line, job_views, track_api
from clip2rig.review import review_tasks

JOB = {"media": {"frameCount": 100, "fps": 30.}}


class ReviewArgumentTests(unittest.TestCase):
    def frames(self, query):
        with webapp.app.test_request_context(f"/x?{query}"):
            return job_records.frames_arg(JOB)

    def frame(self, query):
        with webapp.app.test_request_context(f"/x?{query}"):
            return job_records.frame_arg("frame", JOB)

    def test_frame_must_be_an_integer_inside_the_video(self):
        self.assertEqual(self.frame("frame=42"), 42)
        for query in ("frame=100", "frame=-1", "frame=abc", ""):
            with self.assertRaises(BadRequest):
                self.frame(query)

    def test_review_frames_are_bounded(self):
        self.assertEqual(self.frames("frames=1,2,3"), [1, 2, 3])
        too_many = ",".join(str(i) for i in range(37))
        for query in (f"frames={too_many}", "frames=", "frames=1,x", "frames=1,200"):
            with self.assertRaises(BadRequest):
                self.frames(query)

    def test_unknown_job_is_not_found(self):
        client = webapp.app.test_client()
        response = client.get("/api/videos/does-not-exist/report", headers={"Host": "127.0.0.1"})
        self.assertEqual(response.status_code, 404)

    def test_puppet_movie_is_offered_only_when_rendered(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(webapp, "JOBS", Path(folder)):
            job = {"id": "abc", "status": "complete"}
            (Path(folder) / "abc").mkdir()
            self.assertNotIn("puppetUrl", job_views.info_for(job))
            (Path(folder) / "abc" / job_records.PUPPET_FILE).write_bytes(b"movie")
            self.assertEqual(job_views.info_for(job)["puppetUrl"], "/api/videos/abc/puppet")

    def test_anchored_shots_only_needs_anchors_and_a_boolean(self):
        from unittest import mock

        job = {"id": "x1", "status": "ready", "media": {"frameCount": 100, "fps": 30., "width": 640, "height": 360}}
        with mock.patch.dict(job_records.jobs, {"x1": job}), mock.patch.object(job_line, "executor") as pool:
            for payload in ({"mode": "subject", "anchoredShotsOnly": True},
                            {"mode": "subject", "anchoredShotsOnly": "yes",
                             "anchors": [{"frame": 3, "points": [[10, 10]]}]}):
                self.assertEqual(track_api.start_track("x1", payload)[1], 400)
            pool.submit.assert_not_called()

    def test_triage_ranks_confirmed_failures_and_never_queues_offscreen_spans(self):
        missing = ["unconfirmed"] * 30 + ["out_of_view"] * 15 + ["lost_track"] * 4 + ["pose_rejected"] * 6
        frames = [{"joints": {}} for _ in missing]
        result = review_tasks(frames, frames, missing, [0, 47, 55], 30, limit=3)
        self.assertEqual(result["total"], 4)
        first, second, third = result["tasks"]
        self.assertEqual(first["sample_frames"], [45, 46])
        self.assertEqual(first["action"], "check_subject")
        self.assertEqual(second["shot"], 1)
        self.assertEqual(third["action"], "inspect_joints")

    def test_a_visible_but_inferred_torso_is_still_reviewable(self):
        raw = [{"joints": {"neck": {"source": "tracked_box"}}}] * 15
        clean = [{"joints": {"neck": {"status": "inferred"}}}] * 15
        result = review_tasks(raw, clean, ["visible"] * 15, [0, 15], 30)
        self.assertEqual(result["tasks"][0]["reason"], "weak_pose")


if __name__ == "__main__":
    unittest.main()

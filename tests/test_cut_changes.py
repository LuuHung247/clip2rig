"""An old job with a person's marks, run again after the cut list changed: marks
are frames of the video, so each counts for the shot it lies in now."""

import json
import unittest
from bisect import bisect_right
from unittest import mock

import server
from clip2rig.web import webapp, job_records, job_line, request_book, run_files, check_runs, job_runs
from clip2rig.job_cache import JobCache
from clip2rig.tracking.subject_tracking import plan_sections
from tests.test_cast import HOST, LEFT, RIGHT, SCENE, Base, anchor

# alpha: two marks of a person and one of the app's that a person confirmed
ALPHA = [anchor(0, LEFT), anchor(29, LEFT), {**anchor(40, LEFT), "confirmed": "user"}]
BETA = [anchor(0, RIGHT)]


class CutChangeTest(Base):
    """Cut at 30. beta is said by a person not to be in the second shot."""

    def setUp(self):
        super().setUp()
        self.memory["alpha"]["subjectAnchors"] = [dict(a) for a in ALPHA]
        self.memory["beta"]["subjectAnchors"] = [dict(a) for a in BETA]
        self.cuts, self.plans = [30], {}
        for module, name, value in ((webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes), (job_records, "jobs", self.memory),
                            (job_runs, "export_rig", self.export), (run_files, "warm_motion", mock.Mock()),
                            (check_runs, "check_outputs", mock.Mock()), (job_runs, "subject_pose", self.follow),
                            (job_runs, "cast_after_tracking", False)):
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(job_line.executor, "submit", lambda run, *args: run(*args))
        patch.start()
        self.addCleanup(patch.stop)
        deck = self.cast()
        question, = [q for q in deck.rank(self.scan) if q["job"] == "beta"]
        deck.not_here(question["id"], "user")
        self.said = deck.said_absent()

    def follow(self, video, info, marks, *_args, **_kwargs):
        """The tracker without its models: it plans the marks on the new cuts."""
        cuts = [0, *self.cuts, info["frameCount"]]
        JobCache(video).save_cuts(cuts)
        self.plans[video.parent.name] = plan_sections(sorted(marks), cuts)
        return [], None, list(self.cuts), [], None, None

    def export(self, folder, *_args, ready=None, **_kwargs):
        ready()
        (folder / "rig.json").write_text(json.dumps({"cuts": self.cuts}))

    def run_again(self, cuts):
        self.cuts = cuts
        client = webapp.app.test_client()
        for name in ("alpha", "beta"):
            job = self.memory[name]
            answer = client.post(f"/api/videos/{name}/track", headers=HOST, json={
                "mode": "subject", "by": "user",
                "anchorsVersion": request_book.anchors_version(job["subjectAnchors"]),
                "anchors": [{key: a[key] for key in ("frame", "points", "box")} for a in job["subjectAnchors"]]})
            self.assertEqual(answer.status_code, 202, answer.get_json())
            self.assertEqual((job["status"], job.get("error")), ("complete", None))

    def assert_marks_count(self, cuts):
        edges = [0, *cuts, 60]
        for name, given in (("alpha", ALPHA), ("beta", BETA)):
            self.assertEqual(self.memory[name]["subjectAnchors"], given)
            self.assertFalse(self.memory[name].get("removedAnchors"))
            self.assertEqual([frame for frame, _, _ in self.plans[name]], [a["frame"] for a in given])
            for frame, start, end in self.plans[name]:
                shot = bisect_right(edges, frame) - 1
                self.assertTrue(edges[shot] <= start <= frame < end <= edges[shot + 1], (name, frame, start, end))

    def assert_after(self, cuts, asked):
        self.run_again(cuts)
        self.assert_marks_count(cuts)
        deck = self.cast()
        self.assertEqual([(q["member"], q["start"], q["end"]) for q in deck.open_shots()], asked)
        self.assertEqual(deck.said_absent(), self.said)     # still listed, still to be undone
        deck.undo_not_here(self.said[0]["id"], "user")

    def test_the_answer_closes_the_second_shot_before_any_change(self):
        self.assert_after([30], [])

    def test_with_more_cuts_the_answer_covers_every_piece_and_only_unsaid_shots_are_asked(self):
        self.assert_after([15, 30, 45], [("P1", 45, 60), ("P2", 15, 30)])

    def test_with_one_cut_fewer_every_mark_is_followed_in_the_one_shot(self):
        self.assert_after([], [])

    def test_with_the_cut_one_frame_earlier_a_mark_beside_it_goes_with_the_next_shot(self):
        self.assert_after([29], [])

    def test_with_the_cut_one_frame_later(self):
        self.assert_after([31], [])


class MergedShotTest(Base):
    def test_a_shot_grown_by_a_lost_cut_is_asked_again_and_the_answer_stays_listed(self):
        """alpha and beta have no mark from frame 20 on; "not here" was said of
        half of what is one shot now."""
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 20, 40, 60))
        deck = self.cast()
        (self.scenes / f"{SCENE}.cast").mkdir()
        (self.scenes / f"{SCENE}.cast" / "not-here.json").write_text(json.dumps({"beta": [[40, 60]]}))
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 20, 60))
        self.assertIn(("P2", 20, 60), [(q["member"], q["start"], q["end"]) for q in deck.open_shots()])
        self.assertEqual([(item["job"], item["start"], item["end"]) for item in deck.said_absent()], [("beta", 40, 60)])


if __name__ == "__main__":
    unittest.main()

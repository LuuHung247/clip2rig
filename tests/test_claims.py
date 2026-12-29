import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig import job_cache
from clip2rig.job_cache import JobCache
from clip2rig.tracking import claims
from clip2rig.tracking.main_choice import NobodyLeft, main_subject


def job(folder, name, user, auto, boxes, cuts=(0, 10, 20)):
    path = folder / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "preview.mp4").write_bytes(b"video")
    cache = JobCache(path / "preview.mp4")
    cache.save_cuts(cuts)
    cache.save_track({}, boxes)
    anchors = [{"frame": f, "points": [[1, 1]]} for f in user]
    anchors += [{"frame": f, "points": [[1, 1]], "auto": True} for f in auto]
    (path / "meta.json").write_text(json.dumps({"subjectAnchors": anchors}), encoding="utf-8")


BIG, SMALL = [20., 20., 120., 200.], [180., 80., 220., 180.]


class Clip:
    """Every frame holds the same people."""

    def __init__(self, *people):
        self.people = people

    def scored(self, _index):
        return np.array(self.people), np.full(len(self.people), .9)


class NoCache:
    def __init__(self, stored=None):
        self.stored = stored

    def main_subject(self):
        return self.stored

    def save_main_subject(self, frame, box):
        self.stored = (frame, np.array(box, float))


class MainCharacterTest(unittest.TestCase):
    HELD = {frame: [np.array(BIG)] for frame in range(60)}

    def choose(self, clip, held=None, cache=None):
        return main_subject(cache or NoCache(), clip, 60, 10., (320, 240), None, held)

    def test_a_body_another_member_holds_is_not_chosen_as_main(self):
        self.assertEqual(self.choose(Clip(BIG, SMALL))[1].tolist(), BIG)
        self.assertEqual(self.choose(Clip(BIG, SMALL), self.HELD)[1].tolist(), SMALL)

    def test_an_earlier_choice_that_is_now_held_is_made_again(self):
        cache = NoCache((0, np.array(BIG)))
        self.assertEqual(self.choose(Clip(BIG, SMALL), self.HELD, cache)[1].tolist(), SMALL)
        self.assertEqual(cache.stored[1].tolist(), SMALL)

    def test_when_others_hold_the_only_person_nobody_is_left_and_the_reason_says_why(self):
        with self.assertRaisesRegex(NobodyLeft, "another character in the scene"):
            self.choose(Clip(BIG), self.HELD)

    def test_a_search_that_finds_nobody_is_a_failure_whatever_others_hold(self):
        for held in (None, self.HELD, {7: [np.array(BIG)]}):
            with self.assertRaisesRegex(ValueError, "Could not find a clear") as failed:
                self.choose(Clip([0., 0., 4., 4.]), held)
            self.assertNotIsInstance(failed.exception, NobodyLeft, held)


class ClaimedBoxesTest(unittest.TestCase):
    def test_only_shots_the_user_anchored_for_another_member_of_the_scene(self):
        with tempfile.TemporaryDirectory() as root:
            scenes, jobs = Path(root) / "scenes", Path(root) / "jobs"
            job(jobs, "mine", [2], [], {2: [0, 0, 5, 5]})
            job(jobs, "other", [3], [12], {3: [1, 1, 9, 9], 12: [2, 2, 8, 8]})
            job(jobs, "stranger", [4], [], {4: [3, 3, 7, 7]})
            scenes.mkdir()
            (scenes / "a.json").write_text(json.dumps({"id": "a", "name": "a", "members": [{"id": "P1", "job": "mine"}, {"id": "P2", "job": "other"}]}))
            found = claims.claimed_boxes(scenes, jobs, "mine")
            self.assertEqual(list(found), [3])
            self.assertEqual(found[3][0].tolist(), [1, 1, 9, 9])

    def test_a_track_of_an_earlier_tracker_version_still_says_where_a_member_is(self):
        with tempfile.TemporaryDirectory() as root:
            scenes, jobs = Path(root) / "scenes", Path(root) / "jobs"
            with mock.patch.object(job_cache, "CACHE_VERSION", job_cache.CACHE_VERSION - 1):
                job(jobs, "other", [3], [], {3: [1, 1, 9, 9]})
            scenes.mkdir()
            (scenes / "a.json").write_text(json.dumps({"id": "a", "name": "a", "members": [{"id": "P1", "job": "mine"}, {"id": "P2", "job": "other"}]}))
            self.assertEqual(list(claims.claimed_boxes(scenes, jobs, "mine")), [3])
            # A new preview is another video: its old boxes say nothing.
            (jobs / "other" / "preview.mp4").write_bytes(b"another video")
            self.assertEqual(claims.claimed_boxes(scenes, jobs, "mine"), {})

    def test_a_main_anchor_saved_without_its_mark_claims_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            jobs = Path(root) / "jobs"
            job(jobs, "other", [3], [], {3: [1, 1, 9, 9]})
            folder = jobs / "other"
            job_cache.JobCache(folder / "preview.mp4").save_main_subject(3, [1, 1, 9, 9])
            (folder / "meta.json").write_text(json.dumps({"subjectAnchors": [{"frame": 3, "points": [[5.0, 5.0]]}]}))
            self.assertEqual(claims.held_by(folder), {})

    def test_a_persons_and_an_agents_anchor_claim_the_apps_does_not_in_either_order(self):
        marks = {"person": {}, "agent": {"confirmed": "agent"}, "auto": {"auto": True}}
        with tempfile.TemporaryDirectory() as root:
            scenes, jobs = Path(root) / "scenes", Path(root) / "jobs"
            scenes.mkdir()
            (scenes / "a.json").write_text(json.dumps({"id": "a", "name": "a", "members": [{"id": "P1", "job": "mine"}, {"id": "P2", "job": "other"}]}))
            for first in marks:
                for second in marks:
                    for name, level in (("mine", first), ("other", second)):
                        job(jobs, name, [], [], {3: [1, 1, 9, 9]})
                        (jobs / name / "meta.json").write_text(json.dumps(
                            {"subjectAnchors": [{"frame": 3, "points": [[5, 5]], **marks[level]}]}))
                    for asking, held in (("mine", second), ("other", first)):
                        with self.subTest(mine=first, other=second, asking=asking):
                            found = claims.claimed_boxes(scenes, jobs, asking)
                            self.assertEqual(list(found), [] if held == "auto" else [3])

    def test_a_job_in_no_scene_has_nothing_claimed(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(claims.claimed_boxes(Path(root) / "scenes", Path(root), "mine"), {})

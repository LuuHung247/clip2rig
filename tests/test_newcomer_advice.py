"""What a blocked verdict tells an agent to do: the right person first, and nothing that cannot help."""
import json
import unittest

from clip2rig.interchange import quality, quality_review, service
from clip2rig.motion import guess
from tests.test_agent_route import JOB, SCENE
from tests.test_route_ends import REASON, Verdicts
from tools import rig_route_state, rig_route_words, rigctl_results

UNDER = {"severity": "medium", "owner": "rig"}
P2_ON_P1 = [{"check": "duplicate", "person": "P1+P2", "start": 160, "end": 164, **UNDER},
            {"check": "held_over", "person": "P2", "start": 160, "end": 167, **UNDER}]


class WhoIsNamed(Verdicts):
    def setUp(self):
        super().setUp()
        other = self.folder / "jobs" / "beta"
        other.mkdir()
        (other / "rig.json").write_text("{}")
        self.target.update(members=[("P1", "Max", self.job), ("P2", "Eva", other)],
                           jobs={"P1": "alpha", "P2": "beta", "camera": "alpha"})
        self.made(json.loads(json.dumps(P2_ON_P1)))
        quality_review.decide(self.sha, [{"id": item["id"], "decision": "confirmed", "reason": REASON}
                                         for item in quality.view(self.sha)["findings"]])

    def mend(self, **known):
        return quality_review.mend(self.target, quality.view(self.sha), self.report, **known)

    def test_the_person_at_fault_is_run_first_not_the_first_of_the_scene(self):
        self.assertEqual(self.mend()["job"], "beta")

    def test_the_faults_say_who_and_where_on_the_film(self):
        self.assertEqual(self.mend()["faults"], ["Two skeletons sit on each other (Max and Eva, film frames 161-165)",
                                                 "A skeleton stays still over another person (Eva, film frames 161-168)"])

    def test_a_run_that_would_repeat_the_last_one_is_not_proposed(self):
        self.assertEqual(self.mend(same=("P2",))["job"], "alpha")
        way = self.mend(same=("P1", "P2"))
        self.assertEqual((way["tried"], way["why"]), (True, f"Max and Eva: {quality_review.SAME_RUN}"))
        said = "\n".join(rig_route_words.quality_advice({**quality.view(self.sha), "mend": way}, SCENE, True))
        self.assertNotIn("track", said)
        for part in ("Eva, film frames 161-168", "change nothing", "must tell the user"):
            self.assertIn(part, said)


class GroupRow(Verdicts):
    def test_a_group_whose_places_are_answered_is_not_called_unreviewed(self):
        place = {"decision": None}
        said = rigctl_results.said_of
        self.assertEqual(said({**place, "ranges": [place, place]}), "2 of 2 places not reviewed")
        answered = [{"decision": "confirmed"}, {"decision": None, "unsure": {"reason": REASON}}, {"decision": "dismissed"}]
        self.assertEqual(said({**place, "ranges": answered}), "1 confirmed, 1 for a person, 1 dismissed")
        self.assertEqual(said({**place, "ranges": [place, *answered]}), "1 of 4 places not reviewed")


class FramesWithoutASkeleton(unittest.TestCase):
    MISSING = {"pose_rejected": 63, "lost_track": 2}

    def scene(self, holes, **person):
        return "\n".join(rig_route_state.scene_lines({
            "scene": SCENE, "name": "n", "job": JOB, "build": None, "failed": [], "holes": holes, "film": False,
            "people": [{"id": "P1", "name": "Max", "job": JOB, "visible_ratio": .72, "frames": 224, **person}],
            "camera": {"status": "complete", "shots": []}, "cast": {"status": "ready", "open": 0, "notFound": []},
            "quality": {"verdict": "PASS", "mine": 0, "person": 0, "blocked": False, "job": None}}))

    def test_queue_is_named_only_when_it_has_something_to_ask(self):
        said = self.scene([], missing=self.MISSING)
        self.assertNotIn(f"queue {JOB}", said)
        self.assertIn("63 seen, but the joints could not be read", said)
        self.assertIn(f"1 gap or mark to look at: queue {JOB}", self.scene([{"name": "Max", "job": JOB, "tiles": 1}]))

    def test_a_person_with_tiles_is_not_told_that_a_mark_does_not_help(self):
        for tiles, told in (([], self.MISSING), ([{"id": "t1"}], None)):
            queue = {"tasks": tiles, "checks": [], "stop": False, "missing": self.MISSING}
            state = {"holes": [], "people": [{"name": "Max", "job": JOB}]}
            rig_route_state.with_holes(lambda _path, queue=queue: queue, state)
            self.assertEqual(state["people"][0]["missing"], told)


class GuessWarning(unittest.TestCase):
    def test_it_names_the_file_and_what_to_do(self):
        said = guess.summary([("P1", "elbow", 0, 9)], file="The BVH file", advice=service.BVH_ADVICE)
        head, listed, _rest = said.split("\n")
        self.assertTrue(head.startswith("The BVH file cannot"))
        self.assertIn("Nothing to repair", head)
        self.assertIn("Each range: P1 elbow", listed)

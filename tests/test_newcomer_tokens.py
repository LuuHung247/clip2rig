"""What an agent has to read: little by default, all of it on request, and nothing it needs left out."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from clip2rig import review
from clip2rig.web import webapp, frames_api
from tests.test_agent_route import JOB, MEDIA, OTHER, SCENE, Case
from tests.test_quality_gate import Gate, HOST, finding as found_by_the_check
from tests.test_route_first_use import QUALITY, finding, judged, routes
from tools import rig_mcp_results, rig_route_words

DOUBTS = [finding(f"swap:P1:{n}-{n + 5}", picture=f"strip_{n:02d}.jpg", **more)
          for n, more in ((1, {}), (2, {"decision": "confirmed"}), (3, {}), (4, {}),
                          (5, {"severity": "high", "decidable": True}), (6, {"decision": "dismissed"}))]


def person(left, top, right, bottom):
    return {"index": 0, "box": [left, top, right, bottom]}


class Doubts(Case):
    def shown(self, *asked, found=None):
        fake = self.serve({**routes(), ("GET", QUALITY): found or judged(*DOUBTS, checks=[
            {"name": "camera", "status": "PASS", "detail": "0.0% unmeasured", "rule": "r"}]),
                           **{("GET", f"{QUALITY}/strip_{n:02d}.jpg"): b"jpg" for n in range(1, 9)}})
        said, _code = self.run_cli("quality", SCENE, "--scene", *asked)
        return said, [path.rsplit("/", 1)[1].split("?")[0] for _m, path, *_ in fake.seen if ".jpg" in path]

    def test_three_open_ones_are_shown_the_worst_first(self):
        said, pictures = self.shown()
        self.assertEqual(pictures, ["strip_05.jpg", "strip_01.jpg", "strip_03.jpg"])
        self.assertIn("1 more come after these are answered", said)
        self.assertNotIn("swap:P1:4-9", said)       # not named before its picture is there
        self.assertNotIn("swap:P1:6-11", said)
        self.assertIn("confirmed: swap:P1:2-7", said)
        self.assertNotIn("0.0% unmeasured", said)

    def test_with_nothing_left_to_answer_it_says_what_was_looked_at(self):
        checks = [{"name": "jumps", "status": "PASS", "detail": "0 high, 1 medium; 18% followed"},
                  {"name": "swap", "status": "LOOK", "detail": "0 high, 1 medium"}]
        said, _ = self.shown(found=judged(verdict="PASS", checks=checks))
        self.assertIn("looked at jumps: passed, 18% followed", said)
        self.assertNotIn("looked at swap", said)

    def test_a_skeleton_on_the_wrong_body_comes_before_a_joint_that_is_off(self):
        on_another = finding("wrong_person:P1:7-9", "wrong_person", picture="strip_08.jpg")
        self.assertEqual(self.shown(found=judged(*DOUBTS, on_another))[1], ["strip_05.jpg", "strip_08.jpg", "strip_01.jpg"])

    def test_all_shows_every_picture_and_the_passed_checks(self):
        said, pictures = self.shown("--pictures", "all")
        self.assertEqual(sorted(pictures), [f"strip_{n:02d}.jpg" for n in range(1, 7)])
        self.assertIn("0.0% unmeasured", said)

    def test_a_group_names_its_open_places_once(self):
        places = [finding("two_on_body:P1+P2:3-9:P2>P1"), finding("two_on_body:P1+P2:20-24:P1>P2", decision="dismissed")]
        said, _ = self.shown(found=judged(finding("two_on_body:P1+P2:group", ranges=places,
                                                  note="2 places, worst first: film frames 4-10, 21-25")))
        self.assertIn("two_on_body:P1+P2:3-9:P2>P1", said)
        for word in ("20-24", ":group", "film frames 4-10"):
            self.assertNotIn(word, said)

    def test_a_doubt_without_a_picture_of_its_own_gets_the_overview(self):
        self.assertEqual(self.shown(found=judged(finding("swap:P1:0-5"), pictures=["strip_08.jpg"]))[1], ["strip_08.jpg"])

    def test_the_mcp_tool_shows_the_same_ones(self):
        self.shown()
        content = rig_mcp_results.rig_quality(scene=SCENE)
        said = json.loads(content[0]["text"])
        self.assertEqual(said["pictures_shown"], ["strip_05.jpg", "strip_01.jpg", "strip_03.jpg"])
        self.assertEqual(said["answer_yourself"], [item["id"] for item in (DOUBTS[0], DOUBTS[2], DOUBTS[4])])
        self.assertEqual((len(content), said["more_after_these"]), (4, 1))


class ShortIds(Case):
    LONG = "held_over:P2:160-167:the person is hidden and the held skeleton covers the person in front"
    ALIKE = ("swap:P1:2-4:arm", "swap:P1:2-4:leg")

    def test_an_id_ends_at_its_frames_unless_another_is_alike(self):
        view = judged(finding(self.LONG), *map(finding, self.ALIKE), finding("jump:P1:7-9~ab12"),
                      finding("two:P1+P2:3-5:P2>P1"))
        self.assertEqual(list(rig_route_words.short_ids(view).values()),
                         ["held_over:P2:160-167", *self.ALIKE, "jump:P1:7-9", "two:P1+P2:3-5:P2>P1"])

    def test_an_answer_may_carry_either_form(self):
        view = judged(finding(self.LONG))
        fake = self.serve({("GET", QUALITY): view, ("POST", f"{QUALITY}/review"): view})
        for one in ("held_over:P2:160-167", self.LONG):
            answers = self.root / "answers.json"
            answers.write_text(json.dumps([{"id": one, "decision": "confirmed", "reason": "r" * 12}]))
            self.run_cli("quality-review", SCENE, str(answers), "--scene", "--motion", "s" * 64)
        self.assertEqual([body["decisions"][0]["id"] for body in fake.bodies("POST", f"{QUALITY}/review")], [self.LONG] * 2)


class CheckPicture(Gate):
    def test_a_check_picture_comes_as_narrow_as_asked(self):
        self.found = [found_by_the_check()]
        self.check()
        cv2.imwrite(str(next(self.scenes.rglob("sheet_01.jpg"))), np.zeros((502, 1920, 3), np.uint8))
        for query, width in (("", 1920), ("?width=1280", 1280), ("?width=4000", 1920)):
            response = self.client.get(self.url("/sheet_01.jpg", query), headers=HOST)
            self.assertEqual(response.status_code, 200, response.data)
            self.assertEqual(cv2.imdecode(np.frombuffer(response.data, np.uint8), 1).shape[1], width)


class Listing(Case):
    def test_the_ten_newest_unless_all_are_asked_for(self):
        self.serve({("GET", "/api/products"): {"products": [
            {"id": f"{n:032d}", "status": "complete", "media": MEDIA, "name": f"film{n}"} for n in range(13)]}})
        said, _ = self.run_cli("list")
        self.assertIn("film9", said)
        self.assertNotIn("film10", said)
        self.assertIn("3 older: list --all", said)
        self.assertIn("film12", self.run_cli("list", "--all")[0])


class Help(Case):
    def test_help_is_one_short_page_that_names_the_long_one(self):
        said, code = self.run_cli("--help")
        self.assertEqual(code, 0)
        self.assertLess(len(said), 2500)
        self.assertIn("--help all", said)
        self.assertIn("--keep-auto", self.run_cli("--help", "all")[0])


class FrameToPickOn(unittest.TestCase):
    SIZE = 1000, 500        # width, height

    def test_whole_people_in_front_count_and_overlaps_cost(self):
        whole, apart = person(100, 100, 200, 400), person(300, 100, 400, 400)
        for items, score in (([whole, apart], (2, 0)), ([whole, person(150, 100, 250, 400)], (2, -1)),
                             ([whole, person(300, 100, 400, 495)], (1, 0)),         # feet cut off by the border
                             ([whole, person(300, 100, 400, 200)], (1, 0)), ([], (0, 0))):     # far behind
            self.assertEqual(review.whole_bodies(items, *self.SIZE), score, items)

    def test_the_earliest_of_the_best_frames_is_taken(self):
        people = {n: [person(100, 100, 200, 400)] * (n >= 50) for n in range(120)}
        with mock.patch.object(review, "request_detector"), mock.patch.object(review.cv2, "VideoCapture"), \
                mock.patch.object(review.picture, "area", return_value=None), \
                mock.patch.object(review, "read_frame", lambda _c, frame: np.full((500, 1000, 1), frame, np.uint8)), \
                mock.patch.object(review, "person_boxes", lambda _d, image, area: people[int(image[0, 0, 0])]):
            self.assertEqual(review.pick_frame("v", {"frameCount": 120}), 55)

    def test_people_far_away_get_the_wider_picture(self):
        self.assertEqual(review.pick_width([person(0, 0, 50, 300)], 1920, 1080), 1024)
        self.assertEqual(review.pick_width([person(0, 0, 50, 200)], 1920, 1080), 1280)
        self.assertEqual(review.pick_width([person(0, 0, 50, 200)], 640, 360), 640)

    def test_the_boxes_shrink_with_the_picture(self):
        image, items = review.shrunk(np.zeros((400, 800, 3), np.uint8), [person(100, 100, 200, 400)], 400)
        self.assertEqual((image.shape[:2], items[0]["box"]), ((200, 400), [50, 50, 100, 200]))

    def test_without_a_frame_the_route_picks_one_and_says_which(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(frames_api.job_records, "prepared_job", return_value={"id": OTHER, "media": MEDIA}), \
                mock.patch.object(frames_api.job_records, "location", return_value=Path(folder)), \
                mock.patch.object(review, "pick_frame", return_value=7), \
                mock.patch.object(review, "job_cuts", return_value=[0, 9, 48]), \
                mock.patch.object(review, "candidates", return_value=(np.zeros((1080, 1920, 3), np.uint8), [person(0, 0, 50, 800)])):
            said = webapp.app.test_client().get(f"/api/videos/{OTHER}/candidates", headers=HOST).json
        self.assertEqual((said["frame"], said["width"], said["shots"]), (7, 1024, 2))
        self.assertIn("frame=7&boxes=1&width=1024", said["image"])


class AfterCandidates(Case):
    def test_one_way_on_for_one_shot_and_one_for_several(self):
        for shots, wanted, other in ((1, "build", "declare"), (4, "declare", "build")):
            self.serve({("GET", f"/api/videos/{JOB}/candidates"): {"frame": 7, "candidates": [], "image": "/i", "shots": shots},
                        ("GET", f"/api/videos/{JOB}"): {"status": "ready", "media": MEDIA}, ("GET", "/i"): b"jpg"})
            said, _ = self.run_cli("candidates", JOB)
            self.assertIn(f"{wanted} {JOB} NAME=7:NUMBER", said)
            self.assertNotIn(f"{other} {JOB}", said)


if __name__ == "__main__":
    unittest.main()

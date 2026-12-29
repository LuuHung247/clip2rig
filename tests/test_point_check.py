"""An agent's pointed answers are drawn back on their frames and looked at before anything is tracked from
them (GET /api/scenes/{id}/point/check). The tracker and the body detector are stand-ins."""

import argparse
import contextlib
import io
import json
import unittest
from unittest import mock

import server
from clip2rig.web import webapp, job_records, camera_jobs, question_api, point_check_api, point_api
from clip2rig import cast_history, reading, transitions
from clip2rig.tracking import pending, point_check, point_pictures, pointing
from tests import test_point_route
from tests.test_cast import HOST, LEFT, RIGHT
from tests.test_point_route import LEFT_100, NOWHERE, RIGHT_100, Base, seen
from tools import rig_route_state, rigctl, rigctl_server, rigctl_scene

LEFT_BOX, RIGHT_BOX = [20, 20, 80, 180], [200, 20, 260, 180]       # pixels of LEFT_100, RIGHT_100
THIRD_BOX = [110, 40, 160, 190]


class Checking(Base):
    def answered(self, answers=None, **more):
        found = self.say(answers or self.both(), look=False, **more)
        self.assertEqual(found.status_code, 200 if not found.get_json()["started"] else 202, found.get_json())
        return found.get_json()

    def codes(self, found=None):
        return {shot: said["code"] for shot, said in (found or self.check())["shots"].items()}


class NothingIsTrackedUnseenTest(Checking):
    def test_an_agents_answers_wait_even_when_told_to_run(self):
        said = self.answered(run=True)
        self.assertEqual((said["started"], said["toCheck"], self.ran), ([], [0, 1], []))
        self.assertEqual(sorted(self.anchors("alpha")), [0])

    def test_a_persons_own_answers_need_no_check(self):
        said = self.answered(by="user")
        self.assertEqual((said["started"], said["toCheck"]), (["P1", "P2"], []))

    def test_the_scene_says_that_a_check_is_due(self):
        self.answered()
        with self.cuts_found():
            view = self.client.get(f"/api/scenes/{self.scene}", headers=HOST).get_json()
        self.assertEqual(view["toCheck"], [0, 1])

    def test_the_route_counts_it_as_the_agents_to_do(self):
        state = {"scene": "s", "job": "j", "failed": [], "holes": [], "toCheck": [0, 1],
                 "camera": {"status": "complete", "shots": []}, "cast": {"status": "ready", "open": 0},
                 "quality": {"verdict": "PASS", "person": 0, "mine": 0, "blocked": False, "job": {"state": "idle"}}}
        item = rig_route_state.open_items(state)[0]
        self.assertEqual((item[0], item[2], item[3]), (False, "point-check s", "rig_point_check"))


class PageTest(Checking):
    def test_the_page_shows_every_shot_and_says_what_it_costs(self):
        self.answered()
        found = self.check()
        self.assertEqual((found["status"], found["open"], sorted(found["shots"])), ("ready", 2, ["0", "1"]))
        self.assertEqual(found["shots"]["0"]["members"]["P1"][0][0], 1)     # as the picture numbers them
        for page in found["pages"]:
            wide, tall = page["size"]
            self.assertEqual(page["tokens"], round(wide * tall / point_check.TOKEN_PIXELS))
            picture = self.client.get(page["picture"], headers=HOST)
            self.assertEqual((picture.status_code, picture.mimetype), (200, "image/jpeg"))

    def test_right_releases_the_answers_to_tracking(self):
        self.answered()
        said = self.confirm().get_json()
        self.assertEqual((said["started"], said["toCheck"], said["changedByCheck"]), (["P1", "P2"], [], []))
        self.assertEqual(self.anchors("alpha")[35][1], LEFT)

    def test_a_new_answer_replaces_the_first_and_is_reported(self):
        exchanged = {"P1": seen(RIGHT_100, 1, 2, 3), "P2": seen(LEFT_100, 1, 2, 3)}
        self.answered(self.both(shot1=exchanged))
        code = self.codes()
        said = self.confirm({"0": {"code": code["0"], "right": True},
                             "1": {"code": code["1"], "answer": self.both()["1"]}}).get_json()
        self.assertEqual({(c["shot"], c["member"]) for c in said["changedByCheck"]}, {(1, "P1"), (1, "P2")})
        self.assertEqual((self.anchors("alpha")[35][1], self.anchors("beta")[35][1]), (LEFT, RIGHT))

    def test_a_shot_not_spoken_of_stays_unchecked(self):
        self.answered()
        said = self.confirm({"1": {"code": self.codes()["1"], "right": True}}).get_json()
        self.assertEqual((said["toCheck"], said["started"], self.ran), ([0], [], []))

    def test_a_verdict_on_other_answers_than_those_shown_is_refused(self):
        self.answered()
        refused = self.confirm({"0": {"code": "000000", "right": True}})
        self.assertEqual((refused.status_code, self.ran), (409, []))

    def test_a_verdict_is_right_or_an_answer_and_never_both_or_neither(self):
        self.answered()
        code = self.codes()["0"]
        for item in ({"code": code}, {"code": code, "right": True, "answer": self.both()["0"]}):
            self.assertEqual(self.confirm({"0": item}).status_code, 400, item)


class BodiesTest(Checking):
    def bodies(self, *boxes):
        return mock.patch.object(point_check_api, "found_bodies",
                                 lambda _video, frames: {frame: list(boxes) for frame in frames})

    def test_a_body_nobody_was_given_has_to_be_named_or_said_to_be_nobody(self):
        self.answered()
        with self.bodies(LEFT_BOX, RIGHT_BOX, THIRD_BOX):
            found = self.check()
            names = found["shots"]["0"]["unnamed"]
            self.assertEqual((sorted(names), found["detector"]), (["?1", "?2", "?3"], True))
            verdict = {shot: {"code": said["code"], "right": True} for shot, said in found["shots"].items()}
            self.assertEqual(self.confirm(verdict).status_code, 400)
            self.check()
            said = self.confirm({shot: {**item, "nobody": True} for shot, item in verdict.items()})
        self.assertEqual(said.get_json()["started"], ["P1", "P2"])

    def test_a_detector_that_sees_nobody_counts_against_no_box(self):
        self.answered()
        with self.bodies():
            self.assertEqual(self.check()["shots"]["0"]["noBody"], [])

    def test_a_box_where_it_sees_somebody_else_is_marked(self):
        self.answered()
        with self.bodies(LEFT_BOX):
            marked = self.check()["shots"]["0"]["noBody"]
        self.assertEqual(marked, [f"P2 frame {n}" for n in (1, 2, 3)])


class Cutting(Checking):
    def cuts_found(self, cuts=(0, 30, 60)):
        def cuts_of(folder, _media):
            return sorted(set(cuts) | {frame for frame, _by in transitions.added(folder / "preview.mp4")})

        return mock.patch.object(job_records.review, "job_cuts", side_effect=cuts_of)

    def cut(self, at=10, by="agent", **more):
        return self.send({"version": self.look()["version"], "by": by,
                          "answers": {"0": {"changes_at": at, **more}}})

    def uncut(self, frame, by="agent"):
        with self.cuts_found():
            return self.client.post(f"{self.url}/uncut", headers=HOST, json={"frame": frame, "by": by})

class TwoScenesInOneShotTest(Cutting):
    def test_naming_two_pictures_gives_a_closer_look_and_then_two_shots(self):
        self.answered()
        said = self.confirm({"0": {"code": self.codes()["0"], "answer": {"changes": [1, 2]}}}).get_json()
        self.assertEqual([(b["shot"], b["frames"]) for b in said["between"]], [(0, [5, 15])])
        self.assertEqual(self.client.get(said["between"][0]["picture"], headers=HOST).status_code, 200)
        self.assertEqual((said["started"], self.ran), ([], []))
        version = self.look()["version"]
        said = self.send({"version": version, "answers": {"0": {"changes_at": 10, "saw": "another room"}}}).get_json()
        self.assertEqual(said["split"], [{"shot": 0, "from": 0, "to": 30, "at": 10}])
        found = self.look()
        self.assertEqual([s["frames"][0] for s in found["shots"]], [1, 13])       # the two halves, to answer
        self.assertEqual(found["total"], 3)

    def test_an_agent_that_adds_a_change_says_what_it_saw_and_that_is_kept(self):
        self.assertEqual(self.cut().status_code, 400)
        self.assertEqual(self.cut(saw=" ").status_code, 400)
        self.assertEqual(self.cut(saw="another room").status_code, 200)
        self.assertEqual(self.look()["changes"], [{"frame": 10, "by": "agent", "saw": "another room"}])
        self.assertEqual(self.cut(at=45, by="user").status_code, 400)      # not in shot 0

    def test_an_added_change_can_be_taken_back(self):
        self.cut(saw="another room")
        undone = self.uncut(10)
        self.assertEqual(undone.status_code, 200, undone.get_json())
        found = self.look()
        self.assertEqual((found["total"], found["changes"], found["toCheck"]), (2, [], []))

    def test_a_persons_change_is_a_persons_to_take_back(self):
        self.assertEqual(self.cut(by="user").status_code, 200)
        self.assertEqual(self.uncut(10).status_code, 403)
        self.assertEqual(self.look()["total"], 3)
        self.assertEqual(self.uncut(10, "user").status_code, 200)

    def test_an_answer_on_a_half_keeps_the_change(self):
        self.cut(saw="another room")
        self.answered({"1": {"P1": seen(LEFT_100, 1), "P2": NOWHERE}}, by="user")
        for by in ("agent", "user"):
            self.assertEqual(self.uncut(10, by).status_code, 409, by)

    def test_a_change_that_was_never_added_cannot_be_taken_back(self):
        self.assertEqual(self.uncut(30, "user").status_code, 404)

    def test_a_shot_that_changes_twice_is_cut_twice(self):
        version = self.look()["version"]
        asked = self.send({"version": version, "answers": {"0": {"changes": [[1, 2], [2, 3]]}}}).get_json()
        self.assertEqual([b["frames"] for b in asked["between"]], [[5, 15], [15, 25]])
        said = self.send({"version": version, "answers": {"0": {"changes_at": [10, 20], "saw": "A, B, A"}}})
        self.assertEqual([item["at"] for item in said.get_json()["split"]], [10, 20], said.get_json())
        self.assertEqual(self.look()["total"], 4)

    def test_a_frame_outside_the_shot_is_refused(self):
        version = self.look()["version"]
        for given in ({"changes_at": 30}, {"changes": [2, 2]}, {"changes_between": [10, 40]}):
            self.assertEqual(self.send({"version": version, "answers": {"0": given}}).status_code, 400, given)


class NothingIsSettledByACutTest(Cutting):
    """A cut or an undo never settles anything: open questions and a person's answers go along."""

    UNSURE = {"seen": [[2, 6.25, 10, 25, 90, True]], "sure": False}

    def asked(self):
        with self.cuts_found():
            view = self.client.get(f"/api/scenes/{self.scene}", headers=HOST).get_json()
        return [(q["shot"], q["member"], q["why"]) for q in view.get("questions", [])]

    def test_an_agents_open_question_holds_for_both_halves_and_is_not_answered_away(self):
        self.answered({"1": {"P1": self.UNSURE, "P2": seen(RIGHT_100, 1, 2, 3)}})
        version = self.look()["version"]
        cut = self.send({"version": version, "answers": {"1": {"changes_at": 45, "saw": "x"}}})
        self.assertEqual(cut.status_code, 200, cut.get_json())
        self.assertEqual(self.asked(), [(1, "P1", "unsure"), (2, "P1", "unsure")])
        sure = {"P1": seen(LEFT_100, 1), "P2": seen(RIGHT_100, 1)}
        said = self.say({"1": sure, "2": sure}).get_json()
        self.assertEqual(said["ignored"], [])
        self.assertEqual(self.asked(), [(1, "P1", "unsure"), (2, "P1", "unsure")])
        self.assertEqual(self.uncut(45).status_code, 409)

    def test_a_persons_unrun_answer_goes_to_the_half_its_frames_lie_in(self):
        for at in (45, 40):
            with self.subTest(at):
                self.setUp()
                self.answered({"1": {"P1": seen(LEFT_100, 1, 2, 3), "P2": NOWHERE}}, by="user")
                self.cut_shot_one(at)
                entries = pointing.read(self.scenes / f"{self.scene}.cast")["entries"]
                mine = sorted((e["span"], [r[0] for r in e["rows"]], e["state"]) for e in entries if e["job"] == "alpha")
                rows = [[f for f in (35, 45, 55) if low <= f < high] for low, high in ((30, at), (at, 60))]
                self.assertEqual(mine, [([30, at], rows[0], "pending"), ([at, 60], rows[1], "pending")])
                theirs = sorted((e["span"], e["state"]) for e in entries if e["job"] == "beta")
                self.assertEqual(theirs, [([30, at], "pending"), ([at, 60], "pending")])     # "not here": both
                self.assertEqual(self.asked(), [])

    def cut_shot_one(self, at):
        version = self.look()["version"]
        cut = self.send({"version": version, "answers": {"1": {"changes_at": at, "saw": "x"}}})
        self.assertEqual(cut.status_code, 200, cut.get_json())


class NothingStartsFromABoxNobodyDrewTest(Cutting):
    def pages_drawn(self, cuts=(0, 30, 60)):
        drawn = []
        real = point_check.page

        def page(rows, *rest):
            drawn.extend((row["shot"], name, t["frame"]) for row in rows for t in row["frames"] for name in t["boxes"])
            return real(rows, *rest)

        with mock.patch.object(point_check_api.point_check, "page", side_effect=page):
            found = self.check(cuts)
        return found, set(drawn)

    def test_every_box_answered_after_a_cut_is_drawn(self):
        version = self.look()["version"]
        self.send({"version": version, "answers": {"1": {"changes_at": 45, "saw": "x"}}})
        cuts = (0, 30, 45, 60)
        answers = {str(n): {"P1": seen(LEFT_100, 1, 3), "P2": seen(RIGHT_100, 2)} for n in range(3)}
        with self.cuts_found():
            version = self.client.get(self.url, headers=HOST).get_json()["version"]
        self.send({"version": version, "answers": answers}, cuts)
        _, drawn = self.pages_drawn(cuts)
        entries = pointing.read(self.scenes / f"{self.scene}.cast")["entries"]
        stored = {(cuts.index(e["span"][0]), "P1" if e["job"] == "alpha" else "P2", r[0])
                  for e in entries for r in e["rows"]}
        self.assertEqual(len(stored), 9)
        self.assertLessEqual(stored, drawn)

    def off_the_picture(self):
        self.answered()
        folder = self.scenes / f"{self.scene}.cast"
        record = pointing.read(folder)
        entry = next(e for e in record["entries"] if e["job"] == "alpha" and e["span"] == [30, 60])
        entry["rows"] = [[37, *entry["rows"][0][1:]]]
        pointing.save(folder, record)

    def test_a_row_of_another_frame_is_drawn_on_its_own(self):
        self.off_the_picture()
        found, drawn = self.pages_drawn()
        self.assertIn((2 - 1, "P1", 37), drawn)
        self.assertEqual(found["shots"]["1"]["members"]["P1"][0][0], "+37")

    def test_right_is_refused_for_a_box_no_page_could_draw(self):
        self.off_the_picture()
        real = point_pictures._read
        with mock.patch.object(question_api.point_pictures, "_read",
                               side_effect=lambda capture, frames: {
                                   f: i for f, i in real(capture, frames).items() if f != 37}):
            said = self.confirm()
        self.assertEqual(said.status_code, 400, said.get_json())
        self.assertNotIn("pending", [e["state"] for e in pointing.read(
            self.scenes / f"{self.scene}.cast")["entries"]])

    def test_confirming_a_question_keeps_the_frames_that_were_drawn(self):
        self.answered({"1": {"P1": {"seen": [[2, *LEFT_100, True]], "sure": False}, "P2": seen(RIGHT_100, 1)}})
        self.send({"version": self.look()["version"], "answers": {"1": {"changes_at": 40, "saw": "x"}}})
        with self.cuts_found():
            found = self.client.get(self.url, headers=HOST).get_json()
        asked = [q for q in found["questions"] if q["shot"] == 2]
        self.assertEqual([r[0] for r in asked[0]["also"]], [45])
        cuts = (0, 30, 40, 60)
        said = self.send({"version": found["version"], "by": "user", "run": False,
                          "confirm": [{"shot": 2, "member": "P1"}]}, cuts)
        self.assertEqual(said.status_code, 200, said.get_json())
        rows = [r[0] for e in pointing.read(self.scenes / f"{self.scene}.cast")["entries"]
                if e["job"] == "alpha" and e["by"] == "user" for r in e["rows"]]
        self.assertEqual(rows, [45])


class TakingACutBackTest(Cutting):
    def cut_at(self, shot, frame, cuts):
        with self.cuts_found():
            version = self.client.get(self.url, headers=HOST).get_json()["version"]
        said = self.send({"version": version, "run": False,
                          "answers": {shot: {"changes_at": frame, "saw": "x"}}}, cuts)
        self.assertEqual(said.status_code, 200, said.get_json())

    def entries(self, scene=None):
        return pointing.read(self.scenes / f"{scene or self.scene}.cast")["entries"]

    def drop(self, frame, by="user"):
        with self.cuts_found():
            return self.client.post(f"{self.url}/uncut", headers=HOST,
                                    json={"frame": frame, "by": by, "drop": True})

    def test_a_not_here_about_one_half_is_never_spread_over_the_whole_shot(self):
        self.cut_at("1", 45, (0, 30, 60))
        self.send({"version": self.look((0, 30, 45, 60))["version"], "by": "user", "run": False,
                   "answers": {"2": {"P1": seen(LEFT_100, 1), "P2": NOWHERE}}}, (0, 30, 45, 60))
        self.cut_at("2", 50, (0, 30, 45, 60))
        for frame in (45, 50):
            self.assertEqual(self.uncut(frame, "user").status_code, 409, frame)
        self.assertNotIn([30, 60], [e["span"] for e in self.entries()])

    def test_an_agents_question_is_not_removed_by_a_persons_uncut(self):
        self.answered({"1": {"P1": {"seen": [[2, *LEFT_100, True]], "sure": False}, "P2": seen(RIGHT_100, 1)}})
        self.cut_at("1", 45, (0, 30, 60))
        before = self.entries()
        for by in ("user", "agent"):
            self.assertEqual(self.uncut(45, by).status_code, 409, by)
        self.assertEqual(self.entries(), before)

    def test_with_nothing_beside_it_the_change_is_taken_back(self):
        self.answered(by="user")
        self.cut_at("1", 45, (0, 30, 60))
        folder = self.scenes / f"{self.scene}.cast"
        record = pointing.read(folder)
        pointing.save(folder, {**record, "entries": [e for e in record["entries"] if e["span"][0] < 30]})
        said = self.uncut(45)
        self.assertEqual((said.status_code, said.get_json()["dropped"]), (200, []), said.get_json())
        self.assertEqual(self.look()["total"], 2)

    def test_a_person_may_drop_what_is_beside_it_in_every_scene_of_the_video(self):
        self.cut(saw="another room")
        made = self.client.post("/api/scenes", headers=HOST, json={"name": "second", "by": "user", "members": [
            {"job": "alpha", "label": "A", "marks": [{"frame": 0, "box": LEFT}]},
            {"job": "beta", "label": "B", "marks": [{"frame": 0, "box": RIGHT}]}]}).get_json()
        first, self.url = self.url, f"/api/scenes/{made['id']}/point"
        with self.cuts_found():
            version = self.client.get(self.url, headers=HOST).get_json()["version"]
        self.send({"version": version, "by": "user", "run": False, "answers": {"1": {"P1": NOWHERE, "P2": NOWHERE}}},
                  (0, 10, 30, 60))
        self.url = first
        self.assertEqual(self.uncut(10).status_code, 409)
        self.assertEqual(self.drop(10, "agent").status_code, 403)
        self.assertEqual(len(self.entries(made["id"])), 2)
        said = self.drop(10).get_json()
        self.assertEqual([(d["scene"], d["member"], d["by"], d["frames"], d["was"]) for d in said["dropped"]],
                         [("second", "P1", "user", [10, 30], "not here"), ("second", "P2", "user", [10, 30], "not here")])
        self.assertEqual(self.entries(made["id"]), [])
        self.assertEqual(self.look()["total"], 2)


class NothingStartsWhenToldNotToTest(Checking):
    def test_run_false_with_every_shot_answered_starts_nothing(self):
        del self.ran[:]
        said = self.answered(by="user", run=False)
        self.assertEqual((said["started"], self.ran), ([], []))


class OneListPerVideoTest(Cutting):
    def test_a_job_added_later_for_the_same_video_has_the_change(self):
        self.cut(saw="another room")
        self.add_job("gamma")
        self.assertEqual(transitions.added(self.jobs / "gamma" / "preview.mp4"), [(10, "agent")])


class CameraSolvedBeforeTest(Cutting):
    def test_it_is_named_with_the_command_and_is_not_done(self):
        solved = {"shots": [{"start": 0}, {"start": 30}]}
        with mock.patch.object(camera_jobs.camera_service, "load_camera", return_value=solved), self.cuts_found():
            url = f"/api/scenes/{self.scene}"
            self.assertNotIn("staleCamera", self.client.get(url, headers=HOST).get_json())
        self.cut(saw="another room")
        with mock.patch.object(camera_jobs.camera_service, "load_camera", return_value=solved), self.cuts_found():
            view = self.client.get(url, headers=HOST).get_json()
        self.assertEqual(view["staleCamera"], {"job": "alpha", "frames": [10]})
        state = {"scene": "s", "job": "alpha", "failed": [], "holes": [], "staleCamera": view["staleCamera"],
                 "camera": {"status": "complete", "shots": []}, "cast": {"status": "ready", "open": 0},
                 "quality": {"verdict": "PASS", "person": 0, "mine": 0, "blocked": False, "job": {"state": "idle"}}}
        self.assertEqual([(item[2], item[3]) for item in rig_route_state.open_items(state)],
                         [("camera alpha", "rig_camera_solve")])


class WhoCheckedTest(Checking):
    def record(self):
        return pointing.read(self.scenes / f"{self.scene}.cast")

    def test_a_verdict_on_pages_never_fetched_is_said(self):
        self.answered()
        said = self.confirm().get_json()
        self.assertEqual(said["unseen"], [0, 1])
        check = next(e["check"] for e in self.record()["entries"] if "check" in e)
        self.assertEqual((check["by"], check["fetched"], type(check["at"])), ("agent", False, float))

    def test_fetched_pages_are_recorded(self):
        self.answered()
        for page in self.check()["pages"]:
            self.client.get(page["picture"], headers=HOST)
        self.assertEqual(self.confirm().get_json()["unseen"], [])

    def test_an_agents_answer_stored_before_checks_existed_is_checked_first(self):
        self.answered()
        folder = self.scenes / f"{self.scene}.cast"
        record = pointing.read(folder)
        pointing.save(folder, {**record, "entries": [{**e, "state": "pending"} for e in record["entries"]]})
        self.assertEqual(sorted(pointing.unchecked(pointing.read(folder))), [0, 1])

    def test_an_unchecked_answer_closes_nothing_to_the_search(self):
        self.answered()
        self.assertEqual(pointing.closed_spans(self.scenes, "beta"), [])
        self.confirm()
        self.assertEqual(pointing.closed_spans(self.scenes, "beta"), [(0, 30), (30, 60)])

    def test_the_check_has_a_ceiling(self):
        self.answered()
        with mock.patch.object(pointing, "MOST_PER_CALL", 1):
            found = self.check(limit=1000)
        self.assertEqual((list(found["shots"]), found["open"]), (["0"], 2))


class RigsThatDoNotKnowTest(Cutting):
    """Members tracked before a change was added still have rigs without it."""

    def write_rig(self, folder, media, marks, *unused, ready=None, absent=None):
        cuts = sorted({30} | {frame for frame, _by in transitions.added(folder / "preview.mp4")})
        (folder / "rig.json").write_text(json.dumps({"method": "m", "cuts": cuts, "frames": []}))
        (folder / "skeleton.moho").write_bytes(b"x")

    def scene_view(self):
        with self.cuts_found():
            return self.client.get(f"/api/scenes/{self.scene}", headers=HOST).get_json()

    def tracked(self):
        self.answered(by="user")
        self.assertNotIn("stale", self.scene_view())
        del self.ran[:]

    def test_the_scene_names_them_with_the_command_and_is_not_done(self):
        self.tracked()
        with mock.patch.object(point_api, "run_pointed"):     # the change lands and nothing is tracked
            said = self.cut(saw="another room").get_json()
        self.assertEqual([(m["member"], m["job"], m["frames"]) for m in said["stale"]],
                         [("P1", "alpha", [10]), ("P2", "beta", [10])])
        view = self.scene_view()
        self.assertEqual(view["stale"], said["stale"])
        state = {"scene": "s", "job": "j", "failed": [], "holes": [], "stale": view["stale"],
                 "camera": {"status": "complete", "shots": []}, "cast": {"status": "ready", "open": 0},
                 "quality": {"verdict": "PASS", "person": 0, "mine": 0, "blocked": False, "job": {"state": "idle"}}}
        self.assertEqual([item[2] for item in rig_route_state.open_items(state)], ["track alpha", "track beta"])

    def test_the_next_run_of_the_pointing_tracks_them_again_though_no_mark_changed(self):
        self.tracked()
        transitions.add_change(self.jobs / "alpha" / "preview.mp4", 10, "agent", "x")   # as another scene would
        said = self.send({"version": self.look()["version"], "answers": {}, "by": "user", "run": True})
        self.assertEqual(said.get_json()["started"], ["P1", "P2"], said.get_json())
        self.assertNotIn("stale", self.scene_view())

    def test_taking_it_back_after_they_were_tracked_leaves_them_stale_the_other_way(self):
        self.tracked()
        self.cut(saw="another room")
        self.send({"version": self.look()["version"], "answers": {}, "by": "user", "run": True})
        self.assertEqual(self.uncut(10, "user").status_code, 409)       # answered beside it
        with self.cuts_found():
            said = self.client.post(f"{self.url}/uncut", headers=HOST,
                                    json={"frame": 10, "by": "user", "drop": True}).get_json()
        self.assertEqual(said["stale"][0]["frames"], [10])
        self.assertEqual(self.look()["total"], 2)          # the old rig's cuts do not bring it back


class PicturesPerShotTest(unittest.TestCase):
    def test_no_longer_than_the_step_between_two_frames(self):
        frames = point_pictures.shot_frames(0, 838, 24)
        self.assertEqual(len(frames), 9)
        ends = [0, *frames, 838]
        self.assertLessEqual(max(b - a for a, b in zip(ends, ends[1:])), point_pictures.SHOT_SECONDS * 24)

    def test_a_very_long_shot_stops_at_the_cap_and_says_how_far_apart(self):
        self.assertEqual(len(point_pictures.shot_frames(0, 3000, 24)), point_pictures.MOST_SHOWN)
        page = pointing.pages([0, 3000], 24)[0]
        self.assertEqual(len(page["pictures"]), 4)
        self.assertGreater(page["apart"], point_pictures.SHOT_SECONDS)


class LabelsTest(unittest.TestCase):
    def test_labels_of_boxes_on_one_spot_do_not_cover_each_other(self):
        placed = []
        for _ in range(6):
            placed.append(point_check.label_at((50, 50, 150, 150), (30, 14), (360, 270), placed))
        for n, first in enumerate(placed):
            self.assertFalse(any(point_check._shared(first, other) for other in placed[n + 1:]))

    def test_the_page_says_what_whole_means(self):
        self.assertIn("whole: false for a part", point_check.HOW)
        for text in (point_check.HOW, " ".join(point_pictures.TASK.split())):
            self.assertIn("nobody is tracked from", text)


class OneBodyTest(unittest.TestCase):
    MEDIA = {"width": 100, "height": 100}

    def record(self):
        members = [({"id": name}, {"id": job, "media": self.MEDIA, "subjectAnchors": []})
                   for name, job in (("P1", "a"), ("P2", "b"))]
        return {"entries": [], "cuts": [0, 100], "next": 1}, members

    def put(self, record, job, frame):
        pointing._put(record, job, (0, 100), "agent", [[frame, 10, 10, 40, 90, True]], True, False, "pending")

    def test_boxes_of_different_frames_are_not_one_body(self):
        record, members = self.record()
        self.put(record, "a", 10)
        self.put(record, "b", 60)
        pointing._one_body_answered(record, 0, members)
        self.assertEqual([e["state"] for e in record["entries"]], ["pending", "pending"])

    def test_a_question_from_the_follow_carries_the_frames_where_both_were(self):
        record, members = self.record()
        self.put(record, "a", 10)
        self.put(record, "b", 60)
        track = {f: [10, 10, 40, 90] for f in range(20, 50)}
        pointing.followed_one_body(record, members, {"a": track, "b": track}, self.MEDIA)
        asked = [e for e in record["entries"] if e["state"] == "open" and e.get("with")]
        self.assertTrue(asked)
        self.assertTrue(all(row[0] in track for e in asked for row in e["met"]))


class PageMarksTest(Checking):
    def shots(self, *bodies):
        with mock.patch.object(point_check_api, "found_bodies",
                               lambda _video, frames: {frame: list(bodies) for frame in frames}):
            return self.check()["shots"]

    def test_two_detections_of_one_body_are_one_white_box(self):
        self.answered()
        near = [v + 2 for v in THIRD_BOX]
        self.assertEqual(len(self.shots(LEFT_BOX, RIGHT_BOX, THIRD_BOX, near)["0"]["unnamed"]), 3)

    def test_a_white_box_over_a_partial_box_says_whose_it_may_be(self):
        part = [6.25, 10, 25, 30]           # the top of the left body
        self.answered(self.both({"P1": seen(part, 1, 2, 3), "P2": seen(RIGHT_100, 1, 2, 3)}))
        head = [20, 20, 80, 60]
        unnamed = self.shots(head, LEFT_BOX, RIGHT_BOX)["0"]["unnamed"]
        self.assertEqual({item.get("same") for item in unnamed.values()}, {"P1"})

    def test_the_boxes_of_the_shot_before_given_again_are_said_on_the_page(self):
        self.answered()
        shots = self.shots()
        self.assertEqual((shots["0"]["copied"], shots["1"]["copied"]), (1, 0))

    def test_other_boxes_are_no_copy(self):
        moved = {"P1": seen([8, 10, 27, 90], 1, 2, 3), "P2": seen(RIGHT_100, 1, 2, 3)}
        self.answered(self.both(shot1=moved))
        self.assertNotIn("copied", self.shots()["1"])


class WarningsTest(unittest.TestCase):
    def test_each_box_takes_one_body_and_small_ones_are_not_asked_about(self):
        found = [LEFT_BOX, RIGHT_BOX, [100, 100, 110, 120]]
        self.assertEqual(point_check.warnings({"P1": LEFT_BOX}, found, 200), ([], [RIGHT_BOX]))
        self.assertEqual(point_check.warnings({"P1": THIRD_BOX}, found[:1], 200), (["P1"], [LEFT_BOX]))
        self.assertEqual(point_check.warnings({"P1": THIRD_BOX}, [], 200), ([], []))


class CommandTest(Checking):
    run_cli = test_point_route.ToolTest.run_cli

    def test_point_check_writes_the_pages_and_what_to_fill_in(self):
        found = {"status": "ready", "version": "v", "how": "H", "open": 1, "detector": True,
                 "shots": {"0": {"code": "c", "noBody": ["P1 frame 2"], "members": {"P1": [[1, 2, 3, 4, 5, True]], "P2": "not here"},
                                  "unnamed": {"?1": {"frame": 3, "box": [1, 2, 3, 4], "same": "P1"}}}},
                 "pages": [{"picture": "/p/check_000.jpg", "size": [10, 10], "tokens": 9, "shots": [0]}]}
        folder = self.root / "check"
        _, shown, said = self.run_cli(["point-check", "s", "--out", str(folder)], [found, b"p"], code=3)
        self.assertIn(f"NEXT: rigctl.py point-checked s {folder}/checked.json", said)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["boxes.json", "check.txt", "check_000.jpg", "checked.json"])
        self.assertIn("shot 0: P2 not here | no body? P1 frame 2 | ?1 frame 3 [1, 2, 3, 4] (mostly P1's box)\n", shown)
        self.assertEqual(json.loads((folder / "checked.json").read_text()),
                         {"version": "v", "checked": {"0": {"code": "c"}}})

    def test_point_uncut_sends_who_takes_it_back(self):
        calls, _, said = self.run_cli(["point-uncut", "s", "10"], [{"removed": 10, "stale": []}], code=3)
        self.assertEqual(calls, [("POST", "/api/scenes/s/point/uncut", {"frame": 10, "by": "agent"})])
        self.assertIn("NEXT: rigctl.py point s", said)

    def test_only_the_flag_drops_answers(self):
        calls, _, _ = self.run_cli(["point-uncut", "s", "10", "--person", "--drop-answers"],
                                   [{"removed": 10, "stale": []}], code=3)
        self.assertEqual(calls[0][2], {"frame": 10, "by": "user", "drop": True})

    def test_an_answer_that_waits_for_a_check_names_the_next_command(self):
        folder = self.root / "check"
        folder.mkdir()
        (folder / "answers.json").write_text("{}")
        posted = {"recorded": 1, "open": 0, "started": [], "failed": [], "toCheck": [0]}
        _, _, said = self.run_cli(["point-answer", "s", str(folder / "answers.json"), "--version", "v"],
                                  [posted], code=3)
        self.assertIn("NEXT: rigctl.py point-check s", said)


class ToolTest(unittest.TestCase):
    def test_the_commands_wait_like_the_other_point_commands(self):
        parser = rigctl.parser()
        args = parser.parse_args(["point-checked", "s", "c.json", "--person", "--run"])
        self.assertEqual((args.person, args.run_now), (True, True))
        self.assertTrue(parser.parse_args(["point-check", "s", "--no-wait"]).no_wait)

    def test_the_check_is_read_and_answered_through_the_tools(self):
        from tools import rig_mcp_server, rig_mcp_posing

        found = {"status": "ready", "version": "v", "how": "H", "open": 1, "detector": True,
                 "shots": {"0": {"code": "c"}}, "pages": [{"picture": "/p/c.jpg", "tokens": 9, "shots": [0]}]}
        with mock.patch.object(rig_mcp_server, "call", side_effect=[found, b"p"]):
            content = rig_mcp_posing.rig_point_check("s")
        self.assertEqual([part["type"] for part in content], ["text", "image"])
        with mock.patch.object(rig_mcp_server, "call", return_value={"started": ["P1"]}) as call:
            content = rig_mcp_posing.rig_point_checked("s", "v", {"0": {"code": "c", "right": True}})
        self.assertEqual(json.loads(content[0]["text"])["state"], "running")
        self.assertEqual(json.loads(call.call_args.args[2]),
                         {"version": "v", "checked": {"0": {"code": "c", "right": True}}, "by": "agent"})


if __name__ == "__main__":
    unittest.main()


class APersonsWaitingPointedAnswerTest(Checking):
    """pending.py's rule: it blocks exactly where it is listed, and only a person's later word ends it."""

    def waiting(self):
        self.answered({"1": {"P1": seen(LEFT_100, 1, 2, 3), "P2": NOWHERE}}, by="user", run=False)
        job = job_records.find_job("alpha")
        with self.cuts_found():
            listed = self.client.get(f"/api/scenes/{self.scene}", headers=HOST).get_json()["waitingAnswers"]
        self.assertEqual([(w["member"], w["frames"]) for w in listed], [("P1", [30, 60]), ("P2", [30, 60])])
        return job

    def spans(self, job, **said):
        return pending.spans(webapp.SCENES, webapp.JOBS, job, **said)

    def test_the_route_names_the_persons_command_and_that_command_finishes_them(self):
        self.waiting()

        def call(path, method="GET", body=None, headers=None, raw=False):
            with self.cuts_found():
                return self.client.open(path, method=method, data=body,
                                        headers={**HOST, **(headers or {})}).get_json()

        state = rig_route_state.overview(call, self.scene)
        command = f"point-answer {self.scene} --run --person"
        self.assertIn(f"rigctl.py {command}", "\n".join(rig_route_state.persons_lines(state)))
        without = {**state, "waitingAnswers": []}
        self.assertEqual(rig_route_state.persons_count(state) - rig_route_state.persons_count(without), 2)
        args = argparse.Namespace(scene=self.scene, answers=None, version=None, run_now=True, person=True,
                                  wait=5, no_wait=False)
        with mock.patch.object(rigctl_server, "call", call), contextlib.redirect_stdout(io.StringIO()):
            rigctl_scene.cmd_point_answer(args)
        self.assertNotIn("waitingAnswers", call(f"/api/scenes/{self.scene}"))

    def test_it_blocks_its_shot_except_for_a_run_that_stores_it(self):
        job = self.waiting()
        self.assertEqual(self.spans(job), [(30, 60)])
        entry = next(e for e in pointing.read(self.scenes / f"{self.scene}.cast")["entries"] if e["job"] == "alpha")
        written = pointing._written(entry, job["media"])
        self.assertEqual(self.spans(job, said=written), [])
        self.assertEqual(self.spans(job, said=written[:1]), [(30, 60)])
        self.assertEqual([m["frame"] for m in pending.marks(webapp.SCENES, webapp.JOBS, job)], [35, 45, 55])

    def test_a_persons_later_word_of_that_shot_ends_it_and_no_other(self):
        job = self.waiting()
        pending.settle(webapp.SCENES, webapp.JOBS, job, [(0, 30)])
        self.assertEqual(self.spans(job), [(30, 60)])
        pending.settle(webapp.SCENES, webapp.JOBS, job, [(30, 60)])
        self.assertEqual(self.spans(job), [])
        states = {e["job"]: e["state"] for e in pointing.read(self.scenes / f"{self.scene}.cast")["entries"]}
        self.assertEqual(states, {"alpha": "ended", "beta": "pending"})


class DamagedShotChangesTest(Cutting):
    def test_it_is_neither_read_as_empty_nor_written_over(self):
        self.cut(saw="x")
        video = self.jobs / "alpha" / "preview.mp4"
        path = transitions._place(video)
        path.write_text("{")
        for work in (lambda: transitions.added(video), lambda: transitions.add_change(video, 20, "user")):
            self.assertRaises(reading.Damaged, work)
        self.assertEqual(path.read_text(), "{")


class UnreadableStopsBeforeAnythingChangesTest(Cutting):
    def beside(self):
        self.cut(saw="x")
        self.answered({"1": {"P1": seen(LEFT_100, 1), "P2": NOWHERE}}, by="user", run=False)
        return self.scenes / f"{self.scene}.cast"

    def drop(self):
        with self.cuts_found():
            return self.client.post(f"{self.url}/uncut", headers=HOST,
                                    json={"frame": 10, "by": "user", "drop": True})

    def test_a_drop_reads_every_not_here_first(self):
        folder = self.beside()
        (folder / "not-here.json").write_text("{")
        before = (folder / "point.json").read_text()
        self.assertGreaterEqual(self.drop().status_code, 500)
        self.assertEqual((folder / "point.json").read_text(), before)

    def test_a_drop_says_which_marks_stay_and_how_to_remove_them(self):
        self.cut(saw="x")
        self.answered({"1": {"P1": seen(LEFT_100, 1), "P2": NOWHERE}}, by="user", run=True)
        said = self.drop().get_json()
        self.assertEqual(said["anchorsLeft"][0]["job"], "alpha", said)
        self.assertIn("rigctl.py track alpha --remove", said["say"])

    def test_a_drop_names_only_the_marks_its_answers_wrote_and_that_still_stand(self):
        self.cut(saw="x")
        self.answered({"1": {"P1": seen(LEFT_100, 1), "P2": NOWHERE}}, by="user", run=True)
        alpha, beta = job_records.find_job("alpha"), job_records.find_job("beta")
        wrote = [a["frame"] for a in alpha["subjectAnchors"] if 10 <= a["frame"] < 30]
        self.assertTrue(wrote)
        self.assertTrue([a for a in beta["subjectAnchors"] if a["frame"] < 30])    # not from a dropped answer
        own = {"frame": 3, "points": [[40.0, 40.0]], "box": [30, 30, 50, 50]}
        alpha["subjectAnchors"] = [*alpha["subjectAnchors"], own]
        said = self.drop().get_json()
        self.assertEqual(said["anchorsLeft"], [{"job": "alpha", "frames": wrote}], said)
        self.assertNotIn("--remove 3 ", said["say"])
        self.assertNotIn("beta", said["say"])

    def test_a_mark_a_person_changed_after_the_answer_is_theirs(self):
        self.cut(saw="x")
        self.answered({"1": {"P1": seen(LEFT_100, 1), "P2": NOWHERE}}, by="user", run=True)
        alpha = job_records.find_job("alpha")
        alpha["subjectAnchors"] = [{**a, "box": [1, 2, 33, 44]} if 10 <= a["frame"] < 30 else a
                                   for a in alpha["subjectAnchors"]]
        said = self.drop().get_json()
        self.assertEqual((said.get("anchorsLeft"), said.get("say")), (None, None), said)

    def test_settling_writes_nothing_when_an_answer_file_cannot_be_read(self):
        folder = self.beside()
        history = [{"job": "alpha", "by": "user", "kind": "pick", "start": 10, "end": 30, "frame": 12}]
        cast_history.write(folder, history)
        job = job_records.find_job("alpha")
        (folder / "point.json").write_text("{")
        with self.assertRaises(reading.Unreadable):
            pending.settle(webapp.SCENES, webapp.JOBS, job, [(10, 30)])
        self.assertEqual(cast_history.read(folder), history)

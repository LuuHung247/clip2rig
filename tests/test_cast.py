import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_files, motion_docs, check_runs,
    cast_scanning, job_runs, run_planning, track_api, answer_api, point_check_api,
)
from clip2rig.job_cache import AGENT, PERSON, JobCache
from clip2rig.pipeline import export_rig
from clip2rig.tracking import cast, cast_match, cast_scan, claims, ownership, pointing, reid, ownership_turns, ownership_rules
from clip2rig.tracking.main_choice import NobodyLeft
from tests.test_ownership import BONES, body
from clip2rig.web.run_files import warm_motion
from tools import rigctl, rigctl_server

HOST = {"Host": "127.0.0.1"}
SCENE = "b" * 32
RED, BLUE, GREEN = (30, 30, 200), (200, 80, 20), (30, 180, 30)
LEFT, RIGHT = [20, 20, 80, 180], [200, 20, 260, 180]
MEDIA = {"width": 320, "height": 200, "fps": 10., "frameCount": 60}


def anchor(frame, box, auto=False):
    point = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
    return {"frame": frame, "points": [point], "box": box, **({"auto": True} if auto else {})}


def fake_scan(colours_of, cuts=(0, 30, 60)):
    """A scan whose tracklets are given as {shot: [(box, colour)]}."""
    tracklets, who, hists = [], [], []
    for shot, people in colours_of.items():
        start, end = cuts[shot], cuts[shot + 1]
        for box, colour in people:
            frames = list(range(start, end, 3))
            image = np.full((200, 320, 3), colour, np.uint8)
            who.append(len(tracklets))
            hists.append(cast_scan.histogram(image, np.array(box, float), np.ones(image.shape[:2], bool)))
            tracklets.append({"shot": shot, "frames": frames, "boxes": [box] * len(frames), "show": [start, box]})
    return {"stride": 3, "tracklets": tracklets, "who": np.array(who), "hist": np.array(hists), "reid": None}


def fake_shots(source):
    """cast_scan.scan answering from the scan source() holds, shot by shot."""
    def scan(video, shots, *args, **kwargs):
        full = source()
        for start, end, choose in shots:
            mine = [i for i, t in enumerate(full["tracklets"]) if start <= t["frames"][0] < end]
            yield {"tracklets": [{k: v for k, v in full["tracklets"][i].items() if k != "shot"} for i in mine],
                   "who": np.arange(len(mine)), "hist": full["hist"][mine].reshape(-1, 128), "reid": None}
    return scan


class Base(unittest.TestCase):
    """Two members in a scene; shot 0 is anchored for both, shot 1 for neither."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        self.memory = {}
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            self.add_job(name, [anchor(0, box)])
        self.scenes.mkdir()
        (self.scenes / f"{SCENE}.json").write_text(json.dumps({"id": SCENE, "name": "n", "members": [
            {"id": "P1", "job": "alpha", "label": "A"}, {"id": "P2", "job": "beta", "label": "B"}]}))
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(LEFT, BLUE), (RIGHT, RED)]})

    def add_job(self, name, anchors, cuts=(0, 30, 60)):
        folder = self.jobs / name
        folder.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(folder / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 200))
        for _ in range(60):
            writer.write(np.full((200, 320, 3), 90, np.uint8))
        writer.release()
        self.write_cuts(name, cuts)
        self.memory[name] = {"id": name, "name": name, "status": "complete", "media": MEDIA,
                             "method": "RTMPose-m", "subjectAnchors": anchors}

    def write_cuts(self, name, cuts):
        (self.jobs / name / "rig.json").write_text(json.dumps({"cuts": list(cuts[1:-1])}))

    def cast(self):
        return cast.Cast(self.scenes, self.jobs, SCENE, self.memory.get)


class Lost(Base):
    """Both members anchored in both shots, with rigs that say on which frames
    each still has somebody."""

    def rigs(self, alpha, beta, **matches):
        """alpha, beta: {shot: (box the run followed, frames it has nobody, anchor mark)}"""
        for name, shots in (("alpha", alpha), ("beta", beta)):
            folder = self.jobs / name
            cache = JobCache(folder / "preview.mp4")
            cache.save_cuts((0, 30, 60))
            boxes, anchors, gone = {}, [], set()
            for shot, (box, lost, mark) in shots.items():
                start = 30 * shot
                boxes.update({t: box for t in range(start, start + 30)})
                gone.update(lost)
                anchors.append({**anchor(start, box), **mark})
            cache.save_track({a["frame"]: a["points"][0] for a in anchors}, boxes)
            frames = []
            for t in range(60):
                joints = {n: {**j, "status": "missing" if t in gone or t not in boxes else j["status"]}
                          for n, j in body(sum(boxes.get(t, LEFT)[::2]) / 2, 100).items()}
                frames.append({"frame": t, "joints": joints})
            (folder / "rig.json").write_text(json.dumps({"cuts": [30], "frames": frames, "width": 320,
                                                         "height": 200, "fps": 10., "bones": BONES}))
            self.memory[name]["subjectAnchors"] = anchors
            (folder / "meta.json").write_text(json.dumps({"subjectAnchors": anchors}))

    def asked(self, scan=None):
        return [(q["member"], q["shot"]) for q in self.cast().rank(scan or self.scan)]


AUTO, BY_AGENT, PERSONS = {"auto": True}, {"confirmed": "agent"}, {}
MIDDLE = [110, 20, 170, 180]


class AutoTieTest(Lost):
    def tie(self, mine, theirs, mark=AUTO):
        held = lambda match: {**mark, **({} if match is None else {"match": match})}     # noqa: E731
        self.rigs({0: (LEFT, [], PERSONS), 1: (RIGHT, [], held(mine))},
                  {0: (RIGHT, [], PERSONS), 1: (RIGHT, [], held(theirs))})
        return [q["member"] for q in self.cast().open_shots() if q["shot"] == 1 and "gone" not in q]

    def test_two_automatic_anchors_on_one_body_leave_neither_unless_one_is_plainly_better(self):
        for mine, theirs, open_ in ((.26, .28, ["P1", "P2"]), (.34, .34, ["P1", "P2"]),
                                    (None, .2, ["P1", "P2"]), (.2, .34, ["P2"]), (.34, .2, ["P1"])):
            with self.subTest(mine=mine, theirs=theirs):
                self.assertEqual(self.tie(mine, theirs), open_)

    def test_a_tie_is_asked_though_the_scene_shows_the_body_on_somebody(self):
        self.tie(.34, .34)
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(RIGHT, BLUE)]})
        # as the scene does by appearance: the body stays on the first of the two
        with mock.patch.object(ownership_rules, "decisions", return_value=([[], [(30, 60)]], [], True)), \
                mock.patch.object(ownership, "cached_removed", return_value=None), \
                mock.patch.dict(ownership._unstored, clear=True):
            self.assertEqual(self.asked(), [("P1", 1), ("P2", 1)])
            self.assertEqual(self.cast().settled(self.scan), set())


class LostMemberTest(Lost):
    def lost(self, mark, frames, beta=RIGHT):
        self.rigs({0: (LEFT, [], PERSONS), 1: (LEFT, frames, mark)},
                  {0: (RIGHT, [], PERSONS), 1: (beta, [], PERSONS)})
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(MIDDLE, RED), (RIGHT, BLUE)]})

    def test_a_member_lost_while_somebody_is_nobodys_is_asked(self):
        for mark in (AUTO, BY_AGENT):
            with self.subTest(mark=mark):
                self.lost(mark, range(40, 60))
                found = self.cast().rank(self.scan)
                self.assertEqual([(q["member"], q["shot"]) for q in found], [("P1", 1)])
                self.assertEqual([c["box"] for c in found[0]["candidates"]], [MIDDLE])
                self.assertIn(found[0]["candidates"][0]["frame"], range(40, 60))
                self.assertEqual(self.cast().pick(found[0]["id"], 0)["job"], "alpha")

    def test_a_question_about_a_part_of_a_shot_says_what_not_here_covers(self):
        self.lost(AUTO, range(40, 60))
        scan = self.scan
        with mock.patch.multiple(webapp, JOBS=self.jobs, SCENES=self.scenes), mock.patch.multiple(job_records, jobs=self.memory), mock.patch.multiple(job_line, cast_scans={}), \
                mock.patch.object(cast.Cast, "missing", return_value=[]), \
                mock.patch.object(cast.Cast, "stored_scan", return_value=scan):
            url = f"/api/scenes/{SCENE}/cast"
            [question] = webapp.app.test_client().get(url, headers=HOST).get_json()["questions"]
        self.assertIn("41–60", question["note"])
        self.assertIn("31–60", question["note"])

    def test_a_guess_does_not_hide_the_question_that_would_correct_it(self):
        # one person in the shot, on whom alpha has only the app's own anchor; it is beta
        # held by an agent's mark: nothing for an agent to pick, but still listed for a person
        for mark, asked in ((AUTO, [("P2", 1)]), (BY_AGENT, [("P2", 1)]), (PERSONS, [])):
            with self.subTest(mark=mark):
                self.rigs({0: (LEFT, [], PERSONS), 1: (RIGHT, [], mark)}, {0: (RIGHT, [], PERSONS)})
                self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(RIGHT, BLUE)]})
                self.assertEqual(self.asked(), asked)

    def test_a_member_without_a_rig_leaves_the_others_known(self):
        self.lost(AUTO, range(40, 60))
        (self.jobs / "beta" / "rig.json").unlink()
        shown = self.cast().shown
        self.assertIsNone(shown["P2"])
        self.assertEqual(len(shown["P1"]), 40)

    def test_a_rig_that_says_nothing_leaves_only_its_member_unknown(self):
        self.lost(AUTO, range(40, 60))
        self.write_cuts("beta", (0, 30, 60))        # no "frames"
        shown = self.cast().shown
        self.assertIsNone(shown["P2"])
        self.assertEqual(len(shown["P1"]), 40)

    def test_a_shot_where_the_scan_saw_nobody_keeps_its_notice(self):
        self.rigs({0: (LEFT, [], PERSONS)}, {0: (RIGHT, [], PERSONS)})
        scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)]})
        deck = self.cast()
        self.assertEqual(deck.settled(scan), set())
        self.assertEqual([n["member"] for n in cast.notices(deck.open_shots(), deck.rank(scan))], ["P1", "P2"])

    def test_an_anchor_said_not_to_be_the_member_ties_nobody(self):
        self.rigs({0: (LEFT, [], PERSONS), 1: (RIGHT, [], AUTO)}, {0: (RIGHT, [], PERSONS), 1: (RIGHT, [], AUTO)})
        self.assertEqual(sorted(self.cast().twice), ["P1", "P2"])
        folder = self.scenes / f"{SCENE}.cast"
        folder.mkdir(exist_ok=True)
        (folder / "not-here.json").write_text(json.dumps({"alpha": [[30, 60]]}))
        deck = self.cast()
        self.assertEqual(deck.twice, {})
        self.assertEqual([t for t in deck.shown["P1"] if t >= 30], [])

    def test_a_shot_a_person_marked_is_no_tie_of_guesses(self):
        """Their mark on another body, which no track has followed, says the guess is not the member."""
        self.rigs({0: (LEFT, [], PERSONS), 1: (RIGHT, [], AUTO)}, {0: (RIGHT, [], PERSONS), 1: (RIGHT, [], AUTO)})
        self.assertEqual(sorted(self.cast().twice), ["P1", "P2"])
        self.memory["alpha"]["subjectAnchors"].append(anchor(45, LEFT))
        self.assertEqual(self.cast().twice, {})

    def picked(self, together=False):
        """An agent picks for the missing skeleton, and the run still finds no joints there."""
        self.lost(AUTO, range(40, 60))
        scan = self.scan

        def rerun(job, anchors, by, authored=False):
            stored = {a["frame"]: a for a in self.memory[job["id"]]["subjectAnchors"]}
            self.memory[job["id"]]["subjectAnchors"] = [stored.get(a["frame"]) or {**a, "confirmed": "agent"}
                                                        for a in anchors]
            return {}, 202

        for patcher in (mock.patch.multiple(webapp, JOBS=self.jobs, SCENES=self.scenes), mock.patch.multiple(job_records, jobs=self.memory), mock.patch.multiple(job_line, cast_scans={}),
                        mock.patch.object(cast.Cast, "missing", return_value=[]),
                        mock.patch.object(cast.Cast, "stored_scan", return_value=scan),
                        mock.patch.object(answer_api, "rerun_member", rerun)):
            patcher.start()
            self.addCleanup(patcher.stop)
        client, url = webapp.app.test_client(), f"/api/scenes/{SCENE}/cast"
        [question] = client.get(url, headers=HOST).get_json()["questions"]
        answer = {"id": question["id"], "answer": question["candidates"][0]["n"]}
        body = {"answers": [answer], "by": "agent"} if together else {**answer, "by": "agent"}
        self.assertEqual(client.post(url, headers=HOST, json=body).status_code, 202)
        return lambda: client.get(url + "?for=agent", headers=HOST).get_json()

    def test_a_range_picked_for_is_not_asked_again(self):
        for together in (False, True):
            with self.subTest(together=together):
                self.setUp()
                found = self.picked(together)()
                self.assertEqual(found["questions"], [])
                [still] = found["stillMissing"]
                self.assertEqual((still["member"], still["gone"]), ("P1", [[40, 60]]))
                mock.patch.stopall()

    def test_a_pick_taken_back_is_asked_again(self):
        ask = self.picked()
        self.memory["alpha"]["subjectAnchors"] = [a for a in self.memory["alpha"]["subjectAnchors"]
                                                  if a.get("confirmed") != "agent"]
        found = ask()
        self.assertEqual([q["member"] for q in found["questions"]], ["P1"])
        self.assertNotIn("stillMissing", found)

    def test_a_person_anchor_stays_an_answer(self):
        self.lost(PERSONS, range(40, 60))
        self.assertEqual(self.asked(), [])

    def test_a_moment_without_a_skeleton_is_not_asked(self):
        self.lost(AUTO, range(40, 45))
        self.assertEqual(self.asked(), [])

    def test_no_question_when_everybody_seen_is_somebody(self):
        self.lost(AUTO, range(30, 60))
        self.scan = fake_scan({0: [(LEFT, RED)], 1: [(RIGHT, BLUE)]})
        self.assertEqual(self.asked(), [])
        deck = self.cast()
        self.assertEqual(deck.settled(self.scan), {("alpha", 30)})

    def test_an_unmarked_shot_where_everybody_is_somebody_is_not_asked(self):
        self.rigs({0: (LEFT, [], PERSONS)}, {0: (RIGHT, [], PERSONS), 1: (RIGHT, [], PERSONS)})
        self.scan = fake_scan({0: [(LEFT, RED)], 1: [(RIGHT, BLUE)]})
        self.assertEqual(self.asked(), [])

    def test_not_here_closes_it(self):
        self.lost(AUTO, range(40, 60))
        self.cast().not_here(self.cast().rank(self.scan)[0]["id"])
        self.assertEqual(self.asked(), [])


class QuestionTest(Base):
    def test_no_question_when_every_member_is_anchored_in_every_shot(self):
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            self.memory[name]["subjectAnchors"] = [anchor(0, box), anchor(40, box, auto=True)]
        self.assertEqual(self.cast().open_shots(), [])

    def test_a_shot_without_an_anchor_is_asked_for_each_member(self):
        self.assertEqual([(q["member"], q["shot"]) for q in self.cast().open_shots()], [("P1", 1), ("P2", 1)])

    def test_a_shot_too_short_for_the_automatic_search_is_not_asked(self):
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 30, 57, 60))
        self.assertEqual({q["shot"] for q in self.cast().open_shots()}, {1})

    def test_the_shots_are_those_of_the_stored_result_not_of_a_stale_cache(self):
        JobCache(self.jobs / "alpha" / "preview.mp4").save_cuts((0, 60))
        self.assertEqual(self.cast().cuts(), [0, 30, 60])

    def test_ranking_puts_the_look_alike_first_and_hides_nobody(self):
        found = self.cast().rank(self.scan)
        first = {q["member"]: q["candidates"][0]["box"] for q in found}
        self.assertEqual(first, {"P1": RIGHT, "P2": LEFT})
        self.assertEqual([len(q["candidates"]) for q in found], [2, 2])

    def test_two_members_may_want_the_same_person_and_the_second_pick_is_refused(self):
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, RED)], 1: [(LEFT, RED)]})
        first, second = self.cast().rank(self.scan)
        self.assertEqual(first["candidates"][0]["box"], second["candidates"][0]["box"])
        added = self.cast().pick(first["id"], 0)
        self.assertEqual(added["job"], "alpha")
        self.memory["alpha"]["subjectAnchors"].append(added["anchor"])
        again = self.cast()
        with self.assertRaises(cast.Taken):       # the question as it was listed before
            again.pick(second["id"], 0)
        self.assertEqual([q for q in again.rank(self.scan) if q["member"] == "P2"], [])

    def test_not_here_is_remembered_across_a_new_shot_detection(self):
        question = self.cast().rank(self.scan)[0]
        self.cast().not_here(question["id"])
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 31, 60))
        self.assertEqual([q["member"] for q in self.cast().open_shots()], ["P2"])

    def test_a_member_without_an_anchor_crop_still_gets_the_candidates(self):
        self.memory["alpha"]["subjectAnchors"] = []
        found = [q for q in self.cast().rank(self.scan) if q["member"] == "P1"]
        # never followed: in shot 0 the person beta has by a person's anchor is not offered
        self.assertEqual([len(q["candidates"]) for q in found], [1, 2])
        self.assertFalse(found[0]["ranked"])


class NeverFollowedTest(Base):
    """A member without one tracked frame in a shot: only people nobody holds are offered."""

    def follow(self, name, box, frames):
        JobCache(self.jobs / name / "preview.mp4").save_track({0: [0, 0]}, {frame: box for frame in frames})

    def asked(self, member):
        return [q for q in self.cast().rank(self.scan) if q["member"] == member]

    def test_a_body_another_member_holds_is_not_offered(self):
        self.memory["beta"]["subjectAnchors"].append(anchor(30, RIGHT))     # a person's
        self.follow("beta", RIGHT, range(0, 60))
        question, = self.asked("P1")
        self.assertEqual([c["box"] for c in question["candidates"]], [LEFT])
        self.assertTrue(question["click"])

    def test_with_nobody_to_offer_there_is_one_quiet_line_per_member(self):
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)]})
        deck = self.cast()
        waiting = deck.open_shots()
        self.assertEqual(cast.notices(waiting, deck.rank(self.scan)),
                         [{"member": "P1", "job": "alpha", "label": "A", "shots": [[30, 60]]},
                          {"member": "P2", "job": "beta", "label": "B", "shots": [[30, 60]]}])

    def test_a_person_seen_once_is_not_offered(self):
        self.scan = fake_scan({1: [(LEFT, BLUE)]})
        track = self.scan["tracklets"][0]
        track.update(frames=track["frames"][:1], boxes=track["boxes"][:1])
        self.assertEqual(self.cast().rank(self.scan), [])

    def test_a_followed_shot_keeps_its_question_and_is_no_notice(self):
        self.follow("alpha", LEFT, range(0, 60))
        question, = self.asked("P1")
        self.assertEqual(len(question["candidates"]), 2)
        self.assertNotIn("click", question)


class Rivals(Base):
    """In shot 1 alpha follows the person at RIGHT because the app said so.
    The user picks that person for beta. The tracker is a stand-in: it follows
    the person under each anchor and finds nobody else."""

    def setUp(self):
        super().setUp()
        patches = [mock.patch.object(module, name, value) for module, name, value in (
            (webapp, "JOBS", self.jobs), (webapp, "SCENES", self.scenes), (job_records, "jobs", self.memory), (job_line, "cast_scans", {}),
            (run_files, "warm_motion", mock.Mock()), (check_runs, "check_outputs", mock.Mock()), (job_runs, "subject_pose", self.follow),
            (job_runs, "export_rig", self.write_rig))]
        patches.append(mock.patch.object(job_line.executor, "submit", lambda run, *a: run(*a)))
        patches.append(mock.patch.object(cast_scan, "scan", side_effect=fake_shots(lambda: self.scan)))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()
        self.url = f"/api/scenes/{SCENE}/cast"
        self.ran = {}
        for name, box, extra in (("alpha", LEFT, [anchor(30, RIGHT, auto=True)]), ("beta", RIGHT, [])):
            self.memory[name].update(subjectAnchors=[anchor(0, box), *extra], createdAt=1)
            self.write_rig(self.jobs / name, MEDIA,
                           {a["frame"]: a["points"][0] for a in self.memory[name]["subjectAnchors"]})
            job_records.save_meta(self.memory[name])

    def follow(self, video, media, marks, report, reviewed_boxes, search_unmarked, held, **options):
        self.ran[video.parent.name] = (dict(marks), held)
        return marks, None, [0, 30, 60], [], None, None

    def write_rig(self, folder, media, marks, *unused, ready=None, absent=None):
        boxes = {}
        for frame, point in marks.items():
            start = 30 * (frame >= 30)
            box = LEFT if point[0] < 160 else RIGHT
            boxes.update({t: box for t in range(start, start + 30)})
        cache = JobCache(folder / "preview.mp4")
        cache.save_cuts((0, 30, 60))
        cache.save_track(marks, boxes)
        frames = []
        for t in range(60):
            x = (boxes[t][0] + boxes[t][2]) / 2 if t in boxes else 0
            joints = {name: {**joint, "status": joint["status"] if t in boxes else "missing"}
                      for name, joint in body(x, 100).items()}
            frames.append({"frame": t, "time_seconds": t / 10, "joints": joints, "section": int(t >= 30),
                           "subjectPresence": "tracked" if t in boxes else "unconfirmed",
                           **({"facing": 90.} if t >= 30 and t in boxes else {})})
        (folder / "rig.json").write_text(json.dumps({"method": "m", "fps": 10., "width": 320, "height": 200,
                                                     "bones": BONES, "cuts": [30], "frames": frames}))
        (folder / "skeleton.moho").write_bytes(b"x")

    def served(self):
        """{member: its frames of shot 1 that the scene shows}"""
        scene = json.loads((self.scenes / f"{SCENE}.json").read_text())
        folders = ownership.member_folders(self.scenes, self.jobs, scene)
        return {pid: [f["frame"] for f in json.loads((folder / "rig.json").read_text())["frames"][30:]
                      if f.get("available") is not False and f["subjectPresence"] == "tracked"]
                for pid, folder in folders.items()}

    def pick(self):
        self.client.get(self.url, headers=HOST)
        questions = self.client.get(self.url, headers=HOST).get_json()["questions"]
        question = next(q for q in questions if (q["member"], q["shot"]) == ("P2", 1))
        number = next(c["n"] for c in question["candidates"] if c["box"] == RIGHT)
        self.assertEqual(question["candidates"][number]["heldBy"], "P1")
        self.assertNotIn("track", question["candidates"][number])
        return self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": number})

    def again(self, name):
        job = self.memory[name]
        _, code = track_api.start_track(name, run_planning.rerun_payload(job, [
            {key: a[key] for key in ("frame", "points", "box") if key in a} for a in job["subjectAnchors"]]))
        self.assertEqual(code, 202)
        self.assertEqual((job["status"], job.get("error")), ("complete", None))


class OverruleTest(Rivals):
    def test_the_picked_member_gets_the_rig_and_the_other_has_none_there(self):
        both = list(range(30, 60))
        for order in (("alpha", "beta"), ("beta", "alpha")):
            with self.subTest(order=order):
                self.setUp()
                answer = self.pick()
                self.assertEqual(answer.status_code, 202)
                self.assertEqual(answer.get_json()["lost"], [
                    {"member": "P1", "job": "alpha", "label": "A", "start": 30, "end": 60, "rig": "out_of_date"}])
                self.assertEqual(list(self.ran), ["beta"])          # no run is started for the other
                self.assertEqual(self.served(), {"P1": [], "P2": both})
                stale = job_views.info_for(self.memory["alpha"])["outOfDate"]
                self.assertEqual((stale["frames"], "P2" in stale["reason"]), ([30], True))
                self.assertNotIn("outOfDate", job_views.info_for(self.memory["beta"]))
                self.assertIn("overruled", job_records.disk_job("alpha")["subjectAnchors"][1])
                marked = {a["frame"]: a for a in self.memory["alpha"]["subjectAnchors"]}
                self.assertEqual(marked[30]["overruled"], "P2")
                # the question is open for the member who lost the shot
                found = self.client.get(self.url, headers=HOST).get_json()["questions"]
                self.assertIn(("P1", 1), [(q["member"], q["shot"]) for q in found])
                for name in order:
                    self.again(name)
                    self.assertEqual(self.served(), {"P1": [], "P2": both}, name)
                self.assertNotIn("outOfDate", job_views.info_for(self.memory["alpha"]))     # it has run since
                marks, held = self.ran["alpha"]
                self.assertEqual(sorted(marks), [0])                # the app's anchor is taken away
                self.assertIn(30, held)                             # and its search may not take that body
                self.assertEqual([a["frame"] for a in self.memory["alpha"]["subjectAnchors"]], [0])

    def test_a_pick_is_refused_only_by_an_equal_or_higher_word(self):
        levels = {"person": {}, "agent": {"confirmed": "agent"}, "auto": {"auto": True}}
        for theirs, mark in levels.items():
            for by in ("user", "agent"):
                with self.subTest(theirs=theirs, by=by):
                    self.setUp()
                    self.memory["alpha"]["subjectAnchors"][1] = {**anchor(30, RIGHT), **mark}
                    self.client.get(self.url, headers=HOST)
                    question = next(q for q in self.client.get(self.url, headers=HOST).get_json()["questions"]
                                    if (q["member"], q["shot"]) == ("P2", 1))
                    if theirs == "person":      # alpha's by a person: not offered to anybody else
                        self.assertNotIn(RIGHT, [c["box"] for c in question["candidates"]])
                        continue
                    number = next(c["n"] for c in question["candidates"] if c["box"] == RIGHT)
                    answer = self.client.post(self.url, headers=HOST,
                                              json={"id": question["id"], "answer": number, "by": by})
                    refused = (theirs, by) == ("agent", "agent")
                    self.assertEqual(answer.status_code, 409 if refused else 202)


class TiedPickTest(Rivals):
    def test_a_pick_replaces_the_guess_that_no_longer_counts(self):
        self.memory["beta"]["subjectAnchors"].append(anchor(30, RIGHT, auto=True))
        self.write_rig(self.jobs / "beta", MEDIA, {a["frame"]: a["points"][0]
                                                   for a in self.memory["beta"]["subjectAnchors"]})
        job_records.save_meta(self.memory["beta"])
        self.client.get(self.url, headers=HOST)
        question = next(q for q in self.client.get(self.url, headers=HOST).get_json()["questions"]
                        if (q["member"], q["shot"]) == ("P1", 1))
        number = next(c["n"] for c in question["candidates"] if c["box"] == LEFT)
        self.memory["alpha"]["subjectAnchors"][1]["frame"] = 33
        job_records.save_meta(self.memory["alpha"])
        answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": number})
        self.assertEqual(answer.status_code, 202)
        self.assertEqual(sorted(self.ran["alpha"][0]), [0, 30])
        self.assertEqual([a["box"] for a in self.memory["alpha"]["subjectAnchors"] if a["frame"] >= 30], [LEFT])

    def test_answers_sent_together_replace_the_guess_too(self):
        self.memory["beta"]["subjectAnchors"].append(anchor(30, RIGHT, auto=True))
        self.write_rig(self.jobs / "beta", MEDIA, {a["frame"]: a["points"][0]
                                                   for a in self.memory["beta"]["subjectAnchors"]})
        job_records.save_meta(self.memory["beta"])
        self.client.get(self.url, headers=HOST)
        question = next(q for q in self.client.get(self.url, headers=HOST).get_json()["questions"]
                        if (q["member"], q["shot"]) == ("P1", 1))
        number = next(c["n"] for c in question["candidates"] if c["box"] == LEFT)
        self.memory["alpha"]["subjectAnchors"][1]["frame"] = 33
        job_records.save_meta(self.memory["alpha"])
        answer = self.client.post(self.url, headers=HOST,
                                  json={"answers": [{"id": question["id"], "answer": number}]})
        self.assertEqual(answer.status_code, 202, answer.get_json())
        self.assertEqual([a["box"] for a in self.memory["alpha"]["subjectAnchors"] if a["frame"] >= 30], [LEFT])


class NobodyLeftTest(Rivals):
    """alpha's only anchor is the app's, on the person the user gives to beta, and
    there is nobody else. The export and the preview files are the real ones."""

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(job_runs, "export_rig", self.export),
                      mock.patch.object(run_files, "warm_motion", warm_motion)):
            patch.start()
            self.addCleanup(patch.stop)
        self.memory["alpha"]["subjectAnchors"] = [anchor(30, RIGHT, auto=True)]
        self.write_rig(self.jobs / "alpha", MEDIA, {30: self.memory["alpha"]["subjectAnchors"][0]["points"][0]})
        job_records.save_meta(self.memory["alpha"])

    def export(self, folder, media, poses, *args, **options):
        """The real export for an empty rig; the stand-in's poses are its marks."""
        write = export_rig if options.get("absent") else self.write_rig
        return write(folder, media, poses, *args, **options)

    def follow(self, video, media, marks, *args, **options):
        if not marks:
            raise NobodyLeft("Nobody else is left to pick.")
        return super().follow(video, media, marks, *args, **options)

    def rig(self, url):
        answer = self.client.get(url, headers=HOST)
        self.assertEqual(answer.status_code, 200, url)
        return json.loads(answer.get_data())["frames"]

    def assert_nobody(self, frames):
        self.assertTrue(ownership.nobody({"frames": frames}))

    def test_the_overruled_rig_is_hidden_before_it_is_tracked_again(self):
        self.assertEqual(self.pick().status_code, 202)
        for bones in ("measured", "fixed", "foreshortened"):
            self.assert_nobody(self.rig(f"/api/videos/alpha/rig?bones={bones}"))
            moho = self.client.get(f"/api/videos/alpha/moho?bones={bones}", headers=HOST)
            self.assertEqual((moho.status_code, moho.get_data() != b"x"), (200, True), bones)
        with webapp.app.test_request_context():
            folder = motion_docs.job_motion("alpha")["members"][0][2]
        hidden = json.loads((folder / "rig.json").read_text())["frames"]
        self.assertIn("P2", hidden[30]["unavailableReason"])
        self.assertEqual({j["x"] for j in hidden[30]["joints"].values()} & {(RIGHT[0] + RIGHT[2]) / 2}, set())
        facing = self.client.get("/api/videos/alpha/facing", headers=HOST)
        self.assertEqual((facing.status_code, facing.get_json()["runs"]), (200, []))
        (self.jobs / "alpha" / "puppet.mp4").write_bytes(b"movie")      # rendered from the rig as it was
        self.assertNotIn("puppetUrl", job_views.info_for(self.memory["alpha"]))
        self.assertTrue(job_views.info_for(self.memory["alpha"])["puppetHidden"])
        self.assertEqual(self.client.get("/api/videos/alpha/puppet", headers=HOST).status_code, 404)
        self.assertNotIn("available", json.loads((self.jobs / "alpha" / "rig.json").read_text())["frames"][30])

    def test_any_other_failure_fails_the_run_and_keeps_the_rig_and_anchors(self):
        self.assertEqual(self.pick().status_code, 202)
        job = self.memory["alpha"]
        old, anchors = (self.jobs / "alpha" / "rig.json").read_bytes(), list(job["subjectAnchors"])
        with mock.patch.object(job_runs, "subject_pose", side_effect=ValueError("operands could not be broadcast")):
            track_api.start_track("alpha", run_planning.rerun_payload(job, anchors))
        self.assertEqual((job["status"], job["subjectAnchors"]), ("ready", anchors))
        self.assertEqual((self.jobs / "alpha" / "rig.json").read_bytes(), old)

    def test_a_member_with_nobody_left_finishes_with_an_empty_rig(self):
        old = (self.jobs / "alpha" / "rig.json").read_bytes()
        (self.jobs / "alpha" / "puppet.mp4").write_bytes(b"movie")
        self.assertEqual(self.pick().status_code, 202)
        self.again("alpha")
        job = self.memory["alpha"]
        self.assertNotIn("puppetUrl", job_views.info_for(job))     # it showed the rig that was replaced
        self.assertEqual([p.read_bytes() for p in (self.jobs / "alpha" / "replaced").glob("*/puppet.mp4")], [b"movie"])
        self.assertTrue(all(f["unavailableReason"] for f in self.rig("/api/videos/alpha/rig")))
        self.assertEqual((job["status"], job["error"], job["subjectAnchors"]), ("complete", None, []))
        written = json.loads((self.jobs / "alpha" / "rig.json").read_text())
        frames = written["frames"]
        self.assertEqual(written["cuts"], [30])      # as a tracked rig writes them: no first or last frame
        self.assert_nobody(frames)
        self.assertEqual({f["unavailableReason"] for f in frames}, {"Nobody else is left to pick."})
        self.assertNotIn("outOfDate", job_views.info_for(job))
        kept = list((self.jobs / "alpha" / "replaced").glob("*/rig.json"))
        self.assertEqual([path.read_bytes() for path in kept], [old])
        for bones in ("measured", "foreshortened"):
            self.assert_nobody(self.rig(f"/api/videos/alpha/rig?bones={bones}"))
        self.assertEqual(self.served(), {"P1": [], "P2": list(range(30, 60))})
        export = self.client.get(f"/api/scenes/{SCENE}/motion/export?format=json&camera=0", headers=HOST)
        self.assertEqual(export.status_code, 200, export.get_data()[:300])
        present = [set(c["present"]) for c in json.loads(export.get_data())["characters"]]
        self.assertEqual(present[0], {False})
        # a restart reads the same result back
        restored = job_records.disk_job("alpha")
        self.assertEqual((restored["status"], restored["subjectAnchors"]), ("complete", []))
        # and the question can still be answered
        self.client.get(self.url, headers=HOST)
        questions = self.client.get(self.url, headers=HOST).get_json()["questions"]
        question = next(q for q in questions if (q["member"], q["shot"]) == ("P1", 0))
        number = next(c["n"] for c in question["candidates"] if c["box"] == LEFT)
        answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": number})
        self.assertEqual(answer.status_code, 202, answer.get_json())
        self.assertEqual([a["frame"] for a in self.memory["alpha"]["subjectAnchors"]], [question["candidates"][number]["frame"]])
        self.assertNotIn("available", self.rig("/api/videos/alpha/rig?bones=measured")[0] | {})


class TwoAtOnceTest(Base):
    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                      mock.patch.object(job_records, "jobs", self.memory),
                      mock.patch.object(job_line.executor, "submit", lambda *a: None)):    # the run stays running
            patch.start()
            self.addCleanup(patch.stop)

    def together(self, *calls):
        failed = []

        def guarded(call):
            try:
                call()
            except Exception as error:     # noqa: BLE001
                failed.append(error)

        threads = [threading.Thread(target=guarded, args=(call,)) for call in calls]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(failed, [])

    def test_two_members_picking_the_same_person_at_the_same_time_get_one_run(self):
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, RED)], 1: [(LEFT, RED)]})
        questions = self.cast().rank(self.scan)
        slow, codes = cast.Cast.pick, []

        def pick(*args):
            found = slow(*args)
            time.sleep(.2)          # the other answer arrives between the check and the start
            return found

        def answer(question):
            reply = webapp.app.test_client().post(f"/api/scenes/{SCENE}/cast", headers=HOST,
                                                  json={"id": question["id"], "answer": 0})
            codes.append(reply.status_code)

        with mock.patch.object(cast.Cast, "pick", pick):
            self.together(*(lambda q=q: answer(q) for q in questions))
        self.assertEqual(sorted(codes), [202, 409])

    def test_many_writes_from_two_threads_lose_nothing(self):
        path = self.scenes / f"{SCENE}.cast" / "questions.json"
        write = lambda name: [cast._write(path, [name] * 200) for _ in range(300)]     # noqa: E731
        self.together(lambda: write("a"), lambda: write("b"))
        self.assertIn(set(json.loads(path.read_text())), ({"a"}, {"b"}))

    def test_two_answers_of_not_here_at_the_same_time_are_both_kept(self):
        first, second = self.cast().rank(self.scan)
        read = cast._read

        def slow(path, default):
            found = read(path, default)
            time.sleep(.1)
            return found

        with mock.patch.object(cast, "_read", slow):
            self.together(lambda: self.cast().not_here(first["id"]), lambda: self.cast().not_here(second["id"]))
        self.assertEqual(self.cast().open_shots(), [])


class VersionTest(unittest.TestCase):
    # {RULE: digest of the ranking and scan code, comments and docstrings aside}
    PINNED = {8: "3b56bdbde6ac181d"}

    def test_the_code_does_not_change_without_its_version(self):
        source = ""
        for module in (cast, cast_match, cast_scan, reid):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                body = getattr(node, "body", None)
                if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                        and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                    del body[0]
            source += ast.unparse(tree)
        self.assertEqual(self.PINNED.get(cast.RULE), hashlib.sha256(source.encode()).hexdigest()[:16],
                         "cast.py, cast_scan.py or reid.py changed: raise cast.RULE and pin the new digest here")


def box_masks_of(calls):
    def mask(image, boxes):
        calls.append(len(boxes))
        found = np.zeros((len(boxes), *image.shape[:2]), bool)
        for n, box in enumerate(np.asarray(boxes, int)):
            found[n, box[1]:box[3], box[0]:box[2]] = True
        return found
    return mask


class SelectiveScanTest(unittest.TestCase):
    """Two people stand apart in two shots."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.video = Path(temp.name) / "v.mp4"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 200))
        image = np.full((200, 320, 3), 90, np.uint8)
        for box, colour in ((LEFT, RED), (RIGHT, BLUE)):
            image[box[1]:box[3], box[0]:box[2]] = colour
        for _ in range(60):
            writer.write(image)
        writer.release()
        self.masked = []

    def scan(self, shots, **more):
        people = np.array([LEFT, RIGHT], float)
        return cast_scan.scan(self.video, shots, None, detect=lambda image: (people, [.9, .9]),
                              mask=box_masks_of(self.masked), **more)

    def test_a_reference_shot_gets_masks_only_for_who_is_chosen_and_the_same_numbers(self):
        full, = self.scan([(0, 30, None)])
        everyone, self.masked = sum(self.masked), []
        part, = self.scan([(0, 30, lambda tracklets: {0})])
        self.assertEqual((set(part["who"].tolist()), len(part["tracklets"])), ({0}, 2))
        np.testing.assert_array_equal(part["hist"], full["hist"][full["who"] == 0])
        self.assertEqual(sum(self.masked), everyone // 2)

    def test_a_shot_with_nobody_wanted_needs_no_mask(self):
        part, = self.scan([(0, 30, lambda tracklets: set())])
        self.assertEqual((self.masked, len(part["who"])), ([], 0))

    def test_what_may_belong_to_a_chosen_tracklet_is_described_with_it(self):
        piece = lambda first, last, box: {"frames": [first, last], "boxes": [box, box]}     # noqa: E731
        tracklets = [piece(0, 3, LEFT), piece(6, 9, LEFT), piece(12, 15, LEFT), piece(6, 9, RIGHT),
                     piece(21, 24, LEFT)]
        self.assertEqual(cast_scan.component(tracklets, {0}, 3), {0, 1, 2})

    def test_a_scan_asked_to_stop_has_given_the_shots_it_finished(self):
        done = []
        with self.assertRaises(cast_scan.Interrupted):
            for result in self.scan([(0, 30, None), (30, 60, None)], stop=lambda: bool(done)):
                done.append(result)
        self.assertEqual(len(done), 1)


class StoredShotsTest(Base):
    def setUp(self):
        super().setUp()
        self.cues = ["histogram"]

    def shots(self):
        return [(start, end, everybody) for start, end, _, everybody in self.cast().missing(self.cues)]

    def scan_all(self):
        deck = self.cast()
        missing = deck.missing(self.cues)
        results = fake_shots(lambda: self.scan)(None, [shot[:3] for shot in missing])
        for (start, end, _, everybody), result in zip(missing, results):
            deck.save_shot(self.cues, start, end, everybody, result)

    def test_open_shots_are_wanted_whole_and_anchored_ones_for_their_people(self):
        needed = self.cast().needed()
        self.assertEqual((needed[1], [job for job, _ in needed[0]]), (None, ["alpha", "beta"]))
        self.assertEqual(self.shots(), [(0, 30, False), (30, 60, True)])
        self.scan_all()
        self.assertEqual(self.shots(), [])

    def test_a_question_that_arises_later_computes_only_that_shot(self):
        self.scan_all()
        self.memory["beta"]["subjectAnchors"] = []
        self.assertEqual(self.shots(), [(0, 30, True)])

    def test_a_stored_shot_stays_while_the_preview_holds_the_same_content(self):
        self.scan_all()
        video = self.cast().video()
        content = video.read_bytes()
        os.utime(video, ns=(1, 1))
        self.assertEqual(self.shots(), [])
        video.write_bytes(content + b"y")
        self.assertEqual(len(self.shots()), 2)

    def test_a_damaged_shot_file_is_named_and_scanned_again(self):
        self.scan_all()
        path = self.cast()._shot_file(0, 30)
        path.write_bytes(path.read_bytes()[:40])
        with self.assertLogs("clip2rig.tracking.cast", "WARNING") as logs:
            self.assertEqual([shot[:2] for shot in self.shots()], [(0, 30)])
        self.assertIn("0-30.npz", logs.output[0])

    def test_an_anchor_added_computes_nothing(self):
        self.scan_all()
        self.memory["beta"]["subjectAnchors"].append(anchor(30, LEFT))
        self.assertEqual(self.shots(), [])

    def test_other_cuts_and_another_version_compute_again(self):
        self.scan_all()
        with mock.patch.object(cast, "RULE", cast.RULE + 1):
            self.assertEqual(len(self.shots()), 2)
        for name in ("alpha", "beta"):
            self.write_cuts(name, (0, 20, 60))
        self.assertEqual([shot[:2] for shot in self.shots()], [(0, 20), (20, 60)])

    def test_an_anchor_on_a_person_without_a_crop_computes_the_shot_again(self):
        self.scan_all()
        path = self.cast()._shot_file(0, 30)
        with np.load(path) as arrays:
            kept = dict(arrays)
        np.savez_compressed(path, **{**kept, "who": kept["who"][:1], "hist": kept["hist"][:1]})
        self.assertEqual(self.shots(), [(0, 30, False)])


class QueueTest(Base):
    def setUp(self):
        super().setUp()
        self.worker = ThreadPoolExecutor(max_workers=1)
        for patch in (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                      mock.patch.object(job_records, "jobs", self.memory), mock.patch.object(job_line, "cast_scans", {}),
                      mock.patch.object(job_line, "executor", self.worker)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.worker.shutdown)      # before the patches go: queued scans use them

    def test_a_running_scan_stands_aside_for_a_job_and_then_finishes(self):
        order, started, finished = [], threading.Event(), threading.Event()
        answers = fake_shots(lambda: self.scan)

        def scan(video, shots, *args, stop, **kwargs):
            order.append("scan")
            if order == ["scan"]:
                started.set()
                for _ in range(500):
                    if stop():
                        raise cast_scan.Interrupted
                    time.sleep(.01)
            order.append("scanned")
            finished.set()
            yield from answers(video, shots)

        with mock.patch.object(cast_scan, "scan", scan):
            cast_scanning.queue_scan(SCENE)
            self.assertTrue(started.wait(5))
            self.worker.submit(order.append, "job")
            self.assertTrue(finished.wait(10))
            self.worker.submit(int).result(5)
        self.assertEqual(order, ["scan", "job", "scan", "scanned"])
        self.assertEqual(self.cast().missing(["histogram"]), [])

    def test_scans_waiting_for_each_other_are_no_reason_to_stand_aside(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.worker.submit(release.wait, 5)
        cast_scanning.queue_scan(SCENE)
        cast_scanning.queue_scan("c" * 32)
        self.assertFalse(cast_scanning.work_waits())
        self.worker.submit(int)
        self.assertTrue(cast_scanning.work_waits())
        job_line.cast_scans.clear()
        release.set()

    def test_a_scan_is_queued_after_tracking_only_when_no_member_still_runs(self):
        with mock.patch.object(cast_scanning, "queue_scan") as queue:
            self.memory["beta"]["status"] = "running"
            cast_scanning.scan_after_tracking("alpha")
            self.assertEqual(queue.call_count, 0)
            self.memory["beta"]["status"] = "complete"
            cast_scanning.scan_after_tracking("alpha")
            queue.assert_called_once_with(SCENE)


class CliTest(unittest.TestCase):
    def run_cli(self, argv, replies):
        calls = []

        def call(path, method="GET", body=None, headers=None, raw=False):
            calls.append((method, path, body and json.loads(body)))
            return replies.pop(0)

        out = io.StringIO()
        with mock.patch.object(rigctl_server, "call", call), mock.patch.object(rigctl_server, "POLL_SECONDS", 0), \
                mock.patch("sys.argv", ["rigctl", *argv]), contextlib.redirect_stdout(out):
            try:
                rigctl.main()
            except SystemExit as stop:
                if stop.code not in (0, 3):      # 3 "needs an answer": open questions were listed
                    raise
        return calls, out.getvalue()

    def test_lists_after_the_scan_and_saves_every_picture(self):
        question = {"id": "q1", "member": "P1", "candidates": [{"n": 0, "picture": "/p/0.jpg"}]}
        with tempfile.TemporaryDirectory() as folder:
            calls, out = self.run_cli(["cast", SCENE, "--out", folder], [
                {"status": "running", "questions": []},
                {"status": "ready", "cues": ["histogram"], "questions": [question]}, b"jpeg"])
            self.assertEqual([c[1] for c in calls], [f"/api/scenes/{SCENE}/cast?for=agent"] * 2 + ["/p/0.jpg"])
            self.assertEqual(len(list(Path(folder).iterdir())), 1)
            self.assertIn('"q1"', out)

    def test_answers_with_a_number_or_a_word(self):
        for text, sent in (("1", 1), ("not_here", "not_here")):
            for flags, by in (([], "agent"), (["--person"], "user")):
                # nothing was started: the command then reads the scene and ends as it stands
                state = {"scene": SCENE, "name": "n", "job": "j", "people": [], "build": None, "failed": [],
                         "holes": [], "film": False, "camera": {"status": "complete", "shots": []},
                         "cast": {"status": "ready", "open": 0, "notFound": []},
                         "quality": {"verdict": "PASS", "person": 0, "mine": 0, "blocked": False,
                                     "job": {"state": "idle"}}}
                with mock.patch.object(rigctl.rig_route, "settle", return_value=state):
                    calls, _ = self.run_cli(["cast-answer", SCENE, "q1", text, *flags], [{"recorded": sent}])
                self.assertEqual(calls, [("POST", f"/api/scenes/{SCENE}/cast",
                                          {"id": "q1", "answer": sent, "by": by})])


class ScanTest(unittest.TestCase):
    def test_a_person_detected_once_is_still_a_tracklet(self):
        # Fast movement: the boxes of one sample do not overlap the next.
        rows = [(0, [np.array([0., 0, 50, 100])], [.9]), (3, [np.array([200., 0, 250, 100])], [.9])]
        self.assertEqual([t["frames"] for t in cast_scan.link(rows)], [[0], [3]])


class DamagedStoreTest(unittest.TestCase):
    def test_damaged_answers_are_named(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "not-here.json").write_text("{", encoding="utf-8")
            with self.assertLogs("clip2rig.tracking.cast", "WARNING") as logs:
                cast.clear_not_here(folder, "alpha", [1])
            self.assertIn("not-here.json", logs.output[0])


class JoinTest(unittest.TestCase):
    """Two people whose boxes cover each other: the boxes cannot say who is who,
    the pixels of their masks can."""

    def pieces(self, *found):
        """found: (frame, shot, left, right): a mask filling columns left..right."""
        tracklets, ends = [], []
        for frame, shot, left, right in found:
            tracklets.append({"shot": shot, "frames": [frame], "boxes": [[0, 0, 100, 100]]})
            mask = cast_scan.cut(np.pad(np.ones((100, right - left), bool), ((0, 0), (left, 100 - right))),
                                 [0, 0, 100, 100])
            ends.append((mask, mask))
        return cast_scan.join(tracklets, ends, 3)

    def test_mostly_the_same_pixels_a_sample_later_is_the_same_person(self):
        groups = self.pieces((0, 0, 0, 40), (0, 0, 50, 90), (3, 0, 5, 45), (3, 0, 52, 92))
        self.assertEqual(groups, [0, 1, 0, 1])

    def test_a_chain_of_pieces_is_one_person(self):
        self.assertEqual(self.pieces((0, 0, 0, 40), (3, 0, 5, 45), (6, 0, 10, 50)), [0, 0, 0])

    def test_anything_less_than_certain_stays_apart(self):
        self.assertEqual(self.pieces((0, 0, 0, 40), (3, 0, 30, 70)), [0, 1])     # little in common
        self.assertEqual(self.pieces((0, 0, 0, 40), (9, 0, 0, 40)), [0, 1])      # a sample in between
        self.assertEqual(self.pieces((0, 0, 0, 40), (3, 1, 0, 40)), [0, 1])      # another shot
        self.assertEqual(self.pieces((0, 0, 0, 40), (0, 0, 0, 40)), [0, 1])      # both at once
        self.assertEqual(self.pieces((0, 0, 0, 40), (3, 0, 0, 40), (3, 0, 2, 42)), [0, 1, 2])   # two claim it

    def test_the_scan_returns_joined_pieces_as_one_tracklet(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "v.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 200))
            for _ in range(9):
                writer.write(np.full((200, 320, 3), 90, np.uint8))
            writer.release()
            boxes = [np.array([20., 20, 120, 180]), np.array([60., 20, 160, 180])]     # they cover each other

            def mask(frame, found):
                out = np.zeros((len(found), 200, 320), bool)
                for one, box in zip(out, found):
                    left = 20 if box[0] == 20 else 110
                    one[20:180, left:left + 50] = True
                return out

            scan, = cast_scan.scan(video, [(0, 9, None)], None, detect=lambda image: (boxes, [.9, .9]), mask=mask)
        self.assertEqual([t["frames"] for t in scan["tracklets"]], [[0, 3, 6]] * 2)
        self.assertEqual(sorted(set(scan["who"].tolist())), [0, 1])
        self.assertEqual(len(scan["who"]), 6)


class FollowedMarkTest(Base):
    """A mark the follow confirms keeps its claim whatever else is in the shot, for the question and for the run."""

    def setUp(self):
        super().setUp()
        JobCache(self.jobs / "beta" / "preview.mp4").save_cuts((0, 30, 60))
        JobCache(self.jobs / "beta" / "preview.mp4").save_track({0: [0, 0]}, {t: LEFT for t in range(30, 60)})
        self.scan = fake_scan({1: [(LEFT, BLUE), (RIGHT, RED)]})
        # alpha is followed in shot 1 too, so that everybody there is offered
        JobCache(self.jobs / "alpha" / "preview.mp4").save_cuts((0, 30, 60))
        JobCache(self.jobs / "alpha" / "preview.mp4").save_track({0: [0, 0]}, {t: RIGHT for t in range(30, 60)})

    def test_another_mark_in_the_shot_takes_nothing_from_it(self):
        for other in ({**anchor(50, RIGHT), "confirmed": "agent"}, anchor(50, RIGHT, auto=True)):
            self.memory["beta"]["subjectAnchors"] = [anchor(0, RIGHT), anchor(40, LEFT), other]
            deck = self.cast()
            question = next(q for q in deck.rank(self.scan) if q["member"] == "P1")
            number = next(c["n"] for c in question["candidates"] if c["box"] == LEFT)
            with self.assertRaises(cast.Taken):
                deck.pick(question["id"], number, AGENT)
            track = {t: LEFT for t in range(30, 60)}
            self.assertEqual(claims.claim_on(self.jobs / "beta", self.memory["beta"]["subjectAnchors"], track), PERSON)

    def test_a_point_on_a_body_marked_by_a_point_only_is_taken_with_nothing_scanned_or_tracked(self):
        JobCache(self.jobs / "beta" / "preview.mp4").save_track({0: [0, 0]}, {})
        self.memory["beta"]["subjectAnchors"] = [{"frame": 40, "points": [[50, 100]], "confirmed": "agent"}]
        deck = self.cast()
        self.assertEqual(deck.holder_at("P1", 40, [52, 101], AGENT, ("histogram",))["id"], "P2")
        self.assertIsNone(deck.holder_at("P1", 40, [230, 100], AGENT, ("histogram",)))


class ApiTest(Base):
    def setUp(self):
        super().setUp()
        patches = (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                   mock.patch.object(job_records, "jobs", self.memory), mock.patch.object(job_line, "cast_scans", {}),
                   mock.patch.object(job_line, "asked_runs", {}))     # or another module's runs are still in it
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.run = mock.patch.object(job_line.executor, "submit", lambda run, *a: run(*a)).start()
        self.scanner = mock.patch.object(cast_scan, "scan", side_effect=fake_shots(lambda: self.scan)).start()
        self.addCleanup(mock.patch.stopall)
        self.client = webapp.app.test_client()
        self.url = f"/api/scenes/{SCENE}/cast"

    def ask(self):
        self.client.get(self.url, headers=HOST)
        return self.client.get(self.url, headers=HOST).get_json()

    def test_lists_questions_with_pictures_and_scans_once(self):
        found = self.ask()
        self.assertEqual(found["status"], "ready")
        self.assertEqual(found["cues"], ["histogram"])
        picture = self.client.get(found["questions"][0]["candidates"][0]["picture"], headers=HOST)
        self.assertEqual((picture.status_code, picture.mimetype), (200, "image/jpeg"))
        self.ask()
        self.assertEqual(self.scanner.call_count, 1)

    def test_the_view_says_where_nobody_can_be_offered(self):
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)]})
        self.assertEqual([(said["member"], said["shots"]) for said in self.ask()["notFound"]],
                         [("P1", [[30, 60]]), ("P2", [[30, 60]])])

    def test_a_job_says_in_which_shots_its_person_was_said_to_be_absent(self):
        question = self.ask()["questions"][0]
        self.assertNotIn("notHere", self.client.get("/api/videos/alpha", headers=HOST).get_json())
        self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": "not_here"})
        self.assertEqual(self.client.get("/api/videos/alpha", headers=HOST).get_json()["agentNotHere"], [[30, 60]])

    def listed(self, job):
        products = self.client.get("/api/products", headers=HOST).get_json()["products"]
        return next(found for found in products if found["id"] == job)

    def say(self, answer, by=None, **headers):
        body = {"id": self.ask()["questions"][0]["id"] if answer == "not_here" else answer, "answer": "not_here"}
        if answer != "not_here":
            body["answer"] = "undo"
        return self.client.post(self.url, headers={**HOST, **headers}, json={**body, **({"by": by} if by else {})})

    def test_a_video_opened_from_the_list_says_it_too(self):
        self.assertNotIn("notHere", self.listed("alpha"))
        self.say("not_here", by="user")
        self.assertEqual(self.listed("alpha")["notHere"], [[30, 60]])
        self.assertNotIn("notHere", self.listed("beta"))
        self.assertEqual(self.client.get("/api/videos/alpha", headers=HOST).get_json()["notHere"], [[30, 60]])

    def test_an_agents_word_that_somebody_is_absent_is_kept_apart_from_a_persons(self):
        for by in ("agent", None):
            self.say("not_here", by=by)
            found = self.listed("alpha")
            self.assertEqual((found.get("notHere"), found["agentNotHere"]), (None, [[30, 60]]), by)
            said, = self.ask()["notHere"]
            self.assertEqual(said["by"], "agent")
            self.say(said["id"], by="agent")

    def test_an_answer_stored_without_its_author_is_a_persons(self):
        (self.scenes / f"{SCENE}.cast").mkdir(parents=True, exist_ok=True)
        (self.scenes / f"{SCENE}.cast" / "not-here.json").write_text('{"alpha": [[30, 60]]}', encoding="utf-8")
        self.assertEqual(self.listed("alpha")["notHere"], [[30, 60]])
        self.assertEqual(self.ask()["notHere"][0]["by"], "user")

    def test_only_a_person_takes_back_what_a_person_said(self):
        self.say("not_here", by="user")
        said, = self.ask()["notHere"]
        for by in ("agent", None):
            answer = self.say(said["id"], by=by)
            self.assertEqual(answer.status_code, 409)
            self.assertIn("only a person", answer.get_json()["error"])
        self.assertEqual(self.say(said["id"], by="user").status_code, 200)

    def test_an_old_web_page_is_told_to_reload(self):
        question = self.ask()["questions"][0]
        answer = self.client.post(self.url, headers={**HOST, "Origin": "http://127.0.0.1"},
                                  json={"id": question["id"], "answer": "not_here"})
        self.assertEqual(answer.status_code, 409)
        self.assertIn("Reload the page", answer.get_json()["error"])
        self.assertNotIn("notHere", self.ask())

    def test_a_pick_without_by_is_the_agents_anchor(self):
        question = self.ask()["questions"][0]
        self.track_really()
        self.assertEqual(self.client.post(self.url, headers=HOST, json={
            "id": question["id"], "answer": 0}).status_code, 202)
        self.assertEqual({a["frame"]: a.get("confirmed") for a in self.memory["alpha"]["subjectAnchors"]},
                         {0: None, 30: "agent"})

    def test_a_clip_with_nothing_to_ask_is_never_scanned(self):
        for name, box in (("alpha", LEFT), ("beta", RIGHT)):
            self.memory[name]["subjectAnchors"] = [anchor(0, box), anchor(40, box)]
        found = self.client.get(self.url, headers=HOST).get_json()
        self.assertEqual((found["status"], found["questions"], self.scanner.call_count), ("ready", [], 0))

    def test_a_pick_goes_to_tracking_as_a_normal_anchor(self):
        question = self.ask()["questions"][0]
        with mock.patch.object(track_api, "start_track", return_value=({"status": "running"}, 202)) as track:
            answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": 0})
        self.assertEqual(answer.status_code, 202)
        job_id, payload = track.call_args.args
        self.assertEqual((job_id, payload["mode"]), ("alpha", "subject"))
        self.assertEqual([a["frame"] for a in payload["anchors"]], [0, 30])
        self.assertEqual(payload["anchors"][1]["box"], RIGHT)

    def test_a_pick_leaves_the_automatic_anchors_automatic(self):
        found = {**anchor(45, LEFT, auto=True), "match": .2}
        self.memory["alpha"]["subjectAnchors"].append(found)
        self.memory["alpha"]["subjectAnchors"][-1]["frame"] = 45
        self.write_cuts("alpha", (0, 30, 40, 60))
        self.write_cuts("beta", (0, 30, 40, 60))
        self.scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(RIGHT, RED)]}, (0, 30, 40, 60))
        question = next(q for q in self.ask()["questions"] if (q["member"], q["shot"]) == ("P1", 1))
        for module, name, value in ((job_runs, "export_rig", None), (run_files, "warm_motion", None), (check_runs, "check_outputs", None),
                            (job_runs, "subject_pose", ([], None, [], [], None, None))):
            mock.patch.object(module, name, return_value=value).start()
        answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": 0})
        self.assertEqual(answer.status_code, 202)
        after = {a["frame"]: a for a in self.memory["alpha"]["subjectAnchors"]}
        self.assertEqual(after[45], found)
        self.assertNotIn("auto", after[30])

    def track_really(self):
        """start_track and run_job as they are; only the models are stubs."""
        for module, name, value in ((job_runs, "export_rig", None), (run_files, "warm_motion", None), (check_runs, "check_outputs", None), (job_records, "save_meta", None),
                            (anchor_rules, "set_aside", None)):
            mock.patch.object(module, name, return_value=value).start()
        return mock.patch.object(job_runs, "subject_pose", return_value=([], None, [], [], None, None)).start()

    def test_a_pick_reruns_with_every_option_of_the_job(self):
        theirs = [anchor(3, RIGHT)]
        self.memory["alpha"].update(anchoredShotsOnly=True, opponentAnchors=theirs, mode="subject")
        question = self.ask()["questions"][0]
        pose = self.track_really()
        answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": 0})
        self.assertEqual(answer.status_code, 202)
        self.assertFalse(pose.call_args.args[5])
        self.assertEqual(list(pose.call_args.kwargs["opponent_marks"]), [3])
        job = self.memory["alpha"]
        self.assertEqual((job["anchoredShotsOnly"], job["opponentAnchors"], job["mode"]), (True, theirs, "subject"))

    def test_an_agent_answer_reruns_with_every_option_of_the_job(self):
        self.memory["alpha"].update(anchoredShotsOnly=True, opponentAnchors=[anchor(3, RIGHT)])
        queue = {"tasks": [], "checks": [], "visible_ratio": 1.}
        for name, value in (("cached", queue), ("resolve", ([anchor(40, LEFT)], [], [])), ("record", None)):
            mock.patch.object(job_runs.agent_queue, name, return_value=value).start()
        pose = self.track_really()
        answer = self.client.post("/api/videos/alpha/agent", headers=HOST, json={"answers": []})
        self.assertEqual(answer.status_code, 202)
        self.assertFalse(pose.call_args.args[5])
        self.assertEqual(list(pose.call_args.kwargs["opponent_marks"]), [3])

    def test_the_options_of_a_run_are_still_there_after_a_restart(self):
        job = {**self.memory["alpha"], "anchoredShotsOnly": True, "opponentAnchors": [anchor(3, RIGHT)]}
        (self.jobs / "alpha" / "skeleton.moho").write_bytes(b"x")
        job_records.save_meta(job)
        found = job_records.disk_job("alpha")
        self.assertEqual((found["anchoredShotsOnly"], found["opponentAnchors"]), (True, job["opponentAnchors"]))

    def test_adjusting_joints_keeps_the_options_of_the_run(self):
        self.memory["alpha"].update(anchoredShotsOnly=True)
        mock.patch.object(job_runs, "refine_job").start()
        _, code = track_api.start_track("alpha", {"mode": "subject", "jointHints": [
            {"frame": 1, "joint": "neck", "point": [5, 5]}]})
        self.assertEqual((code, self.memory["alpha"]["anchoredShotsOnly"]), (202, True))

    def test_a_pick_by_an_agent_is_the_agents_anchor(self):
        question = self.ask()["questions"][0]
        self.track_really()
        answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": 0, "by": "agent"})
        self.assertEqual(answer.status_code, 202)
        self.assertEqual({a["frame"]: a.get("confirmed") for a in self.memory["alpha"]["subjectAnchors"]},
                         {0: None, 30: "agent"})

    def test_no_pick_while_a_member_is_still_tracking(self):
        question = self.ask()["questions"][0]
        self.memory["beta"]["status"] = "running"
        with mock.patch.object(track_api, "start_track") as track:
            answer = self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": 0})
        self.assertEqual((answer.status_code, track.call_count), (409, 0))

    def test_other_and_bad_input(self):
        question = self.ask()["questions"][0]
        post = lambda body: self.client.post(self.url, headers=HOST, json=body)     # noqa: E731
        self.assertEqual(post({"id": question["id"], "answer": "other"}).get_json()["manual"]["job"], "alpha")
        for body, code in (({"id": question["id"], "answer": True}, 400), ({"id": question["id"], "answer": 7}, 400),
                           ({"id": "../x", "answer": 0}, 409), ([1], 400), ({"answer": 0}, 400)):
            self.assertEqual(post(body).status_code, code, body)
        self.assertEqual(self.client.get(f"/api/scenes/{'c' * 32}/cast", headers=HOST).status_code, 404)

    def test_not_here_closes_the_question(self):
        question = self.ask()["questions"][0]
        self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": "not_here"})
        self.assertEqual([q["member"] for q in self.ask()["questions"]], ["P2"])

    def test_not_here_can_be_taken_back(self):
        question = self.ask()["questions"][0]
        post = lambda body: self.client.post(self.url, headers=HOST, json=body)     # noqa: E731
        post({"id": question["id"], "answer": "not_here"})
        found = self.ask()
        said, = found["notHere"]
        self.assertEqual((said["member"], said["start"], said["end"]), ("P1", 30, 60))
        self.assertEqual(post({"id": said["id"], "answer": "undo"}).get_json(), {"undone": "not_here"})
        self.assertEqual([q["member"] for q in self.ask()["questions"]], ["P1", "P2"])
        self.assertNotIn("notHere", self.ask())
        self.assertEqual(post({"id": said["id"], "answer": "undo"}).status_code, 409)

    def test_not_here_taken_back_is_listed_even_when_nothing_else_is_open(self):
        for question in self.ask()["questions"]:
            self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": "not_here"})
        found = self.ask()
        self.assertEqual((found["questions"], [s["member"] for s in found["notHere"]]), ([], ["P1", "P2"]))

    def test_one_new_mark_opens_a_shot_again_and_an_agents_takes_back_no_persons_word(self):
        cases = (("agent", {**anchor(40, LEFT), "confirmed": "agent"}, [], True),
                 ("agent", {**anchor(40, LEFT), "confirmed": "agent"}, [{**anchor(40, LEFT), "confirmed": "agent"}], False),
                 ("agent", anchor(40, LEFT), [anchor(40, LEFT)], True),
                 ("user", {**anchor(40, LEFT), "confirmed": "agent"}, [], False),
                 ("user", anchor(40, LEFT), [], True))
        for said_by, mark, before, opened in cases:
            with self.subTest(said_by=said_by, mark=mark, before=before):
                question = self.ask()["questions"][0]
                self.client.post(self.url, headers=HOST,
                                 json={"id": question["id"], "answer": "not_here", "by": said_by})
                self.assertEqual(pointing.said_absent(self.scenes, "alpha"), [(30, 60)])
                job_runs.clear_not_here("alpha", [mark], before)
                self.assertEqual(pointing.said_absent(self.scenes, "alpha"), [] if opened else [(30, 60)])
                (self.scenes / f"{SCENE}.cast" / "not-here.json").unlink(missing_ok=True)

    def test_a_shot_where_all_bodies_are_held_stays_listed_for_a_person(self):
        self.memory["beta"]["subjectAnchors"].append({**anchor(30, RIGHT), "confirmed": "agent"})
        deck = self.cast()
        scan = fake_scan({0: [(LEFT, RED), (RIGHT, BLUE)], 1: [(RIGHT, BLUE)]})
        with mock.patch.object(cast.Cast, "shown", {"P1": {}, "P2": {t: RIGHT for t in range(60)}}):
            self.assertEqual(deck.settled(scan), set())
            found = deck.rank(scan)
        self.assertEqual([(q["member"], q.get("taken")) for q in found], [("P1", ["P2"])])

    def test_a_hand_anchor_in_the_shot_clears_not_here(self):
        question = self.ask()["questions"][0]
        self.client.post(self.url, headers=HOST, json={"id": question["id"], "answer": "not_here", "by": "user"})
        self.track_really()
        for name in ("skeleton.moho",):
            (self.jobs / "alpha" / name).write_bytes(b"x")
        job = self.memory["alpha"]
        send = lambda *anchors, **by: track_api.start_track("alpha", {
            "mode": "subject", "anchors": list(anchors),
            "anchorsVersion": request_book.anchors_version(job.get("subjectAnchors") or []), **by})
        refused = send(anchor(0, LEFT), anchor(40, LEFT), by="agent")      # a person said nobody is there
        self.assertEqual(refused[1], 409, refused[0])
        self.assertIn("ask them", refused[0]["error"])
        self.assertIn("notHere", self.ask())
        self.assertEqual(send(anchor(0, LEFT), anchor(45, LEFT), by="user")[1], 202)
        self.assertEqual(job["status"], "complete")
        self.assertNotIn("notHere", self.ask())
        job["subjectAnchors"] = [anchor(0, LEFT)]        # taken away again: the shot is asked, not absent
        self.assertIn(("P1", 1), [(q["member"], q["shot"]) for q in self.ask()["questions"]])

    def test_the_worklist_of_a_job_names_its_open_shots(self):
        self.assertEqual(cast_scanning.cast_entries("beta"), [
            {"scene": SCENE, "member": "P2", "open": 1, "url": self.url}])
        self.memory["beta"]["subjectAnchors"].append(anchor(30, LEFT))
        self.assertEqual(cast_scanning.cast_entries("beta"), [])

    def test_missing_weights_rank_by_colour_and_say_so(self):
        with mock.patch.dict("os.environ", {"CLIP2RIG_CAST_REID": "1"}), \
                mock.patch.object(cast_scanning, "MODELS", self.root), mock.patch.object(job_runs, "MODELS", self.root), mock.patch.object(point_check_api, "MODELS", self.root):
            found = self.ask()
        self.assertEqual((found["status"], found["cues"]), ("ready", ["histogram"]))
        self.assertIn("OSNet", found["note"])


if __name__ == "__main__":
    unittest.main()


class StoredShownTest(Lost):
    """`shown` is worked out once per state of the scene and kept, never past a change of it."""

    def setUp(self):
        super().setUp()
        self.rigs({0: (LEFT, [], PERSONS), 1: (LEFT, [], AUTO)}, {0: (RIGHT, [], PERSONS), 1: (RIGHT, [], AUTO)})
        self.folder = self.scenes / f"{SCENE}.cast"
        self.cast().shown

    def worked_out(self, deck=None):
        with mock.patch.object(ownership, "member_folders", wraps=ownership.member_folders) as told:
            shown = (deck or self.cast()).shown
        return shown, told.call_count

    def test_the_next_reader_takes_it_as_stored(self):
        first = self.cast()
        stored = json.loads((self.folder / cast.SHOWN_FILE).read_text())
        shown, times = self.worked_out()
        self.assertEqual((times, len(shown["P1"]), len(shown["P2"])), (0, 60, 60))
        self.assertEqual(stored["state"], first.state())
        self.assertEqual(shown["P1"][0], LEFT)

    def test_nothing_stored_outlives_a_change(self):
        def not_here():
            self.folder.mkdir(exist_ok=True)
            (self.folder / "not-here.json").write_text(json.dumps({"alpha": [[30, 60]]}))

        def mark():         # in the server's record, before any file says it
            self.memory["beta"]["subjectAnchors"] = [*self.memory["beta"]["subjectAnchors"], anchor(40, LEFT)]

        def rig():
            path = self.jobs / "alpha" / "rig.json"
            data = json.loads(path.read_text())
            data["frames"][5] = {**data["frames"][5], "available": False}
            path.write_text(json.dumps(data))

        def track():
            JobCache(self.jobs / "alpha" / "preview.mp4").save_track({0: [50, 100]}, {t: LEFT for t in range(10)})

        def stored_mark():
            (self.jobs / "beta" / "meta.json").write_text(json.dumps({"subjectAnchors": [anchor(0, RIGHT)]}))

        def another_scene():
            self.add_job("gamma", [anchor(0, LEFT)])
            (self.scenes / f"{'c' * 32}.json").write_text(json.dumps({"id": "c" * 32, "name": "m", "members": [
                {"id": "P1", "job": "alpha", "label": "A"}, {"id": "P2", "job": "gamma", "label": "C"}]}))

        for change in (not_here, mark, rig, track, stored_mark, another_scene):
            with self.subTest(change=change.__name__):
                deck = self.cast()
                deck.shown
                change()
                self.assertEqual(self.worked_out(deck)[1], 1, "the same deck, asked again")
                self.assertEqual(self.worked_out()[1], 0)

    def test_a_new_mark_changes_what_is_asked_within_one_request(self):
        deck = self.cast()
        self.assertEqual(deck.open_shots(), [])
        self.memory["alpha"]["subjectAnchors"] = self.memory["alpha"]["subjectAnchors"][:1]
        self.assertEqual([(q["member"], q["start"]) for q in deck.open_shots()], [("P1", 30)])

    def test_what_could_not_be_told_is_not_kept(self):
        (self.folder / cast.SHOWN_FILE).unlink()
        with mock.patch.object(ownership, "member_folders", side_effect=ownership_rules.OwnershipError("no")):
            self.assertEqual(self.cast().shown, {"P1": None, "P2": None})
        self.assertFalse((self.folder / cast.SHOWN_FILE).exists())

    def test_a_track_read_once_serves_the_whole_list_and_not_past_a_change(self):
        self.memory["alpha"]["subjectAnchors"] = self.memory["alpha"]["subjectAnchors"][:1]
        deck = self.cast()
        with mock.patch.object(cast.claims, "marked", wraps=cast.claims.marked) as read:
            deck.rank(self.scan)
            deck.settled(self.scan)
        mine = [c for c in read.call_args_list if c.args[1] is not None and c.args[0].name == "beta"]
        self.assertLess(len(mine), 6, "not once per body of the list")
        JobCache(self.jobs / "beta" / "preview.mp4").save_track({0: [230, 100]}, {t: RIGHT for t in range(10)})
        deck.open_shots()
        self.assertEqual(sorted(deck._claims_of("beta", self.memory["beta"]["subjectAnchors"])[1][0, 30][1]),
                         list(range(10)))

    def test_a_stored_file_of_another_shape_is_worked_out_again(self):
        path = self.folder / cast.SHOWN_FILE
        state = self.cast().state()
        for wrong in ([], "x", {"state": state}, {"state": state, "shown": []}, {"state": state, "shown": {}},
                      {"state": state, "shown": {"P1": 3, "P2": None}},
                      {"state": state, "shown": {"P1": {"a": LEFT}, "P2": None}},
                      {"state": state, "shown": {"P1": {"0": 5}, "P2": None}}):
            with self.subTest(wrong=wrong):
                path.write_text(json.dumps(wrong))
                shown, times = self.worked_out()
                self.assertEqual((times, len(shown["P1"])), (1, 60))

    def test_the_code_it_is_worked_out_by_is_all_of_the_package(self):
        package = Path(cast.__file__).resolve().parents[1]
        copy = self.root / "package"
        shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__"))
        self.assertEqual(cast.source_digest(copy), cast.SOURCE)
        for name in ("job_cache.py", "tracking/mask_pose.py", "tracking/sam_tracking.py",
                     "tracking/subject_tracking.py", "scenes.py", "interchange/place.py", "pose/head_point.py"):
            with self.subTest(module=name):
                before = cast.source_digest(copy)
                (copy / name).write_text((copy / name).read_text() + "\n# changed\n")
                self.assertNotEqual(cast.source_digest(copy), before)
        before = cast.source_digest(copy)
        (copy / "web" / "question_api.py").write_text("# changed\n")
        self.assertEqual(cast.source_digest(copy), before)

    def test_it_is_worked_out_when_a_run_ends_and_not_by_the_first_visit(self):
        (self.folder / cast.SHOWN_FILE).unlink()
        with mock.patch.multiple(webapp, JOBS=self.jobs, SCENES=self.scenes), mock.patch.multiple(job_records, jobs=self.memory), \
                mock.patch.object(job_records, "has_rig", return_value=True):
            cast_scanning.fill_shown("alpha")
        self.assertEqual(self.worked_out()[1], 0)

    def test_deciding_one_scene_holds_up_no_other(self):
        self.assertIsNot(ownership._lock_of(self.scenes / "one.owned"), ownership._lock_of(self.scenes / "two.owned"))
        self.assertIs(ownership._lock_of(self.scenes / "one.owned"), ownership._lock_of(self.scenes / "one.owned"))


class VideoTurnTest(unittest.TestCase):
    """One scene's video is read at a time, and who somebody waits for reads first."""

    def reader(self, name, owned, unasked=False, hold=None):
        def run():
            with ownership_turns.behind() if unasked else contextlib.nullcontext(), ownership_turns._asking(owned):
                ownership_turns._here.owned = owned
                with ownership_turns._video_turn():
                    self.order.append(name)
                    if hold:
                        hold.wait(10)
        thread = threading.Thread(target=run)
        thread.start()
        self.threads.append(thread)
        time.sleep(.05)         # in the line before the next one comes

    def setUp(self):
        self.order, self.threads, self.release = [], [], threading.Event()
        self.addCleanup(self.release.set)

    def done(self):
        self.release.set()
        for thread in self.threads:
            thread.join(10)
        return self.order

    def test_a_request_reads_before_what_is_decided_behind(self):
        self.reader("first", "a", unasked=True, hold=self.release)
        self.reader("behind", "b", unasked=True)
        self.reader("asked", "c")
        self.assertEqual(self.order, ["first"])
        self.assertEqual(self.done(), ["first", "asked", "behind"])

    def test_a_reading_behind_gives_way_between_its_reads(self):
        def behind():
            with ownership_turns.behind(), ownership_turns._video_turn():
                self.release.wait(10)
                ownership_turns.give_way()
                self.order.append("behind")
        self.threads.append(thread := threading.Thread(target=behind))
        thread.start()
        time.sleep(.05)
        self.reader("asked", "c")
        self.assertEqual(self.order, [])
        self.assertEqual(self.done(), ["asked", "behind"])

    def test_a_scene_somebody_asks_for_is_no_longer_behind(self):
        self.reader("first", "a", hold=self.release)
        self.reader("b behind", "b", unasked=True)
        self.reader("c behind", "c", unasked=True)
        with ownership_turns._asking("c"):
            self.assertEqual(self.order, ["first"])
            self.assertEqual(self.done(), ["first", "c behind", "b behind"])


class FillBehindTest(unittest.TestCase):
    def test_it_waits_while_a_video_is_worked_on_and_stops_when_the_server_leaves(self):
        with mock.patch.object(check_runs, "processing", side_effect=[True, True, False]) as busy, \
                mock.patch.object(cast_scanning, "FILL_PAUSE_SECONDS", 0):
            self.assertTrue(cast_scanning.nothing_else_waits())
            self.assertEqual(busy.call_count, 3)
        leaving = threading.Event()
        leaving.set()
        with mock.patch.object(job_line, "leaving", leaving), mock.patch.object(check_runs, "processing", return_value=True):
            self.assertFalse(cast_scanning.nothing_else_waits())

    def test_it_runs_at_the_lowest_priority_and_behind_every_request(self):
        seen = []

        def fill(job_id, go_on):
            seen.append((job_id, os.getpriority(os.PRIO_PROCESS, threading.get_native_id()),
                         ownership_turns._here.behind, go_on is cast_scanning.nothing_else_waits))

        with mock.patch.object(cast_scanning, "fill_shown", fill):
            thread = threading.Thread(target=cast_scanning.fill_behind, args=("x",))
            thread.start()
            thread.join(10)
        self.assertEqual(seen, [("x", 19, True, True)])

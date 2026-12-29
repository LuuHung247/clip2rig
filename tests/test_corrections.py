"""Corrections add up, are refused when stale, undo exactly and carry between drawings."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import webapp, job_records, job_line, anchor_rules, run_files, job_runs
from clip2rig import worklist
from clip2rig.motion.fixed_bones import fixed_rig, heed_review
from clip2rig.pipeline import EDGES, cleaned_motion, export_rig
from clip2rig.pose import corrections
from clip2rig.pose.joint_hints import apply_hints

HOST = {"Host": "127.0.0.1"}
WIDTH, HEIGHT, COUNT = 320, 240, 24
STAND = {"nose": (160, 50), "neck": (160, 70), "left_shoulder": (180, 72), "right_shoulder": (140, 72),
         "left_elbow": (192, 100), "right_elbow": (128, 100), "left_front_paw": (198, 128),
         "right_front_paw": (122, 128), "pelvis": (160, 135), "left_hip": (174, 136), "right_hip": (146, 136),
         "left_knee": (176, 172), "right_knee": (144, 172), "left_hind_paw": (178, 208),
         "right_hind_paw": (142, 208)}
INFO = {"width": WIDTH, "height": HEIGHT, "frameCount": COUNT, "fps": 24.}


def pose(**moved):
    return {name: {"x": float(x), "y": float(y), "status": "tracked"}
            for name, (x, y) in {**STAND, **moved}.items()}


def reading(count=COUNT):
    """Every frame reads the left wrist in the wrong place."""
    return {"fps": 24., "width": WIDTH, "height": HEIGHT,
            "frames": [{"joints": pose(left_front_paw=(100, 40)), "section": 0} for _ in range(count)]}


def still(indices):
    noise = np.random.default_rng(3).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    return ((index, noise) for index in indices)


def wrist(data, frame):
    return data["frames"][frame]["joints"]["left_front_paw"]


def at(frame, x, y, joint="left_front_paw"):
    return {"frame": frame, "joint": joint, "point": [x, y]}


class MergeTests(unittest.TestCase):
    def test_calls_add_up_replace_by_frame_and_joint_and_remove(self):
        frames = reading()["frames"]
        first = corrections.merge([], [{"frame": 2, "joints": {"left_wrist": [10, 20], "head": "ok"}}], INFO, frames)
        second = corrections.merge(first, [{"frame": 2, "joints": {"left_wrist": [30, 40]}},
                                           {"frame": 9, "joints": {"right_ankle": "hidden"}}], INFO, frames)
        found = {(e["frame"], e["joint"]): e for e in second}
        self.assertEqual(found[2, "left_front_paw"]["point"], [30, 40])
        self.assertEqual(found[2, "nose"], {"frame": 2, "joint": "nose", "ok": True})
        self.assertTrue(found[9, "right_hind_paw"]["hidden"])
        third = corrections.merge(second, [{"frame": 2, "joints": {"head": "remove"}}], INFO, frames)
        self.assertEqual(sorted((e["frame"], e["joint"]) for e in third),
                         [(2, "left_front_paw"), (9, "right_hind_paw")])

    def test_every_joint_of_every_frame_of_a_long_clip_can_be_answered(self):
        count = 1600
        info = {**INFO, "frameCount": count}
        drawings = [{"frame": f, "joints": {name: "ok" for name in STAND}} for f in range(count)]
        self.assertEqual(len(corrections.merge([], drawings, info, reading(count)["frames"])), count * len(STAND))

    def test_ok_on_a_held_copy_means_the_drawing_s_answer(self):
        frames = reading()["frames"]
        first = corrections.merge([], [{"frame": 2, "joints": {"left_wrist": [10, 20]}}], INFO, frames)
        held = [(0, 2), (2, 4), (4, COUNT)]
        found = corrections.merge(first, [{"frame": 3, "joints": {"left_wrist": "ok"}}], INFO, frames, held)
        self.assertEqual([e.get("point", e.get("ok")) for e in found], [[10, 20], True])

    def test_the_order_within_a_call_does_not_matter(self):
        frames = reading()["frames"]
        held = [(0, 2), (2, 5), (5, COUNT)]
        ok = {"frame": 3, "joints": {"left_wrist": "ok"}}
        placed = {"frame": 2, "joints": {"left_wrist": [10, 20]}}
        for drawings in ([ok, placed], [placed, ok]):
            found = corrections.merge([], drawings, INFO, frames, held)
            self.assertEqual([e.get("point", e.get("ok")) for e in found], [[10, 20], True])
        # A point of this call wins over an older one on another copy of the drawing.
        old = corrections.merge([], [{"frame": 2, "joints": {"left_wrist": [1, 1]}}], INFO, frames)
        new = {"frame": 4, "joints": {"left_wrist": [30, 40]}}
        for drawings in ([ok, new], [new, ok]):
            found = corrections.merge(old, drawings, INFO, frames, held)
            self.assertEqual([e.get("point", e.get("ok")) for e in found], [[1, 1], True, [30, 40]])

    def test_undo_steps_keep_only_what_they_changed(self):
        points = [at(f, 1, 1) for f in range(500)]
        store = corrections.replace({"points": [], "history": [], "legacy": False}, points)
        one = store
        for step in range(3):
            changed = sorted([*store["points"][1:], at(600 + step, 2, 2)], key=lambda e: e["frame"])
            store = corrections.replace(store, changed)
        self.assertLess(len(json.dumps(store["history"][1:])), 1000)
        for _ in range(3):
            store = corrections.undo(store)
        self.assertEqual(store["points"], one["points"])

    def test_bad_answers_are_refused(self):
        frames = reading()["frames"]
        for drawings in ([], [{"frame": COUNT, "joints": {}}], [{"frame": 1, "joints": {"tail": [1, 1]}}],
                         [{"frame": 1, "joints": {"head": [WIDTH, 1]}}], [{"frame": 1, "joints": {"head": "maybe"}}],
                         [{"frame": 1, "joints": {"nose": "ok", "head": "ok"}}]):
            with self.assertRaises(ValueError):
                corrections.merge([], drawings, INFO, frames)


class BetweenTests(unittest.TestCase):
    def test_wrong_readings_across_a_skipped_drawing_give_way(self):
        data = reading()
        changed = apply_hints(data, [at(2, 200, 128), at(5, 212, 128)], still)
        self.assertEqual((wrist(data, 2)["x"], wrist(data, 2)["source"]), (200., "review_hint"))
        self.assertEqual((wrist(data, 3)["x"], wrist(data, 3)["source"]), (204., "review_path"))
        self.assertEqual(wrist(data, 3)["status"], "inferred")
        self.assertNotIn("reviewed", data["frames"][3])   # nobody answered it
        self.assertEqual(wrist(data, 12)["x"], 100.)     # beyond them the reading stays
        self.assertGreaterEqual(changed, 2)

    def test_a_long_gap_a_cut_and_an_unsure_frame_are_not_crossed(self):
        data = reading()
        apply_hints(data, [at(2, 200, 128), at(8, 224, 128)], still)
        self.assertEqual(wrist(data, 5)["x"], 100.)
        data = {**reading(), "cuts": [4]}
        apply_hints(data, [at(2, 200, 128), at(5, 212, 128)], still)
        self.assertEqual(wrist(data, 3)["x"], 100.)
        data = reading()
        apply_hints(data, [at(2, 200, 128), at(5, 212, 128),
                           {"frame": 3, "joint": "left_front_paw", "unsure": True}], still)
        self.assertEqual(wrist(data, 4)["x"], 100.)

    def test_an_agreeing_reading_stays(self):
        data = reading()
        data["frames"][3]["joints"]["left_front_paw"].update(x=201., y=128.)
        apply_hints(data, [at(2, 200, 128), at(5, 200, 128)], still)
        self.assertEqual((wrist(data, 3)["x"], wrist(data, 3)["status"]), (201., "tracked"))

    def test_a_held_drawing_gets_one_pose(self):
        data = reading()
        apply_hints(data, [at(2, 200, 128), at(7, 240, 128)], still, [(0, 2), (2, 5), (5, 7), (7, COUNT)])
        self.assertEqual({wrist(data, i)["x"] for i in (2, 3, 4)}, {200.})
        self.assertEqual(len({wrist(data, i)["x"] for i in (5, 6)}), 1)
        self.assertNotEqual(wrist(data, 5)["x"], 100.)

    def test_a_hidden_elbow_lies_between_shoulder_and_wrist(self):
        data = reading()
        for frame in data["frames"]:        # no other drawing shows the bend
            frame["joints"]["left_elbow"]["status"] = "missing"
        apply_hints(data, [at(2, 180, 72, "left_shoulder"), at(2, 200, 128),
                           {"frame": 2, "joint": "left_elbow", "hidden": True}], still)
        elbow = data["frames"][2]["joints"]["left_elbow"]
        # There to be drawn, and no reading: nothing learns from it.
        self.assertEqual((elbow["guess"], elbow["status"], elbow["source"]), ([190., 100.], "missing", "review_hidden"))

    def test_hidden_is_missing_and_the_cleaning_keeps_reviewed_points(self):
        data = {**reading(), "method": "RTMPose-m"}
        apply_hints(data, [at(2, 200, 128), at(5, 200, 128),
                           {"frame": 2, "joint": "right_knee", "hidden": True},
                           {"frame": 5, "joint": "right_knee", "hidden": True}], still)
        self.assertEqual(data["frames"][4]["joints"]["right_knee"]["status"], "missing")
        clean = cleaned_motion(data, 0)
        self.assertEqual((wrist(clean, 4)["x"], wrist(clean, 4)["status"]), (200., "inferred"))
        self.assertEqual(wrist(clean, 2)["status"], "tracked")


class FollowTests(unittest.TestCase):
    def counted(self, data, hints, drawings=None):
        calls = []

        def decode(indices):
            calls.append(list(indices))
            return still(indices)
        apply_hints(data, hints, decode, drawings)
        return calls

    def test_no_picture_is_read_when_no_joint_has_to_be_followed(self):
        self.assertEqual(self.counted(reading(), [at(f, 200, 128) for f in range(0, COUNT, 3)]), [])
        data = reading()      # unread only where the same drawing is answered anyway
        data["frames"][3]["joints"]["left_front_paw"]["status"] = "missing"
        self.assertEqual(self.counted(data, [at(2, 200, 128)], [(0, 2), (2, 4), (4, COUNT)]), [])

    def test_the_video_is_read_once_whatever_the_number_of_answered_frames(self):
        data = reading()
        for frame in data["frames"]:
            frame["joints"]["left_front_paw"]["status"] = "missing"
        calls = self.counted(data, [at(2, 200, 128), at(12, 200, 128), at(20, 200, 128)])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], sorted(set(calls[0])))
        self.assertEqual(wrist(data, 3)["source"], "hint_flow")
        self.assertEqual(wrist(data, 22)["source"], "hint_flow")


class ServedTests(unittest.TestCase):
    def test_reviewed_drawings_are_served_where_they_were_placed(self):
        data = {**reading(), "method": "RTMPose-m", "bones": EDGES}
        # A wrist that swings fast: smoothing and the misread length must not move it.
        hints = [at(f, *point, joint=name) for f, x in ((4, 200), (8, 150), (12, 230))
                 for name, point in {**STAND, "left_front_paw": (x, 128)}.items()]
        apply_hints(data, hints, still)
        rig = fixed_rig(cleaned_motion(data, 3), 3, raw=data, mode="foreshortened")
        for frame, x in ((4, 200), (8, 150), (12, 230)):
            self.assertAlmostEqual(rig["frames"][frame]["joints"]["left_front_paw"]["x"], x, delta=1.)

    def one_wrist(self, x, mode):
        data = {**reading(), "method": "RTMPose-m", "bones": EDGES}
        for frame in data["frames"]:
            frame["joints"]["left_front_paw"].update(x=198., y=128.)
        apply_hints(data, [at(8, x, 100)], still)
        joints = fixed_rig(cleaned_motion(data, 3), 3, raw=data, mode=mode)["frames"][8]["joints"]
        return joints["left_elbow"], joints["left_front_paw"]

    def test_one_corrected_end_is_enough_to_keep_a_bone(self):
        for mode in ("fixed", "foreshortened"):
            elbow, hand = self.one_wrist(220, mode)
            angle = np.degrees(np.arctan2(hand["y"] - elbow["y"], hand["x"] - elbow["x"]))
            self.assertAlmostEqual(angle, 0., delta=1., msg=mode)

    def test_a_point_placed_further_than_the_bone_is_long_is_kept(self):
        _elbow, hand = self.one_wrist(270, "foreshortened")
        self.assertAlmostEqual(hand["x"], 270., delta=1.)
        self.assertAlmostEqual(hand["y"], 100., delta=1.)

    def test_a_reviewed_majority_sets_the_bone_length(self):
        sizes = {"left_knee": np.array([200.] * 4 + [70.] * 12)}
        trusted = {"left_knee": np.ones(16, bool)}
        reviewed = {"left_knee": np.arange(16) >= 4}
        args = sizes, trusted, reviewed, np.ones(16), 95
        self.assertEqual(heed_review({"left_knee": 190.}, *args)["left_knee"], 70.)
        few = {"left_knee": np.arange(16) >= 8}
        self.assertEqual(heed_review({"left_knee": 50.}, sizes, {"left_knee": np.ones(40, bool)}, few,
                                     np.ones(16), 95)["left_knee"], 70.)


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.job = Path(self.folder.name) / "abc"
        self.job.mkdir()
        writer = cv2.VideoWriter(str(self.job / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, (WIDTH, HEIGHT))
        for index in range(COUNT):
            image = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)
            cv2.circle(image, (60 + 8 * (index // 2), 120), 40, (220, 220, 220), -1)   # drawn on twos
            writer.write(image)
        writer.release()
        export_rig(self.job, INFO, [frame["joints"] for frame in reading()["frames"]], "RTMPose-m", [0] * COUNT)
        job = {"id": "abc", "name": "test", "status": "complete", "method": "RTMPose-m", "media": INFO}
        for patch in (mock.patch.object(webapp, "JOBS", Path(self.folder.name)),
                      mock.patch.dict(job_records.jobs, {"abc": job}),
                      mock.patch.object(job_line.executor, "submit", lambda run, *args: run(*args))):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()
        self.url = "/api/videos/abc/corrections"

    def version(self):
        return self.client.get(self.url, headers=HOST).get_json()["version"]

    def send(self, **payload):
        return self.client.post(self.url, json=payload, headers=HOST)

    def test_add_up_stale_and_undo(self):
        automatic = (self.job / "rig.json").read_bytes()
        seen = self.version()
        first = self.send(version=seen, drawings=[{"frame": 4, "joints": {"left_wrist": [200, 128]}}])
        self.assertEqual(first.status_code, 202, first.get_json())
        stale = self.send(version=seen, drawings=[{"frame": 8, "joints": {"head": "ok"}}])
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.get_json()["version"], self.version())
        one, one_version = (self.job / "rig.json").read_bytes(), self.version()
        self.send(version=one_version, drawings=[{"frame": 12, "joints": {"left_wrist": [220, 128]}}])
        self.assertEqual(len(self.client.get(self.url, headers=HOST).get_json()["points"]), 2)
        self.send(version=self.version(), undo=True)
        self.assertEqual(((self.job / "rig.json").read_bytes(), self.version()), (one, one_version))
        self.send(version=one_version, undo=True)
        self.assertEqual(((self.job / "rig.json").read_bytes(), self.version()), (automatic, seen))

    def test_the_old_form_never_wipes_corrections_that_add_up(self):
        track = lambda hints: self.client.post("/api/videos/abc/track", headers=HOST,     # noqa: E731
                                               json={"mode": "subject", "jointHints": hints})
        self.assertEqual(track([at(3, 200, 128)]).status_code, 202)
        self.assertEqual(track([at(5, 200, 128)]).status_code, 202)     # old replaces old
        self.send(version=self.version(), drawings=[{"frame": 9, "joints": {"head": "ok"}}])
        refused = track([])
        self.assertEqual(refused.status_code, 409)
        self.assertIn("corrections", refused.get_json()["error"])

    def points(self):
        return self.client.get(self.url, headers=HOST).get_json()["points"]

    def correct(self, frame, joint="left_wrist", answer=(200, 128)):
        answer = list(answer) if isinstance(answer, tuple) else answer
        return self.send(version=self.version(), drawings=[{"frame": frame, "joints": {joint: answer}}])

    def retracked(self):
        """What a new tracking run leaves in the job folder."""
        export_rig(self.job, INFO, [pose(left_front_paw=(60, 60)) for _ in range(COUNT)], "RTMPose-m", [0] * COUNT)

    def test_a_failure_after_the_rig_is_written_loses_no_point(self):
        with mock.patch.object(run_files, "warm_motion", side_effect=RuntimeError("boom")):
            self.correct(4)
        self.assertEqual([p["frame"] for p in self.points()], [4])
        self.correct(16)
        self.assertEqual([p["frame"] for p in self.points()], [4, 16])
        rig = job_records.review.read_json(self.job / "rig.json")
        self.assertEqual([wrist(rig, f)["x"] for f in (4, 16)], [200., 200.])

    def test_ok_after_a_failed_export_keeps_the_stored_point(self):
        with mock.patch.object(job_runs, "export_rig", side_effect=RuntimeError("boom")):
            self.correct(4)
        self.correct(4, answer="ok")        # rig.json still shows the misreading
        self.assertEqual(self.points()[0]["point"], [200, 128])
        self.assertEqual(wrist(job_records.review.read_json(self.job / "rig.json"), 4)["x"], 200.)

    def test_a_retrack_that_cannot_export_keeps_the_corrections(self):
        self.correct(4)
        bad = [pose(left_front_paw=(float("inf"), 0)) for _ in range(COUNT)]
        with self.assertRaises(ValueError):
            export_rig(self.job, INFO, bad, "RTMPose-m", [0] * COUNT,
                       ready=lambda: anchor_rules.set_aside(job_records.jobs["abc"], self.job))
        self.assertEqual([p["frame"] for p in self.points()], [4])
        self.assertEqual(wrist(job_records.review.read_json(self.job / "rig.json"), 4)["x"], 200.)

    def test_a_guessed_torso_that_cannot_be_shown_is_said(self):
        frames = [pose() for _ in range(COUNT)]
        for joints in frames[8:]:
            for joint in joints.values():
                joint.update(status="missing")
        export_rig(self.job, INFO, frames, "RTMPose-m", [0] * COUNT)
        torso = {name: {"guess": list(STAND[name])} for name in
                 ("left_shoulder", "right_shoulder", "left_hip", "right_hip")}
        sent = self.send(version=self.version(), drawings=[{"frame": 20, "joints": torso}])
        self.assertEqual(sent.status_code, 202, sent.get_json())
        said = next(stage["detail"] for stage in job_records.jobs["abc"]["stages"] if stage["key"] == "refine")
        self.assertIn("No guess is shown on frame 20", said)

    def test_a_chunked_body_over_the_limit_is_cut_off(self):
        body = io.BytesIO(b'{"version": "x", "pad": "' + b"a" * (3 * 1024 * 1024) + b'"}')
        answer = self.client.post(self.url, headers={**HOST, "Transfer-Encoding": "chunked"}, input_stream=body,
                                  content_type="application/json", environ_overrides={"wsgi.input_terminated": True})
        self.assertEqual(answer.status_code, 413)
        self.assertLess(body.tell(), 2.5 * 1024 * 1024)

    def test_points_of_another_reading_are_never_applied(self):
        self.correct(4)
        (self.job / "automatic-rig.json").unlink()      # stopped before they were set aside
        self.retracked()
        self.assertEqual(self.points(), [])
        self.correct(16)
        self.assertEqual([p["frame"] for p in self.points()], [16])
        self.assertEqual(wrist(job_records.review.read_json(self.job / "rig.json"), 4)["x"], 60.)

    def test_a_retrack_sets_corrections_aside_and_says_how_many(self):
        self.correct(4)
        with mock.patch.object(job_runs, "run_job"):
            answer = self.client.post("/api/videos/abc/track", json={"mode": "human"}, headers=HOST)
        self.assertEqual(answer.get_json()["correctionsWillSetAside"], 1)
        job_records.jobs["abc"]["status"] = "complete"
        anchor_rules.set_aside(job_records.jobs["abc"], self.job)
        self.assertFalse((self.job / "automatic-rig.json").exists())
        self.assertNotIn("reviewed", job_records.review.read_json(self.job / "rig.json")["frames"][4])
        self.retracked()
        refused = self.send(version=self.version(), undo=True)
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(self.points(), [])

    def test_the_drawing_cache_follows_the_reading(self):
        self.assertEqual(worklist.drawings(self.job)["drawings"][-1][1], COUNT)
        first = worklist.drawings(self.job)
        export_rig(self.job, INFO, [frame["joints"] for frame in reading()["frames"]], "RTMPose-m",
                   [0] * 5 + [1] * (COUNT - 5))
        self.assertIn(5, [start for start, _end in worklist.drawings(self.job)["drawings"]])
        self.assertNotIn(5, [start for start, _end in first["drawings"]])

    def test_a_frame_without_a_rig_is_refused_by_name(self):
        export_rig(self.job, INFO, [frame["joints"] for frame in reading()["frames"]], "RTMPose-m",
                   [0] * 20 + [None] * 4)
        refused = self.correct(21)
        self.assertEqual(refused.status_code, 400)
        self.assertIn("21", refused.get_json()["error"])
        self.assertEqual(self.correct(4).status_code, 202)

    def test_ok_on_a_missing_joint_is_refused(self):
        frames = reading()["frames"]
        frames[2]["joints"]["left_front_paw"] = {"x": 0., "y": 0., "status": "missing"}
        with self.assertRaisesRegex(ValueError, "missing"):
            corrections.merge([], [{"frame": 2, "joints": {"left_wrist": "ok"}}], INFO, frames)

    def test_worklist_groups_held_drawings_and_draws_them(self):
        found = self.client.get(self.url + "/worklist?mode=all&limit=3", headers=HOST).get_json()
        first = found["drawings"][0]
        self.assertEqual((first["frame"], first["held"]), (0, [0, 1]))
        self.assertIn("left_wrist", first["joints"])
        self.assertEqual(found["total"], COUNT // 2)    # every drawing, held copies once
        picture = self.client.get(first["picture"], headers=HOST)
        self.assertEqual(picture.mimetype, "image/jpeg")
        self.send(version=found["version"], drawings=[{"frame": 0, "joints": {"head": "unsure"}}])
        left = self.client.get(self.url + "/worklist?mode=all", headers=HOST).get_json()
        self.assertEqual(left["total"], found["total"] - 1)
        self.assertNotIn(0, [item["frame"] for item in left["drawings"]])
        self.assertTrue(worklist.drawings(self.job)["drawings"])


if __name__ == "__main__":
    unittest.main()

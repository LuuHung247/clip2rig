"""Two scene members must never sit on the same body (clip2rig/tracking/ownership.py)."""

import gzip
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import webapp, job_records, run_files, motion_docs
from clip2rig.tracking.facing import facing_document
from tools import motion
from clip2rig.pose import head_point
from clip2rig.tracking import ownership, ownership_rules

WIDTH, HEIGHT, COUNT, FPS = 640, 360, 80, 24.
HOST = {"Host": "127.0.0.1"}
SCENE = "b" * 32
# A neutral standing pose around the pelvis, 60 px of torso.
POSE = {"nose": (0, -80), "neck": (0, -60), "pelvis": (0, 0),
        "left_shoulder": (20, -58), "right_shoulder": (-20, -58), "left_elbow": (30, -28),
        "right_elbow": (-30, -28), "left_front_paw": (34, 2), "right_front_paw": (-34, 2),
        "left_hip": (12, 0), "right_hip": (-12, 0), "left_knee": (14, 48), "right_knee": (-14, 48),
        "left_hind_paw": (16, 96), "right_hind_paw": (-16, 96)}
# Another pose for someone holding on to the first: leaning, arms forward.
LEAN = {name: (x - y * .45, y * .9) for name, (x, y) in POSE.items()} | {
    "left_elbow": (-5, -45), "right_elbow": (-25, -40), "left_front_paw": (-40, -55), "right_front_paw": (-55, -45)}
BONES = [["pelvis", "neck"], ["neck", "nose"]] + [
    [a, b] for side in ("left", "right") for a, b in (
        ("neck", f"{side}_shoulder"), (f"{side}_shoulder", f"{side}_elbow"), (f"{side}_elbow", f"{side}_front_paw"),
        ("pelvis", f"{side}_hip"), (f"{side}_hip", f"{side}_knee"), (f"{side}_knee", f"{side}_hind_paw"))]
GREY, BLACK, GREEN = (130, 130, 130), (20, 20, 20), (40, 130, 30)
# torso, thigh, shin colours
WOMAN, SHORTS = (GREY, BLACK, BLACK), (GREY, GREEN, BLACK)


def body(x, y=200, pose=POSE):
    return {name: {"x": float(x + dx), "y": float(y + dy), "status": "tracked"} for name, (dx, dy) in pose.items()}


def rig(where, cuts=()):
    """where(frame) -> joints, or None when the member is not tracked there."""
    frames = []
    for t in range(COUNT):
        joints = where(t)
        state = "tracked" if joints else "unconfirmed"
        if not joints:
            joints = {name: {"x": 0., "y": 0., "status": "missing"} for name in POSE}
        shot = sum(t >= cut for cut in cuts)
        frames.append({"frame": t, "time_seconds": t / FPS, "joints": joints, "section": shot,
                       "subjectPresence": state})
    return {"method": "RTMPose-m + SAM 2.1", "fps": FPS, "width": WIDTH, "height": HEIGHT, "bones": BONES,
            "cuts": list(cuts), "frames": frames}


def anchor(data, frame):
    joint = data["frames"][frame]["joints"]["neck"]
    return frame, (joint["x"], joint["y"] + 20)


def painter(*people):
    """read(indices) drawing each (rig, colours) person where their clean track says."""
    def draw(index):
        image = np.full((HEIGHT, WIDTH, 3), 200, np.uint8)
        for data, (torso, thigh, shin) in people:
            joints = data["frames"][index]["joints"]
            at = {n: (int(j["x"]), int(j["y"])) for n, j in joints.items()}
            corners = [at[n] for n in ("left_shoulder", "right_shoulder", "right_hip", "left_hip")]
            cv2.fillPoly(image, [np.array(corners)], torso)
            for side in ("left", "right"):
                cv2.line(image, at[f"{side}_hip"], at[f"{side}_knee"], thigh, 14)
                cv2.line(image, at[f"{side}_knee"], at[f"{side}_hind_paw"], shin, 14)
        return image

    def read(indices):
        return ((index, draw(index)) for index in indices)
    return read


WOMAN_TRUE = rig(lambda t: body(160 + t))
MAN_TRUE = rig(lambda t: body(460 + t))
READ = painter((WOMAN_TRUE, WOMAN), (MAN_TRUE, SHORTS))


def removed(rigs, anchors, read=READ):
    return ownership_rules.find_removed(rigs, anchors, read)


class ConflictTests(unittest.TestCase):
    def test_member_that_drifted_onto_another_loses_those_frames(self):
        man = rig(lambda t: body(160 + t) if 20 <= t < 50 else body(460 + t))
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 30)], [anchor(man, 70)]])
        self.assertEqual(found, [[], [(20, 50)]])

    def test_reverse_case_the_first_member_is_the_wrong_one(self):
        woman = rig(lambda t: body(460 + t) if 60 <= t < 64 else body(160 + t))
        found = removed([woman, MAN_TRUE], [[anchor(woman, 5)], [anchor(MAN_TRUE, 62)]])
        self.assertEqual(found, [[(60, 64)], []])

    def test_appearance_decides_when_no_anchor_is_inside_the_run(self):
        man = rig(lambda t: body(160 + t) if 20 <= t < 50 else body(460 + t))
        # The wrong member has the nearer anchor: the legs still give it away.
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 2)], [anchor(man, 52)]])
        self.assertEqual(found, [[], [(20, 50)]])

    def test_balanced_evidence_keeps_the_closest_anchor(self):
        # Both arrive by a jump and wear the same: only the anchors are left.
        woman = rig(lambda t: body(300) if 30 <= t < 40 else body(160 + t))
        man = rig(lambda t: body(300) if 30 <= t < 40 else body(460 + t))
        twins = painter((WOMAN_TRUE, WOMAN), (MAN_TRUE, WOMAN))
        found = removed([woman, man], [[anchor(woman, 2)], [anchor(man, 44)]], twins)
        self.assertEqual(found, [[(30, 40)], []])

    def test_swapped_left_and_right_is_still_the_same_body(self):
        def swapped(t):
            joints = body(160 + t)
            for name in [n for n in joints if n.startswith("left_")]:
                other = "right_" + name[5:]
                joints[name], joints[other] = joints[other], joints[name]
            return joints
        man = rig(lambda t: swapped(t) if 20 <= t < 50 else body(460 + t))
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 30)], [anchor(man, 70)]])
        self.assertEqual(found, [[], [(20, 50)]])

    def test_rest_of_the_drift_that_no_longer_overlaps_is_dropped(self):
        def drifting(t):
            if t < 20:
                return body(460 + t)
            if t < 36:
                return body(160 + t)
            if t < 48:
                return body(160 + t + 25, pose=LEAN)  # still on her, but no longer on her rig
            return None if t < 62 else body(460 + t)
        man = rig(drifting)
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 25)], [anchor(man, 5), anchor(man, 70)]])
        self.assertEqual(found, [[], [(20, 48)]])

    def test_own_track_after_the_run_is_kept(self):
        man = rig(lambda t: body(160 + t) if 20 <= t < 36 else body(460 + t))
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 25)], [anchor(man, 5)]])
        self.assertEqual(found, [[], [(20, 36)]])

    def test_flickering_track_loses_only_the_frames_on_the_other_person(self):
        # His rig flickers between himself and her afterimage before it lands on
        # her: the frames on him stay, only the ones wearing her clothes go.
        after = rig(lambda t: body(250 + t))
        own = rig(lambda t: body(340 + t))
        read = painter((WOMAN_TRUE, WOMAN), (after, WOMAN), (own, SHORTS))

        def flicker(t):
            if 30 <= t < 34 or 40 <= t < 44:
                return body(250 + t)
            if 44 <= t < 56:
                return body(160 + t)
            return body(340 + t) if 10 <= t < 44 or t >= 70 else None

        man = rig(flicker)
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 50)], [anchor(man, 75)]], read)
        self.assertEqual(found, [[], [(30, 34), (40, 56)]])

    def test_both_lost_together_ends_the_run(self):
        # A screen transition: both rigs are lost, then both read the other person.
        def woman(t):
            return None if 30 <= t < 34 else body(460 + t) if 34 <= t < 50 else body(160 + t)

        def man(t):
            return None if 30 <= t < 34 else body(160 + t) if 20 <= t < 30 else body(460 + t)
        first, second = rig(woman), rig(man)
        found = removed([first, second], [[anchor(first, 2)], [anchor(second, 70)]])
        self.assertEqual(found, [[(34, 50)], [(20, 30)]])

    def test_tail_ends_where_the_track_changes_size(self):
        def small(x):
            return body(x, pose={name: (dx * .3, dy * .3) for name, (dx, dy) in POSE.items()})

        man = rig(lambda t: body(160 + t) if 20 <= t < 36 else small(160 + t) if 36 <= t < 40
                  else body(460 + t))
        found = removed([WOMAN_TRUE, man], [[anchor(WOMAN_TRUE, 25)], [anchor(man, 5)]])
        self.assertEqual(found, [[], [(20, 36)]])

    def test_grappling_and_crossing_with_distinct_poses_are_left_alone(self):
        holder = rig(lambda t: body(160 + t + 30, pose=LEAN) if 20 <= t < 50 else body(460 + t))
        crossing = rig(lambda t: body(560 - 5 * t, 215, LEAN))
        anchors = [[anchor(WOMAN_TRUE, 5)], [anchor(holder, 5)]]
        self.assertEqual(removed([WOMAN_TRUE, holder], anchors), [[], []])
        self.assertEqual(removed([WOMAN_TRUE, crossing], anchors), [[], []])

    def test_single_member_is_untouched(self):
        self.assertEqual(removed([WOMAN_TRUE], [[anchor(WOMAN_TRUE, 5)]]), [[]])


def lost(*spans, joints=()):
    """A walking man read nowhere in the frame spans, or only in the named joints there."""
    def where(t):
        if not any(a <= t < b for a, b in spans):
            return body(460 + t)
        if not joints:
            return None
        return {name: joint if name in joints else {**joint, "status": "missing"}
                for name, joint in body(460 + t).items()}
    return ownership_rules.Member(rig(where), [])


def tails(member, start=20, end=50):
    return [sorted(track) for track in ownership_rules.tail_tracks(member, start, end)]


BEFORE, AFTER = list(range(20)), list(range(50, COUNT))


class LostEdgeTests(unittest.TestCase):
    """The member that loses a stretch need not be read at its edges."""

    def test_tail_of_a_tracked_edge(self):
        self.assertEqual(tails(lost()), [BEFORE, AFTER])

    def test_no_joints_at_the_first_edge(self):
        self.assertEqual(tails(lost((20, 24))), [BEFORE, AFTER])

    def test_no_joints_at_the_last_edge(self):
        self.assertEqual(tails(lost((46, 50))), [BEFORE, AFTER])

    def test_one_joint_at_the_edges_keeps_the_tail(self):
        self.assertEqual(tails(lost((20, 24), (46, 50), joints=("neck",))), [BEFORE, AFTER])

    def test_lost_for_the_whole_stretch_has_no_tail(self):
        self.assertEqual(tails(lost((20, 50))), [])
        self.assertEqual(tails(lost((20, 50), joints=("neck",))), [])

    def test_a_gap_longer_than_the_limit_ends_the_track(self):
        self.assertEqual(tails(lost((20, 36))), [AFTER])
        # Lost on both sides of an edge: the two parts of the gap count together.
        # GAP_SECONDS is 12 frames here: from the last frame read to the next one.
        self.assertEqual(tails(lost((14, 25))), [list(range(14)), AFTER])
        self.assertEqual(tails(lost((14, 26))), [AFTER])
        self.assertEqual(tails(lost((45, 56))), [BEFORE, list(range(56, COUNT))])
        self.assertEqual(tails(lost((44, 56))), [BEFORE])

    def test_an_anchor_outside_still_vouches_for_a_track(self):
        member = lost((20, 24))
        member.anchors = [5]
        self.assertEqual(tails(member), [AFTER])

    def test_own_track_is_followed_from_the_nearest_tracked_frame(self):
        busy = np.zeros(COUNT, dtype=bool)
        busy[20:50] = True
        for member in (lost((20, 24), (46, 50)), lost((20, 24), (46, 50), joints=("neck",))):
            self.assertTrue(ownership_rules.continues(member, busy, 20, 50))
        self.assertFalse(ownership_rules.continues(lost((20, 50)), busy, 20, 50))
        self.assertFalse(ownership_rules.continues(lost((20, 50), joints=("neck",)), busy, 20, 50))

    def test_a_run_that_starts_where_the_loser_is_lost_is_decided(self):
        def woman(t):
            return None if 32 <= t < 35 else body(160 + t)

        def man(t):
            if 32 <= t < 37:
                return None
            return body(160 + t) if 20 <= t < 50 else body(460 + t)
        rigs = [rig(woman), rig(man)]
        found = removed(rigs, [[anchor(rigs[0], 30)], [anchor(rigs[1], 70)]])
        hidden = {t for start, end in found[1] for t in range(start, end)}
        self.assertEqual(found[0], [])
        self.assertEqual(hidden - set(range(32, 37)), set(range(20, 32)) | set(range(37, 50)))


class Scene(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        # A 3 frame run is short enough for the cleanup to bridge, unless the mask prevents it.
        man = rig(lambda t: body(160 + t) if t in (20, 21, 22) or 40 <= t < 50 else body(460 + t))
        for job_id, data, marks in (("woman", WOMAN_TRUE, (45, 21)), ("man", man, (70,))):
            folder = self.jobs / job_id
            folder.mkdir(parents=True)
            (folder / "rig.json").write_text(json.dumps(data))
            anchors = [{"frame": frame, "points": [list(point)]} for frame, point in (anchor(data, m) for m in marks)]
            (folder / "meta.json").write_text(json.dumps({"subjectAnchors": anchors}))
        self.scene = {"id": SCENE, "name": "Zoë", "members": [
            {"id": "P1", "job": "woman", "label": "Zoë"}, {"id": "P2", "job": "man", "label": "Björn"}]}
        self.scenes.mkdir()
        (self.scenes / f"{SCENE}.json").write_text(json.dumps(self.scene))

    def folders(self, scene=None):
        return ownership.member_folders(self.scenes, self.jobs, scene or self.scene)

    def frames(self, folder):
        return json.loads((folder / "rig.json").read_text())["frames"]

    def film(self, job_id, read=READ):
        path = self.jobs / job_id / "preview.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (WIDTH, HEIGHT))
        for _index, frame in read(range(COUNT)):
            writer.write(frame)
        writer.release()
        return path


HIDDEN = [20, 21, 22, *range(40, 50)]


class CacheTests(Scene):
    def test_masked_copy_hides_frames_and_job_files_are_not_rewritten(self):
        before = {j: (self.jobs / j / "rig.json").read_bytes() for j in ("woman", "man")}
        folders = self.folders()
        self.assertEqual(folders["P1"], self.jobs / "woman")
        self.assertNotEqual(folders["P2"], self.jobs / "man")
        hidden = [t for t, f in enumerate(self.frames(folders["P2"])) if f.get("available") is False]
        self.assertEqual(hidden, HIDDEN)
        self.assertEqual(before, {j: (self.jobs / j / "rig.json").read_bytes() for j in before})

    def test_masked_copy_keeps_the_head_marks_of_its_job(self):
        marks = [{"ears": [10. + t, 20.]} for t in range(COUNT)]
        (self.jobs / "man" / head_point.FILE).write_text(json.dumps(marks))
        copy = self.folders()["P2"]
        self.assertNotEqual(copy, self.jobs / "man")
        found = head_point.read_raw(copy / "rig.json")["frames"]
        self.assertEqual([frame.get("headMarks") for frame in found], marks)

    def test_masked_copy_keeps_marks_that_only_the_diagnostics_hold(self):
        diag = self.jobs / "man" / "diag"
        diag.mkdir()
        reading = {"nose": [5., 6., .9], "left_ear": [1., 2., .9], "right_ear": [3., 4., .9]}
        with gzip.open(diag / "frames.jsonl.gz", "wt", encoding="utf-8") as rows:
            rows.write(json.dumps({"frame": 30, "rtmpose": [reading]}) + "\n")
        found = head_point.read_raw(self.folders()["P2"] / "rig.json")["frames"]
        self.assertEqual(found[30]["headMarks"], {"ears": [2., 3.], "nose": [5., 6.]})
        self.assertNotIn("headMarks", found[31])

    def test_computed_once_and_again_when_a_rig_changes(self):
        with mock.patch.object(ownership_rules, "decisions", wraps=ownership_rules.decisions) as find:
            self.folders()
            self.folders()
            self.assertEqual(find.call_count, 1)
            path = self.jobs / "man" / "rig.json"
            path.write_text(json.dumps(MAN_TRUE))
            stamp = path.stat().st_mtime_ns + 10**9
            os.utime(path, ns=(stamp, stamp))
            self.assertEqual(self.folders()["P2"], self.jobs / "man")
            self.assertEqual(find.call_count, 2)

    def test_a_moved_checkout_keeps_its_decision(self):
        self.film("woman")
        with mock.patch.object(ownership_rules, "decisions", wraps=ownership_rules.decisions) as find:
            self.folders()
            moved = self.root / "moved"
            moved.mkdir()
            self.jobs, self.scenes = self.jobs.rename(moved / "jobs"), self.scenes.rename(moved / "scenes")
            self.folders()
            self.assertEqual(find.call_count, 1)

    def test_broken_cache_and_lost_copy_are_rebuilt(self):
        copy = self.folders()["P2"] / "rig.json"
        copy.unlink()
        self.assertEqual(self.folders()["P2"], copy.parent)
        self.assertTrue(copy.is_file())
        cache = self.scenes / f"{SCENE}.owned" / ownership.CACHE_FILE
        cache.write_text("{broken")
        with self.assertLogs(ownership.log, "WARNING"):
            self.assertNotEqual(self.folders()["P2"], self.jobs / "man")

    def test_without_video_a_mark_inside_the_stretch_still_splits_the_bodies(self):
        with self.assertNoLogs(ownership.log, "WARNING"):
            self.assertNotEqual(self.folders()["P2"], self.jobs / "man")

    def test_unreadable_member_fails_instead_of_serving_unfiltered(self):
        (self.jobs / "woman" / "rig.json").write_text("{broken")
        with self.assertLogs(ownership.log, "ERROR"), self.assertRaises(ownership_rules.OwnershipError):
            self.folders()

    def test_single_member_scene_uses_the_job_folder(self):
        alone = {**self.scene, "members": self.scene["members"][1:]}
        self.assertEqual(self.folders(alone), {"P2": self.jobs / "man"})


class UndecidedTests(Scene):
    """Both marks lie outside the shared stretches, so only the picture can tell."""

    def setUp(self):
        super().setUp()
        self.mark("woman", 5)

    def mark(self, job_id, *frames):
        data = json.loads((self.jobs / job_id / "rig.json").read_text())
        anchors = [{"frame": f, "points": [list(anchor(data, f)[1])]} for f in frames]
        (self.jobs / job_id / "meta.json").write_text(json.dumps({"subjectAnchors": anchors}))

    def hidden(self, folders, pid):
        return [t for t, f in enumerate(self.frames(folders[pid])) if f.get("available") is False]

    @property
    def cache(self):
        return self.scenes / f"{SCENE}.owned" / ownership.CACHE_FILE

    def test_the_video_of_any_member_is_used(self):
        self.film("man")        # the first member has none
        folders = self.folders()
        self.assertEqual((self.hidden(folders, "P1"), self.hidden(folders, "P2")), ([], HIDDEN))
        self.assertEqual(json.loads(self.cache.read_text())["undecided"], [])

    def test_without_video_nobody_is_chosen_and_nothing_is_stored(self):
        with self.assertLogs(ownership.log, "WARNING") as logs:
            folders = self.folders()
        self.assertIn("no video", "".join(logs.output))
        for pid in ("P1", "P2"):
            self.assertEqual(self.hidden(folders, pid), HIDDEN, pid)
            reason = self.frames(folders[pid])[21]["unavailableReason"]
            self.assertIn("P1 hay P2", reason)
        self.assertFalse(self.cache.exists())
        with mock.patch.object(ownership_rules, "decisions", side_effect=AssertionError("decided again")):
            self.assertEqual(self.folders(), folders)

    def test_without_video_a_stored_decision_of_the_same_rigs_stays(self):
        video = self.film("woman")
        first = self.folders()
        stored = self.cache.read_bytes()
        video.unlink()
        with self.assertLogs(ownership.log, "WARNING"):
            self.assertEqual(self.folders(), first)
        self.assertEqual(self.hidden(first, "P1"), [])
        self.assertEqual(self.cache.read_bytes(), stored)

    def test_without_video_new_marks_do_not_replace_the_stored_decision(self):
        video = self.film("woman")
        first = self.folders()
        stored, copy = self.cache.read_bytes(), (first["P2"] / "rig.json").read_bytes()
        video.unlink()
        self.mark("man", 45)        # inside the second stretch: it is his by the mark
        stamp = (self.jobs / "man" / "meta.json").stat().st_mtime_ns + 10**9
        os.utime(self.jobs / "man" / "meta.json", ns=(stamp, stamp))
        with self.assertLogs(ownership.log, "WARNING"):
            folders = self.folders()
        self.assertEqual(self.hidden(folders, "P1"), list(range(20, 23)) + list(range(40, 50)))
        self.assertEqual(self.hidden(folders, "P2"), [20, 21, 22])
        self.assertEqual(self.cache.read_bytes(), stored)
        self.assertEqual((first["P2"] / "rig.json").read_bytes(), copy)

    def test_a_picture_that_does_not_tell_them_apart_leaves_it_undecided(self):
        # One costume on both, both arrive by a jump, both marks as far away.
        woman = rig(lambda t: body(300) if 30 <= t < 40 else body(160 + t))
        man = rig(lambda t: body(300) if 30 <= t < 40 else body(460 + t))
        twins = painter((WOMAN_TRUE, WOMAN), (MAN_TRUE, WOMAN))
        marks = [[anchor(woman, 20)], [anchor(man, 49)]]
        hidden, undecided, _complete = ownership_rules.decisions([woman, man], marks, twins)
        self.assertEqual(hidden, [[(30, 40)], [(30, 40)]])
        self.assertEqual(undecided, [(0, 1, 30, 40)])

    def test_a_third_member_loses_to_one_whose_own_stretch_is_undecided(self):
        # Three on one body. The first two cannot be told apart; the third wears other colours.
        first = rig(lambda t: body(300) if 30 <= t < 40 else body(160 + t))
        second = rig(lambda t: body(300) if 30 <= t < 40 else body(460 + t))
        third = rig(lambda t: body(300) if 30 <= t < 40 else body(300 + t, 40))
        picture = painter((WOMAN_TRUE, WOMAN), (MAN_TRUE, WOMAN), (rig(lambda t: body(300 + t, 40)), SHORTS),
                          (rig(lambda t: body(300)), WOMAN))
        marks = [[anchor(first, 20)], [anchor(second, 49)], [anchor(third, 70)]]
        hidden, undecided, _complete = ownership_rules.decisions([first, second, third], marks, picture)
        self.assertIn((0, 1, 30, 40), undecided)
        self.assertEqual(hidden[2], [(30, 40)])

    def test_two_tracks_that_both_lead_in_are_not_a_win_for_the_first(self):
        woman = rig(lambda t: body(300 if 30 <= t < 40 else 270))
        man = rig(lambda t: body(300 if 30 <= t < 40 else 330))
        twins = painter((rig(lambda t: body(270)), WOMAN), (rig(lambda t: body(330)), WOMAN))
        marks = [[anchor(woman, 20)], [anchor(man, 49)]]
        members = [ownership_rules.Member(data, own) for data, own in zip((woman, man), marks)]
        busy = [np.zeros(COUNT, dtype=bool) for _ in members]
        for flags in busy:
            flags[30:40] = True
        self.assertTrue(all(ownership_rules.continues(m, flags, 30, 40) for m, flags in zip(members, busy)))
        hidden, undecided, _complete = ownership_rules.decisions([woman, man], marks, twins)
        self.assertEqual((hidden, undecided), ([[(30, 40)], [(30, 40)]], [(0, 1, 30, 40)]))

    def test_frames_the_video_does_not_give_are_not_a_video(self):
        for given in (0, 30):       # a file that opens and holds nothing, and one that stops early
            with self.subTest(given=given):
                read = lambda indices: ((i, frame) for i, frame in READ(indices) if i < given)
                marks = [[anchor(WOMAN_TRUE, 2)], [anchor(MAN_TRUE, 52)]]
                man = rig(lambda t: body(160 + t) if 40 <= t < 50 else body(460 + t))
                hidden, undecided, complete = ownership_rules.decisions([WOMAN_TRUE, man], marks, read)
                self.assertEqual((hidden, undecided, complete),
                                 ([[(40, 50)], [(40, 50)]], [(0, 1, 40, 50)], False))

    def test_a_video_that_stops_early_stores_nothing_and_another_member_s_is_preferred(self):
        short = self.film("woman", lambda indices: READ(range(10)))
        with self.assertLogs(ownership.log, "WARNING"):
            self.folders()
        self.assertFalse(self.cache.exists())
        self.film("man")
        os.utime(short, ns=(short.stat().st_mtime_ns + 10**9,) * 2)
        folders = self.folders()
        self.assertEqual((self.hidden(folders, "P1"), self.hidden(folders, "P2")), ([], HIDDEN))
        self.assertTrue(self.cache.exists())

    def test_a_stored_decision_of_other_rigs_is_not_served(self):
        video = self.film("woman")
        first = self.folders()
        video.unlink()
        rig_file = self.jobs / "man" / "rig.json"
        rig_file.write_text(rig_file.read_text() + " ")
        os.utime(rig_file, ns=(rig_file.stat().st_mtime_ns + 10**9,) * 2)
        with self.assertLogs(ownership.log, "WARNING"):
            self.assertNotEqual(self.folders(), first)

    def test_a_file_that_opens_and_gives_no_frame_is_not_a_video(self):
        for job_id in ("woman", "man"):
            self.film(job_id)
        real = ownership.VideoFrames.__call__

        def broken(video, indices):
            return iter(()) if video.path.parent.name == "woman" else real(video, indices)
        with mock.patch.object(ownership.VideoFrames, "__call__", broken):
            found = ownership.scene_video([self.jobs / "woman", self.jobs / "man"])
            self.assertEqual(found.path.parent.name, "man")
            self.assertIsNone(ownership.scene_video([self.jobs / "woman"]))

    def test_a_stored_decision_made_without_the_picture_is_not_kept(self):
        video = self.film("woman")
        self.folders()
        saved = json.loads(self.cache.read_text())
        del saved["sighted"]        # as an older rule stored it
        self.cache.write_text(json.dumps(saved))
        video.unlink()
        with self.assertLogs(ownership.log, "WARNING"):
            folders = self.folders()
        self.assertEqual((self.hidden(folders, "P1"), self.hidden(folders, "P2")), (HIDDEN, HIDDEN))

    def test_a_rewritten_meta_with_the_same_marks_keeps_the_stored_decision(self):
        video = self.film("woman")
        first = self.folders()
        video.unlink()
        meta = self.jobs / "man" / "meta.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "name": "renamed"}))
        os.utime(meta, ns=(meta.stat().st_mtime_ns + 10**9,) * 2)
        with self.assertLogs(ownership.log, "WARNING"):
            self.assertEqual(self.folders(), first)

    def test_a_third_member_is_still_compared_with_an_undecided_body(self):
        stray = rig(lambda t: body(160 + t) if 40 <= t < 50 else body(300 + t, 40))
        other = rig(lambda t: body(160 + t) if 40 <= t < 50 else body(460 + t))
        marks = [[anchor(WOMAN_TRUE, 30)], [anchor(other, 59)], [anchor(stray, 45)]]
        hidden = removed([WOMAN_TRUE, other, stray], marks, lambda _indices: [])
        self.assertEqual(hidden, [[(40, 50)], [(40, 50)], []])


MARKS = {"person": {}, "agent": {"confirmed": "agent"}, "auto": {"auto": True}}
DRIFT = list(range(20, 50))


class TrustLevelTests(Scene):
    """The man's track sits on the woman for DRIFT, and an anchor of his says
    that body is his. She is marked elsewhere in the same shot."""

    def hidden(self, hers, his):
        """hers and his are [(frame, level)]."""
        man = rig(lambda t: body(160 + t) if 20 <= t < 50 else body(460 + t))
        for job_id, data, marks in (("woman", WOMAN_TRUE, hers), ("man", man, his)):
            anchors = [{"frame": f, "points": [list(anchor(data, f)[1])], **MARKS[level]} for f, level in marks]
            (self.jobs / job_id / "rig.json").write_text(json.dumps(data))
            (self.jobs / job_id / "meta.json").write_text(json.dumps({"subjectAnchors": anchors}))
        self.film("woman")
        folders = self.folders()
        return {name: [t for t, f in enumerate(self.frames(folders[pid])) if f.get("available") is False]
                for name, pid in (("woman", "P1"), ("man", "P2"))}

    def pair(self, hers, his):
        return self.hidden([(5, hers)], [(30, his), (70, his)])

    def test_every_pair_of_levels(self):
        his, hers = {"woman": DRIFT, "man": []}, {"woman": [], "man": DRIFT}
        for levels, wanted in (
                # the higher level of the two wins
                (("person", "agent"), hers), (("agent", "person"), his),
                # equal: the anchor inside the stretch decides, as before
                (("person", "person"), his), (("agent", "agent"), his),
                # an automatic anchor says nothing: a person's or an agent's beats it
                (("auto", "person"), his), (("auto", "agent"), his),
                (("person", "auto"), hers), (("agent", "auto"), hers)):
            with self.subTest(woman=levels[0], man=levels[1]):
                self.assertEqual(self.pair(*levels), wanted)

    def test_a_clip_marked_by_agents_alone_is_decided_as_one_marked_by_a_person(self):
        self.assertEqual(self.pair("agent", "agent"), self.pair("person", "person"))

    def test_a_wrong_ok_beside_the_users_own_anchor_takes_no_body(self):
        found = self.hidden([(5, "person")], [(30, "agent"), (70, "person")])
        self.assertEqual(found, {"woman": [], "man": DRIFT})


class VideoTests(unittest.TestCase):
    def test_reads_exactly_the_asked_frames_shrunk(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preview.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (1280, 720))
            for t in range(90):
                writer.write(np.full((720, 1280, 3), 40 + t * 2, np.uint8))
            writer.release()
            with mock.patch.object(ownership, "FRAME_WIDTH", 640):
                video = ownership.VideoFrames(path)
            got = dict(video([3, 40, 41, 88]))
            self.assertEqual(sorted(got), [3, 40, 41, 88])
            for t, frame in got.items():
                self.assertEqual(frame.shape[:2], (360, 640))
                self.assertAlmostEqual(float(frame.mean()), 40 + t * 2, delta=4)
            with self.assertLogs(ownership.log, "WARNING"):
                self.assertEqual([t for t, _frame in video([89, 95])], [89])


class ServedTests(Scene):
    def setUp(self):
        super().setUp()
        memory = {j: {"id": j, "name": f"{j}.mp4", "status": "complete",
                      "media": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frameCount": COUNT}}
                  for j in ("woman", "man")}
        for patch in (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                      mock.patch.dict(job_records.jobs, memory, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()

    def fetch(self, path):
        response = self.client.get(path, headers=HOST)
        self.addCleanup(response.close)
        return response

    def get(self, path):
        response = self.fetch(path)
        self.assertEqual(response.status_code, 200, response.data[:300])
        return json.loads(response.data)

    def shown(self, frames):
        return [frames[t].get("available", True) for t in (10, 21, 45, 70)]

    def test_scene_view_points_at_rigs_without_the_other_persons_frames(self):
        view = self.get(f"/api/scenes/{SCENE}")
        for query in ("", "?smooth=3", "?fixed=1"):
            man = self.get(view["members"][1]["rigUrl"] + query)
            self.assertEqual(self.shown(man["frames"]), [True, False, False, True], query)
            woman = self.get(view["members"][0]["rigUrl"] + query)
            self.assertEqual(self.shown(woman["frames"]), [True, True, True, True], query)

    def test_scene_export_hides_the_frames_too(self):
        for query in ("", "&member=P2"):
            document = self.get(f"/api/scenes/{SCENE}/motion/export?format=json{query}")
            man = document["characters"][-1]
            self.assertEqual([man["present"][t] for t in (10, 21, 45, 70)], [True, False, False, True], query)

    def test_an_undecided_stretch_says_why_in_the_app_and_the_command_line(self):
        data = json.loads((self.jobs / "woman" / "rig.json").read_text())
        marks = [{"frame": 5, "points": [list(anchor(data, 5)[1])]}]
        (self.jobs / "woman" / "meta.json").write_text(json.dumps({"subjectAnchors": marks}))
        view = self.get(f"/api/scenes/{SCENE}")
        for member in view["members"]:
            for query in ("", "?smooth=3", "?fixed=1"):
                frame = self.get(member["rigUrl"] + query)["frames"][45]
                self.assertIn("P1 hay P2", frame.get("unavailableReason", ""), query)
        with mock.patch.object(motion, "JOBS", self.jobs), mock.patch.object(motion, "SCENES", self.scenes), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as said:
            motion.resolve(SCENE)
        self.assertEqual(said.getvalue().count("P1 hay P2"), 1)

    def test_an_export_and_its_check_say_which_stretches_were_hidden(self):
        data = json.loads((self.jobs / "woman" / "rig.json").read_text())
        marks = [{"frame": 5, "points": [list(anchor(data, 5)[1])]}]
        (self.jobs / "woman" / "meta.json").write_text(json.dumps({"subjectAnchors": marks}))
        response = self.fetch(f"/api/scenes/{SCENE}/motion/export?format=json")
        said = json.loads(response.headers["X-Rig-Hidden-Frames"])
        response.close()
        self.assertEqual({(g["person"], g["start"], g["end"]) for g in said},
                         {(p, s, e) for p in ("P1", "P2") for s, e in ((20, 22), (40, 49))})
        self.assertTrue(all("reason" not in g for g in said))
        checked = self.get(f"/api/scenes/{SCENE}/motion/quality")
        self.assertEqual([{k: g[k] for k in ("person", "start", "end")} for g in checked["hidden"]], said)
        self.assertTrue(all("P1 hay P2" in g["reason"] for g in checked["hidden"]))
        self.assertEqual(run_files.quality.summary(checked)["hidden"], checked["hidden"])
        self.assertEqual(checked["fps"], WOMAN_TRUE["fps"])     # no check has run yet

    def test_failed_ownership_is_an_error_not_two_rigs_on_one_person(self):
        (self.jobs / "woman" / "rig.json").write_text("{broken")
        with self.assertLogs(ownership.log, "ERROR"):
            response = self.fetch(f"/api/scenes/{SCENE}/members/P2/rig")
        self.assertEqual(response.status_code, 500)
        self.assertIn("error", response.get_json())

    def test_unknown_member_is_not_found(self):
        self.assertEqual(self.fetch(f"/api/scenes/{SCENE}/members/P9/rig").status_code, 404)


class HiddenCopyTest(unittest.TestCase):
    """The copy of a job's rig that its downloads read while it is out of date."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name) / "alpha"
        self.job.mkdir()
        self.write(100)
        (self.job / head_point.FILE).write_text(json.dumps([{"nose": [1, 2]}] * 60))
        self.anchors = [{"frame": 40, "points": [[100., 100.]], "overruled": "P2"}]

    def write(self, x):
        frames = [{"frame": t, "joints": body(x, 100), "section": int(t >= 30), "facing": 90.}
                  for t in range(60)]
        (self.job / "rig.json").write_text(json.dumps({"fps": 10., "width": 320, "height": 200,
                                                       "bones": BONES, "cuts": [30], "frames": frames}))

    def read(self):
        folder = ownership.shown_folder(self.job, self.anchors)
        return folder, json.loads((folder / "rig.json").read_text())["frames"]

    def test_only_the_overruled_shot_is_hidden_with_its_facing_and_the_head_marks_go_along(self):
        folder, frames = self.read()
        source = json.loads((self.job / "rig.json").read_text())["frames"]
        self.assertEqual(frames[:30], source[:30])
        for frame in frames[30:]:
            self.assertEqual((frame["available"], "facing" in frame, "P2" in frame["unavailableReason"]),
                             (False, False, True))
        self.assertEqual(json.loads((folder / head_point.FILE).read_text())[0], {"nose": [1, 2]})
        runs = facing_document(frames, 10., [30])["runs"]
        self.assertEqual(max(run["end"] for run in runs), 30)

    def test_the_copy_follows_the_job(self):
        self.read()
        self.write(150)
        self.assertEqual(self.read()[1][0]["joints"], body(150, 100))
        self.anchors = [{"frame": 0, "points": [[100., 100.]], "overruled": "P2"}]
        frames = self.read()[1]
        self.assertEqual((frames[0]["available"], "available" in frames[40]), (False, False))

    def test_a_job_that_is_not_out_of_date_is_read_as_it_is(self):
        (self.job / "meta.json").write_text(json.dumps({"subjectAnchors": [{"frame": 40, "points": [[1, 1]]}]}))
        self.assertEqual(ownership.shown_folder(self.job), self.job)
        (self.job / "meta.json").write_text(json.dumps({"subjectAnchors": self.anchors}))
        self.assertEqual(ownership.shown_folder(self.job), self.job / "overruled")

    def test_the_command_line_export_reads_what_the_app_serves(self):
        (self.job / "meta.json").write_text(json.dumps({"subjectAnchors": self.anchors}))
        with mock.patch.object(motion, "JOBS", self.job.parent), \
                mock.patch.object(motion, "SCENES", self.job.parent / "scenes"):
            members, _camera, _name = motion.resolve("alpha")
        self.assertEqual(members[0][2], self.job / "overruled")

    def test_one_job_is_labelled_alike_by_the_command_line_and_the_app(self):
        (self.job / "meta.json").write_text(json.dumps({"name": "dance.mp4", "subjectAnchors": []}))
        with mock.patch.object(motion, "JOBS", self.job.parent), \
                mock.patch.object(motion, "SCENES", self.job.parent / "scenes"):
            members, _camera, name = motion.resolve("alpha")
        job = {"id": "alpha", "name": "dance.mp4", "status": "complete", "subjectAnchors": []}
        with mock.patch.object(webapp, "JOBS", self.job.parent), mock.patch.object(job_records, "jobs", {"alpha": job}), \
                mock.patch.object(webapp, "SCENES", self.job.parent / "scenes"), \
                mock.patch.object(webapp, "SAFE_ID", re.compile("alpha")):
            served = motion_docs.job_motion("alpha")
        self.assertEqual((members[0][:2], name), (served["members"][0][:2], served["name"]))
        self.assertEqual(name, "dance")


if __name__ == "__main__":
    unittest.main()

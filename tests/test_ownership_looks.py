"""A scene decided again reads of its video only the looks of what changed."""

import gzip
import json
import logging
import os
import random
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.pose import head_point
from clip2rig.tracking import ownership, ownership_looks, ownership_rules
from tests.test_ownership import COUNT, READ, Scene


class KeptLooksTests(Scene):
    def setUp(self):
        super().setUp()
        for job in ("woman", "man"):
            self.film(job)
        self.asked = []
        read = ownership.VideoFrames.__call__

        def counted(video, indices):
            self.asked.append(list(indices))
            return read(video, indices)

        patch = mock.patch.object(ownership.VideoFrames, "__call__", counted)
        patch.start()
        self.addCleanup(patch.stop)

    def decided(self):
        """(the frames read for the looks, the stored decision) of deciding the scene once more."""
        self.asked.clear()
        meta = self.jobs / "man" / "meta.json"      # as an answer does: the same rigs, the scene decides again
        found = meta.stat()
        os.utime(meta, ns=(found.st_atime_ns, found.st_mtime_ns + 1_000_000))
        self.folders()
        saved = json.loads((self.scenes / f"{self.scene['id']}.owned" / ownership.CACHE_FILE).read_text())
        frames = sum(len(indices) for indices in self.asked if indices != [0])      # [0]: is there a video
        return frames, (saved["removed"], saved["undecided"])

    def test_nothing_is_read_again_when_no_pose_changed(self):
        first, decision = self.decided()
        self.assertGreater(first, 0)
        self.assertEqual(self.decided(), (0, decision))
        (self.scenes / f"{self.scene['id']}.owned" / ownership_looks.FILE).write_bytes(b"damaged")
        self.assertEqual(self.decided(), (first, decision))

    def test_a_changed_pose_is_read_again(self):
        first, _ = self.decided()
        path = self.jobs / "man" / "rig.json"
        data = json.loads(path.read_text())
        for frame in data["frames"]:
            for joint in frame["joints"].values():
                joint["x"] += 1
        path.write_text(json.dumps(data))
        again = self.decided()[0]
        self.assertGreater(again, 0)
        self.assertEqual(self.decided()[0], 0)

    def test_another_video_is_read_again(self):
        first, decision = self.decided()
        for job in ("woman", "man"):
            self.film(job, lambda indices: ((i, 255 - frame) for i, frame in READ(indices)))
        self.assertEqual(self.decided()[0], first)


class KeptTests(Scene):
    def test_a_look_not_used_this_time_is_kept_while_the_pose_is_a_member_s(self):
        video = ownership.VideoFrames(self.film("man"))
        data = json.loads((self.jobs / "man" / "rig.json").read_text())
        member = ownership_rules.Member(data, [])
        first, second = [t for t in range(COUNT) if member.tracked[t]][:2]
        kept = ownership_looks.KeptLooks(self.root / "owned", video)
        for t in (first, second):
            kept.get(member, t)
            kept.put(member, t, {})
        kept.save()
        kept = ownership_looks.KeptLooks(self.root / "owned", video)
        self.assertEqual(kept.get(member, first), {})
        kept.save()
        self.assertEqual(ownership_looks.KeptLooks(self.root / "owned", video).get(member, second), {})
        moved = ownership_rules.Member(data, [])
        moved.points = moved.points + 1
        kept = ownership_looks.KeptLooks(self.root / "owned", video)
        self.assertIsNone(kept.get(moved, first))
        kept.put(moved, first, {})
        kept.save()     # neither old pose is a member's any more
        self.assertIsNone(ownership_looks.KeptLooks(self.root / "owned", video).get(member, second))


class HeadMarksTests(Scene):
    def test_head_marks_are_noted_for_the_code_that_decides_them_and_not_for_the_web_layer(self):
        package = self.root / "package"
        for name in ("tracking/ownership.py", "web/head_api.py"):
            (package / name).parent.mkdir(parents=True, exist_ok=True)
            (package / name).write_text("a = 1\n")
        before = ownership_looks.source_digest(package)
        (package / "web/head_api.py").write_text("a = 2\n")
        self.assertEqual(ownership_looks.source_digest(package), before)
        (package / "tracking/ownership.py").write_text("a = 2\n")
        self.assertNotEqual(ownership_looks.source_digest(package), before)
        real = Path(ownership_looks.__file__).resolve().parents[1]
        self.assertEqual(ownership_looks.head_marks_inputs(self.root)[0], ownership_looks.source_digest(real))

    def test_the_head_marks_of_a_copy_are_read_again_only_when_a_file_of_the_job_changed(self):
        job, copy = self.jobs / "man", self.root / "copy"
        marks = [{"ears": [10. + t, 20.]} for t in range(COUNT)]
        (job / head_point.FILE).write_text(json.dumps(marks))
        with mock.patch.object(head_point, "read_raw", wraps=head_point.read_raw) as read:
            def copied():
                before = read.call_count
                ownership.copy_head_marks(job, copy)
                return read.call_count - before

            self.assertEqual([copied(), copied()], [1, 0])
            marks[3] = {"ears": [1., 2.]}
            (job / head_point.FILE).write_text(json.dumps(marks))
            self.assertEqual([copied(), copied()], [1, 0])
            self.assertEqual(json.loads((copy / head_point.FILE).read_text()), marks)
            (job / "cache").mkdir()
            (job / "cache" / "masks-v1.json").write_text("{}")
            self.assertEqual([copied(), copied()], [1, 0])
            (copy / head_point.FILE).write_text("[]")
            self.assertEqual(copied(), 1)
            self.assertEqual(json.loads((copy / head_point.FILE).read_text()), marks)


class ChangedWhileReadTests(Scene):
    def test_marks_read_while_an_input_changed_are_read_again(self):
        """With no head-marks.json of the job: the marks come from its diagnostics alone."""
        job, copy = self.jobs / "man", self.root / "copy"
        (job / "diag").mkdir()
        diag = job / "diag" / "frames.jsonl.gz"
        diag.write_bytes(gzip.compress(b""))
        read_raw = head_point.read_raw

        def changed_while_read(path, *args):
            found = read_raw(path, *args)
            row = {"frame": 0, "rtmpose": [{"left_ear": [1, 2, .9], "right_ear": [3, 2, .9]}]}
            diag.write_bytes(gzip.compress(json.dumps(row).encode() + b"\n"))
            return found

        with mock.patch.object(head_point, "read_raw", changed_while_read):
            ownership.copy_head_marks(job, copy)
        ownership.copy_head_marks(job, copy)
        expected = [frame.get("headMarks", {}) for frame in read_raw(job / "rig.json")["frames"]]
        self.assertTrue(expected[0])
        self.assertEqual(json.loads((copy / head_point.FILE).read_text()), expected)


class DamagedLooksTests(Scene):
    def test_whatever_is_wrong_with_the_file_the_video_is_read_and_the_file_written_anew(self):
        video = ownership.VideoFrames(self.film("man"))
        data = json.loads((self.jobs / "man" / "rig.json").read_text())
        member = ownership_rules.Member(data, [])
        frames = [t for t in range(COUNT) if member.tracked[t]][:4]
        owned = self.root / "owned"
        path = owned / ownership_looks.FILE

        def decided():
            kept = ownership_looks.KeptLooks(owned, video)
            found = [kept.get(member, t) for t in frames]
            for t, frame in video(frames):
                kept.put(member, t, ownership_rules.body_looks(frame, member, t))
            kept.save()
            return found

        decided()
        whole = path.read_bytes()
        chance = random.Random(3)
        damaged = [b"", b"damaged", whole[:len(whole) // 2]]
        for _ in range(300):
            flipped = bytearray(whole)
            for _ in range(chance.choice((1, 8))):
                flipped[chance.randrange(len(flipped))] ^= 1 << chance.randrange(8)
            damaged.append(bytes(flipped))
        noticed = 0
        for content in damaged:
            path.write_bytes(content)
            with self.subTest(length=len(content)), self.assertLogs(level="DEBUG") as logs:
                logging.getLogger().debug("one record, so that none from the file is no failure")
                found = decided()
            warned = [line for line in logs.output if "Unreadable" in line]
            self.assertLessEqual(len(warned), 1)
            if warned:
                noticed += 1
                self.assertEqual(found, [None] * len(frames))
                self.assertTrue(all(look is not None for look in decided()))    # written anew
        self.assertGreater(noticed, 100)


class SameLooksTests(Scene):
    def test_a_stored_look_is_the_one_that_was_taken(self):
        video = ownership.VideoFrames(self.film("man"))
        data = json.loads((self.jobs / "man" / "rig.json").read_text())
        member = ownership_rules.Member(data, [])
        frames = [t for t in range(COUNT) if member.tracked[t]][:5]
        taken = {t: ownership_rules.body_looks(frame, member, t) for t, frame in video(frames)}
        kept = ownership_looks.KeptLooks(self.root / "owned", video)
        for t, look in taken.items():
            kept.put(member, t, look)
        kept.save()
        again = ownership_looks.KeptLooks(self.root / "owned", video)
        for t, look in taken.items():
            found = again.get(member, t)
            self.assertEqual(list(found), list(look))
            for part in look:
                np.testing.assert_array_equal(found[part], look[part])
                self.assertEqual(found[part].dtype, look[part].dtype)


if __name__ == "__main__":
    unittest.main()

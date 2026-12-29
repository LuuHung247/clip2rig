"""Two rigs on one body by the person masks, and the single who-is-who item;
made-up people only."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig import worklist
from clip2rig.job_cache import JobCache
from clip2rig.tracking.mask_pose import GRID, Mask, MaskStore
from tests.test_rig_qa import BODY, FPS, FRAMES, HEIGHT, SHOTS, WIDTH, document, of, people, raw_of, walk
from tools import rig_qa, rig_qa_body, rig_qa_report

SIZE = (WIDTH, HEIGHT)


def silhouette(pose, hidden=None, width=7):
    """A mask drawn along the bones of one (J, 2) pose; `hidden` pixels are not in it."""
    canvas = np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[:HEIGHT, :WIDTH]
    names = list(BODY)
    for k, (name, (parent, _x, _y)) in enumerate(BODY.items()):
        if parent is None:
            continue
        a, b = pose[names.index(parent)], pose[k]
        along = np.clip(((xs - a[0]) * (b[0] - a[0]) + (ys - a[1]) * (b[1] - a[1])) / max(1, ((b - a) ** 2).sum()), 0, 1)
        canvas |= np.hypot(xs - a[0] - along * (b[0] - a[0]), ys - a[1] - along * (b[1] - a[1])) <= width
    if hidden is not None:
        canvas &= ~hidden
    rows, cols = np.nonzero(canvas)
    if not len(rows):
        return Mask([0, 0, 1, 1], np.zeros((GRID, GRID), bool)), canvas
    box = [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]
    take = lambda low, high: (low + (np.arange(GRID) + .5) * (high - low) / GRID).astype(int)  # noqa: E731
    return Mask(box, canvas[np.ix_(take(box[1], box[3]), take(box[0], box[2]))]), canvas


def judged(poses, masks):
    characters = people(document(*poses))
    raws = {i: {**raw_of(pose), "masks": own} for i, (pose, own) in enumerate(zip(poses, masks))}
    return rig_qa_body.check_bodies(characters, raws, SHOTS, FPS, SIZE)


def still(mask):
    return {t: mask for t in range(FRAMES)}


class TwoOnOneBodyTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = walk(200), walk(200)
        self.a[:] = self.a[0]
        self.b[:] = self.b[0]

    def test_close_but_apart_is_silent(self):
        second = self.a + (125, 0)          # hands nearly touching
        self.assertEqual(judged([self.a, second], [still(silhouette(self.a[0])[0]),
                                                   still(silhouette(second[0])[0])]), [])

    def test_passing_in_front_and_half_covering_is_silent(self):
        behind = self.a + (30, -12)
        front, pixels = silhouette(self.a[0])
        self.assertEqual(judged([self.a, behind], [still(front), still(silhouette(behind[0], pixels)[0])]), [])

    def test_an_embrace_with_both_in_sight_is_silent(self):
        other = self.a + (18, 0)
        front, pixels = silhouette(self.a[0], width=4)
        self.assertEqual(judged([self.a, other], [still(front), still(silhouette(other[0], pixels, width=4)[0])]), [])

    def test_a_rig_on_the_other_persons_mask_is_reported(self):
        away = self.a + (250, 0)
        mine, _ = silhouette(away[0])                  # where P1 really is
        theirs = silhouette(self.b[0])[0]
        a_masks, b_masks = still(mine), still(theirs)
        for t in range(10, 20):
            a_masks[t] = silhouette(away[0], np.ones((HEIGHT, WIDTH), bool))[0]     # hidden
        rig = away.copy()
        rig[10:20] = self.b[10:20] + 3
        found = judged([rig, self.b], [a_masks, b_masks])
        self.assertEqual([(f["check"], f["severity"]) for f in found], [("two_on_body", "medium")])
        self.assertEqual([(r["start"], r["end"]) for r in found[0]["ranges"]], [(10, 19)])
        self.assertIn("P1 lies on the body of P2", found[0]["note"])
        self.assertIn("hidden behind", found[0]["note"])

    def test_both_masks_on_one_body_are_reported(self):
        theirs = silhouette(self.b[0])[0]
        rig = self.b + 3
        found = judged([rig, self.b], [still(theirs), still(theirs)])
        self.assertEqual(of(found, "two_on_body"), [("P1+P2", 0, FRAMES - 1)])

    def test_every_place_is_one_item_the_longest_first(self):
        away = self.a + (250, 0)
        theirs, mine = silhouette(self.b[0])[0], silhouette(away[0])[0]
        hidden = silhouette(away[0], np.ones((HEIGHT, WIDTH), bool))[0]
        rig, a_masks = away.copy(), still(mine)
        for start, end in ((5, 8), (20, 32)):
            rig[start:end] = self.b[start:end] + 3
            a_masks.update({t: hidden for t in range(start, end)})
        found = judged([rig, self.b], [a_masks, still(theirs)])
        self.assertEqual(len(found), 1)
        self.assertEqual([(r["start"], r["end"]) for r in found[0]["ranges"]], [(20, 31), (5, 7)])

    def test_without_masks_it_says_not_checked(self):
        found = judged([self.a, self.a + (125, 0)], [{}, still(silhouette(self.a[0] + (125, 0))[0])])
        self.assertEqual([(f["check"], f["person"], f["start"], f["end"], f["severity"], f["value"]) for f in found],
                         [("body_unmeasured", "P1", 0, FRAMES - 1, "medium", 1.0)])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "rig.json").write_text("{}")
            (Path(folder) / "qa").mkdir()
            (Path(folder) / "qa" / "report.json").write_text(json.dumps({"findings": found}))
            self.assertEqual(rig_qa_body.masks_of(Path(folder) / "rig.json"), {})

    def test_the_masked_copy_of_a_member_reads_the_masks_of_its_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job, copy = root / "jobs" / "abc", root / "scenes" / "s.owned" / "P2"
            job.mkdir(parents=True)
            copy.mkdir(parents=True)
            (job / "preview.mp4").write_bytes(b"video")
            JobCache(job / "preview.mp4").save_masks(MaskStore({3: silhouette(walk(200)[0])[0]}))
            (root / "scenes" / "s.json").write_text(json.dumps({"members": [{"id": "P2", "job": "abc"}]}))
            (copy / "rig.json").write_text("{}")
            self.assertEqual(list(rig_qa_body.masks_of(copy / "rig.json")), [3])
            self.assertEqual(list(rig_qa_body.masks_of(job / "rig.json")), [3])


class BodyRuleTest(unittest.TestCase):
    """One test per condition of the rule."""

    def setUp(self):
        self.a = walk(200)
        self.a[:] = self.a[0]

    def test_a_rig_mostly_on_its_own_body_is_silent_though_also_near_the_other(self):
        other = self.a + (6, 0)
        front, pixels = silhouette(self.a[0])
        behind = silhouette(other[0], pixels)[0]
        self.assertGreater(behind.covers(self.a[0], .03).mean(), .5)         # it is near the other too
        self.assertEqual(judged([self.a, other], [still(front), still(behind)]), [])

    def test_the_other_rig_must_be_on_that_body_too(self):
        away, gone = self.a + (250, 0), self.a + (125, 0)
        found = judged([self.a, gone],
                       [still(silhouette(away[0])[0]), still(silhouette(self.a[0])[0])])
        self.assertNotIn("two_on_body", [f["check"] for f in found])

    def test_a_second_without_a_mask_is_shown_though_it_is_half_the_clip(self):
        other = self.a + (125, 0)
        mine = still(silhouette(self.a[0])[0])
        for t in range(int(FPS)):
            del mine[t]
        found = judged([self.a, other], [mine, still(silhouette(other[0])[0])])
        self.assertEqual([(f["check"], f["severity"], f["value"]) for f in found], [("body_unmeasured", "medium", .5)])

    def test_a_job_whose_cached_masks_are_not_found_says_so(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            (job / "preview.mp4").write_bytes(b"video")
            (job / "rig.json").write_text("{}")
            self.assertIsNone(rig_qa_body.masks_of(job / "rig.json"))
        found = judged([self.a, self.a + (125, 0)], [None, still(silhouette(self.a[0] + (125, 0))[0])])
        self.assertTrue(found[0]["note"].startswith("saved masks of the job not found: "), found)

    def test_masks_are_found_by_the_videos_content_whatever_its_time(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            (job / "preview.mp4").write_bytes(b"video")
            (job / "rig.json").write_text("{}")
            cache = JobCache(job / "preview.mp4")
            cache.save_masks(MaskStore({3: silhouette(self.a[0])[0]}))
            os.utime(job / "preview.mp4", (1, 1))          # relinked: same content, another time
            self.assertEqual(list(rig_qa_body.masks_of(job / "rig.json")), [3])
            # Named by size and time, as before the content names, for this very file.
            saved = next(cache.folder.glob("masks-*"))
            found = (job / "preview.mp4").stat()
            saved.rename(saved.with_name(f"masks-v16-{found.st_size}-{found.st_mtime_ns}.json"))
            self.assertEqual(list(rig_qa_body.masks_of(job / "rig.json")), [3])

    def test_masks_of_an_earlier_tracker_version_are_read(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            (job / "preview.mp4").write_bytes(b"video")
            cache = JobCache(job / "preview.mp4")
            cache.save_masks(MaskStore({3: silhouette(self.a[0])[0]}))
            saved = next(cache.folder.glob("masks-*"))
            saved.rename(saved.with_name("masks-v1-" + saved.name.split("-", 2)[2]))
            (job / "rig.json").write_text("{}")
            self.assertEqual(list(rig_qa_body.masks_of(job / "rig.json")), [3])


class OneQuestionTest(unittest.TestCase):
    def found(self, paired=None):
        first, second = walk(100), walk(450)
        characters = people(document(first, second))
        for t0 in (10, 30):
            characters[0].shown[t0:t0 + 4] = False
        characters[1].shown[6:14] = False
        characters[1].shown[26:34] = False
        colours = np.full((2, FRAMES, 2, 3), 100.)
        shots = (np.arange(FRAMES) >= 20).astype(int)
        return rig_qa.check_identity(characters, colours, shots, FPS, paired)[0]

    def test_every_place_is_one_item_listing_its_ranges(self):
        found = self.found()
        self.assertEqual([f["check"] for f in found], ["identity_unsure"])
        self.assertGreaterEqual(len(found[0]["ranges"]), 2)
        for part in found[0]["ranges"]:
            self.assertIn(f"{part['start'] + 1}-{part['end'] + 1}", found[0]["note"])

    def test_the_least_measured_place_comes_first(self):
        measured = np.stack([walk(100), walk(450)]).astype(float)
        last = max(self.found()[0]["ranges"], key=lambda r: r["start"])
        measured[:, max(0, last["start"] - 2):last["end"] + 3] = np.nan
        ranked = self.found({0: measured[0], 1: measured[1]})[0]["ranges"]
        self.assertEqual(ranked[0]["start"], last["start"])

    def test_only_its_own_ranges_are_marked(self):
        found = self.found()
        found[0]["ranges"] = [{"start": 5, "end": 6, "person": "P1+P2"}, {"start": 40, "end": 40, "person": "P1+P2"}]
        tiles = rig_qa_report.pick_tiles([{**found[0], "start": 5, "end": 40}], FRAMES, FPS)
        self.assertIn(40, tiles)
        picture = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        border = [rig_qa_report.draw_tile(picture, t, [], 1., [{**found[0], "start": 5, "end": 40}])[100, 3, 2]
                  for t in (5, 20, 40)]
        self.assertEqual([int(v) for v in border], [255, 0, 255])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "rig.json").write_text("{}")
            data = {"frames": [{"joints": {}}] * FRAMES}
            item = [{**found[0], "start": 5, "end": 40}]
            with mock.patch.object(worklist, "findings", lambda _folder: item), \
                    mock.patch.object(worklist, "cleaned_motion", lambda *_a: {"frames": [{}] * FRAMES}):
                marked = [i for i, reasons in enumerate(worklist.doubts(Path(folder), data)) if reasons]
        self.assertEqual(marked, [5, 6, 40])
        self.assertEqual(worklist.spans_of(found[0]), [(5, 6), (40, 40)])


if __name__ == "__main__":
    unittest.main()

"""Faults an independent review found in the check: each was seen to fail first."""

import ast
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from clip2rig import worklist
from clip2rig.interchange import quality, quality_run, quality_review
from clip2rig.outputs import words
from tests.test_rig_qa import BODY, HEIGHT, WIDTH, document, people, raw_of, walk
from tools import rigctl_server, rigctl_results, rig_mcp_server, rig_mcp_results
from tools import rig_qa, rig_qa_common, rig_qa_faults, rig_qa_flow, rig_qa_identity, rig_qa_report, rig_qa_verdict, rig_qa_world, rig_qa_motion

RATES = (12., 24., 30., 60.)


def texture(height=HEIGHT, width=WIDTH):
    rng = np.random.default_rng(3)
    return cv2.GaussianBlur(rng.integers(0, 255, (height, width), np.uint8), (5, 5), 0)


def figure(count, x=250., scale=.5):
    """A small figure that stands still for `count` frames."""
    offsets = np.array([(dx, dy) for _p, dx, dy in BODY.values()], float) * scale
    return np.tile(offsets + (x, 200), (count, 1, 1))


def longer(poses, fps):
    """document() for any length and rate."""
    count = len(poses[0])
    with mock.patch("tests.test_rig_qa.FRAMES", count), mock.patch("tests.test_rig_qa.FPS", fps):
        return document(*poses)


def shifted(picture, pixels):
    return cv2.warpAffine(picture, np.float32([[1, 0, pixels], [0, 1, 0]]), (WIDTH, HEIGHT),
                          borderMode=cv2.BORDER_REFLECT)


def flow_of(picture, fps, seconds=4., speed=240.):
    """Findings for a figure drawn still while the picture runs from 1 s to 2 s."""
    count = int(seconds * fps)
    doc = longer([figure(count)], fps)
    characters = people(doc)
    follow = rig_qa_flow.Follow(characters, fps)
    for t in range(count):
        follow.add(t, shifted(picture, speed * min(1., max(0., t / fps - 1.))), 1.)
    return rig_qa_flow.check_flow(characters, follow.out, np.zeros(count, int), fps, (WIDTH, HEIGHT))


class SeparateEventsTest(unittest.TestCase):
    """held_over and duplicate on the same frames are two questions."""

    def test_dismissing_one_finding_leaves_the_other_open(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            doc = document(walk(200), walk(225))
            doc["characters"][1]["present"][20:30] = [False] * 10
            (folder / "motion.json").write_text(json.dumps(doc))
            writer = cv2.VideoWriter(str(folder / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24., (WIDTH, HEIGHT))
            for _t in range(48):
                writer.write(cv2.cvtColor(texture(), cv2.COLOR_GRAY2BGR))
            writer.release()
            report = rig_qa.run(folder / "motion.json", folder / "v.mp4", folder / "qa", workers=1)
        open_items = {f["check"] for f in report["findings"] if f["severity"] == "medium"}
        self.assertLessEqual({"held_over", "duplicate"}, open_items)
        held = next(f for f in report["findings"] if f["check"] == "held_over")
        decision = {**{k: held[k] for k in ("id", "check", "person", "start", "end")},
                    "decision": "dismissed", "reason": "the person really is behind"}
        rig_qa_verdict.review(report["findings"], report["checks"], [decision])
        self.assertTrue(any(f["check"] == "duplicate" and f["severity"] == "medium" and "review" not in f
                            for f in report["findings"]))


class FrameRateTest(unittest.TestCase):
    def test_the_same_motion_is_reported_at_every_frame_rate(self):
        for fps in RATES:
            found = [f for f in flow_of(texture(), fps) if f["check"] == "flow_mismatch"]
            self.assertEqual(len(found), 4, fps)
            for item in found:
                self.assertAlmostEqual(item["start"] / fps, 1., delta=.2, msg=fps)
                self.assertAlmostEqual(item["end"] / fps, 2., delta=.25, msg=fps)


class NotJudgedTest(unittest.TestCase):
    def test_flat_art_is_said_to_be_unchecked_with_its_range_and_share(self):
        found = flow_of(np.full((HEIGHT, WIDTH), 180, np.uint8), 24.)
        self.assertEqual([(f["check"], f["severity"], f["start"]) for f in found],
                         [("flow_unmeasured", "medium", 0)])
        self.assertGreater(found[0]["end"], 90)
        self.assertEqual(found[0]["value"], 1.)

    def test_people_nobody_could_follow_make_one_note_for_the_clip(self):
        doc = longer([figure(96), figure(96)], 24.)
        characters = people(doc)
        found = rig_qa_flow.check_flow(characters, {}, np.zeros(96, int), 24., (WIDTH, HEIGHT))
        self.assertEqual([(f["check"], f["person"], f["severity"], f["whole"]) for f in found],
                         [("flow_unmeasured", "P1+P2", "medium", True)])
        self.assertTrue(found[0]["note"].startswith("no motion flow could be measured"))
        for who in ("P1", "P2"):
            self.assertIn(f"{who} 100%", found[0]["note"])

    def test_the_note_keeps_the_verdict_it_had(self):
        found = flow_of(np.full((HEIGHT, WIDTH), 180, np.uint8), 24.)
        checks = {"jumps": {"status": "LOOK", "codes": ["flow_unmeasured"], "rule": "r", "detail": ""}}
        verdict, counts = rig_qa_verdict.review(found, checks, [])
        self.assertEqual((verdict, counts["open"], counts["sendable"]), ("LOOK", 1, False))
        self.assertIn("arms and legs against the picture", rig_qa_verdict.unchecked_line(verdict, found, checks))

    def unfollowed(self, mostly=()):
        """The note of two people, of whom those of mostly were followed but for a short stretch."""
        characters = people(longer([figure(96), figure(96)], 24.))
        apart = {(n, end): {s: 0. for s in range(93) if not 20 <= s < 40}
                 for n in mostly for end in rig_qa_flow.ENDS}
        return rig_qa_flow.check_flow(characters, apart, np.zeros(96, int), 24., (WIDTH, HEIGHT))

    def answer(self, person, decision="dismissed", by="person", at=1., start=0, end=92):
        return {"check": "flow_unmeasured", "person": person, "start": start, "end": end, "decision": decision,
                "reason": "looked at all of it, arms and legs follow the picture", "by": by, "at": at,
                "id": f"flow_unmeasured:{person}:{start}-{end}", "format": rig_qa_verdict.FORMAT}

    def judged(self, found, decisions):
        checks = {"jumps": {"status": "LOOK", "codes": ["flow_unmeasured"], "rule": "r", "detail": ""}}
        return rig_qa_verdict.review(found, checks, decisions)

    def test_a_person_who_is_not_asked_is_no_part_of_the_question(self):
        found = self.unfollowed(mostly=[1])
        alone = self.unfollowed(mostly=[1])[0]["note"]
        self.assertEqual([(f["person"], f["severity"]) for f in found], [("P1", "medium")])
        self.assertIn("P2", alone)
        verdict, counts = self.judged(found, [self.answer("P1", end=found[0]["end"])])
        self.assertEqual((verdict, counts["open"], found[0]["review"]["by"]), ("PASS", 0, "person"))

    def test_the_note_is_dismissed_when_a_person_dismissed_everyone_it_names(self):
        found = self.unfollowed()
        self.assertEqual([(who["start"], who["end"]) for who in found[0]["of"]], [(0, 92), (0, 92)])
        verdict, counts = self.judged(found, [self.answer("P1"), self.answer("P2", at=2.)])
        self.assertEqual((verdict, counts["open"]), ("PASS", 0))
        self.assertEqual((found[0]["review"]["decision"], found[0]["review"]["by"]), ("dismissed", "person"))

    def test_the_note_is_asked_when_only_some_of_it_was_answered(self):
        for answers in ([self.answer("P1")],
                        [self.answer("P1"), self.answer("P2", by="agent")],
                        [self.answer("P1"), self.answer("P2", end=40)],
                        [self.answer("P1"), self.answer("P2"), self.answer("P2", "confirmed", at=3.)]):
            found = self.unfollowed()
            _verdict, counts = self.judged(found, answers)
            self.assertEqual((counts["open"], "review" in found[0]), (1, False), answers)

    def test_a_mostly_followed_person_is_only_noted(self):
        shots = np.zeros(96, int)
        characters = people(longer([figure(96)], 24.))
        follow = 3
        apart = {(0, end): {s: 0. for s in range(96 - follow) if not 20 <= s < 40} for end in rig_qa_flow.ENDS}
        found = rig_qa_flow.check_flow(characters, apart, shots, 24., (WIDTH, HEIGHT))
        self.assertEqual([(f["check"], f["severity"]) for f in found], [("flow_unmeasured", "low")])

    def test_textured_limbs_are_not_said_to_be_unchecked(self):
        self.assertNotIn("flow_unmeasured", {f["check"] for f in flow_of(texture(), 24.)})

    def test_feet_on_a_floor_nothing_can_be_followed_on_are_said_to_be_unchecked(self):
        character = people(document(walk(200)))[0]
        found = rig_qa_world.feet_unmeasured(character, {}, np.zeros(48, int), 24.)
        self.assertEqual([(f["check"], f["severity"], f["start"], f["end"]) for f in found],
                         [("foot_unmeasured", "medium", 1, 47)])

    def test_a_short_camera_gap_is_said_without_blocking(self):
        camera = {"shots": [{"kind": "planar", "frames": [{"frame": t} for t in range(48)]}]}
        drift = np.zeros(48)
        drift[10:14] = np.nan
        found = rig_qa_world.camera_unmeasured(drift, camera, np.zeros(48, int), 24.)
        self.assertEqual([(f["start"], f["end"], f["severity"]) for f in found], [(10, 13, "low")])

    def verdict(self, seen_at, box=(500., 50, 600, 300), score=.9):
        """Findings, checks and verdict for a rig with a box in those samples only."""
        characters = people(document(walk(100)))
        detections = [(t, np.array([box]), np.array([score])) if n in seen_at else
                      (t, np.zeros((0, 4)), np.zeros(0)) for n, t in enumerate(range(0, 48, 6))]
        found, coverage = rig_qa.check_people(document(walk(100)), characters, detections, 6, (WIDTH, HEIGHT), [])
        checks, _alone = rig_qa.judged_checks(found, {"no_camera_share": 0., "no_camera_share_all": 0.}, coverage,
                                              {})
        verdict, _reviewed = rig_qa_verdict.review(found, checks, [])
        return found, checks, verdict

    def test_a_detector_that_saw_nobody_at_all_is_not_checked_rather_than_failed(self):
        for found, checks, verdict in (self.verdict(()), self.verdict((0,), score=.3)):
            self.assertEqual([(f["check"], f["severity"], f["start"], f["end"]) for f in found],
                             [("detector_blind", "medium", 0, 47)])
            self.assertEqual(verdict, "LOOK")
            self.assertEqual(checks["rig_without_person"]["status"], "LOOK")
            self.assertEqual(checks["coverage"]["status"], "NOT_APPLICABLE")
            self.assertIn("sees nobody", found[0]["note"])

    def test_one_match_anywhere_lets_the_detector_speak_for_the_rest(self):
        characters = people(document(walk(100)))
        hips = characters[0].xy[0]
        near = np.r_[hips.min(0) - 5, hips.max(0) + 5]
        detections = [(t, np.array([near if t == 0 else [500., 50, 600, 300]]), np.array([.9]))
                      for t in range(0, 48, 6)]
        found, _coverage = rig_qa.check_people(document(walk(100)), characters, detections, 6, (WIDTH, HEIGHT), [])
        self.assertIn(("rig_without_person", "high"), [(f["check"], f["severity"]) for f in found])
        self.assertNotIn("detector_blind", [f["check"] for f in found])


class SecondReviewTest(unittest.TestCase):
    def test_a_new_place_in_a_grouped_item_counts_as_a_new_finding(self):
        def grouped(*places):
            return {"check": "identity_unsure", "person": "P1+P2", "start": 0, "end": 40, "severity": "medium",
                    "ranges": [{"start": a, "end": b, "person": "P1+P2"} for a, b in places]}
        new = rig_qa_faults._new_findings([grouped((0, 1), (20, 20), (40, 40))], [grouped((0, 1), (40, 40))],
                                          20, 20, "P1")
        self.assertEqual([(f["start"], f["end"]) for f in new], [(20, 20)])

    def test_every_kind_gets_a_picture_before_any_gets_a_second(self):
        def items(check, severity, count):
            return [{"check": check, "person": "P1", "start": t, "end": t, "severity": severity} for t in range(count)]
        found = [*items("camera_drift", "medium", 12), *items("identity_unsure", "medium", 12),
                 *items("off_body", "low", 40), *items("wrong_person", "medium", 1), *items("duplicate", "medium", 1),
                 *items("root_jump", "medium", 1), *items("flow_mismatch", "high", 30)]
        for order in (found, found[::-1]):
            chosen = [i["check"] for i in rig_qa_report.pick_strips(order, 6)[:6]]
            self.assertEqual(chosen[0], "flow_mismatch")
            self.assertEqual(set(chosen),
                             {"flow_mismatch", "camera_drift", "wrong_person", "duplicate", "root_jump",
                              "identity_unsure"})
            self.assertEqual(chosen[-1], "identity_unsure")
            every = rig_qa_report.pick_strips(order, 6)
            self.assertNotIn("off_body", [i["check"] for i in every])
            self.assertEqual(sum(i["check"] == "camera_drift" for i in every), 12)

    def test_a_long_flat_stretch_is_visible_though_most_was_followed(self):
        count = 240
        characters = people(longer([figure(count)], 24.))
        follow = rig_qa_flow.Follow(characters, 24.)
        flat = np.full((HEIGHT, WIDTH), 180, np.uint8)
        for t in range(count):
            follow.add(t, shifted(texture(), 2. * t) if t < 180 else flat, 1.)
        found = rig_qa_flow.check_flow(characters, follow.out, np.zeros(count, int), 24., (WIDTH, HEIGHT))
        unchecked = [f for f in found if f["check"] == "flow_unmeasured"]
        self.assertEqual([f["severity"] for f in unchecked], ["medium"])
        self.assertLess(unchecked[0]["value"], .5)

    def test_a_chain_that_dies_late_still_says_what_it_showed_early(self):
        characters = people(longer([figure(8)], 24.))
        follow = rig_qa_flow.Follow(characters, 24.)
        flat = np.full((HEIGHT, WIDTH), 180, np.uint8)
        for t, picture in enumerate((texture(), texture(), texture(), flat)):
            follow.add(t, picture, 1., lambda _character, at: at == 0)
        self.assertEqual(sorted(follow.out), [(0, end) for end in sorted(rig_qa_flow.ENDS)])
        self.assertEqual({s for values in follow.out.values() for s in values}, {0})

    def test_places_that_touch_are_one(self):
        characters = people(document(walk(100), walk(450)))
        asked = [{"check": "identity_unsure", "person": "P1+P2", "start": a, "end": b, "severity": "medium",
                  "note": note} for a, b, note in ((10, 25, "x"), (26, 26, "cut"), (27, 30, "x"), (40, 41, "x"))]
        found = rig_qa_identity.one_question(characters, asked, 24., {})
        self.assertEqual(sorted((r["start"], r["end"]) for r in found[0]["ranges"]), [(10, 30), (40, 41)])

    def test_what_each_check_looked_at_reaches_the_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "qa").mkdir()
            (Path(folder) / "qa" / "report.json").write_text("{}")
            report = {"findings": [], "strips": [], "sheets": [], "fps": 24., "motion_sha256": "x",
                      "checks": {"jumps": {"status": "PASS", "codes": [], "rule": "r", "detail": "18% followed"}}}
            with mock.patch("clip2rig.interchange.quality._cast_current", return_value=True):
                found = quality.view(folder, "all", report)
        self.assertEqual(found["checks"], [{"name": "jumps", "status": "PASS", "detail": "18% followed"}])
        self.assertEqual(quality.summary(found)["checks"], found["checks"])

    def test_rigctl_and_mcp_say_what_each_check_looked_at(self):
        found = {"verdict": "PASS", "label": "x", "findings": [], "pictures": [],
                 "checks": [{"name": "jumps", "status": "PASS", "detail": "18% followed"}]}
        args = SimpleNamespace(scene=False, job="j", member=None, scope=None, out=None, pictures="all")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            rigctl_results.print_quality(args, found)
        self.assertIn("18% followed", said.getvalue())
        self.assertIn('"checks"', rig_mcp_results.quality_answer("/x", {}, found)[0]["text"])

    def test_a_low_frame_rate_is_said_beside_the_jumps(self):
        checks, _alone = rig_qa.judged_checks([], {"no_camera_share": 0., "no_camera_share_all": 0.}, {"low_fps": 12.0, "decides": False}, {})
        self.assertIn("12 fps", checks["jumps"]["detail"])
        self.assertNotIn("fps", rig_qa.judged_checks([], {"no_camera_share": 0., "no_camera_share_all": 0.}, {"decides": False}, {})[0]["jumps"]["detail"])


class PerPlaceDecisionTest(unittest.TestCase):
    def item(self):
        places = [{"start": a, "end": b, "person": "P1+P2", "note": "x"} for a, b in ((5, 9), (20, 22))]
        return rig_qa_common.grouped("identity_unsure", "P1+P2", places, "medium", "2 places")

    def review(self, *decided, item=None):
        found = [item or self.item()]
        checks = {"identity": {"status": "LOOK", "codes": ["identity_unsure"]}}
        verdict, reviewed = rig_qa_verdict.review(found, checks, [
            {"check": "identity_unsure", "person": "P1+P2", "start": a, "end": b, "decision": choice,
             "reason": "seen on the strip row"} for a, b, choice in decided])
        return verdict, reviewed["open"], reviewed["confirmed"], found[0]

    def test_the_item_closes_only_when_every_place_is_decided(self):
        self.assertEqual(self.review((5, 9, "dismissed"))[:3], ("LOOK", 1, 0))
        self.assertEqual(self.review((5, 9, "dismissed"), (20, 22, "dismissed"))[:3], ("PASS", 0, 0))

    def test_one_confirmed_place_fails_the_clip_while_others_wait(self):
        verdict, still_open, confirmed, item = self.review((20, 22, "confirmed"))
        self.assertEqual((verdict, still_open, confirmed), ("FAIL", 1, 1))
        self.assertIn("20-22", "".join(rig_qa_report.confirmed_lines([item])))

    def test_a_confirmed_place_still_matches_when_the_list_around_it_changes(self):
        item = self.item()
        item["ranges"].append({"start": 30, "end": 31, "person": "P1+P2", "note": "new"})
        item["note"] = "3 places"
        _verdict, _open, confirmed, found = self.review((20, 22, "confirmed"), item=item)
        self.assertEqual(confirmed, 1)
        self.assertEqual([r.get("review", {}).get("decision") for r in found["ranges"]], [None, "confirmed", None])

    def test_a_plain_finding_is_matched_though_its_note_was_reworded(self):
        found = [{"check": "swap", "person": "P1", "start": 3, "end": 4, "severity": "medium", "note": "new words"}]
        rig_qa_verdict.review(found, {}, [{"id": "swap:P1:3-4:old words", "check": "swap", "person": "P1",
                                           "start": 3, "end": 4, "decision": "confirmed", "reason": "seen swapped"}])
        self.assertEqual(found[0]["review"]["decision"], "confirmed")

    def test_the_stored_decision_is_per_place(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            report = {"findings": [{**self.item(), "owner": "rig"}], "strips": [], "sheets": [], "fps": 24.,
                      "motion_sha256": "sha", "checks": {"identity": {"status": "LOOK", "codes": ["identity_unsure"],
                                                                     "rule": "r", "detail": ""}}}
            (store / "qa" / "report.json").write_text("{}")
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                listed = quality.view(store)["findings"][0]
                self.assertEqual([(r["start"], r["end"]) for r in listed["ranges"]], [(5, 9), (20, 22)])
                choice = {"decision": "dismissed", "reason": "same person on both sides"}
                with self.assertRaisesRegex(quality.QualityError, "grouped item"):
                    quality_review.decide(store, [{"id": listed["id"], **choice}])
                after = quality_review.decide(store, [{"id": listed["ranges"][0]["id"], **choice}])
        self.assertEqual((after["open"], [r["decision"] for r in after["findings"][0]["ranges"]]),
                         (1, ["dismissed", None]))

    def test_rigctl_and_mcp_give_the_id_of_every_place(self):
        ranges = [{"id": "identity_unsure:P1+P2:5-9", "start": 5, "end": 9, "decision": None}]
        item = {"id": "identity_unsure:P1+P2:merged", "name": "n", "severity": "medium", "decision": None,
                "picture": None, "ranges": ranges}
        found = {"verdict": "LOOK", "label": "x", "findings": [item], "pictures": [], "open": 1}
        args = SimpleNamespace(scene=False, job="j", member=None, scope=None, out=None, pictures="all")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            rigctl_results.print_quality(args, found)
        self.assertIn(ranges[0]["id"], said.getvalue())
        self.assertIn(ranges[0]["id"], rig_mcp_results.quality_answer("/x", {}, found)[0]["text"])

    def test_the_picture_of_a_long_grouped_item_stops_at_its_first_places(self):
        places = [{"start": t, "end": t, "person": "P1", "note": ""} for t in range(5)]
        item = rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "5")
        tile = np.zeros((40, 60, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(rig_qa_report, "STRIP_ROWS", 2), \
                mock.patch.object(rig_qa_report, "_row", return_value=[tile]) as row:
            rig_qa_report.strip_job(("v", folder, 1, item, [], np.ones(2), 10, None))
        self.assertEqual(row.call_count, 2)

    def test_readers_disagreement_is_one_item_for_each_person(self):
        characters = people(document(walk(100)))
        raw = {"frames": [{"joints": {"a": {"source": "disputed" if t in (3, 20, 21, 22) else "x"}}}
                          for t in range(48)]}
        found = rig_qa_motion.check_readers(characters, {}, {0: raw}, np.zeros(48, int), 24.)
        self.assertEqual([(f["check"], f["person"]) for f in found], [("readers_disagree", "P1")])
        self.assertEqual([(r["start"], r["end"]) for r in found[0]["ranges"]], [(20, 22), (3, 3)])


class WorklistTest(unittest.TestCase):
    def test_what_was_not_measured_does_not_make_drawings_doubtful(self):
        found = [{"check": check, "start": 0, "end": 9} for check in
                 ("camera_unmeasured", "detector_blind", "flow_unmeasured", "foot_unmeasured", "body_unmeasured")]
        data = {"frames": [{"joints": {}}] * 10}
        with mock.patch.object(worklist, "findings", lambda _folder: found), \
                mock.patch.object(worklist, "cleaned_motion", lambda *_a: {"frames": [{}] * 10}):
            self.assertEqual(worklist.doubts(Path("."), data), [set()] * 10)


class CheckClassTest(unittest.TestCase):
    """Every check says, where it is defined, whether it is about a rig's pose."""

    def codes(self):
        """Every code the check's sources can give a finding."""
        found = set(rig_qa_report.CHECK_NAMES) | {code for codes, _ in rig_qa.GATE.values() for code in codes}
        for path in Path(rig_qa.__file__).parent.glob("rig_qa*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    called = getattr(node.func, "id", getattr(node.func, "attr", None))
                    given = node.args[:1] if called in ("findings", "finding", "grouped") else []
                elif isinstance(node, ast.Dict):
                    given = [value for key, value in zip(node.keys, node.values)
                             if isinstance(key, ast.Constant) and key.value == "check"]
                else:
                    continue
                found |= {item.value for item in given
                          if isinstance(item, ast.Constant) and isinstance(item.value, str)}
        return found

    def test_every_check_is_classified(self):
        self.assertEqual(self.codes() - set(rig_qa_common.ABOUT_POSE), set())
        self.assertEqual(set(rig_qa_common.ABOUT_POSE) - self.codes(), set())

    def test_what_is_not_about_a_pose_asks_nothing(self):
        found = [{"check": check, "start": 0, "end": 9}
                 for check, pose in rig_qa_common.ABOUT_POSE.items() if not pose]
        self.assertIn("extra_people", [item["check"] for item in found])
        data = {"frames": [{"joints": {}}] * 10}
        with mock.patch.object(worklist, "findings", lambda _folder: found), \
                mock.patch.object(worklist, "cleaned_motion", lambda *_a: {"frames": [{}] * 10}):
            self.assertEqual(worklist.doubts(Path("."), data), [set()] * 10)


class OneQuestionTest(unittest.TestCase):
    def test_one_meeting_is_one_question(self):
        first, second = figure(48, 100, 1.), figure(48, 450, 1.)
        second[24:30] = first[24:30] + 5
        characters = people(document(first, second))
        for character in characters:
            character.shown[10:20] = False
        colours = np.full((2, 48, 2, 3), 100.)
        found, _blind = rig_qa.check_identity(characters, colours, np.zeros(48, int), 24.)
        self.assertEqual([(f["start"], f["end"]) for f in found], [(20, 29)])

    def test_strips_of_these_questions_count_against_the_limit(self):
        found = [{"check": "identity_unsure", "person": "P1+P2", "start": t, "end": t, "severity": "medium"}
                 for t in range(30)]
        self.assertEqual(len(rig_qa_report.pick_strips(found, 24)), 24)

    def test_a_who_is_who_question_keeps_its_pictures_among_many_earlier_items(self):
        found = [{"check": "readers_disagree", "person": "P1", "start": t, "end": t, "severity": "medium"}
                 for t in range(30)]
        found.append({"check": "identity_unsure", "person": "P1+P2", "start": 40, "end": 40, "severity": "medium"})
        self.assertIn("identity_unsure", {i["check"] for i in rig_qa_report.pick_strips(found, 24)})


class WorkerCountTest(unittest.TestCase):
    def test_the_report_is_the_same_with_one_two_and_four_workers(self):
        count = 250
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            writer = cv2.VideoWriter(str(folder / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24., (WIDTH, HEIGHT))
            picture = cv2.cvtColor(texture(), cv2.COLOR_GRAY2BGR)
            for t in range(count):
                writer.write(shifted(picture, 3. * t))
            writer.release()
            doc = longer([figure(count), figure(count, 450)], 24.)
            (folder / "motion.json").write_text(json.dumps(doc))
            reports, seen = [], []
            for workers in (1, 2, 4):
                out = rig_qa.run(folder / "motion.json", folder / "v.mp4", folder / f"qa{workers}", workers=workers)
                reports.append({k: v for k, v in out.items() if k not in ("seconds", "strips", "sheets")})

                class Here:
                    map = staticmethod(lambda f, jobs: [f(job) for job in jobs])

                video = rig_qa.look_at_video(Here, doc, folder / "v.mp4", people(doc), list(range(count)), 0)
                seen.append(([(a, b, len(p)) for a, b, p, _q in video[2]], sorted(video[1]),
                             {key: sorted(values.items()) for key, values in video[7].items()}))
        self.assertEqual(seen[1], seen[0])
        self.assertEqual(seen[2], seen[0])
        self.assertEqual(reports[1], reports[0])
        self.assertEqual(reports[2], reports[0])


ELSEWHERE = [500., 50, 600, 300]


class UnmatchedRigTest(unittest.TestCase):
    """Somebody is seen, and no rig is ever on anybody."""

    def judged(self, detections, cast=None, characters=None, size=(WIDTH, HEIGHT)):
        characters = characters or people(document(walk(100)))
        found, coverage = rig_qa.check_people(document(walk(100)), characters, detections, 6, size, [], cast)
        checks, _alone = rig_qa.judged_checks(found, {"no_camera_share": 0., "no_camera_share_all": 0.}, coverage, {})
        return found, checks

    def samples(self, at):
        return [(t, np.array([ELSEWHERE] if t in at else []).reshape(-1, 4), np.full(int(t in at), .9))
                for t in range(0, 48, 6)]

    def answers(self, item, *choices):
        return [{**{k: r[k] for k in ("id", "person", "start", "end")}, "check": item["check"], "format": rig_qa_verdict.FORMAT,
                 "decision": choice, "reason": "looked at the frames"} for r, choice in zip(item["ranges"], choices)]

    def test_it_is_one_high_question_that_blocks_until_every_range_is_decided(self):
        for cast in (None, {"version": 1, "rig": [{"id": "P1"}]}):
            found, checks = self.judged(self.samples((0, 6, 30)), cast)
            self.assertEqual([(f["check"], f["severity"]) for f in found], [("people_unmatched", "high")])
            self.assertEqual([(r["start"], r["end"]) for r in found[0]["ranges"]], [(0, 11), (30, 35)])
            self.assertIn("film frame 7: (500,50,600,300)", found[0]["ranges"][0]["note"])
            verdict, counts = rig_qa_verdict.review(found, checks, [])
            self.assertEqual((verdict, counts["open"], counts["sendable"]), ("FAIL", 2, False))    # by place
            self.assertEqual([checks[n]["status"] for n in ("person_without_rig", "rig_without_person")],
                             ["FAIL", "FAIL"])
            for choices, expected in ((("dismissed",), "FAIL"), (("dismissed", "dismissed"), "PASS"),
                                      (("dismissed", "confirmed"), "FAIL")):
                for item in found:
                    item.pop("review", None)
                made = self.answers(found[0], *choices)
                self.assertEqual(rig_qa_verdict.review(found, checks, made)[0], expected, (cast, choices))

    def test_the_question_is_answered_through_the_app_and_then_blocks_nothing(self):
        found, checks = self.judged(self.samples((0, 30)))
        report = {"findings": found, "checks": checks, "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                before = quality.view(store)
                after = quality_review.decide(store, [{"id": r["id"], "decision": "dismissed",
                                                "reason": "the detector sees a poster"}
                                               for r in before["findings"][0]["ranges"]])
            stored = json.loads((store / "review.json").read_text())["items"]
        self.assertEqual((before["verdict"], sorted(b["name"] for b in before["blockers"])),
                         ("FAIL", ["person_without_rig", "rig_without_person"]))
        self.assertEqual((after["verdict"], after["blockers"], after["sendable"]), ("PASS", [], True))
        self.assertEqual([entry["format"] for entry in stored], [2, 2])

    def test_a_mixed_item_reports_the_confirmed_place(self):
        found, checks = self.judged(self.samples((0, 30)))
        rig_qa_verdict.identify(found)
        rig_qa_verdict.review(found, checks, self.answers(found[0], "dismissed", "confirmed"))
        self.assertEqual(found[0]["review"]["decision"], "confirmed")

    def test_one_match_at_a_later_sample_is_enough_to_judge_normally(self):
        characters = people(document(walk(100)))
        at = characters[0].xy[42]
        detections = self.samples((0, 6, 12))
        detections[7] = (42, np.array([np.r_[at.min(0) - 5, at.max(0) + 5]]), np.array([.9]))
        found, _checks = self.judged(detections, characters=characters)
        self.assertNotIn("people_unmatched", [f["check"] for f in found])

    def test_a_close_up_rig_is_matched_by_the_joints_inside_the_picture(self):
        characters = people(document(walk(100)))
        characters[0].xy = characters[0].xy + (0, 150)          # most of the body is below the frame
        head_and_arms = [40, 280, 160, HEIGHT]
        found, _checks = self.judged([(t, np.array([head_and_arms, ELSEWHERE]), np.array([.9, .9]))
                                      for t in range(0, 48, 6)], {"version": 1, "rig": [{"id": "P1"}]}, characters)
        self.assertEqual([(f["check"], f["severity"]) for f in found], [("person_without_rig", "high")])

    def test_old_confirmed_answers_stay_and_every_drawing_is_in_doubt(self):
        found, checks = self.judged(self.samples((0,)))
        old = {"id": "rig_without_person:P1:0-47", "check": "rig_without_person", "person": "P1", "start": 0,
               "end": 47, "decision": "confirmed", "reason": "the rig floats on the wall"}
        verdict, counts = rig_qa_verdict.review(found, checks, [old])
        self.assertEqual((verdict, counts["confirmed"]), ("FAIL", 1))
        self.assertEqual([(f["check"], f["review"]["decision"]) for f in found if f.get("kept")],
                         [("rig_without_person", "confirmed")])
        with mock.patch.object(worklist, "findings", lambda _folder: found[:1]), \
                mock.patch.object(worklist, "cleaned_motion", lambda *_a: {"frames": [{}] * 48}):
            doubts = worklist.doubts(Path("."), {"frames": [{"joints": {}}] * 48})
        self.assertEqual(doubts, [{"people_unmatched"}] * 48)

    def test_boxes_too_small_to_count_leave_coverage_unchecked_without_an_error(self):
        _verdict, checks = rig_qa_verdict.gate(
            rig_qa.GATE, [], {"share": None, "decides": True, "with_rig": 0, "sampled_people": 0},
            {"no_camera_share": 0.}, {}, (.9, .25))
        self.assertEqual(checks["coverage"]["status"], "NOT_CHECKED")


class UnmatchedQuestionTest(unittest.TestCase):
    """When the question is not the right one to ask."""

    def compare(self, detections, cuts=(), cast=None, characters=None):
        characters = characters or people(document(walk(100)))
        return rig_qa.check_people(document(walk(100)), characters, detections, 6, (WIDTH, HEIGHT), list(cuts), cast)

    def samples(self, at):
        return [(t, np.array([ELSEWHERE] if t in at else []).reshape(-1, 4), np.full(int(t in at), .9))
                for t in range(0, 48, 6)]

    def rigs(self, shown):
        characters = people(document(walk(100)))
        characters[0].shown = np.isin(np.arange(48), shown)
        return characters

    def test_a_rig_never_in_the_picture_with_a_person_seen_keeps_the_ordinary_findings(self):
        outside = people(document(walk(100)))
        outside[0].xy = outside[0].xy + (5000, 0)
        for characters in (outside, self.rigs([]), self.rigs(range(24, 48))):
            found, coverage = self.compare(self.samples((0, 6, 12)), characters=characters,
                                           cast={"version": 1, "rig": [{"id": "P1"}]})
            self.assertIn(("person_without_rig", "medium"), [(f["check"], f["severity"]) for f in found])
            self.assertNotIn("people_unmatched", [f["check"] for f in found])
            self.assertEqual(coverage["share"], 0)

    def test_a_person_seen_while_no_rig_is_shown_is_still_missing_one_beside_the_question(self):
        found, coverage = self.compare(self.samples((0, 30, 36, 42)), characters=self.rigs(range(0, 24)))
        self.assertEqual([(f["check"], f["start"], f["end"]) for f in found],
                         [("people_unmatched", 0, 47), ("person_without_rig", 30, 47)])
        self.assertEqual([(r["start"], r["end"]) for r in found[0]["ranges"]], [(0, 5), (30, 47)])
        self.assertIsNone(coverage["share"])

    def test_after_the_question_is_dismissed_coverage_says_not_checked(self):
        found, coverage = self.compare(self.samples((0,)), cast={"version": 1, "rig": [{"id": "P1"}]})
        checks, _alone = rig_qa.judged_checks(found, {"no_camera_share": 0., "no_camera_share_all": 0.}, coverage, {})
        self.assertEqual(checks["coverage"]["status"], "NOT_APPLICABLE")
        self.assertIn("not checked", checks["coverage"]["detail"])

    def test_a_range_of_the_question_stops_at_a_cut(self):
        for cut, expected in ((9, [(0, 8), (12, 17)]), (12, [(0, 11), (12, 17)])):
            found, _coverage = self.compare(self.samples((0, 6, 12)), cuts=(cut,))
            self.assertEqual([(r["start"], r["end"]) for r in found[0]["ranges"]], expected)

    def test_the_picture_strip_shows_the_boxes_of_the_sampled_frames(self):
        found, _coverage = self.compare(self.samples((6, 12)))
        with tempfile.TemporaryDirectory() as folder:
            video = str(Path(folder) / "v.mp4")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 24., (WIDTH, HEIGHT))
            for _t in range(48):
                writer.write(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
            writer.release()
            characters = people(document(walk(100)))
            item = found[0]
            made = rig_qa_report.strip_job((video, folder, 1, item, characters, np.ones(2), 48, None))
            row = cv2.imread(str(Path(folder) / made["file"]))
        self.assertEqual([t for t, _boxes in item["ranges"][0]["boxes"]], [6, 12])
        # The box's left edge, half size twice over: the tile scale and the row's.
        scale = rig_qa_report.STRIP_WIDTH / WIDTH / 2
        x, y = int(ELSEWHERE[0] * scale), int(11 + (ELSEWHERE[1] + ELSEWHERE[3]) / 2 * scale)
        patch = row[y - 2:y + 3, x - 2:x + 3].astype(int)
        self.assertGreater((patch[..., 2] - patch[..., 1]).max(), 80)


class UncheckedLineTest(unittest.TestCase):
    """What a verdict did not look at is said with it, wherever it is said."""

    def reported(self, found, checks, choice=None):
        """The view of a report, after answering every range with one choice."""
        report = {"findings": found, "checks": checks, "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                seen = quality.view(store)
                if choice:
                    seen = quality_review.decide(store, [{"id": part["id"], "decision": choice, "reason": "looked at it"}
                                                  for f in seen["findings"] for part in f.get("ranges", [f])], "person")
        return seen

    def test_a_dismissed_question_leaves_the_people_count_unchecked_in_every_answer(self):
        characters = people(document(walk(100)))
        detections = [(t, np.array([ELSEWHERE]), np.array([.9])) for t in range(0, 48, 6)]
        found, coverage = rig_qa.check_people(document(walk(100)), characters, detections, 6, (WIDTH, HEIGHT), [])
        checks, _alone = rig_qa.judged_checks(found, {"no_camera_share": 0., "no_camera_share_all": 0.}, coverage, {})
        checks = {n: checks[n] for n in ("person_without_rig", "rig_without_person", "coverage")}
        said = "Passed, but not checked: number of people"
        seen = self.reported(found, checks, "dismissed")
        self.assertEqual((seen["verdict"], seen["sendable"], seen["unchecked"]), ("PASS", True, said))
        self.assertEqual(quality.summary(seen)["unchecked"], said)
        args = SimpleNamespace(scene=False, job="j", member=None, scope=None, out=None, pictures="all")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            rigctl_results.print_quality(args, seen)
        self.assertIn(said, printed.getvalue())
        self.assertIn("looked at coverage: not applicable", printed.getvalue())
        self.assertNotIn("NOT_APPLICABLE", printed.getvalue())
        self.assertIn(said, rig_mcp_results.quality_answer("/x", {}, seen)[0]["text"])

    def test_a_download_says_it_too(self):
        found = {"verdict": "PASS", "label": "PASS (passed)", "unchecked": "Passed, but not checked: number of people"}
        with mock.patch.object(rigctl_server, "call", lambda _url: found), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            rigctl_results.say_quality("/api/videos/j", {"scope": "characters"})
        self.assertIn(found["unchecked"], printed.getvalue())

    def test_the_tools_answer_as_an_agent_unless_a_person_says_so(self):
        sent = []
        with tempfile.TemporaryDirectory() as folder:
            answers = Path(folder) / "answers.json"
            answers.write_text("[]")
            args = SimpleNamespace(scene=False, job="j", member=None, scope=None, decisions=str(answers))
            with mock.patch.object(rigctl_server, "call", lambda _url, _method, body, _head: sent.append(json.loads(body))), \
                    mock.patch.object(rigctl_results, "print_quality", lambda *_a: None):
                for person in (False, True):
                    rigctl_results.cmd_quality_review(SimpleNamespace(**vars(args), person=person, motion="sha"))
        with mock.patch.object(rig_mcp_server, "post_json", lambda _url, body: sent.append(body)), \
                mock.patch.object(rig_mcp_results, "quality_answer", lambda *_a: None):
            rig_mcp_results.rig_quality_review([], "sha", job="j")
        self.assertEqual([body["by"] for body in sent], ["agent", "person", "agent"])
        self.assertEqual([body["motionSha256"] for body in sent], ["sha"] * 3)

    def test_the_line_serves_every_part_that_was_not_looked_at(self):
        line = rig_qa_verdict.unchecked_line
        unmeasured = [{"check": "flow_unmeasured", "severity": "medium"}, {"check": "body_unmeasured", "severity": "low"}]
        checks = {"world": {"status": "NOT_CHECKED"}, "identity": {"status": "NOT_APPLICABLE"}}
        self.assertEqual(line("FAIL", unmeasured, checks),
                         "Not passed; not checked: motion in space, arms and legs against the picture")
        self.assertIsNone(line("PASS", [], {"jumps": {"status": "PASS"}}))
        kept = rig_qa_verdict.narrow([], {"coverage": {"status": "NOT_APPLICABLE", "codes": [], "unchecked": True}},
                                     "camera")[1]
        self.assertIsNone(line("PASS", [], kept))

    def test_a_pass_an_agent_made_says_so_and_a_person_can_take_it_back(self):
        places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in ((0, 9), (20, 40))]
        report = {"findings": [{**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "n"),
                                "owner": "rig"}],
                  "checks": {"readers_disagree": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r",
                                                  "detail": ""}},
                  "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                ids = [r["id"] for r in quality.view(store)["findings"][0]["ranges"]]
                answer = lambda choice, by: quality_review.decide(
                    store, [{"id": i, "decision": choice, "reason": "looked at it"} for i in ids], by)
                seen = answer("dismissed", "agent")
                self.assertEqual((seen["verdict"], seen["sendable"], seen["unchecked"]),
                                 ("PASS", True, "Passed, but 2 items dismissed by an agent"))
                seen = answer("confirmed", "person")
                self.assertEqual((seen["verdict"], seen["unchecked"]), ("FAIL", None))
                with self.assertRaisesRegex(quality.QualityError, "a person has decided"):
                    answer("dismissed", "agent")
                self.assertIsNone(answer("dismissed", "person")["unchecked"])

    def test_an_agent_cannot_remove_a_persons_answer_by_the_way_round(self):
        def layout(*spans):
            places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in spans]
            return [{**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "n"), "owner": "rig"}]

        def old(start, end, **extra):
            return {"check": "readers_disagree", "person": "P1", "start": start, "end": end, "decision": "confirmed",
                    "reason": "written before the stamp", **extra}

        checks = {"readers_disagree": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r", "detail": ""}}
        report = {"findings": [], "checks": checks, "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            path = store / "review.json"
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                def dismiss(start, end):
                    [ident] = [r["id"] for f in quality.view(store)["findings"] if "ranges" in f
                               for r in f["ranges"] if (r["start"], r["end"]) == (start, end)]
                    return quality_review.decide(store, [{"id": ident, "decision": "dismissed", "reason": "looks fine here"}])

                # An agent answered a range the old confirmation was not for; in a later report it is.
                path.write_text(json.dumps({"motion_sha256": "sha", "items": [old(0, 9)]}))
                report["findings"] = layout((0, 9), (2, 5))
                dismiss(2, 5)
                report["findings"] = layout((2, 5), (20, 25))
                self.assertEqual(dismiss(20, 25)["verdict"], "FAIL")
                self.assertFalse([e for e in json.loads(path.read_text())["items"] if e.get("withdrawn")])
                # A stored answer under the name of a range that is not the one it is for.
                named = old(30, 35, id="readers_disagree:P1:0-9", format=2, by="person")
                path.write_text(json.dumps({"motion_sha256": "sha", "items": [named]}))
                report["findings"] = layout((0, 9))
                with self.assertRaisesRegex(quality.QualityError, "a person has decided"):
                    dismiss(0, 9)
                # Two stored under one name: writing anything else keeps the person's.
                twice = [old(30, 35), old(30, 35, decision="dismissed")]
                path.write_text(json.dumps({"motion_sha256": "sha", "items": twice}))
                self.assertEqual(dismiss(0, 9)["verdict"], "FAIL")
                self.assertIn(old(30, 35), json.loads(path.read_text())["items"])

    def test_a_person_takes_an_answer_back_and_overrules_an_agent(self):
        places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in ((0, 9), (20, 40))]
        report = {"findings": [{**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "n"),
                                "owner": "rig"}],
                  "checks": {"readers_disagree": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r",
                                                  "detail": ""}},
                  "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                ids = [r["id"] for r in quality.view(store)["findings"][0]["ranges"]]
                rows = lambda seen: [(r["decision"], r["by"], r.get("undo", False))
                                     for r in seen["findings"][0]["ranges"]]
                taken = lambda seen: {"id": ids[0], "decision": "undo",
                                      "answer": seen["findings"][0]["ranges"][0].get("answer")}
                say = lambda choice, by: quality_review.decide(
                    store, [{"id": ids[0], "decision": choice, "reason": "looked at it"}], by)
                say("dismissed", "agent")
                said = say("confirmed", "person")
                self.assertEqual(rows(said)[0], ("confirmed", "person", True))
                seen = quality_review.decide(store, [taken(said)], "person")
                self.assertEqual(rows(seen), [("dismissed", "agent", False), (None, None, False)])
                for by in ("agent", "person"):          # nothing of a person's is left
                    with self.assertRaises(quality.Refused):
                        quality_review.decide(store, [taken(said)], by)

    def test_an_agents_call_withdraws_nothing_on_a_persons_earlier_dismissals(self):
        def layout(*spans):
            places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in spans]
            return [{**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "n"), "owner": "rig"}]

        old = {"check": "readers_disagree", "person": "P1", "start": 0, "end": 10, "decision": "confirmed",
               "reason": "written before the stamp"}
        checks = {"readers_disagree": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r", "detail": ""}}
        report = {"findings": layout((1, 8), (3, 5), (20, 25)), "checks": checks, "strips": [], "sheets": [],
                  "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            path = store / "review.json"
            path.write_text(json.dumps({"motion_sha256": "sha", "items": [old]}))
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                def dismiss(n, by):
                    ident = quality.view(store)["findings"][0]["ranges"][n]["id"]
                    quality_review.decide(store, [{"id": ident, "decision": "dismissed", "reason": "looks fine here"}], by)

                dismiss(0, "person")                        # one of the two places it is for
                report["findings"] = layout((1, 8), (20, 25))    # now that is all it is for
                dismiss(1, "agent")
                self.assertFalse([e for e in json.loads(path.read_text())["items"] if e.get("withdrawn")])

    def test_a_withdrawn_confirmation_does_not_return_with_new_ranges(self):
        def layout(spans):
            places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in spans]
            return [{**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "n"), "owner": "rig"}]

        old = [{"check": "readers_disagree", "person": "P1", "start": start, "end": end, "decision": "confirmed",
                "reason": "written before the stamp"} for start, end in ((0, 10), (19, 40))]   # wider than the places
        checks = {"readers_disagree": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r", "detail": ""}}
        report = {"findings": layout([(0, 9), (20, 25), (30, 35)]), "checks": checks, "strips": [], "sheets": [],
                  "fps": 24., "motion_sha256": "sha"}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            (store / "review.json").write_text(json.dumps({"motion_sha256": "sha", "items": old}))
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                ids = [r["id"] for r in quality.view(store)["findings"][0]["ranges"]]
                withdraw = lambda n, by="person": quality_review.decide(
                    store, [{"id": ids[n], "decision": "dismissed", "reason": "that was a mistake"}], by)
                with self.assertRaisesRegex(quality.QualityError, "a person has decided"):
                    withdraw(1, "agent")    # a person confirmed it, long ago
                with self.assertRaisesRegex(quality.QualityError, "a person has decided"):
                    withdraw(1, None)
                withdraw(0)                    # all the first entry is for
                marked = lambda: [e["start"] for e in json.loads((store / "review.json").read_text())["items"]
                                  if e.get("withdrawn")]
                self.assertEqual(marked(), [0])
                token = quality.view(store)["findings"][0]["ranges"][0]["answer"]
                quality_review.decide(store, [{"id": ids[0], "decision": "undo", "answer": token}], "person")
                self.assertEqual(marked(), [])
                withdraw(0)
                withdraw(1)                    # half of what the second is for
                report["findings"] = layout([(1, 8), (21, 24), (31, 34)])
                after = quality.view(store)
        self.assertEqual([r["decision"] for r in after["findings"][0]["ranges"]], [None, "confirmed", "confirmed"])


class DecisionBoundaryTest(unittest.TestCase):
    CHECKS = {"duplicate": {"status": "LOOK", "codes": ["two_on_body"], "rule": "r", "detail": ""}}

    def two_on_body(self):
        places = [{"start": a, "end": b, "person": "P1+P2", "way": way,
                   "note": "skeleton {} lies on the body of {}".format(*way.split(">"))}
                  for a, b, way in ((5, 17, "P1>P2"), (10, 12, "P2>P1"))]
        return [{**rig_qa_common.grouped("two_on_body", "P1+P2", places, "medium", "2 places"), "owner": "rig"}]

    def stored(self, *answers):
        """Verdict and range states after each answer through quality_review.decide."""
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            report = {"findings": self.two_on_body(), "strips": [], "sheets": [], "fps": 24.,
                      "motion_sha256": "sha", "checks": self.CHECKS}
            (store / "qa" / "report.json").write_text("{}")
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                ids = [r["id"] for r in quality.view(store)["findings"][0]["ranges"]]
                for n, choice in answers:          # a second answer on a range replaces the first
                    after = quality_review.decide(store, [{"id": ids[n], "decision": choice, "reason": "seen on the strip"}])
        return after["verdict"], [r["decision"] for r in after["findings"][0]["ranges"]]

    def test_an_answer_on_one_range_does_not_reach_the_range_inside_it(self):
        self.assertEqual(self.stored((0, "dismissed")), ("LOOK", ["dismissed", None]))
        self.assertEqual(self.stored((1, "confirmed"), (0, "dismissed")), ("FAIL", ["dismissed", "confirmed"]))
        self.assertEqual(self.stored((1, "confirmed"), (0, "dismissed"), (1, "confirmed")),
                         ("FAIL", ["dismissed", "confirmed"]))

    def test_the_newest_answer_on_a_range_wins_wherever_it_is_written(self):
        self.assertEqual(self.stored((1, "confirmed"), (0, "dismissed"), (1, "dismissed"))[0], "PASS")
        item = self.two_on_body()
        rig_qa_verdict.identify(item)
        first = item[0]["ranges"][0]
        answers = [{**{k: first[k] for k in ("id", "person", "start", "end", "way")}, "check": "two_on_body",
                    "format": rig_qa_verdict.FORMAT, "decision": choice, "reason": "seen on the strip", "at": at}
                   for choice, at in (("confirmed", 2.), ("dismissed", 1.))]
        rig_qa_verdict.review(item, self.CHECKS, answers)
        self.assertEqual(item[0]["ranges"][0]["review"]["decision"], "confirmed")

    def old(self, start, end, choice, note=None, person="P1+P2"):
        entry = {"check": "two_on_body", "person": person, "start": start, "end": end, "decision": choice,
                 "reason": "written before grouping"}
        if note:
            entry["id"] = f"two_on_body:{person}:{start}-{end}:{note}"
        return entry

    def states(self, *decisions):
        found = self.two_on_body()
        verdict, _counts = rig_qa_verdict.review(found, self.CHECKS, list(decisions))
        return verdict, [r.get("review", {}).get("decision") for r in found[0]["ranges"]], found[1:]

    def test_an_old_answer_keeps_to_its_own_rig_and_body(self):
        note = "skeleton P1 lies on the body of P2"
        self.assertEqual(self.states(self.old(5, 17, "dismissed", note))[1], ["dismissed", None])
        self.assertEqual(self.states(self.old(0, 20, "dismissed", note))[1], ["dismissed", None])
        self.assertEqual(self.states(self.old(0, 20, "dismissed"))[1], ["dismissed", "dismissed"])
        self.assertEqual(self.states(self.old(0, 20, "dismissed", person="P1+P3"))[1], [None, None])

    def test_an_old_broad_answer_never_dismisses_a_confirmed_range(self):
        states = self.states(self.old(10, 12, "confirmed"), self.old(0, 20, "dismissed"))[1]
        self.assertEqual(states, ["dismissed", "confirmed"])

    def test_of_two_old_broad_answers_the_dismissal_does_not_undo_the_confirmation(self):
        states = self.states(self.old(8, 14, "confirmed"), self.old(0, 20, "dismissed"))[1]
        self.assertEqual(states, ["dismissed", "confirmed"])

    def test_an_old_answer_for_the_very_frames_of_one_range_goes_no_further(self):
        self.assertEqual(self.states(self.old(5, 17, "dismissed"))[1], ["dismissed", None])

    def test_a_confirmation_from_before_the_stamp_is_never_undone_by_another_old_answer(self):
        note = "skeleton P1 lies on the body of P2"
        pair = (self.old(5, 17, "dismissed", note), self.old(0, 20, "confirmed", note))
        for answers in (pair, pair[::-1]):
            self.assertEqual(self.states(*answers)[:2], ("FAIL", ["confirmed", None]))

    def test_an_answer_for_a_range_that_is_gone_reaches_no_other(self):
        for choice, kept in (("dismissed", 0), ("confirmed", 1)):
            gone = {**self.old(0, 20, choice), "id": "two_on_body:P1+P2:0-20:P1>P2", "format": 2, "way": "P1>P2"}
            _verdict, states, extra = self.states(gone)
            self.assertEqual((states, len(extra)), ([None, None], kept))

    def test_a_confirmed_fault_that_fits_no_range_is_kept_as_its_own(self):
        verdict, _states, kept = self.states(self.old(20, 29, "confirmed", person="P1+P2+P3"))
        self.assertEqual(verdict, "FAIL")
        self.assertEqual([(i["person"], i["start"], i["end"]) for i in kept], [("P1+P2+P3", 20, 29)])
        self.assertIn("20-29", "".join(rig_qa_report.confirmed_lines(kept)))
        self.assertEqual(self.states(self.old(20, 29, "dismissed"))[2], [])

    def test_dismissing_a_kept_confirmation_leaves_the_ranges_inside_it_open(self):
        places = [{"start": a, "end": b, "person": "P1", "note": ""} for a, b in ((0, 17), (5, 9), (12, 19))]
        report = {"findings": [{**rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "3"),
                                "owner": "rig"}], "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha",
                  "checks": {"readers": {"status": "LOOK", "codes": ["readers_disagree"], "rule": "r", "detail": ""}}}
        old = {"id": "readers_disagree:P1:0-20", "check": "readers_disagree", "person": "P1", "start": 0, "end": 20,
               "decision": "confirmed", "reason": "seen on the strip", "at": 1., "format": rig_qa_verdict.FORMAT}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sha"
            (store / "qa").mkdir(parents=True)
            (store / "qa" / "report.json").write_text("{}")
            (store / "review.json").write_text(json.dumps({"motion_sha256": "sha", "items": [old]}))
            with mock.patch.object(quality, "load_report", lambda _folder: report), \
                    mock.patch.object(quality, "_cast_current", lambda *_a: True):
                kept = quality.view(store)["findings"][-1]
                self.assertEqual((kept["kept"], kept["start"], kept["end"]), (True, 0, 20))
                after = quality_review.decide(store, [{"id": kept["id"], "decision": "dismissed",
                                                "reason": "that was the old reading"}], "person")
        self.assertEqual((after["verdict"], after["sendable"], after["confirmed"]), ("LOOK", False, 0))
        self.assertEqual([r["decision"] for r in after["findings"][0]["ranges"]], [None, None, None])
        self.assertEqual(len(after["findings"]), 1)

    def test_two_identical_ranges_are_told_apart(self):
        places = [{"start": 3, "end": 4, "person": "P1", "note": ""}] * 2
        found = [rig_qa_common.grouped("readers_disagree", "P1", places, "medium", "2")]
        rig_qa_verdict.identify(found)
        ids = [r["id"] for r in found[0]["ranges"]]
        self.assertEqual(len(set(ids)), 2)
        rig_qa_verdict.review(found, {}, [{"id": ids[1], "check": "readers_disagree", "person": "P1", "start": 3,
                                           "end": 4, "format": rig_qa_verdict.FORMAT, "decision": "dismissed",
                                           "reason": "seen on the strip"}])
        self.assertEqual([bool(r.get("review")) for r in found[0]["ranges"]], [False, True])


class DecisionPropertyTest(unittest.TestCase):
    """Random reports and answers against a model simple enough to be read.

    A place is (check, person, start, end, way). An answer written by the app is
    stamped and is for that very place; the newest one counts. An answer from
    before the stamp is for the same frames, or else for all it contains; among
    those a confirmation is never undone. A confirmation for no place is kept."""
    CHECKS = {"a": {"status": "LOOK", "codes": ["two_on_body", "readers_disagree"], "rule": "r", "detail": ""}}

    def layout(self, rng):
        """One report's places, as one rules version would find them."""
        places = []
        for check, person, ways in (("readers_disagree", "P1", [None]), ("two_on_body", "P1+P2", ["P1>P2", "P2>P1"])):
            for way in ways:
                draws = rng.integers(0, 6, (int(rng.integers(0, 4)), 2))
                places += [(check, person, int(a), int(a + b), way) for a, b in sorted({(int(a), int(b))
                                                                                        for a, b in draws})]
        return places

    def report(self, places, grouped):
        items = []
        for check in ("readers_disagree", "two_on_body"):
            parts = [{"start": a, "end": b, "person": person, "note": "", **({"way": way} if way else {})}
                     for c, person, a, b, way in places if c == check]
            if grouped and parts:
                items.append(rig_qa_common.grouped(check, parts[0]["person"], parts, "medium", check))
            elif parts:
                items += [{**p, "check": check, "severity": "medium"} for p in parts]
        return {"findings": [{**item, "owner": "rig"} for item in items], "checks": self.CHECKS, "strips": [],
                "sheets": [], "fps": 24., "motion_sha256": "sha"}

    def old_answer(self, rng, places):
        """As written before the stamp: for some frames, maybe wider than any place."""
        check, person, start, end, way = places[int(rng.integers(len(places)))]
        if rng.random() < .5:
            start, end = max(0, start - int(rng.integers(0, 4))), end + int(rng.integers(0, 4))
        entry = {"check": check, "person": person, "start": start, "end": end,
                 "decision": str(rng.choice(["confirmed", "dismissed"])), "reason": "written before the stamp"}
        if rng.random() < .3:
            entry["by"] = str(rng.choice(["person", "agent"]))
        if way and rng.random() < .7:
            entry["id"] = "{}:{}:{}-{}:skeleton {} lies on the body of {}".format(check, person, start, end,
                                                                             *way.split(">"))
        return entry

    # The model.
    def person(self, entry):
        """Who does not say is a person when confirming, an agent when dismissing."""
        return entry.get("by") == "person" or "by" not in entry and entry["decision"] == "confirmed"

    def old_covers(self, entry, place, places):
        check, person, start, end, way = place
        said = entry["id"].rsplit("skeleton ")[1] if "id" in entry and "skeleton " in entry["id"] else None
        said = said and ">".join((said.split()[0], said.split()[-1]))
        said = entry.get("way", said)

        def fits(p):
            return (p[0], p[1]) == (entry["check"], entry["person"]) and (said is None or p[4] in (None, said))

        if not fits(place):
            return False
        same = [p for p in places if fits(p) and (p[2], p[3]) == (entry["start"], entry["end"])]
        if same:
            return same == [place]
        return entry["start"] <= start and end <= entry["end"]

    def model(self, places, stored):
        """(state of every place, who decided it, the confirmations kept apart)."""
        stored = [e for e in stored if not e.get("withdrawn")]
        stamped = [e for e in stored if "format" in e]
        old = [e for e in stored if "format" not in e]

        def own(e):
            return (e["check"], e["person"], e["start"], e["end"], e.get("way"))

        states, who = [], []
        for place in places:
            new = [e for e in stamped if own(e) == place]
            said = [e for e in old if self.old_covers(e, place, places)]
            persons = any(map(self.person, new + said))
            if persons:
                new, said = [e for e in new if self.person(e)], [e for e in said if self.person(e)]
            said = [e["decision"] for e in said]
            who.append(("person" if persons else "agent") if new or said else None)
            if new:
                states.append(max(new, key=lambda e: e["at"])["decision"])
            else:
                states.append("confirmed" if "confirmed" in said else "dismissed" if said else None)
        kept = [e for e in stored if e["decision"] == "confirmed" and not (
            own(e) in places if "format" in e else any(self.old_covers(e, p, places) for p in places))]
        return states, who, kept

    def test_any_order_of_answers_across_a_change_of_rules_agrees_with_the_model(self):
        clock = iter(range(1, 1000000))
        for seed in (7, 0, 3, 12, 18):
            self.rounds(np.random.default_rng(seed), clock, seed)

    def rounds(self, rng, clock, seed):
        for round_ in range(150):
            grouped = bool(round_ % 3)
            first, second = self.layout(rng), self.layout(rng)
            if not grouped:            # only grouped checks ever have two places on the same frames
                first, second = ([p for p in places if p[0] == "readers_disagree"] for places in (first, second))
            if not first:
                continue
            old = [self.old_answer(rng, first) for _n in range(int(rng.integers(0, 4)))]
            if not grouped:                    # a plain finding's old id named it alone
                old = [{k: v for k, v in e.items() if k != "id"} for e in old]
            stored = list({rig_qa_verdict.entry_key(e): e for e in old}.values())
            with self.subTest(seed=seed, round=round_), tempfile.TemporaryDirectory() as folder:
                store = Path(folder) / "sha"
                (store / "qa").mkdir(parents=True)
                (store / "qa" / "report.json").write_text("{}")
                for places in (first, second, first):
                    stored = self.answer(rng, store, places, grouped, stored, clock)

    def answer(self, rng, store, places, grouped, stored, clock):
        """Some answers through the app on one report, the file shuffled between."""
        report = self.report(places, grouped)
        path = store / "review.json"
        with mock.patch.object(quality, "load_report", lambda _folder: report), \
                mock.patch.object(quality, "_cast_current", lambda *_a: True), \
                mock.patch.object(quality_run.time, "time", lambda: next(clock)):
            for _turn in range(int(rng.integers(1, 7))):
                rng.shuffle(stored)
                path.write_text(json.dumps({"motion_sha256": "sha", "items": stored}))
                view = quality.view(store)
                self.agree(view, places, stored)
                shown = [part for f in view["findings"] for part in
                         ([{**r, "check": f["check"]} for r in f["ranges"]] if "ranges" in f else [f])]
                if not shown:
                    break
                item = shown[int(rng.integers(len(shown)))]
                choice = str(rng.choice(["confirmed", "dismissed"]))
                by = [None, "agent", "person"][int(rng.integers(3))]
                answer = [{"id": item["id"], "decision": choice, "reason": "looked at the frames"}]
                where = (item["check"], item["person"], item["start"], item["end"], item.get("way"))
                states, who, kept = self.model(places, stored)
                decided = ({(e["check"], e["person"], e["start"], e["end"]) for e in kept if self.person(e)}
                           if item.get("kept") else {p for p, w in zip(places, who) if w == "person"})
                # Nor may it take the name a person's answer is stored under.
                named = any(rig_qa_verdict.entry_key(e) == item["id"] and self.person(e) and not e.get("withdrawn")
                            for e in stored)
                if by != "person" and ((where[:4] if item.get("kept") else where) in decided or named):
                    before = path.read_text()
                    with self.assertRaisesRegex(quality.QualityError, "a person has decided"):
                        quality_review.decide(store, answer, by)
                    self.assertEqual(path.read_text(), before)
                    continue
                before = json.loads(path.read_text())["items"]
                said = quality_review.decide(store, answer, by)
                self.agree(said, places, json.loads(path.read_text())["items"])
                if by == "person" and rng.random() < .4:
                    # Taken back, everything is as it was, whatever the answer had set aside.
                    token = said["answered"][item["id"].removeprefix("kept:")]
                    undo = [{"id": item["id"], "decision": "undo", "answer": token}]
                    self.agree(quality_review.decide(store, undo, "person"), places, before)
                    after = json.loads(path.read_text())["items"]
                    self.assertEqual(sorted(after, key=json.dumps), sorted(before, key=json.dumps))
                    stored = before
                    continue
                answered = json.loads(path.read_text())["items"]
                # An old confirmation is withdrawn once a person has dismissed all it is for.
                gone = {(e["check"], e["person"], e["start"], e["end"], e.get("way")) for e in answered
                        if "format" in e and e["decision"] == "dismissed" and self.person(e)}
                for e in answered:
                    if "format" not in e and e["decision"] == "confirmed":
                        covered = [p for p in places if self.old_covers(e, p, places)]
                        was = any(e == {**s, "withdrawn": True} or e == s and s.get("withdrawn") for s in stored)
                        self.assertEqual(bool(e.get("withdrawn")), was or by == "person" and bool(covered)
                                         and all(p in gone for p in covered), e)
                stored = [next((e for e in answered if e == {**s, "withdrawn": True}), s) for s in stored]
                # What the model says was stored: this one place, newest of all.
                new = {"check": item["check"], "person": item["person"], "start": item["start"], "end": item["end"],
                       "decision": choice, "reason": "looked at the frames", "format": 2, "at": None,
                       "by": "person" if by == "person" else "agent",
                       **({"way": item["way"]} if item.get("way") else {})}
                mine = [e for e in answered if e not in stored]
                self.assertEqual(len(mine), 1)
                said = {k: v for k, v in mine[0].items() if k not in ("history", "withdrew")}
                self.assertEqual({**said, "at": None, "id": None, "owner": None}, {**new, "id": None, "owner": None})
                self.assertEqual([e for e in stored if e not in answered],
                                 [e for e in stored if rig_qa_verdict.entry_key(e) == mine[0]["id"]])
                if item.get("kept"):               # it replaces the entry that was kept
                    self.assertEqual(len([e for e in stored if e not in answered]), 1)
                stored = answered
        return stored

    def agree(self, view, places, stored):
        states, who, kept = self.model(places, stored)
        found, said_by = {}, {}
        for f in view["findings"]:
            if f.get("kept"):
                continue
            if "ranges" in f:                      # the item as a whole: closed only when all are
                answers = [part["decision"] for part in f["ranges"]]
                self.assertEqual(f["decision"], None if None in answers else
                                 "confirmed" if "confirmed" in answers else "dismissed")
            for part in f.get("ranges", [f]):
                found[f["check"], part["person"], part["start"], part["end"], part.get("way")] = part["decision"]
                said_by[f["check"], part["person"], part["start"], part["end"], part.get("way")] = part["by"]
        self.assertEqual(found, dict(zip(places, states)))
        self.assertEqual(said_by, dict(zip(places, who)))
        dropped = sum(s == "dismissed" and w == "agent" for s, w in zip(states, who))
        self.assertEqual(f"{dropped} items dismissed by an agent" in (view["unchecked"] or ""), bool(dropped))
        self.assertEqual(sorted((f["check"], f["person"], f["start"], f["end"])
                                for f in view["findings"] if f.get("kept")),
                         sorted((e["check"], e["person"], e["start"], e["end"]) for e in kept))
        verdict = "FAIL" if kept or "confirmed" in states else "LOOK" if None in states else "PASS"
        self.assertEqual(view["verdict"], verdict)

class SameFactTest(unittest.TestCase):
    """A stored answer counts only while the finding still measures the same thing."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Path(folder.name) / "sha"
        (self.store / "qa").mkdir(parents=True)
        (self.store / "qa" / "report.json").write_text("{}")
        self.report = {"findings": [], "strips": [], "sheets": [], "fps": 24., "motion_sha256": "sha",
                       "checks": {"swap": {"status": "LOOK", "codes": ["swap"], "rule": "r", "detail": ""}}}
        for name, value in (("load_report", lambda _folder: self.report), ("_cast_current", lambda *_a: True)):
            patch = mock.patch.object(quality, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def measured(self, part, note="n"):
        self.report["findings"] = [{"check": "swap", "person": "P1", "start": 2, "end": 4, "severity": "medium",
                                    "note": note, "fact": part, "owner": "rig"}]
        return quality.view(self.store)["findings"]

    def say(self, choice, by="person", row=0):
        ident = quality.view(self.store)["findings"][row]["id"]
        return quality_review.decide(self.store, [{"id": ident, "decision": choice, "reason": "looked at it"}], by)

    def undo(self, row):
        return quality_review.decide(self.store, [{"id": row["id"], "decision": "undo", "answer": row["answer"]}], "person")

    def test_new_wording_keeps_the_answer_and_its_undo(self):
        self.measured("arm")
        self.say("dismissed")
        row = self.measured("arm", note="other words")[0]
        self.assertEqual((row["decision"], row["by"]), ("dismissed", "person"))
        self.assertEqual(self.undo(row)["findings"][0]["decision"], None)

    def test_another_fact_is_asked_again_with_the_old_answer_as_a_hint(self):
        self.measured("arm")
        self.say("dismissed")
        for note in ("n", "other words"):
            row = self.measured("leg", note=note)[0]
            self.assertEqual(row["decision"], None)
            self.assertEqual((row["earlier"]["decision"], row["earlier"]["by"]), ("dismissed", "person"))
        after = self.undo({**row, "answer": row["earlier"]["answer"]})["findings"][0]
        self.assertNotIn("earlier", after)
        self.assertEqual(self.measured("arm")[0]["decision"], None)

    def test_a_confirmed_fault_becomes_the_new_question_and_only_a_person_closes_it(self):
        self.measured("arm")
        self.say("confirmed")
        [row] = self.measured("leg")
        self.assertEqual((row["decision"], row["earlier"]["decision"]), (None, "confirmed"))
        self.assertEqual(quality.view(self.store)["verdict"], "FAIL")      # asked again, still a fault
        for choice in ("dismissed", "confirmed"):
            with self.assertRaises(quality.Refused):
                self.say(choice, by="agent")
        [row] = self.measured("leg")
        self.assertEqual((row["decision"], row["earlier"]["decision"]), (None, "confirmed"))
        said = self.say("dismissed")
        [row] = said["findings"]
        self.assertEqual((row["decision"], row["by"], said["verdict"]), ("dismissed", "person", "PASS"))
        [back] = self.undo(row)["findings"]
        self.assertEqual((back["decision"], back["earlier"]["decision"]), (None, "confirmed"))

    def test_an_agent_answer_from_before_never_hides_what_a_person_confirmed(self):
        self.measured("leg")
        self.say("dismissed", by="agent")
        self.measured("arm")
        self.say("confirmed")
        [row] = self.measured("leg")
        self.assertEqual((row["decision"], row["earlier"]["decision"], row["earlier"]["by"]), (None, "confirmed", "person"))
        self.assertEqual(quality.view(self.store)["verdict"], "FAIL")

    def test_an_earlier_confirmation_counts_and_is_marked_wherever_the_row_is_counted(self):
        self.measured("arm")
        self.say("confirmed")
        for part in ("arm", "leg"):
            with self.subTest(part):
                self.measured(part)
                told = words.quality(quality.view(self.store), 24.)
                self.assertEqual((told["text"], told["count"]), ("Not passed, 1 place", 1))
                self.assertEqual([(p["serious"], p["confirmed"]) for p in told["places"]], [(True, True)])
        self.say("dismissed")
        self.assertEqual(words.quality(quality.view(self.store), 24.)["places"], [])

    def test_whatever_is_measured_and_whoever_answers_a_confirmed_fault_stays_as_one_row(self):
        for seed in range(25):
            rng, confirmed = np.random.default_rng(seed), False
            (self.store / "review.json").unlink(missing_ok=True)
            for step in range(40):
                fact = [None, "arm", "leg", "shoulder"][int(rng.integers(4))]        # None: the place is gone
                self.measured(fact)
                if fact is None:
                    self.report["findings"] = []
                rows = quality.view(self.store)["findings"]
                with self.subTest(seed=seed, step=step):
                    if confirmed:
                        self.assertEqual((len(rows), quality.view(self.store)["verdict"]), (1, "FAIL"), rows)
                if not rows:
                    continue
                by, choice = ("person", "agent")[int(rng.integers(2))], ("confirmed", "dismissed")[int(rng.integers(2))]
                row = rows[int(rng.integers(len(rows)))]
                try:
                    quality_review.decide(self.store, [{"id": row["id"], "decision": choice, "reason": "looked at it"}], by)
                except quality.Refused:
                    self.assertEqual(by, "agent")
                    continue
                if by == "person":
                    confirmed = choice == "confirmed"
                else:
                    with self.subTest(seed=seed, step=step):
                        self.assertFalse(confirmed, "an agent answered what a person confirmed")

    def test_a_confirmed_fault_stays_when_its_place_is_gone(self):
        self.measured("arm")
        self.say("confirmed")
        self.report["findings"] = []
        [row] = quality.view(self.store)["findings"]
        self.assertEqual((row["decision"], row["kept"]), ("confirmed", True))

    def test_undo_takes_back_only_the_answer_that_was_on_screen(self):
        self.measured("arm")
        stale = self.say("dismissed")["findings"][0]
        fresh = self.say("confirmed")["findings"][0]
        for wrong in (stale, {**fresh, "answer": None}):
            with self.assertRaises(quality.Refused):
                self.undo(wrong)
        self.assertEqual(self.undo(fresh)["findings"][0]["decision"], "dismissed")

    def test_the_history_of_an_answer_is_flat_and_bounded(self):
        self.measured("arm")
        for turn in range(quality_review.HISTORY + 5):
            self.say(("dismissed", "confirmed")[turn % 2])
        entry = json.loads((self.store / "review.json").read_text())["items"][0]
        self.assertEqual(len(entry["history"]), quality_review.HISTORY)
        self.assertFalse(any("history" in old for old in entry["history"]))


if __name__ == "__main__":
    unittest.main()

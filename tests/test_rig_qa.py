"""Checks of tools/rig_qa.py on synthetic skeletons; no model is needed."""

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import geometry
from tools import rig_qa, rig_qa_cast, rig_qa_common, rig_qa_detect, rig_qa_flow, rig_qa_report, rig_qa_scene, rig_qa_verdict, rig_qa_world, rig_qa_motion

WIDTH, HEIGHT, FPS, FRAMES = 640, 360, 24., 48
# A standing figure in pixels around its hips: (parent, dx, dy).
BODY = {"hips": (None, 0, 0), "neck": ("hips", 0, -60), "head": ("neck", 0, -85),
        "shoulder_L": ("neck", 20, -55), "shoulder_R": ("neck", -20, -55),
        "elbow_L": ("shoulder_L", 40, -30), "elbow_R": ("shoulder_R", -40, -30),
        "wrist_L": ("elbow_L", 55, 0), "wrist_R": ("elbow_R", -55, 0),
        "hip_L": ("hips", 15, 0), "hip_R": ("hips", -15, 0),
        "knee_L": ("hip_L", 25, 40), "knee_R": ("hip_R", -25, 40),
        "ankle_L": ("knee_L", 30, 80), "ankle_R": ("knee_R", -30, 80)}
SHOTS = np.zeros(FRAMES, int)


def walk(x):
    offsets = np.array([(dx, dy) for _p, dx, dy in BODY.values()], float)
    return np.stack([offsets + (x + t, 220) for t in range(FRAMES)])


def document(*poses, cuts=()):
    characters = []
    for i, pixels in enumerate(poses):
        screen = geometry.pixels_to_screen(pixels, WIDTH, HEIGHT)
        characters.append({
            "id": f"P{i + 1}", "label": f"P{i + 1}", "boneLengths": "measured",
            "joints": [{"name": n, "parent": p, "bone": None, "rest": [0., 0.]} for n, (p, _x, _y) in BODY.items()],
            "positions": {n: screen[:, k].tolist() for k, n in enumerate(BODY)},
            "states": {n: ["measured"] * FRAMES for n in BODY},
            "present": [True] * FRAMES, "scale": [1.] * FRAMES, "facing": [None] * FRAMES})
    return {"format": "clip2rig.motion", "version": 1, "source": "test", "width": WIDTH, "height": HEIGHT,
            "fps": FPS, "frameCount": FRAMES, "cuts": list(cuts), "camera": None, "characters": characters}


def people(doc):
    return [rig_qa.Character(doc, data, i) for i, data in enumerate(doc["characters"])]


def of(found, check):
    return [(f["person"], f["start"], f["end"]) for f in found if f["check"] == check]


def of_note(checked):
    return next(f["note"] for f in checked[0] if f["check"] == "person_without_rig")


def raw_of(pixels):
    reverse = {name: tracker for tracker, (name, _bone) in rig_qa_motion.HUMANOID.items()}
    return {"width": WIDTH, "height": HEIGHT, "frames": [
        {"joints": {reverse[n]: {"x": float(p[k, 0]), "y": float(p[k, 1]), "status": "tracked"}
                    for k, n in enumerate(BODY)}} for p in pixels]}


class DuplicateTest(unittest.TestCase):
    def test_two_rigs_on_one_body_are_reported(self):
        second = walk(200)
        first = walk(400)
        first[10:20] = second[10:20] + 4
        found = rig_qa_motion.check_duplicates(people(document(first, second)), SHOTS)
        self.assertEqual(of(found, "duplicate"), [("P1+P2", 10, 19)])

    def test_grappling_people_with_different_poses_are_not_a_duplicate(self):
        first, second = walk(200), walk(230)
        second[..., 1] = 440 - second[..., 1] + 40
        self.assertEqual(rig_qa_motion.check_duplicates(people(document(first, second)), SHOTS), [])


class OffBodyTest(unittest.TestCase):
    def test_served_skeleton_far_from_measured_joints(self):
        served = walk(200)
        measured = raw_of(served)
        served[5:9] += 150
        character = people(document(served))[0]
        raw = rig_qa_motion.match_raw([character], [measured], WIDTH, HEIGHT)[0]
        found = rig_qa_motion.check_off_body(character, raw, SHOTS, FPS)
        self.assertEqual(of(found, "off_body"), [("P1", 5, 8)])

    def test_raw_files_are_paired_to_the_nearest_character(self):
        doc = document(walk(100), walk(400))
        paired = rig_qa_motion.match_raw(people(doc), [raw_of(walk(400)), raw_of(walk(100))], WIDTH, HEIGHT)
        self.assertAlmostEqual(float(paired[0][0, 0, 0]), 100, delta=1)
        self.assertAlmostEqual(float(paired[1][0, 0, 0]), 400, delta=1)

    def test_unreadable_raw_rig_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "rig.json"
            bad.write_text("{not json")
            raws, errors = rig_qa.load_raws([bad, Path(folder) / "absent.json"])
        self.assertEqual((raws, len(errors)), ([], 2))


class Body:
    """A person mask: the box around the figure as it really stands."""

    def __init__(self, pose):
        self.low, self.high = pose.min(0) - 5, pose.max(0) + 5

    def covers(self, points, _reach):
        return np.all((points >= self.low) & (points <= self.high), axis=1)


class RebuiltTest(unittest.TestCase):
    """A figure built for someone cut off by the picture edge is a declared guess."""

    def doc(self, served, rebuilt=()):
        doc = document(served)
        if rebuilt:
            doc["characters"][0]["rebuilt"] = list(rebuilt)
        return doc

    def off(self, served, read, rebuilt=(), masks=None, guessed=(), lengths="measured", want="off_body"):
        doc = self.doc(served, rebuilt)
        doc["characters"][0]["boneLengths"] = lengths
        for name in guessed:
            states = doc["characters"][0]["states"][name]
            for t in rebuilt:
                states[t] = "missing"
        character = people(doc)[0]
        raw = rig_qa_motion.match_raw([character], [raw_of(read)], WIDTH, HEIGHT)[0]
        source = {"width": WIDTH, "height": HEIGHT, "masks": masks}
        found = rig_qa_motion.check_off_body(character, raw, SHOTS, FPS, source, (WIDTH, HEIGHT))
        return of([i for i in found if i["severity"] != "low"], want)

    def moved(self, *names, by=150):
        served = walk(200)
        for name in names:
            served[5:9, list(BODY).index(name)] += by
        return served

    def test_a_guessed_joint_away_from_a_refused_reading_is_not_a_fault(self):
        served = self.moved("wrist_L")
        masks = {t: Body(walk(200)[t]) for t in range(FRAMES)}
        self.assertEqual(self.off(served, walk(200), range(5, 9), masks, guessed=["wrist_L"]), [])

    def test_read_joints_of_a_rebuilt_figure_must_be_where_they_were_read(self):
        masks = {t: Body(walk(200)[t]) for t in range(FRAMES)}
        for names in (["wrist_L"], ["wrist_L", "wrist_R"], ["wrist_L", "wrist_R", "ankle_L", "ankle_R"]):
            for lengths in ("measured", "foreshortened", "fixed"):
                with self.subTest(joints=len(names), lengths=lengths):
                    found = self.off(self.moved(*names), walk(200), range(5, 9), masks, lengths=lengths)
                    self.assertEqual(found, [("P1", 5, 8)])
        self.assertEqual(self.off(walk(200), walk(200), range(5, 9), masks), [])

    def test_fixed_bones_may_miss_a_reading_by_what_their_length_forces(self):
        read = walk(200)
        wrist, elbow = list(BODY).index("wrist_L"), list(BODY).index("elbow_L")
        # This person's arm is read 60 px longer than the rig's bone for a while.
        read[5:9, wrist] += (read[5:9, wrist] - read[5:9, elbow]) * 60 / 55
        masks = {t: Body(walk(200)[t]) for t in range(FRAMES)}
        served = walk(200)
        for t in range(5, 9):       # the rig: its own lengths, laid on the joints read
            served[t] += (read[t] - served[t]).mean(axis=0)
        self.assertEqual(self.off(served, read, range(5, 9), masks, lengths="fixed"), [])
        self.assertEqual(self.off(served, read, range(5, 9), masks), [("P1", 5, 8)])

    def test_a_rebuilt_figure_without_a_mask_is_said_to_be_unchecked(self):
        for masks in (None, {}, {t: Body(walk(200)[t]) for t in range(5)}):
            found = self.off(walk(200), walk(200), range(5, 9), masks, want="mask_unmeasured")
            self.assertEqual(found, [("P1", 5, 8)])
        self.assertEqual(self.off(walk(200), walk(200), (), None, want="mask_unmeasured"), [])
        self.assertIn("mask_unmeasured", rig_qa.GATE["off_body"][0])
        self.assertIn("mask_unmeasured", rig_qa_verdict.UNMEASURED_PARTS)

    def test_a_guess_that_lies_off_the_readings_is_found(self):
        read, served = walk(200), walk(200)
        served[5:9] += 150
        self.assertEqual(self.off(served, read, range(5, 9)), [("P1", 5, 8)])

    def test_a_guess_off_the_persons_mask_is_found_without_readings(self):
        real = walk(200)
        served = real.copy()
        served[5:9] += 150
        masks = {t: Body(real[t]) for t in range(FRAMES)}
        self.assertEqual(self.off(served, served, range(5, 9), masks), [("P1", 5, 8)])
        self.assertEqual(self.off(real, real, range(5, 9), masks), [])
        # Only rebuilt figures are held to the mask.
        self.assertEqual(self.off(served, served, (), masks), [])

    def test_a_jumping_guessed_limb_is_found(self):
        served = walk(200)
        wrist = list(BODY).index("wrist_L")
        served[20, wrist] += 120
        doc = self.doc(served)
        doc["characters"][0]["states"]["wrist_L"] = ["missing"] * FRAMES
        self.assertEqual(of(rig_qa_motion.check_jumps(people(doc)[0], SHOTS, FPS), "limb_jump"), [])
        doc["characters"][0]["rebuilt"] = [20]
        self.assertTrue(of(rig_qa_motion.check_jumps(people(doc)[0], SHOTS, FPS), "limb_jump"))


class FactTest(unittest.TestCase):
    """What a finding measured, so that an answer is only taken for that."""

    def test_findings_say_which_joints_or_which_limb(self):
        served = walk(200)
        served[5:9] += 150
        character = people(document(served))[0]
        raw = rig_qa_motion.match_raw([character], [raw_of(walk(200))], WIDTH, HEIGHT)[0]
        found = rig_qa_motion.check_off_body(character, raw, SHOTS, FPS)
        self.assertEqual(found[0]["fact"], sorted(BODY))
        served = walk(200)
        served[20, list(BODY).index("wrist_L")] += 120
        jumps = [i for i in rig_qa_motion.check_jumps(people(document(served))[0], SHOTS, FPS) if i["check"] == "limb_jump"]
        self.assertEqual(jumps[0]["fact"], ["wrist_L"])


class MotionTest(unittest.TestCase):
    def test_teleport_is_a_jump_but_not_across_a_cut(self):
        pose = walk(200)
        pose[20:] += (200, 0)
        inside = rig_qa_motion.check_jumps(people(document(pose))[0], SHOTS)
        cut = rig_qa_motion.check_jumps(people(document(pose, cuts=[20]))[0], rig_qa.shot_ids([20], FRAMES))
        self.assertEqual(of(inside, "root_jump"), [("P1", 20, 20)])
        self.assertEqual(cut, [])

    def test_fast_steady_movement_is_not_a_jump(self):
        pose = walk(0) + np.arange(FRAMES)[:, None, None] * np.array([40., 0])
        self.assertEqual(rig_qa_motion.check_jumps(people(document(pose))[0], SHOTS), [])

    def test_short_appearance_is_flicker(self):
        character = people(document(walk(200)))[0]
        character.shown[:] = False
        character.shown[10:14] = True
        found = rig_qa_motion.check_flicker(character, SHOTS, FPS)
        self.assertEqual(of(found, "flicker_on"), [("P1", 10, 13)])

    def test_legs_that_exchange_places_are_a_swap(self):
        pose = walk(200)
        names = list(BODY)
        for pair in (("knee_L", "knee_R"), ("ankle_L", "ankle_R")):
            a, b = (names.index(n) for n in pair)
            pose[30:, [a, b]] = pose[30:, [b, a]]
        found = rig_qa_motion.check_swaps(people(document(pose))[0], SHOTS)
        self.assertEqual(of(found, "swap"), [("P1", 30, 30)])


class IdentityTest(unittest.TestCase):
    def colours(self, *levels):
        return np.stack([np.tile(np.array([level, 128, 128], float), (FRAMES, 2, 1)) for level in levels])

    def test_rig_on_someone_else_is_found_even_when_that_person_has_no_rig(self):
        characters = people(document(walk(100), walk(400)))
        characters[0].shown[20:30] = False
        colours = self.colours(130, 20)
        colours[1, 20:30] = colours[0, 0]
        found, blind = rig_qa.check_identity(characters, colours, SHOTS, FPS)
        self.assertEqual((of(found, "wrong_person"), blind), ([("P2", 20, 29)], []))

    def test_people_dressed_alike_are_reported_as_blind(self):
        found, blind = rig_qa.check_identity(people(document(walk(100), walk(400))),
                                             self.colours(100, 104) + np.random.default_rng(0).normal(0, 5, (2, 48, 2, 3)),
                                             SHOTS, FPS)
        self.assertEqual((found, blind), ([], ["P1+P2"]))


class PeopleAndCameraTest(unittest.TestCase):
    def test_person_without_rig_and_rig_without_person(self):
        boxes = np.array([[400, 80, 500, 340]], float)
        lonely, empty, needed = rig_qa.match_people(boxes, np.array([.9]), [("P1", walk(100)[0])], HEIGHT)
        self.assertEqual((len(lonely), empty, needed), (1, ["P1"], 1))

    def test_a_collapsed_rig_does_not_cover_a_person(self):
        boxes = np.array([[150, 80, 260, 340]], float)
        dot = np.full((len(BODY), 2), 200.)
        lonely, _empty, _needed = rig_qa.match_people(boxes, np.array([.9]), [("P1", dot)], HEIGHT)
        self.assertEqual(len(lonely), 1)

    def test_small_background_person_is_ignored(self):
        boxes = np.array([[400, 80, 420, 130]], float)
        self.assertEqual(rig_qa.match_people(boxes, np.array([.9]), [], HEIGHT), ([], [], 0))

    def test_distant_onlooker_next_to_a_performer_is_ignored(self):
        boxes = np.array([[60, 40, 180, 340], [400, 80, 440, 180]], float)
        lonely, _empty, needed = rig_qa.match_people(boxes, np.array([.9, .9]), [], HEIGHT)
        self.assertEqual((len(lonely), needed), (1, 1))

    def test_frames_without_rigs_do_not_count_against_the_camera(self):
        frames = [{"valid": True, "position": [0, 0, 3], "rotation": [1, 0, 0, 0], "fovY": 40}] * 10
        camera = {"shots": [{"index": 0, "start": 0, "end": 10, "kind": "static", "confidence": "low",
                             "frames": frames},
                            {"index": 1, "start": 10, "end": 20, "kind": "blank", "confidence": "none",
                             "frames": []}]}
        active = np.arange(20) < 10
        self.assertEqual(rig_qa_motion.check_camera(camera, 20, active)[0]["no_camera_share"], 0.)

    def test_camera_jump_and_invalid_share(self):
        frames = [{"valid": t > 5, "position": [0, 0, 3], "rotation": [1, 0, 0, 0], "fovY": 40} for t in range(20)]
        frames[10] = {**frames[10], "position": [1, 0, 3]}
        camera = {"shots": [{"index": 0, "start": 0, "end": 20, "kind": "full3d", "confidence": "low",
                             "frames": frames}]}
        summary, found = rig_qa_motion.check_camera(camera, 20)
        self.assertEqual(summary["invalid_share"], .3)
        self.assertTrue(any(f["start"] <= 10 <= f["end"] for f in found))


    def test_a_shot_marked_for_its_roll_is_to_be_looked_at_not_failed(self):
        frames = [{"valid": True, "position": [0, 0, 3], "rotation": [1, 0, 0, 0], "fovY": 40}] * 20
        camera = {"shots": [{"index": 0, "start": 0, "end": 20, "kind": "planar", "confidence": "high",
                             "quality": {"rollParted": 23.}, "frames": frames}]}
        summary, found = rig_qa_motion.check_camera(camera, 20)
        self.assertEqual([(f["check"], f["severity"], f["start"], f["end"]) for f in found],
                         [("camera_roll", "medium", 0, 19)])
        verdict, checks = rig_qa_verdict.gate({"camera": rig_qa.GATE["camera"]}, found, {}, summary, {}, (.9, .25))
        self.assertEqual((verdict, checks["camera"]["status"], summary["no_camera_share"]), ("LOOK", "LOOK", 0.))


def item(check, severity, start=1, end=1, person="P1"):
    return {"check": check, "person": person, "start": start, "end": end, "severity": severity}


class VerdictTest(unittest.TestCase):
    camera = {"present": True, "no_camera_share": 0.}
    full = {"sampled_people": 10, "with_rig": 10, "share": 1.}

    def gate(self, found=(), coverage=None, not_run=()):
        return rig_qa_verdict.gate(rig_qa.GATE, list(found), coverage or self.full, self.camera, dict(not_run),
                                   (.9, .25))

    def test_three_levels(self):
        self.assertEqual(self.gate()[0], "PASS")
        self.assertEqual(self.gate([item("limb_jump", "medium")])[0], "LOOK")
        self.assertEqual(self.gate([item("duplicate", "high")])[0], "FAIL")
        self.assertEqual(self.gate([item("limb_jump", "low")])[0], "PASS")

    def test_not_checked_is_never_passed(self):
        verdict, checks = self.gate(not_run={"off_body": "no raw"})
        self.assertEqual((verdict, checks["off_body"]["status"]), ("FAIL", "NOT_CHECKED"))

    def test_hiding_every_rig_fails_coverage(self):
        verdict, checks = self.gate(coverage={"sampled_people": 10, "with_rig": 0, "share": 0.})
        self.assertEqual((verdict, checks["coverage"]["status"]), ("FAIL", "FAIL"))

    def test_dismissal_needs_a_reason_and_the_same_data(self):
        found = [item("limb_jump", "medium", 5, 8)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "review.json"
            decision = {**item("limb_jump", None, 0, 10), "decision": "dismissed", "reason": "fast kick, seen on strip"}
            path.write_text(json.dumps({"motion_sha256": "a", "items": [decision, {**decision, "reason": ""}]}))
            good, _note = rig_qa_verdict.load_review(path, "a")
            stale, _note = rig_qa_verdict.load_review(path, "b")
        self.assertEqual((len(good), stale), (1, []))
        _verdict, checks = self.gate(found)
        verdict, summary = rig_qa_verdict.review(found, checks, good)
        self.assertEqual((verdict, summary["open"], summary["sendable"]), ("PASS", 0, True))

    def test_confirmed_fault_is_not_sendable_and_is_listed(self):
        found = [item("limb_jump", "medium", 5, 8)]
        _verdict, checks = self.gate(found)
        decision = {**item("limb_jump", None, 0, 10), "decision": "confirmed", "reason": "arm leaves the body"}
        verdict, summary = rig_qa_verdict.review(found, checks, [decision])
        self.assertEqual((verdict, summary["open"], summary["sendable"]), ("FAIL", 0, False))
        lines = rig_qa_report.confirmed_lines(found)
        self.assertIn("arm leaves the body", "\n".join(lines))
        self.assertEqual(rig_qa_report.confirmed_lines([item("limb_jump", "medium")]), [])

    def pair(self):
        """Arms and legs swapped on the very same frame: two findings."""
        return [dict(item("swap", "medium", 126, 126), note="arm"), dict(item("swap", "medium", 126, 126), note="leg")]

    def answer(self, start, end, **extra):
        return {**item("swap", None, start, end), "decision": "dismissed", "reason": "see picture: false alarm", **extra}

    def settled(self, found, *decisions):
        _verdict, checks = self.gate(found)
        rig_qa_verdict.review(found, checks, list(decisions))
        return [i.get("note") for i in found if "review" in i]

    def test_every_finding_has_its_own_stable_id(self):
        found = [*self.pair(), item("swap", "medium", 5, 8), item("swap", "medium", 5, 8)]
        ids = [i["id"] for i in rig_qa_verdict.identify(found)]
        self.assertEqual(ids, ["swap:P1:126-126:arm", "swap:P1:126-126:leg", "swap:P1:5-8", "swap:P1:5-8#2"])
        self.assertEqual([i["id"] for i in rig_qa_verdict.identify(found)], ids)

    def test_a_decision_settles_only_the_finding_it_was_made_for(self):
        self.assertEqual(self.settled(self.pair(), self.answer(126, 126, id="swap:P1:126-126:leg")), ["leg"])
        self.assertEqual(self.settled(self.pair(), self.answer(126, 126, note="arm")), ["arm"])
        nested = [dict(item("swap", "medium", 120, 130), note="arm"), dict(item("swap", "medium", 126, 126), note="leg")]
        self.assertEqual(self.settled(nested, self.answer(120, 130, id="swap:P1:120-130:arm")), ["arm"])

    def test_an_old_decision_counts_only_where_it_is_unambiguous(self):
        self.assertEqual(self.settled(self.pair(), self.answer(126, 126)), [])
        self.assertEqual(self.settled(self.pair()[:1], self.answer(126, 126)), ["arm"])
        nested = [dict(item("swap", "medium", 120, 130), note="arm"), dict(item("swap", "medium", 126, 126), note="leg")]
        self.assertEqual(self.settled(nested, self.answer(120, 130)), ["arm"])
        wide = [*self.pair(), dict(item("swap", "medium", 50, 51), note="arm")]
        self.assertEqual(self.settled(wide, self.answer(0, 200)), ["arm"])
        self.assertEqual([i["start"] for i in wide if "review" in i], [50])

    def test_high_findings_cannot_be_dismissed(self):
        found = [item("duplicate", "high")]
        _verdict, checks = self.gate(found)
        decision = {**item("duplicate", None, 0, 9), "decision": "dismissed", "reason": "looks fine to me"}
        self.assertEqual(rig_qa_verdict.review(found, checks, [decision])[0], "FAIL")


class CastTest(unittest.TestCase):
    cast = {"version": 1, "rig": [{"id": "P1"}], "ignore": [{"area": [.5, 0, 1, 1]}]}
    spectator = [400, 80, 500, 340]

    def check(self, pose, cast):
        doc = document(pose)
        boxes = np.array([[pose[0, :, 0].min() - 10, 100, pose[0, :, 0].max() + 10, 340], self.spectator], float)
        samples = [(0, boxes, np.array([.9, .9]))]
        return rig_qa.check_people(doc, people(doc), samples, 6, (WIDTH, HEIGHT), [], cast)

    def test_ignore_area_drops_the_spectator(self):
        found, coverage = self.check(walk(100), rig_qa_cast.validate(self.cast))
        self.assertEqual((of(found, "person_without_rig"), coverage["ignored_by_cast"]), ([], 1))

    def test_ignore_area_cannot_hide_anyone_while_a_listed_person_is_missing(self):
        cast = {**self.cast, "rig": [{"id": "P1"}, {"id": "P2"}]}
        found, coverage = self.check(walk(100), cast)
        self.assertEqual((len(of(found, "person_without_rig")), coverage["ignored_by_cast"]), (1, 0))
        missing = rig_qa.check_cast(cast, people(document(walk(100))), FRAMES)
        self.assertEqual([(f["check"], f["person"]) for f in missing], [("missing_character", "P2")])

    def test_the_picture_of_a_person_without_a_rig_marks_them(self):
        pose = walk(100)
        doc = document(pose)
        found, _coverage = self.check(pose, None)
        item = next(f for f in found if f["check"] == "person_without_rig")
        box = [int(v) for v in self.spectator]
        self.assertEqual(item["boxes"], [[0, [box]]])
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        with mock.patch.object(rig_qa_report, "decode", lambda _video, _first, wanted: ((t, frame) for t in wanted)):
            tile = rig_qa_report._row(None, item, people(doc), np.ones(2), FRAMES)[0]
        picture = tile[22:]
        zoom = min(rig_qa_report.STRIP_WIDTH / WIDTH, rig_qa_report.STRIP_WIDTH / HEIGHT)    # the whole picture
        x, y = int(box[0] * zoom), int((box[1] + box[3]) / 2 * zoom)
        near = picture[y - 3:y + 4, x - 3:x + 4].astype(int)
        self.assertTrue(((near[:, :, 2] > 100) & (near[:, :, 0] < 60) & (near[:, :, 1] < 60)).any())

    def test_without_cast_nothing_is_decided_about_who_needs_a_rig(self):
        found, coverage = self.check(walk(100), None)
        self.assertEqual({f["severity"] for f in found if f["check"] == "person_without_rig"}, {"medium"})
        self.assertFalse(coverage["decides"])

    def test_the_torso_outside_reason_covers_only_as_many_people_as_have_it(self):
        doc = document(walk(100))
        doc["characters"][0]["present"] = [False] * FRAMES
        doc["characters"][0]["torsoOutside"] = list(range(FRAMES))
        boxes = np.array([[80, 100, 180, 340], self.spectator], float)
        note = lambda count: of_note(rig_qa.check_people(
            doc, people(doc), [(0, boxes[:count], np.full(count, .9))], 6, (WIDTH, HEIGHT), [], None))
        self.assertIn("no skeleton drawn on purpose", note(1))
        self.assertNotIn("somebody to rig", note(1))
        self.assertIn("besides them 1 person has no skeleton: is that somebody to rig?", note(2))

    def test_empty_cast_is_refused(self):
        with self.assertRaises(rig_qa_cast.CastError):
            rig_qa_cast.validate({"version": 1, "rig": []})


class RunTest(unittest.TestCase):
    def make(self, folder):
        writer = cv2.VideoWriter(str(folder / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        for _ in range(FRAMES):
            writer.write(np.full((HEIGHT, WIDTH, 3), 60, np.uint8))
        writer.release()
        (folder / "motion.json").write_text(json.dumps(document(walk(200), walk(202))))

    def test_writes_report_and_sheets_with_two_tiles_a_second(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.make(folder)
            report = rig_qa.run(folder / "motion.json", folder / "v.mp4", folder / "out", workers=2)
            sheet = cv2.imread(str(folder / "out" / "sheet_01.jpg"))
            self.assertEqual(len(report["tiles"]), 4)
            self.assertEqual(sheet.shape[1], 4 * rig_qa.TILE_WIDTH)
            self.assertEqual(of(report["findings"], "duplicate"), [("P1+P2", 0, 47)])
            self.assertEqual(report["verdict"], "FAIL")
            self.assertEqual(report["checks"]["coverage"]["status"], "NOT_CHECKED")
            self.assertTrue((folder / "out" / report["strips"][0]["file"]).is_file())
            self.assertIn("Two skeletons on one person", (folder / "out" / "report.md").read_text(encoding="utf-8"))

    def test_broken_detector_is_not_checked_and_does_not_hang(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.make(folder)
            report = rig_qa.run(folder / "motion.json", folder / "v.mp4", folder / "out",
                                model_dir=folder / "no-models", workers=2)
            self.assertEqual(report["checks"]["person_without_rig"]["status"], "NOT_CHECKED")


class DetectionCacheTest(unittest.TestCase):
    def test_saved_detections_come_back_and_a_damaged_file_does_not(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "d" / "x.json"
            found = [(6, np.array([[1., 2., 30., 40.]]), np.array([.9])), (12, np.zeros((0, 4)), np.zeros(0))]
            rig_qa_detect.save_cache(path, found)
            frames = rig_qa_detect.load_cache(path)
            self.assertEqual([t for t, _b, _s in frames], [6, 12])
            self.assertEqual(frames[1][1].shape, (0, 4))
            path.write_text("[[6,")
            self.assertIsNone(rig_qa_detect.load_cache(path))




class TileFrameNumberTest(unittest.TestCase):
    """A picture an agent and a person both read says both numbers."""

    def test_a_tile_says_the_tools_frame_and_the_web_frame(self):
        with mock.patch.object(rig_qa_report.cv2, "putText") as written:
            rig_qa_report.draw_tile(np.zeros((90, 160, 3), np.uint8), 126, [], 1., [])
        self.assertEqual(written.call_args.args[1].strip(), "frame 127 (f126)")

    def test_a_change_of_the_pictures_makes_stored_reports_stale(self):
        self.assertLessEqual({"rig_qa_report", "rig_qa_pins"}, set(rig_qa_verdict.RULE_FILES))


if __name__ == "__main__":
    unittest.main()


class AlikeTest(unittest.TestCase):
    """People the clothing colours cannot tell apart, judged by their paths."""

    def check(self, first, second, shots=SHOTS, hidden=()):
        characters = people(document(first, second))
        for who, start, end in hidden:
            characters[who].shown[start:end] = False
        colours = np.full((2, FRAMES, 2, 3), 100.)
        found, blind = rig_qa.check_identity(characters, colours, shots, FPS)
        self.assertEqual(blind, ["P1+P2"])
        return [(f["check"], r["person"], r["start"], r["end"], f["severity"])
                for f in found for r in f.get("ranges", [f])]

    def test_people_who_stay_apart_cannot_have_been_traded(self):
        self.assertEqual(self.check(walk(100), walk(450)), [])

    def test_a_crossing_is_shown_to_a_viewer(self):
        first, second = walk(100), walk(100)
        for t in range(FRAMES):
            first[t, :, 0] += 8 * t
            second[t, :, 0] += 300 - 6 * t
        found = self.check(first, second)
        self.assertEqual([(f[0], f[1], f[4]) for f in found], [("identity_unsure", "P1+P2", "medium")])
        self.assertTrue(found[0][2] < 21 < found[0][3])

    def test_passing_where_the_other_was_lost_counts_as_meeting(self):
        first, second = walk(100), walk(450)
        second[24:, :, 0] -= 330
        found = self.check(first, second, hidden=[(0, 12, FRAMES)])
        self.assertEqual([f[0] for f in found], ["identity_unsure"])

    def test_returning_while_the_other_is_gone_is_asked_about(self):
        found = self.check(walk(100), walk(450), hidden=[(0, 20, 30), (1, 16, 40)])
        self.assertEqual([(f[0], f[2]) for f in found], [("identity_unsure", 30)])

    def test_a_cut_is_asked_about(self):
        shots = (np.arange(FRAMES) >= 20).astype(int)
        self.assertEqual(self.check(walk(100), walk(450), shots), [("identity_unsure", "P1+P2", 20, 20, "medium")])


class PeopleTest(unittest.TestCase):
    """Who the detector asks a rig for."""

    def people(self, boxes, scores, cast=None, frames=range(0, FRAMES, 6)):
        characters = people(document(walk(100)))
        detections = [(t, np.array(boxes, float).reshape(-1, 4), np.array(scores, float)) for t in frames]
        doc = document(walk(100))
        return rig_qa.check_people(doc, characters, detections, 6, (WIDTH, HEIGHT), [], cast)

    def test_a_weak_second_box_does_not_take_the_rig_from_the_certain_one(self):
        rigged = walk(100)[0]
        tight = [*rigged.min(0), *rigged.max(0)]
        loose = [tight[0] - 90, tight[1], tight[2] + 90, tight[3] - 30]
        found, coverage = self.people([loose, tight], [.9, .2], frames=[0])
        self.assertEqual((found, coverage["with_rig"]), ([], 1))

    def test_an_onlooker_crowd_counts_no_more_than_the_listed_people_missing(self):
        boxes = [[300, 40, 380, 300], [420, 60, 480, 290], [520, 60, 570, 280]]
        cast = {"version": 1, "rig": [{"id": "P1"}, {"id": "P2"}], "ignore": [{"area": [0, 0, 1, 1]}]}
        rigged = walk(100)[0]
        characters = people(document(walk(100)))
        detections = [(t, np.array(boxes if t else [[*rigged.min(0), *rigged.max(0)]], float),
                       np.full(3 if t else 1, .9)) for t in range(0, FRAMES, 6)]
        found, coverage = rig_qa.check_people(document(walk(100)), characters, detections, 6, (WIDTH, HEIGHT), [],
                                              cast)
        self.assertEqual(max(f["value"] for f in found if f["check"] == "person_without_rig"), 2)
        self.assertEqual(coverage["ignored_by_cast"], 7)     # one of three in the seven samples with a crowd


class MembersTest(unittest.TestCase):
    """A cast made from the members of a scene: they are who must be rigged."""

    boxes = [[300, 40, 380, 300], [420, 60, 480, 290]]

    def people(self, members, scores=None):
        rigged = walk(100)[0]
        doc = document(walk(100))
        detections = [(t, np.array([[*rigged.min(0), *rigged.max(0)], *self.boxes], float), np.full(3, .9))
                      for t in range(0, FRAMES, 6)]
        cast = rig_qa_cast.validate({"version": 1, "derived": True, "rig": [{"id": name} for name in members]})
        return rig_qa.check_people(doc, people(doc), detections, 6, (WIDTH, HEIGHT), [], cast)

    def test_people_beyond_the_members_are_one_question(self):
        found, coverage = self.people(["P1"])
        self.assertEqual([(f["check"], f["severity"], f["value"]) for f in found], [("extra_people", "medium", 2)])
        self.assertIn("2 other people on the picture have no skeleton, do they need one?", found[0]["note"])
        self.assertTrue(found[0]["boxes"])
        self.assertEqual((coverage["decides"], coverage["ignored_by_cast"] > 0), (False, True))
        self.assertIn("extra_people", rig_qa.GATE["person_without_rig"][0])

    def test_questions_about_who_is_rigged_are_for_a_person(self):
        found, _coverage = self.people(["P1", "P2"])
        self.assertEqual([f.get("person_only") for f in found], [True, True])

    def test_a_member_without_a_rig_is_still_missing(self):
        found, _coverage = self.people(["P1", "P2"])
        self.assertEqual(sorted((f["check"], f["severity"], f["value"]) for f in found),
                         [("extra_people", "medium", 1), ("person_without_rig", "medium", 1)])


class FrameNumberTest(unittest.TestCase):
    def test_a_person_reads_frame_numbers_from_one(self):
        places = [{"start": 0, "end": 5, "person": "P1"}, {"start": 9, "end": 9, "person": "P1"}]
        self.assertEqual(rig_qa_common.grouped("x", "P1", places, "medium", "n")["note"], "n: film frames 1-6, 10-10")


class FlowTest(unittest.TestCase):
    """The limb on screen against the picture under it."""

    def run_flow(self, picture_step, drawn_step):
        rng = np.random.default_rng(3)
        texture = cv2.GaussianBlur(rng.integers(0, 255, (HEIGHT, WIDTH), np.uint8), (5, 5), 0)
        poses = np.stack([walk(200)[0] + (drawn_step * t, 0) for t in range(FRAMES)])
        characters = people(document(poses))
        follow = rig_qa_flow.Follow(characters, FPS)
        for t in range(FRAMES):
            shift = np.float32([[1, 0, picture_step * t], [0, 1, 0]])
            follow.add(t, cv2.warpAffine(texture, shift, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT), 1.)
        return rig_qa_flow.check_flow(characters, follow.out, SHOTS, FPS, (WIDTH, HEIGHT))

    def test_limbs_that_move_with_the_picture_are_not_reported(self):
        self.assertEqual(self.run_flow(3, 3), [])

    def test_limbs_that_stay_behind_the_picture_are_shown_to_a_viewer(self):
        found = [f for f in self.run_flow(28, 0) if f["check"] == "flow_mismatch"]
        self.assertEqual({(f["check"], f["severity"]) for f in found}, {("flow_mismatch", "medium")})
        self.assertEqual(len(found), 4)          # both wrists and both ankles


class HeldTest(unittest.TestCase):
    def test_a_rig_held_over_another_person_is_shown_to_a_viewer(self):
        characters = people(document(walk(200), walk(215)))
        characters[1].present[20:30] = False
        found = rig_qa.check_held(characters, SHOTS, FPS)
        self.assertEqual([(f["person"], f["start"], f["end"], f["severity"]) for f in found],
                         [("P2", 20, 29, "medium")])

    def test_a_rig_held_where_nobody_is_stays_quiet(self):
        characters = people(document(walk(100), walk(450)))
        characters[1].present[20:30] = False
        self.assertEqual(rig_qa.check_held(characters, SHOTS, FPS), [])

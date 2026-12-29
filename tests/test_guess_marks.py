"""Guessed bones are marked, everywhere the same, and never hidden."""

import csv
import hashlib
import io
import json
import sys
import types
import unittest
import zipfile
from unittest import mock

import numpy as np

from clip2rig.interchange import build, place, quality, readback, schema, service, quality_film
from clip2rig.motion import guess
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.pipeline import served_motion, write_motion_project
from clip2rig.pose import head_point
from clip2rig.tracking.ownership_rules import masked
from tests import export_samples
from tests.export_case import Case
from tools import scene_film_moho, scene_film_view, scene_film_world

FPS = 24.
# Inside one shot of the samples (their camera cuts at frame 18): a cut ends a spell.
LOST = range(8, 16)
FORMATS = ("json", "moho", "gltf", "blender", "bvh", "spine", "aftereffects", "csv")


def lose(motion, joint, frames):
    out = [{**f, "joints": dict(f["joints"])} for f in motion["frames"]]
    for t in frames:
        out[t]["joints"][joint] = {**out[t]["joints"][joint], "status": "missing"}
    return {**motion, "frames": out}


def served(frames=LOST):
    motion = export_samples.motion(640, 360, FPS, "foreshortened", .3)
    return guess.mark(lose(motion, "left_elbow", frames))


def document():
    return build.document([("P1", "A", served())], export_samples.camera(640, 360, FPS))


def column(doc, joint):
    character = doc["characters"][0]
    return guess.column(character)[:, [j["name"] for j in character["joints"]].index(joint)]


class Steady(unittest.TestCase):
    def settle(self, guessed, shown=None, cuts=()):
        raw = np.zeros((60, 1), bool)
        raw[list(guessed)] = True
        out = guess.steady(raw, np.ones(60, bool) if shown is None else shown, cuts, FPS)
        return guess.ranges(out[:, 0])

    def test_one_guessed_frame_is_marked_long_enough_to_be_seen(self):
        (start, end), = self.settle([30])
        self.assertTrue(start <= 30 < end)
        self.assertEqual(end - start, 6)

    def test_a_short_reading_between_two_guesses_is_marked_too(self):
        self.assertEqual(self.settle([*range(10, 20), *range(25, 40)]), [(10, 40)])
        self.assertEqual(len(self.settle([*range(10, 20), *range(35, 45)])), 2)

    def test_a_mark_stops_at_a_cut_and_where_the_character_is_gone(self):
        self.assertEqual(self.settle([29], cuts=[30]), [(24, 30)])
        shown = np.ones(60, bool)
        shown[30:] = False
        self.assertEqual(self.settle([29, 35], shown=shown), [(24, 30)])


class Served(unittest.TestCase):
    def test_both_bones_at_a_joint_nobody_saw_are_marked_and_no_position_moves(self):
        before = export_samples.motion(640, 360, FPS, "foreshortened", .3)
        before = lose(before, "left_elbow", LOST)
        made = guess.mark(before)
        self.assertEqual(made["frames"][12]["drawAsGuess"], ["left_elbow", "left_front_paw"])
        self.assertNotIn("drawAsGuess", made["frames"][30])
        self.assertEqual([f["joints"] for f in made["frames"]], [f["joints"] for f in before["frames"]])
        self.assertEqual(guess.mark(made), made)

    def test_the_motion_the_app_serves_is_marked(self):
        raw = export_samples.motion(640, 360, FPS, "measured", .3)
        raw = lose({**raw, "method": "creature"}, "left_elbow", LOST)
        self.assertIn("left_elbow", served_motion(raw)["frames"][12]["drawAsGuess"])


class Document(Case):
    def test_a_document_says_read_guessed_or_outside_and_why(self):
        doc = document()
        character = doc["characters"][0]
        self.assertEqual(character["missingReason"]["elbow_L"][12], "unread")
        self.assertIsNone(character["missingReason"]["elbow_L"][30])
        self.assertTrue(column(doc, "wrist_L")[12])
        positions = dict(character["positions"])
        positions["elbow_L"] = [[9., 0.]] * doc["frameCount"]
        self.assertEqual(guess.reasons({**character, "positions": positions}, 640, 360)["elbow_L"][12], "outside")

    def test_a_document_without_the_fields_is_read_everywhere(self):
        character = {k: v for k, v in document()["characters"][0].items()
                     if k not in ("drawAsGuess", "missingReason")}
        doc = schema.validate({**document(), "characters": [character]})
        self.assertFalse(guess.column(doc["characters"][0]).any())

    def test_a_wrong_field_is_refused(self):
        doc = document()
        bad = {**doc["characters"][0], "missingReason": {"elbow_L": ["hidden"] * doc["frameCount"]}}
        with self.assertRaises(schema.MotionError):
            schema.validate({**doc, "characters": [bad]})

    def test_the_head_bone_takes_the_mark_of_the_face(self):
        doc = build.document([("P1", "A", guess.mark(lose(export_samples.motion(640, 360, FPS, "foreshortened", .3),
                                                          "nose", LOST)))], None)
        joined = head_point.with_joint(doc["characters"][0])
        self.assertTrue(joined["drawAsGuess"][head_point.BONE][12])


class Exports(Case):
    def test_every_format_keeps_the_mark_or_says_that_it_cannot(self):
        doc = document()
        for key in FORMATS:
            with self.subTest(format=key):
                path = self.write(key, doc)
                expected = self.expect(key, doc)
                readback.verify(expected, key, path)
                unmarked = {k: v for k, v in expected["characters"][0].items() if k != "drawAsGuess"}
                plain = {**expected, "characters": [unmarked]}
                notes = service.export_notes(doc, key)
                if key == "bvh":
                    self.assertIn("P1 left elbow 9-16", notes)          # frames from 1
                else:
                    self.assertNotIn("elbow_L", notes)
                    # The reader does look at the mark: a file of another document is refused.
                    with self.assertRaises(readback.ReadbackError):
                        readback.verify(plain, key, path)

    def test_a_guessed_bone_stays_where_it_is_held_and_visible(self):
        marked, plain = document(), document()
        plain["characters"][0].pop("drawAsGuess")
        for key in ("bvh", "spine"):
            a = self.write(key, marked)
            if a.suffix == ".zip":         # the BVH with its list of guesses beside it
                with zipfile.ZipFile(a) as archive:
                    a = archive.read("P1.bvh").decode()
            else:
                a = a.read_text(encoding="utf-8")
            b = self.write(key, plain).read_text(encoding="utf-8")
            if key == "spine":
                a, b = json.loads(a), json.loads(b)
                a.pop("events")
                a["animations"]["video"].pop("events")
            self.assertEqual(a, b)


class Moho(Case):
    def layers(self, path):
        with zipfile.ZipFile(path) as archive:
            project = json.loads(archive.read("Project.mohoproj"))
        layer = next(x for x in project["layers"] if x["type"] == "BoneLayer")
        return project, {child["name"]: child for child in layer["layers"]}

    def test_the_job_file_fades_the_guessed_bones_only(self):
        path = write_motion_project(served(), self.root / "a.moho", fixed=True)
        _project, art = self.layers(path)
        keys = art["Vector - upper_arm_L"]["layer_effects"]["alpha"]
        self.assertEqual((keys["when"], keys["val"]), ([0, 9, 17], [1., guess.PALE, 1.]))
        self.assertNotIn("alpha", {k for k, v in art["Vector - upper_arm_R"]["layer_effects"].items()
                                   if k == "alpha" and len(v["when"]) > 1})

    def test_a_file_with_bones_only_says_it_in_words(self):
        path = write_motion_project(served(), self.root / "a.moho", fixed=True, vector=False)
        self.assertIn("P1 upper_arm_L 9-16", self.layers(path)[0]["comment"])   # frames from 1


class Film(unittest.TestCase):
    def draw(self, marked):
        doc = document()
        if not marked:
            doc["characters"][0].pop("drawAsGuess")
        person = scene_film_world.Scene(doc).people[0]
        points = person.screen[12] * [1080, -1080] + [960, 540]     # a close-up on a 1080p panel
        image = np.full((1080, 1920, 3), 128, np.uint8)
        scene_film_view.figure(image, person, points, (200, 120, 40), 4, 12, 12)
        joint = [j["name"] for j in person.character["joints"]].index("elbow_L")
        ends = points[[person.parents[joint], joint]]
        along = [ends[0] + (ends[1] - ends[0]) * s for s in np.linspace(.2, .8, 60)]
        return np.array([not (image[int(y), int(x)] == 128).all() for x, y in along])

    def test_a_guessed_bone_is_dashed_not_gone(self):
        solid, guessed = self.draw(False), self.draw(True)
        self.assertTrue(solid.all())
        self.assertTrue(guessed.any())
        self.assertGreater((~guessed).sum(), 5)


class AnotherMembersBody(Case):
    """Frames ownership takes from a member: drawn nowhere, however short."""

    def raw(self):
        raw = export_samples.motion(640, 360, FPS, "measured", .3)
        raw = {**raw, "method": "creature"}
        return masked(raw, [(8, 11)])       # three frames: far shorter than a hidden absence

    def test_the_web_is_told_in_both_served_motions(self):
        served_frames = served_motion(self.raw())
        for data in (served_frames, fixed_rig(served_frames, raw=self.raw(), mode="foreshortened")):
            frame = data["frames"][9]
            self.assertTrue(frame["heldByOther"])
            self.assertFalse(frame["drawn"])
            self.assertNotIn("drawAsGuess", frame)

    def test_a_short_absence_of_its_own_is_held_and_drawn(self):
        motion = export_samples.motion(640, 360, FPS, "measured", .3)
        motion["frames"][9]["available"] = False
        self.assertTrue(guess.mark(motion)["frames"][9]["drawn"])
        self.assertNotIn("drawn", guess.mark(motion)["frames"][10])

    def test_film_exports_and_readers_give_the_same_answer(self):
        doc = build.document([("P1", "A", served_motion(self.raw()))], None)
        character = doc["characters"][0]
        self.assertEqual(character["heldByOther"], [8, 9, 10])
        shown = place.visible(doc, character)
        self.assertEqual(np.flatnonzero(~shown).tolist(), [8, 9, 10])
        self.assertEqual(scene_film_world.Scene(doc).people[0].shown.tolist(), shown.tolist())
        for key in ("json", "moho", "csv", "spine"):
            with self.subTest(format=key):
                path = self.write(key, doc)
                expected = self.expect(key, doc)
                readback.verify(expected, key, path)

    def test_a_short_absence_kept_beside_a_rebuilt_figure_is_hidden_in_every_format(self):
        kept = [8, 9, 10]
        doc = build.document([("P1", "A", served_motion(export_samples.motion(640, 360, FPS, "measured", .3)))], None)
        present = [t not in kept for t in range(doc["frameCount"])]
        doc = {**doc, "characters": [{**doc["characters"][0], "present": present, place.ABSENT: kept}]}
        schema.validate(doc)
        self.assertEqual(np.flatnonzero(~place.visible(doc, doc["characters"][0])).tolist(), kept)
        for key in FORMATS:
            with self.subTest(format=key):
                readback.verify(self.expect(key, doc), key, self.write(key, doc))

    def test_a_frame_outside_the_video_is_refused(self):
        doc = document()
        for field in (place.HELD, place.ABSENT):
            with self.subTest(field), self.assertRaises(schema.MotionError):
                schema.validate({**doc, "characters": [{**doc["characters"][0], field: [doc["frameCount"]]}]})


class OneSize(unittest.TestCase):
    """The head bone's usual length comes from frames whose torso was read."""

    def served(self):
        motion = export_samples.motion(640, 360, FPS, "foreshortened", .3)
        for t, frame in enumerate(motion["frames"]):
            frame["headOffset"] = [0, -20. * frame["scale"]]
            if t >= 6:
                frame["joints"]["pelvis"]["status"] = "missing"
                frame["headOffset"] = [0, -60. * frame["scale"]]
        return motion

    def test_the_job_file(self):
        frames = head_point.with_bone(self.served())["frames"]
        self.assertAlmostEqual(frames[0]["lengthFactors"][head_point.BONE], 1.)
        self.assertAlmostEqual(frames[30]["lengthFactors"][head_point.BONE], 3.)

    def test_the_document(self):
        doc = build.document([("P1", "A", self.served())], None)
        factors = head_point.with_joint(doc["characters"][0])["lengthFactors"][head_point.BONE]
        self.assertAlmostEqual(factors[0], 1., 2)
        self.assertAlmostEqual(factors[30], 3., 2)


class EveryPlace(Case):
    def test_the_job_files_head_bone_takes_the_mark_of_the_face(self):
        motion = guess.mark(lose(export_samples.motion(640, 360, FPS, "foreshortened", .3), "nose", LOST))
        marked = head_point.with_bone(motion)["frames"][12]["drawAsGuess"]
        self.assertTrue({head_point.BONE, head_point.TOP} <= set(marked))

    def test_the_fixed_rig_is_marked(self):
        raw = lose({**export_samples.motion(640, 360, FPS, "measured", .3), "method": "creature"},
                   "left_front_paw", LOST)
        self.assertIn("left_front_paw", fixed_rig(raw, mode="foreshortened")["frames"][12]["drawAsGuess"])

    def test_the_csv_adds_its_columns_last_and_gives_a_reason_only_where_missing(self):
        doc = document()
        rows = list(csv.reader(io.StringIO(self.write("csv", doc).read_text(encoding="utf-8"))))
        self.assertEqual(rows[0][-4:], ["guessed", "missing_reason", "held", "camera_state"])
        table = [dict(zip(rows[0], row)) for row in rows[1:]]
        elbow = {row["frame"]: row for row in table if row["joint"] == "elbow_L"}
        self.assertEqual((elbow["12"]["missing_reason"], elbow["30"]["missing_reason"]), ("unread", ""))

    def test_a_joint_below_the_picture_is_outside(self):
        character = document()["characters"][0]
        positions = {**character["positions"], "elbow_L": [[0., -9.]] * len(character["present"])}
        self.assertEqual(guess.reasons({**character, "positions": positions}, 640, 360)["elbow_L"][12], "outside")

    def test_a_long_list_of_spells_is_cut_short(self):
        words = guess.summary([("P1", "left_elbow", t, t + 6) for t in range(0, 4000, 8)])
        self.assertLess(len(words), 1000)
        self.assertIn("more stretches", words)

    def test_the_film_draws_a_guessed_head_as_a_broken_ring(self):
        doc = build.document([("P1", "A", guess.mark(lose(
            export_samples.motion(640, 360, FPS, "foreshortened", .3), "nose", LOST)))], None)
        person = scene_film_world.Scene(doc).people[0]
        for t, broken in ((12, True), (30, False)):
            points = person.screen[t] * [540, -540] + [960, 540]
            image = np.full((1080, 1920, 3), 128, np.uint8)
            scene_film_view.figure(image, person, points, (200, 120, 40), 4, 30, t)
            turn = np.linspace(0, 2 * np.pi, 200)
            ring = points[person.head] + 30 * np.column_stack([np.cos(turn), np.sin(turn)])
            drawn = np.array([(image[int(round(y)), int(round(x))] != 128).any() for x, y in ring])
            self.assertEqual(bool((~drawn).sum() > 10), broken, t)

    def test_the_film_reads_the_fade_of_the_moho_file(self):
        layer = lambda keys: types.SimpleNamespace(raw={"layer_effects": {"alpha": {"when": keys}}}, opacity=1.)
        layers = {"faded": layer([0, 9]), "plain": layer([0])}
        channel = types.SimpleNamespace(from_moho=lambda alpha: alpha["when"])
        scene_film_moho._fades(types.SimpleNamespace(layers=layers), channel)
        self.assertEqual((layers["faded"].opacity, layers["plain"].opacity), ([0, 9], 1.))

    def test_the_mark_and_its_reason_do_not_change_what_a_decision_hangs_on(self):
        marked = document()
        bare = {**marked, "characters": [{k: v for k, v in c.items() if k not in ("drawAsGuess", "missingReason")}
                                         for c in marked["characters"]]}
        self.assertEqual(quality.checked_text(marked), quality.checked_text(bare))

    def test_the_film_is_drawn_with_the_marks_the_checked_file_leaves_out(self):
        doc = document()
        folder = self.root / hashlib.sha256(quality.checked_text(doc).encode("utf-8")).hexdigest()
        folder.mkdir()
        target = {"members": [], "camera_dir": self.root}
        with mock.patch.object(service, "export_document", return_value=doc), \
                mock.patch.object(service, "has_camera", return_value=True):
            drawn = quality_film._drawn(target, .5, True, folder)
        self.assertIn("drawAsGuess", schema.load(drawn)["characters"][0])

    def test_a_job_that_moved_on_gets_no_film(self):
        target = {"members": [], "camera_dir": self.root}
        with mock.patch.object(service, "export_document", return_value=document()), \
                mock.patch.object(service, "has_camera", return_value=True), \
                self.assertRaises(quality.QualityError):
            quality_film._drawn(target, .5, True, self.root / ("0" * 64))

    def test_the_moho_panel_takes_the_fades(self):
        layers = types.SimpleNamespace(root=[], layers={}, background=None)
        modules = {"moho_doc": types.SimpleNamespace(Channel="channel", Document=types.SimpleNamespace(
            open=lambda _path: layers)), "moho_render": types.SimpleNamespace(render=None)}
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(scene_film_moho, "mock_folder", return_value=self.root), \
                mock.patch.object(scene_film_moho.moho, "export", return_value=self.root / "a.moho"), \
                mock.patch.object(scene_film_moho, "_fades") as fades:
            scene_film_moho.MohoPanel(document(), self.root, [], (0, 0, 0))
        fades.assert_called_once_with(layers, "channel")


if __name__ == "__main__":
    unittest.main()

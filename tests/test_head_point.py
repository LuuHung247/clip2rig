"""The head point: between the ears from any side, carried to the exports."""

import copy
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from clip2rig.interchange import build, quality, schema
from clip2rig.interchange.export import moho
from clip2rig.motion import guess
from clip2rig.pipeline import write_motion_project
from clip2rig.pose import head_point
from clip2rig.tracking.mask_pose import GRID, Mask
from tests.test_interchange_moho import motion

# Pixels from the neck: the ears' midpoint, and where the eyes and nose sit
# beside it in a profile view.
EARS, EYES, NOSE = np.array([0., -70.]), np.array([30., -72.]), np.array([50., -60.])


def raw(count=60, seen=lambda i: ("ears", "eyes")):
    frames = []
    for i in range(count):
        neck = np.array([500. + 2 * i, 300.])
        joints = {name: {"x": float(x), "y": float(y), "status": "tracked"} for name, (x, y) in
                  (("neck", neck), ("pelvis", neck + [0, 150]), ("nose", neck + NOSE))}
        marks = {name: (neck + {"ears": EARS, "eyes": EYES}[name]).tolist() for name in seen(i)}
        frames.append({"frame": i, "joints": joints, "available": True,
                       **({"headMarks": marks} if marks else {})})
    return {"fps": 24., "frames": frames}


class OffsetTests(unittest.TestCase):
    def test_marks_are_the_midpoints_of_what_is_seen(self):
        points = np.arange(10, dtype=float).reshape(5, 2)

        found = head_point.marks(points, [True, True, True, True, False])

        np.testing.assert_allclose(found["eyes"][0], (points[1] + points[2]) / 2)
        np.testing.assert_allclose(found["ears"][0], points[3])
        self.assertFalse(head_point.marks(points, [True] * 3 + [False] * 2)["ears"][1])

    def test_split_takes_the_marks_out_of_the_pose_dicts(self):
        reading = {"neck": (np.zeros(2), True), "ears": (np.ones(2), True), "eyes": (np.ones(2), False)}

        found = head_point.split([reading, None])

        self.assertEqual(found, [{"ears": [1., 1.]}, {}])
        self.assertEqual(list(reading), ["neck"])

    def test_stays_between_the_ears_when_the_eyes_and_nose_stand_in(self):
        data = raw(seen=lambda i: ("ears", "eyes") if i < 20 else ("eyes",) if i < 40 else ())

        found = head_point.offsets(data)

        np.testing.assert_allclose(found, np.tile(EARS, (60, 1)), atol=.5)

    def test_a_job_without_marks_gets_no_head_point(self):
        data = raw(seen=lambda i: ())

        self.assertIsNone(head_point.offsets(data))
        self.assertIs(head_point.attach(data, data), data)

    def test_old_jobs_take_the_marks_from_the_stored_readings(self):
        data = raw(count=3, seen=lambda i: ())
        reading = {"nose": [550., 240., .9], "left_ear": [500., 230., .9], "right_ear": [504., 230., .1]}
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "rig.json").write_text(json.dumps(data))
            (Path(folder) / "diag").mkdir()
            with gzip.open(Path(folder) / "diag" / "frames.jsonl.gz", "wt") as out:
                out.write(json.dumps({"frame": 1, "rtmpose": [reading]}) + "\n")

            found = head_point.read_raw(Path(folder) / "rig.json")

        self.assertEqual(found["frames"][1]["headMarks"]["ears"], [500., 230.])
        self.assertNotIn("headMarks", found["frames"][0])


def picture(data, width=1000, height=800):
    return {**data, "width": width, "height": height}


def unread(data):
    """No face at all where no mark is: the nose would else stand in."""
    for frame in data["frames"]:
        if "headMarks" not in frame:
            frame["joints"]["nose"]["status"] = "missing"
    return data


def lengths(found):
    return np.hypot(*found.T)


class FillingTests(unittest.TestCase):
    def test_a_read_frame_keeps_its_value_next_to_marks_pressed_on_the_border(self):
        data = picture(raw(count=60))
        for frame in data["frames"][30:]:
            frame["headMarks"] = {"ears": [500., 2.]}
        whole = {k: v for k, v in data.items() if k not in ("width", "height")}

        found, read = head_point.track(data)

        self.assertTrue(read[25:30].all())
        np.testing.assert_allclose(found[:30], head_point.track(whole)[0][:30])

    def test_a_job_with_only_pressed_marks_keeps_a_head_filled_and_marked(self):
        data = picture(raw(count=60))
        for frame in data["frames"]:
            neck = frame["joints"]["neck"]
            neck["y"], frame["joints"]["pelvis"]["y"] = 30., 180.
            frame["joints"]["nose"]["status"] = "missing"
            frame["headMarks"] = {"ears": [neck["x"], 2.]}

        served = head_point.attach(with_scale(data), data)
        marked = guess.mark(served)

        self.assertIn("headOffset", served["frames"][30])
        self.assertNotIn("tracked", {f["headState"] for f in served["frames"]})
        self.assertIn("nose", marked["frames"][30][guess.FIELD])

    def test_a_head_on_the_border_does_not_flicker(self):
        data = picture(raw(count=60))
        neck = data["frames"][30]["joints"]["neck"]
        neck["y"] = 30.
        data["frames"][30]["headMarks"] = {"ears": [neck["x"], 2.]}

        states = [f["headState"] for f in head_point.attach(data, data)["frames"]]

        self.assertGreaterEqual(states.count("missing"), round(.25 * data["fps"]))

    def test_a_filled_head_does_not_blink_in_its_state(self):
        data = raw(count=60, seen=lambda i: () if i in (20, 23, 24) else ("ears", "eyes"))

        served = head_point.attach(picture(unread(data)), picture(data))
        states = [f["headState"] for f in served["frames"]]

        filled = guess.ranges(np.array([state == "inferred" for state in states]))
        self.assertEqual(len(filled), 1)        # the read frames 21-22 are not claimed
        self.assertGreaterEqual(filled[0][1] - filled[0][0], round(guess.SHORTEST * data["fps"]))
        self.assertEqual({states[20], states[21], states[24]}, {"inferred"})
        lift = head_point.LIFT * served["frames"][21]["headRadius"]
        np.testing.assert_allclose(served["frames"][21]["headOffset"], EARS - [0, lift], atol=.5)

    def test_a_missing_head_marks_the_face(self):
        served = head_point.attach(with_scale(picture(raw(count=60))), picture(raw(count=60)))
        served["frames"][30]["headState"] = "missing"

        self.assertIn("nose", guess.mark(served)["frames"][30][guess.FIELD])
        self.assertNotIn(guess.FIELD, guess.mark(served)["frames"][10])

    def test_a_wrong_head_state_is_refused(self):
        data = with_scale(picture(raw(count=60)))
        document = build.document([("P1", "P1", head_point.attach(data, data))])
        for wrong in (["hidden"] * 60, ["measured"]):
            character = {**document["characters"][0], "headState": wrong}
            with self.assertRaises(schema.MotionError):
                schema.validate({**document, "characters": [character]})

    def test_the_head_state_is_not_part_of_what_a_decision_hangs_on(self):
        data = with_scale(picture(raw(count=60)))
        document = build.document([("P1", "P1", head_point.attach(data, data))])
        character = {k: v for k, v in document["characters"][0].items() if k != "headState"}

        self.assertEqual(quality.checked_text(document),
                         quality.checked_text({**document, "characters": [character]}))

    def test_a_frame_without_a_reading_takes_the_usual_length_not_the_neighbours(self):
        # The neighbours of the unread stretch show a head bent towards the camera: a fifth as long.
        data = unread(raw(count=120, seen=lambda i: () if 50 <= i < 80 else ("ears",)))
        for i in range(40, 90):
            if not 50 <= i < 80:
                neck = data["frames"][i]["joints"]["neck"]
                data["frames"][i]["headMarks"] = {"ears": [neck["x"] + EARS[0] * .2, neck["y"] + EARS[1] * .2]}

        found, read = head_point.track(data)

        np.testing.assert_allclose(lengths(found[60:70]), 70., atol=.5)
        self.assertFalse(read[60:70].any())
        np.testing.assert_allclose(lengths(found[45:50]), 14., atol=1.)         # what was read stays
        self.assertLess(lengths(found[50:51])[0], 30.)                         # and leads into the gap

    def test_the_usual_length_is_scaled_with_the_figure_of_that_frame(self):
        data = unread(raw(count=60, seen=lambda i: () if i >= 40 else ("ears",)))
        figure = np.where(np.arange(60) < 40, 1., .5)

        found, _read = head_point.track(data, figure)

        np.testing.assert_allclose(lengths(found[52:]), 35., atol=.5)

    def test_the_direction_turns_with_the_torso_where_nothing_is_read(self):
        data = unread(raw(count=60, seen=lambda i: () if i >= 30 else ("ears",)))
        for frame in data["frames"][40:]:      # the body lies down, head to the right
            neck = frame["joints"]["neck"]
            frame["joints"]["pelvis"].update(x=neck["x"] - 150, y=neck["y"])

        found, _read = head_point.track(data)

        np.testing.assert_allclose(found[50:], np.tile([70., 0.], (10, 1)), atol=.5)

    def test_a_mark_pressed_against_the_border_is_not_a_reading(self):
        data = picture(raw(count=60))
        for frame in data["frames"][30:]:      # the head has left upwards, the marks stick to the edge
            neck = frame["joints"]["neck"]
            neck["y"] = 30.
            frame["joints"]["pelvis"]["y"] = 180.
            frame["headMarks"] = {"ears": [neck["x"], 2.], "eyes": [neck["x"], 4.]}
            frame["joints"]["nose"]["status"] = "missing"

        found, read = head_point.track(data)
        served = head_point.attach(data, data)

        self.assertFalse(read[30:].any())
        np.testing.assert_allclose(lengths(found[45:]), 70., atol=.5)
        self.assertEqual({f["headState"] for f in served["frames"][45:]}, {"missing"})
        self.assertEqual({f["headState"] for f in served["frames"][:30]}, {"tracked"})

    def test_the_head_is_never_tracked_where_it_was_not_read(self):
        data = picture(unread(raw(count=60, seen=lambda i: () if i >= 30 else ("ears",))))

        served = head_point.attach(data, data)
        document = build.document([("P1", "P1", head_point.attach(with_scale(data), data))])
        joined = head_point.with_joint(document["characters"][0])

        self.assertEqual(served["frames"][50]["headState"], "inferred")
        self.assertEqual(joined["states"][head_point.BONE][50], "inferred")
        self.assertEqual(joined["states"][head_point.BONE][10], "measured")
        self.assertEqual(head_point.with_bone(head_point.attach(with_scale(data), data))["frames"][50]["joints"][head_point.BONE]["status"], "inferred")


def with_scale(data):
    """raw() frames as a served motion that document() takes."""
    frames = [{**f, "joints": {**f["joints"]}, "facing": None} for f in data["frames"]]
    return {**data, "bones": [["pelvis", "neck"], ["neck", "nose"]], "cuts": [], "frames": frames}


def with_heads(data):
    return {**data, "frames": [{**frame, "headOffset": [0., -60.]} for frame in data["frames"]]}


def layers(path):
    project = json.loads(ZipFile(path).read("Project.mohoproj"))
    bone_layer = next(layer for layer in project["layers"] if layer["type"] == "BoneLayer")
    bones = [bone["name"] for bone in bone_layer["skeleton"]["bones"]]
    return bones, {layer["name"]: bones[layer["parent_bone"]] for layer in bone_layer["layers"]}


def shots(*sizes):
    """One shot per (frames, torso): the head sits where it does at torso 150."""
    frames, cuts = [], []
    for count, torso in sizes:
        cuts.append(len(frames))
        for _ in range(count):
            neck, share = np.array([500., 600.]), torso / 150
            joints = {name: {"x": float(x), "y": float(y), "status": "tracked"} for name, (x, y) in
                      (("neck", neck), ("pelvis", neck + [0, torso]), ("nose", neck + NOSE * share))}
            frames.append({"frame": len(frames), "joints": joints, "section": 0,
                           "headMarks": {"ears": (neck + EARS * share).tolist()}})
    return {"fps": 24., "frames": frames, "cuts": cuts[1:]}


class ShotSizeTests(unittest.TestCase):
    def test_a_far_shot_does_not_throw_the_close_heads_away(self):
        data = shots((100, 40), (40, 400))

        found = head_point.offsets(data)

        np.testing.assert_allclose(found[100:], np.tile(EARS * 400 / 150, (40, 1)), atol=.5)
        np.testing.assert_allclose(found[:100], np.tile(EARS * 40 / 150, (100, 1)), atol=.5)

    def test_the_head_circle_is_sized_by_its_own_shot(self):
        data = shots((100, 40), (40, 400))

        served = head_point.attach({"frames": data["frames"]}, data)

        self.assertAlmostEqual(served["frames"][0]["headRadius"], head_point.RADIUS * 40, 1)
        self.assertAlmostEqual(served["frames"][120]["headRadius"], head_point.RADIUS * 400, 1)
        np.testing.assert_allclose(head_point._radii(served["frames"])[[0, 120]],
                                   [head_point.RADIUS * 40, head_point.RADIUS * 400], atol=.01)

    def test_a_large_head_is_measured_on_the_mask_not_guessed_from_the_torso(self):
        # A cartoon: the torso is 40 px, the head's radius 30 px, where .17 of the torso is 7.
        data = {**shots((100, 40)), "width": 1000, "height": 1000}
        grid = np.zeros((GRID, GRID), bool)
        row, column = (np.mgrid[:GRID, :GRID] + .5) * (400 / GRID)
        centre = data["frames"][0]["joints"]["neck"]
        centre = np.array([centre["x"], centre["y"]]) + EARS * 40 / 150
        box = [*(centre - 200), *(centre + 200)]
        grid[np.hypot(column - 200, row - 200) <= 30] = True
        sizes = head_point.head_sizes(data, {i: Mask(box, grid) for i in range(len(data["frames"]))})

        for i, size in sizes.items():
            data["frames"][i]["headMarks"]["size"] = size
        served = head_point.attach({"frames": data["frames"]}, data)

        self.assertEqual(len(sizes), 100)
        self.assertAlmostEqual(served["frames"][0]["headRadius"], 30, delta=5)

    def test_a_shot_without_a_torso_takes_the_size_nearest_in_time(self):
        data = shots((100, 40), (40, 400), (3, 400))
        for frame in data["frames"][140:]:
            frame["joints"]["pelvis"]["status"] = "missing"

        served = head_point.attach({"frames": data["frames"]}, data)

        self.assertAlmostEqual(served["frames"][141]["headRadius"], head_point.RADIUS * 400, 1)

    def test_a_frame_without_a_torso_is_believed_no_further_than_before(self):
        data = shots((100, 40), (40, 400))
        wild = data["frames"][120]
        wild["joints"]["pelvis"]["status"] = wild["joints"]["nose"]["status"] = "missing"
        wild["headMarks"] = {"ears": [100., 600.]}  # 400 px to the side of the neck

        found = head_point.offsets(data)

        np.testing.assert_allclose(found[120], EARS * 400 / 150, atol=.5)


class LiftTests(unittest.TestCase):
    def test_the_head_point_sits_above_the_ears_and_the_size_stays(self):
        data = shots((100, 150))

        served = head_point.attach({"frames": data["frames"]}, data)

        radius = head_point.RADIUS * 150
        self.assertAlmostEqual(served["frames"][50]["headRadius"], radius, delta=.01)
        np.testing.assert_allclose(served["frames"][50]["headOffset"],
                                   EARS - [0, head_point.LIFT * radius], atol=.05)


    def test_a_close_up_without_a_torso_on_any_frame_does_not_crash(self):
        raw_data = shots((100, 150))
        served = copy.deepcopy(raw_data["frames"])
        for frame in served:
            frame["joints"]["pelvis"]["status"] = "missing"

        found = head_point.attach({"frames": served}, raw_data)

        self.assertEqual(len(found["frames"]), 100)
        radii = [frame["headRadius"] for frame in found["frames"]]
        self.assertTrue(np.all(np.isfinite(radii)) and min(radii) > 0)


class ExportTests(unittest.TestCase):
    def test_the_web_export_puts_the_head_circle_on_its_own_bone(self):
        data = motion()
        with tempfile.TemporaryDirectory() as folder:
            old, _ = layers(write_motion_project(data, f"{folder}/old.moho", fixed=True))
            bones, bound = layers(write_motion_project(with_heads(data), f"{folder}/new.moho", fixed=True))

        self.assertEqual(bones, [*old, head_point.BONE, head_point.TOP])
        self.assertEqual(bound["Vector - head"], head_point.TOP)
        self.assertNotEqual(bound["Vector - neck"], "head")

    def test_motion_json_carries_the_point_and_its_moho_file_uses_it(self):
        document = build.document([("P1", "P1", with_heads(motion()))])
        plain = build.document([("P1", "P1", motion())])

        with tempfile.TemporaryDirectory() as folder:
            bones, bound = layers(moho.export(document, Path(folder) / "new.moho"))
            old_bones, old_bound = layers(moho.export(plain, Path(folder) / "old.moho"))

        self.assertNotIn("headCenter", plain["characters"][0])
        self.assertEqual(len(bones), len(old_bones) + 2)
        self.assertEqual(bound["Vector - head"], head_point.TOP)
        self.assertNotIn(head_point.BONE, old_bound.values())

    def test_the_head_circle_keeps_its_shape_when_the_head_bone_shortens(self):
        data = with_heads(motion())
        data["frames"][5] = {**data["frames"][5], "headOffset": [0., -20.]}
        document = build.document([("P1", "P1", data)])

        with tempfile.TemporaryDirectory() as folder:
            path = moho.export(document, Path(folder) / "new.moho")
            project = json.loads(ZipFile(path).read("Project.mohoproj"))

        bones = next(layer for layer in project["layers"] if layer["type"] == "BoneLayer")["skeleton"]["bones"]
        scales = {bone["name"]: bone["anim_scale"]["val"] for bone in bones}
        # Key 0 is the setup frame; video frame 5 is key 6.
        self.assertLess(scales[head_point.BONE][6], .5 * scales[head_point.BONE][5])
        np.testing.assert_allclose(scales[head_point.TOP], 1., atol=.01)

    def test_a_short_head_column_is_refused(self):
        document = build.document([("P1", "P1", with_heads(motion()))])
        document["characters"][0]["headCenter"].pop()

        with self.assertRaises(schema.MotionError):
            schema.validate(document)


if __name__ == "__main__":
    unittest.main()

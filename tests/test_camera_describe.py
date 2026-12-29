"""describe_shot on synthetic camera paths with known moves."""

import math
import re
import unittest

import numpy as np

from clip2rig.camera import describe, geometry, schema

FPS, W, H = 30., 1920, 1080
INFO = {"width": W, "height": H, "fps": FPS, "frameCount": 300}
FOV = 40.
D = geometry.distance_for(FOV)


def ramp(count, amount, start=0., stop=1.):
    """0 to `amount` with eased ends between the two fractions of the shot."""
    t = np.clip((np.linspace(0, 1, count) - start) / (stop - start), 0, 1)
    return amount * (t * t * (3 - 2 * t))


def planar_shot(count=90, x=0., y=0., scale=1., roll=0., start=0, noise=0., seed=1, gravity=None):
    columns = [np.broadcast_to(v, count).astype(float) for v in (x, y, scale, roll)]
    values = np.stack(columns, 1) + noise * np.random.default_rng(seed).standard_normal((count, 4))
    frames = []
    for i, row in enumerate(values):
        position, rotation, fov = geometry.planar_to_camera(*row, FOV)
        frames.append(schema.frame_entry(start + i, position, rotation, fov, planar=row))
    return schema.shot_entry(0, start, start + count, "planar", frames, gravity=gravity)


def spatial_shot(count=90, pan=0., tilt=0., roll=0., fov=FOV, position=(0, 0, 0), up=None,
                 base_tilt=0., base_roll=0., noise=0., seed=1, kind="full3d", confidence=.9):
    """pan/tilt/roll degrees about the world's vertical; positive pan turns right."""
    rng = np.random.default_rng(seed)
    pan, tilt, roll, fov = (np.broadcast_to(v, count).astype(float) for v in (pan, tilt, roll, fov))
    travel = np.broadcast_to(position, (count, 3)) + [0, 0, D]
    frames = []
    for i in range(count):
        shake = noise * rng.standard_normal(3)
        angles = np.radians([-pan[i], base_tilt + tilt[i], base_roll + roll[i]]) + shake
        rotation = geometry.quat_from_matrix(geometry.matrix_from_euler(*angles))
        frames.append(schema.frame_entry(i, travel[i], rotation, fov[i]))
    estimate = None if up is None else {"up": list(up), "confidence": confidence}
    return schema.shot_entry(0, 0, count, kind, frames, gravity=estimate)


def moves(shot, info=INFO):
    return describe.describe_shot(shot, info)["movements"]


def kinds(shot, info=INFO):
    return [m["type"] for m in moves(shot, info)]


class SingleMoveTest(unittest.TestCase):
    def test_every_planar_label(self):
        cases = {"pan right": {"x": ramp(90, 1.)}, "pan left": {"x": ramp(90, -1.)},
                 "tilt up": {"y": ramp(90, .5)}, "tilt down": {"y": ramp(90, -.5)},
                 "zoom in": {"scale": 1 + ramp(90, .4)}, "zoom out": {"scale": 1 - ramp(90, .3)},
                 "roll": {"roll": ramp(90, .3)}}
        for label, path in cases.items():
            self.assertEqual(kinds(planar_shot(**path)), [label], label)

    def test_every_spatial_label(self):
        side, lift, push = (np.outer(ramp(90, .8), axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, -1)))
        cases = {"pan right": {"pan": ramp(90, 25)}, "pan left": {"pan": ramp(90, -25)},
                 "tilt up": {"tilt": ramp(90, 15)}, "tilt down": {"tilt": ramp(90, -15)},
                 "roll": {"roll": ramp(90, -12)}, "zoom in": {"fov": 40 - ramp(90, 12)},
                 "zoom out": {"fov": 40 + ramp(90, 15)}, "dolly in": {"position": push},
                 "dolly out": {"position": -push}, "truck right": {"position": side},
                 "truck left": {"position": -side}, "pedestal up": {"position": lift},
                 "pedestal down": {"position": -lift}}
        for label, path in cases.items():
            self.assertEqual(kinds(spatial_shot(**path)), [label], label)

    def test_amounts_and_units(self):
        turn = moves(spatial_shot(pan=ramp(90, 25)))[0]
        self.assertEqual(turn["unit"], "deg")
        self.assertAlmostEqual(turn["amount"], 25, delta=1.5)
        slide = moves(planar_shot(x=ramp(90, 2 * W / H)))[0]       # one frame width
        self.assertEqual(slide["unit"], "frame")
        self.assertAlmostEqual(slide["amount"], 1, delta=.05)
        zoom = moves(planar_shot(scale=1 + ramp(90, .5)))[0]
        self.assertAlmostEqual(zoom["amount"], 1.5, delta=.03)
        roll = moves(spatial_shot(roll=ramp(90, -12)))[0]
        self.assertAlmostEqual(roll["amount"], -12, delta=.6)

    def test_arc(self):
        angle = ramp(120, math.radians(30))
        orbit = np.stack([D * np.sin(angle), 0 * angle, D * np.cos(angle) - D], 1)
        # Travelling right around the subject means turning left to keep it centred.
        found = moves(spatial_shot(120, pan=-np.degrees(angle), position=orbit))
        self.assertEqual([m["type"] for m in found], ["arc"])
        self.assertAlmostEqual(found[0]["amount"], 30, delta=2)

    def test_whip_pan(self):
        found = moves(spatial_shot(pan=ramp(90, 70, .45, .55)))
        self.assertEqual([m["type"] for m in found], ["whip pan"])
        self.assertGreater(found[0]["amount"], 0)
        self.assertLess(found[0]["end"] - found[0]["start"], 15)

    def test_pan_of_a_dutch_camera_is_still_a_pan(self):
        # The path turns about the true vertical, which the shot sees leaned over.
        world = geometry.matrix_from_euler(0, 0, math.radians(30))
        frames = [schema.frame_entry(i, (0, 0, D), geometry.quat_from_matrix(
            world.T @ geometry.matrix_from_euler(math.radians(-a), 0, 0) @ world), FOV)
            for i, a in enumerate(ramp(90, 25))]
        shot = schema.shot_entry(0, 0, 90, "rotation", frames,
                                 gravity={"up": list(world.T @ [0, 1, 0]), "confidence": .9})
        self.assertEqual(kinds(shot), ["pan right"])


class CombinedTest(unittest.TestCase):
    def test_moves_are_split_in_time(self):
        found = moves(planar_shot(150, x=ramp(150, 1., 0, .4), scale=1 + ramp(150, .5, .6, 1), start=40))
        self.assertEqual([m["type"] for m in found], ["pan right", "zoom in"])
        self.assertTrue(40 <= found[0]["start"] < found[0]["end"] <= found[1]["start"] < found[1]["end"] <= 190)
        self.assertLess(abs(found[0]["end"] - 100), 10)
        self.assertLess(abs(found[1]["start"] - 130), 10)

    def test_simultaneous_moves(self):
        found = kinds(planar_shot(x=ramp(90, 1.), scale=1 + ramp(90, .4)))
        self.assertEqual(sorted(found), ["pan right", "zoom in"])

    def test_direction_change(self):
        x = np.concatenate([ramp(60, 1.), 1 - ramp(60, 1.)])
        self.assertEqual(kinds(planar_shot(120, x=x)), ["pan right", "pan left"])

    def test_resolution_and_fps_do_not_change_the_answer(self):
        for fps, count in ((24., 72), (60., 180)):
            for width, height in ((640, 360), (3840, 2160)):
                info = {**INFO, "fps": fps, "width": width, "height": height}
                found = moves(planar_shot(count, x=ramp(count, 1.)), info)
                self.assertEqual([m["type"] for m in found], ["pan right"])
                self.assertAlmostEqual(found[0]["amount"], 1 / (2 * W / H), delta=.02)


class NoiseTest(unittest.TestCase):
    def test_still_camera_is_static_and_locked(self):
        result = describe.describe_shot(planar_shot(), INFO)
        self.assertEqual([m["type"] for m in result["movements"]], ["static"])
        self.assertEqual(result["steadiness"], "locked")
        self.assertEqual(result["summary"], "Still camera")

    def test_noise_never_creates_moves(self):
        for seed in range(5):
            for noise, steady in ((.0004, "locked"), (.0016, "smooth"), (.005, "handheld"), (.02, "shaky")):
                result = describe.describe_shot(planar_shot(300, noise=noise, seed=seed), INFO)
                self.assertEqual([m["type"] for m in result["movements"]], ["static"], (noise, seed))
                self.assertEqual(result["steadiness"], steady, (noise, seed))

    def test_shaky_pan_is_still_one_pan(self):
        result = describe.describe_shot(planar_shot(x=ramp(90, 1.5), noise=.005), INFO)
        self.assertEqual([m["type"] for m in result["movements"]], ["pan right"])
        self.assertEqual(result["steadiness"], "handheld")

    def test_eased_pan_is_not_shake(self):
        result = describe.describe_shot(planar_shot(x=ramp(90, 1.5)), INFO)
        self.assertEqual(result["steadiness"], "smooth")

    def test_invalid_frames_are_bridged(self):
        shot = planar_shot(x=ramp(90, 1.))
        for f in shot["frames"][40:44]:
            f["valid"], f["planar"]["x"] = False, 30.
        self.assertEqual(kinds(shot), ["pan right"])

    def test_very_short_shot(self):
        self.assertEqual(kinds(planar_shot(1)), ["static"])


class AngleTest(unittest.TestCase):
    def test_labels_follow_gravity_and_rotation(self):
        for tilt, label in ((-75, "bird's eye"), (-30, "high"), (-5, "eye level"),
                            (15, "low"), (55, "worm's eye")):
            result = describe.describe_shot(spatial_shot(base_tilt=tilt, up=(0, 1, 0)), INFO)
            self.assertEqual(result["angle"], label, tilt)
            self.assertAlmostEqual(result["tilt"], tilt, delta=.1)

    def test_dutch_roll_is_reported_and_said(self):
        result = describe.describe_shot(spatial_shot(base_roll=-22, base_tilt=8, up=(0, 1, 0)), INFO)
        self.assertAlmostEqual(result["roll"], -22, delta=.1)
        self.assertEqual(result["summary"], "Low angle, frame rolled 22°, still camera")

    def test_no_angle_without_trusted_gravity(self):
        for shot in (spatial_shot(), spatial_shot(up=(0, 1, 0), confidence=.1)):
            result = describe.describe_shot(shot, INFO)
            self.assertEqual((result["angle"], result["tilt"], result["roll"]), (None, None, None))

    def test_unsolved_shot(self):
        result = describe.describe_shot(schema.shot_entry(0, 0, 30, "blank"), INFO)
        self.assertEqual((result["movements"], result["steadiness"], result["size"]), ([], None, None))


def rig(torso, feet_y=None, width=640, height=360, frames=90, presence="tracked"):
    """One person whose torso is `torso` of the frame height."""
    top = .3 * height

    def joint(x, y):
        return {"x": x, "y": y, "status": "tracked"}

    joints = {"neck": joint(320, top), "pelvis": joint(320, top + torso * height)}
    foot = feet_y if feet_y is not None else .9
    joints["left_hind_paw"] = joint(320, foot * height)
    return {"width": width, "height": height,
            "frames": [{"frame": i, "joints": joints, "subjectPresence": presence} for i in range(frames)]}


class SizeTest(unittest.TestCase):
    def size(self, *rigs):
        return describe.describe_shot(planar_shot(), INFO, rigs)["size"]

    def test_labels_by_body_height(self):
        for torso, label in ((.05, "extreme wide"), (.12, "wide"), (.25, "full"), (.38, "medium wide"),
                             (.55, "medium"), (.85, "medium close-up"), (1.4, "close-up"), (2.5, "extreme close-up")):
            self.assertEqual(self.size(rig(torso)), label, torso)

    def test_feet_out_of_frame_is_not_a_full_shot(self):
        self.assertEqual(self.size(rig(.25, feet_y=1.2)), "medium wide")

    def test_nearest_person_sets_the_size(self):
        self.assertEqual(self.size(rig(.08), rig(.55)), "medium")

    def test_no_size_without_usable_joints(self):
        self.assertIsNone(self.size())
        self.assertIsNone(self.size(rig(.3, presence="unconfirmed")))
        self.assertIsNone(self.size(rig(.3, frames=0)))

    def test_summary_sentence(self):
        shot = spatial_shot(150, pan=ramp(150, 25, 0, .45), base_tilt=12, up=(0, 1, 0),
                            position=np.outer(ramp(150, .5, .55, 1), (0, 0, -1)))
        summary = describe.describe_shot(shot, INFO, [rig(.25)])["summary"]
        self.assertRegex(summary, r"^Wide shot, low angle, pan right 2\d° then dolly in")


class SentenceTest(unittest.TestCase):
    def said(self, shot):
        return describe.describe_shot(shot, INFO)["summary"]

    def degrees(self, shot, words):
        return [float(n) for n in re.findall(words + r" (\d+)°", self.said(shot).lower())]

    def test_a_long_turn_with_a_fast_stretch_is_said_once_with_all_of_it(self):
        pan = ramp(150, 20, 0, .3) + ramp(150, 60, .4, .5) + ramp(150, 25, .6, 1)
        turned = self.degrees(spatial_shot(150, pan=pan), "pan right")
        self.assertEqual(len(turned), 1, self.said(spatial_shot(150, pan=pan)))
        self.assertAlmostEqual(turned[0], 105, delta=8)

    def test_a_whip_is_not_dropped_for_moves_a_fraction_of_its_size(self):
        shot = spatial_shot(150, pan=ramp(150, 60, .45, .52), tilt=ramp(150, 8, 0, .4),
                            roll=ramp(150, 14, .6, 1), fov=FOV - ramp(150, 9, 0, .4))
        self.assertIn("whip pan", self.said(shot).lower())

    def test_a_small_step_back_does_not_cut_a_turn_in_two(self):
        pan = ramp(180, 40, 0, .3) - ramp(180, 5, .4, .55) + ramp(180, 45, .65, 1)
        turned = self.degrees(spatial_shot(180, pan=pan), "pan right")
        self.assertEqual(len(turned), 1)
        self.assertAlmostEqual(turned[0], 80, delta=6)

    def test_turning_back_is_two_moves(self):
        pan = ramp(180, 30, 0, .4) - ramp(180, 30, .6, 1)
        shot = spatial_shot(180, pan=pan)
        self.assertEqual(len(self.degrees(shot, "pan right")), 1)
        self.assertAlmostEqual(self.degrees(shot, "pan right")[0], 30, delta=3)
        self.assertAlmostEqual(self.degrees(shot, "pan left")[0], 30, delta=3)


if __name__ == "__main__":
    unittest.main()

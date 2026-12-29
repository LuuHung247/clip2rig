"""Maths of the 3D export: rotation order, BVH round trip, T-pose, floor levelling.

All tests of the 3D export, from the repository root:
    python3 -m unittest discover -s tests -p 'test_motion3d*.py'
"""

import unittest

import numpy as np

from clip2rig.motion3d import bvh, check, choice, film, fit, ground, legs, pin, maths, scene, skeleton


def random_rotations(count, seed=0):
    return maths.nearest(np.random.default_rng(seed).normal(size=(count, 3, 3)))


def body_points():
    """A crude standing body: joint positions (J, 3) in cm, facing +z, left at +x."""
    at = {"Hips": (0, 95, 0), "Spine": (0, 105, 0), "Spine1": (0, 118, 0), "Spine2": (0, 130, 0),
          "Neck": (0, 148, 0), "Head": (0, 160, 1)}
    for side, x in (("Left", 1), ("Right", -1)):
        at.update({f"{side}Shoulder": (3 * x, 143, 0), f"{side}Arm": (18 * x, 143, 0),
                   f"{side}ForeArm": (38 * x, 123, 0), f"{side}Hand": (56 * x, 105, 0),
                   f"{side}UpLeg": (10 * x, 92, 0), f"{side}Leg": (14 * x, 50, 0),
                   f"{side}Foot": (18 * x, 8, 0), f"{side}ToeBase": (18 * x, 2, 13)})
    return np.array([at[n] for n in skeleton.NAMES], float)


def body(centre, frames=40):
    """A body walking a square on a level floor."""
    offsets, _ = skeleton.rest(body_points(), skeleton.lengths(body_points()[None])[0])
    turns = np.tile(np.eye(3), (frames, len(skeleton.NAMES), 1, 1))
    step = np.linspace(0, 1, frames)
    root = np.array(centre, float) + np.stack([200 * step, 0 * step, 150 * np.sin(np.pi * step)], 1)
    return {"read": np.ones(frames, bool), "offsets": offsets, "root": root, "turns": turns}


class Rotations(unittest.TestCase):
    def test_channel_order_is_z_then_x_then_y(self):
        turn = maths.from_zxy([30., 40., 50.])
        expected = maths.about("z", 30.) @ maths.about("x", 40.) @ maths.about("y", 50.)
        np.testing.assert_allclose(turn, expected)
        np.testing.assert_allclose(maths.to_zxy(turn), [30, 40, 50], atol=1e-9)

    def test_angles_round_trip_also_at_the_locked_pose(self):
        turns = np.concatenate([random_rotations(200), maths.from_zxy([[20, 90, 35], [-70, -90, 10]])])
        np.testing.assert_allclose(maths.from_zxy(maths.to_zxy(turns)), turns, atol=1e-6)

    def test_between_takes_one_direction_to_the_other_even_opposite(self):
        for a, b in (((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (0, -1, 0)), ((1, 2, 3), (1, 2, 3))):
            turn = maths.between(a, b)
            np.testing.assert_allclose(turn @ maths.unit(a), maths.unit(b), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(turn), 1)

    def test_smoothing_removes_jitter_and_keeps_a_blow(self):
        angles = np.r_[np.tile([2., -2.], 10), np.full(20, 90.)]
        smooth = maths.smooth_rotations(maths.about("z", angles))
        out = np.degrees(np.arctan2(smooth[:, 1, 0], smooth[:, 0, 0]))
        self.assertLess(np.abs(np.diff(out[3:17])).max(), 2)
        self.assertGreater(out[20] - out[19], 80)

    def test_gaps_are_blended_and_ranges_listed(self):
        turns = maths.about("z", np.array([0., 999, 40, 999]))
        known = np.array([True, False, True, False])
        filled = maths.fill_rotations(turns, known)
        np.testing.assert_allclose(filled[1], maths.about("z", 20.), atol=1e-9)
        np.testing.assert_allclose(filled[3], filled[2])
        self.assertEqual(maths.ranges(~known, 10), [[11, 11], [13, 13]])


class Bvh(unittest.TestCase):
    def test_round_trip_keeps_hierarchy_and_joint_places(self):
        offsets = body(0, 1)["offsets"]
        turns = random_rotations(3 * len(skeleton.NAMES)).reshape(3, len(skeleton.NAMES), 3, 3)
        root = np.array([[0., 90, -300], [1, 91, -301], [2, 92, -302]])
        found = bvh.read(bvh.write(skeleton.NAMES, skeleton.PARENTS, offsets, root, turns, 29.97))
        order = [found["names"].index(n) for n in skeleton.NAMES]
        self.assertAlmostEqual(found["fps"], 29.97, places=3)
        for j, p in enumerate(skeleton.PARENTS):
            self.assertEqual(found["parents"][order[j]], -1 if p < 0 else order[p])
        want, _ = bvh.forward(skeleton.PARENTS, offsets, root, turns)
        got, _ = bvh.forward(found["parents"], found["offsets"], found["root"], found["rotations"])
        np.testing.assert_allclose(got[:, order], want, atol=1e-3)


class Skeleton(unittest.TestCase):
    def test_rest_is_a_t_pose_and_the_pose_is_rebuilt_from_rotations(self):
        rest = body_points()
        lengths = skeleton.lengths(rest[None])[0]
        offsets, align = skeleton.rest(rest, lengths)
        identity = np.tile(np.eye(3), (1, len(skeleton.NAMES), 1, 1))
        t_pose, _ = bvh.forward(skeleton.PARENTS, offsets, rest[None, 0], identity)
        arm, hand = (t_pose[0, skeleton.NAMES.index(n)] for n in ("LeftArm", "LeftHand"))
        np.testing.assert_allclose(maths.unit(hand - arm), [1, 0, 0], atol=1e-9)
        # the body model's own rest, asked back from its rotations, is the rest body
        world, swung = skeleton.world_rotations(rest[None], identity, identity[0], offsets, align)
        posed, _ = bvh.forward(skeleton.PARENTS, offsets, rest[None, 0], skeleton.local(world))
        np.testing.assert_allclose(posed[0], rest, atol=1e-6)
        self.assertLess(swung.max(), 1e-4)

    def test_a_twist_of_the_model_reaches_the_bvh(self):
        rest = body_points()
        offsets, align = skeleton.rest(rest, skeleton.lengths(rest[None])[0])
        turns = np.tile(np.eye(3), (1, len(skeleton.NAMES), 1, 1))
        head = skeleton.NAMES.index("Head")
        turns[0, head] = maths.about("y", 60.)
        world, _ = skeleton.world_rotations(rest[None], turns, turns[0] * 0 + np.eye(3), offsets, align)
        np.testing.assert_allclose(world[0, head], maths.about("y", 60.), atol=1e-9)


class Floor(unittest.TestCase):
    def test_the_camera_sees_the_world_as_the_up_frame_did(self):
        rotation, origin = maths.about("x", 8.), np.array([30., -90, -400])
        points = np.random.default_rng(1).normal(size=(20, 3)) * 50 + [0, 0, -500]
        view = scene.camera(rotation, origin, 500, 40, 1)[0]
        pixels = scene.project((points - origin) @ rotation.T, view, 1280, 720)
        focal = 360 / np.tan(np.radians(20))
        expected = np.stack([640 + focal * points[:, 0] / -points[:, 2],
                             360 - focal * points[:, 1] / -points[:, 2]], 1)
        np.testing.assert_allclose(pixels, expected, atol=.2)


class Doubt(unittest.TestCase):
    def setUp(self):
        self.mine, self.theirs = np.zeros((40, 40), bool), np.zeros((40, 40), bool)
        self.mine[5:35, 2:15], self.theirs[5:35, 25:38] = True, True

    def measured(self, column):
        points = np.stack([np.full(13, column * 4.), np.linspace(40, 120, 13)], 1)
        served = np.stack([np.full(13, 32.), np.linspace(40, 120, 13)], 1)
        return check.measure(points, self.mine, [self.theirs], .25, served, np.ones(13, bool), 40.)

    def test_a_reading_on_the_partner_is_not_taken(self):
        self.assertEqual(check.doubts(self.measured(8)), [])
        self.assertIn("off its own mask", check.doubts(self.measured(31)))

    def test_of_one_body_read_twice_the_stranger_loses(self):
        self.assertEqual(check.loser(self.measured(8), self.measured(31)), 1)


class Gaps(unittest.TestCase):
    def setUp(self):
        self.body = body((-100, 0, -450), 20)
        self.body["root"][:] = (0, 92, -450)
        self.body["read"] = np.r_[np.ones(3, bool), np.zeros(14, bool), np.ones(3, bool)]
        self.view = scene.camera(np.eye(3), np.array([0., -100, 0]), 450, 40, 1)[0]
        self.masks = np.zeros((20, 90, 160), bool)

    def evidence(self, drop, names):
        place = scene.positions(self.body)
        for name, share in (("UpLeg", 1.), ("Leg", .5)):       # the feet stay where they stand
            for side in ("Left", "Right"):
                place[:, skeleton.NAMES.index(side + name), 1] -= share * drop
        pixels = scene.project(place, self.view, 1280, 720)
        return [{} if read else {n: pixels[t, skeleton.NAMES.index(fit.EVIDENCE[n])] for n in names}
                for t, read in enumerate(self.body["read"])]

    def run_gaps(self, evidence):
        return fit.gaps(self.body, evidence, [self.view] * 20, (1280, 720), 30, 150., self.masks, .125)

    def test_hips_go_down_when_the_joints_say_so(self):
        names = ["left_hip", "right_hip", "left_knee", "right_knee", "left_hind_paw", "right_hind_paw"]
        root, _, kind, _ = self.run_gaps(self.evidence(25, names))
        self.assertEqual(set(kind[3:17]), {"fitted"})
        self.assertLess(root[10, 1], 75)

    def test_without_joints_the_pose_is_unknown_and_left_alone(self):
        root, _, kind, support = self.run_gaps(self.evidence(25, ["left_hind_paw"]))
        self.assertEqual(set(kind[3:17]), {"needsPose"})
        np.testing.assert_allclose(root, self.body["root"])
        self.assertEqual(support[5], 1)

    def test_key_frames_are_few_and_hold_the_ends(self):
        found = fit.keyframes(np.zeros((60, 8, 8), bool), 10, 50)
        self.assertEqual((found[0], found[-1]), (10, 50))
        self.assertTrue(3 <= len(found) <= 6)


class Camera(unittest.TestCase):
    def document(self):
        frames = [{"frame": t, "valid": True, "fovY": 40, "rotation":
                   [np.cos(np.radians(t / 2)), 0, np.sin(np.radians(t / 2)), 0]} for t in range(10)]
        return {"shots": [{"kind": "full3d", "confidence": "low", "frames": frames}]}

    def test_frames_the_solve_missed_are_filled_between_and_held_at_the_ends(self):
        document = self.document()
        for t in (0, 1, 4, 5, 8, 9):
            document["shots"][0]["frames"][t] = {"frame": t, "valid": False}
        turns, fov, measured = ground.camera_turns(document, 0, 10, {0})
        np.testing.assert_allclose(fov, 40)
        self.assertEqual(np.flatnonzero(measured).tolist(), [2, 3, 6, 7])
        angle = np.degrees(np.arctan2(turns[:, 0, 2], turns[:, 0, 0]))
        np.testing.assert_allclose(angle, [0, 0, 0, 1, 2, 3, 4, 5, 5, 5], atol=.01)

    def test_a_shot_that_is_not_chosen_is_a_still_camera(self):
        turns, _, used = ground.camera_turns(self.document(), 0, 10, set())
        self.assertFalse(used.any())
        np.testing.assert_allclose(turns[9], np.eye(3))


class Choice(unittest.TestCase):
    def test_the_camera_that_explains_the_background_is_taken(self):
        self.assertEqual(choice.judge(24., 1.3)[0], True)
        self.assertEqual(choice.judge(1.5, 1.4), (False, "the camera stands still"))

    def test_a_camera_neither_explains_is_said_to_travel(self):
        self.assertEqual(choice.judge(9.4, 24.), (False, choice.LOST))
        self.assertEqual(choice.judge(116., 31.), (True, choice.LOST))

    def test_without_background_it_stays_held(self):
        self.assertFalse(choice.judge(None, None)[0])


class Contacts(unittest.TestCase):
    def test_a_stander_is_in_contact_and_a_jump_is_not(self):
        fps, frames = 30, 60
        person = body((0, 0, -500), frames)
        person["root"][:] = (0, 92, -500)
        jump = np.zeros(frames)
        jump[20:38] = 60 * np.sin(np.pi * np.arange(18) / 17)
        person["root"][:, 1] += jump
        touching = ground.contacts(scene.positions(person), np.ones(frames, bool), np.array([0., 300, 0]), 50, fps)
        self.assertTrue((touching[24:34] < 0).all())
        self.assertTrue((touching[:15] >= 0).all())


class Legs(unittest.TestCase):
    def walk(self, apart):
        t = np.linspace(0, 1, 20)[:, None, None]
        left = np.broadcast_to(np.array([0., -1, 0]), (20, 3, 3)) + np.array([apart, 0, 0]) + .1 * t
        right = np.broadcast_to(np.array([0., -1, 0]), (20, 3, 3)) - np.array([apart, 0, 0]) - .1 * t
        return left.copy(), right.copy()

    def test_a_swap_of_two_frames_is_found(self):
        left, right = self.walk(.6)
        left[8:10], right[8:10] = right[8:10].copy(), left[8:10].copy()
        self.assertEqual(np.flatnonzero(legs.swaps(left, right, np.ones(20, bool), 24)).tolist(), [8, 9])

    def test_legs_that_cross_are_left_alone(self):
        t = np.linspace(-1, 1, 20)[:, None, None] * np.array([.6, 0, 0])
        base = np.broadcast_to(np.array([0., -1, 0]), (20, 3, 3))
        self.assertFalse(legs.swaps(base + t, base - t, np.ones(20, bool), 24).any())


class Pin(unittest.TestCase):
    def test_a_resting_foot_stays_on_one_spot_and_bones_keep_their_length(self):
        fps, frames = 30, 40
        person = body((0, 92, -500), frames)
        person["root"][:, 0] = np.linspace(0, 12, frames)      # the hips drift
        held = np.zeros(frames, bool)
        held[10:30] = True
        still = {(side, joint): held if side == "Left" else np.zeros(frames, bool)
                 for side in pin.SIDES for joint in pin.POINTS}
        done = pin.solve(person, still, np.zeros(3), fps, 50)
        at = scene.positions(done)
        ankle = at[10:30, skeleton.NAMES.index("LeftFoot")]
        self.assertLess(np.ptp(ankle[:, 0]), .5)
        np.testing.assert_allclose(skeleton.lengths(at), skeleton.lengths(scene.positions(person)), atol=1e-6)
        # before and after the rest the body stays where the picture shows it, only nearer or further
        np.testing.assert_allclose(maths.unit(done["root"])[:5], maths.unit(person["root"])[:5], atol=1e-9)
        np.testing.assert_allclose(done["turns"][0], person["turns"][0], atol=1e-6)


class Lettering(unittest.TestCase):
    def test_a_caption_over_a_panning_picture_is_not_background(self):
        t = np.arange(10.)[:, None, None]
        moving = np.random.default_rng(0).uniform(0, 500, (1, 30, 2)) + t * [8, 0]
        caption = np.broadcast_to(np.full((1, 10, 2), 40.), (10, 10, 2))
        self.assertEqual(film.without_lettering(np.concatenate([moving, caption], 1)).shape[1], 30)


if __name__ == "__main__":
    unittest.main()

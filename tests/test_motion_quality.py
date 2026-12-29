"""Regression tests for the jitter, side-swap, gap and Moho scale fixes."""

import math
import unittest

import numpy as np

from demo.compare_rig import EDGES
from demo.export_moho import motion
from clip2rig.pose.joint_identity import consistent_sides
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.motion.motion_export import moho_poses, setup_pose
from clip2rig.motion.motion_filter import gap_plan, one_euro

NAMES = ["nose", "neck", "pelvis", "right_shoulder", "left_shoulder", "right_elbow", "left_elbow",
         "right_front_paw", "left_front_paw", "right_hip", "left_hip", "right_knee", "left_knee",
         "right_hind_paw", "left_hind_paw"]


def standing(center, size=1.):
    """A simple upright figure in image coordinates (y down)."""
    x, y = center
    offsets = {
        "nose": (0, -95), "neck": (0, -70), "pelvis": (0, 0),
        "right_shoulder": (-22, -66), "left_shoulder": (22, -66),
        "right_elbow": (-40, -38), "left_elbow": (40, -38),
        "right_front_paw": (-50, -8), "left_front_paw": (50, -8),
        "right_hip": (-14, 4), "left_hip": (14, 4),
        "right_knee": (-18, 50), "left_knee": (18, 50),
        "right_hind_paw": (-20, 96), "left_hind_paw": (20, 96),
    }
    return {name: (x + dx * size, y + dy * size) for name, (dx, dy) in offsets.items()}


def rig(poses, status="tracked", fps=30, cuts=None, width=1920, height=1080):
    frames = [{"frame": i, "joints": {n: {"x": p[0], "y": p[1], "status": status} for n, p in pose.items()}}
              for i, pose in enumerate(poses)]
    data = {"method": "RTMPose-m + YOLOX-m", "fps": fps, "width": width, "height": height,
            "bones": EDGES, "frames": frames}
    if cuts:
        data["cuts"] = cuts
    return data


class SideLabelTests(unittest.TestCase):
    def test_swapped_frames_are_relabelled(self):
        poses = [standing((500 + 3 * t, 500)) for t in range(30)]
        points = np.array([[pose[n] for n in NAMES] for pose in poses])
        swapped = points.copy()
        for t in (8, 9, 10, 20):
            for part in ("shoulder", "elbow", "front_paw"):
                left, right = NAMES.index(f"left_{part}"), NAMES.index(f"right_{part}")
                swapped[t, [left, right]] = swapped[t, [right, left]]
        fixed, _, changed = consistent_sides(swapped, np.ones(points.shape[:2], bool), NAMES)
        np.testing.assert_allclose(fixed, points)
        self.assertEqual(changed["shoulder-elbow-front_paw"], 4)

    def test_missed_detection_frame_does_not_break_the_chain(self):
        # MediaPipe returns no pose on frame 44, then re-acquires with swapped labels.
        points = np.array([[standing((500 + 3 * t, 500))[n] for n in NAMES] for t in range(100)])
        swapped = points.copy()
        swapped[44] = np.nan
        for part in ("shoulder", "elbow", "front_paw", "hip", "knee", "hind_paw"):
            left, right = NAMES.index(f"left_{part}"), NAMES.index(f"right_{part}")
            swapped[45:, [left, right]] = swapped[45:, [right, left]]
        valid = np.isfinite(swapped).all(axis=2)
        fixed, _, _ = consistent_sides(swapped, valid, NAMES)
        # 2D continuity cannot tell anatomical left from right, only that it
        # never flips: every limb joint moves a few pixels across the gap.
        limbs = [j for j, name in enumerate(NAMES) if name.startswith(("left_", "right_"))]
        across = np.linalg.norm(fixed[45, limbs] - fixed[43, limbs], axis=1)
        self.assertLess(across.max(), 10)
        steps = np.linalg.norm(np.diff(fixed[45:, limbs], axis=0), axis=2)
        self.assertLess(steps.max(), 5)

    def test_template_frames_never_get_lower_limbs_swapped_alone(self):
        # 48 frames of FAB template readings from a stunt clip where the
        # continuity pass used to re-pair shins with the other hip, drawing the
        # legs as an X (216 of 1563 frames on that job). Template frames may
        # swap whole limbs only, so every hip keeps its own knee and ankle.
        import json
        from pathlib import Path

        case = json.loads((Path(__file__).parent / "test_data" / "fab_template_relabel.json").read_text())
        names, points, valid = case["names"], np.array(case["points"]), np.array(case["valid"])
        index = names.index

        def crossed(out):
            count = 0
            for t in range(len(points)):
                for side in ("left", "right"):
                    source = [s for s in ("left", "right")
                              if np.allclose(points[t, index(f"{s}_hip")], out[t, index(f"{side}_hip")])]
                    if source and not np.allclose(out[t, index(f"{side}_knee")], points[t, index(f"{source[0]}_knee")]):
                        count += 1
                        break
            return count

        loose, _, _ = consistent_sides(points, valid, names)
        self.assertGreater(crossed(loose), 0)        # the old behaviour on this clip
        kept, _, changed = consistent_sides(points, valid, names, template=np.ones(len(points), bool))
        self.assertEqual(crossed(kept), 0)
        self.assertEqual(changed["knee-hind_paw"], 0)

    def test_a_long_stretch_both_readers_saw_alike_is_not_relabelled_by_one_crossing(self):
        # Legs cross on frames 40-41 and the labels really are as read on both
        # sides of it. Continuity alone swaps the shorter side.
        points = np.array([[standing((500, 500))[n] for n in NAMES] for _ in range(100)])
        for part in ("hip", "knee", "hind_paw"):
            left, right = NAMES.index(f"left_{part}"), NAMES.index(f"right_{part}")
            points[:40, [left, right]] = points[:40, [right, left]]
        valid = np.ones(points.shape[:2], bool)
        alone, _, _ = consistent_sides(points, valid, NAMES)
        self.assertFalse(np.allclose(alone, points))
        kept, _, changed = consistent_sides(points, valid, NAMES, second=points + 2)
        np.testing.assert_allclose(kept, points)
        self.assertFalse(any(changed.values()))

    def test_a_second_reader_naming_the_sides_the_other_way_adds_nothing(self):
        points = np.array([[standing((500 + 3 * t, 500))[n] for n in NAMES] for t in range(30)])
        swapped = points.copy()
        for part in ("shoulder", "elbow", "front_paw"):
            left, right = NAMES.index(f"left_{part}"), NAMES.index(f"right_{part}")
            swapped[8:11, [left, right]] = swapped[8:11, [right, left]]
        fixed, _, _ = consistent_sides(swapped, np.ones(points.shape[:2], bool), NAMES, second=points)
        np.testing.assert_allclose(fixed, points)

    def test_clean_sequence_is_left_alone(self):
        points = np.array([[standing((500 + 3 * t, 500))[n] for n in NAMES] for t in range(20)])
        fixed, _, changed = consistent_sides(points, np.ones(points.shape[:2], bool), NAMES)
        np.testing.assert_allclose(fixed, points)
        self.assertFalse(any(changed.values()))


class FilterTests(unittest.TestCase):
    def test_one_euro_removes_noise_without_lag(self):
        rng = np.random.default_rng(3)
        t = np.arange(240) / 60
        truth = np.column_stack([300 * t, 40 * np.sin(2 * np.pi * .5 * t)])
        noisy = truth + rng.normal(0, 3, truth.shape)
        torso = 70.  # cleanup filters in body units, not pixels
        result = one_euro(noisy / torso, 60, 2) * torso
        self.assertLess(np.abs(result - truth)[10:-10].mean(), .6 * np.abs(noisy - truth)[10:-10].mean())
        # Zero phase: a constant-speed move is not delayed.
        self.assertLess(abs(np.mean(result[20:-20, 0] - truth[20:-20, 0])), .5)

    def test_level_zero_is_raw(self):
        values = np.random.default_rng(1).normal(size=(20, 2))
        np.testing.assert_array_equal(one_euro(values, 30, 0), values)

    def test_gap_holds_then_eases_and_switches_at_cuts(self):
        available = np.array([True] * 5 + [False] * 30 + [True] * 5)
        left, right, weight = gap_plan(available, 30)
        self.assertEqual(weight[5], 0)
        self.assertTrue(np.all(np.diff(weight[5:35]) >= 0))
        self.assertGreater(weight[34], .9)
        _, _, weight = gap_plan(available, 30, cuts=[20])
        self.assertEqual(weight[19], 0)
        self.assertEqual(weight[20], 1)


class VisibilityTests(unittest.TestCase):
    def test_a_person_in_view_with_the_torso_outside_says_why_there_is_no_rig(self):
        # Walking out to the left: the trunk is past the edge, an arm is not.
        poses = [standing((500, 500))] * 10 + [standing((-30, 500))] * 10
        data = rig(poses)
        for frame in data["frames"][15:]:
            for joint in frame["joints"].values():
                joint["status"] = "missing"
        frames = cleanup_human(data)["frames"]
        self.assertEqual([i for i, f in enumerate(frames) if f.get("torsoOutside")], list(range(10, 15)))
        self.assertFalse(any(frames[i]["available"] for i in range(10, 15)))

    def test_the_reason_is_given_when_the_torso_is_outside_on_every_frame(self):
        frames = cleanup_human(rig([standing((-30, 500))] * 10))["frames"]
        self.assertTrue(all(f.get("torsoOutside") and not f["available"] for f in frames))

    def test_short_islands_between_losses_are_hidden(self):
        poses = [standing((500 + 2 * t, 500)) for t in range(60)]
        data = rig(poses)
        for i, frame in enumerate(data["frames"]):
            if 10 <= i < 25 or 28 <= i < 45:  # frames 25-27 are a 3-frame island
                for joint in ("neck", "pelvis"):
                    frame["joints"][joint]["status"] = "missing"
        available = [f["available"] for f in cleanup_human(data)["frames"]]
        self.assertFalse(any(available[25:28]))
        self.assertTrue(all(available[:10]) and all(available[45:]))


class MohoExportTests(unittest.TestCase):
    def test_travelling_subject_keeps_its_size_in_moho(self):
        # The subject crosses the whole frame. A bounding-box normalisation
        # shrank the character to a fraction of its setup pose.
        data = cleanup_human(rig([standing((100 + 25 * t, 540)) for t in range(70)]))
        normalized = moho_poses(data)
        _, _, _, _, _, scales = motion(data, setup_pose(data, normalized), normalized)
        values = np.array(scales[1:])[:, 1:]
        self.assertGreater(values.min(), .9)
        self.assertLess(values.max(), 1.1)

    def test_setup_pose_is_symmetric_when_one_arm_is_foreshortened(self):
        poses = []
        for t in range(40):
            pose = standing((600, 540))
            pose["left_front_paw"] = (pose["left_elbow"][0] + 5, pose["left_elbow"][1] + 8)
            poses.append(pose)
        data = cleanup_human(rig(poses))
        setup = setup_pose(data, moho_poses(data))
        left = math.dist(setup["left_elbow"], setup["left_front_paw"])
        right = math.dist(setup["right_elbow"], setup["right_front_paw"])
        self.assertAlmostEqual(left, right, places=9)

    def test_fixed_moho_keeps_lengths_through_zoom_and_cut(self):
        poses = [standing((600 + 2 * t, 540), 1 + t / 60) for t in range(60)]
        poses += [standing((1500, 300), 1.5) for _ in range(30)]
        data = fixed_rig(cleanup_human(rig(poses, cuts=[60])))
        # Preview follows the zoom.
        first, late = data["frames"][5]["scale"], data["frames"][55]["scale"]
        self.assertGreater(late / first, 1.4)
        normalized = moho_poses(data, fixed=True)
        for start, end in data["bones"]:
            sizes = [math.dist(pose[start], pose[end]) for pose in normalized]
            self.assertAlmostEqual(min(sizes), max(sizes), places=7)
        # The cut moves the subject across the frame; the Moho root does not jump.
        root = np.array([pose["pelvis"] for pose in normalized])
        self.assertLess(np.linalg.norm(root[60] - root[59]), .05)


if __name__ == "__main__":
    unittest.main()


class VectorArtworkTests(unittest.TestCase):
    def test_moho_export_contains_a_bound_vector_stick_figure(self):
        import json
        from math import cos, sin
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile
        from clip2rig.pipeline import write_motion_project

        data = fixed_rig(cleanup_human(rig([standing((600 + 3 * t, 540)) for t in range(40)])))
        with TemporaryDirectory() as folder:
            path = f"{folder}/out.moho"
            write_motion_project(data, path, fixed=True)  # runs verify()
            project = json.loads(ZipFile(path).read("Project.mohoproj"))
            bare = f"{folder}/bare.moho"
            write_motion_project(data, bare, fixed=True, vector=False)
            self.assertEqual(json.loads(ZipFile(bare).read("Project.mohoproj"))["layers"][0]["layers"], [])
        bone_layer = project["layers"][0]
        bones = bone_layer["skeleton"]["bones"]
        vectors = bone_layer["layers"]
        self.assertEqual(len(vectors), 15)
        self.assertTrue(all(layer["type"] == "MeshLayer" for layer in vectors))
        names = [layer["name"] for layer in vectors]
        # Right side behind the body, left side in front.
        self.assertLess(names.index("Vector - upper_arm_R"), names.index("Vector - spine"))
        self.assertGreater(names.index("Vector - upper_arm_L"), names.index("Vector - spine"))
        # Each limb outline lies along its bone in the setup pose (frame 0 FK).
        tips, world = [], []
        for bone in bones:
            heading = bone["anim_angle"]["val"][0]
            length = bone["length"] * bone["anim_scale"]["val"][0]
            if bone["parent"] < 0:
                position = bone["anim_pos"]["val"][0]
                base = (position["x"], position["y"])
            else:
                heading += world[bone["parent"]]
                base = tips[bone["parent"]]
            world.append(heading)
            tips.append((base[0] + cos(heading) * length, base[1] + sin(heading) * length))
        for layer in vectors:
            if layer["name"] == "Vector - head":
                continue
            index = layer["parent_bone"]
            tip, base = tips[index], tips[bones[index]["parent"]]
            points = [p["position"]["val"][0] for p in layer["mesh"]["points"]]
            centre = (sum(p["x"] for p in points) / len(points), sum(p["y"] for p in points) / len(points))
            middle = ((tip[0] + base[0]) / 2, (tip[1] + base[1]) / 2)
            self.assertLess(math.dist(centre, middle), .02, layer["name"])
        # The neck joins the torso to the head circle and moves with the same
        # bone as the head, so no bone scale or turn can pull them apart.
        neck, head, torso = (vectors[names.index(f"Vector - {n}")] for n in ("neck", "head", "spine"))
        self.assertEqual(neck["parent_bone"], head["parent_bone"])
        self.assertLess(names.index("Vector - neck"), names.index("Vector - head"))

        def inside(point, layer):
            polygon = [p["position"]["val"][0] for p in layer["mesh"]["points"]]
            sides = [(b["x"] - a["x"]) * (point[1] - a["y"]) - (b["y"] - a["y"]) * (point[0] - a["x"])
                     for a, b in zip(polygon, polygon[1:] + polygon[:1])]
            return all(s >= -1e-9 for s in sides) or all(s <= 1e-9 for s in sides)

        joint = tips[torso["parent_bone"]]      # the neck joint
        self.assertTrue(inside(joint, neck))
        self.assertTrue(inside(joint, torso))
        far = neck["mesh"]["points"][3]["position"]["val"][0]
        self.assertTrue(inside((far["x"], far["y"]), head))


class UpperBodyTests(unittest.TestCase):
    def test_half_body_talking_shot_keeps_a_skeleton(self):
        # Close-up: hips and legs are below the frame, only the upper body is measured.
        poses = [standing((640, 760 + 2 * (t % 5)), 3.) for t in range(60)]  # pelvis below y=720
        data = rig(poses, height=720, width=1280)
        for frame in data["frames"]:
            for name, joint in frame["joints"].items():
                if joint["y"] >= 720:
                    joint["status"] = "missing"
        frames = cleanup_human(data)["frames"]
        self.assertTrue(all(frame["available"] for frame in frames[2:-2]))
        pelvis = frames[30]["joints"]["pelvis"]
        neck = frames[30]["joints"]["neck"]
        self.assertEqual(pelvis["status"], "inferred")
        self.assertGreater(pelvis["y"], neck["y"])  # hips sit below the neck
        self.assertLess(abs(pelvis["y"] - 764), 15)  # and near where they really are
        self.assertLess(abs(pelvis["x"] - 640), 15)
        # Fixed export still has constant bones through the inferred hips.
        normalized = moho_poses(fixed_rig(cleanup_human(data)), fixed=True)
        sizes = [math.dist(pose["pelvis"], pose["neck"]) for pose in normalized]
        self.assertAlmostEqual(min(sizes), max(sizes), places=7)


    def close_up(self, turned=range(0), hips=760):
        """The hips stay just below the picture; the pose model still reads them there."""
        poses = [standing((640 + 3 * t, hips), 3.) for t in range(60)]
        for t in turned:    # side view: the shoulder line says nothing about where the hips are
            neck = poses[t]["neck"]
            poses[t]["left_shoulder"] = (neck[0] - 6, neck[1] + 25)
            poses[t]["right_shoulder"] = (neck[0] + 6, neck[1] - 25)
        return rig(poses, width=1280, height=720), poses

    def test_hips_read_below_the_picture_stay_where_they_were_read(self):
        data, poses = self.close_up(turned=range(20, 35))
        frames = cleanup_human(data)["frames"]
        for t in range(3, 57):
            pelvis = frames[t]["joints"]["pelvis"]
            self.assertTrue(frames[t]["available"])
            self.assertEqual(pelvis["status"], "inferred")
            self.assertLess(math.dist((pelvis["x"], pelvis["y"]), poses[t]["pelvis"]), 12, t)

    def test_an_unlikely_reading_far_outside_the_picture_is_not_used(self):
        data, poses = self.close_up()
        for frame in data["frames"][20:40]:
            frame["joints"]["pelvis"].update(x=640., y=3000.)
        frames = cleanup_human(data)["frames"]
        self.assertLess(abs(frames[30]["joints"]["pelvis"]["y"] - 760), 60)

    def test_fixed_rig_hangs_from_the_neck_while_the_hips_are_unseen(self):
        # A long torso seen before the close-up must not push the head off the face.
        data, poses = self.close_up(hips=800)
        for t in range(20, 40):
            for name in ("pelvis", "left_hip", "right_hip"):
                data["frames"][t]["joints"][name]["y"] -= 60    # hips read short: the spine is foreshortened
            for side, sign in (("left", 1), ("right", -1)):     # turning to face the camera
                data["frames"][t]["joints"][f"{side}_shoulder"]["x"] += 40 * sign
        fixed = fixed_rig(cleanup_human(data), raw=data)["frames"]
        for t in range(5, 55):
            neck = fixed[t]["joints"]["neck"]
            self.assertLess(math.dist((neck["x"], neck["y"]), poses[t]["neck"]), 8, t)

    def test_a_one_frame_jump_of_the_unseen_hips_is_not_followed(self):
        data, poses = self.close_up()
        data["frames"][30]["joints"]["pelvis"]["x"] += 200
        pelvis = cleanup_human(data)["frames"][30]["joints"]["pelvis"]
        self.assertLess(math.dist((pelvis["x"], pelvis["y"]), poses[30]["pelvis"]), 20)

    def test_a_rejected_reading_of_the_hips_does_not_turn_the_fixed_spine(self):
        data, poses = self.close_up()
        for frame in data["frames"][20:40]:
            frame["joints"]["pelvis"]["x"] += 400    # still close to the picture, but no torso is that long
        fixed = fixed_rig(cleanup_human(data), raw=data)["frames"]
        for t in range(23, 37):
            joints = fixed[t]["joints"]
            self.assertLess(abs(joints["pelvis"]["x"] - joints["neck"]["x"]), 40, t)


class NeckAboveThePictureTests(unittest.TestCase):
    """A close-up cuts the head and neck off; the body below is still there."""

    def shown(self, centre_y):
        poses = [standing((640, 500)) for _ in range(20)] + [standing((640, centre_y)) for _ in range(20)]
        data = cleanup_human(rig(poses, width=1280, height=720))
        return data["frames"][30]

    def test_a_neck_read_just_above_the_picture_keeps_the_body(self):
        frame = self.shown(40)          # neck 30 px above the top, most joints inside
        self.assertTrue(frame["available"])
        self.assertEqual(frame["joints"]["neck"]["status"], "inferred")
        self.assertLess(abs(frame["joints"]["pelvis"]["y"] - 40), 12)

    def test_a_body_almost_out_of_the_picture_stays_hidden(self):
        self.assertFalse(self.shown(-60)["available"])      # only the feet are inside


class CameraFramingTests(unittest.TestCase):
    def test_video_framing_moves_zoom_to_the_camera_and_keeps_bones_fixed(self):
        from math import atan, pi, tan
        from clip2rig.motion.motion_export import BASE_FOV, DEFAULT_ZOOM, video_framing

        # The subject walks toward the camera: it doubles in size on screen.
        poses = [standing((700 + 4 * t, 600), 1 + t / 60) for t in range(61)]
        data = fixed_rig(cleanup_human(rig(poses, width=1280, height=720)))
        normalized, zooms = video_framing(data)
        for start, end in data["bones"]:
            sizes = [math.dist(pose[start], pose[end]) for pose in normalized]
            self.assertAlmostEqual(min(sizes), max(sizes), places=7)
        self.assertGreater(zooms[55] / zooms[5], 1.5)  # the camera zooms in
        # Rendered through the camera, the pelvis lands where the video shows it.
        fov0 = BASE_FOV / DEFAULT_ZOOM
        for t in (5, 30, 55):
            magnify = tan(fov0 / 2) / tan(BASE_FOV / zooms[t] / 2)
            pelvis = data["frames"][t]["joints"]["pelvis"]
            screen = (normalized[t]["pelvis"][0] * magnify, normalized[t]["pelvis"][1] * magnify)
            expected = ((pelvis["x"] - 640) / 360, -(pelvis["y"] - 360) / 360)
            self.assertAlmostEqual(screen[0], expected[0], places=6)
            self.assertAlmostEqual(screen[1], expected[1], places=6)
        del atan, pi

    def test_written_project_carries_camera_zoom_keys_only_for_video_framing(self):
        import json
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile
        from clip2rig.pipeline import write_motion_project

        poses = [standing((700, 600), 1 + t / 40) for t in range(41)]
        data = fixed_rig(cleanup_human(rig(poses, width=1280, height=720)))
        with TemporaryDirectory() as folder:
            write_motion_project(data, f"{folder}/video.moho", fixed=True)
            write_motion_project(data, f"{folder}/stage.moho", fixed=True, framing="stage")
            video = json.loads(ZipFile(f"{folder}/video.moho").read("Project.mohoproj"))
            stage = json.loads(ZipFile(f"{folder}/stage.moho").read("Project.mohoproj"))
        zoom = video["animated_values"]["camera_zoom"]
        self.assertEqual(len(zoom["val"]), 42)
        self.assertEqual(zoom["when"], list(range(42)))
        self.assertGreater(zoom["val"][-1], zoom["val"][1])
        self.assertEqual(len(stage["animated_values"]["camera_zoom"]["val"]), 1)

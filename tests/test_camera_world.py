import copy
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import geometry, overlay, schema, world, world_chain, world_insert, world_joint, world_pose, world_subject
from clip2rig.camera.export import common
from clip2rig.camera.world_place import Transform, View, view_link
from tools import camera_world as bench
from tools import camera_world_cases as cases_


def nobody(_image):
    return np.zeros((0, 4))


def link(case, detector=nobody, **options):
    return world.link_shots(case.video, case.info, case.doc, detector=detector, joint=False, reader=False, **options)


def shot_of(index, frames, points=(), **extra):
    shot = schema.shot_entry(index, frames[0]["frame"], frames[-1]["frame"] + 1, "planar", frames,
                             "planar", "high", points=points)
    return {**shot, **extra}


def still(position=(0, 0, 2.5), rotation=(1, 0, 0, 0), fov=40., frame=0):
    return schema.frame_entry(frame, position, rotation, fov)


class PicturesTest(unittest.TestCase):
    """Real matching on rendered drawings."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.saved, cases_.OUT = cases_.OUT, Path(cls.folder.name)
        picture = cases_.drawing(3)
        cls.punch = cases_.picture_case("punch", picture, cases_.PUNCHES["punch2"], count=4)
        cls.back = cases_.picture_case("back", picture, cases_.PUNCHES["abab"], count=4)
        cls.other = cases_.picture_case("other", picture, [((.5, .5), 1., 0, (0, 0))], count=4)
        images = [frame for seed in (11, 12) for frame in
                  [cases_.cv2.resize(cases_.drawing(seed), cases_.SIZE)] * 4]
        video, info = cases_.write("apart", images)
        frames = cases_.planar_frames(0, [np.array([[1., 0, 0], [0, 1, 0]])] * 4)
        later = [dict(f, frame=f["frame"] + 4) for f in frames]
        doc = cases_.document(info, [(0, 4, frames, []), (4, 8, later, [])], "planar")
        cls.apart = cases_.Case("apart", video, info, [(0, 4), (4, 8)], doc, [], [])

    @classmethod
    def tearDownClass(cls):
        cases_.OUT = cls.saved
        cls.folder.cleanup()

    def test_punch_in_is_placed_exactly(self):
        out = link(self.punch)
        first, second = out["shots"]
        self.assertEqual(("scene", second["world"]["group"]), (second["world"]["method"], first["world"]["group"]))
        row = bench.errors(self.punch, out, 0, 1, first, second, *self.punch.truth)
        self.assertLess(row["rotation"], .2)
        self.assertLess(row["position"], .02)
        self.assertAlmostEqual(row["scale"], 1., delta=.01)
        # the punch-in is a camera that stands closer to the same plane
        _, _, fov = world.world_camera(second, second["frames"][0])
        self.assertLess(world.world_camera(second, second["frames"][0])[0][2], first["frames"][0]["position"][2])
        self.assertEqual(fov, 40.)

    def test_returning_to_a_setup_returns_to_the_same_place(self):
        out = link(self.back)
        places = [world.world_camera(s, s["frames"][0]) for s in out["shots"]]
        self.assertEqual({s["world"]["group"] for s in out["shots"]}, {0})
        for row, truth in zip((1, 2, 3), self.back.truth[1:]):
            error = bench.errors(self.back, out, 0, row, out["shots"][0], out["shots"][row], self.back.truth[0], truth)
            self.assertLess(error["position"], .03, places[row])

    def test_different_places_are_never_linked(self):
        shots = link(self.apart)["shots"]
        self.assertEqual([s["world"]["method"] for s in shots], ["none", "none"])
        self.assertEqual([s["world"]["group"] for s in shots], [0, 1])
        self.assertEqual(shots[1]["world"]["scale"], 1.)

    def test_person_height_links_shots_without_a_shared_background(self):
        boxes = iter([np.array([[400., 100, 500, 400]])] * 4 + [np.array([[300., 60, 520, 500]])] * 4)
        shots = link(self.apart, detector=lambda _image: next(boxes))["shots"]
        record = shots[1]["world"]
        self.assertEqual((record["method"], record["group"]), ("subject", 0))
        self.assertAlmostEqual(record["scale"], 300 / 440, delta=.01)

    def test_document_stays_valid_and_input_untouched(self):
        before = copy.deepcopy(self.punch.doc)
        schema.validate(link(self.punch))
        self.assertEqual(self.punch.doc, before)


class SubjectTest(unittest.TestCase):
    SIZE = (960, 540)

    def test_a_box_cut_by_the_edge_is_not_a_height(self):
        boxes = {0: np.array([[400., 100, 500, 540]]), 1: np.array([[400., 100, 500, 500]])}
        sizes = [s[1] for s in world_subject.box_samples(boxes, self.SIZE)]
        self.assertEqual(sizes, [None, 400.])

    def test_a_waist_up_person_is_measured_by_joints(self):
        shot = shot_of(0, [still()])
        cut = {0: np.array([[300., 140, 660, 540]])}
        self.assertEqual(world_subject.measure(shot, (), cut, self.SIZE, False), {})
        people = world_subject.measure(shot, (), cut, self.SIZE, False, poses={0: waist_up(1.)})
        self.assertEqual(set(people), {"head", "shoulders"})

    def test_the_same_joints_give_the_size_ratio_of_two_framings(self):
        shot, boxes = shot_of(0, [still()]), {0: np.array([[300., 140, 660, 540]])}
        near, far = (world_subject.measure(shot, (), boxes, self.SIZE, False, poses={0: waist_up(k)})
                     for k in (1., .5))
        transform, confidence = world_subject.subject_link(shot, near, shot, far)
        self.assertAlmostEqual(transform.scale, 2.)
        self.assertEqual(confidence, "low")

    def test_a_box_without_joints_is_not_a_person_when_a_pose_model_ran(self):
        boxes = {0: np.array([[400., 100, 500, 400]])}
        nothing = {0: (np.zeros((17, 2)), np.zeros(17))}
        self.assertEqual(world_subject.measure(shot_of(0, [still()]), (), boxes, self.SIZE, False,
                                               poses=nothing), {})

    def test_a_failing_pose_model_costs_only_the_joints(self):
        reader = world_pose.PoseReader()
        reader.model = lambda *_args, **_kwargs: 1 / 0
        with self.assertLogs(world_pose.log, "WARNING"):
            self.assertIsNone(reader(np.zeros((9, 9, 3), np.uint8), [0, 0, 5, 5]))
        self.assertIsNone(reader(None, None))

    def test_rig_torso_survives_lying_down(self):
        joints = {name: {"x": x, "y": 300., "status": "tracked"} for name, x in
                  (("left_shoulder", 300), ("right_shoulder", 300), ("left_hip", 387), ("right_hip", 387),
                   ("left_hind_paw", 600), ("right_hind_paw", 600))}
        rig = {"width": 960, "height": 540, "frames": [{"frame": 0, "joints": joints}]}
        people = world_subject.measure(shot_of(0, [still()]), [rig], {0: np.zeros((0, 4))}, self.SIZE, False)
        frame = still()
        self.assertAlmostEqual(people["torso"].height, 300 * world_subject.units_per_pixel(frame, 540), places=5)

    def test_gravity_turns_up_onto_up_only_when_both_are_trusted(self):
        person = world_subject.Person(1., "box", 0, np.zeros(3))
        tilted = {"gravity": {"up": [0, .8, .6], "confidence": .9}}
        level = {"gravity": {"up": [0, 1, 0], "confidence": .9}}
        transform, confidence = world_subject.subject_link(level, {"box": person}, tilted, {"box": person})
        np.testing.assert_allclose(transform.rotation @ [0, .8, .6], [0, 1, 0], atol=1e-9)
        doubtful = {"gravity": {"up": [0, .8, .6], "confidence": .1}}
        transform, _ = world_subject.subject_link(level, {"box": person}, doubtful, {"box": person})
        np.testing.assert_allclose(transform.rotation, np.eye(3))

    def test_nothing_in_common_is_not_linked(self):
        self.assertIsNone(world_subject.subject_link({}, {}, {}, {}))


def waist_up(size):
    """Joints of someone facing the camera, hips below the picture."""
    points, scores = np.zeros((17, 2)), np.zeros(17)
    for index, (x, y) in {0: (0, -130), 1: (-15, -145), 2: (15, -145), 5: (-80, -40), 6: (80, -40)}.items():
        points[index], scores[index] = (480 + x * size, 270 + y * size), .9
    return points, scores


def scene_views():
    """Two exact pinhole views of a slanted wall 4 units away."""
    height, width = 270, 480
    k = np.array([[400., 0, width / 2], [0, 400., height / 2], [0, 0, 1]])
    normal, offset = np.array([.2, -.1, 1.]), 4.
    rays = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1)
    rays = np.concatenate([rays, np.ones((height, width, 1))], -1) @ np.linalg.inv(k).T
    second = np.eye(4)
    second[:3, :3] = geometry.matrix_from_euler(.2, .05, 0)
    second[:3, 3] = [.8, .1, .3]
    views = []
    for w2c in (np.eye(4), second):
        camera = np.linalg.inv(w2c)
        directions = rays @ camera[:3, :3].T
        depth = (offset - normal @ camera[:3, 3]) / (directions @ normal)
        views.append(View(w2c, k, depth, np.ones((height, width), bool)))
    a = np.array([[x, y] for x in range(60, 420, 40) for y in range(40, 240, 40)], float)
    points = np.column_stack([a, np.ones(len(a))]) @ np.linalg.inv(k).T
    points *= views[0].depth[a[:, 1].astype(int), a[:, 0].astype(int), None]
    seen = (points @ second[:3, :3].T + second[:3, 3]) @ k.T
    return views, a, seen[:, :2] / seen[:, 2:]


class ViewTest(unittest.TestCase):
    def test_matches_back_the_right_pose_and_refuse_a_wrong_one(self):
        (first, second), a, b = scene_views()
        self.assertGreater(world_joint.reproject_share(first, second, a, b), .95)
        moved = second.w2c.copy()
        moved[:3, 3] += [1., 0, 0]
        wrong = View(moved, second.k, second.depth, second.usable)
        self.assertLess(world_joint.reproject_share(first, wrong, a, b), .2)

    def test_relative_pose_places_the_second_camera(self):
        (first, second), _, _ = scene_views()
        fov = float(np.degrees(2 * np.arctan(135 / 400)))
        distance = geometry.distance_for(fov)
        # each shot has its own unit: its plane stands for that frame's median depth
        frame = schema.frame_entry(0, (0, 0, distance), (1, 0, 0, 0), fov)
        shot = shot_of(0, [frame])
        found = view_link(shot, [(frame, first)], shot, [(frame, second)])
        unit = distance / np.median(first.depth)
        centre = -second.w2c[:3, :3].T @ second.w2c[:3, 3]
        expected = [0, 0, distance] + geometry.FLIP @ centre * unit
        np.testing.assert_allclose(found.apply(frame["position"]), expected, rtol=.02, atol=.02)
        self.assertAlmostEqual(found.scale, np.median(second.depth) / np.median(first.depth), delta=.01)


class CutTest(unittest.TestCase):
    """The person decides when the units of a shot cannot be trusted."""

    def jump(self, ratio):
        person = world_subject.Person(1., "torso", 0, np.array([0., -1, 0]))
        return ratio, person, person

    def people(self, **heights):
        return {name: world_subject.Person(h, name, 0, np.zeros(3)) for name, h in heights.items()}

    def test_measures_that_agree_give_one_size_ratio(self):
        ratio = world_chain.size_jump(self.people(torso=1., head=1.), Transform(),
                                      self.people(torso=2., head=2.2), Transform())[0]
        self.assertAlmostEqual(ratio, (2 * 2.2) ** .5)

    def test_measures_that_contradict_each_other_say_nothing(self):
        self.assertIsNone(world_chain.size_jump(self.people(torso=1., head=1.), Transform(),
                                                self.people(torso=1., head=2.), Transform()))

    def test_agreement_keeps_the_scene(self):
        outer, grade = world_chain.checked(Transform(), "medium", self.jump(1.1), Transform(), True)
        self.assertEqual((outer.scale, grade), (1., "medium"))

    def test_disagreement_with_unstable_units_follows_the_person(self):
        outer, grade = world_chain.checked(Transform(2.), "medium", self.jump(2.), Transform(), False)
        self.assertEqual((outer.scale, grade), (1., "low"))
        np.testing.assert_allclose(outer.apply([0, -1, 0]), [0, -1, 0])

    def test_disagreement_with_stable_units_keeps_the_scene_but_doubts_it(self):
        outer, grade = world_chain.checked(Transform(2.), "medium", self.jump(2.), Transform(), True)
        self.assertEqual((outer.scale, grade), (2., "low"))

    def test_unstable_units_are_never_better_than_low(self):
        self.assertEqual(world_chain.checked(Transform(), "medium", None, Transform(), False)[1], "low")


def flat_shot(index, start, length, kind="static", x=0., fov=40., world_x=0.):
    z = geometry.distance_for(fov)
    frames = [schema.frame_entry(start + n, (x, 0, z), (1, 0, 0, 0), fov, (x, 0, 1, 0)) for n in range(length)]
    shot = schema.shot_entry(index, start, start + length, kind, frames, confidence="high")
    return {**shot, "world": {"group": 0, "scale": 1., "rotation": [1., 0., 0., 0.], "position": [world_x, 0., 0.],
                              "method": "scene", "confidence": "high"}}


def screen(hud=True, stage=0, letterbox=0, pillars=0):
    """A game screen: bars at the top and bottom over a backdrop of its own.
    letterbox, pillars: black bars of that many pixels around it."""
    noise = np.random.default_rng(stage)
    grey = noise.integers(0, 255, (270, 480), np.uint8)
    if hud:
        bars = np.random.default_rng(99).integers(0, 2, (30, 480), np.uint8) * 255
        grey[:40], grey[-40:] = np.resize(bars, (40, 480)), np.resize(bars, (40, 480))
    if letterbox:       # the bright scenery of a film: the edge of the bar is a hard line
        grey = cv2.GaussianBlur(grey // 2 + 100, (0, 0), 4)
        grey[:letterbox] = grey[-letterbox:] = 0
    if pillars:
        grey[:, :pillars] = grey[:, -pillars:] = 0
    return overlay.Picture(grey)


class InsertTest(unittest.TestCase):
    """A cut-in over one continuous view does not move the camera."""

    def shots(self, length=15, **last):
        return [flat_shot(0, 0, 40), flat_shot(1, 40, length, "planar", x=.7, fov=30.),
                flat_shot(2, 40 + length, 40, **last)]

    def find(self, shots, pictures, same=True):
        screens = {n: pictures[s["index"]] for s in shots for n in range(s["start"], s["end"])}
        return world_insert.find(shots, 30., lambda _some: screens, lambda *_args: same)

    def test_a_run_under_the_same_hud_is_an_insert(self):
        found = self.find(self.shots(), [screen(), screen(stage=1), screen()])
        self.assertEqual([x["index"] for x in found[0][1]], [1])

    def test_without_graphics_it_is_shot_and_reverse_shot(self):
        views = [screen(hud=False), screen(hud=False, stage=1), screen(hud=False)]
        self.assertEqual(self.find(self.shots(), views), [])

    def test_the_black_bars_of_a_film_are_not_screen_graphics(self):
        views = [screen(hud=False, stage=k, letterbox=30) for k in (0, 1, 0)]
        self.assertEqual(self.find(self.shots(), views), [])

    def test_a_game_between_black_side_bars_still_has_its_hud(self):
        found = self.find(self.shots(), [screen(stage=k, pillars=60) for k in (0, 1, 0)])
        self.assertEqual(len(found), 1)

    def test_two_places_are_not_one_view(self):
        self.assertEqual(self.find(self.shots(), [screen(), screen(stage=1), screen(stage=2)], same=False), [])

    def test_a_long_run_is_not_an_insert(self):
        shots = self.shots(length=int(30 * world_insert.INSERT_SECONDS) + 1)
        self.assertEqual(self.find(shots, [screen(), screen(stage=1), screen()]), [])

    def test_the_inserted_shot_holds_the_view_and_keeps_its_solve(self):
        a, cut_in, b = self.shots()
        out = world_insert.held(a, [cut_in], b)[0]
        self.assertEqual({tuple(f["position"]) for f in out["frames"]}, {tuple(a["frames"][-1]["position"])})
        self.assertEqual((out["kind"], out["insert"]["from"], out["insert"]["to"]), ("static", 0, 2))
        self.assertEqual(world_insert.restored(out), cut_in)

    def test_a_mark_on_the_roll_stays_with_the_camera_it_was_measured_on(self):
        a, cut_in, b = self.shots()
        cut_in = {**cut_in, "quality": {"motionPx": 1., "rollChecked": True, "rollParted": 23., "explained": .5,
                                        "otherSolve": {"solver": "planar"}},
                  "warnings": [schema.ROLL_PARTED.format(23.), "other", schema.ROLL_UNCHECKED]}
        out = world_insert.held(a, [cut_in], b)[0]
        self.assertEqual(out["quality"], {"motionPx": 1.})
        self.assertEqual(out["warnings"][0], "other")
        self.assertEqual(len(out["warnings"]), 2)           # and the note of the insert
        self.assertEqual(world_insert.restored(out), cut_in)

    def test_the_same_framing_through_another_lens_is_not_a_move(self):
        a, cut_in, b = self.shots(fov=30.)
        out = world_insert.held(a, [cut_in], b)[0]
        self.assertEqual(out["frames"][-1]["position"], a["frames"][-1]["position"])

    def test_a_view_that_ends_elsewhere_is_reached_smoothly(self):
        a, cut_in, b = self.shots(world_x=1.)
        x = [f["position"][0] for f in world_insert.held(a, [cut_in], b)[0]["frames"]]
        self.assertEqual(x, sorted(x))
        self.assertTrue(0 < x[0] < x[-1] < 1)

    def test_a_shot_without_camera_gets_one_and_loses_it_again(self):
        a, _cut_in, b = self.shots()
        empty = schema.shot_entry(1, 40, 55, "failed")
        out = world_insert.hold([a, empty, b], [(a, [empty], b)])
        info = {"width": 480, "height": 270, "fps": 30., "frameCount": 95}
        schema.validate(schema.document(info, out))
        self.assertEqual(world_insert.restored(out[1]), empty)


class ExportTest(unittest.TestCase):
    INFO = {"width": 1920, "height": 1080, "fps": 24., "frameCount": 2}

    def doc(self, linked):
        second = shot_of(1, [still(frame=1)], points=[[1., 0, 0]])
        if linked:
            half = np.sqrt(.5)
            second["world"] = {"group": 0, "scale": 2., "rotation": [half, 0, half, 0],
                               "position": [1., 2., 3.], "method": "scene", "confidence": "high"}
        return schema.document(self.INFO, [shot_of(0, [still()]), second])

    def test_whole_video_uses_the_world_and_one_shot_its_own_space(self):
        keys, clips = common.timeline(self.doc(True))
        np.testing.assert_allclose(keys[1].position, [6., 2., 3.], atol=1e-6)
        np.testing.assert_allclose(clips[1].points, [[1., 2., 1.]], atol=1e-6)
        np.testing.assert_allclose(geometry.matrix_from_quat(keys[1].rotation) @ [0, 0, -1], [-1, 0, 0], atol=1e-6)
        keys, clips = common.timeline(self.doc(True), 1)
        self.assertEqual(keys[0].position, (0., 0., 2.5))
        self.assertEqual(clips[0].points, ((1., 0., 0.),))

    def test_document_without_world_exports_as_before(self):
        self.assertEqual(common.timeline(self.doc(False)), common.timeline(self.doc(False), world=False))

    def test_transform_inverse_undoes(self):
        turn = geometry.matrix_from_euler(.3, .2, .1)
        transform = Transform(2., turn, [1, 2, 3])
        np.testing.assert_allclose(transform.inverse().after(transform).apply([4, 5, 6]), [4, 5, 6], atol=1e-9)


if __name__ == "__main__":
    unittest.main()

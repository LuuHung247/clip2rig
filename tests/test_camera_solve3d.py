"""The 3D camera refinement on synthetic points and cameras (no weights, no GPU).

A wall and a floor are seen by a known camera; the "network guess" handed to
the solver is that truth with noise, a wrong focal length and another scale.
"""

import contextlib
import functools
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from clip2rig.camera import room
from clip2rig.camera import da3, geometry, solve3d
from clip2rig.camera.da3 import Initial

WIDTH, HEIGHT, FOCAL = 1280, 720, 900.
INFO = {"width": WIDTH, "height": HEIGHT, "fps": 30., "frameCount": 40}
WALL, FLOOR = 10., 2.       # OpenCV world: z forward, y down
DEPTH_SHAPE = (72, 128)


def camera(count, travel=(0., 0., 0.), turn=(0., 0., 0.), focal=None):
    """Rotations (world to camera), centres and focal of a linear move."""
    ramp = np.linspace(0, 1, count)[:, None]
    rotations = Rotation.from_rotvec(ramp * np.radians(turn)).as_matrix().transpose(0, 2, 1)
    focal = np.full(count, FOCAL) if focal is None else np.asarray(focal, float)
    return rotations, ramp * np.asarray(travel, float), focal


def scene_points(count, rng):
    wall = np.column_stack([rng.uniform(-10, 12, count), rng.uniform(-6, FLOOR, count), np.full(count, WALL)])
    floor = np.column_stack([rng.uniform(-5, 7, count), np.full(count, FLOOR), rng.uniform(3, WALL, count)])
    return np.concatenate([wall, floor])


def observe(points, rotations, centres, focal, rng, movers=0., noise=.4):
    local = np.einsum("tij,tnj->tni", rotations, points[None] - centres[:, None])
    xy = focal[:, None, None] * local[..., :2] / local[..., 2:] + [WIDTH / 2, HEIGHT / 2]
    xy += rng.normal(0, noise, xy.shape)
    count = int(movers * len(points))
    if count:       # people walking: their own smooth motion on top of the camera
        chosen = rng.choice(len(points), count, replace=False)
        speed = rng.uniform(2, 6, (count, 2)) * rng.choice([-1, 1], (count, 2))
        xy[:, chosen] += np.arange(len(rotations))[:, None, None] * speed
    hidden = (local[..., 2] < .5) | (xy < 0).any(-1) | (xy[..., 0] > WIDTH) | (xy[..., 1] > HEIGHT)
    xy[hidden] = np.nan
    return xy


def true_depth(rotation, centre, focal):
    h, w = DEPTH_SHAPE
    u = ((np.arange(w) + .5) / w - .5) * WIDTH / focal
    v = ((np.arange(h) + .5) / h - .5) * HEIGHT / focal
    rays = np.stack([*np.meshgrid(u, v), np.ones((h, w))], -1) @ rotation    # world directions
    with np.errstate(divide="ignore"):
        wall = (WALL - centre[2]) / rays[..., 2]
        floor = (FLOOR - centre[1]) / rays[..., 1]
    return np.where((floor > 0) & (floor < wall), floor, wall)


def guess(rotations, centres, focal, rng, scale=2.5, focal_error=1.08, shake=1.):
    """What the network would say: keyframes only, noisy, in its own units."""
    keys = np.unique(np.append(np.arange(0, len(rotations), 8), len(rotations) - 1))
    w2c = np.tile(np.eye(4), (len(keys), 1, 1))
    for row, k in enumerate(keys):
        turned = Rotation.from_rotvec(np.radians(rng.normal(0, shake, 3))).as_matrix() @ rotations[k]
        w2c[row, :3, :3] = turned
        w2c[row, :3, 3] = -turned @ (centres[k] + rng.normal(0, .12 * shake, 3)) * scale
    depth = np.stack([true_depth(rotations[k], centres[k], focal[k]) for k in keys])
    depth *= scale * rng.normal(1, .04, depth.shape)
    return Initial(keys, w2c, focal[keys] * focal_error, depth, np.ones_like(depth))


def expected(rotations, centres, focal):
    w2c = np.tile(np.eye(4), (len(rotations), 1, 1))
    w2c[:, :3, :3] = rotations
    w2c[:, :3, 3] = -np.einsum("tij,tj->ti", rotations, centres)
    fov = np.degrees(2 * np.arctan(HEIGHT / 2 / focal))
    reference = np.median(true_depth(rotations[0], centres[0], focal[0]))
    positions, quats = geometry.from_opencv(w2c, fov[0], reference)
    return positions, quats, fov


def angle_between(a, b):
    dot = np.clip(np.abs(np.sum(a * b, axis=1)), 0, 1)
    return np.degrees(2 * np.arccos(dot))


def run(count, seed=0, rotation_only=False, movers=.3, points=140, **move):
    rng = np.random.default_rng(seed)
    rotations, centres, focal = camera(count, **move)
    xy = observe(scene_points(points, rng), rotations, centres, focal, rng, movers)
    solution = solve3d.refine(guess(rotations, centres, focal, rng), xy, INFO, rotation_only)
    return solution, expected(rotations, centres, focal), xy


WAITS = int(room.WAIT_BUDGET / room.STEP)


class WindowTest(unittest.TestCase):
    """The result must not depend on what else holds the GPU."""

    def run_all(self, refusals, count=40):
        sizes, left = [], [refusals]

        def window(model, images, use_ray_pose=False):
            sizes.append(len(images))
            if left[0]:
                left[0] -= 1
                raise da3.OutOfMemory("full")
            n = len(images)
            return np.tile(np.eye(4), (n, 1, 1)), np.tile(np.eye(3), (n, 1, 1)), np.ones((n, 4, 4)), np.ones((n, 4, 4))

        with mock.patch.object(da3, "run_window", window), mock.patch.object(room.time, "sleep") as sleep, \
                room.solve():
            size = da3._run_all(None, list(range(count)), da3.WINDOW, False, None)[2]
        return size, sizes, sleep.call_count

    def test_a_wide_picture_gets_32_frames(self):
        self.assertEqual(da3.window_size((504, 280)), 32)

    def test_the_window_does_not_look_at_the_free_memory_of_the_card(self):
        import torch

        with mock.patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError("asked the card")):
            self.assertEqual(da3.window_size((504, 280)), da3.WINDOW)

    def test_a_window_that_had_to_be_halved_still_gives_cameras_and_says_so(self):
        refusals = [WAITS + 1]

        def window(model, images, use_ray_pose=False):
            if refusals[0]:
                refusals[0] -= 1
                raise da3.OutOfMemory("full")
            n = len(images)
            k = np.tile(np.diag([400., 400., 1.]), (n, 1, 1))
            return np.tile(np.eye(4), (n, 1, 1)), k, np.ones((n, 4, 4)), np.ones((n, 4, 4))

        def frames(_video, _width, _height, span, **_kwargs):
            return ((n, np.zeros((4, 4, 3), np.uint8)) for n in range(*span[0]))

        with mock.patch.object(da3, "run_window", window), mock.patch.object(room.time, "sleep"), \
                mock.patch.object(da3, "video_frames", frames), self.assertLogs(da3.log, "WARNING"), \
                mock.patch.object(da3, "loaded", lambda _size: contextlib.nullcontext()):
            found = da3.estimate("clip.mp4", INFO, 0, np.arange(40))
        self.assertEqual(len(found.w2c), 40)
        self.assertEqual((found.window, found.halved), (da3.WINDOW // 2, True))

    def test_the_depth_head_reads_its_frames_two_at_a_time(self):
        seen = []

        class Head:
            def forward(self, feats, chunk_size=8):
                seen.append(chunk_size)

        head = Head()
        da3._in_chunks(SimpleNamespace(head=head))
        head.forward(None)
        self.assertEqual(seen, [2])

    def test_a_card_held_for_a_moment_is_waited_for_and_the_window_stays(self):
        size, sizes, waits = self.run_all(refusals=2)
        self.assertEqual((size, waits), (da3.WINDOW, 2))
        self.assertEqual(set(sizes), {da3.WINDOW})

    def test_the_window_is_halved_only_after_all_the_waiting(self):
        with self.assertLogs(da3.log, "WARNING"):
            size, _sizes, waits = self.run_all(refusals=WAITS + 1)
        self.assertEqual((size, waits), (da3.WINDOW // 2, WAITS))


@unittest.skipUnless((da3.weights_dir() / da3.DEFAULT_SIZE).is_dir(), "DA3 weights not installed")
class ChunkedHeadTest(unittest.TestCase):
    """The real network on the CPU: chunks change nothing that matters."""

    def test_depth_and_cameras_match_the_head_run_on_all_frames_at_once(self):
        import torch

        home = da3.weights_dir()
        model = da3._on_cpu(str(home), str(home / da3.DEFAULT_SIZE / "config.json"),
                            str(home / da3.DEFAULT_SIZE / "model.safetensors"))
        images = torch.from_numpy(np.random.default_rng(0).normal(0, 1, (1, 6, 3, 112, 196))).float()
        chunked = model.head.forward
        results = []
        for forward in (chunked, functools.partial(chunked, chunk_size=None)):
            with mock.patch.object(model.head, "forward", forward), torch.inference_mode():
                results.append(model(images))
        a, b = results
        self.assertLess(float(((a.depth - b.depth).abs() / b.depth.abs()).max()), 5e-3)
        self.assertTrue(torch.equal(a.extrinsics, b.extrinsics) and torch.equal(a.intrinsics, b.intrinsics))


class TravellingCamera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solution, cls.truth, cls.xy = run(40, travel=(2.5, -.6, 1.5), turn=(2, 12, 3))

    def test_recovers_rotations_despite_thirty_percent_movers(self):
        self.assertLess(np.max(angle_between(self.solution.rotations, self.truth[1])), .4)

    def test_recovers_path_and_focal_length(self):
        moved = self.solution.positions - self.solution.positions[0]
        true = self.truth[0] - self.truth[0][0]
        scale = np.sum(moved * true) / np.sum(moved * moved)
        travel = np.linalg.norm(true[-1])
        # The guess has an 8 % wrong focal length, which is only partly undone.
        self.assertLess(np.linalg.norm(scale * moved - true, axis=1).max(), .04 * travel)
        self.assertLess(np.abs(self.solution.fov_y / self.truth[2] - 1).max(), .04)

    def test_reports_parallax_and_quality(self):
        self.assertGreater(self.solution.parallax, .5)
        self.assertLess(np.median(self.solution.residual), 1.5)
        self.assertGreater(np.median(self.solution.inliers), .55)

    def test_axes_match_geometry(self):
        """Right, up and forward are +x, +y, -z, and the exported points land
        on the tracked pixels when projected with geometry.project."""
        end = self.solution.positions[-1] - self.solution.positions[0]
        self.assertTrue(end[0] > 0 and end[1] > 0 and end[2] < 0, end)
        for t in (0, 39):
            screen = geometry.project(self.solution.points, self.solution.positions[t],
                                      self.solution.rotations[t], self.solution.fov_y[t])
            tracked = geometry.pixels_to_screen(self.xy[t], WIDTH, HEIGHT)
            tracked = tracked[np.isfinite(tracked[:, 0])]
            screen = screen[np.isfinite(screen).all(1)]
            nearest = np.min(np.linalg.norm(screen[:, None] - tracked[None], axis=2), axis=1)
            inside = (np.abs(screen[:, 0]) < 1.7) & (np.abs(screen[:, 1]) < .95)
            self.assertLess(np.median(nearest[inside]), 3 / (HEIGHT / 2))


class UnitAlongThePath(unittest.TestCase):
    """Tracks are short and the network's path disagrees with its depth: the
    depth seen in every frame is what holds one unit of length from the start
    of a shot to its end."""

    def test_the_solved_path_keeps_one_unit(self):
        rng = np.random.default_rng(3)
        rotations, centres, focal = camera(96, travel=(3., 0., 5.))
        xy = observe(scene_points(700, rng), rotations, centres, focal, rng)
        born = rng.integers(-12, 96, xy.shape[1])       # every track lives 12 frames
        age = np.arange(96)[:, None] - born
        xy[(age < 0) | (age >= 12)] = np.nan
        initial = guess(rotations, centres, focal, rng, shake=0.)
        # the network sees the depth right but moves only .3 times as far as the camera
        for row, k in enumerate(initial.keys):
            initial.w2c[row, :3, 3] = -initial.w2c[row, :3, :3] @ centres[k] * .3 * 2.5
        solution = solve3d.refine(initial, xy, {**INFO, "frameCount": 96})
        steps = np.linalg.norm(solution.positions[8:] - solution.positions[:-8], axis=1)
        thirds = [np.median(part) for part in np.array_split(steps, 3)]
        self.assertLess(max(thirds) / min(thirds), 1.15)


class TripodCamera(unittest.TestCase):
    def test_pure_rotation_is_recognised(self):
        solution, truth, _ = run(32, turn=(3, 18, 0))
        self.assertLess(solution.parallax, solve3d.PARALLAX_NEEDED)
        self.assertLess(np.max(angle_between(solution.rotations, truth[1])), .5)

    def test_rotation_only_keeps_the_camera_in_place(self):
        solution, truth, _ = run(32, rotation_only=True, turn=(3, 18, 0))
        self.assertLess(np.abs(solution.positions - solution.positions[0]).max(), 1e-9)
        self.assertLess(np.max(angle_between(solution.rotations, truth[1])), .3)
        self.assertLess(np.abs(solution.fov_y / truth[2] - 1).max(), .03)

    def test_zoom_is_followed(self):
        focal = FOCAL * np.linspace(1, 1.4, 40)
        solution, truth, _ = run(40, rotation_only=True, turn=(0, 8, 0), focal=focal)
        ratio = solution.fov_y / truth[2]
        self.assertLess(np.abs(ratio / np.median(ratio) - 1).max(), .03)
        self.assertAlmostEqual(np.tan(np.radians(solution.fov_y[0] / 2)) /
                               np.tan(np.radians(solution.fov_y[-1] / 2)), 1.4, delta=.06)


class SharedFits(unittest.TestCase):
    def test_both_camera_models_reuse_the_fits_and_answer_the_same(self):
        rng = np.random.default_rng(0)
        rotations, centres, focal = camera(24, travel=(1.5, 0, .5), turn=(0, 8, 0))
        xy = observe(scene_points(80, rng), rotations, centres, focal, rng)
        initial = guess(rotations, centres, focal, rng)
        fits = {}
        for rotation_only in (True, False):
            alone = solve3d.refine(initial, xy, INFO, rotation_only)
            with mock.patch.object(solve3d, "_fit", wraps=solve3d._fit) as fitted:
                shared = solve3d.refine(initial, xy, INFO, rotation_only, fits=fits)
            np.testing.assert_allclose(shared.positions, alone.positions, atol=1e-9)
            np.testing.assert_allclose(shared.rotations, alone.rotations, atol=1e-9)
        # nothing is redone: left are the zooming moving camera and, for a camera
        # that travels, the adjustment that holds it to the depth of every frame
        self.assertLessEqual(sum(not c.kwargs.get("views") for c in fitted.call_args_list), 1)
        self.assertLessEqual(sum(bool(c.kwargs.get("views")) for c in fitted.call_args_list), 1)


class CappedTracks(unittest.TestCase):
    def test_a_stretch_of_short_tracks_is_not_cut_out_by_the_cap(self):
        """Long tracks on both sides of a smear fill the cap; the short ones born
        on it are all that can hold its frames."""
        uv = np.full((60, 230, 2), np.nan)
        uv[:28, :100] = 0.
        uv[24:, 100:200] = 0.
        uv[28:32, 100:200] = np.nan
        uv[28:32, 200:] = 0.
        data = mock.Mock(uv=uv)
        with mock.patch.object(solve3d, "BA_TRACKS", 80):
            _frames, chosen = solve3d._subset(data)
        self.assertEqual(int((chosen >= 200).sum()), 30)


class Failures(unittest.TestCase):
    def test_no_tracks_gives_a_marked_finite_guess(self):
        rng = np.random.default_rng(0)
        solution = solve3d.refine(guess(*camera(16, turn=(0, 5, 0)), rng), np.full((16, 3, 2), np.nan), INFO)
        self.assertTrue(np.isfinite(solution.positions).all() and np.isfinite(solution.residual).all())
        self.assertEqual(solution.inliers.max(), 0)
        self.assertTrue(solution.warnings)

    def test_shots_of_one_or_two_frames(self):
        for count in (1, 2):
            rng = np.random.default_rng(0)
            rotations, centres, focal = camera(count)
            xy = observe(scene_points(60, rng), rotations, centres, focal, rng)
            solution = solve3d.refine(guess(rotations, centres, focal, rng), xy, INFO)
            self.assertEqual(len(solution.positions), count)
            self.assertTrue(np.isfinite(solution.positions).all() and np.isfinite(solution.fov_y).all())

    def test_a_blind_stretch_is_bridged_and_visible(self):
        rng = np.random.default_rng(1)
        rotations, centres, focal = camera(40, turn=(0, 15, 0))
        xy = observe(scene_points(200, rng), rotations, centres, focal, rng)
        xy[18:24] = np.nan
        solution = solve3d.refine(guess(rotations, centres, focal, rng), xy, INFO, rotation_only=True)
        truth = expected(rotations, centres, focal)
        self.assertTrue((solution.inliers[18:24] == 0).all())
        self.assertLess(angle_between(solution.rotations, truth[1])[18:24].max(), 1.)
        self.assertTrue(any("interpolated" in w for w in solution.warnings))

    def test_missing_weights_are_unavailable(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(os.environ, {"CLIP2RIG_DA3": empty}):
            with self.assertRaises(solve3d.Unavailable):
                with da3.loaded():
                    pass


class SubjectDepth(unittest.TestCase):
    """The unit of a solved path is the depth of the region the solve measures from."""

    def mask(self, rows, columns):
        found = np.zeros(DEPTH_SHAPE, bool)
        found[1:1 + rows, 1:1 + columns] = True
        return found

    def test_the_depth_is_the_subjects_not_the_scenes(self):
        subject = self.mask(30, 40)
        initial = SimpleNamespace(depth=np.where(subject, 3., 20.)[None])
        self.assertEqual(solve3d._reference_depth(initial, subject), 3.)
        self.assertEqual(solve3d._reference_depth(initial, None), 20.)

    def test_a_region_that_is_most_of_the_picture_is_the_scene(self):
        rows = np.arange(1., DEPTH_SHAPE[0] + 1)[:, None]      # so that the two medians differ
        for tall, wide, taken in ((50, 92, True), (64, 100, False)):     # 50 and 69 percent
            subject = self.mask(tall, wide)
            initial = SimpleNamespace(depth=np.where(subject, rows, 1000.)[None])
            own, scene = np.median(initial.depth[0][subject]), np.median(initial.depth)
            self.assertNotEqual(own, scene)
            self.assertEqual(solve3d._reference_depth(initial, subject), own if taken else scene, (tall, wide))


class Windows(unittest.TestCase):
    def test_windows_are_chained_back_into_one_world(self):
        rng = np.random.default_rng(2)
        rotations, centres, _ = camera(50, travel=(2, 0, 1), turn=(0, 20, 0))
        w2c = np.tile(np.eye(4), (50, 1, 1))
        w2c[:, :3, :3], w2c[:, :3, 3] = rotations, -np.einsum("tij,tj->ti", rotations, centres)
        depth = rng.uniform(2, 9, (50, 6, 8))
        parts = []
        for a, b in da3.windows(50):
            turn = Rotation.from_rotvec(rng.normal(0, 1, 3)).as_matrix()
            moved, scaled = da3.apply_similarity(w2c[a:b], depth[a:b], rng.uniform(.3, 3), turn, rng.normal(0, 4, 3))
            parts.append((a, b, moved, scaled, np.ones_like(scaled)))
        merged, merged_depth, _ = da3.chain(parts)
        a, b, first, first_depth, _ = parts[0]
        s, r, t = da3.similarity(w2c[a:b], depth[a:b], first, first_depth, np.ones_like(first_depth))
        truth, _ = da3.apply_similarity(w2c, depth, s, r, t)
        np.testing.assert_allclose(merged, truth, atol=1e-6)
        np.testing.assert_allclose(merged_depth, depth * s, rtol=1e-6)

    def test_keyframes_crowd_where_the_background_moves(self):
        xy = np.zeros((200, 5, 2))
        xy[100:] = (np.arange(100) * .02)[:, None, None]
        keys = da3.select_keyframes(xy)
        self.assertEqual((keys[0], keys[-1]), (0, 199))
        self.assertGreater((keys >= 100).sum(), 4 * (keys < 100).sum())

    def test_keyframes_keep_off_a_smear_but_do_not_leave_a_long_one_empty(self):
        xy = (np.arange(100) * .02)[:, None, None] * np.ones((100, 5, 2))
        smeared = np.zeros(100, bool)
        smeared[20:70] = True
        keys = da3.select_keyframes(xy, smeared)
        self.assertEqual((keys[0], keys[-1]), (0, 99))
        inside = keys[(keys >= 20) & (keys < 70)]
        self.assertEqual(inside.tolist(), [35, 51, 67])
        self.assertLess(len(keys), len(da3.select_keyframes(xy)))
        np.testing.assert_array_equal(da3.select_keyframes(xy, np.zeros(100, bool)), da3.select_keyframes(xy))


if __name__ == "__main__":
    unittest.main()

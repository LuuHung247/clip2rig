"""Shot-change detection without network weights: the reading of its output,
the travelling-edge and dissolve models, and the camera of mixed frames."""

import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from clip2rig.camera import choose, continuity, cuts, geometry, mixed, travel, views
from clip2rig.camera.shots import spans_of


def picture(seed, width=96, height=54):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (height // 6, width // 6)).astype(np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def wipe(old, new, count, shape="left"):
    y, x = np.mgrid[0:old.shape[0], 0:old.shape[1]].astype(float)
    ramp = {"left": x / (old.shape[1] - 1), "top": y / (old.shape[0] - 1),
            "iris": np.hypot(x - 48, y - 27) / np.hypot(48, 27)}[shape]
    return [np.where(ramp < (k + 1) / (count + 1), new, old) for k in range(count)]


def slide(old, new, count):
    width = old.shape[1]
    return [np.concatenate([old[:, x:], new[:, :x]], 1)
            for x in (round((k + 1) / (count + 1) * width) for k in range(count))]


def found_by_edges(middle, old, new, hold=1):
    film = [f for f in [old] * 6 + middle + [new] * 6 for _ in range(hold)]
    best = travel.edges(film, [])
    return best[0][1:3] if best else None


class NetworkOutputTests(unittest.TestCase):
    def test_a_short_run_is_a_cut_after_it_and_a_long_one_is_mixed_frames(self):
        centre, inside = np.zeros(40), np.zeros(40)
        centre[9] = .9
        inside[20:30] = .6
        self.assertEqual([span for _run, span in cuts.network_transitions(centre, inside)], [(10, 10), (20, 30)])

    def test_weak_output_is_no_transition(self):
        inside = np.zeros(30)
        inside[10:14] = .3
        self.assertEqual(cuts.network_transitions(np.zeros(30), inside), [((10, 14), None)])


class SameViewTests(unittest.TestCase):
    def test_a_flash_of_several_frames_returns_to_the_same_view(self):
        here = picture(1)
        flash = [(here * .12 + 224).astype(np.uint8)] * 4
        film = [here] * 10 + flash + [here] * 10
        self.assertTrue(views.same_view(film, 10, 10))
        self.assertTrue(views.same_view(film, 14, 14))

    def test_black_between_shots_is_not_a_view_of_anything(self):
        black = np.zeros((54, 96), np.uint8)
        self.assertFalse(views.same_view([picture(1)] * 10 + [black] * 10, 10, 10))
        self.assertTrue(views.same_view([black] * 5 + [picture(1)] * 2 + [black] * 5, 5, 7))

    def test_another_picture_is_another_view(self):
        self.assertFalse(views.same_view([picture(1)] * 10 + [picture(2)] * 10, 10, 10))

    def test_something_leaving_the_lens_keeps_the_rest_of_the_picture(self):
        here = picture(3)
        covered = here.copy()
        covered[:, :40] = 20
        self.assertGreaterEqual(views.same_parts(covered, here), views.SAME_PARTS)
        self.assertLess(views.same_parts(here, picture(4)), views.SAME_PARTS)

    def test_scenery_found_moved_means_the_camera_went_on(self):
        rng = np.random.default_rng(5)
        wide = cv2.GaussianBlur(rng.integers(0, 256, (270, 640)).astype(np.uint8), (0, 0), 2)
        other = cv2.GaussianBlur(rng.integers(0, 256, (270, 480)).astype(np.uint8), (0, 0), 2)
        self.assertIsNotNone(views.scene_motion(wide[:, :480], wide[:, 40:520]))
        self.assertIsNone(views.scene_motion(wide[:, :480], other))


class TravellingEdgeTests(unittest.TestCase):
    def setUp(self):
        self.old, self.new = picture(1), picture(2)

    def check(self, middle, hold=1):
        span = found_by_edges(middle, self.old, self.new, hold)
        self.assertIsNotNone(span)
        np.testing.assert_allclose(span, [6 * hold, (6 + len(middle)) * hold], atol=hold + 1)

    def test_wipes_of_several_shapes_and_slides_are_found(self):
        for shape in ("left", "top", "iris"):
            with self.subTest(shape):
                self.check(wipe(self.old, self.new, 9, shape))
        self.check(slide(self.old, self.new, 9))

    def test_repeated_frames_do_not_hide_a_wipe(self):
        self.check(wipe(self.old, self.new, 7), hold=2)

    def test_a_cut_a_fast_pan_and_a_crossing_object_are_not_wipes(self):
        rng = np.random.default_rng(7)
        wide = cv2.resize(rng.integers(0, 256, (9, 120)).astype(np.uint8), (960, 54))
        pan = [wide[:, 30 * t:30 * t + 96] for t in range(20)]
        crossing = [cv2.circle(self.old.copy(), (16 * t - 40, 27), 30, 0, -1) for t in range(12)]
        for name, film in (("cut", [self.old] * 8 + [self.new] * 8), ("pan", pan), ("object", crossing)):
            with self.subTest(name):
                left = [(a, b) for _score, a, b, _slides in travel.edges(film, [])
                        if 0 < a < b < len(film) and not views.unchanged(film, a, b)]
                self.assertEqual(left, [])


class DissolveTests(unittest.TestCase):
    def test_a_long_dissolve_is_found_around_a_weak_network_run(self):
        old, new = picture(1), picture(2)
        middle = [cv2.addWeighted(old, 1 - t, new, t, 0) for t in np.arange(1, 17) / 17]
        kept, small = travel.distinct([old] * 8 + middle + [new] * 8)
        # repeats are dropped, so the still ends are one frame each
        film = [np.roll(old, k, 1) for k in range(8)][::-1] + middle + [np.roll(new, k, 1) for k in range(8)]
        kept, small = travel.distinct(film)
        span = travel.dissolve(kept, small, 14, 18)
        np.testing.assert_allclose(span, [8, 24], atol=2)

    def test_a_cut_is_not_a_dissolve(self):
        kept, small = travel.distinct([np.roll(picture(1), k, 1) for k in range(20)]
                                      + [np.roll(picture(2), k, 1) for k in range(20)])
        self.assertIsNone(travel.dissolve(kept, small, 19, 21))


def drifting(seed, count):
    """A shot that moves a little, so that no frame repeats the one before."""
    return [cv2.warpAffine(picture(seed), np.float32([[1, 0, .2 * k], [0, 1, 0]]), (96, 54),
                           borderMode=cv2.BORDER_REFLECT) for k in range(count)]


def dissolved(count, eased=False, hold=1):
    """(film of two shots with `count` mixed frames between them, the mixed span)."""
    old, new = drifting(1, 12 + count), drifting(2, 12 + count)
    shares = np.arange(1, count + 1) / (count + 1)
    if eased:
        shares = shares * shares * (3 - 2 * shares)
    mixed = [cv2.addWeighted(old[12 + k], 1 - t, new[k], t, 0) for k, t in enumerate(shares)]
    film = old[:12] + mixed + new[count:]
    return [f for f in film for _ in range(hold)], (12 * hold, (12 + count) * hold)


def short_dissolves(film, taken=()):
    looked = [cv2.cvtColor(cv2.resize(f, cuts.FLOW_SIZE), cv2.COLOR_GRAY2BGR) for f in film]
    return cuts.short_dissolves(SimpleNamespace(looked=looked), film, list(taken))


class ShortDissolveTests(unittest.TestCase):
    """Dissolves of a few frames are found without any reading of the network."""

    def test_two_to_twelve_mixed_frames_are_one_change_of_shot(self):
        for count in (2, 3, 5, 8, 12):
            for eased in (False, True):
                with self.subTest(count=count, eased=eased):
                    film, truth = dissolved(count, eased)
                    found = short_dissolves(film)
                    self.assertEqual(len(found), 1, found)
                    # the ends of an eased mix are invisible
                    np.testing.assert_allclose(found[0], truth, atol=2 if eased else 1)

    def test_the_finder_reports_one_the_network_is_silent_about(self):
        film, truth = dissolved(5)
        small = np.stack([cv2.cvtColor(cv2.resize(f, cuts.NET_SIZE), cv2.COLOR_GRAY2RGB) for f in film])
        looked = [cv2.cvtColor(cv2.resize(f, cuts.FLOW_SIZE), cv2.COLOR_GRAY2BGR) for f in film]
        source = cuts.Source("v", 24, None, looked)
        silent = (np.zeros(len(film)), np.zeros(len(film)))
        with mock.patch.object(cuts, "probabilities", return_value=silent), \
                mock.patch.object(source.frames, "load"), \
                mock.patch.object(source.frames, "get", return_value=[scenery(1, 480, 270)] * 2), \
                mock.patch.object(views, "punched", return_value=False):
            self.assertEqual(cuts.detect(source, film, small, lambda _share: None), [truth])

    def test_drawings_held_on_twos_dissolve_too(self):
        film, truth = dissolved(5, hold=2)
        found = short_dissolves(film)
        self.assertEqual(len(found), 1, found)
        np.testing.assert_allclose(found[0], truth, atol=2)

    def test_a_change_already_found_is_not_found_again(self):
        film, truth = dissolved(5)
        self.assertEqual(short_dissolves(film, [truth]), [])

    def test_a_cut_a_flash_a_pan_and_a_light_change_are_none(self):
        shot = drifting(1, 30)
        rising = [cv2.addWeighted(f, 1 - t, np.full_like(f, 255), t, 0)
                  for f, t in zip(shot[12:], (.3, .6, .9, .6, .3))]
        wide = scenery(3, 960, 54)
        films = {"cut": drifting(1, 15) + drifting(2, 15), "flash": shot[:12] + rising + shot[17:],
                 "pan": [wide[:, 9 * t:9 * t + 96] for t in range(30)],
                 "light": shot[:12] + [cv2.convertScaleAbs(f, alpha=a) for f, a in
                                       zip(shot[12:16], (.9, .8, .7, .6))] + [f // 2 for f in shot[16:]]}
        for name, film in films.items():
            with self.subTest(name):
                self.assertEqual(short_dissolves(film), [])


    def test_a_backdrop_fading_behind_the_figures_is_none(self):
        figures = picture(7)
        inside = cv2.circle(np.zeros((54, 96), np.uint8), (30, 30), 17, 255, -1) > 0
        flash = np.where(inside, figures, np.uint8(235))
        dark = np.where(inside, figures, np.uint8(5))
        fading = [cv2.addWeighted(flash, 1 - t, dark, t, 0) for t in np.arange(1, 6) / 6]
        self.assertEqual(short_dissolves([flash] * 10 + fading + [dark] * 10), [])
        self.assertLess(views.outlines_stayed(picture(1), picture(2)), views.STAYED)


class TimingTests(unittest.TestCase):
    def test_repeats_are_shown_once_but_a_hold_stays(self):
        step = np.array([0., 9, 0, 9, 0, 9, 0, 0, 0, 0, 0, 9])
        self.assertEqual(cuts.held(step).tolist(), [0, 1, 3, 5, 6, 7, 8, 9, 10, 11])

    def test_fast_footage_is_looked_at_every_second_frame_and_cuts_stay_exact(self):
        full = [0.] * 40
        full[21] = 60.
        source = cuts.Source("v", 60, full)
        self.assertEqual((source.stride, source.frame(11)), (2, 21))
        self.assertEqual(cuts.Source("v", 24).stride, 1)

    def test_a_punch_in_is_a_cut_and_a_steady_zoom_is_not(self):
        rng = np.random.default_rng(5)
        scene = cv2.GaussianBlur(rng.integers(0, 256, (270, 480)).astype(np.uint8), (0, 0), 2)

        def at(zoom):
            return cv2.warpAffine(scene, cv2.getRotationMatrix2D((240, 135), 0, zoom), (480, 270))
        for zooms, cut in (((1.02, 1.04, 1.9, 1.94), True), ((1., 1.08, 1.16, 1.24), False)):
            frames = views.Frames("v")
            frames.kept = {k: at(z) for k, z in enumerate(zooms)}
            self.assertEqual(views.punched(frames, 2), cut)


class FadeTests(unittest.TestCase):
    def test_a_slow_fade_through_lifted_black_is_a_transition(self):
        black = np.full((54, 96), 30.)

        def shade(seed, share):
            return (black + (picture(seed) - black) * share).astype(np.uint8)
        ramp = np.linspace(1, 0, 16)
        film = ([picture(1)] * 8 + [shade(1, t) for t in ramp] + [black.astype(np.uint8)] * 6
                + [shade(2, t) for t in ramp[::-1]] + [picture(2)] * 8)
        (a, b), = cuts.dips(film)
        np.testing.assert_allclose([a, b], [8, 46], atol=4)
        back = [picture(1) if k >= 30 else frame for k, frame in enumerate(film)]
        self.assertEqual(cuts.dips(back[:30] + [shade(1, t) for t in ramp[::-1]] + [picture(1)] * 8), [])


class MotionTests(unittest.TestCase):
    def test_frames_explained_by_motion_alone_are_no_transition(self):
        rng = np.random.default_rng(5)
        scene = cv2.GaussianBlur(rng.integers(0, 256, (180, 320)).astype(np.uint8), (0, 0), 2)
        other = cv2.GaussianBlur(rng.integers(0, 256, (180, 320)).astype(np.uint8), (0, 0), 2)
        zoom = [cv2.warpAffine(scene, cv2.getRotationMatrix2D((160, 90), 0, 1 + .03 * k), (320, 180),
                               borderMode=cv2.BORDER_REFLECT)[45:135, 80:240] for k in range(12)]
        dissolve = [cv2.addWeighted(scene, 1 - t, other, t, 0)[45:135, 80:240] for t in np.linspace(0, 1, 12)]
        self.assertTrue(views.only_motion(zoom))
        self.assertFalse(views.only_motion(dissolve))


    def test_a_slide_shows_a_travelling_seam_and_a_pan_does_not(self):
        def colour(grey):
            return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        old, new = colour(picture(1, 160, 90)), colour(picture(2, 160, 90))
        self.assertTrue(views.travelling_seam(slide(old, new, 8)))
        wide = colour(picture(3, 640, 90))
        self.assertFalse(views.travelling_seam([wide[:, 20 * t:20 * t + 160] for t in range(8)]))


def scenery(seed, width=960, height=540):
    rng = np.random.default_rng(seed)
    soft = cv2.GaussianBlur(rng.integers(0, 256, (height, width)).astype(np.uint8), (0, 0), 3)
    return cv2.normalize(soft, None, 0, 255, cv2.NORM_MINMAX)


def view(scene, x, y, angle=0., zoom=1.):
    matrix = cv2.getRotationMatrix2D((x, y), angle, zoom)
    matrix[:, 2] += (240 - x, 135 - y)
    return cv2.warpAffine(scene, matrix, (480, 270), borderMode=cv2.BORDER_REFLECT)


class CameraMoveTests(unittest.TestCase):
    def test_a_fast_swing_is_the_camera_and_not_a_transition(self):
        scene = scenery(1)
        swing = [view(scene, 300 + 12 * k + .2 * k * k, 270 - 4 * k, 1.5 * k, 1 + .02 * k) for k in range(16)]
        self.assertEqual(continuity.camera_moved(swing), [])
        other = [view(scenery(2), 300 + 14 * k, 270) for k in range(4)]
        self.assertEqual(continuity.camera_moved(swing + other), [16])

    def test_a_dissolve_and_a_wipe_of_moving_pictures_are_not(self):
        old = [view(scenery(1), 400 + 3 * k, 270) for k in range(16)]
        new = [view(scenery(2), 400 - 3 * k, 270) for k in range(16)]
        dissolve = [cv2.addWeighted(a, 1 - t, b, t, 0) for a, b, t in zip(old, new, np.linspace(0, 1, 16))]
        self.assertIsNone(continuity.camera_moved(dissolve))
        self.assertIsNone(continuity.camera_moved([old[0], *wipe(old[0], new[0], 14), new[0]]))

    def test_a_slide_pushes_the_whole_picture_along_an_axis_and_a_swing_does_not(self):
        old, new = view(scenery(1), 300, 270), view(scenery(2), 600, 270)
        self.assertTrue(continuity.pushed([old, *slide(old, new, 20), new]))
        scene = scenery(3)
        self.assertFalse(continuity.pushed([view(scene, 300 + 30 * k, 200 + 15 * k, 3 * k) for k in range(10)]))


class MixedFrameTests(unittest.TestCase):
    def test_shots_meet_in_the_middle_of_a_transition(self):
        self.assertEqual(spans_of([(10, 10), (30, 40)], 60),
                         [(0, 10, 0, 0), (10, 35, 0, 5), (35, 60, 5, 0)])
        self.assertEqual(spans_of([(0, 0), (58, 70)], 60), [(0, 60, 0, 0)])

    def test_the_camera_keeps_its_speed_through_mixed_frames(self):
        count = 20
        planar = np.tile([0., 0., 1., 0.], (count, 1))
        planar[:, 0], planar[:, 2] = .01 * np.arange(count), 1.01 ** np.arange(count)
        clean = choose.from_planar("planar", planar, np.zeros(count), np.ones(count), np.ones(count, bool))
        whole = mixed.extend(clean, 3, 4, 24., choose.BASE_FOV)
        self.assertEqual(whole.positions.shape, (27, 3))
        self.assertEqual(whole.valid.tolist(), [False] * 3 + [True] * 20 + [False] * 4)
        np.testing.assert_allclose(np.diff(whole.planar[:, 0]), .01, atol=1e-6)
        np.testing.assert_allclose(whole.planar[-1, 2], 1.01 ** 23, rtol=1e-6)

    def test_a_turning_camera_keeps_turning_and_one_wild_frame_adds_no_speed(self):
        angles = .02 * np.arange(20)
        rotations = np.stack([np.cos(angles / 2), 0 * angles, np.sin(angles / 2), 0 * angles], 1)
        positions = np.tile([0., 0., 2.], (20, 1))
        positions[-1] = [9., 0., 2.]
        solved = choose.Candidate("rotation", "solve3d", positions, rotations, np.full(20, 40.),
                                   np.tile([0., 0., 1., 0.], (20, 1)), np.zeros(20), np.ones(20),
                                   np.ones(20, bool))
        whole = mixed.extend(solved, 0, 5, 24., choose.BASE_FOV)
        last = geometry.euler_from_matrix(geometry.matrix_from_quat(whole.rotations[-1]))
        self.assertAlmostEqual(last[0], .02 * 24, places=5)
        self.assertLess(np.abs(whole.positions[-1] - whole.positions[19]).max(), 1e-6)


class ExportTests(unittest.TestCase):
    def test_every_frame_keeps_the_stored_camera(self):
        from clip2rig.camera.export import common
        frames = [{"position": [x, 0, 2], "rotation": [1, 0, 0, 0], "fovY": 40, "planar": None,
                   "valid": 1 < x < 5} for x in range(8)]
        doc = {"shots": [{"start": 0, "end": 8, "frames": frames, "transition": {"in": 2, "out": 2}}]}
        self.assertEqual([k.position[0] for k in common.camera_keys(doc)], list(range(8)))


if __name__ == "__main__":
    unittest.main()

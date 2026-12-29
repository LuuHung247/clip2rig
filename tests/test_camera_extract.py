"""Model choice of clip2rig/camera/extract.py, with fake solver stages."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from clip2rig.camera.export import common
from clip2rig.camera import choose, da3, extract, geometry, gravity, schema

INFO = {"width": 640, "height": 360, "fps": 30., "frameCount": 40}
ASPECT = 16 / 9


def planar(count, pan=.4, residual=.4, inliers=.9):
    values = np.tile([0., 0., 1., 0.], (count, 1))
    values[:, 0] = np.linspace(0, pan, count)
    return SimpleNamespace(values=values, residual=np.full(count, residual),
                           inliers=np.full(count, inliers), warnings=[])


def solution(count, travel=.5, turn=0., fov=40., residual=.5, parallax=.8, jitter=0.):
    distance = geometry.distance_for(fov)
    positions = np.tile([0., 0., distance], (count, 1))
    positions[:, 0] = np.linspace(0, travel, count) + jitter * (np.arange(count) % 2)
    angles = np.linspace(0, turn, count)
    rotations = np.stack([np.cos(angles / 2), 0 * angles, np.sin(angles / 2), 0 * angles], 1)
    points = np.array([[x, y, -1.] for x in (-1, 0, 1) for y in (-1, 1)])
    return SimpleNamespace(positions=positions, rotations=rotations, fov_y=np.full(count, fov), points=points,
                           residual=np.full(count, residual),
                           inliers=np.full(count, .9 if residual < 2 else .4),     # inliers lie within 4 px
                           parallax=parallax, warnings=[])


class Fakes:
    """shots: [(start, end, blank)]; plan(start, count) and space(start, count,
    rotation_only) give each shot its 2D and 3D results (or raise)."""

    def __init__(self, shots=((0, 40, False),), plan=None, space=None, link=None, background=None, graphics=None,
                 gravity=None, parting=0.):
        self.gravity = gravity or {"up": [0, 1, 0], "confidence": .5}
        self.parting = parting
        self.link = link or (lambda _video, _info, doc, rigs=(), masks=None, progress=None: doc)
        self.background = background or (lambda *_args: True)
        self.graphics = graphics or (lambda *_args: {})
        self.spans, self.calls = list(shots), []
        self.plan = plan or (lambda _start, count: planar(count))
        self.space = space or (lambda _start, count, _rotation: solution(count))

    def _parting(self, _video, _info, _first, rotations, seen=None):
        if callable(self.parting):
            found = self.parting(rotations)
            return gravity.Witness(found, 0 if found is None else 8, 8, (0, 39), True)
        if isinstance(self.parting, Exception):
            raise self.parting
        if isinstance(self.parting, gravity.Witness):
            return self.parting
        return gravity.Witness(self.parting, 0 if self.parting is None else 8, 8, (0, 39), True)

    def solvers(self):
        def solve3d(_video, _info, start, end, _masks, _tracks, rotation_only=False, progress=None):
            self.calls.append((start, rotation_only))
            return self.space(start, end - start, rotation_only)

        return extract.Solvers(
            shots=lambda _video, _info, _progress: [
                dict(zip(("start", "end", "blank", "in", "out"), span)) for span in self.spans],
            graphics=self.graphics, has_background=self.background,
            masks=lambda *_args, **_kw: SimpleNamespace(overlay=None),
            tracks=lambda _video, _info, start, end, _masks, progress=None: (start, end - start),
            planar=lambda tracks, _info: self.plan(*tracks),
            solve3d=solve3d,
            gravity=lambda _video, _info, _frames, _rotations: dict(self.gravity),
            parting=self._parting,
            describe=lambda shot, _info, rigs=(): {"movement": shot["kind"]}, link=self.link)

    def run(self, mode="auto", **kwargs):
        # as with the cut network installed; it is not asked, and its absence is another warning
        with mock.patch.object(extract.transitions, "made_by", return_value="network"):
            return extract.extract_camera("clip.mp4", INFO, mode=mode, solvers=self.solvers(), **kwargs)


def orbit(count, turn=math.pi, **kwargs):
    """A camera walking half a circle around the subject, looking at it."""
    found = solution(count, **kwargs)
    radius, angles = geometry.distance_for(40.), np.linspace(0, turn, count)
    found.positions = np.stack([radius * np.sin(angles), 0 * angles, radius * np.cos(angles)], 1)
    found.rotations = np.stack([np.cos(angles / 2), 0 * angles, np.sin(angles / 2), 0 * angles], 1)
    ring = np.linspace(math.pi, math.pi + turn, 24)      # what it sees over the subject
    found.points = np.stack([3 * radius * np.sin(ring), 0 * ring, 3 * radius * np.cos(ring)], 1)
    return found


def needs_3d(_start, count):
    return planar(count, residual=6., inliers=.5)


class ModelChoiceTests(unittest.TestCase):
    def test_explained_pan_stays_planar_and_never_asks_for_3d(self):
        fakes = Fakes()
        shot = fakes.run()["shots"][0]
        self.assertEqual((shot["kind"], shot["confidence"], fakes.calls), ("planar", "high", []))
        self.assertAlmostEqual(shot["frames"][-1]["planar"]["x"], .4)
        self.assertAlmostEqual(shot["frames"][-1]["position"][0], .4)
        self.assertEqual(shot["description"], {"movement": "planar"})
        self.assertEqual(shot["gravity"]["up"], [0, 1, 0])
        self.assertGreater(shot["quality"]["motionPx"], 100)

    def test_unmoving_background_is_static_with_an_exact_identity(self):
        fakes = Fakes(plan=lambda _s, count: planar(count, pan=.001))
        shot = fakes.run()["shots"][0]
        self.assertEqual(shot["kind"], "static")
        self.assertEqual({tuple(f["planar"].values()) for f in shot["frames"]}, {(0., 0., 1., 0.)})

    def test_parallax_scene_becomes_full3d_with_planar_values_of_the_reference_plane(self):
        fakes = Fakes(plan=needs_3d, space=lambda _s, count, rotation: solution(
            count, travel=0, residual=4.) if rotation else solution(count))
        shot = fakes.run()["shots"][0]
        self.assertEqual(shot["kind"], "full3d")
        self.assertEqual(len(shot["points"]), 6)
        self.assertNotIn("motionPx", shot["quality"])
        last = shot["frames"][-1]
        self.assertAlmostEqual(last["planar"]["x"], .5, places=4)
        self.assertAlmostEqual(last["planar"]["scale"], 1., places=4)

    def test_turning_camera_without_parallax_is_rotation_and_skips_the_full_solve(self):
        fakes = Fakes(plan=needs_3d, space=lambda _s, count, _r: solution(count, travel=0, turn=.3,
                                                                          parallax=0.))
        shot = fakes.run()["shots"][0]
        self.assertEqual((shot["kind"], fakes.calls), ("rotation", [(0, True)]))
        # A flat picture's travel runs away as a camera turns far: no number for it.
        self.assertNotIn("motionPx", shot["quality"])
        self.assertLess(shot["frames"][-1]["planar"]["x"], -.5)     # turning left

    def test_a_turn_the_2d_solve_sees_nothing_of_is_only_a_guess(self):
        """A close-up: the points are on a sleeve that walks by, not on a background."""
        def space(_start, count, _rotation):
            return solution(count, travel=0, turn=.3, parallax=0.)
        seen = Fakes(plan=needs_3d, space=space).run()["shots"][0]
        unseen = Fakes(plan=lambda _s, count: planar(count, residual=.4, inliers=.18), space=space).run()["shots"][0]
        self.assertEqual((seen["confidence"], unseen["confidence"]), ("high", "low"))
        self.assertIn("a guess", " ".join(unseen["warnings"]))
        self.assertNotIn("a guess", " ".join(seen["warnings"]))

    def test_3d_that_does_not_clearly_beat_2d_loses(self):
        fakes = Fakes(plan=lambda _s, count: planar(count, residual=2., inliers=.79),
                      space=lambda _s, count, _r: solution(count, residual=1.8))
        shot = fakes.run()["shots"][0]
        self.assertEqual(shot["kind"], "planar")
        self.assertIn("2D", " ".join(shot["warnings"]))

    def test_a_camera_walking_around_the_subject_is_full3d(self):
        """The background behind the first camera comes into view later."""
        fakes = Fakes(plan=needs_3d, space=lambda _s, count, rotation: solution(
            count, travel=0, residual=6.) if rotation else orbit(count))
        shot = fakes.run()["shots"][0]
        self.assertEqual((shot["kind"], shot["confidence"]), ("full3d", "high"))
        self.assertTrue(all(f["valid"] for f in shot["frames"]))

    def test_a_2d_solve_that_fits_few_points_well_does_not_win(self):
        fakes = Fakes(plan=lambda _s, count: planar(count, residual=.4, inliers=.35),
                      space=lambda _s, count, rotation: solution(count, residual=5. if rotation else .5))
        self.assertEqual(fakes.run()["shots"][0]["kind"], "full3d")

    def test_travel_that_explains_more_background_beats_turning_on_the_spot(self):
        def space(_start, count, rotation):
            found = solution(count, travel=0 if rotation else .5, residual=.6 if rotation else .7)
            found.inliers[:] = .65 if rotation else .8
            return found
        self.assertEqual(Fakes(plan=needs_3d, space=space).run()["shots"][0]["kind"], "full3d")

    def test_a_gap_in_the_2d_path_does_not_let_a_worse_turn_replace_it(self):
        # A scrolling 2D background blurred out in places: the pan is exact where
        # seen, a camera turning on the spot misses it three times as much.
        def broken(_start, count):
            found = planar(count, residual=.5, inliers=.88)   # about as much as the turn sees
            found.breaks = [count // 2]
            return found

        def turn(found_residual):
            space = lambda _start, count, _rotation: solution(count, travel=0., turn=.3,  # noqa: E731
                                                              residual=found_residual, parallax=0.)
            return Fakes(plan=broken, space=space).run()["shots"][0]

        self.assertEqual(turn(1.5)["kind"], "planar")
        self.assertEqual(turn(.6)["kind"], "rotation")

    def test_a_gap_in_a_2d_path_that_sees_little_gives_way_to_a_solve_that_sees_much_more(self):
        # The 2D path is exact only on the small part of the picture it follows;
        # the turn covers far more of the background with a somewhat larger error.
        def broken(_start, count):
            found = planar(count, residual=.4, inliers=.45)
            found.breaks = [count // 2]
            return found

        space = lambda _start, count, _rotation: solution(count, travel=0., turn=.3,  # noqa: E731
                                                          residual=1., parallax=0.)
        self.assertEqual(Fakes(plan=broken, space=space).run()["shots"][0]["kind"], "rotation")

    def test_implausible_3d_solutions_are_rejected(self):
        for change in ({"fov": 140.}, {"travel": 500.}, {"jitter": .3}):
            fakes = Fakes(plan=needs_3d, space=lambda _s, count, rotation, change=change: solution(
                count, travel=0, residual=6.) if rotation and "fov" not in change else solution(count, **change))
            shot = fakes.run()["shots"][0]
            self.assertEqual(shot["kind"], "planar", change)
            self.assertIn("Dropped the ", " ".join(shot["warnings"]), change)

    def test_points_behind_the_camera_reject_full3d(self):
        def behind(_start, count, rotation):
            found = solution(count, residual=4. if rotation else .5)
            found.points = np.array([[0., 0., 50.]] * 10)
            return found
        shot = Fakes(plan=needs_3d, space=behind).run()["shots"][0]
        self.assertNotEqual(shot["kind"], "full3d")

    def test_missing_gpu_falls_back_to_2d_with_a_warning(self):
        def no_gpu(*_args):
            raise da3.Unavailable("no weights")
        with self.assertLogs(choose.log, "ERROR"):
            shot = Fakes(plan=needs_3d, space=no_gpu).run()["shots"][0]
        self.assertEqual((shot["kind"], shot["confidence"]), ("planar", "low"))
        self.assertIn("no GPU", " ".join(shot["warnings"]))

    def test_modes_force_a_path(self):
        forced_2d = Fakes(plan=needs_3d)
        self.assertEqual(forced_2d.run(mode="planar")["shots"][0]["kind"], "planar")
        self.assertEqual(forced_2d.calls, [])
        forced_3d = Fakes(space=lambda _s, count, _r: solution(count, parallax=0.))
        self.assertEqual(forced_3d.run(mode="3d")["shots"][0]["solver"], "solve3d")
        with self.assertRaises(ValueError):
            forced_3d.run(mode="4d")


class HonestyTests(unittest.TestCase):
    def test_one_broken_shot_does_not_kill_the_others(self):
        def plan(start, count):
            if start == 10:
                raise RuntimeError("boom")
            return planar(count)

        def space(start, count, _rotation):
            raise RuntimeError("also boom")

        shots = ((0, 10, False), (10, 25, False), (25, 30, True), (30, 40, False))
        with self.assertLogs(extract.log, "ERROR"):
            doc = schema.validate(Fakes(shots, plan, space).run())
        self.assertEqual([s["kind"] for s in doc["shots"]], ["planar", "failed", "blank", "planar"])
        self.assertEqual((doc["shots"][1]["frames"], doc["shots"][1]["confidence"]), ([], "none"))
        self.assertTrue(doc["shots"][1]["warnings"])

    def test_a_solve_that_explains_nothing_is_failed_not_silently_good(self):
        fakes = Fakes(plan=lambda _s, count: planar(count, residual=30., inliers=.05))
        shot = fakes.run(mode="planar")["shots"][0]
        self.assertEqual((shot["kind"], shot["frames"]), ("failed", []))

    def test_bad_frames_are_interpolated_and_marked_invalid(self):
        def plan(_start, count):
            found = planar(count, pan=1.)
            found.values[5] = np.nan
            found.inliers[5] = 0.
            return found
        shot = Fakes(plan=plan).run()["shots"][0]
        self.assertFalse(shot["frames"][5]["valid"])
        self.assertAlmostEqual(shot["frames"][5]["planar"]["x"], 5 / 39, places=5)
        self.assertEqual(shot["quality"]["coverage"], .975)

    def flash(self, lost, tail=0, count=40, again=None):
        """A pan whose first `lost` frames show something else: the solver joins them wrongly."""
        def plan(start, length):
            if length < count:
                return again(length) if again else planar(length, pan=.1)
            found = planar(length, pan=.1)
            found.values[lost:, 2] = 1.6
            for part in (slice(0, lost), slice(length - tail, length)):
                found.residual[part], found.inliers[part] = 400., .1
            return found
        return plan

    def test_unmeasurable_frames_at_the_ends_are_not_the_reference_of_the_shot(self):
        fakes = Fakes(plan=self.flash(8, 4))
        shot = fakes.run(mode="planar")["shots"][0]
        self.assertEqual((shot["kind"], len(shot["frames"])), ("planar", 40))
        self.assertTrue(all(abs(f["planar"]["scale"] - 1) < 1e-6 for f in shot["frames"]))
        steps = np.diff([f["planar"]["x"] for f in shot["frames"]])
        self.assertLess(np.ptp(steps), 1e-3)                     # carries on, no jump
        self.assertEqual([f["valid"] for f in shot["frames"]], [False] * 8 + [True] * 28 + [False] * 4)
        self.assertEqual(shot["quality"]["coverage"], .7)        # of the whole shot
        self.assertEqual(shot["confidence"], "low")

    def test_the_first_solve_stands_when_the_second_finds_nothing(self):
        nothing = Fakes(plan=self.flash(8, again=lambda n: planar(n, residual=90., inliers=0.)))
        frames = nothing.run(mode="planar")["shots"][0]["frames"]
        self.assertAlmostEqual(frames[20]["planar"]["scale"], 1.6)

    def test_progress_rises_and_names_each_shot(self):
        seen = []
        Fakes(((0, 20, False), (20, 40, False))).run(progress=lambda r, d=None: seen.append((r, d)))
        ratios = [r for r, _ in seen]
        self.assertEqual(ratios, sorted(ratios))
        self.assertEqual(ratios[-1], 1.)
        self.assertTrue(any(d and d.startswith("Shot 2/2") for _, d in seen))


class RollConflictTests(unittest.TestCase):
    def test_a_solved_roll_the_pictures_contradict_lowers_the_confidence_and_says_so(self):
        shot = Fakes(gravity={"up": [0, 1, 0], "confidence": 0., "rollConflictDeg": 31.4,
                              "rollConflictSure": True}).run()["shots"][0]
        self.assertEqual((shot["confidence"], shot["quality"]["rollConflictDeg"]), ("low", 31.4))
        self.assertIn("31", " ".join(shot["warnings"]))

    def test_a_difference_that_rests_on_large_tilts_is_told_but_costs_no_confidence(self):
        shot = Fakes(gravity={"up": [0, 1, 0], "confidence": .5, "rollConflictDeg": 14.,
                              "rollConflictSure": False}).run()["shots"][0]
        self.assertEqual(shot["confidence"], "high")
        self.assertIn("45", " ".join(shot["warnings"]))

    def test_a_small_difference_changes_nothing(self):
        shot = Fakes(gravity={"up": [0, 1, 0], "confidence": .5, "rollConflictDeg": 4.,
                              "rollConflictSure": False}).run()["shots"][0]
        self.assertEqual((shot["confidence"], shot["warnings"]), ("high", []))


class RollWitnessTests(unittest.TestCase):
    def test_a_contradicted_shot_is_marked_and_its_camera_is_byte_for_byte_the_same(self):
        plain, marked = Fakes().run()["shots"][0], Fakes(parting=23.).run()["shots"][0]
        self.assertEqual((marked["quality"]["rollParted"], marked["quality"]["rollPartingDeg"]), (23., 23.))
        self.assertIn("need", " ".join(marked["warnings"]))
        self.assertNotIn("rollParted", plain["quality"])
        for key in set(plain) - {"quality", "warnings"}:
            self.assertEqual(marked[key], plain[key], key)      # confidence, validity, gravity, words

    def test_agreeing_pictures_leave_no_mark(self):
        shot = Fakes(parting=3.).run()["shots"][0]
        self.assertNotIn("rollParted", shot["quality"])
        self.assertEqual((shot["quality"]["rollChecked"], shot["quality"]["rollWitness"], shot["warnings"]),
                         (True, "checked", []))

    def test_a_check_without_an_answer_says_so(self):
        shot = Fakes(gravity={"up": [0, 1, 0], "confidence": .5}, parting=None).run()["shots"][0]
        self.assertEqual((shot["quality"]["rollChecked"], shot["quality"]["rollWitness"]), (False, "unchecked"))
        self.assertEqual(shot["warnings"], [extract.ROLL_UNCHECKED])       # one note

    def test_a_witness_that_fails_is_said_and_costs_the_shot_nothing_else(self):
        for error in (RuntimeError("boom"), MemoryError()):
            with self.assertLogs(extract.log, "ERROR"):
                shot = Fakes(parting=error).run()["shots"][0]
            self.assertEqual((shot["confidence"], shot["quality"]["rollWitness"]), ("high", "failed"))
            self.assertFalse(shot["quality"]["rollChecked"])
            self.assertIn(extract.ROLL_WITNESS_FAILED, shot["warnings"])


def rolling(count, inliers=.78):
    """A flat solve that turns half a radian of roll into the camera, and explains a little less than 3D."""
    found = planar(count, inliers=inliers)
    found.values[:, 3] = np.linspace(0, .5, count)
    return found


def pictures_level(rotations):
    """What a witness says of a camera whose single pictures never roll."""
    rolls = [math.degrees(gravity.view_angles([0, 1, 0], q)[1]) for q in rotations]
    return float(np.ptp(rolls))


class RollChoiceTests(unittest.TestCase):
    """A flat camera the pictures contradict gives way to a 3D one they do not."""

    def shot(self, parting=pictures_level, inliers=.78, mode="auto", space=None):
        fakes = Fakes(plan=lambda _start, count: rolling(count, inliers), parting=parting, space=space)
        return fakes.run(mode)["shots"][0], fakes

    def test_the_uncontradicted_3d_solve_is_taken(self):
        shot, _fakes = self.shot()
        self.assertEqual(shot["solver"], "solve3d")
        self.assertNotIn("rollParted", shot["quality"])
        self.assertIn(extract.ROLL_CHOSE_3D, shot["warnings"])
        self.assertNotIn(choose.FLAT_KEPT, shot["warnings"])
        other = shot["quality"]["otherSolve"]
        self.assertEqual((other["solver"], other["explained"], other["rollPartingDeg"] > 20), ("planar", .78, True))
        self.assertEqual(shot["quality"]["explained"], .9)

    def test_a_flat_camera_the_pictures_accept_stays_under_the_old_gate(self):
        shot, _fakes = self.shot(parting=lambda _rotations: 2.)
        self.assertEqual(shot["solver"], "planar")
        other = shot["quality"]["otherSolve"]
        self.assertEqual((other["solver"], other["explained"], other["residualPx"], other["rollPartingDeg"]),
                         ("solve3d", .9, .5, 2.))

    def test_both_contradicted_changes_nothing_and_the_mark_stays(self):
        shot, _fakes = self.shot(parting=lambda _rotations: 30.)
        self.assertEqual((shot["solver"], shot["quality"]["rollParted"]), ("planar", 30.))
        self.assertNotIn(extract.ROLL_CHOSE_3D, shot["warnings"])

    def test_a_witness_that_cannot_compare_changes_nothing(self):
        shot, _fakes = self.shot(parting=lambda _rotations: None)
        self.assertEqual(shot["solver"], "planar")

    def test_a_witness_that_fails_changes_nothing(self):
        with self.assertLogs(extract.log, "ERROR"):
            shot, _fakes = self.shot(parting=RuntimeError("boom"))
        self.assertEqual((shot["solver"], shot["warnings"].count(extract.ROLL_WITNESS_FAILED)), ("planar", 1))

    def test_a_3d_solve_that_explains_less_is_not_taken(self):
        shot, _fakes = self.shot(inliers=.95)       # 3D explains .9 of it
        self.assertEqual(shot["solver"], "planar")

    def test_asking_for_2d_gets_2d(self):
        shot, fakes = self.shot(mode="planar")
        self.assertEqual((shot["solver"], fakes.calls, "otherSolve" in shot["quality"]), ("planar", [], False))


class RollReachTests(unittest.TestCase):
    """What the witness did not reach is said; the older check is not taken back."""

    SEEN = {"up": [0, 1, 0], "confidence": .5, "rollConflictDeg": 14., "rollConflictSure": True}

    def test_the_older_check_stands_when_the_witness_has_no_answer(self):
        shot = Fakes(gravity=self.SEEN, parting=None).run()["shots"][0]
        self.assertEqual((shot["quality"]["rollChecked"], shot["quality"]["rollWitness"]), (True, "unchecked"))
        self.assertIn(extract.ROLL_SPAN_UNCHECKED, shot["warnings"])
        self.assertNotIn(extract.ROLL_UNCHECKED, shot["warnings"])
        self.assertIn("14", " ".join(shot["warnings"]))

    def test_the_older_check_stands_when_the_witness_fails(self):
        with self.assertLogs(extract.log, "ERROR"):
            shot = Fakes(gravity=self.SEEN, parting=RuntimeError("boom")).run()["shots"][0]
        self.assertEqual((shot["quality"]["rollChecked"], shot["quality"]["rollWitness"]), (True, "failed"))
        self.assertIn(extract.ROLL_WITNESS_FAILED, shot["warnings"])

    def test_a_shot_judged_only_in_part_says_which_part(self):
        shot = Fakes(parting=gravity.Witness(2., 6, 20, (4, 30), False)).run()["shots"][0]
        self.assertEqual((shot["quality"]["rollSure"], shot["quality"]["rollSpan"]), ([6, 20], [4, 30]))
        self.assertEqual(shot["warnings"], [extract.ROLL_PARTLY.format(6, 20, 5, 31)])

    def test_a_shot_judged_from_end_to_end_needs_no_note(self):
        shot = Fakes(parting=gravity.Witness(2., 18, 20, (0, 39), True)).run()["shots"][0]
        self.assertEqual((shot["quality"]["rollSure"], shot["warnings"]), ([18, 20], []))

    def test_a_missing_model_is_one_note_with_its_reason(self):
        fakes = Fakes(parting=gravity.ReaderMissing("no weights"))
        fakes.gravity = {"up": [0, 1, 0], "confidence": 0.}
        shot = fakes.run()["shots"][0]
        self.assertEqual(shot["warnings"], [extract.ROLL_NO_READER])
        self.assertEqual((shot["quality"]["rollChecked"], shot["quality"]["rollWitness"]), (False, "failed"))


class RollNoteTests(unittest.TestCase):
    """What a shot says about its roll: not checked, checked and agreeing, contradicted."""

    def shot(self, parting=0., **gravity):
        return Fakes(gravity={"up": [0, 1, 0], "confidence": .5, **gravity}, parting=parting).run()["shots"][0]

    def test_pictures_without_a_readable_horizon_say_the_roll_was_not_checked(self):
        shot = self.shot(parting=None)
        self.assertEqual((shot["confidence"], shot["quality"]["rollChecked"]), ("high", False))
        self.assertEqual(shot["warnings"], [extract.ROLL_UNCHECKED])

    def test_a_reader_that_fails_is_no_passed_check_either(self):
        fakes = Fakes(parting=None)
        fakes.gravity = None            # the fake then raises
        with self.assertLogs(extract.log, "ERROR"):
            shot = fakes.run()["shots"][0]
        self.assertIn(extract.ROLL_UNCHECKED, shot["warnings"])

    def test_a_roll_the_pictures_agree_with_needs_no_note(self):
        shot = self.shot(rollConflictDeg=1.5, rollConflictSure=False)
        self.assertEqual((shot["quality"]["rollChecked"], shot["warnings"]), (True, []))

    def test_a_contradicted_roll_is_checked_and_warned_about(self):
        shot = self.shot(rollConflictDeg=30., rollConflictSure=True)
        self.assertTrue(shot["quality"]["rollChecked"])
        self.assertNotIn(extract.ROLL_UNCHECKED, shot["warnings"])
        self.assertIn("30", " ".join(shot["warnings"]))


class TransitionTests(unittest.TestCase):
    def test_a_shot_with_nothing_but_graphics_is_unmeasurable_not_static(self):
        fakes = Fakes(((0, 20, False), (20, 40, False)), plan=lambda _start, count: planar(count, pan=0.),
                      background=lambda _video, _info, start, _end, _masks: start == 0)
        shots = fakes.run()["shots"]
        self.assertEqual([s["kind"] for s in shots], ["static", "failed"])
        self.assertEqual(shots[1]["warnings"], [extract.NO_BACKGROUND])

    def test_graphics_found_across_the_cuts_reach_the_shot_and_the_linking(self):
        painted, seen = np.eye(4, dtype=bool), {}

        def background(_video, _info, start, _end, masks):
            seen[start] = masks.overlay
            return True

        def link(_video, _info, doc, rigs=(), masks=None, progress=None):
            seen["linked"] = masks[1].overlay
            return doc

        Fakes(((0, 20, False), (20, 40, False)), background=background, link=link,
              graphics=lambda *_args: {0: None, 1: painted}).run()
        self.assertIsNone(seen[0])
        self.assertTrue((seen[20] == painted).all() and (seen["linked"] == painted).all())

    def test_failing_to_look_for_graphics_does_not_stop_the_solve(self):
        def graphics(*_args):
            raise RuntimeError("boom")

        with self.assertLogs(extract.log, "ERROR"):
            doc = Fakes(graphics=graphics).run()
        self.assertEqual(doc["shots"][0]["kind"], "planar")

    def test_solved_shots_are_linked_into_one_world(self):
        world = {"group": 0, "scale": 2., "rotation": [1., 0., 0., 0.], "position": [0., 0., 0.],
                 "method": "scene", "confidence": "high"}

        def link(_video, _info, doc, rigs=(), masks=None, progress=None):
            progress(.5)
            return {**doc, "shots": [{**s, "world": world} if s["frames"] else s for s in doc["shots"]]}

        doc = Fakes(((0, 20, False), (20, 40, False)), link=link).run()
        self.assertEqual([s["world"]["scale"] for s in doc["shots"]], [2., 2.])
        alone = Fakes(((0, 40, False),), link=link).run()       # nothing to link it with
        self.assertNotIn("world", alone["shots"][0])

    def test_a_failed_link_keeps_the_solved_shots_and_says_so(self):
        def link(*_args, **_kw):
            raise RuntimeError("no memory")

        with self.assertLogs(extract.log, "ERROR"):
            doc = Fakes(((0, 20, False), (20, 40, False)), link=link).run()
        self.assertEqual([s["kind"] for s in doc["shots"]], ["planar", "planar"])
        self.assertTrue(all("one world" in s["warnings"][-1] for s in doc["shots"]))

    def test_a_2d_path_rejoined_across_a_gap_is_not_high_confidence(self):
        def plan(joined, breaks=()):
            def solve(_start, count):
                found = planar(count)
                found.joined, found.breaks = joined, breaks
                return found
            return solve

        self.assertEqual(Fakes(plan=plan([])).run()["shots"][0]["confidence"], "high")
        self.assertEqual(Fakes(plan=plan([12])).run()["shots"][0]["confidence"], "medium")
        self.assertEqual(Fakes(plan=plan([12], [20])).run("planar")["shots"][0]["confidence"], "low")

    def test_only_clean_frames_are_solved_and_the_camera_carries_on(self):
        fakes = Fakes(((0, 20, False, 0, 5), (20, 40, False, 5, 0)),
                      plan=lambda _s, count: planar(count, pan=.01 * (count - 1)))
        doc = schema.validate(fakes.run())
        first, second = doc["shots"]
        self.assertEqual((first["transition"], second["transition"]), ({"in": 0, "out": 5}, {"in": 5, "out": 0}))
        self.assertEqual([f["valid"] for f in first["frames"]], [True] * 15 + [False] * 5)
        self.assertEqual([f["frame"] for f in second["frames"]], list(range(20, 40)))
        self.assertAlmostEqual(first["frames"][19]["planar"]["x"], .19, places=5)
        self.assertAlmostEqual(second["frames"][0]["planar"]["x"], -.05, places=5)
        self.assertEqual(first["quality"]["coverage"], 1.)

    def test_a_shot_without_two_clean_frames_fails(self):
        shot = Fakes(((0, 8, False, 4, 3), (8, 40, False, 0, 0))).run()["shots"][0]
        self.assertEqual((shot["kind"], shot["frames"], shot["transition"]), ("failed", [], {"in": 4, "out": 3}))


class BlindFrameTests(unittest.TestCase):
    """Frames in which the solve saw no background at all."""

    def solved(self, observed):
        def plan(_start, count):
            found = planar(count)
            found.values[12:18, 0] = .9            # what a solve with nothing to see may say
            found.residual[10:18] = 20.
            found.observed = observed
            return found

        return Fakes(plan=plan).run(mode="planar")["shots"][0]["frames"]

    def test_their_camera_is_blended_between_the_frames_around_and_they_are_flagged(self):
        observed = np.ones(40, bool)
        observed[12:18] = False
        frames = self.solved(observed)
        x = np.linspace(0, .4, 40)
        np.testing.assert_allclose([f["planar"]["x"] for f in frames[11:19]], x[11:19], atol=1e-5)
        expected = geometry.planar_to_camera(frames[14]["planar"]["x"], 0, 1, 0, choose.BASE_FOV)[0]
        np.testing.assert_allclose(frames[14]["position"], expected, atol=1e-5)
        self.assertEqual([n for n, f in enumerate(frames) if f.get("observed") is False], list(range(12, 18)))
        self.assertEqual([n for n, f in enumerate(frames) if not f["valid"]], list(range(10, 18)))

    def test_a_frame_nobody_saw_is_never_what_others_are_made_from(self):
        def plan(_start, count):
            found = planar(count, pan=0.)
            found.values[:4, 3] = math.radians(25)          # junk: the truth is level
            found.residual[:4] = 20.
            found.observed = np.arange(count) >= 4
            return found

        shot = Fakes(((0, 40, False, 3, 0),), plan=plan).run(mode="planar")["shots"][0]
        np.testing.assert_allclose([f["planar"]["roll"] for f in shot["frames"]], 0, atol=1e-6)
        self.assertEqual([n for n, f in enumerate(shot["frames"]) if f.get("observed") is False], [3, 4, 5, 6])

    def test_frames_that_show_some_background_stay_as_solved(self):
        for observed in (np.ones(40, bool), None):
            frames = self.solved(observed)
            self.assertAlmostEqual(frames[14]["planar"]["x"], .9, places=5)
            self.assertFalse(any("observed" in f for f in frames))


class PlaneSimilarityTests(unittest.TestCase):
    def test_recovers_a_2d_camera_from_its_3d_form(self):
        wanted = np.array([[.3, -.2, 1.5, .25], [-.4, .1, .8, -1.]])
        cameras = [geometry.planar_to_camera(*row, 40.) for row in wanted]
        positions, rotations, fovs = (np.array(column) for column in zip(*cameras))
        found = choose.plane_similarity(positions, rotations, fovs, ASPECT)
        np.testing.assert_allclose(found, wanted, atol=1e-9)

    def test_plane_behind_the_camera_is_nan(self):
        turned = np.array([[math.cos(math.pi / 2), 0, math.sin(math.pi / 2), 0]])
        found = choose.plane_similarity(np.array([[0, 0, 2.]]), turned, np.array([40.]), ASPECT)
        self.assertTrue(np.isnan(found).all())


if __name__ == "__main__":
    unittest.main()

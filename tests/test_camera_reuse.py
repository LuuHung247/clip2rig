"""Reusing an extracted camera move on other animation."""

import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from clip2rig.camera import geometry, reuse, schema
from clip2rig.camera.export import common, moho, moho_apply

FPS = 24.
GRID = np.array([[x, y, 0.] for x in (-1, 0, 1) for y in (-.8, 0, .8)])


def document(frames, kind="planar", points=()):
    info = {"width": 1920, "height": 1080, "fps": FPS, "frameCount": len(frames) + 5}
    entries = [schema.frame_entry(5 + n, *f) for n, f in enumerate(frames)]
    return schema.document(info, [schema.shot_entry(0, 0, 5, "blank"), schema.shot_entry(
        1, 5, 5 + len(frames), kind, entries, "planar", "high", {}, points=points)])


def pan_zoom(count=48):
    rows = [geometry.planar_to_camera(.6 * s, .1 * s, 1 + .5 * s, .2 * s, 40.) for s in np.linspace(0, 1, count)]
    return document(rows)


def orbit(count=48, turn=math.pi * 1.5):
    radius = geometry.distance_for(40.)
    return document([((radius * math.sin(a), 0, radius * math.cos(a)), (math.cos(a / 2), 0, math.sin(a / 2), 0), 40.)
                     for a in np.linspace(0, turn, count)], "full3d", points=[[1, 0, 0]])


def screens(doc, points=GRID):
    return np.array([geometry.project(points, f["position"], f["rotation"], f["fovY"])
                     for f in doc["shots"][0]["frames"]])


class AdaptTests(unittest.TestCase):
    def test_unchanged_options_keep_the_move_exactly(self):
        for doc in (pan_zoom(), orbit()):
            made, old = reuse.adapt(doc, 1), doc["shots"][1]["frames"]
            for a, b in zip(made["shots"][0]["frames"], old, strict=True):
                np.testing.assert_allclose(a["position"], b["position"], atol=1e-5)
                self.assertAlmostEqual(abs(np.dot(a["rotation"], b["rotation"])), 1, places=6)
                self.assertAlmostEqual(a["fovY"], b["fovY"], places=4)

    def test_seconds_are_kept_at_another_frame_rate_and_frames_set_the_length(self):
        doc = pan_zoom()
        self.assertEqual(reuse.adapt(doc, 1, fps=60)["frameCount"], 120)
        longer = reuse.adapt(doc, 1, frames=200)
        np.testing.assert_allclose(screens(longer)[[0, -1]], screens(reuse.adapt(doc, 1))[[0, -1]], atol=1e-4)

    def test_half_an_orbit_is_a_shorter_orbit_around_the_same_subject(self):
        half = reuse.adapt(orbit(), 1, strength=.5)["shots"][0]["frames"]
        radius = geometry.distance_for(40.)
        for f in half:
            self.assertAlmostEqual(np.linalg.norm(f["position"]), radius, places=2)
            np.testing.assert_allclose(geometry.project([[0, 0, 0]], f["position"], f["rotation"], 40.), 0, atol=.01)
        self.assertAlmostEqual(math.atan2(half[-1]["position"][0], half[-1]["position"][2]), math.pi * .75, places=2)

    def test_zero_strength_stands_still_and_mirror_flips_the_picture(self):
        still = screens(reuse.adapt(pan_zoom(), 1, strength=0))
        np.testing.assert_allclose(still, still[:1].repeat(len(still), 0), atol=1e-5)
        flipped = GRID * [-1, 1, 1]
        for doc in (pan_zoom(), orbit()):
            plain, mirrored = reuse.adapt(doc, 1), reuse.adapt(doc, 1, mirror=True)
            np.testing.assert_allclose(screens(mirrored, flipped), screens(plain) * [-1, 1], atol=1e-3)

    def test_unmeasured_frames_move_as_solved_and_stay_marked(self):
        doc = pan_zoom()
        for f in doc["shots"][1]["frames"][20:30]:
            f["valid"] = False
        doc["shots"][1]["frames"][25]["observed"] = False
        made = reuse.adapt(doc, 1)
        np.testing.assert_allclose(screens(made), screens(reuse.adapt(pan_zoom(), 1)), atol=1e-6)
        frames = made["shots"][0]["frames"]
        self.assertEqual([n for n, f in enumerate(frames) if not f["valid"]], list(range(20, 30)))
        self.assertEqual([n for n, f in enumerate(frames) if f.get("observed") is False], [25])

    def test_a_weaker_or_stronger_move_puts_measured_frames_where_no_estimate_decides(self):
        for doc in (pan_zoom(), orbit()):
            docs = deepcopy(doc), deepcopy(doc)
            for other, angle in zip(docs, (.1, .5)):
                for f in other["shots"][1]["frames"][20:30]:
                    f.update(valid=False, position=[angle, 0, 3 + angle],
                             rotation=[math.cos(angle / 2), 0, math.sin(angle / 2), 0])
            for strength in (.5, 2.):
                with self.subTest(kind=doc["shots"][1]["kind"], strength=strength):
                    a, b = (np.array([[*f["position"], *f["rotation"], f["fovY"]] for f in
                                      reuse.adapt(d, 1, strength=strength)["shots"][0]["frames"]]) for d in docs)
                    measured = np.r_[0:20, 30:48]
                    np.testing.assert_allclose(a[measured], b[measured], atol=1e-4)
                    self.assertGreater(np.abs(a[20:30] - b[20:30]).max(), .01)     # still what the solve says

    def test_what_cannot_be_reused_is_refused(self):
        for options in ({"shot": 0}, {"shot": 7}, {"shot": 1, "strength": -1}, {"shot": 1, "frames": 0},
                        {"shot": 1, "strength": math.nan}, {"shot": 1, "fps": 0}):
            with self.assertRaises(ValueError, msg=options):
                reuse.adapt(pan_zoom(), **options)


def project(camera=None, fps=30.):
    base = moho.read_project(moho.TEMPLATE)
    base["project_data"].update(fps=fps, start_frame=1, end_frame=100)
    base["animated_values"] = {**base.get("animated_values", {}), **(camera or {})}
    return base


def seen(made, frame, points=GRID):
    return geometry.project(points, *moho_apply.current(made["animated_values"], frame))


class MohoApplyTests(unittest.TestCase):
    def test_an_unmeasured_start_does_not_move_the_measured_frames(self):
        for doc in (pan_zoom(), orbit()):
            first = doc["shots"][1]["frames"][6]
            junk, held = deepcopy(doc), deepcopy(doc)
            for n in range(6):
                junk["shots"][1]["frames"][n].update(valid=False, position=[.4, .2, 5.], fovY=55.,
                                                     rotation=[math.cos(.2), 0, 0, math.sin(.2)])
                # repeating the first measured camera: what a file with an unmeasured start has to agree with
                held["shots"][1]["frames"][n].update(valid=False, position=first["position"],
                                                     rotation=first["rotation"], fovY=first["fovY"])
            for options in ({}, {"fps": 60}, {"strength": .5}, {"mirror": True}):
                with self.subTest(kind=doc["shots"][1]["kind"], **options):
                    fps = options.pop("fps", 30.)
                    a, b = (moho_apply.apply(d, 1, project(fps=fps), at=10, **options) for d in (junk, held))
                    measured = [f["valid"] for f in reuse.adapt(junk, 1, fps=fps)["shots"][0]["frames"]]
                    for n in np.flatnonzero(measured):
                        np.testing.assert_allclose(seen(a, 10 + n), seen(b, 10 + n), atol=1e-4)

    def test_the_move_plays_in_the_default_view_as_in_the_video(self):
        for doc in (pan_zoom(), orbit()):
            made = moho_apply.apply(doc, 1, project(), at=10)
            wanted = screens(reuse.adapt(doc, 1, fps=30))
            for n in (0, 7, 31, 59):
                np.testing.assert_allclose(seen(made, 10 + n), wanted[n], atol=1e-3)

    def test_an_unmeasured_start_holds_the_projects_own_camera(self):
        own = moho.channel("Vec3", [0, 1], [{"x": .2, "y": .1, "z": 3.}] * 2, [0, 0])
        for doc in (pan_zoom(), orbit()):
            for frame in doc["shots"][1]["frames"][:6]:
                frame.update(valid=False, position=[.4, .2, 5.], fovY=55., rotation=[math.cos(.2), 0, 0, math.sin(.2)])
            for options in ({}, {"strength": 2.}, {"mirror": True}):
                with self.subTest(kind=doc["shots"][1]["kind"], **options):
                    before = project({"camera_track": own}, fps=FPS)
                    made = moho_apply.apply(doc, 1, before, at=10, **options)
                    for n in range(10, 17):         # the lead and the first measured frame
                        np.testing.assert_allclose(seen(made, n), seen(before, 10), atol=1e-5)
                    states = common.states(reuse.adapt(doc, 1, **options))
                    self.assertEqual(states[:7], ["held"] * 6 + ["measured"])
                    self.assertIn("At frames 10-15 the project's own camera is kept",
                                  moho_apply.unmeasured_words(doc, 1, before, at=10, **options))

    def test_with_no_measured_frame_the_move_still_starts_from_the_projects_camera(self):
        doc = pan_zoom()
        for frame in doc["shots"][1]["frames"]:
            frame["valid"] = False
        before = project(fps=FPS)
        made = moho_apply.apply(doc, 1, before, at=10)
        np.testing.assert_allclose(seen(made, 10), seen(before, 10), atol=1e-6)
        self.assertNotEqual(np.abs(seen(made, 40) - seen(before, 40)).max(), 0)
        said = moho_apply.unmeasured_words(doc, 1, before, at=10)
        self.assertIn("frames 10-", said)
        self.assertNotIn("project's own camera", said)

    def test_it_starts_from_the_camera_the_project_has(self):
        own = moho.channel("Vec3", [0, 1, 20], [{"x": 0., "y": 0., "z": 3.732051}, {"x": 0., "y": 0., "z": 3.732051},
                                                {"x": 1., "y": .5, "z": 2.}], [0, 0, 0])
        before = project({"camera_track": own})
        kept = deepcopy(before)
        made = moho_apply.apply(pan_zoom(), 1, before, at=20)
        self.assertEqual(before, kept)
        np.testing.assert_allclose(seen(made, 20), seen(before, 20), atol=1e-6)
        np.testing.assert_allclose(seen(made, 12), seen(before, 12), atol=1e-6)

    def test_everything_but_the_camera_stays_and_later_keys_survive(self):
        zoom = moho.channel("Val", [0, 30, 90], [2., 2.5, 3.], [1, 1, 1])
        before = project({"camera_zoom": zoom})
        made = moho_apply.apply(pan_zoom(), 1, before, at=10, frames=40)
        self.assertEqual(made["layers"], before["layers"])
        when = made["animated_values"]["camera_zoom"]["when"]
        self.assertEqual(when, [0, *range(10, 50), 90])
        self.assertEqual(made["project_data"]["end_frame"], 100)
        self.assertEqual(moho_apply.apply(pan_zoom(), 1, before, at=90)["project_data"]["end_frame"], 149)

    def test_files_are_copied_with_their_other_entries_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "mine.moho", Path(folder) / "out.moho"
            with ZipFile(source, "w") as archive:
                archive.writestr("Project.mohoproj", json.dumps(project()))
                archive.writestr("art/hand.png", b"picture")
            original = source.read_bytes()
            moho_apply.apply_file(pan_zoom(), 1, source, output, at=5)
            self.assertEqual(source.read_bytes(), original)
            with ZipFile(output) as archive:
                self.assertEqual(archive.read("art/hand.png"), b"picture")
            with self.assertRaises(moho_apply.ProjectError):
                moho_apply.apply_file(pan_zoom(), 1, source, source)
            source.write_text("hello")
            with self.assertRaises(moho_apply.ProjectError):
                moho_apply.apply_file(pan_zoom(), 1, source, output)


if __name__ == "__main__":
    unittest.main()

"""The head size somebody saw: it follows the figure, a person's word stands,
and nothing changes where nothing was said."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import server
from clip2rig.web import webapp, job_records, request_book, job_views, run_files, check_runs, restarting
from clip2rig import scenes
from clip2rig.interchange import build, service
from clip2rig.pipeline import export_rig
from clip2rig.pose import head_mark, head_point, head_sheet
from tools import rigctl, rigctl_server

HOST = {"Host": "127.0.0.1"}
WIDTH, HEIGHT, COUNT = 640, 480, 48
STAND = {"nose": (320, 110), "neck": (320, 140), "pelvis": (320, 260), "left_shoulder": (355, 145),
         "right_shoulder": (285, 145), "left_elbow": (380, 200), "right_elbow": (260, 200),
         "left_front_paw": (390, 250), "right_front_paw": (250, 250), "left_hip": (345, 262),
         "right_hip": (295, 262), "left_knee": (350, 340), "right_knee": (290, 340),
         "left_hind_paw": (352, 420), "right_hind_paw": (288, 420)}
INFO = {"width": WIDTH, "height": HEIGHT, "frameCount": COUNT, "fps": 24.}


def pose(size=1., missing=()):
    """The figure at this size, standing on the same floor."""
    return {name: {"x": 320 + (x - 320) * size, "y": 420 + (y - 420) * size,
                   "status": "missing" if name in missing else "tracked"} for name, (x, y) in STAND.items()}


def served(sizes, cuts=(), missing=()):
    frames = [{"frame": i, "joints": pose(size, missing), "available": True, "section": 0}
              for i, size in enumerate(sizes)]
    bones = [["pelvis", "neck"], ["neck", "nose"], ["pelvis", "left_hip"], ["left_hip", "left_knee"],
             ["left_knee", "left_hind_paw"], ["pelvis", "right_hip"], ["right_hip", "right_knee"],
             ["right_knee", "right_hind_paw"], ["neck", "left_shoulder"], ["neck", "right_shoulder"]]
    return {"fps": 24., "width": WIDTH, "height": HEIGHT, "frames": frames, "bones": bones, "cuts": list(cuts)}


def mark(frame, radius, by="user"):
    return {"id": f"m{frame}", "frame": frame, "radius": radius, "by": by}


class Radii(unittest.TestCase):
    def test_without_any_automatic_size_the_circle_follows_the_figure(self):
        sizes = np.r_[np.ones(30), np.linspace(1, .5, 60), np.full(30, .5)]

        found = head_mark.radii(served(sizes), [mark(5, 40.)])

        np.testing.assert_allclose(found[[0, -1]], [40., 20.], rtol=.03)
        self.assertLess(np.abs(np.diff(np.log(found))).max(), .03)

    def test_a_mark_scales_the_automatic_radius_of_its_shot_and_no_other(self):
        automatic = np.r_[np.linspace(20, 30, 30), np.full(30, 60.)]

        found = head_mark.radii(served(np.ones(60), cuts=(30,)), [mark(0, 40.)], automatic)

        np.testing.assert_allclose(found, np.r_[2 * automatic[:30], automatic[30:]])

    def test_a_mark_equal_to_the_served_automatic_changes_no_frame(self):
        automatic = np.linspace(20.0049, 61.3, 90)

        for frame in (0, 17, 89):
            said = [{**mark(frame, round(float(automatic[frame]), 2)), "everywhere": True}]
            found = head_mark.radii(served(np.ones(90), cuts=(30, 60)), said, automatic)

            np.testing.assert_array_equal(found, automatic)

    def test_everywhere_scales_every_unmarked_shot_by_the_same_ratio(self):
        data = served(np.ones(150), cuts=(30, 60, 90, 120))
        automatic = np.repeat([20., 40., 60., 25., 30.], 30)
        said = [{**mark(5, 10.), "everywhere": True}, mark(70, 90.)]

        found = head_mark.radii(data, said, automatic)

        np.testing.assert_allclose(found[[5, 45, 75, 105, 135]], [10., 20., 90., 12.5, 15.])

    def test_an_agent_s_mark_counts_only_where_no_person_said_anything(self):
        data = served(np.ones(30))

        self.assertAlmostEqual(head_mark.radii(data, [mark(5, 30., "agent")])[0], 30.)
        self.assertAlmostEqual(head_mark.radii(data, [mark(5, 30., "agent"), mark(9, 44.)])[0], 44.)


class Store(unittest.TestCase):
    def test_only_a_person_changes_what_a_person_said(self):
        store = head_mark.put(head_mark.load(Path("/nowhere")), 3, 30., "user")
        for change in (lambda: head_mark.put(store, 4, 20., "agent"),
                       lambda: head_mark.remove(store, store["marks"][0]["id"], "agent"),
                       lambda: head_mark.undo(store, "agent")):
            with self.assertRaises(head_mark.Refused):
                change()

    def test_a_mark_replaces_the_one_of_its_shot_only_and_clear_takes_all(self):
        cuts = (30,)
        first = head_mark.put(head_mark.load(Path("/nowhere")), 3, 30., "agent", cuts=cuts)
        both = head_mark.put(first, 40, 50., "agent", cuts=cuts)
        again = head_mark.put(both, 8, 20., "user", cuts=cuts)

        self.assertEqual([m["radius"] for m in again["marks"]], [20., 50.])
        cleared = head_mark.clear(again, "user")
        self.assertEqual(cleared["marks"], [])
        self.assertEqual(head_mark.undo(cleared, "user")["marks"], again["marks"])
        with self.assertRaises(head_mark.Refused):
            head_mark.clear(again, "agent")

    def test_only_the_newest_mark_says_everywhere(self):
        first = head_mark.put(head_mark.load(Path("/nowhere")), 3, 30., "user", everywhere=True, cuts=(30,))
        both = head_mark.put(first, 40, 50., "user", everywhere=True, cuts=(30,))

        self.assertEqual([m["everywhere"] for m in both["marks"]], [False, True])
        self.assertFalse(head_mark.put(first, 40, 50., "user", cuts=(30,))["marks"][1]["everywhere"])

    def test_marks_do_not_pass_to_whoever_a_rerun_tracks(self):
        store = head_mark.bound(head_mark.put(head_mark.load(Path("/nowhere")), 3, 30., "user"), "one")

        self.assertIs(head_mark.forget(store, "one"), store)
        gone = head_mark.forget(store, "two")

        self.assertEqual((gone["marks"], gone["history"]), ([], []))
        self.assertIn("person marks", gone["dropped"])
        self.assertNotIn("dropped", head_mark.bound(gone, "two"))


class Attach(unittest.TestCase):
    def test_a_mark_gives_a_head_to_a_rig_without_head_marks(self):
        data = served(np.ones(30))

        found = head_point.attach(data, {**data, "headSize": [mark(2, 33.)]})

        self.assertEqual({f["headRadius"] for f in found["frames"]}, {33.})
        self.assertIn("headOffset", found["frames"][0])

    def test_without_a_mark_nothing_changes(self):
        data = served(np.ones(30))
        self.assertIs(head_point.attach(data, data), data)

    def test_no_torso_on_any_frame_gives_no_zero_and_no_nan(self):
        data = served(np.ones(30), missing=("pelvis",))
        self.assertTrue(np.all(head_point._never_nothing(np.zeros(3), np.zeros((3, 2))) > 0))

        attached = head_point.attach(data, {**data, "headSize": [mark(2, 33.)]})

        radii = np.array([f["headRadius"] for f in attached["frames"]])
        self.assertTrue(np.all(np.isfinite(radii) & (radii >= 1)))
        document = build.document([("P1", "P1", attached)], None)
        made = head_point.with_joint(document["characters"][0])
        top = np.array(made["positions"][head_point.TOP], float)
        self.assertTrue(np.all(np.isfinite(top)))
        self.assertGreater(np.linalg.norm(top - made["positions"][head_point.BONE], axis=1).min(), 0)


class Served(unittest.TestCase):
    """A tracked job: the API, its cached motion and its exports."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "abc"
        self.folder.mkdir()
        writer = cv2.VideoWriter(str(self.folder / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, (WIDTH, HEIGHT))
        noise = np.random.default_rng(1).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        for _ in range(COUNT):
            writer.write(noise)
        writer.release()
        export_rig(self.folder, INFO, [pose() for _ in range(COUNT)], "RTMPose-m", [0] * COUNT)
        (self.folder / head_point.FILE).write_text(json.dumps([{"ears": [320, 100]}] * COUNT))
        job = {"id": "abc", "name": "test", "status": "complete", "method": "RTMPose-m", "media": INFO}
        self.checked = mock.Mock()
        for patch in (mock.patch.object(webapp, "JOBS", Path(temp.name)),
                      mock.patch.object(webapp, "SCENES", Path(temp.name) / "scenes"),
                      mock.patch.dict(job_records.jobs, {"abc": job}),
                      mock.patch.object(check_runs, "check_outputs", self.checked)):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()
        self.url = "/api/videos/abc/head-size"

    def send(self, **payload):
        return self.client.post(self.url, json={"by": "user", **payload}, headers=HOST)

    def radius(self):
        rig = self.client.get("/api/videos/abc/rig?bones=measured", headers=HOST)
        radius = rig.get_json()["frames"][10]["headRadius"]
        rig.close()
        return radius

    def test_set_remove_and_undo_change_what_is_served_and_nothing_else(self):
        automatic = self.radius()
        reading = (self.folder / "rig.json").read_bytes()
        before = service._stamp([("P1", "P1", self.folder)], self.folder, "v")

        made = self.send(frame=10, radius=55)

        self.assertEqual(made.status_code, 200, made.get_json())
        self.assertAlmostEqual(self.radius(), 55, delta=.1)
        self.assertNotEqual(service._stamp([("P1", "P1", self.folder)], self.folder, "v"), before)
        self.assertEqual((self.folder / "rig.json").read_bytes(), reading)
        self.checked.assert_called_with("abc")
        self.assertEqual(self.send(remove=made.get_json()["marks"][0]["id"]).status_code, 200)
        self.assertEqual(self.radius(), automatic)
        self.send(undo=True)
        self.assertAlmostEqual(self.radius(), 55, delta=.1)
        self.assertEqual(list(request_book.book().open()), [])

    def test_a_job_without_a_mark_is_cached_where_it_always_was(self):
        self.radius()
        cache = self.folder / run_files.MOTION_VERSION
        self.assertEqual([path.name for path in cache.iterdir() if path.is_dir()], [])
        self.assertFalse((self.folder / head_mark.FILE).exists())

    def test_the_export_holds_the_size_said(self):
        self.send(frame=10, radius=55)

        document = service.export_document([("P1", "P1", self.folder)], self.folder, False, run_files.DEFAULT_SMOOTH, False,
                                           motion=run_files.served_for_export)

        radius = np.array(document["characters"][0]["headRadius"]) * HEIGHT / 2
        np.testing.assert_allclose(radius, 55, atol=.1)

    def test_an_agent_cannot_change_a_person_s_mark(self):
        self.send(frame=10, radius=55)

        refused = self.send(frame=11, radius=20, by="agent")

        self.assertEqual(refused.status_code, 403, refused.get_json())
        self.assertEqual([m["radius"] for m in self.client.get(self.url, headers=HOST).get_json()["marks"]], [55])
        self.assertEqual(list(request_book.book().open()), [])

    def test_what_cannot_be_is_refused(self):
        for payload in ({"frame": COUNT, "radius": 20}, {"frame": 1, "radius": 0}, {"frame": 1, "radius": "20"},
                        {"frame": 1, "radius": 20, "centre": [1]}, {"remove": "nothing"}, {"undo": True}):
            with self.subTest(payload=payload):
                self.assertEqual(self.send(**payload).status_code, 400)
        self.assertFalse((self.folder / head_mark.FILE).exists())

    def test_a_request_left_open_is_applied_once(self):
        payload = {"frame": 10, "radius": 55, "by": "user"}
        request_id = request_book.book().add("head-size", "abc", {"path": self.url, "payload": payload})
        row = request_book.book().get(request_id)
        with mock.patch.object(type(request_book.book()), "done"):     # cut off after saving, before the row was closed
            restarting.take_up(row)
        restarting.take_up(request_book.book().get(request_id))

        self.assertEqual(len(head_mark.load(self.folder)["history"]), 1)
        self.assertEqual(list(request_book.book().open()), [])

    def test_the_sheet_shows_each_distinct_size_once(self):
        sheet = self.client.get(self.url + "/sheet", headers=HOST).get_json()

        self.assertEqual([shot["clear"] for shot in sheet["shots"]], [True])
        picture = self.client.get(sheet["picture"], headers=HOST)
        image = cv2.imdecode(np.frombuffer(picture.data, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (head_sheet.TILE, head_sheet.TILE))

    def read(self, frame, **change):
        """The job read again with one frame's head not measured there."""
        real = run_files.head_motion

        def motion(folder, said=None):
            data = real(folder, said)
            data["frames"][frame] = {**data["frames"][frame], **change}
            return data
        return mock.patch.object(run_files, "head_motion", motion)

    def test_no_mark_where_the_head_is_not_measured_and_the_answer_says_where_it_is(self):
        for change in ({"available": False}, {"headState": "inferred"}, {"heldByOther": True}):
            with self.subTest(change=change), self.read(10, **change):
                refused = self.send(frame=10, radius=30)

                self.assertEqual((refused.status_code, refused.get_json()["frame"]), (400, 9))
        self.assertFalse((self.folder / head_mark.FILE).exists())

    def test_an_absurd_size_is_refused(self):
        automatic = self.radius()

        for radius in (automatic / 8, automatic * 8, HEIGHT):
            self.assertEqual(self.send(frame=10, radius=radius).status_code, 400, radius)

    def test_the_view_of_a_frame_gives_the_range_that_saving_accepts(self):
        low, high = self.client.get(f"{self.url}?frame=10", headers=HOST).get_json()["range"]

        for radius, status in ((low, 200), (high, 200), (low - .1, 400), (high + .1, 400)):
            self.assertEqual(self.send(frame=10, radius=round(radius, 1)).status_code, status, radius)
        said = self.send(frame=10, radius=high + 1).get_json()["error"]
        self.assertIn("radius must be", said)
        self.assertNotIn('"radius"', said)

    def test_clear_takes_all(self):
        self.send(frame=10, radius=55)

        cleared = self.send(clear=True)

        self.assertEqual(cleared.get_json()["marks"], [])

    def test_a_run_that_tracks_other_anchors_drops_the_mark_and_says_so(self):
        job = job_records.jobs["abc"]
        job["subjectAnchors"] = [{"frame": 1, "points": [[10, 10]], "by": "user"}]
        self.send(frame=10, radius=55)

        run_files.forget_head_size(job, self.folder)
        self.assertEqual(len(head_mark.load(self.folder)["marks"]), 1)
        job["subjectAnchors"] = [*job["subjectAnchors"], {"frame": 3, "points": [[9, 9]], "auto": True}]
        run_files.forget_head_size(job, self.folder)          # the app's own are chosen afresh every run
        self.assertEqual(len(head_mark.load(self.folder)["marks"]), 1)
        job["subjectAnchors"] = [{"frame": 1, "points": [[300, 90]], "by": "user"}]
        run_files.forget_head_size(job, self.folder)

        self.assertEqual(head_mark.load(self.folder)["marks"], [])
        self.assertIn("person marks", job_views.info_for(job)["headSizeNote"])

    def test_a_black_picture_is_not_a_clear_one(self):
        data = self.client.get("/api/videos/abc/rig?bones=measured", headers=HOST).get_json()
        black = self.folder / "black.mp4"
        writer = cv2.VideoWriter(str(black), cv2.VideoWriter_fourcc(*"mp4v"), 24, (WIDTH, HEIGHT))
        for _ in range(COUNT):
            writer.write(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
        writer.release()

        shots, _pictures = head_sheet.shots(data, black)

        self.assertEqual([shot["clear"] for shot in shots], [False])

    def cut(self):
        """The job read as three shots of sixteen frames."""
        real = run_files.head_motion
        return mock.patch.object(run_files, "head_motion", lambda folder, said=None: {**real(folder, said), "cuts": [16, 32]})

    def test_the_answers_say_what_happens_to_the_other_shots(self):
        automatic = self.radius()
        with self.cut():
            before = self.client.get(self.url + "?frame=20", headers=HOST).get_json()
            made = self.send(frame=10, radius=automatic / 2, everywhere=True).get_json()
            marked = self.client.get(self.url + "?frame=10", headers=HOST).get_json()
            removed = self.send(remove=marked["own"]["id"]).get_json()

        self.assertEqual((before["others"], before["own"], before["automatic"]), ([1, 3], None, automatic))
        self.assertEqual(made["following"]["shots"], [2, 3])
        self.assertAlmostEqual(made["following"]["ratio"], .5, places=3)
        self.assertEqual(marked["others"], [2, 3])
        self.assertEqual((removed["following"]["shots"], removed["lost"]), ([], [2, 3]))

    def test_the_api_keeps_a_mark_to_its_shot_unless_told(self):
        made = self.send(frame=10, radius=55).get_json()

        self.assertEqual([m["everywhere"] for m in made["marks"]], [False])
        self.assertEqual(made["following"]["shots"], [])

    def test_marking_the_automatic_size_leaves_every_frame_as_it_was(self):
        def frames():
            rig = self.client.get("/api/videos/abc/rig?bones=measured", headers=HOST)
            found = rig.get_json()["frames"]
            rig.close()
            return found
        before = frames()

        for everywhere in (False, True):
            self.assertEqual(self.send(frame=10, radius=before[10]["headRadius"], everywhere=everywhere).status_code, 200)
            self.assertEqual(frames(), before)

    def test_a_scene_says_which_member_lost_the_mark(self):
        job = job_records.jobs["abc"]
        self.send(frame=10, radius=55)
        job["subjectAnchors"] = [{"frame": 1, "points": [[10, 10]], "by": "user"}]
        run_files.forget_head_size(job, self.folder)

        view = scenes.scene_view({"id": "s", "name": "s", "members": [{"id": "P1", "job": "abc"}]},
                                 job_views.info_for, {"abc": job}.get)

        self.assertIn("person marks", view["members"][0]["headSizeNote"])

    def test_a_scene_s_copy_is_given_the_mark(self):
        self.send(frame=10, radius=55)
        copy = self.folder / "copy"
        copy.mkdir()

        head_mark.mirror(self.folder, copy)

        self.assertEqual(head_mark.load(copy)["marks"], head_mark.load(self.folder)["marks"])

    def test_rigctl_records_an_agent_s_mark_unless_a_person_typed_it(self):
        for extra, by in (([], "agent"), (["--person"], "user")):
            args = rigctl.parser().parse_args(["head-size", "abc", "--set", "10", "55", *extra])
            with mock.patch.object(rigctl_server, "call", return_value={}) as call, mock.patch("builtins.print"):
                args.run(args)

            path, method, body, _headers = call.call_args.args
            self.assertEqual((path, method), (self.url, "POST"))
            self.assertEqual(json.loads(body), {"frame": 10, "radius": 55., "everywhere": False, "by": by})

    def test_rigctl_clears_all_marks(self):
        args = rigctl.parser().parse_args(["head-size", "abc", "--clear"])
        with mock.patch.object(rigctl_server, "call", return_value={}) as call, mock.patch("builtins.print"):
            args.run(args)

        self.assertEqual(json.loads(call.call_args.args[2]), {"clear": True, "by": "agent"})


if __name__ == "__main__":
    unittest.main()

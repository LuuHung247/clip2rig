"""Films in line: what somebody asks for goes first, a redraw waits behind what is new, and a drawing that
ends early leaves nothing behind."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import server
from clip2rig.web import webapp, job_line, request_book, cast_scanning, builds_api, restarting
from clip2rig.interchange import auto_check, quality, quality_store, quality_run, quality_film
from clip2rig.outputs import summary
from tools import rig_route_words

FOLDER = "a" * 64


def status(state="running", waiting=False, automatic=False):
    return {"ready": False, "motionSha256": FOLDER,
            "job": {"state": state, "waiting": waiting, "automatic": automatic, "progress": 0., "detail": "",
                    "error": None}}


class AskedFilm(unittest.TestCase):
    def ask(self, first):
        posted, seen = [], [first, {**status("idle"), "ready": True}]
        rig_route_words.film(lambda url: seen.pop(0), lambda url, body: posted.append(url) or status(), "/b",
                       lambda line: None, 30)
        return posted

    def test_it_posts_over_an_automatic_film_waiting_or_under_way(self):
        for name, found in (("waiting", status(waiting=True)), ("under way", status(automatic=True))):
            with self.subTest(name):
                self.assertEqual(self.ask(found), ["/b/motion/film"])

    def test_it_does_not_post_over_one_somebody_asked_for(self):
        self.assertEqual(self.ask(status()), [])


class Line(unittest.TestCase):
    def setUp(self):
        self.jobs = quality_run.Jobs()
        self.thread = auto_check.CheckThread(lambda: False, start=False)
        self.ran = []

    def work(self, name, then=None):
        def run(progress, stop=None):
            self.ran.append(name)
            if then:
                then()
        return run

    def drain(self):
        while self.thread.step():
            pass

    def test_asked_for_while_the_automatic_run_is_under_way_it_is_not_sent_to_the_back_when_stopped(self):
        told = []

        def asked_then_stopped():
            if self.ran != ["automatic"]:
                return
            self.jobs.start("new", self.work("asked"), self.thread, covered=told.append)
            self.jobs.queue("other", self.work("other"), self.thread)
            raise quality.Stopped()

        self.jobs.queue("new", self.work("automatic", asked_then_stopped), auto_check.Later(self.thread))
        self.drain()
        self.assertEqual(self.ran, ["automatic", "asked", "other"])
        self.assertEqual(self.jobs.status("new")["state"], "idle")

    def test_asked_for_while_the_automatic_run_is_under_way_it_is_not_made_twice(self):
        told = []
        self.jobs.queue("new", self.work("automatic", lambda: self.jobs.start(
            "new", self.work("asked"), self.thread, covered=told.append)), self.thread)
        self.drain()
        self.assertEqual((self.ran, told), (["automatic"], [None]))

    def test_a_waiting_redraw_is_moved_ahead(self):
        self.jobs.queue("old", self.work("old"), auto_check.Later(self.thread))
        self.jobs.queue("other", self.work("other"), auto_check.Later(self.thread))
        self.jobs.queue("other", self.work("other"), self.thread)
        self.drain()
        self.assertEqual(self.ran, ["other", "old"])


class Redraw(unittest.TestCase):
    """What the list queues for the films of the products it shows."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.thread = auto_check.CheckThread(lambda: False, start=False)
        host = SimpleNamespace(JOBS=Path(temp.name), MOTION_VERSION="v", films=quality_run.Jobs(),
                               check_thread=self.thread, auto_checks=SimpleNamespace(enabled=True),
                               processing=lambda: False, app=webapp.app)
        self.summaries = summary.Summaries(host, start=False)
        self.entry = {"kind": "scene", "id": "s", "media": {"frameCount": 24, "fps": 24}}

    def finish(self, film, store):
        kept = {"signature": "x", "film": film, "pictures": True}
        with mock.patch.object(self.summaries, "_stored", return_value=kept), \
                mock.patch.object(self.summaries, "signature", return_value="x"), \
                mock.patch.object(self.summaries, "_target", return_value={"store": store}), \
                mock.patch.object(self.summaries, "_draw_pictures"), \
                mock.patch.object(summary.shutil, "disk_usage", return_value=SimpleNamespace(free=1 << 40)):
            self.summaries.finish(self.entry)

    def test_a_product_with_a_film_waits_behind_one_without_and_behind_checks(self):
        self.finish({"state": "old"}, "redrawn")
        self.finish(None, "new")
        self.assertEqual((len(self.thread.idle), len(self.thread.later)), (1, 1))
        self.assertEqual(self.thread.idle[0][1][0], "new")
        self.assertEqual(self.thread.later[0][1][0], "redrawn")


class Leftovers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def left(self, store):
        folder = self.root / store / FOLDER
        folder.mkdir(parents=True)
        (folder / "film.build.mp4").write_bytes(b"half")
        return folder

    def test_a_stopped_or_failed_drawing_leaves_no_half_film(self):
        folder = self.left("store")

        @contextmanager
        def working(*_args):
            yield folder

        for name, ending, raised in (("stopped", quality.Stopped(), quality.Stopped),
                                     ("failed", [1], quality.QualityError)):
            with self.subTest(name):
                def child(*_args, **_more):
                    (folder / "film.build.mp4").write_bytes(b"half")
                    if isinstance(ending, list):
                        return ending[0]
                    raise ending

                with mock.patch.object(quality_run, "_working", working), \
                        mock.patch.object(quality_film, "_drawn", return_value="doc"), \
                        mock.patch.object(quality_run, "time_limit", return_value=1), \
                        mock.patch.object(quality_run, "run_child", child), self.assertRaises(raised):
                    quality_film.run_film({"store": folder.parent, "video": "v"})
                self.assertFalse((folder / "film.build.mp4").exists())

    def draw(self, folder, child):
        @contextmanager
        def working(*_args):
            yield folder

        with mock.patch.object(quality_run, "_working", working), mock.patch.object(quality_run, "_sweep"), \
                mock.patch.object(quality_film, "_drawn", return_value="doc"), \
                mock.patch.object(quality_run, "time_limit", return_value=1), \
                mock.patch.object(quality_run, "run_child", child):
            quality_film.run_film({"store": folder.parent, "video": "v"})

    def test_a_film_that_is_current_is_not_drawn_again(self):
        folder = self.left("store")
        (folder / "film.mp4").write_bytes(b"good")
        quality_film.write_mark(folder / "film.mp4")
        child = mock.Mock(return_value=0)
        self.draw(folder, child)
        child.assert_not_called()
        self.assertIsNotNone(quality_film.current_film(folder))

    def test_the_mark_of_the_film_there_stands_until_the_new_one_is_whole(self):
        folder = self.left("store")
        (folder / "film.mp4").write_bytes(b"older")
        quality_film.mark_of(folder / "film.mp4").write_text("older code")
        seen = []

        def child(*_args, **_more):
            seen.append(quality_film.mark_of(folder / "film.mp4").is_file())
            raise quality.Stopped()

        with self.assertRaises(quality.Stopped):
            self.draw(folder, child)
        self.assertEqual((seen, quality_film.mark_of(folder / "film.mp4").read_text()), ([True], "older code"))

    def test_what_a_killed_server_left_goes_at_the_next_start_unless_somebody_still_draws_it(self):
        scene, video, drawn = self.left("scenes/s.quality/P2"), self.left("jobs/j/quality"), self.left("jobs/k/quality")
        with mock.patch.object(cast_scanning, "serving_process", return_value=True), mock.patch.object(builds_api, "serving_process", return_value=True), mock.patch.object(restarting, "serving_process", return_value=True), mock.patch.object(server, "serving_process", return_value=True), \
                mock.patch.object(webapp, "SCENES", self.root / "scenes"), \
                mock.patch.object(webapp, "JOBS", self.root / "jobs"), \
                mock.patch.object(request_book, "book"), mock.patch.object(job_line, "scene_builds"), \
                quality_store.hold(drawn):
            restarting.take_up_what_was_left()
        self.assertEqual([(f / "film.build.mp4").exists() for f in (scene, video, drawn)], [False, False, True])


class Joined(unittest.TestCase):
    def test_a_drawing_somebody_has_asked_for_is_not_stopped_by_another_asked_run(self):
        thread = auto_check.CheckThread(lambda: False, start=False)
        jobs, seen = quality_run.Jobs(), []

        def drawing(progress, stop=None):
            if not seen:
                jobs.start("A", lambda progress: None, thread)
                jobs.start("B", lambda progress: None, thread)
                seen.append((stop.is_set(), summary._GivesWay(stop, lambda: True).is_set(), jobs.status("A")["automatic"]))

        jobs.queue("A", drawing, thread)
        thread.step()
        self.assertEqual(seen, [(False, False, False)])


if __name__ == "__main__":
    unittest.main()

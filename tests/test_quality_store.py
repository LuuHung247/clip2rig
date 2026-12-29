"""What a quality store throws away: in the group that just finished something, all
but that one and the one before. Nothing else is guessed about."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clip2rig.interchange import quality, quality_store
from clip2rig.outputs.summary import Summaries

GROUP = {"scope": "all", "members": ["P1"], "smooth": 1.0, "bones": "fixed"}
OTHER = {**GROUP, "smooth": 0.0}
A, B, C, D = (letter * 64 for letter in "abcd")
FILM = ("drawn.json", "film.mp4", "film.mp4.version")
REPORT = ("qa/report.json", "qa/report.md", "qa/sheet_01.jpg", "qa/strip_02.jpg")


class Store(unittest.TestCase):
    def setUp(self):
        made = tempfile.TemporaryDirectory()
        self.addCleanup(made.cleanup)
        self.store = Path(made.name) / "all"
        self.store.mkdir()

    def make(self, sha, *names, group=GROUP, at=None):
        folder = self.store / sha
        folder.mkdir(exist_ok=True)
        if group:
            quality_store.mark(folder, group)
        for name in ("motion.json", *names):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * 10)
            if at is not None:
                os.utime(path, (at, at))
        return folder

    def files(self, sha):
        folder = self.store / sha
        return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name != "made.json")

    def sweep(self, sha, kind, group=GROUP):
        quality_store.sweep(self.store / sha, group, kind)

    def test_the_one_just_finished_and_the_one_before_stay(self):
        for at, sha in enumerate((A, B, C), 1):
            self.make(sha, *FILM, *REPORT, at=at * 100)
        self.sweep(C, "film")
        self.assertEqual(self.files(A), ["motion.json", *REPORT])
        self.assertEqual(self.files(B), sorted(["motion.json", *FILM, *REPORT]))
        self.sweep(C, "qa")
        self.assertFalse((self.store / A).exists())
        self.assertEqual(self.files(C), sorted(["motion.json", *FILM, *REPORT]))

    def test_a_stale_run_that_finishes_last_takes_nothing_of_the_current_data(self):
        self.make(A, *FILM, at=100)
        self.make(B, *FILM, at=200)           # the data as it is
        self.make(C, *FILM, at=300)           # drawn late, of older data
        self.sweep(C, "film")
        self.assertIn("film.mp4", self.files(B))
        self.assertIn("film.mp4", self.files(C))
        self.assertFalse((self.store / A).exists())

    def test_a_late_run_of_older_data_never_takes_the_current_one(self):
        self.make(A, "film.mp4", at=100)      # the current data, filmed before the two others
        self.make(B, "film.mp4", at=200)
        self.make(C, "film.mp4", at=300)
        quality_store.sweep(self.store / C, GROUP, "film", current=A)
        self.assertEqual((self.files(A), self.files(B), self.files(C)),
                         (self.files(C), self.files(C), self.files(C)))

    def test_another_group_of_the_same_store_is_left_alone(self):
        for at, sha in enumerate((A, B, C), 1):
            self.make(sha, *FILM, *REPORT, at=at * 100)
        self.make(D, *FILM, *REPORT, group=OTHER, at=1)
        self.sweep(C, "film")
        self.sweep(C, "qa")
        self.assertEqual(self.files(D), sorted(["motion.json", *FILM, *REPORT]))

    def test_a_document_two_groups_share_waits_for_the_last_of_them(self):
        self.make(A, *FILM, at=100)
        quality_store.mark(self.store / A, OTHER)
        self.make(B, *FILM, at=200)
        self.make(C, *FILM, at=300)
        self.sweep(C, "film")
        self.assertIn("film.mp4", self.files(A))
        for at, sha in enumerate((B, D), 4):
            self.make(sha, *FILM, group=OTHER, at=at * 100)
        self.sweep(D, "film", OTHER)
        self.assertFalse((self.store / A).exists())

    def test_a_folder_without_a_readable_mark_is_never_touched(self):
        self.make(A, *FILM, "film.build.mp4", group=None, at=100)
        self.make(B, *FILM, group=None, at=100)
        (self.store / B / "made.json").write_text("{torn")
        for at, sha in enumerate((C, D), 2):
            self.make(sha, *FILM, at=at * 100)
        self.sweep(D, "film")
        self.assertEqual(len(self.files(A)), 5)
        self.assertIn("film.mp4", self.files(B))

    def test_what_somebody_decided_and_what_the_app_does_not_make_stay(self):
        self.make(A, *REPORT, "review.json", "qa/notes.txt", "extra.md", at=100)
        self.make(B, *REPORT, "review.json", at=200)
        self.make(C, *REPORT, at=300)
        self.make(D, *REPORT, at=400)
        (self.store / "cast.json").write_text("{}")
        self.sweep(D, "qa")
        self.assertEqual(self.files(A), ["extra.md", "qa/notes.txt", "review.json"])
        self.assertEqual(self.files(B), ["review.json"])
        self.assertTrue((self.store / "cast.json").is_file())

    def test_a_drawing_under_way_is_untouched_and_what_an_interrupted_one_left_goes(self):
        for at, sha in enumerate((A, B, C), 1):
            self.make(sha, *FILM, "film.build.mp4", "qa.build.1/report.json", at=at * 100)
        with quality_store.hold(self.store / A):
            self.sweep(C, "film")
            self.assertEqual(len(self.files(A)), 6)
        self.assertNotIn("film.build.mp4", self.files(B))
        self.assertNotIn("film.build.mp4", self.files(C))
        self.sweep(C, "film")
        self.assertFalse((self.store / A).exists())

    def test_a_child_that_outlives_its_server_still_holds_the_folder(self):
        self.make(A, "film.build.mp4")
        self.make(B)
        with quality_store.hold(self.store / A):
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                     pass_fds=quality_store.held())
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.sweep(B, "film")
        self.assertEqual(len(self.files(A)), 2)
        child.kill()
        child.wait()
        self.sweep(B, "film")
        self.assertFalse((self.store / A).exists())
        self.assertEqual(quality_store.held(), ())

    def test_a_folder_that_vanishes_does_not_stop_the_others(self):
        for at, sha in enumerate((A, B, C, D), 1):
            self.make(sha, *FILM, at=at * 100)
        real = quality_store._locked

        def vanished(folder, how):
            if Path(folder).name == A:
                raise FileNotFoundError(folder)
            return real(folder, how)

        with mock.patch.object(quality_store, "_locked", vanished):
            self.sweep(D, "film")
        self.assertFalse((self.store / B).exists())

    def test_a_group_stays_while_the_folder_holds_the_other_file_a_page_asks_for(self):
        self.make(A, *FILM, *REPORT, at=100)              # the newest report of GROUP, shared with OTHER
        quality_store.mark(self.store / A, OTHER)
        for at, sha in enumerate((B, C), 2):
            self.make(sha, *FILM, at=at * 100)
        self.sweep(C, "film")
        self.assertIn(GROUP, quality_store.groups(self.store / A))
        for at, sha in enumerate((B, C), 4):
            self.make(sha, *REPORT, at=at * 100)          # two newer reports: nothing of GROUP asks for A now
        self.sweep(C, "qa")
        self.assertNotIn(GROUP, quality_store.groups(self.store / A))

    def test_the_groups_of_an_earlier_member_list_are_retired_by_the_same_rule(self):
        more = {**GROUP, "members": ["P1", "P2"]}
        self.make(A, *FILM, *REPORT, at=100)
        self.make(B, *FILM, *REPORT, at=200)
        self.make(C, *FILM, *REPORT, group=more, at=300)          # a member was added
        self.make(D, *FILM, *REPORT, group=None, at=1)
        quality_store.sweep(self.store / A, GROUP, "film", ["P1", "P2"])     # a late run of the old list
        self.assertEqual(len(self.files(C)), 8)
        for kind in ("film", "qa"):
            quality_store.sweep(self.store / C, more, kind, ["P1", "P2"])
        self.assertFalse((self.store / A).exists())
        self.assertEqual(self.files(B), sorted(["motion.json", *FILM, *REPORT]))      # the one before
        self.assertEqual(len(self.files(D)), 8)                   # no mark: not ours to judge

    def test_a_hard_link_elsewhere_keeps_its_content(self):
        for at, sha in enumerate((A, B, C), 1):
            self.make(sha, *FILM, at=at * 100)
        other = self.store.parent / "kept.mp4"
        os.link(self.store / A / "film.mp4", other)
        self.sweep(C, "film")
        self.assertEqual(other.read_bytes(), b"x" * 10)

    def test_a_file_that_vanishes_while_it_is_looked_for_is_passed_over(self):
        self.make(A, "film.mp4", "qa/report.json", at=100)
        for name in ("film.mp4", "qa/report.json"):         # found by name, gone when asked about
            path = self.store / B / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to("gone")
        films = Summaries.__new__(Summaries)
        films.films = {}
        self.assertEqual(films._film(self.store, C)["sha"], A)
        self.assertIsNone(quality.previous(self.store / "nothing", "all"))
        (self.store / A / "qa" / "report.json").write_text('{"verdict": "PASS"}')
        self.assertEqual(quality.previous(self.store, "all"), "Passed")


if __name__ == "__main__":
    unittest.main()

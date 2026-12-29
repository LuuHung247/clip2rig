"""A file that is there and cannot be read is not an empty one: nothing read that way is
kept, a decision about a person's word refuses, and what is kept cannot be spoiled."""

import errno
import json
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import webapp, job_records, job_views, anchor_rules, motion_docs, cast_scanning, job_runs
from clip2rig import cast_history, job_cache, product_list, reading
from clip2rig.pose import corrections, head_mark
from clip2rig.tracking import cast, pointing
from tests.test_product_list import SCENE, Base

ONE = "alpha"


@contextmanager
def unreadable(name, code=errno.EIO):
    """Reading a file, or listing a folder, of this name fails."""
    def fails(real):
        def run(path, *args, **kwargs):
            if not isinstance(path, int) and Path(path).name == name:
                raise OSError(code, os.strerror(code), str(path))
            return real(path, *args, **kwargs)
        return run
    with mock.patch.object(Path, "read_text", fails(Path.read_text)), \
            mock.patch.object(os, "listdir", fails(os.listdir)), mock.patch.object(os, "scandir", fails(os.scandir)):
        yield


class Unread(Base):
    def setUp(self):
        super().setUp()
        self.not_here = self.scenes / f"{SCENE}.cast" / "not-here.json"
        self.write(self.not_here, {ONE: [[0, 5]]})

    def job(self):
        return job_records.find_job(ONE)


class NotKept(Unread):
    def after(self, name, code=errno.EIO):
        """The list asked while this cannot be read, then again when it can."""
        self.forget()
        with unreadable(name, code):
            self.answer()
        return self.listed()

    def test_an_answer_file(self):
        self.forget()
        with unreadable("not-here.json", errno.EMFILE):
            self.assertEqual(job_views.said_absent(), {})
        self.assertEqual(job_views.said_absent(), {ONE: {"notHere": [[0, 5]]}})

    def test_a_scene_file(self):
        self.assertEqual(self.after(f"{SCENE}.json")[ONE]["notHere"], [[0, 5]])

    def test_the_folder_of_scenes(self):
        self.assertEqual(self.after("scenes", errno.EMFILE)[ONE]["notHere"], [[0, 5]])

    def test_a_jobs_meta(self):
        self.assertIn(ONE, self.after("meta.json"))

    def test_the_movies_set_aside(self):
        (self.jobs / ONE / "replaced" / "1").mkdir(parents=True)
        (self.jobs / ONE / "replaced" / "1" / "puppet.mp4").write_text("m")
        self.assertTrue(self.after("replaced")[ONE]["puppetSetAside"])

    def old_anchor(self):
        folder = self.jobs / ONE
        self.change(ONE, subjectAnchors=[{"frame": 0, "points": [[5., 5.]]}])
        (folder / "cache").mkdir()
        motion_docs.content_digest(folder / "preview.mp4")
        job_runs.JobCache(folder / "preview.mp4").save_main_subject(0, [0, 0, 10, 10])

    def test_the_stored_digest_of_an_old_anchor(self):
        self.old_anchor()
        self.assertTrue(self.after(job_cache.DIGEST_FILE)[ONE]["subjectAnchors"][0]["auto"])

    def test_the_cache_of_an_old_anchor(self):
        self.old_anchor()
        self.assertTrue(self.after("cache")[ONE]["subjectAnchors"][0]["auto"])

    def test_a_file_that_is_not_there_is_kept_as_such(self):
        self.not_here.unlink()
        self.assertEqual(job_views.said_absent(), {})
        with mock.patch.object(job_views, "read_absent", side_effect=AssertionError("read again")):
            self.assertEqual(job_views.said_absent(), {})


class Decisions(Unread):
    def test_a_persons_not_here_is_a_word(self):
        self.assertEqual(anchor_rules.person_word_about(self.job()), "a person's who-is-who answer")
        self.write(self.not_here, {ONE: [[0, 5, "agent"]]})
        self.assertIsNone(anchor_rules.person_word_about(self.job()))

    def test_nothing_is_decided_on_a_file_that_cannot_be_read(self):
        job = self.job()
        job_views.said_absent()
        for name in ("not-here.json", f"{SCENE}.json", "scenes", "answers.json", "point.json"):
            with self.subTest(name), unreadable(name), self.assertRaises(reading.Unreadable):
                anchor_rules.person_word_about(job)

    def test_where_a_person_said_no_is_not_guessed(self):
        for name in ("not-here.json", "scenes"):
            with self.subTest(name), unreadable(name), self.assertRaises(reading.Unreadable):
                pointing.person_absent(self.scenes, ONE)

    def test_an_unreadable_answer_is_not_written_over(self):
        kept = self.not_here.read_text()
        entry = {"span": [10, 20], "by": "user", "screen": True, "rows": []}
        with unreadable("not-here.json"), self.assertRaises(reading.Unreadable):
            pointing.note_absent(self.not_here.parent, {"id": "beta"}, [entry])
        self.assertEqual(self.not_here.read_text(), kept)

    def test_past_answers_are_not_lost_by_adding_one(self):
        folder = self.scenes / f"{SCENE}.cast"
        cast_history.write(folder, [{"id": "a", "job": ONE, "by": "user"}])
        with unreadable("answers.json"), self.assertRaises(reading.Unreadable):
            cast_history.read(folder)

    def test_a_job_that_cannot_be_read_is_not_a_job_that_is_not_there(self):
        with unreadable("meta.json"), self.assertRaises(reading.Unreadable):
            cast_scanning.job_to_decide_on(ONE)
        self.assertIsNone(cast_scanning.job_to_decide_on("nobody"))

    def test_an_agent_is_refused_in_plain_words(self):
        client = webapp.app.test_client()
        with unreadable("not-here.json"):
            answer = client.put(f"/api/scenes/{SCENE}", headers={"Host": "127.0.0.1"},
                                json={"members": [{"job": "beta", "label": "B"}]})
        self.assertEqual(answer.status_code, 503)
        self.assertIn("not-here.json", answer.get_json()["error"])
        kept = json.loads((self.scenes / f"{SCENE}.json").read_text())
        self.assertEqual(len(kept["members"]), 2)


class Answering(Unread):
    """cast.py: an answer is added to what is stored, never to what could not be read."""

    def setUp(self):
        super().setUp()
        for name in ("alpha", "beta"):
            self.change(name, subjectAnchors=[])

    def deck(self):
        deck = cast.Cast(self.scenes, self.jobs, SCENE, job_records.find_job)
        deck.question = lambda ident: {"job": "beta", "start": 10, "end": 20}
        return deck

    def test_an_answer_after_a_failed_read_keeps_the_others(self):
        deck, kept = self.deck(), self.not_here.read_text()
        with unreadable("not-here.json"), self.assertRaises(reading.Unreadable):
            deck.not_here("q", "user")
        self.assertEqual(self.not_here.read_text(), kept)
        deck.not_here("q", "user")
        self.assertEqual(json.loads(self.not_here.read_text()), {ONE: [[0, 5]], "beta": [[10, 20]]})

    def test_nothing_is_written_over_a_damaged_file_of_answers(self):
        deck = self.deck()
        picked = self.not_here.with_name("picked.json")
        anchor = {"frame": 3, "points": [[1, 1]]}
        for path, write in ((self.not_here, lambda: deck.not_here("q", "user")),
                            (picked, lambda: deck.note_picked("beta", anchor, [[0, 5]])),
                            (self.not_here.with_name("answers.json"),
                             lambda: cast_history.add(deck.folder, {"id": "a"})),
                            (self.not_here.with_name("point.json"),
                             lambda: pointing.mark(deck.folder, ["a"], "applied"))):
            with self.subTest(path.name):
                path.write_text('{"half')
                with self.assertRaises(reading.Damaged) as raised:
                    write()
                self.assertIn(f"{SCENE}.cast/{path.name}", str(raised.exception))
                self.assertEqual(path.read_text(), '{"half')

    def test_a_persons_mark_stands_and_the_damaged_file_is_left(self):
        self.not_here.write_text("[1]")
        with self.assertLogs("clip2rig.tracking.cast", "WARNING"):
            cast.clear_not_here(self.not_here.parent, ONE, [1])
        self.assertEqual(self.not_here.read_text(), "[1]")


class Damage(Unread):
    """A damaged file of answers stops the decisions about its own scene, and no list."""

    def setUp(self):
        super().setUp()
        self.not_here.write_text('{"half')

    def test_its_members_are_refused_by_name_and_others_are_not(self):
        with self.assertRaises(reading.Damaged) as raised:
            anchor_rules.person_word_about(self.job())
        self.assertIn("not-here.json", str(raised.exception))
        with self.assertRaises(reading.Damaged):
            pointing.person_absent(self.scenes, ONE)
        self.assertEqual(pointing.person_absent(self.scenes, "gamma"), [])
        self.assertEqual(pointing.open_spans(self.scenes, job_records.find_job("gamma")), [])
        self.assertIsNone(anchor_rules.person_word_about(job_records.find_job("gamma")))

    def test_the_list_answers_with_the_other_scenes(self):
        other = "d" * 32
        self.write(self.scenes / f"{other}.json", {"id": other, "name": "m", "members": [{"id": "P1", "job": "gamma"}]})
        self.write(self.scenes / f"{other}.cast" / "not-here.json", {"gamma": [[1, 2]]})
        found = self.listed()
        self.assertEqual(found["gamma"]["notHere"], [[1, 2]])
        self.assertIn("alpha", found)

    def test_a_damaged_head_mark_file_leaves_the_list_and_refuses_the_change(self):
        path = self.jobs / ONE / head_mark.FILE
        path.write_text('{"half')
        self.assertIn(ONE, self.listed())
        with self.assertRaises(reading.Damaged):
            head_mark.load(self.jobs / ONE)
        (self.jobs / ONE / "corrections.json").write_text('{"half')
        with self.assertRaises(reading.Damaged):
            corrections.load(self.jobs / ONE)

    def test_a_partner_whose_marks_cannot_be_read_still_refuses(self):
        (self.jobs / "beta" / "meta.json").write_text('{"half')
        with self.assertRaises(reading.Unreadable):
            anchor_rules.partners_anchors(self.job())


class Unspoiled(Unread):
    def test_what_a_caller_changes_does_not_reach_the_next_one(self):
        for _ in range(2):      # the one that read the files, and one answered from what is kept
            said = job_views.said_absent()
            said[ONE]["notHere"][0][0] = 99
            said.clear()
        self.assertEqual(job_views.said_absent(), {ONE: {"notHere": [[0, 5]]}})
        self.change(ONE, stages=[{"name": "s", "count": [1, 2]}])
        for _ in range(2):
            with webapp.app.app_context():
                found = {item["id"]: item for item in job_views.list_products()["products"]}
            found[ONE]["stages"][0]["count"][0] = 99
        self.assertEqual(self.listed()[ONE]["stages"][0]["count"], [1, 2])


class Order(Unread):
    def test_the_set_aside_movies_are_stamped_before_they_are_listed(self):
        replaced = self.jobs / ONE / "replaced"
        replaced.mkdir()
        done = []
        stamp, names = product_list.stamp, reading.names

        def stamping(path):
            if Path(path) == replaced:
                done.append("stamp")
            return stamp(path)

        def listing(path):
            if Path(path) == replaced:
                done.append("list")
            return names(path)

        with mock.patch.object(product_list, "stamp", stamping), mock.patch.object(reading, "names", listing):
            self.answer()
        self.assertEqual(done[0], "stamp", done)
        self.assertIn("list", done)


if __name__ == "__main__":
    unittest.main()

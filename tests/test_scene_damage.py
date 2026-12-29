"""A scene file that cannot be read is named, and the jobs it may hold are told."""

import json
import unittest
from unittest import mock
from urllib.parse import unquote

import server
from clip2rig.web import job_records, job_line, run_files
from clip2rig import atomic, scenes
from tests.test_interchange_api import HOST, SCENE, Base

BROKEN = "c" * 32
OTHER = "d" * 32


class Damaged(Base):
    def broken(self, text, name=BROKEN):
        (self.scenes / f"{name}.json").write_text(text)

    def naming(self, job):
        """A file whose member list is whole but which no longer parses."""
        self.broken('{"id": "x", "members": [{"id": "P1", "job": "%s"}]' % job)

    def test_the_list_names_the_file_and_keeps_the_others(self):
        self.broken("{")
        data = self.get("scenes").get_json()
        self.assertEqual(data["broken"], [f"{BROKEN}.json"])
        self.assertEqual([s["id"] for s in data["scenes"]], [SCENE])

    def test_opening_it_names_the_file(self):
        self.broken("{}")
        for path in (f"scenes/{BROKEN}", f"scenes/{BROKEN}/members/P1/rig", f"scenes/{BROKEN}/motion/export?format=moho"):
            response = self.get(path)
            self.assertEqual(response.status_code, 500, path)
            self.assertIn(f"{BROKEN}.json", response.get_json()["error"], path)

    def test_every_job_is_told_the_file_and_where_it_is(self):
        # A label with a bracket, and a file that names one job only: whose it is cannot be trusted.
        self.broken('{"members": [{"label": "clip [1080p].mp4", "job": "alpha"}], "x"')
        for job in ("alpha", "beta"):
            warned = unquote(self.get(f"videos/{job}/motion/export?format=people").headers["X-Export-Warning"])
            self.assertIn(f"{BROKEN}.json", warned)
            self.assertIn(str(self.scenes), warned)
            self.assertIn("sceneWarning", self.get(f"videos/{job}").get_json())

    def test_the_moho_download_of_a_job_says_it_too(self):
        self.broken("{")
        response = self.get("videos/alpha/moho")
        self.assertEqual(response.status_code, 200, response.data[:300])
        self.assertIn(f"{BROKEN}.json", unquote(response.headers["X-Export-Warning"]))

    def test_a_moho_file_with_bones_only_says_its_guesses_in_the_header(self):
        with mock.patch.object(run_files, "moho_comment", return_value="Rig. P1 elbow 8-15"):
            said = unquote(self.get("videos/alpha/moho?vector=0").headers["X-Export-Warning"])
            self.assertEqual(said, "P1 elbow 8-15")
            self.assertNotIn("X-Export-Warning", self.get("videos/alpha/moho").headers)

    def test_nothing_is_said_when_every_file_reads(self):
        self.assertNotIn("sceneWarning", self.get("videos/alpha").get_json())
        self.assertNotIn("X-Export-Warning", self.get("videos/alpha/moho").headers)

    def test_a_file_without_a_name_or_a_member_is_broken_not_a_server_error(self):
        for text in ('{"id": "%s", "members": [{"id": "P1", "job": "alpha"}]}' % BROKEN,
                     '{"name": "x", "members": [{"id": "P1", "job": "alpha"}]}',
                     '{"id": "%s", "name": "x", "members": []}' % BROKEN):
            self.broken(text)
            data = self.get("scenes")
            self.assertEqual(data.status_code, 200, text)
            self.assertEqual(data.get_json()["broken"], [f"{BROKEN}.json"], text)

    def test_the_folder_is_named_from_the_project_not_from_where_it_runs(self):
        self.broken("{")
        with mock.patch.object(scenes, "PROJECT", self.root):
            said = scenes.damage_warning(self.scenes)
        self.assertIn(" in scenes ", said)
        self.assertNotIn(str(self.root), said)

    def test_a_stored_file_is_readable_by_the_host_user(self):
        path = self.root / "a.json"
        atomic.write_text(path, "1")
        self.assertEqual(path.stat().st_mode & 0o777, 0o644)

    def test_the_job_meta_is_not_written_in_place(self):
        meta = self.jobs / "alpha" / "meta.json"
        meta.write_text("old")
        job = {"id": "alpha", "name": "a.mp4"}
        with mock.patch.object(job_records, "location", lambda _job: self.jobs / "alpha"), \
                mock.patch("os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            job_records.save_meta(job)
        self.assertEqual(meta.read_text(), "old")

    def test_the_data_is_on_the_disk_before_the_name_changes(self):
        order = []
        with mock.patch("os.fsync", lambda *_: order.append("fsync")), \
                mock.patch("os.replace", lambda *_: order.append("replace")):
            atomic.write_text(self.root / "a.json", "1")
        self.assertEqual(order, ["fsync", "replace"])

    def test_a_scene_is_stored_whole_or_not_at_all(self):
        jobs = {"alpha": {"status": "complete", "media": {"frameCount": 1}}}
        before = sorted(self.scenes.iterdir())
        with mock.patch("os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            scenes.create_scene(self.scenes, "new", [{"job": "alpha"}], jobs.get)
        self.assertEqual(sorted(self.scenes.iterdir()), before)

    def test_a_re_run_is_answered_with_the_warning(self):
        self.naming("alpha")
        with mock.patch.object(job_line, "executor"), mock.patch.object(job_records, "location", lambda job: self.jobs / job["id"]):
            response = self.client.post("/api/videos/alpha/track", json={"mode": "human"}, headers=HOST)
        self.assertEqual(response.status_code, 202, response.data[:300])
        self.assertIn(f"{BROKEN}.json", response.get_json()["sceneWarning"])

    def test_the_command_line_warns(self):
        import contextlib
        import io

        from tools import motion as cli
        self.naming("alpha")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(cli, "report_quality"):
            cli.main(["export", "alpha", "--format", "people", "--out", str(self.root / "o.json")])
        self.assertIn(f"{BROKEN}.json", errors.getvalue())


if __name__ == "__main__":
    unittest.main()

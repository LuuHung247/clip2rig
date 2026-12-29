"""Server side of a browser trial: videos not yet run, short warnings, faults in words, download names."""

import unittest
from unittest import mock

import server
from clip2rig.web import job_records, video_api
from clip2rig.interchange import quality
from clip2rig.motion import guess
from tests.test_interchange_api import HOST, MEDIA, Base
from tests.test_quality_gate import Gate, finding


class NotYetRun(Base):
    def test_an_uploaded_video_is_listed_and_opens_after_a_restart(self):
        folder = self.jobs / "fresh"
        folder.mkdir()
        (folder / "preview.mp4").write_bytes(b"video")
        job_records.save_meta({"id": "fresh", "name": "moi.mp4", "media": MEDIA})
        listed = {item["id"]: item for item in self.get("products").get_json()["products"]}
        self.assertEqual(listed["fresh"]["status"], "ready")
        self.assertEqual(self.get("videos/fresh").get_json()["status"], "ready")
        self.assertEqual(self.client.get("/api/videos/fresh/rig", headers=HOST).status_code, 404)

    def test_preparing_stores_what_is_needed_to_list_it(self):
        folder = self.jobs / "fresh"
        folder.mkdir()
        (folder / "original").write_bytes(b"x")
        job = {"id": "fresh", "name": "moi.mp4", "status": "preparing", "progress": 0}

        def made(_source, _digest, output, *_rest):
            output.write_bytes(b"video")
            return MEDIA, False

        with mock.patch.object(video_api, "prepare_shared", made), mock.patch.object(video_api, "preview_mark", lambda _p: {}):
            video_api.prepare(job, mock.Mock(snapshot=lambda: []))
        with mock.patch.dict(job_records.jobs, {}, clear=True):
            self.assertEqual(job_records.disk_job("fresh")["status"], "ready")


class Guesses(unittest.TestCase):
    def test_the_warning_is_short_counts_frames_from_one_and_keeps_the_list_apart(self):
        words = guess.summary([("P1", "elbow", 0, 1), ("P1", "knee", 8, 16)])
        head, listed, rest = words.split("\n")
        self.assertIn("2 guessed stretches", head)
        self.assertLess(len(head), 130)
        self.assertEqual(listed, "Each range: P1 elbow 1; P1 knee 9-16.")
        self.assertEqual(rest, "")


class JointWords(unittest.TestCase):
    def test_the_list_names_joints_in_words(self):
        words = guess.summary([("P1", "hips", 0, 1), ("P1", "wrist_R", 0, 2), ("P1", "knee_L", 3, 4), ("P1", "tail", 0, 1)])
        self.assertIn("P1 hips 1; P1 right wrist 1-2; P1 left knee 4; P1 tail 1.", words)


class Names(Base):
    def test_each_bone_mode_has_its_own_moho_name(self):
        names = [self.get(f"videos/alpha/motion/export?format=moho{query}").headers["Content-Disposition"]
                 for query in ("", "&bones=fixed", "&fixed=0")]
        self.assertEqual(len(set(names)), 3, names)


class Faults(Gate):
    def test_a_finding_says_what_is_wrong_not_what_would_pass(self):
        self.found = [finding("flicker_on")]
        found = self.check()["findings"][0]
        self.assertEqual(found["fault"], quality.FAULTS["flicker_on"])

    def test_every_finding_code_has_words(self):
        from tools.rig_qa import GATE
        codes = {code for names, _rule in GATE.values() for code in names}
        self.assertEqual(codes - set(quality.FAULTS), set())


if __name__ == "__main__":
    unittest.main()

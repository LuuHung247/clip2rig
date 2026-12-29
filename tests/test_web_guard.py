"""What a page of another site or port may do through the browser of the person: nothing."""

import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import job_line, job_records, video_api, webapp

HOST = {"Host": "127.0.0.1:5173"}
OWN = {**HOST, "Origin": "http://127.0.0.1:5173", "Sec-Fetch-Site": "same-origin"}
FOREIGN = ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": "http://127.0.0.1:3000"},
           {"Origin": "http://localhost:5173"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"})


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.jobs = Path(temp.name) / "jobs"
        self.jobs.mkdir()
        for owner, name, value in ((webapp, "JOBS", self.jobs), (webapp, "SCENES", self.jobs.parent / "scenes"),
                                   (job_records, "jobs", {}), (job_line, "intake", mock.Mock())):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()

    def upload(self, **headers):
        return self.client.post("/api/videos", data=b"film", headers={**HOST, "Content-Type": "text/plain", **headers})

    def test_no_route_that_changes_anything_takes_a_request_of_another_page(self):
        changing = [(method, re.sub(r"<[^>]+>", "x", rule.rule)) for rule in webapp.app.url_map.iter_rules()
                    for method in rule.methods - {"GET", "HEAD", "OPTIONS"}]
        self.assertGreater(len(changing), 30)
        # nothing else may see the request first: later checks already write
        self.assertEqual(webapp.app.before_request_funcs[None][0].__name__, "own_page_only")
        for headers in FOREIGN:
            for method, path in changing:
                with self.subTest(f"{method} {path}", **headers):
                    answer = self.client.open(path, method=method, headers={**HOST, **headers})
                    self.assertEqual(answer.status_code, 403)
        self.assertEqual(list(self.jobs.iterdir()), [])

    def test_the_own_page_and_a_program_upload(self):
        self.assertEqual(self.upload(**OWN).status_code, 202)
        self.assertEqual(self.upload(**{"Sec-Fetch-Site": "none"}).status_code, 202)
        self.assertEqual(self.upload().status_code, 202)

    def test_no_upload_is_taken_when_the_disk_is_nearly_full(self):
        with mock.patch.object(video_api.upload_input, "room", return_value=3):
            answer = self.upload()
        self.assertEqual((answer.status_code, list(self.jobs.iterdir())), (507, []))
        self.assertIn("disk is nearly full", answer.get_json()["error"])

    def test_no_page_may_be_framed_nor_an_answer_be_taken_for_another_type(self):
        for path in ("/api/health", "/outputs", "/nothing"):
            headers = self.client.get(path, headers=HOST).headers
            self.assertEqual((headers["Content-Security-Policy"], headers["X-Content-Type-Options"]),
                             ("frame-ancestors 'none'", "nosniff"), path)
        config = (webapp.ROOT / "ui" / "vite.config.ts").read_text(encoding="utf-8")
        self.assertEqual(config.count("frame-ancestors 'none'"), 1)
        self.assertEqual(len(re.findall(r"\bheaders\b[,} ]", config)), 3)

    def test_an_id_with_a_line_break_is_none(self):
        self.assertIsNone(webapp.SAFE_ID.match("a\n"))


if __name__ == "__main__":
    unittest.main()

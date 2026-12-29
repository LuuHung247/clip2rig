"""Ids in addresses and bodies become folder names: none of them may lead out of the stores."""

import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

import server
from clip2rig.web import webapp

LEAD_OUT = ("..", "%2e%2e", "..%2foutside", "%2e%2e%2foutside", ".", "a%0a", "a%00b", "x" * 300)
OPENS = {"open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.rename", "os.rmdir", "shutil.rmtree"}
touched, watching = [], []


def watch(event, args):      # an audit hook cannot be taken off again, so it is switched
    if watching and event in OPENS and args:
        note(args[0])


def note(path):
    if isinstance(path, (str, os.PathLike)) and (".." in Path(path).parts or "outside" in str(path)):
        touched.append(str(path))


sys.addaudithook(watch)


class IdsInPaths(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root, self.client = Path(temp.name), server.webapp.app.test_client()
        for name in ("jobs", "scenes", "outside"):
            (root / name).mkdir()
        for name in ("meta.json", "rig.json", "camera.json", "preview.mp4"):
            (root / "outside" / name).write_text("{}")
        real = os.stat

        def stat(path, *args, **options):
            if watching:
                note(path)
            return real(path, *args, **options)

        for patch in (mock.patch.object(webapp, "JOBS", root / "jobs"), mock.patch.object(webapp, "SCENES", root / "scenes"),
                      mock.patch("os.stat", stat)):
            patch.start()
            self.addCleanup(patch.stop)

    def ask(self, method, address, body=None):
        touched.clear()
        watching.append(1)
        try:
            code = self.client.open(address, method=method, json=body, headers={"Host": "localhost:5173"}).status_code
        finally:
            watching.clear()
        self.assertEqual(touched, [], (method, address, body))
        return code

    def test_no_address_leads_out(self):
        asked = 0
        for rule in webapp.app.url_map.iter_rules():
            if not rule.arguments:
                continue
            for given in LEAD_OUT:
                address = re.sub(r"<(?:(\w+)(?:\([^)]*\))?:)?\w+>", lambda part: "1" if part[1] == "int" else given, rule.rule)
                for method in rule.methods - {"HEAD", "OPTIONS"}:
                    with self.subTest(method=method, address=address):
                        self.assertGreaterEqual(self.ask(method, address, None if method == "GET" else {}), 400)
                        asked += 1
        self.assertGreater(asked, 500)

    def test_no_job_id_in_a_body_leads_out(self):
        for job in ("../outside", "..", ["../outside"], {"a": 1}):
            members = [{"job": job, "label": "Ann"}, {"job": job, "label": "Ben"}]
            for body in ({"name": "x", "members": members}, {"video": job}, {"job": job}, {"id": job}):
                for rule in webapp.app.url_map.iter_rules():
                    if "POST" in rule.methods and not rule.arguments and rule.rule != "/api/videos":     # its body is the video
                        with self.subTest(address=rule.rule, body=body):
                            self.assertGreaterEqual(self.ask("POST", rule.rule, body), 400)


if __name__ == "__main__":
    unittest.main()

"""Motion export through the API, the CLI, rigctl and the MCP tool."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig.web import webapp, job_records, run_files
from clip2rig.camera import schema as camera_schema
from clip2rig.interchange.readback import Report
from clip2rig.interchange import schema, service
from clip2rig.interchange.export import moho, motion_json
from tests.test_camera_export import read_project
from tests.test_interchange_moho import COUNT, HEIGHT, WIDTH, bone_layers, camera, motion
from tools import motion as cli, rig_mcp, rig_mcp_server, rig_mcp_results

HOST = {"Host": "127.0.0.1"}
SCENE = "a" * 32
MEDIA = {"width": WIDTH, "height": HEIGHT, "fps": 24., "frameCount": COUNT}


def adapter(key, carries, calls):
    def export(doc, output):
        calls.append(doc)
        output.write_text(str(len(doc["characters"])))
        return output
    return mock.Mock(FORMAT={"key": key, "label": key, "extension": f".{key}", "description": "d",
                             "carries": carries}, export=export)


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        for job_id, size, x in (("alpha", 1., 600), ("beta", .7, 1200)):
            (self.jobs / job_id).mkdir(parents=True)
            (self.jobs / job_id / "rig.json").write_text(json.dumps(motion(size, x, fixed=False)))
        self.scenes.mkdir()
        (self.scenes / f"{SCENE}.json").write_text(json.dumps({"id": SCENE, "name": "Zoë & Björn", "members": [
            {"id": "P1", "job": "alpha", "label": "Zoë"}, {"id": "P2", "job": "beta", "label": "Björn"}]}))
        self.calls = []
        adapters = {m.FORMAT["key"]: m for m in (
            moho, motion_json, adapter("people", ("characters",), self.calls), adapter("cam", ("camera",), self.calls))}
        memory = {j: {"id": j, "name": f"{j}.mp4", "status": "complete", "media": MEDIA} for j in ("alpha", "beta")}
        for patch in (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                      mock.patch.dict(job_records.jobs, memory, clear=True),
                      mock.patch.object(service, "registry", lambda: adapters),
                      # The stand-in formats write placeholder files; reading back is test_export_service's job.
                      mock.patch.object(service.readback, "verify", lambda *_: Report("fake", 0, 0, 0, 0, 0)),
                      mock.patch.object(cli, "JOBS", self.jobs), mock.patch.object(cli, "SCENES", self.scenes)):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()

    def get(self, path):
        response = self.client.get("/api/" + path, headers=HOST)
        self.addCleanup(response.close)
        return response

    def solve(self, job="alpha"):
        camera_schema.save(camera(), self.jobs / job / "camera.json")

    def touch(self, path):
        stamp = path.stat().st_mtime_ns + 10**9
        os.utime(path, ns=(stamp, stamp))

    def saved(self, response):
        self.assertEqual(response.status_code, 200, response.data[:300])
        path = self.root / "download"
        path.write_bytes(response.data)
        return path


class ApiTests(Base):
    def test_job_export_is_one_character_in_moho(self):
        response = self.get("videos/alpha/motion/export?format=moho")
        layers = bone_layers(read_project(self.saved(response)))
        self.assertEqual(len(layers), 1)
        self.assertIn("alpha-motion-unchecked.moho", response.headers["Content-Disposition"])

    def test_scene_export_holds_every_member_in_one_file(self):
        project = read_project(self.saved(self.get(f"scenes/{SCENE}/motion/export?format=moho")))
        self.assertEqual([l["name"] for l in bone_layers(project)], ["Zoë", "Björn"])

    def test_scene_export_of_one_member_is_named_after_the_person(self):
        response = self.get(f"scenes/{SCENE}/motion/export?format=json&member=P2")
        doc = schema.load(self.saved(response))
        self.assertEqual([(c["id"], c["label"]) for c in doc["characters"]], [("P2", "Björn")])
        self.assertIn("Bj%C3%B6rn-motion-unchecked.json", response.headers["Content-Disposition"])
        self.assertEqual(len(schema.load(self.saved(self.get(f"scenes/{SCENE}/motion/export?format=json")))["characters"]), 2)
        self.assertEqual(self.get(f"scenes/{SCENE}/motion/export?format=json&member=P9").status_code, 404)

    def test_formats_say_whether_there_is_a_camera_and_which_shots_hold_still(self):
        view = self.get("videos/alpha/motion/formats").json
        self.assertEqual((view["hasCamera"], view["stillShots"]), (False, []))
        self.assertIn("moho", [f["key"] for f in view["formats"]])
        self.solve()
        view = self.get(f"scenes/{SCENE}/motion/formats").json
        self.assertTrue(view["hasCamera"])
        self.assertEqual(view["stillShots"], [{"shot": 1, "kind": "failed", "start": 6, "end": 12}])

    def test_camera_is_included_when_solved_and_can_be_left_out(self):
        self.solve("beta")       # a scene shares one camera
        document = lambda query: schema.load(self.saved(self.get(f"videos/alpha/motion/export?format=json{query}")))  # noqa: E731
        self.assertIsNotNone(document("")["camera"])
        self.assertIsNone(document("&camera=0")["camera"])

    def test_fixed_and_measured_bones(self):
        for query, expected in (("", "foreshortened"), ("&fixed=0", "measured"), ("&fixed=1&smooth=0", "foreshortened")):
            doc = schema.load(self.saved(self.get(f"videos/alpha/motion/export?format=json{query}")))
            self.assertEqual(doc["characters"][0]["boneLengths"], expected, query)

    def test_preview_and_moho_download_foreshorten_unless_asked(self):
        def rig(query):
            data = json.loads(self.saved(self.get(f"videos/alpha/rig{query}")).read_text())
            return "foreshortened" if "lengthFactors" in data["frames"][0] else \
                "fixed" if "referenceLengths" in data else "measured"
        for query, expected in (("", "foreshortened"), ("?fixed=1", "fixed"), ("?fixed=0", "measured"),
                                ("?bones=fixed", "fixed"), ("?bones=measured&fixed=1", "measured"), ("", "foreshortened")):
            self.assertEqual(rig(query), expected, query)
        (self.jobs / "alpha" / "skeleton.moho").write_bytes(b"measured")  # served as is without pose quality
        for query, name in (("", "-foreshortened-bones"), ("?fixed=1", "-fixed-bones"), ("?fixed=0", "-bones"),
                            ("?bones=foreshortened", "-foreshortened-bones")):
            response = self.get(f"videos/alpha/moho{query}")
            self.assertEqual(response.status_code, 200, response.data[:300])
            self.assertIn(f"alpha{name}-unchecked.moho", response.headers.get("Content-Disposition", ""), query)
        self.assertEqual(self.get("videos/alpha/rig?bones=rubber").status_code, 400)
        document = lambda query: schema.load(self.saved(self.get(f"videos/alpha/motion/export?format=json{query}")))  # noqa: E731
        self.assertEqual(document("&bones=fixed")["characters"][0]["boneLengths"], "fixed")

    def test_what_a_format_cannot_hold_is_refused_in_vietnamese(self):
        for query, code in (("format=xyz", 400), ("format=moho&camera=1", 409), ("format=cam", 409),
                            ("format=moho&camera=x", 400), ("", 400)):
            response = self.get(f"videos/alpha/motion/export?{query}")
            self.assertEqual(response.status_code, code, query)
            self.assertTrue(response.json["error"], query)
        self.solve()
        response = self.get("videos/alpha/motion/export?format=people&camera=1")
        self.assertEqual(response.status_code, 400)
        self.assertIn("cannot hold a camera", response.json["error"])
        self.assertEqual(self.calls, [])
        self.saved(self.get("videos/alpha/motion/export?format=people"))     # default: without it
        self.assertIsNone(self.calls[-1]["camera"])
        self.assertEqual(self.get("videos/alpha/motion/export?format=cam&camera=0").status_code, 400)

    def test_unknown_ids_are_404(self):
        for path in ("videos/nobody/motion/formats", "videos/nobody/motion/export?format=moho",
                     f"scenes/{'b' * 32}/motion/export?format=moho", "scenes/../motion/formats"):
            self.assertEqual(self.get(path).status_code, 404, path)

    def test_export_is_cached_until_an_input_an_option_or_the_version_changes(self):
        url = f"scenes/{SCENE}/motion/export?format=people"
        def built(path=url):
            self.saved(self.get(path))
            return len(self.calls)
        self.assertEqual([built(), built()], [1, 1])
        self.assertEqual([built(url + "&smooth=0"), built()], [2, 2])
        self.touch(self.jobs / "beta" / "rig.json")
        self.assertEqual([built(), built()], [3, 3])
        self.solve()
        self.assertEqual(built(), 4)
        self.touch(self.jobs / "alpha" / "camera.json")
        self.assertEqual(built(), 5)
        with mock.patch.object(run_files, "MOTION_VERSION", "motion-next"):
            self.assertEqual(built(), 6)
        with mock.patch.object(service.camera_service, "exporter_version", return_value="edited"):
            self.assertEqual(built(), 7)


class CliTests(Base):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(list(argv))
        return out.getvalue()

    def test_an_edited_motion_json_converts_without_job_or_server(self):
        source = self.root / "a.motion.json"
        self.run_cli("export", SCENE, "--format", "json", "--out", str(source))
        doc = json.loads(source.read_text())
        doc["characters"][0]["label"] = "Renamed by hand"
        source.write_text(json.dumps(doc))
        with mock.patch.object(cli, "JOBS", self.root / "none"), mock.patch.object(cli, "SCENES", self.root / "none"):
            self.run_cli("export", str(source), "--format", "moho")
        self.assertEqual(bone_layers(read_project(self.root / "a.moho"))[0]["name"], "Renamed by hand")

    def test_job_export_with_and_without_camera(self):
        self.solve()
        out = self.root / "a.json"
        said = self.run_cli("export", "alpha", "--format", "json", "--out", str(out))
        self.assertIsNotNone(schema.load(out)["camera"])
        self.assertIn("Shot 2", said)          # the failed shot holds a still camera
        self.run_cli("export", "alpha", "--format", "json", "--out", str(out), "--no-camera")
        self.assertIsNone(schema.load(out)["camera"])

    def test_formats_lists_keys_and_bad_input_exits_with_a_message(self):
        self.assertIn("moho", self.run_cli("formats"))
        for argv in (("export", "nobody", "--format", "moho"), ("export", "alpha", "--format", "xyz")):
            with self.assertRaises(SystemExit) as raised:
                self.run_cli(*argv)
            self.assertTrue(str(raised.exception))


class ClientTests(unittest.TestCase):
    def test_mcp_and_rigctl_ask_the_api(self):
        asked, quality_asked = [], []
        def call(url, *args, **kwargs):
            if "/motion/quality" in url:
                quality_asked.append(url)
                return {"verdict": "UNCHECKED", "label": "not checked"}
            asked.append(url)
            return b"data"
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(rig_mcp_server, "call", call):
            out = Path(folder) / "a.moho"
            rig_mcp_results.rig_motion_export(format="moho", out=str(out), scene=SCENE, camera=False)
            rig_mcp_results.rig_motion_export(format="moho", out=str(out), job="alpha")
            self.assertEqual(out.read_bytes(), b"data")
            said = json.loads(rig_mcp_results.rig_motion_export(format="moho", out=str(out), job="alpha")[0]["text"])
            self.assertEqual((said["verdict"], json.loads(Path(said["quality_file"]).read_text())["label"]),
                             ("UNCHECKED", "not checked"))
            asked.pop()
        self.assertEqual(asked, [f"/api/scenes/{SCENE}/motion/export?format=moho&fixed=1&smooth=2&camera=0",
                                 "/api/videos/alpha/motion/export?format=moho&fixed=1&smooth=2"])
        self.assertIn("rig_motion_export", rig_mcp.TOOLS)
        from tools import rigctl, rigctl_server
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(rigctl_server, "call", call), \
                contextlib.redirect_stdout(io.StringIO()) as said, \
                mock.patch("sys.argv", ["rigctl.py", "motion-export", SCENE, "--scene", "--format", "moho",
                                        "--out", str(Path(folder) / "b.moho"), "--stretch"]):
            rigctl.main()
            self.assertIn("UNCHECKED", said.getvalue())
        self.assertEqual(asked[-1], f"/api/scenes/{SCENE}/motion/export?format=moho&fixed=0&smooth=2")


if __name__ == "__main__":
    unittest.main()

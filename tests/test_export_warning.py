"""A guessed head size is told to the user; a stored motion.json takes the measured one from its job."""

import contextlib
import io
import json
import tempfile
import unittest
from unittest import mock
from urllib.parse import unquote
from zipfile import ZipFile

import numpy as np

from clip2rig.pose import head_point
from clip2rig.interchange import build, quality, readback, schema, service
from clip2rig.interchange.export import figure
from tests import export_samples
from tests.export_case import Case
from tests.test_interchange_api import Base
from tools import rig_mcp_server, rig_mcp_results


def guessed(count=None):
    """The sample document with a head centre on its first person and no head size."""
    doc = export_samples.document(with_camera=False)
    first, *others = doc["characters"]
    centre = (np.asarray(first["positions"]["neck"]) + [0, .1]).tolist()
    return schema.validate({**doc, "characters": [
        {**{k: v for k, v in first.items() if k != "headRadius"}, "headCenter": centre}, *others]})


class Told(Case):
    def test_the_formats_with_a_head_circle_name_the_person_in_the_file(self):
        doc = guessed()
        warning = figure.head_warning(doc)
        self.assertIn("P1 (Zoë)", warning)
        self.assertNotIn("P2", warning)
        texts = {}
        for key in figure.DRAWS_HEAD:
            path = self.write(key, doc)
            readback.verify(self.expect(key, doc), key, path)
            if key == "moho":
                with ZipFile(path) as archive:
                    texts[key] = json.loads(archive.read("Project.mohoproj"))["comment"]
            elif key == "gltf":
                data = path.read_bytes()
                texts[key] = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])["asset"]["extras"]["warning"]
            else:
                texts[key] = path.read_text(encoding="utf-8").split("\n")[0]
        self.assertIn(warning, texts["moho"])
        self.assertIn(warning, texts["gltf"])
        self.assertIn("P1 (Zoe)", texts["aftereffects"])

    def test_a_measured_size_needs_no_warning(self):
        self.assertEqual(figure.head_warning(export_samples.document(with_camera=False)), "")


class Downloaded(Base):
    def test_the_download_and_the_command_line_say_so(self):
        doc = guessed()
        with mock.patch.object(service, "export_document", lambda *_a: doc):
            response = self.get("videos/alpha/motion/export?format=moho")
            again = self.get("videos/alpha/motion/export?format=moho")      # served from the cache
        for got in (response, again):
            self.assertEqual(unquote(got.headers["X-Export-Warning"]), figure.head_warning(doc))
        plain = self.get("videos/beta/motion/export?format=moho")
        self.assertNotIn("X-Export-Warning", plain.headers)
        source = self.root / "old.motion.json"
        source.write_text(json.dumps(doc), encoding="utf-8")
        from tools import motion as cli
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            cli.main(["export", str(source), "--format", "moho", "--out", str(self.root / "o.moho")])
        self.assertIn(figure.head_warning(doc), errors.getvalue())


class Mcp(unittest.TestCase):
    def test_the_tool_result_carries_the_warning(self):
        class Response(io.BytesIO):
            headers = {"X-Export-Warning": "Zo%C3%AB%E2%80%99s"}
        def answer(request, **_kwargs):
            if "/motion/quality" in request.full_url:
                return Response(json.dumps({"verdict": "UNCHECKED", "label": "not checked"}).encode())
            return Response(b"data")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(rig_mcp_server, "urlopen", answer):
            said = rig_mcp_results.rig_motion_export(format="moho", out=f"{folder}/a.moho", job="alpha")
        self.assertEqual(json.loads(said[0]["text"])["warning"], "Zoë’s")

    def test_so_does_the_camera_export(self):
        class Response(io.BytesIO):
            headers = {"X-Export-Warning": "GPU%20full"}

        def answer(request, timeout=None):
            return Response(b'{"verdict": "LOOK", "label": "l"}' if "quality" in request.full_url else b"camera")

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(rig_mcp_server, "urlopen", answer):
            said = rig_mcp_results.rig_camera_export("alpha", "csv", f"{folder}/a.csv")
        self.assertEqual(json.loads(said[0]["text"])["warning"], "GPU full")


def served(left, radius=40.):
    data = export_samples.motion(1920, 1080, 24., "foreshortened", left)
    frames = [{**f, "headOffset": [0., -60.], "headRadius": radius} for f in data["frames"]]
    return {**data, "frames": frames}


class FromItsJob(Case):
    def stored(self, jobs):
        """[(folder, video)] of made-up jobs {name: (served motion, video bytes)}."""
        folders = []
        for name, (data, video) in jobs.items():
            (self.root / name).mkdir()
            (self.root / name / "rig.json").write_text(json.dumps(data))
            (self.root / name / "preview.mp4").write_bytes(video)
            folders.append((self.root / name, self.root / name / "preview.mp4"))
        return folders

    def found(self, jobs, video=None):
        made = build.document([("P1", "A", served(.3))], None)
        person = {k: v for k, v in made["characters"][0].items() if k != "headRadius"}
        stored = {**made, "characters": [person], **({"video": video} if video else {})}
        with mock.patch.object(service, "load_motion", lambda folder, *_a: jobs[folder.name][0]):
            got = service.measured_heads(stored, self.stored(jobs))["characters"][0].get("headRadius")
        return None if got is None else round(got[0] * 540)

    def test_an_old_document_is_compared_where_its_head_point_lay_then(self):
        made = build.document([("P1", "A", served(.3))], None)["characters"][0]
        centre = np.asarray(made["headCenter"], float)
        up = centre - np.asarray(made["positions"]["neck"], float)
        up /= np.linalg.norm(up, axis=1)[:, None]
        lift = head_point.LIFT * np.asarray(made["headRadius"], float)[:, None] * up
        old = {**made, "headCenter": (centre - lift).tolist()}

        self.assertAlmostEqual(service.same_person(old, made, 24.)[1], 0., places=6)

    def test_the_job_with_the_head_in_the_same_place_gives_the_size(self):
        short = served(.3, 77.)
        short["frames"] = short["frames"][:-1]
        self.assertEqual(self.found({"other": (served(.7, 99.), b"a"), "its": (served(.3), b"a"),
                                     "short": (short, b"a")}), 40)

    def test_a_broken_job_is_named_and_skipped(self):
        made = build.document([("P1", "A", served(.3))], None)
        stored = {**made, "characters": [{k: v for k, v in made["characters"][0].items() if k != "headRadius"}]}
        folders = self.stored({name: (served(.3), b"a") for name in ("broken", "old", "list", "its")})
        (self.root / "broken" / "rig.json").write_text("{")
        (self.root / "old" / "rig.json").write_text("{}")
        (self.root / "list" / "rig.json").write_text("[]")
        with mock.patch.object(service, "load_motion", lambda *_a: served(.3)), \
                self.assertLogs(service.log, "WARNING") as said:
            got = service.measured_heads(stored, folders)
        self.assertIn("headRadius", got["characters"][0])
        self.assertEqual(len(said.output), 3)

    def test_whatever_is_wrong_with_another_job_does_not_stop_the_export(self):
        made = build.document([("P1", "A", served(.3))], None)
        stored = {**made, "characters": [{k: v for k, v in made["characters"][0].items() if k != "headRadius"}]}
        folders = self.stored({"its": (served(.3), b"a")})
        for fault in (TypeError, AttributeError, IndexError):
            with mock.patch.object(service, "load_motion", mock.Mock(side_effect=fault)), \
                    self.assertLogs(service.log, "WARNING") as said:
                self.assertEqual(service.measured_heads(stored, folders), stored)
            self.assertIn("its", said.output[0])
            self.assertIn("Traceback", said.output[0])

    def test_a_job_that_follows_the_person_on_part_of_the_frames_is_not_it(self):
        part = served(.3, 55.)
        count = len(part["frames"])
        part["frames"][:int(.4 * count)] = served(.7, 55.)["frames"][:int(.4 * count)]
        self.assertIsNone(self.found({"part": (part, b"a")}))

    def test_a_named_video_shuts_out_another_take(self):
        digest = service.hashlib.sha256(b"mine").hexdigest()
        jobs = {"take": (served(.3, 99.), b"other"), "its": (served(.3), b"mine")}
        self.assertEqual(self.found(jobs, digest), 40)

    def test_without_the_named_video_the_guess_stays(self):
        digest = service.hashlib.sha256(b"gone").hexdigest()
        self.assertIsNone(self.found({"take": (served(.3), b"other")}, digest))

    def test_a_new_document_names_its_video(self):
        (self.root / "preview.mp4").write_bytes(b"mine")
        doc = service.document([("P1", "A", self.root)], self.root, False, motion=lambda *_a: served(.3))
        self.assertEqual(doc["video"], service.hashlib.sha256(b"mine").hexdigest())
        self.assertNotIn("video", json.loads(quality.checked_text(doc)))


class CorruptScene(Base):
    def test_it_is_named_and_the_jobs_are_still_found(self):
        from tools import motion as cli
        (self.scenes / f"{'c' * 32}.json").write_text("{")
        with self.assertLogs(level="WARNING") as said:
            found = cli.stored_folders()
        self.assertEqual({folder.name for folder, _video in found} & {"alpha", "beta"}, {"alpha", "beta"})
        self.assertTrue(any("c" * 32 in line for line in said.output))


if __name__ == "__main__":
    unittest.main()

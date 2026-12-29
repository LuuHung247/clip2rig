"""Camera API, job glue and CLI, with a fake extractor and fake exporters."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from urllib.parse import unquote
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import cv2
import numpy as np

import server
from clip2rig.web import webapp, job_records, job_line, run_files, camera_jobs, camera_api, products_api
from clip2rig.camera import reuse, schema, service
from clip2rig.camera.export import moho
from tests.test_camera_reuse import project
from tools import camera as cli

MEDIA = {"width": 64, "height": 36, "fps": 30., "frameCount": 4}
HOST = {"Host": "127.0.0.1"}


def make_doc(x=0.):
    frames = [schema.frame_entry(i, (x, 0, 2.7), (1, 0, 0, 0), 40., planar=(x, 0, 1, 0)) for i in range(2)]
    return schema.document(MEDIA, [
        schema.shot_entry(0, 0, 2, "planar", frames, "planar", "high", {"residualPx": .4}),
        schema.shot_entry(1, 2, 4, "blank")])


class Pool:
    """Runs submitted work at once, or holds it until run()."""

    def __init__(self, hold=False):
        self.hold, self.queued = hold, []

    def submit(self, work, *args):
        self.queued.append((work, args))
        if not self.hold:
            self.run()

    def run(self):
        while self.queued:
            work, args = self.queued.pop(0)
            work(*args)


class CameraApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs, self.scenes = self.root / "jobs", self.root / "scenes"
        self.pool, self.solved, self.exported, self.x = Pool(), [], [], 0.
        for job_id in ("alpha", "beta"):
            (self.jobs / job_id).mkdir(parents=True)
            (self.jobs / job_id / "preview.mp4").write_bytes(b"video")
        memory = {j: {"id": j, "name": f"{j}.mp4", "status": "ready", "media": MEDIA} for j in ("alpha", "beta")}
        formats = {"txt": {"key": "txt", "label": "Text", "extension": ".txt", "description": "d",
                           "export": self.export}}
        for patch in (mock.patch.object(webapp, "JOBS", self.jobs), mock.patch.object(webapp, "SCENES", self.scenes),
                      mock.patch.dict(job_records.jobs, memory, clear=True),
                      mock.patch.object(job_line, "executor", self.pool),
                      mock.patch.object(camera_jobs, "cameras", service.CameraJobs(self.extract)),
                      mock.patch.object(service, "registry", lambda: formats),
                      # The stand-in formats write placeholders; reading back is test_camera_readback's job.
                      mock.patch.object(camera_api.readback, "checked_cameras", lambda found: found),
                      mock.patch.object(cli.readback, "checked_cameras", lambda found: found)):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = webapp.app.test_client()

    def extract(self, video, info, rigs=(), mode="auto", progress=None):
        self.solved.append({"video": Path(video), "rigs": rigs, "mode": mode})
        progress(.5, "Scene 1/2")
        return make_doc(self.x)

    def export(self, doc, output, shot=None):
        self.exported.append(shot)
        output.write_text(f"{doc['shots'][0]['frames'][0]['position'][0]} {shot}")
        return output

    def get(self, path):
        return self.client.get(f"/api/videos/{path}", headers=HOST)

    def solve(self, job="alpha", body=None):
        return self.client.post(f"/api/videos/{job}/camera", json=body, headers=HOST)

    def test_solve_reports_none_then_complete_and_survives_a_reload(self):
        self.assertEqual(self.get("alpha/camera").json["status"], "none")
        self.assertEqual(self.solve(body={"mode": "planar"}).status_code, 202)
        view = self.get("alpha/camera").json
        self.assertEqual((view["status"], view["progress"], view["error"]), ("complete", 1.0, None))
        self.assertEqual(view["camera"]["shots"][0]["kind"], "planar")
        self.assertEqual(self.solved[0]["mode"], "planar")

    def test_second_solve_while_running_is_409_and_progress_is_visible(self):
        self.pool.hold = True
        self.assertEqual(self.solve().status_code, 202)
        self.assertEqual(self.solve().status_code, 409)
        self.assertEqual(self.get("alpha/camera").json["status"], "running")
        self.pool.run()
        self.assertEqual(self.get("alpha/camera").json["status"], "complete")

    def test_restart_during_a_solve_is_an_error_not_running_forever(self):
        self.pool.hold = True
        self.solve()
        with mock.patch.object(camera_jobs, "cameras", service.CameraJobs(self.extract)), \
                mock.patch.dict(job_records.jobs, clear=True), \
                mock.patch.object(job_records, "video_info", return_value=MEDIA), mock.patch.object(camera_jobs, "video_info", return_value=MEDIA), mock.patch.object(products_api, "video_info", return_value=MEDIA):
            view = self.get("alpha/camera").json
            self.assertEqual((view["status"], view["error"]), ("error", service.RESTARTED))
            self.assertEqual(self.solve().status_code, 202)

    def test_failed_solve_reports_an_error_and_can_be_retried(self):
        with mock.patch.object(camera_jobs.cameras, "extract", side_effect=RuntimeError("boom")), \
                self.assertLogs(service.log, "ERROR"):
            self.solve()
        view = self.get("alpha/camera").json
        self.assertEqual((view["status"], view["error"], view["camera"]), ("error", service.FAILED, None))
        self.solve()
        self.assertEqual(self.get("alpha/camera").json["status"], "complete")

    def test_bad_requests(self):
        self.assertEqual(self.solve(body={"mode": "4d"}).status_code, 400)
        self.assertEqual(self.solve("nobody").status_code, 404)
        job_records.jobs["alpha"]["media"] = None
        self.assertEqual(self.solve().status_code, 409)

    def test_export_needs_a_solve_and_a_known_format_and_shot(self):
        self.assertEqual(self.get("alpha/camera/export?format=txt").status_code, 409)
        self.assertEqual(self.get("alpha/camera/export?format=xyz").status_code, 400)
        self.solve()
        for query in ("format=xyz", "format=txt&shot=2", "format=txt&shot=-1", "format=txt&shot=a", ""):
            self.assertEqual(self.get(f"alpha/camera/export?{query}").status_code, 400, query)
        self.assertEqual(self.exported, [])
        self.assertEqual(self.get("alpha/camera/formats").json,
                         [{"key": "txt", "label": "Text", "extension": ".txt", "description": "d"}])

    def test_a_download_of_a_camera_solved_on_a_full_card_says_so(self):
        self.solve()
        with self.get("alpha/camera/export?format=txt") as response:
            said = unquote(response.headers["X-Export-Warning"])
            self.assertIn("could not be measured at frames 3-4", said)
            self.assertNotIn("GPU", said)
        path = self.jobs / "alpha" / service.CAMERA_FILE
        doc = schema.load(path)
        doc["shots"][0]["depthWindow"] = {"frames": 16, "halved": True}
        schema.save(doc, path)
        with self.get("alpha/camera/export?format=txt") as response:
            self.assertIn("GPU", unquote(response.headers["X-Export-Warning"]))
    def test_a_moho_file_given_a_camera_solved_on_a_full_card_says_so(self):
        self.solve()
        path = self.jobs / "alpha" / service.CAMERA_FILE
        doc = schema.load(path)
        doc["shots"][0]["depthWindow"] = {"frames": None, "halved": False, "noRoom": True}
        schema.save(doc, path)
        with mock.patch.object(camera_api.moho_apply, "apply_file", lambda _d, _s, _i, out, **_kw: out.write_bytes(b"x")):
            response = self.client.post("/api/videos/alpha/camera/apply", headers=HOST,
                                        data={"file": (io.BytesIO(b"moho"), "a.moho"), "shot": "0"})
        self.assertIn("GPU", unquote(response.headers["X-Export-Warning"]))
        response.close()

    def test_a_moho_file_given_a_camera_is_told_its_own_unmeasured_frame_numbers(self):
        self.solve()
        path = self.jobs / "alpha" / service.CAMERA_FILE
        doc = schema.load(path)
        for frame in doc["shots"][0]["frames"][-6:]:
            frame["valid"] = False
        schema.save(doc, path)
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            project = moho.read_project(moho.TEMPLATE)
            archive.writestr("Project.mohoproj", json.dumps(project))
        response = self.client.post("/api/videos/alpha/camera/apply", headers=HOST, data={
            "file": (io.BytesIO(buffer.getvalue()), "a.moho"), "shot": "0", "at": "30", "frames": "12"})
        self.assertEqual(response.status_code, 200, response.get_data()[:300])
        made = reuse.adapt(doc, 0, 12, float(project["project_data"]["fps"]))["shots"][0]["frames"]
        frames = [30 + n for n, f in enumerate(made) if not f["valid"]]
        said = unquote(response.headers["X-Export-Warning"])
        response.close()
        self.assertEqual(frames, list(range(frames[0], frames[-1] + 1)))
        self.assertIn(f"frames {frames[0]}-{frames[-1]} " if len(frames) > 1 else f"frames {frames[0]} ", said)
        self.assertIn("Moho", said)

    def test_a_camera_export_says_when_a_scene_file_cannot_be_read(self):
        self.solve()
        self.assertNotIn("X-Export-Warning", self.get("alpha/camera/export?format=txt&shot=0").headers)
        with mock.patch.object(job_records.scene_store, "damage_warning", lambda _folder: "damaged scene"):
            response = self.get("alpha/camera/export?format=txt&shot=0")
        self.assertEqual(unquote(response.headers["X-Export-Warning"]), "damaged scene")
        response.close()

    def test_export_is_cached_until_camera_json_changes(self):
        self.solve()
        for _ in range(2):
            response = self.get("alpha/camera/export?format=txt&shot=0")
            self.assertEqual(response.data, b"0.0 0")
            self.assertIn("alpha-camera-txt-shot0-unchecked.txt", response.headers["Content-Disposition"])
            response.close()
        self.assertEqual(self.exported, [0])
        self.x = 1.
        self.solve()
        stamp = (self.jobs / "alpha" / service.CAMERA_FILE).stat().st_mtime_ns + 10**9
        os.utime(self.jobs / "alpha" / service.CAMERA_FILE, ns=(stamp, stamp))
        response = self.get("alpha/camera/export?format=txt&shot=0")
        self.assertEqual(response.data, b"1.0 0")
        response.close()
        self.assertEqual(len(list((self.jobs / "alpha" / service.EXPORT_DIR).iterdir())), 1)
        with mock.patch.object(service, "exporter_version", return_value="edited"):
            self.get("alpha/camera/export?format=txt&shot=0").close()
        self.assertEqual(len(self.exported), 3)

    def apply(self, data, name="phim.moho", **form):
        return self.client.post("/api/videos/alpha/camera/apply", headers=HOST, content_type="multipart/form-data",
                                data={"file": (io.BytesIO(data), name), **form})

    def test_apply_returns_the_uploaded_animation_with_the_move(self):
        mine = json.dumps(project()).encode()
        self.assertEqual(self.apply(mine).status_code, 409)
        self.solve()
        response = self.apply(mine, shot="0", at="5", frames="8", strength=".5", mirror="1")
        self.assertEqual(response.status_code, 200, response.data[:200])
        self.assertIn("phim-camera1-unchecked.moho", response.headers["Content-Disposition"])
        with ZipFile(io.BytesIO(response.data)) as archive:
            made = json.loads(archive.read("Project.mohoproj"))
        self.assertEqual(made["animated_values"]["camera_zoom"]["when"], [0, *range(5, 13)])
        for data, form in ((b"hello", {}), (mine, {"at": "0"}), (mine, {"shot": "99"}), (mine, {"frames": "x"})):
            answer = self.apply(data, **form)
            self.assertEqual((answer.status_code, bool(answer.json["error"])), (400, True), form)

    def test_exporter_version_follows_the_code(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "a.py"
            source.write_text("x = 1")
            first = service.code_version([Path(folder)])
            self.assertEqual(service.code_version([Path(folder)]), first)
            source.write_text("x = 2")
            self.assertNotEqual(service.code_version([Path(folder)]), first)

    def test_scene_members_share_one_camera_and_all_rigs_mask_it(self):
        self.scenes.mkdir()
        (self.scenes / "s.json").write_text(json.dumps(
            {"id": "s", "name": "s", "members": [{"id": "P1", "job": "alpha"}, {"id": "P2", "job": "beta"}]}))
        for job_id in ("alpha", "beta"):
            (self.jobs / job_id / "rig.json").write_text(json.dumps({"who": job_id}))
        self.solve("beta")
        self.assertEqual(sorted(r["who"] for r in self.solved[0]["rigs"]), ["alpha", "beta"])
        self.assertEqual(self.get("alpha/camera").json["status"], "complete")
        with self.get("alpha/camera/export?format=txt") as response:
            self.assertEqual(response.status_code, 200)


class SolveMemoryTests(unittest.TestCase):
    def solve(self, extract):
        jobs = service.CameraJobs(extract)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(service, "give_back") as give_back, \
                mock.patch.object(service.schema, "save"):
            jobs._solve(Path(folder), Path(folder) / "preview.mp4", {}, lambda: [], "auto")
        return give_back.call_count

    def test_freed_memory_goes_back_after_a_solve(self):
        self.assertEqual(self.solve(lambda *_, **__: {}), 1)

    def test_also_after_a_failed_one(self):
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.solve(mock.Mock(side_effect=RuntimeError("no"))), 1)


class CliTests(unittest.TestCase):
    def test_shot_table_has_one_line_per_shot_plus_warnings(self):
        doc = make_doc()
        doc["shots"][1]["warnings"] = ["Empty shot."]
        rows = list(cli.shot_rows(doc))
        self.assertEqual(len(rows), 4)
        self.assertIn("planar", rows[1])
        self.assertIn("0.40", rows[1])
        self.assertIn("Empty shot.", rows[3])

    def test_proof_video_draws_the_grid_over_every_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            video, output = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 36))
            for _ in range(4):
                writer.write(np.zeros((36, 64, 3), np.uint8))
            writer.release()
            schema.save(make_doc(), Path(folder) / "camera.json")
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["check", str(Path(folder) / "camera.json"), str(video), str(output)])
            capture = cv2.VideoCapture(str(output))
            frames = []
            while (read := capture.read())[0]:
                frames.append(read[1])
            capture.release()
        self.assertEqual(len(frames), 4)
        self.assertGreater(frames[0][10:, :, 1].max(), 100)     # grid on black footage

    def test_ground_grid_lies_under_the_static_points(self):
        shot = {"kind": "full3d", "gravity": None, "points": [[0, -.8, 0], [1, .5, 0]],
                "frames": [{"position": [0, 0, 2.7]}]}
        heights = {round(float(p[1]), 2) for line, _color in cli.ground_lines(shot) for p in line}
        self.assertEqual(len(heights), 1)
        self.assertLess(heights.pop(), -.7)


if __name__ == "__main__":
    unittest.main()

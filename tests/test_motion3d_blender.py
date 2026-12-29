"""The 3D files as a Blender script, the read that goes on after a cut-off, and the server's run of all steps."""

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

import server
from clip2rig.camera import geometry
from clip2rig.interchange.readback.scripts import _literal
from clip2rig.motion3d import blender, bvh, scene
from clip2rig.web import motion3d_api
from tests import motion3d_fake as fake
from tests.test_agent_route import Fake, JOB
from tests.test_motion3d_files import film_file, saved
from tools import motion3d, motion3d_blender, motion3d_read, rigctl, rigctl_server

TO_FILE = blender.camera_blender.TO_BLENDER.T / blender.CM      # Blender's metres back to the files' centimetres


class Script(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        two = fake.raw([(1, 5)] * 60, job="two")
        two["fab"][:30] = False
        two["ok"][:30] = False
        raws = saved(temp.name, P1=fake.raw([(.01 * t, 4) for t in range(60)]), P2=two)
        film_file(temp.name, raws)
        motion3d._FILMS.clear()
        document = fake.camera((0, 30), (30, 60))
        with mock.patch.object(motion3d, "solved_camera", lambda raws: document), contextlib.redirect_stdout(io.StringIO()):
            motion3d.write(argparse.Namespace(raw=temp.name, name="c", out=temp.name, no_clean=False, camera="choose",
                                              stage=True))
        cls.versions, cls.people = blender.export(cls.folder, "c", {"P1": "Ann"})
        cls.text = (cls.folder / "c-blender.py").read_text()
        cls.data, cls.camera = _literal(cls.text, "PEOPLE"), _literal(cls.text, "DATA")

    def test_the_bones_put_the_joints_where_the_bvh_has_them(self):
        compile(self.text, "script", "exec")
        for person, data in zip(self.people, self.data["people"]):
            heads = np.array([bone["head"] for bone in data["bones"]])
            turns = np.array([[geometry.matrix_from_quat(q) for q in joint] for joint in data["turns"]]).swapaxes(0, 1)
            steps = np.array([heads[j] - heads[b["parent"]] if b["parent"] is not None else 0 * heads[0]
                              for j, b in enumerate(data["bones"])])
            at, _ = bvh.forward(person.parents, steps, np.array(data["root"]), turns)
            wanted, _ = bvh.forward(person.parents, person.offsets, person.root, person.turns)
            np.testing.assert_allclose(at @ TO_FILE.T, wanted, atol=.01)
            self.assertAlmostEqual(heads[:, 2].min(), 0)

    def test_the_camera_sees_what_the_files_camera_sees(self):
        point = np.array([30., 100., 20.])
        for t, view in enumerate(self.versions["film"]["frames"][::20]):
            turn, at = geometry.matrix_from_quat(self.camera["rotations"][t * 20]), np.array(self.camera["positions"][t * 20])
            seen = turn.T @ (blender.camera_blender.TO_BLENDER @ point * blender.CM - at)
            pixels = np.array([seen[0], -seen[1]]) / -seen[2] * self.camera["lenses"][t * 20] / 24 * fake.HEIGHT
            np.testing.assert_allclose(pixels + [fake.WIDTH / 2, fake.HEIGHT / 2],
                                       scene.project(point, view, fake.WIDTH, fake.HEIGHT), atol=.01)

    def test_who_is_not_in_a_shot_is_hidden_there_and_named_as_asked(self):
        self.assertEqual([p["name"] for p in self.data["people"]], ["Ann", "P2"])
        self.assertEqual(self.data["people"][0]["hidden"], [[1, False]])
        self.assertEqual(self.data["people"][1]["hidden"], [[1, True], [31, False]])
        self.assertEqual((self.data["cuts"], [s["label"] for s in self.camera["shots"]]), ([30], ["Shot 1", "Shot 2"]))

    def taken(self, change):
        """Person P1 after `change` was done to both documents."""
        versions = json.loads(json.dumps(self.versions))
        change(*(next(p for p in versions[name]["persons"] if p["person"] == "P1") for name in ("stage", "film")))
        return blender.Person(self.folder, versions, "P1", "Ann")

    def test_each_shot_takes_the_version_whose_verdict_lets_it(self):
        def change(stage, film):
            stage["verdict"][0].update(usable=False, why="the floor")
            film["verdict"][0].update(badFrames=[[3, 4]])
            stage["verdict"][1].update(badFrames=[[40, 40]])

        person = self.taken(change)
        self.assertEqual([name for _range, name, _verdict in person.taken], ["film", "stage"])
        self.assertEqual(np.flatnonzero(person.bad).tolist(), [3, 4, 40])
        film, stage = (bvh.read((self.folder / f"c{part}-P1.bvh").read_text())["root"] for part in ("", "-stage"))
        np.testing.assert_array_equal(person.root, np.concatenate([film[:30], stage[30:]]))
        self.assertEqual(motion3d_blender.person_lines(person, 0)[0], "film, as stage is not usable: the floor")

    def test_a_shot_no_version_is_usable_in_is_hidden_and_says_why(self):
        def change(stage, film):
            for entry in (stage, film):
                entry["verdict"][1].update(usable=False, why="made up")

        person = self.taken(change)
        self.assertEqual(blender.switches(person.hidden), [[1, False], [31, True]])
        self.assertEqual(motion3d_blender.person_lines(person, 1), ["hidden, made up"])


    def test_ranges_are_said_in_blenders_numbers_and_joined(self):
        self.assertEqual(motion3d_blender.spans([[9, 9], [0, 3], [4, 6], [2, 5]]), "1-7, 10")


class CutOff(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / ".partial"

    def people(self, filled):
        make = (lambda *shape: np.random.default_rng(1).random(shape)) if filled else (lambda *shape: np.zeros(shape))
        return {"P1": {"kept": {"points": make(6, 3)}, "masks": make(6, 2) > .5, "fab": make(6) > .5, "doubt": make(6) > .5,
                       "why": ["a"] * 6 if filled else [""] * 6, "first_why": ["b"] * 6 if filled else [""] * 6}}

    def test_a_read_goes_on_from_the_frames_it_had(self):
        before, after = self.people(True), self.people(False)
        motion3d_read.save_partial(self.path, "key", (900., "test"), before, 4)
        state = motion3d_read.partial_state(self.path, "key")
        self.assertEqual((motion3d_read.take_partial(state, after), state["focal"]), (4, [900., "test"]))
        for name, values in motion3d_read.arrays_of(before["P1"]).items():
            got = motion3d_read.arrays_of(after["P1"])[name]
            np.testing.assert_array_equal(got[:4], values[:4])
            self.assertFalse(got[4:].any())
        self.assertEqual(after["P1"]["why"], ["a"] * 4 + [""] * 2)
        self.assertIsNone(motion3d_read.partial_state(self.path, "another source"))

    def test_new_masks_or_another_film_make_another_source(self):
        folder = self.path.parent / ".runtime/jobs/one"
        (folder / "cache").mkdir(parents=True)
        with mock.patch.object(motion3d_read, "MAIN", self.path.parent):
            keys = [motion3d_read.source_key({"P1": "one"}, "")]
            for name in ("rig.json", "preview.mp4", "cache/masks-v1.json", "cache/track-1.json"):
                (folder / name).write_text("{}")
                keys.append(motion3d_read.source_key({"P1": "one"}, ""))
            self.assertEqual(keys[-1], motion3d_read.source_key({"P1": "one"}, ""))
        self.assertEqual(len(set(keys)), 5)

    def test_complete_readings_of_the_same_source_are_not_read_again(self):
        raw = fake.raw([(0, 4)] * 5)
        raw["meta"]["key"] = "key"
        saved(self.path.parent, P1=raw)
        asked = lambda members, key: motion3d_read.already_read(self.path.parent, members, key)
        self.assertTrue(asked(["P1"], "key"))
        self.assertFalse(asked(["P1"], "changed"))
        self.assertFalse(asked(["P1", "P2"], "key"))


class Server(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder, self.steps, self.fail = Path(temp.name), [], None
        (self.folder / "one").mkdir()
        self.rig = self.folder / "one" / "rig.json"
        self.rig.write_text("{}")
        self.target = target = {"folder": self.folder / "3d", "name": "clip", "jobs": {"P1": "one"}, "people": {"P1": "Ann"}}
        for patch in (mock.patch.object(motion3d_api, "target_of", lambda _kind, _id: target),
                      mock.patch.object(motion3d_api.webapp, "JOBS", self.folder), mock.patch.object(motion3d_api, "runs", {}),
                      mock.patch.object(motion3d_api.card, "wait", lambda _stage: None),
                      mock.patch.object(motion3d_api.fab_reader, "available", lambda: True),
                      mock.patch.object(motion3d_api.job_line, "executor", mock.Mock(submit=lambda run, *args: run(*args))),
                      mock.patch.object(motion3d_api.quality_run, "run_child", self.child)):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = server.webapp.app.test_client()
        self.url = "/api/scenes/x/motion3d"

    def child(self, module, args, progress, _seconds, stop, card, tail):
        self.steps.append((module.rpartition("_")[2] if "_" in module else "read", card))
        progress(.5, "half")
        if self.fail == module:
            tail.extend(["Traceback\n", "out of memory\n", "\n"])
            return 1
        folder = self.folder / "3d" / ("out" if module == "tools.motion3d_blender" else "raw")
        folder.mkdir(parents=True, exist_ok=True)
        name = {"tools.motion3d": "P1.npz", "tools.motion3d_film": "film.npz"}.get(module, "clip.txt")
        if name != "P1.npz" or not (folder / name).is_file():
            (folder / name).write_text(name)
            stamp = 10 ** 18 + len(self.steps)
            os.utime(folder / name, ns=(stamp, stamp))
        return 0

    def test_the_steps_run_in_turn_and_the_files_come_as_one(self):
        self.assertEqual(self.client.get(self.url).json, {"state": "none"})
        self.assertEqual(self.client.get(self.url + "/files").status_code, 409)
        self.assertEqual(self.client.post(self.url, json={}).json["state"], "done")
        self.assertEqual(self.steps, [("read", True), ("film", True), ("blender", False)])
        packed = self.client.get(self.url + "/files").data
        self.assertEqual(zipfile.ZipFile(io.BytesIO(packed)).namelist(), ["clip.txt"])

    def test_a_step_that_failed_says_its_last_words_and_the_next_run_keeps_the_film(self):
        self.fail = "tools.motion3d_blender"
        found = self.client.post(self.url, json={}).json
        self.assertEqual((found["state"], found["error"]), ("error", "out of memory"))
        self.steps, self.fail = [], None
        self.assertEqual(self.client.post(self.url, json={}).json["state"], "done")
        self.assertEqual([name for name, _card in self.steps], ["read", "blender"])

    def test_files_of_an_older_rig_are_not_given_out(self):
        self.client.post(self.url, json={})
        os.utime(self.rig, ns=(5, 5))
        self.assertEqual(self.client.get(self.url).json, {"state": "none"})

    def test_files_under_an_older_name_are_not_given_out(self):
        self.client.post(self.url, json={})
        self.target["name"] = "renamed"
        self.assertEqual(self.client.get(self.url).json, {"state": "none"})

    def test_a_second_request_joins_the_run_that_waits(self):
        line = mock.Mock()
        with mock.patch.object(motion3d_api.job_line, "executor", line):
            for _ in range(2):
                self.assertEqual(self.client.post(self.url, json={}).json["state"], "waiting")
        line.submit.assert_called_once()

    def test_without_fab_it_says_where_to_get_it(self):
        with mock.patch.object(motion3d_api.fab_reader, "available", lambda: False):
            answer = self.client.post(self.url, json={})
        self.assertEqual((answer.status_code, self.steps), (409, []))
        self.assertIn("docs/fab.md", answer.json["error"])


class Command(unittest.TestCase):
    def run_it(self, routes):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        said, api, code = io.StringIO(), Fake(routes), 0
        with mock.patch.object(rigctl_server, "urlopen", api), mock.patch("time.sleep"), contextlib.redirect_stdout(said), \
                contextlib.redirect_stderr(io.StringIO()), \
                mock.patch("sys.argv", ["rigctl", "blender3d", JOB, "--out", temp.name]):
            try:
                rigctl.main()
            except SystemExit as error:
                code = error.code
        return code, said.getvalue(), sorted(p.name for p in Path(temp.name).iterdir()), api

    def test_a_job_is_taken_where_there_is_no_such_scene_and_everything_lands_in_the_folder(self):
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr("clip.txt", "Shot 1")
            archive.writestr("../../clip-blender.py", "main()")
        state = lambda name, **more: {"state": name, "progress": .3, "detail": "reading, frame 4", "error": None,
                                      "name": "clip", "video": JOB, **more}
        url = f"/api/videos/{JOB}/motion3d"
        code, said, files, api = self.run_it({
            ("GET", f"/api/scenes/{JOB}/motion3d"): 404, ("POST", url): state("waiting"),
            ("GET", url): [{"state": "none"}, state("waiting", place=1, behind="a run"), state("running"), state("done")],
            ("GET", f"{url}/files"): packed.getvalue(), ("GET", f"/api/videos/{JOB}/video"): b"film"})
        self.assertEqual((code, files), (0, ["clip-blender.py", "clip-film.mp4", "clip.txt"]))
        self.assertIn("waiting, after a run\n30% reading\nShot 1", said)
        self.assertEqual(said.count("NEXT:"), 1)
        self.assertRegex(said, r"NEXT: blender --python \S+/clip-blender\.py")
        self.assertEqual(len(api.bodies("POST", url)), 1)

    def test_a_failed_run_says_how_to_go_on(self):
        url = f"/api/scenes/{JOB}/motion3d"
        failed = {"state": "error", "error": "out of memory", "progress": .3, "detail": "", "name": "clip", "video": JOB}
        code, _said, files, _api = self.run_it({("GET", url): failed, ("POST", url): failed})
        self.assertIn("out of memory", code)
        self.assertIn("goes on from what is read", code)
        self.assertEqual(files, [])

    def test_a_server_that_started_again_says_how_to_go_on(self):
        url = f"/api/scenes/{JOB}/motion3d"
        code, _said, files, _api = self.run_it({("GET", url): {"state": "none"}, ("POST", url): {"state": "waiting"}})
        self.assertIn("started again", code)
        self.assertEqual(files, [])


if __name__ == "__main__":
    unittest.main()

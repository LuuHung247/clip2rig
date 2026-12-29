"""A busy or absent card in every place that waits for it: nothing hangs, nothing solved is lost."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import server
from clip2rig.web import (
    job_records, job_line, request_book, camera_jobs, cast_scanning, camera_api, job_runs, frames_api,
)
from clip2rig import agent_queue, card, stop
from clip2rig.camera import (cuts, da3, deepflow, extract, gravity, room, world_chain, world_deep, world_joint,
                               service as camera_service)
from clip2rig.clean import service as clean_service
from clip2rig.tracking import detectors
from tests.test_camera_extract import INFO, Fakes, needs_3d
from tests.test_interchange_api import HOST, Base

try:
    import torch
except ImportError:
    torch = None

TWO = ((0, 20, False), (20, 40, False))
MIB = 1024 ** 2


def alone():
    """Nobody but this process and the desktop holds the card."""
    return mock.patch.object(card, "others", lambda: 170 * MIB)


def shared():
    return mock.patch.object(card, "others", lambda: 2900 * MIB)


def too_big(*_args, **_kwargs):
    raise card.TooBig(card.TOO_BIG)


def busy(*_args, **_kwargs):
    raise card.CardBusy(card.FULL)


class Words(unittest.TestCase):
    def test_a_full_host_is_not_a_full_card(self):
        text = "bfc_arena.cc:358 Failed to allocate memory for requested buffer of size 1327104"
        self.assertFalse(card.out_of_memory(RuntimeError(text)))
        self.assertTrue(card.out_of_memory(RuntimeError(f"CUDA session: {text}")))

    def test_what_a_session_on_the_card_says_of_its_memory_counts(self):
        def run(*_args):
            raise ValueError("Failed to allocate memory for requested buffer of size 1")

        session = mock.Mock(get_providers=lambda: ["CUDAExecutionProvider"], run=run)
        detectors.on_card(mock.Mock(session=session), "cuda")
        with self.assertRaises(RuntimeError) as raised:
            session.run(None, {})
        self.assertTrue(card.out_of_memory(raised.exception))


class NoCard(unittest.TestCase):
    """The GPU build on a machine whose driver does not work."""

    def test_onnx_runs_on_the_cpu_on_purpose(self):
        if torch is None:
            self.skipTest("torch is not installed")
        import onnxruntime

        card._told.clear()
        self.addCleanup(card._told.clear)
        detectors.onnx_device.cache_clear()
        self.addCleanup(detectors.onnx_device.cache_clear)
        with mock.patch.object(onnxruntime, "get_available_providers", lambda: ["CUDAExecutionProvider"]), \
                mock.patch.object(torch.cuda, "is_available", return_value=False), \
                self.assertLogs(level="WARNING") as logs:
            self.assertEqual(detectors.onnx_device(), "cpu")
            self.assertTrue(card.missing())
        self.assertIn("No graphics card found", "\n".join(logs.output))


class GivingWay(unittest.TestCase):
    def test_a_wait_in_the_background_ends_as_soon_as_somebody_wants_the_line(self):
        class Aside(Exception):
            pass

        asked = iter([False, True])
        with mock.patch.object(card, "free", lambda: 0), mock.patch.object(card, "POLL", .01), \
                mock.patch.object(card, "release", lambda: None), \
                card.giving_way(lambda: next(asked), Aside), self.assertRaises(Aside):
            card.wait("follow")


def full(*_args, **_kwargs):
    raise RuntimeError("CUDA out of memory")


class Camera(unittest.TestCase):
    """All or nothing: a busy card leaves the earlier camera byte for byte."""

    STAGES = ("shots", "graphics", "masks", "tracks", "solve3d", "gravity", "link")

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.inline = mock.Mock(submit=lambda run, *args: run(*args))

    def solvers(self, **broken):
        fakes = Fakes(shots=TWO, plan=needs_3d)
        return extract.Solvers(**{**vars(fakes.solvers()), **broken})

    def jobs(self, **broken):
        def solve(video, info, rigs=(), mode="auto", progress=None):
            return extract.extract_camera(video, info, rigs, mode, progress, self.solvers(**broken))

        return camera_service.CameraJobs(solve)

    def start(self, jobs, done=None):
        jobs.start(self.folder, "clip.mp4", INFO, list, "auto", self.inline, done=done)

    def test_a_busy_card_at_any_stage_leaves_the_good_camera_as_it_was(self):
        self.start(self.jobs())
        path = self.folder / camera_service.CAMERA_FILE
        good, changed = path.read_bytes(), path.stat().st_mtime_ns
        for stage in self.STAGES:
            for fail in (busy, full):
                with self.subTest(stage=stage, fail=fail.__name__), \
                        mock.patch.object(card, "wait", lambda *_: None), \
                        mock.patch.object(card, "PAUSES", (0.,) * 3), self.assertLogs(level="ERROR"):
                    made = []
                    jobs = self.jobs(**{stage: fail})
                    self.start(jobs, done=lambda: made.append(1))
                    status = jobs.status(self.folder)
                    self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns, made), (good, changed, []))
                    self.assertEqual((status["status"], status["error"]),
                                     ("error", "The graphics card was busy too long; the camera was not solved; the earlier camera is kept."))
                    self.assertEqual(status["resolveShots"], [])
        again = self.jobs()
        self.start(again)
        self.assertEqual(again.status(self.folder)["status"], "complete")

    def test_without_an_earlier_camera_nothing_is_written(self):
        jobs = self.jobs(link=busy)
        with self.assertLogs(level="ERROR"):
            self.start(jobs)
        status = jobs.status(self.folder)
        self.assertEqual(status["error"], "The graphics card was busy too long; the camera was not solved.")
        self.assertFalse((self.folder / camera_service.CAMERA_FILE).exists())

    def test_a_cancel_that_is_accepted_saves_nothing_and_a_saved_solve_refuses_it(self):
        jobs = camera_service.CameraJobs(lambda *a, **k: (jobs.cancel(self.folder), self.solvers())[1])
        self.start(jobs)
        self.assertFalse((self.folder / camera_service.CAMERA_FILE).exists())
        jobs, refused = self.jobs(), []
        self.start(jobs, done=lambda: refused.append(jobs.cancel(self.folder)))
        self.assertEqual(refused, [False])
        self.assertTrue((self.folder / camera_service.CAMERA_FILE).is_file())

    def test_a_solve_that_gives_way_stays_in_line_and_is_solved_later(self):
        def aside(*_args, **_kwargs):
            raise card.GiveWay()

        solve = self.jobs().extract
        calls = iter([aside, solve])
        jobs = camera_service.CameraJobs(lambda *a, **k: next(calls)(*a, **k))
        queue = []
        jobs.start(self.folder, "clip.mp4", INFO, list, "auto",
                   mock.Mock(submit=lambda run, *args: queue.append((run, args))))
        run, args = queue[0]
        self.assertRaises(card.GiveWay, run, *args)
        self.assertEqual(jobs.status(self.folder)["status"], "running")
        run(*args)
        self.assertEqual(jobs.status(self.folder)["status"], "complete")

    def test_a_solve_is_called_off_while_it_waits_or_stands_in_line(self):
        for cancel_before in (True, False):
            folder, ran = Path(tempfile.mkdtemp()), []
            queue = []
            jobs = camera_service.CameraJobs(lambda *a, **k: (jobs.cancel(folder), stop.pause(5), ran.append(1)))
            jobs.start(folder, "v.mp4", INFO, list, "auto", mock.Mock(submit=lambda run, *args: queue.append((run, args))))
            if cancel_before:
                self.assertTrue(jobs.cancel(folder))
            run, args = queue[0]
            run(*args)
            self.assertEqual((ran, jobs.status(folder)["status"]), ([], "none"))
            self.assertFalse(jobs.cancel(folder))


class Fit(unittest.TestCase):
    """"Another program holds the card" and "this never fits" are two things."""

    def setUp(self):
        if torch is None:
            self.skipTest("torch is not installed")
        for patch in (mock.patch.object(room.time, "sleep"), mock.patch.object(torch.cuda, "empty_cache")):
            patch.start()
            self.addCleanup(patch.stop)

    def test_more_than_a_desktop_is_somebody_else(self):
        for share, held in ((None, True), (170 * MIB, False), (1400 * MIB, True)):
            with mock.patch.object(card, "others", lambda: share):
                self.assertEqual(card.held(), held, share)

    def test_a_try_that_fails_on_a_free_card_does_not_fit_and_nothing_is_waited_for(self):
        action = mock.Mock(side_effect=torch.OutOfMemoryError())
        with alone(), room.solve(), self.assertRaises(card.TooBig) as raised:
            room.when_room(action)
        self.assertEqual((action.call_count, room.time.sleep.call_count), (2, 0))
        self.assertFalse(card.out_of_memory(raised.exception))

    def test_a_card_that_was_held_during_the_try_is_waited_for(self):
        shares = iter([2900 * MIB, 600 * MIB])      # held before the try, let go just after it failed
        action = mock.Mock(side_effect=[torch.OutOfMemoryError(), "done"])
        with mock.patch.object(card, "others", lambda: next(shares, 170 * MIB)), room.solve():
            self.assertEqual(room.when_room(action), "done")
        self.assertEqual(room.time.sleep.call_count, 1)
        with shared(), room.solve(), self.assertRaises(card.CardBusy):
            room.when_room(full)

    def test_the_learned_flow_is_done_without(self):
        flow = deepflow.DeepFlow()
        with alone(), room.solve(), mock.patch.object(flow, "_run", full), mock.patch.object(flow, "release"), \
                self.assertLogs(level="WARNING"):
            for _ in range(deepflow.GIVE_UP):
                self.assertIsNone(flow(None, None))
        self.assertEqual((flow.starved, flow.off), (deepflow.GIVE_UP, True))

    def test_the_wide_baseline_matcher_is_done_without(self):
        image = np.zeros((8, 8, 3), np.uint8)
        deep = world_deep.Deep()
        deep.models = ()
        with alone(), room.solve(), mock.patch.object(deep, "_extract", full), self.assertLogs(level="WARNING"):
            self.assertIsNone(deep.matches(0, image, image, 1, image, image))
        self.assertEqual((deep.broken, deep.starved), (True, True))
        deep = world_deep.Deep()
        with alone(), room.solve(), mock.patch.object(deep, "_load", full), \
                mock.patch.object(world_deep, "DISK", Path(__file__)), \
                mock.patch.object(world_deep, "GLUE", Path(__file__)), self.assertLogs(level="WARNING"):
            self.assertFalse(deep.ready())
        self.assertTrue(deep.starved)

    def test_the_joint_run_is_done_without(self):
        probe = world_chain.Probe(mock.Mock(images={0: 0}, masks={0: 0}), mock.Mock(views=too_big))
        with self.assertLogs(level="WARNING"):
            self.assertIsNone(probe._run([0]))
        self.assertTrue(probe.starved)

    def test_the_cut_finder_and_the_vertical_run_on_the_cpu(self):
        devices = []

        def run(_net, _frames, device, _progress):
            devices.append(device)
            if device == "cuda":
                full()
            return "read"

        with alone(), room.solve(), mock.patch.object(cuts, "network", mock.Mock), \
                mock.patch.object(cuts, "_run", run), mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(card, "wait"), self.assertLogs(level="WARNING"):
            self.assertEqual(cuts.probabilities(np.zeros((3, 27, 48, 3), np.uint8)), "read")
        self.assertEqual(devices, ["cuda", "cuda", "cpu"])
        calls = iter([torch.OutOfMemoryError(), torch.OutOfMemoryError()])

        def calibrate(_image):
            error = next(calls, None)
            if error:
                raise error
            return "read"

        with alone(), room.solve(), mock.patch.object(gravity, "_model"), \
                mock.patch.object(gravity, "_calibrate", calibrate), \
                mock.patch.object(gravity, "_read_frames", lambda *_: {0: None}), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(card, "wait"), self.assertLogs(level="WARNING"):
            self.assertEqual(gravity._readings("v.mp4", [0]), {0: "read"})

    def test_the_depth_network_tries_smaller_windows_first(self):
        sizes = []

        def run(_model, images, _ray=False):
            sizes.append(len(images))
            full()

        with alone(), room.solve(), mock.patch.object(da3, "run_window", run), self.assertLogs(level="WARNING"), \
                self.assertRaises(card.TooBig):
            da3._run_all(None, [None] * 40, 32, False, None)
        self.assertLess(sizes[-1], sizes[0])


class Unfit(Camera):
    """A stage that does not fit a free card is skipped as before, with its warning."""

    def solved(self, **broken):
        jobs = self.jobs(**broken)
        with alone(), mock.patch.object(card, "wait", lambda *_: None), \
                        mock.patch.object(card, "PAUSES", (0.,) * 3), self.assertLogs(level="ERROR"):
            self.start(jobs)
        return jobs.status(self.folder)

    def test_every_stage_that_does_not_fit_still_gives_a_camera(self):
        for stage in ("graphics", "tracks", "solve3d", "gravity", "link"):
            for fail in (full, too_big):
                with self.subTest(stage=stage, fail=fail.__name__):
                    self.folder = Path(tempfile.mkdtemp())
                    status = self.solved(**{stage: fail})
                    self.assertEqual(status["status"], "complete")
                    refused = stage in ("tracks", "solve3d")
                    self.assertEqual(status["resolveShots"], [0, 1] if refused else [])
                    warnings = status["camera"]["shots"][0]["warnings"]
                    self.assertEqual(extract.NO_ROOM in warnings, refused)

    def test_a_better_earlier_camera_stays_and_the_message_says_why(self):
        self.start(self.jobs())
        path = self.folder / camera_service.CAMERA_FILE
        good = path.read_bytes()
        for stage in ("tracks", "solve3d"):
            with self.subTest(stage=stage):
                status = self.solved(**{stage: too_big})
                self.assertEqual(path.read_bytes(), good)
                self.assertEqual((status["status"], status["error"]), ("error", camera_service.UNFIT_KEPT))

    def again(self, shots=TWO, video="clip.mp4", rigs=list, mode="auto"):
        """A good camera of TWO, then a solve whose 3D does not fit: whether the good one stayed."""
        self.folder = Path(tempfile.mkdtemp())
        self.start(self.jobs())
        path = self.folder / camera_service.CAMERA_FILE
        good = path.read_bytes()
        jobs = self.jobs(solve3d=too_big, shots=Fakes(shots=shots).solvers().shots)
        with alone(), mock.patch.object(card, "wait", lambda *_: None), \
                        mock.patch.object(card, "PAUSES", (0.,) * 3), self.assertLogs(level="ERROR"):
            jobs.start(self.folder, video, INFO, rigs, mode, self.inline)
        status = jobs.status(self.folder)
        if path.read_bytes() == good:
            self.assertEqual(status["error"], camera_service.UNFIT_KEPT)
            return True
        self.assertEqual(status["status"], "complete")
        self.assertIn(extract.NO_ROOM, status["camera"]["shots"][0]["warnings"])
        return False

    def test_the_earlier_camera_stays_only_when_it_is_of_the_same_video(self):
        rig = {"frames": [{"frame": 0, "joints": {"hip": [1., 2.]}}]}
        self.assertTrue(self.again())
        for name, changed in {"cuts moved": {"shots": ((0, 21, False), (21, 40, False))},
                              "one shot split in two": {"shots": ((0, 10, False), (10, 20, False), (20, 40, False))},
                              "two shots joined": {"shots": ((0, 40, False),)},
                              "other member masks": {"rigs": lambda: [rig]},
                              "other mode": {"mode": "3d"}}.items():
            with self.subTest(name):
                self.assertFalse(self.again(**changed))

    def test_another_input_or_a_camera_that_does_not_say_its_input_is_replaced(self):
        video = Path(tempfile.mkdtemp()) / "preview.mp4"
        video.write_bytes(b"one")
        jobs = self.jobs()
        jobs.start(self.folder, str(video), INFO, list, "auto", self.inline)
        path = self.folder / camera_service.CAMERA_FILE
        first = json.loads(path.read_text())
        doc = {**first, "shots": [{**shot, "depthWindow": {"noRoom": True}, "kind": "failed", "confidence": "none"}
                                  for shot in first["shots"]]}
        self.assertTrue(camera_service.better_before(doc, path))
        video.write_bytes(b"another")
        other = {**doc, "solvedFrom": camera_service.solved_from(str(video), [], "auto")}
        self.assertFalse(camera_service.better_before(other, path))
        path.write_text(json.dumps({key: value for key, value in first.items() if key != "solvedFrom"}))
        self.assertFalse(camera_service.better_before(doc, path))

    def test_an_earlier_camera_that_is_not_better_is_replaced(self):
        self.solved(solve3d=too_big)
        path = self.folder / camera_service.CAMERA_FILE
        first = path.stat().st_mtime_ns
        status = self.solved(solve3d=too_big)
        self.assertEqual(status["status"], "complete")
        self.assertNotEqual(path.stat().st_mtime_ns, first)

    # Camera's own tests run there.
    test_a_busy_card_at_any_stage_leaves_the_good_camera_as_it_was = None
    test_without_an_earlier_camera_nothing_is_written = None
    test_a_cancel_that_is_accepted_saves_nothing_and_a_saved_solve_refuses_it = None
    test_a_solve_that_gives_way_stays_in_line_and_is_solved_later = None
    test_a_solve_is_called_off_while_it_waits_or_stands_in_line = None


class Models(unittest.TestCase):
    """A full card is one thing, card.CardBusy, from wherever a model is called: no handler on
    the way, among them every path that links the shots, can take it for a failure of its own."""

    def setUp(self):
        if torch is None:
            self.skipTest("torch is not installed")
        for patch in (mock.patch.object(room.time, "sleep"), mock.patch.object(torch.cuda, "empty_cache")):
            patch.start()
            self.addCleanup(patch.stop)

    def raises_busy(self, call):
        with room.solve(), self.assertRaises(card.CardBusy):
            call()

    def joint(self):
        found = world_joint.Joint()
        found.model = object()
        return found

    def test_the_joint_run_of_the_linking(self):
        pictures = mock.Mock(images={0: 0}, masks={0: 0}, keys={1: [0]})
        image = np.zeros((28, 28, 3), np.uint8)
        with mock.patch.object(world_joint.da3, "run_window", full):
            self.raises_busy(lambda: self.joint().views([image], [image[..., 0]]))
        joint = mock.Mock(views=lambda *_: room.when_room(full))
        probe = world_chain.Probe(pictures, joint)
        self.raises_busy(lambda: probe._run([0]))
        self.raises_busy(lambda: probe.stable({"index": 1, "kind": "full3d", "solver": "solve3d", "frames": []}))

    def test_the_wide_baseline_matcher(self):
        deep = world_deep.Deep()
        deep.models = (None, None)
        image = np.zeros((8, 8, 3), np.uint8)
        with mock.patch.object(deep, "_extract", full):
            self.raises_busy(lambda: deep.matches(0, image, image, 1, image, image))
        deep = world_deep.Deep()
        with mock.patch.object(deep, "_load", full), mock.patch.object(world_deep, "DISK", Path(__file__)), \
                mock.patch.object(world_deep, "GLUE", Path(__file__)):
            self.raises_busy(deep.ready)

    def test_the_learned_flow(self):
        flow = deepflow.DeepFlow()
        with mock.patch.object(flow, "_run", full), mock.patch.object(flow, "release"):
            self.raises_busy(lambda: flow(None, None))

    def test_the_cut_finder_and_the_vertical(self):
        net = mock.Mock()
        with mock.patch.object(cuts, "network", lambda: net), mock.patch.object(cuts, "_run", full), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(card, "wait"):
            self.raises_busy(lambda: cuts.probabilities(np.zeros((3, 27, 48, 3), np.uint8)))
        with mock.patch.object(gravity, "_model"), mock.patch.object(gravity, "_calibrate", full), \
                mock.patch.object(gravity, "_read_frames", lambda *_: {0: None}), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(card, "wait"):
            self.raises_busy(lambda: gravity._readings("v.mp4", [0]))


class SceneRetry(unittest.TestCase):
    def test_a_background_solve_that_found_the_card_busy_is_asked_for_once_more(self):
        queue = []
        background = camera_api.Background()
        with mock.patch.object(job_line, "executor", mock.Mock(spec=["submit"],
                               submit=lambda run, *args: queue.append((run, args)))), \
                mock.patch.object(job_line.scene_builds, "camera_began"), mock.patch.object(card, "wait"), \
                mock.patch.object(camera_jobs.cameras, "status", return_value={"status": "error"}), \
                mock.patch.object(camera_jobs, "camera_job", return_value=("alpha", {})), \
                mock.patch.object(camera_api, "solve_camera") as solve:
            background.turn(lambda _folder: camera_service.BUSY, Path("alpha"))
            self.assertEqual(len(queue), 1)
            run, args = queue.pop()
            run(*args)
            solve.assert_called_once_with("alpha", {}, "auto", background)
            background.turn(lambda _folder: camera_service.BUSY, Path("alpha"))
            self.assertEqual(queue, [])

    def test_any_work_somebody_asked_for_goes_first(self):
        def waiting(work):
            return mock.Mock(ahead=lambda wanted: (0, work) if wanted(work, ()) else None)

        for work, first in ((frames_api.find_shots, True), (camera_jobs.cameras._solve, True),
                            (camera_api.background.turn, False), (cast_scanning.scan_cast, False)):
            with self.subTest(work=work.__name__), mock.patch.object(job_line, "executor", waiting(work)):
                self.assertEqual(camera_api.persons_work_waits(), first)


class Background(unittest.TestCase):
    def test_a_scene_solve_waiting_for_the_card_leaves_the_line_to_a_run(self):
        queue, waiting = [], [{}, {"job": 1}]

        def work(_folder):
            card.wait("depth")

        with mock.patch.object(job_line, "executor", mock.Mock(spec=["submit"],
                               submit=lambda run, *args: queue.append((run, args)))), \
                mock.patch.object(job_line, "places", lambda: waiting.pop(0) if waiting else {}), \
                mock.patch.object(job_line.scene_builds, "camera_began"), \
                mock.patch.object(job_line.scene_builds, "camera_gave_way") as back, \
                mock.patch.object(card, "free", lambda: 0), mock.patch.object(card, "release", lambda: None), \
                mock.patch.object(card, "POLL", .01):
            camera_api.background.turn(work, Path("alpha"))
        back.assert_called_once_with("alpha")
        self.assertEqual(queue, [(camera_api.background.turn, (work, Path("alpha")))])


class Clean(unittest.TestCase):
    """What there was stays until a step has succeeded."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.clean = self.folder / clean_service.FOLDER
        self.clean.mkdir()
        self.before = {"clean.mp4": b"video", "report.json": b'{"underPeople": 0}', "found.npz": b"masks",
                       "found.json": b'{"ranges": [{"start": 0, "end": 2}]}', "found.jpg": b"picture"}
        for name, data in self.before.items():
            (self.clean / name).write_bytes(data)

    def files(self):
        return {path.name: path.read_bytes() for path in self.clean.iterdir() if path.name != "state.json"}

    def test_a_cancelled_or_refused_step_keeps_the_earlier_result(self):
        inline = mock.Mock(submit=lambda run, *args: run(*args))
        for step in clean_service.STEPS:
            for how in ("cancel while waiting", "cancel while working", "busy"):
                def work(*_args, how=how, **_kwargs):
                    if how == "cancel while working":
                        jobs.cancel(self.folder)
                        stop.check()
                    busy()

                jobs = clean_service.CleanJobs(find=work, remove=work)
                wait = busy if how == "busy" else (lambda *_: None)
                with self.subTest(step=step, how=how), mock.patch.object(card, "wait", wait), \
                        mock.patch.object(clean_service, "video_info", lambda _video: {}):
                    queue = []
                    if how == "cancel while waiting":
                        jobs.start(self.folder, "v.mp4", step, mock.Mock(submit=lambda *a: queue.append(a)))
                        jobs.cancel(self.folder)
                        queue[0][0](*queue[0][1:])
                    else:
                        jobs.start(self.folder, "v.mp4", step, inline)
                    self.assertEqual(self.files(), self.before)
                    said = jobs.status(self.folder)
                    self.assertEqual(said["status"], "error" if how == "busy" else "complete")
                    self.assertIsNotNone(said["report"])


class Shots(Base):
    def setUp(self):
        super().setUp()
        self.queue = []
        (self.jobs / "alpha" / "preview.mp4").write_bytes(b"video")
        for patch in (mock.patch.object(job_line, "executor", mock.Mock(submit=lambda run, *args: self.queue.append((run, args)))),
                      mock.patch.dict(frames_api.shot_searches, clear=True),
                      mock.patch.dict(frames_api.shot_tickets, clear=True),
                      mock.patch.object(job_records.review, "job_cuts", return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)

    def ask(self):
        return self.client.get("/api/videos/alpha/shots", headers=HOST)

    def run_next(self):
        run, args = self.queue.pop(0)
        run(*args)

    def test_a_card_that_never_frees_is_said_and_searched_again_later(self):
        self.assertEqual(self.ask().status_code, 202)
        with mock.patch.object(job_records.review, "find_cuts", busy):
            self.run_next()
        self.assertEqual(self.ask().json["error"], card.FULL)
        self.assertEqual((self.ask().status_code, len(self.queue)), (202, 1))

    def test_a_search_can_be_called_off(self):
        self.assertEqual(self.client.delete("/api/videos/alpha/shots", headers=HOST).status_code, 409)
        self.ask()
        self.assertEqual(self.client.delete("/api/videos/alpha/shots", headers=HOST).status_code, 200)
        with mock.patch.object(job_records.review, "find_cuts") as find:
            self.run_next()
        find.assert_not_called()
        self.assertEqual((self.ask().status_code, len(self.queue)), (202, 1))


class Step(unittest.TestCase):
    def test_the_card_a_stage_needs_is_chosen_by_its_key(self):
        job = {"stages": [{"key": "pose", "label": "Reading poses", "status": "running"}]}
        self.assertEqual(job_runs.CARD_STAGES.get(job_line.running_key(job), "follow"), "fab")


# the page's button: a browser names its origin, which is what says a person cancels
BUTTON = {**HOST, "Origin": "http://127.0.0.1"}


class CalledOff(Base):
    def test_a_cancel_closes_the_request_made_on_any_member_of_the_scene(self):
        row = request_book.book().add("camera", "beta", {"path": "", "payload": {}}, "camera")
        with mock.patch.object(camera_jobs.camera_service, "scene_mates", return_value=["alpha", "beta"]), \
                mock.patch.object(camera_jobs.cameras, "cancel", lambda folder: folder.name == "alpha"), \
                mock.patch.object(camera_jobs, "camera_job", return_value=("alpha", {})):
            self.assertEqual(self.client.delete("/api/videos/alpha/camera", headers=BUTTON).status_code, 200)
        self.assertEqual(request_book.book().get(row)["state"], "cancelled")

    def test_a_cancelled_request_is_not_made_again_at_the_next_start(self):
        for kind, jobs in (("camera", camera_jobs.cameras), ("clean", camera_jobs.cleans)):
            row = request_book.book().add(kind, "alpha", {"path": "", "payload": {}}, kind)
            with self.subTest(kind=kind), mock.patch.object(jobs, "cancel", return_value=True), \
                    mock.patch.object(camera_jobs, "camera_job", return_value=("alpha", {})):
                self.assertEqual(self.client.delete(f"/api/videos/alpha/{kind}", headers=BUTTON).status_code, 200)
                self.assertEqual(request_book.book().get(row)["state"], "cancelled")


class SceneCamera(unittest.TestCase):
    def test_a_solve_called_off_is_neither_a_try_nor_asked_again(self):
        builds = object.__new__(type(job_line.scene_builds))
        builds.lock = __import__("threading").RLock()
        build = {"follow": "alpha", "cameraTries": 1}
        builds.every, builds._save = lambda: [build], lambda _build: None
        builds.camera_gave_way("alpha")
        self.assertEqual(build["cameraTries"], 0)
        builds.camera_cancelled("alpha")
        self.assertEqual(build, {})


class AnswersMeanwhile(unittest.TestCase):
    def test_a_skip_given_while_the_queue_is_built_is_kept(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "rig.json").write_text("{}")
        calls = []

        def built(_folder, _anchors, _smooth, _detector, state):
            calls.append(list(state["skips"]))
            if len(calls) == 1:
                agent_queue.record(folder, [[0, 5]], [], False, .5)
            return {"tasks": [], "checks": [], "skips_remembered": len(state["skips"])}, []

        with mock.patch.object(agent_queue, "_found", built):
            queue = agent_queue.build(folder, [], detector=object())
        self.assertEqual((calls, queue["skips_remembered"]), ([[], [[0, 5]]], 1))
        self.assertEqual(json.loads((folder / agent_queue.STATE_FILE).read_text())["skips"], [[0, 5]])


if __name__ == "__main__":
    unittest.main()

"""Where the wait for the card stands: before each heavy stage, and no worse reader when it is full."""

import fcntl
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server
from clip2rig import card
from clip2rig.camera import service as camera_service
from clip2rig.clean import export
from tests.test_clean_api import Api

try:
    import torch
except ImportError:
    torch = None


class Reached(Exception):
    pass


def at_the_gate(testcase):
    """card.wait stops the caller, so what follows it must not have run."""
    wait = mock.patch.object(card, "wait", side_effect=Reached)
    testcase.addCleanup(wait.stop)
    return wait.start()


class Gates(unittest.TestCase):
    def test_tracking_waits_before_any_model_is_loaded(self):
        from clip2rig.tracking import subject_tracking, detectors

        wait = at_the_gate(self)
        info = {"frameCount": 10, "fps": 30., "width": 64, "height": 64}
        with mock.patch.object(detectors, "models") as models, \
                mock.patch.object(subject_tracking.transitions, "shot_starts", return_value=[0, 10]), \
                mock.patch("clip2rig.job_cache.JobCache"), self.assertRaises(Reached):
            subject_tracking.track_subject(Path(tempfile.mkdtemp()) / "v.mp4", info, {}, Path("/x"), mock.Mock())
        wait.assert_called_once_with("follow")
        models.assert_not_called()

    def test_the_camera_model_waits_before_it_goes_on_the_card(self):
        from clip2rig.camera import da3

        if torch is None:
            self.skipTest("torch is not installed")
        wait = at_the_gate(self)
        model, home = mock.Mock(), Path(tempfile.mkdtemp())
        (home / "size").mkdir()
        for name in ("config.json", "model.safetensors"):
            (home / "size" / name).touch()
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(da3, "weights_dir", return_value=home), \
                mock.patch.object(da3, "_on_cpu", return_value=model), self.assertRaises(Reached):
            with da3.loaded("size"):
                pass
        wait.assert_called_once_with("depth")
        model.cuda.assert_not_called()

    def test_a_session_that_fell_back_to_the_cpu_is_a_full_card(self):
        from clip2rig.tracking import detectors

        fell = mock.Mock(session=mock.Mock(get_providers=lambda: ["CPUExecutionProvider"]))
        with self.assertRaises(RuntimeError) as raised:
            detectors.on_card(fell, "cuda")
        self.assertTrue(card.out_of_memory(raised.exception))
        self.assertIs(detectors.on_card(fell, "cpu"), fell)

    def test_no_vertical_is_not_the_answer_to_a_full_card(self):
        from clip2rig.camera import gravity

        with mock.patch.object(gravity, "_read_frames", return_value={0: None}), \
                mock.patch.object(gravity, "_on_gpu", side_effect=RuntimeError("CUDA out of memory")), \
                mock.patch.object(gravity, "_calibrate") as on_the_cpu, self.assertRaises(RuntimeError):
            gravity._readings("v.mp4", [0])
        on_the_cpu.assert_not_called()


class Camera(unittest.TestCase):
    def solve(self, extract, **card_patches):
        folder = Path(tempfile.mkdtemp())
        jobs = camera_service.CameraJobs(extract)
        with mock.patch.multiple(card, POLL=.01, PAUSES=(0., .01, .01), **card_patches):
            jobs.start(folder, "v.mp4", {}, list, "auto", mock.Mock(submit=lambda run, *args: run(*args)))
        return json.loads((folder / camera_service.STATE_FILE).read_text())

    def test_a_card_that_never_frees_says_what_to_close(self):
        extract = mock.Mock(side_effect=card.CardBusy(card.FULL))
        state = self.solve(extract)
        self.assertEqual((state["status"], state["error"]), ("error", camera_service.NO_ROOM + "."))

    def test_a_solve_the_card_ran_out_under_is_made_again_a_few_times(self):
        extract = mock.Mock(side_effect=RuntimeError("CUDA out of memory"))
        state = self.solve(extract, free=lambda: None)
        self.assertEqual((extract.call_count, state["error"]), (4, camera_service.NO_ROOM + "."))


class Clean(Api):
    def test_a_search_does_not_wait_for_the_lock_the_caller_may_hold(self):
        with open(export.GPU_LOCK, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.assertEqual(self.post("find").status_code, 202)
            self.assertEqual(self.view()["status"], "found")

    def test_a_card_that_never_frees_says_what_to_close(self):
        with mock.patch.object(card, "wait", side_effect=card.CardBusy(card.FULL)):
            self.post("find")
        view = self.view()
        self.assertEqual((view["status"], view["error"]), ("error", card.FULL))


if __name__ == "__main__":
    unittest.main()

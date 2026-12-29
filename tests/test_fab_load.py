"""FAB's weights are built without the random draw, and only if all get loaded."""

import hashlib
import importlib
import pickle
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from clip2rig.pose import fab_park, fab_reader, fab_retry
from clip2rig.tracking import detectors, pose_reading

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class UnfilledWeightsTests(unittest.TestCase):
    def test_random_initialisation_leaves_nan_until_loaded(self):
        reference = torch.nn.Linear(4, 3)
        with fab_reader.unfilled_weights():
            model = torch.nn.Linear(4, 3)
        self.assertFalse(fab_reader.all_filled(model))
        model.load_state_dict(reference.state_dict())
        self.assertTrue(fab_reader.all_filled(model))
        torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)

    def test_constants_and_integers_are_untouched(self):
        with fab_reader.unfilled_weights():
            zeros = torch.nn.init.zeros_(torch.empty(3))
            steps = torch.arange(3)
        self.assertEqual(zeros.tolist(), [0., 0., 0.])
        self.assertEqual(steps.tolist(), [0, 1, 2])


class Predictor:
    def __init__(self, filled, backend="torch"):
        self.filled = filled
        self.backend = backend
        self.model = self


@unittest.skipIf(torch is None, "torch is not installed")
class ReaderFallbackTests(unittest.TestCase):
    def load(self, *built, skip="1"):
        fab_reader.reader.cache_clear()
        self.addCleanup(fab_reader.reader.cache_clear)
        with mock.patch.object(fab_reader, "build", side_effect=built) as build, \
                mock.patch.object(fab_reader, "engine_file", lambda: None), \
                mock.patch.object(fab_reader, "all_filled", lambda model: model.filled), \
                mock.patch.dict("os.environ", {"CLIP2RIG_FAB_SKIP_INIT": skip}):
            return fab_reader.reader(), build.call_count

    def test_complete_fast_load_is_used(self):
        good = Predictor(True)
        self.assertEqual(self.load(good), (good, 1))

    def test_missing_weight_loads_again_and_says_so(self):
        again = Predictor(True)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.load(Predictor(False), again), (again, 2))

    def test_failing_fast_load_loads_again(self):
        again = Predictor(True)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.load(RuntimeError("no"), again), (again, 2))

    def test_a_full_card_is_not_loaded_a_second_time(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.load(RuntimeError("CUDA out of memory"), Predictor(True))

    def test_switched_off(self):
        only = Predictor(False)
        self.assertEqual(self.load(only, skip="0"), (only, 1))


@unittest.skipIf(torch is None, "torch is not installed")
class EngineFallbackTests(unittest.TestCase):
    def load(self, *built, path="/engines/body-m1.engine"):
        fab_reader.reader.cache_clear()
        fab_reader._engine_failed.clear()
        self.addCleanup(fab_reader.reader.cache_clear)
        self.addCleanup(fab_reader._engine_failed.clear)
        with mock.patch.object(fab_reader, "build", side_effect=built) as build, \
                mock.patch.object(fab_reader, "all_filled", lambda model: model.filled), \
                mock.patch.object(fab_reader, "engine_file", lambda: path):
            return fab_reader.reader(), build.call_args_list

    def test_engine_is_used_even_for_a_short_video(self):
        found = Predictor(True, "/engines/body-m1.engine")
        predictor, calls = self.load(found)
        self.assertIs(predictor, found)
        self.assertEqual(calls, [mock.call(True, body_engine="/engines/body-m1.engine")])

    def test_a_full_card_does_not_count_against_the_engine(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.load(RuntimeError("CUDA out of memory"), Predictor(True))
        self.assertEqual(fab_reader._engine_failed, set())

    def test_unusable_engine_takes_todays_path_and_says_so(self):
        eager = Predictor(True)
        with self.assertLogs(level="WARNING"):
            predictor, calls = self.load(RuntimeError("other GPU"), RuntimeError("other GPU"), eager)
        self.assertIs(predictor, eager)
        self.assertEqual(calls[-1], mock.call(False))

    def test_engine_that_fails_while_reading_is_replaced(self):
        frames = [np.zeros((64, 64, 3), np.uint8)] * 2
        engine, eager = Predictor(True, "x.engine"), Predictor(True)

        def read(predictor, frame, box):
            if predictor is engine:
                raise RuntimeError("execution failed")
            return None, None

        with mock.patch.object(fab_reader, "available", lambda: True), \
                mock.patch.object(fab_reader, "free_gpu", lambda: None), \
                mock.patch.object(fab_reader, "release", lambda: None), \
                mock.patch.object(fab_reader, "reader", side_effect=[engine, eager]), \
                mock.patch.object(fab_reader, "read_with_yaw", read), \
                mock.patch.object(detectors, "release_onnx_models", lambda: None), \
                mock.patch.object(pose_reading, "decode_frames", lambda *_: enumerate(frames)), \
                self.assertLogs(level="WARNING"):
            owner = {i: (0, np.array([0., 0., 64., 64.])) for i in range(2)}
            result = pose_reading.fab_pass(None, None, [None, None], [0, 1], {}, owner, lambda *_: None)
        self.assertEqual(result, ([], [], {}))
        self.assertIn("x.engine", fab_reader._engine_failed)
        fab_reader._engine_failed.clear()


def fake_fab(predictor):
    """The parts of FAB a load goes through, with `predictor` as FABPredictor."""
    sam3d = types.ModuleType("fab.models.meta_arch.sam3d_body")
    sam3d.create_backbone = lambda name, cfg=None: torch.nn.Linear(4, 3)
    names = {"fab": types.ModuleType("fab"), "fab.models": types.ModuleType("fab.models"),
             "fab.models.meta_arch": types.ModuleType("fab.models.meta_arch"),
             "fab.models.meta_arch.sam3d_body": sam3d,
             "fab.decoder_model": types.ModuleType("fab.decoder_model"),
             "fab.predictor": types.ModuleType("fab.predictor")}
    names["fab"].models = names["fab.models"]
    names["fab"].decoder_model = names["fab.decoder_model"]
    names["fab.models"].meta_arch = names["fab.models.meta_arch"]
    names["fab.models.meta_arch"].sam3d_body = sam3d
    names["fab.decoder_model"].build_fab_decoder = None
    names["fab.predictor"].FABPredictor = lambda *_, **__: predictor(sam3d)
    return names, sam3d


@unittest.skipIf(torch is None, "torch is not installed")
class HostMemoryTests(unittest.TestCase):
    """A load holds about 6 GB of host memory it does not need."""

    def built(self, model):
        def predictor(sam3d):
            body = torch.nn.Module()
            body.backbone = sam3d.create_backbone("vith")
            body.to("cpu")   # load_sam_3d_body moves the whole body
            return body.backbone

        names, sam3d = fake_fab(predictor)
        create = sam3d.create_backbone
        with mock.patch.dict(sys.modules, names), mock.patch.object(fab_reader, "MODEL", model):
            backbone = fab_reader.build(False)
        self.assertIs(sam3d.create_backbone, create)
        return backbone

    def test_the_checkpoint_is_mapped_and_other_files_are_not(self):
        read = mock.Mock()
        with mock.patch.object(torch, "load", read):
            names, _sam3d = fake_fab(lambda _sam3d: [torch.load("/w/fab-l/model.pt"), torch.load("/w/shared/det.pt")])
            with mock.patch.dict(sys.modules, names), mock.patch.object(fab_reader, "MODEL", "fab-l"):
                fab_reader.build(False)
            self.assertIs(torch.load, read)
        self.assertEqual([call.kwargs for call in read.call_args_list], [{"mmap": True, "weights_only": True}, {}])

    def test_the_backbone_that_is_thrown_away_takes_no_memory(self):
        self.assertTrue(self.built("fab-l").weight.is_meta)

    def test_fab_h_keeps_its_backbone(self):
        self.assertFalse(self.built("fab-h").weight.is_meta)

    def test_freed_memory_goes_back_after_a_load_and_a_release(self):
        fab_reader.reader.cache_clear()
        self.addCleanup(fab_reader.reader.cache_clear)
        with mock.patch.object(fab_reader, "give_back") as give_back, \
                mock.patch.object(fab_reader, "engine_file", lambda: None), \
                mock.patch.object(fab_reader, "load", lambda _fast: Predictor(True)):
            fab_reader.reader()
            self.assertEqual(give_back.call_count, 1)
            fab_reader.release()
        self.assertEqual(give_back.call_count, 2)


@unittest.skipIf(torch is None, "torch is not installed")
class BeforeLoadTests(unittest.TestCase):
    def test_camera_models_are_dropped_before_a_load(self):
        fake = {module: mock.Mock() for module, _name in fab_reader.HOST_MODELS}
        with mock.patch.dict(sys.modules, fake):
            fab_reader.free_gpu()
        for module, name in fab_reader.HOST_MODELS:
            getattr(fake[module], name).cache_clear.assert_called_once_with()

    def test_every_named_camera_model_exists(self):
        for module, name in fab_reader.HOST_MODELS:
            self.assertTrue(hasattr(getattr(importlib.import_module(module), name), "cache_clear"), module)


@unittest.skipIf(torch is None, "torch is not installed")
class TwoBuildsTests(unittest.TestCase):
    def test_a_second_build_waits_and_leaves_nothing_patched(self):
        inside, leave, entered = threading.Event(), threading.Event(), []

        def predictor(_sam3d):
            entered.append(1)
            inside.set()
            leave.wait(5)

        read = torch.load
        names, sam3d = fake_fab(predictor)
        create = sam3d.create_backbone
        with mock.patch.dict(sys.modules, names), mock.patch.object(fab_reader, "MODEL", "fab-l"):
            first, second = (threading.Thread(target=fab_reader.build, args=(False,)) for _ in range(2))
            first.start()
            self.assertTrue(inside.wait(5))
            second.start()
            second.join(.2)
            self.assertEqual(len(entered), 1)          # the second is waiting
            leave.set()
            first.join(5)
            second.join(5)
        self.assertEqual(len(entered), 2)
        self.assertIs(torch.load, read)
        self.assertIs(sam3d.create_backbone, create)


@unittest.skipIf(torch is None, "torch is not installed")
class LeanLoadTests(unittest.TestCase):
    """Nothing a load makes and never uses, and nothing sent to the card only to be overwritten."""

    def model(self):
        root = torch.nn.Module()
        root.body = torch.nn.Module()
        root.body.backbone = torch.nn.Linear(4, 3)
        root.body.head = torch.nn.Linear(3, 2)
        root.body.extra = torch.nn.Linear(2, 2)
        return root

    def test_checkpoint_weights_get_room_without_their_values(self):
        model = self.model()
        extra = model.body.extra.weight.detach().clone()
        names = {"body.backbone.weight", "body.head.weight"}
        fab_reader.room_for(model, names, "cpu")
        self.assertEqual(model.body.backbone.weight.dtype, torch.bfloat16)
        self.assertEqual(model.body.head.weight.dtype, torch.float32)
        self.assertTrue(model.body.backbone.weight.isnan().all())
        self.assertTrue(model.body.head.weight.isnan().all())
        torch.testing.assert_close(model.body.extra.weight, extra, rtol=0, atol=0)

    def test_loading_the_checkpoint_fills_that_room(self):
        reference, model = self.model(), self.model()
        fab_reader.room_for(model, set(reference.state_dict()), "cpu")
        model.load_state_dict(reference.state_dict())
        self.assertTrue(fab_reader.all_filled(model))
        torch.testing.assert_close(model.body.head.weight, reference.body.head.weight, rtol=0, atol=0)
        torch.testing.assert_close(model.body.backbone.weight, reference.body.backbone.weight.to(torch.bfloat16),
                                   rtol=0, atol=0)

    def test_the_names_the_checkpoint_fills_are_noted(self):
        state = {"model": {"a": 1, "b": 2}, "ema": {"c": 3}}
        names = set()
        with mock.patch.object(torch, "load", lambda *_, **__: state), \
                mock.patch.object(fab_reader, "MODEL", "fab-l"), \
                fab_reader.mapped_checkpoints(names):
            torch.load("/w/shared/det.pt")
            self.assertEqual(names, set())
            torch.load("/w/fab-l/model.pt")
        self.assertEqual(names, {"a", "b", "c"})

    def test_the_rig_is_read_to_the_host_where_the_body_is_built(self):
        read = mock.Mock()
        with mock.patch.object(torch.jit, "load", read):
            with fab_reader.rig_on_host():
                torch.jit.load("/a/assets/mhr_model.pt", map_location="cuda")
                torch.jit.load("/a/other.pt", map_location="cuda")
            self.assertIs(torch.jit.load, read)
        self.assertEqual([call.kwargs["map_location"] for call in read.call_args_list], ["cpu", "cuda"])

    def test_the_detector_and_body_models_the_reader_never_uses_are_not_loaded(self):
        asked = {}
        names, _sam3d = fake_fab(lambda _sam3d: None)
        names["fab.predictor"].FABPredictor = lambda *_, **options: asked.update(options)
        with mock.patch.dict(sys.modules, names), mock.patch.object(fab_reader, "MODEL", "fab-l"):
            fab_reader.build(False)
        self.assertEqual(asked["detector"], "")
        self.assertFalse(Path(asked["bm_dir"]).exists())


@unittest.skipIf(torch is None, "torch is not installed")
class CheckpointCheckTests(unittest.TestCase):
    """A weight the checkpoint did not give must stop the load, not be read with."""

    def model(self):
        root = torch.nn.Module()
        root.body = torch.nn.Module()
        root.body.head = torch.nn.Linear(3, 2)
        root.body.head_pose = torch.nn.Module()
        root.body.head_pose.mhr = torch.nn.Linear(2, 2)
        return root

    def load(self, state):
        model = self.model()
        fab_reader.check_keys(model)
        model.load_state_dict(state, strict=False)
        return model

    def state(self):
        return {key: value for key, value in self.model().state_dict().items() if ".mhr." not in key}

    def test_the_rig_that_has_its_own_file_may_be_absent(self):
        self.load(self.state())

    def test_any_other_absent_weight_stops_the_load_and_is_named(self):
        state = self.state()
        del state["body.head.bias"]
        with self.assertRaisesRegex(fab_reader.CheckpointError, "body.head.bias"):
            self.load(state)

    def test_a_weight_the_model_has_no_place_for_stops_the_load(self):
        with self.assertRaisesRegex(fab_reader.CheckpointError, "body.other.weight"):
            self.load({**self.state(), "body.other.weight": torch.zeros(1)})

    def test_a_checkpoint_weight_still_empty_stops_the_load(self):
        model = self.model()
        fab_reader.room_for(model, {"body.head.weight"}, "cpu")
        with self.assertRaisesRegex(fab_reader.CheckpointError, "body.head.weight"):
            fab_reader.check_loaded(model, {"body.head.weight"})
        fab_reader.check_loaded(model, {"body.head.bias"})

    def test_the_slow_load_is_checked_too_and_a_bad_checkpoint_is_not_retried(self):
        for skip in ("0", "1"):
            with mock.patch.object(fab_reader, "build",
                                   side_effect=fab_reader.CheckpointError("bad")) as build, \
                    mock.patch.dict("os.environ", {"CLIP2RIG_FAB_SKIP_INIT": skip}):
                with self.assertRaises(fab_reader.CheckpointError):
                    fab_reader.load(False)
            self.assertEqual(build.call_count, 1)

    def test_every_build_checks_what_the_checkpoint_named(self):
        model = self.model()

        def predictor(_sam3d):
            torch.load("/w/fab-l/model.pt")
            model.body.head.weight.data.fill_(float("nan"))
            return types.SimpleNamespace(model=model)

        with mock.patch.object(torch, "load", lambda *_, **__: {"model": {"body.head.weight": 0}}):
            names, _sam3d = fake_fab(predictor)
            with mock.patch.dict(sys.modules, names), mock.patch.object(fab_reader, "MODEL", "fab-l"):
                with self.assertRaises(fab_reader.CheckpointError):
                    fab_reader.build(False)


class RunsCode:
    def __init__(self, canary):
        self.canary = canary

    def __reduce__(self):
        return Path.write_text, (self.canary, "ran")


@unittest.skipIf(torch is None, "torch is not installed")
class HostileWeights(unittest.TestCase):
    """A weight file can hold code, which a careless load runs."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.canary, self.weights = root / "canary", root / "fab-l" / "model.pt"
        self.weights.parent.mkdir()
        torch.save({"model": {}, "x": RunsCode(self.canary)}, self.weights)
        for patch in (mock.patch.dict("os.environ", {"FAB_WEIGHTS": temp.name, "FAB_HOME": temp.name}),
                      mock.patch.object(fab_reader, "MODEL", "fab-l")):
            patch.start()
            self.addCleanup(patch.stop)

    def trusted(self):
        found = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        return mock.patch.dict(fab_park.SHA256, {"fab-l/model.pt": found})

    def test_a_file_that_is_not_the_published_one_is_not_opened(self):
        asked = mock.Mock()
        names, _sam3d = fake_fab(asked)
        with mock.patch.dict(sys.modules, names), self.assertRaisesRegex(OSError, "docs/fab.md") as raised:
            fab_reader.load(False)
        self.assertIn(hashlib.sha256(self.weights.read_bytes()).hexdigest(), str(raised.exception))
        asked.assert_not_called()

    def test_no_load_runs_code_even_from_a_file_with_the_right_hash(self):
        def fabs_own(_sam3d):
            torch.load(str(self.weights), map_location="cpu", weights_only=False)

        names, _sam3d = fake_fab(fabs_own)
        with self.trusted(), mock.patch.dict(sys.modules, names):
            for load in (lambda: fab_reader.build(False), lambda: fab_park.plan(torch.nn.Identity())):
                with self.assertRaises(pickle.UnpicklingError):
                    load()
        self.assertFalse(self.canary.exists())

    def test_a_file_is_hashed_once_until_it_changes(self):
        with self.trusted(), mock.patch.object(fab_park.hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            fab_park.check_files()
            fab_park.check_files()
            self.assertEqual(digest.call_count, 1)
            self.weights.write_bytes(b"another")
            with self.assertRaises(fab_park.UnknownWeights):
                fab_park.check_files()


class RetryFailureTests(unittest.TestCase):
    def run_pass(self, error):
        first = {name: (np.array([1., 1.]), True) for name in (*fab_reader.MHR_INDEX, "neck", "pelvis")}
        poses = [None]
        with mock.patch.object(fab_reader, "available", lambda: True), \
                mock.patch.object(fab_reader, "free_gpu", lambda: None), \
                mock.patch.object(fab_reader, "release", lambda: None), \
                mock.patch.object(fab_reader, "reader", lambda *_: object()), \
                mock.patch.object(fab_reader, "read_with_yaw", lambda *_: (first, 30.)), \
                mock.patch.object(fab_retry, "opinions", lambda *_: {0: "opinion"}), \
                mock.patch.object(fab_retry, "retry", mock.Mock(side_effect=error)), \
                mock.patch.object(detectors, "second_reader", lambda *_: None), \
                mock.patch.object(detectors, "release_onnx_models", lambda: None), \
                mock.patch.object(pose_reading, "decode_frames",
                                  lambda *_: enumerate([np.zeros((64, 64, 3), np.uint8)])):
            owner = {0: (0, np.array([0., 0., 64., 64.]))}
            result = pose_reading.fab_pass(None, None, poses, [0], {}, owner, lambda *_: None,
                                               everything=True, model_dir="models")
        return first, poses, result

    def test_a_failed_retry_keeps_the_first_reading_and_says_so(self):
        with self.assertLogs(level="WARNING") as logs:
            first, poses, (changed, _disputed, facing) = self.run_pass(RuntimeError("execution failed"))
        self.assertIs(poses[0], first)
        self.assertEqual((changed, facing), ([0], {0: 30.}))
        self.assertIn("execution failed", "".join(logs.output))

    def test_a_programming_error_in_the_retry_is_not_swallowed(self):
        with self.assertRaises(TypeError):
            self.run_pass(TypeError("bug"))


class TensorRTPackagesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = mock.patch.object(sys, "path", list(sys.path))
        self.path.start()
        self.addCleanup(self.path.stop)

    def engine_file(self, installed):
        engine = self.root / "fab-l" / "body-m1.engine"
        engine.parent.mkdir()
        engine.write_bytes(b"")
        paths = mock.Mock(engines_dir=lambda _device: self.root,
                          model_file=lambda _name: self.root / "fab-l" / "model.pt")
        found = object() if installed else None
        with mock.patch.dict(sys.modules, {"fab": mock.Mock(paths=paths)}), \
                mock.patch.object(fab_reader, "ENGINE", "auto"), \
                mock.patch.object(fab_reader, "TRT_PACKAGES", self.root), \
                mock.patch.object(fab_reader.importlib.util, "find_spec", lambda _name: found):
            return fab_reader.engine_file(), engine

    def test_folder_is_appended_last_and_once(self):
        with mock.patch.object(fab_reader, "TRT_PACKAGES", self.root):
            fab_reader.add_trt_packages()
            fab_reader.add_trt_packages()
        self.assertEqual(sys.path[-1], str(self.root))
        self.assertEqual(sys.path.count(str(self.root)), 1)

    def test_missing_folder_changes_nothing(self):
        before = list(sys.path)
        with mock.patch.object(fab_reader, "TRT_PACKAGES", self.root / "absent"):
            fab_reader.add_trt_packages()
        self.assertEqual(sys.path, before)

    def test_engine_with_tensorrt_is_used(self):
        found, engine = self.engine_file(installed=True)
        self.assertEqual(found, engine)

    def test_engine_without_tensorrt_is_skipped_and_says_so(self):
        with self.assertLogs(level="WARNING"):
            found, _engine = self.engine_file(installed=False)
        self.assertIsNone(found)


if __name__ == "__main__":
    unittest.main()

"""A card another program holds: how long a solve waits, and what it tells."""

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from clip2rig import card
from clip2rig.camera import choose, da3, deepflow, extract, reuse, room, schema, service, solve3d
from clip2rig.camera import tracks as tracking
from clip2rig.camera import world_deep, world_joint
from clip2rig.interchange import service as motion_service
from tests.test_camera_extract import INFO, Fakes, planar

WAITS = int(room.WAIT_BUDGET / room.STEP)


class Card:
    """A call that the card refuses `refusals` times."""

    def __init__(self, refusals, error=lambda: torch.OutOfMemoryError("CUDA out of memory."), result="done"):
        self.left, self.calls, self.error, self.result = refusals, 0, error, result

    def __call__(self, *_args, **_kwargs):
        self.calls += 1
        if self.left:
            self.left -= 1
            raise self.error()
        return self.result


@contextlib.contextmanager
def clock():
    """The sleeps of a solve, without sleeping them; the cache calls."""
    with mock.patch.object(room.time, "sleep") as sleep, mock.patch.object(torch.cuda, "empty_cache") as empty:
        yield sleep, empty


def slept(sleep):
    return sum(call.args[0] for call in sleep.call_args_list)


class BudgetTest(unittest.TestCase):
    def test_one_allowance_for_the_whole_solve(self):
        with clock() as (sleep, _), room.solve():
            for _ in range(10):      # shots, attempts, networks
                with self.assertRaises(card.CardBusy):
                    room.when_room(Card(10 ** 6))
        self.assertEqual(slept(sleep), room.WAIT_BUDGET)
        self.assertLessEqual(room.WAIT_BUDGET, 120)

    def test_a_spent_allowance_still_tries_once(self):
        with clock() as (sleep, _), room.solve():
            with self.assertRaises(card.CardBusy):
                room.when_room(Card(10 ** 6))
            freed = Card(0)
            self.assertEqual(room.when_room(freed), "done")
        self.assertEqual((freed.calls, sleep.call_count), (1, WAITS))

    def test_the_learned_flow_that_finds_no_room_ends_the_solve(self):
        deep = deepflow.DeepFlow()
        image = np.zeros((8, 8, 3), np.uint8)
        with mock.patch.object(deep, "_run", Card(10 ** 6)), mock.patch.object(deep, "release") as release, \
                clock() as (sleep, _), room.solve(), self.assertRaises(card.CardBusy):
            deep(image, image)
        self.assertEqual(slept(sleep), room.WAIT_BUDGET)
        release.assert_called()

    def test_the_next_solve_has_its_own(self):
        with clock() as (sleep, _):
            for _ in range(2):
                with room.solve(), self.assertRaises(card.CardBusy):
                    room.when_room(Card(10 ** 6))
        self.assertEqual(slept(sleep), 2 * room.WAIT_BUDGET)

    def test_the_driver_and_torch_words_are_both_a_full_card(self):
        for error in (lambda: RuntimeError("CUDA error: out of memory"), lambda: da3.OutOfMemory("full"),
                      lambda: torch.OutOfMemoryError()):
            with clock():
                self.assertEqual(room.when_room(Card(1, error)), "done")
        with clock() as (sleep, _), self.assertRaises(RuntimeError):
            room.when_room(Card(1, lambda: RuntimeError("shapes do not match")))
        sleep.assert_not_called()

    def test_it_sleeps_with_the_failed_try_gone_from_the_card(self):
        order, handled = [], []

        def sleeping(_seconds):
            order.append("sleep")
            handled.append(sys.exc_info()[0])

        with mock.patch.object(room.time, "sleep", sleeping), \
                mock.patch.object(torch.cuda, "empty_cache", lambda: order.append("empty")):
            room.when_room(Card(1), undo=lambda: order.append("undo"))
        self.assertEqual(order, ["undo", "empty", "sleep"])
        self.assertEqual(handled, [None])      # inside the handler the traceback holds the tensors


class Model:
    def __init__(self, refusals=0, error=lambda: RuntimeError("CUDA error: out of memory")):
        self.cuda = Card(refusals, error)
        self.cpu = mock.Mock()


@contextlib.contextmanager
def installed(model):
    with tempfile.TemporaryDirectory() as home:
        folder = Path(home) / da3.model_name()
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_text("")
        with mock.patch.object(da3, "weights_dir", lambda: Path(home)), \
                mock.patch.object(da3, "_on_cpu", lambda *_: model), \
                mock.patch.object(torch.cuda, "is_available", lambda: True):
            yield


class DepthNetworkTest(unittest.TestCase):
    @unittest.skipIf(torch.version.cuda is None, "needs the CUDA build of torch")
    def test_loading_is_waited_for_and_a_half_move_is_taken_back_first(self):
        model = Model(2)
        with installed(model), clock() as (sleep, _), da3.loaded() as found:
            self.assertIs(found, model)
            self.assertEqual(model.cpu.call_count, 2)
        self.assertEqual((model.cuda.calls, sleep.call_count), (3, 2))

    @unittest.skipIf(torch.version.cuda is None, "needs the CUDA build of torch")
    def test_a_card_that_stays_full_at_load_is_named_as_such(self):
        with installed(Model(10 ** 6)), clock(), self.assertRaises(card.CardBusy):
            with da3.loaded():
                pass

    def test_a_full_card_during_a_window_is_the_error_that_is_waited_for(self):
        def model(*_args, **_kwargs):
            raise torch.OutOfMemoryError("CUDA out of memory.")

        with mock.patch.object(torch.Tensor, "cuda", lambda self: self), \
                mock.patch.object(torch.cuda, "empty_cache") as empty, self.assertRaises(da3.OutOfMemory):
            da3.run_window(model, [np.zeros((14, 14, 3), np.uint8)] * 2)
        empty.assert_called()

    def test_the_network_is_made_with_its_head_in_chunks(self):
        head = types.SimpleNamespace(forward=lambda feats, chunk_size=8: chunk_size)
        model = mock.Mock(head=head)
        modules = {"omegaconf": types.SimpleNamespace(OmegaConf=types.SimpleNamespace(create=lambda x: x)),
                   "safetensors": types.ModuleType("safetensors"),
                   "safetensors.torch": types.SimpleNamespace(load_file=lambda _: {}),
                   "depth_anything_3": types.ModuleType("depth_anything_3"),
                   "depth_anything_3.cfg": types.SimpleNamespace(create_object=lambda _: model)}
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(sys.modules, modules), \
                mock.patch.object(da3, "_check_keys"), mock.patch.object(sys, "path", list(sys.path)):
            config = Path(home) / "config.json"
            config.write_text('{"config": {}}')
            da3._on_cpu.__wrapped__(home, str(config), "weights")
        self.assertEqual(head.forward(None), da3.HEAD_CHUNK)

    def sizes_tried(self, count):
        tried = []

        def window(_model, images, _ray=False):
            tried.append(len(images))
            raise da3.OutOfMemory("full")

        with mock.patch.object(da3, "run_window", window), clock(), room.solve(), \
                contextlib.suppress(card.CardBusy), self.assertLogs(da3.log, "WARNING"):
            da3._run_all(None, list(range(count)), da3.WINDOW, False, None)
        return tried[WAITS:]      # past the waiting

    def test_sizes_that_give_the_same_windows_are_not_tried_again(self):
        self.assertEqual(self.sizes_tried(12), [12, 8, 4])     # 16 is the same run of 12 as 32

    def estimate(self, count, refusals):
        def window(_model, images, _ray=False):
            if card[0]:
                card[0] -= 1
                raise da3.OutOfMemory("full")
            n = len(images)
            return np.tile(np.eye(4), (n, 1, 1)), np.tile(np.eye(3), (n, 1, 1)), np.ones((n, 4, 4)), np.ones((n, 4, 4))

        def frames(_video, _width, _height, span, **_kwargs):
            return ((n, np.zeros((4, 4, 3), np.uint8)) for n in range(*span[0]))

        card = [refusals]
        with mock.patch.object(da3, "run_window", window), mock.patch.object(da3, "video_frames", frames), \
                mock.patch.object(da3, "loaded", lambda _size: contextlib.nullcontext()), clock(), room.solve():
            return da3.estimate("clip.mp4", INFO, 0, np.arange(count))

    def test_a_short_shot_that_fits_one_run_is_not_called_halved(self):
        found = self.estimate(12, 0)
        self.assertEqual((found.window, found.halved), (12, False))

    def test_a_short_shot_that_was_split_is(self):
        with self.assertLogs(da3.log, "WARNING"):
            found = self.estimate(12, WAITS + 1)
        self.assertEqual((found.window, found.halved), (8, True))

    def test_linking_waits_for_a_window_too(self):
        card = Card(2, lambda: da3.OutOfMemory("full"),
                    (np.tile(np.eye(4), (1, 1, 1)), np.tile(np.eye(3), (1, 1, 1)), np.ones((1, 14, 14)), None))
        joint = world_joint.Joint()
        joint.model = object()
        with mock.patch.object(da3, "run_window", card), clock(), room.solve():
            views = joint.views([np.zeros((28, 28, 3), np.uint8)], [np.zeros((28, 28), np.uint8)])
        self.assertEqual((len(views), card.calls), (1, 3))

    def test_the_wide_matcher_waits_to_load(self):
        deep = world_deep.Deep()
        card = Card(2, result=("extractor", "matcher"))
        with mock.patch.object(deep, "_load", card), mock.patch.object(Path, "is_file", lambda _: True), clock():
            self.assertTrue(deep.ready())
        self.assertEqual((card.calls, deep.broken), (3, False))


class CacheTest(unittest.TestCase):
    def guess(self, halved):
        initial = types.SimpleNamespace(window=16 if halved else 32, halved=halved)
        with tempfile.NamedTemporaryFile() as video, \
                mock.patch.object(da3, "estimate", return_value=initial) as estimate:
            xy = np.zeros((20, 3, 2))
            for _ in range(2):              # two solves, each asks for both camera models
                with room.solve() as solve:
                    for _ in range(2):
                        solve3d._initial_guess(video.name, INFO, 0, 20, xy, None, None)
                    self.assertEqual(solve.shot_window()["halved"], halved)
        return estimate.call_count

    def test_a_halved_run_is_not_reused_by_the_next_solve(self):
        self.addCleanup(solve3d._LAST.clear)
        self.assertEqual(self.guess(halved=True), 2)
        solve3d._LAST.clear()
        self.assertEqual(self.guess(halved=False), 1)


class FlowTest(unittest.TestCase):
    def test_a_pair_is_tried_again_and_the_network_leaves_the_card_between(self):
        deep = deepflow.DeepFlow()
        card = Card(3, lambda: RuntimeError("CUDA out of memory."))
        image = np.zeros((8, 8, 3), np.uint8)
        with mock.patch.object(deep, "_run", card), mock.patch.object(deep, "release") as release, \
                clock() as (sleep, _), room.solve():
            self.assertEqual(deep(image, image), "done")
        self.assertEqual((card.calls, sleep.call_count, release.call_count), (4, 3, 3))

    def test_a_half_moved_network_is_known_to_release(self):
        network = Model(1)
        network.cuda = mock.Mock(side_effect=RuntimeError("CUDA out of memory."))
        deep = deepflow.DeepFlow()
        with mock.patch.object(deepflow, "load", lambda: network), self.assertRaises(RuntimeError):
            deep._run(None, None)
        with mock.patch.object(torch.cuda, "empty_cache"):
            deep.release()
        network.cpu.assert_called_once()


class ToldTest(unittest.TestCase):
    """A solve on a full card says so in camera.json, whatever model won."""

    def solve(self, halved, mode="3d", error=lambda: da3.OutOfMemory("full")):
        fakes = Fakes(plan=lambda _s, count: planar(count, residual=9., inliers=.3))

        def space(start, count, rotation):
            if halved:
                room.current().windows.append((16, True))
            raise error()

        fakes.space = space
        with self.assertLogs("clip2rig", "ERROR"):
            return fakes.run(mode)

    def test_the_warning_survives_the_3d_solution_losing(self):
        shot = self.solve(True, error=lambda: da3.Unavailable("no weights"))["shots"][0]
        self.assertEqual(shot["depthWindow"], {"frames": 16, "halved": True, "noRoom": False})
        self.assertTrue(any("16 frame" in text for text in shot["warnings"]))

    def test_a_card_too_full_for_any_3d_ends_the_solve(self):
        for halved in (True, False):
            with self.assertRaises(card.CardBusy):
                self.quietly(halved)

    def quietly(self, halved):
        fakes = Fakes(plan=lambda _s, count: planar(count, residual=9., inliers=.3))
        fakes.space = mock.Mock(side_effect=da3.OutOfMemory("full"))
        return fakes.run("3d")

    def test_a_machine_without_a_card_is_not_called_full(self):
        doc = self.solve(False, error=lambda: da3.Unavailable("no GPU"))
        self.assertEqual(doc["shots"][0]["depthWindow"], {"frames": None, "halved": False, "noRoom": False})
        self.assertEqual(schema.halved_shots(doc), [])


if __name__ == "__main__":
    unittest.main()

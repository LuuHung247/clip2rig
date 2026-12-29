"""FAB's reader kept after a release without its large weights, and refilled from its files on the next load.

The reader here is a small stand-in with every kind of weight the real one has: from model.pt (some kept in bfloat16),
from the MHR TorchScript file (twice), gathered from one of those, from neither, tied, non-persistent, a plain tensor
attribute and the CSR matrix made from a buffer."""

import contextlib
import gc
import os
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from clip2rig import card
    from clip2rig.pose import fab_body, fab_park, fab_reader

DENSE = "body.head_pose.mhr.pose_correctives_model.pose_dirs_predictor"


def rig_module():
    """The MHR rig as far as its names go."""
    root, correctives = torch.nn.Module(), torch.nn.Module()
    predictor = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity(), torch.nn.Linear(40, 30, bias=False))
    with torch.no_grad():
        predictor[2].weight[:, ::3] = 0
    correctives.pose_dirs_predictor = predictor
    root.pose_correctives_model = correctives
    root.register_buffer("shape_vectors", torch.randn(50, 7))
    return root


if torch is not None:
    class Subset(torch.nn.Module):
        """SubsetMHR: the used columns of the rig's corrective matrix, and their CSR form."""

        def __init__(self, rig):
            super().__init__()
            dense = rig.pose_correctives_model.pose_dirs_predictor
            dense = getattr(dense, "2").weight.detach()
            used = torch.nonzero(dense.abs().sum(0) > 0).flatten()
            self.register_buffer("corr_w2", dense[:, used].clone(), False)
            self.corr_w2_csr = None

        def sparse_correctives(self):
            self.corr_w2_csr = self.corr_w2.to_sparse_csr()
            return self


class Files:
    """model.pt and the MHR file in a folder of their own, and readers built from them."""

    def __init__(self, folder):
        self.weights = Path(folder) / "weights" / "fab-l" / "model.pt"
        home = Path(folder) / "home" / "sam-3d-body-dinov3"
        self.rig = home / "assets" / "mhr_model.pt"
        for path in (self.weights, self.rig):
            path.parent.mkdir(parents=True, exist_ok=True)
        (home / "model_config.yaml").write_text("a: 1\n")
        self.environment = {"FAB_WEIGHTS": str(Path(folder) / "weights"), "FAB_HOME": str(Path(folder) / "home")}
        torch.manual_seed(1)
        torch.jit.save(torch.jit.script(rig_module()), str(self.rig))
        self.state = {"body.backbone.weight": torch.randn(20, 30), "body.backbone.bias": torch.randn(20),
                      "body.head.weight": torch.randn(30, 30), "body.head.bias": torch.randn(30),
                      "body.tied.weight": torch.randn(9, 9)}
        torch.save({"model": self.state}, self.weights)

    def predictor(self):
        model, body = torch.nn.Module(), torch.nn.Module()
        body.backbone = torch.nn.Linear(30, 20).to(torch.bfloat16)
        body.head = torch.nn.Linear(30, 30)
        body.tied = torch.nn.Linear(9, 9, bias=False)
        body.again = torch.nn.Module()
        body.again.weight = body.tied.weight
        body.head_pose, body.head_pose_hand = torch.nn.Module(), torch.nn.Module()
        body.head_pose.mhr = torch.jit.load(str(self.rig))
        body.head_pose_hand.mhr = torch.jit.load(str(self.rig))
        body.head_pose.full_mhr = Subset(body.head_pose.mhr).sparse_correctives()
        body.head_pose.register_buffer("kp_map", torch.randn(3, 4), False)
        body.plain = torch.arange(5.)
        model.body = body
        with torch.no_grad():
            for name, value in self.state.items():
                model.get_parameter(name).copy_(value)
        return Predictor(model)


class Predictor:
    device, backend, mask_extent = "cpu", "torch", False

    def __init__(self, model):
        self.model, self.body_graph, self.built_with = model, None, [torch.ones(3)]


def everything(predictor):
    """Every tensor the reader reads with, by name."""
    model = predictor.model
    found = {name: tensor for name, tensor in model.named_parameters(remove_duplicate=False)}
    found.update(model.named_buffers(remove_duplicate=False))
    found["plain"] = model.body.plain
    found["built_with"] = predictor.built_with[0]
    return found


def copied(predictor):
    values = {name: tensor.detach().clone() for name, tensor in everything(predictor).items()}
    values["csr"] = predictor.model.body.head_pose.full_mhr.corr_w2_csr.to_dense()
    return values


@unittest.skipIf(torch is None, "torch is not installed")
class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = Files(folder.name)
        for patch in (mock.patch.dict(os.environ, self.files.environment),
                      mock.patch.object(fab_reader, "MODEL", "fab-l"),
                      # the stand-in's rig is as large as the rest: the real share is below a hundredth
                      mock.patch.object(fab_park, "HOST_SHARE", .5)):
            patch.start()
            self.addCleanup(patch.stop)
        fab_park.forget()
        self.addCleanup(fab_park.forget)

    def built(self):
        stamps = fab_park.stamps()
        predictor = self.files.predictor()
        fab_park.remember(predictor, stamps, 0)
        return predictor

    def assert_same(self, predictor, before):
        now = copied(predictor)
        self.assertEqual(set(now), set(before))
        for name, value in before.items():
            self.assertEqual((now[name].dtype, now[name].device, now[name].shape),
                             (value.dtype, value.device, value.shape), name)
            self.assertTrue(torch.equal(now[name], value), name)

    def rewrite(self, path, save):
        """New contents under the old size and time: only the weights can tell."""
        seen = path.stat()
        save()
        self.assertEqual(path.stat().st_size, seen.st_size)
        os.utime(path, ns=(seen.st_atime_ns, seen.st_mtime_ns))


class RoundTripTests(Case):
    def test_a_refilled_reader_is_the_first_one_exactly(self):
        predictor = self.built()
        before, objects = copied(predictor), everything(predictor)
        flags = {name: tensor.requires_grad for name, tensor in objects.items()}
        self.assertTrue(fab_park.park(predictor))
        self.assertIs(fab_park.revive(), predictor)
        self.assert_same(predictor, before)
        for name, tensor in everything(predictor).items():
            self.assertIs(tensor, objects[name], name)          # ties, and whoever holds a weight
            self.assertEqual(tensor.requires_grad, flags[name], name)
        self.assertIs(predictor.model.body.tied.weight, predictor.model.body.again.weight)

    def test_a_parked_reader_holds_no_large_weight(self):
        predictor = self.built()
        self.assertTrue(fab_park.park(predictor))
        body = predictor.model.body
        for tensor in (body.backbone.weight, body.head.weight, body.head_pose.full_mhr.corr_w2,
                       body.head_pose.mhr.shape_vectors, body.head_pose_hand.mhr.shape_vectors):
            self.assertEqual(tensor.numel(), 0)
        self.assertIsNotNone(body.head_pose.full_mhr.corr_w2_csr)    # made from no file: on the host
        self.assertEqual(body.head_pose.kp_map.numel(), 12)     # from no file: kept

    def test_the_sparse_matrix_leaves_the_card(self):
        predictor = self.built()
        moved, cpu = [], torch.Tensor.cpu

        def spy(tensor, *args, **kwargs):
            moved.append(tensor.layout)
            return cpu(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "cpu", spy):
            self.assertTrue(fab_park.park(predictor))
        self.assertIn(torch.sparse_csr, moved)

    def test_a_reader_without_a_rig_is_refilled_without_the_rigs_file(self):
        stamps = fab_park.stamps()
        predictor = self.files.predictor()
        with self.assertLogs(level="WARNING"):      # the stand-in's rig names no joints
            fab_body.prune(predictor)
        fab_park.remember(predictor, stamps, 0)
        before = predictor.model.body.head.weight.detach().clone()
        self.assertTrue(fab_park.park(predictor))
        with mock.patch.object(torch.jit, "load", side_effect=AssertionError("the rig's file was read")) as read:
            self.assertIs(fab_park.revive(), predictor)
        read.assert_not_called()
        self.assertTrue(torch.equal(predictor.model.body.head.weight, before))

    def test_what_reading_left_behind_is_dropped(self):
        predictor = self.built()
        predictor._crop_pix = torch.ones(100)
        predictor.model.body.body_batch = torch.ones(100)
        predictor.body_graph = fab_reader.Replayed.__new__(fab_reader.Replayed)
        self.assertTrue(fab_park.park(predictor))
        self.assertFalse(hasattr(predictor, "_crop_pix"))
        self.assertFalse(hasattr(predictor.model.body, "body_batch"))
        self.assertIsNone(predictor.body_graph)

    def test_ten_rounds(self):
        predictor = self.built()
        before = copied(predictor)
        for _ in range(10):
            self.assertTrue(fab_park.park(predictor))
            self.assertIs(fab_park.revive(), predictor)
        self.assert_same(predictor, before)

    def test_a_parked_reader_is_given_out_once(self):
        fab_park.park(self.built())
        self.assertIsNotNone(fab_park.revive())
        self.assertIsNone(fab_park.revive())


class FallbackTests(Case):
    def parked(self):
        predictor = self.built()
        self.assertTrue(fab_park.park(predictor))
        return predictor

    def assert_refused(self, message):
        with self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(fab_park.revive())
        self.assertIn(message, "".join(logs.output))
        self.assertEqual(len(logs.output), 1)
        self.assertIsNone(fab_park.revive())

    def test_a_file_with_another_time_is_not_read(self):
        self.parked()
        os.utime(self.files.weights, ns=(1, 1))
        self.assert_refused("changed")

    def test_a_file_that_is_gone(self):
        self.parked()
        self.files.rig.unlink()
        self.assert_refused("changed")

    def test_other_weights_under_the_same_size_and_time_are_caught_and_parking_stops(self):
        self.parked()
        state = dict(self.files.state)
        state["body.head.weight"] = state["body.head.weight"].clone()
        state["body.head.weight"][3, 4] += 1e-6
        self.rewrite(self.files.weights, lambda: torch.save({"model": state}, self.files.weights))
        self.assert_refused("body.head.weight")
        self.assertFalse(fab_park.park(self.built()))

    def test_another_rig_under_the_same_size_and_time_is_caught(self):
        self.parked()
        torch.manual_seed(2)
        self.rewrite(self.files.rig, lambda: torch.jit.save(torch.jit.script(rig_module()), str(self.files.rig)))
        self.assert_refused("do not match")

    def test_a_weight_left_unfilled_is_caught(self):
        self.parked()
        fill = fab_park.fill

        def skip(entry, value):
            if entry.name != "body.backbone.bias":
                fill(entry, value)

        with mock.patch.object(fab_park, "fill", skip):
            self.assert_refused("body.backbone.bias")

    def test_a_weight_filled_with_its_neighbour_is_caught(self):
        self.parked()
        fill = fab_park.fill

        def shifted(entry, value):
            fill(entry, value.roll(1, 0) if entry.name == "body.head.bias" else value)

        with mock.patch.object(fab_park, "fill", shifted):
            self.assert_refused("body.head.bias")

    def test_a_sparse_matrix_that_comes_back_changed_is_caught(self):
        self.parked()
        fill = fab_park.fill_matrix

        def changed(module, matrix):
            matrix = matrix.clone()
            matrix.values()[0] += 1
            fill(module, matrix)

        with mock.patch.object(fab_park, "fill_matrix", changed):
            self.assert_refused("sparse matrix 0")

    def test_a_sparse_matrix_with_its_values_in_other_places_is_caught(self):
        self.parked()
        fill = fab_park.fill_matrix

        def moved(module, matrix):
            columns = matrix.col_indices().clone()
            columns[-1] -= 1        # the values as they were
            fill(module, torch.sparse_csr_tensor(matrix.crow_indices(), columns, matrix.values(), matrix.shape))

        with mock.patch.object(fab_park, "fill_matrix", moved):
            self.assert_refused("sparse matrix 0")

    def test_a_weight_in_another_type_is_caught(self):
        self.parked()
        fill = fab_park.fill

        def wide(entry, value):
            fill(entry, value.float() if entry.name == "body.backbone.weight" else value)

        with mock.patch.object(fab_park, "fill", wide):
            self.assert_refused("body.backbone.weight")

    def test_a_matrix_gathered_wrongly_is_caught(self):
        self.parked()
        name = "body.head_pose.full_mhr.corr_w2"
        fill = fab_park.fill

        def reordered(entry, value):
            fill(entry, value.flip(1) if entry.name == name else value)

        with mock.patch.object(fab_park, "fill", reordered):
            self.assert_refused(name)

    def assert_nothing_left(self, predictor):
        """The caller loads in full next: the refused reader must not hold its weights meanwhile."""
        body = predictor.model.body
        for name, tensor in everything(predictor).items():
            if name not in ("plain", "built_with") and "kp_map" not in name:
                self.assertEqual(tensor.numel(), 0, name)
        self.assertIsNone(body.head_pose.full_mhr.corr_w2_csr)
        self.assertNotIn(fab_park.ORIGIN, predictor.__dict__)      # no cycle keeps it until a collection

    def test_a_refused_refill_leaves_no_weight_behind(self):
        predictor = self.parked()
        fill = fab_park.fill

        def shifted(entry, value):
            fill(entry, value.roll(1, 0) if entry.name == "body.head.bias" else value)

        with mock.patch.object(fab_park, "fill", shifted):
            self.assert_refused("body.head.bias")
        self.assert_nothing_left(predictor)

    def test_a_refill_that_breaks_half_way_leaves_no_weight_behind(self):
        predictor = self.parked()
        with mock.patch.object(torch.jit, "load", side_effect=RuntimeError("broken archive")):
            self.assert_refused("broken archive")
        self.assert_nothing_left(predictor)

    def test_a_weight_on_another_device_is_caught(self):
        self.parked()
        fill = fab_park.fill

        def elsewhere(entry, value):
            fill(entry, value)
            if entry.name == "body.head.bias":
                entry.device = torch.device("meta")     # there is no second real device here

        with mock.patch.object(fab_park, "fill", elsewhere):
            self.assert_refused("body.head.bias")

    def test_an_error_while_refilling(self):
        self.parked()
        with mock.patch.object(torch.jit, "load", side_effect=RuntimeError("broken archive")):
            self.assert_refused("broken archive")

    def test_a_full_card_keeps_the_reader_parked_for_the_next_try(self):
        predictor = self.built()
        before = copied(predictor)
        fab_park.park(predictor)
        with mock.patch.object(torch.jit, "load", side_effect=RuntimeError("CUDA out of memory")):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                fab_park.revive()
        self.assertEqual(predictor.model.body.head.weight.numel(), 0)      # nothing half filled stays
        self.assertIs(fab_park.revive(), predictor)
        self.assert_same(predictor, before)


class NotParkedTests(Case):
    def assert_not_parked(self, predictor, logged=True):
        context = self.assertLogs(level="WARNING") if logged else contextlib.nullcontext()
        with context:
            self.assertFalse(fab_park.park(predictor))
        self.assertIsNone(fab_park.revive())

    def test_a_reader_that_was_not_remembered(self):
        self.assert_not_parked(self.files.predictor(), logged=False)

    def test_the_engine_reader(self):
        predictor = self.built()
        predictor.backend = "/engines/body-m1.engine"
        self.assert_not_parked(predictor, logged=False)

    def test_switched_off(self):
        predictor = self.built()
        with mock.patch.dict(os.environ, {"CLIP2RIG_FAB_REVIVE": "0"}):
            self.assert_not_parked(predictor, logged=False)

    def test_weights_that_share_memory(self):
        predictor = self.built()
        predictor.model.body.register_buffer("view", predictor.model.body.head.weight.detach()[:2])
        self.assert_not_parked(predictor)

    def test_too_much_that_no_file_gives_back(self):
        predictor = self.built()
        predictor.model.body.register_buffer("big", torch.zeros(10 ** 6))
        self.assert_not_parked(predictor)

    def test_weights_that_something_still_holds_on_the_card(self):
        predictor = self.built()
        with mock.patch.object(fab_park, "card_bytes", return_value=10 ** 9):
            with self.assertLogs(level="WARNING") as logs:
                self.assertFalse(fab_park.park(predictor))
        self.assertIn("stay on the card", "".join(logs.output))
        self.assertIsNone(fab_park.revive())

    def test_an_error_while_parking_never_reaches_the_caller(self):
        predictor = self.built()
        with mock.patch.object(fab_park, "fingerprints", side_effect=RuntimeError("CUDA out of memory")):
            self.assert_not_parked(predictor)


class FingerprintTests(Case):
    def one(self, value):
        return fab_park.fingerprints([value])[0]

    def test_tells_apart(self):
        value = torch.arange(1, 4097, dtype=torch.float32)
        swapped = value.clone()
        swapped[[4, 6]] = swapped[[6, 4]]
        for changed in (swapped, value.roll(1), value.to(torch.int32), value.reshape(64, 64)):
            self.assertNotEqual(self.one(value), self.one(changed))
        odd = torch.tensor([1, 2, 3], dtype=torch.uint8)
        self.assertNotEqual(self.one(odd), self.one(odd.flip(0)))
        self.assertEqual(self.one(value), self.one(value.clone()))

    def test_two_signs_turned_round(self):
        """The top bit of a word is the sign of every second float: two of them cancelled in plain sums."""
        value = torch.arange(1, 65, dtype=torch.float32)
        for places in ((1, 3), (1, 5), (7, 63)):
            turned = value.clone()
            turned[list(places)] *= -1
            self.assertNotEqual(self.one(value), self.one(turned), places)
        other = value.clone()
        other[[1, 5]] = torch.tensor([-2., 6.])          # one sign on, then one off
        value[[5]] = -6.
        self.assertNotEqual(self.one(value), self.one(other))

    def test_a_tensor_that_starts_between_two_words(self):
        value = torch.arange(100, dtype=torch.float32)
        self.assertEqual(self.one(value[1:50]), self.one(value[1:50].clone()))

    def test_across_the_pieces_it_reads_in(self):
        value = torch.arange(1000, dtype=torch.int32)
        whole = self.one(value)
        with mock.patch.object(fab_park, "PIECE", 64):
            self.assertEqual(self.one(value), whole)


class ReaderTests(Case):
    """fab_reader.reader and release around it."""

    def setUp(self):
        super().setUp()
        fab_reader.reader.cache_clear()
        self.addCleanup(fab_reader.reader.cache_clear)
        self.load = mock.Mock(side_effect=lambda _fast: self.files.predictor())
        for patch in (mock.patch.object(fab_reader, "load", self.load),
                      mock.patch.object(fab_reader, "engine_file", lambda: None)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_second_load_refills_the_first(self):
        first = fab_reader.reader()
        fab_reader.release()
        self.assertEqual(first.model.body.head.weight.numel(), 0)
        self.assertIs(fab_reader.reader(), first)
        self.assertEqual(first.model.body.head.weight.numel(), 900)
        self.assertEqual(self.load.call_count, 1)

    def test_a_refilled_reader_records_a_graph_of_its_own(self):
        with mock.patch.object(Predictor, "device", "cuda"):
            first = fab_reader.reader()
            graph = first.body_graph
            self.assertIsInstance(graph, fab_reader.Replayed)
            fab_reader.release()
            again = fab_reader.reader()
        self.assertIs(again, first)
        self.assertIsInstance(again.body_graph, fab_reader.Replayed)
        self.assertIsNot(again.body_graph, graph)
        self.assertIsNone(again.body_graph.recorded)
        self.assertTrue(again.model.body.inputs_in_01)

    def test_with_the_graph_switched_off_it_reads_eagerly_after_a_refill_too(self):
        with mock.patch.object(Predictor, "device", "cuda"), mock.patch.object(fab_reader, "GRAPH", "0"):
            first = fab_reader.reader()
            fab_reader.release()
            self.assertIs(fab_reader.reader(), first)
        self.assertIsNone(first.body_graph)
        self.assertFalse(hasattr(first.model.body, "inputs_in_01"))

    def test_every_load_records_its_own_graph(self):
        first = fab_reader.reader()
        first.body_graph = fab_reader.Replayed.__new__(fab_reader.Replayed)
        fab_reader.release()
        self.assertIsNone(first.body_graph)

    def test_a_release_while_a_build_failed_keeps_nothing(self):
        self.load.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaises(RuntimeError):
            fab_reader.reader()
        fab_reader.release()
        self.assertIsNone(fab_park.revive())

    def test_two_releases_keep_the_parked_reader(self):
        first = fab_reader.reader()
        fab_reader.release()
        fab_reader.release()
        self.assertIs(fab_reader.reader(), first)

    def test_a_reader_dropped_by_the_card_is_not_kept_alive(self):
        watched = weakref.ref(fab_reader.reader())
        fab_reader.reader.cache_clear()                 # what card.release_card does
        gc.collect()
        fab_reader.release()
        self.assertIsNone(watched())
        self.assertIsNone(fab_park.revive())

    def test_a_refill_that_fails_loads_in_full(self):
        first = fab_reader.reader()
        fab_reader.release()
        os.utime(self.files.weights, ns=(1, 1))
        with self.assertLogs(level="WARNING"):
            second = fab_reader.reader()
        self.assertIsNot(second, first)
        self.assertEqual(self.load.call_count, 2)


if __name__ == "__main__":
    unittest.main()

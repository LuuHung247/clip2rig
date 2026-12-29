"""FAB's reader without the parts a body-only reading never uses: not on the card, not on the host, loud if asked."""

import sys
import types
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from clip2rig.pose import fab_body, fab_reader
    from tests.test_fab_load import fake_fab


def rig():
    ct, mhr = torch.nn.Module(), torch.nn.Module()
    ct.skeleton = torch.nn.Module()
    ct.skeleton.joint_names = ["root", "hand"]
    mhr.character_torch = ct
    mhr.weight = torch.nn.Parameter(torch.ones(4))
    return mhr


def decoder_model():
    """FAB's decoder as far as its names go."""
    model, body = torch.nn.Module(), torch.nn.Module()
    for name in ("head_pose", "head_pose_hand", "decoder", "decoder_hand", "hand_cls_embed", "init_pose_hand"):
        setattr(body, name, torch.nn.Linear(3, 2))
    body.head_pose.mhr, body.head_pose_hand.mhr = rig(), rig()
    body.head_pose.keypoint_mapping = torch.nn.Parameter(torch.ones(5, 7), requires_grad=False)    # as FAB's
    for name in ("kp_mhr", "full_mhr"):
        subset = torch.nn.Module()
        subset.register_buffer("corr_w2", torch.eye(6), False)
        subset.corr_w2_csr = torch.eye(6).to_sparse_csr()
        setattr(body.head_pose, name, subset)
    model.body = body
    return model


@unittest.skipIf(torch is None, "torch is not installed")
class AsideTests(unittest.TestCase):
    def test_the_hand_branch_and_the_rig_stay_behind_while_the_model_moves(self):
        model = decoder_model()
        body = model.body
        kept = body.head_pose, body.decoder, body.hand_cls_embed
        aside = body.decoder_hand, body.head_pose_hand, body.init_pose_hand, body.head_pose.mhr
        order = list(body._modules), list(body.head_pose._modules)
        with fab_body.aside(model):
            names = [name for name, _ in model.named_parameters()]
            self.assertFalse([name for name in names if "_hand." in name or ".mhr." in name], names)
        self.assertEqual((body.decoder_hand, body.head_pose_hand, body.init_pose_hand, body.head_pose.mhr), aside)
        self.assertEqual((body.head_pose, body.decoder, body.hand_cls_embed), kept)
        # weights are listed, parked and refilled in the order of the modules
        self.assertEqual((list(body._modules), list(body.head_pose._modules)), order)

    def test_they_come_back_when_the_move_fails(self):
        model = decoder_model()
        hand = model.body.decoder_hand
        with self.assertRaises(RuntimeError), fab_body.aside(model):
            raise RuntimeError("CUDA out of memory")
        self.assertIs(model.body.decoder_hand, hand)


class Predictor:
    def __init__(self):
        self.model = decoder_model()


@unittest.skipIf(torch is None, "torch is not installed")
class PruneTests(unittest.TestCase):
    def pruned(self):
        predictor = Predictor()
        fab_body.prune(predictor)
        return predictor

    def test_nothing_of_the_unused_parts_is_held(self):
        predictor = self.pruned()
        names = [name for name, _ in list(predictor.model.named_parameters()) + list(predictor.model.named_buffers())]
        for part in ("_hand", ".mhr", "corr_w2", "keypoint_mapping"):
            self.assertFalse([name for name in names if part in name], part)
        self.assertIn("body.decoder.weight", names)
        self.assertIn("body.hand_cls_embed.weight", names)     # the body's own forward runs it
        self.assertIsNotNone(predictor.model.body.head_pose.full_mhr.corr_w2_csr)

    def test_asking_for_a_dropped_part_fails_and_says_what(self):
        body = self.pruned().model.body
        for ask in (lambda: body.decoder_hand(torch.ones(3)), lambda: body.head_pose_hand.proj,
                    lambda: body.init_pose_hand.weight, lambda: body.head_pose.mhr(torch.ones(1)),
                    lambda: body.head_pose.mhr.character_torch):
            with self.assertRaisesRegex(RuntimeError, "body-only reader"):
                ask()
        for ask in (lambda: body.head_pose.full_mhr.corr_w2, lambda: body.head_pose.keypoint_mapping):
            with self.assertRaises(AttributeError):
                ask()

    def test_the_rigs_joint_names_are_kept(self):
        self.assertEqual(fab_body.joint_names(self.pruned()), ["root", "hand"])

    def test_the_dense_matrix_stays_where_no_sparse_one_replaced_it(self):
        predictor = Predictor()
        predictor.model.body.head_pose.full_mhr.corr_w2_csr = None
        fab_body.prune(predictor)
        self.assertEqual(predictor.model.body.head_pose.full_mhr.corr_w2.numel(), 36)

    def test_a_stand_in_without_a_model_is_left_alone(self):
        fab_body.prune(types.SimpleNamespace(model=None))


@unittest.skipIf(torch is None, "torch is not installed")
class LoadTests(unittest.TestCase):
    """Which loads go without the parts."""

    def load(self, model="fab-l", **options):
        with mock.patch.object(fab_reader, "build", lambda fast, **kw: Predictor()), \
                mock.patch.object(fab_reader, "all_filled", lambda model: True), \
                mock.patch.object(fab_reader, "MODEL", model):
            return fab_reader.load(False, **options)

    def assert_whole(self, predictor):
        self.assertIsInstance(predictor.model.body.decoder_hand, torch.nn.Linear)
        self.assertEqual(predictor.model.body.head_pose.full_mhr.corr_w2.numel(), 36)

    def test_the_body_reader_is_pruned(self):
        self.assertEqual(type(self.load().model.body.decoder_hand).__name__, "Absent")

    def test_the_engine_reader_is_whole(self):
        self.assert_whole(self.load(body_engine="/engines/body-m1.engine"))

    def test_other_models_are_whole(self):
        for model in ("fab-s", "fab-h"):
            self.assert_whole(self.load(model))


@unittest.skipIf(torch is None, "torch is not installed")
class BuildTests(unittest.TestCase):
    """What FAB's loader moves to the card."""

    def moved(self, **options):
        model, seen = decoder_model(), []
        model.body.backbone = torch.nn.Linear(3, 2)

        def move(device):
            seen.extend(name for name, _ in model.named_parameters())
            return model

        def predictor(_sam3d):
            sys.modules["fab.decoder_model"].build_fab_decoder("teacher", device="cpu")

        model.to = move
        names, _sam3d = fake_fab(predictor)
        names["fab.decoder_model"].build_fab_decoder = lambda *_, **__: (model, None)
        with mock.patch.dict(sys.modules, names), mock.patch.object(fab_reader, "MODEL", "fab-l"):
            fab_reader.build(False, **options)
        return model, seen

    def test_the_unused_parts_are_not_moved_to_the_card(self):
        model, moved = self.moved()
        self.assertIn("body.decoder.weight", moved)
        self.assertFalse([name for name in moved if "_hand." in name or ".mhr." in name], moved)
        self.assertIsInstance(model.body.decoder_hand, torch.nn.Linear)     # back for the load to fill

    def test_the_engine_reader_moves_everything(self):
        _model, moved = self.moved(body_engine="/engines/body-m1.engine")
        self.assertIn("body.decoder_hand.weight", moved)


if __name__ == "__main__":
    unittest.main()

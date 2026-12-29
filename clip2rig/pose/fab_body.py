"""Leave out of FAB what a body-only reading never uses, 2 of its 2.8 GB on the card.

The reader asks for one body per box. SAM 3D Body's hand decoder and heads are only run for hand crops; both copies of
the MHR rig's TorchScript file are replaced by FAB's eager copy of the body head's (full_mhr, kp_mhr); that copy's
corrective matrix is read in its sparse form, the dense one (483 MB) no more; and the keypoint mapping has been copied
out. What is asked for all the same fails and says so. FAB-L only: the other models' weights are not here to try."""

import logging
from contextlib import contextmanager

MODELS = ("fab-l",)
# The parts of model.body that serve hand crops all end like this; hand_cls_embed and hand_box_embedding do not,
# the body's own forward runs them.
HAND = "_hand"
# Attribute a pruned body head keeps the rig's joint names under (tools/motion3d_read.py asks for them).
JOINT_NAMES = "rig_joint_names"


def body_of(model):
    import torch

    body = getattr(model, "body", None)
    return body if isinstance(body, torch.nn.Module) else None


def unused_modules(body):
    """(owner, name) of every submodule the body's forward never runs."""
    found = [(body, name) for name in body._modules if name.endswith(HAND)]
    head = body._modules.get("head_pose")
    if head is not None and "mhr" in head._modules:
        found.append((head, "mhr"))
    return found


@contextmanager
def aside(model):
    """Take the unused submodules out of the model for the time of the block, so that a move to the card leaves
    them on the host; they come back for the load to fill, and prune() then drops them."""
    body = body_of(model)
    taken = [] if body is None else [(owner, name, owner._modules[name]) for owner, name in unused_modules(body)]
    order = [(owner, list(owner._modules)) for owner in {owner for owner, _name, _module in taken}]
    for owner, name, _module in taken:
        del owner._modules[name]
    try:
        yield
    finally:
        for owner, name, module in taken:
            owner._modules[name] = module
        for owner, names in order:          # weights are listed in the order of the modules
            for name in names:
                owner._modules[name] = owner._modules.pop(name)


def absent(what):
    import torch

    class Absent(torch.nn.Module):
        def forward(self, *inputs, **options):
            raise RuntimeError(f"FAB: {what} is not loaded by the body-only reader")

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                if name.startswith("__"):
                    raise
                raise RuntimeError(f"FAB: {what}.{name} is not loaded by the body-only reader") from None

    return Absent()


def joint_names(predictor):
    """The names of the rig's joints, in the order of pred_joint_coords."""
    head = predictor.model.body.head_pose
    names = head.__dict__.get(JOINT_NAMES)
    return list(names if names is not None else head.mhr.character_torch.skeleton.joint_names)


def prune(predictor):
    """Drop what the body's forward never uses."""
    body = body_of(getattr(predictor, "model", None))
    if body is None:
        return
    head = body._modules.get("head_pose")
    if head is not None:
        try:
            head.__dict__[JOINT_NAMES] = list(head.mhr.character_torch.skeleton.joint_names)
        except AttributeError:
            logging.warning("FAB: the rig has no joint names to keep", exc_info=True)
    for owner, name in unused_modules(body):
        owner._modules[name] = absent(f"model.body.{name}" if owner is body else f"model.body.head_pose.{name}")
    if head is None:
        return
    for name in ("kp_mhr", "full_mhr"):
        subset = head._modules.get(name)
        if subset is not None and getattr(subset, "corr_w2_csr", None) is not None:
            subset._buffers.pop("corr_w2", None)
    # The eager rig reads its own copies of this mapping (kp_map*).
    if head._modules.get("full_mhr") is not None:
        head._buffers.pop("keypoint_mapping", None)
        head._parameters.pop("keypoint_mapping", None)

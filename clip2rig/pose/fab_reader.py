"""FAB as the third joint reader, for frames both RTMPose models reject.

On 20 frames of a dark night film where RTMPose-m and RTMPose-x read nothing usable
(motion blur, electric glow, turned or curled bodies), FAB-L placed a
plausible skeleton on about 13-15; it agreed with RTMPose on frames that were
already read. It takes about 150 ms per frame and 3.5 GB of GPU memory at its
peak, so it runs only on the rejected frames and only after SAM 2 has left the
GPU. Weights and the gated SAM 3D Body config live outside the image
(FAB_WEIGHTS, FAB_HOME; see docs/fab.md).
"""

import gc
import importlib.util
import logging
import os
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread

import cv2
import numpy as np

from clip2rig import card
from clip2rig.pose import fab_body, fab_park, head_point
from clip2rig.tracking.memory import HOST_MODELS, give_back

MODEL = os.environ.get("CLIP2RIG_FAB_MODEL", "fab-l")
# The body forward is recorded once in a CUDA graph and replayed: the same kernels,
# so the same joints, without the host launching them one by one. The card was
# waiting for those launches: on an RTX 3050 Ti beside other work, 230 ms a frame
# eager against 117 replayed, for 1 s of recording. FAB's compiled path (92 ms) is
# not used: it cost 45 s to compile for every reader and read otherwise than short
# films were read.
GRAPH = os.environ.get("CLIP2RIG_FAB_GRAPH", "1")


@lru_cache(maxsize=1)
def graph_stream():
    """The one stream every graph is recorded on. cuBLAS keeps a workspace per
    stream, so a new stream for every job held 20 MB of the card more each time."""
    import torch

    return torch.cuda.Stream()


# Free memory of the card a graph is recorded with; below it the run reads eagerly. Recording
# FAB-L on a 4 GB card failed with 290 MB free and succeeded with 300; one that fails all the
# same is harmless, as it runs apart and is checked.
GRAPH_ROOM = 400 * 1024 ** 2
# Pixels a reading may differ from the eager one made before a recording. Reading the
# same frame twice differs by .0002; a wrong engine by 1 to 5.
SAME_READING = .05
# A check failed in this process: the thread that read then may keep an engine taken on a
# full card, so eager readings are made in a thread of their own from then on.
_distrusted = False
_unchecked = None       # (inputs, keypoints) of a recording whose check has not finished


class Unheld(Exception):
    """A reading does not hold: the graph is not used, and reading goes on aside."""


def apart(work):
    """work() in a thread of its own. PyTorch keeps the cuDNN engine of each
    convolution per thread, and takes another one, silently and for good, when the
    first fails on a full card: the patch convolution then read every joint 1 to 5
    px off until the process ended. Whatever a recording is left with dies with
    its thread."""
    import torch

    done = {}

    def run():
        try:
            with torch.inference_mode():
                done["value"] = work()
        except BaseException as error:      # raised again by the caller's thread
            done["error"] = error

    thread = Thread(target=run)
    thread.start()
    thread.join()
    if "error" in done:
        raise done.pop("error")
    return done["value"]


def keypoints(found):
    return found["pred_keypoints_2d"][..., :2].float().cpu().clone()


def same(first, second):
    return float((first - second).abs().max()) <= SAME_READING      # NaN is never the same


# About one reading in a hundred comes out 1 px off and the next is right again, eagerly
# as well: a comparison is made this many times before it counts.
TRIES = 3


def agreed(read):
    """The keypoints two readings out of TRIES agree on: what others are held to."""
    seen = []
    for _ in range(TRIES):
        found = keypoints(read())
        for before in seen:
            if same(found, before):
                return before
        seen.append(found)
    raise Unheld("no two readings of one frame agree")


def must_match(read, expected):
    """read() as soon as it gives what expected says; Unheld when it never does."""
    for _ in range(TRIES):
        found = read()
        if same(keypoints(found), expected):
            return found
    apart_px = float((keypoints(found) - expected).abs().max())
    raise Unheld(f"a reading stays {apart_px:.2f} px off after the graph was recorded")


def room_to_record():
    """Bytes free on the card, once the allocator has given back what it only keeps; None without a card."""
    import torch

    torch.cuda.empty_cache()        # the graph takes memory of its own, not the allocator's cached blocks
    return card.free()


class Replayed:
    """FABPredictor.body_graph for one person, the only number the reader asks
    for: recorded on the first frame, replayed after, and eager when the card has
    no room for a graph, cannot record one, or a reading does not hold. A full card
    is raised: the reader waits for it."""

    def __init__(self, model):
        self.model, self.recorded, self.eager = model, None, False
        self.aside = None       # the thread eager readings are made in, once the job's own is not trusted
        if _distrusted:
            self.read_aside()
        model.body.inputs_in_01 = True      # the GPU crop: no look at the values, which a graph cannot take

    def launch(self, img, c, s, o, K, A):
        """The eager forward, on the thread that calls."""
        import torch

        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(img, c, s, o, K, affine=A)

    def read_aside(self):
        self.aside = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fab-eager")

    def forward(self, *inputs):
        """The eager forward, aside when this thread is not trusted."""
        if self.aside is None:
            return self.launch(*inputs)

        def read():
            import torch

            with torch.inference_mode():
                return self.launch(*inputs)

        return self.aside.submit(read).result()

    def record(self, inputs):
        import torch

        static = [value.clone() for value in inputs]
        stream = graph_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):      # what the model makes on first use must exist before recording
                self.launch(*static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            found = self.launch(*static)
        return graph, static, found

    def replay(self, recorded, inputs):
        graph, static, found = recorded
        try:
            for kept, value in zip(static, inputs):
                kept.copy_(value, non_blocking=True)
            graph.replay()
        except Exception as error:
            if card.out_of_memory(error):
                raise
            raise Unheld(f"the graph cannot be replayed ({error})") from error
        return found

    def drop(self, why, inputs):
        """Read on without the graph, eagerly and aside: the job goes on, and the next one records again."""
        global _distrusted, _unchecked
        import torch

        logging.warning("FAB: %s; reading the rest of this job eagerly in a thread of its own", why)
        _distrusted, _unchecked = True, None
        self.recorded, self.eager = None, True
        self.read_aside()
        torch.cuda.empty_cache()
        return self.forward(*inputs)

    def start(self, inputs):
        """The first frame: read eagerly, record, and read it again both ways."""
        global _unchecked

        def read():
            return self.forward(*inputs)

        if _unchecked is not None:      # the last check ran out of memory: finish it first
            before, expected = _unchecked
            moved = [value.to(inputs[0].device) for value in before]
            must_match(lambda: self.forward(*moved), expected)
            _unchecked = None
        free = room_to_record()     # asked first: the readings below are then made with room to spare
        if free is None or free < GRAPH_ROOM:
            logging.warning("FAB: %s MB of the card free, too little to record a graph; reading this job eagerly",
                            "?" if free is None else free >> 20)
            self.eager = True
            return read()
        expected = agreed(read)
        recorded = failure = None
        _unchecked = ([value.cpu() for value in inputs], expected)
        try:
            recorded = apart(lambda: self.record(inputs))
        except Exception as error:
            failure = error.with_traceback(None)     # the traceback holds the half-recorded tensors
        found = must_match(read, expected)       # this thread still reads as it did
        if failure is None:
            found = must_match(lambda: self.replay(recorded, inputs), expected)
            self.recorded = recorded        # only now: a graph whose check was cut short is not used
        _unchecked = None
        if failure is not None:
            if card.out_of_memory(failure):
                raise failure
            logging.warning("FAB: no CUDA graph; reading with the eager forward", exc_info=failure)
            self.eager = True
        return found

    def __call__(self, *inputs):
        """The model's outputs, valid until the next call."""
        if self.eager or len(inputs[0]) != 1:
            return self.forward(*inputs)
        try:
            if self.recorded is None:
                return self.start(inputs)
            return self.replay(self.recorded, inputs)
        except Unheld as unheld:
            return self.drop(unheld, inputs)


def replayed(predictor):
    """predictor, loaded without FAB's compiled path, with its forward on the card
    replayed from a graph. With the graph switched off it reads eagerly."""
    if (GRAPH != "0" and str(getattr(predictor, "device", "")).startswith("cuda")
            and predictor.body_graph is None and not predictor.mask_extent):
        predictor.body_graph = Replayed(predictor.model)
    return predictor


# MHR70 keypoint index for each joint name the pipeline uses (wrist and ankle
# keep the pipeline's paw names).
MHR_INDEX = {
    "nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_front_paw": 62, "right_front_paw": 41, "left_hip": 9, "right_hip": 10,
    "left_knee": 11, "right_knee": 12, "left_hind_paw": 13, "right_hind_paw": 14,
}
# TensorRT engine of FAB's body network for this GPU, built once with
# fab-build-trt (docs/fab.md). "auto" uses it when it is there and loads; "0",
# the default, never: its output differs enough from PyTorch's to flip left and
# right on 23 of 120 frames of one test clip (docs/fab.md). Any problem with it
# falls back to the PyTorch path and is logged.
ENGINE = os.environ.get("CLIP2RIG_FAB_ENGINE", "0")
# TensorRT and its run-time libraries, installed beside the weights instead of
# in the image (docs/fab.md).
TRT_PACKAGES = Path(__file__).resolve().parents[2] / ".runtime" / "fab" / "trt"
# keypoint_visibility columns: visible, occluded, outside the crop. A joint is
# kept when the model places it on the body (visible or occluded).
ON_BODY = .5


def available():
    """FAB is installed, a GPU is present and its files are in place."""
    if os.environ.get("CLIP2RIG_FAB", "1") == "0":
        return False
    weights = Path(os.environ.get("FAB_WEIGHTS", "")) / MODEL / "model.pt"
    config = Path(os.environ.get("FAB_HOME", "")) / "sam-3d-body-dinov3" / "model_config.yaml"
    try:
        import fab.predictor  # noqa: F401
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and weights.is_file() and config.is_file()


def free_gpu():
    """Drop cached models before FAB loads: SAM 2 from the GPU, and what a
    camera solve left on the CPU, because a load is where a job's memory peaks."""
    import torch

    try:
        from clip2rig.tracking.sam_video import predictor

        predictor.cache_clear()
    except ImportError:
        pass
    for module, name in HOST_MODELS:
        if module in sys.modules:
            getattr(sys.modules[module], name).cache_clear()
    give_back()
    torch.cuda.empty_cache()


# Building FAB draws random starting values for about a billion weights that the
# checkpoints then overwrite: 15 s of a 42 s load on a loaded machine. The draw
# is replaced by NaN, so a weight no checkpoint fills cannot pass unnoticed: the
# model is then built again the slow way. CLIP2RIG_FAB_SKIP_INIT=0 turns it off.
RANDOM_FILLS = frozenset(("uniform_", "normal_", "trunc_normal_", "kaiming_uniform_", "kaiming_normal_",
                          "xavier_uniform_", "xavier_normal_", "erfinv_"))


@contextmanager
def unfilled_weights():
    """Random initialisation of floating tensors writes NaN instead."""
    import torch
    from torch.overrides import TorchFunctionMode

    class Unfilled(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", "") in RANDOM_FILLS:
                target = args[0] if args else (kwargs or {}).get("tensor")
                if target is not None and target.is_floating_point():
                    with torch.no_grad():
                        return target.fill_(float("nan"))
            return func(*args, **(kwargs or {}))

    with Unfilled():
        yield


def all_filled(model):
    """No NaN is left in any weight or buffer."""
    from itertools import chain

    return not any(tensor.is_floating_point() and bool(tensor.isnan().any())
                   for tensor in chain(model.parameters(), model.buffers()))


@contextmanager
def without_teacher_backbone():
    """Build SAM 3D Body with its backbone on the meta device: sizes, no memory.
    FAB throws that backbone away for its own small one, but built it and then a
    second copy of it on the CPU, about 6 GB of a load's peak. FAB-H keeps it
    and is left alone."""
    if MODEL == "fab-h":
        yield
        return
    import torch
    from fab.models.meta_arch import sam3d_body

    create = sam3d_body.create_backbone

    def sizes_only(name, cfg=None):
        with torch.device("meta"):
            backbone = create(name, cfg)
        # FAB moves the whole body to the CPU before it replaces this part.
        backbone._apply = lambda *args, **kwargs: backbone
        return backbone

    sam3d_body.create_backbone = sizes_only
    try:
        yield
    finally:
        sam3d_body.create_backbone = create


@contextmanager
def mapped_checkpoints(names=None):
    """Map FAB's checkpoint instead of reading it: its 1.7 GB stayed in memory
    for the whole of the model's construction, which is where a load peaks.
    Mapped, its pages are read when the weights are copied, by then to the GPU.
    names collects the weights the checkpoint fills."""
    import torch

    read = torch.load

    def mapped(source, *args, **kwargs):
        ours = Path(str(source)).parent.name == MODEL
        if ours:
            kwargs.setdefault("mmap", True)
            kwargs["weights_only"] = True       # FAB asks for a load that can run code
        found = read(source, *args, **kwargs)
        if ours and names is not None and isinstance(found, dict):
            names.update(found.get("model") or {}, found.get("ema") or {})
        return found

    torch.load = mapped
    try:
        yield
    finally:
        torch.load = read


class CheckpointError(RuntimeError):
    """FAB's weights do not match its checkpoint; reading would use random or empty ones."""


# The MHR rig comes from its own file; the checkpoint holds no weight of it.
NOT_IN_CHECKPOINT = ("body.head_pose.mhr.", "body.head_pose_hand.mhr.")


def mismatch(what, names):
    return CheckpointError(f"FAB: {len(names)} weights {what} ({', '.join(sorted(names)[:3])}); "
                           f"check the {MODEL} files in FAB_WEIGHTS against SHA256SUMS")


def check_keys(model):
    """FAB loads with strict=False and drops the result: read it here."""
    load = model.load_state_dict

    def checked(state, *args, **kwargs):
        del model.load_state_dict
        result = load(state, *args, **kwargs)
        missing = [name for name in result.missing_keys if not name.startswith(NOT_IN_CHECKPOINT)]
        if missing:
            raise mismatch("are not in the checkpoint", missing)
        if result.unexpected_keys:
            raise mismatch("of the checkpoint have no place in the model", result.unexpected_keys)
        return result

    model.load_state_dict = checked


def check_loaded(model, names):
    """No weight the checkpoint names is still the NaN it was given room with."""
    empty = [name for name, weight in model.named_parameters()
             if name in names and weight.is_floating_point() and bool(weight.isnan().any())]
    if empty:
        raise mismatch("of the checkpoint were not loaded", empty)


def room_for(model, names, device):
    """Give every weight the checkpoint fills its place on the device, holding
    NaN, without sending there the values about to be overwritten: moving them
    was 3.5 GB, a third of a load. The body's backbone is kept in bfloat16."""
    import torch

    for name, weight in model.named_parameters():
        if name in names and weight.is_floating_point():
            dtype = torch.bfloat16 if name.startswith("body.backbone.") else weight.dtype
            weight.data = torch.full(weight.shape, float("nan"), dtype=dtype, device=device)


# Where FABPredictor is told its body models are: nowhere. It would load the MHR
# rig a second time and the SMPL body to fit a mesh the reader never reads, and a
# person detector although every read is given its box.
NO_BODY_MODELS = Path(__file__).with_name("no-body-models")


@contextmanager
def rig_on_host():
    """Both pose heads read the MHR rig onto the card while FAB is building the
    body on the host, which then moves it back and later to the card again."""
    import torch

    read = torch.jit.load

    def on_host(source, *args, **kwargs):
        if Path(str(source)).name == "mhr_model.pt":
            kwargs["map_location"] = "cpu"
        return read(source, *args, **kwargs)

    torch.jit.load = on_host
    try:
        yield
    finally:
        torch.jit.load = read


def add_trt_packages():
    """Make .runtime/fab/trt importable. It goes last, so nothing installed in
    the image is replaced."""
    if TRT_PACKAGES.is_dir() and str(TRT_PACKAGES) not in sys.path:
        sys.path.append(str(TRT_PACKAGES))


def engine_file():
    """The engine built on this GPU, or None."""
    if ENGINE == "0":
        return None
    try:
        from fab import paths

        path = paths.engines_dir(0) / Path(paths.model_file(MODEL)).resolve().parent.name / "body-m1.engine"
        if not path.is_file():
            return None
        add_trt_packages()
        if importlib.util.find_spec("tensorrt") is None:
            logging.warning("FAB: %s is there but tensorrt is not installed (docs/fab.md); reading with PyTorch", path)
            return None
        return path
    except Exception:
        logging.warning("FAB: cannot look for a TensorRT engine", exc_info=True)
        return None


# Parts of model.body that run inside the engine, not in PyTorch.
ENGINE_REPLACES = ("backbone", "decoder", "decoder_hand", "head_pose_hand")
_engine_failed = set()


def uses_engine(predictor):
    return str(getattr(predictor, "backend", "")).endswith(".engine")


def drop_engine(predictor):
    """After the engine failed while reading: load without it from now on."""
    _engine_failed.add(str(predictor.backend))
    release()


def engine_reader(path):
    """FAB with its body network in TensorRT, or None with the reason logged."""
    try:
        predictor = load(True, body_engine=str(path))
        if not uses_engine(predictor):
            raise RuntimeError(f"backend is {getattr(predictor, 'backend', None)}")
        return predictor
    except Exception as error:
        if card.out_of_memory(error):
            raise               # the engine is not at fault: wait for the card and load again
        logging.warning("FAB: TensorRT engine %s not used; reading with PyTorch", path, exc_info=True)
        return None


_latest = None          # a weak reference to the reader last given out, for release to park


@lru_cache(maxsize=1)
def reader():
    """FAB's predictor, refilled from the one the last release parked (fab_park), or
    built on the CPU and moved to the GPU: FAB constructs
    the full SAM 3D Body (840M parameters) and a copy of its backbone before
    swapping in the student backbone, which needs 6-7 GB at load time. A
    TensorRT engine built here replaces the PyTorch body."""
    global _latest
    import torch

    _latest = None          # a load that fails leaves nothing to park
    path = engine_file()
    predictor = None
    if path is not None and str(path) not in _engine_failed:
        predictor = engine_reader(path)
        if predictor is None:
            _engine_failed.add(str(path))
            gc.collect()
            torch.cuda.empty_cache()
    if predictor is None:
        predictor = replayed(unparked())
    _latest = weakref.ref(predictor)
    torch.cuda.empty_cache()
    # The checkpoint and the weights drawn on the CPU are gigabytes of freed
    # blocks that glibc would keep for the whole of the job.
    give_back()
    return predictor


def unreplayed():
    """A predictor whose every reading runs the model's forward in Python, so that a hook on the model sees
    that frame: no graph, compiled path or TensorRT engine, whatever the switches say."""
    import torch

    predictor = load(False)
    torch.cuda.empty_cache()        # as reader(): cuBLAS and cuDNN take memory outside the allocator's cache
    give_back()
    return predictor


def unparked():
    """The PyTorch predictor, not compiled: the parked one refilled, else a full load."""
    predictor = fab_park.revive()
    if predictor is None:
        stamps, floor = fab_park.stamps(), fab_park.card_bytes()    # before: what the load is made from
        predictor = load(False)
        fab_park.remember(predictor, stamps, floor)
    return predictor


def load(fast, **options):
    """The PyTorch predictor, without the random draw when that is safe, and without the parts a body-only
    reading never uses (fab_body) unless it is the engine's."""
    import torch

    predictor = None
    if os.environ.get("CLIP2RIG_FAB_SKIP_INIT", "1") != "0":
        try:
            with unfilled_weights():
                predictor = build(fast, **options)
            if not all_filled(predictor.model):
                logging.warning("FAB: a weight is not in the checkpoint; loading again with random initialisation")
                predictor = None
        except (CheckpointError, fab_park.UnknownWeights):
            raise
        except Exception as error:
            if card.out_of_memory(error):
                raise           # the slow way needs the same room: loading twice was in vain
            logging.warning("FAB: fast load failed; loading the slow way", exc_info=True)
        if predictor is None:
            gc.collect()
            torch.cuda.empty_cache()
    if predictor is None:
        predictor = build(fast, **options)
    if lean(options):
        fab_body.prune(predictor)
    return predictor


def lean(options):
    return MODEL in fab_body.MODELS and not options.get("body_engine")


# A build patches torch.load and FAB's own functions for its duration. Two at
# once would restore each other's patches and leave them in place.
_building = Lock()


def build(fast, **options):
    with _building:
        fab_park.check_files()
        return _build(fast, **options)


def _build(fast, **options):
    import fab.decoder_model
    from fab.predictor import FABPredictor

    build_decoder = fab.decoder_model.build_fab_decoder
    names = set()

    def build_on_cpu(teacher, backbone="dinov3_vitb16", size=512, device="cuda", **kwargs):
        import torch

        model, teacher_backbone = build_decoder(teacher, backbone, size, device="cpu", **kwargs)
        # FAB already computes the backbone under bfloat16 autocast; storing
        # its weights in bfloat16 too saves about 0.6 GB for FAB-L, the margin
        # it needs next to the CUDA context on a 4 GB card.
        with fab_body.aside(model) if lean(options) else nullcontext():
            room_for(model, names, device)
            model.body.backbone.to(torch.bfloat16)
            model.body.backbone_dtype = torch.bfloat16
            model = model.to(device)
        check_keys(model)
        if options.get("body_engine"):
            # The engine holds these itself, and it does not fit on a 4 GB card
            # next to them.
            for name in ENGINE_REPLACES:
                part = getattr(model.body, name, None)
                if part is not None:
                    part.to("cpu")
            torch.cuda.empty_cache()
        return model, teacher_backbone

    # FAB would otherwise pick up an engine by itself on its compiled path.
    options.setdefault("body_engine", "")
    fab.decoder_model.build_fab_decoder = build_on_cpu
    try:
        with without_teacher_backbone(), mapped_checkpoints(names), rig_on_host():
            predictor = FABPredictor(MODEL, fast=fast, device="cuda", smpl_fitter="", parts=False, detector="",
                                     bm_dir=str(NO_BODY_MODELS), **options)
        if names:
            check_loaded(predictor.model, names)
        return predictor
    finally:
        fab.decoder_model.build_fab_decoder = build_decoder


def release():
    """Free FAB's GPU memory once the pose step is done; its modules are kept without
    their weights, so that the next load only reads those again."""
    global _latest
    import torch

    predictor, _latest = _latest() if _latest is not None else None, None
    reader.cache_clear()
    if predictor is not None:
        fab_park.park(predictor)
    del predictor
    give_back()
    torch.cuda.empty_cache()


def joints(people):
    """The pipeline's joint dict from FAB's first person, or None. The points
    are the fitted MHR body's joints projected to the image: a template
    skeleton with fixed proportions, so its limbs cannot cross or stretch the
    way independently placed keypoints can (on 150 audited frames 77 % were
    right against 66 % for RTMPose with clean-up)."""
    if not people:
        return None
    person = people[0]
    points = np.asarray(person.get("keypoints2d_projected", person.get("keypoints2d")), float)
    visibility = np.asarray(person.get("keypoint_visibility", np.ones((84, 3))), float)
    found = {name: (points[index], bool(visibility[index, 0] + visibility[index, 1] >= ON_BODY))
             for name, index in MHR_INDEX.items()}
    found.update(head_point.marks(points, visibility[:, 0] + visibility[:, 1] >= ON_BODY))
    for name, part in (("neck", "shoulder"), ("pelvis", "hip")):
        left, right = found[f"left_{part}"], found[f"right_{part}"]
        found[name] = ((left[0] + right[0]) / 2, left[1] and right[1])
    return found


def yaw(people):
    """Which way the fitted 3D body faces (degrees, see facing.body_yaw), or None."""
    from clip2rig.tracking.facing import body_yaw

    if not people or "keypoints3d" not in people[0]:
        return None
    points = np.asarray(people[0]["keypoints3d"], float)
    return body_yaw(*(points[MHR_INDEX[name]] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")))


def read(predictor, frame, box):
    """Joints for the subject box on one BGR frame."""
    return read_with_yaw(predictor, frame, box)[0]


def read_with_yaw(predictor, frame, box):
    """(joints, body yaw) for the subject box on one BGR frame."""
    people = predictor.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), boxes=np.asarray(box, np.float32)[None])
    return joints(people), yaw(people)


# Two readers disagreeing by more than this median joint distance (torso
# lengths) means at least one is wrong: on the audit it marked 7 of 13 wrong
# frames and 1 of 35 right ones, against 1 of 13 for the hardening labels.
DISPUTE_GAP = .5
MIN_SHARED_JOINTS = 5


def reader_gap(first, second):
    """Median distance in torso lengths between the joints both readings place
    on the body, or None when they share too few to compare."""
    if first is None or second is None:
        return None
    names = [name for name in MHR_INDEX if first[name][1] and second[name][1]]
    if len(names) < MIN_SHARED_JOINTS:
        return None
    torso = max(float(np.linalg.norm(np.subtract(second["neck"][0], second["pelvis"][0]))), 8.)
    return float(np.median([np.linalg.norm(np.subtract(first[n][0], second[n][0])) for n in names])) / torso


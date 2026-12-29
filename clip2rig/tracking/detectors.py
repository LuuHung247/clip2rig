"""The person detectors and pose readers: loading them on the card or the CPU, and the boxes they find."""

from functools import lru_cache

import cv2
import numpy as np

from clip2rig import card
from clip2rig import picture


@lru_cache(maxsize=1)
def onnx_device():
    """cuda when the GPU build of ONNX Runtime is installed (compose.gpu.yaml);
    it runs on the CUDA 12 libraries torch's cu126 wheel ships."""
    import onnxruntime

    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        return "cpu"
    if card.missing():
        card.tell_missing()
        return "cpu"
    if hasattr(onnxruntime, "preload_dlls"):
        onnxruntime.preload_dlls()
    start_torch_first()
    return "cuda"


def start_torch_first():
    """torch puts its first tensor on the card before ONNX Runtime makes a session there. Without that a
    card that is full at the first session leaves cuBLAS unable to start for the life of the process,
    whatever is freed afterwards (seen on the 4 GB card: cublasCreate failed with 3 GB free)."""
    try:
        import torch
    except ImportError:
        return
    torch.zeros(1, device="cuda")
    card.identify()


@lru_cache(maxsize=1)
def models(directory):
    from rtmlib import RTMPose, YOLOX

    detector = directory / "yolox-humanart-m.onnx"
    pose = directory / "rtmpose-m.onnx"
    if not detector.is_file() or not pose.is_file():
        raise ValueError("The RTMPose model is missing. Build the API's Docker image again.")
    device = onnx_device()
    return (made(lambda: YOLOX(str(detector), device=device), device),
            made(lambda: RTMPose(str(pose), model_input_size=(192, 256), backend="onnxruntime", device=device),
                 device))


def made(factory, device):
    """factory()'s model, its session on the card when device says so."""
    if device != "cuda":
        return factory()
    return on_card(_naming_the_card(factory)(), device)


def on_card(model, device):
    """ONNX Runtime goes on the CPU by itself when the card refuses a session: that is a full card, not a
    slower run."""
    session = getattr(model, "session", None)
    if device != "cuda" or session is None:
        return model
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("ONNX Runtime did not get the model onto the card (CUDA: failed to allocate memory)")
    session.disable_fallback()      # nor in the middle of a run: the card's error is raised instead
    session.run = _naming_the_card(session.run)
    return model


def _naming_the_card(run):
    """Its allocator says nothing of where it ran out, the card's or the host's: a card seen with room
    for the whole stage did not refuse, and a host that is full must not pass for a full card."""
    def named(*args, **kwargs):
        try:
            return run(*args, **kwargs)
        except Exception as error:
            if "allocate memory" in str(error).lower() and not _roomy():
                raise RuntimeError(f"CUDA session: {error}") from error
            raise
    return named


def _roomy():
    """Whether the card has the room a stage with these models starts with."""
    have = card.free()
    return have is not None and have >= card.NEED["follow"]


@lru_cache(maxsize=1)
def cpu_detector(directory):
    """The person detector of models() on 2 CPU threads, for a request made
    while a job has the card."""
    import onnxruntime
    from rtmlib import YOLOX

    path = directory / "yolox-humanart-m.onnx"
    if not path.is_file():
        raise ValueError("The RTMPose model is missing. Build the API's Docker image again.")
    detector = YOLOX(str(path), device="cpu")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    detector.session = onnxruntime.InferenceSession(str(path), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
    return detector


@lru_cache(maxsize=1)
def second_reader(directory):
    """RTMPose-x for the frames RTMPose-m rejects, or None. On small, dark,
    blurred figures (night scenes) it read 13 of 150 rejected frames
    and 42 of 50 good ones against 0 and 35 for RTMPose-m, but takes about
    300 ms per frame on the CPU, so it only runs on the GPU."""
    from rtmlib import RTMPose

    path = directory / "rtmpose-x.onnx"
    if onnx_device() != "cuda" or not path.is_file():
        return None
    return made(lambda: RTMPose(str(path), model_input_size=(288, 384), backend="onnxruntime", device="cuda"), "cuda")


# Detector confidence. Only boxes at or above STRONG_SCORE are used. Weaker
# boxes were tried as track continuations on one film and made coverage worse
# (3168 to 2704 visible frames): they sit near the subject but with the wrong
# size, which drags the track's scale until correct boxes are rejected.
STRONG_SCORE = .3
WEAK_SCORE = .02


def read_frame(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise ValueError("Could not read the frame of the person mark.")
    return frame


def scored_boxes(detector, frame, floor=WEAK_SCORE, area=None, scale=1.):
    """Boxes with their confidence. rtmlib drops scores and keeps only boxes
    above 0.3 for end-to-end ONNX models, so read the raw output here.
    area: the video's picture (picture.area); black bars are left out of what
    the detector sees. scale: the frame's size as a share of the video's."""
    frame, offset = picture.inside(area, frame, scale)
    height, width = frame.shape[:2]
    output = None
    if hasattr(detector, "preprocess") and hasattr(detector, "inference"):
        image, ratio = detector.preprocess(frame)
        output = detector.inference(image)[0]
    if output is not None and output.ndim == 3 and output.shape[-1] == 5:
        boxes, scores = output[0, :, :4] / ratio, output[0, :, 4]
    else:  # models without built-in NMS: rtmlib already filtered them
        boxes = np.asarray(detector(frame), dtype=float).reshape(-1, 4)
        scores = np.ones(len(boxes))
    boxes = np.clip(np.asarray(boxes, dtype=float).reshape(-1, 4), 0, [width, height, width, height])
    keep = (np.asarray(scores) >= floor) & np.all(boxes[:, 2:] - boxes[:, :2] >= 12, axis=1)
    return boxes[keep] + offset, np.asarray(scores, dtype=float)[keep]


def frame_boxes(detector, frame):
    boxes, _ = scored_boxes(detector, frame, STRONG_SCORE)
    return boxes


def detect_boxes(capture, detector, index, width, height):
    return frame_boxes(detector, read_frame(capture, index))


def release_onnx_models():
    """Close the ONNX Runtime sessions (RTMPose-m/x, YOLOX): together they keep
    about 1 GB of GPU memory for the life of the process."""
    import gc

    models.cache_clear()
    second_reader.cache_clear()
    gc.collect()

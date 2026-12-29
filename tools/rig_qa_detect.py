"""The person detector of rig_qa: on the GPU when its lock is free, else on the CPU.

Frames are shrunk to the detector's input size during the one decoding pass, with
the same resize the detector would apply, so it sees the same pixels as before.
"""

import fcntl
import hashlib
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from clip2rig import picture
from clip2rig.pipeline import RUNTIME

log = logging.getLogger(__name__)

INPUT_SIZE = 640            # YOLOX-m input, checked against the loaded model
MIN_BOX = 12                # frame pixels, as in detectors.scored_boxes
CHUNKS_PER_WORKER = 2
MOST_THREADS = 4            # of one detector; its boxes are the same with any number
CPU_QUOTA = "/sys/fs/cgroup/cpu.max"
_DETECTORS = {}


def sample_of(t, frame, area):
    """What the detector is given of frame t: (t, its picture as the picture part
    of the detector's letterbox, (width, height, offset) of that picture)."""
    seen, offset = picture.inside(area, frame)
    return t, shrink(seen), (seen.shape[1], seen.shape[0], offset)


def shrink(frame):
    """The picture part of the detector's letterbox."""
    ratio = min(INPUT_SIZE / frame.shape[0], INPUT_SIZE / frame.shape[1])
    size = (int(frame.shape[1] * ratio), int(frame.shape[0] * ratio))
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)


def usable_cores(quota=CPU_QUOTA):
    """The processors this process may keep busy: those it may run on, within its container's quota."""
    cores = len(os.sched_getaffinity(0))
    try:
        most, period = Path(quota).read_text().split()
        return max(1, min(cores, int(most) // int(period)))
    except (OSError, ValueError):       # no quota ("max") or nothing to read
        return cores


def detector_threads(workers, cores):
    """Threads of each of a check's `workers` detectors: together at most half of the cores."""
    return max(1, min(MOST_THREADS, cores // 2 // workers))


def of_samples(saved, wanted):
    """The saved detections of the frames `wanted`, or None when not all of them are there."""
    if saved is None:
        return None
    found = [row for row in saved if row[0] in wanted]
    return found if len(found) == len(wanted) else None


def _load(model_dir, device, threads=1):
    """One detector per process and device; `threads` maths threads on the CPU side."""
    if (model_dir, device) not in _DETECTORS:
        import onnxruntime

        from clip2rig.tracking import detectors

        create = onnxruntime.InferenceSession

        def session(*args, **kwargs):
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
            kwargs.setdefault("sess_options", options)
            return create(*args, **kwargs)

        chosen = detectors.onnx_device
        onnxruntime.InferenceSession = session
        detectors.onnx_device = lambda: chosen() if device == "cuda" else "cpu"
        try:
            detector = detectors.models.__wrapped__(Path(model_dir))[0]
        finally:
            onnxruntime.InferenceSession, detectors.onnx_device = create, chosen
        if tuple(detector.model_input_size) != (INPUT_SIZE, INPUT_SIZE):
            raise ValueError(f"The person detector takes {detector.model_input_size} input, {INPUT_SIZE} is needed.")
        _DETECTORS[model_dir, device] = detector
    return _DETECTORS[model_dir, device]


def boxes_of(detector, small, size, floor):
    """(boxes in frame pixels, scores) of a shrunk frame; size is (w, h)."""
    image, _ = detector.preprocess(small)
    output = detector.inference(image)[0]
    if output.ndim != 3 or output.shape[-1] != 5:
        raise ValueError("The person detector returns no confidence scores.")
    ratio = min(INPUT_SIZE / size[1], INPUT_SIZE / size[0])
    boxes = np.clip(np.asarray(output[0, :, :4] / ratio, float), 0, [*size, *size])
    scores = np.asarray(output[0, :, 4], float)
    keep = (scores >= floor) & np.all(boxes[:, 2:] - boxes[:, :2] >= MIN_BOX, axis=1)
    return boxes[keep], scores[keep]


def detect_chunk(job):
    model_dir, device, samples, floor, threads = job
    detector = _load(model_dir, device, threads)
    out = []
    for t, small, (width, height, offset) in samples:
        boxes, scores = boxes_of(detector, small, (width, height), floor)
        out.append((t, boxes + offset, scores))
    return out


@contextmanager
def gpu_if_free():
    """Yield True while holding the GPU lock; never wait for another job."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        yield False
        return
    with open(RUNTIME / "gpu.lock", "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def cache_path(video, model_dir, floor, step):
    """Detections depend only on the video, the model and the sampling, not on
    the rig, so a re-run after a rig or camera fix can reuse them. None when
    there is no model: the detector then reports why it cannot run."""
    model = Path(model_dir) / "yolox-humanart-m.onnx"
    if not model.is_file():
        return None
    model = model.stat()
    digest = hashlib.sha256()
    with open(video, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    digest.update(f"{model.st_size} {INPUT_SIZE} {MIN_BOX} {floor} {step} {picture.area(video)}".encode())
    return RUNTIME / "camera-runs" / "qa" / "detections" / f"{digest.hexdigest()[:32]}.json"


def load_cache(path):
    """Saved detections, or None when there are none or the file is damaged."""
    if path is None:
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return [(t, np.array(boxes, float).reshape(-1, 4), np.array(scores, float)) for t, boxes, scores in rows]
    except (OSError, ValueError):
        return None


def save_cache(path, detections):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}")
    partial.write_text(json.dumps([(t, b.tolist(), s.tolist()) for t, b, s in detections]), encoding="utf-8")
    partial.replace(path)


def run_detector(pool, model_dir, samples, floor, workers):
    """(detections, device used, why it could not run or None).
    samples: sample_of() of the frames, in order."""
    model_dir = str(model_dir)
    with gpu_if_free() as free:
        if free:
            try:
                return detect_chunk((model_dir, "cuda", samples, floor, 1)), "cuda", None
            except Exception:  # out of memory or no CUDA: the CPU gives the same boxes
                log.warning("Person detector failed on the GPU, using the CPU", exc_info=True)
            finally:
                _DETECTORS.clear()
    step = max(1, len(samples) // (workers * CHUNKS_PER_WORKER))
    threads = detector_threads(workers, usable_cores())
    jobs = [(model_dir, "cpu", samples[i:i + step], floor, threads) for i in range(0, len(samples), step)]
    try:
        return [item for part in pool.map(detect_chunk, jobs) for item in part], "cpu", None
    except Exception as error:  # any failure of the model means "not checked"
        return [], "cpu", f"The person detector failed: {error}"

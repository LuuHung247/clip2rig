"""SAM 2 over a video: the model, the frames it is given, one propagation and the box of a mask."""

from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
import logging
import threading

import cv2
import numpy as np

from clip2rig import card, stop


MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
MODEL_FILE = "sam2.1_hiera_tiny.pt"
IMAGE_SIZE = 768
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], np.float32)
# Frames per propagation chunk. SAM 2 keeps the chunk's frames resized to
# 768 px in RAM (about 7 MB each), so 200 frames stay near 1.4 GB.
CHUNK = 200
# Who is told of each frame SAM has been through, on the thread that tracks.
_watching = threading.local()


def frame_seen():
    if seen := getattr(_watching, "seen", None):
        seen()


def told_no_longer(tracking):
    """Nobody is told of frames once tracking() is over, however it ended."""
    @wraps(tracking)
    def watched(*args, **kwargs):
        try:
            return tracking(*args, **kwargs)
        finally:
            _watching.seen = _watching.mark = None
    return watched


# A mask smaller than this share of the frame is treated as lost.
MIN_AREA = 2e-4
BOX_MARGIN = .06


def gpu_available():
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


@lru_cache(maxsize=1)
def predictor(model_dir):
    from sam2.build_sam import build_sam2_video_predictor

    model = build_sam2_video_predictor(MODEL_CONFIG, str(Path(model_dir) / MODEL_FILE), device="cuda",
                                       hydra_overrides_extra=[f"++model.image_size={IMAGE_SIZE}"])
    if compile_enabled():
        import torch
        import torch._dynamo

        # The Hiera image encoder sees one fixed-size frame per call. Compiled,
        # SAM 2.1 tiny propagates at 52 ms a frame instead of 64.5 on an RTX
        # 3050 Ti. Compile errors fall back to the eager encoder.
        torch._dynamo.config.suppress_errors = True
        model.image_encoder = torch.compile(model.image_encoder, dynamic=False)
    return model


def compile_enabled():
    """torch.compile needs a C compiler for Triton's launcher; CLIP2RIG_SAM_COMPILE=0 turns it off."""
    import os
    import shutil

    if os.environ.get("CLIP2RIG_SAM_COMPILE", "1") == "0":
        return False
    return bool(os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc"))


def padded_box(area, x1, y1, x2, y2, width, height):
    """The subject box for a mask's pixel extent, or None when the mask is too
    small to be the subject."""
    if area < MIN_AREA * width * height:
        return None
    pad_x, pad_y = (x2 - x1) * BOX_MARGIN, (y2 - y1) * BOX_MARGIN
    return np.array([max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)], float)


def mask_box(mask, width, height):
    """Bounding box of a mask with a small margin, or None when it is empty."""
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return padded_box(len(xs), xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, width, height)


def dam4sam_mask_box(mask):
    """Convert an original-resolution DAM4SAM mask to the SAM box contract."""
    if mask is None:
        return None
    height, width = mask.shape
    return mask_box(mask, width, height)


def merge_dam4sam_directions(forward, backward):
    """Merge sparse boxes; the forward anchor wins when both are present."""
    result = {index: box for index, box in backward.items() if box is not None}
    result.update({index: box for index, box in forward.items() if box is not None})
    return result


def dam4sam_direction(capture, tracker, anchor, seed, start, end, step, advance):
    """Run streaming tracking from the anchor through one shot edge."""
    indices = list(range(anchor, end)) if step > 0 else list(range(anchor, start - 1, -1))
    boxes = {}
    first = True
    try:
        for offset in range(0, len(indices), CHUNK):
            group = indices[offset:offset + CHUNK]
            ascending = sorted(group)
            frames = read_frames(capture, ascending)
            by_index = dict(zip(ascending, frames))
            for index in group:
                rgb = cv2.cvtColor(by_index[index], cv2.COLOR_BGR2RGB)
                mask, _score = tracker.init(rgb, seed) if first else tracker.track(rgb)
                first = False
                boxes[index] = dam4sam_mask_box(mask)
                if index != anchor or step > 0:
                    advance(1)
    finally:
        tracker.close()
    return boxes


def tensor_box(mask, width, height):
    """mask_box for a boolean mask still on the GPU. Copying the full 1080p
    mask to the CPU and scanning it there cost 6 ms of the 70 ms per frame;
    this moves five numbers."""
    import torch

    rows, cols = mask.any(1), mask.any(0)
    top = torch.argmax(rows.int())
    bottom = rows.numel() - torch.argmax(rows.flip(0).int())
    left = torch.argmax(cols.int())
    right = cols.numel() - torch.argmax(cols.flip(0).int())
    area, x1, y1, x2, y2 = torch.stack([mask.sum(), left, top, right, bottom]).tolist()
    return padded_box(area, x1, y1, x2, y2, width, height) if area else None


def each_frame(capture, indices):
    """Decode the given ascending frames straight through, skipping the rest."""
    wanted = set(indices)
    capture.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
    for index in range(indices[0], indices[-1] + 1):
        if index in wanted:
            ok, frame = capture.read()
            if ok:
                yield frame
        else:
            ok = capture.grab()
        if not ok:
            raise ValueError("Could not read all the video frames.")


def read_frames(capture, indices):
    return list(each_frame(capture, indices))


def frames_tensor(frames, count=None):
    """The normalised (N, 3, S, S) tensor SAM 2 builds from its JPEG folders,
    made from frames already in memory. Filled one frame at a time, so frames
    may be an iterator of count frames: whole-chunk copies on the way held three
    times the tensor, 4 GB a chunk."""
    import torch

    size = (IMAGE_SIZE, IMAGE_SIZE)
    images = np.empty((len(frames) if count is None else count, 3, IMAGE_SIZE, IMAGE_SIZE), np.float32)
    filled = 0
    for at, frame in enumerate(frames):
        resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_CUBIC)
        images[at] = ((resized.astype(np.float32) / 255. - IMAGE_MEAN) / IMAGE_STD).transpose(2, 0, 1)
        filled += 1
    if filled != len(images):
        # The rows left over hold whatever was in memory: never a model input.
        raise ValueError(f"SAM 2: {filled} frames for {len(images)} places")
    return torch.from_numpy(images)


@contextmanager
def preloaded(images, height, width):
    """SAM 2's init_state only reads frames through load_video_frames. Hand it
    the in-memory tensor instead of writing and re-reading a JPEG folder,
    which took 56 ms of the 200 ms per frame on 1440p sources."""
    import sam2.sam2_video_predictor as module

    original = module.load_video_frames
    module.load_video_frames = lambda **_kwargs: (images, height, width)
    try:
        yield
    finally:
        module.load_video_frames = original


def load_chunk(capture, indices):
    """SAM 2's input tensor for one chunk, and the source frames the looks are
    sampled from: one in LOOK_EVERY, None in the other places. Keeping them all
    was 1.2 GB a chunk of 1080p, with two chunks alive. Runs on the prefetch
    thread: building the tensor took 13 ms per frame on the GPU's thread."""
    frames = []

    def decoded():
        for at, frame in enumerate(each_frame(capture, indices)):
            frames.append(frame if at % LOOK_EVERY == 0 else None)
            yield frame

    images = frames_tensor(decoded(), len(indices))
    return frames, images


def propagate(model, chunk, prompt_index, box=None, mask=None, reverse=False, keep=None, end_prompt=None,
              masks=None):
    """Subject box per chunk frame (None where the mask is lost), plus the
    full mask of frame keep for handing over to the next chunk. A chunk the card
    ran out under is propagated again whole."""
    def attempt():
        mark = getattr(_watching, "mark", None)
        back = mark() if mark else None
        try:
            return _propagate_once(model, chunk, prompt_index, box, mask, reverse, keep, end_prompt, masks)
        except Exception:
            if back:
                back()      # its frames are told again
            raise

    return card.again("follow", attempt)


def _propagate_once(model, chunk, prompt_index, box, mask, reverse, keep, end_prompt, masks):
    from clip2rig.diagnostics import current
    diag = current()
    # Decoder outputs contain the object-presence logit and IoU, even in SAM
    # versions whose video predictor discards them from its public yield.
    captured = []
    handle = None
    if diag is not None and hasattr(model, "sam_mask_decoder"):
        def capture_scores(_module, _args, output):
            try:
                def scalar(value, maximum=False):
                    values = value.detach().float().reshape(-1)
                    number = float((values.max() if maximum else values[0]).cpu().item()) if values.numel() else None
                    return number if number is not None and np.isfinite(number) else None
                captured.append({"object_score_logit": scalar(output[3]),
                                 "predicted_iou": scalar(output[1], True)})
            except Exception:
                captured.append({})
        try:
            handle = model.sam_mask_decoder.register_forward_hook(capture_scores)
        except Exception:
            logging.exception("Could not attach SAM diagnostic hook")
    try:
        return _propagate_with_diagnostics(model, chunk, prompt_index, box, mask, reverse, keep, end_prompt,
                                           diag, captured, masks)
    finally:
        if handle is not None:
            try:
                handle.remove()
            except Exception:
                logging.exception("Could not remove SAM diagnostic hook")


def small_mask(visible, box):
    """The mask inside its box as a compact grid, reduced on the GPU."""
    import torch.nn.functional as F
    from clip2rig.tracking.mask_pose import GRID, Mask

    x1, y1 = int(box[0]), int(box[1])
    x2, y2 = int(np.ceil(box[2])), int(np.ceil(box[3]))
    crop = visible[y1:y2, x1:x2][None, None].float()
    grid = F.interpolate(crop, size=(GRID, GRID), mode="area")[0, 0] >= .5
    return Mask((x1, y1, x2, y2), grid.cpu().numpy())


def _propagate_with_diagnostics(model, chunk, prompt_index, box, mask, reverse, keep, end_prompt, diag, captured,
                                masks=None):
    import torch
    frames, images = chunk
    height, width = frames[0].shape[:2]
    boxes, kept = {}, None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), preloaded(images, height, width):
        state = model.init_state(video_path="<memory>", offload_video_to_cpu=True, async_loading_frames=False)
        prompt_scores = {}
        captured.clear()
        if box is not None:
            model.add_new_points_or_box(state, frame_idx=prompt_index, obj_id=1, box=np.asarray(box, np.float32))
        else:
            model.add_new_mask(state, frame_idx=prompt_index, obj_id=1, mask=mask)
        if captured:
            prompt_scores[prompt_index] = captured[-1]
        captured.clear()
        if end_prompt is not None:
            index, end_box = end_prompt
            model.add_new_points_or_box(state, frame_idx=index, obj_id=1, box=np.asarray(end_box, np.float32))
            if captured:
                prompt_scores[index] = captured[-1]
            captured.clear()
        for index, _ids, logits in model.propagate_in_video(state, start_frame_idx=prompt_index, reverse=reverse):
            stop.check()
            frame_seen()
            visible = logits[0, 0] > 0
            boxes[index] = tensor_box(visible, width, height)
            if masks is not None and boxes[index] is not None:
                masks[index] = small_mask(visible, boxes[index])
            if diag is not None:
                # Conditioning outputs may have been computed before the hook.
                # Never attach a different frame's decoder output to them.
                conditioned = index == prompt_index or (end_prompt is not None and index == end_prompt[0])
                score = prompt_scores.get(index, {}) if conditioned else (captured[-1] if captured else {})
                diag.mask(index, visible, boxes[index], score)
                captured.clear()
            if index == keep and boxes[index] is not None:
                kept = visible.cpu().numpy()
        model.reset_state(state)
    return boxes, kept


LOOK_EVERY = 15          # chunk frames between appearance samples

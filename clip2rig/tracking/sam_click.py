"""The mask of the person a click names, among bodies that touch."""

from pathlib import Path

import cv2
import numpy as np

from clip2rig.tracking import sam_video


CLICK_SLACK = .02     # of the box's height: a person points no finer than this
MOSTLY = .5           # a mask lies on a body when most of it does
# A proposal may replace a box mask that is nobody else's only as that box's own
# body: nearly all inside the box and filling a fifth of it. The floor, a wall or
# a tree beside the person runs out of the box; a gap between the legs or a hat
# fills little of it.
BODY_INSIDE, BODY_FILL = .9, .2


def painted(mask, shape):
    """A stored Mask as a picture of the frame."""
    out = np.zeros(shape, bool)
    x1, y1 = max(0, int(mask.box[0])), max(0, int(mask.box[1]))
    x2, y2 = min(shape[1], int(np.ceil(mask.box[2]))), min(shape[0], int(np.ceil(mask.box[3])))
    if x2 > x1 and y2 > y1:
        out[y1:y2, x1:x2] = cv2.resize(mask.grid.astype(np.uint8), (x2 - x1, y2 - y1),
                                       interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def click_proposals(model_dir, image, point):
    """SAM 2's proposals for one click, as [(mask, score)]: a part, more of it, the whole."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    # its own model: the video predictor's compiled encoder does not serve the image predictor
    predicting = SAM2ImagePredictor(build_sam2(sam_video.MODEL_CONFIG, str(Path(model_dir) / sam_video.MODEL_FILE), device="cuda"))
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predicting.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            masks, scores, _ = predicting.predict(point_coords=np.array([point], np.float32),
                                                  point_labels=np.array([1]), multimask_output=True)
    finally:
        del predicting
        torch.cuda.empty_cache()
    return [(mask.astype(bool), float(score)) for mask, score in zip(masks, scores)]


class SharedBody(ValueError):
    """The click could not be told apart from another member. frame: of the click, set by who knows it."""
    frame = None

    def __init__(self):
        super().__init__("Cannot separate the person at the clicked point: the box around that point is already another character's. "
                         "Click on the body of the person to follow, on a frame that shows them clearly.")


def click_seed(model, chunk, box, point, others, propose):
    """A click names a pixel of the person. SAM 2 from the detector's box under
    it can give somebody else (two people in one box), so the box's mask is kept
    only when it holds the click and does not lie on another member. If not,
    the largest proposal for the click that holds it and lies neither on
    another member nor on what the box gave starts instead, if it can be a
    person there:
    the box gave another member: it lies mostly inside the box (the best scored
      such proposal when none is clear of the box's mask); without one there is
      nothing to start from, and the person is told;
    the box gave nobody who is known: it is a body of that box (BODY_INSIDE,
      BODY_FILL); without one the box stays, as for a click beside the person.
    chunk: the clicked frame alone. others: [Mask] of the other members there.
    Returns (box, mask) to start from, or None to keep the detector's box."""
    import torch
    frames, images = chunk
    height, width = frames[0].shape[:2]
    reach = max(1, round(CLICK_SLACK * float(box[3] - box[1])))
    x, y = int(point[0]), int(point[1])
    others = [painted(mask, (height, width)) for mask in others]
    left, top, right, bottom = (max(0, int(round(float(value)))) for value in box)

    def under_click(mask):
        return bool(mask[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1].any())

    def lies_on(mask, bodies):
        return any((mask & body).sum() > MOSTLY * mask.sum() for body in bodies)

    def inside(mask):
        return mask[top:bottom, left:right].sum() / max(1, mask.sum())

    def fills(mask):
        return mask.sum() / max(1, (right - left) * (bottom - top))

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), sam_video.preloaded(images, height, width):
        state = model.init_state(video_path="<memory>", offload_video_to_cpu=True, async_loading_frames=False)
        _, _, logits = model.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=np.asarray(box, np.float32))
        from_box = (logits[0, 0] > 0).cpu().numpy()
        model.reset_state(state)
    taken = lies_on(from_box, others)
    if under_click(from_box) and not taken:
        return None
    held = [(mask, score) for mask, score in propose(frames[0], point)
            if under_click(mask) and not lies_on(mask, others)
            and (inside(mask) > MOSTLY if taken else inside(mask) >= BODY_INSIDE and fills(mask) >= BODY_FILL)]
    clear = [mask for mask, _ in held if not lies_on(mask, [from_box])]
    if clear:
        mask = max(clear, key=np.sum)
    elif not taken:
        return None
    elif held:
        mask = max(held, key=lambda found: found[1])[0]
    else:
        raise SharedBody
    rows, columns = np.nonzero(mask)
    found = np.array([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1], float)
    return found, mask

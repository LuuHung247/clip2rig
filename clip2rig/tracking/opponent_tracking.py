"""Opponent-aware mask arbitration and conservative re-identification helpers."""
import cv2
import numpy as np

from clip2rig import stop

# These thresholds are experimental and must be measured on new videos.
WRONG_PERSON_IOU = .50
REFIND_OPPONENT_IOU = .20
MASK_SIZE = 128
REFIND_LOST_SAMPLES = 5
REFIND_STALE_OPPONENT_STEPS = 2


def exclusive_masks(subject_logits, opponent_logits):
    """Assign contested positive pixels to the larger logit, ties to subject.

    Works with numpy arrays and torch tensors without copying GPU logits.
    """
    subject = (subject_logits > 0) & ((opponent_logits <= 0) | (subject_logits >= opponent_logits))
    opponent = (opponent_logits > 0) & ((subject_logits <= 0) | (opponent_logits > subject_logits))
    return subject, opponent


def mask_iou(first, second):
    if first is None or second is None:
        return 0.
    intersection = np.count_nonzero(first & second)
    union = np.count_nonzero(first | second)
    return intersection / union if union else 0.


def wrong_person(subject, previous_opponent):
    return mask_iou(subject, previous_opponent) >= WRONG_PERSON_IOU


def exclude_opponent(frame, mask):
    """Black out the opponent on a copy; the decoder's original is untouched."""
    if mask is None:
        return frame
    height, width = frame.shape[:2]
    exclusion = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    result = frame.copy()
    result[exclusion] = 0
    return result


def candidate_overlaps_opponent(box, opponent_box):
    if opponent_box is None:
        return False
    from clip2rig.tracking.sam_tracking import overlap
    return overlap(box, opponent_box) >= REFIND_OPPONENT_IOU


def propagate_pair(model, chunk, prompt_index, subject_box, subject_mask, opponent_box, opponent_mask,
                   reverse, keep, previous_opponent=None, subject_masks=None):
    """Run both object IDs in one SAM session; retain compact CPU masks only."""
    import torch
    import torch.nn.functional as F
    from clip2rig.tracking.sam_video import frame_seen, preloaded, small_mask, tensor_box
    from clip2rig.diagnostics import current

    frames, images = chunk
    height, width = frames[0].shape[:2]
    boxes, opponents, kept = {}, {}, [None, None]
    previous = previous_opponent
    diag = current()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), preloaded(images, height, width):
        state = model.init_state(video_path='<memory>', offload_video_to_cpu=True, async_loading_frames=False)
        try:
            for obj_id, box, mask in ((1, subject_box, subject_mask), (2, opponent_box, opponent_mask)):
                if mask is not None:
                    model.add_new_mask(state, frame_idx=prompt_index, obj_id=obj_id, mask=mask)
                else:
                    model.add_new_points_or_box(state, frame_idx=prompt_index, obj_id=obj_id,
                                                box=np.asarray(box, np.float32))
            for index, ids, logits in model.propagate_in_video(state, start_frame_idx=prompt_index, reverse=reverse):
                stop.check()
                frame_seen()
                ids = list(ids)
                subject, opponent = exclusive_masks(logits[ids.index(1), 0], logits[ids.index(2), 0])
                small = F.interpolate(torch.stack([subject, opponent])[:, None].float(),
                                      size=(MASK_SIZE, MASK_SIZE), mode='nearest')[:, 0].bool().cpu().numpy()
                rejected = wrong_person(small[0], previous)
                boxes[index] = None if rejected else tensor_box(subject, width, height)
                if subject_masks is not None and boxes[index] is not None:
                    subject_masks[index] = small_mask(subject, boxes[index])
                opponents[index] = small[1].copy()
                if diag is not None:
                    diag.mask(index, subject if not rejected else torch.zeros_like(subject), boxes[index])
                    frame = diag.sam_indices[index]
                    if index == prompt_index and 'sam_refind' in diag.rows[frame]:
                        diag.rows[frame]['sam_refind']['sam_accepted'] = boxes[index] is not None
                    if rejected:
                        diag.rows[frame]['opponent_rejection'] = {'previous_mask_iou': mask_iou(small[0], previous)}
                if not rejected and small[1].any():
                    previous = opponents[index]
                if index == keep:
                    if boxes[index] is not None:
                        kept[0] = subject.cpu().numpy()
                    if opponent.any():
                        kept[1] = opponent.cpu().numpy()
        finally:
            model.reset_state(state)
    return boxes, opponents, kept


def track_pair_direction(capture, reader, model, anchor, seed, opponent_seed, start, end, step, reference,
                         stride, skip, progress, masks, subject_masks=None):
    from collections import deque
    from clip2rig.tracking.sam_tracking import RECENT_LOOKS, RECENT_SCALES, appearance, box_scale, chunk_indices, find_again
    from clip2rig.tracking.sam_video import CHUNK, LOOK_EVERY, load_chunk
    from clip2rig.diagnostics import current

    boxes, provenance = {}, {}
    looks = deque([reference] if reference is not None else [], maxlen=RECENT_LOOKS)
    scales = deque([float(box_scale(seed)[0])], maxlen=RECENT_SCALES)
    position, subject_box, subject_mask = anchor, seed, None
    opponent_box, opponent_mask, previous = opponent_seed, None, None
    diag = current()
    through = set()     # a chunk begun again goes through some frames a second time
    while start <= position < end:
        indices = chunk_indices(position, end - 1 if step > 0 else start, step, skip, CHUNK)
        local_prompt = 0 if step > 0 else len(indices) - 1
        edge_local = len(indices) - 1 if step > 0 else 0
        edge = indices[edge_local]
        loaded = load_chunk(capture, indices)
        if diag is not None:
            diag.start_sam_run(indices)
        seen = {}
        try:
            found, opp, kept = propagate_pair(model, loaded, local_prompt, subject_box, subject_mask,
                                               opponent_box, opponent_mask, step < 0, edge_local, previous,
                                               *(() if subject_masks is None else (seen,)))
        finally:
            if diag is not None:
                diag.end_sam_run()
        ordered = list(range(len(indices))) if step > 0 else list(range(len(indices) - 1, -1, -1))
        lost = 0
        loss_at = None
        for local in ordered:
            lost = lost + 1 if found.get(local) is None else 0
            if lost >= REFIND_LOST_SAMPLES:
                loss_at = local
                break
        loss_offset = ordered.index(loss_at) if loss_at is not None else len(ordered)
        for order_index, local in enumerate(ordered):
            index = indices[local]
            if local not in found:
                continue
            masks[index] = opp[local]
            box = found[local]
            if order_index >= loss_offset:
                box = None
            if box is not None:
                boxes[index] = box
                if subject_masks is not None and local in seen:
                    subject_masks[index] = seen[local]
                scales.append(float(box_scale(box)[0]))
                if local % LOOK_EVERY == 0:
                    image = exclude_opponent(loaded[0][local], opp[local])
                    hist = appearance(image, box)
                    if hist is not None:
                        looks.append(hist)
                if diag is not None:
                    provenance[index] = {'source': 'sam', 'sam': diag.sam_run.get(index)}
        progress(len(set(indices) - through) * skip)
        through.update(indices)
        if loss_at is not None:
            # Search within the already-propagated chunk using the opponent's
            # mask at each candidate frame, including the final chunk.
            offset = ordered.index(loss_at)
            candidates = [indices[i] for i in ordered[offset:] if i in opp and opp[i].any()]
            by_frame = {indices[i]: opp[i] for i in ordered if i in opp}
            height, width = loaded[0][0].shape[:2]
            def opponent_at(index):
                ys, xs = np.nonzero(by_frame[index])
                return np.array([xs.min() * width / MASK_SIZE, ys.min() * height / MASK_SIZE,
                                 (xs.max() + 1) * width / MASK_SIZE, (ys.max() + 1) * height / MASK_SIZE])
            found_again = find_again(reader, looks, float(np.median(scales)), candidates[::max(1, stride // skip)],
                                     opponent_box=opponent_at, with_score=True)
            if found_again is not None:
                next_position, next_box, score = found_again
                # Do not retain SAM's unprompted identity after the long loss.
                for index in list(boxes):
                    if (index - indices[loss_at]) * step >= 0:
                        boxes.pop(index, None)
                        provenance.pop(index, None)
                position, subject_box, subject_mask = next_position, next_box, None
                opponent_mask = cv2.resize(by_frame[position].astype(np.uint8), (width, height),
                                           interpolation=cv2.INTER_NEAREST).astype(bool)
                opponent_box = None
                previous = by_frame[position]
                if diag is not None:
                    diag.rows[position]['sam_refind'] = {'appearance_distance': score, 'opponent_frame': position}
                continue
            # The unprompted track after a prolonged loss is not trustworthy.
            for index in list(boxes):
                if (index - indices[loss_at]) * step >= 0:
                    boxes.pop(index, None)
                    provenance.pop(index, None)
        if loss_at is not None:
            kept[0] = None
        if edge == (end - 1 if step > 0 else start) or len(indices) == 1:
            break
        if kept[1] is None:
            # Without the opponent we cannot safely arbitrate the next chunk.
            break
        previous = opp.get(edge_local)
        opponent_mask, opponent_box = kept[1], None
        if kept[0] is not None:
            position, subject_box, subject_mask = edge, None, kept[0]
            continue
        # At a chunk boundary, attempt re-identification against the last
        # known opponent location, then re-prompt SAM. Never count a box as a
        # successful recovery until SAM has propagated it.
        ys, xs = np.nonzero(kept[1])
        last_opponent_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float) if len(xs) else None
        boundary = min(end, edge + (REFIND_STALE_OPPONENT_STEPS * stride + 1)) if step > 0 else max(start - 1, edge - (REFIND_STALE_OPPONENT_STEPS * stride + 1))
        ahead = range(edge + step, boundary, step * stride)
        found_again = find_again(reader, looks, float(np.median(scales)), ahead,
                                 opponent_box=last_opponent_box, with_score=True)
        if found_again is None:
            break
        position, subject_box, score = found_again
        subject_mask = None
        if diag is not None:
            diag.rows[position]['sam_refind'] = {'appearance_distance': score, 'opponent_frame': edge}
    if diag is not None:
        diag.direction_masks = provenance
    return boxes

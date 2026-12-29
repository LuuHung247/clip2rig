"""Continuous subject boxes from SAM 2.1 video mask propagation.

The detector-driven tracker leaves a hole on every frame where the person
detector is unsure: small, blurred, backlit or upside-down figures score near
zero. SAM 2 carries a mask of the clicked subject through time with a memory
of its appearance, so it keeps the subject on frames no detector would find.
Measured on 250 frames of a film with quick close passes: a mask on every
one, including two stretches the detector tracker lost. On an RTX 3050 Ti
the model takes 0.17 s/frame at its native 1024 px and 0.09 s/frame at
768 px with boxes matching 1024 px closely (IoU median 0.977, none below
0.5); 640 px drifted on small figures (20 frames below 0.5). CPU runs at
3.6 s/frame, hence GPU only.
"""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import logging
import os

import cv2
import numpy as np

from collections import deque

from clip2rig.tracking.mask_pose import SAME_BOX
from clip2rig.tracking.subject_tracking import appearance, appearance_distance, box_scale, interpolate_boxes
from clip2rig.tracking.detectors import STRONG_SCORE
from clip2rig.tracking import sam_video, sam_click


# SAM 2 runs at about 30 frames per second of video: every second frame of a
# 60 fps clip. Boxes in between are interpolated; poses are still read on
# every frame. This halves the slowest step on high frame rate sources.
TARGET_RATE = 30.
# Re-identification in shots the user did not mark. A candidate must be the
# only confident person close to the subject's appearance gallery, and be
# found again at the same place on the next sample.
GALLERY_SIZE = 48
AUTO_MATCH = .35
AUTO_MARGIN = .08
AUTO_SAMPLE_SECONDS = .25
AUTO_MIN_SHOT_SECONDS = .5
# Colour alone cannot tell a costume from a dark-clothed passer-by in a crowd:
# in one street film a pedestrian among 10 people scored closer (0.19) than the real
# subject in other shots (0.30-0.34). Crowded frames are left to user anchors.
AUTO_MAX_PEOPLE = 2
# Passes over the unanchored shots, each with the gallery grown by the shots
# found in the pass before.
GALLERY_ROUNDS = 3
# A box the machine seeds SAM 2 with on its own must be a confident one. Weak
# detector boxes are loose: on a night game capture a 0.41 box ran from the
# subject down the street below, and SAM 2 then followed the street for a
# whole shot. Weaker boxes still count as people for the crowd guard.
SEED_SCORE = .5


# Finding the subject again after SAM 2 loses it mid-shot.
RECENT_LOOKS = 12        # appearance samples kept from the frames just tracked
RECENT_SCALES = 60       # box sizes kept to judge a plausible size
REFIND_APPEARANCE = .45  # several people in frame: strict
REFIND_ALONE = .55       # the only confident person in frame: no one to confuse
REFIND_SCALE = 3.


def find_again(reader, looks, scale, candidates, limit_people=2, opponent_box=None, with_score=False):
    """First frame where the subject is recognised again: the only matching
    confident person, a size within REFIND_SCALE of its recent median, and an
    appearance close to any recent sample. On close camera
    passes the last box before a loss is huge; comparing with the recent
    median instead of that box keeps the subject findable."""
    for index in candidates:
        boxes, scores = reader.scored(index)
        strong = scores >= STRONG_SCORE
        boxes, scores = boxes[strong], scores[strong]
        if not len(boxes) or len(boxes) > limit_people:
            continue
        hists = reader.describe(index, boxes)
        distance = np.array([min(appearance_distance(hist, list(looks))) if hist is not None and looks else 1.
                             for hist in hists])
        change = box_scale(boxes) / max(scale, 1.)
        change = np.maximum(change, 1 / change)
        limit = REFIND_ALONE if len(boxes) == 1 else REFIND_APPEARANCE
        matches = np.flatnonzero((distance <= limit) & (change <= REFIND_SCALE) & (scores >= SEED_SCORE))
        if opponent_box is not None:
            from clip2rig.tracking.opponent_tracking import candidate_overlaps_opponent
            rival = opponent_box(index) if callable(opponent_box) else opponent_box
            matches = [j for j in matches if not candidate_overlaps_opponent(boxes[j], rival)]
        if len(matches) == 1:
            j = matches[0]
            return (index, boxes[j], float(distance[j])) if with_score else (index, boxes[j])
    return None


# Splicing onto the previous run's track. An anchor added to fill a gap only
# needs SAM 2 until its track joins the subject the previous run already
# followed; from there the previous boxes are reused. Without this, one anchor
# late in a long shot re-tracked everything after it (9900 frames, 340 s) and
# the new pass could lose stretches the old one had found.
SPLICE_CHUNK = 60    # shorter chunks while the previous track is nearby
SPLICE_FRAMES = 5    # sampled frames nearest the chunk edge that must agree
SPLICE_IOU = .6


def joins_known(boxes, indices, known, step):
    """True when the newest SPLICE_FRAMES boxes of a chunk all overlap the
    previous run's boxes on the same frames."""
    ordered = indices if step > 0 else indices[::-1]
    shared = [index for index in ordered if index in boxes and index in known][-SPLICE_FRAMES:]
    edge = ordered[-1]
    return (len(shared) == SPLICE_FRAMES and edge in shared
            and all(overlap(boxes[index], known[index]) >= SPLICE_IOU for index in shared))


def leaves_known(boxes, indices, known):
    """The first frame (in tracking order) from which a chunk disagrees with the
    previous run: frames the previous run tracked where the new boxes are
    missing or do not overlap, on most of the shared frames. None if it agrees
    or the chunk does not reach the previous run's frames."""
    shared = [index for index in indices if index in known]
    if len(shared) < SPLICE_FRAMES:
        return None
    apart = [index for index in shared
             if index not in boxes or overlap(boxes[index], known[index]) < SPLICE_IOU]
    return apart[0] if len(apart) * 2 > len(shared) else None


def fill_from_known(boxes, known, lo, hi, skip):
    """The previous run's boxes in [lo, hi) where the new track has no box
    within skip frames on both sides (stride gaps are interpolated later)."""
    found = sorted(boxes)
    filled = {}
    for index, box in known.items():
        if not lo <= index < hi or index in boxes:
            continue
        at = bisect_right(found, index)
        before = found[at - 1] if at else None
        after = found[at] if at < len(found) else None
        if before is not None and after is not None and after - before <= skip:
            continue
        filled[index] = box
    return filled


def known_beyond(known, edge, start, end, step):
    return {index: box for index, box in known.items()
            if start <= index < end and (index > edge if step > 0 else index < edge)}


def chunk_indices(at, boundary, step, skip, length):
    indices = list(range(at, boundary + step, step * skip)[:length])
    # The first or last frame of the shot can be off the stride grid.
    if 0 < (boundary - indices[-1]) * step < skip:
        indices.append(boundary)
    return indices if step > 0 else indices[::-1]


def bridge_mask_gaps(capture, model, tracks, presence, cuts, fps, masks=None):
    """Use both confirmed endpoints to propagate a mask through short losses."""
    from clip2rig.motion.readings import runs
    from clip2rig.tracking.subject_presence import same_motion

    owned = {index: (section, box) for section, track in enumerate(tracks) for index, box in track.items()}
    shots = np.searchsorted(cuts, np.arange(len(presence)), side="right")
    missing = [state in ("lost_track", "unconfirmed") for state in presence]
    stride = max(1, round(fps / 20))
    budget = max(16, min(240, round(len(presence) * .045)))
    for begin, end in runs(missing, shots):
        if not (begin and end < len(presence) and 2 <= end - begin <= fps * 1.15
                and shots[begin - 1] == shots[begin] == shots[end] and begin - 1 in owned and end in owned):
            continue
        if presence[begin - 1] != "recovered" and presence[end] != "recovered":
            continue
        start = begin - 1
        indices = sorted({*range(start, end, stride), end})
        if len(indices) > budget:
            continue
        budget -= len(indices)
        first, last = owned[start][1], owned[end][1]
        from clip2rig.diagnostics import current
        diag = current()
        if diag is not None:
            diag.start_sam_run(indices)
        seen = {}
        try:
            found, _ = sam_video.propagate(model, sam_video.load_chunk(capture, indices), 0, box=first,
                                 end_prompt=(len(indices) - 1, last), masks=seen)
        finally:
            if diag is not None:
                diag.end_sam_run()
        boxes = [found.get(i) for i in range(len(indices))]
        if any(box is None for box in boxes) or overlap(first, boxes[0]) < .45 or overlap(last, boxes[-1]) < .45:
            continue
        # Reject a jump to another object or an unstable mask that merely
        # connects the two prompt frames.
        if not all(same_motion(left, right) for left, right in zip(boxes, boxes[1:])):
            continue
        if masks is not None:
            masks.update({indices[local]: found_mask for local, found_mask in seen.items()})
        bridge = dict(interpolate_boxes(dict(zip(indices, boxes)), stride))
        tracks[owned[start][0]].update({index: bridge[index] for index in range(begin, end)})
        from clip2rig.diagnostics import current
        diag = current()
        if diag is not None and owned[start][0] < len(diag.track_masks):
            diag.track_masks[owned[start][0]].update({i: {'source': 'bridge', 'sam': None}
                                                      for i in range(begin, end)})
        presence[begin:end] = ["recovered"] * (end - begin)


def track_direction(capture, reader, model, anchor, seed, start, end, step, size, reference, stride,
                    progress=lambda _done: None, skip=1, known=None, masks=None, first_mask=None):
    """Propagate from the anchor to the section edge in one direction.
    first_mask: the anchor frame's prompt, in place of the seed box.
    step is +1 (forward) or -1 (backward). capture is dedicated to writing
    chunk frames; reader keeps its own capture for detections. known holds
    the previous run's boxes to splice onto. Returns (boxes, spliced)."""
    known = known or {}
    boxes = {}
    from clip2rig.diagnostics import current
    diag = current()
    provenance = {}
    spliced = False
    position, prompt_box, prompt_mask = anchor, seed if first_mask is None else None, first_mask
    looks = deque([reference] if reference is not None else [], maxlen=RECENT_LOOKS)
    scales = deque([float(box_scale(seed)[0])], maxlen=RECENT_SCALES)

    def chunk(at):
        length = SPLICE_CHUNK if at in known else sam_video.CHUNK
        indices = chunk_indices(at, end - 1 if step > 0 else start, step, skip, length)
        return indices, 0 if step > 0 else len(indices) - 1

    # Decode the next chunk on a worker thread while the GPU propagates this
    # one. The next chunk starts on this chunk's edge frame unless the subject
    # is lost there, in which case the prefetch is discarded.
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = None
        while start <= position < end:
            indices, local_prompt = chunk(position)
            if pending is not None and pending[0] == indices:
                loaded = pending[1].result()
            else:
                if pending is not None:
                    pending[1].result()
                loaded = sam_video.load_chunk(capture, indices)
            pending = None
            frames = loaded[0]
            edge_local = len(indices) - 1 if step > 0 else 0
            edge = indices[edge_local]
            last_chunk = len(indices) == 1 or (edge + skip >= end if step > 0 else edge - skip < start)
            if not last_chunk:
                following = chunk(edge)[0]
                pending = (following, worker.submit(sam_video.load_chunk, capture, following))
            from clip2rig.diagnostics import current
            diag = current()
            if diag is not None:
                diag.start_sam_run(indices)
            seen = {}
            try:
                found_boxes, edge_mask = sam_video.propagate(model, loaded, local_prompt, prompt_box, prompt_mask,
                                                   reverse=step < 0, keep=edge_local, masks=seen)
            finally:
                if diag is not None:
                    diag.end_sam_run()
            for local, index in enumerate(indices):
                box = found_boxes.get(local)
                if box is not None:
                    boxes[index] = box
                    if masks is not None and local in seen:
                        masks[index] = seen[local]
                    if diag is not None:
                        sam = diag.sam_run.get(index)
                        provenance[index] = {'source': 'sam' if sam else 'unavailable', 'sam': sam}
                    scales.append(float(box_scale(box)[0]))
                    if local % sam_video.LOOK_EVERY == 0:
                        hist = appearance(frames[local], box)
                        if hist is not None:
                            looks.append(hist)
            progress(len(indices) * skip)
            ordered = indices if step > 0 else indices[::-1]
            departure = leaves_known(boxes, ordered, known) if known else None
            if departure is not None:
                # The new track reached frames the previous run tracked and does
                # not agree with it: after a fade or a blur it follows something
                # else. The previous run's anchors are all still present, so its
                # boxes win from here on.
                cut = ordered.index(departure)
                for index in ordered[cut:]:
                    boxes.pop(index, None)
                    provenance.pop(index, None)
                # Frames between the last agreeing one and the departure can be
                # off the stride grid: take everything the previous run had there.
                kept = ordered[cut - 1] if cut else departure - step
                rest = known_beyond(known, kept, start, end, step)
                boxes.update(rest)
                if diag is not None:
                    provenance.update({i: {'source': 'cache', 'sam': None, 'cache_hit': True} for i in rest})
                spliced = True
                break
            if last_chunk:
                break
            if known and joins_known(boxes, indices, known, step):
                rest = known_beyond(known, edge, start, end, step)
                boxes.update(rest)
                if diag is not None:
                    provenance.update({i: {'source': 'cache', 'sam': None, 'cache_hit': True} for i in rest})
                progress(abs((end - 1 if step > 0 else start) - edge))
                spliced = True
                break
            if edge_mask is not None:
                # Hand the mask over: the next chunk starts on this same frame.
                position, prompt_box, prompt_mask = edge, None, edge_mask
                continue
            pending[1].result()
            pending = None
            ahead = range(edge + step, end if step > 0 else start - 1, step * stride)
            found = find_again(reader, looks, float(np.median(scales)), ahead)
            if found is None:
                break
            position, prompt_box, prompt_mask = found[0], found[1], None
    if known:
        # An added anchor only adds boxes. Wherever the new track has a hole
        # the previous run covered (its track ended early, or it lost the
        # subject and found it again further on), keep the previous boxes.
        # Without this, an anchor placed after a fade to black dropped 2300
        # frames, and one whose re-find jumped a fade dropped 980.
        lo, hi = (anchor, end) if step > 0 else (start, anchor + 1)
        holes = fill_from_known(boxes, known, lo, hi, skip)
        if holes:
            boxes.update(holes)
            if diag is not None:
                provenance.update({i: {'source': 'cache', 'sam': None, 'cache_hit': True} for i in holes})
            spliced = True
    if diag is not None:
        diag.direction_masks = provenance
    return boxes, spliced


# A seek costs about as much as decoding this many frames (0.1 s against 3 ms a
# frame at 1080p), so shorter gaps are walked.
WALK_FRAMES = 30


def frames_at(capture, indexes):
    """(index, frame or None) for increasing frame numbers, the same bytes a seek
    to each would give."""
    position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    for index in indexes:
        if not 0 <= index - position <= WALK_FRAMES:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            position = index
        while position < index and capture.grab():
            position += 1
        ok, frame = capture.read() if position == index else (False, None)
        # After a failed read the place is unknown, so the next one seeks.
        position = index + 1 if ok else -1 - WALK_FRAMES
        yield index, frame if ok else None


def build_gallery(capture, tracks):
    """Appearance samples of the subject spread over every tracked shot."""
    items = sorted((index, box) for boxes in tracks for index, box in boxes.items())
    if not items:
        return []
    picks = items[::max(1, len(items) // GALLERY_SIZE)][:GALLERY_SIZE]
    gallery = []
    frames = frames_at(capture, [index for index, _ in picks])
    for (_, box), (_, frame) in zip(picks, frames):
        hist = appearance(frame, np.asarray(box)) if frame is not None else None
        if hist is not None:
            gallery.append(hist)
    return gallery


def overlap(first, second):
    x1, y1 = np.maximum(first[:2], second[:2])
    x2, y2 = np.minimum(first[2:], second[2:])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    union = np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2]) - inter
    return inter / union if union > 0 else 0.


def find_subject(reader, gallery, start, end, step, held=None, refused=None):
    """First frame of a shot where the subject is unambiguously recognised on
    two consecutive samples. Returns (frame, box, distance) or None.

    held is {frame: [box]} of the bodies other members of the video hold: none
    of them is taken, but each stays a rival the subject must be clearly nearer
    than. refused collects the frames where one of them was in view."""
    previous = None
    for index in range(start, end, step):
        boxes, scores = reader.scored(index)
        strong = scores >= STRONG_SCORE
        boxes, scores = boxes[strong], scores[strong]
        if not len(boxes) or len(boxes) > AUTO_MAX_PEOPLE:
            previous = None
            continue
        hists = reader.describe(index, boxes)
        taken = (held or {}).get(index, ())
        free = [j for j, box in enumerate(boxes)
                if not any(overlap(box, other) >= SAME_BOX for other in taken)]
        if len(free) < len(boxes) and refused is not None:
            refused.append(index)
        if not free:
            previous = None
            continue
        distance = np.array([min(appearance_distance(hist, gallery)) if hist is not None else 1. for hist in hists])
        best = min(free, key=lambda j: distance[j])
        clear = (distance[best] <= AUTO_MATCH and scores[best] >= SEED_SCORE
                 and np.all(np.delete(distance, best) - distance[best] >= AUTO_MARGIN))
        if not clear:
            previous = None
            continue
        if previous is not None and overlap(previous[1], boxes[best]) > .3:
            return previous
        previous = (index, boxes[best], float(distance[best]))
    return None


def unmarked_shots(cuts, marks, fps):
    anchors = sorted(marks)
    shots = []
    for start, end in zip(cuts, cuts[1:]):
        if end - start >= fps * AUTO_MIN_SHOT_SECONDS and not any(start <= frame < end for frame in anchors):
            shots.append((start, end))
    return shots


def shots_to_search(cuts, marks, fps, search_unmarked, closed):
    """The shots the subject is looked for by appearance: those without an anchor,
    less those that are mostly in a closed span (somebody answered about them)."""
    if not search_unmarked:
        return []
    return [(start, end) for start, end in unmarked_shots(cuts, marks, fps)
            if 2 * sum(max(0, min(end, b) - max(start, a)) for a, b in closed or ()) <= end - start]


def diagnostic_interpolation(track, boxes, provenance):
    """Keep cached endpoint provenance even when the selected box is interpolated."""
    from bisect import bisect_left
    keys = sorted(boxes)
    result = {}
    for index in track:
        if index in provenance:
            result[index] = provenance[index]
        elif index in boxes:
            result[index] = {'source': 'unavailable', 'sam': None}
        else:
            right = bisect_left(keys, index)
            neighbours = keys[max(0, right - 1):right + 1]
            result[index] = {'source': 'interpolated', 'sam': None,
                             'cache_hit': any(provenance.get(i, {}).get('cache_hit', False) for i in neighbours)}
    return result


@sam_video.told_no_longer
def sam_sections(capture, reader, marks, plan, size, model_dir, fps, report, seed_near, cuts=None, cache=None,
                 search_unmarked=True, opponent_marks=None, opponent_masks=None, opponent_boxes=None, paired_shots=None,
                 masks=None, held=None, refused=None, closed=None):
    """Boxes per section from SAM 2. seed_near(reader, anchor, point, start, end, reach)
    finds the detector box under the user's click."""
    model = sam_video.predictor(model_dir)
    stride = max(1, round(fps / 10))
    skip = max(1, round(fps / TARGET_RATE))
    tracks = []
    from clip2rig.diagnostics import current
    diag = current()
    track_masks = []
    total = max(1, sum(end - start for _, start, end in plan))
    done, seen, at = 0, 0, 0

    def tell():
        reached = min(done + seen, total)
        report("follow", min(.99, reached / total), f"Mark {at + 1}/{len(plan)} (SAM 2.1 on the GPU), {reached}/{total} frames")

    def one_frame():
        nonlocal seen
        seen += skip        # SAM sees every skip-th frame
        tell()

    def advance(frames, section):
        nonlocal done, seen, at
        done, seen, at = done + frames, 0, section
        tell()

    experimental = os.environ.get("CLIP2RIG_TRACKER") == "dam4sam"
    settings = [sam_video.MODEL_FILE, sam_video.IMAGE_SIZE, TARGET_RATE, sam_video.CHUNK, "include-shot-ends"]
    reviewed_boxes = getattr(reader, "reviewed_boxes", {})
    known = cache.last_track(marks) if cache and not opponent_marks else {}
    resolved_rivals = {}
    advance(0, 0)
    def mark():
        told = seen

        def back():
            nonlocal seen
            seen = told
        return back

    sam_video._watching.seen, sam_video._watching.mark = one_frame, mark
    for section, (anchor, start, end) in enumerate(plan):
        at = section
        shot = bisect_right(cuts, anchor) - 1 if cuts else None
        rivals = [i for i in (opponent_marks or {}) if cuts and cuts[shot] <= i < cuts[shot + 1]]
        rival_anchor, rival_seed = None, None
        from clip2rig.tracking.subject_tracking import select_box
        for candidate in sorted(rivals, key=lambda i: (abs(i - anchor), i)):
            if candidate not in resolved_rivals:
                box = (np.asarray(opponent_boxes[candidate], dtype=float)
                       if opponent_boxes and candidate in opponent_boxes
                       else select_box(reader.boxes(candidate), opponent_marks[candidate]))
                resolved_rivals[candidate] = box
                if box is None:
                    logging.warning('No opponent found at the mark on frame %d; skipping the mark.', candidate + 1)
                    if diag is not None:
                        diag.rows[candidate].setdefault('warnings', []).append({
                            'code': 'opponent_anchor_not_found', 'frame': candidate,
                            'point': list(opponent_marks[candidate])})
            if rival_anchor is None and resolved_rivals[candidate] is not None:
                rival_anchor, rival_seed = candidate, resolved_rivals[candidate]
        pair = rival_anchor is not None
        # a clicked anchor's seed is checked against the click; a drawn box is taken as it is
        anchor_settings = [*settings, reviewed_boxes[anchor] if anchor in reviewed_boxes else "click-checked"]
        key = cache.section_key(anchor, marks[anchor], 0, 0, anchor_settings) if cache and not experimental and not opponent_marks else None
        with_masks = {} if masks is None else {"masks": masks}
        cached = [cache.direction(key, start, end, step, **with_masks) for step in (1, -1)] if cache and not experimental and not opponent_marks else [None, None]
        if all(part is not None for part in cached):
            boxes = {**cached[1], **cached[0]}
            tracks.append(dict(interpolate_boxes(boxes, skip)) if boxes else {})
            if diag is not None:
                track_masks.append({i: {'source': 'cache' if i in boxes else 'interpolated',
                                        'sam': None, 'cache_hit': True} for i in tracks[-1]})
            advance(end - start, section)
            continue
        anchor, seed = seed_near(reader, anchor, marks[anchor], start, end, round(fps * .1))
        if seed is None:
            raise ValueError(f"No person found around the mark at frame {plan[section][0] + 1} (tool: {plan[section][0]}). Choose a clearer frame and click on the character's body.")
        if pair:
            from clip2rig.tracking.opponent_tracking import track_pair_direction
            # Resolve the clicked opponent on its own frame, then carry it to
            # the subject prompt frame if the two clicks were made at different times.
            if rival_anchor != anchor:
                direction = 1 if anchor > rival_anchor else -1
                rival_look = reader.describe(rival_anchor, rival_seed[None])[0]
                rival_path, _ = track_direction(capture, reader, model, rival_anchor, rival_seed,
                                                 min(anchor, rival_anchor), max(anchor, rival_anchor) + 1,
                                                 direction, size, rival_look, stride, skip=1)
                rival_seed = rival_path.get(anchor)
                if rival_seed is None:
                    raise ValueError("Could not follow the opponent to the person mark; place two marks closer together.")
            if paired_shots is not None:
                paired_shots.add(shot)
            reference = reader.describe(anchor, seed[None])[0]
            boxes, provenance = {}, {}
            for step in (1, -1):
                part = track_pair_direction(capture, reader, model, anchor, seed, rival_seed, start, end, step,
                                            reference, stride, skip, lambda frames: advance(frames, section),
                                            opponent_masks, **({} if masks is None else {"subject_masks": masks}))
                boxes.update(part)
                if diag is not None:
                    provenance.update(diag.direction_masks)
            tracks.append(dict(interpolate_boxes(boxes, skip)) if boxes else {})
            if diag is not None:
                track_masks.append(diagnostic_interpolation(tracks[-1], boxes, provenance))
            continue
        if experimental:
            instances = []
            try:
                from clip2rig.tracking.dam4sam_backend import Dam4SamTracker
                for _ in range(2):
                    instances.append(Dam4SamTracker(Path(model_dir) / sam_video.MODEL_FILE, sam_video.MODEL_CONFIG, "cuda"))
            except Exception:
                for instance in instances:
                    instance.close()
                logging.warning("DAM4SAM unavailable; falling back to SAM 2.1", exc_info=True)
            else:
                try:
                    forward = sam_video.dam4sam_direction(capture, instances[0], anchor, seed, start, end, 1,
                                                lambda frames: advance(frames, section))
                    backward = sam_video.dam4sam_direction(capture, instances[1], anchor, seed, start, end, -1,
                                                 lambda frames: advance(frames, section))
                finally:
                    for instance in instances:
                        instance.close()
                tracks.append(sam_video.merge_dam4sam_directions(forward, backward))
                if diag is not None:
                    track_masks.append({})
                continue
        first_mask, splice, clicked = None, known, None
        # only on the frame the person clicked: a neighbour's pixels there may be anyone's
        if anchor == plan[section][0] and anchor not in reviewed_boxes:
            try:
                clicked = sam_click.click_seed(model, sam_video.load_chunk(capture, [anchor]), seed, marks[anchor],
                                     held.masks_at(anchor) if hasattr(held, "masks_at") else [],
                                     lambda image, point: sam_click.click_proposals(model_dir, image, point))
            except sam_click.SharedBody as error:
                error.frame = anchor
                raise
        if clicked:
            seed, first_mask = clicked
            splice = {}      # the previous run may have followed the other person
        reference = (reader.look(anchor, seed) if anchor in reviewed_boxes else reader.describe(anchor, seed[None])[0])
        boxes = {}
        provenance = {}
        for number, step in enumerate((1, -1)):
            part = cached[number]
            if part is None:
                part, spliced = track_direction(capture, reader, model, anchor, seed, start, end, step, size,
                                                reference, stride, lambda frames: advance(frames, section),
                                                skip, splice, masks,
                                                **({} if first_mask is None else {"first_mask": first_mask}))
                # A spliced track depends on the previous run, not only on
                # this anchor, so it is not stored under the anchor's key.
                if cache and not experimental and not opponent_marks and not spliced:
                    cache.save_direction(key, start, end, step, part, **with_masks)
                if diag is not None:
                    provenance.update({i: diag.direction_masks.get(i, {'source': 'unavailable', 'sam': None}) for i in part})
            elif diag is not None:
                provenance.update({i: {'source': 'cache', 'sam': None, 'cache_hit': True} for i in part})
            boxes.update(part)
        tracks.append(dict(interpolate_boxes(boxes, skip)) if boxes else {})
        if diag is not None:
            track_masks.append(diagnostic_interpolation(tracks[-1], boxes, provenance))

    # Find the subject again in shots without a user anchor. The appearance
    # gallery grows with every shot where the subject is found, and the shots
    # still missing are searched again: lighting changes from shot to shot, and
    # a gallery built only from the first anchor's shot (a rooftop at dusk)
    # matched 2 of 19 later night shots of one film.
    # With search_unmarked off the caller has anchored every shot the subject is
    # in (one run per person of a fight), so other shots stay empty: re-finding
    # by appearance took a fighter for another one in the same grey T-shirt.
    sam_video._watching.seen = None       # the count of the marks is full: what follows has its own words
    automatic = []
    pending = shots_to_search(cuts or [], marks, fps, search_unmarked, closed)
    sample = max(1, round(fps * AUTO_SAMPLE_SECONDS))
    for _round in range(GALLERY_ROUNDS):
        gallery = build_gallery(capture, tracks) if pending else []
        if not gallery:
            break
        missing = []
        for number, (start, end) in enumerate(pending):
            report("follow", .99, f"Finding the character again in unmarked shot {number + 1}/{len(pending)}")
            left_out = []
            found = find_subject(reader, gallery, start, end, sample, held, left_out)
            if refused is not None and left_out and found is None:
                refused.add((start, end))
            elif refused is not None:
                refused.discard((start, end))
            if found is None:
                missing.append((start, end))
                continue
            anchor, seed, distance = found
            reference = reader.describe(anchor, seed[None])[0]
            boxes = {}
            provenance = {}
            for step in (1, -1):
                # A previous run may have followed another member here, before
                # it was known who holds which body: nothing to splice onto.
                part = track_direction(capture, reader, model, anchor, seed, start, end, step, size,
                                       reference, stride, skip=skip, known=None if held else known, masks=masks)[0]
                boxes.update(part)
                if diag is not None:
                    provenance.update({i: diag.direction_masks.get(i, {'source': 'unavailable', 'sam': None}) for i in part})
            if not boxes:
                missing.append((start, end))
                continue
            tracks.append(dict(interpolate_boxes(boxes, skip)))
            if diag is not None:
                track_masks.append(diagnostic_interpolation(tracks[-1], boxes, provenance))
            plan.append((anchor, start, end))
            centre = (seed[:2] + seed[2:]) / 2
            automatic.append({"frame": int(anchor), "points": [[float(centre[0]), float(centre[1])]],
                              "auto": True, "match": round(distance, 3)})
        if len(missing) == len(pending):
            break
        pending = missing
    order = sorted(range(len(tracks)), key=lambda k: plan[k][1])
    if cache and not experimental and not opponent_marks:
        cache.save_track(marks, {index: box for boxes in tracks for index, box in boxes.items()})
    if diag is not None:
        diag.track_masks = [track_masks[k] for k in order]
    return [tracks[k] for k in order], automatic

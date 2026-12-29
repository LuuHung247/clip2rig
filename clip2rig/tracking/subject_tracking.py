"""Run top-down 2D pose only on a subject selected by a video-frame marker."""

from bisect import bisect_right

import os

import cv2
import numpy as np

from clip2rig import card
from clip2rig import picture, stop, transitions
from clip2rig.tracking.mask_pose import MaskStore, choose, seen_only, usual_areas
from clip2rig.tracking import detectors, pose_reading, main_choice


def select_box(boxes, point):
    x, y = point
    enclosing = [box for box in boxes if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
    if not enclosing:
        return None
    return min(enclosing, key=lambda box: np.linalg.norm(
        ((box[:2] + box[2:]) / 2 - point) / np.maximum(box[2:] - box[:2], 1)
    ))


# Association limits. Distances are in units of the previous box's size
# (square root of its area), so a subject flipping from upright to sideways
# keeps its identity. Uncertainty grows while detections are missing.
BASE_REACH, REACH_PER_SECOND = .9, 2.
MAX_SCALE_CHANGE = 2.
AMBIGUITY_MARGIN = .12
# Appearance: Bhattacharyya distance between hue-saturation histograms.
MAX_APPEARANCE = .6
APPEARANCE_WEIGHT = 1.
REFERENCE_UPDATE = .1
# Re-identification after a loss is stricter on appearance than tracking.
REACQUIRE_APPEARANCE = .45
REACQUIRE_SCALE = 2.5
# How far from the clicked frame a seed box may be taken.
ANCHOR_SEARCH_SECONDS = .1
# Zoomed re-detection around the prediction when nothing was found there.
ZOOM_CONTEXT = 3.
ZOOM_MIN_SIZE = 96
KEPT_FRAMES = 24
KEPT_WIDTH = 1280


def box_scale(boxes):
    sizes = np.maximum(np.atleast_2d(boxes)[:, 2:] - np.atleast_2d(boxes)[:, :2], 1)
    return np.sqrt(sizes[:, 0] * sizes[:, 1])


def appearance(frame, box):
    """Hue-saturation histogram of the inner part of a box, a cheap identity
    cue that separates a costume from pedestrians or a billboard figure."""
    x1, y1, x2, y2 = box.astype(int)
    pad_x, pad_y = (x2 - x1) // 6, (y2 - y1) // 6
    crop = frame[max(0, y1 + pad_y):max(0, y2 - pad_y), max(0, x1 + pad_x):max(0, x2 - pad_x)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)


def appearance_distance(reference, candidates):
    if reference is None:
        return np.zeros(len(candidates))
    return np.array([1. if hist is None else cv2.compareHist(reference, hist, cv2.HISTCMP_BHATTACHARYYA)
                     for hist in candidates])


def next_box(boxes, previous, predicted, elapsed=.1, looks=None, scores=None):
    """Pick the detection that continues the track, or None when no box is
    close enough or two candidates are equally plausible."""
    if not len(boxes):
        return None
    scale = box_scale(previous)[0]
    midpoint = (boxes[:, :2] + boxes[:, 2:]) / 2
    distance = np.linalg.norm(midpoint - predicted, axis=1) / max(scale, 18)
    change = box_scale(boxes) / scale
    change = np.maximum(change, 1 / change)
    looks = np.zeros(len(boxes)) if looks is None else np.asarray(looks)
    strong = np.ones(len(boxes), bool) if scores is None else np.asarray(scores) >= detectors.STRONG_SCORE
    allowed = strong & (distance <= BASE_REACH + REACH_PER_SECOND * elapsed) & (change <= MAX_SCALE_CHANGE)
    allowed &= looks <= MAX_APPEARANCE
    if not allowed.any():
        return None
    cost = distance + .3 * np.log(change) + APPEARANCE_WEIGHT * looks
    order = [i for i in np.argsort(cost) if allowed[i]]
    if len(order) > 1 and cost[order[1]] - cost[order[0]] < AMBIGUITY_MARGIN:
        return None
    return boxes[order[0]]


def reacquire(boxes, previous, looks, scores=None):
    """After a loss, accept a detection only when exactly one confident box
    looks like the subject and has a plausible size. Position is not used: the
    subject may have crossed the frame while the detector missed it."""
    if looks is None or not len(boxes):
        return None
    change = box_scale(boxes) / box_scale(previous)[0]
    change = np.maximum(change, 1 / change)
    strong = np.ones(len(boxes), bool) if scores is None else np.asarray(scores) >= detectors.STRONG_SCORE
    matches = np.flatnonzero(strong & (np.asarray(looks) <= REACQUIRE_APPEARANCE) & (change <= REACQUIRE_SCALE))
    return boxes[matches[0]] if len(matches) == 1 else None


def follow(detect, seed_index, seed_box, candidates, max_gap, rate=30., describe=None, zoom=None):
    """Follow the seed through sampled frames. detect(index) returns boxes;
    describe(index, boxes) returns their appearance histograms. Without
    appearance the track ends at the first loss longer than max_gap; with it,
    the track can resume when the subject is unambiguously found again."""
    track = {seed_index: seed_box}
    last_index, last_box = seed_index, seed_box
    velocity = np.zeros(2)
    reference = describe(seed_index, seed_box[None])[0] if describe else None
    for index in candidates:
        gap = index - last_index
        lost = abs(gap) > max_gap
        if lost and reference is None:
            break
        found = detect(index)
        boxes, scores = found if isinstance(found, tuple) else (found, None)
        looks = appearance_distance(reference, describe(index, boxes)) if describe and len(boxes) else None
        center = (last_box[:2] + last_box[2:]) / 2
        if lost:
            box = reacquire(boxes, last_box, looks, scores)
            velocity = np.zeros(2)
        else:
            predicted = center + velocity * gap
            box = next_box(boxes, last_box, predicted, abs(gap) / rate, looks, scores)
            if box is None and zoom is not None:
                # Look again, magnified, where the subject should be.
                found = zoom(index, last_box + np.tile(predicted - center, 2))
                if found is not None and len(found[0]):
                    boxes, scores = found
                    looks = appearance_distance(reference, describe(index, boxes)) if describe else None
                    box = next_box(boxes, last_box, predicted, abs(gap) / rate, looks, scores)
        if box is None:
            continue
        if not lost:
            velocity = .4 * velocity + .6 * ((box[:2] + box[2:]) / 2 - center) / gap
        confident = scores is None or scores[np.flatnonzero(np.all(boxes == box, axis=1))[0]] >= detectors.STRONG_SCORE
        if describe and reference is not None and confident:
            latest = describe(index, box[None])[0]
            if latest is not None:
                reference = cv2.addWeighted(reference, 1 - REFERENCE_UPDATE, latest, REFERENCE_UPDATE, 0)
        track[index] = box
        last_index, last_box = index, box
    return track


def interpolate_boxes(track, limit):
    keys = sorted(track)
    yield keys[0], track[keys[0]]
    for left, right in zip(keys, keys[1:]):
        if right - left <= limit:
            for index in range(left + 1, right):
                weight = (index - left) / (right - left)
                yield index, track[left] * (1 - weight) + track[right] * weight
        yield right, track[right]


class SampleReader:
    """Detections and appearance for sampled frames without a seek per sample.

    Seeking an H.264 stream decodes from the previous keyframe, about 14 times
    the cost of the next frame. Forward requests decode straight on. A backward
    request seeks once to the start of a block and detects every sample in it,
    so the following backward requests are served from the cache.
    """

    def __init__(self, capture, detector, block, area=None):
        self.capture, self.detector, self.block, self.area = capture, detector, block, area
        self.reviewed_boxes = {}
        self.position = None
        self.cache = {}
        self.frames = {}
        self.last = None
        self.seeks = 0
        self.zooms = 0
        self.current = None

    def image(self, index):
        """The full frame at index without detecting on it: the frame just
        detected, or decoded forward from the reader's position when that is
        close, so a nearby frame costs a few grabs instead of a seek."""
        if self.current is not None and self.current[0] == index:
            return self.current[1]
        if not (self.position is not None and self.position <= index <= self.position + self.block):
            self._seek(index)
        while self.position < index:
            if not self.capture.grab():
                raise ValueError("Could not read all the video frames.")
            self.position += 1
        ok, frame = self.capture.read()
        if not ok:
            raise ValueError("Could not read all the video frames.")
        self.position += 1
        self.current = index, frame
        return frame

    def _seek(self, index):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        self.position = index
        self.seeks += 1

    def _decode_to(self, target, wanted):
        while self.position <= target:
            index = self.position
            if index == target or (index in wanted and index not in self.cache):
                ok, frame = self.capture.read()
                if ok:
                    self.current = index, frame
                    boxes, scores = detectors.scored_boxes(self.detector, frame, area=self.area)
                    self.cache[index] = (boxes, scores, [appearance(frame, box) for box in boxes])
                    self._keep(index, frame)
            else:
                ok = self.capture.grab()
            if not ok:
                raise ValueError("Could not read all the video frames.")
            self.position += 1

    def detections(self, index, samples=()):
        if index not in self.cache:
            backward = self.last is not None and index < self.last
            ahead = self.position is not None and self.position <= index <= self.position + self.block
            if backward:
                begin = max(0, index - self.block + 1)
                if not (self.position is not None and 0 <= begin - self.position <= self.block):
                    self._seek(begin)
                self._decode_to(index, {i for i in samples if begin <= i <= index})
            else:
                if not ahead:
                    self._seek(index)
                self._decode_to(index, ())
        self.last = index
        return self.cache[index]

    def _keep(self, index, frame):
        factor = min(1., KEPT_WIDTH / frame.shape[1])
        small = frame if factor == 1 else cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        self.frames[index] = (small, factor)
        while len(self.frames) > KEPT_FRAMES:
            self.frames.pop(next(iter(self.frames)))

    def zoom(self, index, box):
        """Detect again in a magnified crop around box; the new boxes join the
        frame's detections so describe() can compare their appearance."""
        kept = self.frames.get(index)
        if kept is None or index not in self.cache:
            return None
        frame, factor = kept
        scaled = np.asarray(box, float) * factor
        centre = (scaled[:2] + scaled[2:]) / 2
        half = max(float(np.max(scaled[2:] - scaled[:2])) * ZOOM_CONTEXT, ZOOM_MIN_SIZE * factor) / 2
        height, width = frame.shape[:2]
        x1, y1 = (int(max(0, v)) for v in centre - half)
        x2, y2 = int(min(width, centre[0] + half)), int(min(height, centre[1] + half))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        crop = frame[y1:y2, x1:x2]
        # A zoom that reaches into a bar holds less picture, not another one.
        shifted = None if self.area is None else np.array(self.area, float) * factor
        if shifted is not None:
            x1, y1 = max(x1, int(shifted[0])), max(y1, int(shifted[1]))
            x2, y2 = min(x2, int(shifted[2])), min(y2, int(shifted[3]))
            if x2 - x1 < 16 or y2 - y1 < 16:
                return None
            crop = frame[y1:y2, x1:x2]
        found, scores = detectors.scored_boxes(self.detector, crop)
        self.zooms += 1
        if not len(found):
            return found, scores
        hists = [appearance(crop, item) for item in found]
        boxes = (found + [x1, y1, x1, y1]) / factor
        cached, cached_scores, cached_hists = self.cache[index]
        self.cache[index] = (np.vstack([cached, boxes]), np.concatenate([cached_scores, scores]), cached_hists + hists)
        return boxes, scores

    def boxes(self, index, samples=()):
        """Confident boxes only, for seeding a track."""
        boxes, scores, _ = self.detections(index, samples)
        return boxes[scores >= detectors.STRONG_SCORE]

    def scored(self, index, samples=()):
        stop.check()
        boxes, scores, _ = self.detections(index, samples)
        return boxes, scores

    def describe(self, index, boxes):
        cached, _, hists = self.detections(index)
        result = []
        for box in boxes:
            match = np.flatnonzero(np.all(np.isclose(cached, box), axis=1)) if len(cached) else []
            result.append(hists[match[0]] if len(match) else None)
        return result

    def look(self, index, box):
        kept = self.frames.get(index)
        if kept is not None:
            frame, factor = kept
            return appearance(frame, np.asarray(box) * factor)
        self.position = self.last = None
        return appearance(detectors.read_frame(self.capture, index), np.asarray(box))

    def turned(self, index, turns):
        kept = self.frames.get(index)
        if kept is None:
            self.position = self.last = None
            kept = detectors.read_frame(self.capture, index), 1.
        frame, factor = kept
        seen, offset = picture.inside(self.area, frame, factor)
        height, width = seen.shape[:2]
        boxes, scores = detectors.scored_boxes(self.detector, np.ascontiguousarray(np.rot90(seen, turns)))
        x1, y1, x2, y2 = boxes.T
        if turns == 2:
            boxes = np.column_stack((width - x2, height - y2, width - x1, height - y1))
        else:
            boxes = np.column_stack((y1, height - x2, y2, height - x1))
        boxes = boxes + offset
        return boxes / factor, scores, [appearance(frame, box) for box in boxes]


def plan_sections(anchors, cuts):
    """Each anchor owns its shot, split at midpoints when a shot has several."""
    shot_ids = [bisect_right(cuts, frame) - 1 for frame in anchors]
    plan = []
    for section, (anchor, shot) in enumerate(zip(anchors, shot_ids)):
        start, end = cuts[shot:shot + 2]
        if section and shot_ids[section - 1] == shot:
            start = (anchors[section - 1] + anchor) // 2 + 1
        if section + 1 < len(anchors) and shot_ids[section + 1] == shot:
            end = (anchor + anchors[section + 1]) // 2 + 1
        plan.append((anchor, start, end))
    return plan


def seed_near(reader, anchor, point, start, end, reach):
    """The detector sometimes misses a fast or upside-down subject on exactly
    the clicked frame. Look at the nearest frames for a box under the click."""
    reviewed = getattr(reader, "reviewed_boxes", {}).get(anchor)
    if reviewed is not None:
        return anchor, np.asarray(reviewed, dtype=float)
    for offset in sorted(range(-reach, reach + 1), key=abs):
        index = anchor + offset
        if start <= index < end:
            seed = select_box(reader.boxes(index), point)
            if seed is not None:
                return index, seed
    return anchor, None


def follow_sections(reader, marks, plan, stride, max_gap, fill_gap, fps, report):
    tracks = []
    for section, (anchor, start, end) in enumerate(plan):
        samples = sorted(set(range(start, end, stride)) | {end - 1})
        wanted = set(samples)
        anchor, seed = seed_near(reader, anchor, marks[anchor], start, end, round(fps * ANCHOR_SEARCH_SECONDS))
        if seed is None:
            raise ValueError(f"No person found around the mark at frame {plan[section][0] + 1} (tool: {plan[section][0]}). Choose a clearer frame and click on the character's body.")

        visited = 0

        def detect(index, section=section, total=len(samples)):
            nonlocal visited
            visited += 1
            if visited % 10 == 0:
                # Tracks usually stop before the section ends, so this is an
                # upper bound that keeps the bar moving within an anchor.
                report("follow", (section + min(1., visited / total)) / len(plan), f"Mark {section + 1}/{len(plan)}")
            return reader.scored(index, wanted)

        backward = follow(detect, anchor, seed, (i for i in reversed(samples) if i < anchor), max_gap, fps,
                          reader.describe, reader.zoom)
        forward = follow(detect, anchor, seed, (i for i in samples if i > anchor), max_gap, fps,
                         reader.describe, reader.zoom)
        tracks.append(dict(interpolate_boxes(backward | forward, fill_gap)))
        report("follow", (section + 1) / len(plan), f"Mark {section + 1}/{len(plan)}")
    return tracks


# Subject boxes change with every limb that enters the mask or detection, so
# the crop given to the pose model shakes and the joints shake with it. A
# zero-phase low-pass on box centre and log size keeps the crop steady.
BOX_CUTOFF = 4.


def smooth_boxes(boxes, rate):
    from clip2rig.motion.motion_filter import lowpass

    keys = sorted(boxes)
    result = {}
    run = []
    for key in keys + [None]:
        if run and (key is None or key != run[-1] + 1):
            values = np.array([boxes[k] for k in run], dtype=float)
            if len(run) >= 3:
                centre = lowpass((values[:, :2] + values[:, 2:]) / 2, rate, BOX_CUTOFF)
                half = np.exp(lowpass(np.log(np.maximum(values[:, 2:] - values[:, :2], 1.)), rate, BOX_CUTOFF)) / 2
                values = np.hstack([centre - half, centre + half])
            result.update(zip(run, values))
            run = []
        if key is not None:
            run.append(key)
    return result


def use_sam():
    """SAM 2 masks when a GPU is present, unless CLIP2RIG_TRACKER=detect."""
    import os

    if os.environ.get("CLIP2RIG_TRACKER", "auto") == "detect":
        return False
    from clip2rig.tracking.sam_video import gpu_available

    return gpu_available()


def tracker_name():
    return "SAM 2.1" if use_sam() else "YOLOX-m"


# A clicked mask under this share of the other people's height is a fragment to point out.
# It misses larger parts: a whole hat of about .4 of their height passes.
PART = .25


def clicked_parts(reader, masks, marks, reviewed):
    """The clicked anchor frames where SAM 2 has only a part of somebody. The
    other people on the frame say how tall a person is there."""
    found = []
    for frame, point in sorted(marks.items()):
        mask = masks.get(frame)
        if frame in reviewed or mask is None:
            continue
        boxes, scores = reader.scored(frame)
        heights = [box[3] - box[1] for box, score in zip(boxes, scores) if score >= detectors.STRONG_SCORE
                   and not (box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])]
        if heights and mask.box[3] - mask.box[1] < PART * np.median(heights):
            found.append(frame)
    return found


def track_subject(video, info, marks, model_dir, report, reviewed_boxes=None, search_unmarked=True, opponent_marks=None, opponent_boxes=None, others=None,
                  held=None, closed=None):
    """report(stage, ratio, detail) receives progress for cuts, follow and pose."""
    count, fps = info["frameCount"], info["fps"]
    capture = cv2.VideoCapture(str(video))
    stride = max(1, round(fps / 10))
    # Associate across up to half a second of missed detections, but only fill
    # boxes by interpolation over short gaps so poses are read where the subject is.
    max_gap = max(stride, round(fps * .5))
    fill_gap = max(stride, round(fps * .23))
    from clip2rig.job_cache import JobCache

    cache = JobCache(video, opponent_marks) if opponent_marks else JobCache(video)
    try:
        cuts = transitions.shot_starts(video, info, lambda ratio: report("cuts", ratio))
        cache.save_cuts(cuts)       # what this job went by, for whoever reads it before the result is written
        report("cuts", 1., f"{len(cuts) - 2} cuts")
        # After the cut finder: its wait for room must not stand behind sessions of our own.
        card.wait("follow")
        detector, pose = card.again("follow", lambda: detectors.models(model_dir))
        reader = SampleReader(capture, detector, block=max(stride, round(fps * 2)), area=picture.area(video))
        reader.reviewed_boxes = reviewed_boxes or {}
        report("follow", 0.)
        chosen = []
        if not marks and closed:
            # a declared member somebody answered about: nobody else is rigged in their name
            raise main_choice.NobodyLeft("This character is not pointed out in any shot and has no mark.")
        if not marks:
            # No anchor from the user: start from the clearest view of the main character.
            report("follow", 0., "Picking the main character")
            size = (info["width"], info["height"])
            def moving(index, boxes):
                shot = bisect_right(cuts, index)
                distance = max(2, round(fps * .10))
                neighbour = index + distance if index + distance < cuts[shot] else index - distance
                if not cuts[shot - 1] <= neighbour < cuts[shot]:
                    return [None] * len(boxes)
                # The reader has just decoded index; the neighbour is a few
                # frames on, so both come without seeking.
                images, scale = main_choice.motion_images(reader.image, index, neighbour, size)
                return [main_choice.independent_motion(images, box * scale) for box in boxes]

            frame, box = main_choice.main_subject(cache, reader, count, fps, size, moving, held)
            centre = (box[:2] + box[2:]) / 2
            marks = {frame: [float(centre[0]), float(centre[1])]}
            chosen = [{"frame": int(frame), "points": [marks[frame]], "auto": True, "main": True}]
            report("follow", 0., f"Picked the main character at frame {frame + 1} (tool: {frame})")
        plan = plan_sections(sorted(marks), cuts)
        sam = use_sam()
        mask_store = MaskStore() if opponent_marks else cache.masks()
        opponent_masks = {}
        paired_shots = set()
        if opponent_marks and (not sam or os.environ.get("CLIP2RIG_TRACKER") == "dam4sam"):
            raise ValueError("Opponent marks need the SAM 2.1 tracker on the GPU.")
        if sam:
            from clip2rig.tracking.sam_tracking import bridge_mask_gaps, sam_sections
            from clip2rig.tracking.sam_video import predictor

            frames = cv2.VideoCapture(str(video))
            refused = set()     # shots whose only look-alike is another member
            try:
                tracks, automatic = sam_sections(frames, reader, marks, plan, (info["width"], info["height"]),
                                                 model_dir, fps, report, seed_near, cuts, cache,
                                                 search_unmarked or not marks, opponent_marks, opponent_masks, opponent_boxes,
                                                 paired_shots, mask_store.masks, held, refused, closed)
            finally:
                frames.release()
            detail = f"SAM 2.1 on the GPU, {len(automatic)} marks placed automatically, {cache.hits['tracks']} stretches reused"
            if refused:
                detail += (f". In {len(refused)} shots the character was not recognised because the closest person is another character, "
                           f"place a mark (frame {', '.join(f'{start + 1} (tool: {start})' for start, _ in sorted(refused))})")
            if parts := [] if chosen else clicked_parts(reader, mask_store.masks, marks, reader.reviewed_boxes):
                detail += (f". The mark at frame {', '.join(f'{frame + 1} (tool: {frame})' for frame in parts)} only got "
                           "part of the person: draw a box around them on this frame")
        else:
            tracks = follow_sections(reader, marks, plan, stride, max_gap, fill_gap, fps, report)
            automatic = []
            detail = "YOLOX-m"
        automatic = chosen + automatic
        from clip2rig.tracking.subject_presence import check_presence

        report("follow", .99, "Checking the stretches where the person was lost")
        if paired_shots:
            owned = {index for track in tracks for index in track}
            presence = check_presence(reader, tracks, cuts, fps, (info["width"], info["height"]),
                                      skip_shots=paired_shots)
            # The masks are sampled at SAM stride. Use the nearest available
            # mask only for the intervening frames, never across a long loss.
            sampled = sorted(opponent_masks)
            from bisect import bisect_left
            max_distance = max(1, round(fps / 30.))
            for index in owned - opponent_masks.keys():
                if bisect_right(cuts, index) - 1 not in paired_shots:
                    continue
                at = bisect_left(sampled, index)
                options = sampled[max(0, at - 1):at + 1]
                if options:
                    nearest = min(options, key=lambda i: abs(i - index))
                    if (abs(nearest - index) < max_distance
                            and bisect_right(cuts, nearest) == bisect_right(cuts, index)):
                        opponent_masks[index] = opponent_masks[nearest]
        else:
            presence = check_presence(reader, tracks, cuts, fps, (info["width"], info["height"]))
        if sam and "recovered" in presence:
            frames = cv2.VideoCapture(str(video))
            try:
                bridge_mask_gaps(frames, predictor(model_dir), tracks, presence, cuts, fps, mask_store.masks)
            finally:
                frames.release()
        from clip2rig.diagnostics import current
        diag = current()
        if diag is not None:
            for index, state in enumerate(presence):
                if state == 'recovered':
                    diag.rows[index]['_recovered'] = True
            diag.select_tracks(tracks)
            for row in diag.rows:
                row.pop('_recovered', None)
        if not opponent_marks:
            cache.save_masks(mask_store)
        covered = sum(len(boxes) for boxes in tracks)
        report("follow", 1., f"{covered} frames with the person, {presence.count('recovered')} frames found again · {detail}")
        tracks = [smooth_boxes(boxes, fps) for boxes in tracks]
        everything = pose_reading.fab_everywhere()
        # With FAB on every frame RTMPose-x has nothing left to add.
        second = None if everything else card.again("follow", lambda: detectors.second_reader(model_dir))
        poses, sections, (rejected, copies, owner, read) = pose_reading.read_poses(capture, pose, tracks, count, report,
                                                                      None if opponent_marks else cache, video, second,
                                                                      opponent_masks if opponent_marks else None)
        has_second = second is not None
        # Let go of every ONNX session before FAB loads (fab_pass closes them).
        detector = pose = second = reader = None
        targets = read if everything else rejected
        fresh = set(read) | set(copies)
        off_subject = set()
        if everything and cache and not opponent_marks:
            # Poses reused from an older run may predate the facing reading.
            known = {} if pose_reading.pose_guard_enabled() else cache.facing()
            targets = sorted(set(read) | {index for index in owner if index not in known and index not in copies})
        second_readings = {}
        changed, disputed, facing = pose_reading.fab_pass(capture, video, poses, targets, copies, owner, report, everything,
                                              opponent_masks if opponent_marks else None, mask_store, off_subject,
                                              second_readings, model_dir)
        # The kept reading must be on the subject, also where only RTMPose read it.
        for index in sorted(fresh - off_subject):
            mask = mask_store.get(index, owner[index][1])
            if mask is not None and choose(poses[index], None, mask, (info["width"], info["height"])) == "none":
                off_subject.add(index)
        if cache and not opponent_marks:
            from clip2rig.job_cache import pose_entry

            if changed:
                cache.save_poses({**cache.poses(), **{index: pose_entry(owner[index][1], poses[index])
                                                      for index in changed}})
            # Reused poses keep the dispute found when they were read.
            processed = set(owner) if pose_reading.pose_guard_enabled() else set(read)
            disputed = sorted(set(disputed) | {index for index in cache.disputed() if index not in processed})
            cache.save_disputed(disputed)
            facing = {**{index: yaw for index, yaw in cache.facing().items() if index not in processed}, **facing}
            cache.save_facing(facing)
            off_subject |= {index for index in cache.off_subject() if index in owner and index not in fresh}
            cache.save_off_subject(off_subject)
            second_readings = {**{index: reading for index, reading in cache.others().items()
                                  if index in owner and index not in processed}, **second_readings}
            cache.save_others(second_readings)
        if others is not None:
            others.update(second_readings)
        cache.hits["fab"] = len(changed)
        extra = f", {cache.hits.get('retried', 0)} frames read again with RTMPose-x" if has_second else ""
        if everything:
            extra += f", FAB (body model) read {len(changed)} frames, on {len(disputed)} frames the two models disagree"
        elif cache.hits.get("fab"):
            extra += f", FAB fixed {cache.hits['fab']} frames"
        report("pose", 1., f"{covered} frames, {cache.hits['poses']} reused, {cache.hits.get('repeats', 0)} repeated frames copied the pose{extra}")
    finally:
        capture.release()
    boxes = {index: box for track in tracks for index, box in track.items()}
    usual = usual_areas(mask_store, {index: section for index, (section, _box) in owner.items()})
    for index, (section, box) in owner.items():
        if index in off_subject:
            poses[index] = None
            facing.pop(index, None)
        elif poses[index] is not None:
            poses[index] = seen_only(poses[index], mask_store.get(index, box), usual.get(section))
    from clip2rig.diagnostics import current
    diag = current()
    if diag is not None:
        diag.sources = {i: ("held" if i in copies else "fab" if i in diag.fab_selected else
                            "rtmpose" if i in read else "unknown") for i in owner}
    return poses, sections, cuts[1:-1], automatic, presence, boxes, set(disputed), facing

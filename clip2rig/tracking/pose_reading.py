"""Reading the pose of the chosen box on every frame, with the first or the second reader."""

import logging
import os

import cv2
import numpy as np

from clip2rig import card
from clip2rig.tracking import frame_stream
from clip2rig.tracking.mask_pose import NEAREST, choose, same_body
from clip2rig.tracking import detectors


# COCO keypoints mapped to the existing Moho rig.
COCO_JOINTS = {
    "nose": 0, "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8, "left_front_paw": 9, "right_front_paw": 10,
    "left_hip": 11, "right_hip": 12, "left_knee": 13, "right_knee": 14,
    "left_hind_paw": 15, "right_hind_paw": 16,
}


JOINT_SCORE = .35
# Neck and pelvis are midpoints of the torso's widest, steadiest joints. One
# shoulder or hip read with moderate confidence still places them well, and
# requiring both above JOINT_SCORE hid frames that had most limbs measured.
MIDPOINT_SCORE = .2


def pose_quality(joints):
    """(has neck and pelvis, confident joints): the cleanup needs the torso first."""
    from clip2rig.pose import head_point

    seen = sum(bool(good) for _point, good in head_point.body(joints).values())
    return (bool(joints["neck"][1] and joints["pelvis"][1]), seen)


# Below this many confident joints, or without a torso, RTMPose-m's reading
# is retried with the second reader.
RETRY_JOINTS = 10


def confident(joints):
    """A torso and at least RETRY_JOINTS confident joints."""
    has_torso, count = pose_quality(joints)
    return has_torso and count >= RETRY_JOINTS


def read_joints(pose, second, frame, box):
    """RTMPose-m's joints, or the second reader's when m loses the torso or
    most joints and the second reader does better. Returns (joints, retried)."""
    joints = pose_joints(pose, frame, box)
    quality = pose_quality(joints)
    if second is None or confident(joints):
        return joints, False
    retry = pose_joints(second, frame, box)
    return (retry, True) if pose_quality(retry) > quality else (joints, True)


def pose_joints(model, frame, box):
    points, scores = model(frame, bboxes=[box])
    from clip2rig.diagnostics import current
    diag = current()
    if diag is not None:
        diag.raw_pose(points, scores, COCO_JOINTS)
    joints = {name: (points[0, index], bool(scores[0, index] >= JOINT_SCORE))
              for name, index in COCO_JOINTS.items()}
    from clip2rig.pose import head_point

    joints.update(head_point.marks(points[0], scores[0] >= JOINT_SCORE))
    for name, part in (("neck", "shoulder"), ("pelvis", "hip")):
        left, right = COCO_JOINTS[f"left_{part}"], COCO_JOINTS[f"right_{part}"]
        good = min(scores[0, left], scores[0, right]) >= MIDPOINT_SCORE
        joints[name] = ((points[0, left] + points[0, right]) / 2, bool(good))
    if frame is not None:
        infer_lying_torso(joints, box, frame.shape[:2])
    return joints


def infer_lying_torso(joints, box, image_shape):
    """Use a measured side of a horizontal body only with coherent limbs.

    The tracked box is the available spatial evidence here (SAM masks are not
    retained). Never promote the missing opposite-side measurement itself.
    """
    if joints["neck"][1] and joints["pelvis"][1]:
        return
    height, width = image_shape
    x1, y1, x2, y2 = np.asarray(box, float)
    x1, y1, x2, y2 = max(0., x1), max(0., y1), min(width, x2), min(height, y2)
    diagonal = np.hypot(x2 - x1, y2 - y1)
    if x2 <= x1 or y2 <= y1:
        return
    for side in ("left", "right"):
        names = [f"{side}_{part}" for part in ("shoulder", "hip", "elbow", "knee")]
        if not all(name in joints and isinstance(joints[name][1], (bool, np.bool_)) and joints[name][1]
                   for name in names):
            continue
        shoulder, hip, elbow, knee = (np.asarray(joints[name][0], float) for name in names)
        if not all(np.isfinite(p).all() and x1 <= p[0] < x2 and y1 <= p[1] < y2
                   for p in (shoulder, hip, elbow, knee)):
            continue
        if not all(not joints[name][1] or (np.isfinite(joints[name][0]).all()
                   and x1 <= joints[name][0][0] < x2 and y1 <= joints[name][0][1] < y2)
                   for name in ("neck", "pelvis")):
            continue
        torso = hip - shoulder
        length = np.linalg.norm(torso)
        if not (.12 * diagonal <= length <= .8 * diagonal and abs(torso[0]) >= 1.5 * abs(torso[1])):
            continue
        # Each limb must be nondegenerate and connected at plausible scale.
        if not all(.08 * length <= np.linalg.norm(p - root) <= 1.8 * length
                   for p, root in ((elbow, shoulder), (knee, hip))):
            continue
        for name, point in (("neck", shoulder), ("pelvis", hip)):
            if not joints[name][1]:
                joints[name] = (point.copy(), "inferred")
        return


def decode_frames(capture, video, indices):
    """(index, frame) for the ascending indices, plus any frames in short holes
    between them. Uses an ffmpeg pipe when possible, OpenCV otherwise."""
    if not indices:
        return
    if video is not None and frame_stream.available():
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        yield from frame_stream.frames(video, width, height, frame_stream.merge_ranges(indices, 60))
        return
    position = None
    for index in indices:
        if position is None or index < position or index - position > 240:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            position = index
        while position < index:
            if not capture.grab():
                raise ValueError("Could not read all the video frames.")
            position += 1
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Could not read all the video frames.")
        position += 1
        yield index, frame


# A frame that repeats the previous one inside the subject box keeps that
# frame's joints instead of running the pose model again. Sources rendered at
# 30 fps and uploaded at 60, or animation drawn "on twos", repeat every other
# frame. Measured on a 30-in-60 fps game capture: repeated crops differ by a
# mean of 0.2-1.4 grey levels (compression noise), moving ones by 5 or more.
REPEAT_LEVEL = 1.5


def repeats(frame, previous, box):
    """True when frame shows the same picture as previous inside box."""
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    return float(cv2.absdiff(frame[y1:y2:2, x1:x2:2], previous[y1:y2:2, x1:x2:2]).mean()) < REPEAT_LEVEL


def read_poses(capture, pose, tracks, count, report, cache=None, video=None, second=None, opponent_masks=None):
    """One forward pass over every frame that has a subject box. With a cache,
    frames whose box barely moved since the last run reuse their joints and
    are not decoded at all. Frames repeating the previous picture copy its
    joints."""
    report("pose", 0.)
    owner = {index: (section, box) for section, boxes in enumerate(tracks) for index, box in boxes.items()}
    poses, sections = [None] * count, [None] * count
    # The guarded pass needs both readers' independent observations. The pose
    # cache stores only the chosen result, so never use it as an RTMPose input.
    guarded = pose_guard_enabled()
    cached = cache.poses() if cache and not guarded else {}
    entries = {}
    frames = []
    for index in sorted(owner):
        section, box = owner[index]
        reused = cache.reusable_pose(cached, index, box) if cache else None
        sections[index] = section
        if reused is None:
            frames.append(index)
        else:
            poses[index] = reused
            from clip2rig.diagnostics import current
            diag = current()
            if diag is not None:
                diag.rows[index]['cache_hit'] = True
                diag.rows[index]['pose_cache_hit'] = True
            entries[index] = cached[index]
    wanted = set(frames)
    # Of the time of reading joints: this pass, when the 3D model reads every frame after it.
    first_share = FIRST_READER_SHARE if fab_everywhere() else 1.
    done = repeated = retried = 0
    previous = None
    copies = {}   # repeated frame -> the frame whose joints it copied
    for index, frame in decode_frames(capture, video, frames):
        last, previous = previous, (index, frame)
        if index not in wanted:
            continue
        section, box = owner[index]
        if (not opponent_masks and last is not None and last[0] == index - 1 and poses[index - 1] is not None
                and sections[index - 1] == section and repeats(frame, last[1], box)):
            poses[index] = dict(poses[index - 1])
            copies[index] = copies.get(index - 1, index - 1)
            repeated += 1
        else:
            from clip2rig.diagnostics import current
            diag = current()
            if diag is not None:
                diag.index = index
            try:
                if opponent_masks:
                    from clip2rig.tracking.opponent_tracking import exclude_opponent
                    frame = exclude_opponent(frame, opponent_masks.get(index))
                noted = None if diag is None else list(diag.rows[index].get('rtmpose') or [])

                def read():
                    if diag is not None:        # a repeat notes the frame once
                        diag.rows[index].pop('rtmpose', None)
                        if noted:
                            diag.rows[index]['rtmpose'] = list(noted)
                    return read_joints(pose, second, frame, box)

                poses[index], tried = card.again("frame", read)
            finally:
                if diag is not None:
                    diag.index = None
            retried += tried
        if cache:
            from clip2rig.job_cache import pose_entry

            entries[index] = pose_entry(box, poses[index])
        if done % 6 == 0:
            report("pose", first_share * (done + 1) / len(frames), f"{done + 1}/{len(frames)} new frames, {repeated} repeated")
        done += 1
    if cache:
        cache.save_poses(entries)
        cache.hits["repeats"] = repeated
        cache.hits["retried"] = retried
    read = [index for index in frames if index not in copies]
    rejected = [index for index in read if not confident(poses[index])]
    return poses, sections, (rejected, copies, owner, read)


def pose_guard_enabled():
    return any(os.environ.get(name, "0") == "1" for name in
               ("CLIP2RIG_AFTERIMAGE_GUARD", "CLIP2RIG_CLIPPED_POSE_GUARD"))


# Reading joints: the first reader's part of the time, the rest is the 3D model's (seconds against minutes).
FIRST_READER_SHARE = .15


def fab_pass(capture, video, poses, frames, copies, owner, report, everything=False, opponent_masks=None,
             masks=None, rejected=None, others=None, model_dir=None):
    """Read frames with FAB. With everything, FAB's template skeleton replaces
    RTMPose's reading wherever it finds the torso, and frames where the two
    readers disagree are returned as disputed; otherwise FAB only re-reads the
    frames RTMPose rejected and keeps whichever reading is better. With subject
    masks, the reading that sits on the subject wins, and frames where neither
    does are added to rejected. others collects the reading not kept where
    both readers saw the same body. Repeated
    frames take their source frame's result. The caller drops its ONNX
    sessions first: SAM 2, the ONNX models and FAB use the GPU one after
    another, never together. Returns (changed frames, disputed frames, body
    yaw per frame read)."""
    from clip2rig.pose import fab_reader, fab_retry

    if not frames or not fab_reader.available():
        return [], [], {}
    detectors.release_onnx_models()
    fab_reader.free_gpu()
    opinions = {}
    if everything and model_dir and not opponent_masks:
        asked = set(frames)
        def counted():
            for number, item in enumerate(i for i in decode_frames(capture, video, frames) if i[0] in asked):
                report("pose", FIRST_READER_SHARE, f"Second reading {number + 1}/{len(asked)} frames")
                yield item

        opinions = card.again("follow", lambda: fab_retry.opinions(detectors.second_reader(model_dir), counted(), owner),
                              detectors.release_onnx_models)
        detectors.release_onnx_models()
    predictor = None

    def loaded():
        nonlocal predictor
        if predictor is None:
            predictor = fab_reader.reader()
        return predictor

    def drop():
        nonlocal predictor
        predictor = None
        fab_reader.release()

    def read(index, frame):
        """(joints, yaw) of one frame. Nothing is kept of it before both readings are done."""
        nonlocal predictor
        model = loaded()
        try:
            found, yaw = fab_reader.read_with_yaw(model, frame, owner[index][1])
        except Exception as error:
            # a full card is no fault of the engine: the same reader reads it again
            if card.out_of_memory(error) or not fab_reader.uses_engine(model):
                raise
            logging.warning("FAB: the TensorRT engine failed at frame %d; reading on with PyTorch",
                            index, exc_info=True)
            fab_reader.drop_engine(model)
            predictor = model = None
            model = loaded()
            found, yaw = fab_reader.read_with_yaw(model, frame, owner[index][1])
        if opinions:
            try:
                again = fab_retry.retry(model, frame, owner[index][1], found, opinions.get(index))
            except RuntimeError as error:
                if card.out_of_memory(error):
                    raise
                # What torch and TensorRT raise. The first reading is fine,
                # and an engine that is broken falls back on the next frame.
                logging.warning("FAB: the retry at frame %d failed; keeping the first reading",
                                index, exc_info=True)
                again = None
            found, yaw = again or (found, yaw)
        return found, yaw

    card.wait("fab")
    card.again("fab", loaded, drop)
    changed, disputed, wanted, facing = set(), set(), set(frames), {}
    label = "FAB reading" if everything else "FAB reading again"
    kept = (-NEAREST - 1, None)          # the last frame's index and the reading kept on it
    try:
        found_frames = (item for item in decode_frames(capture, video, frames) if item[0] in wanted)
        for done, (index, frame) in enumerate(found_frames):
            if opponent_masks:
                from clip2rig.tracking.opponent_tracking import exclude_opponent
                frame = exclude_opponent(frame, opponent_masks.get(index))
            found, yaw = card.again("fab", lambda: read(index, frame), drop)
            from clip2rig.diagnostics import current
            diag = current()
            if diag is not None and found is not None:
                diag.rows[index]["fab"] = {name: [float(point[0]), float(point[1]), bool(good)]
                                           for name, (point, good) in found.items()}
            alternate_selected = False
            if everything:
                gap = fab_reader.reader_gap(poses[index], found)
                if gap is not None and gap > fab_reader.DISPUTE_GAP:
                    disputed.add(index)
                take = found is not None and found["neck"][1] and found["pelvis"][1]
                if take and os.environ.get("CLIP2RIG_CLIPPED_POSE_GUARD", "0") == "1":
                    from clip2rig.pose.afterimage import prefer_clipped_reading

                    if prefer_clipped_reading(found, poses[index], owner[index][1], frame.shape):
                        take = False
                        alternate_selected = True
                        changed.add(index)
                        disputed.add(index)
                if take and os.environ.get("CLIP2RIG_AFTERIMAGE_GUARD", "0") == "1":
                    from clip2rig.pose.afterimage import prefer_alternate

                    if prefer_alternate(found, poses[index], owner[index][1]):
                        # Keep the RTMPose observation as a whole. Neither the
                        # FAB yaw nor template identity applies to that pose.
                        take = False
                        alternate_selected = True
                        changed.add(index)
                        disputed.add(index)
            else:
                take = found is not None
            mask = masks.get(index, owner[index][1]) if masks is not None else None
            first = poses[index]
            if mask is not None:
                previous = kept[1] if index - kept[0] <= NEAREST else None
                verdict = choose(poses[index], found, mask, (frame.shape[1], frame.shape[0]), previous)
                if verdict == "rtmpose" and take:
                    take, alternate_selected = False, True
                    changed.add(index)
                    disputed.add(index)
                elif verdict == "none":
                    take, alternate_selected = False, True
                    changed.add(index)
                    if rejected is not None:
                        rejected.add(index)
            if take and (everything or pose_quality(found) > pose_quality(poses[index])):
                poses[index] = found
                if diag is not None:
                    diag.fab_selected.add(index)
                changed.add(index)
            if others is not None and mask is not None and same_body(first, found, mask):
                others[index] = first if poses[index] is found else found
            if index not in (rejected or ()):
                kept = (index, poses[index])
            if yaw is not None and not alternate_selected:
                facing[index] = yaw
            share = FIRST_READER_SHARE + (1 - FIRST_READER_SHARE) * done / len(frames) if everything else 1.
            report("pose", min(.99, share), f"{label} {done + 1}/{len(frames)} frame")
    finally:
        drop()
    for index, source in copies.items():
        if source in changed:
            poses[index] = dict(poses[source])
            changed.add(index)
        if source in disputed:
            disputed.add(index)
        if source in facing:
            facing[index] = facing[source]
        if others is not None and source in others:
            others[index] = others[source]
        if rejected is not None and source in rejected:
            rejected.add(index)
    return sorted(changed), sorted(disputed), facing


def fab_everywhere():
    """FAB reads every frame (template skeleton plus a second opinion) unless
    CLIP2RIG_FAB_ALL=0; it costs about 86 ms a distinct frame on the GPU."""
    from clip2rig.pose import fab_reader

    return os.environ.get("CLIP2RIG_FAB_ALL", "1") != "0" and fab_reader.available()

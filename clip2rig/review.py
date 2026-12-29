"""Review helpers shared by the API, the rigctl CLI and AI agents.

An agent with vision can run the whole anchor loop with these: read the
coverage report, look at candidate boxes on a frame, place or remove anchors,
re-run tracking and check a contact sheet of the result against the video.
"""

from bisect import bisect_right
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import cv2
import numpy as np

from clip2rig import atomic
from clip2rig.job_cache import restore_main
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.tracking.memory import borrows_models, request_detector
from clip2rig.pipeline import MODELS, cleaned_motion
from clip2rig import shown as rig
from clip2rig.interchange.service import motion_of
from clip2rig import focus, picture, transitions
from clip2rig.tracking.detectors import STRONG_SCORE, read_frame, scored_boxes

MAX_SHEET_FRAMES = 36
LARGE_PERSON = 185          # px from the rig's highest joint to its lowest, in the video
REVIEW_SMALL_TILE = 360     # px high, enough to see a misplaced joint on a person that large


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def job_cuts(folder, media):
    """Shot boundaries already known, from the rig or the stored list of the
    video; None when nobody has found them yet. Never finds them."""
    rig = folder / "rig.json"
    if rig.is_file():
        data = read_json(rig)
        if "cuts" in data:
            said = [frame for frame, _by in transitions.added(folder / "preview.mp4")]
            # the rig may still cut where a change was taken back; the finder's own list says if one is there
            gone = transitions.removed(folder / "preview.mp4")
            gone -= set(transitions.stored_starts(folder / "preview.mp4", media) or ()) if gone else set()
            return sorted({0, *(frame for frame in data["cuts"] if frame not in gone), *said, media["frameCount"]})
    return transitions.stored_starts(folder / "preview.mp4", media)


def find_cuts(folder, media):
    """Find and store them: minutes of work, for the job line."""
    transitions.shot_starts(folder / "preview.mp4", media)


REVIEW_ACTIONS = {
    "lost_track": ("check_subject", 4, .08),
    "pose_rejected": ("inspect_joints", 3, .10),
    "weak_pose": ("inspect_joints", 2, .25),
    "unconfirmed": ("verify_visibility", 1, .25),
}


def review_tasks(raw, clean, labels, cuts, fps, limit=6):
    """Rank reviewable defects, with at most three evidence frames per task."""
    tasks = []
    for shot, (start, end) in enumerate(zip(cuts, cuts[1:])):
        reasons = labels[start:end]
        for offset, (frame, before) in enumerate(zip(clean[start:end], raw[start:end])):
            if reasons[offset] != "visible":
                continue
            joints = frame["joints"]
            uncertain_torso = any(before["joints"].get(name, {}).get("source") in ("optical_flow", "tracked_box")
                                   for name in ("neck", "pelvis"))
            if uncertain_torso or sum(joint["status"] == "missing" for joint in joints.values()) >= 4:
                reasons[offset] = "weak_pose"
        begin = start
        for reason, group in groupby(reasons):
            length = sum(1 for _ in group)
            stop = begin + length
            if reason in REVIEW_ACTIONS:
                action, severity, minimum = REVIEW_ACTIONS[reason]
                if length >= max(2, round(fps * minimum)):
                    sample = sorted({begin, (begin + stop - 1) // 2, stop - 1})
                    candidate = clean[sample[len(sample) // 2]]["joints"]
                    focus = [name for name in ("pelvis", "neck") if candidate.get(name, {}).get("status") != "tracked"
                             and name in candidate]
                    focus += [name for name, joint in candidate.items()
                              if joint["status"] == "missing" and name not in focus]
                    tasks.append({"shot": shot, "start": begin, "end": stop, "frames": length,
                                  "reason": reason, "action": action, "sample_frames": sample,
                                  **({"focus_joints": focus[:4]} if action == "inspect_joints" else {}),
                                  "priority": severity})
            begin = stop
    # Rank by evidence first so a long ambiguous gap cannot hide a brief
    # interval where the subject was actually recognised.
    tasks.sort(key=lambda task: (-task["priority"], -task["frames"], task["start"]))
    return {"total": len(tasks), "tasks": tasks[:limit]}


def identity_checks(anchors, cuts, fps):
    automatic = [anchor for anchor in anchors if anchor.get("auto")]
    automatic.sort(key=lambda anchor: (not anchor.get("main", False), -anchor.get("match", 0.)))
    checks = []
    for anchor in automatic[:2]:
        frame = anchor["frame"]
        shot = bisect_right(cuts, frame) - 1
        offset = max(1, round(fps * .2))
        sample = sorted({max(cuts[shot], frame - offset), frame, min(cuts[shot + 1] - 1, frame + offset)})
        checks.append({"frame": frame, "shot": shot, "action": "verify_identity", "sample_frames": sample})
    return checks


def frame_labels(raw, clean):
    """Why each frame has or lacks a skeleton: visible, pose_rejected (subject
    box but joints rejected), lost_track, out_of_view or unconfirmed."""
    labels = []
    for before, after in zip(raw["frames"], clean["frames"]):
        if after.get("available", True):
            labels.append("visible")
            continue
        # A frame has a subject box when tracking assigned it to a section; joints
        # can still all be rejected on it (small, dark or blurred figures).
        has_box = (before["section"] is not None if "section" in before
                   else any(j["status"] == "tracked" for j in before["joints"].values()))
        labels.append("pose_rejected" if has_box else before.get("subjectPresence") or "unconfirmed")
    return labels


def coverage_report(folder, smooth=DEFAULT_SMOOTH):
    """Visible frames overall and per shot, why the rest are empty, and the anchors."""
    raw, meta = read_json(folder / "rig.json"), read_json(folder / "meta.json")
    clean = cleaned_motion(raw, smooth)
    count = len(raw["frames"])
    cuts = [0, *raw.get("cuts", []), count]
    anchors = restore_main(folder, meta.get("subjectAnchors", []))
    anchored = {bisect_right(cuts, a["frame"]) - 1 for a in anchors}
    visible = [bool(f.get("available", True)) for f in clean["frames"]]
    complete_joints = sum(seen and all(joint["status"] != "missing" for joint in frame["joints"].values())
                          for seen, frame in zip(visible, clean["frames"]))
    presence = [frame.get("subjectPresence") for frame in raw["frames"]]
    labels = frame_labels(raw, clean)
    reasons = dict.fromkeys(("visible", "pose_rejected", "lost_track", "out_of_view", "unconfirmed"), 0)
    reasons.update(Counter(labels))
    shots = []
    for number, (start, end) in enumerate(zip(cuts, cuts[1:])):
        seen = sum(visible[start:end])
        shots.append({
            "shot": number, "start": start, "end": end, "frames": end - start, "visible": seen,
            "ratio": round(seen / max(1, end - start), 3), "anchored": number in anchored,
            "anchors": [a for a in anchors if start <= a["frame"] < end],
        })
    fps = float(raw["fps"])
    # Long runs of frames without a skeleton, the places to look at first when
    # a video is one long shot and no shot is "weak" on average.
    gaps = []
    for start, end in zip(cuts, cuts[1:]):
        begin = start
        for reason, group in groupby(labels[start:end]):
            length = sum(1 for _ in group)
            if reason != "visible" and (reason == "lost_track" or length >= fps * .5):
                gaps.append({"start": begin, "end": begin + length, "frames": length,
                             "seconds": round(length / fps, 2), "reason": reason})
            begin += length
    gaps.sort(key=lambda gap: -gap["frames"])
    weak = sorted((s for s in shots if s["frames"] >= fps * .5 and s["ratio"] < .7),
                  key=lambda s: (s["ratio"], -s["frames"]))
    return {
        "frames": count, "fps": fps, "method": meta.get("method"),
        "image_size": [raw["width"], raw["height"]],
        "visible_ratio": round(reasons["visible"] / count, 3),
        "full_joint_frames": complete_joints,
        "reasons": {key: {"frames": value, "ratio": round(value / count, 3)} for key, value in reasons.items()},
        "tracking_recovered_frames": presence.count("recovered"),
        "review_queue": {**review_tasks(raw["frames"], clean["frames"], labels, cuts, fps),
                         "identity_checks": identity_checks(anchors, cuts, fps)},
        "anchors": anchors, "shots": shots,
        "weak_shots": [{key: s[key] for key in ("shot", "start", "end", "frames", "ratio", "anchored")} for s in weak[:12]],
        "gaps": gaps[:15],
    }


@borrows_models
def candidates(video, frame):
    """Confident person boxes on one frame, numbered for an agent to pick from."""
    capture = cv2.VideoCapture(str(video))
    try:
        image = read_frame(capture, frame)
    finally:
        capture.release()
    with request_detector(MODELS) as detector:
        return image, person_boxes(detector, image, area=picture.area(video))


def person_boxes(detector, image, min_height=0., area=None):
    """Confident person boxes, at least min_height pixels tall, numbered from 0."""
    boxes, scores = scored_boxes(detector, image, area=area)
    keep = (scores >= STRONG_SCORE) & (boxes[:, 3] - boxes[:, 1] >= min_height)
    return [{"index": k, "box": [round(float(v), 1) for v in box],
             "centre": [round(float((box[0] + box[2]) / 2), 1), round(float((box[1] + box[3]) / 2), 1)],
             "score": round(float(score), 3)}
            for k, (box, score) in enumerate(zip(boxes[keep], scores[keep]))]


FRAMES_LOOKED_AT = 12       # spread over the film, to find one to pick people on
FRONT = .7                  # of the tallest: shorter people stand behind and do not decide the frame
EDGE = .02                  # of the height: a box this near the border is cut off
PICK_WIDTH, FAR_PICK_WIDTH, FAR = 1024, 1280, .25    # px; the wider one when somebody is shorter than FAR


def whole_bodies(items, width, height):
    """(people in front seen in full, minus those that overlap): what makes a frame good to pick people on."""
    edge = EDGE * height
    tallest = max((item["box"][3] - item["box"][1] for item in items), default=0)
    whole = [box for item in items
             if (box := item["box"])[3] - box[1] >= FRONT * tallest and min(box[:2]) > edge
             and box[2] < width - edge and box[3] < height - edge]
    across = sum(min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
                 for n, a in enumerate(whole) for b in whole[:n])
    return len(whole), -across


def pick_frame(video, media):
    """The frame to pick people on: most people in front seen in full, then fewest overlaps, most people, earliest."""
    count, best = media["frameCount"], None
    capture, area = cv2.VideoCapture(str(video)), picture.area(video)
    try:
        with request_detector(MODELS) as detector:
            for frame in sorted({int((n + .5) * count / FRAMES_LOOKED_AT) for n in range(FRAMES_LOOKED_AT)}):
                image = read_frame(capture, frame)
                items = person_boxes(detector, image, area=area)
                score = (*whole_bodies(items, image.shape[1], image.shape[0]), len(items))
                if best is None or score > best[0]:
                    best = score, frame
    finally:
        capture.release()
    return best[1]


def pick_width(items, width, height):
    """How wide a picture to pick people on has to be."""
    far = any(item["box"][3] - item["box"][1] < FAR * height for item in items)
    return min(width, FAR_PICK_WIDTH if far else PICK_WIDTH)


def shrunk(image, items, width):
    """The picture at this width, its boxes with it."""
    if width >= image.shape[1]:
        return image, items
    share = width / image.shape[1]
    return (cv2.resize(image, (width, round(image.shape[0] * share)), interpolation=cv2.INTER_AREA),
            [{**item, "box": [v * share for v in item["box"]]} for item in items])


def annotate(image, items):
    canvas = image.copy()
    thickness = max(2, image.shape[0] // 300)
    for item in items:
        x1, y1, x2, y2 = (int(v) for v in item["box"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        cv2.putText(canvas, str(item["index"]), (x1 + 4, max(30, y1 - 8)), 0, image.shape[0] / 600,
                    (0, 255, 0), thickness)
    return canvas


def _draw(image, joints, bones, thickness, left, right, skip_missing):
    for start, end in bones:
        a, b = joints[start], joints[end]
        if skip_missing and "missing" in (a["status"], b["status"]):
            continue
        colour = left if end.startswith("left") else right if end.startswith("right") else (255, 255, 255)
        cv2.line(image, (int(a["x"]), int(a["y"])), (int(b["x"]), int(b["y"])), colour, thickness, cv2.LINE_AA)


def review_sheet(folder, frames, bones="foreshortened", smooth=DEFAULT_SMOOTH, number=1):
    """(contact sheet `number` of the frames, how many there are); only its frames are drawn. Grey is the raw reading, colour the rig served for export, large around the
    person (or where they were last seen) with the whole frame beside, so a wrong subject or a
    misplaced joint is visible."""
    raw = read_json(folder / "rig.json")
    served = motion_of(raw, smooth, bones)
    width, height, fps = raw["width"], raw["height"], float(raw["fps"])
    cuts = [0, *raw.get("cuts", []), len(raw["frames"])]

    def looked_at(index):
        """What the tile of a frame must hold: known without the picture, so sheets are laid out first."""
        frame = served["frames"][index]
        shown = frame.get("available", True)
        read = focus.subject_box(raw["frames"][index]["joints"], width, height)
        now = focus.subject_box(frame["joints"], width, height) if shown else None
        seen = None if shown else focus.last_seen(served["frames"], cuts, index, width, height)
        boxes = [box for box in (read, now) if box] + ([focus.around(seen)] if seen else [])
        # a person already large in the video is large enough in a smaller tile, and more tiles share a sheet
        tall = max(focus.standing(raw["frames"][index]["joints"]), focus.standing(frame["joints"]) if shown else 0)
        # nobody read: the whole picture, asked only "is somebody there, and where"
        high = REVIEW_SMALL_TILE if tall >= LARGE_PERSON or not boxes else focus.HEIGHT
        return frame, shown, boxes, seen, high

    frames = frames[:MAX_SHEET_FRAMES]
    if not frames:
        raise ValueError("There is no frame to look at.")
    looked = [looked_at(index) for index in frames]
    places = focus.layout([focus.tile_size(boxes, width, height, seen, high) for _f, _s, boxes, seen, high in looked])
    count = places[-1][0] + 1
    capture = cv2.VideoCapture(str(folder / "preview.mp4"))
    tiles = []
    try:
        for index, (frame, shown, boxes, seen, high), place in zip(frames, looked, places):
            if place[0] != number - 1:
                continue
            image = read_frame(capture, index)

            def draw(part, window, clear=None, index=index, frame=frame, shown=shown):
                left, top, scale = window
                moved = lambda joints: {name: {**j, "x": (j["x"] - left) / scale, "y": (j["y"] - top) / scale}  # noqa: E731
                                        for name, j in joints.items()}
                _draw(part, moved(raw["frames"][index]["joints"]), raw["bones"], 4, (90, 90, 90), (40, 40, 40), False)
                if shown:
                    rig.skeleton(part, window, raw, served, index)

            presence = frame.get("subjectPresence", "hidden")
            label = f"frame {index} ({index / fps:.1f} s)"
            if presence == "recovered" or not shown:
                label += f" · {presence if presence != 'tracked' else 'pose unavailable'}"
            tiles.append(focus.tile(image, boxes, label, seen, draw, high)[0])
    finally:
        capture.release()
    if not tiles:
        return None, count
    # the tiles of one sheet lay themselves out as they did among all of them
    return focus.sheets(tiles)[0][0], count


def encode_jpeg(image, quality=85):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode the picture.")
    return data.tobytes()

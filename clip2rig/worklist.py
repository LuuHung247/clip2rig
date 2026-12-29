"""What a reviewer should look at: the doubtful drawings of a job, one picture each.

Frames that show the same drawing form one group (animation "on twos", a held
pose); each group is asked about once. A drawing nobody answers keeps the pose
model's reading. Everything here reads the job folder; nothing needs the GPU.
"""

from bisect import bisect_right
import json

import cv2
import numpy as np

from clip2rig import atomic, focus, shown
from clip2rig.job_cache import video_key
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.pipeline import cleaned_motion
from clip2rig.pose.corrections import reading_hash, reading_path
from clip2rig.pose.joint_hints import drawing_of
from clip2rig.shown import ASKED
from clip2rig.tracking.pose_reading import repeats
from tools.rig_qa_common import ABOUT_POSE

CACHE = "drawings-v3.json"
SHOWN = {"nose": "head", "left_front_paw": "left_wrist", "right_front_paw": "right_wrist",
         "left_hind_paw": "left_ankle", "right_hind_paw": "right_ankle"}
TILE_HEIGHT = 720
NEIGHBOUR_HEIGHT = 240
MODES = ("all", "doubtful")


def reading(folder):
    """The automatic reading, which corrections never change."""
    return json.loads(reading_path(folder).read_text(encoding="utf-8"))


def box_of(frames, width, height, margin=.2):
    """(x1, y1, x2, y2) around the joints of these frames, with room to spare."""
    points = np.array([[joint["x"], joint["y"]] for frame in frames for joint in frame["joints"].values()])
    low, high = points.min(axis=0), points.max(axis=0)
    pad = max(24., margin * float((high - low).max()))
    low = np.clip(low - pad, 0, [width - 32, height - 32])
    high = np.clip(high + pad, low + 32, [width, height])
    return int(low[0]), int(low[1]), int(np.ceil(high[0])), int(np.ceil(high[1]))


def shot_bounds(data):
    """First frame of every run that shares a shot and a subject section, and the end."""
    frames = data["frames"]
    starts = {0, *data.get("cuts", ())}
    starts |= {i for i in range(1, len(frames)) if frames[i].get("section") != frames[i - 1].get("section")}
    return [*sorted(starts), len(frames)]


def drawings(folder, data=None):
    """{"drawings": [(start, end)]} of a job, kept until the video or the
    automatic reading (its sections and subject boxes) changes."""
    cache, video = folder / CACHE, folder / "preview.mp4"
    stamp, read = video_key(video), reading_hash(folder)
    try:
        found = json.loads(cache.read_text(encoding="utf-8"))
        if found["video"] == stamp and found["reading"] == read:
            return found
    except (OSError, ValueError, KeyError):
        pass
    data = data or reading(folder)
    bounds = set(shot_bounds(data))
    groups, previous = [], None
    capture = cv2.VideoCapture(str(video))
    try:
        for index, frame in enumerate(data["frames"]):
            ok, image = capture.read()
            if not ok:
                raise ValueError("Could not read all the video frames.")
            if index not in bounds and repeats(image, previous, box_of([frame], data["width"], data["height"])):
                groups[-1][1] = index + 1
            else:
                groups.append([index, index + 1])
            previous = image
    finally:
        capture.release()
    found = {"video": stamp, "reading": read, "drawings": groups}
    atomic.write_text(cache, json.dumps(found))
    return found


def findings(folder):
    """Findings of the newest quality check of this job, if it has one."""
    reports = sorted(folder.glob("quality/*/qa/report.json"), key=lambda path: path.stat().st_mtime)
    if not reports:
        return []
    return json.loads(reports[-1].read_text(encoding="utf-8")).get("findings", [])


def spans_of(item):
    """[(start, end)] of the drawings a finding puts in doubt: a grouped one
    lists its own ranges, or says what more it covers."""
    return item.get("covers") or [(part["start"], part["end"]) for part in item.get("ranges", [item])]


def doubts(folder, data):
    """For every frame, why its rig may be wrong."""
    served = cleaned_motion(data, DEFAULT_SMOOTH)
    hardened = fixed_rig(served, DEFAULT_SMOOTH, raw=data, mode="foreshortened") if "quality" in served else served
    result = []
    for raw, frame in zip(data["frames"], hardened["frames"]):
        reasons = set()
        if any(joint.get("source") == "disputed" for joint in raw["joints"].values()):
            reasons.add("readers_disagree")
        if any(raw["joints"][name]["status"] == "missing" for name in ASKED if name in raw["joints"]):
            reasons.add("joint_missing")
        if len(frame.get("uncertain", ())) >= 2:
            reasons.add("uncertain_bones")
        if not frame.get("available", True):
            reasons.add("no_rig")
        result.append(reasons)
    for item in findings(folder):
        if not ABOUT_POSE.get(item["check"], True):      # an unknown one is asked
            continue
        for start, end in spans_of(item):
            for index in range(start, min(end + 1, len(result))):
                result[index].add(item["check"])
    return result


def worst_first(groups, why, bounds):
    """{first frame of a doubtful drawing: its place in the asking order}: the
    drawing with more reasons on one of its frames, then the one in the longer
    stretch of doubtful drawings of one shot, then the earlier one. It counts
    every drawing, so what is answered or out of range moves nothing."""
    counts = {first: max(len(reasons) for reasons in why[first:stop]) for first, stop in groups}
    stretches = []
    for first, stop in groups:
        if not counts[first]:
            continue
        if stretches and stretches[-1][-1][1] == first and first not in bounds:
            stretches[-1].append((first, stop))
        else:
            stretches.append([(first, stop)])
    return {first: (-counts[first], stretch[0][0] - stretch[-1][1], first)
            for stretch in stretches for first, _stop in stretch}


def present(now, index):
    """The joints as drawn at one frame, as a reviewer names them; none where no skeleton is drawn."""
    frame = now["frames"][index]
    if not frame.get("available", True):
        return {}
    return {SHOWN.get(name, name): [round(joint["x"]), round(joint["y"])]
            for name, joint in frame["joints"].items() if name in ASKED}


def worklist(folder, points, mode="all", start=0, end=None, limit=6, offset=0, done=False):
    """The drawings to answer: all of them in film order, or the doubtful ones
    worst first. points: the job's corrections; a drawing that has an answer is
    left out unless done."""
    if mode not in MODES:
        raise ValueError("mode must be all or doubtful.")
    data = json.loads((folder / "rig.json").read_text(encoding="utf-8"))
    groups = drawings(folder)["drawings"]
    count = len(data["frames"])
    end = count if end is None else min(end, count)
    if not 0 <= start < end:
        raise ValueError("The frame range is not valid.")
    bounds = shot_bounds(data)
    answered = {point["frame"] for point in points}
    why = doubts(folder, data) if mode == "doubtful" else None
    items = []
    for first, stop in groups:
        if stop <= start or first >= end:
            continue
        reasons = sorted(set().union(*why[first:stop])) if why else []
        if why and not reasons:
            continue
        answers = any(frame in answered for frame in range(first, stop))
        if answers and not done:
            continue
        shot = bisect_right(bounds, first) - 1
        items.append({
            "frame": first, "held": [first, stop - 1], "shot": [bounds[shot], bounds[shot + 1] - 1],
            "answered": answers, **({"why": reasons} if why else {}),
        })
    if why:
        place = worst_first(groups, why, set(bounds))
        items.sort(key=lambda item: place[item["frame"]])
    page = items[offset:offset + limit]
    for item in page:
        item["joints"] = present(shown.read(folder / "rig.json")[1], item["frame"])
    return {"mode": mode, "frames": count, "size": [data["width"], data["height"]], "total": len(items),
            "offset": offset, "drawings": page}


def _grid(tile, origin, scale):
    """Thin lines labelled with source-picture coordinates."""
    height, width = tile.shape[:2]
    span = max(width, height) / scale
    step = next(value for value in (10, 20, 25, 50, 100, 200, 400) if span / value <= 12)
    lines = tile.copy()
    marks = []
    for axis, size in ((0, width), (1, height)):
        value = int(np.ceil(origin[axis] / step)) * step
        while (value - origin[axis]) * scale < size:
            at = int(round((value - origin[axis]) * scale))
            ends = ((at, 0), (at, height)) if axis == 0 else ((0, at), (width, at))
            cv2.line(lines, *ends, (0, 255, 255), 1)
            marks.append((str(value), (at + 2, 14) if axis == 0 else (2, at - 3)))
            value += step
    cv2.addWeighted(lines, .45, tile, .55, 0, tile)
    for text, where in marks:
        focus.outlined(tile, text, where, .45, (0, 255, 255))


def picture(folder, frame, zoom=None):
    """Left: the drawing with a coordinate grid. Right: the same with the present
    rig (magenta left, cyan right). Below: the drawings before and after it.
    zoom: (x1, y1, x2, y2) of the source to look closer at."""
    data = json.loads((folder / "rig.json").read_text(encoding="utf-8"))
    found = drawings(folder)
    frames, width, height = data["frames"], data["width"], data["height"]
    if not 0 <= frame < len(frames):
        raise ValueError("The frame is outside the video.")
    bounds = shot_bounds(data)
    shot = bisect_right(bounds, frame) - 1
    near = max(1, round(data["fps"] * .2))
    around = frames[max(bounds[shot], frame - near):min(bounds[shot + 1], frame + near + 1)]
    crop = box_of(around, width, height)
    if zoom is not None:
        x1, y1, x2, y2 = zoom
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and min(x2 - x1, y2 - y1) >= 16):
            raise ValueError("The zoom box is not valid.")
        crop = zoom
    groups = found["drawings"]
    held = drawing_of(frame, groups)
    before = drawing_of(held.start - 1, groups).start if held.start > bounds[shot] else None
    after = held.stop if held.stop < bounds[shot + 1] else None
    images = {}
    capture = cv2.VideoCapture(str(folder / "preview.mp4"))
    try:
        for index in sorted({frame, *(key for key in (before, after) if key is not None)}):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, images[index] = capture.read()
            if not ok:
                raise ValueError("Could not read the frame.")
    finally:
        capture.release()

    def tile(index, tall):
        x1, y1, x2, y2 = crop
        scale = min(tall / (y2 - y1), 1.5 * tall / (x2 - x1))
        size = (round((x2 - x1) * scale), round((y2 - y1) * scale))
        return cv2.resize(images[index][y1:y2, x1:x2], size, interpolation=cv2.INTER_CUBIC), scale

    plain, scale = tile(frame, TILE_HEIGHT)
    rigged = plain.copy()
    _grid(plain, crop[:2], scale)
    _grid(rigged, crop[:2], scale)
    now = shown.read(folder / "rig.json")[1]
    shown.skeleton(rigged, (*crop[:2], 1 / scale), data, now, frame)
    top = np.hstack([plain, np.zeros((plain.shape[0], 8, 3), np.uint8), rigged])
    focus.outlined(top, f"frame {frame}", (10, top.shape[0] - 12), .8, (0, 255, 255), 2)
    strip = np.zeros((NEIGHBOUR_HEIGHT, top.shape[1], 3), np.uint8)
    for column, (label, key) in enumerate((("before", before), ("after", after))):
        if key is None:
            continue
        small, factor = tile(key, NEIGHBOUR_HEIGHT)
        shown.skeleton(small, (*crop[:2], 1 / factor), data, now, key)
        small = small[:, :top.shape[1] // 2]
        cv2.putText(small, f"{label} {key}", (6, 20), 0, .6, (0, 255, 255), 2)
        x = column * (top.shape[1] // 2)
        strip[:small.shape[0], x:x + small.shape[1]] = small
    return np.vstack([top, strip])

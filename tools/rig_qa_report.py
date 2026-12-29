"""What a person looks at: the contact sheets and the report of rig_qa."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from clip2rig import focus
from tools import rig_qa_pins
from tools.rig_qa_common import frame_label, frames_label, spans

SEVERITY = {"high": 3, "medium": 2, "low": 1}
TILE_WIDTH, TILES_PER_SECOND, COLUMNS, ROWS = 480, 2, 4, 5
COLOURS = [(0, 255, 0), (0, 255, 255), (255, 128, 0), (255, 0, 255),
           (255, 255, 0), (0, 128, 255), (255, 255, 255), (128, 0, 255)]
OWNERS = {"rig": "skeleton", "camera": "camera", "integration": "pairing", "unclear": "unclear"}
STRIP_FRAMES, STRIP_WIDTH, TRAIL = 8, 480, 6
BOX_COLOUR = (0, 0, 255)     # a detector box, beside the rigs' bones
STRIP_ROWS = 60              # of one grouped item; its places are in order of concern
TRAIL_JOINTS = ("hips", "wrist_L", "wrist_R", "ankle_L", "ankle_R")
CHECK_NAMES = {
    "readers_disagree": "Joint readers disagree", "cast": "No list of people yet",
    "missing_character": "Someone on the list is missing", "mismatch": "Video/rig/camera do not match",
    "cut_mismatch": "Cuts do not match", "foot_slide": "Foot slides in space",
    "world_jump": "Person jumps in space", "reprojection": "Reprojection is off the picture",
    "camera_drift": "Camera drifts against the background",
    "camera_unmeasured": "Camera not measured",
    "flow_unmeasured": "Arms/legs not checked against the picture", "foot_unmeasured": "Foot slide not checked",
    "wrong_person": "Skeleton on another person", "identity_unsure": "Person may have swapped (dressed alike)",
    "duplicate": "Two skeletons on one person",
    "two_on_body": "Two skeletons on the same person", "body_unmeasured": "Two on one person not checked", "off_body": "Skeleton off the person",
    "mask_unmeasured": "Rebuilt skeleton not checked", "extra_people": "Other people on the picture",
    "unmeasured": "Skeleton shown with no joint measured", "lost_measured": "Measured but skeleton hidden",
    "root_jump": "Body jumps suddenly", "limb_jump": "Arm/leg jumps suddenly",
    "size_jump": "Size jumps suddenly", "flow_mismatch": "Arm/leg moves unlike the picture", "flicker_on": "Skeleton flashes on", "flicker_off": "Skeleton flashes off",
    "swap": "Left/right swapped", "person_without_rig": "A person without a skeleton",
    "rig_without_person": "A skeleton with nobody under it",
    "detector_blind": "Person detector sees nobody in the video",
    "people_unmatched": "No skeleton matches the detected people",
    "held_over": "Held skeleton covers another person", "camera_jump": "Camera jerks within a shot",
    "camera_halved": "Camera solved while the GPU was full",
    "camera_roll": "Camera tilt needs a look"}


def decode(video, start, wanted):
    """Yield (index, frame) for the sorted wanted indices of one chunk."""
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    index = start
    for target in wanted:
        while index < target and capture.grab():
            index += 1
        ok, frame = capture.read()
        if not ok:
            break
        index += 1
        yield target, frame
    capture.release()


def pick_tiles(found, count, fps):
    """Two tiles a second. Within its half second a tile shows the frame with
    the worst findings, so a fault is not skipped by the sampling."""
    weight = np.zeros(count)
    for item in found:
        for start, end in spans(item):
            weight[start:end + 1] += SEVERITY[item["severity"]] ** 2
    edges = np.unique(np.r_[np.round(np.arange(0, count, fps / TILES_PER_SECOND)).astype(int), count])
    return [int(a + np.argmax(weight[a:b])) for a, b in zip(edges[:-1], edges[1:])]


def draw_tile(frame, t, characters, ratio, found):
    height = round(TILE_WIDTH * frame.shape[0] / frame.shape[1])
    zoom = TILE_WIDTH / frame.shape[1]
    tile = cv2.resize(frame, (TILE_WIDTH, height), interpolation=cv2.INTER_AREA)
    for character in characters:
        if not character.shown[t]:
            continue
        colour = COLOURS[character.index % len(COLOURS)]
        points = (character.xy[t] * ratio * zoom).round().astype(int)
        for a, b in character.bones:
            cv2.line(tile, tuple(points[a]), tuple(points[b]), colour, 2, cv2.LINE_AA)
        # White dots mark the character's own left side, so swaps can be seen.
        for name, point in zip(character.names, points):
            cv2.circle(tile, tuple(point), 2, (255, 255, 255) if name.endswith("_L") else colour, -1, cv2.LINE_AA)
        head = points[character.names.index("head")] if "head" in character.names else points[0]
        anchor = (int(np.clip(head[0] - 8, 0, TILE_WIDTH - 24)), int(np.clip(head[1] - 8, 30, height - 4)))
        focus.outlined(tile, character.id, anchor, .55, colour)
    here = [item for item in found if any(a <= t <= b for a, b in spans(item))]
    cv2.rectangle(tile, (0, 0), (TILE_WIDTH, 20), (0, 0, 0), -1)
    codes = " ".join(sorted({f"{item['check'][:9]}:{item['person']}" for item in here}))
    cv2.putText(tile, f"{frame_label(t)} {codes}"[:70], (5, 15), 0, .42, (255, 255, 255), 1, cv2.LINE_AA)
    if here:
        cv2.rectangle(tile, (2, 2), (TILE_WIDTH - 3, height - 3), (0, 0, 255), 4)
    return tile


def sheet_job(job):
    video, out, number, wanted, characters, ratio, found = job
    tiles = [draw_tile(frame, t, characters, ratio, found) for t, frame in decode(video, wanted[0], wanted)]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLUMNS)
    rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    path = Path(out) / f"sheet_{number:02d}.jpg"
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path.name


def confirmed_lines(found):
    """The faults a reviewer confirmed; a clip with any of them is not sent."""
    faults = [{**i, **part} for i in found for part in i.get("ranges", [i])
              if part.get("review", {}).get("decision") == "confirmed"]
    if not faults:
        return []
    return ["", "## Confirmed faults", "",
            *[f"- {i['check']}, {i['person']}, frame {frames_label(i)}: {i['review']['reason']}" for i in faults]]


def write_markdown(report, path):
    status = {"PASS": "PASS", "FAIL": "FAIL", "LOOK": "LOOK", "NOT_CHECKED": "NOT CHECKED",
              "NOT_APPLICABLE": "NOT APPLICABLE"}
    reviewed = report["review"]
    lines = ["# Skeleton check report", "", f"**Verdict: {report['verdict']}**", "",
             *([report["unchecked"], ""] if report.get("unchecked") else []),
             f"{reviewed['open']} items left to look at by eye, {reviewed['confirmed']} confirmed faults. "
             f"May be sent to the project owner: {'yes' if reviewed['sendable'] else 'not yet'}."]
    if reviewed["note"]:
        lines.append(reviewed["note"])
    lines += confirmed_lines(report["findings"])
    if not report["cast"]:
        lines.append("No list of people yet: people coverage is for reference only, who needs a skeleton is not decided.")
    lines += ["", "| Criterion | Result | Passes when | Detail |", "|---|---|---|---|",
              *[f"| {name} | {status[c['status']]} | {c['rule']} | {c['detail']} |"
                for name, c in report["checks"].items()], "",
              f"Video: {report['video']}", f"Frames: {report['frames']} ({report['fps']:.3f} fps)",
              f"Characters: {', '.join(f'{i} = {n}' for i, n in report['characters'].items())}", "",
              "No fault reported by the machine does not mean it is right.", "", "## High and medium stretches", "",
              "| Frame | Person | Fault | Severity | Owner | Reviewed |", "|---|---|---|---|---|---|"]
    names = {"high": "high", "medium": "medium"}
    for item in report["findings"]:
        if item["severity"] in names:
            note = f" ({item['note']})" if item.get("note") else ""
            decided = item.get("review")
            decided = f"{decided['decision']}: {decided['reason']}" if decided else ""
            lines.append(f"| {frames_label(item)} | {item['person']} | {CHECK_NAMES[item['check']]}{note} "
                         f"| {names[item['severity']]} | {OWNERS[item['owner']]} | {decided} |")
    camera = report["camera"]
    lines += ["", "## Camera", ""]
    if camera["present"]:
        lines += [f"Shot kind/confidence: {camera['by_kind']}",
                  f"Share of frames with valid=false: {camera['invalid_share']:.1%}",
                  f"Frames with no camera path: {camera['frames_without_camera']}"]
    else:
        lines.append("The document has no camera.")
    lines += ["", "## Pictures", ""] + [f"- {name}" for name in report["sheets"]]
    lines += [f"- {s['file']}: {s['check']} {s['person']} frame {frames_label(s)}" for s in report["strips"]]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def asks_only(item):
    """A question or "not checked": it shows no fault of its own."""
    return item["check"] in ("identity_unsure", "detector_blind") or item["check"].endswith("_unmeasured")


def pick_strips(found, limit):
    """The findings worth a close look. First the worst of every kind, so no kind
    goes without a picture because another has many; then the rest by severity,
    in turns over the kinds. Within that, faults before questions."""
    wanted = [i for i in found if i["severity"] != "low" and i["check"] not in ("cast", "missing_character", "mismatch")
              and "review" not in i]
    wanted.sort(key=lambda i: (-SEVERITY[i["severity"]], asks_only(i), i["start"]))
    seen, ranked = Counter(), []
    for n, item in enumerate(wanted):
        turn = seen[item["check"]]
        seen[item["check"]] += 1
        ranked.append(((turn > 0, -SEVERITY[item["severity"]], asks_only(item), turn, n), item))
    ordered = [item for _key, item in sorted(ranked, key=lambda pair: pair[0])]
    # A drift finding cannot be judged without its pins: those past the limit are
    # added to it, never in another's place.
    return ordered[:limit] + [i for i in ordered[limit:] if i["check"] == "camera_drift"]


def strip_job(job):
    """Consecutive frames around one finding with a short trail of the joints;
    for a grouped finding one row per place, in its order."""
    video, out, number, item, characters, ratio, count, pin = job
    if pin is not None:
        shot, size, fixed = pin
        boxes = [np.r_[p.min(0), p.max(0)] for p in (c.xy[item["start"]] * ratio for c in characters
                                                    if c.shown[item["start"]])]
        made = rig_qa_pins.strip(decode, (video, out, number, item, shot, boxes, size, count, fixed))
        if made:
            return made
    if "ranges" in item:
        rows = []
        for n, part in enumerate(item["ranges"][:STRIP_ROWS], 1):
            row = _row(video, {**item, **part}, characters, ratio, count,
                       f"{n}. {part['start']}-{part['end']}")
            rows.append(np.hstack([cv2.resize(tile, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                                   for tile in row]))
        width = max(r.shape[1] for r in rows)
        sheet = np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows])
        path = Path(out) / f"strip_{number:02d}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return {"file": path.name, "check": item["check"], "person": item["person"], "start": item["start"],
                "end": item["end"]}
    tiles = _row(video, item, characters, ratio, count)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    path = Path(out) / f"strip_{number:02d}.jpg"
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    return {"file": path.name, "check": item["check"], "person": item["person"], "start": item["start"],
            "end": item["end"]}


def _row(video, item, characters, ratio, count, label=""):
    """STRIP_FRAMES tiles around one range."""
    middle = (item["start"] + item["end"]) // 2 if item["end"] - item["start"] < STRIP_FRAMES else item["start"] + 2
    first = max(0, min(middle - STRIP_FRAMES // 2, count - STRIP_FRAMES))
    wanted = list(range(first, min(count, first + STRIP_FRAMES)))
    if item["check"] == "identity_unsure":     # before, during and after, not 8 frames in a row
        around = np.linspace(item["start"] - STRIP_FRAMES, item["end"] + STRIP_FRAMES, STRIP_FRAMES)
        wanted = sorted({int(t) for t in np.clip(np.round(around), 0, count - 1)})
    boxes = dict(item.get("boxes", ()))
    if boxes:                      # the detector's sample frames, with what it saw
        wanted = sorted(boxes)
    people = [c for c in characters if c.id in item["person"].split("+")] or characters
    points = [c.xy[t] * ratio for c in people for t in wanted if c.shown[t]]
    if item["check"] in ("people_unmatched", "extra_people", "person_without_rig"):
        points = []             # the whole picture: the person seen may be far from every rig
    tiles = []
    for t, frame in decode(video, wanted[0], wanted):
        height, width = frame.shape[:2]
        low, high = (np.min(points, axis=(0, 1)), np.max(points, axis=(0, 1))) if points else ((0, 0), (width, height))
        margin = .3 * max(high[0] - low[0], high[1] - low[1])
        x0, y0 = (max(0, int(v - margin)) for v in low)
        x1, y1 = min(width, int(high[0] + margin) + 1), min(height, int(high[1] + margin) + 1)
        if x1 - x0 < 32 or y1 - y0 < 32:
            x0, y0, x1, y1 = 0, 0, width, height
        picture = frame.copy()
        for c in characters:
            if not c.shown[t]:
                continue
            colour, now = COLOURS[c.index % len(COLOURS)], (c.xy[t] * ratio).astype(int)
            for a, b in c.bones:
                cv2.line(picture, tuple(now[a]), tuple(now[b]), colour, 2, cv2.LINE_AA)
            for name in TRAIL_JOINTS:
                if name in c.names:
                    trail = c.xy[max(0, t - TRAIL):t + 1, c.names.index(name)] * ratio
                    cv2.polylines(picture, [trail.astype(int)], False, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.circle(picture, tuple(trail[-1].astype(int)), 4, colour, -1, cv2.LINE_AA)
        for x, y, right, bottom in boxes.get(t, ()):
            cv2.rectangle(picture, (x, y), (right, bottom), BOX_COLOUR, 2)
        crop = picture[y0:y1, x0:x1]
        zoom = min(STRIP_WIDTH / crop.shape[1], STRIP_WIDTH / crop.shape[0])
        small = cv2.resize(crop, None, fx=zoom, fy=zoom)
        tile = np.zeros((STRIP_WIDTH + 22, STRIP_WIDTH, 3), np.uint8)
        tile[22:22 + small.shape[0], :small.shape[1]] = small
        inside = item["start"] <= t <= item["end"]
        cv2.putText(tile, f"{label} {frame_label(t)} {item['check']}:{item['person']}".strip(), (4, 16), 0, .7 if label else .45,
                    (0, 0, 255) if inside else (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if label:                      # a row keeps its width where the video ends
        tiles += [np.zeros_like(tiles[0])] * (STRIP_FRAMES - len(tiles))
    return tiles

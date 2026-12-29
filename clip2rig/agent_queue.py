"""What an AI agent still has to decide, in one picture and one answer.

The agent is only asked about holes where the subject may be on screen but has
no rig and an anchor can bring it back: runs of untracked frames long enough to
matter. Everything else is left to the pipeline:

- runs shorter than MIN_RUN_SECONDS: automatic recovery and hardening;
- frames with a subject box but rejected joints: an anchor cannot fix them;
- frames the tracker marked out of view, or holes where nobody is detected and
  that are too short to be worth a look: skipped without asking;
- holes the agent already answered "skip" for: remembered between rounds.

The answer maps tile ids to a choice, e.g. {"t1": 2, "t2": "skip", "c1": "ok"}.
"""

from collections import Counter
from contextlib import nullcontext
from itertools import groupby
import json
from threading import Lock

import cv2
import numpy as np

from clip2rig import atomic, picture, shown
from clip2rig.job_cache import AUTOMATIC, trust
from clip2rig.motion import guess
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.tracking.memory import borrows_models, request_detector
from clip2rig import focus
from clip2rig.focus import subject_box
from clip2rig.pipeline import MODELS, cleaned_motion
from clip2rig.review import frame_labels, person_boxes, read_json
from clip2rig.tracking.detectors import read_frame

ASK_LABELS = ("unconfirmed", "lost_track")
MIN_RUN_SECONDS = .3      # shorter holes are filled by recovery and hardening
LOOK_SECONDS = 1.         # a hole with no detection is shown only if this long
MIN_PERSON = .04          # smallest person box worth anchoring, share of frame height
MAX_HOLES_CHECKED = 16
MAX_PICKS = 6
MAX_LOOKS = 3
MAX_CHECKS = 2
MAX_ROUNDS = 2
SKIP_OVERLAP = .5
STATE_FILE = "agent.json"
SHEET_FILE = "agent.jpg"
QUEUE_FORMAT = 2        # several sheets, and points that name their picture


def sheet_file(number):
    return SHEET_FILE if number == 1 else f"agent-{number}.jpg"


def holes(labels, cuts, fps, skips=()):
    """Runs of untracked frames worth asking about, longest first."""
    found = []
    for start, end in zip(cuts, cuts[1:]):
        begin = start
        for reason, group in groupby(labels[start:end]):
            length = sum(1 for _ in group)
            stop = begin + length
            if reason in ASK_LABELS and length >= fps * MIN_RUN_SECONDS and not skipped(begin, stop, skips):
                found.append({"start": begin, "end": stop, "reason": reason})
            begin = stop
    found.sort(key=lambda hole: (-(hole["end"] - hole["start"]), hole["start"]))
    return found


def skipped(start, end, skips):
    length = max(1, end - start)
    return any(min(end, b) - max(start, a) >= length * SKIP_OVERLAP for a, b in skips)


def samples(start, end):
    span = end - start
    return sorted({start + span // 4, start + span // 2, start + 3 * span // 4})


def label(ident, frame, fps, frames=None):
    """"frame 342 (11.4 s), 4.3 s missing": when the picture is, and how long the hole is."""
    missing = "" if frames is None else f", {frames / fps:.1f} s missing"
    return f"{ident} · frame {frame} ({frame / fps:.1f} s){missing}"


def draw_boxes(items=(), joints=None, bones=(), guessed=()):
    """What to draw on the large part of a tile: the rig, and the numbered person boxes."""
    def draw(picture, window, clear=50):
        left, top, scale = window
        if joints:
            for a, b in bones:
                if "missing" in (joints[a]["status"], joints[b]["status"]):
                    continue
                p = [(joints[n]["x"] - left) / scale for n in (a, b)]
                q = [(joints[n]["y"] - top) / scale for n in (a, b)]
                shown.bone(picture, (p[0], q[0]), (p[1], q[1]), (255, 0, 255), 2, b in guessed)
        for item in items:
            x1, y1, x2, y2 = ((v - o) / scale for v, o in zip(item["box"], (left, top, left, top)))
            cv2.rectangle(picture, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(picture, str(item["index"]), (int(x1) + 3, max(clear + 26, int(y1) - 5)), 0, 1., (0, 255, 0), 2)
    return draw


def load_state(folder):
    path = folder / STATE_FILE
    return read_json(path) if path.is_file() else {"skips": [], "confirmed": [], "rounds": 0, "history": []}


def save_state(folder, state):
    atomic.write_text(folder / STATE_FILE, json.dumps(state, ensure_ascii=False))


def _found(folder, anchors, smooth, detector, state):
    """(queue, tiles of the sheets) of the rig as it is, with what was answered in state."""
    raw = read_json(folder / "rig.json")
    clean = cleaned_motion(raw, smooth)
    width, height, fps = raw["width"], raw["height"], float(raw["fps"])
    count = len(raw["frames"])
    cuts = [0, *raw.get("cuts", []), count]
    labels = frame_labels(raw, clean)
    visible = round(labels.count("visible") / max(1, count), 4)
    capture = cv2.VideoCapture(str(folder / "preview.mp4"))
    tasks, tiles, skipped_empty = [], [], 0
    try:
        area = picture.area(folder / "preview.mp4")
        with nullcontext(detector) if detector else request_detector(MODELS) as detector:
            reference = reference_tile(capture, raw, clean, anchors, width, height)
            if reference is not None:
                tiles.append(reference)
            picks = looks = 0
            for hole in holes(labels, cuts, fps, state["skips"])[:MAX_HOLES_CHECKED]:
                best = None
                for frame in samples(hole["start"], hole["end"]):
                    image = read_frame(capture, frame)
                    items = person_boxes(detector, image, height * MIN_PERSON, area)
                    if items and (best is None or max(i["score"] for i in items) > max(i["score"] for i in best[2])):
                        best = (frame, image, items)
                seconds = round((hole["end"] - hole["start"]) / fps, 2)
                base = {"start": hole["start"], "end": hole["end"], "seconds": seconds}
                if best and picks < MAX_PICKS:
                    frame, image, items = best
                    task = {**base, "id": f"t{len(tasks) + 1}", "kind": "pick", "frame": frame,
                            "candidates": [{"index": i["index"], "box": i["box"]} for i in items]}
                    picks += 1
                elif not best and hole["end"] - hole["start"] >= fps * LOOK_SECONDS and looks < MAX_LOOKS:
                    frame = samples(hole["start"], hole["end"])[1]
                    image = read_frame(capture, frame)
                    items = []
                    task = {**base, "id": f"t{len(tasks) + 1}", "kind": "look", "frame": frame,
                            "candidates": []}
                    looks += 1
                else:
                    skipped_empty += not best
                    continue
                seen = focus.last_seen(clean["frames"], cuts, frame, width, height)
                if task["kind"] == "look":
                    # the point may be anywhere the person could have gone: the whole frame
                    drawn, task["window"], task["size"] = focus.tile(
                        image, [[0, 0, width, height]], label(task["id"], frame, fps, hole["end"] - hole["start"]),
                        seen)
                else:
                    drawn, task["window"], task["size"] = focus.tile(
                        image, [i["box"] for i in items], label(task["id"], frame, fps, hole["end"] - hole["start"]),
                        seen, draw_boxes(items))
                tasks.append(task)
                tiles.append(drawn)
            checks = []
            for anchor in identity_candidates(anchors, state["confirmed"], None):
                if len(checks) == MAX_CHECKS:
                    break
                # "is the rig on the subject" is asked where there is a rig to look at
                frame = focus.nearest_shown(clean["frames"], cuts[:-1], anchor["frame"])
                if frame is None:
                    continue
                image = read_frame(capture, frame)
                items = person_boxes(detector, image, height * MIN_PERSON, area)
                box = subject_box(clean["frames"][frame]["joints"], width, height)
                check = {"id": f"c{len(checks) + 1}", "kind": "check", "anchor": anchor["frame"], "frame": frame,
                         "candidates": [{"index": i["index"], "box": i["box"]} for i in items]}
                drawn, check["window"], check["size"] = focus.tile(
                    image, [*([box] if box else []), *[i["box"] for i in items]],
                    label(check["id"], frame, fps) + ", rig on the right person?",
                    draw=draw_boxes(items, clean["frames"][frame]["joints"] if box else None, raw["bones"],
                                    clean["frames"][frame].get(guess.FIELD, ())))
                checks.append(check)
                tiles.append(drawn)
            del detector          # a waiting job may start now
    finally:
        capture.release()
    rounds = state["rounds"]
    queue = {"format": QUEUE_FORMAT, "visible_ratio": visible, "round": rounds, "history": state["history"],
             "tasks": tasks, "checks": checks, "skipped_without_people": skipped_empty,
             "missing": {why: n for why, n in Counter(labels).items() if why != "visible"},
             "skips_remembered": len(state["skips"]),
             "stop": rounds >= MAX_ROUNDS or not (tasks or checks),
             "reference": reference is not None}
    return queue, tiles


@borrows_models
def build(folder, anchors, smooth=DEFAULT_SMOOTH, detector=None):
    """Find what to ask, draw the sheets to folder/agent.jpg, agent-2.jpg ..., return the queue.
    detector: the queue worker's own; a request borrows one.

    An answer given while the video is being looked at is not lost: the state is read
    again before it is written, and the queue made again with it."""
    for attempt in range(3):
        state = load_state(folder)
        made = (folder / "rig.json").stat().st_mtime
        queue, tiles = _found(folder, anchors, smooth, detector, state)
        sheets, places = focus.sheets(tiles)
        items = [*queue["tasks"], *queue["checks"]]
        for item, (sheet, x, y) in zip(items, places[int(bool(queue.get("reference"))):]):
            item["sheet"], item["origin"] = sheet + 1, [x, y]
        queue["sheets"] = [[sheet.shape[1], sheet.shape[0]] for sheet in sheets]
        with _saving:
            now = load_state(folder)
            answered = [{k: s.get(k) for k in ("skips", "confirmed", "rounds")} for s in (state, now)]
            busy = answered[0] != answered[1]
            if busy and attempt < 2:
                continue
            if busy and "queue" in now:
                return now["queue"]     # somebody else's, newer: its pictures are the ones on disk
            _write_sheets(folder, sheets)
            if busy:
                return queue        # still being answered: not kept, so the next look makes it anew
            save_state(folder, {**now, "queue": queue, "rig_mtime": made})
        return queue


def _write_sheets(folder, sheets):
    """The pictures of one queue in place of the last one's. Under _saving, as the queue is."""
    for old in folder.glob("agent-*.jpg"):
        old.unlink()
    (folder / SHEET_FILE).unlink(missing_ok=True)
    for number, sheet in enumerate(sheets, 1):
        atomic.write_bytes(folder / sheet_file(number), cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())


def read_sheet(folder, number):
    """The bytes of sheet `number`, or None; never one half replaced."""
    with _saving:
        path = folder / sheet_file(number)
        return path.read_bytes() if path.is_file() else None


def identity_candidates(anchors, confirmed, limit=MAX_CHECKS):
    automatic = [a for a in anchors if a.get("auto") and not a.get("main") and a["frame"] not in confirmed]
    automatic.sort(key=lambda anchor: -anchor.get("match", 0.))
    return automatic[:limit]


def reference_tile(capture, raw, clean, anchors, width, height):
    """The subject as the most trusted anchor defines it, to compare against;
    among the app's own, the main one."""
    chosen = max(anchors, key=lambda a: (trust(a), trust(a) == AUTOMATIC and bool(a.get("main"))), default=None)
    if chosen is None:
        return None
    frame = chosen["frame"]
    joints = clean["frames"][frame]["joints"]
    box = chosen.get("box") or subject_box(joints, width, height)
    if box is None:
        return None
    return focus.tile(read_frame(capture, frame), [box], f"REF · frame {frame}, person",
                      draw=draw_boxes(joints=joints, bones=raw["bones"],
                                      guessed=clean["frames"][frame].get(guess.FIELD, ())))[0]


def cached(folder):
    """The last queue if the rig has not changed since it was built."""
    with _saving:       # not between a queue and its pictures while they are being replaced
        state = load_state(folder)
        rig = folder / "rig.json"
        drawn = state.get("queue", {}).get("format") == QUEUE_FORMAT     # an older picture reads other points
        if drawn and rig.is_file() and state.get("rig_mtime") == rig.stat().st_mtime and all(
                (folder / sheet_file(n)).is_file() for n in range(1, len(state["queue"].get("sheets", ())) + 1)):
            return state["queue"]
        return None


def resolve(queue, answers, width, height):
    """Turn {"t1": 2, "t2": "skip", "t3": {"point": [x, y], "size": [w, h]}, "c1": "ok"} into new anchors,
    skip ranges and confirmed anchor frames. A point of a look tile is in pixels of its large picture, whose
    size the answer names: one measured on another picture is refused, never placed elsewhere."""
    if not isinstance(answers, dict) or not answers:
        raise ValueError("Answer at least one item, for example {\"t1\": 0, \"t2\": \"skip\"}.")
    items = {item["id"]: item for item in [*queue["tasks"], *queue["checks"]]}
    anchors, skips, confirmed = [], [], []
    for key, answer in answers.items():
        item = items.get(key)
        if item is None:
            raise ValueError(f"There is no item {key} in the current queue.")
        frame = item["frame"]
        if answer == "skip" and item["kind"] != "check":
            skips.append([item["start"], item["end"]])
        elif answer == "ok" and item["kind"] == "check":
            confirmed.append(item.get("anchor", frame))
        elif answer == "wrong" and item["kind"] == "check":
            continue        # replaced() says which anchor goes; no place is named
        elif type(answer) is int:
            boxes = {c["index"]: c["box"] for c in item["candidates"]}
            if answer not in boxes:
                raise ValueError(f"Item {key} has no box number {answer}.")
            box = boxes[answer]
            anchors.append({"frame": frame, "points": [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]], "box": box})
        elif item["kind"] == "look" and isinstance(answer, (list, dict)):
            left, top, scale = item["window"]
            wide, high = item["size"]
            point = answer.get("point") if isinstance(answer, dict) else None
            if (not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) for v in point)
                    or answer.get("size") != [wide, high]):
                raise ValueError(f"Item {key}: answer a point as {{\"point\": [x, y], \"size\": [{wide}, {high}]}}, with x y "
                                 f"in pixels on the item's large picture of {wide}×{high} (from the `at` corner on the sheet).")
            x, y = left + point[0] * scale, top + point[1] * scale
            if not (0 <= point[0] < wide and 0 <= point[1] < high and 0 <= x < width and 0 <= y < height):
                raise ValueError(f"The point of item {key} must be inside the item's large picture, {wide}×{high}.")
            anchors.append({"frame": frame, "points": [[round(x, 1), round(y, 1)]]})
        else:
            raise ValueError(f"The answer for item {key} is not valid: a box number, \"skip\""
                             f"{', {{\"point\", \"size\"}}' if item['kind'] == 'look' else ''}{', \"ok\" or \"wrong\"' if item['kind'] == 'check' else ''}.")
    return anchors, skips, confirmed


_saving = Lock()      # who reads the state and writes it and the pictures again


def replaced(queue, answers):
    """The frames of the anchors a resolved answer takes away: a check answered "wrong" (the rig is on somebody
    else), or with a box on another frame than the anchor's, which then stands in its place."""
    checks = {item["id"]: item for item in queue.get("checks", [])}
    return sorted({item.get("anchor", item["frame"]) for key, item in checks.items()
                   if (answer := dict(answers or {}).get(key)) == "wrong"
                   or type(answer) is int and item.get("anchor", item["frame"]) != item["frame"]})


def record(folder, skips, confirmed, ran, visible):
    """Remember skips and confirmations; count a round when tracking re-runs."""
    with _saving:
        return _record(folder, skips, confirmed, ran, visible)


def _record(folder, skips, confirmed, ran, visible):
    state = load_state(folder)
    state["skips"] = [*state["skips"], *skips]
    state["confirmed"] = sorted({*state["confirmed"], *confirmed})
    if ran:
        state["rounds"] += 1
        state["history"] = [*state["history"], visible]
    state.pop("queue", None)
    save_state(folder, state)
    return state


def anchors_for_round(existing, added):
    """Anchors for the next run: every anchor of this run, automatic ones included,
    plus the new ones (a new anchor replaces one in the same frame, which is how
    a wrong automatic anchor is corrected). Keeping them all keeps the previous
    track reusable, so a round can only add frames, never lose shots that the
    automatic search would fail to find a second time."""
    kept = {a["frame"]: {k: a[k] for k in ("frame", "points", "box") if k in a} for a in existing}
    kept.update({a["frame"]: a for a in added})
    return [kept[frame] for frame in sorted(kept)]

"""What to look at while posing a stretch: the drawings of the range large, two drawings nobody
touched on each side, each with the rig as it is served (cleaned, as film and exports draw it) and
the size of its trunk. Coordinates are those of the video; the grid is labelled with them.

No picture is longer than LONGEST on either side: a viewer shrinks a longer one, and then people are
small and what is read off the picture is wrong."""

from bisect import bisect_right
import json
import math

import cv2
import numpy as np
from PIL import ImageFont

from clip2rig import focus, jumps, shown, worklist
from clip2rig.interchange import place
from clip2rig.pose.corrections import load, looked_at, reading_path

NEIGHBOURS = 2
MOST = 24               # drawings of one range
LONGEST = 1568          # pixels, either side of a picture
GAP = 8
TEXT = 18
BAR = 2 * (TEXT + 8)    # the bar above a picture that carries its label
DETAIL = (780, 820)     # largest width and height of one half of a drawing's picture
STRIP = (520, 400)      # largest width and height of the drawing before, and of the one after
TALL_STRIP = (520, 520)     # the same below halves side by side, which leave the height for it
# The same for halves lying one above the other: two of them, the strip and their bars fit LONGEST.
STACKED = (LONGEST, (LONGEST - 3 * BAR - 2 * GAP - STRIP[1]) // 2)
CELL = (780, 724)       # one tile of an overview page
PER_PAGE = 4
ROLES = {"untouched": "UNTOUCHED", "to answer": "to answer", "answered": "answered"}


def advice(folder, frames):
    """The jump report of the stretches holding `frames`, as the job is now."""
    data, now = shown.read(folder / "rig.json")
    seen = looked_at(load(folder)["points"], worklist.drawings(folder)["drawings"])
    return jumps.report(now, data, shown.read(reading_path(folder))[1], frames, seen)


def trunk(joints):
    """Pixel sizes, and how far the neck sits above the shoulder line, in torso lengths."""
    found = jumps.sizes(joints)
    (sx, sy) = jumps.middle(joints, "left_shoulder", "right_shoulder")
    (hx, hy) = jumps.middle(joints, "left_hip", "right_hip")
    torso = max(1e-6, found["torso"])
    nx, ny = jumps.point(joints, "neck")
    above = ((nx - sx) * (sx - hx) + (ny - sy) * (sy - hy)) / torso ** 2
    return {**{key: round(value) for key, value in found.items()}, "neck_above_shoulders": round(above, 2),
            **jumps.proportions(found), "contradicts": jumps.contradicts(found)}


def _window(data, now, frames, limits):
    """([w, h], [left, top, scale]) of the window of focus holding these frames, drawn as large as
    `limits` allows."""
    width, height = data["width"], data["height"]
    boxes = [box for box in (focus.subject_box(source["frames"][frame]["joints"], width, height)
                             for source in (data, now) for frame in frames) if box]
    (left, top, scale), (w, h) = focus.window(boxes, width, height)
    times = min(limits[0] / w, limits[1] / h)
    return [int(w * times), int(h * times)], [left, top, scale / times]


def layout(data, now, frame, limits):
    """([w, h], [left, top, scale]) of one drawing, without reading its picture: the window of focus,
    drawn as large as `limits` allows. A point (x, y) of the picture is (left + x*scale,
    top + y*scale) of the video."""
    if not 0 <= frame < len(data["frames"]):
        raise ValueError("The frame is outside the video.")
    return _window(data, now, [frame], limits)


def neighbours_of(folder, frame, data=None):
    """[first frame of the drawing before, of the one after] inside the shot of `frame`; None at its ends."""
    data = data or shown.read(folder / "rig.json")[0]
    groups = [tuple(group) for group in worklist.drawings(folder)["drawings"]]
    shots = worklist.shot_bounds(data)
    at = next(i for i, (first, stop) in enumerate(groups) if first <= frame < stop)
    low = max(bound for bound in shots if bound <= frame)
    high = min(bound for bound in shots if bound > frame)
    return [groups[i][0] if 0 <= i < len(groups) and low <= groups[i][0] < high else None
            for i in (at - 1, at + 1)]


def detail_plan(folder, data, now, frame):
    """([w, h] of a drawing's picture, paired, [w, h] and window of each half without its label bar,
    the strip below): the halves lie side by side or above each other, whichever draws the body
    larger. The strip holds the drawings before and after in one common window, so that what moved is
    seen: [(frame, [w, h], window, x)]."""
    beside, above = layout(data, now, frame, DETAIL), layout(data, now, frame, STACKED)
    paired = beside[1][2] <= above[1][2]       # fewer video pixels to one of the picture: drawn larger
    size, window = beside if paired else above
    whole = [2 * size[0] + GAP, size[1] + BAR] if paired else [size[0], 2 * (size[1] + BAR) + GAP]
    near = neighbours_of(folder, frame, data)
    strip, x = [], 0
    if any(index is not None for index in near):
        common = _window(data, now, [frame, *(i for i in near if i is not None)], TALL_STRIP if paired else STRIP)
        for index in near:
            if index is not None:
                strip.append((index, *common, x))
            x += common[0][0] + GAP
        whole = [max(whole[0], *(x + wide[0] for _i, wide, _w, x in strip)), whole[1] + GAP + common[0][1] + BAR]
    return whole, paired, size, window, strip


def split(folder, start, end):
    """[[start, end]] of the ranges to ask for one by one: at most MOST drawings each, together the range."""
    groups = [first for first, stop in worklist.drawings(folder)["drawings"] if stop > start and first < end]
    edges = [start, *groups[MOST::MOST], end]
    return [[a, b] for a, b in zip(edges, edges[1:])]


def plan(folder, start, end, points):
    """[{frame, held, role, far_side, trunk, size}] in time order: the drawings of frames start..end-1
    and up to NEIGHBOURS drawings without any correction before and after them, inside their shot."""
    data, now = shown.read(folder / "rig.json")
    count = len(data["frames"])
    if not 0 <= start < end <= count:
        raise ValueError(f"A frame range 0 <= start < end <= {count} is needed (end not included).")
    groups = [tuple(group) for group in worklist.drawings(folder)["drawings"]]
    inside = [(first, stop) for first, stop in groups if stop > start and first < end]
    if len(inside) > MOST:
        raise ValueError(f"This range has {len(inside)} drawings, at most {MOST}: split it.")
    asked = {entry["frame"] for entry in points}
    shots = worklist.shot_bounds(data)

    def done(group):
        return any(i in asked or jumps.corrected(data["frames"][i]) for i in range(*group))

    def usable(group):
        return not done(group) and all(source["frames"][group[0]].get("available", True) for source in (data, now))

    def beside(group, step):
        low = max(bound for bound in shots if bound <= group[0])
        high = min(bound for bound in shots if bound > group[0])
        found, at = [], groups.index(group) + step
        while 0 <= at < len(groups) and low <= groups[at][0] < high and len(found) < NEIGHBOURS:
            if usable(groups[at]):
                found.append(groups[at])
            at += step
        return found

    rows = [(group, "untouched") for group in beside(inside[0], -1)[::-1]]
    rows += [(group, "answered" if done(group) else "to answer") for group in inside]
    rows += [(group, "untouched") for group in beside(inside[-1], 1)]
    def shot(frame):
        at = bisect_right(shots, frame) - 1
        return [shots[at], shots[at + 1] - 1]

    drawn = place.visible_frames(now)
    return [{"frame": first, "held": [first, stop - 1], "shot": shot(first), "role": role, "far_side": shown.far_side(data["frames"][first]),
             "trunk": trunk(now["frames"][first]["joints"])
             if all(source["frames"][first].get("available", True) for source in (data, now)) else None,
             "kept": bool(drawn[first] and not all(source["frames"][first].get("available", True) for source in (data, now))),
             "size": detail_plan(folder, data, now, first)[0]}
            for (first, stop), role in rows]


def _image(folder, frame):
    capture = cv2.VideoCapture(str(folder / "preview.mp4"))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError("Could not read the frame.")
    return image


def _part(image, size, window):
    left, top, scale = window
    part = image[int(top):int(round(top + size[1] * scale)), int(left):int(round(left + size[0] * scale))]
    return cv2.resize(part, tuple(size), interpolation=cv2.INTER_CUBIC)


def title(frame, role, far, person=""):
    """Two short lines: one long one is cut off on a narrow picture."""
    return [f"frame {frame} · {ROLES[role]}", f"far side: {far}" + (f" · person: {person}" if person else "")]


def text_width(line):
    return ImageFont.truetype(focus.FONT, TEXT).getlength(line) + 12


def banner(part, lines):
    """part with its lines on a bar above it: a label on the picture would cover the body."""
    bar = np.zeros((BAR, part.shape[1], 3), np.uint8)
    for row, line in enumerate(lines):
        focus.write(bar, line, (6, 3 + row * (TEXT + 8)), TEXT)
    return np.vstack([bar, part])


def person(folder):
    """The job's name: who is posed, for a picture with several people."""
    try:
        return str(json.loads((folder / "meta.json").read_text(encoding="utf-8")).get("name") or "")[:40]
    except (OSError, ValueError):
        return ""


def bare(folder, frame, window, size):
    """The part of one frame a picture shows, with nothing drawn on it."""
    return _part(_image(folder, frame), size, window)


def _outline(part, window, now, frame):
    """A thin box round the person posed."""
    left, top, scale = window
    height, width = now["height"], now["width"]
    if box := focus.subject_box(now["frames"][frame]["joints"], width, height):
        x0, y0, x1, y1 = (int((v - o) / scale) for v, o in zip(box, (left, top, left, top)))
        cv2.rectangle(part, (x0, y0), (x1, y1), focus.WHOLE, 1)


def detail(folder, frame, role):
    """One drawing: with the grid alone, and with the grid and the served rig; below, the drawing before
    it and the one after it."""
    data, now = shown.read(folder / "rig.json")
    if not 0 <= frame < len(data["frames"]):
        raise ValueError("The frame is outside the video.")
    whole, paired, size, window, strip = detail_plan(folder, data, now, frame)
    plain = bare(folder, frame, window, size)
    rigged = plain.copy()
    for half in (plain, rigged):
        worklist._grid(half, window[:2], 1 / window[2])
    if shown.available(data, now, frame):
        _outline(plain, window, now, frame)
    shown.skeleton(rigged, window, data, now, frame)
    heading = title(frame, role, shown.far_side(data["frames"][frame]), person(folder))
    halves = [banner(plain, heading), banner(rigged, [heading[0], "skeleton as drawn"])]
    out = np.full((whole[1], whole[0], 3), focus.GAP, np.uint8)
    tall = size[1] + BAR
    for number, half in enumerate(halves):
        x, y = (number * (size[0] + GAP), 0) if paired else (0, number * (tall + GAP))
        out[y:y + tall, x:x + size[0]] = half
    for index, (w, h), common, x in strip:
        part = bare(folder, index, common, (w, h))
        worklist._grid(part, common[:2], 1 / common[2])
        shown.skeleton(part, common, data, now, index)
        mark = "before" if index < frame else "after"
        out[whole[1] - h - BAR:, x:x + w] = banner(part, [f"{mark}: frame {index}"])
    return out


def _page(data, now, rows, page):
    """(size, [(row, [w, h], window, [x, y])]) of one overview page: two tiles side by side."""
    chosen = rows[page * PER_PAGE:(page + 1) * PER_PAGE]
    if page < 0 or not chosen:
        raise ValueError("There is no such page.")
    places, y, wide = [], 0, 0
    for first in range(0, len(chosen), 2):
        x, tall = 0, 0
        for row in chosen[first:first + 2]:
            size, window = layout(data, now, row["frame"], CELL)
            places.append((row, size, window, [x, y]))
            x, tall = x + size[0] + GAP, max(tall, size[1] + BAR)
        wide, y = max(wide, x - GAP), y + tall + GAP
    return [wide, y - GAP], places


def pages(folder, rows):
    """[[w, h]] of the overview pages."""
    data, now = shown.read(folder / "rig.json")
    return [_page(data, now, rows, page)[0] for page in range((len(rows) + PER_PAGE - 1) // PER_PAGE)]


def overview(folder, rows, page):
    """One page of the sheet: drawings in time order, each with its served rig. rows: from plan()."""
    data, now = shown.read(folder / "rig.json")
    (width, height), places = _page(data, now, rows, page)
    out = np.full((height, width, 3), focus.GAP, np.uint8)
    for row, size, window, (x, y) in places:
        part = bare(folder, row["frame"], window, size)
        shown.skeleton(part, window, data, now, row["frame"])
        lines = title(row["frame"], row["role"], shown.far_side(data["frames"][row["frame"]]))
        out[y:y + size[1] + BAR, x:x + size[0]] = banner(part, lines)
    return out

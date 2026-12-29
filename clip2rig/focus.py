"""Pictures for an agent to answer from: large where the question is (where the person was last
seen and the people in view), with the whole frame small beside it."""

import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HEIGHT = 480            # of the large part, in pixels
MAX_WIDTH = 1280        # a very wide area is drawn lower than HEIGHT rather than wider
ASPECTS = (.75, 16 / 9)     # the area is widened or heightened into these, as far as the frame goes
MARGIN = .15            # around the boxes, share of their larger side
LEAST = 240             # frame pixels of height: less of the frame has no surroundings to judge by
INSET_W = 240           # the whole frame beside
GAP = 40                # the grey of everything that is not picture
SHEET_EDGE = 1568       # neither side of a sheet is longer,
SHEET_AREA = 1_150_000  # and it holds no more pixels: viewers shrink a larger picture, and clicks land wrong
SEARCH = 3              # where nobody is drawn, this many times the last box is shown
WHOLE, LAST = (0, 255, 255), (255, 0, 255)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def subject_box(joints, width, height):
    points = [(j["x"], j["y"]) for j in joints.values() if j["status"] != "missing"]
    if not points:
        return None
    xs, ys = zip(*points)
    pad = .15 * max(max(xs) - min(xs), max(ys) - min(ys), 20)
    return [max(0, min(xs) - pad), max(0, min(ys) - pad), min(width, max(xs) + pad), min(height, max(ys) + pad)]


def standing(joints):
    """Pixels from the highest joint of a rig to its lowest."""
    heights = [j["y"] for j in joints.values() if j["status"] != "missing"]
    return max(heights) - min(heights) if heights else 0


def last_seen(frames, cuts, frame, width, height):
    """The box of the rig at the nearest frame of this shot that shows it, before `frame` if there is one."""
    start = max(c for c in cuts if c <= frame)
    end = min((c for c in cuts if c > frame), default=len(frames))
    for index in (*range(frame, start - 1, -1), *range(frame + 1, end)):
        if frames[index].get("available", True):
            if box := subject_box(frames[index]["joints"], width, height):
                return box
    return None


def nearest_shown(frames, cuts, frame):
    """The frame of this shot nearest to `frame` that shows the rig (the earlier of two as near), or None."""
    start = max(c for c in cuts if c <= frame)
    end = min((c for c in cuts if c > frame), default=len(frames))
    shown = [t for t in range(start, end) if frames[t].get("available", True)]
    return min(shown, key=lambda t: (abs(t - frame), t), default=None)


def window(boxes, width, height, high=HEIGHT):
    """([left, top, scale], [w, h]): the part of the frame to show and the size it is drawn at.
    A point (x, y) of the picture is (left + x*scale, top + y*scale) of the frame."""
    if boxes:
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    else:
        x0, y0, x1, y1 = 0, 0, width, height
    pad = MARGIN * max(x1 - x0, y1 - y0)
    w, h = max(x1 - x0 + 2 * pad, 1.), max(y1 - y0 + 2 * pad, LEAST)
    w, h = min(max(w, h * ASPECTS[0]), width), min(max(h, w / ASPECTS[1]), height)
    left = min(max(0., (x0 + x1) / 2 - w / 2), width - w)
    top = min(max(0., (y0 + y1) / 2 - h / 2), height - h)
    zoom = min(high / h, MAX_WIDTH * high / HEIGHT / w)
    size = [int(round(w * zoom)), int(round(h * zoom))]
    return [round(left, 1), round(top, 1), round(1 / zoom, 5)], size


def text_width(text, size):
    return int(ImageFont.truetype(FONT, size).getlength(text)) + 1


def label_bottom(text, width):
    """The lowest row the label of a tile covers, on a large part this wide."""
    return 3 + len(wrapped(text, 18, width - 12)) * (18 + 7)


def wrapped(text, size, width):
    """The text in lines no wider than width, broken between words; a number stays with its "s"."""
    lines = []
    for word in re.findall(r"\(?\d[\d.]* s\b\S*|\S+", text):
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and text_width(longer, size) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def write(image, text, at=(6, 3), size=18, colour=WHOLE):
    """Text with any letters on a black bar; OpenCV's own fonts have none. A text wider than the
    picture goes on in further lines."""
    font = ImageFont.truetype(FONT, size)
    for row, line in enumerate(wrapped(text, size, image.shape[1] - at[0] - 6)):
        y = at[1] + row * (size + 7)
        right = min(image.shape[1], at[0] + int(font.getlength(line)) + 6)
        bar = image[max(0, y - 3):y + size + 7, max(0, at[0] - 6):right]
        canvas = Image.fromarray(bar[:, :, ::-1].copy())
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, canvas.width, canvas.height), fill=(0, 0, 0))
        draw.text((6, 3), line, font=font, fill=colour[::-1])
        bar[:] = np.asarray(canvas)[:, :, ::-1]


def outlined(image, text, org, scale, colour, thickness=1):
    """OpenCV text with a black edge. The edge is the same letters moved a pixel each way: a thicker
    stroke has its own widths and reads as a second text behind."""
    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 2)):
        cv2.putText(image, text, (org[0] + dx, org[1] + dy), 0, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(image, text, org, 0, scale, colour, thickness, cv2.LINE_AA)


def tile_size(boxes, width, height, last=None, high=HEIGHT):
    """(w, h) of the tile tile() draws for these, without the picture."""
    _view, size = window([*boxes, last] if last else boxes, width, height, high)
    return size[0] + INSET_W, size[1]


def tile(image, boxes, label, last=None, draw=None, high=HEIGHT):
    """(picture, window, size of its large part). boxes: what must be in it; last: where the person
    was last seen, outlined; draw(part, window, clear=y): what to draw on the large part before the label,
    which covers it down to y."""
    height, width = image.shape[:2]
    view, size = window([*boxes, last] if last else boxes, width, height, high)
    left, top, scale = view
    part = image[int(top):int(round(top + size[1] * scale)), int(left):int(round(left + size[0] * scale))]
    part = cv2.resize(part, tuple(size))
    if last:
        x0, y0, x1, y1 = (int((v - o) / scale) for v, o in zip(last, (left, top, left, top)))
        cv2.rectangle(part, (x0, y0), (x1, y1), LAST, 1)
    if draw:
        draw(part, view, clear=label_bottom(label, size[0]))
    write(part, label)
    zoom = min(INSET_W / width, size[1] / height)
    small = cv2.resize(image, (int(width * zoom), int(height * zoom)))
    for box, colour in (([left, top, left + size[0] * scale, top + size[1] * scale], WHOLE), (last, LAST)):
        if box:
            cv2.rectangle(small, (int(box[0] * zoom), int(box[1] * zoom)),
                          (int(box[2] * zoom) - 1, int(box[3] * zoom) - 1), colour, 1)
    beside = np.full((size[1], INSET_W, 3), GAP, np.uint8)
    beside[:small.shape[0], :small.shape[1]] = small
    return np.hstack([part, beside]), view, size


def around(box, times=SEARCH):
    """The box grown about its middle: where to look for somebody last seen there."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = (box[2] - box[0]) * times / 2, (box[3] - box[1]) * times / 2
    return [max(0, x - w), max(0, y - h), x + w, y + h]


def layout(sizes):
    """[(sheet, x, y)] of tiles of these (w, h): side by side while the row holds them, row under row while the
    sheet holds them, within SHEET_EDGE and SHEET_AREA."""
    gap, n, x, y, high, wide, tall, places = 8, 0, 0, 0, 0, 0, 0, []
    for w, h in sizes:
        def full():
            across, down = max(wide, x + w), max(tall, y + h)
            return across > SHEET_EDGE or down > SHEET_EDGE or across * down > SHEET_AREA

        if x and full():
            x, y, high = 0, y + high + gap, 0
        if tall and full():
            n, x, y, high, wide, tall = n + 1, 0, 0, 0, 0, 0
        places.append((n, x, y))
        wide, tall = max(wide, x + w), max(tall, y + h)
        x, high = x + w + gap, max(high, h)
    return places


def sheets(tiles):
    """([picture], layout of the tiles)."""
    places = layout([(t.shape[1], t.shape[0]) for t in tiles])
    pictures = []
    for sheet in range(places[-1][0] + 1 if places else 0):
        on = [(px, py, t) for (m, px, py), t in zip(places, tiles) if m == sheet]
        out = np.full((max(py + t.shape[0] for _x, py, t in on), max(px + t.shape[1] for px, _y, t in on), 3),
                      GAP, np.uint8)
        for px, py, t in on:
            out[py:py + t.shape[0], px:px + t.shape[1]] = t
        pictures.append(out)
    return pictures, places

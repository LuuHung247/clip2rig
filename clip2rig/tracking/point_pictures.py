"""The pictures that ask an agent where each member of a cast is, shot by shot.

The task text and the drawing are the ones the blind test was run with
(docs/METHOD.md), but for what "whole" says: change neither without measuring again.
A finished picture is scaled down whole to what a viewer shows without shrinking
it, so that the size said is the size seen; answers are in 0..100 either way.
The frames of a shot are stacked, as measured, unless side by side shows each
larger (tall and square videos); they are then drawn at that size, so that the
grid's numbers stay readable.
"""

from math import ceil

from clip2rig.focus import SHEET_AREA, SHEET_EDGE

SHOWN = 3               # frames of one picture, and the fewest of a shot
SHOT_SECONDS = 4        # no longer than this between two frames of a shot that are shown
MOST_SHOWN = 12         # of one shot, four pictures: a longer shot is shown further apart, and that is said
MARKS = 4               # reference crops of a member
WIDTH = 960             # of a frame in the picture
EDGE = 34               # margin that carries the grid's numbers

TASK = """Point at the members of a cast in a film.

references.jpg shows the members, one row each (P1, P2, ...). pages.json lists the shot pictures in film
order. A shot picture holds up to three frames of one shot, numbered 1, 2, 3 from the top, under a grid:
x runs from 0 (left edge) to 100 (right edge), y from 0 (top) to 100 (bottom), a line every 10.

For every picture and every member say on which of its frames the member is visible, and draw a box
around that member's own body there: as tight as you can, around what is visible of them, never around
two bodies. A body seen from behind, far away, in the dark or partly hidden still counts. Somebody who is
not in references.jpg is nobody. Two members can never have the same body.
A copy of a member on a screen, poster or mirror is not the member: box the member's own body. Only when
a frame shows nothing of them but such a copy, box the copy and add "screen": true for that member.
Leave out a frame on which the member is almost wholly hidden behind another: do not draw a box over the
body in front.

"whole" is true as soon as the head or the torso is seen; false for only a hand, a foot, a sliver, or a body almost
wholly hidden: nobody is tracked from such a box, and with no other box in the shot the member counts as not there.
"sure" is false when you doubt that it is this member, or whether they are in the shot at all.

Write answers.json in this folder:
  {"<shot>": {"P1": {"seen": [[frame, x1, y1, x2, y2, whole], ...], "sure": true}, "P2": {...}}, ...}
with every shot of pages.json and every member in every shot; "seen": [] when they are not in it.
Example of one member: {"seen": [[1, 12, 20, 47, 100, true], [3, 30, 18, 66, 95, true]], "sure": true}
and of one seen only on a screen: {"seen": [[2, 40, 10, 58, 36, true]], "sure": true, "screen": true}
Use only the files of this folder.
"""
# Tall and square videos lay the frames of a shot side by side (_columns), so they are asked in other words.
# Neither that layout nor its wording has been measured on the blind test; only TASK and the stacked layout have.
_STACKED = '''numbered 1, 2, 3 from the top, under a grid:
x runs from 0 (left edge) to 100 (right edge), y from 0 (top) to 100 (bottom), a line every 10.'''
_SIDE_BY_SIDE = '''numbered 1, 2, 3 (read left to right, then down),
each under its own grid: x runs from 0 (its left edge) to 100 (its right edge), y from 0 (its top) to
100 (its bottom), a line every 10.'''

def _scale(width, height):
    """By how much a picture of this size is scaled down to fit the limits."""
    return min(1, SHEET_EDGE / max(height, width), (SHEET_AREA / (height * width)) ** .5)


def _columns(count, width, height):
    """How many of count frames of this size go side by side for each to be largest; a tie keeps them stacked."""
    return max(range(1, count + 1), key=lambda n: _scale(n * width, -(-count // n) * height))


def _pages(images, draw):
    """One picture of [(number, frame)]; draw(page, number) adds to a page."""
    import numpy as np

    source = images[0][1].shape
    wide, tall = WIDTH + EDGE, round(source[0] * WIDTH / source[1]) + EDGE
    columns = _columns(len(images), wide, tall)
    width = WIDTH
    if columns > 1:
        width = int(wide * _scale(columns * wide, -(-len(images) // columns) * tall)) - EDGE
    pages = [gridded(image, number, width=width) for number, image in images]
    for (number, _image), page in zip(images, pages):
        draw(page, number)
    pages += [np.zeros_like(pages[0])] * (-len(pages) % columns)
    return np.vstack([np.hstack(pages[at:at + columns]) for at in range(0, len(pages), columns)])


def _save(path, image, quality):
    import cv2

    height, width = image.shape[:2]
    scale = _scale(width, height)
    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])


def size(path):
    """[width, height] of a saved picture, [] when there is none."""
    import cv2

    image = cv2.imread(str(path))
    return [] if image is None else [image.shape[1], image.shape[0]]


# Said after the measured text, which stays as it is. Not measured on the blind test.
LONG = """
A long shot has several pictures (shot_007.jpg, shot_007_2.jpg, ...), and their frames are numbered on: 4, 5,
6 and so on. Give one answer for the shot, with a row for any of its numbers.
"""
MORE = """
If the frames of a shot are not one shot (the scene changes between two of them), write for that shot only
{"<shot>": {"changes": [2, 3]}}: the two frame numbers between which it changes ([[2, 3], [5, 6]] when it changes
twice or more).
"""


def task(width, height, long=False):
    """The task text for a video of this size. long: a shot of it has several pictures."""
    more = (LONG if long else "") + MORE
    tall = round(height * WIDTH / width) + EDGE
    if _columns(SHOWN, WIDTH + EDGE, tall) == 1:
        return TASK + more
    assert _STACKED in TASK
    return TASK.replace(_STACKED, _SIDE_BY_SIDE) + more


def shot_frames(start, end, fps=None, also=()):
    """Frames spread over [start, end): at least SHOWN, and where fps is known no more than SHOT_SECONDS
    apart, up to MOST_SHOWN. A wanted frame of the shot replaces the nearest."""
    wanted_count = max(SHOWN, ceil((end - start) / (SHOT_SECONDS * fps))) if fps else SHOWN
    count = min(wanted_count, MOST_SHOWN, end - start)
    frames = [start + (end - start) * (2 * n + 1) // (2 * count) for n in range(count)]
    taken = set()
    for wanted in also:
        free = [n for n in range(count) if n not in taken]
        if start <= wanted < end and free:
            n = min(free, key=lambda n: abs(frames[n] - wanted))
            frames[n] = wanted
            taken.add(n)
    return sorted(set(frames))


def _read(capture, indices):
    """{index: frame} read forwards, seeking only over long gaps."""
    import cv2

    found, at = {}, None
    for index in sorted(set(indices)):
        if at is None or index - at > 90:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            at = index
        while at < index:
            capture.grab()
            at += 1
        ok, image = capture.read()
        at += 1
        if ok:
            found[index] = image
    return found


def _label(image, text, at, scale=.6):
    import cv2

    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 1, cv2.LINE_AA)


def gridded(image, number, every=10, width=WIDTH):
    """The frame at this width with its grid and, around it, the grid's numbers."""
    import cv2
    import numpy as np

    height = round(image.shape[0] * width / image.shape[1])
    view = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    lines = view.copy()
    for tick in range(every, 100, every):
        x, y = tick * width // 100, tick * height // 100
        cv2.line(lines, (x, 0), (x, height), (0, 255, 255), 1)
        cv2.line(lines, (0, y), (width, y), (0, 255, 255), 1)
    page = np.zeros((height + EDGE, width + EDGE, 3), np.uint8)
    page[EDGE:, EDGE:] = cv2.addWeighted(lines, .35, view, .65, 0)
    for tick in range(0, 101, every):
        x, y = EDGE + tick * width // 100, EDGE + tick * height // 100
        _label(page, str(tick), (min(x - 8, width + EDGE - 34), EDGE - 8), .5)
        _label(page, str(tick), (2, min(y + 5, height + EDGE - 3)), .45)
    _label(page, f"frame {number}", (EDGE + 6, EDGE + 26), .9)
    return page


def references(capture, members, out):
    import cv2
    import numpy as np

    wanted = [mark["frame"] for member in members for mark in member["marks"][:MARKS]]
    images = _read(capture, wanted)
    widest = max(len(member["marks"][:MARKS]) for member in members)
    rows = []
    for member in members:
        row = np.zeros((300, 240 * widest, 3), np.uint8)
        for n, mark in enumerate(member["marks"][:MARKS]):
            image = images[mark["frame"]]
            x1, y1, x2, y2 = (int(round(v)) for v in mark["box"])
            pad = (y2 - y1) // 12
            view = image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            scale = min(240 / view.shape[1], 300 / view.shape[0])
            view = cv2.resize(view, (max(1, int(view.shape[1] * scale)), max(1, int(view.shape[0] * scale))))
            row[:view.shape[0], 240 * n:240 * n + view.shape[1]] = view
        _label(row, member["id"], (6, 34), 1.1)
        rows.append(row)
    _save(out / "references.jpg", np.vstack(rows), 90)


def shot_picture(capture, frames, path, first=1):
    """One picture of a shot: its frames under the grid, numbered from `first`."""
    images = _read(capture, frames)
    found = [(number, images[index]) for number, index in enumerate(frames, first) if index in images]
    _save(path, _pages(found, lambda page, number: None), 80)


def between_picture(capture, low, high, path, most=9):
    """Frames from low to high, evenly and as many as `most`, each labelled with its frame of the video:
    where the scene changes."""
    import cv2
    import numpy as np

    count = min(most, high - low + 1)
    frames = [low + round((high - low) * n / max(1, count - 1)) for n in range(count)]
    images = _read(capture, frames)
    tiles = []
    for index in frames:
        image = images.get(index)
        if image is None:
            continue
        tall = round(image.shape[0] * 420 / image.shape[1])
        tile = cv2.resize(image, (420, tall), interpolation=cv2.INTER_AREA)
        _label(tile, str(index), (8, 28), .9)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    _save(path, np.vstack([np.hstack(tiles[at:at + 3]) for at in range(0, len(tiles), 3)]), 80)
    return frames


def question_picture(capture, frames, boxes, path):
    """The shot picture with the boxes of the open questions drawn on it.
    boxes: {member id: [[frame number, x1, y1, x2, y2, whole]] in 0..100}."""
    import cv2

    def draw(page, number):
        width, height = page.shape[1] - EDGE, page.shape[0] - EDGE
        for name, rows in boxes.items():
            for row in (row for row in rows if row[0] == number):
                x1, x2 = (EDGE + int(row[n] * width / 100) for n in (1, 3))
                y1, y2 = (EDGE + int(row[n] * height / 100) for n in (2, 4))
                cv2.rectangle(page, (x1, y1), (x2, y2), (255, 0, 255), 2)
                _label(page, name, (x1 + 4, y1 + 22), .7)

    # of a long shot, the frames with a box on them, and no more than a picture holds
    shown = [number for number in range(1, len(frames) + 1)
             if any(row[0] == number for rows in boxes.values() for row in rows)]
    shown = sorted((shown + [n for n in range(1, len(frames) + 1) if n not in shown])[:SHOWN])
    images = _read(capture, [frames[number - 1] for number in shown])
    _save(path, _pages([(number, images[frames[number - 1]]) for number in shown if frames[number - 1] in images],
                       draw), 80)

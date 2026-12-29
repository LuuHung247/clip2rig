"""An agent's pointed answers, shown back before anything is tracked from them: every box with its member's
name and small picture on the frame it was given for. Somebody says of each shot "right" or answers it again;
the pictures are best read by somebody who did not write the answers.

What the body detector sees on those frames is marked beside them and decides nothing: a box that lies on no
found body, and a found body of a good size that nobody was given. Drawn figures are often not found, so the
first is only said where the detector found somebody else on that frame.
"""

import unicodedata

from clip2rig.focus import SHEET_AREA, SHEET_EDGE

SAME_BODY = .5          # of the smaller box lies in the other: the two mean one body
GOOD_BODY = .25         # of the frame's height: a body large enough to lay a stick figure on
TILE = (360, 270)       # of a frame on a page, at most
SIDE = 64               # beside a frame: the small pictures of those boxed on it
LINE = 22               # over a row of frames, what it is
HEAD = 92               # on top of a page, who is who
PER_ROW = 3             # frames
ROWS_PER_CALL = 32
TOKEN_PIXELS = 750      # pixels of a picture for one token, about
HEAD_CROPS = 3          # of a member on top, where the page is wide enough
COLOURS = [(255, 0, 255), (0, 200, 255), (0, 255, 0), (255, 160, 0), (0, 128, 255), (255, 255, 0)]


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _shared(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def same_body(a, b):
    return _shared(a, b) > SAME_BODY * min(_area(a), _area(b))


def warnings(given, found, height, good=GOOD_BODY):
    """given: {name: box} of one frame, found: [box] the detector has there, height: of the frame.
    (the names whose box lies on no found body, the found bodies of a good size nobody was given).
    Each given box takes at most one body, the one it fits best."""
    found = one_each(found)
    free = list(range(len(found)))
    pairs = sorted(((fit(box, found[n]), name, n) for name, box in given.items() for n in free
                    if same_body(box, found[n])), reverse=True)
    taken, named = set(), set()
    for _score, name, n in pairs:
        if name not in named and n not in taken:
            named.add(name)
            taken.add(n)
    empty = [name for name, box in given.items() if found and not any(same_body(box, b) for b in found)]
    unnamed = [b for n, b in enumerate(found) if n not in taken and b[3] - b[1] >= good * height]
    return empty, sorted(unnamed, key=lambda b: (b[0], b[1]))


def fit(a, b):
    """How much of the two boxes is the same ground (intersection over union)."""
    return _shared(a, b) / (_area(a) + _area(b) - _shared(a, b) or 1)


def one_each(boxes):
    """Detections of one body as one box, the largest."""
    kept = []
    for box in sorted(boxes, key=_area, reverse=True):
        if not any(fit(box, other) > SAME_BODY for other in kept):
            kept.append(box)
    return kept


def copied(boxes, others):
    """Are these very boxes, number for number, those of another shot? {(name, box)}. One box alone proves
    nothing: a close-up is often the whole frame."""
    return len(boxes) >= 2 and boxes <= others


def label_at(box, size, canvas, taken):
    """Where the label of `box` goes: a rectangle of `size` inside a corner of the box, or just outside it,
    that covers no label placed before."""
    (x1, y1, x2, y2), (w, h), (wide, tall) = box, size, canvas
    spots = [(x1, y1), (x2 - w, y1), (x1, y2 - h), (x2 - w, y2 - h), (x1, y1 - h), (x2 - w, y1 - h), (x1, y2),
             (x2 - w, y2)]
    spots += [(x1, y1 + k * h) for k in range(1, tall // h)] + [(x2 - w, y1 + k * h) for k in range(1, tall // h)]
    fitted = []
    for x, y in spots:
        x, y = max(0, min(x, wide - w)), max(0, min(y, tall - h))
        fitted.append((x, y, x + w, y + h))
    return next((spot for spot in fitted if not any(_shared(spot, other) for other in taken)), fitted[0])


def tile_size(width, height):
    scale = min(TILE[0] / width, TILE[1] / height)
    return int(width * scale), int(height * scale)


def rows_per_page(width, height):
    tw, th = tile_size(width, height)
    wide = PER_ROW * (tw + SIDE)
    return max(1, int((min(SHEET_EDGE, SHEET_AREA / wide) - HEAD) // (th + LINE)))


def _plain(words):
    """The words in the letters OpenCV can draw: accents dropped, "đ" as "d"."""
    bare = unicodedata.normalize("NFKD", words.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in bare if not unicodedata.combining(c)).encode("ascii", "replace").decode()


def _text(image, text, at, scale=.55, colour=(255, 255, 255)):
    import cv2

    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def _fitted(image, width, height):
    """image inside width x height, at the top left."""
    import cv2
    import numpy as np

    out = np.zeros((height, width, 3), np.uint8)
    if image is not None and image.size:
        scale = min(width / image.shape[1], height / image.shape[0])
        small = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
        out[:small.shape[0], :small.shape[1]] = small
    return out


def crop(image, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return image[max(0, y1):y2, max(0, x1):x2]


def page(rows, people, images, size):
    """One page. rows: [{"title", "frames": [{"frame", "number", "boxes": {name: box px}, "empty": [name],
    "unnamed": {"?1": box px}}]}]; people: [(name, label, [crops], the clearest first)]; images: {frame: picture}; size: of the video."""
    import cv2
    import numpy as np

    tw, th = tile_size(*size)
    wide, scale = PER_ROW * (tw + SIDE), tw / size[0]
    colours = {name: COLOURS[n % len(COLOURS)] for n, (name, _label, _crops) in enumerate(people)}
    small = {name: crops[0] if crops else None for name, _label, crops in people}
    head = np.zeros((HEAD, wide, 3), np.uint8)
    for n, (name, label, crops) in enumerate(people):
        left, slot = n * wide // max(1, len(people)), wide // max(1, len(people))
        shown = crops[:max(1, min(HEAD_CROPS, (slot - 130) // 64))]
        for at, picture in enumerate(shown):
            x = left + 4 + 64 * at
            head[2:HEAD - 2, x:x + 60] = _fitted(picture, 60, HEAD - 4)
        x = left + 6 + 64 * max(1, len(shown))
        _text(head, name, (x, 28), .8, colours[name])
        _text(head, _plain(label)[:18], (x, 52), .5)
    drawn = [head]
    for row in rows:
        line = np.zeros((LINE, wide, 3), np.uint8)
        _text(line, row["title"], (4, 16), .55, (0, 255, 255))
        tiles = []
        for shown in row["frames"]:
            tile = np.zeros((th, tw + SIDE, 3), np.uint8)
            image = images.get(shown["frame"])
            if image is not None:
                tile[:, :tw] = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
            boxes = [(name, box, colours[name], f"{name} part" if name in shown.get("parts", ()) else
                      f"{name} no body?" if name in shown["empty"] else name)
                     for name, box in shown["boxes"].items()]
            boxes += [(name, box, (255, 255, 255),
                       f"{name} {shown['same'][name]}?" if name in shown.get("same", {}) else name)
                      for name, box in shown["unnamed"].items()]
            drawn_boxes = [(name, [int(round(v * scale)) for v in box], colour, text)
                           for name, box, colour, text in boxes]
            for name, (x1, y1, x2, y2), colour, _words in drawn_boxes:
                cv2.rectangle(tile[:, :tw], (x1, y1), (x2, y2), colour, 2 if name in colours else 1)
            taken = [(0, th - 30, 34, th)]      # the picture's number
            for _name, box, colour, words in drawn_boxes:
                (w, h), base = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
                spot = label_at(box, (w + 4, h + base + 3), (tw, th), taken)
                taken.append(spot)
                # on a plate of its box's colour, at its box
                cv2.rectangle(tile, spot[:2], (spot[2] - 1, spot[3] - 1), colour, -1)
                cv2.putText(tile, words, (spot[0] + 2, spot[1] + h + 2), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1,
                            cv2.LINE_AA)
            _text(tile, str(shown["number"]), (4, th - 8), .7, (0, 255, 255))
            at = 0
            for name in shown["boxes"]:
                if at + 60 > th:
                    break
                tile[at:at + 56, tw + 4:tw + 60] = _fitted(small[name], 56, 56)
                cv2.rectangle(tile, (tw + 3, at), (tw + 60, at + 56), colours[name], 2)
                _text(tile, name, (tw + 6, at + 52), .5, colours[name])
                at += 60
            tiles.append(tile)
        tiles += [np.zeros((th, tw + SIDE, 3), np.uint8)] * (PER_ROW - len(tiles))
        drawn += [line, np.hstack(tiles)]
    return np.vstack(drawn)


HOW = """Check the answers on the boxes drawn: best a reader who did not write them. Each row is one shot (a long one has several).
Coloured box: what was said of a member, their picture beside the frame. On a box or over a shot:
  no body?       the detector sees nobody there (it often misses drawn figures)
  part           only a hand, a foot or a sliver was said to be seen: nobody is tracked from it
  ?1 (white)     a body nobody was named for: name it, or say "nobody"
  ?1 P2?         it lies mostly where P2's box does: give P2 a box around the whole body, or say "nobody" when P2's is good
  copied?        exactly another shot's numbers: look whether they are this shot's own
  P3: not here   said to be in none of the frames of the shot
  +N             video frame N, only to be looked at: answer by the numbered frames
In checked.json give every shot, after looking at all its rows, one of:
  "right": true                      every box is on that member, and nobody of the cast is left out
  "answer": {"P1": {"seen": [[frame, x1, y1, x2, y2, whole]], "sure": true}, "P2": {"seen": [], "sure": true}}
                                     all members again; frame numbers as on the page, 0..100 of the frame; whole: false for a part
  "answer": {"changes": [2, 3]}      the frames are not one shot, it changes between these two; more than once: [[2, 3], [5, 6]]
With white boxes left that are nobody of the cast, add "nobody": true (or ["?1", "?3"]).
"""

"""How a bone that is a guess looks, decided here for every picture.

It keeps the colour a reading would have, so that its place is read as easily,
and is told apart by its shape: long dashes with short gaps and hollow joints.
A line too short for DASHES dashes is drawn hollow instead. All lengths are in
line widths, so the look holds at every size of drawing. The web preview draws by
the same numbers (ui/src/features/studio/look.ts; a test compares them)."""

import cv2
import numpy as np

DASH = 3.               # length of a dash that has room, in line widths (and twice its gap or more)
GAP = .8                # picture seen between two dashes, in line widths
LEAST_GAP = 5           # pixels: the least picture seen between them
SHORTEST = .8           # a shorter dash is a dot, in line widths
LEAST_DASH = 1.5        # nor may a dash be this little longer than the picture seen beside it
DASHES = 3              # fewer do not read as a dashed line
WIDER, HOLE = 1.4, .55  # of a hollow line: its width in line widths, and the hole as a share of it

# The outline of a line, BGR: dark, and light for the dark side.
RIMS = ((14, 10, 10), (245, 245, 245))
OUTLINE = 3             # pixels of outline shared by the two sides of a line
SPILL = OUTLINE + 2     # what the outlines and their soft edges take of a gap


def radius(width):
    """Of the ring at a guessed joint."""
    return max(3, round(width * .75))


def margin(width):
    """What the ring takes of each end of a bone."""
    return radius(width) + 1


def spans(length, width, margin=0., closed=False):
    """[(from, to)] along a line of this length of the dashes, or None when there
    is no room for them. closed: a ring, which has a gap after its last dash too."""
    gap = max(LEAST_GAP, GAP * width) + SPILL
    room = length - 2 * margin
    count = max(DASHES, round((room + (0 if closed else gap)) / (max(DASH * width, 2 * gap) + gap)))
    while True:
        dash = (room - (count if closed else count - 1) * gap) / count
        if dash >= max(LEAST_DASH * (gap - SPILL), SHORTEST * width):
            break
        if count == DASHES:
            return None
        count -= 1
    return [(margin + k * (dash + gap), margin + k * (dash + gap) + dash) for k in range(count)]


def line(a, b, width, margin=0.):
    """(segments to draw, hollow) of a guessed line from a to b. The segments are
    cut so that their round caps end where the dash does."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    pieces = spans(length, width, margin)
    if pieces is None:
        return [(a, b)], True
    along, cap = (b - a) / length, width / 2
    return [(a + along * min(s + cap, (s + e) / 2), a + along * max(e - cap, (s + e) / 2)) for s, e in pieces], False


def ring(centre, size, width):
    """The same for a circle of this radius, as short chords."""
    length = 2 * np.pi * size
    pieces = spans(length, width, closed=True)
    hollow = pieces is None
    pieces = [(0., length)] if hollow else [(s + width / 2, max(e - width / 2, s + width / 2 + 1)) for s, e in pieces]
    chords = []
    for start, end in pieces:
        steps = max(2, int((end - start) / length * 48) + 1)
        angles = np.linspace(start, end, steps) / size
        chain = centre + size * np.column_stack([np.cos(angles), np.sin(angles)])
        chords += list(zip(chain, chain[1:]))
    return chords, hollow


def rails(a, b, width):
    """A hollow line: (the two lines beside a-b, their width). The picture shows
    between them, so the colour of the line stays that of its side. Wider than a
    reading and more hole than line, or a picture four times smaller shows it solid."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    wide = max(8, width * WIDER)
    rail = max(2, round(wide * (1 - HOLE) / 2))
    apart = max((wide - rail) / 2, (rail + OUTLINE) / 2 + 1)
    across = np.array([a[1] - b[1], b[0] - a[0]]) / max(np.linalg.norm(b - a), 1e-9) * apart
    return [(a + across, b + across), (a - across, b - across)], rail


def drawn(pieces, width, hollow):
    """(segments, their width) to stroke for these pieces of a line."""
    if not hollow:
        return pieces, width
    made = [rails(a, b, width) for a, b in pieces]
    return [segment for pair, _rail in made for segment in pair], rails((0, 0), (1, 0), width)[1]


def stroke(image, a, b, colour, thickness):
    cv2.line(image, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), colour, thickness, cv2.LINE_AA)


def paint(image, strokes, thickness):
    """strokes: (segments, colour, dark, hollow). Every line is filled, with a
    thin outline that contrasts with it: a light one round a dark line, a dark
    one round the others. All outlines first, so that none cuts a neighbouring
    line where two bones meet."""
    made = [(*drawn(pieces, thickness, hollow), colour, dark) for pieces, colour, dark, hollow in strokes]
    for pieces, wide, _colour, dark in made:
        for a, b in pieces:
            stroke(image, a, b, RIMS[dark], wide + OUTLINE)
    for pieces, wide, colour, _dark in made:
        for a, b in pieces:
            stroke(image, a, b, colour, wide)


def joint(image, at, width, colour, dark=False):
    """The hollow joint of a guess: a ring of its colour between two outlines."""
    centre, size = tuple(int(round(v)) for v in at), radius(width)
    for round_, ink in ((size + 1, RIMS[dark]), (size, colour), (max(1, size // 2), RIMS[dark])):
        cv2.circle(image, centre, round_, ink, -1, cv2.LINE_AA)

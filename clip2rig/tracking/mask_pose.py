"""Judge a pose reading by the subject's SAM 2 mask.

The pose readers get only the subject box, so they read whoever is most
prominent in it: the partner in front, a bystander behind, a full skeleton for
a sliver. The mask says which pixels are the subject. It is kept per frame as a
64x64 bit grid over the mask's own box (512 bytes before compression).
"""

import base64
import zlib

import numpy as np

from clip2rig.pose import head_point

GRID = 64
# Frames SAM 2 skips take the nearest mask, moved with the subject box.
NEAREST = 4
# A mask whose box no longer matches the subject box belongs to another track
# (a spliced re-run) and says nothing about this one. Except a sliver: the box
# is smoothed over time, so a few pixels of a subject leaving the frame cannot
# match it, and without them a whole skeleton was read on whoever stood there.
SAME_BOX = .5


def box_overlap(first, second):
    x1, y1 = np.maximum(first[:2], second[:2])
    x2, y2 = np.minimum(first[2:], second[2:])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    union = np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2]) - inter
    return inter / union if union > 0 else 0.


class Mask:
    def __init__(self, box, grid):
        self.box = np.asarray(box, float)
        self.grid = np.asarray(grid, bool)

    @property
    def area(self):
        """Visible subject pixels in the source frame."""
        return float(self.grid.mean() * np.prod(self.box[2:] - self.box[:2]))

    def covers(self, points, reach):
        """Whether each point is within reach (a share of the box diagonal) of
        a subject pixel."""
        size = self.box[2:] - self.box[:2]
        radius = reach * np.hypot(*size)
        rows, cols = np.nonzero(self.grid)
        if not len(rows):
            return np.zeros(len(points), bool)
        pixels = self.box[:2] + (np.column_stack((cols, rows)) + .5) * size / GRID
        gap = np.linalg.norm(np.asarray(points, float)[:, None] - pixels[None], axis=2)
        return gap.min(axis=1) <= radius + np.hypot(*size) / GRID / 2

    def encode(self):
        packed = zlib.compress(np.packbits(self.grid).tobytes(), 6)
        return [[round(float(v), 1) for v in self.box], base64.b64encode(packed).decode("ascii")]

    @classmethod
    def decode(cls, value):
        box, text = value
        bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(text)), np.uint8))
        return cls(box, bits[:GRID * GRID].reshape(GRID, GRID))


class MaskStore:
    def __init__(self, masks=None):
        self.masks = dict(masks or {})
        self._usual = (0, 0.)          # (masks counted, their median visible area)

    def usual(self):
        if self._usual[0] != len(self.masks):
            self._usual = (len(self.masks), float(np.median([mask.area for mask in self.masks.values()])))
        return self._usual[1]

    def get(self, index, box):
        box = np.asarray(box, float)
        own = self.masks.get(index)
        if own is not None:
            # Never a neighbour instead: the frame was seen, and what was seen differs.
            matches = box_overlap(own.box, box) >= SAME_BOX or own.area < SLIVER * self.usual()
            return own if matches else None
        for offset in sorted(range(-NEAREST, NEAREST + 1), key=abs):
            mask = self.masks.get(index + offset)
            if mask is None or box_overlap(mask.box, box) < SAME_BOX:
                continue
            shift = (box[:2] + box[2:] - mask.box[:2] - mask.box[2:]) / 2
            return Mask(mask.box + np.tile(shift, 2), mask.grid)
        return None

    def encode(self):
        return {str(index): mask.encode() for index, mask in sorted(self.masks.items())}

    @classmethod
    def decode(cls, value):
        return cls({int(index): Mask.decode(entry) for index, entry in (value or {}).items()})


# A joint counts as on the subject within this share of the mask box diagonal.
REACH = .03
TORSO = ("neck", "pelvis", "left_shoulder", "right_shoulder", "left_hip", "right_hip")
TORSO_WEIGHT = 3.
# Readings of the right person score .9 and up, a partner or bystander mostly
# under .4 (measured on lindy-pair).
OFF_SUBJECT = .4
# The other reader replaces the preferred one only when it sits clearly better.
BETTER = .25
# The readers can read two bodies in one box: a partner hidden behind the
# subject projects into the subject's mask and still scores high. Their torsos
# are then this share of the mask box diagonal apart (one body: under .05 on 99%
# of frames of the control clips), and the reading solidly on the subject, with
# the whole torso and most of the body, wins by any margin. On a tie the body of
# the previous frame's reading is kept. With neither solidly on the subject,
# nothing says which of the two bodies is the subject's: read none.
OTHER_BODY = .1
ON_SUBJECT = .9
MOST_JOINTS = 8
CORNERS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
# Below this share of its usual visible area the subject is a sliver.
SLIVER = .25


def has_torso(joints):
    return joints is not None and bool(joints["neck"][1]) and bool(joints["pelvis"][1])


def on_subject(joints, mask, size=None):
    """Weighted share of the confident joints that lie on the subject, torso
    joints first. Hidden limbs cost little: they weigh a third of the torso.
    Joints outside the (width, height) frame have no pixels to judge them by.
    None when the reading has no confident joint in view."""
    found = [(name, point) for name, (point, good) in head_point.body(joints).items()
             if good and (size is None or (0 <= point[0] < size[0] and 0 <= point[1] < size[1]))]
    if not found:
        return None
    inside = mask.covers([point for _, point in found], REACH)
    weights = np.array([TORSO_WEIGHT if name in TORSO else 1. for name, _ in found])
    return float(weights[inside].sum() / weights.sum())


def has_a_joint(joints):
    """A confident joint besides the neck and pelvis, which are midpoints."""
    return any(good for name, (_, good) in head_point.body(joints).items() if name not in ("neck", "pelvis"))


def most_of_a_body(joints):
    seen = [name for name, (_, good) in head_point.body(joints).items() if good and name not in ("neck", "pelvis")]
    return len(seen) >= MOST_JOINTS and all(name in seen for name in CORNERS)


def torso_gap(first, second):
    return np.mean([np.linalg.norm(first[name][0] - second[name][0]) for name in ("neck", "pelvis")])


def another_body(first, second, mask):
    """Whether two readings with a torso put it in different places."""
    return torso_gap(first, second) > OTHER_BODY * np.hypot(*(mask.box[2:] - mask.box[:2]))


def same_body(rtmpose, fab, mask):
    """Whether both readers found the torso and put it in the same place."""
    return has_torso(rtmpose) and has_torso(fab) and not another_body(rtmpose, fab, mask)


def choose(rtmpose, fab, mask, size=None, previous=None):
    """Which reading to keep: "fab", "rtmpose" or "none". FAB is preferred
    where it found the torso; without a mask that is the whole rule. previous
    is the reading kept just before this frame."""
    preferred, other = ("fab", fab), ("rtmpose", rtmpose)
    if not has_torso(fab):
        preferred, other = other, preferred
    if mask is None:
        return preferred[0]
    first = on_subject(preferred[1], mask, size)
    if first is None:
        return preferred[0]
    second = on_subject(other[1], mask, size) if has_torso(other[1]) else None
    if second is not None and second >= OFF_SUBJECT and (second > first + BETTER or first < OFF_SUBJECT <= second):
        return other[0]
    if (second is not None and second >= max(first, ON_SUBJECT) and most_of_a_body(other[1])
            and has_torso(preferred[1]) and another_body(preferred[1], other[1], mask)):
        if second > first or (has_torso(previous)
                              and torso_gap(other[1], previous) < torso_gap(preferred[1], previous)):
            return other[0]
    if (second is not None and max(first, second) < ON_SUBJECT
            and has_torso(preferred[1]) and has_a_joint(other[1]) and another_body(preferred[1], other[1], mask)):
        return "none"
    return preferred[0] if first >= OFF_SUBJECT else "none"


def seen_only(joints, mask, usual):
    """For a sliver of the subject, only the joints that are really visible."""
    if mask is None or not usual or mask.area >= SLIVER * usual:
        return joints
    inside = mask.covers([point for point, _ in joints.values()], REACH)
    return {name: (point, good if seen else False)
            for (name, (point, good)), seen in zip(joints.items(), inside)}


def usual_areas(store, sections):
    """{section: median visible area} for {frame: section}."""
    areas = {}
    for index, section in sections.items():
        mask = store.masks.get(index)
        if mask is not None:
            areas.setdefault(section, []).append(mask.area)
    return {section: float(np.median(values)) for section, values in areas.items()}

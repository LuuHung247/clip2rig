"""The rig as it is drawn: the one thing every picture to answer from shows, and what "ok" keeps.

It is the served motion (clean-up, bone lengths and guesses included, as film and exports draw it),
never rig.json as read."""

from functools import lru_cache
import json
import math
from pathlib import Path

import cv2

from clip2rig import focus
from clip2rig.interchange.service import motion_of
from clip2rig.motion import guess
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from tools import scene_film_look as look

LEFT, RIGHT, MIDDLE = (255, 0, 255), (255, 200, 0), (255, 255, 255)
# the joints a reviewer answers, as rig.json names them
ASKED = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_front_paw",
         "right_front_paw", "left_hip", "right_hip", "left_knee", "right_knee", "left_hind_paw", "right_hind_paw")
TURNED = .5             # |sin yaw| from which one side of the body is said to be the far one
FAR, NEAR = 2, 4        # line widths
LETTERED = {"left_front_paw": "L", "left_hind_paw": "L", "right_front_paw": "R", "right_hind_paw": "R"}


def served(data):
    """The rig as the film and the exports draw it."""
    return motion_of(data, DEFAULT_SMOOTH, True)


@lru_cache(maxsize=4)
def _read(path, _stamp):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data, served(data)


def read(path):
    """(rig, served rig) of a rig file, kept while the file is the same. Neither is to be changed."""
    stat = path.stat()
    return _read(str(path), (stat.st_mtime_ns, stat.st_size))


def available(data, now, frame):
    """Whether a skeleton is drawn on this frame."""
    return all(source["frames"][frame].get("available", True) for source in (data, now))


def far_side(frame):
    """"left" or "right" when the body is turned enough to say which side is away, else "?"."""
    if (yaw := frame.get("facing")) is None or abs(math.sin(math.radians(yaw))) < TURNED:
        return "?"
    return "left" if yaw > 0 else "right"


def bone(part, first, second, colour, width, guessed=False):
    """One bone of a sheet, a guess as every other picture draws it."""
    pieces, hollow = look.line(first, second, width, look.margin(width)) if guessed else ([(first, second)], False)
    pieces, wide = look.drawn(pieces, width, hollow)
    for a, b in pieces:
        look.stroke(part, a, b, colour, wide)


def skeleton(part, window, data, now, frame):
    """The served rig on a part of the picture (window: [left, top, scale]): magenta and L the
    character's left, cyan and R the right, the far side thinner. A bone the film marks as a guess is
    dashed; a joint is hollow only where its own place is not read."""
    left, top, scale = window
    if not available(data, now, frame):
        return
    joints, far = now["frames"][frame]["joints"], far_side(data["frames"][frame])
    marked = now["frames"][frame].get(guess.FIELD, ())

    def unread(name):
        return joints[name].get("status") == "missing"

    def at(name):
        return int(round((joints[name]["x"] - left) / scale)), int(round((joints[name]["y"] - top) / scale))

    def colour(name):
        return LEFT if name.startswith("left") else RIGHT if name.startswith("right") else MIDDLE

    # the far side first, so the near one lies over it
    for start, end in sorted(data["bones"], key=lambda bone: not bone[1].startswith(far)):
        width = FAR if end.startswith(far) else NEAR
        bone(part, at(start), at(end), colour(end), width, end in marked or unread(end) or unread(start))
    for name in ASKED:
        if name in joints:
            cv2.circle(part, at(name), 5, colour(name), 2 if unread(name) else -1, cv2.LINE_AA)
            if name in LETTERED:
                x, y = at(name)
                focus.outlined(part, LETTERED[name], (x + 8, y + 5), .8, colour(name), 2)

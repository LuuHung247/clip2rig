"""Split a video at its cuts and mark the shots with nothing to solve."""

import cv2
import numpy as np

from clip2rig.transitions import find as find_transitions
from clip2rig.transitions import spans_of

from .tracks import read_frames

SAMPLES = 12               # frames looked at per shot
SAMPLE_SIZE = (320, 180)
FLAT_SHARE = .985          # of the pixels near the middle value: black, white, one colour
PLAIN_SHARE = .85          # of the pixels near the commonest value: a title card background
NEAR = 14                  # grey levels counted as "the same"
CHANGED, STILL_SHARE = 14, .004   # a title card does not move


def is_flat(grey):
    return (np.abs(grey.astype(int) - int(np.median(grey))) <= NEAR).mean() >= FLAT_SHARE


def is_plain(grey):
    commonest = int(np.bincount(grey.ravel(), minlength=256).argmax())
    return (np.abs(grey.astype(int) - commonest) <= NEAR).mean() >= PLAIN_SHARE


def is_blank(greys):
    """Black or one colour, or a plain card whose only content never moves.
    Fades of a real picture are not blank: its lit frames are neither."""
    pictures = [g for g in greys if not is_flat(g)]
    if len(pictures) <= .1 * len(greys):
        return True
    if not all(is_plain(g) for g in pictures):
        return False
    moved = [(cv2.absdiff(a, b) > CHANGED).mean() for a, b in zip(pictures, pictures[1:])]
    return len(pictures) > 1 and max(moved) <= STILL_SHARE


def split_shots(video, info, progress=None) -> list:
    """[{"start", "end", "blank", "in", "out"}], end exclusive, covering every frame."""
    spans = spans_of(find_transitions(video, info, progress), info["frameCount"])
    wanted = []
    for start, end, lead, tail in spans:
        first, last = start + lead, end - tail - 1
        if last < first:                          # nothing but transition: look at all of it
            first, last = start, end - 1
        wanted.append(sorted({int(i) for i in np.linspace(first, last, SAMPLES)}))
    ranges = [(i, i + 1) for indices in wanted for i in indices]
    greys = {index: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
             for index, image in read_frames(video, info, ranges, SAMPLE_SIZE)}
    shots = []
    for (start, end, lead, tail), indices in zip(spans, wanted):
        seen = [greys[i] for i in indices if i in greys]
        if not seen:
            raise ValueError("Could not read all the frames of the video.")
        shots.append({"start": int(start), "end": int(end), "blank": bool(is_blank(seen)),
                      "in": int(lead), "out": int(tail)})
    return shots

"""Apply review annotations to the model output and the video frames around them.

A corrected joint holds for every frame that shows the same drawing. Across one
skipped drawing between two corrected ones of one shot, a reading off the way
from one to the other gives way to it (see between); over longer stretches the
model's reading stays, which measured closer than any path. Image motion only
fills joints the model did not read."""

from bisect import bisect_right
from collections import defaultdict

import cv2
import numpy as np

from clip2rig.motion.foreshortening import (LONG_PERCENTILE, MIN_SAMPLES, TOLERANCE, bend_of, mirrored,
                                              turned_bend)
from clip2rig.motion.guess import GUESS, GUESSED
from clip2rig.motion.reach import remember
from clip2rig.pose.pose_recovery import follow_points

MAX_HINTS = 12              # the old form, which replaces the whole set
# Corrected drawings further apart than this (3 frames at 24 fps) say nothing
# about the frames between: on a cartoon, a straight path over more than that
# was further from the drawing than the model's reading.
BRIDGE_SECONDS = .125
# A reading this close (in torso lengths) to the path stays.
AGREE = .15
# A hidden elbow or knee lies between the two joints seen around it, off their
# middle as on the drawings of its shot before and after it (see bend).
MIDDLES = {f"{side}_{joint}": (f"{side}_{above}", f"{side}_{below}") for side in ("left", "right")
           for above, joint, below in (("shoulder", "elbow", "front_paw"), ("hip", "knee", "hind_paw"))}
PAIRS = (("neck", "left_shoulder", "right_shoulder"), ("pelvis", "left_hip", "right_hip"))


def torso_length(joints):
    return float(np.linalg.norm([joints["neck"][axis] - joints["pelvis"][axis] for axis in ("x", "y")]))


def has_no_rig(frame):
    """The subject is not followed here, so there is no rig to correct."""
    return frame.get("section") is None and "section" in frame or frame.get("subjectPresence") == "out_of_view"


def drawing_of(frame, drawings):
    """The frames showing the same drawing as frame; drawings: [(start, end)]."""
    if not drawings:
        return range(frame, frame + 1)
    start, end = drawings[bisect_right(drawings, frame, key=lambda drawing: drawing[0]) - 1]
    return range(start, end)


def limb_lengths(frames, joint):
    """The lengths of the two bones of a hidden elbow or knee as the clip shows
    them in the picture plane, in torso lengths, both sides pooled; None where
    the readers have too little of them to say."""
    lengths = [[], []]
    for names in ((name, *MIDDLES[name]) for name in (joint, mirrored(joint))):
        for frame in frames:
            reads = [frame["joints"].get(name) for name in (*names, "neck", "pelvis")]
            if not all(read and read["status"] == "tracked" and read.get("source") != "disputed" for read in reads[:3]) \
                    or not all(reads[3:]):
                continue
            middle, above, below = (np.array([read["x"], read["y"]]) for read in reads[:3])
            torso = torso_length(frame["joints"])
            if torso > 0:
                lengths[0].append(np.linalg.norm(middle - above) / torso)
                lengths[1].append(np.linalg.norm(below - middle) / torso)
    if len(lengths[0]) < MIN_SAMPLES:
        return None
    return np.array([np.percentile(found, LONG_PERCENTILE) for found in lengths])


def bend(data, spread, guessed, frame, joint, drawings, lengths):
    """Where a hidden elbow or knee lies from the middle of its two ends (spread
    holds both), in pixels.

    The nearest drawing of the shot before and the nearest after that show all
    three joints give the bend, however far they are, and it passes from one to
    the other drawing by drawing; with one only it stays, with none the joint is
    the middle. A drawing with a bone longer than the clip's own is misread and
    gives none. The bend turns with the limb (the line between its ends); the
    more the limb is folded, the less that line says, and the more the bend
    keeps its direction on the screen."""
    frames, names = data["frames"], (joint, *MIDDLES[joint])
    cuts = data.get("cuts", [])

    def place(other, name):
        if (other, name) in spread:
            return None if (other, name) in guessed else spread[other, name]
        read = frames[other]["joints"].get(name)
        if not read or read["status"] != "tracked" or read.get("source") == "disputed":
            return None
        return np.array([read["x"], read["y"]], dtype=float)

    def torso(other):
        return torso_length(frames[other]["joints"]) if {"neck", "pelvis"} <= set(frames[other]["joints"]) else 0

    def shown(other):
        """(screen offset, offset along and across the limb, bone lengths), in torso lengths."""
        if frames[other].get("section") != frames[frame].get("section") \
                or bisect_right(cuts, other) != bisect_right(cuts, frame):
            return None
        points = [place(other, name) for name in names]
        size = torso(other)
        if any(point is None for point in points) or not size:
            return None
        middle, above, below = points
        bones = np.array([np.linalg.norm(middle - above), np.linalg.norm(below - middle)]) / size
        if lengths is not None and (bones > lengths * (1 + TOLERANCE)).any():
            return None
        return *bend_of(middle, above, below, size), bones

    def drawing_middle(other):
        held = drawing_of(other, drawings)
        return (held.start + held.stop - 1) / 2

    held = drawing_of(frame, drawings)
    found = [next(((other, value) for other in others if (value := shown(other)) is not None), None)
             for others in (range(held.start - 1, -1, -1), range(held.stop, len(frames)))]
    found = [item for item in found if item]
    if not found or not torso(frame):
        return np.zeros(2)
    screen, local, bones = found[0][1]
    if len(found) == 2:
        first, last = (drawing_middle(other) for other, _value in found)
        share = np.clip((drawing_middle(frame) - first) / max(last - first, 1e-9), 0, 1)
        screen, local, bones = (a + (b - a) * share for a, b in zip(found[0][1], found[1][1]))
    above, below = (spread[frame, name] for name in names[1:])
    size = float(np.median([torso(other) for other in held]))
    reach = float((lengths if lengths is not None else bones).sum()) * size
    return turned_bend(screen, local, above, below, reach) * size


def answers(data, hints, drawings):
    """What the hints say, spread over held drawings: {(frame, joint): position
    or None}; the keys whose position is a guess, not a place seen; and {key:
    "point", "guess" or "hidden"} for those answered. A hidden elbow or knee with
    both ends placed gets a guessed position; neck and pelvis follow corrected
    shoulders and hips."""
    frames = data["frames"]
    spread, direct = {}, {}
    for hint in hints:
        if hint.get("unsure"):
            continue
        frame, joint = hint["frame"], hint["joint"]
        original = frames[frame]
        if has_no_rig(original):
            raise ValueError("The person is not followed on the fixed frame. Fix the person mark first.")
        kind = "hidden" if hint.get("hidden") else "guess" if "guess" in hint else "point"
        value = None if kind == "hidden" else np.array(hint[kind], dtype=float)
        direct[frame, joint] = value, kind
        for other in drawing_of(frame, drawings):
            if frames[other].get("section") == original.get("section"):
                spread[other, joint] = direct[frame, joint]
    spread.update(direct)
    said = {key: kind for key, (_value, kind) in spread.items()}
    guessed = {key for key, kind in said.items() if kind == "guess"}
    spread = {key: value for key, (value, _kind) in spread.items()}
    lengths = {}
    for (frame, joint), value in list(spread.items()):
        ends = [spread.get((frame, end)) for end in MIDDLES.get(joint, (None, None))]
        if value is None and all(end is not None for end in ends):
            if joint not in lengths:
                lengths[joint] = limb_lengths(frames, joint)
            spread[frame, joint] = (ends[0] + ends[1]) / 2 \
                + bend(data, spread, guessed, frame, joint, drawings, lengths[joint])
            guessed.add((frame, joint))
    for middle, left, right in PAIRS:
        for frame in {frame for frame, joint in spread if joint == left}:
            ends = spread.get((frame, left)), spread.get((frame, right))
            if (frame, middle) not in spread and all(end is not None for end in ends):
                spread[frame, middle] = (ends[0] + ends[1]) / 2
                if (frame, left) in guessed or (frame, right) in guessed:
                    guessed.add((frame, middle))
    return spread, guessed, said


def apart(read, point):
    return float(np.linalg.norm([read["x"] - point[0], read["y"] - point[1]]))


def between(data, fixed, drawings, unsure=(), guessed=()):
    """{(frame, joint): (position, source)} for the frames between two corrected
    ones close in time.

    A reading stays when it follows the straight path. A frame answered "unsure"
    is not bridged across. A guess holds for its own drawing: it never replaces
    a reading; only between two guesses are frames without one filled, as
    guesses (source GUESS)."""
    frames = data["frames"]
    cuts = [0, *data.get("cuts", []), len(frames)]
    longest = round(data["fps"] * BRIDGE_SECONDS)
    corrected = defaultdict(list)
    for frame, joint in sorted(fixed):
        corrected[joint].append(frame)
    result = {}
    for joint, keys in corrected.items():
        for first, last in zip(keys, keys[1:]):
            if not 1 < last - first <= longest or bisect_right(cuts, first) != bisect_right(cuts, last) \
                    or any(frames[i].get("section") != frames[first].get("section") for i in range(first, last + 1)) \
                    or any((i, joint) in unsure for i in range(first + 1, last)):
                continue
            a, b = fixed[first, joint], fixed[last, joint]
            guesses = [(key, joint) in guessed for key in (first, last)]
            if any(guesses) and not all(guesses):
                continue
            if a is None or b is None:
                # Seen at one end only: each frame goes with the nearer end.
                for index in range(first + 1, last):
                    near = a if index - first <= last - index else b
                    result[index, joint] = (near, "review_hidden" if near is None else "review_path")
                continue
            tolerance = AGREE * min(torso_length(frames[first]["joints"]), torso_length(frames[last]["joints"]))
            for index in range(first + 1, last):
                held = drawing_of(index, drawings)
                middle = (max(held.start, first) + min(held.stop - 1, last)) / 2
                path = a + (b - a) * np.clip((middle - first) / (last - first), 0, 1)
                read = frames[index]["joints"][joint]
                if guesses[0]:
                    if read["status"] == "missing":
                        result[index, joint] = (path, GUESS)
                    continue
                if not (read["status"] == "tracked" and read.get("source") != "disputed"
                        and apart(read, path) <= tolerance):
                    result[index, joint] = (path, "review_path")
    return result


def follow(data, hints, decode, drawings, settled=()):
    """Image motion around corrected frames, for joints the model did not read.

    settled: {(frame, joint)} already decided, for which nothing is followed.
    The video is read once, in order, and only where a joint has to be followed;
    drawings only shape the answers, so none are needed here."""
    frames = data["frames"]
    width, height = data["width"], data["height"]
    cuts = [0, *data.get("cuts", []), len(frames)]
    radius = max(1, round(data["fps"] * .18))
    groups = defaultdict(list)
    for hint in hints:
        groups[hint["frame"]].append(hint)
    plans = []
    for frame, group in groups.items():
        original = frames[frame]
        section = original.get("section")
        shot = bisect_right(cuts, frame)
        left, right = max(cuts[shot - 1], frame - radius), min(cuts[shot], frame + radius + 1)
        left = 1 + max((index for index in range(left, frame) if frames[index].get("section") != section),
                       default=left - 1)
        right = min((index for index in range(frame + 1, right) if frames[index].get("section") != section),
                    default=right)
        wanted = [index for index in range(left, right)
                  if index != frame and frames[index].get("subjectPresence") != "out_of_view" and any(
                      (index, hint["joint"]) not in settled
                      and frames[index]["joints"][hint["joint"]]["status"] != "tracked" for hint in group)]
        if not wanted:
            continue
        seed = np.array([hint["point"] for hint in group], dtype=float)
        joints = original["joints"]
        torso = np.linalg.norm([joints["neck"][axis] - joints["pelvis"][axis] for axis in ("x", "y")])
        margin = np.clip(torso * .8, 38, 120)
        low = np.maximum(0, np.floor(seed.min(axis=0) - margin)).astype(int)
        high = np.minimum([width, height], np.ceil(seed.max(axis=0) + margin)).astype(int)
        plans.append((min(frame, wanted[0]), max(frame, wanted[-1]) + 1, frame, group, seed, low, high))

    def track(plan, images):
        first, end, frame, group, seed, low, high = plan
        found = []
        for indices in (list(range(frame, end)), list(range(frame, first - 1, -1))):
            if len(indices) < 2:
                continue
            points, valid = follow_points([images[index] for index in indices], seed - low)
            for distance, index in enumerate(indices[1:], 1):
                for column, hint in enumerate(group):
                    joint = hint["joint"]
                    if not valid[distance, column] or frames[index].get("subjectPresence") == "out_of_view":
                        continue
                    point = points[distance, column] + low
                    if not ((point >= low + 2) & (point < high - 2)).all():
                        continue
                    if frames[index]["joints"][joint]["status"] != "tracked":
                        found.append(((index, joint), distance, point))
        return found

    waiting = sorted(range(len(plans)), key=lambda number: plans[number][0], reverse=True)
    needed = sorted({index for plan in plans for index in range(plan[0], plan[1])})
    active, found = {}, [()] * len(plans)
    for index, image in decode(needed) if needed else ():
        while waiting and plans[waiting[-1]][0] <= index:
            active[waiting.pop()] = {}
        for number in list(active):
            first, end, *_rest, low, high = plans[number]
            if first <= index < end:
                active[number][index] = cv2.cvtColor(image[low[1]:high[1], low[0]:high[0]], cv2.COLOR_BGR2GRAY)
            if index >= end - 1:
                found[number] = track(plans[number], active.pop(number))
    # The nearest corrected frame wins; between equals, the one answered first.
    predictions = {}
    for results in found:
        for key, distance, point in results:
            if key not in predictions or distance < predictions[key][0]:
                predictions[key] = (distance, point)
    return predictions


def apply_hints(data, hints, decode, drawings=None):
    """Write the corrections into data (the automatic reading). hints: entries of
    clip2rig.pose.corrections. Returns how many other frames changed."""
    frames = data["frames"]
    as_read = [dict(frame["joints"]) for frame in frames]
    fixed, guessed, said = answers(data, hints, drawings)
    unsure = {(other, hint["joint"]) for hint in hints if hint.get("unsure")
              for other in drawing_of(hint["frame"], drawings)}
    bridged = between(data, fixed, drawings, unsure, guessed)
    seeds = [{"frame": frame, "joint": joint, "point": point} for (frame, joint), point in fixed.items()
             if point is not None and (frame, joint) not in guessed]
    predictions = follow(data, seeds, decode, drawings, {*fixed, *bridged})
    changed = set()
    for (index, joint), (_distance, point) in predictions.items():
        if (index, joint) not in fixed and (index, joint) not in bridged:
            frames[index]["joints"][joint] = {"x": float(point[0]), "y": float(point[1]),
                                              "status": "inferred", "source": "hint_flow"}
            changed.add(index)
    for (index, joint), (point, source) in bridged.items():
        read = frames[index]["joints"][joint]
        frames[index]["joints"][joint] = drawn_at(read, point) if source == GUESS else written(read, point, source)
        changed.add(index)
    for key, point in fixed.items():
        index, joint = key
        read, kind = frames[index]["joints"][joint], said.get(key)
        if key not in guessed:
            made = written(read, point, "review_hidden" if point is None else "review_hint")
        elif kind is None:          # neck or pelvis of guessed ends: nobody answered it
            frames[index]["joints"][joint] = drawn_at(read, point)
            continue
        else:                       # to every step but the drawing, the same as "hidden"
            made = drawn_at(written(read, None, GUESSED if kind == "guess" else "review_hidden"), point)
        if made["source"] in (GUESSED, "review_hidden"):
            held = drawing_of(index, drawings)
            made["drawing"] = (held.start + held.stop - 1) / 2
        frames[index]["joints"][joint] = made
        frames[index]["reviewed"] = sorted({*frames[index].get("reviewed", []), joint})
    frames[:] = remember(frames, as_read)     # how far an answer reaches: motion.reach
    return len(changed - {index for index, _joint in fixed})


def written(read, point, source):
    """The joint of the automatic reading after a review. A hidden joint stays
    where it was read and is "missing": nothing learns from it."""
    x, y = (read["x"], read["y"]) if point is None else point
    status = {"review_hint": "tracked", "review_path": "inferred"}.get(source, "missing")
    return {"x": float(x), "y": float(y), "status": status, "source": source}


def drawn_at(joint, point):
    """joint with the place to draw it, which only the finished motion takes."""
    return {**joint, GUESS: [float(point[0]), float(point[1])]}

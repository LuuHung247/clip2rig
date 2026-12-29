"""Bones that are a guess, marked and never hidden.

A joint no reader saw is still drawn where the clean-up holds it. Its state is
"missing" and a document says why ("outside" the picture, or "unread" inside
it). The bone ending there, or starting there, is drawn differently from a read
one. Hiding such bones was tried and judged worse.

The mark is settled here, once, for every view and export, so that one frame has
one answer and the style does not flicker:

- a guess shorter than SHORTEST is stretched to it. One guessed frame between
  two readings stays marked: a short spell is wrong at least as often as a long
  one, one dashed frame is a flicker, and marking a few read frames as doubtful
  costs far less than showing a wrong limb as read;
- a reading shorter than SHORTEST_READ between two guesses is marked too, so the
  style does not switch back and forth.

A cut, or the character leaving the screen, ends a spell. Only the style uses
this: states, reasons, statistics and quality checks keep the exact frames.
"""

import numpy as np

from clip2rig.motion import foreshortening

SHORTEST = .25          # seconds a mark lasts at least
SHORTEST_READ = .5      # seconds a read bone needs between two marks to show as read
# The frame field of motion.cut_off: a figure rebuilt where there was none.
REBUILT = "rebuilt"
# Frame field: joints that keep their place and status but are not declared
# measured, so their bones are drawn as guesses. A reviewed joint is exempt.
NOT_MEASURED = "notMeasured"
# Source of a joint in the automatic reading that a reviewer could not see but
# gave a position for: status "missing", as a hidden one.
GUESSED = "review_guess"
# Field of such a joint, and of one filled or computed from guesses: [x, y] to
# draw it at. No step that learns from positions reads it.
GUESS = "guess"
# Served motion's frame field {joint: [x, y]} that carries it to place().
GUESSED_AT = "guessedAt"
# What place() changed, as it was before.
BEFORE = "beforeGuess"
# Source an earlier version gave a middle point it worked out, and a path
# between two answers; today's path is "review_path". The clean-up takes such a
# joint as that version did, so no position of an old job moves.
OLD = "review_between"
# Served motion's frame field: the reviewed joints of that source, drawn as a
# guess. Such a job needs no new correction to show them dashed.
WORKED_OUT = "workedOut"
# Sources of the joints a reviewer said are not to be seen.
UNSEEN = (GUESSED, "review_hidden")
# Served motion's frame field for those: always a guess, whatever filled them.
HIDDEN = "hiddenJoints"
# The served motion's and motion.json's name for the settled mark.
FIELD = "drawAsGuess"
# Served motion's frame field, set by mark(): joints drawn outside the picture.
DRAWN_OUTSIDE = "drawnOutside"
# How every renderer of this project draws a marked bone.
PALE = .55


def ranges(flags):
    """[(start, end)) of the runs of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def in_picture(points, data):
    """(...,) whether a position lies in the picture: the frame of data, without
    its black bars where data["picture"] (x0, y0, x1, y1) says it has them."""
    x0, y0, x1, y1 = data.get("picture") or (0, 0, data["width"], data["height"])
    return ((points >= (x0, y0)) & (points < (x1, y1))).all(axis=-1)


def drawn_outside(data, names):
    """(T, J): measured joints drawn outside the picture. The reading may have
    been in it: nobody can see the joint where it is drawn. A reviewed joint
    keeps the reviewer's word."""
    found = np.zeros((len(data["frames"]), len(names)), bool)
    if "width" not in data:
        return found
    points = np.array([[(f["joints"][n]["x"], f["joints"][n]["y"]) for n in names] for f in data["frames"]], float)
    for t, f in enumerate(data["frames"]):
        if f.get("available", True):
            found[t] = [f["joints"][n]["status"] == "tracked" and n not in f.get("reviewed", ()) for n in names]
    return found & ~in_picture(points, data)


def steady(raw, shown, cuts, fps):
    """(T, J): raw marks settled as above."""
    shortest, gap = max(1, round(SHORTEST * fps)), round(SHORTEST_READ * fps)
    shown = np.asarray(shown, bool)
    out = np.asarray(raw, bool) & shown[:, None]
    edges = sorted({0, len(shown), *cuts, *(np.flatnonzero(np.diff(shown.astype(int))) + 1).tolist()})
    for start, stop in zip(edges, edges[1:]):
        if not shown[start]:
            continue
        for j in range(out.shape[1]):
            spells = ranges(out[start:stop, j])
            stretched = []
            for first, last in spells:
                spare = max(0, shortest - (last - first))
                first = max(0, min(first - spare // 2, stop - start - shortest))
                stretched.append((first, min(stop - start, max(last, first + shortest))))
            end = None
            for first, last in stretched:
                out[start + (first if end is None or first - end >= gap else end):start + last, j] = True
                end = last
    return out


def marks(names, parents, missing, shown, cuts, fps):
    """(T, J): whether the bone ending at joint j (for a root, the joint) is
    drawn as a guess. parents: index or None per joint; missing: (T, J);
    shown: (T,) place.visible of the figure."""
    raw = np.stack([missing[:, j] if p is None else missing[:, j] | missing[:, p]
                    for j, p in enumerate(parents)], 1)
    return steady(raw, shown, cuts, fps)


def as_guess(frame, name):
    """The joint of the automatic reading; an answered one of OLD read as the
    guess it is."""
    joint = frame["joints"][name]
    if joint.get("source") != OLD or name not in frame.get("reviewed", ()):
        return joint
    return {**joint, GUESS: [joint["x"], joint["y"]]}


def unplaced(data):
    """Served motion as it was before place(): what everything learns from. Only
    what place() changed is put back; anything added since stays."""
    if not any(BEFORE in frame for frame in data["frames"]):
        return data
    frames = []
    for frame in data["frames"]:
        if BEFORE in frame:
            was = frame[BEFORE]
            frame = {key: value for key, value in frame.items() if key != BEFORE}
            for key, value in was.items():
                if key in ("joints", "lengthFactors"):
                    frame[key] = {**frame[key], **value}
                elif value is None:
                    frame.pop(key, None)
                else:
                    frame[key] = value
        frames.append(frame)
    return {**data, "frames": frames}


def _aimed(joints, bones, at, hidden, read):
    """{name: joint} of what moves on a rig of fixed bones. A guess is aimed at
    as a reading would be: the bone ending there turns towards it, the bones
    below start from where it ends and are aimed at their own readings (read),
    else keep their direction. No bone changes its length."""
    made = {}
    root = bones[0][0]
    if root in at:
        made[root] = {"x": float(at[root][0]), "y": float(at[root][1]), "status": "missing"}
    for start, end in bones:                    # from the root outwards
        if start not in made and end not in at:
            continue
        old = joints[end]
        base = made.get(start, joints[start])
        base = np.array((base["x"], base["y"]))
        along = np.array((old["x"] - joints[start]["x"], old["y"] - joints[start]["y"]))
        size = np.linalg.norm(along)
        if end in at:
            towards = np.subtract(at[end], base)
        elif end not in hidden and read[end]["status"] != "missing":
            towards = np.array((read[end]["x"], read[end]["y"])) - base
        else:
            towards = along
        if np.linalg.norm(towards) < 1e-6:
            towards = along
        x, y = base + towards * (size / max(np.linalg.norm(towards), 1e-9))
        made[end] = {**old, "x": float(x), "y": float(y), "status": "missing" if end in at else old["status"]}
    return made


def place(data, read=None):
    """The finished served motion with every guessed joint drawn where it was
    said. Its status is "missing", so that exports learn no proportion from it
    either. It moves no other frame, length or size. On fixed bones
    ("referenceLengths" without "lengthFactors") the bones stay fixed: see
    _aimed; read: the frames as they were read, for it. Elsewhere only the
    guessed joint moves. The head circle of a guessed face lies towards it, and
    the head of a face nobody saw is not declared read."""
    if not any(GUESSED_AT in frame or HIDDEN in frame for frame in data["frames"]):
        return data
    lengths = data.get("referenceLengths")
    fixed = lengths is not None and "lengthFactors" not in data["frames"][0]
    frames = []
    for t, frame in enumerate(data["frames"]):
        at = frame.get(GUESSED_AT, {}) if frame.get("available", True) else {}
        hidden = [*frame.get(HIDDEN, ()), *(name for name in at if name not in frame.get(HIDDEN, ()))]
        unread_head = "nose" in hidden and frame.get("headState") == "tracked"
        if not at and not unread_head:
            frames.append(frame)
            continue
        if at and fixed:
            moved = _aimed(frame["joints"], data["bones"], at, hidden, (read or data["frames"])[t]["joints"])
        else:
            moved = {name: {"x": float(x), "y": float(y), "status": "missing"} for name, (x, y) in at.items()}
        joints = {**frame["joints"], **moved}
        made = {**frame, "joints": joints, **({HIDDEN: hidden} if hidden else {})}
        was = {"joints": {name: frame["joints"][name] for name in moved}}
        if unread_head:
            made["headState"] = "inferred"
        if at and lengths and "lengthFactors" in frame:
            factors = dict(frame["lengthFactors"])
            for start, end in data["bones"]:
                if start in at or end in at:
                    size = np.hypot(joints[end]["x"] - joints[start]["x"], joints[end]["y"] - joints[start]["y"])
                    factors[end] = float(max(foreshortening.MIN_FACTOR,
                                             size / max(lengths[end] * frame.get("scale", 1.), 1e-9)))
            made["lengthFactors"] = factors
            was["lengthFactors"] = {end: value for end, value in frame["lengthFactors"].items()
                                    if factors[end] != value}
        # On fixed bones the head travels with its neck; elsewhere it stays where it was.
        if "headOffset" in frame and ("nose" in at or "neck" in at and not fixed):
            neck, before = joints["neck"], frame["joints"]["neck"]
            offset = np.asarray(frame["headOffset"], float)
            if not fixed:
                offset = offset + (before["x"] - neck["x"], before["y"] - neck["y"])
            if "nose" in at:
                towards = np.array((joints["nose"]["x"] - neck["x"], joints["nose"]["y"] - neck["y"]))
                if (size := np.linalg.norm(towards)) > 1e-6:
                    offset = towards / size * np.linalg.norm(frame["headOffset"])
            made["headOffset"] = [round(float(value), 2) for value in offset]
        was.update({key: frame.get(key) for key in (HIDDEN, "headState", "headOffset")
                    if made.get(key) != frame.get(key)})
        frames.append({**made, BEFORE: was})
    return {**data, "frames": frames}


def mark(data):
    """Served motion with frame[FIELD]: the bones, named by their end joint,
    drawn as a guess. Frames without one do not get the field. A frame without a
    pose of its own also gets "drawn": whether its held one is drawn."""
    from clip2rig.interchange.place import visible_frames

    frames = data["frames"]
    if not frames:
        return data
    names = list(frames[0]["joints"])
    index = {name: i for i, name in enumerate(names)}
    parents = [None] * len(names)
    for start, end in data["bones"]:
        if start in index and end in index:
            parents[index[end]] = index[start]
    missing = np.array([[f["joints"][n]["status"] == "missing" for n in names] for f in frames], bool)
    for name in {n for f in frames for n in f.get("unreadMidpoints", ())}:
        missing[:, index[name]] |= [name in f.get("unreadMidpoints", ()) for f in frames]
    for field in (HIDDEN, WORKED_OUT):
        for name in {n for f in frames for n in f.get(field, ())}:
            missing[:, index[name]] |= [name in f.get(field, ()) for f in frames]
    for name in {n for f in frames for n in f.get("outsidePicture", ())}:
        missing[:, index[name]] |= [name in f.get("outsidePicture", ()) for f in frames]
    for t, f in enumerate(frames):
        for name in set(f.get(NOT_MEASURED, ())) - set(f.get("reviewed", ())):
            missing[t, index[name]] = True
    if "nose" in index:       # a filled head, or one outside the picture, is a guess
        missing[:, index["nose"]] |= [f.get("headState") in ("inferred", "missing") for f in frames]
    available = [bool(f.get("available", True)) for f in frames]
    fps = float(data["fps"])
    shown = visible_frames({"fps": fps, "frames": frames})
    # A rebuilt frame's marks are its own: the other frames are settled as if it
    # had not been rebuilt, so a rebuild changes no style outside itself.
    rebuilt = np.array([bool(f.get(REBUILT)) for f in frames])
    before = np.array([f.get(REBUILT) == "drawn" if rebuilt[t] else shown[t] for t, f in enumerate(frames)])
    found = marks(names, parents, missing | rebuilt[:, None], before, data.get("cuts", ()), fps)
    own = np.stack([missing[:, j] if p is None else missing[:, j] | missing[:, p] for j, p in enumerate(parents)], 1)
    found[rebuilt] = own[rebuilt]
    # A joint drawn outside the picture marks its own bone on its own frame only:
    # stretched like the other marks, it would spill onto joints read in view.
    outside = drawn_outside(data, names)
    found |= outside
    made = [{k: v for k, v in f.items() if k not in (FIELD, "drawn", DRAWN_OUTSIDE)} for f in frames]
    for t in np.flatnonzero(outside.any(1)):
        made[t][DRAWN_OUTSIDE] = [names[j] for j in np.flatnonzero(outside[t])]
    for t in np.flatnonzero(~np.array(available)):
        made[t]["drawn"] = bool(shown[t])
    for t in np.flatnonzero(found.any(1)):
        made[t][FIELD] = [names[j] for j in np.flatnonzero(found[t])]
    return {**data, "frames": made}


# ---- motion.json --------------------------------------------------------------

def column(character):
    """(T, J) in the order of character["joints"]; a document without the field
    has nothing marked."""
    marked = character.get(FIELD, {})
    count = len(character["present"])
    return np.stack([np.asarray(marked.get(j["name"], np.zeros(count)), bool) for j in character["joints"]], 1)


def reasons(character, width, height):
    """{joint: [None, "outside" or "unread" per frame]} for the joints ever missing."""
    out = {}
    edge = 1e-5             # positions are written with five decimals: the border is inside
    for joint in character["joints"]:
        name = joint["name"]
        missing = np.asarray(character["states"][name]) == "missing"
        if not missing.any():
            continue
        xy = np.asarray(character["positions"][name], float)
        inside = (np.abs(xy[:, 0]) <= width / height + edge) & (np.abs(xy[:, 1]) <= 1 + edge)
        out[name] = [None if not gone else "unread" if seen else "outside" for gone, seen in zip(missing, inside)]
    return out


def spells(doc):
    """[(character id, joint name, start, end)) of every marked spell."""
    out = []
    for character in doc["characters"]:
        found = column(character)
        out += [(character["id"], joint["name"], start, end)
                for j, joint in enumerate(character["joints"]) for start, end in ranges(found[:, j])]
    return out


def changes(spans, count, word="guessed"):
    """[(frame, text)] where the set of guessed things changes, for a timeline.
    spans: [(label, start, end))."""
    out, before = [], []
    for t in sorted({edge for _label, start, end in spans for edge in (start, end) if edge < count}):
        now = list(dict.fromkeys(label for label, start, end in spans if start <= t < end))
        if now != before:
            out.append((t, f"{word}: " + ", ".join(now) if now else f"end {word}"))
            before = now
    return out


def listed(spans):
    """"label first-last; ...", frames counted from 1 as animation programs show them."""
    return "; ".join(f"{label} {start + 1}" + (f"-{end}" if end > start + 1 else "") for label, start, end in spans)


# the joints as the page names them
JOINT_WORDS = {"hips": "hips", "neck": "neck", "head": "head", "nose": "nose", "shoulder": "shoulder", "elbow": "elbow",
               "wrist": "wrist", "hip": "hip", "knee": "knee", "ankle": "ankle"}


def joint_words(name):
    """"wrist_R" as "right wrist"; a name not in the list stays as it is."""
    base, _, side = name.rpartition("_") if name.endswith(("_L", "_R")) else (name, "", "")
    if base not in JOINT_WORDS:
        return name
    return {"L": "left ", "R": "right ", "": ""}[side] + JOINT_WORDS[base]


def summary(found, room=700, words=joint_words, file="This file", advice=""):
    """spells() in words, for a file that cannot carry them; "" without any.
    Frames are counted from 1, as on screen. One short line, then the list on a
    line of its own (the page shows it on demand), cut at about `room`
    characters because it travels in a header. words: what a name is shown as; a
    file whose bones carry their own names passes str. file, advice: which file it is and what to do about it."""
    if not found:
        return ""
    listed, used = [], 0
    for who, joint, start, end in found:
        text = f"{who} {words(joint)} {start + 1}" + (f"-{end}" if end > start + 1 else "")
        if used + len(text) > room:
            listed.append(f"and {len(found) - len(listed)} more stretches, see motion.json or CSV (frames there count from 0)")
            break
        listed.append(text)
        used += len(text) + 2
    return (f"{file} cannot shade guessed bones: {len(found)} guessed stretches (character, "
            f"{'bone' if words is str else 'last joint of the bone'}, frames from 1).{advice and ' '}{advice}\n"
            f"Each range: {'; '.join(listed)}.\n")

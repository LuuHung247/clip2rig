"""Joint corrections of a reviewer (an AI agent or a person) that add up.

The job keeps them in corrections.json next to the automatic reading, so they
can be applied again from it at any time:

    points   one entry per (frame, joint): a position, a guessed position,
             hidden, "unsure", or "ok" (somebody looked at the joint as drawn
             and agreed: a statement, which the cleaning never sees)
    history  what each step changed, newest last, for undo
    reading  hash of the automatic reading the points were placed on; points of
             another reading (a new tracking run) are never applied
    legacy   the current set was sent in the old replace-everything form

A caller names the version it looked at (version()): the rig and the set.
"""

import hashlib
import json
import math
import shutil
from uuid import uuid4

from clip2rig.reading import answers
from clip2rig.motion.guess import FIELD as DASHED, GUESS, as_guess

from .joint_hints import drawing_of, has_no_rig

FILE = "corrections.json"
MAX_HISTORY = 50
ALIASES = {"head": "nose", **{f"{side}_{ours}": f"{side}_{theirs}" for side in ("left", "right")
                             for ours, theirs in (("wrist", "front_paw"), ("ankle", "hind_paw"))}}
# The joint each one hangs from in the rig, and the two whose middle the hung-from trunk joints are.
ABOVE = {"nose": "neck", "neck": "pelvis",
         **{f"{side}_{low}": f"{side}_{high}" for side in ("left", "right")
            for low, high in (("elbow", "shoulder"), ("front_paw", "elbow"), ("knee", "hip"), ("hind_paw", "knee"))},
         **{f"{side}_{low}": high for side in ("left", "right") for low, high in (("shoulder", "neck"),
                                                                                  ("hip", "pelvis"))}}
MIDDLE_OF = {"neck": ("left_shoulder", "right_shoulder"), "pelvis": ("left_hip", "right_hip")}

class Stale(ValueError):
    """The caller looked at data that has since changed."""


def reading_path(folder):
    """The automatic reading of a job: rig.json until corrections change it."""
    original = folder / "automatic-rig.json"
    return original if original.is_file() else folder / "rig.json"


def reading_hash(folder):
    try:
        return hashlib.sha256(reading_path(folder).read_bytes()).hexdigest()[:16]
    except FileNotFoundError:
        return None


def place(source, target):
    """Copy so that target is always one whole file."""
    staged = target.with_name(target.name + ".build")
    shutil.copyfile(source, staged)
    staged.replace(target)


def load(folder, hints=()):
    """The store of a job. hints: the set an older job holds in its meta.json."""
    store = answers(folder / FILE, None)
    if store is None:
        store = {"points": list(hints), "history": [], "legacy": bool(hints)}
    reading = reading_hash(folder)
    if store["points"] and store.get("reading", reading) != reading:
        store = replace(store, [])
    return {**store, "reading": reading}


def save(folder, store):
    staged = folder / (FILE + ".build")
    staged.write_text(json.dumps(store, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    staged.replace(folder / FILE)


def by_place(points):
    return {(entry["frame"], entry["joint"]): entry for entry in points}


def replace(store, points, legacy=False):
    """A new store with these points; the set they replace can be brought back."""
    before, after = by_place(store["points"]), by_place(points)
    entry = {"id": uuid4().hex[:12],     # an undo may name it, so that it takes back nothing else
             "restore": [before[key] for key in before if before[key] != after.get(key)],
             "drop": [list(key) for key in after if key not in before],
             **{key: store[key] for key in ("legacy", "reading") if key in store}}
    # "ever": there were points once, which no undo and no full history takes away
    return {**store, **({"ever": True} if points or store["points"] else {}),
            "points": points, "history": [*store["history"], entry][-MAX_HISTORY:],
            "legacy": legacy and bool(points)}


def aside_step(store):
    """The last step, when it is a run setting the set aside and nothing was placed since."""
    step = store["history"][-1] if store["history"] else None
    return step if step and step.get("aside") and not placed(store["points"]) else None


def asked(drawings, answer=None):
    """{(frame, joint)} one call's answers speak of; answer: only those answered so."""
    return {(drawing["frame"], ALIASES.get(name, name))
            for drawing in drawings or () for name, given in drawing["joints"].items()
            if answer is None or given == answer}


def authored(before, after, written, by, dropped=()):
    """after, the store this call by `by` made of before, with a note of who wrote:
    "agent": the points an agent wrote; "writers": everybody who ever changed the
    set, "unknown" for what was there before anybody was noted. written: the
    points of this call. The step this call added to the history says who took it.

    "removed": the [frame, joint] a person or an unknown writer last took away, by
    an answer (dropped: those it names, stored or not), a whole set or an undo."""
    history = after.get("history", [])
    if history and len(history) >= len(before["history"]) and history[-1:] != before["history"][-1:]:
        after = {**after, "history": [*history[:-1], {**history[-1], "by": by}]}
    writers = before.get("writers")
    if writers is None:
        writers = ["unknown"] if before["points"] or before.get("ever") else []
    agents = before.get("agent", [])
    if by == "agent":
        agents = [*agents, *(point for point in written if point not in agents)]
    else:
        named = {(point["frame"], point["joint"]) for point in written}
        agents = [point for point in agents if (point["frame"], point["joint"]) not in named]
    removed = {tuple(key) for key in before.get("removed", [])}
    if by != "agent":
        removed |= by_place(before["points"]).keys() - by_place(after["points"]).keys() | set(dropped)
    removed -= by_place(after["points"]).keys()
    return {**after, "agent": agents, "writers": sorted({*writers, by}),
            "removed": [list(key) for key in sorted(removed)]}


def undo(store):
    if not store["history"]:
        raise ValueError("There is no fix step left to undo.")
    previous = store["history"][-1]
    points = by_place(store["points"])
    for frame, joint in previous["drop"]:
        points.pop((frame, joint), None)
    points.update(by_place(previous["restore"]))
    if points and previous.get("reading", store.get("reading")) != store.get("reading"):
        raise ValueError("The earlier points belong to an old detection and cannot be applied again.")
    return {**store, "points": [points[key] for key in sorted(points)], "legacy": previous["legacy"],
            "history": store["history"][:-1]}


def version(folder, store):
    digest = hashlib.sha256((folder / "rig.json").read_bytes())
    points = sorted(store["points"], key=lambda entry: (entry["frame"], entry["joint"]))
    digest.update(json.dumps(points, sort_keys=True).encode())
    return digest.hexdigest()[:12]


def placed(points):
    """The entries that tell the cleaning something: all but the "ok" statements."""
    return [entry for entry in points if not entry.get("ok")]


def looked_at(points, held):
    """The frames of the drawings somebody agreed with."""
    return {frame for entry in points if entry.get("ok") for frame in drawing_of(entry["frame"], held)}


def changed_here(known, before, frame, joint):
    """Whether this call gave, hid or removed a place of this joint on this frame; the neck and the
    pelvis also move when both ends they lie between do."""
    new, old = known.get((frame, joint)), before.get((frame, joint))
    if new != old and any(entry and ("point" in entry or "guess" in entry or entry.get("hidden"))
                          for entry in (new, old)):
        return True
    ends = MIDDLE_OF.get(joint)
    return bool(ends) and all(changed_here(known, before, frame, end) for end in ends)


def carried(known, before, frames, frame, name, held):
    """Whether what this call changes would draw this joint elsewhere (motion.reach): a joint it hangs
    from on this drawing, or, for one not read, the joint or one it hangs from on a frame reached from
    here through frames that do not read it."""
    chain = [name]
    while chain[-1] in ABOVE:
        chain.append(ABOVE[chain[-1]])
    if any(changed_here(known, before, other, joint) for other in drawing_of(frame, held) for joint in chain[1:]):
        return True

    def unread(index):
        return frames[index]["joints"][name].get("status") == "missing"

    for step in (-1, 1):
        other = frame + step
        while unread(frame) and 0 <= other < len(frames):
            if any(changed_here(known, before, other, joint) for joint in chain):
                return True
            if not unread(other):
                break
            other += step
    return False


def answered(known, frame, name, frames, held, new):
    """The point, guess or "hidden" stored for this joint of this drawing: the frame's
    own, else one given in this call (new: {(frame, joint)}), else an older one."""
    for other in (frame, *sorted(drawing_of(frame, held), key=lambda other: (other, name) not in new)):
        entry = known.get((other, name), {})
        if (("point" in entry or "guess" in entry or entry.get("hidden"))
                and frames[other].get("section") == frames[frame].get("section")):
            return entry
    return None


def inside(point, info):
    return (isinstance(point, list) and len(point) == 2 and all(type(axis) in (int, float) for axis in point)
            and 0 <= point[0] < info["width"] and 0 <= point[1] < info["height"])


# A drawing's answers are a shift when at least SHIFT_JOINTS of them, and more than half, lie further than
# SHIFTED of the figure's larger side from where the joint is drawn, about the same way (SAME_WAY: the
# length of the mean direction), and the trunk went with them: at least half of the shoulders and hips
# answered. A wrong turn of picture into video pixels moves the trunk too; raising or folding limbs does not.
# With no shoulder or hip answered, the joints gone that way must be of at least SHIFT_LIMBS limbs.
SHIFTED, SHIFT_JOINTS, SAME_WAY, SHIFT_LIMBS = .15, 4, .7, 3
TRUNK = frozenset(f"{side}_{part}" for side in ("left", "right") for part in ("shoulder", "hip"))
LIMBS = {f"{side}_{part}": (side, limb) for side in ("left", "right")
         for limb, parts in (("arm", ("elbow", "front_paw")), ("leg", ("knee", "hind_paw"))) for part in parts}


def moves(drawing, frame):
    """[(joint as answered, dx, dy)] of the answers of one drawing that give a place; frame: as drawn."""
    found = []
    for given, answer in drawing["joints"].items():
        joint = frame["joints"].get(ALIASES.get(given, given))
        place = next(iter(answer.values()), None) if isinstance(answer, dict) else answer
        if joint and isinstance(place, list) and len(place) == 2 and all(type(v) in (int, float) for v in place):
            found.append((given, place[0] - joint["x"], place[1] - joint["y"]))
    return found


def shifted(drawings, pictured):
    """[(frame, moves)] of the drawings that are moved as a whole without saying "moved": "meant".
    pictured: gives the frames as drawn; asked only when a drawing answers enough joints to be one."""
    found, frames = [], None
    for drawing in drawings:
        try:
            if drawing.get("moved") == "meant" or drawing["frame"] < 0 or len(drawing["joints"]) < SHIFT_JOINTS:
                continue
            frames = pictured() if frames is None else frames
            frame = frames[drawing["frame"]]
            if has_no_rig(frame):
                continue
            given = moves(drawing, frame)
        except (KeyError, IndexError, TypeError, AttributeError):     # merge says what is wrong with them
            continue
        xs, ys = ([joint[axis] for joint in frame["joints"].values()] for axis in "xy")
        limit = SHIFTED * max(max(xs) - min(xs), max(ys) - min(ys), 1)
        if _as_a_whole(drawing["joints"], given, limit):
            found.append((drawing["frame"], given))
    return found


def _as_a_whole(answers, given, limit):
    """Whether these moves of one drawing are a shift of the whole figure; see SHIFTED."""
    far = {ALIASES.get(name, name): (dx / math.hypot(dx, dy), dy / math.hypot(dx, dy))
           for name, dx, dy in given if math.hypot(dx, dy) > limit}
    if len(far) < SHIFT_JOINTS or 2 * len(far) <= len(given):
        return False
    mean = [sum(axis) / len(far) for axis in zip(*far.values())]
    if math.hypot(*mean) <= SAME_WAY:
        return False
    # "ok" says the joint is where it is drawn: a trunk that stayed
    trunk = {ALIASES.get(name, name) for name, _dx, _dy in given} | \
        {ALIASES.get(name, name) for name, answer in answers.items() if answer == "ok"}
    if trunk := trunk & TRUNK:
        went = [name for name in trunk & far.keys()
                if sum(a * b for a, b in zip(far[name], mean)) > SAME_WAY * math.hypot(*mean)]
        return 2 * len(went) >= len(trunk)
    return len({LIMBS[name] for name in far if name in LIMBS}) >= SHIFT_LIMBS


def moved_lines(drawings_moves):
    """How far each joint goes, a line a drawing."""
    return [f"frame {frame}: " + ", ".join(f"{name} {math.hypot(dx, dy):.0f} px ({dx:+.0f},{dy:+.0f})"
                                           for name, dx, dy in given)
            for frame, given in drawings_moves if given]


def merge(points, drawings, info, frames, held=None):
    """points plus one call's answers, latest answer per (frame, joint) winning.

    drawings: [{"frame": n, "joints": {name: [x, y] | {"guess": [x, y]} | "hidden" | "ok" | "unsure"
    | "remove"}}].
    frames: the rig as drawn in the pictures (clip2rig.shown). "ok" is a statement, not a place: it
    adds an {"ok": True} entry and leaves an answer already there. Only where this call changes what
    would carry the joint is the drawn position pinned (carried; held: [(start, end)] of the drawings)."""
    if not isinstance(drawings, list) or not drawings:
        raise ValueError("A list of drawings is needed.")
    known = by_place(points)
    before = dict(known)
    asked, confirmed = set(), []
    for drawing in drawings:
        frame = drawing.get("frame") if isinstance(drawing, dict) else None
        answers = drawing.get("joints") if isinstance(drawing, dict) else None
        if type(frame) is not int or not 0 <= frame < info["frameCount"] or not isinstance(answers, dict):
            raise ValueError("Each drawing needs a frame of the video and joints.")
        for given, answer in answers.items():
            name = ALIASES.get(given, given)
            if name not in frames[frame]["joints"]:
                raise ValueError(f"Frame {frame}: there is no joint {given}.")
            if (frame, name) in asked:
                raise ValueError(f"Frame {frame}: joint {given} is answered twice.")
            asked.add((frame, name))
            if answer == "ok":
                confirmed.append((frame, given, name))
                continue
            entry = {"frame": frame, "joint": name}
            if answer == "remove":
                known.pop((frame, name), None)
                continue
            if answer != "unsure" and has_no_rig(frames[frame]):
                raise ValueError(f"Frame {frame}: the person is not followed yet, joints cannot be fixed. Fix the person mark first.")
            if answer == "hidden":
                entry["hidden"] = True
            elif answer == "unsure":
                entry["unsure"] = True
            elif inside(answer, info):
                entry["point"] = answer
            elif isinstance(answer, dict) and list(answer) == ["guess"] and inside(answer["guess"], info):
                entry["guess"] = answer["guess"]
            else:
                raise ValueError(f"Frame {frame}, {given}: [x, y] inside the picture, "
                                 '{"guess": [x, y]}, hidden, ok, unsure or remove is needed.')
            known[frame, name] = entry
    # "ok" last, so that it sees every point of this call whatever the order.
    new = asked - {(frame, name) for frame, _given, name in confirmed}
    for frame, given, name in confirmed:
        if has_no_rig(frames[frame]):
            raise ValueError(f"Frame {frame}: the person is not followed yet, joints cannot be fixed. Fix the person mark first.")
        statement = {"frame": frame, "joint": name, "ok": True}
        if answered(known, frame, name, frames, held, new):     # what was answered stands
            known.setdefault((frame, name), statement)
            continue
        if not frames[frame].get("available", True):
            raise ValueError(f"Frame {frame}: no skeleton is drawn, there is nothing to 'ok'. Give [x, y].")
        shown = as_guess(frames[frame], name)
        if GUESS not in shown:
            if shown.get("status") == "missing" and name not in frames[frame].get(DASHED, ()):  # nothing drawn
                raise ValueError(f"Frame {frame}: joint {given} is missing, there is no point to 'ok'. "
                                 "Give [x, y] or hidden.")
            if not inside([shown["x"], shown["y"]], info):
                raise ValueError(f"Frame {frame}: joint {given} is drawn outside the picture and cannot be 'ok'. Give hidden.")
        if not carried(known, before, frames, frame, name, held):
            known.setdefault((frame, name), statement)
            continue
        # pinned as drawn: a joint whose place is not read stays a guess, so it stays dashed
        kind = "guess" if GUESS in shown or shown.get("status") == "missing" else "point"
        place = shown[GUESS] if GUESS in shown else [shown["x"], shown["y"]]
        known[frame, name] = {"frame": frame, "joint": name, kind: place}
    return [known[key] for key in sorted(known)]

"""How large a person's head is, as somebody who saw it said.

A job keeps the answers in head-size.json beside its rig:

    marks    {"id", "frame", "radius" (picture pixels), "centre" (only to show), "by", "everywhere"}
    history  the marks before each change, for undo
    requests  ids of the last requests that changed it
    tracked  whom the job tracked when they were said; "dropped" says why they went

One mark per shot. In its own shot the radius is the automatic radius times
mark / automatic on the frame it was said on, so a mark that agrees with the
automatic changes nothing. It touches no other shot unless "everywhere" says
so: then every shot without a mark is scaled by that same ratio. One mark at
most says so, the newest. The mark is kept as said and read against whatever
the rig is now. A rig without any automatic radius follows the size of the
figure instead (figure_sizes). Without a mark nothing here runs.
"""

import hashlib
import json
import uuid

import numpy as np

from clip2rig import atomic, reading
from clip2rig.motion.readings import joint_arrays, runs
from clip2rig.motion.fixed_bones import SCALE_CUTOFF, bone_sizes, median_lengths
from clip2rig.motion.motion_filter import lowpass

FILE = "head-size.json"
PERSON = "user"
MAX_HISTORY = 50
# Bones along the body a frame needs to say how large the figure is (all of them
# where it has fewer), and how far one frame's size may be from the usual one.
BONES_NEEDED, SIZE_LIMITS = 2, (.05, 20.)
# A bone this long among its own readings, per unit of size, is taken as unforeshortened.
FULL_LENGTH = 90
# A frame with no more than half the bones is doubted below this share of its shot's usual size.
FAR_BELOW = .5
# Bones across the body turn with it: their length does not say how far it is.
ACROSS = ("shoulder", "hip")


class Refused(ValueError):
    """An agent tried to change what a person said."""


def load(folder):
    store = reading.answers(folder / FILE, None)
    if store is None:
        return {"marks": [], "history": [], "requests": []}
    return {**store, "marks": list(store["marks"]), "history": list(store["history"]),
            "requests": list(store.get("requests", ()))}


def save(folder, store):
    atomic.write_text(folder / FILE, json.dumps(store, separators=(",", ":"), allow_nan=False))


def mirror(job, copy):
    """Give a scene's copy of a job what was said of its head."""
    source, target = job / FILE, copy / FILE
    text = source.read_text(encoding="utf-8") if source.is_file() else None
    if text is not None and (not target.is_file() or target.read_text(encoding="utf-8") != text):
        atomic.write_text(target, text)


def in_use(marks):
    """A person's marks; an agent's only where no person has said anything."""
    said = [mark for mark in marks if mark["by"] == PERSON]
    return said or marks


def key(marks):
    """Names what these marks make of a job's motion; "" without any."""
    said = [[mark["frame"], mark["radius"], mark.get("everywhere", False)] for mark in in_use(marks)]
    return hashlib.sha256(json.dumps(sorted(said)).encode()).hexdigest()[:12] if said else ""


def said_by_person(store):
    """Whether a person ever gave this job a head size, a dropped one too."""
    steps = [store["marks"], *(step["marks"] for step in store["history"])]
    return (bool(store.get("person")) or any(mark["by"] == PERSON for marks in steps for mark in marks)
            or any(step["by"] == PERSON for step in store["history"]))


def forget(store, tracked):
    """The store for a job that now tracks `tracked`: said of somebody else (or
    perhaps so), the marks go, and no undo brings them back."""
    if not store["marks"] and not store["history"] or store.get("tracked") == tracked:
        return store
    said = {"dropped": "The chosen head size was removed because the new run changed the person marks. Set it again if still needed."} if store["marks"] else {}
    if said_by_person(store):
        said["person"] = True
    return {"marks": [], "history": [], "requests": store["requests"], **said}


def bound(store, tracked):
    """The store said of the person the job tracks now."""
    return {**{name: value for name, value in store.items() if name != "dropped"}, "tracked": tracked}


def markable(frame):
    """Whether the person is on the frame and the head there is measured, not filled in."""
    if frame.get("heldByOther") or frame.get("available") is False or frame.get("subjectPresence") == "out_of_view":
        return False
    if "headState" in frame:
        return frame["headState"] == "tracked"
    return frame["joints"]["neck"]["status"] != "missing"


def _may(store, by, marks=()):
    if by != PERSON and any(mark["by"] == PERSON for mark in (*store["marks"], *marks)):
        raise Refused("A person chose the head size of this character; only a person can change it.")


def _changed(store, marks, by):
    return {**store, "marks": marks, "history": [*store["history"], {"marks": store["marks"], "by": by}][-MAX_HISTORY:]}


def noted(store, request):
    """The store with the request that changed it on record, so that one taken up
    again after a crash is not applied twice."""
    return {**store, "requests": [*store.get("requests", ()), request][-MAX_HISTORY:]}


def put(store, frame, radius, by, centre=None, everywhere=False, cuts=()):
    """A new store with this mark in place of the one of its shot. everywhere:
    shots without a mark of their own are scaled like this one, by this mark
    alone."""
    _may(store, by)
    mark = {"id": uuid.uuid4().hex[:12], "frame": frame, "radius": radius, "by": by, "everywhere": everywhere,
            **({"centre": centre} if centre else {})}
    shot = lambda at: sum(cut <= at for cut in set(cuts))
    others = [{**m, "everywhere": False} if everywhere else m
              for m in store["marks"] if shot(m["frame"]) != shot(frame)]
    return _changed(store, sorted([*others, mark], key=lambda m: m["frame"]), by)


def clear(store, by):
    _may(store, by)
    if not store["marks"]:
        raise ValueError("There is no head size mark to remove.")
    return _changed(store, [], by)


def remove(store, mark_id, by):
    _may(store, by)
    left = [mark for mark in store["marks"] if mark["id"] != mark_id]
    if len(left) == len(store["marks"]):
        raise ValueError("There is no such head size mark.")
    return _changed(store, left, by)


def undo(store, by):
    """The marks as they were before the last change."""
    if not store["history"]:
        raise ValueError("There is no head size choice left to undo.")
    last = store["history"][-1]
    _may(store, by, last["marks"])
    if by != PERSON and last.get("by") == PERSON:     # it may bring back what they removed
        raise Refused("The latest head size step is a person's: only a person can undo it.")
    return {**store, "marks": last["marks"], "history": store["history"][:-1]}


def _running_median(values, window):
    padded = np.pad(values, window, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * window + 1), axis=1)


def _ratios(sizes, measured, lengths, needed):
    """Per frame the upper quartile of its measured bones' length ratios, NaN
    under `needed` of them."""
    ratios = np.column_stack([sizes[end] / lengths[end] for end in sizes])
    seen = np.column_stack([measured[end] for end in sizes])
    return np.array([np.percentile(row[on], 75) if on.sum() >= needed else np.nan for row, on in zip(ratios, seen)])


def _scale(ratios, shot, rate):
    """A shot's size per frame from the frames that show it: between two of them
    from one to the other, before the first and after the last the shot's usual."""
    scale = np.ones(len(ratios))
    window = max(1, round(rate * .25))
    for begin, end in runs(np.ones(len(ratios), dtype=bool), list(shot)):
        values = ratios[begin:end]
        known = np.flatnonzero(np.isfinite(values))
        if not len(known):
            continue
        usual = np.median(values[known])
        values = np.interp(np.arange(end - begin), known, values[known], left=usual, right=usual)
        scale[begin:end] = lowpass(_running_median(values, window), rate, SCALE_CUTOFF)
    return np.clip(scale, *SIZE_LIMITS)


def shots(count, cuts):
    cuts = set(cuts)
    return np.array([sum(c <= i for c in cuts) for i in range(count)])


def figure_sizes(served):
    """The size of the figure per frame relative to its usual one. From the
    lengths of the less foreshortened bones, as the fixed bones' scale, but
    continuous over a whole shot: a tracked section's end changes no size. A
    frame shows the size with BONES_NEEDED bones along the body; a shot without
    any takes the nearest in time. Less than that (one bone, or a shoulder's or
    hip's width) may only raise it: foreshortening and turning make a bone
    shorter than it is, never longer. 1 everywhere where no bone ever shows."""
    frames = served["frames"]
    count = len(frames)
    names, points, statuses = joint_arrays(served)
    indices = {name: i for i, name in enumerate(names)}
    bones = [(a, b) for a, b in served.get("bones") or (("pelvis", "neck"), ("neck", "nose"))
             if a in indices and b in indices]
    scale = np.ones(count)
    if not bones:
        return scale
    active = np.array([f.get("available", True) and not f.get("rebuilt") for f in frames], dtype=bool)
    shot = shots(count, served.get("cuts", ()))
    rate = float(served.get("fps", 24.))
    sizes, trusted, measured = bone_sizes(points, statuses, active, bones, indices)
    along = [end for _start, end in bones if not end.endswith(ACROSS)]
    needed = min(BONES_NEEDED, len(along))
    shown_bones = np.column_stack([measured[end] for end in along]).sum(axis=1) if along else np.zeros(count, int)
    strong = shown_bones >= needed if along else np.zeros(count, dtype=bool)
    lengths = median_lengths(sizes, trusted, np.ones(count))
    for _pass in range(2):
        if strong.any():
            # A few bones that say the figure is far smaller than the rest of its shot
            # does are more likely foreshortened: doubted like a single one.
            ratios = _ratios({end: sizes[end] for end in along}, measured, lengths, needed)
            few = 2 * shown_bones <= len(along)
            for k in np.unique(shot[strong]):
                here = (shot == k) & np.isfinite(ratios)
                usual = np.median(ratios[here & ~few] if (here & ~few).any() else ratios[here])
                strong[here & few & (ratios < FAR_BELOW * usual)] = False
            ratios = _ratios({end: sizes[end] for end in along},
                             {end: measured[end] & strong for end in along}, lengths, needed)
            scale = _scale(ratios, shot, rate)
        lengths = median_lengths(sizes, trusted, scale)
    shown = np.isin(shot, shot[strong])
    if shown.any():
        known = np.flatnonzero(shown)
        after = np.clip(np.searchsorted(known, np.arange(count)), 0, len(known) - 1)
        before = np.clip(after - 1, 0, len(known) - 1)
        nearest = np.where(np.arange(count) - known[before] <= known[after] - np.arange(count),
                           known[before], known[after])
        scale = np.where(shown, scale, scale[nearest])
    bound = np.zeros(count)
    for end, size in sizes.items():
        # Its length where the size is known; on any frame for a bone never seen there.
        known = trusted[end] & strong if (trusted[end] & strong).any() else trusted[end]
        values = size[known] / scale[known]
        if len(values):
            full = np.percentile(values, FULL_LENGTH)
            bound = np.where(measured[end], np.maximum(bound, size / max(full, 1e-6)), bound)
    window = max(1, round(rate * .25))
    result = scale.copy()
    for k in np.unique(shot):
        here = shot == k
        if not strong[here].all():
            raised = np.maximum(scale[here], _running_median(bound[here], window))
            # Smoothed again, so that a raise comes in without a step.
            result[here] = lowpass(np.where(strong[here], scale[here], raised), rate, SCALE_CUTOFF)
    return np.clip(result, *SIZE_LIMITS)


def sources(served, marks):
    """For every shot, the mark its size comes from, or None: its own, else the
    one that says "everywhere"."""
    count = len(served["frames"])
    shot = shots(count, served.get("cuts", ()))
    said = [mark for mark in in_use(marks) if 0 <= mark["frame"] < count]
    own = {int(shot[mark["frame"]]): mark for mark in said}
    shared = next((mark for mark in said if mark.get("everywhere", False)), None)
    return {number: own.get(number, shared) for number in map(int, np.unique(shot))}


def radii(served, marks, automatic=None):
    """The head circle's radius per frame, in pixels, from the marks in use.
    automatic: today's radius per frame, None for a rig that has none."""
    count = len(served["frames"])
    shot = shots(count, served.get("cuts", ()))
    found = sources(served, marks)
    if automatic is not None:
        result = np.array(automatic, dtype=float)
        for number, mark in found.items():
            # Against the radius as served, so that agreeing with it is exactly 1.
            if mark and (seen := round(float(automatic[mark["frame"]]), 2)) > 0:
                result[shot == number] *= mark["radius"] / seen
        return result
    # Nothing automatic: the mark's size against the figure, and the median of
    # the marks for a shot that none reaches.
    size = figure_sizes(served)
    said = [mark for mark in in_use(marks) if 0 <= mark["frame"] < count] or in_use(marks)
    share = {mark["id"]: mark["radius"] / size[min(mark["frame"], count - 1)] for mark in said}
    usual = float(np.median(list(share.values())))
    factor = np.full(count, usual)
    for number, mark in found.items():
        if mark:
            factor[shot == number] = share[mark["id"]]
    return factor * size

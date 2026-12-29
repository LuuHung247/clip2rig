"""A figure for a person whose neck or pelvis was not read in the picture.

A person cut off by the picture edge still has arms or legs on screen. Showing
nobody is worse than showing a marked guess, so on such a frame the clean-up's
result is completed here:

- the reader must have the neck or pelvis outside the picture; a torso that is
  merely unread, or read in the picture and refused as an outlier, is no reason;
- the state lasts over a stretch: between two such frames of one shot that are
  at most CLOSE_SECONDS apart, frames with no torso reading are cut off too,
  as long as each has the joints a figure needs and none has a refused torso;
- every frame the clean-up keeps no figure on is judged this way, whether it
  never saw a torso there or saw one and dropped it as too short. A frame added
  by these two rules takes its guesses from the figures on both sides of it,
  where there are such, and so leaves those figures as they were;
- something must say where the torso is: a frame of the same shot that shows it,
  or a shoulder or hip accepted in the picture (not a shoulder under a neck that
  is above the picture, see under_neck). Legs alone get nothing;
- a joint the reader saw in the picture stays exactly where it was read;
- everything else is a guess: status "missing", which documents explain as
  "outside" or "unread" and every view draws as a guess;
- only rig.json's accepted joints count, so a reading refused as another
  person's can never bring a figure back.

The torso comes from the reader's own reading outside the picture and from this
person's frames with a torso in the same shot. A short spell
is kept only if it joins a figure that is already there.

A frame that already had a figure is not touched. A held pose beside a rebuilt
frame continues from it, and an absence that was not shown before stays absent.
"""

import numpy as np

from clip2rig.interchange import place
from clip2rig.motion import guess
from clip2rig.motion.motion_filter import apply_plan, gap_plan, one_euro

# The frame field that tells the fixed rig to leave such a frame out of its
# estimates; its value says whether a held pose was drawn there before.
FIELD = guess.REBUILT
# A held pose that continues from a rebuilt frame.
CONTINUED = "continuedFromRebuilt"
# Accepted joints in the picture that a figure needs; a neck or pelvis read
# without its two sides is not counted. With two or three the
# rebuilt torso can be a whole torso length off.
MIN_JOINTS = 4
# A figure with a torso this near on both sides says more than the reader's
# guess past the edge: the torso follows the straight path between the two.
CLOSE_SECONDS = .4
TORSO = ("neck", "pelvis")
def shots(data):
    """(T,) a label per frame that changes at a cut or a new tracked section."""
    cuts = sorted(data.get("cuts", ()))
    keys = [(frame.get("section"), int(np.searchsorted(cuts, t, side="right")))
            for t, frame in enumerate(data["frames"])]
    numbers = {key: n for n, key in enumerate(dict.fromkeys(keys))}
    return np.array([numbers[key] for key in keys])


def nearest(body, t):
    """The frames with a torso before and after t, None where there is none.
    body: their sorted numbers."""
    low, high = np.searchsorted(body, t, "left"), np.searchsorted(body, t, "right")
    return (int(body[low - 1]) if low else None, int(body[high]) if high < len(body) else None)


def between(points, ends, t):
    """points at frame t on the straight path between the frames ends, or held
    from the one there is."""
    first, last = ends
    if first is None or last is None:
        return points[first if last is None else last]
    share = (t - first) / (last - first)
    return points[first] * (1 - share) + points[last] * share


def spread(points, measured, body, j, k, known):
    """How much joint k moves about joint j over this person's frames, or None.
    known: the answers so far for this shot."""
    if (j, k) not in known:
        both = body[measured[body, j]]
        known[j, k] = np.var(points[both, k] - points[both, j], axis=0).sum() if len(both) else None
    return known[j, k]


def from_own_joints(points, measured, body, ends, t, seen, k, known):
    """Where joint k is, from where the joints seen at t sit relative to it in
    this person's own frames. A joint that keeps its place better counts more.
    body: the frames with a torso in this shot."""
    guesses, weights = [], []
    template = between(points, ends, t)
    for j in seen:
        moves = spread(points, measured, body, j, k, known)
        if moves is None:
            continue
        guesses.append(points[t, j] + template[k] - template[j])
        weights.append(1 / max(moves, 1.))
    if not guesses:
        return None
    return np.average(guesses, axis=0, weights=weights)


def kept_outside(point, reading, size):
    """point on the side of the picture edge that reading is on: a torso read
    past an edge is not guessed inside it, where nothing shows it."""
    return np.where(reading < 0, np.minimum(point, -1.),
                    np.where(reading >= size, np.maximum(point, size), point))


def torso_point(points, measured, readable, body, t, seen, k, close, known, outside, size):
    """The neck or pelvis (k) of frame t, or None when nothing says where it is.
    readable: (T, J) the reader's joints in the picture or just outside it."""
    ends = nearest(body, t)
    if None not in ends and max(t - ends[0], ends[1] - t) <= close:
        return between(points, ends, t)[k]
    found = [points[t, k]] if readable[t, k] else []
    if len(body):
        own = from_own_joints(points, measured, body, ends, t, seen, k, known)
        if own is not None:
            found.append(own)
    if not found:
        return None
    point = np.mean(found, axis=0)
    return kept_outside(point, points[t, k], size) if outside[t, k] else point


def figure(points, measured, readable, body, t, order, close, known, outside, size):
    """(J, 2): the whole figure of frame t, or None without a torso.
    readable: (T, J) the reader's joints this figure may take."""
    seen = np.flatnonzero(measured[t] & order.counted)
    made = points[t].copy()
    for k in order.torso:
        if not measured[t, k]:
            point = torso_point(points, measured, readable, body, t, seen, k, close, known, outside, size)
            if point is None:
                return None
            made[k] = point
    template = between(points, nearest(body, t), t) if len(body) else None
    for joint, parent in order.chain:
        if measured[t, joint] or joint in order.torso or readable[t, joint]:
            continue
        # Unread and past the margin: hung on its parent as this person last held it.
        if parent is None:
            continue
        made[joint] = made[parent] + (template[joint] - template[parent] if template is not None else 0)
    return made


class Order:
    def __init__(self, names, bones):
        index = {name: i for i, name in enumerate(names)}
        parents = {index[end]: index[start] for start, end in bones}
        self.torso = [index[name] for name in TORSO]
        roots = [i for i in range(len(names)) if i not in parents]
        self.chain = [(i, None) for i in roots] + [(index[end], index[start]) for start, end in bones]
        # The neck and pelvis are midpoints, not joints of their own.
        self.counted = np.array([name not in TORSO for name in names])


def torso_corner(data, names, accepted):
    """(T,) a shoulder or hip accepted in the picture. A shoulder read while the
    neck is above the picture is drawn onto whatever is below (under_neck)."""
    hips = [names.index(n) for n in ("left_hip", "right_hip") if n in names]
    shoulders = [names.index(n) for n in ("left_shoulder", "right_shoulder") if n in names]
    under = np.array([neck_above_picture(data, t) for t in range(len(accepted))], bool)
    return accepted[:, hips].any(axis=1) | (accepted[:, shoulders].any(axis=1) & ~under)


def outside_picture(pose, measured):
    """(T,) frames where the neck or pelvis is read just outside the picture and
    neither is read in it and refused. A reading past the margin is no sign: a
    person in view can have a neck thrown there for many frames."""
    torso = [pose["names"].index(name) for name in TORSO]
    return pose["beyond"][:, torso].any(axis=1) & ~refused_torso(pose, measured)


def refused_torso(pose, measured):
    """(T,) a neck or pelvis read in the picture and refused."""
    torso = [pose["names"].index(name) for name in TORSO]
    read = ((pose["status"] == "tracked") | pose["recovered"]) & pose["finite"]
    return (read & pose["in_view"] & ~measured)[:, torso].any(axis=1)


def bridged(cut, possible, shot, longest):
    """cut (T,) with its short breaks filled: a run of at most longest frames,
    all possible, that has a frame of cut on both sides in the same shot."""
    out = cut.copy()
    for run in runs_of(np.flatnonzero(possible & ~cut).tolist(), shot):
        first, last = run[0] - 1, run[-1] + 1
        if (len(run) <= longest and first >= 0 and last < len(cut) and cut[first] and cut[last]
                and shot[first] == shot[last]):
            out[run] = True
    return out


def continue_holds(served, frames, made, now, drawn, breaks):
    """frames, the drawn held poses beside a rebuilt frame holding and easing
    from it; they carry CONTINUED for the fixed rig."""
    names = list(served["frames"][0]["joints"])
    values = np.array([[(f["joints"][n]["x"], f["joints"][n]["y"]) for n in names] for f in frames], float)
    plan = gap_plan(now, float(served["fps"]), breaks)
    left, right, _ = plan
    held = apply_plan(values, plan)
    for t in np.flatnonzero(~now & drawn):
        if int(left[t]) in made or int(right[t]) in made:
            frames[t] = {**frames[t], CONTINUED: True, "joints": {
                name: {**frames[t]["joints"][name], "x": float(held[t, j, 0]), "y": float(held[t, j, 1])}
                for j, name in enumerate(names)}}
    return frames


def rebuild(served, data, pose, measured, torso_seen, jumped, motion_breaks, midpoints):
    """served (the clean-up's result for data) with a figure on the frames that
    have none because the torso was not read. pose: readings.read_pose of
    data; measured: (T, J) joints accepted in the picture; torso_seen: (T,)
    frames with a torso, shown or dropped; jumped: (T,)
    frames whose torso the clean-up refused as a jump; motion_breaks(data, available): where
    a held pose must not ease into the next; midpoints: (T, J) a neck or
    pelvis read without both its sides, which is a guess here too."""
    names = pose["names"]
    if not set(TORSO) <= set(names) or "bones" not in data:
        return served
    available = np.array([frame["available"] for frame in served["frames"]], dtype=bool)
    order = Order(names, data["bones"])
    status = pose["status"]
    accepted = measured & (status == "tracked")
    shot = shots(data)
    close = round(CLOSE_SECONDS * float(data["fps"]))
    possible = (~available & ~jumped & ~refused_torso(pose, measured)
                & ((accepted & ~midpoints).sum(axis=1) >= MIN_JOINTS))
    body = measured[:, order.torso].all(axis=1) & available
    possible &= np.isin(shot, shot[body]) | torso_corner(data, names, accepted)
    cut = possible & outside_picture(pose, measured)
    wanted = bridged(cut, possible, shot, close)
    if not wanted.any():
        return served
    points = np.array([[(f["joints"][n]["x"], f["joints"][n]["y"]) for n in names] for f in data["frames"]], float)
    outside = pose["beyond"] & (status == "tracked")
    readable = accepted | outside
    size = np.array((data["width"], data["height"]), float)
    made = figures(np.flatnonzero(cut & ~torso_seen), points, accepted, readable, body, shot, order, close,
                   outside, size)
    rest = [int(t) for t in np.flatnonzero(wanted) if t not in made]
    bracketed = from_neighbours(rest, made, points, accepted, shot, close)
    alone = figures([t for t in rest if t not in bracketed], points, accepted, readable, body, shot, order, close,
                    outside, size)
    # Each group is smoothed by itself: a frame the stretch adds changes no other figure.
    for group in (made, alone):
        smooth_guesses(group, accepted, shot, float(data["fps"]), served.get("smooth"))
    made = dict(sorted({**made, **alone, **from_neighbours(bracketed, made, points, accepted, shot, close)}.items()))
    made = without_flashes(made, available, shot, float(data["fps"]))
    if not made:
        return served
    was_held = [t for t, frame in enumerate(data["frames"]) if frame.get(place.HELD)]
    drawn_before = place.visible(served, {"present": available, place.HELD: was_held})
    now = available.copy()
    now[list(made)] = True
    drawn_now = place.visible(served, {"present": now, place.HELD: was_held})
    frames = [{**frame, place.ABSENT: True} if drawn_now[t] and not drawn_before[t] and not now[t] else frame
              for t, frame in enumerate(served["frames"])]
    for t, found in made.items():
        joints = {name: {"x": float(found[j, 0]), "y": float(found[j, 1]),
                         "status": "tracked" if accepted[t, j] else "missing"} for j, name in enumerate(names)}
        frame = {key: value for key, value in frames[t].items() if key not in ("torsoOutside", place.ABSENT)}
        unsure = [names[j] for j in np.flatnonzero(midpoints[t] & accepted[t])]
        unseen = under_neck(names, data["bones"], accepted[t]) if neck_above_picture(data, t) else []
        for name in unsure:
            joints[name]["status"] = "inferred"
        frames[t] = {**frame, "available": True, FIELD: "drawn" if drawn_before[t] else "absent",
                     "joints": joints, **({"unreadMidpoints": dict.fromkeys(unsure, "tracked")} if unsure else {}),
                     **({guess.NOT_MEASURED: unseen} if unseen else {})}
    frames = continue_holds(served, frames, made, now, drawn_now, motion_breaks(data, now))
    quality = {**served["quality"], "visibleFrames": served["quality"]["visibleFrames"] + len(made)}
    return {**served, "frames": frames, "quality": quality}


def neck_above_picture(data, t):
    """Whether the reader has the neck of frame t beyond the top edge, between the
    sides. A body cut by a side or the bottom edge can still show its head and
    arms in plain view, so those never count."""
    neck = data["frames"][t]["joints"]["neck"]
    x0, y0, x1, _ = data.get("picture") or (0, 0, data["width"], data["height"])
    return neck["status"] == "tracked" and neck["y"] < y0 and x0 <= neck["x"] < x1


def under_neck(names, bones, accepted):
    """The accepted joints hung on the neck. With the neck above the picture they
    hang on nothing in view and are often drawn onto the legs,
    so they are not declared measured. accepted: (J,)."""
    index = {name: i for i, name in enumerate(names)}
    children = {}
    for start, end in bones:
        children.setdefault(index[start], []).append(index[end])
    below, todo = [], list(children.get(index["neck"], ()))
    while todo:
        joint = todo.pop()
        below.append(joint)
        todo += children.get(joint, ())
    return [names[j] for j in sorted(below) if accepted[j]]


def figures(wanted, points, accepted, readable, body, shot, order, close, outside, size):
    """{frame: figure} for the wanted frames that have one. A joint comes from
    the reader only where it has it over the whole run, so a limb does not
    flicker between two sources. body: (T,) frames that show the torso."""
    made, known = {}, {}
    for run in runs_of([int(t) for t in wanted], shot):
        label = shot[run[0]]
        frames = np.flatnonzero((shot == label) & body)
        steady = readable & readable[run].all(axis=0)
        for t in run:
            found = figure(points, accepted, steady, frames, t, order, close, known.setdefault(label, {}),
                           outside, size)
            if found is not None:
                made[t] = found
    return made


def from_neighbours(wanted, made, points, accepted, shot, longest):
    """{frame: figure} for the wanted frames with a made figure of their shot at
    most longest frames away on both sides: the joints read stay where they
    are, the others lie on the straight path between the two."""
    built, out = np.array(sorted(made), dtype=int), {}
    for t in wanted:
        first, last = nearest(built, t)
        if (first is None or last is None or max(t - first, last - t) > longest
                or not shot[first] == shot[t] == shot[last]):
            continue
        share = (t - first) / (last - first)
        guessed = made[first] * (1 - share) + made[last] * share
        out[t] = np.where(accepted[t][:, None], points[t], guessed)
    return out


def runs_of(times, shot):
    """The consecutive frames of times, split at shots."""
    out = []
    for t in sorted(times):
        if out and t == out[-1][-1] + 1 and shot[t] == shot[t - 1]:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def without_flashes(made, available, shot, fps):
    """A rebuilt run that joins no shown figure and is shorter than the shortest
    spell a guess is shown for would blink."""
    shortest = max(2, round(fps * guess.SHORTEST))
    kept = {}
    for run in runs_of(made, shot):
        first, last = run[0], run[-1]
        joins = ((first and available[first - 1] and shot[first - 1] == shot[first])
                 or (last + 1 < len(available) and available[last + 1] and shot[last + 1] == shot[last]))
        if joins or len(run) >= shortest:
            kept.update((t, made[t]) for t in run)
    return kept


def smooth_guesses(made, accepted, shot, fps, level):
    """Jitter filter over each rebuilt run, on the guessed joints only."""
    for run in runs_of(made, shot):
        if len(run) < 2 or not level:
            continue
        values = np.stack([made[t] for t in run])
        size = max(8., float(np.median(np.linalg.norm(np.ptp(values, axis=1), axis=1))))
        smooth = one_euro(values / size, fps, level) * size
        for n, t in enumerate(run):
            made[t] = np.where(accepted[t][:, None], made[t], smooth[n])

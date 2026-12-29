"""How far an answer reaches.

What a clip teaches (bone lengths, the figure's size, every other median) it
teaches from the reading alone: on held-out corrected frames, lengths learnt
from the reviewed ones came no closer to what the reviewer said than lengths
from the reading, while they moved joints nobody answered all over the clip.
So the rig of an answered clip is the rig of its reading, except the joints
answers changed (and what hangs from them) on their own frames, and such a
joint left unread right beside those frames: it is bridged from them. There is
no fade: what else the clean-up does differently next to an answer is not
something anybody said, and an answer is shown as given.
"""

import numpy as np

from clip2rig.motion import foreshortening

# Field of a joint of the automatic reading that answers changed: the joint as
# it was read. joint_hints.apply_hints writes it.
AS_READ = "asRead"


def answered(data):
    return any(AS_READ in joint for frame in data["frames"] for joint in frame["joints"].values())


def as_read(data):
    """data with every answer taken back; data itself where there is none."""
    if not answered(data):
        return data
    frames = []
    for frame in data["frames"]:
        if any(AS_READ in joint for joint in frame["joints"].values()):
            joints = {name: joint.get(AS_READ, joint) for name, joint in frame["joints"].items()}
            frame = {**{key: value for key, value in frame.items() if key != "reviewed"}, "joints": joints}
        frames.append(frame)
    return {**data, "frames": frames}


def remember(frames, read):
    """frames with AS_READ on every joint that differs from read ([{name: joint}])."""
    return [{**frame, "joints": {name: joint if joint == before[name] else {**joint, AS_READ: before[name]}
                                 for name, joint in frame["joints"].items()}}
            for frame, before in zip(frames, read)]


def _below(bones, names):
    """names and every joint hanging from them."""
    found = set(names)
    for start, end in bones:            # from the root outwards
        if start in found:
            found.add(end)
    return found


def acted(data, names):
    """(T, J) bool: where the answers, not the reading alone, say the rig."""
    frames = data["frames"]
    count = len(frames)
    index = {name: i for i, name in enumerate(names)}
    cuts = set(data.get("cuts", ()))
    shot = np.cumsum([t in cuts or bool(t) and frames[t].get("section") != frames[t - 1].get("section")
                      for t in range(count)])
    changed = [[name for name, joint in frame["joints"].items() if AS_READ in joint] for frame in frames]
    unread = [{name for name, joint in frame["joints"].items() if joint.get(AS_READ, joint)["status"] != "tracked"}
              for frame in frames]
    found = np.zeros((count, len(names)), bool)
    for t in range(count):
        if not changed[t]:
            continue
        for name in _below(data.get("bones", ()), changed[t]):
            found[t, index[name]] = True
            for step in (-1, 1):
                other = t + step
                while 0 <= other < count and shot[other] == shot[t] and name not in changed[other] \
                        and name in unread[other]:
                    found[other, index[name]] = True
                    other += step
    return found


def _take(made, base, row, names, bones, lengths, chain):
    """The frame with the joints of row from made, the rest from base. chain:
    bones keep their length, so each is taken as a whole and what hangs from it
    follows."""
    index = {name: i for i, name in enumerate(names)}
    point = lambda frame, name: np.array((frame["joints"][name]["x"], frame["joints"][name]["y"]))  # noqa: E731
    source = [made if row[i] else base for i in range(len(names))]
    at = {name: point(source[index[name]], name) for name in names}
    if chain:
        for start, end in bones:        # from the root outwards
            at[end] = at[start] + point(source[index[end]], end) - point(source[index[end]], start)
    joints = {name: {**source[index[name]]["joints"][name], "x": float(at[name][0]), "y": float(at[name][1])}
              for name in names}
    result = {**made, "joints": joints}
    if "lengthFactors" in made and lengths:
        factors = dict(made["lengthFactors"])
        for start, end in bones:
            first, second = row[index[start]], row[index[end]]
            if not first and not second:
                factors[end] = base["lengthFactors"][end]
            elif not (first and second):
                factors[end] = float(max(foreshortening.MIN_FACTOR, np.linalg.norm(at[end] - at[start])
                                         / max(lengths[end] * made.get("scale", 1.), 1e-9)))
        result["lengthFactors"] = factors
    if not any(row[index[name]] for name in ("nose", "neck") if name in index):
        result.update({key: base[key] for key in ("headOffset", "headRadius", "headState") if key in base})
    return result


def within_reach(made, base, data, chain=False):
    """made (motion of the answered reading data) only where its answers act,
    else base (the same motion of as_read(data)). Where either has no rig, made."""
    if "quality" not in made or "quality" not in base or len(made["frames"]) != len(base["frames"]):
        return made
    names = list(made["frames"][0]["joints"])
    frames = [old if not row.any() else new if row.all() else
              _take(new, old, row, names, made.get("bones", ()), made.get("referenceLengths"), chain)
              for new, old, row in zip(made["frames"], base["frames"], acted(data, names))]
    return {**made, "frames": frames}

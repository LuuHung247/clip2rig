"""Whose body is a rig on? The clothing colour under its torso and thighs; for
people dressed alike, whether their paths ever give a chance to trade them."""

import cv2
import numpy as np

from tools.rig_qa_common import findings, frames, grouped

# Clothing colour under the torso and the thighs tells whose body a rig is on.
# Distances are in 8-bit Lab, chroma weighted up. Two people can be told apart
# only if their colours differ by more than their own variation.
LAB_WEIGHT = np.array([1., 3., 3.])
SEPARABLE, FOREIGN_MIN, FOREIGN_RATIO, FOREIGN_SECONDS = 1.5, 40., .6, .2
FOREIGN_GAP_SECONDS = .08
# The joints that stand for where a body is; arms reach far into other bodies.
CORE = ("neck", "shoulder", "hips", "hip", "knee", "ankle")
# Meetings closer than this in time are one moment.
MEETING_GAP_SECONDS = .5

def clothing(frame, character, t):
    """(2, 3) median Lab colour under the torso and the thighs, NaN off picture."""
    def joint(name):
        return character.xy[t, character.names.index(name)]

    torso = [(1 - v) * ((1 - u) * joint("shoulder_L") + u * joint("shoulder_R"))
             + v * ((1 - u) * joint("hip_L") + u * joint("hip_R"))
             for u in (.25, .4, .5, .6, .75) for v in (.15, .3, .45, .6, .75)]
    thighs = [(1 - v) * joint(f"hip_{side}") + v * joint(f"knee_{side}")
              for side in "LR" for v in np.linspace(.2, .7, 8)]
    out = np.full((2, 3), np.nan)
    height, width = frame.shape[:2]
    ratio = character.to_video
    for k, points in enumerate((torso, thighs)):
        pixels = np.round(np.array(points) * ratio).astype(int)
        pixels = pixels[np.all((pixels >= 0) & (pixels < (width, height)), axis=1)]
        if len(pixels) >= 6:
            values = frame[pixels[:, 1], pixels[:, 0]][:, None]
            out[k] = np.median(cv2.cvtColor(values, cv2.COLOR_BGR2LAB)[:, 0], axis=0)
    return out


def _colour_gap(a, b):
    """Distance over both regions; a region missing in either is left out and
    the other one counts twice. Broadcasts over frames."""
    each = np.linalg.norm((a - b) * LAB_WEIGHT, axis=-1)
    known = np.isfinite(each).sum(-1)
    return np.where(known > 0, np.nansum(each, axis=-1) * 2 / np.maximum(known, 1), np.nan)


def _alone(characters):
    """(C, T) frames where no other rig overlaps, safe to learn colours from."""
    out = np.stack([c.shown for c in characters])
    for i, a in enumerate(characters):
        for b in characters[i + 1:]:
            near = np.linalg.norm(a.xy.mean(1) - b.xy.mean(1), axis=1) < .3 * np.maximum(a.size, b.size)
            both = near & a.shown & b.shown
            out[i] &= ~both
            out[characters.index(b)] &= ~both
    return out


def _boxes(character):
    """(T, 2, 2) low and high corner of the core joints."""
    core = character.xy[:, [i for i, n in enumerate(character.names) if n.split("_")[0] in CORE]]
    if not core.shape[1]:
        core = character.xy
    return np.stack([core.min(1), core.max(1)], 1)


def _last_seen(boxes, shown, shots):
    """Boxes with a lost person left where last shown in this shot; NaN before."""
    out = np.full(boxes.shape, np.nan)
    for t in range(len(shown)):
        if shown[t]:
            out[t] = boxes[t]
        elif t and shots[t] == shots[t - 1]:
            out[t] = out[t - 1]
    return out


def _returns(a, b, shots):
    """Frames where `a` comes back while `b` was gone too, so it may be `b`."""
    out = np.zeros(len(shots), bool)
    for t in range(1, len(shots)):
        if shots[t] == shots[t - 1] and a[t] and not a[t - 1] and not b[t - 1]:
            out[t] = b[:t][shots[:t] == shots[t]].any()
    return out


def check_alike(first, second, shots, fps):
    """Moments at which two people the colours cannot tell apart may have been
    traded: their bodies overlap (or one passes where the other was lost), or
    one returns while the other is gone. Away from those, each rig is followed
    without a break and a trade would show as a jump."""
    a, b = _boxes(first), _boxes(second)
    last_a, last_b = _last_seen(a, first.shown, shots), _last_seen(b, second.shown, shots)
    overlap = ((np.minimum(last_a[:, 1], last_b[:, 1]) - np.maximum(last_a[:, 0], last_b[:, 0])) > 0).all(1)
    met = overlap & (first.shown | second.shown)
    back = _returns(first.shown, second.shown, shots) | _returns(second.shown, first.shown, shots)
    who, names = f"{first.id}+{second.id}", f"{first.id} and {second.id} are dressed alike"
    # One question per meeting: a return and the overlap next to it are one.
    out = findings("identity_unsure", who, met | back, "medium", shots=shots,
                   bridge=frames(MEETING_GAP_SECONDS, fps))
    for item in out:
        crossed = met[item["start"]:item["end"] + 1].any()
        item["note"] = (f"{names} and cross each other, check whether they swapped" if crossed else
                        f"{names}, one has just reappeared, check it is the right person")
    return out


def check_alike_cuts(characters, pairs, shots):
    """A path does not cross a cut: who is who after it has to be looked at."""
    out = []
    for cut in np.flatnonzero(np.diff(shots)) + 1:
        before, after = shots == shots[cut - 1], shots == shots[cut]
        ids = sorted({c for i, j in pairs for c in (i, j)
                      if characters[i].shown.any() and characters[j].shown.any()
                      and (characters[i].shown | characters[j].shown)[before].any()
                      and (characters[i].shown | characters[j].shown)[after].any()})
        if ids:
            names = [characters[c].id for c in ids]
            out.append({"check": "identity_unsure", "person": "+".join(names), "start": int(cut), "end": int(cut),
                        "severity": "medium", "note": f"{', '.join(names)} are dressed alike, after the cut "
                                                      "check it is the right person"})
    return out


def _uncertain(character, measured, span):
    """Share of one rig's joints in those frames that were not measured."""
    lost = ~character.present[span] if measured is None else (
        ~np.isfinite(measured[span]).all(2) | ~character.present[span, None])
    return float(np.mean(lost)) if lost.size else 0.


def _joined(asked):
    """Places of the same people that touch or overlap, as one."""
    out = []
    for item in sorted(asked, key=lambda i: (i["person"], i["start"])):
        last = out[-1] if out else None
        if last and last["person"] == item["person"] and item["start"] <= last["end"] + 1:
            notes = last["note"] if item["note"] in last["note"] else f"{last['note']}; {item['note']}"
            out[-1] = {**last, "end": max(last["end"], item["end"]), "note": notes}
        else:
            out.append(item)
    return out


def one_question(characters, asked, fps, paired):
    """Every place two people dressed alike cannot be told apart, as one item:
    the colours decide none of them. Those where the rigs were least measured,
    so tracked with least certainty, come first."""
    if not asked:
        return []
    by_id = {c.id: c for c in characters}
    margin = frames(MEETING_GAP_SECONDS, fps)

    def doubt(item):
        span = slice(max(0, item["start"] - margin), item["end"] + margin + 1)
        return float(np.mean([_uncertain(by_id[n], paired.get(by_id[n].index), span)
                              for n in item["person"].split("+")]))

    ranked = sorted(_joined(asked), key=lambda i: (-round(doubt(i), 3), i["start"], i["person"]))
    names = sorted({n for i in ranked for n in i["person"].split("+")}, key=lambda n: by_id[n].index)
    # The pair is named beside each place, the reason it is asked about is not.
    places = [{**i, "note": i["person"]} for i in ranked]
    item = grouped("identity_unsure", "+".join(names), places, "medium",
                   f"{len(ranked)} places where people dressed alike meet or pass a cut and colour cannot tell them apart, "
                   f"check whether they swapped; least certain following first")
    return [{**item, "ranges": [{**r, "note": i["note"]} for r, i in zip(item["ranges"], ranked)]}]


def check_identity(characters, colours, shots, fps, paired=None):
    """colours: (C, T, 2, 3). Returns (findings, pairs the colours cannot tell
    apart). Those pairs are judged by their paths instead (check_alike)."""
    reference, noise = [], []
    alone = _alone(characters)
    for c, own_frames in enumerate(alone):
        own = colours[c][own_frames & np.isfinite(colours[c]).any((1, 2))]
        ref = np.nanmedian(own, axis=0) if len(own) else np.full((2, 3), np.nan)
        reference.append(ref)
        noise.append(float(np.nanmedian(_colour_gap(own, ref))) if len(own) else np.inf)
    count = len(characters)
    separable = {(i, j) for i in range(count) for j in range(count) if i != j
                 and _colour_gap(reference[i], reference[j]) > SEPARABLE * (noise[i] + noise[j])}
    alike = [(i, j) for i in range(count) for j in range(i + 1, count) if (i, j) not in separable]
    blind = [f"{characters[i].id}+{characters[j].id}" for i, j in alike]
    asked = check_alike_cuts(characters, alike, shots)
    for i, j in alike:
        asked += check_alike(characters[i], characters[j], shots, fps)
    out = one_question(characters, asked, fps, paired or {})
    for i, character in enumerate(characters):
        own = _colour_gap(colours[i], reference[i])
        wrong, like = np.zeros(len(shots), bool), []
        for j, other in enumerate(characters):
            if (i, j) not in separable:
                continue
            theirs = _colour_gap(colours[i], reference[j])
            mask = character.shown & (own > max(FOREIGN_MIN, 3 * noise[i])) & (theirs < FOREIGN_RATIO * own)
            wrong |= mask
            like.append((other.id, mask))
        for item in findings("wrong_person", character.id, wrong, "medium", shots=shots,
                             bridge=frames(FOREIGN_GAP_SECONDS, fps)):
            length = item["end"] - item["start"] + 1
            if length >= FOREIGN_SECONDS * fps:
                span = slice(item["start"], item["end"] + 1)
                item["severity"] = "high" if length >= fps / 2 else "medium"
                item["fact"] = [name for name, mask in like if mask[span].any()]
                item["note"] = "same colour as " + ", ".join(item["fact"])
                out.append(item)
    return out, blind

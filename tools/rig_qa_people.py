"""Who is in the picture against who has a rig: the person detector's boxes."""

import numpy as np

from tools import rig_qa_cast, rig_qa_world
from tools.rig_qa_common import findings, grouped, ranges, shot_ids

# People smaller than this share of the picture height are background.
PERSON_SCORE, PERSON_HEIGHT = .55, .25
# Onlookers stand far behind the performers: less than this share of the
# tallest person in the same frame does not need a rig.
BACKGROUND_RATIO = .45
LISTED = 8                   # sightings written out in a note
# A rig held through a gap this long, over somebody else, is seen.
HELD_SECONDS = .25
# A rig much smaller than the person's box does not count as that person's rig.
MIN_RIG_SIZE = .4


def _assign(share):
    """{box: rig}, as many pairs as possible, the closer fits first. Taking the
    best pair each time can leave a person without a rig when one rig fits two
    boxes and another only the first."""
    owner = {}

    def place_rig(rig, tried):
        for box in np.argsort(-share[rig], kind="stable").tolist():
            if share[rig, box] < .5 or box in tried:
                continue
            tried.add(box)
            if box not in owner or place_rig(owner[box], tried):
                owner[box] = rig
                return True
        return False

    order = sorted(range(len(share)), key=lambda r: -share[r].max(initial=0))
    for rig in order:
        place_rig(rig, set())
    return owner


def match_people(boxes, scores, rigs, height):
    """rigs: [(id, (J, 2))] shown in this frame. Returns (boxes with nobody
    rigged, ids of rigs where the detector sees nobody, number of people who
    are large and certain enough to need a rig)."""
    def inside(points, box):
        margin = .1 * (box[2:] - box[:2])
        if np.ptp(points, axis=0).max() < MIN_RIG_SIZE * (box[2:] - box[:2]).max():
            return 0.
        return float(np.mean(np.all((points >= box[:2] - margin) & (points <= box[2:] + margin), axis=1)))

    share = np.array([[inside(points, box) for box in boxes] for _id, points in rigs]).reshape(len(rigs), len(boxes))
    certain = [b for b in range(len(boxes)) if scores[b] >= PERSON_SCORE]
    tallest = max((boxes[b][3] - boxes[b][1] for b in certain), default=0)
    smallest = max(PERSON_HEIGHT * height, BACKGROUND_RATIO * tallest)
    needed = [b for b in certain if boxes[b][3] - boxes[b][1] >= smallest]
    # Only these can lack a rig. A weak second box on the same person would
    # otherwise take the rig and leave the certain one without.
    taken = {needed[b] for b in _assign(share[:, needed])}
    lonely = [boxes[b] for b in needed if b not in taken]
    empty = [rigs[r][0] for r in range(len(rigs)) if not len(boxes) or share[r].max() < .5]
    return lonely, empty, len(needed)


def _visible(characters, t, ratio, size):
    """Rigs as the detector can meet them. Boxes are clipped to the picture, so
    only joints inside it can match: in a close-up most of the skeleton is below."""
    rigs = [(c.id, c.xy[t] * ratio) for c in characters if c.shown[t]]
    rigs = [(i, p[np.all((p >= 0) & (p < size), axis=1)]) for i, p in rigs]
    return [(i, p) for i, p in rigs if len(p) >= 3]


def _knows_nobody(characters, detections, ratio, size):
    """Is there somebody seen while a rig is in the picture, and yet no certain
    box in the whole video matches any rig?"""
    asked = False
    for t, boxes, scores in detections:
        sure = scores >= PERSON_SCORE
        rigs = _visible(characters, t, ratio, size)
        if sure.any() and rigs:
            _nobody, ghosts, _needed = match_people(boxes[sure], scores[sure], rigs, size[1])
            if len(ghosts) < len(rigs):
                return False
            asked = True
    return asked


def _not_checked(why):
    """The coverage of a video where no rig could be held against anybody."""
    return {"sampled_people": 0, "with_rig": 0, "ignored_by_cast": 0, "decides": False, "share": None,
            "not_applicable": ["coverage"], "unchecked": why}


def _unmatched(characters, detections, count, step, cuts):
    """Either every rig is in the wrong place or the detector does not know these
    characters: one high question, a range for every stretch where somebody is
    seen, whatever the cast says."""
    names = "+".join(c.id for c in characters)
    seen, mask = {}, np.zeros(count, bool)
    for t, boxes, scores in detections:
        sure = boxes[scores >= PERSON_SCORE]
        if len(sure) and t < count:
            seen[t] = [[int(v) for v in box] for box in sure]
            mask[t:min(count, t + step, next((c for c in cuts if c > t), count))] = True
    places = []
    for start, end in ranges(mask, shot_ids(cuts, count)):
        inside = [t for t in seen if start <= t <= end]
        told = [f"film frame {t + 1}: " + " ".join("({},{},{},{})".format(*box) for box in seen[t]) for t in inside[:LISTED]]
        more = f"; and {len(inside) - LISTED} more samples" if len(inside) > LISTED else ""
        # Evenly over the range: these are drawn on the picture strip.
        shown = [inside[i] for i in np.unique(np.linspace(0, len(inside) - 1, LISTED).round().astype(int))]
        places.append({"start": start, "end": end, "person": names, "note": "; ".join(told) + more,
                       "boxes": [[t, seen[t]] for t in shown]})
    item = grouped("people_unmatched", names, places, "high",
                   "no skeleton matches the people the detector sees: either every skeleton is in the wrong place, or the detector "
                   "does not know these characters; look at each range and decide")
    # Every drawing of the clip is in doubt, not only those where somebody is seen.
    return {**item, "owner": "unclear", "decidable": True, "covers": [[0, count - 1]]}


def check_people(doc, characters, detections, step, video_size, cuts, cast=None):
    """Turn sampled detections into ranges; a sample stands for `step` frames."""
    count, (width, height) = doc["frameCount"], video_size
    ratio = np.array([width / doc["width"], height / doc["height"]])
    if characters and not any((scores >= PERSON_SCORE).any() for _t, _boxes, scores in detections):
        blind = rig_qa_world.finding(
            "detector_blind", "+".join(c.id for c in characters), 0, count - 1, "medium", "unclear",
            "not checked: the person detector sees nobody in this video; look at the pictures: is the skeleton on the character")
        return [blind], _not_checked("not checked: the detector sees nobody")
    if characters and _knows_nobody(characters, detections, ratio, (width, height)):
        # The question explains rigs and boxes of the same moment. A person seen
        # while no rig is in the picture is still a person without one.
        alone = [d for d in detections if not _visible(characters, d[0], ratio, (width, height))]
        rest, _coverage = _compare(doc, characters, alone, step, video_size, cuts, cast)
        return ([_unmatched(characters, detections, count, step, cuts), *rest],
                _not_checked("not checked: no skeleton matches the people the detector sees"))
    return _compare(doc, characters, detections, step, video_size, cuts, cast)


def _compare(doc, characters, detections, step, video_size, cuts, cast):
    """(people without a rig and rigs without a person, coverage)."""
    count, (width, height) = doc["frameCount"], video_size
    ratio = np.array([width / doc["width"], height / doc["height"]])
    lonely, empty = {}, {c.id: np.zeros(count, bool) for c in characters}
    # A cast made of a scene's members says who must be rigged, not who may be left out:
    # everybody beyond them is one question to the person.
    members = bool(cast and cast.get("derived"))
    extras, others = {}, np.zeros(count, bool)
    missing = np.zeros(count, bool)
    people = rigged = skipped = 0
    for t, boxes, scores in detections:
        rigs = _visible(characters, t, ratio, (width, height))
        nobody, ghosts, needed = match_people(boxes, scores, rigs, height)
        if cast:
            matched = {name for name, _points in rigs} - set(ghosts)
            # Inside an ignore area only as many boxes can still be wanted as
            # listed people are unaccounted for: the largest ones.
            unaccounted = len(set(rig_qa_cast.required(cast, t)) - matched)
            spare = sorted((b for b in nobody if members or rig_qa_cast.ignored(cast, b, t, video_size)),
                           key=lambda b: -np.prod(b[2:] - b[:2]))[unaccounted:]
            if members and spare:
                extras[t] = [[int(v) for v in box] for box in spare]
            keep = [b for b in nobody if not any(b is other for other in spare)]
            skipped, needed, nobody = skipped + len(spare), needed - len(spare), keep
        people, rigged = people + needed, rigged + needed - len(nobody)
        # A sample speaks for the frames up to the next one, never past a cut.
        span = slice(t, min(count, t + step, next((c for c in cuts if c > t), count)))
        others[span] |= t in extras
        if nobody:
            missing[span] = True
            lonely[t] = [[int(v) for v in box] for box in nobody]
        for name in ghosts:
            empty[name][span] = True
    shots = shot_ids(cuts, count)
    out = findings("person_without_rig", "?", missing, "medium", shots=shots)
    for item in out:
        samples = [lonely[t] for t in lonely if item["start"] <= t <= item["end"]]
        centres = [(box[0] + box[2]) / 2 / width for boxes in samples for box in boxes]
        where = sorted({("left", "centre", "right")[min(2, int(x * 3))] for x in centres})
        item["value"] = max(len(boxes) for boxes in samples)
        item["note"] = f"up to {item['value']} people, {', '.join(where)} side"
        item["fact"] = [item["value"], where]
        inside = [s for s in lonely if item["start"] <= s <= item["end"]]
        # Evenly over the range: these are drawn on the picture strip, as extra_people's are.
        item["boxes"] = [[s, lonely[s]] for s in (inside[i] for i in
                         np.unique(np.linspace(0, len(inside) - 1, LISTED).round().astype(int)))]
        cut_off = [c for c in characters
                   if any(item["start"] <= t <= item["end"] and not c.shown[t] for t in c.outside)]
        if cut_off:
            item["note"] += (f"; {', '.join(c.label for c in cut_off)}: still on the picture but the body is outside it, "
                             "no skeleton drawn on purpose")
            # The reason covers one person per member that has it, not the whole range.
            others = max(len(lonely[t]) - sum(t in c.outside and not c.shown[t] for c in cut_off)
                         for t in lonely if item["start"] <= t <= item["end"])
            if others > 0:
                item["note"] += (f"; besides them {others} {'person has' if others == 1 else 'people have'} no skeleton: "
                                 "is that somebody to rig?")
        # Without a cast the tool cannot know who needs a rig: list, do not decide.
        # With only the members known, a box may be somebody else while a member is away.
        item["severity"] = "high" if cast and not members and item["end"] - item["start"] >= doc["fps"] else "medium"
        if members and item["end"] - item["start"] >= doc["fps"]:
            item["person_only"] = True      # who must be rigged is not for an agent to wave away
    for name, mask in empty.items():
        for item in findings("rig_without_person", name, mask, "medium", shots=shots):
            item["severity"] = "high" if item["end"] - item["start"] >= doc["fps"] else "medium"
            out.append(item)
    if extras:
        stretches, most = ranges(others, shots), max(len(boxes) for boxes in extras.values())
        told = sorted(extras)
        shown = [told[i] for i in np.unique(np.linspace(0, len(told) - 1, LISTED).round().astype(int))]
        out.append({"check": "extra_people", "person": "?", "start": stretches[0][0], "end": stretches[-1][1],
                    "severity": "medium", "person_only": True, "value": most, "fact": most, "boxes": [[t, extras[t]] for t in shown],
                    "note": f"{most} other people on the picture have no skeleton, do they need one? Seen at film frames "
                            + ", ".join(f"{a + 1}-{b + 1}" for a, b in stretches[:LISTED])})
    coverage = {"sampled_people": people, "with_rig": rigged, "ignored_by_cast": skipped,
                "decides": cast is not None and not members, "share": round(rigged / people, 3) if people else None}
    return out, coverage


def check_cast(cast, characters, count):
    """Every listed character must exist in the document and be shown."""
    if cast is None:
        return [rig_qa_world.finding("cast", "?", 0, count - 1, "medium", "unclear",
                                     "there is no list of people yet: see who needs a skeleton, then decide")]
    shown = {c.id for c in characters if c.shown.any()}
    return [rig_qa_world.finding("missing_character", name, 0, count - 1, "high", "rig",
                                 "on the list but has no skeleton")
            for name in rig_qa_cast.required(cast) if name not in shown]


def check_held(characters, shots, fps):
    """A rig drawn while its person is lost (a short gap is held), lying over
    another person: they are behind, and the still skeleton is on the one in front."""
    def box(c):
        core = c.xy[:, [i for i, n in enumerate(c.names) if n.split("_")[0] not in ("elbow", "wrist", "head")]]
        return core.min(1), core.max(1)

    out = []
    for character in characters:
        held = character.shown & ~character.present
        over = np.zeros(len(shots), bool)
        low, high = box(character)
        for other in characters:
            if other is not character:
                a, b = box(other)
                over |= other.shown & other.present & ((np.minimum(high, b) - np.maximum(low, a)) > 0).all(1)
        out += [item for item in findings("held_over", character.id, held & over, "medium", shots=shots,
                                          note="the person is hidden and the held skeleton covers the person in front")
                if item["end"] - item["start"] + 1 >= HELD_SECONDS * fps]
    return out

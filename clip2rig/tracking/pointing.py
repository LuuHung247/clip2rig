"""An agent, or a person, points at the members of a scene shot by shot, and the
boxes become their anchors.

What the agent is not sure of, and one body given to two members (by the answers
or by the follow), is not applied: it is an open question, and only a person
closes it, by answering, confirming or anchoring the shot.

Kept in <scene>.cast/point.json as a list of answers. Each has an owner and a
life span:

    job, span [start, end] in frames, by ("user" or "agent")
    rows  [[frame, x1, y1, x2, y2, whole]] in 0..100, sure, screen
    parts rows of a hand, a foot, a sliver ("whole" false): drawn on the check page, never an anchor
    state "pending"  not yet in the job's anchors
          "applied"  in them; it is never applied again
          "unchecked" an agent's answer not yet looked at again on its boxes; not applied
          "open"     waits for a person (why, with); never applied
          "ended"    a person said something else since

scene_guard says whether an author may change what somebody decided. The search by appearance fills no shot that has an answer
(closed_spans).
"""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from clip2rig import reading
from clip2rig import scenes as scene_store
from clip2rig.job_cache import AUTOMATIC, PERSON, JobCache, trust
from clip2rig.scene_guard import decided, may_change
from clip2rig.tracking import cast, claims, point_pictures

log = logging.getLogger(__name__)

PER_CALL = 20           # shots of one call unless asked otherwise
MOST_PER_CALL = 60
SMALLEST = 12           # pixels: the smallest box an anchor may have (server.subject_marks)


def version(cuts, media):
    """What the pictures show: answers to other frame numbers are no answers."""
    seen = [cuts, media.get("frameCount"), media.get("fps"), media.get("rateGeneration", 0),
            point_pictures.SHOT_SECONDS, point_pictures.MOST_SHOWN]
    return hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:12]


def empty():
    return {"entries": [], "next": 1, "follow": False}


def read(folder):
    record = {**empty(), **reading.answers(folder / "point.json", {})}
    # an agent's answer that nothing says was looked at on its boxes is not one to track from
    record["entries"] = [{**e, "state": "unchecked"} if e["state"] == "pending" and e["by"] != "user"
                         and "check" not in e else e for e in record["entries"]]
    return record


def save(folder, record):
    cast._write(folder / "point.json", record)


def _halves(entry, start, at, end):
    """An answer about [start, end), which changes at `at`, as the answers about the two halves. A box keeps
    its frame; a word about the whole shot (a doubt, "not here") holds for both halves."""
    if entry["state"] == "unchecked" and entry["by"] != "user":
        return []           # never looked at, and about two scenes: both are asked again
    pieces = []
    for low, high in ((start, at), (at, end)):
        rows = [row for row in entry["rows"] if low <= row[0] < high]
        met = [row for row in entry.get("met", ()) if low <= row[0] < high]
        pieces.append({**entry, "span": [low, high], "rows": rows, **({"met": met} if "met" in entry else {}),
                       **({"carried": True} if entry["state"] == "open" else {})})
        if not low <= pieces[-1].get("frame", low) < high:      # where the two met lies in the other half
            del pieces[-1]["frame"]
    whole = not (entry["rows"] or entry.get("met")) or entry["state"] == "open" and entry.get("why") == "unsure"
    return pieces if whole else [p for p in pieces if p["rows"] or p.get("met")]


def _by_hand(record, cuts, hand):
    """The answers, carried over the shot changes somebody added or took back since they were stored."""
    old, (added, removed) = record.get("cuts") or [], hand
    entries, number = record["entries"], record["next"]

    def numbered_anew(made):
        nonlocal number
        found = [{**e, "id": number + n} for n, e in enumerate(made)]
        number += len(found)
        return found

    now = [c for c in old if c in cuts or c not in removed]     # one taken back had no answer beside it
    for at in sorted((set(cuts) - set(old)) & set(added)):
        if not now or not now[0] < at < now[-1]:
            continue
        start, end = max(c for c in now if c < at), min(c for c in now if c > at)
        kept = []
        for entry in entries:
            if _fits(entry["span"], (start, end)):
                kept += numbered_anew(_halves(entry, start, at, end))
            else:
                kept.append(entry)
        entries, now = kept, sorted([*now, at])
    return {**record, "entries": entries, "next": number}


def load(folder, cuts, media, hand=((), ())):
    """The record for this shot list. Answers are carried over by their frames;
    one not yet applied whose span is no longer a shot waits for a person."""
    wanted, record = version(cuts, media), read(folder)
    if record.get("version") == wanted:
        return record
    old, fps = record.get("fps"), media.get("fps")
    scale = fps / old if old and fps and old != fps else 1
    if scale == 1:
        record = _by_hand(record, cuts, hand)
    entries = []
    for entry in record["entries"]:
        span = [round(frame * scale) for frame in entry["span"]]
        rows = [[round(row[0] * scale), *row[1:]] for row in entry["rows"]]
        entry = {**entry, "span": span, "rows": rows}
        fits = scale == 1 and any(_fits(span, shot) for shot in zip(cuts, cuts[1:]))
        if not fits and entry["state"] == "unchecked":
            continue        # nobody has said it is right, and its picture is gone
        if not fits and entry["state"] == "pending":
            entry = {**entry, "state": "open", "why": "cut_changed"}
        entries.append(entry)
    return {**record, "version": wanted, "cuts": cuts, "fps": fps, "entries": entries}


def pages(cuts, fps=None):
    found = []
    for n, (start, end) in enumerate(zip(cuts, cuts[1:])):
        if end <= start:
            continue
        frames = point_pictures.shot_frames(start, end, fps)
        names = [f"shot_{n:03d}{f'_{k + 1}' if k else ''}.jpg"
                 for k in range(-(-len(frames) // point_pictures.SHOWN))]
        apart = (end - start) / len(frames) / fps if fps else 0
        found.append({"shot": n, "picture": names[0], "pictures": names, "frames": frames,
                      **({"apart": round(apart, 1)} if apart > point_pictures.SHOT_SECONDS else {})})
    return found


def _frames(record, span):
    """The frames the pictures of this shot show."""
    return point_pictures.shot_frames(*span, record.get("fps"))


def _overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _fits(a, b):
    """Two spans are one shot: most of each lies in the other."""
    both = _overlap(a, b)
    return both * 2 > a[1] - a[0] and both * 2 > b[1] - b[0]


def shot_of(cuts, span):
    """The shot that holds most of span."""
    return max(range(len(cuts) - 1), key=lambda n: _overlap(span, cuts[n:n + 2]))


def _span(record, shot):
    return record["cuts"][int(shot)], record["cuts"][int(shot) + 1]


def _entries(record, job_id, span=None):
    """job's answers, those about this shot when one is named."""
    return [e for e in record["entries"] if e["job"] == job_id and (
        span is None or _fits(e["span"], span)
        or e["state"] == "open" and _span(record, shot_of(record["cuts"], e["span"])) == tuple(span))]


def unanswered(record, shots, jobs):
    """The pages on which some member still has no answer (a question is one)."""
    return [page for page in shots
            if not all(_entries(record, job, _span(record, page["shot"])) for job in jobs)]


def absent_everywhere(record, shots, job_id):
    """Whether job is answered "not there" (or only on a screen) in every one of these shots."""
    return all(any(e["state"] in ("pending", "applied") and (e["screen"] or not e["rows"])
                   for e in _entries(record, job_id, _span(record, page["shot"]))) for page in shots)


def pending(record, jobs):
    """The jobs with an answer that is stored and not in their anchors."""
    return [job for job in jobs if any(e["state"] == "pending" for e in _entries(record, job))]


# Whose word stands: scene_guard says.

def person_absent(scenes_dir, job_id):
    """[(start, end)] a person said job is not in, in any scene."""
    return [tuple(said[:2]) for said in _not_here(scenes_dir, job_id) if len(said) == 2]


def _casts(scenes_dir):
    return [Path(scenes_dir) / name for name in reading.names(scenes_dir) if name.endswith(".cast")]


def said_absent(scenes_dir, job_id):
    """[(start, end)] anybody said job is not in, a person or an agent, in any scene."""
    return [tuple(said[:2]) for said in _not_here(scenes_dir, job_id)]


def _not_here(scenes_dir, job_id):
    members = _members(scenes_dir, job_id)
    return [said for folder in _casts(scenes_dir)
            for said in _reached(folder, members, "not-here.json").get(job_id, [])]


def _members(scenes_dir, job_id):
    """The cast folders of the scenes job_id is in. A scene whose own file cannot be read is not
    known to hold anybody: list_scenes says so in the log and leaves it out."""
    return {f"{scene['id']}.cast" for scene in scene_store.list_scenes(Path(scenes_dir))
            if any(member["job"] == job_id for member in scene["members"])}


def _reached(folder, members, name):
    """reading.answers of a file of a scene's cast, for a run of a job: a file that cannot be read
    stops it only in a scene the job is in (members). Elsewhere it may still speak of the job, a
    scene it has left, so it is read, and passed over when it cannot be."""
    try:
        return reading.answers(folder / name, {})
    except reading.Unreadable as error:
        if folder.name in members:
            raise
        log.warning("%s", error)
        return {}


def of_scene(folder, name, job_id, default):
    """reading.answers of a file of a scene's cast, for a decision about job_id. A damaged file stops
    the members of its scene and nobody else."""
    try:
        return reading.answers(folder / name, default)
    except reading.Damaged:
        try:
            scene = scene_store.load_scene(folder.parent, folder.stem)
        except scene_store.SceneCorrupt:    # who is in it is not known: said by the scene's own warning
            scene = None
        if scene and any(member["job"] == job_id for member in scene["members"]):
            raise
        return default


# Questions.

def _person_in(job, start, end):
    return any(start <= a["frame"] < end and trust(a) >= PERSON for a in job.get("subjectAnchors") or [])


def _waiting(job, absent, entry):
    """An open answer that no mark or "not here" of a person has answered."""
    return (entry["state"] == "open"
            and decided(job, absent, *entry["span"]) not in ("anchor", "absent"))


def questions(record, members, absent=None):
    """[(shot, member, job, entry)] still open. absent: {job: spans}."""
    found = [(shot_of(record["cuts"], e["span"]), member, job, e)
             for member, job in members for e in _entries(record, job["id"])
             if _waiting(job, (absent or {}).get(job["id"], ()), e)]
    return sorted(found, key=lambda q: (q[0], q[1]["id"]))


def numbered(entry, fps=None):
    """The rows of an answer by the frame numbers of its own shot picture."""
    frames = point_pictures.shot_frames(*entry["span"], fps)
    return [[frames.index(row[0]) + 1, *row[1:]] for row in entry["rows"] if row[0] in frames]


def off_picture(entry, fps=None):
    """The rows the shot picture has no frame for (the shot was cut since): drawn by their own video frame."""
    frames = point_pictures.shot_frames(*entry["span"], fps)
    return sorted(row for row in entry["rows"] if row[0] not in frames)


def _settled(record, shot, job):
    """A person has said what there is to say of job in this shot."""
    span = _span(record, shot)
    return any(e["by"] == "user" for e in _entries(record, job["id"], span)) or _person_in(job, *span)


def _put(record, job_id, span, by, rows, sure, screen, state, **more):
    """One answer per member and shot: this one replaces what was there."""
    gone = _entries(record, job_id, span)
    record["entries"] = [e for e in record["entries"] if e not in gone]
    record["entries"].append({"id": record["next"], "job": job_id, "span": list(span), "by": by, "rows": rows,
                              "sure": sure, "screen": screen, "state": state, **more})
    record["next"] += 1


def _ask(record, shot, job_id, why, rows=(), other=None, **seen):
    """Turn job's answer of this shot into a question, or make one. seen: what more is known of why."""
    span = _span(record, shot)
    found = _entries(record, job_id, span)
    old = found[-1] if found else None
    _put(record, job_id, span, old["by"] if old else "agent", old["rows"] if old else list(rows),
         old["sure"] if old else True, old["screen"] if old else False, "open", why=why,
         **({"with": other} if other else {}), **seen)


def take(record, said, members, absent=None, check=None):
    """Put a request's answers into the record. An agent's answer replaces neither
    a person's nor an open question: it cannot confirm itself. Returns (the shots
    with an answer stored, [(shot, job, why)] left out)."""
    jobs = {job["id"]: job for _, job in members}
    stored, left = set(), []
    for shot, people in said.items():
        span = _span(record, shot)
        frames = _frames(record, span)
        for job_id, answer in people.items():
            by = answer["by"]
            old = _entries(record, job_id, span)
            asked = [e for e in old if e["state"] == "open"]
            why = ("person_answered" if not may_change(by, any(e["by"] == "user" for e in old))
                   else None if by == "user" or not asked
                   # a question that came along over a cut: the answer to the rest of the half is not at fault
                   else "carried_question" if all(e.get("carried") for e in asked) else "open_question")
            if why:
                left.append((int(shot), job_id, why))
                continue
            stored.add(int(shot))
            # a question confirmed keeps the frames its picture drew
            rows, parts = answer.get("rows"), []
            if not rows:
                given = [[frames[row[0] - 1], *row[1:]] for row in answer["seen"]]
                rows, parts = [row for row in given if row[5]], [row for row in given if not row[5]]
            # an agent's is looked at once more, on its own boxes, before anything is done with it
            state, more = "pending" if by == "user" or check else "unchecked", {"check": check} if check else {}
            if by != "user" and not answer["sure"]:
                # never applied by itself; where a person has spoken there is nothing to ask
                state, more = "open", {"why": "unsure"}
                if decided(jobs[job_id], (absent or {}).get(job_id, ()), *span):
                    state, more = "ended", {}
            _put(record, job_id, span, by, rows, answer["sure"], answer["screen"], state, **more,
                 **({"parts": parts} if parts else {}))
        _one_body_answered(record, shot, members)
    return stored, sorted(left)


def unchecked(record):
    """{shot: [entries]} of the answers nobody has looked at on their boxes."""
    found = {}
    for entry in record["entries"]:
        if entry["state"] == "unchecked":
            found.setdefault(shot_of(record["cuts"], entry["span"]), []).append(entry)
    return dict(sorted(found.items()))


def code_of(entries):
    """Names what was shown of a shot: a "right" for other answers is refused."""
    return hashlib.sha256(json.dumps(sorted(e["id"] for e in entries)).encode()).hexdigest()[:6]


def release(record, shot, members, check):
    """The answers of this shot have been looked at and are right. check: {"by", "at", "fetched"}."""
    record["entries"] = [{**e, "state": "pending", "check": check} if e["state"] == "unchecked"
                         and shot_of(record["cuts"], e["span"]) == shot else e for e in record["entries"]]
    _one_body_answered(record, shot, members)


def _ask_pairs(record, shot, members, tracks, rows_of, source):
    """source: what the tracks are, "given" boxes (answers and person marks) or the "follow" of the tracker."""
    jobs = {job["id"]: job for _, job in members}
    for first, one in members:
        a = one["id"]
        if a not in tracks or _settled(record, shot, one):
            continue
        partners = [b for _, other in members if (b := other["id"]) != a and b in tracks
                    and claims.same_body(tracks[a], tracks[b])]
        if not partners or any(e["state"] == "open" and e.get("with") in partners
                               for e in _entries(record, a, _span(record, shot))):
            continue
        # a person's member is the one to name: that body is theirs
        other = next((b for b in partners if _settled(record, shot, jobs[b])), partners[0])
        met = min(f for f in tracks[a].keys() & tracks[other].keys() if claims.same_body(
            {f: tracks[a][f]}, {f: tracks[other][f]}))
        _ask(record, shot, a, "same_body", rows_of.get(a, []), other, frame=met, metBy=source)


def _one_body_answered(record, shot, members):
    """Two members pointed at on one body, on the frames of the picture: both wait."""
    start, end = _span(record, shot)
    tracks = {}
    for _member, job in members:
        found = [e for e in _entries(record, job["id"], (start, end)) if e["state"] not in ("ended", "unchecked")]
        marks = {a["frame"]: a["box"] for a in job.get("subjectAnchors") or []
                 if a.get("box") and start <= a["frame"] < end and trust(a) >= PERSON}
        if marks:           # a person's mark says where they are, whatever was answered
            media = job["media"]
            tracks[job["id"]] = {f: [x1 * 100 / media["width"], y1 * 100 / media["height"],
                                     x2 * 100 / media["width"], y2 * 100 / media["height"]]
                                 for f, (x1, y1, x2, y2) in marks.items()}
        elif found and not found[-1]["screen"]:
            tracks[job["id"]] = {row[0]: row[1:5] for row in found[-1]["rows"]}
    _ask_pairs(record, shot, members, tracks, {}, "given")


def _met(first, second, scale, most=2):
    """Rows of the frames on which both follows are on one body: they are what the question is about, and the
    answered boxes need not have been on one picture."""
    shared = [f for f in sorted(first.keys() & second.keys())
              if claims.box_overlap(np.asarray(first[f], float), np.asarray(second[f], float)) >= claims.SAME_BOX]
    picked = [shared[len(shared) * (2 * n + 1) // (2 * most)] for n in range(most)] if shared else []
    return [[f, *(round(float(v) * s, 2) for v, s in zip(first[f], scale)), True] for f in sorted(set(picked))]


def followed_one_body(record, members, tracked, media):
    """The same test on the followed boxes. tracked: {job: {frame: box in pixels}}.
    Returns the jobs that have a new question."""
    scale = [100 / media["width"], 100 / media["height"]] * 2
    before = {e["id"] for e in record["entries"]}
    for shot, (start, end) in enumerate(zip(record["cuts"], record["cuts"][1:])):
        if not any(_entries(record, job["id"], (start, end)) for _, job in members):
            continue
        frames = _frames(record, (start, end))
        here = {job_id: {f: box for f, box in boxes.items() if start <= f < end} for job_id, boxes in tracked.items()}
        here = {job_id: boxes for job_id, boxes in here.items() if boxes}
        rows = {job_id: [[f, *(round(float(v) * s, 2) for v, s in zip(boxes[f], scale)), True]
                         for f in frames if f in boxes] for job_id, boxes in here.items()}
        asked = [job for _, job in members
                 if any(e["state"] == "open" for e in _entries(record, job["id"], (start, end)))]
        start_id = record["next"]
        _ask_pairs(record, shot, [pair for pair in members if pair[1] not in asked],
                   here, rows, "follow")
        record["entries"] = [{**e, "met": _met(here[e["job"]], here[e["with"]], scale)}
                             if e["id"] >= start_id and e.get("with") else e for e in record["entries"]]
    return {e["job"] for e in record["entries"] if e["id"] not in before}


def confirmed(record, wanted, members, absent=None):
    """{shot: {job: answer}} that says "yes" to open questions, as a person's."""
    open_ = {(shot, member["id"]): (job["id"], entry)
             for shot, member, job, entry in questions(record, members, absent)}
    said = {}
    if not isinstance(wanted, list):
        raise ValueError('"confirm" is a list of {"shot", "member"}.')
    for item in wanted:
        shot, name = (item.get("shot"), item.get("member")) if isinstance(item, dict) else (None, None)
        if type(shot) is not int or not isinstance(name, str) or (shot, name) not in open_:
            raise ValueError("There is no such open question.")
        job_id, entry = open_[shot, name]
        said.setdefault(str(shot), {})[job_id] = {
            "seen": [], "rows": entry["rows"], "screen": entry["screen"], "sure": True, "by": "user"}
    return said


def references(members, folder_of):
    """[{id, marks}] from each member's own anchors, a person's first; never the
    app's guess, which may be somebody else."""
    found = []
    for member, job in members:
        anchors = sorted((a for a in job.get("subjectAnchors") or [] if trust(a) > AUTOMATIC),
                         key=lambda a: (-trust(a), a["frame"]))
        tracked = None
        marks = []
        for anchor in anchors[:point_pictures.MARKS]:
            box = anchor.get("box")
            if box is None:
                if tracked is None:
                    tracked = JobCache(folder_of(job) / "preview.mp4").tracked_boxes(any_version=True)
                box = tracked.get(anchor["frame"])
            if box is not None:
                marks.append({"frame": anchor["frame"], "box": [float(v) for v in box]})
        found.append({"id": member["id"], "marks": marks})
    return found


def _number(value):
    return type(value) in (int, float)


def _seen(entry, frames):
    """One member on one shot picture, as stored; ValueError when it cannot be read."""
    if not isinstance(entry, dict) or not isinstance(entry.get("seen"), list):
        raise ValueError('Each character needs {"seen": [...]}.')
    flags = [entry.get("sure", True), entry.get("screen", False),
             *(row[5] for row in entry["seen"] if isinstance(row, list) and len(row) == 6)]
    if any(type(flag) is not bool for flag in flags):
        raise ValueError('"sure", "screen" and "whole" are true or false.')
    found, numbers = [], set()
    for row in entry["seen"]:
        if (not isinstance(row, list) or len(row) not in (5, 6) or type(row[0]) is not int
                or not 1 <= row[0] <= len(frames) or row[0] in numbers or not all(map(_number, row[1:5]))
                or not (0 <= row[1] < row[3] <= 100 and 0 <= row[2] < row[4] <= 100)):
            raise ValueError("Each box is [frame number on the picture, x1, y1, x2, y2, whole], coordinates 0-100, "
                             "one box per frame.")
        numbers.add(row[0])
        found.append([*row[:5], row[5] if len(row) == 6 else True])
    return {"seen": found, "sure": entry.get("sure", True), "screen": entry.get("screen", False)}


def checked(answers, shots, members, by):
    """{shot: {job: answer}} of a request's answers; ValueError when any cannot be read."""
    if not isinstance(answers, dict):
        raise ValueError('"answers" is an object {shot number: {character: ...}}.')
    by_shot = {str(page["shot"]): page for page in shots}
    ids = {member["id"]: member["job"] for member, _ in members}
    found = {}
    for shot, people in answers.items():
        if shot not in by_shot:
            raise ValueError(f"There is no shot {shot}.")
        if not isinstance(people, dict) or people.keys() != ids.keys():
            raise ValueError(f"Shot {shot} needs exactly the characters {', '.join(ids)}.")
        found[shot] = {ids[name]: {**_seen(entry, by_shot[shot]["frames"]), "by": by}
                       for name, entry in people.items()}
    return found


def _pixels(low, high, size):
    """The side of a box in pixels from 0..100, no thinner than an anchor may be."""
    low, high = low * size / 100, high * size / 100
    if high - low < SMALLEST:
        low = min(max(0., (low + high - SMALLEST) / 2), size - SMALLEST)
        high = low + SMALLEST
    return round(low, 2), round(high, 2)


def _anchor(row, media, by):
    x1, x2 = _pixels(row[1], row[3], media["width"])
    y1, y2 = _pixels(row[2], row[4], media["height"])
    return {"frame": row[0], "points": [[round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)]],
            "box": [x1, y1, x2, y2], **({} if by == "user" else {"confirmed": by})}


def _written(entry, media):
    """The anchors an answer says: nothing for a copy on a screen, that is not the member."""
    return [] if entry["screen"] else [_anchor(row, media, entry["by"]) for row in entry["rows"]]


def wrote(entry, media, anchor):
    """The stored anchor is one this answer wrote, unchanged: the same place, and still of the same hand."""
    place = _places([anchor], *entry["span"])
    return (bool(place) and not anchor.get("auto") and (trust(anchor) >= PERSON) == (entry["by"] == "user")
            and place[0] in _places(_written(entry, media), *entry["span"]))


def anchors(job, record, absent=()):
    """(the anchors job is to be tracked with, the answers that change them, the
    shots left as they were because a person has spoken there). Only an answer not
    yet applied adds anything. Where a question is open the member keeps a
    person's anchors only."""
    found = {a["frame"]: a for a in job.get("subjectAnchors") or []}
    used, kept = [], []
    for entry in sorted(_entries(record, job["id"]), key=lambda e: e["id"]):
        if entry["state"] not in ("pending", "open"):
            continue
        start, end = entry["span"]
        here = [frame for frame in found if start <= frame < end]
        if entry["state"] == "pending":
            if not may_change(entry["by"], decided(job, absent, start, end)):
                kept.append(entry)
                continue
            used.append(entry)
        for frame in here:
            if may_change(entry["by"] if entry["state"] == "pending" else "agent", trust(found[frame]) >= PERSON):
                del found[frame]
        if entry["state"] == "pending":
            found.update((a["frame"], a) for a in _written(entry, job["media"]))
    return [found[frame] for frame in sorted(found)], used, kept


def _places(anchors_, start, end):
    return [[a["frame"], a.get("points"), a.get("box")] for a in sorted(anchors_, key=lambda a: a["frame"])
            if start <= a["frame"] < end]


def _holds(entry, job, stored):
    """The stored anchors say what this answer says."""
    start, end = entry["span"]
    wanted = _places(_written(entry, job["media"]), start, end)
    mine = [a for a in stored if not a.get("auto") and may_change(entry["by"], trust(a) >= PERSON)]
    return (all(place in _places(stored, start, end) for place in wanted)
            and all(place in wanted for place in _places(mine, start, end)))


def bound(folder, entry, job, stored):
    """What this answer says is stored where it binds: its boxes among the job's anchors (a part of a body
    too); "not here" and "only on a screen", which write no anchor, in this scene's not-here.json."""
    if not _holds(entry, job, stored):
        return False
    if _written(entry, job["media"]):
        return True
    start, end = entry["span"]
    return any(said[0] <= start and end <= said[1] and (entry["by"] != "user" or len(said) == 2)
               for said in reading.answers(folder / "not-here.json", {}).get(job["id"], []))


def ran(scenes_dir, job, before, stored, person):
    """After a run stored its anchors: the answers now bound (see bound()) are applied, once.
    person: a person's own run, and what it changed in a shot ends what was
    answered there. OSError when a scene of the job could not be brought up to date."""
    members, missed = _members(scenes_dir, job["id"]), None
    for folder in _casts(scenes_dir):
        try:
            with cast.lock(folder):
                record = read(folder)
                entries = []
                for entry in record["entries"]:
                    if entry["job"] == job["id"] and entry["state"] in ("pending", "applied"):
                        if entry["state"] == "pending" and bound(folder, entry, job, stored):
                            entry = {**entry, "state": "applied"}
                        elif person and _places(before, *entry["span"]) != _places(stored, *entry["span"]):
                            entry = {**entry, "state": "ended"}
                    entries.append(entry)
                if entries != record["entries"]:
                    save(folder, {**record, "entries": entries})
        except OSError as error:
            if folder.name in members:
                missed = error
            else:
                log.warning("%s", error)
    if missed:
        raise missed


def mark(folder, ids, state):
    """Set the state of these answers."""
    with cast.lock(folder):
        record = read(folder)
        save(folder, {**record, "entries": [{**e, "state": state} if e["id"] in ids else e
                                            for e in record["entries"]]})


def note_absent(folder, job, used):
    """Put into not-here.json the shots the answers about to be applied say job
    is absent from, so that nobody asks about them again. Returns the entries added."""
    with cast.lock(folder):
        stored = reading.answers(folder / "not-here.json", {})
        said, added = list(stored.get(job["id"], [])), []
        for entry in used:
            start, end = entry["span"]
            who = [] if entry["by"] == "user" else ["agent"]
            # a person's answer replaces what anybody said of the shot, an agent's only its own
            said = [old for old in said if not (old[:2] == [start, end] and (not who or old[2:] == who))]
            if entry["screen"] or not entry["rows"]:
                said.append([start, end, *who])
                added.append([start, end, *who])
        if said != stored.get(job["id"], []):
            cast._write(folder / "not-here.json", {**stored, job["id"]: said})
        return added


def forget(folder, job_id, ids, absent):
    """Take these answers back, and what they said of job's absence."""
    with cast.lock(folder):
        record = read(folder)
        save(folder, {**record, "entries": [e for e in record["entries"] if e["id"] not in ids]})
        stored = reading.answers(folder / "not-here.json", {})
        if job_id in stored:
            cast._write(folder / "not-here.json",
                        {**stored, job_id: [old for old in stored[job_id] if old not in absent]})


def _records(scenes_dir, job_id):
    """Every record that answers about job, in its scene still or no longer."""
    members = _members(scenes_dir, job_id)
    for folder in _casts(scenes_dir):
        record = {**empty(), **_reached(folder, members, "point.json")}
        if any(e["job"] == job_id for e in record["entries"]):
            yield record


def open_spans(scenes_dir, job):
    """[(start, end)] where a question about job is open."""
    absent = person_absent(scenes_dir, job["id"])
    return sorted({tuple(e["span"]) for record in _records(scenes_dir, job["id"])
                   for e in _entries(record, job["id"]) if _waiting(job, absent, e)})


def closed_spans(scenes_dir, job_id):
    """[(start, end)] of the shots somebody answered or asked about this member:
    what was said there stands, and the search by appearance does not add to it."""
    # an answer nobody has looked at closes nothing yet
    return sorted({tuple(e["span"]) for record in _records(scenes_dir, job_id)
                   for e in _entries(record, job_id) if e["state"] != "unchecked"})

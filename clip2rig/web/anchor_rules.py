"""What anchors may be set, kept or overruled, and whose word counts."""

from flask import request

from clip2rig import scene_guard
from clip2rig import review
from clip2rig.tracking.pose_reading import COCO_JOINTS
from clip2rig.pose.joint_hints import MAX_HINTS
from clip2rig.pose import corrections
from clip2rig.tracking import pointing
from clip2rig import scenes as scene_store
from clip2rig.tracking import cast, claims, pending
from clip2rig.job_cache import AGENT, PERSON, trust
from clip2rig.pipeline import JOINTS
from clip2rig.web import webapp, job_records, job_line


def set_aside(job, folder, by=None):
    """Before a new reading replaces this one: move its corrections to the history
    and put the uncorrected reading back as rig.json. Wherever this stops, no
    point and no old copy is left to be applied to the new reading. The step is
    the one of whoever started the run, and is undone by the rules of any other."""
    store = corrections.load(folder, job.pop("jointHints", ()))
    if store["points"]:
        writer = "user" if by == "user" or job.get("applyingPerson") or by not in ("agent", AUTHORED) else "agent"
        aside = corrections.authored(store, corrections.replace(store, []), [], writer)
        if gone := corrections.placed(store["points"]):     # what views and the undo hint read, after a restart too
            agents = sum(point in store.get("agent", ()) for point in gone)
            aside["history"][-1] = {**aside["history"][-1],
                                    "aside": {"agent": agents, "person": len(gone) - agents}}
        # nobody took it away, so the same joints may be set again
        corrections.save(folder, {**aside, "removed": store.get("removed", [])})
    original = folder / "automatic-rig.json"
    if original.is_file():
        corrections.place(original, folder / "rig.json")
        original.unlink()


CONFIRMERS = ("user", "agent")     # who said on purpose that an anchor is the right person
AUTHORED = "authored"               # a run built from stored answers: not a sender, no request may say it


def keep_provenance(anchors, before, by=None):
    """An anchor the app chose stays marked so when a run is given it back: a
    client returns only where it is. Moved, redrawn or sent as confirmed, it is
    the user's; who confirmed it is kept too. by="agent": an AI agent sends the
    request, so what it adds or moves is its word. A client's "agent" beside a
    changed or a person's stored anchor is a leftover and does not count."""
    stored = {a["frame"]: a for a in before}
    kept = []
    for anchor in anchors:
        old = stored.get(anchor["frame"])
        same = old is not None and all(anchor.get(key) == old.get(key) for key in ("points", "box"))
        if by == AUTHORED:      # every anchor comes with its own author's word
            if same and (old.get("auto") or anchor.get("confirmed") == old.get("confirmed")):
                anchor = {**anchor, **{key: old[key] for key in ("auto", "main", "match", "confirmed") if key in old}}
            kept.append(anchor)
            continue
        if by == "agent" and "confirmed" in anchor:
            anchor = {**anchor, "confirmed": "agent"}
        if anchor.get("confirmed") == "agent" and old is not None and not (same and trust(old) < PERSON):
            anchor = {key: value for key, value in anchor.items() if key != "confirmed"}
        if by == "agent" and not same:
            anchor = {**anchor, "confirmed": "agent"}
        elif same and (old.get("auto") or old.get("confirmed")):
            keys = ("main",) if "confirmed" in anchor else ("auto", "main", "match", "confirmed")
            anchor = {**anchor, **{key: old[key] for key in keys if key in old}}
        kept.append(anchor)
    return kept


def dropped(before, now):
    """The anchors of a person or an agent that a run did not keep as they were.
    The app's own are chosen afresh by every run, so losing one is no removal."""
    kept = {new["frame"] for new in now}       # one moved in its frame is not removed
    return [old for old in before if trust(old) >= AGENT and old["frame"] not in kept]


def removed_anchors(job, anchors, mode, by):
    """What removedAnchors says after a run: the earlier list with what this run
    removed, one per frame. Only a person's run takes off what is listed again."""
    before = job.get("subjectAnchors") or []
    merged = {a["frame"]: a for a in job.get("removedAnchors") or []}
    for gone in (dropped(before, anchors) if mode == "subject" else before):
        # a person's entry is never replaced by a lesser word on the same frame
        if gone["frame"] not in merged or trust(gone) >= trust(merged[gone["frame"]]):
            merged[gone["frame"]] = gone
    if by != "agent":
        for anchor in anchors:
            merged.pop(anchor["frame"], None)
    return [merged[frame] for frame in sorted(merged)]


def person_removed(job, anchors, by):
    """The frames a person took a mark away from and has not marked again: a
    decision of theirs, which outlives the mark."""
    now = {a["frame"] for a in anchors} if by == "user" else set()
    frames = set(job.get("personRemoved") or [])
    if by == "user":
        frames |= {a["frame"] for a in job.get("subjectAnchors") or [] if trust(a) >= AGENT}
    return sorted(frames - now)


def wrong_shots(folder, job, frames):
    """[start, end] of the shots of these frames."""
    if not frames:
        return []
    count = job["media"]["frameCount"]
    cuts = [0, *review.read_json(folder / "rig.json").get("cuts", []), count]
    return [list(shot) for shot in zip(cuts, cuts[1:]) if any(shot[0] <= frame < shot[1] for frame in frames)]


def still_absent(job, marks, asked=None):
    """The shots answered "the rig there is on somebody else" that hold no mark: a mark in one opens it again,
    and a run asked without any mark starts from nothing. asked: what the run was given, where marks is what
    is left of it: with every mark overruled the shots stay closed, and nobody else is chosen."""
    return [shot for shot in job.get("absentShots") or []
            if (asked or marks) and not any(shot[0] <= frame < shot[1] for frame in marks or ())]


def asked_anchors(job, marks, reviewed_boxes, confirmations, by):
    """The anchors a run was given, as they will be stored."""
    boxes, said = reviewed_boxes or {}, confirmations or {}
    anchors = [{"frame": frame, "points": [point], **({"box": boxes[frame]} if frame in boxes else {})}
               for frame, point in sorted(marks.items())]
    anchors = [{**a, "confirmed": said[a["frame"]]} if a["frame"] in said else a for a in anchors]
    # a removed anchor keeps who said it when it is brought back
    return keep_provenance(anchors, [*(job.get("removedAnchors") or []), *(job.get("subjectAnchors") or [])], by)


def person_word_about(job):
    """What of a person's a job holds, its answers in every scene too. Read from the files at
    each call: one that cannot be read may hold a person's word, so it refuses (Unreadable)."""
    scenes = scene_store.every_scene(webapp.SCENES)
    folders = [webapp.SCENES / f"{scene['id']}.cast" for scene in scenes]
    answers = [entry for folder in folders for entry in
               (*pointing.of_scene(folder, "answers.json", job["id"], []),
                *pointing.of_scene(folder, "point.json", job["id"], {}).get("entries", ())) if entry["job"] == job["id"]]
    not_here = [said for scene, folder in zip(scenes, folders)
                if any(member["job"] == job["id"] for member in scene["members"])
                for said in pointing.of_scene(folder, "not-here.json", job["id"], {}).get(job["id"], [])
                if said[2:] != ["agent"]]
    return scene_guard.person_word(job, job_records.location(job), not_here, answers, pointing.open_spans(webapp.SCENES, job))


def marks_from_request(raw, info):
    if not isinstance(raw, list) or not raw or len(raw) > info["frameCount"]:
        raise ValueError("Add at least one marked frame.")
    marks = {}
    for mark in raw:
        if not isinstance(mark, dict):
            raise ValueError("A joint mark is not valid.")
        frame, points = mark.get("frame"), mark.get("points")
        if type(frame) is not int or not 0 <= frame < info["frameCount"] or frame in marks:
            raise ValueError("A mark's frame is not valid or is used twice.")
        if not isinstance(points, list) or len(points) != len(JOINTS):
            raise ValueError("Each mark needs every joint placed or marked hidden.")
        for point in points:
            if point is None:
                continue
            if (not isinstance(point, list) or len(point) != 2
                    or any(type(axis) not in (int, float) for axis in point)
                    or not (0 <= point[0] < info["width"] and 0 <= point[1] < info["height"])):
                raise ValueError("A joint point is outside the video.")
        marks[frame] = points
    if any(all(points[i] is None for points in marks.values()) for i in range(len(JOINTS))):
        raise ValueError("Mark each joint at least once.")
    return dict(sorted(marks.items()))


def subject_marks(raw, info, reviewed_boxes=None, confirmations=None):
    """Anchors are optional: without any, the main character is chosen automatically."""
    if raw is None:
        return {}
    if not isinstance(raw, list) or len(raw) > info["frameCount"]:
        raise ValueError("A person mark is not valid.")
    marks = {}
    for mark in raw:
        if not isinstance(mark, dict):
            raise ValueError("A person mark is not valid.")
        frame, points = mark.get("frame"), mark.get("points")
        if type(frame) is not int or not 0 <= frame < info["frameCount"] or frame in marks:
            raise ValueError("A mark's frame is not valid or is used twice.")
        if not isinstance(points, list) or len(points) != 1:
            raise ValueError("Each person mark needs exactly one point.")
        point = points[0]
        if (not isinstance(point, list) or len(point) != 2
                or any(type(axis) not in (int, float) for axis in point)
                or not (0 <= point[0] < info["width"] and 0 <= point[1] < info["height"])):
            raise ValueError("The point that picks the person is outside the video.")
        box = mark.get("box")
        if box is not None:
            if (not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box)
                    or not (0 <= box[0] <= point[0] <= box[2] <= info["width"]
                            and 0 <= box[1] <= point[1] <= box[3] <= info["height"]
                            and box[2] - box[0] >= 12 and box[3] - box[1] >= 12)):
                raise ValueError("The person box is not valid.")
            if reviewed_boxes is not None:
                reviewed_boxes[frame] = box
        by = mark.get("confirmed")
        if by is not None:
            if by not in CONFIRMERS:
                raise ValueError("A confirmation mark is not valid.")
            if confirmations is not None:
                confirmations[frame] = by
        marks[frame] = point
    return marks


def joint_hints(raw, info):
    if not isinstance(raw, list) or len(raw) > MAX_HINTS:
        raise ValueError(f"At most {MAX_HINTS} joint fixes are accepted.")
    names = {*COCO_JOINTS, "neck", "pelvis"}
    known = {}
    for hint in raw:
        if not isinstance(hint, dict):
            raise ValueError("A joint fix is not valid.")
        frame, name, point = hint.get("frame"), hint.get("joint"), hint.get("point")
        if (type(frame) is not int or not 0 <= frame < info["frameCount"] or not isinstance(name, str)
                or name not in names or (frame, name) in known or not isinstance(point, list) or len(point) != 2
                or any(type(axis) not in (int, float) for axis in point)
                or not (0 <= point[0] < info["width"] and 0 <= point[1] < info["height"])):
            raise ValueError("The joint name, frame or coordinates of a fix are not valid.")
        known[frame, name] = {"frame": frame, "joint": name, "point": point}
    return list(known.values())


def persons_waiting(job, frames, said=None):
    """Why an agent may not add, move or take away the marks of these frames, else None. said: see pending.spans."""
    theirs = pending.spans(webapp.SCENES, webapp.JOBS, job, said)
    held = sorted(frame for frame in frames if any(start <= frame < end for start, end in theirs))
    return f"Frame {', '.join(map(str, held))}: {NOT_APPLIED_YET}" if held else None


def waits_for_a_person(job, payload):
    """Why this agent's run cannot be taken: it adds or moves an anchor where a
    person has said no, or has yet to answer. Else None."""
    given = payload.get("anchors")
    if not isinstance(given, list):
        return None
    stored = {a["frame"]: (a.get("points"), a.get("box")) for a in job.get("subjectAnchors") or []}
    if why := persons_waiting(job, [a["frame"] for a in given if isinstance(a, dict) and type(a.get("frame")) is int
                                    and stored.get(a["frame"]) != (a.get("points"), a.get("box"))]):
        return why
    return scene_guard.place_refusal(job, given, pointing.open_spans(webapp.SCENES, job),
                                     pointing.person_absent(webapp.SCENES, job["id"]), job_records.shot_spans) \
        or body_refusal(job, given)


def partners_anchors(job):
    """{job id: its anchors} of the other members of job's scenes; of one that is running, what its run was given."""
    others = {}
    for other in claims.partners(webapp.SCENES, job["id"]):
        # find_job() would take `lock`, which callers already hold
        found = job_records.jobs.get(other) or job_records.disk_job(other, wait=False)
        if found is None:
            job_records.refuse_unread(other)
        else:
            stored = job_line.asked_runs[other] if found.get("status") == "running" and other in job_line.asked_runs \
                else found.get("subjectAnchors") or []
            others[other] = pending.claimed(stored, pending.marks(webapp.SCENES, webapp.JOBS, found))
    return others


def another_has(job, others, anchor):
    """The job of others that has the body of this anchor by at least an agent's word, else None: asked when an
    agent's mark is taken and again when a run is about to follow it."""
    try:
        return claims.taken_by(webapp.JOBS, others.items(), anchor, AGENT, job["media"]["height"])
    except (TypeError, ValueError, IndexError):      # not an anchor: the request is refused for that
        return None


NOT_APPLIED_YET = ("a person has answered in this shot and that answer is not applied yet (waiting to run, or the run failed): "
                   "an agent does not answer for them. They run it again or answer again.")


def persons_answer_there(job_id, start, end):
    """Has a person an answer about job_id in these frames that no run has stored?"""
    return crosses(persons_spans(job_id), start, end)


def persons_spans(job_id):
    job = job_records.find_job(job_id, wait=False)
    return pending.spans(webapp.SCENES, webapp.JOBS, job) if job else []


def crosses(spans, start, end):
    return any(max(start, first) < min(end, last) for first, last in spans)


def keep_persons(job_id, start, end, by):
    """Raise where an agent answers what a person has answered and no run has stored yet."""
    if by == "agent" and persons_answer_there(job_id, start, end):
        raise cast.Taken(NOT_APPLIED_YET[0].upper() + NOT_APPLIED_YET[1:])


def body_refusal(job, given):
    """Why an agent may not put these anchors: one it adds or moves is on a body that is another member's by a
    word as good, so that the run would give the shot to nobody, or to both. Else None."""
    stored = {a["frame"]: (a.get("points"), a.get("box")) for a in job.get("subjectAnchors") or []}
    new = [a for a in given if isinstance(a, dict) and type(a.get("frame")) is int and a.get("points")
           and stored.get(a["frame"]) != (a.get("points"), a.get("box"))]
    if not new:
        return None
    others = partners_anchors(job)
    for anchor in new:
        if holder := another_has(job, others, anchor):
            return (f"Frame {anchor['frame']}: this person is already the mark of {job_records.scene_member(holder)} in this shot; "
                    "an agent does not give two people one body.")
    return None


def old_page(payload):
    """The refusal for a page of an earlier web build, else None. A browser names
    its origin; the web sends "by" with every change, a script need not."""
    if isinstance(payload, dict) and payload.get("by") is None and request.headers.get("Origin"):
        return {"error": "The open page is an old version of the site, so nothing was done. Reload the page (F5) and do it again."}, 409
    return None


def bad_by(payload):
    """The refusal when "by" names nobody that can be, else None."""
    if payload.get("by") not in (None, *CONFIRMERS):
        return {"error": "by is \"user\" or \"agent\"."}, 400
    return None


def handwork_refusal(job, by, refine=False):
    """scene_guard.handwork: decided by the work on disk, whatever the last run
    left the job's status at."""
    return scene_guard.handwork(job, job_records.location(job), by, refine)


def held_marks(job):
    """The frames of job's anchors on a body another member has: an agent does not confirm those, a confirmed
    mark there would put two members on one body."""
    others = partners_anchors(job)
    return {a["frame"] for a in job.get("subjectAnchors") or [] if another_has(job, others, a)}

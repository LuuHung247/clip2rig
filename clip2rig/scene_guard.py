"""The one place that says what an agent may change of what a person decided.

A person decides by a mark, by taking a mark away, by "not here", by an answer
to who is who or to the pointing pictures, by joint corrections, head sizes, a
name and a build they started. Only a person changes any of these.
"""

from clip2rig.job_cache import PERSON, trust
from clip2rig.pose import corrections, head_mark
from clip2rig.pose.joint_hints import drawing_of

SAID_NO = "a person said they are not here; ask them"


class Theirs(ValueError):
    """An agent asked to change what a person decided (409)."""


def may_change(by, persons):
    """Whether by may change what is (persons true) or is not a person's."""
    return by == "user" or not persons


# Places on the video.

def _overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def said_no(job, absent, start, end):
    """What a person has said against job in [start, end): "removed" (they took a
    mark away), "absent" (not there) or None. absent: the spans a person said job
    is not in."""
    gone = [a["frame"] for a in job.get("removedAnchors") or [] if trust(a) >= PERSON]
    if any(start <= frame < end for frame in [*gone, *(job.get("personRemoved") or [])]):
        return "removed"
    if any(_overlap((start, end), said) * 2 > min(end - start, said[1] - said[0]) for said in absent):
        return "absent"
    return None


def decided(job, absent, start, end):
    """"anchor" (there, by a person's mark), else said_no()."""
    if any(start <= a["frame"] < end and trust(a) >= PERSON for a in job.get("subjectAnchors") or []):
        return "anchor"
    return said_no(job, absent, start, end)


def place_refusal(job, given, asked, absent, spans_of):
    """Why an agent may not have these anchors, else None. Only those it adds or
    moves count: beside a person's mark it may add one, where they said no or
    have yet to answer it may not. asked: the spans with an open question;
    spans_of(job, frames) -> the shot of each."""
    stored = {a["frame"]: (a.get("points"), a.get("box")) for a in job.get("subjectAnchors") or []}
    frames = [a["frame"] for a in given if isinstance(a, dict) and type(a.get("frame")) is int
              and stored.get(a["frame"]) != (a.get("points"), a.get("box"))]
    waiting = [f for f in frames if any(start <= f < end for start, end in asked)]
    if waiting:
        return (f"Frame {', '.join(map(str, waiting))} is in a shot with a question about this character waiting for a "
                "person: an agent places no mark there. Ask them.")
    if not frames or not (absent or job.get("removedAnchors") or job.get("personRemoved")):
        return None
    no = [f for f, span in zip(frames, spans_of(job, frames))
          if not may_change("agent", said_no(job, absent, *span) is not None)]
    if no:
        return f"Frame {', '.join(map(str, no))}: {SAID_NO} (an agent places no mark in that whole shot)."
    return None


# Manual work a run would lose.

def persons_points(store):
    """The joint corrections of a person: every one no agent is on record as writing."""
    agents = store.get("agent", [])
    return [point for point in store["points"] if point not in agents]


def removed_refusal(store, after, drawings):
    """Why an agent may not give the points after: one of them is a joint a person
    took off the same held drawing. Else None."""
    gone = {(frame, joint) for at, joint in store.get("removed", ()) for frame in drawing_of(at, drawings)}
    if any(point not in store["points"] and (point["frame"], point["joint"]) in gone for point in after):
        return "A person removed this joint point (on the same drawing): an agent may not place it again. Ask them."
    return None


def corrections_refusal(store, after, undo, drawings):
    """Why an agent may not turn the corrections of store into the points after,
    else None: a person's point is changed, on its own frame or another of the
    same held drawing (drawings: [(start, end)]), or the step it takes back is
    not an agent's (bringing back what a person removed is a change of theirs
    too)."""
    theirs = persons_points(store)
    if any(point not in after for point in theirs):
        return "Some joint points were fixed by a person: an agent may not change or remove them."
    said = {}
    for point in theirs:
        for frame in drawing_of(point["frame"], drawings):
            said.setdefault((frame, point["joint"]), []).append({**point, "frame": frame})
    if any(point not in store["points"] and not point.get("ok") and (point["frame"], point["joint"]) in said
           and point not in said[point["frame"], point["joint"]] for point in after):
        return "A person fixed this joint on the same drawing (on another frame): an agent may not overwrite it. Ask them."
    if why := removed_refusal(store, after, drawings):
        return why
    if undo and store.get("history") and not may_change("agent", store["history"][-1].get("by") != "agent"):
        return "The latest fix step is a person's (or it is unknown whose): an agent cannot undo it. Ask them."
    return None


def handwork(job, folder, by, refine=False):
    """Why by may not track job again: a person's joint corrections would be set
    aside, or their head sizes dropped (refine: only the joint points are
    replaced). Else None."""
    theirs = ["joint points fixed by hand"] if persons_points(
        corrections.load(folder, job.get("jointHints", ()))) else []
    if not refine and any(mark["by"] == head_mark.PERSON for mark in head_mark.load(folder)["marks"]):
        theirs.append("a chosen head size")
    if theirs and not may_change(by, True):
        return (f"This video has {' and '.join(theirs)} from a person (or it is unknown from whom); running again would lose "
                "them, so an agent does not run it. Ask them: keep the current result, or they run it again themselves (on the web page, or send by: user).")
    return None


# Whose word a member of a scene rests on.

def persons_corrections(store):
    """Whether a person ever changed the joint points, set aside or undone too. A
    set from before writers were noted counts as theirs."""
    writers = store.get("writers")
    if writers is None:
        return bool(store["points"] or store.get("ever") or any(step["restore"] for step in store["history"]))
    return any(writer != "agent" for writer in writers)


def person_word(job, folder, not_here, answers, asked=()):
    """What of a person's the job holds or held, else None: what a new run set aside
    counts too. not_here: shots a person said it is not in; answers: the cast and
    pointing answers about it; asked: the spans with an open question."""
    anchors = [*(job.get("subjectAnchors") or []), *(job.get("removedAnchors") or [])]
    if job.get("personMarked") or job.get("personRemoved") or any(trust(anchor) == PERSON for anchor in anchors):
        return "a person's mark"
    if persons_corrections(corrections.load(folder, job.get("jointHints", ()))):
        return "joint fix points"
    if head_mark.said_by_person(head_mark.load(folder)):
        return "a person's head size"
    if not_here or any(entry.get("by") == "user" for entry in answers):
        return "a person's who-is-who answer"
    if asked:
        return "a question is waiting for a person"
    return None


def again_refusal(scene, people, job_of, word_of):
    """Why an agent may not build these people into the scene, else None: a second
    rig of a member a person has a say in would go around what they said."""
    asked = {p.get("name") for p in people if isinstance(p, dict) and isinstance(p.get("name"), str)}
    for member in scene["members"]:
        if member["label"] in asked:
            job = job_of(member["job"])
            reason = "named by a person" if member.get("namedBy") == "user" else word_of(job) if job else None
            if reason:
                return f"{member['label']} is already in the scene ({reason}); only a person can build them again. Ask them."
    return None


def drop_refusal(build, by):
    """Why by may not cancel this build or take a person out of it, else None."""
    if not may_change(by, build.get("by") == "user"):
        return "A person started this build: only a person can cancel it or remove people. Ask them."
    return None


def refusal(scene, members, job_of, word_of):
    """Why an agent may not send this member list for the scene, else None.
    job_of(id) -> job or None; word_of(job) -> what person_word found."""
    asked = {m.get("job"): m.get("label") for m in members if isinstance(m, dict) and isinstance(m.get("job"), str)}
    for member in scene["members"]:
        if member["job"] in asked and asked[member["job"]] == member["label"]:
            continue
        job = job_of(member["job"])
        reason = "named by a person" if member.get("namedBy") == "user" else word_of(job) if job else None
        if (reason is None and job and member.get("namedBy") != "agent"
                and not any(a.get("confirmed") == "agent" for a in job.get("subjectAnchors") or [])):
            reason = "nothing shows that an agent placed them"
        if reason:
            return f"{member['label']}: {reason}; only a person can rename or remove them from the scene. Ask them."
    return None

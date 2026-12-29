"""What a request to track or correct will change, before it is queued."""

from clip2rig import scene_guard
from clip2rig import reading
from clip2rig import review
from clip2rig.pose import corrections
from clip2rig import worklist
from clip2rig import shown as drawn_rig
from clip2rig.tracking import claims, pending
from clip2rig.job_cache import AGENT, PERSON, trust
from clip2rig.web import webapp, job_records, job_line, request_book, anchor_rules


def persons_word(job, frames, anchors):
    """[(job, spans)]: what a person's marking job on these frames ends: what was unfinished about those shots,
    and what was unfinished of another member of the scene on a body they give job. Reads only, and reads all
    that settling it will: a record that cannot be read refuses before anything is changed."""
    ended = [(job, job_records.shot_spans(job, sorted(frames)))]
    height = job["media"]["height"]
    put = [a for a in anchors if a["frame"] in set(frames) and trust(a) >= PERSON]
    for other in claims.partners(webapp.SCENES, job["id"]) if put else ():
        found = job_records.jobs.get(other) or job_records.disk_job(other, wait=False)      # asked with `lock` held
        if not found:
            continue
        gone = [mark["frame"] for mark in pending.marks(webapp.SCENES, webapp.JOBS, found, keeping=True)
                if claims.taken_by(webapp.JOBS, [(job["id"], put)], mark, PERSON, height)]
        ended.append((found, job_records.shot_spans(found, gone)))
    for member, _ in ended:
        pending.readable(webapp.SCENES, member["id"])
    return ended


def settle_word(ended, request_id):
    for job, spans in ended:
        try:
            pending.settle(webapp.SCENES, webapp.JOBS, job, spans, but=request_id)
        except reading.Unreadable:      # damaged since: what waits there stays listed, and the run goes on
            webapp.app.logger.warning("Cannot settle what waits of job %s", job["id"], exc_info=True)


def may_be_overruled(job, payload):
    """What to tell an agent whose new mark is taken without knowing that the body is free, else None."""
    stored = {a["frame"]: (a.get("points"), a.get("box")) for a in job.get("subjectAnchors") or []}
    new = [a for a in payload.get("anchors") or () if isinstance(a, dict) and a.get("points")
           and type(a.get("frame")) is int and stored.get(a["frame"]) != (a.get("points"), a.get("box"))]
    others = anchor_rules.partners_anchors(job) if new else {}
    frames, members = [], set()
    for anchor, span in zip(new, job_records.shot_spans(job, [a["frame"] for a in new])):
        if span[1] - span[0] == 1:      # no cuts yet: any of their marks may be of this shot
            span = (0, job["media"]["frameCount"])
        if found := claims.unsure(webapp.JOBS, others.items(), anchor, span, AGENT):
            frames.append(anchor["frame"])
            members.update(found)
    if not frames:
        return None
    return (f"Accepted, but it may be overruled: {', '.join(sorted(map(job_records.scene_member, members)))} has a mark not yet "
            f"followed in the shot of frame {', '.join(map(str, frames))}, so it is not known whether this is the same person. "
            "Check the marks after the run.")


def plan_run(job, payload):
    """(what to run for this request against the job as it is, None) or (None, (refusal, code))."""
    mode, by = payload["mode"], payload["by"]
    marks = None
    store = None
    reviewed_boxes, confirmations = {}, {}
    refine = "jointHints" in payload
    theirs = job.get("opponentAnchors") or []
    try:
        if refine:
            if mode != "subject" or job["status"] != "complete" or not str(job.get("method")).startswith("RTMPose"):
                raise ValueError("A Lock person result is needed before fixing joints.")
            if payload.get("anchors"):
                raise ValueError("Change person marks and joint points in separate runs.")
            marks = anchor_rules.joint_hints(payload["jointHints"], job["media"])
            store = corrections.load(job_records.location(job), job.get("jointHints", ()))
            if store["points"] and not store["legacy"]:
                return None, ({"error": "The job already has a running set of fixes; jointHints (which replaces all) would delete "
                                 "them. Use /corrections (rigctl correct, rig_correct)."}, 409)
            if by == "agent" and store.get("removed") and (why := scene_guard.removed_refusal(
                    store, marks, worklist.drawings(job_records.location(job))["drawings"])):
                return None, ({"error": why}, 409)
            written = [point for point in marks if point not in store["points"]] if by == "agent" else marks
            store = corrections.authored(store, corrections.replace(store, marks, legacy=True), written, by)
        elif mode == "subject":
            marks = anchor_rules.subject_marks(payload.get("anchors"), job["media"], reviewed_boxes, confirmations)
            anchor_rules.subject_marks(payload.get("opponentAnchors"), job["media"])
        sent = payload.get("opponentAnchors")
        # a subject run without the list uses the stored marks, so they count as given
        opponents = theirs if sent is None and mode == "subject" and not refine else sent
        if opponents and (mode != "subject" or refine or not marks):
            raise ValueError("The other person's marks need Lock person mode and at least one person mark. "
                             "Place a person mark, or remove the other person's marks.")
        if mode == "creature" and not refine:
            marks = anchor_rules.marks_from_request(payload.get("anchors"), job["media"])
    except ValueError as error:
        return None, ({"error": str(error)}, 400)
    only_marked = payload.get("anchoredShotsOnly", bool(refine and job.get("anchoredShotsOnly")))
    if type(only_marked) is not bool or (only_marked and not marks):
        return None, ({"error": "anchoredShotsOnly needs person marks with it."}, 400)
    # no list sent is no change; only an empty one removes the opponent's marks
    given = None if refine else payload.get("opponentAnchors")
    return {"mode": mode, "by": by, "marks": marks, "store": store, "refine": refine,
            "reviewed_boxes": reviewed_boxes, "confirmations": confirmations,
            "fields": {"mode": mode, "anchoredShotsOnly": only_marked,
                       "opponentAnchors": theirs if given is None else anchor_rules.keep_provenance(given, theirs, by)}}, None


def apply_run(job, planned):
    given = planned.get("mode") == "subject" and planned.get("marks") and not planned.get("refine")
    job_line.asked_runs[job["id"]] = anchor_rules.asked_anchors(job, planned["marks"], planned.get("reviewed_boxes"),
                                          planned.get("confirmations"), planned.get("by")) if given \
        else list(job.get("subjectAnchors") or [])
    job.pop("noCard", None)
    job.update(status="running", progress=0, error=None, **planned["fields"])


def rerun_payload(job, anchors, by=None):
    """The request that tracks a job again with other anchors: every option of
    its last run goes along, or the run would answer a different question."""
    return {"mode": "subject", "anchors": anchors, "opponentAnchors": job.get("opponentAnchors") or [],
            "anchorsVersion": request_book.version_of(job),
            "anchoredShotsOnly": bool(job.get("anchoredShotsOnly")) and bool(anchors), "by": by}


def confirmed_by(payload):
    """{(frame, joint)} answered "ok"; none when the answers are not in a shape to read."""
    try:
        return corrections.asked(payload.get("drawings"), "ok")
    except (KeyError, TypeError, AttributeError):     # merge says what is wrong with them
        return set()


def rig_as_looked_at(folder, payload):
    """The frames the answers are about. "ok" means a joint as the pictures drew it, so a call that has
    one needs the drawn rig; any other call needs only the joint names rig.json holds."""
    path = folder / "rig.json"
    return (drawn_rig.read(path)[1] if confirmed_by(payload) else review.read_json(path))["frames"]


def pictured_frames(folder):
    """The frames as the pictures draw them."""
    return drawn_rig.read(folder / "rig.json")[1]["frames"]


def plan_corrections(job, payload, accepted=None, held=None, by=None):
    """accepted: the body of a request taken up again; its set stands while nothing else changed.
    by: who wrote the answers, else who the accepted request says, else an agent. Every caller
    passes here, so this is where an agent's are refused (scene_guard.Theirs)."""
    folder = job_records.location(job)
    store = corrections.load(folder, job.get("jointHints", ()))
    result = (accepted or {}).get("result")
    by = by or (accepted or {}).get("by") or "agent"
    if result and result.get("reading") == store.get("reading") \
            and store["points"] in (accepted["base"], result["points"]):
        changed = result
        if store.get("history") == result.get("history"):      # already saved: there is nothing left to judge
            return refinement(changed)
    else:
        result = None
    if held is None:
        held = worklist.drawings(folder)["drawings"]
    if result is None:
        if payload.get("undo") is True:
            changed = corrections.undo(store)
        else:
            shown = rig_as_looked_at(folder, payload)
            drawings = payload.get("drawings")
            if by != "user" and accepted is None and isinstance(drawings, list) and drawings \
                    and (off := corrections.shifted(drawings, lambda: pictured_frames(folder))):
                raise ValueError("\n".join(
                    ["NOT SAVED: the whole figure moved the same way, usually because picture pixels were converted wrongly to "
                     "video pixels (read the numbers on the grid).", *corrections.moved_lines(off),
                     'Check the coordinates. Only if the drawn skeleton really is in the wrong place: add "moved": "meant" to '
                     "that drawing."]))
            changed = corrections.replace(store, corrections.merge(
                store["points"], payload.get("drawings"), job["media"], shown, held))
    if by != "user" and (why := scene_guard.corrections_refusal(store, changed["points"], payload.get("undo"), held)):
        raise scene_guard.Theirs(why)
    if result is None:      # a set made now says who made it; a person's "ok" signs what it confirms
        confirmed = corrections.asked(payload.get("drawings")) if by == "user" else ()
        written = [point for point in changed["points"]
                   if point not in store["points"] or (point["frame"], point["joint"]) in confirmed]
        changed = corrections.authored(store, changed, written, "user" if by == "user" else "agent",
                                       corrections.asked(payload.get("drawings"), "remove") if by == "user" else ())
    return refinement(changed)


def refinement(changed):
    """The plan of a run that applies a set of corrections."""
    return {"mode": "subject", "by": None, "marks": None, "store": changed, "refine": True,
            "reviewed_boxes": None, "confirmations": None, "fields": {"mode": "subject"}}

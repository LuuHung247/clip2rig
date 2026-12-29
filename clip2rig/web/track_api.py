"""Starting a tracking run (routes)."""

from flask import request

from clip2rig.pose import corrections
from clip2rig.tracking import pending
from clip2rig.web import (
    webapp, job_records, job_line, request_book, job_views, anchor_rules, run_planning, run_queue,
)


@webapp.app.post("/api/videos/<job_id>/track")
def run(job_id):
    job_records.get_job(job_id)
    if (request.content_length or 0) > 1024 * 1024:
        return {"error": "The mark data is too large."}, 413
    payload = request.get_json(silent=True)
    if old := anchor_rules.old_page(payload):
        return old
    # "rerun": the same run again. One that fails leaves the rig there was, which can still be checked and exported
    rerun = isinstance(payload, dict) and payload.get("rerun") is True and job_records.has_rig(job_records.get_job(job_id))
    if rerun:
        job_line.mark_answer_rerun(job_id)
    result = start_track(job_id, payload)
    if rerun and (not isinstance(result, tuple) or result[1] != 202):
        job_line.unmark_answer_rerun(job_id)
    return result


def start_track(job_id, payload, caller=None):
    """caller: who starts a run built from stored answers (AUTHORED), each anchor
    of which keeps its own author. None: the request's anchors are its sender's."""
    job = job_records.get_job(job_id)
    mode = payload.get("mode") if isinstance(payload, dict) else None
    if mode not in ("human", "creature", "subject"):
        return {"error": "Choose a tracking mode."}, 400
    if refused := anchor_rules.bad_by(payload):
        return refused
    by = payload.get("by") or "agent"      # only a request that says a person sends it is one
    payload = {**payload, "by": anchor_rules.AUTHORED if caller else by}
    with job_records.lock:
        job = job_records.jobs.get(job_id, job)
        if job["status"] not in {"ready", "complete"}:
            return {"error": "The video is being processed."}, 409
        stored = job.get("subjectAnchors") or []
        theirs = job.get("opponentAnchors") or []
        if not caller and by == "agent" and (why := anchor_rules.waits_for_a_person(job, payload)):
            return {"error": why}, 409
        # a person's marks, sent as such or built from their stored answer
        fresh = (caller or by) == "user" and mode == "subject" and "jointHints" not in payload
        if fresh:       # their waiting marks about other shots come along
            spoken = request_book.frames_given(payload, stored)
            payload = pending.carried(webapp.JOBS, job, payload, spoken)
        given = payload.get("anchors")
        # whatever the agent sends or replays, stored answers included: no mark changes where a person's waits
        if (caller or by) == "agent" and isinstance(given, list):
            old = {a["frame"]: (a.get("points"), a.get("box")) for a in stored}
            new = {a["frame"]: (a.get("points"), a.get("box")) for a in given
                   if isinstance(a, dict) and type(a.get("frame")) is int}
            if why := anchor_rules.persons_waiting(job, [f for f in old.keys() | new.keys() if old.get(f) != new.get(f)],
                                      given):
                return {"error": why}, 409
        if why := anchor_rules.handwork_refusal(job, caller or by, "jointHints" in payload):
            return {"error": why}, 409
        if not caller and "jointHints" not in payload and (why := request_book.anchor_conflict(payload, mode, stored, theirs, request_book.counted_rate(job))):
            return {"error": why, "anchorsVersion": request_book.version_of(job)}, 409
        planned, refused = run_planning.plan_run(job, payload)
        if refused:
            return refused
        unsure = run_planning.may_be_overruled(job, payload) if not caller and by == "agent" else None
        # only if the run succeeds: nothing is taken yet
        kept = 0 if planned["refine"] else len(corrections.placed(
            corrections.load(job_records.location(job), job.get("jointHints", ()))["points"]))
        ended = run_planning.persons_word(job, spoken, planned["marks"] and payload.get("anchors") or ()) if fresh else ()
        body = {"payload": payload, "sender": caller or by, "gave": request_book.frames_given(payload, stored),
                # what apply_run is about to replace, put back if this re-run fails
                **({"answer": True, "was": {key: job.get(key) for key in planned["fields"]}}
                   if job_id in job_line.answer_reruns else {})}
        request_id = request_book.accept("run", job_id, body)
        job_records.remember(job)
        run_planning.apply_run(job, planned)
    request_book.replace_stopped(request_id)
    run_planning.settle_word(ended, request_id)
    result, code = run_queue.submit(job, planned, request_id)
    # A new tracking run that succeeds sets these aside (undo history); the caller should know.
    return job_views.with_damage({**result, **({"correctionsWillSetAside": kept} if kept else {}),
                        **({"warning": unsure} if unsure else {})}), code

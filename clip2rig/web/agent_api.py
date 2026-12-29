"""The queue of frames an agent marks (routes)."""

from io import BytesIO

from flask import abort, request, send_file

from clip2rig import agent_queue
from clip2rig.tracking import pending
from clip2rig.job_cache import PERSON, trust
from clip2rig.web import (
    webapp, job_records, request_book, job_views, anchor_rules, job_runs, run_planning, track_api, frames_api,
    answer_api,
)


@webapp.app.get("/api/videos/<job_id>/agent")
@frames_api.needs_card
def agent_queue_view(job_id):
    """Only the holes where the subject may be on screen without a rig, one sheet."""
    job = frames_api.complete_job(job_id)
    folder = job_records.location(job)
    queue = answer_api.offerable(job, agent_queue.cached(folder) or agent_queue.build(folder, job.get("subjectAnchors", [])))
    images = [{"url": f"/api/videos/{job_id}/agent.jpg" + (f"?sheet={n}" if n > 1 else ""), "size": size}
              for n, size in enumerate(queue["sheets"], 1)] if queue["tasks"] or queue["checks"] else []
    return {"id": job_id, **queue, **job_views.corrected_joints([(None, job)]),
            "image": images[0]["url"] if images else None, "images": images}


@webapp.app.get("/api/videos/<job_id>/agent.jpg")
@frames_api.needs_card
def agent_sheet(job_id):
    folder = job_records.location(frames_api.complete_job(job_id))
    if agent_queue.cached(folder) is None:
        agent_queue.build(folder, job_records.get_job(job_id).get("subjectAnchors", []))
    picture = agent_queue.read_sheet(folder, max(1, request.args.get("sheet", 1, int)))
    if picture is None:
        abort(409, description="There is no box left for an agent to look at.")
    return send_file(BytesIO(picture), mimetype="image/jpeg", max_age=0)


@webapp.app.post("/api/videos/<job_id>/agent")
def agent_answer(job_id):
    """Apply the agent's answers: remember skips, add anchors, re-run if needed."""
    job = frames_api.complete_job(job_id)
    if (request.content_length or 0) > 64 * 1024:
        return {"error": "The answer is too large."}, 413
    folder = job_records.location(job)
    queue = agent_queue.cached(folder)
    if queue is None:
        return {"error": "The queue is out of date, call GET /agent first."}, 409
    payload = request.get_json(silent=True)
    try:
        added, skips, confirmed = agent_queue.resolve(
            queue, payload.get("answers") if isinstance(payload, dict) else None,
            job["media"]["width"], job["media"]["height"])
    except ValueError as error:
        return {"error": str(error)}, 400
    answers = payload["answers"]
    # a person's mark is never replaced or removed: that answer is left out, the rest stands
    theirs = {a["frame"]: a for a in job.get("subjectAnchors") or [] if trust(a) >= PERSON}
    refused = [a for a in added if a["frame"] in theirs and request_book.altered(a, theirs[a["frame"]])]
    gone = set(agent_queue.replaced(queue, answers))
    kept = gone & set(theirs)
    moved = {item["frame"] for item in queue["checks"] if item.get("anchor") in kept}
    refused += [a for a in added if a["frame"] in moved and a not in refused]
    barred = [a for a in added if a not in refused and anchor_rules.waits_for_a_person(job, {"anchors": [a]})]
    added = [a for a in added if a not in refused and a not in barred]
    gone -= kept
    unplaced = {a["frame"] for a in barred}
    gone -= {item["anchor"] for item in queue["checks"] if "anchor" in item and item["frame"] in unplaced}
    spoken = pending.spans(webapp.SCENES, webapp.JOBS, job)
    waiting = {frame for frame in gone if any(start <= frame < end for start, end in spoken)}
    gone -= waiting
    if gone and not added and answer_api.leaves_no_mark(job, gone):
        return {"error": "This is the video's only mark: without it the tool picks a person by itself again. Answer with the box "
                         "number of the right person, or ask the user. No answer of this round was saved."}, 409
    named = sorted(kept | {a["frame"] for a in refused if a["frame"] in theirs})
    told = {"refused": f"The mark at frame {', '.join(map(request_book.mark_name, [{'frame': frame} for frame in named]))} is a person's, so the answer there "
                       "was ignored; only a person can change that mark."} if named else {}
    if waiting:
        told["refused"] = " ".join(filter(None, [told.get("refused"),
            f"Frame {', '.join(map(str, sorted(waiting)))}: {anchor_rules.NOT_APPLIED_YET}"]))
    if barred:
        told["refused"] = " ".join(filter(None, [told.get("refused"),
                                                 anchor_rules.waits_for_a_person(job, {"anchors": barred})]))
    if confirmed and (held := sorted(set(confirmed) & anchor_rules.held_marks(job))):
        confirmed = [frame for frame in confirmed if frame not in held]
        told["refused"] = " ".join(filter(None, [told.get("refused"),
            f"The mark at frame {', '.join(map(str, held))} is on the body of another person in the scene: not confirmed."]))
    if confirmed:
        job, written = job_runs.confirm_anchors(job, confirmed, "agent")
        if not written:
            return {"error": "The video is being processed."}, 409
    if not added and not gone:
        agent_queue.record(folder, skips, confirmed, False, queue["visible_ratio"])
        return {"started": False, "anchors_added": 0, "removed": 0, "skips": len(skips),
                "confirmed": len(confirmed), **told}
    anchors = agent_queue.anchors_for_round(
        [a for a in job.get("subjectAnchors", []) if a["frame"] not in gone], added)
    # with no anchor left, an appearance search would pick the wrong body again
    wrong = [item.get("anchor", item["frame"]) for item in queue["checks"] if answers.get(item["id"]) == "wrong"]
    shots = anchor_rules.wrong_shots(folder, job, [frame for frame in wrong if frame in gone])
    if shots:
        with job_records.lock:      # every request reads a job on disk afresh: keep the one the run starts from
            job = job_records.remember(job_records.jobs.get(job_id, job))
            before = job.get("absentShots")
            job["absentShots"] = sorted([*(before or []), *(s for s in shots if s not in (before or []))])
    result, code = track_api.start_track(job_id, run_planning.rerun_payload(job, anchors, "agent"))
    if code == 202:
        if shots:
            with job_records.lock:      # a restart in the middle of the run keeps it
                job_records.save_meta(job)
        agent_queue.record(folder, skips, confirmed, True, queue["visible_ratio"])
        return {"started": True, "anchors_added": len(added), "removed": len(gone), "anchors": len(anchors),
                "skips": len(skips), "confirmed": len(confirmed), **told, **answer_api.aside_of(result)}, 202
    if shots:
        job["absentShots"] = before or []
        if not before:
            job.pop("absentShots")
    return result, code

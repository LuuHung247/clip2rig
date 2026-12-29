"""Joint corrections and their pictures (routes)."""

import json
from contextlib import suppress
from urllib.parse import urlencode

from flask import abort, request
import cv2

from clip2rig import scene_guard
from clip2rig import review
from clip2rig.tracking.pose_reading import decode_frames
from clip2rig.pose.joint_hints import apply_hints
from clip2rig.pose import corrections
from clip2rig import worklist
from clip2rig import jumps, posing, shown as drawn_rig
from clip2rig.tracking import pending
from clip2rig.web import (
    webapp, job_records, request_book, job_views, anchor_rules, cast_scanning, run_planning, run_queue,
)


BUSY = "Someone else is saving or the video is being processed: wait a few seconds and try again."


def correctable(job_id):
    job = job_records.get_job(job_id)
    if job["status"] in ("queued", "running"):
        abort(409, description=BUSY)
    if job["status"] != "complete" or not str(job.get("method")).startswith("RTMPose"):
        abort(409, description="A finished Lock person result is needed before fixing joints.")
    return job, job_records.location(job), corrections.load(job_records.location(job), job.get("jointHints", ()))


def corrections_view(folder, store):
    return {"version": corrections.version(folder, store), "points": store["points"],
            "undo": len(store["history"])}


@webapp.app.get("/api/videos/<job_id>/corrections")
def show_corrections(job_id):
    _job, folder, store = correctable(job_id)
    return corrections_view(folder, store)


def correction_body():
    """(payload, None) of a corrections request, or (None, the refusal)."""
    # A chunked request has no length to check: bound the bytes really read.
    limit = 2 * 1024 * 1024
    request.max_content_length = limit + 1      # reading stops here
    if (request.content_length or 0) > limit or len(request.get_data()) > limit:
        return None, ({"error": "The fix data is too large."}, 413)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None, ({"error": "JSON with version and drawings or undo is needed."}, 400)
    if not isinstance(payload.get("version"), str):
        return None, ({"error": "version is missing: take it from worklist or sheet and write it in the answer file."}, 400)
    span = payload.get("range")
    if span is not None and not (isinstance(span, list) and len(span) == 2 and all(type(v) is int for v in span)):
        return None, ({"error": "range is [start, end], end not included."}, 400)
    return payload, None


def said_about(payload, held):
    """What one call's answers say about themselves."""
    drawings = payload.get("drawings") or []
    try:
        return jumps.call_warnings(drawings, held, payload.get("range"))
    except (KeyError, TypeError, AttributeError):     # merge says what is wrong with them
        return []


def movement_lines(folder, drawings):
    """How far each answered joint is from where it is drawn now."""
    frames = run_planning.pictured_frames(folder)
    return corrections.moved_lines([(d["frame"], corrections.moves(d, frames[d["frame"]])) for d in drawings])


def kept_by_ok(payload, points, before):
    """The places this call pinned because it agreed with them."""
    confirmed = run_planning.confirmed_by(payload)
    return [{"frame": p["frame"], "joint": worklist.SHOWN.get(p["joint"], p["joint"]),
             **dict(zip("xy", (round(v, 1) for v in p.get("point", p.get("guess", (None, None)))))),
             "as": "hidden" if p.get("hidden") else "guess" if "guess" in p else "point"}
            for p in points
            if (p["frame"], p["joint"]) in confirmed and p not in before and ("point" in p or "guess" in p)]


def leaves_the_film(job, store, points, payload):
    """Whether a call changes only the record of what was looked at, so that nothing is run again: the
    film stays as it is by construction. A job whose last run failed is applied again."""
    if job.get("error") or corrections.placed(points) != corrections.placed(store["points"]):
        return False
    only_ok = not payload.get("undo") and run_planning.confirmed_by(payload) == corrections.asked(payload.get("drawings"))
    return points != store["points"] or only_ok


def said_by(payload):
    """Who wrote a change: as said, else a browser names its origin, so a change from the page is a person's."""
    return payload.get("by") or ("user" if request.headers.get("Origin") else "agent")


@webapp.app.post("/api/videos/<job_id>/corrections")
def change_corrections(job_id):
    """{"version", "drawings": [...]} adds, replaces or removes points;
    {"version", "undo": true} brings back the set before the last call."""
    payload, refused = correction_body()
    if refused:
        return refused
    job, folder, _store = correctable(job_id)
    held = worklist.drawings(folder)["drawings"]       # cached; not under the lock
    run_planning.rig_as_looked_at(folder, payload)                  # a drawn rig is cached: worked out outside the lock
    with job_records.lock:
        job = job_records.jobs.get(job_id, job)
        if job["status"] != "complete":
            return {"error": BUSY}, 409
        store = corrections.load(folder, job.get("jointHints", ()))
        now = corrections.version(folder, store)
        by = said_by(payload)
        if payload.get("version") != now:
            return {"error": "The data changed after you looked. Get a new worklist and answer again.",
                    "version": now}, 409
        if payload.get("undo") and payload.get("step") and (
                not store["history"] or store["history"][-1].get("id") != payload["step"]):
            return {"error": "That edit is no longer the last one (another edit came after, or it was undone): nothing "
                             "was undone.", "version": now}, 409
        theirs = pending.point_frames(webapp.SCENES, webapp.JOBS, job) if by == "agent" else set()
        if theirs and (payload.get("undo") or theirs & {d.get("frame") for d in payload.get("drawings") or ()
                                                        if isinstance(d, dict)}):
            return {"error": f"Frame {', '.join(map(str, sorted(theirs)))}: {anchor_rules.NOT_APPLIED_YET}", "version": now}, 409
        try:
            planned = run_planning.plan_corrections(job, payload, held=held, by=by)
        except scene_guard.Theirs as error:
            return {"error": str(error), "version": now}, 409
        except ValueError as error:
            return {"error": str(error)}, 400
        points = planned["store"]["points"]
        said = {"warnings": said_about(payload, held),
                "kept": [] if payload.get("undo") else kept_by_ok(payload, points, store["points"]),
                "seen": 0 if payload.get("undo") else len(run_planning.confirmed_by(payload))}
        ran = not leaves_the_film(job, store, points, payload)
        if ran:
            # the set it makes is kept with the body: taken up again, an undo is not undone twice
            request_id = request_book.accept("corrections", job_id, {"payload": payload, "base": store["points"], "by": by,
                                                        "sender": by,
                                                        "gave": [d.get("frame") for d in payload.get("drawings") or ()
                                                                 if isinstance(d, dict)],
                                                        "result": planned["store"]})
            job_records.remember(job)
            run_planning.apply_run(job, planned)
        else:
            corrections.save(folder, planned["store"])
            if job.get("jointHints"):
                job["jointHints"] = []
                job_records.save_meta(job)
    if not ran:
        return {**job_views.info_for(job, job_views.said_absent()), **said}, 202
    request_book.replace_stopped(request_id)
    result, status = run_queue.submit(job, planned, request_id)
    return {**result, **said}, status


def said_lines(warnings, kept, seen):
    lines = [f"!! {line}" for line in warnings]
    if seen:
        lines.append(f"ok: {seen} joints recorded as seen, just as drawn; not new points.")
    if kept:
        lines.append("pinned where drawn because the joint that carries them was fixed: " + "; ".join(
            f"{k['frame']} {k['joint']} ({k['x']:.0f},{k['y']:.0f}){' guessed' if k['as'] == 'guess' else ''}" for k in kept))
    return lines


@webapp.app.post("/api/videos/<job_id>/corrections/check")
def check_corrections(job_id):
    """The report a correction would give, worked out in memory: nothing is saved. Refused exactly
    where the correction would be."""
    payload, refused = correction_body()
    if refused:
        return refused
    job, folder, store = correctable(job_id)
    now = corrections.version(folder, store)
    if payload.get("version") != now:
        return {"error": "The data changed after you looked. Get a new worklist and answer again.",
                "version": now}, 409
    if payload.get("undo"):
        return {"error": "check is for drawings only, not for undo."}, 400
    groups = worklist.drawings(folder)["drawings"]
    original, video = corrections.reading_path(folder), folder / "preview.mp4"
    try:
        points = run_planning.plan_corrections(job, payload, held=groups, by=said_by(payload))["store"]["points"]
        if leaves_the_film(job, store, points, payload):
            data = review.read_json(folder / "rig.json")
        else:
            data = review.read_json(original)
            capture = cv2.VideoCapture(str(video))
            try:
                apply_hints(data, corrections.placed(points),
                            lambda frames: decode_frames(capture, video, frames), groups)
            finally:
                capture.release()
    except scene_guard.Theirs as error:
        return {"error": str(error), "version": now}, 409
    except ValueError as error:
        return {"error": str(error)}, 400
    # as export_rig keeps it: the drawn rig is worked out from the same numbers as after saving
    data = json.loads(json.dumps(data))
    found = jumps.report(drawn_rig.served(data), data, drawn_rig.read(original)[1],
                         [drawing["frame"] for drawing in payload["drawings"]], corrections.looked_at(points, groups))
    warnings, kept = said_about(payload, groups), kept_by_ok(payload, points, store["points"])
    seen, moved = len(run_planning.confirmed_by(payload)), movement_lines(folder, payload["drawings"])
    return {"saved": False, "version": now, **found, "warnings": warnings, "kept": kept, "seen": seen,
            "text": "\n".join(["TRIAL, nothing saved yet.", "Joints moved from what is drawn:", *moved, *said_lines(warnings, kept, seen), jumps.text(found)])}


@webapp.app.get("/api/videos/<job_id>/corrections/jumps")
def correction_jumps(job_id):
    """?frames=1,2,3, or ?start=..&end=.. (end not included)."""
    _job, folder, _store = correctable(job_id)
    try:
        frames = ([int(value) for value in request.args["frames"].split(",")] if "frames" in request.args
                  else range(int(request.args["start"]), int(request.args["end"])))
        found = posing.advice(folder, frames)
    except (ValueError, KeyError):
        return {"error": "frames=1,2,3 or start=..&end=.. (frame numbers) is needed."}, 400
    return {**found, "text": jumps.text(found)}


def sheet_plan(job_id):
    _job, folder, store = correctable(job_id)
    try:
        start, end = int(request.args["start"]), int(request.args["end"])
    except (ValueError, KeyError):
        raise ValueError("start and end are needed (end not included).") from None
    return folder, store, start, end, posing.plan(folder, start, end, store["points"])


@webapp.app.get("/api/videos/<job_id>/corrections/sheet")
def correction_sheet(job_id):
    try:
        _job, folder, _store = correctable(job_id)
        with suppress(KeyError, ValueError):        # a long stretch: the ranges of its several sheets
            if len(parts := posing.split(folder, int(request.args["start"]), int(request.args["end"]))) > 1:
                return {"id": job_id, "split": parts}
        folder, store, start, end, rows = sheet_plan(job_id)
    except ValueError as error:
        return {"error": str(error)}, 400
    base = f"/api/videos/{job_id}/corrections"
    return {"id": job_id, "version": corrections.version(folder, store), "range": [start, end - 1],
            "points_are": "video pixels, the numbers written on the grid", "trunk_note": jumps.TRUNK_NOTE,
            "hidden_note": jumps.HIDDEN_NOTE,
            "overview": [{"url": f"{base}/sheet/{page}.jpg?start={start}&end={end}", "size": size}
                         for page, size in enumerate(posing.pages(folder, rows))],
            "drawings": [{**row, "picture": f"{base}/detail/{row['frame']}.jpg?{urlencode({'role': row['role']})}"}
                         for row in rows]}


@webapp.app.get("/api/videos/<job_id>/corrections/sheet/<int:page>.jpg")
def correction_overview(job_id, page):
    try:
        folder, _store, _start, _end, rows = sheet_plan(job_id)
        return job_records.jpeg_response(posing.overview(folder, rows, page))
    except ValueError as error:
        return {"error": str(error)}, 400


@webapp.app.get("/api/videos/<job_id>/corrections/detail/<int:frame>.jpg")
def correction_detail(job_id, frame):
    _job, folder, _store = correctable(job_id)
    role = request.args.get("role", "to answer")
    if role not in posing.ROLES:
        return {"error": "role is not valid."}, 400
    try:
        return job_records.jpeg_response(posing.detail(folder, frame, role))
    except ValueError as error:
        return {"error": str(error)}, 400


@webapp.app.get("/api/videos/<job_id>/corrections/worklist")
def correction_worklist(job_id):
    _job, folder, store = correctable(job_id)
    args = request.args
    try:
        found = worklist.worklist(
            folder, store["points"], mode=args.get("mode", "all"), start=int(args.get("start", 0)),
            end=int(args["end"]) if "end" in args else None, limit=max(1, min(24, int(args.get("limit", 6)))),
            offset=max(0, int(args.get("offset", 0))), done=args.get("done") == "1")
    except ValueError as error:
        return {"error": str(error)}, 400
    for item in found["drawings"]:
        item["picture"] = f"/api/videos/{job_id}/corrections/{item['frame']}.jpg"
    entries = cast_scanning.cast_entries(job_id)
    return {"id": job_id, "version": corrections.version(folder, store), **found,
            **({"cast": entries} if entries else {})}


@webapp.app.get("/api/videos/<job_id>/corrections/<int:frame>.jpg")
def correction_picture(job_id, frame):
    _job, folder, _store = correctable(job_id)
    zoom = request.args.get("zoom")
    try:
        box = tuple(int(value) for value in zoom.split(",")) if zoom else None
        if box is not None and len(box) != 4:
            raise ValueError("zoom is x1,y1,x2,y2.")
        return job_records.jpeg_response(worklist.picture(folder, frame, box))
    except ValueError as error:
        return {"error": str(error)}, 400

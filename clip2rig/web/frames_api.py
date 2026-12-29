"""Shots, frames, candidates and reports of a video (routes)."""

from functools import wraps
import traceback
import time

from flask import abort, request
import cv2

from clip2rig import card
from clip2rig import stop
from clip2rig import review
from clip2rig.motion.motion_filter import parse_level
from clip2rig.stages import snapshot
from clip2rig.tracking.detectors import read_frame
from clip2rig.pipeline import give_back
from clip2rig.web import webapp, job_records, job_line, run_files


@webapp.app.get("/api/videos/<job_id>/report")
def job_report(job_id):
    job = job_records.get_job(job_id)
    if job["status"] != "complete":
        abort(409, description="The job has no tracking result yet.")
    return {"id": job_id, "name": job.get("name"), "stages": snapshot(job.get("stages")),
            **review.coverage_report(job_records.location(job), parse_level(request.args.get("smooth")))}


def find_shots(job_id, folder, media, ticket=None):
    ticket = ticket or stop.Ticket()

    def ended(why=None):
        with job_records.lock:
            if shot_tickets.get(job_id) not in (ticket, None):
                return      # called off, and another search is under way
            shot_tickets.pop(job_id, None)
            if why is None:
                shot_searches.pop(job_id, None)
            else:
                shot_searches[job_id] = why

    try:
        if ticket.is_set():
            return
        with job_line.occupied("finding cuts", job_id), stop.watching(ticket):
            card.again("cuts", lambda: review.find_cuts(folder, media))
        ended()
    except stop.Stopped:
        pass
    except card.CardBusy as error:
        ended(str(error))
    except Exception:
        webapp.app.logger.exception("Shot search failed for job %s", job_id)
        ended("Could not find the cuts of the video. Call again to retry.")
    finally:
        give_back()


@webapp.app.delete("/api/videos/<job_id>/shots")
def cancel_shots(job_id):
    with job_records.lock:
        ticket = shot_tickets.pop(job_id, None)
        if ticket is None:
            return {"error": "No search for cuts is running."}, 409
        ticket.set()
        shot_searches.pop(job_id, None)
    return {"cancelled": job_id}


def search_shots(job):
    """Puts the search for the cuts of job's video on the job line, unless one is there.
    Returns why the last one failed, once."""
    job_id = job["id"]
    with job_records.lock:
        state = shot_searches.get(job_id)
        if state not in (None, "running"):
            return shot_searches.pop(job_id)
        shot_searches[job_id] = "running"
        if state is None:
            ticket = shot_tickets[job_id] = stop.Ticket()
    if state is None:
        job_line.executor.submit(find_shots, job_id, job_records.location(job), job["media"], ticket)
    return None


@webapp.app.get("/api/videos/<job_id>/shots")
def job_shots(job_id):
    """A request only reads the shot list; a video without one is searched on the
    job line, and the caller asks again (202 until then)."""
    job = job_records.prepared_job(job_id)
    fps = job["media"]["fps"]
    cuts = review.job_cuts(job_records.location(job), job["media"])
    if cuts is None:
        if why := search_shots(job):
            return {"id": job_id, "status": "error", "error": why, "shots": []}, 500
        return {"id": job_id, "fps": fps, "status": "running", "shots": []}, 202
    return {"id": job_id, "fps": fps, "status": "ready", "shots": [
        {"shot": n, "start": a, "end": b, "seconds": [round(a / fps, 2), round(b / fps, 2)]}
        for n, (a, b) in enumerate(zip(cuts, cuts[1:]))]}


CARD_READING = "The graphics card is busy. Ask again in a few seconds."
CARD_READ_WAIT, CARD_READ_PAUSE, CARD_ASK_AGAIN = 6., 1., 15      # seconds


def needs_card(view):
    """A read that has to look at the video with the card: it waits a little for room, then says to ask
    again. Never a 500, and never an answer with nothing in it."""
    @wraps(view)
    def run(*args, **kwargs):
        until = time.monotonic() + CARD_READ_WAIT
        while True:
            try:
                return view(*args, **kwargs)
            except Exception as error:
                if not card.out_of_memory(error):
                    raise
                webapp.app.logger.warning("The card has no room for %s: %s", request.path, error)
                traceback.clear_frames(error.__traceback__)
            if time.monotonic() >= until:
                return {"error": CARD_READING}, 503, {"Retry-After": str(CARD_ASK_AGAIN)}
            card.release()
            time.sleep(CARD_READ_PAUSE)
    return run


@webapp.app.get("/api/videos/<job_id>/candidates")
@needs_card
def job_candidates(job_id):
    """The people on ?frame=, or without one on the frame that shows them best."""
    job = job_records.prepared_job(job_id)
    video = job_records.location(job) / "preview.mp4"
    frame = job_records.frame_arg("frame", job) if "frame" in request.args else review.pick_frame(video, job["media"])
    image, items = review.candidates(video, frame)
    height, width = image.shape[:2]
    drawn = review.pick_width(items, width, height)
    return {"id": job_id, "frame": frame, "candidates": items, "videoSize": [width, height], "width": drawn,
            "shots": len(cuts) - 1 if (cuts := review.job_cuts(job_records.location(job), job["media"])) else None,
            "image": f"/api/videos/{job_id}/frame.jpg?frame={frame}&boxes=1&width={drawn}"}


@webapp.app.get("/api/videos/<job_id>/frame.jpg")
@needs_card
def job_frame(job_id):
    job = job_records.prepared_job(job_id)
    frame = job_records.frame_arg("frame", job)
    video = job_records.location(job) / "preview.mp4"
    if request.args.get("boxes") == "1":
        image, items = review.candidates(video, frame)
        width = max(320, request.args.get("width", image.shape[1], int))
        return job_records.jpeg_response(review.annotate(*review.shrunk(image, items, width)))
    capture = cv2.VideoCapture(str(video))
    try:
        return job_records.jpeg_response(read_frame(capture, frame))
    finally:
        capture.release()


@webapp.app.get("/api/videos/<job_id>/review.jpg")
def job_review(job_id):
    job = job_records.get_job(job_id)
    if job["status"] != "complete":
        abort(409, description="The job has no tracking result yet.")
    number = request.args.get("sheet", 1, int)
    sheet, count = review.review_sheet(job_records.location(job), job_records.frames_arg(job), run_files.bones_arg("foreshortened"),
                                       parse_level(request.args.get("smooth")), number)
    if sheet is None:
        abort(404, description=f"There are only {count} sheets.")
    response = job_records.jpeg_response(sheet)
    height, width = sheet.shape[:2]
    response.headers["X-Sheets"], response.headers["X-Sheet-Size"] = str(count), f"{width}x{height}"
    return response


def complete_job(job_id):
    job = job_records.get_job(job_id)
    if job["status"] != "complete":
        abort(409, description="The job has no tracking result yet.")
    return job


shot_searches = {}      # job id -> "running", or why the search failed
shot_tickets = {}       # job id -> what calls its search off

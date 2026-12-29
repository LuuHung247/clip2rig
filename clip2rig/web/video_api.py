"""Upload, preparation, frame rate and copies of videos (routes)."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import unquote
from uuid import uuid4

from flask import request

from clip2rig import ledger, upload_input
from clip2rig import stop
from clip2rig import review
from clip2rig.stages import PREPARE, Stages
from clip2rig.outputs.summary import FREE_BYTES
from clip2rig import scenes as scene_store
from clip2rig.job_cache import preview_mark
from clip2rig.prepared import prepare_shared
from clip2rig.pipeline import prepare_video
from clip2rig.web import webapp, job_records, job_line, request_book, job_views, run_files


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


MOST_TAKEN_IN = 8       # uploads and preparations at once


def bad_file(error):
    """The file itself is at fault: a later try would end the same way."""
    if isinstance(error, subprocess.CalledProcessError):
        return Path(error.cmd[0]).name == "ffprobe" and error.returncode > 0
    return isinstance(error, ValueError)


def prepare(job, stages, request_id=None):
    folder = job_records.location(job)
    if request_id:
        request_book.book().start(request_id)
    try:
        digest = file_hash(folder / "original")
        stages.start("prepare")
        metadata, reused = prepare_shared(folder / "original", digest, folder / "preview.mp4", webapp.JOBS,
                                          lambda ratio: stages.report("prepare", ratio),
                                          **({"film": True} if job.get("filmRate") else {}))
        stages.done("prepare", prepared_line(metadata) + (" · reused the prepared copy" if reused else "")
                    + (" · the disk is nearly full, so the original file is not kept for a later frame rate change"
                       if job.get("filmRate") and not room() else ""))
        job_records.state(job, status="ready", media=metadata, progress=1,
              preview=preview_mark(folder / "preview.mp4"))
        job_records.save_meta(job)
    except Exception as error:
        webapp.app.logger.info("Video preparation failed (%s)", type(error).__name__)
        message = (str(error) if type(error) is ValueError
                   else "Could not open the video. Try MP4, MOV or WebM.")
        stages.fail(message)
        job_records.state(job, status="error", error=message)
        if job_line.leaving.is_set():        # it stays open, with the upload: the next start prepares it
            return
        if not bad_file(error):     # the encoder or the disk: the upload is kept, to be run again
            if request_id:
                request_book.book().stop(request_id, message)
            return
    # Where the rate can still be chosen, the upload is kept until something is made of the job.
    drop_old_sources()
    if job["status"] == "ready" and (job["media"].get("filmRate") or job["media"].get("cadence")) and room():
        os.replace(folder / "original", folder / job_records.SOURCE)
    else:
        (folder / "original").unlink(missing_ok=True)
    if request_id:
        request_book.book().done(request_id)


def prepared_line(media):
    return (f"{media['width']}×{media['height']}, {media['frameCount']} frame"
            + (f" · the real film is {media['fps']:.3g} fps" if "cadence" in media else ""))


def room():
    return shutil.disk_usage(webapp.JOBS).free >= FREE_BYTES


def drop_old_sources():
    """Uploads kept a week without a run: the choice of frame rate has closed."""
    for source in webapp.JOBS.glob(f"*/{job_records.SOURCE}"):
        if job_records.old(source):
            source.unlink(missing_ok=True)


def clear_partial_changes():
    """At start no change of frame rate is under way: a half made copy is nobody's.
    One that meta.json already names is finished by disk_job instead."""
    for made in [*webapp.JOBS.glob("*/preview-next.mp4"), *webapp.JOBS.glob("*/.preview-next-*.mp4")]:
        meta = review.read_json(made.with_name("meta.json")) if made.with_name("meta.json").is_file() else {}
        if made.name != "preview-next.mp4" or not meta.get("previewNext"):
            made.unlink(missing_ok=True)


def prepare_later(row):
    """Take up a preparation: the upload is on disk and nothing was made of it."""
    folder = webapp.JOBS / row["owner"]
    if (folder / "meta.json").is_file():
        request_book.book().done(row["id"])
        return
    if not (folder / "original").is_file():
        request_book.book().cancel(row["id"])
        return
    job = {"id": row["owner"], "name": row["body"]["name"], "status": "preparing", "progress": 0,
           "createdAt": row["body"]["createdAt"], **({"filmRate": True} if row["body"].get("filmRate") else {})}
    with job_records.lock:
        job_records.jobs[job["id"]] = job
    stages = Stages(job, job_records.lock, PREPARE)
    stages.done("upload")
    job_line.intake.submit(prepare, job, stages, row["id"])


@webapp.app.post("/api/videos")
def upload():
    name = Path(unquote(request.headers.get("X-Video-Name", "video"))).name[:180]
    if not request.content_length:
        return {"error": "Choose a video file that has data."}, 400
    if upload_input.room(webapp.JOBS) < request.content_length:
        return {"error": "The disk is nearly full, so the video was not accepted. Delete some files, then upload again."}, 507
    with job_records.lock:
        # runs in the line do not count: taking a video in does not wait for them
        if sum(j["status"] in {"uploading", "preparing"} for j in job_records.jobs.values()) >= MOST_TAKEN_IN:
            return {"error": "Several videos are being received. Wait until one is prepared."}, 429
        job = {"id": uuid4().hex, "name": name, "status": "uploading", "progress": 0, "createdAt": time.time()}
        if request.headers.get("X-Film-Rate") == "film":
            job["filmRate"] = True      # said at upload: a film repeated in the file is stored at its own rate
        job_records.jobs[job["id"]] = job
    folder = job_records.location(job)
    folder.mkdir(mode=0o700)
    stages = Stages(job, job_records.lock, PREPARE)
    stages.start("upload")
    received, size = 0, request.content_length
    try:
        with (folder / "original").open("wb") as output:
            while chunk := request.stream.read(1024 * 1024):
                output.write(chunk)
                received += len(chunk)
                stages.report("upload", min(.99, received / size))
    except Exception:
        (folder / "original").unlink(missing_ok=True)
        stages.fail("The upload was interrupted.")
        job_records.state(job, status="error", error="The upload was interrupted.")
        raise
    stages.done("upload", f"{received / 1048576:.1f} MB")
    try:
        request_id = request_book.book().add("prepare", job["id"], {"name": name, "createdAt": job["createdAt"],
                                                       **({"filmRate": True} if job.get("filmRate") else {})})
    except ledger.Unavailable:
        with job_records.lock:
            job_records.forget(job["id"])
        shutil.rmtree(folder, ignore_errors=True)       # made by this call, and nothing else is in it
        raise
    job_records.state(job, status="preparing")
    job_line.intake.submit(prepare, job, stages, request_id)
    return job_views.info_for(job), 202


def new_job_on(source, name, declare=None):
    """A second job on an uploaded video, for the next person in it: the same preview, no new upload."""
    job = {"id": uuid4().hex, "name": name, "status": "ready", "progress": 1, "createdAt": time.time(),
           "media": source["media"], "preview": source.get("preview"),
           **({"declare": declare} if declare else {})}
    folder = job_records.location(job)
    folder.mkdir(mode=0o700)
    # A hard link: previews are replaced by name and never written into.
    try:
        os.link(job_records.location(source) / "preview.mp4", folder / "preview.mp4")
    except OSError:
        shutil.copy2(job_records.location(source) / "preview.mp4", folder / "preview.mp4")
    stages = Stages(job, job_records.lock, PREPARE)
    for key in ("upload", "prepare"):
        stages.done(key, "Reused an existing video")
    with job_records.lock:
        job_records.jobs[job["id"]] = job
    job_records.save_meta(job)
    return job


def change_rate(job, stages, film, ticket):
    """Make the working copy again from the upload, at the film's rate or at the
    file's. The old preview and its meta.json stay until the new pair is whole."""
    folder = job_records.location(job)
    made = folder / "preview-next.mp4"
    try:
        with stop.watching(ticket):
            stop.check()
            job_records.save_meta(job)      # no note of an earlier swap is left to act on this new file
            stages.start("prepare")
            media = prepare_video(folder / job_records.SOURCE, made, lambda ratio: stages.report("prepare", ratio), film=film)
            if film and "cadence" not in media:
                raise ValueError("No film frame rate was found in this video.")
            media["rateGeneration"] = job["media"].get("rateGeneration", 0) + 1
            mark = preview_mark(made)
            with job_records.lock:
                stop.check()    # the last moment to call it off
                stop.finishing()
                # meta.json first says which file is coming: a restart between
                # here and the rename finishes it (disk_job).
                job_records.save_meta({**job, "media": media, "preview": mark, "previewNext": True})
                os.replace(made, folder / "preview.mp4")
                job.update(status="ready", media=media, preview=mark, progress=1)
            stages.done("prepare", prepared_line(media))
            job_records.save_meta(job)
    except (stop.Stopped, Exception) as error:     # the copy it has stays as it was
        webapp.app.logger.info("Changing the frame rate ended (%s)", type(error).__name__)
        stages.done("prepare", str(error) if type(error) is ValueError else "The old copy was kept.")
        job_records.state(job, status="ready", progress=1)
    finally:
        made.unlink(missing_ok=True)
        with job_records.lock:
            job_records.rate_changes.pop(job["id"], None)


@webapp.app.post("/api/videos/<job_id>/film-rate")
def film_rate(job_id):
    """{"rate": "film" (default) or "file"}: a person's choice of frame rate, before anything is made."""
    found = job_records.find_job(job_id)
    if not found:
        return {"error": "Video not found."}, 404
    payload = request.get_json(silent=True)
    wanted = payload.get("rate", "film") if isinstance(payload, dict) else "film"
    if wanted not in ("film", "file"):
        return {"error": "rate is \"film\" or \"file\"."}, 400
    with job_records.lock:      # from here the job is in memory, so every request sees it being changed
        job = job_records.jobs.get(job_id, found)
        media = job.get("media") or {}
        if job.get("status") == "ready" and media.get("filmRate") and job_records.old(job_records.location(job) / job_records.SOURCE):
            return {"error": "The uploaded file is no longer kept (older than 7 days, or the disk is nearly full), so the frame "
                             "rate cannot change. Upload the video again and choose the frame rate then."}, 409
        if (not job_records.rate_open(job) or job_id in starting
                or not media.get("filmRate" if wanted == "film" else "cadence")):
            return {"error": "Cannot change the frame rate: the video is busy, already has marks, people or results, "
                             "or there is nothing to change."}, 409
        job_records.remember(job)
        job.update(status="preparing", progress=0)
        ticket = job_records.rate_changes[job_id] = stop.Ticket()
    stages = Stages(job, job_records.lock, PREPARE)
    stages.done("upload")
    job_line.intake.submit(change_rate, job, stages, wanted == "film", ticket)
    return job_views.info_for(job), 202


@webapp.app.delete("/api/videos/<job_id>/film-rate")
def cancel_film_rate(job_id):
    with job_records.lock:
        ticket = job_records.rate_changes.get(job_id)
        if ticket is None:
            return {"error": "No frame rate change is running."}, 409
        ticket.set()
    return {"cancelled": job_id}


# Requests that make something that counts the frames of a video.
COUNTING = {"run", "start_camera", "start_clean", "copy_video", "start_build_route"}
starting = {}       # job id: how many such requests are being taken now


# Requests that name frames of a video by number (quality decisions name a motion by its
# digest, which changes with every run; camera and clean take no frame).
NAMING = {"run", "change_corrections", "check_corrections", "agent_answer", "start_build_route", "answer_cast"}


def said_in_body():
    """The body as an object, read only when it declares a size the routes accept:
    they bound what they read themselves, and a longer one is theirs to refuse."""
    if not request.is_json or request.content_length is None or request.content_length > 2 * 1024 * 1024:
        return {}
    payload = request.get_json(silent=True)
    return payload if isinstance(payload, dict) else {}


def counted_video():
    if request.method != "POST" or request.endpoint not in COUNTING | NAMING:
        return None
    if request.endpoint == "answer_cast":      # {"id": a member's job, "frame": F}
        payload = said_in_body()
        video = payload.get("id") if "frame" in payload else None
        return video if isinstance(video, str) and webapp.SAFE_ID.match(video) else None
    if request.endpoint == "start_build_route":
        video = said_in_body().get("video")
        return video if isinstance(video, str) and webapp.SAFE_ID.match(video) else None
    job_id = (request.view_args or {}).get("job_id", "")
    return job_id if webapp.SAFE_ID.match(job_id) else None


@webapp.app.before_request
def hold_rate():
    """No frames are counted while they change, and they do not change under a request that counts them."""
    if job_id := counted_video():
        found = job_records.find_job(job_id) or {}
        # the body matters only where frame numbers can mean other moments
        said = said_in_body() if request_book.counted_rate(job_records.jobs.get(job_id, found)) else {}
        with job_records.lock:
            if job_id in job_records.rate_changes:
                return {"error": "The video's frame rate is being changed. Wait, then do it again."}, 409
            job = job_records.jobs.get(job_id, found)
            media = job.get("media") or {}
            # a caller that read the video before its rate changed counts other frames
            if request_book.counted_rate(job) and said.get("fps") not in (None, media.get("fps")):
                return {"error": "The video's frame count has changed. Read the video again (reload the page, F5), then do it again "
                                 "with the new frame numbers."}, 409
            if (said.get("fps") is None and request.endpoint in NAMING and request_book.counted_rate(job)
                    and (media.get("rateGeneration") or job_records.rate_open(job))
                    and said.get("anchorsVersion") != request_book.version_of(job)):
                return {"error": "This video's frame count has changed or can still change, so nothing was done: read the "
                                 "video again (GET /api/videos/<id>), check the frame count, then send anchorsVersion or fps with it."}, 409
            starting[job_id] = starting.get(job_id, 0) + 1
            request.environ["rig.counting"] = job_id


@webapp.app.after_request
def rate_settled(response):
    """Something that counts frames was accepted: the rate is final and the upload goes."""
    job_id = request.environ.get("rig.counting")
    if job_id and response.status_code < 400 and request.endpoint != "check_corrections":    # saves nothing
        (webapp.JOBS / job_id / job_records.SOURCE).unlink(missing_ok=True)
    return response


@webapp.app.teardown_request
def rate_released(_error):
    if job_id := request.environ.pop("rig.counting", None):
        with job_records.lock:
            starting[job_id] -= 1
            if not starting[job_id]:
                del starting[job_id]


@webapp.app.post("/api/videos/<job_id>/copy")
def copy_video(job_id):
    source = job_records.prepared_job(job_id)
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return webapp.NOT_AN_OBJECT
    name = payload.get("name") or source["name"]
    if not isinstance(name, str) or not name.strip() or len(name) > 180:
        return {"error": "The name is not valid."}, 400
    token = payload.get("declare")
    return job_views.info_for(new_job_on(source, name.strip(), declare=token if isinstance(token, str) else None)), 201


@webapp.app.delete("/api/videos/<job_id>/copy")
def remove_copy(job_id):
    """What a refused declare takes back: the copy it made, while nothing else has been done with it. The mark
    of that one request is on the copy until anything writes to it (forget_declare_mark)."""
    job = job_records.get_job(job_id)
    payload = request.get_json(silent=True)
    token = payload.get("declare") if isinstance(payload, dict) else None
    folder = job_records.location(job)
    with job_records.lock:
        used = job["status"] != "ready" \
            or any(m["job"] == job_id for scene in scene_store.list_scenes(webapp.SCENES) for m in scene["members"])
        if not token or job.get("declare") != token or used:
            return {"error": "Only the declare command that just made a copy can remove it, and only while nobody has done anything with it."}, 409
        job_records.forget(job_id)
        shutil.rmtree(folder, ignore_errors=True)
    return {"removed": job_id}


@webapp.app.before_request
def forget_declare_mark():
    """Whatever is made or asked of a copy makes it more than a copy: no declare takes it back after that."""
    if request.method in ("GET", "HEAD", "OPTIONS") or request.endpoint == "remove_copy":
        return
    args = request.view_args or {}
    ident = args.get("job_id") or args.get("id")
    job = job_records.find_job(ident) if isinstance(ident, str) and webapp.SAFE_ID.match(ident) else None
    if job and job.get("declare"):
        with job_records.lock:
            job.pop("declare", None)
        job_records.save_meta(job)


@webapp.app.get("/api/videos/<job_id>")
def describe(job_id):
    job, absent = job_records.get_job(job_id), job_views.said_absent()
    with job_records.lock:
        info = job_views.info_for(job, absent)
    if count := job_views.corrected_points(job):
        info["correctedPoints"] = count      # what a new run of this video would take away
    elif taken := job_views.set_aside_view(job):
        info["setAside"] = taken             # what a run did take, and the step that brings it back
    return job_views.with_damage(info)
